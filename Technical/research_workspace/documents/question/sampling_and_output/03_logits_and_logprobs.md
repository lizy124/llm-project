# 03. hidden states 如何变成 logits / logprobs？

源码位置：

- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/input_batch.py`
- `vllm/v1/worker/gpu/model_states/interface.py`
- `vllm/v1/worker/gpu/sample/sampler.py`
- `vllm/v1/worker/gpu/sample/states.py`
- `vllm/v1/worker/gpu/sample/logprob.py`
- `vllm/v1/worker/gpu/sample/prompt_logprob.py`
- `vllm/model_executor/layers/logits_processor.py`
- `vllm/v1/outputs.py`
- `vllm/v1/core/sched/scheduler.py`
- `vllm/v1/engine/logprobs.py`
- `vllm/v1/engine/output_processor.py`
- `vllm/logprobs.py`
- `vllm/outputs.py`

本问题关注：模型 forward 产生 hidden states 后，哪些位置会被拿去算 logits；`logits_indices` 如何决定采样位置；`LogitsProcessor` 如何把 hidden states 变成 vocab logits；sample logprobs 和 prompt logprobs 分别在哪里计算、如何穿过 `ModelRunnerOutput / Scheduler / EngineCoreOutputs / OutputProcessor`，最后进入 `RequestOutput / CompletionOutput`。

---

## 1. 一句话回答

不是所有 hidden states 都会算 logits。

vLLM V1 的生成路径是：

```text
GPUModelRunner.prepare_inputs()
  → 计算 logits_indices
  → model forward 得到 hidden_states
  → hidden_states[logits_indices]
  → model_state.compute_sample_logits(...) / model.compute_logits(...)
  → LogitsProcessor + lm_head 得到 logits
  → Sampler 消费 logits 采样 token
  → Sampler 可选计算 sample logprobs
  → PromptLogprobsWorker 可选计算 prompt logprobs
  → ModelRunnerOutput
  → Scheduler.update_from_output()
  → EngineCoreOutput / EngineCoreOutputs.packed_logprobs
  → OutputProcessor / LogprobsProcessor
  → RequestOutput / CompletionOutput
```

所以可以压缩成一句：

```text
logits 是 sampler 的输入；logprobs 是输出附加信息；二者都依赖 logits_indices 和请求的 sampling_params。
```

---

## 2. 先区分三种东西

### 2.1 logits

`logits` 是模型对词表中每个 token 的未归一化分数。

在 vLLM 中：

```text
hidden_states
  → lm_head / logits processor
  → logits: [num_sample_positions, vocab_size]
```

它主要给 sampler 使用。

### 2.2 sample logprobs

`sample logprobs` 是生成 token 位置的 log probability 信息。

用户请求中：

```text
sampling_params.logprobs
```

决定是否返回以及返回多少个 top logprobs。

它对应最终输出里的：

```text
CompletionOutput.logprobs
CompletionOutput.cumulative_logprob
```

### 2.3 prompt logprobs

`prompt_logprobs` 是 prompt token 自身在模型下的 log probability。

用户请求中：

```text
sampling_params.prompt_logprobs
```

决定是否计算。

它对应最终输出里的：

```text
RequestOutput.prompt_logprobs
```

另有一个近亲：

```text
sampling_params.prompt_logprob_token_ids
  → RequestOutput.prompt_token_id_logprobs
```

注意：

```text
prompt_logprobs 不来自生成 token 的 sampled logits；
它是在 prefill hidden states 上额外 compute_logits，
用 prompt 第 i 个位置预测 prompt 第 i+1 个 token。
```

---

## 3. logits_indices 的意义

### 3.1 为什么需要 logits_indices

模型 forward 通常返回本轮所有 scheduled tokens 的 hidden states。

但生成模型并不一定需要对每个 token 都计算 vocab logits。

```text
普通 decode：
  每个 request 通常只需要最后一个 token 的 logits。

chunked prefill：
  部分 prefill token 只是为了填 KV cache，不一定要采样。

spec decode：
  需要 draft token / bonus token 对应的一组 logits。

pooling / embedding：
  可能根本不走 generation logits。

prompt logprobs：
  需要额外对 prompt hidden states 算 logits，但这是单独路径。
```

所以 `logits_indices` 的作用是：

```text
从本轮 hidden_states 中挑出真正需要 compute_logits 的 row。
```

### 3.2 普通非 spec decode 的 logits_indices

`GPUModelRunner.prepare_inputs()` 会调用 `combine_sampled_and_draft_tokens()` 生成 `logits_indices`。

源码符号：

- `GPUModelRunner.prepare_inputs()`
- `combine_sampled_and_draft_tokens()`（`vllm/v1/worker/gpu/input_batch.py`）

非 speculative decoding 时：

```text
logits_indices 取每个 request 本轮最后一个 query token 的 hidden-state row。
```

含义：

```text
query_start_loc 记录每个 request 本轮 query token 的起止位置；
最后一个 query token 的 hidden state 用于预测下一个 token。
```

### 3.3 spec decode 的 logits_indices

如果本轮有 speculative decoding：

```text
use_spec_decode = len(scheduler_output.scheduled_spec_decode_tokens) > 0
```

`combine_sampled_and_draft_tokens()` 会把 logits 行按 draft token / bonus token 位置展开：

```text
input_batch.num_draft_tokens > 0
input_batch.cu_num_logits 描述每个 request 的 logits 行边界
input_batch.expanded_idx_mapping / expanded_local_pos 描述每行属于哪个请求、第几个 token
```

含义：

```text
spec decode 不只是每个 request 取一个最后位置；
它需要为 draft tokens / bonus token 准备多个 logits 位置，
用于验证和采样。
```

---

## 4. hidden states 到 logits 的执行路径

### 4.1 GPUModelRunner 中选 hidden states

`GPUModelRunner.sample()` 中，普通采样路径会执行：

```text
sample_hidden_states = hidden_states[input_batch.logits_indices]
logits = self.model_state.compute_sample_logits(sample_hidden_states)
```

源码符号：

- `GPUModelRunner.sample()`
- `ModelState.compute_sample_logits()`（`vllm/v1/worker/gpu/model_states/interface.py`）

如果是 batch-sharded sampling（`batch_sharder`），会先按 rank 切分 batch，再调用 `compute_logits_local()` 与 `all_to_all_vocab_shards()` 得到完整 vocab logits。

如果是 pipeline parallel 非最后 rank：

```text
非 last PP rank 返回 IntermediateTensors，不算最终 logits。
last PP rank 才计算 logits 并采样。
```

### 4.2 被 mask 的 token ids

`GPUModelRunner.sample()` 在算完 logits 后，会先把 `masked_token_ids` 位置置为 `-inf`，再应用 grammar bitmask。

普通情况下这两步都可能不触发。

---

## 5. model.compute_logits 背后的 LogitsProcessor

`model.compute_logits()` / `model_state.compute_sample_logits()` 最终会走模型的 lm head / logits processor。

核心实现：`vllm/model_executor/layers/logits_processor.py`

### 5.1 LogitsProcessor 的职责

类定义：`LogitsProcessor`。

它做三件事：

```text
1. 用 lm_head 把 hidden states 投影到 vocab logits；
2. 在 TP 下 gather / all-gather vocab 分片；
3. 应用 soft cap / scale，并裁掉 padded vocab。
```

### 5.2 forward 主逻辑

源码符号：`LogitsProcessor.forward()`

```text
if logits_as_input:
  logits = hidden_states
else:
  logits = self._get_logits(hidden_states, lm_head, embedding_bias, skip_gather)

if soft_cap is not None:
  logits = tanh(logits / soft_cap) * soft_cap

if scale != 1.0:
  logits *= scale
```

### 5.3 TP 下 logits 如何 gather

源码符号：`LogitsProcessor._gather_logits()`

```text
if self.use_all_gather:
  logits = tensor_model_parallel_all_gather(logits)
else:
  logits = tensor_model_parallel_gather(logits)
```

含义：

```text
lm_head 通常是 vocab parallel；
每个 TP rank 只算词表 shard 的 logits；
需要 gather 或 all-gather 得到完整 vocab logits。
```

`use_all_gather` 由 `current_platform.use_all_gather()` 决定，例如 TPU / XLA 严格 SPMD 场景可能需要所有 rank 都执行同样操作。

### 5.4 裁掉 vocab padding

源码符号：`LogitsProcessor._get_logits()`

```text
logits = logits[..., : self.org_vocab_size]
```

原因：

```text
vocab parallel / padding 可能让实际 lm_head vocab size 大于原始 vocab size；
最终 logits 只保留原始 vocab。
```

---

## 6. 两类 logits processor 不要混淆

vLLM 里有两个容易混淆的名字。

### 6.1 model executor 层 LogitsProcessor

文件：

```text
vllm/model_executor/layers/logits_processor.py
```

职责：

```text
hidden states → vocab logits
```

### 6.2 sampling 阶段 logits processors

文件：

```text
vllm/v1/worker/gpu/sample/logits_processor/
```

以及实现它的状态对象：

```text
vllm/v1/worker/gpu/sample/logit_bias.py
vllm/v1/worker/gpu/sample/penalties.py
vllm/v1/worker/gpu/sample/bad_words.py
```

职责：

```text
在采样前修改 logits，例如：
  min tokens
  logit bias
  allowed token ids
  bad words
  penalties
  自定义 logits processor
```

注意：

```text
min_p 不在这组 processor 里，它由 SamplingStates.apply_min_p() 直接应用；
guided / structured output mask 也不在这里，它由 StructuredOutputsWorker 在采样前 mask。
```

这些 processor 是 sampler 的一部分，不负责从 hidden states 计算 lm_head logits。

---

## 7. 采样状态里和 logprobs 相关的字段

和 logprobs 直接相关的是 `SamplingStates` 与 `LogprobTokenIdsState`。

### 7.1 SamplingStates.num_logprobs

源码位置：`vllm/v1/worker/gpu/sample/states.py` 中的 `SamplingStates`。

```text
num_logprobs：
  NO_LOGPROBS（-1）表示不返回 logprobs；
  0 表示只返回 sampled token 的 logprob；
  N 表示返回 sampled token + top N logprobs；
  logprobs=-1 时在 add_request() 中展开为 vocab size。
```

### 7.2 LogprobTokenIdsState

源码位置：`vllm/v1/worker/gpu/sample/logprob.py` 中的 `LogprobTokenIdsState`。

```text
num_token_ids：
  每个请求指定了多少个 token id。

token_ids：
  请求指定的 token id 列表，上限 MAX_LOGPROB_TOKEN_IDS。
```

用于 generative scoring 之类场景，避免 materialize full vocab logprobs。

### 7.3 Sampler.get_logprobs_dims

`Sampler.get_logprobs_dims()` 汇总当前 batch：

```text
(num_logprobs, max_per_req_token_ids)
或 None（表示本批没有任何请求需要 logprobs）
```

源码符号：`Sampler.get_logprobs_dims()`。

---

## 8. Sampler 如何计算 sample logprobs

核心文件：`vllm/v1/worker/gpu/sample/sampler.py` 与 `vllm/v1/worker/gpu/sample/logprob.py`。

### 8.1 Sampler.__call__ 的顺序

`Sampler` 类定义在 `vllm/v1/worker/gpu/sample/sampler.py`。

和 logprobs 最相关的是：

```text
1. 先取 logprobs_dims，判断本批是否需要 logprobs；
2. sample() 内部对 logits 应用 processors / temperature / min_p / top-k / top-p；
3. 如果 logprobs_mode 属于 PROCESSED_LOGPROBS_MODES，用 processed_logits 计算 logprobs；
   否则用采样前的原始 logits；
4. compute_topk_scores() 收集 sampled token 和 top-k / 指定 token 的分数。
```

### 8.2 raw logprobs 基于采样前 logits

源码符号：`Sampler.__call__()`

```text
sampled, processed_logits = self.sample(...)

if logprobs_dims is not None:
    if self.logprobs_mode in PROCESSED_LOGPROBS_MODES:
        logits = processed_logits
    logprobs_tensors = compute_topk_scores(logits, ...)
```

`logprobs_mode` 取值来自配置：

```text
raw_logprobs（默认）
processed_logprobs
raw_logits
processed_logits
```

这里有个重要点：

```text
默认 raw_logprobs 用采样前（penalties / temperature / top-k / top-p 之前）的 logits，
不同于使用处理后的采样分布。
```

另外，`raw_logits` / `processed_logits` 模式下返回的是 logits 值本身，而不是 log_softmax 结果。

### 8.3 compute_token_logprobs

源码符号：`compute_token_logprobs()`（`vllm/v1/worker/gpu/sample/logprob.py`）。

```text
按行计算 max 与 logsumexp，只输出 token_ids 指定列的 logprob
```

它由 `_topk_log_softmax_kernel` 实现，不 materialize 完整 `[batch, vocab]` logprobs。

### 8.4 compute_topk_scores

源码符号：`compute_topk_scores()`。

输入：

```text
logits: [num_positions, vocab]
num_logprobs: 每个位置保留多少 top logprobs
sampled_token_ids: 本位置实际采样的 token
```

输出：

```text
LogprobsTensors(
  logprob_token_ids: [num_positions, num_logprobs + 1],
  logprobs: [num_positions, num_logprobs + 1],
  selected_token_ranks: [num_positions],
  cu_num_generated_tokens / cu_num_generated_tokens_tensor,
)
```

实现细节：

```text
logprob_token_ids[0] = sampled token
后续列 = topk 得到的 token
分数 = compute_token_logprobs（logprobs 模式）或 logits.gather（logits 模式）
ranks = _ranks_kernel 统计 vocab 中有多少 token 分数 >= 该 token
```

所以第 0 列有特殊含义：

```text
第 0 列永远是实际 sampled token；
后续列才是 top-k token。
```

这个约定在 engine logprobs processor 中也会用到。

### 8.5 logprob_token_ids 特殊路径

如果请求指定了 `logprob_token_ids`，`compute_topk_scores()` 会走 `max_per_req_token_ids > 0` 分支：

```text
用 _fill_logprob_token_ids_kernel 在 GPU 上拼出 [batch, 1 + max_cols] 的 token_ids 矩阵与有效掩码，
指定了 logprob_token_ids 的请求用它覆盖 top-k 列。
```

源码符号：

- `compute_topk_scores()`
- `_fill_logprob_token_ids_kernel`
- `LogprobTokenIdsState`

作用：

```text
只 gather 指定 token ids 的 logprob，
避免为返回少量特定 token 的分数而处理 full vocab 输出。
```

---

## 9. LogprobsTensors / LogprobsLists / Python Logprob 容器

### 9.1 Worker / Scheduler 之间的 tensor 和 list 容器

定义文件：`vllm/v1/outputs.py`

`LogprobsTensors`：

```text
GPU / CPU tensor 侧容器：
  logprob_token_ids
  logprobs
  selected_token_ranks
  cu_num_generated_tokens
  cu_num_generated_tokens_tensor
```

`LogprobsLists`：

```text
CPU / numpy 侧容器：
  logprob_token_ids
  logprobs
  sampled_token_ranks
  cu_num_generated_tokens
```

为什么有两套？

```text
sampler 先在 GPU 上产生 LogprobsTensors；
ModelRunnerOutput 要跨进程 / 交给 Scheduler，torch.Tensor 序列化贵；
所以 sample logprobs 通常会转成 numpy-backed LogprobsLists。
```

`LogprobsTensors.tolists()` 负责这个转换；`LogprobsTensors.to_cpu_nonblocking()` 用于 async output 的 D2H 拷贝。

### 9.2 最终 RequestOutput 使用的 Python 容器

文件：`vllm/logprobs.py`

核心结构：

```text
Logprob：
  单个 token 的 logprob、rank、decoded_token。

PromptLogprobs：
  prompt 每个位置的 logprobs。

SampleLogprobs：
  生成 token 每个位置的 logprobs。

FlatLogprobs：
  扁平化存储，减少大量 dict/list 对象带来的 GC 开销。
```

`create_prompt_logprobs()` / `create_sample_logprobs()` 根据 `flat_logprobs` 选择 list 或 `FlatLogprobs`。

这里有一个重要约定：

```text
prompt 第一个 token 没有上文，logprob 固定为 None。
```

`append_logprobs_for_next_position()` 同样遵守：

```text
第一个 token id / logprob 是实际 sampled token 或 prompt token，
后面才是 top-k token。
```

---

## 10. prompt_logprobs 如何计算

prompt logprobs 不是 sampler 的普通 sample logprobs。

它在 `PromptLogprobsWorker` 中有专门路径：

```text
PromptLogprobsWorker.compute_prompt_logprobs(logits_fn, hidden_states, input_batch, all_token_ids, num_computed_tokens, prompt_lens)
```

源码位置：`vllm/v1/worker/gpu/sample/prompt_logprob.py`。

另有一条固定 token id 打分的路径：

```text
PromptLogprobsWorker.compute_prompt_token_id_logprobs(...)
```

### 10.1 什么时候计算

函数开头先看：

```text
self.uses_prompt_logprobs
```

如果当前 batch 没有请求需要 prompt logprobs，直接返回 `{}`。

`self.uses_prompt_logprobs` 来自新请求的：

```text
sampling_params.prompt_logprobs is not None
```

同时 `prompt_logprob_start` 会被记录，用于跳过前若干位置。

### 10.2 chunked prefill 下如何处理

prompt logprobs 可能跨多个 prefill chunk 逐步计算。

worker 会在 request 上维护：

```text
self.in_progress_prompt_logprobs[req_id]
```

当前 chunk 只填当前 chunk 对应 slice；如果 prompt 还没有结束（`is_prompt_chunked`），先把本 chunk 的 `LogprobsTensors` 追加进列表，暂不返回。

### 10.3 用哪个 hidden state 预测哪个 prompt token

核心逻辑：

```text
prompt_logprobs_token_ids = get_prompt_logprobs_token_ids(...)
prompt_token_ids, prompt_logprobs, prompt_ranks =
  compute_prompt_logprobs_with_chunking(prompt_logprobs_token_ids,
                                        hidden_states[: input_batch.num_tokens],
                                        logits_fn,
                                        max_num_prompt_logprobs,
                                        self.logprobs_mode)
```

含义：

```text
prompt 位置 i 的 hidden state 用来预测 prompt 位置 i+1 的 token；
所以 target token 是 shifted prompt token（kernel 中 target_pos = num_computed_tokens + 1 + block）。
```

这也是为什么最终 prompt 第一个 token 的 logprob 是 None。

`compute_prompt_logprobs_with_chunking()` 会分块调用 `logits_fn`，避免一次 materialize 完整 prompt logits；每块内部再调用 `compute_topk_scores()`。

### 10.4 prompt logprobs 如何返回

某个 request 完成 prefill 时：

```text
logprobs = LogprobsTensors.cat(prompt_logprobs_list)
prompt_logprobs_dict[req_id] = logprobs
```

返回 `dict[str, LogprobsTensors]`，由 `GPUModelRunner.sample_tokens()` 放进 `ModelRunnerOutput.prompt_logprobs_dict`。

---

## 11. ModelRunnerOutput 中如何承载 logprobs

源码位置：`vllm/v1/outputs.py` 中的 `ModelRunnerOutput`。

相关字段：

```text
sampled_token_ids：
  本轮每个 request 生成的 token ids。

logprobs：
  sample logprobs，类型是 LogprobsLists | None。

prompt_logprobs_dict：
  req_id -> LogprobsTensors | None。

prompt_token_id_logprobs_dict：
  req_id -> 固定 token id 的 prompt 打分张量。

num_nans_in_logits：
  req_id -> logits 中 NaN 数量，用于诊断。
```

为什么 sample logprobs 是 `LogprobsLists`，prompt logprobs 还是 `LogprobsTensors`？

```text
sample logprobs 是按本轮 generated tokens 的 batch 输出，通常在 worker 的 AsyncOutput 中转成 numpy/list 形式给 scheduler 切片。

prompt logprobs 是按 req_id 存放的完整 prompt tensor，可能跨 chunk 累积，完成 prefill 后按 request 交给 scheduler。
```

---

## 12. Scheduler 如何把 batch 级 logprobs 拆回 request

`EngineCore.step()` 会执行：

```text
scheduler.update_from_output(scheduler_output, model_output)
```

源码符号：`EngineCore.step()`。

Scheduler 中处理 logprobs 的关键入口：`Scheduler.update_from_output()`。

### 12.1 取 batch 级输出

Scheduler 从 `ModelRunnerOutput` 取：

```text
sampled_token_ids
logprobs
prompt_logprobs_dict
prompt_token_id_logprobs_dict
```

### 12.2 sample logprobs 按 request 收集行区间

如果请求需要 logprobs：

```text
request.sampling_params.num_logprobs is not None
and model_runner_output.logprobs is not None
```

则记录：

```text
num_logprob_positions = len(new_token_ids)
logprob_rows[client_index].append((len(client_outputs), req_index, num_logprob_positions))
```

这里 `len(new_token_ids)` 很重要：

```text
spec decode / jump decoding 下一个 request 本轮可能产生多个 token；
不同 request 新增 token 数也可能不同；
所以 LogprobsLists 支持 cu_num_generated_tokens 来定位每个 request 的 slice。
```

### 12.3 打包成 EngineCoreOutputs.packed_logprobs

```text
client_eco.packed_logprobs = logprobs.gather_requests(rows, len(client_eco.outputs))
```

`gather_requests()` 定义在 `vllm/v1/outputs.py` 的 `LogprobsLists` 上：把指定请求的行按输出顺序拼接成一个 batch，并记录每个输出第一行的位置。

### 12.4 prompt logprobs 按 req_id 取

```text
prompt_logprobs_tensors = prompt_logprobs_dict.get(req_id)
prompt_token_id_logprobs = prompt_token_id_logprobs_dict.get(req_id)
```

然后写入 `EngineCoreOutput.new_prompt_logprobs_tensors` 与 `EngineCoreOutput.prompt_token_id_logprobs`。

至此，logprobs 从 worker batch 输出拆回了 request 粒度（sample logprobs 则以 client 级 batch 形式随 `EngineCoreOutputs` 传递）。

---

## 13. OutputProcessor / LogprobsProcessor 如何形成最终输出

### 13.1 OutputProcessor 调用 LogprobsProcessor

`OutputProcessor.process_outputs()` 中：

```text
req_state.logprobs_processor.update_from_output(
    engine_core_output, packed_logprobs, output_idx
)
```

`output_idx` 是当前 `EngineCoreOutput` 在该 client 输出列表中的下标，对应 `packed_logprobs` 里的行区间。

之后才创建 RequestOutput。

### 13.2 LogprobsProcessor 初始化

`LogprobsProcessor.from_new_request()` 根据：

```text
sampling_params.num_logprobs
sampling_params.prompt_logprobs
sampling_params.prompt_logprob_start
sampling_params.flat_logprobs
sampling_params._detokenize_logprobs
```

创建：

```text
self.logprobs
self.prompt_logprobs
self.cumulative_logprob
```

源码符号：`LogprobsProcessor.from_new_request()`（`vllm/v1/engine/logprobs.py`）。

### 13.3 更新 sample logprobs

源码符号：`LogprobsProcessor._update_sample_logprobs()`。

它会：

```text
1. 用 packed_logprobs.slice_request(output_idx) 取出本请求的行。
2. 如果行数多于 new_token_ids（stop string 截断），再截断到 num_tokens。
3. 第 0 列视为 sampled token logprob，累加到 cumulative_logprob。
4. 调 _append_rows() 追加到 request 的 logprobs 容器。
5. 如有 tokenizer，顺便把 token ids 转 decoded_token，并修正 UTF-8 边界。
```

### 13.4 更新 prompt logprobs

源码符号：`LogprobsProcessor._update_prompt_logprobs()`。

它会：

```text
1. 把 LogprobsTensors 转成 numpy。
2. 按 num_prompt_logprobs 截断宽度。
3. 调 _append_rows() 写入 prompt_logprobs。
4. 处理 tokenizer decoded token 和 UTF-8 修正。
```

`prompt_logprob_token_ids` 的打分结果则在 `update_from_output()` 中直接保存为 `prompt_token_id_logprobs`。

### 13.5 update_from_output 总入口

源码符号：`LogprobsProcessor.update_from_output()`。

```text
if packed_logprobs is not None and self.num_logprobs is not None:
  sample_logprobs = packed_logprobs.slice_request(output_idx)
  self._update_sample_logprobs(sample_logprobs)

if output.new_prompt_logprobs_tensors is not None:
  self._update_prompt_logprobs(output.new_prompt_logprobs_tensors)

if output.prompt_token_id_logprobs is not None:
  self.prompt_token_id_logprobs = output.prompt_token_id_logprobs.numpy()
```

---

## 14. RequestOutput / CompletionOutput 如何带上 logprobs

### 14.1 CompletionOutput

定义：`vllm/outputs.py` 中的 `CompletionOutput`。

字段：

```text
cumulative_logprob
logprobs
```

`RequestState._new_completion_output()` 构造它：

```text
logprobs = self.logprobs_processor.logprobs
if delta and logprobs:
  num_new_tokens = len(token_ids)
  # 只保留末尾 num_new_tokens 项；num_new_tokens 为 0 时不保留任何项

CompletionOutput(
  token_ids=token_ids,
  logprobs=logprobs,
  cumulative_logprob=self.logprobs_processor.cumulative_logprob,
  ...
)
```

源码符号：

- `RequestState._new_completion_output()`（`vllm/v1/engine/output_processor.py`）

### 14.2 RequestOutput

定义：`vllm/outputs.py` 中的 `RequestOutput`。

字段：

```text
prompt_logprobs
prompt_token_id_logprobs
outputs: list[CompletionOutput]
```

`RequestState._new_request_output()` 构造它：

```text
if output_kind == DELTA:
  prompt_logprobs = self.logprobs_processor.pop_prompt_logprobs()
  prompt_token_id_logprobs = self.logprobs_processor.pop_prompt_token_id_logprobs()
else:
  prompt_logprobs = self.logprobs_processor.prompt_logprobs
  prompt_token_id_logprobs = self.logprobs_processor.prompt_token_id_logprobs

RequestOutput(prompt_logprobs=prompt_logprobs, outputs=...)
```

源码符号：`RequestState._new_request_output()`。

### 14.3 DELTA 模式下 prompt_logprobs 只输出一次

源码符号：`LogprobsProcessor.pop_prompt_logprobs()`、`LogprobsProcessor.pop_prompt_token_id_logprobs()`。

源码注释说明：

```text
DELTA 语义下，prompt logprobs 在 prefill 结束时一次性返回，
返回后 LogprobsProcessor 会忘记它们。
```

---

## 15. 容易混淆点

### 15.1 logits 不是最终输出

```text
logits 是 sampler 输入；
一般不会直接出现在 RequestOutput 中。
```

用户看到的是：

```text
token_ids
text
logprobs
prompt_logprobs
cumulative_logprob
```

### 15.2 logprobs 不是 sampler 必须字段

如果：

```text
sampling_params.logprobs is None
sampling_params.logprob_token_ids is None
```

`Sampler.get_logprobs_dims()` 返回 `None`，sampler 不计算 logprobs。

### 15.3 prompt_logprobs 和 sample logprobs 位置不同

```text
sample logprobs：
  生成 token 位置，来自 sampler 对 logits 的处理。

prompt_logprobs：
  prompt token 位置，来自 prefill hidden states 额外 compute_logits。
```

### 15.4 第 0 列不是 top-1，而是实际 token

`compute_topk_scores()` 返回时：

```text
第 0 列：实际 sampled token 或 prompt target token；
后续列：top-k token。
```

如果实际 token 正好在 top-k 里，最终 Python dict 会自然去重。

### 15.5 raw logprobs 默认基于采样前 logits

默认 `logprobs_mode="raw_logprobs"`，在 penalties / temperature / top-p/top-k 前取 logits。

这和“采样使用的处理后概率分布”不是一回事；需要后者时应设置 `processed_logprobs`。

### 15.6 spec decode 下每个 request 可能有多个 logprobs 位置

spec decode 可能一次接受多个 token。

因此：

```text
ModelRunnerOutput.sampled_token_ids 是 list[list[int]]；
LogprobsLists 支持 cu_num_generated_tokens；
Scheduler 用 gather_requests() 按输出顺序打包，LogprobsProcessor 用 slice_request(output_idx) 取行。
```

---

## 16. 最小源码阅读路线

```text
1. vllm/v1/worker/gpu/model_runner.py
   看 prepare_inputs() / sample() 如何生成 logits_indices、计算 logits。

2. vllm/v1/worker/gpu/input_batch.py
   看 combine_sampled_and_draft_tokens() 如何生成 logits_indices。

3. vllm/model_executor/layers/logits_processor.py
   看 hidden_states 如何通过 lm_head、TP gather、soft cap / scale 变成 logits。

4. vllm/v1/worker/gpu/sample/states.py 与 logprob.py
   看 num_logprobs、LogprobTokenIdsState、compute_topk_scores。

5. vllm/v1/worker/gpu/sample/sampler.py
   看 logprobs_mode 与 compute_topk_scores 的接入。

6. vllm/v1/outputs.py
   看 LogprobsTensors / LogprobsLists / ModelRunnerOutput。

7. vllm/v1/worker/gpu/sample/prompt_logprob.py
   看 prompt_logprobs 如何额外计算与分 chunk 合并。

8. vllm/v1/core/sched/scheduler.py
   看 Scheduler 如何把 batch logprobs 打包进 EngineCoreOutputs。

9. vllm/v1/engine/logprobs.py
   看 LogprobsProcessor 如何累计 sample / prompt logprobs。

10. vllm/v1/engine/output_processor.py
    看 RequestOutput / CompletionOutput 如何组装。

11. vllm/logprobs.py 和 vllm/outputs.py
    看最终用户可见的数据结构。
```

---

## 17. 一句话总结

```text
logits_indices 决定哪些 hidden states 会进入 lm_head；
LogitsProcessor 负责 hidden states → vocab logits；
Sampler 负责 token 采样和 sample logprobs；
prompt_logprobs 是 prefill hidden states 的额外评分路径；
Scheduler 把 batch 级 logprobs 打包进 EngineCoreOutputs；
LogprobsProcessor 把 tensor/numpy 结果变成最终 RequestOutput / CompletionOutput 中的 Python logprobs。
```
