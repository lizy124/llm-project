# 08. sample_tokens() 如何生成 ModelRunnerOutput？

源码位置：

- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/sample/sampler.py`
- `vllm/v1/worker/gpu/sample/output.py`
- `vllm/v1/worker/gpu/sample/logprob.py`
- `vllm/v1/worker/gpu/sample/prompt_logprob.py`
- `vllm/v1/worker/gpu/structured_outputs.py`
- `vllm/v1/worker/gpu/async_utils.py`
- `vllm/v1/outputs.py`

本问题关注：`execute_model()` 已经完成 forward 后，`sample_tokens()` 如何把 hidden states 变成真正的 sampled token、logprobs、prompt logprobs、KV connector output、EC connector output，并最终构造 `ModelRunnerOutput`。同时也要解释异步输出包装 `AsyncOutput` 如何把 GPU 张量复制到 CPU 并返回最终结果。

---

## 1. 一句话回答

`sample_tokens()` 是采样链路的收尾阶段：

```text
hidden_states
  → sample()
  → logits_indices → compute_sample_logits()
  → apply_grammar_bitmask()
  → Sampler / RejectionSampler
  → prompt logprobs
  → ModelRunnerOutput
  → AsyncOutput
  → add_kv_checksums()
```

如果是 generation 模型，通常流程是：

```text
execute_model()
  → forward + 保存 ExecuteModelState
  → return None

sample_tokens(grammar_output)
  → 解包 ExecuteModelState
  → sample()：截取 logits、grammar bitmask、采样
  → prompt logprobs
  → 构造 ModelRunnerOutput
  → 包装成 AsyncOutput
  → 收集 KV connector 输出
  → 更新请求状态
  → spec decode 生成 draft tokens
  → 返回异步输出
```

所以可以记成：

```text
execute_model 负责“跑出 hidden states”；
sample_tokens 负责“把 hidden states 变成输出”。
```

---

## 2. 采样主链路

GPUModelRunner 中的主链路在：

```python
def sample_tokens(
    self, grammar_output: GrammarOutput | None
) -> AsyncModelRunnerOutput | ModelRunnerOutput | None:
```

位置：`GPUModelRunner.sample_tokens`

核心步骤：

```text
1. 若 self.execute_model_state 为 None，说明上一次 execute_model 失败，直接返回 None；
2. 解包 self.execute_model_state 并清空它；
3. 非最后 PP rank：接收最后 rank 广播的 sampled tokens、更新 num_computed_tokens，
   返回只带 KV connector / EC connector 输出的 ModelRunnerOutput；
4. 最后 PP rank：调用 self.sample(hidden_states, input_batch, grammar_output)；
5. PP 场景把 sampled_token_ids / num_sampled / num_rejected 广播给非最后 rank；
6. PromptLogprobsWorker 计算 prompt_logprobs_dict 和 prompt_token_id_logprobs_dict；
7. 构造 ModelRunnerOutput；
8. 构造 AsyncOutput，启动 sampled tokens / logprobs 等的异步 D2H 拷贝；
9. kv_connector.post_forward() 收集 KV transfer 结果；
10. postprocess_sampled() 更新 num_computed_tokens、last_sampled_tokens、all_token_ids 等；
11. speculator.propose() 生成 draft tokens，写入 req_states.draft_tokens；
12. draft_tokens_handler.set_draft_tokens()，必要时 PP 广播 draft；
13. defer finalize 的 KV connector 在 drafter 之后 finalize_step()；
14. add_kv_checksums() 后返回。
```

对应源码：`GPUModelRunner.sample_tokens`

---

## 3. sample_tokens 的输入来自哪里

`sample_tokens()` 的输入不是 raw logits，而是 `execute_model()` 暂存的 `ExecuteModelState`。

`ExecuteModelState` 包含：

```text
input_batch
attn_metadata
slot_mappings_by_layer
hidden_states
aux_hidden_states
dp_sync_state
finished_req_ids
ec_connector_output
cudagraph_stats
num_spec_tokens_to_schedule
```

位置：`ExecuteModelState`（`vllm/v1/worker/gpu/model_runner.py`）

### 3.1 为什么要先暂存

因为生成型输出不是单纯“跑完 forward 就结束”，而是还要进行：

```text
logits 投影
grammar bitmask
Sampler / rejection sampling
logprobs 收集
prompt logprobs 计算
speculative decoding
请求状态更新
```

所以 forward 和 sampling 被拆成两个阶段。

### 3.2 如果 execute_model 失败

如果 `self.execute_model_state is None`，说明上一次 `execute_model()` 没有成功完成：

```python
if self.execute_model_state is None:
    # The prior execute_model call must have failed.
    return None
```

位置：`GPUModelRunner.sample_tokens`

这时不返回任何输出；EngineCore 侧会把 `None` 视为原 `execute_model()` 失败。

---

## 4. grammar / structured output 如何参与采样

`sample()` 在算完 logits 后、采样前处理结构化输出约束：

```python
if grammar_output is not None and logits.shape[0] > 0:
    # Apply grammar bitmask to the logits in-place.
    assert self.structured_outputs_worker is not None
    self.structured_outputs_worker.apply_grammar_bitmask(
        logits,
        input_batch,
        grammar_output.structured_output_request_ids,
        grammar_output.grammar_bitmask,
    )
```

位置：`GPUModelRunner.sample`、`StructuredOutputsWorker.apply_grammar_bitmask`

### 4.1 grammar_output 是什么

`grammar_output` 是 Scheduler 生成的 grammar bitmask，EngineCore 在发起 `execute_model` 之后、等待结果并调用采样之前取得：

```python
future = self.model_executor.execute_model(scheduler_output, non_block=True)
grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)
...
model_output = self._wait_for_output(future)
if model_output is None:
    model_output = self.model_executor.sample_tokens(grammar_output)
```

位置：`EngineCore.step`（`vllm/v1/engine/core.py`）、`Scheduler.get_grammar_bitmask`

它告诉采样器：

```text
当前哪些 token 允许采样，哪些 token 必须屏蔽。
```

### 4.2 为什么不是后处理

结构化输出不是采样后再修正，而是在采样前通过 bitmask 限制 logits：

```text
apply_grammar_bitmask()
  → 把不允许的 token logits 置为 -inf
  → Sampler
```

这样采样结果从一开始就满足结构约束。

### 4.3 与 Scheduler 的关系

Scheduler 负责：

```text
- 判断请求是否处于 grammar 等待状态；
- 生成本轮 grammar bitmask；
- 把它交给 EngineCore；
- EngineCore 传给 sample_tokens。
```

Worker / ModelRunner 只负责按 bitmask 执行。

---

## 5. sample() 是什么

采样核心封装在：

```python
def sample(
    self,
    hidden_states: torch.Tensor,
    input_batch: InputBatch,
    grammar_output: GrammarOutput | None,
) -> tuple[SamplerOutput, torch.Tensor, torch.Tensor]:
```

位置：`GPUModelRunner.sample`

它负责：

```text
1. 用 input_batch.logits_indices 截取 hidden states；
2. 调用 model_state.compute_sample_logits() 得到 logits；
3. 应用 masked token / grammar bitmask；
4. 没有 draft token 时交给 Sampler，否则交给 RejectionSampler；
5. 返回 SamplerOutput 以及 num_sampled / num_rejected。
```

batch-sharded sampling 开启时，先按 rank 归属重排 hidden states，用 `compute_logits_local()` 算局部词表 logits，再 all-to-all 拼成完整词表。

---

## 6. Sampler 具体做了什么

`Sampler` 定义在：`vllm/v1/worker/gpu/sample/sampler.py`

### 6.1 入口

```python
def __call__(
    self,
    logits: torch.Tensor,
    input_batch: InputBatch,
) -> SamplerOutput:
```

位置：`Sampler.__call__`

流程：

```text
1. 取 expanded_idx_mapping / idx_mapping / cu_num_logits / positions / input_ids；
2. 可选计算 num_nans（get_num_nans）；
3. 通过 get_logprobs_dims() 判断是否需要 logprobs；
4. 调 self.sample() 得到 sampled token 和 processed logits；
5. 可选应用 trace replay；
6. 需要 logprobs 时用 compute_topk_scores() 收集；
7. 用 get_num_sampled_and_rejected() 计算 num_sampled / num_rejected；
8. 需要 sampling mask 时生成 SamplingMaskTensors；
9. 返回 SamplerOutput。
```

### 6.2 logits processors 和 penalties

`apply_sampling_params()` 依次应用：

```text
logit_bias（LogitBiasState）
penalties（PenaltiesState）
bad_words（BadWordsState）
custom logits processors
thinking budget（按 reasoning 配置强制输出思考结束标记）
temperature
min_p
top_k / top_p
```

注意顺序：bias 是加法、penalties 是缩放，两者不可交换；forcing 放在最后，避免被后续步骤覆盖。

位置：`Sampler.apply_sampling_params`

### 6.3 采样 token

```python
return self._sample_random(
    processed_logits,
    expanded_idx_mapping,
    idx_mapping_np,
    pos,
    top_k,
    top_p,
    use_fused_sampler,
)
```

位置：`Sampler.sample`、`Sampler._sample_random`

如果 FlashInfer / XPU 融合采样器可用且批次中没有 greedy、显式 seed、post-processed logprobs 需求，则走融合采样；否则先用 `apply_top_k_top_p()` 再走 `gumbel_sample()`。

### 6.4 收集 logprobs

Sampler 支持两种 logprobs 需求：

```text
- num_logprobs：取 top-k logprobs；
- logprob_token_ids：只取指定 token 的 logprobs。
```

需要时调用：

```python
logprobs_tensors = compute_topk_scores(
    logits,
    num_logprobs,
    sampled,
    cu_num_logits,
    logprob_token_ids_state=self.logprob_token_ids_state,
    expanded_idx_mapping=input_batch.expanded_idx_mapping,
    max_per_req_token_ids=max_per_req_token_ids,
    logits_mode=self.logprobs_mode in ("raw_logits", "processed_logits"),
)
```

位置：`Sampler.__call__`、`compute_topk_scores`（`vllm/v1/worker/gpu/sample/logprob.py`）

---

## 7. sample_tokens 里的采样输出结构

`SamplerOutput`（`vllm/v1/worker/gpu/sample/output.py`）是 GPU 侧张量输出：

```python
@dataclass(slots=True)
class SamplerOutput:
    sampled_token_ids: torch.Tensor
    logprobs_tensors: LogprobsTensors | None
    num_nans: torch.Tensor | None
    num_sampled: torch.Tensor
    num_rejected: torch.Tensor
    sampling_mask_tensors: SamplingMaskTensors | None = None
```

其中：

```text
sampled_token_ids：[num_reqs, 1]（rejection sampling 下按 draft 宽度扩展）；
num_sampled / num_rejected：每个请求实际采样 / 拒绝的 token 数；
num_nans：logits 中 NaN 数量，按需统计；
sampling_mask_tensors：仅 return_sampling_mask 开启时生成。
```

位置：`vllm/v1/worker/gpu/sample/output.py`

而 `sample_tokens()` 里最终要产出的是：

```text
ModelRunnerOutput
```

它是用户可见输出之前的内部输出结构，定义在：`vllm/v1/outputs.py`。

---

## 8. 采样后为什么还要更新状态

采样后立即调用：

```python
self.postprocess_sampled(
    input_batch.idx_mapping,
    sampler_output.sampled_token_ids,
    num_sampled,
    num_rejected,
    input_batch.query_start_loc,
)
```

位置：`GPUModelRunner.sample_tokens`

`postprocess_sampled()` 内部调用 `post_update()` 与 `model_state.postprocess_state()`，更新：

```text
num_computed_tokens
last_sampled_tokens
all_token_ids / total_len
penalty 用的 output_bin_counts
spec decode 的 draft tokens
mamba 等模型特定状态
```

该步骤不直接生成输出，但会影响下一轮 batch 和 token 状态。

---

## 9. Speculative decoding 在 sample 阶段怎么走

`sample_tokens()` 里有一整段 speculative decoding 逻辑。

### 9.1 采样后先更新目标模型状态

最后 PP rank 先 `sample()`（有 draft 时走 `RejectionSampler`），再 `postprocess_sampled()`，然后才运行 drafter。这样 drafter 看到的 `num_computed_tokens` / `last_sampled_tokens` 已是本步验证后的值。

### 9.2 生成 draft tokens

```python
if self.speculator is not None:
    ...
    if isinstance(self.speculator, DraftModelSpeculator):
        self.speculator.prepare_propose(
            input_batch, num_sampled, num_rejected, self.sampler
        )
    spec_hidden_states = get_drafter_hidden_states(
        self.model, draft_hidden_states
    )
    with self.draft_context():
        draft_tokens = self.speculator.propose(
            input_batch,
            attn_metadata,
            slot_mappings_by_layer,
            spec_hidden_states,
            aux_hidden_states,
            num_sampled,
            num_rejected,
            self.req_states.last_sampled_tokens,
            self.req_states.next_prefill_tokens,
            ...
            num_speculative_tokens=num_spec_tokens,
            dp_sync_state=dp_sync_state,
            mm_inputs=mm_inputs,
        )
```

位置：`GPUModelRunner.sample_tokens`

核心目标是：

```text
生成下一轮 draft tokens；
按本轮允许的 num_spec_tokens 截断，未使用的槽位填 -1；
写入 req_states.draft_tokens，供下一轮 prepare_inputs() 使用。
```

`num_spec_tokens` 来自 `ExecuteModelState.num_spec_tokens_to_schedule`；`execute_model()` 已经把 `skip_drafts` 折算成 0：

```python
num_spec_tokens_to_schedule=(
    0 if skip_drafts else scheduler_output.num_spec_tokens_to_schedule
)
```

位置：`GPUModelRunner.execute_model`

### 9.3 draft tokens 如何交给 Scheduler

```python
if self.num_speculative_steps > 0:
    draft_tokens = self.req_states.draft_tokens[input_batch.idx_mapping]
    self.draft_tokens_handler.set_draft_tokens(
        input_batch, draft_tokens[:, :num_spec_tokens]
    )
```

位置：`GPUModelRunner.sample_tokens`、`DraftTokensHandler.set_draft_tokens`

Scheduler 取 draft tokens 时，Executor 经 `GPUWorker.take_draft_token_ids()` → `GPUModelRunner.take_draft_token_ids()` 取得 `DraftTokenIds`。`DraftTokensHandler` 只在 batch 含 structured output 请求时才把 draft token ids 异步拷到 CPU，否则只记录 draft 宽度。

位置：`vllm/v1/worker/gpu/spec_decode/utils.py`

### 9.4 为什么 spec decode 需要延迟 KV finalize

有 speculator 时，drafter 也可能写 KV cache，所以目标模型这一步的 KV connector 收尾要延后：

```text
defer_kv_finalize = self.speculator is not None
post_forward(..., defer_finalize=True)  → 只收集 transfer 结果，不 wait_for_save
drafter 跑完
finalize_step() → wait_for_save() + clear_connector_metadata()
```

没有 speculator 时，`post_forward()` 内部直接完成 `wait_for_save()` 和 `clear_connector_metadata()`。

---

## 10. 状态更新与异步输出的交接

采样结果到结构化输出对象之间由三块逻辑衔接：

```text
1. AsyncOutput 构造：把 GPU 张量异步拷到 host；
2. postprocess_sampled()：更新 GPU / CPU 请求状态；
3. AsyncOutput.get_output()：拼接为最终 ModelRunnerOutput。
```

### 10.1 AsyncOutput 构造

```python
async_output = AsyncOutput(
    model_runner_output=model_runner_output,
    sampler_output=sampler_output,
    num_sampled_tokens=num_sampled,
    main_stream=self.main_stream,
    copy_stream=self.output_copy_stream,
    check_ep_fault=self.check_ep_fault,
    pending_aux_output=pending_aux_output,
    num_drafted_tokens_per_req=num_drafted_tokens_per_req,
    num_verified_tokens_per_req=num_verified_tokens_per_req,
    take_kv_transfer_results=self.kv_connector.transfer_results_taker(),
)
```

位置：`GPUModelRunner.sample_tokens`

`AsyncOutput.__init__` 会在独立 copy stream 上启动：

```text
sampled_token_ids
logprobs_tensors
num_nans
num_sampled_tokens
num_drafted / num_verified tokens
sampling_mask_tensors
prompt_logprobs_dict
prompt_token_id_logprobs_dict
aux output
EP all2all fault 标志
```

的 D2H 拷贝，并用 `copy_event` 标记完成。

### 10.2 get_output() 做什么

```text
1. 等待 copy_event；
2. 可选追加轮询期间完成的 KV transfer 结果；
3. sampled_token_ids 转 list[list[int]]，按 num_sampled 截断；
4. 回填 num_drafted_tokens_per_req / num_verified_tokens_per_req；
5. 回填 sampling_masks（SamplingMaskLists）；
6. num_nans 转成 req_id → 数量；
7. logprobs_tensors 转成 LogprobsLists；
8. 回填 prompt logprobs 字典；
9. pending_aux_output 产出 aux_output_connector_output / aux_dropped_objects；
10. 若检测到 EP all2all fault，抛出 RuntimeError。
```

位置：`AsyncOutput.get_output`（`vllm/v1/worker/gpu/async_utils.py`）

`num_drafted_tokens_per_req` / `num_verified_tokens_per_req` 在目标模型 forward 之后、drafter 覆写 draft 之前计算：

```python
num_drafted_tokens_per_req, num_verified_tokens_per_req = (
    self._get_num_drafted_and_verified(input_batch)
)
```

位置：`GPUModelRunner._get_num_drafted_and_verified`

---

## 11. prompt logprobs 是怎么来的

`ModelRunnerOutput` 里有：

```python
prompt_logprobs_dict: dict[str, LogprobsTensors | None]
prompt_token_id_logprobs_dict: dict[str, torch.Tensor]
```

在最后 PP rank 的 `sample_tokens()` 中由 `PromptLogprobsWorker` 计算：

```python
prompt_logprobs_dict = self.prompt_logprobs_worker.compute_prompt_logprobs(
    self.model.compute_logits,
    hidden_states,
    input_batch,
    self.req_states.all_token_ids.gpu,
    self.req_states.num_computed_tokens.gpu,
    self.req_states.prompt_len.np,
)
prompt_token_id_logprobs_dict = (
    self.prompt_logprobs_worker.compute_prompt_token_id_logprobs(
        self.model.compute_logits,
        hidden_states,
        input_batch,
        self.req_states.prompt_len.np,
    )
)
```

位置：`GPUModelRunner.sample_tokens`、`PromptLogprobsWorker`

这里要区分三类 logprobs：

```text
生成 token 的 logprobs：
  由 Sampler 在采样 logits 上收集，随后 AsyncOutput 转成 LogprobsLists。

prompt_logprobs：
  在 PromptLogprobsWorker 中对 prompt hidden states 重新调用 model.compute_logits()，
  分块计算后组织成 CPU 侧 LogprobsTensors。

prompt_logprob_token_ids：
  对用户指定的 prompt token id 只取这些 token 的 logprobs，
  同样通过 model.compute_logits() 计算，再 gather 指定 id。
```

`SamplingStates` 记录每个请求的 `num_logprobs`（-1 表示不需要）；`LogprobTokenIdsState` 记录每个请求要额外收集的 token id。

位置：`SamplingStates.add_request`、`LogprobTokenIdsState`（`vllm/v1/worker/gpu/sample/logprob.py`）

---

## 12. ModelRunnerOutput 的字段含义

定义在：`vllm/v1/outputs.py`，`ModelRunnerOutput`

### 12.1 req_ids

```python
req_ids: list[str]
```

表示这一批输出对应哪些请求，顺序与本轮 `InputBatch.req_ids` 一致。`ModelRunnerOutput` 不含 `req_id_to_index` 字段；每个请求在 batch 里的位置由 `InputBatch.idx_mapping` 表达。

### 12.2 sampled_token_ids

```python
sampled_token_ids: list[list[int]]
```

表示每个请求在当前 step 生成的 token ids。注释说明这里可能不是固定每个请求 1 个 token，因为 speculative / jump decoding 下每个请求生成 token 数可以不同。

### 12.3 logprobs

```python
logprobs: LogprobsLists | None
```

这是最终的生成 token logprobs 结果。

`LogprobsLists` 包含：

```text
logprob_token_ids
logprobs
sampled_token_ranks
cu_num_generated_tokens
```

### 12.4 prompt_logprobs_dict / prompt_token_id_logprobs_dict

```python
prompt_logprobs_dict: dict[str, LogprobsTensors | None]
prompt_token_id_logprobs_dict: dict[str, torch.Tensor]
```

前者表示每个请求的 prompt token logprobs，或 None；后者表示用户指定 prompt token id 的打分结果。

### 12.5 pooler_output

```python
pooler_output: list[torch.Tensor | None] | None
```

这是 pooling 模型用的字段；生成模型一般不用。

### 12.6 kv_connector_output / ec_connector_output

```python
kv_connector_output: KVConnectorOutput | None
ec_connector_output: ECConnectorOutput | None
```

分别表示 KV transfer / connector 的回传信息，以及 encoder cache / multimodal connector 的输出。

### 12.7 num_nans_in_logits

```python
num_nans_in_logits: dict[str, int] | None
```

用于记录 logits 中 NaN 数量，方便诊断；仅在开启统计时填充。

### 12.8 cudagraph_stats

```python
cudagraph_stats: CUDAGraphStat | None
```

记录本 step 的 CUDA graph 执行统计。

### 12.9 num_drafted_tokens_per_req / num_verified_tokens_per_req

```python
num_drafted_tokens_per_req: list[int] | None
num_verified_tokens_per_req: list[int] | None
```

按 `req_ids` 顺序记录本步 drafter 产出的 draft token 数，以及真正进入 target forward 验证的 draft token 数；没有 draft 的 step 为 None。

### 12.10 sampling_masks

```python
sampling_masks: SamplingMaskLists | None
```

`return_sampling_mask` 关闭时为 None；开启时按 CSR（`token_ids` + `offsets`）表示每个采样位置允许的 token 集合，支持一个请求多个位置。

### 12.11 iteration_records

```python
iteration_records: list[SchedulerIterationDetails]
```

记录 GPU 计时已经完成的迭代；由 Worker 的 `finish_iteration_timing` 装饰器填充，而不是采样逻辑直接写入。

### 12.12 aux_output_connector_output / aux_dropped_objects

```python
aux_output_connector_output: dict[str, AuxRequestOutput] | None
aux_dropped_objects: list[str] | None
```

AuxOutput connector 相关输出；未启用时为 None。

`ModelRunnerOutput` 不含 `routed_experts` 字段；MoE 路由数据不随输出回传。

---

## 13. 异步输出包装

`sample_tokens()` 最后不会直接返回 `ModelRunnerOutput`，而是返回 `AsyncOutput`（或包了 KV checksum 的 `AsyncKVChecksumOutput`）：

```python
return self.kv_connector.add_kv_checksums(async_output)
```

位置：`GPUModelRunner.sample_tokens`

### 13.1 为什么需要包装

因为异步场景下：

```text
GPU tensor 的 D2H copy 可以和下一步 compute 重叠；
不能等所有拷贝完再继续调度。
```

所以先返回一个异步包装对象，真正的 CPU 结果由 `get_output()` 取出。

### 13.2 AsyncOutput 的工作方式

定义在：`vllm/v1/worker/gpu/async_utils.py`，`AsyncOutput(AsyncModelRunnerOutput)`

它会：

```text
1. 在单独 copy stream 上启动 sampled_token_ids / logprobs / num_nans /
   draft 计数 / sampling masks / prompt logprobs 的 D2H 拷贝；
2. 用 blocking event 标记 copy 完成；
3. get_output() 时等待 event；
4. 转成 list / numpy / Python 结构；
5. 回填到 ModelRunnerOutput；
6. 如果开启 EP fault 检查，发现 all2all fault 时在 get_output() 中抛出 RuntimeError。
```

### 13.3 sampled_token_ids 和 logprobs 的 CPU 化

`get_output()` 里会：

```text
- 将 sampled_token_ids_cpu 转成 list[list[int]]，按 num_sampled 截断；
- 将 logprobs_tensors_cpu 转成 LogprobsLists；
- 把 sampling_masks 转成 SamplingMaskLists；
- 把 num_nans 转成 num_nans_in_logits；
- 回填 prompt logprobs 字典。
```

### 13.4 与主流程的时序

`AsyncOutput` 先构造、再 `postprocess_sampled()`，是有意为之：

```text
copy_event 在 postprocess 之前记录，
异步 D2H copy 不必等 postprocess 完成，
可以略微降低尾延迟。
```

如果 `kv_connector.requires_step_completion` 为真、且存在 speculator，还会：

```python
async_output.wait_for_stream(self.main_stream)
```

把输出就绪时间推迟到 drafter 的 KV 写入完成之后。

---

## 14. 返回 ModelRunnerOutput 之后发生什么

`ModelRunnerOutput` 不是最终用户输出，但已经是 Scheduler 可消费的内部结果。

它会被 `Scheduler.update_from_output(scheduler_output, model_output)` 使用，继续做：

```text
- request 状态推进；
- sampled token 写回；
- stop / finish 判断；
- KV block 释放；
- EngineCoreOutputs 生成。
```

所以 `ModelRunnerOutput` 是：

```text
Worker → Scheduler 的对账凭证。
```

---

## 15. pooled / generation / PP 三类输出的差异

### 15.1 generation 模型

```text
forward → hidden_states → logits → sampler → ModelRunnerOutput → AsyncOutput
```

### 15.2 pooling 模型

```text
forward → pool() → PoolingRunner → ModelRunnerOutput → AsyncPoolingOutput
```

### 15.3 PP 非最后 rank

```text
forward → IntermediateTensors → 下一 stage
sample_tokens() 只接收广播、更新 num_computed_tokens、回传 KV / EC connector 输出
```

这三条路径共享 `sample_tokens()` / `pool()` 入口，但实际产出结构不同。

---

## 16. 一个完整的采样时间线

可以把一次采样理解成下面的顺序：

```text
1. execute_model() 保存 hidden_states 和上下文；
2. EngineCore 取 grammar_output；
3. sample_tokens(grammar_output)；
4. sample()：logits_indices → compute_sample_logits()；
5. apply_grammar_bitmask()；
6. Sampler / RejectionSampler；
7. PP 广播 sampled tokens；
8. prompt logprobs；
9. 构造 ModelRunnerOutput + AsyncOutput（启动 D2H）；
10. kv_connector.post_forward()；
11. postprocess_sampled()；
12. speculator.propose() → set_draft_tokens()；
13. 必要时 finalize_step() / wait_for_stream()；
14. Scheduler.update_from_output()。
```

---

## 17. 容易疑惑的点

### 17.1 sample_tokens 是不是只做采样？

不是。

它还负责：

```text
logits 投影
grammar bitmask
spec decode draft proposal
请求状态更新
spec decode 场景下延迟的 KV connector finalize
异步输出包装
EP all2all fault check
```

### 17.2 为什么 sampled_token_ids 是 list[list[int]]？

因为 speculative / jump decoding 下每个请求一轮生成的 token 数可能不同。

### 17.3 为什么 logprobs 不是直接 tensor 返回？

因为最终用户侧和 Scheduler 侧更容易消费 Python list / 结构化对象，而不是 raw tensor。

### 17.4 为什么 async 需要 AsyncOutput？

为了把 D2H copy 和后续 compute 重叠，减少同步等待。

### 17.5 为什么 grammar bitmask 在采样前应用？

因为结构化输出要求采样结果本身就满足约束，而不是采样后再修正。

### 17.6 为什么 sample_tokens 有时返回 None？

`execute_model()` 失败时没有留下 `ExecuteModelState`，此时 `sample_tokens()` 返回 None。正常 generation 步骤总是返回 `AsyncOutput`；非最后 PP rank 返回只含 connector 输出的 `ModelRunnerOutput`。

---

## 18. 总结

采样链路可以压缩为：

```text
hidden_states
  → logits_indices 截取
  → compute_sample_logits
  → grammar bitmask
  → Sampler / RejectionSampler
  → logprobs / prompt logprobs
  → spec decode draft tokens
  → ModelRunnerOutput
  → AsyncOutput（D2H 拷贝）
```

如果只记住一句话：

```text
sample_tokens() 把 forward 得到的 hidden states 变成可回传 Scheduler 的结构化输出，同时处理 grammar、logprobs、spec decode 和异步拷贝。
```
