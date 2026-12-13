# 01. Sampling / Output 在 vLLM 中负责什么？

源码位置：

- `vllm/v1/engine/core.py`
- `vllm/v1/engine/__init__.py`
- `vllm/v1/engine/output_processor.py`
- `vllm/v1/engine/logprobs.py`
- `vllm/v1/core/sched/scheduler.py`
- `vllm/v1/core/sched/output.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/input_batch.py`
- `vllm/v1/worker/gpu/states.py`
- `vllm/v1/worker/gpu/sample/sampler.py`
- `vllm/v1/worker/gpu/sample/output.py`
- `vllm/v1/worker/gpu/sample/logprob.py`
- `vllm/v1/worker/gpu/sample/prompt_logprob.py`
- `vllm/v1/worker/gpu/spec_decode/rejection_sampler.py`
- `vllm/v1/worker/gpu/async_utils.py`
- `vllm/v1/outputs.py`
- `vllm/outputs.py`

本问题关注：模型 forward 之后，vLLM 内部如何从 hidden states / logits 走到用户可见输出；哪些逻辑属于 ModelRunner，哪些属于 Scheduler，哪些属于 OutputProcessor；generation、pooling、structured output、spec decode、logprobs、async output 在这条链路中分别挂在哪里。

---

## 1. 一句话回答

Sampling / Output 不是单一函数，而是三层协作：

```text
GPUModelRunner / Sampler：
  负责从 hidden states 得到 logits，再得到 token、logprobs 或 pooling output，产出 ModelRunnerOutput。

Scheduler.update_from_output：
  负责把 ModelRunnerOutput 消化回 Request 状态机，推进 token、stop、grammar、spec decode、资源释放，并产出 EngineCoreOutputs。

OutputProcessor：
  负责把 EngineCoreOutputs 转成用户可见 RequestOutput / CompletionOutput / PoolingRequestOutput，包括 detokenize、streaming delta、logprobs 格式化。
```

最小主线是：

```text
GPUModelRunner.execute_model()
  → hidden_states
  → 保存 ExecuteModelState
  → return None
  → GPUModelRunner.sample_tokens()
      → compute_sample_logits()
      → sample()
      → ModelRunnerOutput
  → Scheduler.update_from_output()
  → EngineCoreOutputs
  → OutputProcessor.process_outputs()
  → RequestOutput / PoolingRequestOutput
```

一句话记忆：

```text
Sampling 解决“模型这一步输出了什么 token / pooling 结果”，Output 解决“这个内部结果如何变成用户看见的响应”。
```

---

## 2. Sampling / Output 在整体链路中的位置

一次 generation 请求从执行到输出，可以压缩成：

```text
EngineCore.step()
  → Scheduler.schedule()
  → Executor.execute_model()
  → Worker.execute_model()
  → GPUModelRunner.execute_model()
      → add_requests() / update_requests()
      → prepare_inputs()
      → prepare_attn()
      → model forward
      → hidden_states
      → 保存 ExecuteModelState
      → return None
  → EngineCore 获取 grammar_output
  → Executor.sample_tokens(grammar_output)
  → Worker.sample_tokens(grammar_output)
  → GPUModelRunner.sample_tokens(grammar_output)
      → hidden_states[input_batch.logits_indices]
      → compute_sample_logits()
      → apply_grammar_bitmask()
      → Sampler / RejectionSampler
      → PromptLogprobsWorker
      → AsyncOutput / ModelRunnerOutput
      → postprocess_sampled()
  → Scheduler.update_from_output()
      → 更新 Request 状态
      → stop / finish 判断
      → EngineCoreOutput / EngineCoreOutputs
  → OutputProcessor.process_outputs()
      → detokenize
      → logprobs 转换
      → RequestOutput / CompletionOutput
```

这里有四个“输出对象层级”：

```text
SamplerOutput：
  GPU / worker 内部的采样结果，偏 tensor 形态。

ModelRunnerOutput：
  Worker 返回给 Scheduler 的内部协议对象。

EngineCoreOutput / EngineCoreOutputs：
  Scheduler 返回给 Engine / OutputProcessor 的内部协议对象。

RequestOutput / CompletionOutput / PoolingRequestOutput：
  用户可见输出对象。
```

因此不要把 `sampled_token_ids`、`ModelRunnerOutput`、`RequestOutput` 混为一谈。

---

## 3. 三层职责边界

### 3.1 ModelRunner / Sampler 负责什么

ModelRunner 是 sampling 的设备侧执行层。

它负责：

```text
- 接收 execute_model() 阶段保存的 hidden states / attn metadata / scheduler_output 上下文；
- 在 sample_tokens() 阶段按 input_batch.logits_indices 选 hidden states 并计算 logits；
- 接收 grammar bitmask 并在采样前屏蔽非法 token；
- 调用 Sampler 或 RejectionSampler；
- 处理 temperature / top-p / top-k / min-p / penalties / bad words / allowed token ids / logit bias；
- 计算 sample logprobs；
- 计算 prompt logprobs；
- 处理 speculative decoding 的 draft proposal / accepted token 状态；
- 处理 NaN logits 统计；
- 处理 aux output connector / KV connector / EC connector 输出；
- 在 async scheduling 下包装异步 GPU→CPU 拷贝；
- 构造 ModelRunnerOutput。
```

它不负责：

```text
- 判断请求是否最终 finished；
- 把 sampled token 写入 Scheduler 的 Request；
- 释放 Scheduler 管理的 KV blocks；
- detokenize；
- 组装用户可见 RequestOutput；
- 处理 OpenAI API response 格式。
```

一句话：

```text
ModelRunner 负责“把模型数值输出变成 Scheduler 能消费的内部结果”。
```

### 3.2 Scheduler.update_from_output 负责什么

`Scheduler.update_from_output()` 是 Worker 输出进入请求状态机的入口。

源码位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.update_from_output()`。

它负责：

```text
- 用 model_runner_output.req_ids 建立 req_id → batch index 映射；
- 读取 sampled_token_ids；
- 把 generated token append 到 Request；
- 更新 request.num_computed_tokens；
- 处理 speculative decoding 的 accepted / rejected tokens；
- 必要时回退 spec decode 占位 token；
- 推进 structured output grammar 状态；
- 按 request 收集 sample logprobs 的行区间；
- 取出 prompt_logprobs；
- 处理 pooling output；
- 处理 stop condition / finish_reason / stop_reason；
- 处理 KV connector / EC connector 输出；
- 释放 finished request 的 KV blocks / encoder cache / connector 状态；
- 构造 EngineCoreOutput；
- 按 client_index 汇总为 EngineCoreOutputs，并把 sample logprobs 打包到 EngineCoreOutputs.packed_logprobs。
```

它不负责：

```text
- 重新采样；
- 重新计算 logits；
- detokenize；
- 生成 CompletionOutput；
- 格式化 OpenAI response。
```

一句话：

```text
Scheduler 负责“把模型输出对账回请求状态和资源账本”。
```

### 3.3 OutputProcessor 负责什么

`OutputProcessor` 是内部输出到用户输出的最后一层适配器。

源码位置：`vllm/v1/engine/output_processor.py` 中的 `OutputProcessor.process_outputs()`。

它负责：

```text
- 接收 EngineCoreOutput 列表和 EngineCoreOutputs.packed_logprobs；
- 根据 request_id 找到 frontend 侧 RequestState；
- 更新请求统计信息；
- 对 generation 输出执行增量 detokenize；
- 检查 stop string；
- 更新 sample logprobs / prompt logprobs；
- 处理 streaming delta 或 cumulative output；
- 构造 RequestOutput / CompletionOutput；
- 对 pooling / embedding 请求构造 PoolingRequestOutput；
- 对 AsyncLLM，把输出放入请求队列；
- 对 LLMEngine，同步返回输出列表；
- 清理 finished request 的 frontend 状态。
```

它不负责：

```text
- 调用 sampler；
- 修改 logits；
- 决定 Scheduler 调度；
- 分配或释放 KV block；
- 推进 structured output grammar FSM。
```

一句话：

```text
OutputProcessor 负责“把内部 Engine 输出翻译成用户 API 输出”。
```

---

## 4. execute_model 和 sample_tokens 的边界

### 4.1 generation 场景为什么 execute_model 常返回 None

在 generation 模型中，`GPUModelRunner.execute_model()` 通常完成：

```text
input 准备
  → attention metadata
  → model forward
  → hidden_states
  → 保存 ExecuteModelState
  → return None
```

源码符号：

- `GPUModelRunner.execute_model()`（`vllm/v1/worker/gpu/model_runner.py`）
- `ExecuteModelState`（`vllm/v1/worker/gpu/model_runner.py`）
- `GPUModelRunner.sample_tokens()`（`vllm/v1/worker/gpu/model_runner.py`）

`None` 的含义不是“没有输出”，而是：

```text
forward 已经完成，logits 与真正采样结果需要后续 sample_tokens() 生成。
```

EngineCore 里对应逻辑是：

```text
model_output = future.result()
if model_output is None:
    model_output = self.model_executor.sample_tokens(grammar_output)
```

源码位置：`vllm/v1/engine/core.py` 中的 `EngineCore.step()`。

### 4.2 ExecuteModelState 是 execute_model 和 sample_tokens 的桥

`execute_model()` 保存的临时状态包括：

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

源码位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `ExecuteModelState`。

`sample_tokens()` 会解包这些状态，然后继续采样。

所以可以记成：

```text
execute_model() 负责“跑完 forward 并把 hidden states 留给采样阶段”；
sample_tokens() 负责“算 logits、采样并构造 ModelRunnerOutput”。
```

### 4.3 sample_tokens 的主步骤

源码位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.sample_tokens()`。

核心步骤：

```text
1. 检查并解包 self.execute_model_state；
2. 非最后 PP rank：接收最后 rank 广播的 sampled tokens 并更新本地请求状态，只返回 KV/EC 输出；
3. 最后 PP rank：
   hidden_states[input_batch.logits_indices]
   → compute_sample_logits()
   → 可选 grammar bitmask 屏蔽非法 token
   → sampler(logits, input_batch) 或 rejection_sampler(...)
4. PP 场景广播 sampled token ids；
5. 计算 prompt logprobs 与 prompt token id logprobs；
6. 构造 ModelRunnerOutput，并在 copy stream 上包装为 AsyncOutput；
7. postprocess_sampled() 更新 num_computed_tokens / 输出 token 状态；
8. speculator 生成下一轮 draft tokens；
9. KV connector post_forward / finalize；
10. 附加 EC connector 输出和 KV checksum。
```

### 4.4 pooling 模型的 pool() 分支

pooling / embedding 模型不进 sample_tokens，而是走 `GPUModelRunner.pool()`：

```text
GPUWorker.execute_model()
  → GPUModelRunner.execute_model() 返回 None
  → GPUModelRunner.pool()
      → self.pooling_runner.pool(hidden_states, input_batch, req_states)
      → 构造 ModelRunnerOutput
      → 包装为 AsyncPoolingOutput
```

源码位置：

- `vllm/v1/worker/gpu_worker.py` 中的 `GPUWorker.execute_model()`
- `vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.pool()`
- `vllm/v1/worker/gpu/pool/pooling_runner.py` 中的 `PoolingRunner.pool()`

从文档视角看，共同点是：

```text
forward 和 sampling 可以拆阶段；
ModelRunnerOutput 是 worker 给 scheduler 的结果协议；
用户可见输出仍要经过 Scheduler 和 OutputProcessor。
```

---

## 5. Sampler / 采样状态 / SamplerOutput 的角色

### 5.1 采样参数在 worker 侧是 stateful 的

当前代码没有独立的 batch 级 `SamplingMetadata` 对象，采样参数直接落在 `Sampler` 持有的状态对象里。

源码位置：`vllm/v1/worker/gpu/sample/states.py` 中的 `SamplingStates`。

它包含：

```text
temperature / draft_temperature
top_k / top_p / min_p
seeds / seeds_set
num_logprobs
```

以及一组 logits processor / 状态对象（`vllm/v1/worker/gpu/sample/` 下）：

```text
PenaltiesState        重复 / 频率 / 存在惩罚
LogitBiasState        allowed_token_ids / logit_bias / min_tokens + stop_token_ids
BadWordsState         bad words token 序列
ThinkingBudgetState   thinking token 预算与强制结束
TraceReplayState      trace replay 强制 token
LogprobTokenIdsState  用户指定 token ids 的 logprobs
```

这些状态由 `Sampler.add_request(req_idx, sampling_params)` 写入，按 request state 槽位索引。

一句话：

```text
采样状态说明“当前 batch 里每个请求该按什么规则采样”，并以可增量更新的方式常驻 worker。
```

### 5.2 Sampler 做真正 token 选择

源码位置：`vllm/v1/worker/gpu/sample/sampler.py` 中的 `Sampler`。

Sampler 的核心流程是：

```text
1. 可选：统计原始 logits 中的 NaN 数量；
2. 判断本批是否有请求要 logprobs；
3. apply_sampling_params()：
   logits processors（logit_bias / penalties / bad_words / 自定义）
   → thinking budget
   → temperature
   → min_p
   → top_k / top_p
4. 选择融合采样器（FlashInfer / XPU）或 apply_top_k_top_p + gumbel_sample；
5. 需要时用 compute_topk_scores() gather sample logprobs；
6. 返回 SamplerOutput。
```

关键符号：

- `Sampler.__call__()`
- `Sampler.apply_sampling_params()`
- `Sampler.sample()`
- `Sampler._sample_random()`
- `Sampler.get_logprobs_dims()`

职责仍然是：

```text
logits + 采样状态 → sampled_token_ids + logprobs_tensors
```

### 5.3 SamplerOutput 是 worker 内部采样结果

GPU sampler 的 `SamplerOutput` 定义在：`vllm/v1/worker/gpu/sample/output.py`。

主要字段：

```text
sampled_token_ids：
  GPU tensor，表示采样得到的 token ids。

logprobs_tensors：
  可选的 logprobs tensor。

num_nans：
  可选，原始 logits 中的 NaN 数量。

num_sampled / num_rejected：
  每个请求本轮产出 / 被拒绝的 token 数。

sampling_mask_tensors：
  可选，采样支持集，用于 --return-sampling-mask。
```

注意：

```text
SamplerOutput 还不是 Worker → Scheduler 的最终结果；
它要经过 AsyncOutput 的 CPU 化、logprobs 整理和 connector 输出合并，才变成 ModelRunnerOutput。
```

---

## 6. Structured Output / grammar 在哪里接入

### 6.1 grammar bitmask 由 Scheduler 侧准备

结构化输出约束不是 OutputProcessor 后处理，而是在采样前改变 logits 可选空间。

大致链路：

```text
StructuredOutputManager 编译 grammar
  → Scheduler.get_grammar_bitmask(scheduler_output)
  → GrammarOutput
  → EngineCore.sample_tokens(grammar_output)
  → GPUModelRunner.sample_tokens()
  → StructuredOutputsWorker.apply_grammar_bitmask()
  → Sampler.sample()
```

源码位置：

- `vllm/v1/structured_output/__init__.py` 中的 `StructuredOutputManager`
- `vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.get_grammar_bitmask()`
- `vllm/v1/core/sched/output.py` 中的 `GrammarOutput`
- `vllm/v1/engine/core.py` 中的 `EngineCore.step()`
- `vllm/v1/worker/gpu/structured_outputs.py` 中的 `StructuredOutputsWorker.apply_grammar_bitmask()`

### 6.2 bitmask 在采样前应用

当前 GPU runner 中：

```text
GPUModelRunner.sample_tokens()
  → GPUModelRunner.sample()
      → compute_sample_logits()
      → apply_grammar_bitmask(...)
      → sampler(...)
```

源码位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.sample()`。

### 6.3 grammar 状态在 Scheduler 中推进

Scheduler 收到 sampled tokens 后，会推进 grammar FSM。

源码位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.update_from_output()`，内部调用 `structured_output_manager.accept_tokens()`。

这意味着：

```text
Worker 负责按 bitmask 限制采样；
Scheduler 负责根据采样结果推进 grammar 状态。
```

---

## 7. Speculative decoding 在 sampling/output 中的角色

Spec decode 会让“一轮一个请求输出几个 token”变得不固定。

### 7.1 SchedulerOutput 携带 draft tokens

Scheduler 会在 `SchedulerOutput.scheduled_spec_decode_tokens` 中告诉 Worker，本轮 target model 需要验证哪些 draft token。

源码位置：`vllm/v1/core/sched/output.py` 中的 `SchedulerOutput`。

### 7.2 ModelRunner 使用 RejectionSampler

`GPUModelRunner.sample()` 中，如果 `input_batch.num_draft_tokens == 0` 或没有 rejection sampler，就走普通 sampler；否则调用 rejection sampler。

源码位置：

- `vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.sample()`
- `vllm/v1/worker/gpu/spec_decode/rejection_sampler.py` 中的 `RejectionSampler`

RejectionSampler 的输出仍然会包装成 `SamplerOutput`，但每个请求可能输出多个 accepted tokens，或者在拒绝位置重新采样一个 token，并在全部接受时补一个 bonus token。

### 7.3 Scheduler 修正 accepted / rejected 状态

Scheduler 消费 `ModelRunnerOutput.sampled_token_ids` 后，会和原本 scheduled 的 draft tokens 对账：

```text
scheduled draft tokens
  + sampled token ids
  → accepted / rejected 数量
  → 修正 num_computed_tokens
  → 必要时回退 output placeholders
  → 更新 request 输出 token
```

源码位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.update_from_output()`。

draft / verified 的准确数量通过 `ModelRunnerOutput.num_drafted_tokens_per_req` 和 `num_verified_tokens_per_req` 传给 Scheduler。

### 7.4 draft proposal 属于下一轮准备

`sample_tokens()` 还可能根据当前 sampled tokens、hidden states 调用 `speculator.propose()` 生成下一轮 draft tokens。

这部分不是用户输出本身，而是为了下一轮 scheduler 能调度 spec decode。

可以记成：

```text
当前轮 target model 输出
  → Scheduler 更新 accepted tokens
  → Worker 侧生成下一轮 draft tokens
  → 下一轮 SchedulerOutput.scheduled_spec_decode_tokens
```

---

## 8. logprobs / prompt_logprobs 在哪里产生

### 8.1 sample logprobs

sample logprobs 和生成 token 绑定。

采样阶段会根据用户请求的：

```text
logprobs
logprob_token_ids
logprobs_mode
```

由 `compute_topk_scores()` 收集 sampled token、top-k token 或指定 token 的 logprobs。

源码位置：

- `vllm/v1/worker/gpu/sample/sampler.py` 中的 `Sampler.__call__()`
- `vllm/v1/worker/gpu/sample/logprob.py` 中的 `compute_topk_scores()`
- `vllm/v1/outputs.py` 中的 `LogprobsTensors`

之后 Scheduler 会把 batch 级 logprobs 按输出顺序打包：

源码位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.update_from_output()`，调用 `LogprobsLists.gather_requests()` 写入 `EngineCoreOutputs.packed_logprobs`。

OutputProcessor 再通过 `LogprobsProcessor` 转成用户输出格式。

源码位置：

- `vllm/v1/engine/logprobs.py` 中的 `LogprobsProcessor.update_from_output()`
- `vllm/v1/engine/output_processor.py` 中的 `OutputProcessor.process_outputs()`

### 8.2 prompt_logprobs

prompt logprobs 不是“采样出来的 token”的 logprobs，而是 prompt token 在模型上下文中的 logprobs。

它在 `PromptLogprobsWorker` 中计算并放进：

```text
ModelRunnerOutput.prompt_logprobs_dict
```

源码位置：

- `vllm/v1/worker/gpu/sample/prompt_logprob.py` 中的 `PromptLogprobsWorker.compute_prompt_logprobs()`
- `vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.sample_tokens()`
- `vllm/v1/outputs.py` 中的 `ModelRunnerOutput`

Scheduler 再把它放到 `EngineCoreOutput.new_prompt_logprobs_tensors`。

源码位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.update_from_output()`。

OutputProcessor 最终写入 `RequestOutput.prompt_logprobs`。

源码位置：

- `vllm/v1/engine/logprobs.py` 中的 `LogprobsProcessor._update_prompt_logprobs()`
- `vllm/v1/engine/output_processor.py` 中的 `RequestState._new_request_output()`

---

## 9. ModelRunnerOutput 是什么

`ModelRunnerOutput` 是 Worker / ModelRunner 返回给 Scheduler 的 batch 级内部结果。

源码位置：`vllm/v1/outputs.py` 中的 `ModelRunnerOutput`。

它的设计目标是：

```text
跨进程可传输；
便于 Scheduler 按 request 对账；
携带 token、logprobs、pooling、connector、debug/metrics 等所有执行结果。
```

### 9.1 req_ids

```text
req_ids：
  当前 batch 中 request id 的顺序。
```

Scheduler 用它建立 `req_id → batch index` 映射，把 `sampled_token_ids[index]` 对回具体 request。`ModelRunnerOutput` 本身不再携带 `req_id_to_index`。

### 9.2 sampled_token_ids

```text
sampled_token_ids: list[list[int]]
```

每个请求一个 list。

为什么是 `list[list[int]]`？

```text
普通 decode：每个请求通常 1 个 token；
spec decode / jump decoding：每个请求一轮可能多个 token；
某些 invalid / partial 情况可能是空 list。
```

在同步路径下 `sample_tokens()` 先构造不含该字段的 `ModelRunnerOutput`，由 `AsyncOutput.get_output()` 回填 `sampled_token_ids`。

### 9.3 logprobs

```text
logprobs: LogprobsLists | None
```

用于生成 token 的 logprobs。

`LogprobsLists` 包含：

```text
logprob_token_ids
logprobs
sampled_token_ranks
cu_num_generated_tokens
```

源码位置：`vllm/v1/outputs.py` 中的 `LogprobsLists`。

### 9.4 prompt_logprobs_dict

```text
prompt_logprobs_dict: dict[str, LogprobsTensors | None]
```

按 request id 保存 prompt logprobs。

`prompt_token_id_logprobs_dict` 则保存 `prompt_logprob_token_ids` 的固定 ID 打分数。

### 9.5 pooler_output

```text
pooler_output: list[torch.Tensor | None] | None
```

用于 pooling / embedding / classification / reward 等非 generation 任务。

### 9.6 connector / stats / sampling mask

还包括：

```text
kv_connector_output：KV transfer 输出；
ec_connector_output：encoder cache / multimodal connector 输出；
aux_output_connector_output：aux output connector 输出；
num_nans_in_logits：logits NaN 统计；
cudagraph_stats：CUDA graph 执行统计；
num_drafted_tokens_per_req / num_verified_tokens_per_req：spec decode 计数；
sampling_masks：采样支持集；
iteration_records：iteration timing 记录。
```

一句话：

```text
ModelRunnerOutput 是 Worker 返回 Scheduler 的“本轮执行对账凭证”。
```

---

## 10. Scheduler 如何把 ModelRunnerOutput 变成 EngineCoreOutputs

`Scheduler.update_from_output()` 的输入是：

```text
scheduler_output：
  本轮原计划。

model_runner_output：
  Worker 实际执行结果。
```

源码位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.update_from_output()`。

它会逐个 request 对账：

```text
for req_id, num_tokens_scheduled in num_scheduled_tokens:
  req_index = req_indices[req_id]
  generated_token_ids = sampled_token_ids[req_index]
  处理 spec decode accepted / rejected
  更新 request.output_token_ids
  检查 stop condition
  推进 structured output grammar
  记录 sample logprobs 的行区间
  读取 prompt logprobs
  构造 EngineCoreOutput
```

关键输出对象是 `EngineCoreOutput`。

源码位置：`vllm/v1/engine/__init__.py` 中的 `EngineCoreOutput`。

它包含：

```text
request_id
new_token_ids
new_prompt_logprobs_tensors
prompt_token_id_logprobs
pooling_output
finish_reason
stop_reason
events
kv_transfer_params
ec_transfer_params
prefill_stats
routed_experts
num_nans_in_logits
new_sampling_mask
spec_decode_metrics
error
watermarking
aux_objects
```

多个 `EngineCoreOutput` 会按 client 分组，形成 `EngineCoreOutputs`。

源码位置：`vllm/v1/engine/__init__.py` 中的 `EngineCoreOutputs`。

注意 sample logprobs 不再挂在单个 `EngineCoreOutput` 上，而是把本轮有 logprobs 的输出行 gather 成一份 `EngineCoreOutputs.packed_logprobs`；`EngineCoreOutput` 只保留 `new_prompt_logprobs_tensors`。

`Scheduler.update_from_output()` 的返回值是 `dict[int, EngineCoreOutputs]`，键为 client_index。

一句话：

```text
ModelRunnerOutput 是 batch 级执行结果，EngineCoreOutput 是 request 级引擎输出。
```

---

## 11. OutputProcessor 如何生成用户可见输出

### 11.1 process_outputs 的主流程

源码位置：`vllm/v1/engine/output_processor.py` 中的 `OutputProcessor.process_outputs()`。

主流程：

```text
OutputProcessor.process_outputs(engine_core_outputs, ..., packed_logprobs)
  → 遍历 EngineCoreOutput
  → 找到 RequestState
  → 更新 stats
  → 如果是 generation：
       detokenize new_token_ids
       检查 stop string
       更新 logprobs / prompt_logprobs（传入 packed_logprobs 与 output_idx）
       make_request_output()
  → 如果是 pooling：
       make_request_output() 内部走 pooling 分支
  → 如果是 AsyncLLM：
       放入 request queue
  → 如果是 LLMEngine：
       返回 RequestOutput list
  → finished 后清理 RequestState
```

关键符号：

- `OutputProcessor.process_outputs()`
- `RequestState.make_request_output()`
- `RequestState._new_completion_output()`
- `RequestState._new_request_output()`
- `RequestState._new_pooling_output()`
- `RequestOutputCollector`

### 11.2 RequestOutput / CompletionOutput

用户可见 generation 输出定义在 `vllm/outputs.py`。

`CompletionOutput` 表示一个 completion 分支：

```text
index
text
token_ids
cumulative_logprob
logprobs
routed_experts
sampling_mask
finish_reason
stop_reason
lora_request
spec_decode_metrics
```

源码位置：`vllm/outputs.py` 中的 `CompletionOutput`。

`RequestOutput` 表示一个用户请求：

```text
request_id
prompt
prompt_token_ids
prompt_logprobs
prompt_token_id_logprobs
outputs: list[CompletionOutput]
finished
metrics
kv_transfer_params
ec_transfer_params
```

源码位置：`vllm/outputs.py` 中的 `RequestOutput`。

如果是 streaming，`RequestOutput.add()` 还可以合并增量输出。

源码位置：`vllm/outputs.py` 中的 `RequestOutput.add()`。

### 11.3 为什么 detokenize 不在 Scheduler 做

Scheduler 只维护 token id 和 request 状态，不负责文本协议。

原因是：

```text
- Scheduler 应保持内部状态机简单；
- detokenize 与 tokenizer、streaming、stop string、OpenAI 输出格式关系更近；
- frontend 可能需要 delta / cumulative 两种模式；
- pooling / embedding 不需要普通 detokenize。
```

所以 detokenize 放在 OutputProcessor / frontend 侧。

---

## 12. generation 和 pooling / embedding 的差异

### 12.1 generation 路径

```text
model forward
  → hidden_states
  → hidden_states[input_batch.logits_indices]
  → compute_sample_logits()
  → grammar bitmask
  → Sampler / RejectionSampler
  → sampled_token_ids / logprobs
  → ModelRunnerOutput
  → Scheduler append tokens
  → OutputProcessor detokenize
  → RequestOutput / CompletionOutput
```

关键特点：

```text
- 有 logits；
- 有 sampling；
- 有 output_token_ids；
- 有 stop token / stop string / max_tokens；
- 用户输出是文本 completion。
```

### 12.2 pooling / embedding 路径

```text
model forward
  → hidden_states
  → GPUModelRunner.pool()
  → PoolingRunner.pool(hidden_states, input_batch, req_states)
  → pooler_output
  → ModelRunnerOutput.pooler_output
  → Scheduler 标记 request stopped
  → OutputProcessor 构造 PoolingRequestOutput / EmbeddingOutput
```

源码位置：

- `vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.pool()`
- `vllm/v1/worker/gpu/pool/pooling_runner.py` 中的 `PoolingRunner`
- `vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.update_from_output()`
- `vllm/v1/engine/output_processor.py` 中的 `RequestState._new_pooling_output()`
- `vllm/outputs.py` 中的 `PoolingOutput`、`PoolingRequestOutput`、`EmbeddingOutput`

关键特点：

```text
- 不走普通 Sampler；
- 不生成 sampled_token_ids；
- 通常不做 completion detokenize；
- 输出是向量、score、classification 或 pooling 结果。
```

### 12.3 Pipeline Parallel 下的差异

非最后 PP rank：

```text
model forward
  → IntermediateTensors
  → 发给下一 PP stage
  → sample_tokens 阶段接收最后 rank 广播的 sampled tokens 并更新本地状态
  → 只返回携带 KV / EC connector 输出的 ModelRunnerOutput
```

最后 PP rank：

```text
hidden_states
  → generation: logits / sampling
  → pooling: pooler_output
```

所以并非所有 Worker 都会真正构造完整的采样输出。

---

## 13. async output / async scheduling 的角色

### 13.1 为什么需要 async output

采样后，很多结果最初在 GPU tensor 中：

```text
sampled_token_ids
logprobs_tensors
prompt_logprobs
num_nans
pooling_output
```

如果每步都在主流上同步拷贝到 CPU，会阻塞后续计算。

async output 的目标是：

```text
把 GPU → CPU 拷贝放到 copy stream，和下一步 compute 重叠。
```

### 13.2 AsyncOutput / AsyncPoolingOutput

源码位置：`vllm/v1/worker/gpu/async_utils.py`。

`sample_tokens()` 构造普通 `ModelRunnerOutput` 后，会包装成 `AsyncOutput`：

```text
AsyncOutput.__init__()
  → copy stream 上等待 main stream
  → 发起 sampled_token_ids / logprobs / num_nans / prompt_logprobs 的 D2H 拷贝
  → 记录 copy_event

get_output()
  → 等待 copy_event
  → sampled_token_ids 转 list[list[int]]
  → 按 num_sampled_tokens 去掉 padding
  → logprobs_tensors 转 LogprobsLists
  → 回填 ModelRunnerOutput
```

pooling 同理走 `AsyncPoolingOutput`，最终仍然通过 `get_output()` 变回普通 `ModelRunnerOutput`。

对应的集合基类是 `vllm/v1/outputs.py` 中的 `AsyncModelRunnerOutput`。

---

## 14. 关键对象关系

### 14.1 `SamplerOutput`

worker 内部采样结果（`vllm/v1/worker/gpu/sample/output.py`）。

```text
sampled_token_ids: Tensor
logprobs_tensors: LogprobsTensors | None
num_nans: Tensor | None
num_sampled: Tensor
num_rejected: Tensor
sampling_mask_tensors: SamplingMaskTensors | None
```

### 14.2 `ModelRunnerOutput`

Worker → Scheduler 的 batch 级协议对象。

```text
req_ids
sampled_token_ids
logprobs
prompt_logprobs_dict
prompt_token_id_logprobs_dict
pooler_output
kv_connector_output
ec_connector_output
aux_output_connector_output
num_nans_in_logits
cudagraph_stats
num_drafted_tokens_per_req
num_verified_tokens_per_req
sampling_masks
```

### 14.3 `EngineCoreOutput`

Scheduler → OutputProcessor 的 request 级协议对象。

```text
request_id
new_token_ids
new_prompt_logprobs_tensors
prompt_token_id_logprobs
pooling_output
finish_reason
stop_reason
routed_experts
new_sampling_mask
```

### 14.4 `EngineCoreOutputs`

一个 client 的一批输出。

```text
engine_index
outputs: list[EngineCoreOutput]
scheduler_stats
finished_requests
timestamp
weight_version
packed_logprobs
```

### 14.5 `CompletionOutput`

用户可见的一个 completion。

```text
index
text
token_ids
logprobs
cumulative_logprob
finish_reason
stop_reason
```

### 14.6 `RequestOutput`

用户可见的 generation 请求输出。

```text
request_id
prompt
prompt_token_ids
prompt_logprobs
prompt_token_id_logprobs
outputs: list[CompletionOutput]
finished
metrics
```

### 14.7 `PoolingRequestOutput`

用户可见的 pooling / embedding 类请求输出。

```text
request_id
outputs / data
prompt_token_ids
num_cached_tokens
finished
```

---

## 15. 和其他专题的关系

Sampling / Output 和以下文档强相关：

```text
../executor_worker_model_runner/07_model_forward_and_logits.md
  解释 hidden_states 和 logits 在哪里产生。

../executor_worker_model_runner/08_sampling_and_model_runner_output.md
  解释 sample_tokens() 如何构造 ModelRunnerOutput。

../scheduler/08_update_after_worker_output.md
  解释 Scheduler 如何消费 ModelRunnerOutput 并更新请求状态。

../attention/attention_overview.md
  解释 logits 之前的 model forward 和 attention metadata。

../config_and_model_loading/08_model_layers_and_execution_interface.md
  解释模型 forward / compute_logits / pooler 接口。
```

它们可以串成：

```text
attention / model forward
  → logits
  → sampling
  → Scheduler update
  → output processor
  → user output
```

---

## 16. 容易混淆的点

### 16.1 ModelRunnerOutput 是用户输出吗？

不是。

它是 Worker 给 Scheduler 的内部结果，还没有 detokenize，也没有转成用户 API 结构。

### 16.2 sampled_token_ids 是文本吗？

不是。

它只是 token id。文本要由 OutputProcessor / detokenizer 生成。

### 16.3 sample_tokens 是不是只做采样？

不是。

它还处理：

```text
logits 计算
grammar bitmask
spec decode
logprobs
prompt logprobs
postprocess_sampled
speculator proposal
KV connector finalize
async output packaging
```

### 16.4 Scheduler.update_from_output 是不是只转发 token？

不是。

它会更新 Request 状态、stop condition、grammar 状态、spec decode 状态，并释放资源。

### 16.5 OutputProcessor 会重新采样吗？

不会。

它只做输出适配：detokenize、logprobs 格式化、RequestOutput 构造、streaming queue 推送。

### 16.6 pooling / embedding 会走普通 token sampling 吗？

不会。

pooling / embedding 走 `GPUModelRunner.pool()` 与 `pooler_output`，不走普通 `Sampler.__call__()`。

### 16.7 structured output 是采样后修正吗？

不是。

structured output 的 grammar bitmask 在采样前应用，保证采样空间被约束。

### 16.8 为什么 sampled_token_ids 是 list[list[int]]？

因为 spec decode / jump decoding 下，每个请求一轮可能生成多个 token；也可能因为 invalid / partial 情况输出空列表。

---

## 17. 总结

Sampling / Output 的完整关系可以压缩成：

```text
hidden_states
  → compute_sample_logits
  → grammar bitmask
  → Sampler / RejectionSampler
  → SamplerOutput
  → AsyncOutput / logprobs / prompt_logprobs / connector output
  → ModelRunnerOutput
  → Scheduler.update_from_output()
  → EngineCoreOutput / EngineCoreOutputs
  → OutputProcessor.process_outputs()
  → RequestOutput / CompletionOutput / PoolingRequestOutput
```

如果只记住一句话：

```text
ModelRunner 负责生成内部执行结果，Scheduler 负责把结果写回请求状态机，OutputProcessor 负责把内部状态变成用户可见输出。
```

再压缩一层：

```text
Sampling 解决“选哪个 token”，Scheduler update 解决“这个 token 如何改变请求状态”，OutputProcessor 解决“这个状态如何展示给用户”。
```
