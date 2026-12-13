# 08. Sampler / Output 和 CUDA graph 的边界在哪里？

源码位置：

- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/cudagraph_utils.py`
- `vllm/v1/worker/gpu/sample/sampler.py`
- `vllm/v1/worker/gpu/sample/output.py`
- `vllm/v1/worker/gpu/sample/prompt_logprob.py`
- `vllm/v1/worker/gpu/structured_outputs.py`
- `vllm/v1/worker/gpu/pool/pooling_runner.py`
- `vllm/v1/worker/gpu/async_utils.py`
- `vllm/v1/outputs.py`
- `vllm/v1/engine/core.py`
- `vllm/v1/engine/output_processor.py`

本问题关注：CUDA graph capture 覆盖哪些 forward 计算；`compute_logits`、`Sampler`、`logprobs`、`prompt_logprobs`、pooling output、异步 D2H copy、`OutputProcessor` 和 `Scheduler.update_from_output()` 是否在 graph 内；以及为什么输出侧逻辑基本都要留在 graph 边界之外。

---

## 1. 一句话回答

CUDA graph 的核心边界在 `GPUModelRunner.execute_model()` 里“跑模型”的那一段：

```text
graph 内：
  model backbone forward
  attention / KV cache update / compiled piecewise 子图
  → 产出 hidden_states 或 IntermediateTensors

graph 外（同一个 execute_model 内，但不在 graph 里）：
  prepare_inputs / prepare_attn / prepare_attn metadata
  dispatch_cg_and_sync_dp

graph 外（sample_tokens() 阶段）：
  hidden_states[logits_indices]
  compute_sample_logits()
  grammar bitmask
  Sampler / RejectionSampler
  logprobs / prompt_logprobs
  spec decode draft proposal
  postprocess_sampled / bookkeeping
  ModelRunnerOutput / AsyncOutput

graph 外（Engine 层）：
  Scheduler.update_from_output()
  OutputProcessor / detokenize / RequestOutput
```

更短地说：

```text
CUDA graph 优化的是 GPU forward 路径；采样和输出回收是动态状态机逻辑，通常在 graph 边界之外完成。
```

---

## 2. 最小主链路

从 EngineCore 一轮 step 看，执行顺序是：

```text
EngineCore.step()
  → scheduler.schedule(...)
  → model_executor.execute_model(scheduler_output, non_block=True)
  → scheduler.get_grammar_bitmask(scheduler_output)
  → model_output = self._wait_for_output(future)
  → 如果 model_output is None：model_executor.sample_tokens(grammar_output)
  → _process_aborts_queue()
  → scheduler.update_from_output(scheduler_output, model_output)
```

其中生成模型的 ModelRunner 内部可以拆成：

```text
execute_model()
  → update_pp_decode_requests / finish_requests / free_states
  → add_requests / update_requests
  → gather_batch_req_state()
  → dispatch_cg_and_sync_dp()        # cudagraph_mode / BatchExecutionDescriptor
  → prepare_inputs()                 # 写入 InputBuffers
  → prepare_attn()                   # block_tables / slot_mappings
  → model_state.preprocess_state()
  → model_state.prepare_attn()        # attention metadata
  → model_state.prepare_inputs()      # model_inputs
  → FULL：run_fullgraph / 其它：set_forward_context + model forward
  → 保存 ExecuteModelState(hidden_states, ...)
  → return None

sample_tokens(grammar_output)
  → self.sample(hidden_states, input_batch, grammar_output)
      → hidden_states[logits_indices]
      → compute_sample_logits()
      → structured_outputs_worker.apply_grammar_bitmask()
      → Sampler / RejectionSampler
  → PromptLogprobsWorker（prompt logprobs）
  → 构造 ModelRunnerOutput
  → AsyncOutput（异步 D2H copy）
  → postprocess_sampled()
  → speculator.propose() / draft token 处理
  → return async_output
```

`execute_model()` 里与 graph 直接相关的分支：

```python
if batch_desc.cg_mode == CUDAGraphMode.FULL:
    model_output = self.cudagraph_manager.run_fullgraph(batch_desc)
else:
    with set_forward_context(..., cudagraph_runtime_mode=batch_desc.cg_mode, ...):
        ...
```

---

## 3. CUDA graph 的“边界线”在哪里

最重要的边界线是 `execute_model()` 里这段“包住 forward”的结构。非 FULL 分支：

```python
batch_descriptor = BatchDescriptor(
    num_tokens=input_batch.num_tokens_after_padding,
    num_active_loras=batch_desc.num_active_loras,
)

with set_forward_context(
    attn_metadata,
    self.vllm_config,
    num_tokens=input_batch.num_tokens_after_padding,
    cudagraph_runtime_mode=batch_desc.cg_mode,
    num_tokens_across_dp=dp_sync_state and dp_sync_state.num_tokens_across_dp,
    batch_descriptor=batch_descriptor,
    ubatch_slices=ubatch_slices,
    slot_mapping=slot_mappings_by_layer,
    skip_compiled=skip_compiled,
    is_padding=input_batch.is_padding,
):
    ...
    model_output = self.cudagraph_manager.run_pw_graph(self.model, model_inputs)
```

FULL 分支更薄：

```python
model_output = self.cudagraph_manager.run_fullgraph(batch_desc)
```

`run_fullgraph()` 只做：

```text
get_offloader().sync_prev_onload()
self.graphs[desc].replay()
返回持久 hidden_states / intermediate_tensors 切片
```

因此 CUDA graph 的控制面来自两处：

```text
BatchExecutionDescriptor（capture/replay 的形态 key）
ForwardContext（PIECEWISE 子图 wrapper 的 runtime 开关）
```

真正 capture / replay 由 `ModelCudaGraphManager`（FULL）和编译产物内部的 `CUDAGraphWrapper(PIECEWISE)` 完成，不是 sampler 或 output 层完成。

---

## 4. FULL / PIECEWISE 下 graph 覆盖范围的差异

### 4.1 FULL graph

FULL CUDA graph 目标是覆盖整个 model forward：

```text
model(**model_inputs)
  → embedding / layers / attention / KV update / MLP / norm
→ hidden_states（写入 ModelCudaGraphManager.hidden_states）
```

它通常包含 attention，因此需要 padded attention metadata、固定 `BatchExecutionDescriptor`、稳定 input buffer 地址。

但即使是 FULL：

```text
compute_sample_logits()
Sampler
ModelRunnerOutput
AsyncOutput
OutputProcessor
Scheduler.update_from_output()
```

也不属于这段 forward，因此不在 FULL graph 内。

### 4.2 PIECEWISE graph

PIECEWISE CUDA graph 只覆盖编译产物内部的可 capture 子图：

```text
model forward
  → attention / splitting op 在 graph 外 eager 执行
  → FFN / norm / linear 等 compiled piecewise graph replay
  → hidden_states
```

它更兼容动态 attention metadata，但覆盖范围更窄；`run_pw_graph()` 只是选择“torch-compiled piecewise”还是“breakable cudagraph”。

### 4.3 graph 分支写得很显式

三类分支都在 `execute_model()` 一眼可见：

```text
if batch_desc.cg_mode == FULL:
    run_fullgraph(batch_desc)
elif batch_desc.cg_mode == PIECEWISE:
    run_pw_graph(model, model_inputs)
else:
    model(**model_inputs)      # eager；DBO 时改走 ubatch_runner.run()
```

这说明组织方式变了，但边界一致：

```text
CUDA graph / compile 主要围绕 model forward；sample/logits/output 是 forward 后阶段。
```

---

## 5. compute_logits 是否在 CUDA graph 内

不在。

当前 runner 的 `execute_model()` 只保留 `hidden_states`（放进 `ExecuteModelState`），并不算 logits。logits 在 `sample_tokens()` → `sample()` 里算：

```python
sample_hidden_states = hidden_states[input_batch.logits_indices]
logits = self.model_state.compute_sample_logits(sample_hidden_states)
```

`ModelState.compute_sample_logits()` 的默认实现就是：

```python
return self.model.compute_logits(hidden_states)
```

启用 batch-sharded sampling 时走另一条：

```python
sample_hidden_states = hidden_states[sorted_logits_indices]
local_logits = self.model.compute_logits_local(sample_hidden_states)
logits = all_to_all_vocab_shards(local_logits, ...)
logits = logits[:, : self.vocab_size]
```

含义：

```text
CUDA graph replay 返回 hidden_states；
之后 Python 继续做 hidden_states 索引和 lm head / logits 投影。
```

为什么 logits 放在 forward 外面？

```text
1. 不是所有 hidden states 都需要 logits；只对 logits_indices 指定位置算。
2. prefill / chunked prefill / decode / spec decode 的 logits 需求不同（spec decode 下
   logits_indices 还包含 bonus 行与 draft 行）。
3. 用户是否请求 prompt_logprobs / sampled logprobs 会影响后续处理。
4. lm head 输出 vocab 维很大，和 sampler/logprobs 绑定更紧。
5. forward 编译图通常以 hidden_states 为稳定输出边界。
```

`logits_indices` 在输入准备阶段产生：

```text
gather_batch_req_state() / prepare_inputs()
  → logits_indices
  → 后续 hidden_states[input_batch.logits_indices]
```

所以可以记成：

```text
CUDA graph：tokens → hidden_states
CUDA graph 外：hidden_states[logits_indices] → logits
```

---

## 6. Sampler 是否在 CUDA graph 内

不在。

sampler 调用发生在 `sample_tokens()` 里，而 `sample_tokens()` 是 `execute_model()` 返回 `None` 之后由 EngineCore 继续调用的阶段。

`GPUModelRunner.sample()` 的分派：

```python
if input_batch.num_reqs == 0:
    sampler_output = None                      # 本 rank 无请求，只贡献 padding block
elif input_batch.num_draft_tokens == 0 or self.rejection_sampler is None:
    sampler_output = self.sampler(logits, input_batch)
else:
    sampler_output = self.rejection_sampler(logits, input_batch, self.speculator.draft_logits)
```

普通 `Sampler` 定义在 `vllm/v1/worker/gpu/sample/sampler.py`。`Sampler.__call__()` 的流程是：

```text
1. get_num_nans(logits)（仅在 VLLM_COMPUTE_NANS_IN_LOGITS 打开时）
2. get_logprobs_dims()：按请求决定 num_logprobs / token ids 需求
3. sample(...)
     apply_sampling_params()
         - 需要时把 logits 拷成 FP32 contiguous
         - logits processors（顺序：logit_bias → penalties → bad_words → 自定义）
         - thinking_budget_state（forcing，最后执行，避免被缩放覆盖）
         - temperature
         - min_p
         - top_k / top_p
     gumbel_sample / flashinfer_sample / xpu_sample（按平台与 per-request 条件选择）
4. trace_replay_state.apply_trace()（若启用 trace replay）
5. compute_topk_scores(...)（需要 logprobs 时）
6. get_num_sampled_and_rejected(...)（chunked prefill 请求可能采样 0 个 token）
7. 组装 SamplerOutput
```

这些步骤虽然很多在 GPU tensor 上执行，但它们依赖动态的 `SamplingStates`、每请求采样参数、随机数生成器、logprobs 需求、bad words、penalties、structured output 等，因此不是 model forward CUDA graph 的一部分。

---

## 7. grammar bitmask 为什么在 graph 外

结构化输出的 grammar bitmask 在 `sample()` 里、进入 sampler 之前应用：

```python
if grammar_output is not None and logits.shape[0] > 0:
    self.structured_outputs_worker.apply_grammar_bitmask(
        logits,
        input_batch,
        grammar_output.structured_output_request_ids,
        grammar_output.grammar_bitmask,
    )
```

而 `grammar_output` 是 EngineCore 在 model forward 进行时由 Scheduler 准备的：

```python
future = self.model_executor.execute_model(scheduler_output, non_block=True)
grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)
model_output = self._wait_for_output(future)
if model_output is None:
    model_output = self.model_executor.sample_tokens(grammar_output)
```

这说明 grammar 的设计就是：

```text
forward 先产生 hidden_states；
Scheduler 同步准备动态 grammar mask；
sample() 在采样前修改 logits；
然后 sampler 只从合法 token 空间采样。
```

它不适合进入 model forward graph，原因是：

```text
- 每个 request 的 grammar 状态动态变化；
- grammar mask 的 token 集合每步不同；
- Scheduler 需要根据 request 状态生成 bitmask；
- 它作用在 logits 上，而 logits 本身已经是 forward 后产物。
```

---

## 8. logprobs 是否在 CUDA graph 内

通常不在 model forward CUDA graph 内。

logprobs 可以分成两类：

```text
sampled token logprobs：
  采样阶段围绕 logits / sampled token 计算。

prompt logprobs：
  sample_tokens() 阶段基于 hidden_states 和 prompt 位置再组织。
```

### 8.1 sampled token logprobs

`Sampler.__call__()` 中，如果请求了 logprobs：

```text
logprobs_dims = self.get_logprobs_dims(idx_mapping_np)
```

采样之后：

```python
if self.logprobs_mode in PROCESSED_LOGPROBS_MODES:
    logits = processed_logits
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

`compute_topk_scores()` 与 `LogprobTokenIdsState` 定义在 `vllm/v1/worker/gpu/sample/logprob.py`，负责：

```text
top-k logprobs + sampled token 的 rank；
指定 token ids 的 logprobs；
raw_logits / raw_logprobs / processed_logits / processed_logprobs 的取舍。
```

这些都属于 sampler 逻辑，不属于 forward graph。

### 8.2 prompt logprobs

`sample_tokens()` 里用 `PromptLogprobsWorker` 计算：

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

定义在 `vllm/v1/worker/gpu/sample/prompt_logprob.py`。

因此：

```text
prompt logprobs 会把 compute_logits 当作回调，对 prompt 位置重新算 logits；
它依赖 output 组织和请求状态，不属于 cudagraph replay 的固定 forward 子图。
```

---

## 9. RejectionSampler / spec decode 和 graph 的关系

Speculative decoding 更说明 sampler/output 不适合放进 forward graph。

`sample()` 里的 spec 分支：

```python
sampler_output = self.rejection_sampler(
    logits,
    input_batch,
    self.speculator.draft_logits,
)
```

`sample_tokens()` 后续：

```text
1. 用 target logits 做 rejection sample，得到 num_sampled / num_rejected；
2. postprocess_sampled() 更新 req_states（num_computed_tokens / last_sampled_tokens /
   all_token_ids / draft_tokens）；
3. speculator.propose(...) 生成下一轮 draft tokens；
4. 若 num_spec_tokens < num_speculative_steps，把多余 draft 位置置 -1；
5. draft_tokens_handler.set_draft_tokens(...)，PP 时再 broadcast_drafts(...)；
6. adaptive verification 打开时 record_confidences(...)。
```

关键位置与符号：

```text
spec 分支：GPUModelRunner.sample()
旧 draft 清理/置 -1：sample_tokens() 中 draft_tokens[:, num_spec_tokens:] = -1
draft 提案：speculator.propose(...)
drafted/verified 统计：GPUModelRunner._get_num_drafted_and_verified()
```

这部分不只是 tensor kernel：

```text
它会读取 request 状态；
判断 drafter 的 num_speculative_tokens 预算；
决定是否走 EAGLE / MTP / ngram / draft model；
更新 Worker 侧缓存；
把 draft tokens 写回 req_states；
影响下一轮 Scheduler 调度。
```

这些动态控制流不适合塞进固定 CUDA graph。

### 9.1 num_sampled 截断

`SamplerOutput.sampled_token_ids` 按最宽情况分配：普通采样是 `sampled.view(-1, 1)`，spec decode 由 `RejectionSampler` 给出包含 draft 行的二维结果。真正的每请求 token 数由 `num_sampled` 决定，截断发生在异步输出阶段：

```text
AsyncOutput.get_output()
  → sampled_token_ids = self.sampled_token_ids.tolist()
  → num_sampled_tokens = self.num_sampled_tokens_np.tolist()
  → for token_ids, num_tokens in zip(...): del token_ids[num_tokens:]
```

同一个截断也用于 `sampling_masks`（`self.sampling_mask_tensors.tolists(self.num_sampled_tokens_np)`）。

含义：

```text
graph 外只负责“按 num_sampled 裁剪行”；
裁剪逻辑是 Python list 操作，不可能放进 graph。
```

### 9.2 spec decode 的 bonus 行

`num_sampled` 的语义来自模型状态：每个 decode step 至少产出一个“bonus token”。

```text
ModelState.num_new_sampled_tokens_per_step   # 每次 decode 新采样 token 数（不含被接受 draft）
decode_query_len = num_spec_tokens_for_verification + num_new_sampled_tokens_per_step
```

`prepare_inputs()` 里据此计算每请求 logits 行数：

```text
num_bonus_tokens = self.model_state.num_new_sampled_tokens_per_step
total_num_logits = num_reqs * num_bonus_tokens + total_num_draft_tokens
num_logits = num_draft_tokens_per_req + num_bonus_tokens
cu_num_logits = cumsum(num_logits)
```

draft 统计同样扣掉 bonus：

```python
num_bonus_tokens = self.model_state.num_new_sampled_tokens_per_step
num_in_forward = input_batch.cu_num_logits.diff() - num_bonus_tokens
num_verified = torch.minimum(num_in_forward, num_drafted)
```

含义：

```text
bonus 行是“最后一行的兜底采样”，draft 行才是被验证的 draft；
采样与 graph 的交互必须知道每请求哪些 logits 行是 bonus、哪些是 draft。
```

### 9.3 adaptive verification

adaptive verification（`AdaptiveVerificationManager`，定义在 `vllm/v1/worker/gpu/spec_decode/adaptive_verification.py`）把“本步验证多少 draft”变成运行时决策：

```text
cudagraph 侧：
  打开 adaptive verification 时 CudaGraphManager 使用 varlen_decode=True，
  按 token 数（而不是 request 数 × query_len）capture decode graph，
  descriptor 带 max_query_len，允许每请求 1..decode_query_len 个 token 混合。

execute_model() 侧：
  dispatch 之后调用 refill_draft_budget(batch_desc, dp_sync_state, num_toks, ...)，
  在已同步的 varlen decode graph 预算内把更多 scheduled draft 放进来。

capture 侧：
  capture_model() 调 profile_adaptive_verification()，
  用 StepTimingCollector 计时若干 dummy batch，用来建立 cost curve；
  batches_to_profile() 会覆盖 capture 上限之外的尾部尺寸，避免线性外推低估。
```

代价与收益都落在“shape 选择”上，所以它属于 dispatch / graph 选择逻辑，而不是 sampler 内部：

```text
graph 只负责 replay 已 capture 的 token 数；
真正采几行 logits、接受几个 draft，仍然是 graph 外的采样与状态更新。
```

---

## 10. ModelRunnerOutput 是否在 CUDA graph 内

不在。

`ModelRunnerOutput` 是 dataclass，定义在 `vllm/v1/outputs.py`。

核心字段包括：

```text
req_ids
sampled_token_ids
logprobs
prompt_logprobs_dict
prompt_token_id_logprobs_dict
pooler_output
kv_connector_output
ec_connector_output
num_nans_in_logits
cudagraph_stats
num_drafted_tokens_per_req / num_verified_tokens_per_req
aux_output_connector_output / aux_dropped_objects
sampling_masks
iteration_records
```

生成模型在 `sample_tokens()` 里构造：

```python
model_runner_output = ModelRunnerOutput(
    req_ids=input_batch.req_ids,
    sampled_token_ids=None,            # 稍后由 AsyncOutput 回填
    prompt_logprobs_dict=prompt_logprobs_dict,
    prompt_token_id_logprobs_dict=prompt_token_id_logprobs_dict,
    cudagraph_stats=cudagraph_stats,
)
```

这一步明显是 graph 外 Python 对象构造。

`cudagraph_stats` 只是把本轮 graph dispatch 统计带出去：

```text
num_unpadded_tokens
num_padded_tokens
num_paddings
runtime_mode
```

统计对象由 `make_cudagraph_stats(batch_desc, num_toks)` 创建（定义在 `vllm/v1/worker/gpu/cudagraph_utils.py`），且只在 `observability_config.cudagraph_metrics` 打开时生成：

```text
CUDAGraphStat(
    num_unpadded_tokens=num_tokens,
    num_padded_tokens=batch_desc.num_tokens,
    num_paddings=batch_desc.num_tokens - num_tokens,
    runtime_mode=str(batch_desc.cg_mode),
)
```

所以：

```text
ModelRunnerOutput 可以携带 cudagraph_stats，
但 ModelRunnerOutput 本身不在 cudagraph 内。
```

---

## 11. AsyncOutput 和 CUDA graph 的关系

`AsyncOutput` 也不在 CUDA graph 内，它是输出侧 D2H copy 优化，定义在 `vllm/v1/worker/gpu/async_utils.py`。

它做的事是：

```text
1. 保存 GPU 侧 SamplerOutput / num_sampled / num_rejected 的引用；
2. 切换到 copy_stream，等 main_stream；
3. async_copy_to_np(sampled_token_ids)、logprobs_tensors.to_cpu_nonblocking()、
   num_sampled / num_drafted / num_verified / num_nans 异步拷贝；
4. prompt_logprobs / prompt_token_id_logprobs 异步拷贝；
5. aux output 入队 CPU copy；
6. 记录 copy_event（blocking event，避免忙轮询）；
7. get_output() 时 synchronize event，按 num_sampled 截断行、回填 ModelRunnerOutput。
```

`sample_tokens()` 中是这样接上的：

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

它和 CUDA graph 的关系可以概括为：

```text
CUDA graph replay 优化 forward kernel launch；
AsyncOutput 优化输出 tensor 的 D2H copy 等待；
两者都减少同步/调度开销，但发生在不同边界。
```

### 11.1 为什么 async output copy 不能简单放进 graph

因为它要处理的是：

```text
- sampled_token_ids 的 NumPy / list 化；
- logprobs tensor 的 CPU 化；
- 按 num_sampled 截断；
- draft / verified 计数回填；
- prompt logprobs、aux output 回填；
- Python dataclass 组织；
- event 同步和生命周期管理。
```

这些是 output transport / Python object 逻辑，不是 model forward CUDA graph。

---

## 12. pooling 输出是否在 CUDA graph 内

pooling 模型比 generation 特殊：它不走 token sampler，但 pooling output 也在 forward 之后处理。

pooling 模型由 `GPUModelRunner.pool()` 收尾：

```python
assert self.pooling_runner is not None
pooler_output, finished_mask = self.pooling_runner.pool(
    hidden_states, input_batch, self.req_states
)
model_runner_output = ModelRunnerOutput(
    req_ids=input_batch.req_ids,
    kv_connector_output=kv_connector_output,
    ec_connector_output=ec_connector_output,
)
async_output = AsyncPoolingOutput(
    model_runner_output=model_runner_output,
    pooler_output=pooler_output,
    finished_mask=finished_mask,
    main_stream=self.main_stream,
    copy_stream=self.output_copy_stream,
)
```

`PoolingRunner.pool()` 做三件事：

```text
1. 截断 hidden_states 到 num_tokens 并构造 pooling_metadata；
2. 调用 self.model.pooler(hidden_states, pooling_metadata)；
3. 返回 pooler_output 与 finished_mask。
```

`AsyncPoolingOutput` 只对 finished 的请求做 D2H：

```text
如果整体是一个 tensor 且全部 finished：整体 to("cpu", non_blocking=True)；
否则逐请求拷贝，未 finished 的位置留 None。
```

所以 pooling 可以理解为：

```text
CUDA graph 可能覆盖 backbone forward → hidden_states；
pooler / pooling metadata / CPU output copy 是 forward 后输出路径。
```

---

## 13. OutputProcessor 是否在 CUDA graph 内

完全不在。

`OutputProcessor` 位于 Engine 层，处理的是 `Scheduler.update_from_output()` 后得到的 `EngineCoreOutput`，把它转换成最终 `RequestOutput` / `PoolingRequestOutput`。

入口：

```python
def process_outputs(
    self,
    engine_core_outputs: list[EngineCoreOutput],
    ...
) -> OutputProcessorOutput:
```

它做的事包括：

```text
1. 更新统计信息；
2. detokenize token ids；
3. 检查 stop string；
4. 更新 sample logprobs / prompt logprobs；
5. 构造 CompletionOutput / PoolingOutput；
6. 构造 RequestOutput / PoolingRequestOutput；
7. 放入 AsyncLLM queue 或返回给 LLMEngine；
8. 清理 finished request state；
9. 必要时向 EngineCore 发 abort。
```

这部分是 CPU / Python / tokenizer / request state 逻辑，和 CUDA graph 没有执行边界上的重叠。

---

## 14. Scheduler.update_from_output 是否在 CUDA graph 内

不在。

`Scheduler.update_from_output(scheduler_output, model_output)` 在 EngineCore 拿到 `ModelRunnerOutput` 后执行：

```python
engine_core_outputs = self.scheduler.update_from_output(
    scheduler_output, model_output
)
```

Scheduler update 负责：

```text
- 把 sampled tokens 写回 request 状态；
- 处理 stop / finish；
- 处理 spec decode accepted tokens；
- 释放 KV blocks；
- 处理 prompt_logprobs / logprobs 输出；
- 生成 EngineCoreOutputs；
- 更新 draft token ids / connector 信息。
```

这显然不属于 model forward CUDA graph。

从协议角度看：

```text
SchedulerOutput：Scheduler → Worker 的计划
ModelRunnerOutput：Worker → Scheduler 的对账凭证
EngineCoreOutput：Scheduler → OutputProcessor 的请求级输出
RequestOutput：OutputProcessor → 用户侧输出
```

CUDA graph 只覆盖其中 Worker 内部 forward 的 GPU 执行片段。

---

## 15. 为什么 output 不适合 capture

可以从“动态性”角度理解。

### 15.1 request 数和输出长度动态

生成输出不是固定 shape：

```text
普通 decode：每个请求通常 1 token；
spec decode：每个请求可能接受不同数量 token；
adaptive verification：本步验证的 draft 数由运行时预算决定；
chunked prefill：某些请求本轮不应该产出 token；
pooling：只有 finished 的请求产出 pooling output。
```

因此 `ModelRunnerOutput.sampled_token_ids` 是：

```text
list[list[int]]
```

它不是固定 GPU tensor 语义的最终用户输出。

### 15.2 采样参数按请求动态

Sampler 依赖：

```text
temperature
top_p / top_k
min_p
allowed token ids / logit bias
bad_words
penalties
logit processors
random generators
logprobs_mode
logprob_token_ids
```

这些都来自 `SamplingStates` / `LogitsProcRequestState`，按 batch / request 动态变化。

### 15.3 logprobs 返回结构动态

logprobs 可能是：

```text
None
Top-K + sampled token
全 vocab unsorted logprobs
指定 token ids logprobs
prompt logprobs dict
prompt token id logprobs dict
```

对应输出字段包括：

```text
LogprobsTensors
LogprobsLists
prompt_logprobs_dict: dict[str, LogprobsTensors | None]
prompt_token_id_logprobs_dict: dict[str, torch.Tensor]
```

这类结构组织不适合 capture 成固定 graph。

### 15.4 CPU 状态必须立即更新

采样后要更新 Worker 侧状态：

```python
self.postprocess_sampled(
    input_batch.idx_mapping,
    sampler_output.sampled_token_ids,
    num_sampled,
    num_rejected,
    input_batch.query_start_loc,
)
```

`post_update` 会更新：

```text
req_states.num_computed_tokens
req_states.last_sampled_tokens
sampler.penalties_state.output_bin_counts
req_states.all_token_ids / total_len
req_states.draft_tokens
```

随后 `model_state.postprocess_state(idx_mapping, num_sampled, num_computed_tokens)` 处理模型特有状态。

这些是下一轮调度和采样的状态基础。

### 15.5 Python 对象生命周期动态

输出阶段构造和传递的是：

```text
ModelRunnerOutput
AsyncOutput / AsyncPoolingOutput
EngineCoreOutput
RequestOutput
CompletionOutput
PoolingRequestOutput
```

这些对象携带 request id、finish reason、stop reason、metrics、trace、queue 等 Python 状态，不是 CUDA graph 的目标。

---

## 16. graph 内外的对象流

可以按对象流记：

```text
SchedulerOutput
  → execute_model()
      → InputBatch / attention metadata / model_inputs
      → CUDA graph replay / compiled forward
          → hidden_states 或 IntermediateTensors
      → ExecuteModelState
  → sample_tokens(grammar_output)
      → logits → SamplerOutput      # GPU tensor 形式 sampled ids / logprobs
      → postprocess_sampled
      → ModelRunnerOutput / AsyncOutput
  → Scheduler.update_from_output()
      → EngineCoreOutput   # 每个 request 的核心输出
  → OutputProcessor.process_outputs()
      → RequestOutput / PoolingRequestOutput
```

对应 graph 边界可以画成：

```text
                 ┌──────────── CUDA graph / compile wrapper ────────────┐
input buffers →  │ model forward / attention / KV update / hidden states │  → hidden_states
                 └───────────────────────────────────────────────────────┘

hidden_states[logits_indices]
  → compute_sample_logits
  → grammar bitmask
  → sampler / rejection sampler
  → logprobs / prompt_logprobs
  → ModelRunnerOutput
  → Scheduler.update_from_output
  → OutputProcessor
```

---

## 17. 容易疑惑的点

### 17.1 CUDA graph 是否覆盖整个 `execute_model()`？

不是。

`execute_model()` 包含大量 graph 外逻辑：

```text
kv_connector.handle_preemptions
update_pp_decode_requests / finish_requests / free_states / add_requests / update_requests
gather_batch_req_state
dispatch_cg_and_sync_dp
prepare_inputs
prepare_attn
model_state.preprocess_state
model_state.prepare_attn
model_state.prepare_inputs
ExecuteModelState 保存
```

CUDA graph 主要覆盖其中那次 model forward。

### 17.2 FULL graph 是否包含 sampler？

通常不包含。

FULL 指的是 full model forward，不是 full engine step。

```text
FULL graph ≈ 整个模型 forward graph；
不是 Scheduler + sampling + output processor 的全链路 graph。
```

### 17.3 compute_logits 为什么也在 graph 外？

因为 vLLM 把模型 backbone forward 的稳定输出边界放在 hidden states，之后只对 `logits_indices` 位置计算 logits，并根据采样/logprobs 需求动态处理。

### 17.4 sampler 虽然是 torch module，为什么不 capture？

`Sampler` 确实在 GPU 上跑很多 kernel，但它不是 `self.model(...)` forward 的一部分；它由 `sample_tokens()` 在 forward 后单独调用，并依赖动态 sampling 状态和 output state。

### 17.5 async output copy 是不是 CUDA graph？

不是。

它使用独立 CUDA stream 和 event 做 D2H copy overlap，优化的是输出拷贝等待，不是 graph replay。

### 17.6 pooling model 会不会走 sampler？

不会走 token sampler。

pooling 路径是：

```text
forward → hidden_states → pool() → PoolingRunner.pool → pooler_output → ModelRunnerOutput
```

但 `pool()` 和 output copy 仍然是 forward 后逻辑。

### 17.7 `cudagraph_stats` 在输出里，是否说明 output 在 graph 内？

不是。

`cudagraph_stats` 只是记录本轮 forward dispatch 的统计，并随 `ModelRunnerOutput` 带回 Scheduler。

### 17.8 spec decode 下 sampler 会不会把 graph 里多出来的行也算进输出？

不会。

`SamplerOutput` 按最宽情况分配行，`num_sampled` 标记每请求真实产出的 token 数，`AsyncOutput.get_output()` 按它截断；draft 的 bonus 行由 `num_new_sampled_tokens_per_step` 定义，draft 行由 `cu_num_logits` 与 `num_drafted`/`num_verified` 对齐。

---

## 18. 最小伪代码

### 18.1 generation 路径

```text
# execute_model()
update requests / gather_batch_req_state()
batch_desc, dp_sync_state = dispatch_cg_and_sync_dp(cudagraph_manager, ...)
input_batch = prepare_inputs(scheduler_output, batch_req_state, batch_desc, num_active_loras)
block_tables, slot_mappings = prepare_attn(input_batch)
attn_metadata = model_state.prepare_attn(input_batch, batch_desc.cg_mode, ...)
model_inputs = {input_ids, positions, inputs_embeds, intermediate_tensors, **model_state.prepare_inputs(...)}

if batch_desc.cg_mode == FULL:
    hidden_states = cudagraph_manager.run_fullgraph(batch_desc)   # graph 边界
else:
    with set_forward_context(..., cudagraph_runtime_mode=batch_desc.cg_mode, ...):
        hidden_states = run_pw_graph(model, model_inputs)         # graph 边界
        # 或 ubatch_runner.run(...) / model(**model_inputs)

self.execute_model_state = ExecuteModelState(input_batch, hidden_states, ...)
return None
```

### 18.2 sample_tokens 路径

```text
# sample_tokens(grammar_output)
state = self.execute_model_state
self.execute_model_state = None

sampler_output, num_sampled, num_rejected = self.sample(hidden_states, input_batch, grammar_output)
    # sample() 内部：hidden_states[logits_indices] → compute_sample_logits
    #              → apply_grammar_bitmask → Sampler / RejectionSampler

prompt_logprobs_dict = prompt_logprobs_worker.compute_prompt_logprobs(model.compute_logits, hidden_states, ...)
output = ModelRunnerOutput(req_ids=..., sampled_token_ids=None, prompt_logprobs_dict=..., cudagraph_stats=...)

async_output = AsyncOutput(output, sampler_output, num_sampled, main_stream, copy_stream, ...)
postprocess_sampled(input_batch.idx_mapping, sampler_output.sampled_token_ids, num_sampled, num_rejected, ...)

if speculator is not None:
    draft_tokens = speculator.propose(...)
    req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens

return async_output
```

### 18.3 pooling 路径

```text
if batch_desc.cg_mode == FULL:
    hidden_states = cudagraph_manager.run_fullgraph(batch_desc)   # graph 边界
else:
    with set_forward_context(...):
        hidden_states = model(**model_inputs)                     # graph 边界

# pool()
pooler_output, finished_mask = pooling_runner.pool(hidden_states, input_batch, req_states)
return AsyncPoolingOutput(model_runner_output, pooler_output, finished_mask, ...)
```

---

## 19. 总结

Sampler / Output 与 CUDA graph 的边界可以压缩成：

```text
CUDA graph / compile wrapper：
  负责让 model forward 以稳定 shape、稳定 buffer、稳定 attention metadata 执行，产出 hidden_states。

forward 后 GPU 计算：
  compute_sample_logits、grammar mask、sampler、rejection sampler、logprobs 继续使用 GPU tensor，
  但通常不属于 model forward CUDA graph。

输出回收：
  postprocess_sampled、D2H copy（AsyncOutput / AsyncPoolingOutput）、ModelRunnerOutput、
  Scheduler.update_from_output、OutputProcessor 是动态 Python / CPU 状态机逻辑，位于 graph 外。
```

一句话压缩：

```text
vLLM 的 CUDA graph 边界不是“一轮请求执行”，而是“模型 forward”；sampler 和 output 仍然留在 graph 外，用动态状态机处理采样约束、logprobs、spec decode（含 num_sampled 截断、bonus 行、adaptive verification）、CPU 状态更新和最终 RequestOutput。
```
