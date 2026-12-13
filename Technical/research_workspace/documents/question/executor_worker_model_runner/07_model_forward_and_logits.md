# 07. 模型 forward 和 logits 在哪里发生？

源码位置：

- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/model_states/interface.py`
- `vllm/v1/worker/gpu/attn_utils.py`
- `vllm/v1/worker/gpu_worker.py`
- `vllm/forward_context.py`

本问题关注：`SchedulerOutput` 已经同步到 `InputBatch`，输入和 attention metadata 也准备好之后，模型真正在哪里 forward；forward 外层的 `set_forward_context()` 提供了什么；generation 模型的 logits 在哪里产生；pooling / embedding 类模型如何直接产生 pooling 输出；Pipeline Parallel 下为什么有些 rank 返回 `IntermediateTensors` 而不是 logits。

---

## 1. 一句话回答

模型真正 forward 发生在 `GPUModelRunner.execute_model()` 中（`vllm/v1/worker/gpu/model_runner.py`），最终调用的是 eager 分支里的：

```python
model_output = self.model(**model_inputs)
```

其中 `model_inputs` 由 `input_batch` 和 `model_state.prepare_inputs()` 组装：

```python
model_inputs = {
    "input_ids": input_ids,
    "positions": input_batch.positions,
    "inputs_embeds": inputs_embeds,
    "intermediate_tensors": None,
    **self.model_state.prepare_inputs(input_batch, self.req_states),
}
```

位置：`GPUModelRunner.execute_model`

forward 之后：

```text
非最后 PP rank：
  返回 IntermediateTensors，由 GPUWorker 发给下一个 pipeline stage。

最后 PP rank + pooling model：
  GPUWorker 在 execute_model() 返回 None 后调用 model_runner.pool()，生成 pooling output。

最后 PP rank + generation model：
  execute_model() 只保存 hidden_states，logits 在随后的 sample_tokens() → sample() 中计算。
```

主链路可以记为：

```text
finish_requests / free_states / add_requests / update_requests
  → gather_batch_req_state()
  → dispatch_cg_and_sync_dp()
  → prepare_inputs()
  → prepare_attn()
  → model_state.prepare_attn()
  → set_forward_context(...)
  → model(**model_inputs) / cudagraph replay
  → hidden_states / IntermediateTensors
sample_tokens()
  → sample()
  → compute_sample_logits() / compute_logits_local()
  → ModelRunnerOutput / AsyncOutput
```

---

## 2. forward 在 execute_model 的哪一段

`GPUModelRunner.execute_model()` 的主体链路中，forward 发生在输入准备之后、后处理之前。

大致结构是：

```text
kv_connector.handle_preemptions(scheduler_output)
  → draft_tokens_handler.begin_step()
  → finish_requests / free_states / add_requests / update_requests
  → block_tables.apply_staged_writes()
  → gather_batch_req_state()
  → dispatch_cg_and_sync_dp()
  → prepare_inputs()
  → prepare_attn()
  → model_state.preprocess_state()
  → model_state.prepare_attn()
  → 组装 model_inputs
  → set_forward_context(...)
  → kv_connector.pre_forward(...)
  → model(**model_inputs) / cudagraph_manager.run_pw_graph / run_fullgraph
  → kv_connector.finish_forward()
  → 保存 ExecuteModelState
```

核心代码（piecewise / eager 分支）：

```python
with set_forward_context(
    attn_metadata,
    self.vllm_config,
    num_tokens=input_batch.num_tokens_after_padding,
    cudagraph_runtime_mode=batch_desc.cg_mode,
    num_tokens_across_dp=...,
    batch_descriptor=batch_descriptor,
    ubatch_slices=ubatch_slices,
    slot_mapping=slot_mappings_by_layer,
    skip_compiled=skip_compiled,
    is_padding=input_batch.is_padding,
):
    self.kv_connector.pre_forward(
        scheduler_output, input_batch, attn_metadata=attn_metadata
    )
    ...
    model_output = self.model(**model_inputs)
```

位置：`GPUModelRunner.execute_model`

这说明：

```text
forward 不是裸调用模型；
它发生在 forward context、KV connector 上下文之内；
FULL cudagraph 分支则改由 cudagraph_manager.run_fullgraph(batch_desc) 重放。
```

---

## 3. 模型调用由谁负责

`GPUModelRunner` 负责：

```text
组装 model_inputs；
选择执行形态（FULL / PIECEWISE / eager / ubatch）；
在 set_forward_context 内调用模型；
保存 forward 结果到 ExecuteModelState。
```

模型相关但非通用的输入，由 `ModelState`（`vllm/v1/worker/gpu/model_states/`）提供：

```python
**self.model_state.prepare_inputs(input_batch, self.req_states)
```

`ModelState` 的默认实现返回额外 `positions`（如 M-RoPE），encoder-decoder、mamba、prompt_embeds 等子类会返回各自需要的参数。

它的定位是：

```text
runner 只负责通用调度、batch 组装和调用；
模型特定输入、attention metadata、state 更新由 model_state 提供；
采样由 Sampler / RejectionSampler 完成；
Scheduler 状态回收在 EngineCore / Scheduler 侧完成。
```

---

## 4. forward 的输入来自哪里

`model_inputs` 的输入不是直接来自 Scheduler，而是由前面的准备阶段构造出来。

### 4.1 input_ids / positions / inputs_embeds

`input_ids`、`positions` 来自 `InputBatch`：

```text
input_ids：
  本轮要执行的 token ids，保存在 input_buffers.input_ids。

positions：
  每个 token 对应的位置，由 prepare_pos_seq_lens 基于 num_computed_tokens 生成。

inputs_embeds：
  多模态或 prompt_embeds 场景下由 model_state.prepare_inputs_embeds() 生成，
  只在 first PP rank 准备。
```

当 `inputs_embeds` 存在且模型不要求 raw input tokens 时，runner 会把 `input_ids` 置为 None：

```python
if inputs_embeds is not None and not requires_raw_input_tokens(self.model):
    input_ids = None
```

### 4.2 intermediate_tensors

非 first PP rank 的 `input_ids` / `inputs_embeds` 会被清空，`intermediate_tensors` 由 PP handler 填充：

```python
model_inputs["intermediate_tensors"] = (
    self.pp_handler.prepare_intermediate_tensors(
        self.intermediate_tensors,
        None if dummy_run else intermediate_tensors,
        model_inputs["positions"],
        input_batch,
    )
)
```

### 4.3 attention metadata

虽然 attention metadata 不作为 `self.model()` 的显式参数传入，但会通过 `set_forward_context()` 注入当前 forward 上下文。

也就是说 attention backend 在模型内部执行 attention 时，可以从 forward context 里拿到当前 batch 的 metadata。

---

## 5. set_forward_context() 做什么

forward 外层包着：

```python
set_forward_context(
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
)
```

位置：`GPUModelRunner.execute_model`

这里传进去的关键信息包括：

```text
attn_metadata：按 layer 组织的 attention backend 元数据；
num_tokens：本轮 padded 后 token 数；
num_tokens_across_dp：DP 场景下各 rank token 信息；
cudagraph_runtime_mode：CUDA graph / eager / piecewise 模式；
batch_descriptor：batch 执行描述；
ubatch_slices：microbatch 切分；
slot_mapping：按 layer 组织的 token → KV cache slot 映射；
skip_compiled：是否跳过编译路径，encoder-decoder 有 encoder input 的步骤会走 eager / 非编译路径；
is_padding：当前 batch 是否为 padding。
```

这说明：

```text
模型 forward 依赖的不只是 input_ids，
还依赖当前 forward context 中的 attention / KV cache / compile / batch 运行时信息。
```

---

## 6. forward 和 attention backend 的关系

`prepare_attn()` 先构造 attention backend 需要的 block table 和 slot mapping：

```python
block_tables, slot_mappings = self.prepare_attn(input_batch)
```

随后 `model_state.prepare_attn()` 调用 `build_attn_metadata()`，把每个 KV cache group 的 block table、slot mapping、seq_lens、query_start_loc 组装成按 layer 索引的 metadata：

```python
attn_metadata = self.model_state.prepare_attn(
    input_batch,
    batch_desc.cg_mode,
    block_tables,
    slot_mappings,
    attn_groups,
    self.kv_cache_config,
    for_capture=dummy_run and batch_desc.cg_mode == CUDAGraphMode.FULL,
)
slot_mappings_by_layer = build_slot_mappings_by_layer(
    slot_mappings, self.kv_cache_config
)
```

位置：`GPUModelRunner.execute_model`、`DefaultModelState.prepare_attn`、`build_attn_metadata`（`vllm/v1/worker/gpu/attn_utils.py`）

因此关系是：

```text
SchedulerOutput / InputBatch / BlockTables
  → block_tables / slot_mappings
  → model_state.prepare_attn → CommonAttentionMetadata → attn_metadata
  → set_forward_context
  → model forward 内部 attention layer 使用
```

forward 本身不会重新决定：

```text
哪些 token 属于哪个请求；
KV cache 写到哪个 slot；
block table 是什么；
prefix / cascade attention 怎么处理。
```

这些都已经由前面的输入准备和 attention metadata 阶段决定。

---

## 7. forward 返回什么

`model_output` 的形态取决于模型类型和 PP rank。

### 7.1 最后 PP rank：hidden_states

普通 generation 模型在最后 PP rank 通常返回：

```text
hidden_states: torch.Tensor
```

如果启用辅助 hidden state 输出，例如 EAGLE 3，则返回：

```text
(hidden_states, aux_hidden_states)
```

处理逻辑：

```python
if self.use_aux_hidden_state_outputs:
    ...
    hidden_states, aux_hidden_states = model_output
else:
    hidden_states = model_output
    aux_hidden_states = None
```

位置：`GPUModelRunner.execute_model`

### 7.2 非最后 PP rank：IntermediateTensors

如果当前 rank 不是最后一个 pipeline stage：

```python
else:
    assert isinstance(model_output, IntermediateTensors)
    hidden_states = None
    aux_hidden_states = None
    output_intermediate_tensors = model_output
```

最后通过 `pp_handler.relay_aux_hidden_states()` 和 `pp_handler.send_positions()` 返回，并裁到本轮真实 token 数：

```python
return self.pp_handler.send_positions(
    output_intermediate_tensors, model_inputs["positions"]
)[: input_batch.num_tokens]
```

位置：`GPUModelRunner.execute_model`

这说明非最后 PP rank 不会计算 logits，而是把中间 hidden states 交给下一个 PP stage。

### 7.3 pooling model：pooling output

如果是 pooling 模型，`execute_model()` 仍然只做 forward 并保存 `ExecuteModelState`；真正产出在 `GPUWorker.execute_model()` 中补调：

```python
if self.model_runner.is_pooling_model and output is None:
    output = self.model_runner.pool()
```

位置：`GPUWorker.execute_model`、`GPUModelRunner.pool`

pooling 模型不会走 token sampling 的主路径。

---

## 8. logits 在哪里产生

generation 模型的 logits 产生于 `GPUModelRunner.sample()`：

```python
sample_hidden_states = hidden_states[input_batch.logits_indices]
logits = self.model_state.compute_sample_logits(sample_hidden_states)
```

位置：`GPUModelRunner.sample`

`ModelState.compute_sample_logits()` 默认实现就是：

```python
return cast(Any, self.model).compute_logits(hidden_states)
```

启用 batch-sharded sampling 时，先按 rank 归属重排 hidden states，用 `compute_logits_local()` 算局部词表 logits，再通过 all-to-all 拼成完整词表：

```python
sample_hidden_states = hidden_states[sorted_logits_indices]
local_logits = self.model.compute_logits_local(sample_hidden_states)
logits = all_to_all_vocab_shards(
    local_logits,
    shard_metadata.num_logits_per_rank,
    shard_metadata.num_local_logits,
)
logits = logits[:, : self.vocab_size]
```

关键点：

```text
不是所有 hidden_states 都拿去算 logits；
只对 logits_indices 指定的位置计算 logits。
```

`logits_indices` 由 `prepare_inputs()` 产生：

```python
logits_indices = combine_sampled_and_draft_tokens(
    self.input_buffers.input_ids,
    idx_mapping,
    self.req_states.last_sampled_tokens,
    query_start_loc,
    seq_lens,
    self.req_states.prefill_len.gpu,
    self.req_states.draft_tokens,
    cu_num_logits,
    total_num_logits,
    self.model_state.num_new_sampled_tokens_per_step,
)
```

位置：`GPUModelRunner.prepare_inputs`

这表示：

```text
prefill / chunked prefill / decode / spec decode 中，
哪些位置需要 logits，是输入准备阶段按 cu_num_logits 决定的。
每个请求的 logits 行数 = num_new_sampled_tokens_per_step + 本轮 draft token 数。
```

---

## 9. 为什么只对 logits_indices 算 logits

LLM forward 会产生一批 hidden states，但不是每个 token 位置都需要立刻计算 logits。

常见情况：

```text
prefill：
  generation 路径通常只需要最后一个位置的 logits 用来采样下一个 token；
  prompt_logprobs 不扩大这次 compute_sample_logits，
  而是在 sample_tokens() 中由 PromptLogprobsWorker.compute_prompt_logprobs()
  对 prompt hidden states 单独调用 model.compute_logits() 处理。

chunked prefill：
  非最后 prefill chunk 可能不需要采样 logits。

decode：
  通常每个请求只需要当前 decode 位置的 logits。

spec decode：
  target model 需要验证多个 draft token 位置。
```

因此：

```text
hidden_states[logits_indices]
  → 只截取真正需要算 logits 的 hidden states
  → model_state.compute_sample_logits()
```

这可以减少不必要的 logits 计算和显存/带宽开销。

---

## 10. logits 之后为什么不立刻返回 ModelRunnerOutput

在 generation 路径中，`execute_model()` 根本不计算 logits，也不返回 `ModelRunnerOutput`，而是保存临时状态：

```python
self.execute_model_state = ExecuteModelState(
    input_batch=input_batch,
    attn_metadata=attn_metadata,
    slot_mappings_by_layer=slot_mappings_by_layer,
    hidden_states=hidden_states,
    aux_hidden_states=aux_hidden_states,
    dp_sync_state=dp_sync_state,
    finished_req_ids=finished_req_ids,
    ec_connector_output=ec_connector_output,
    cudagraph_stats=cudagraph_stats,
    num_spec_tokens_to_schedule=(
        0 if skip_drafts else scheduler_output.num_spec_tokens_to_schedule
    ),
)

if not self.is_last_pp_rank:
    ...
    return self.pp_handler.send_positions(...)[: input_batch.num_tokens]
return None
```

位置：`GPUModelRunner.execute_model`

原因是：

```text
execute_model 只产出 hidden_states；
logits 需要 logits_indices 截取，采样还需要 grammar bitmask、Sampler、logprobs、spec decode；
这些都在 sample_tokens() 里完成。
```

所以 generation 路径是：

```text
execute_model()
  → forward
  → 保存 hidden_states 等 ExecuteModelState
  → return None

sample_tokens(grammar_output)
  → sample()：截取 logits_indices → compute_sample_logits()
  → apply_grammar_bitmask
  → Sampler / RejectionSampler
  → prompt logprobs
  → AsyncOutput / ModelRunnerOutput
```

---

## 11. pooling 输出在哪里产生

pooling 路径走 `GPUModelRunner.pool()`。

入口：

```python
def pool(self) -> AsyncModelRunnerOutput | ModelRunnerOutput | None:
```

位置：`GPUModelRunner.pool`

### 11.1 取回 forward 状态

```python
input_batch = self.execute_model_state.input_batch
hidden_states = self.execute_model_state.hidden_states
finished_req_ids = self.execute_model_state.finished_req_ids
ec_connector_output = self.execute_model_state.ec_connector_output
self.execute_model_state = None
```

非最后 PP rank 只做 `postprocess_num_computed_tokens()` 并返回带 KV connector 输出的空输出。

### 11.2 调用 PoolingRunner

```python
pooler_output, finished_mask = self.pooling_runner.pool(
    hidden_states, input_batch, self.req_states
)
```

位置：`GPUModelRunner.pool`

这就是 pooling 输出产生的位置；`PoolingRunner` 在 `load_model()` 中构造，只在最后 PP rank 存在。

### 11.3 构造 ModelRunnerOutput

```python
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

位置：`GPUModelRunner.pool`

pooling 输出总是包装成 `AsyncPoolingOutput`，由 `get_output()` 在 D2H 拷贝完成后回填 `pooler_output`。

---

## 12. Pipeline Parallel 下 forward / logits 的分工

Pipeline Parallel 会把模型层切到多个 rank。

### 12.1 非 first PP rank 的输入

在 Worker 层，如果当前 rank 不是 first PP rank，会先接收上一 stage 的 intermediate tensors：

```python
if forward_pass and not get_pp_group().is_first_rank:
    assert self._pp_transport is not None
    intermediate_tensors = self._pp_transport.recv(get_pp_group())
```

位置：`GPUWorker.execute_model`（`vllm/v1/worker/gpu_worker.py`）

这说明：

```text
first PP rank 输入 token ids / embeddings；
后续 PP rank 输入 IntermediateTensors。
```

### 12.2 非最后 PP rank 的输出

`GPUModelRunner.execute_model()` 对非最后 PP rank 返回 `IntermediateTensors`，然后 `GPUWorker.execute_model()` 把它发给下一 PP stage：

```python
self._pp_transport.send(output.tensors, get_pp_group())
return None
```

位置：`GPUWorker.execute_model`

### 12.3 最后 PP rank 才算 logits / pooling

只有最后 PP rank 拿到最终 hidden states 后，才会：

```text
sample_tokens() → sample() → compute_sample_logits()
或
pool()
```

非最后 PP rank 在 `sample_tokens()` 中不采样，只接收最后 rank 广播的 sampled tokens 并更新本地状态：

```python
all_decode_next = self.pp_handler.receive(
    input_batch, recv_drafts=num_spec_tokens > 0
)
self.postprocess_num_computed_tokens(input_batch)
...
kv_connector_output = self.kv_connector.post_forward(finished_req_ids)
```

位置：`GPUModelRunner.sample_tokens`

因此 PP 场景可以记为：

```text
PP rank 0...N-2：
  forward partial layers → IntermediateTensors → 发送给下一 stage
  等最后 rank 广播 sampled tokens → 更新本地请求状态

PP rank N-1：
  forward final layers → hidden_states → logits / pooling
```

---

## 13. PP 采样结果广播路径

最后 PP rank 采样完成后，需要把结果广播给其他 rank：

```python
if self.pp_handler is not None:
    # Broadcast to non-last PP ranks (handles spec decode multi-token).
    self.pp_handler.broadcast(
        sampler_output.sampled_token_ids,
        num_sampled,
        num_rejected,
        input_batch,
    )
```

位置：`GPUModelRunner.sample_tokens`、`PPHandler.broadcast`（`vllm/v1/worker/gpu/pp_utils.py`）

对应地，非最后 rank 在 `sample_tokens()` 中调用 `PPHandler.receive()`；spec decode 还要在最后 rank 上通过 `PPHandler.broadcast_drafts()` 把 draft tokens 发给其他 rank，使它们能用真实 token id 构造下一轮 embedding：

```python
if self.pp_handler is not None and num_spec_tokens > 0:
    self.pp_handler.broadcast_drafts(draft_tokens)
```

这不是一个可选的 serving 开关，而是 PP 下最后 rank 把本步采样结果同步给其他 stage 的机制：`PPHandler.broadcast()` 先用 `compute_need_sampled_mask()` 判断本 batch 是否还有请求需要继续 decode，不需要时直接跳过广播。

---

## 14. GPUModelRunner 的执行分支

`vllm/v1/worker/gpu/model_runner.py` 是当前唯一的 GPU model runner。它在 `initialize_kv_cache()` 中创建 `ModelCudaGraphManager`，并在 `execute_model()` 中按 `batch_desc.cg_mode` 分派：

```text
FULL：cudagraph_manager.run_fullgraph(batch_desc)
PIECEWISE：cudagraph_manager.run_pw_graph(self.model, model_inputs)
NONE：self.model(**model_inputs)
UBATCH：ubatch_runner.run(self.model, model_inputs, ubatch_state)
```

位置：`GPUModelRunner.execute_model`

### 14.1 execute_model 中直接准备 batch / attention / model_inputs

这个 runner 的 `execute_model()` 会：

```text
finish_requests / free_states / add_requests / update_requests
gather_batch_req_state
dispatch_cg_and_sync_dp
prepare_inputs
prepare_attn
model_state.prepare_attn
组装 model_inputs
set_forward_context
调用 model 或 cudagraph_manager
保存 ExecuteModelState
```

### 14.2 logits 在 sample 阶段计算

sampling 阶段会：

```python
sample_hidden_states = hidden_states[input_batch.logits_indices]
logits = self.model_state.compute_sample_logits(sample_hidden_states)
```

核心始终是：

```text
hidden_states + logits_indices → compute_logits()
```

---

## 15. forward 和 CUDA graph / compile 的关系

执行前会调用：

```python
batch_desc, dp_sync_state = dispatch_cg_and_sync_dp(
    self.cudagraph_manager,
    num_reqs,
    num_toks,
    uniform_tok_count,
    self.dp_size,
    self.dp_rank,
    max_query_len=max_query_len,
    need_eager=is_profile or skip_compiled,
    num_active_loras=num_active_loras,
    parallel_config=self.parallel_config,
    allow_ubatching=(
        self.ubatch_runner is not None and not skip_attn_for_dummy_run
    ),
    uniform_decode=uniform_tok_count == self.decode_query_len,
    allow_skip_drafts=scheduler_output.skip_drafts,
)
```

位置：`GPUModelRunner.execute_model`、`dispatch_cg_and_sync_dp`（`vllm/v1/worker/gpu/dp_utils.py`）

它决定：

```text
cg_mode：FULL / PIECEWISE / NONE
batch_desc：padded token 数、request 数、active LoRA 数
dp_sync_state：DP 各 rank 的一致执行描述
是否切 ubatch
```

其中 `skip_compiled` 只由 encoder-decoder 且有 encoder input 触发：

```python
if self.is_encoder_decoder and scheduler_output.scheduled_encoder_inputs:
    skip_compiled = True
```

因此：

```text
同样是 model forward，实际可能走 eager、compiled、CUDA graph replay、piecewise graph 等不同执行形态。
```

但从主链路视角看，都可以归纳为：

```text
准备 batch descriptor
  → 设置 forward context
  → 调模型 forward
```

---

## 16. forward 和 KV connector 的关系

`execute_model()` 一开始先处理抢占；在 piecewise / eager 分支里，forward 前后再调用：

```python
self.kv_connector.handle_preemptions(scheduler_output)
...
self.kv_connector.pre_forward(
    scheduler_output, input_batch, attn_metadata=attn_metadata
)
model_output = ...
self.kv_connector.finish_forward()
```

位置：`GPUModelRunner.execute_model`

这说明：

```text
KV connector 可以在 forward 前后参与 KV save / load / metadata 处理；
forward 产生的 KV cache 状态可能需要被 connector 输出带回 Scheduler。
```

如果启用 speculative decoding，KV connector 的收尾会延后到 drafter 之后：

```python
# Collect KV transfer results now; finalize saves after the drafter runs.
defer_kv_finalize = self.speculator is not None
model_runner_output.kv_connector_output = self.kv_connector.post_forward(
    finished_req_ids, defer_finalize=defer_kv_finalize
)
...
if defer_kv_finalize:
    self.kv_connector.finalize_step()
```

位置：`GPUModelRunner.sample_tokens`

原因是 draft model 也可能需要保存 KV，因此 connector finalize 要延后到 draft model 之后。

---

## 17. forward 后的状态保存：ExecuteModelState

generation 路径最终会保存：

```python
self.execute_model_state = ExecuteModelState(
    input_batch=input_batch,
    attn_metadata=attn_metadata,
    slot_mappings_by_layer=slot_mappings_by_layer,
    hidden_states=hidden_states,
    aux_hidden_states=aux_hidden_states,
    dp_sync_state=dp_sync_state,
    finished_req_ids=finished_req_ids,
    ec_connector_output=ec_connector_output,
    cudagraph_stats=cudagraph_stats,
    num_spec_tokens_to_schedule=...,
)
```

位置：`GPUModelRunner.execute_model`、`ExecuteModelState`（`vllm/v1/worker/gpu/model_runner.py`）

这说明 execute_model 和 sample_tokens 之间通过 `ExecuteModelState` 传递：

```text
InputBatch
attention metadata
按 layer 的 slot mappings
hidden states
aux hidden states
DP 同步状态
finished request ids
EC connector output
CUDA graph stats
本轮允许的 spec token 数
```

也就是说：

```text
execute_model() 负责 forward 和保存 hidden states；
sample_tokens() 负责 logits / grammar / sampling / 状态更新 / 输出。
```

---

## 18. 容易疑惑的点

### 18.1 forward 是在 Executor 里发生的吗？

不是。

Executor 只负责分发 `execute_model()`；真正模型 forward 在 `GPUModelRunner.execute_model()` 中调用 `self.model(**model_inputs)`。

### 18.2 logits 是模型 forward 直接返回的吗？

通常不是。

模型 forward 返回的是 hidden states；logits 在 `sample_tokens()` → `sample()` 中通过：

```python
logits = self.model_state.compute_sample_logits(sample_hidden_states)
```

单独计算。

### 18.3 每个 token 的 hidden state 都会算 logits 吗？

不是。

只对 `input_batch.logits_indices` 指定位置算 logits。

### 18.4 pooling 模型会走 sample_tokens 吗？

不会。

pooling 模型在 `GPUWorker.execute_model()` 中补调 `model_runner.pool()`，由 `PoolingRunner` 直接生成 pooling output。

### 18.5 非最后 PP rank 为什么没有 logits？

因为它只执行模型的一部分层，输出是 `IntermediateTensors`，最终 logits 只能在最后 PP rank 拿到完整 hidden states 后计算。

### 18.6 set_forward_context 是不是 attention 的输入参数？

它不是传给 `self.model()` 的显式参数，但会设置当前 forward 上下文，attention backend 和编译/graph 运行时会依赖里面的 metadata。

---

## 19. 总结

模型 forward 和 logits 的完整关系是：

```text
InputBatch / SchedulerOutput
  → prepare_inputs()
  → prepare_attn()
  → model_state.prepare_attn()
  → set_forward_context(attn_metadata, slot_mapping, batch_descriptor, ...)
  → model(**model_inputs)
  → hidden_states / IntermediateTensors
  → ExecuteModelState
sample_tokens()
  → sample()
  → hidden_states[logits_indices] → compute_sample_logits()
  → Sampler
  → ModelRunnerOutput
```

如果是 pooling 模型：

```text
hidden_states
  → pooling_runner.pool(hidden_states, input_batch, req_states)
  → pooler_output
  → ModelRunnerOutput
```

如果是 Pipeline Parallel：

```text
非最后 PP rank：
  model forward → IntermediateTensors → send to next stage
  → sample_tokens 只接收广播并更新状态

最后 PP rank：
  model forward → hidden_states → logits / pooling
```

一句话压缩：

```text
forward 产出 hidden states，logits 是最后 PP rank 在 sample 阶段基于 logits_indices 对 hidden states 单独计算出来的；pooling 模型则绕过 logits / sampling，直接用 PoolingRunner 生成输出。
```
