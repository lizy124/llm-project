# 05. ModelRunner / Worker 执行阶段如何接入？

源码位置：`vllm/v1/engine/core.py`

本问题关注：EngineCore 如何把 `SchedulerOutput` 交给 `model_executor`，Executor / Worker 如何接入 ModelRunner，ModelRunner 如何完成 forward / sample，并返回 `ModelRunnerOutput`。

---

## 1. 一句话回答

`EngineCore` 不直接实现模型 forward。

它只在一轮 `step()` 中调用：

```python
future = self.model_executor.execute_model(scheduler_output, non_block=True)
```

位置：`vllm/v1/engine/core.py` 中的 `EngineCore.step()`。

然后等待 Worker / ModelRunner 返回：

```python
model_output = self._wait_for_output(future)
if model_output is None:
    model_output = self.model_executor.sample_tokens(grammar_output)
```

位置：`vllm/v1/engine/core.py` 中的 `EngineCore.step()`。

主线是：

```text
EngineCore.step()
  → model_executor.execute_model(scheduler_output)
  → Executor 实现分发到 Worker / ModelRunner
  → ModelRunner.execute_model(scheduler_output)
  → 模型 forward / pooling / logits
  → sample_tokens() 采样（generation 常见路径）
  → ModelRunnerOutput
  → EngineCore
  → Scheduler.update_from_output()
```

pooling / encoder-only / PP 中间 stage / 0-token 或 KV connector-only 场景可能直接返回其他输出或 None。

一句话：

```text
EngineCore 是模型执行的发起者；
Executor / Worker 是执行调用的承载层；
ModelRunner 才是真正准备输入、调用模型 forward、采样并构造 ModelRunnerOutput 的地方。
```

---

## 2. EngineCore 如何调用 Worker 执行

普通 `EngineCore.step()` 中，Scheduler 先生成一轮执行计划：

```python
scheduler_output = self.scheduler.schedule(self._should_throttle_prefills())
```

位置：`vllm/v1/engine/core.py` 中的 `EngineCore.step()`。

然后 EngineCore 把这个计划交给 `model_executor`：

```python
future = self.model_executor.execute_model(scheduler_output, non_block=True)
```

位置：`vllm/v1/engine/core.py` 中的 `EngineCore.step()`。

注意这里传的是完整 `SchedulerOutput`。

这意味着 Worker / ModelRunner 会从 `SchedulerOutput` 中读取：

```text
scheduled_new_reqs
scheduled_cached_reqs
num_scheduled_tokens
total_num_scheduled_tokens
scheduled_spec_decode_tokens
scheduled_encoder_inputs
encoder_input_updates
finished_req_ids
free_encoder_mm_hashes
preempted_req_ids
has_structured_output_requests
has_structured_output_spec_decode
pending_structured_output_tokens
kv_connector_metadata
has_sync_kv_loads
has_pending_kv_transfers
kv_checksum_scheduled
aux_output_connector_metadata
ec_connector_metadata
new_block_ids_to_zero
kv_cache_block_copies
mamba_prefill_checkpoints
num_spec_tokens_to_schedule
skip_drafts
encoder_cache_events / encoder_cache_epoch
```

EngineCore 自己不解释这些字段的细节。

它只负责：

```text
1. 从 Scheduler 拿到 SchedulerOutput；
2. 把 SchedulerOutput 交给 model_executor；
3. 等待 ModelRunnerOutput；
4. 把 SchedulerOutput + ModelRunnerOutput 交回 Scheduler。
```

所以 EngineCore 到 Worker 的边界可以概括为：

```text
EngineCore：调度执行闭环的控制层；
model_executor：跨 Worker 的调用层；
Worker / ModelRunner：模型执行层。
```

---

## 3. Executor 执行路径

`model_executor` 是 Executor 抽象。

Executor 的职责是：

```text
在一个或多个 Worker 上执行模型相关方法。
```

抽象类注释写得很直接：

```python
class Executor(ABC):
    """Abstract base class for vLLM executors.

    An executor is responsible for executing the model on one device,
    or it can be a distributed executor that can execute the model on multiple devices.
    """
```

位置：`vllm/v1/executor/abstract.py` 中的 `class Executor`。

### 3.1 Executor.execute_model()

Executor 对外暴露的执行入口是：

```python
def execute_model(
    self, scheduler_output: SchedulerOutput, non_block: bool = False
) -> ModelRunnerOutput | None | Future[ModelRunnerOutput | None]:
    output = self.collective_rpc(
        "execute_model", args=(scheduler_output,), non_block=non_block
    )
    return output[0]
```

位置：`vllm/v1/executor/abstract.py` 中的 `Executor.execute_model()`。

这里的关键点是：

```text
Executor.execute_model() 本质上是一次 collective_rpc；
它调用 Worker 上的 execute_model(scheduler_output)。
```

也就是说：

```text
EngineCore 不直接拿 Worker；
EngineCore 只调用 model_executor；
model_executor 再负责把调用分发到 Worker。
```

`sample_tokens()` 也是同一个模式，只是 RPC 的方法是 `sample_tokens`、参数是 `grammar_output`。

### 3.2 UniProcExecutor 路径

单进程 Executor 中，`execute_model()` 会调用：

```python
output = self.collective_rpc(
    "execute_model",
    args=(scheduler_output,),
    non_block=non_block,
    single_value=True,
)
```

位置：`vllm/v1/executor/uniproc_executor.py` 中的 `UniProcExecutor.execute_model()`。

`collective_rpc()` 对 driver worker 直接执行方法：

```python
result = run_method(self.driver_worker, method, args, kwargs)
```

位置：`vllm/v1/executor/uniproc_executor.py` 中的 `UniProcExecutor.collective_rpc()`。

如果返回值是 `AsyncModelRunnerOutput`，非阻塞路径会把它包成 `AsyncOutputFuture`，阻塞路径会直接 `get_output()`。

所以 UniProc 路径可以理解为：

```text
EngineCore
  → UniProcExecutor.execute_model()
  → run_method(driver_worker, "execute_model")
  → GPUWorker.execute_model()
```

### 3.3 分布式 / 多 Worker 路径

在多进程、Ray、外部 launcher 等模式下，Executor 仍然保持同样的上层接口：

```text
model_executor.execute_model(scheduler_output)
```

不同的是底层分发方式不同。

多进程 Executor 会把 `execute_model` 广播给 Worker，并只从输出 rank 或 KV / EC output aggregator 收集结果：

```python
return self.collective_rpc(
    "execute_model",
    args=(scheduler_output,),
    unique_reply_rank=self.output_rank,
    non_block=non_block,
    timeout=envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS,
    kv_output_aggregator=self.kv_output_aggregator,
    ec_output_aggregator=self.ec_output_aggregator,
)
```

位置：`vllm/v1/executor/multiproc_executor.py` 中的 `MultiprocExecutor.execute_model()`。

`sample_tokens()` 的转发方式相同，同样带上 `unique_reply_rank`、`kv_output_aggregator` 和 `ec_output_aggregator`。

Ray 后端由 `RayExecutorV2` 承担：

```python
class RayExecutorV2(MultiprocExecutor):
    """Ray-based distributed executor using MessageQueue communication.

    Inherits from MultiprocExecutor to reuse the MQ-based control plane
    and NCCL data plane. Workers are Ray actors.
    """
```

位置：`vllm/v1/executor/ray_executor_v2.py` 中的 `class RayExecutorV2`。

它继承 `MultiprocExecutor`，复用同一套 MessageQueue 控制面和 NCCL 数据面，Worker 是 Ray actor。因此 `execute_model` / `sample_tokens` 走的是和多进程路径相同的 `collective_rpc` 分发，不再有单独的 compiled DAG 执行路径。`vllm/v1/executor/ray_utils.py` 只负责 Ray 可用性检查、actor 命名和 placement group / cluster 初始化。

对 EngineCore 来说，这些差异被 `model_executor` 屏蔽。

因此 EngineCore 看到的是统一模型：

```text
输入：SchedulerOutput
输出：ModelRunnerOutput | None | Future[ModelRunnerOutput | None]
```

它不需要关心底层是：

```text
单 GPU；
多 GPU；
tensor parallel；
pipeline parallel；
Ray actor；
多进程 Worker。
```

---

## 4. Worker 如何接入 ModelRunner

以 GPU Worker 为例，Worker 的 `execute_model()` 是 EngineCore 到真正 ModelRunner 的桥。

入口是：

```python
@torch.inference_mode()
@with_gpu_sync_check
@start_iteration_timing
def execute_model(
    self, scheduler_output: "SchedulerOutput"
) -> ModelRunnerOutput | AsyncModelRunnerOutput | None:
```

位置：`vllm/v1/worker/gpu_worker.py` 中的 `GPUWorker.execute_model()`。

它会先判断本轮是否有真实 forward：

```python
forward_pass = scheduler_output.total_num_scheduled_tokens > 0
```

位置：`vllm/v1/worker/gpu_worker.py` 中的 `GPUWorker.execute_model()`。

然后调用 ModelRunner：

```python
output = self.model_runner.execute_model(
    scheduler_output, intermediate_tensors
)
if self.model_runner.is_pooling_model and output is None:
    output = self.model_runner.pool()
```

位置：`vllm/v1/worker/gpu_worker.py` 中的 `GPUWorker.execute_model()`。

所以 Worker 在这里主要做几类事情：

```text
等待上一轮 non-blocking PP send 完成（self._pp_transport.wait_sends()）；
处理 pipeline parallel 的中间 tensor 收发（recv / send）；
处理 profiler annotation；
调用 model_runner.execute_model()；
pooling 模型在 ModelRunner 返回 None 时由 Worker 再调用 model_runner.pool()；
把 ModelRunnerOutput / AsyncModelRunnerOutput / None 返回给 Executor。
```

在 PP 场景下，如果当前 rank 不是最后一段，ModelRunner 可能返回 `IntermediateTensors`，Worker 会把它发送给下一段：

```python
self._pp_transport.send(output.tensors, get_pp_group())
```

位置：`vllm/v1/worker/gpu_worker.py` 中的 `GPUWorker.execute_model()`。

这说明：

```text
不是每个 Worker 都直接产出 ModelRunnerOutput；
最终输出通常由最后一个 pipeline stage 或聚合路径产生。
```

`sample_tokens()` 在 Worker 侧只是转发：

```python
@torch.inference_mode()
@with_gpu_sync_check
@finish_iteration_timing
def sample_tokens(
    self, grammar_output: "GrammarOutput | None"
) -> ModelRunnerOutput | AsyncModelRunnerOutput:
    return self.model_runner.sample_tokens(grammar_output)
```

位置：`vllm/v1/worker/gpu_worker.py` 中的 `GPUWorker.sample_tokens()`。

---

## 5. ModelRunner 执行路径

GPU ModelRunner 的入口是：

```python
def execute_model(
    self,
    scheduler_output: SchedulerOutput,
    intermediate_tensors: IntermediateTensors | None = None,
    dummy_run: bool = False,
    skip_attn_for_dummy_run: bool = False,
    is_profile: bool = False,
    context_len: int = 0,
    valid_dummy_state_slots: bool = False,
    randomize_inputs: bool = False,
) -> ModelRunnerOutput | AsyncModelRunnerOutput | IntermediateTensors | None:
```

位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.execute_model()`。

这里才是真正执行模型前后处理的核心路径。

### 5.1 更新 Worker 侧 batch 状态

ModelRunner 首先会根据 `SchedulerOutput` 更新持久 batch 状态：

```python
self.draft_tokens_handler.begin_step(scheduler_output)
self.update_pp_decode_requests(has_forward)
self.finish_requests(scheduler_output)
self.free_states(scheduler_output)
self.add_requests(scheduler_output)
self.update_requests(scheduler_output)
self.block_tables.apply_staged_writes()
```

位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.execute_model()`。

这一步会把 Scheduler 本轮发来的计划合并到 Worker 本地状态中，例如：

```text
新请求加入 input batch / req_states / block_tables / sampler；
已有请求追加 token / block 信息；
移除 finished / preempted 请求；
释放 free_encoder_mm_hashes 对应的 encoder cache；
更新 KV block 映射；
处理 spec decode / encoder input 相关状态。
```

各子步骤的职责：

```text
finish_requests：从 finished_req_ids（并上 preempted_req_ids）里移除请求，
                 preempted 请求按 req_id 排序释放，保证各 TP rank 槽位一致。
free_states：按 free_encoder_mm_hashes 释放 encoder cache。
add_requests：把 scheduled_new_reqs 加进本地状态；
              streaming 输入更新场景会先移除旧状态再重新加入。
update_requests：把 scheduled_cached_reqs 的 num_computed_tokens 和 block 增量合并进本地状态。
```

`update_requests()` 里还会做两类本轮特有的 GPU 侧准备工作：

```python
if scheduler_output.new_block_ids_to_zero:
    self.kv_block_zeroer.zero_block_ids(scheduler_output.new_block_ids_to_zero)
if scheduler_output.kv_cache_block_copies:
    copy_kv_cache_blocks_inplace(...)
```

位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.update_requests()`。

也就是说，Worker 不只是被动执行一个 batch，它还维护一份和 Scheduler 对齐的请求执行状态。

### 5.2 空执行处理

ModelRunner 会取出本轮 batch 规模和 token 总数：

```python
num_reqs = len(scheduler_output.num_scheduled_tokens)
num_toks = scheduler_output.total_num_scheduled_tokens
max_query_len: int | None = max(scheduler_output.num_scheduled_tokens.values())
```

如果没有任何 token 要执行：

```python
if scheduler_output.total_num_scheduled_tokens == 0:
    empty_output = self.kv_connector.no_forward(scheduler_output)
    output = self._merge_ec_connector_no_forward(scheduler_output, empty_output)
    return self.kv_connector.add_kv_checksums(output)
```

位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.execute_model()`。

DP 场景下，所有 rank 的 token 数都可能被 padding / dispatch 后变成 0，此时也有同样的空输出路径：

```python
if batch_desc.num_tokens == 0:
    empty_output = self.kv_connector.no_forward(scheduler_output)
    output = self._merge_ec_connector_no_forward(scheduler_output, empty_output)
    return self.kv_connector.add_kv_checksums(output)
```

这对应 EngineCore 文档里的空调度情况：

```text
Scheduler 可能还有清理 / connector 工作，
但本轮没有真正 token forward。
```

这种情况下 Worker 可以返回空的 `ModelRunnerOutput`，或者只返回 KV / EC connector 相关输出。

### 5.3 准备输入和 attention metadata

如果本轮确实有 token 要执行，ModelRunner 会先确定 batch 描述和 DP 同步状态：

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
    ...
)
```

位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.execute_model()`。

随后准备输入和 block / slot 映射：

```python
input_batch = self.prepare_inputs(
    scheduler_output, batch_req_state, batch_desc, num_active_loras
)
block_tables, slot_mappings = self.prepare_attn(input_batch)
self.model_state.preprocess_state(
    input_batch,
    block_tables,
    self.kv_cache_config,
    self.req_states.num_computed_tokens.gpu,
)
```

位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.execute_model()`。

再构造 attention metadata 和按层 slot mapping：

```python
slot_mappings_by_layer = build_slot_mappings_by_layer(
    slot_mappings, self.kv_cache_config
)
attn_metadata = self.model_state.prepare_attn(
    input_batch,
    batch_desc.cg_mode,
    block_tables,
    slot_mappings,
    attn_groups,
    ...
)
```

位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.execute_model()`。

最后组装模型输入：

```python
model_inputs = {
    "input_ids": input_ids,
    "positions": input_batch.positions,
    "inputs_embeds": inputs_embeds,
    "intermediate_tensors": None,
    **self.model_state.prepare_inputs(input_batch, self.req_states),
}
```

位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.execute_model()`。

可以理解为：

```text
SchedulerOutput 只是调度计划；
ModelRunner 要把计划转换成模型真正需要的张量输入、position、attention metadata、KV slot mapping 等。
```

### 5.4 执行模型 forward

真正模型 forward 根据 cudagraph 模式走不同分支：

```python
if batch_desc.cg_mode == CUDAGraphMode.FULL:
    self.kv_connector.pre_forward(
        scheduler_output, input_batch, attn_metadata=attn_metadata
    )
    model_output = self.cudagraph_manager.run_fullgraph(batch_desc)
else:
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
        model_output = self.cudagraph_manager.run_pw_graph(
            self.model, model_inputs
        )
```

位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.execute_model()`。

eager（NONE）模式则直接 `self.model(**model_inputs)`；开启 ubatching 时由 `self.ubatch_runner.run(...)` 执行。

这说明模型 forward 需要的不只是 token ids，还包括：

```text
attention metadata；
KV slot mapping；
CUDA graph / ubatch 信息；
pipeline parallel intermediate tensors；
encoder / multimodal 预处理结果；
connector 相关上下文。
```

这些都由 ModelRunner 根据 `SchedulerOutput` 和 Worker 本地状态准备。

### 5.5 forward 后不一定立刻返回 ModelRunnerOutput

forward 之后，ModelRunner 会把本轮执行状态保存到 `ExecuteModelState`：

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

位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.execute_model()`。

- 最后一个 PP stage 返回 `None`，等待 `sample_tokens()` 消费状态；
- 非最后一个 PP stage 返回 `IntermediateTensors`，由 Worker 发给下一段。

这解释了 EngineCore 中为什么有：

```python
if model_output is None:
    model_output = self.model_executor.sample_tokens(grammar_output)
```

位置：`vllm/v1/engine/core.py` 中的 `EngineCore.step()`。

含义是：

```text
execute_model() 可能只完成 forward 和 hidden states 准备；
真正 sampling 需要等 EngineCore 从 Scheduler 拿到 grammar bitmask 后，再调用 sample_tokens()。
```

这对结构化输出尤其重要，因为 grammar bitmask 需要 Scheduler 根据本轮请求状态计算。

---

## 6. sample_tokens 如何返回 ModelRunnerOutput

如果 `execute_model()` 返回 `None`，EngineCore 会调用：

```python
model_output = self.model_executor.sample_tokens(grammar_output)
```

位置：`vllm/v1/engine/core.py` 中的 `EngineCore.step()`。

Executor 同样通过 RPC 调 Worker：

```python
output = self.collective_rpc(
    "sample_tokens", args=(grammar_output,), non_block=non_block
)
return output[0]
```

位置：`vllm/v1/executor/abstract.py` 中的 `Executor.sample_tokens()`。

GPU Worker 直接转给 ModelRunner：

```python
def sample_tokens(
    self, grammar_output: "GrammarOutput | None"
) -> ModelRunnerOutput | AsyncModelRunnerOutput:
    return self.model_runner.sample_tokens(grammar_output)
```

位置：`vllm/v1/worker/gpu_worker.py` 中的 `GPUWorker.sample_tokens()`。

ModelRunner 的 `sample_tokens()` 会：

```text
取出 execute_model_state；
在最后一个 PP stage 上执行 sampling；
应用 structured output grammar bitmask；
处理 speculative decoding draft tokens；
计算 prompt logprobs / prompt token id logprobs；
收集 KV connector output / EC connector output；
用 AsyncOutput 包装 ModelRunnerOutput，异步拷贝到 host。
```

其中 grammar bitmask 应用发生在 `sample()` 内：

```python
if grammar_output is not None and logits.shape[0] > 0:
    self.structured_outputs_worker.apply_grammar_bitmask(
        logits,
        input_batch,
        grammar_output.structured_output_request_ids,
        grammar_output.grammar_bitmask,
    )
```

位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.sample()`。

采样发生在：

```python
sampler_output, num_sampled, num_rejected = self.sample(
    hidden_states, input_batch, grammar_output
)
```

位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.sample_tokens()`。

最后构造 `ModelRunnerOutput`，并交给 `AsyncOutput` 包装：

```python
model_runner_output = ModelRunnerOutput(
    req_ids=input_batch.req_ids,
    sampled_token_ids=None,
    prompt_logprobs_dict=prompt_logprobs_dict,
    prompt_token_id_logprobs_dict=prompt_token_id_logprobs_dict,
    cudagraph_stats=cudagraph_stats,
)
async_output = AsyncOutput(
    model_runner_output=model_runner_output,
    sampler_output=sampler_output,
    num_sampled_tokens=num_sampled,
    ...
    num_drafted_tokens_per_req=num_drafted_tokens_per_req,
    num_verified_tokens_per_req=num_verified_tokens_per_req,
    take_kv_transfer_results=self.kv_connector.transfer_results_taker(),
)
model_runner_output.kv_connector_output = self.kv_connector.post_forward(
    finished_req_ids, defer_finalize=defer_kv_finalize
)
```

位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.sample_tokens()`。

`sampled_token_ids` 先放 `None`，是因为采样结果由 `AsyncOutput` 在异步拷贝完成后再填进 `ModelRunnerOutput`。

所以 generation 模型的常见路径其实是：

```text
execute_model()
  → forward / hidden states
  → return None

sample_tokens(grammar_output)
  → grammar mask
  → sampling
  → ModelRunnerOutput
```

非最后一个 PP stage 的 `sample_tokens()` 不会重新采样，而是接收最后一个 stage 广播的 token、更新本地状态，并返回只带 connector 输出的 `ModelRunnerOutput`。

---

## 7. ModelRunnerOutput 包含什么

`ModelRunnerOutput` 定义在：

```python
@dataclass(slots=True)
class ModelRunnerOutput:
    req_ids: list[str]
    sampled_token_ids: list[list[int]] = field(default_factory=list)
    logprobs: LogprobsLists | None = None
    prompt_logprobs_dict: dict[str, LogprobsTensors | None] = field(
        default_factory=dict
    )
    prompt_token_id_logprobs_dict: dict[str, torch.Tensor] = field(default_factory=dict)
    pooler_output: list[torch.Tensor | None] | None = None
    kv_connector_output: KVConnectorOutput | None = None
    ec_connector_output: ECConnectorOutput | None = None
    num_nans_in_logits: dict[str, int] | None = None
    cudagraph_stats: CUDAGraphStat | None = None
    num_drafted_tokens_per_req: list[int] | None = None
    num_verified_tokens_per_req: list[int] | None = None
    aux_output_connector_output: dict[str, AuxRequestOutput] | None = None
    aux_dropped_objects: list[str] | None = None
    sampling_masks: SamplingMaskLists | None = None
    iteration_records: list[SchedulerIterationDetails] = field(default_factory=list)
```

位置：`vllm/v1/outputs.py` 中的 `class ModelRunnerOutput`。

核心字段可以这样理解：

```text
req_ids：
  本轮有输出的请求 ID 列表，顺序与 Worker 的 batch 一致。

sampled_token_ids：
  每个请求本轮采样出的 token。

logprobs：
  生成 token 的 logprobs，按请求切片使用。

prompt_logprobs_dict：
  prompt token 的 logprobs。

prompt_token_id_logprobs_dict：
  prompt logprob token id 的分数。

pooler_output：
  pooling / embedding 类模型的输出。

kv_connector_output：
  KV transfer 相关结果，例如 finished_sending / finished_recving / invalid blocks /
  failed_recving / mrope_position_deltas / kv_checksums。

ec_connector_output：
  encoder cache connector 相关结果。

num_nans_in_logits：
  logits 中 NaN 统计。

cudagraph_stats：
  CUDA graph 执行统计。

num_drafted_tokens_per_req / num_verified_tokens_per_req：
  每个请求本轮 draft 的 token 数与进入 target forward 的 token 数，供 spec decode 统计。

aux_output_connector_output / aux_dropped_objects：
  aux output connector 的请求级输出与被丢弃对象。

sampling_masks：
  开启 return_sampling_mask 时返回的采样 mask。

iteration_records：
  已完成 GPU 计时的 iteration 记录。
```

注意：

```text
ModelRunnerOutput 还不是最终用户输出；
它是 Worker 返回给 Scheduler 的模型执行结果。
```

`req_ids` 的顺序与 Worker 的 batch 一致；Scheduler 在 `update_from_output()` 里按 `model_runner_output.req_ids` 建立索引，再逐请求取输出。

EngineCore 拿到它后，还要调用：

```python
self.scheduler.update_from_output(scheduler_output, model_output)
```

位置：`vllm/v1/engine/core.py` 中的 `EngineCore.step()`。

由 Scheduler 生成 `EngineCoreOutputs`。

---

## 8. pooling 模型和 encoder-only 输出

不是所有任务都会走 generation sampling。

如果是 pooling 模型，ModelRunner 的 `execute_model()` 会像普通模型一样执行 forward 并保存 `ExecuteModelState`，但不采样；Worker 看到 `is_pooling_model` 且 `output is None` 时再调用：

```python
if self.model_runner.is_pooling_model and output is None:
    output = self.model_runner.pool()
```

位置：`vllm/v1/worker/gpu_worker.py` 中的 `GPUWorker.execute_model()`。

`pool()` 中真正做 pooling 的是 pooling runner：

```python
pooler_output, finished_mask = self.pooling_runner.pool(
    hidden_states, input_batch, self.req_states
)
```

位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.pool()`。

这种情况下输出会体现在：

```text
ModelRunnerOutput.pooler_output
```

而不是 `sampled_token_ids`。

对于 encoder-only 实例，使用的是 `vllm/v1/worker/mm_encoder_model_runner.py` 中的 `MMEncoderModelRunner`。它只执行多模态 encoder，然后返回带正确请求记账的空输出：

```python
with self.ec_connector.maybe_get_output(
    scheduler_output
) as ec_connector_output:
    self.model_state.execute_mm_encoder(scheduled_encoder_inputs)

return ModelRunnerOutput.with_ec_conn_output(
    make_empty_encoder_model_runner_output(scheduler_output),
    ec_connector_output,
)
```

位置：`vllm/v1/worker/mm_encoder_model_runner.py` 中的 `MMEncoderModelRunner.execute_model()`。

`make_empty_encoder_model_runner_output()` 定义在 `vllm/v1/outputs.py`，它按 `num_scheduled_tokens` 中的请求顺序构造 `req_ids`，并把 `sampled_token_ids` 填成空列表、`pooler_output` 填成 `None` 占位。

所以 Worker 执行阶段不只服务于文本生成，还覆盖：

```text
generation；
pooling / embedding；
多模态 encoder；
KV / EC connector；
pipeline parallel 中间 tensor 传递。
```

---

## 9. 执行异常如何处理

异常可能发生在 Executor、Worker、ModelRunner 任一层。

### 9.1 UniProcExecutor 会把异常放进 Future

单进程非阻塞调用中，`collective_rpc()` 会捕获异常并写入 Future：

```python
try:
    result = run_method(self.driver_worker, method, args, kwargs)
    if isinstance(result, AsyncModelRunnerOutput):
        return AsyncOutputFuture(result, single_value)
    future = Future[Any]()
    future.set_result(result if single_value else [result])
except Exception as e:
    future = Future[Any]()
    future.set_exception(e)
return future
```

位置：`vllm/v1/executor/uniproc_executor.py` 中的 `UniProcExecutor.collective_rpc()`。

并且 `execute_model()` 会在非阻塞模式下尽早暴露已完成 Future 的异常：

```python
if non_block and output.done():
    output.result()
```

位置：`vllm/v1/executor/uniproc_executor.py` 中的 `UniProcExecutor.execute_model()`。

### 9.2 EngineCore 在等待输出处感知执行失败

EngineCore 等待 Worker 输出时调用：

```python
model_output = self._wait_for_output(future)
```

位置：`vllm/v1/engine/core.py` 中的 `EngineCore.step()`。

`_wait_for_output()` 内部先处理等待期间的输入，再取 `future.result()`。如果 Worker / ModelRunner 执行失败，异常会在这里抛出。

外层还有错误日志上下文：

```python
with self.log_error_detail(scheduler_output):
    model_output = self._wait_for_output(future)
```

位置：`vllm/v1/engine/core.py` 中的 `EngineCore.step()`。

`log_error_detail()` 在捕获异常时会调用 `dump_engine_exception()`，把当前 `SchedulerOutput` 和 scheduler stats 带进错误日志，便于定位是哪一轮调度导致异常。

### 9.3 sample_tokens 的状态约定

ModelRunner 内部用 `execute_model_state` 维护 `execute_model()` 与 `sample_tokens()` 的配对关系。

`sample_tokens()` 开头会检查：

```python
if self.execute_model_state is None:
    # The prior execute_model call must have failed.
    return None
```

位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.sample_tokens()`。

这说明：

```text
如果 execute_model() 返回 None，后续必须调用 sample_tokens() 消费临时状态；
状态已经为空时，sample_tokens() 返回 None。
```

在 batch queue 路径中，如果 `sample_tokens()` 返回 None，EngineCore 会再取 `execute_model()` 的 future，把它原本的异常抛出，否则抛 `RuntimeError("unexpected error")`。

---

## 10. 总结

Worker 执行阶段可以按三层理解：

```text
EngineCore
  负责控制一轮执行闭环：schedule → execute → update。

Executor
  负责把 execute_model / sample_tokens 调用分发到一个或多个 Worker。

Worker / ModelRunner
  负责根据 SchedulerOutput 准备输入、执行 forward、采样 / pooling、构造 ModelRunnerOutput。
```

完整链路是：

```text
EngineCore.step()
  → scheduler.schedule()
  → SchedulerOutput
  → model_executor.execute_model(scheduler_output)
  → Executor 实现分发到 Worker / ModelRunner
  → ModelRunner.execute_model(scheduler_output)
  → finish_requests / free_states / add_requests / update_requests
  → prepare_inputs / prepare_attn / model_state.prepare_attn
  → 模型 forward（FULL cudagraph / PIECEWISE / eager）
  → ExecuteModelState
  → sample_tokens(grammar_output)  # generation 常见路径
  → ModelRunnerOutput
  → EngineCore
  → scheduler.update_from_output(scheduler_output, model_output)
  → EngineCoreOutputs
```

如果要回答：

```text
ModelRunner / Worker 执行阶段如何接入？
```

可以概括为：

```text
EngineCore 把 Scheduler.schedule() 生成的 SchedulerOutput 传给 model_executor.execute_model()；
Executor 通过 collective_rpc 调用 Worker.execute_model()；
Worker 再调用 ModelRunner.execute_model()，由 ModelRunner 根据 SchedulerOutput 准备 batch、KV slot、attention metadata 并执行模型 forward。
对于 generation，forward 后通常返回 None，EngineCore 再调用 sample_tokens(grammar_output) 完成采样并拿到 ModelRunnerOutput。
最后 EngineCore 把 SchedulerOutput 和 ModelRunnerOutput 一起交给 Scheduler.update_from_output()，生成 EngineCoreOutputs。
```
