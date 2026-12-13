# 03. ModelRunner 在 vLLM V1 里负责什么？

源码位置：

- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/input_batch.py`
- `vllm/v1/worker/gpu/states.py`
- `vllm/v1/worker/cpu/model_runner.py`
- `vllm/v1/worker/gpu_worker.py`
- `vllm/v1/core/sched/output.py`
- `vllm/v1/outputs.py`

本文主线以 `GPUModelRunner` 为主；CPU 后端使用 `CPUModelRunner(GPUModelRunner)`，复用同一套主链路。

本问题关注：`ModelRunner` 在 vLLM V1 执行层中的定位，它如何消费 `SchedulerOutput`，如何维护 worker 侧请求状态和 `InputBatch`，如何准备模型输入、attention metadata、KV cache slot mapping，如何执行 forward / logits / pooling / sampling，以及它和 `Worker`、`Scheduler`、`Executor` 的职责边界。

---

## 0. 梳理规划

参考 `scheduler` 目录的文档风格，本篇按“先定角色，再走主链路，再拆关键阶段，最后总结边界”的方式梳理 `ModelRunner`。

要回答的问题分成 10 组：

```text
1. ModelRunner 是哪一层？
2. 它和 Worker / Executor / Scheduler 的关系是什么？
3. 它初始化时保存哪些配置、状态和 persistent buffers？
4. 它如何加载模型、LoRA、draft model、MoE、CUDA graph wrapper？
5. 它如何初始化 KV cache、attention backend、block tables、model state？
6. execute_model() 的主流程是什么？
7. 请求状态如何从 SchedulerOutput 合并进 RequestState / InputBatch？
8. prepare_inputs() / prepare_attn() 如何准备模型输入？
9. 模型 forward、compute_sample_logits、pooling、sample_tokens() 分别在哪里发生？
10. ModelRunnerOutput 如何产生并返回 Scheduler？
```

阅读顺序建议：

```text
02_worker_role.md
  → 03_model_runner_role.md
  → 04_execute_model_flow.md
  → 05_input_batch_and_state_update.md
  → 06_prepare_inputs_and_attention_metadata.md
  → 07_model_forward_and_logits.md
  → 08_sampling_and_model_runner_output.md
  → 09_worker_kv_cache_interaction.md
```

本篇重点讲定位和总链路，不会把每个 helper 函数展开到最细。后续专题再分别细拆：

```text
InputBatch / 状态更新 → 05_input_batch_and_state_update.md
输入准备 / attention metadata → 06_prepare_inputs_and_attention_metadata.md
forward / logits → 07_model_forward_and_logits.md
sampling / ModelRunnerOutput → 08_sampling_and_model_runner_output.md
KV cache 交互 → 09_worker_kv_cache_interaction.md
```

---

## 1. 一句话回答

`ModelRunner` 是 Worker 内部真正把 `SchedulerOutput` 变成模型执行的组件。

它不负责：

```text
不负责接用户请求；
不负责调度 waiting / running 队列；
不负责决定 token budget；
不负责跨 worker RPC；
不负责最终 detokenize 或构造 RequestOutput。
```

它负责：

```text
加载模型；
维护 worker 侧请求状态；
维护当前 batch 的 InputBatch；
初始化和使用 KV cache；
根据 SchedulerOutput 准备 input_ids / positions / inputs_embeds；
构造 block table / slot mapping / attention metadata；
执行模型 forward；
计算 logits 或 pooling output；
应用 grammar bitmask；
调用 sampler / rejection sampler；
处理 speculative decoding 的 draft 提案；
生成 ModelRunnerOutput。
```

最小主线是：

```text
SchedulerOutput
  → GPUModelRunner.finish_requests() / free_states() / add_requests() / update_requests()
  → RequestState / InputBatch
  → GPUModelRunner.prepare_inputs()
  → GPUModelRunner.prepare_attn()
  → model_state.prepare_attn()
  → model_state.prepare_inputs()
  → 模型 forward
  → GPUModelRunner.sample_tokens() / pool()
  → ModelRunnerOutput
```

一句话压缩：

```text
Worker 管设备生命周期，ModelRunner 管一次 batch 如何真正跑进模型。
```

---

## 2. ModelRunner 在执行链路中的位置

从上游看，EngineCore 调用的是 Executor：

```text
EngineCore.step()
  → model_executor.execute_model(scheduler_output)
  → Executor.collective_rpc("execute_model")
  → Worker.execute_model(scheduler_output)
  → ModelRunner.execute_model(scheduler_output, intermediate_tensors)
```

`Worker.execute_model()` 中真正调用 ModelRunner 的代码是：

```python
output = self.model_runner.execute_model(
    scheduler_output, intermediate_tensors
)
```

因此组件关系是：

```text
Executor：负责 RPC / 多 worker 分发
Worker：负责本 rank / 本 device 的生命周期和控制面
ModelRunner：负责本 rank / 本 device 上的 batch 执行细节
```

ModelRunner 的核心输入是：

```text
SchedulerOutput
intermediate_tensors  # PP 非 first rank 时来自前一个 pipeline stage
```

核心输出可能是：

```text
ModelRunnerOutput
AsyncModelRunnerOutput
IntermediateTensors
None
```

不同返回值含义后面会展开。

---

## 3. GPUModelRunner 类定义和 mixin

GPU ModelRunner 定义为：

```python
class GPUModelRunner(LoRAModelRunnerMixin):
```

这说明 GPUModelRunner 本体承担：

```text
LoRA 动态适配能力（LoRAModelRunnerMixin）；
模型加载、输入准备、forward、sampling、KV cache、attention metadata、多模态、spec decode。
```

KV transfer / external KV cache 交互不再通过 mixin 注入，而是由 `self.kv_connector`（`KVConnector`，初始为 `NO_OP_KV_CONNECTOR`）承担；encoder cache transfer 由 `self.ec_connector` 承担。

所以 `ModelRunner` 不是一个只负责 `forward()` 的薄封装，而是执行层最重的对象之一。

---

## 4. 初始化时保存哪些配置和状态

`GPUModelRunner.__init__()` 保存了几乎所有执行相关配置：

```python
self.vllm_config = vllm_config
self.model_config = vllm_config.model_config
self.cache_config = vllm_config.cache_config
self.compilation_config = vllm_config.compilation_config
self.lora_config = vllm_config.lora_config
self.load_config = vllm_config.load_config
self.parallel_config = vllm_config.parallel_config
self.scheduler_config = vllm_config.scheduler_config
self.speculative_config = vllm_config.speculative_config
self.observability_config = vllm_config.observability_config
```

### 4.1 模型和 batch 上限

初始化时会记录：

```python
self.max_model_len = self.model_config.max_model_len
self.max_num_tokens = self.scheduler_config.max_num_batched_tokens
self.max_num_reqs = self.scheduler_config.max_num_seqs
self.is_encoder_decoder = self.model_config.is_encoder_decoder
```

这三个上限会影响：

```text
InputBatch 大小；
persistent buffer 大小；
CUDA graph capture size；
最大 batch token 数；
最大并发 request 数。
```

### 4.2 模型相关信息

ModelRunner 还保存：

```python
self.device = device
self.dtype = self.model_config.dtype
self.kv_cache_dtype = self.dtype
...
self.vocab_size = self.model_config.get_vocab_size()
self.max_model_len = self.model_config.max_model_len
```

以及并行相关信息：

```python
self.use_pp = self.parallel_config.pipeline_parallel_size > 1
self.is_first_pp_rank = get_pp_group().is_first_rank
self.is_last_pp_rank = get_pp_group().is_last_rank
self.dcp_size = self.parallel_config.decode_context_parallel_size
self.use_dcp = self.dcp_size > 1
self.dcp_rank = get_dcp_group().rank_in_group if self.use_dcp else 0
self.cp_interleave = self.parallel_config.cp_kv_cache_interleave_size
```

这些信息会在 attention metadata 构造、输入准备和 forward 中使用。

### 4.3 多模态支持

多模态相关字段：

```python
self.mm_registry = MULTIMODAL_REGISTRY
self.supports_mm_inputs = self.model_config.supports_multimodal_inputs
self.uses_inputs_embeds = (
    self.supports_mm_inputs or self.model_config.enable_prompt_embeds
)
self.encoder_cache = None
if self.supports_mm_inputs and self.is_first_pp_rank:
    self.encoder_cache = EncoderCache()
self.ec_connector = get_ec_connector(vllm_config, self.encoder_cache)
```

也就是说，encoder cache 只在 first PP rank 上创建；encoder 输入在 `model_state.prepare_inputs_embeds()` 阶段被转成 `inputs_embeds`。

### 4.4 Sampler

Sampler 不在 `__init__()` 创建，而是在 `load_model()` 结束时创建，因为需要 `model_state` 提供 `num_new_sampled_tokens_per_step`：

```python
self.sampler: Sampler | None = None
self.rejection_sampler: RejectionSampler | None = None
self.batch_sharder: BatchSharder | None = None
self.prompt_logprobs_worker: PromptLogprobsWorker | None = None
self.structured_outputs_worker: StructuredOutputsWorker | None = None
self.cudagraph_manager: ModelCudaGraphManager | None = None
```

last PP rank 且非 pooling model 时，`load_model()` 会创建：

```python
self.sampler = Sampler(**sampler_kwargs)
if self.speculative_config is not None:
    self.rejection_sampler = RejectionSampler(
        self.sampler, self.speculative_config, self.device, ...
    )
self.prompt_logprobs_worker = PromptLogprobsWorker(...)
self.structured_outputs_worker = StructuredOutputsWorker(...)
```

这说明：

```text
Sampler 属于 ModelRunner 侧，
不是 Scheduler，也不是 OutputProcessor。
```

Scheduler 只负责告诉 Worker 本轮该跑哪些请求；真正从 logits 到 token 的采样在 ModelRunner 里。

---

## 5. ModelRunner 内部维护哪些核心状态

### 5.1 请求状态

ModelRunner 保存 worker 侧请求状态：

```python
self.req_states = RequestState(
    max_num_reqs=self.max_num_reqs,
    max_model_len=self.max_model_len,
    max_num_batched_tokens=self.max_num_tokens,
    num_speculative_steps=self.num_speculative_steps,
    vocab_size=self.vocab_size,
    device=self.device,
    num_prefill_lookahead=num_prefill_lookahead,
    use_dense_all_token_ids=use_dense_all_token_ids,
)
```

`RequestState` 定义在 `vllm/v1/worker/gpu/states.py`，核心字段包括：

```text
req_id_to_index / index_to_req_id / free_indices
all_token_ids（StagedWriteTensor，默认 UVA）
prompt_len / prefill_len / total_len
num_computed_prefill_tokens / num_computed_tokens
last_sampled_tokens
max_seq_len
draft_tokens
```

它表示：

```text
某个请求在 Worker / ModelRunner 侧的持久化状态。
```

### 5.2 InputBatch

`InputBatch` 不是初始化时创建的常驻对象，而是 `prepare_inputs()` 每一步根据 `BatchReqState` 和 `BatchExecutionDescriptor` 构造出来的 batch 级视图（定义在 `vllm/v1/worker/gpu/input_batch.py`）。

它保存当前 batch 的张量和索引状态：

```text
req_ids / num_reqs / num_reqs_after_padding
idx_mapping / idx_mapping_np / expanded_idx_mapping / expanded_local_pos
num_scheduled_tokens / num_tokens / num_tokens_after_padding
num_draft_tokens / num_draft_tokens_per_req
query_start_loc / query_start_loc_np
seq_lens / seq_lens_cpu_upper_bound
dcp_local_seq_lens
num_computed_tokens_np / prefill_len_np / num_computed_prefill_tokens_np
is_prefilling_np / has_prefill / decode_graph_eligible
input_ids / positions / is_padding
logits_indices / cu_num_logits / cu_num_logits_np
has_structured_output_reqs
prompt_lens
```

可以这样理解：

```text
RequestState：请求级长期状态
InputBatch：当前 batch 的张量化视图
```

### 5.3 KV cache 和 attention 相关状态

初始化时 KV cache 还没真正创建，只先准备字段：

```python
self.kv_connector: KVConnector = NO_OP_KV_CONNECTOR
self.execute_model_state: ExecuteModelState | None = None
self.intermediate_tensors: IntermediateTensors | None = None
self.ubatch_runner: UBatchRunner | None = None
self.pp_handler: PPHandler | None = None
self.pcp_manager = pcp.maybe_build_pcp_manager(...)
```

真正初始化发生在 `initialize_kv_cache()`，它会建立：

```python
self.attn_groups
self.kernel_block_sizes
self.block_tables
self.cudagraph_manager
self.kv_caches
self.kv_caches_by_layer
self.kv_connector
```

### 5.4 persistent buffers

ModelRunner 还预分配了一批 buffer，用于 CUDA graph、异步调度和减少重复分配：

```python
self.input_buffers = InputBuffers(
    max_num_reqs=self.max_num_reqs,
    max_num_tokens=self.max_num_tokens,
    device=self.device,
)
self.output_copy_stream = new_d2h_stream(self.device)
```

`InputBuffers` 包含 input_ids / positions / is_padding / query_start_loc / seq_lens / dcp_local_seq_lens 等复用张量。

这些 buffer 是 `ModelRunner` 负责高性能执行的关键。

---

## 6. load_model：ModelRunner 负责真正加载模型

`Worker.load_model()` 只是外层包装，真正加载模型发生在 `GPUModelRunner.load_model()`。

入口：

```python
def load_model(
    self,
    load_dummy_weights: bool = False,
    *args,
    model: nn.Module | None = None,
    **kwargs,
) -> None:
```

核心模型加载（用 `DeviceMemoryProfiler` 记录内存）：

```python
with DeviceMemoryProfiler() as m:
    model_loader = get_model_loader(self.vllm_config.load_config)
    self.model = model or model_loader.load_model(
        vllm_config=self.vllm_config,
        model_config=self.vllm_config.model_config,
    )
    ...
self.model_memory_usage = m.consumed_memory
```

如果有 LoRA：

```python
if self.lora_config:
    self.model = self.load_lora_model(
        self.model, self.vllm_config, self.device
    )
```

如果有 speculative decoding 的 draft model：

```python
if isinstance(self.speculator, DraftModelSpeculator):
    with self.draft_context(), self.jit_warmup_registry.activate():
        self.speculator.load_model(self.model)
```

加载后还会：

```text
初始化 model_state；
计算 decode_query_len；
创建 sampler / rejection_sampler / prompt_logprobs_worker / structured_outputs_worker；
创建 PoolingRunner（last PP rank 的 pooling model）；
注册 EPLB 模型并启动 async loop；
为非 first PP rank 预分配 intermediate_tensors；
get_offloader().post_init()；
STOCK_TORCH_COMPILE 模式下 compile_model_with_stock_torch()。
```

所以：

```text
模型实例化、LoRA 包装、draft model 加载、sampler 创建、compile wrapper 都属于 ModelRunner。
```

---

## 7. initialize_kv_cache：ModelRunner 初始化物理 KV cache 和 attention backend

`Worker.initialize_from_config()` 会调用：

```python
self.model_runner.initialize_kv_cache(
    kv_cache_config, kv_cache_allocation_context=allocation_context
)
```

ModelRunner 侧入口：

```python
def initialize_kv_cache(
    self,
    kv_cache_config: KVCacheConfig,
    is_profiling: bool = False,
    kv_cache_allocation_context: AbstractContextManager | None = None,
    extensible: bool = False,
) -> None:
```

它做的事情可以拆成：

```text
1. 深拷贝并保存 kv_cache_config；
2. extensible 模式下创建 ExtensibleKVCache；
3. 计算每个 KV cache group 的 block table 宽度；
4. 处理 draft / target attention layer 集合；
5. 初始化 attention backend，得到 attn_groups / kernel_block_sizes；
6. 创建 adaptive verification manager；
7. 创建 BlockTables；
8. 创建 ubatch runner，初始化 Mamba backend；
9. 解析 cudagraph mode，创建 ModelCudaGraphManager；
10. 分配 KV cache tensors；
11. 初始化 model_state 的 KV 相关状态；
12. 创建 KV connector / aux output connector。
```

对应代码：

```python
self.kv_cache_config = kv_cache_config
self.extensible_kv_cache = ExtensibleKVCache(...) if extensible else None
...
(self.attn_groups, attn_cg_support, self.kernel_block_sizes) = init_attn_backend(...)
...
self.block_tables = BlockTables(...)
...
self.cudagraph_manager = ModelCudaGraphManager(...)
...
kv_caches_dict = init_kv_cache(...)
self.kv_caches = [
    cache for cache in kv_caches_dict.values() if cache.device == self.device
]
self.model_state.initialize_kv_cache(self.kv_cache_config, self.block_tables)
...
self.kv_connector = get_kv_connector(
    self.vllm_config, self.kv_cache_config, kv_caches_dict, self.output_copy_stream
)
```

因此，职责边界是：

```text
Scheduler / KVCacheManager：管理逻辑 block 分配；
ModelRunner：管理物理 KV cache tensor、attention backend、block table 和 slot mapping 使用。
```

---

## 8. get_kv_cache_layer_configs：ModelRunner 告诉 EngineCore 需要什么 KV cache

初始化 KV cache 之前，EngineCore 会通过 Executor 向 Worker / ModelRunner 查询 KV cache layer config。

ModelRunner 侧：

```python
def get_kv_cache_layer_configs(self):
    configs = get_kv_cache_layer_configs(self.vllm_config)
    ...
    return configs
```

它调用共享函数 `get_kv_cache_layer_configs(vllm_config)`，后者遍历模型中的 attention layers（`get_layers_from_vllm_config`），跳过 KV sharing target layer 与不需要 KV cache 的模块，对每一层调用 `attn_module.get_kv_cache_config(vllm_config)` 并做后端定制。

ModelRunner 这一层额外处理一种情况：draft model 在 DCP=1、target 在 DCP>1 时，draft 的 KV cache 需要在各 rank 复制，因此会把对应 config 的 `dcp_sharded` 改为 `False`。

所以：

```text
ModelRunner 根据真实模型结构报告 KV cache 需求；
EngineCore 根据这个需求 profile / 分配 KV cache；
Scheduler 根据得到的 KVCacheConfig 做逻辑 block 调度。
```

---

## 9. execute_model 主流程

ModelRunner 的主入口是：

```python
@torch.inference_mode()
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

它的主流程可以概括为：

```text
1. kv_connector.handle_preemptions()；
2. draft_tokens_handler.begin_step()；
3. update_pp_decode_requests()；
4. finish_requests() 清理已结束 / 被抢占请求；
5. free_states() 释放 encoder cache；
6. add_requests() 添加新请求；
7. update_requests() 更新已有请求的 block / num_computed_tokens / KV zero / CoW；
8. 应用 encoder input updates、block table staged writes、aux output begin_step；
9. 本轮无 token → 走 kv_connector.no_forward() 并返回空输出；
10. gather_batch_req_state()；
11. dispatch_cg_and_sync_dp() 决定 cudagraph / padding / ubatching；
12. prepare_inputs()；
13. prepare_attn()；
14. model_state.preprocess_state()（Mamba / hybrid）；
15. LoRA 激活；
16. model_state.prepare_inputs_embeds() / ec_connector.maybe_get_output()；
17. model_state.prepare_inputs()；
18. PP intermediate tensors 准备；
19. eplb.prepare_forward()；
20. FULL / PIECEWISE / eager forward；
21. kv_connector.finish_forward()；
22. 保存 execute_model_state；
23. 非 last PP rank 返回 IntermediateTensors，last rank 返回 None。
```

这条链路是 ModelRunner 的核心。

---

## 10. execute_model 开头的状态保护

`execute_model()` 本身不检查 `execute_model_state`，但 `sample_tokens()` / `pool()` 会检查：

```python
if self.execute_model_state is None:
    # The prior execute_model call must have failed.
    return None
```

这说明：

```text
对于 generation / pooling 路径，execute_model() 和 sample_tokens() / pool() 是一组配对调用。
```

`execute_model()` 先执行 forward，并把采样 / pooling 所需状态保存在：

```python
self.execute_model_state
```

然后必须调用 `sample_tokens()` 或 `pool()` 消费它。

---

## 11. 请求状态更新：SchedulerOutput 如何合并到 worker 侧状态

`execute_model()` 的请求状态更新由四个方法组成。

### 11.1 `finish_requests()`

处理已结束和被抢占请求：

```python
finished_req_ids = scheduler_output.finished_req_ids
...
for req_id in sorted(finished_req_ids):
    self._remove_request(req_id)
```

`_remove_request()` 会同时清理 `RequestState`、`InputBatch` 相关槽位、sampler、pooling runner、speculator、encoder cache、LoRA state 等。

### 11.2 `free_states()`

释放 encoder cache：

```python
for mm_hash in scheduler_output.free_encoder_mm_hashes:
    self.encoder_cache.free_encoder_cache(mm_hash)
```

### 11.3 `add_requests()`

为 `scheduled_new_reqs` 建立请求状态：

```python
self.req_states.add_request(
    req_id=req_id,
    prompt_len=prompt_len,
    all_token_ids=new_req_data.prefill_token_ids,
    num_computed_tokens=new_req_data.num_computed_tokens,
    max_tokens=sampling_params.max_tokens if sampling_params else 1,
)
...
self.block_tables.append_block_ids(
    req_index, new_req_data.block_ids, overwrite=True
)
self.model_state.add_request(req_index, new_req_data)
self.lora_state.add_request(req_id, req_index, new_req_data.lora_request)
```

last PP rank 还会把 sampling params 加进 sampler 和 prompt logprobs worker。

### 11.4 `update_requests()`

更新已有请求：

```python
reqs = scheduler_output.scheduled_cached_reqs
for req_id, num_computed_tokens, req_new_block_ids in zip(
    reqs.req_ids, reqs.num_computed_tokens, reqs.new_block_ids
):
    req_index = self.req_states.req_id_to_index[req_id]
    num_computed_tokens_np[req_index] = num_computed_tokens
    if req_new_block_ids is not None:
        self.block_tables.append_block_ids(
            req_index, req_new_block_ids, overwrite=False
        )
```

同时处理：

```text
- 更新 CPU num_computed_prefill_tokens；
- 清零新分配 KV block（new_block_ids_to_zero）；
- 应用 CoW KV block copy（kv_cache_block_copies）。
```

这就是 SchedulerOutput 到 worker-local state 的桥。

---

## 12. SchedulerOutput 在 ModelRunner 眼里是什么

`SchedulerOutput` 定义在 `vllm/v1/core/sched/output.py`：

```python
@dataclass
class SchedulerOutput:
    scheduled_new_reqs: list[NewRequestData]
    scheduled_cached_reqs: CachedRequestData
    num_scheduled_tokens: dict[str, int]
    total_num_scheduled_tokens: int
    scheduled_spec_decode_tokens: dict[str, list[int]]
    scheduled_encoder_inputs: dict[str, list[int]]
    finished_req_ids: set[str]
    free_encoder_mm_hashes: list[str]
    ...
```

ModelRunner 主要消费这些字段：

| 字段 | ModelRunner 用途 |
|---|---|
| `scheduled_new_reqs` | 建立新的 `RequestState`、block table、sampler 状态 |
| `scheduled_cached_reqs` | 更新已缓存请求的 token / block / output 状态 |
| `num_scheduled_tokens` | 确定每个请求本轮执行多少 token |
| `total_num_scheduled_tokens` | 确定本轮是否需要 forward、batch token 总数 |
| `scheduled_spec_decode_tokens` | 更新 spec token 输入和 spec metadata |
| `scheduled_encoder_inputs` | 执行多模态 encoder / encoder-decoder 输入 |
| `finished_req_ids` | 删除 worker 侧缓存状态 |
| `free_encoder_mm_hashes` | 删除 encoder cache |
| `encoder_input_updates` | 更新 encoder 输入 payload |
| `kv_connector_metadata` | KV transfer 处理 |
| `ec_connector_metadata` | encoder cache transfer 处理 |
| `new_block_ids_to_zero` | 清零新分配 KV blocks |
| `kv_cache_block_copies` | 应用 CoW KV block copy |
| `preempted_req_ids` | 本轮被抢占的请求 |
| `pending_structured_output_tokens` | batch queue 中决定是否延后 sample_tokens |
| `num_spec_tokens_to_schedule` | dynamic speculative decoding 的下一步 K |
| `skip_drafts` | 是否跳过本步 draft 提案 |

所以对于 ModelRunner 来说：

```text
SchedulerOutput 既是 batch 状态更新指令，
也是本轮 forward 输入构造说明书。
```

---

## 13. prepare_inputs：准备本轮模型输入

更新完状态后，ModelRunner 会根据当前 `RequestState` 和 `SchedulerOutput` 准备本轮模型输入。

入口调用：

```python
input_batch = self.prepare_inputs(
    scheduler_output, batch_req_state, batch_desc, num_active_loras
)
```

`prepare_inputs()` 做的事情可以概括为：

```text
1. 根据每个请求的 num_scheduled_tokens 找到本轮 token 范围；
2. 建立 idx_mapping / expanded_idx_mapping / expanded_local_pos；
3. 准备 input_ids / positions / is_padding；
4. 计算 logits_indices / cu_num_logits；
5. 处理 speculative decoding 的 draft token 与 logits 行；
6. 处理多模态 / M-RoPE / XD-RoPE 位置；
7. 为后续 attention metadata 和 forward 准备 InputBatch。
```

这一步还没有真正 forward，它是在把 Scheduler 的“计划”变成 GPU 侧可执行的输入结构。

---

## 14. batch 执行形态：padding、CUDA graph、ubatching

准备输入前后，ModelRunner 会决定这一轮 batch 以什么形态执行：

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
    allow_ubatching=(...),
    uniform_decode=uniform_tok_count == self.decode_query_len,
    allow_skip_drafts=scheduler_output.skip_drafts,
)
```

输入包括：

```text
num_reqs
num_tokens
uniform_tok_count
max_query_len
是否使用 cascade attention / skip_compiled
是否启用 ubatching
是否允许 skip_drafts
```

这一步会决定：

```text
是否走 CUDA graph；
是否 padding 到 graph capture size；
是否使用 ubatching；
DP 之间 token 数如何协调；
返回 batch descriptor（batch_desc）与 DPSyncState。
```

所以 ModelRunner 不只是准备 token，它还负责决定“这一批怎么跑得更快”。

---

## 15. slot mapping 和 attention metadata

ModelRunner 会先准备 block table 和 slot mapping：

```python
def prepare_attn(self, input_batch: InputBatch):
    block_tables = self.block_tables.gather_block_tables(
        input_batch.idx_mapping,
        num_reqs_padded=input_batch.num_reqs_after_padding,
        num_computed_tokens=self.req_states.num_computed_tokens.gpu,
    )
    slot_mappings = self.block_tables.compute_slot_mappings(
        input_batch.idx_mapping,
        input_batch.query_start_loc,
        input_batch.positions,
        num_tokens_padded=input_batch.num_tokens_after_padding,
    )
    return block_tables, slot_mappings
```

然后构造 attention metadata：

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
```

这一步是 attention backend 的关键入口。

可以理解为：

```text
Scheduler 只分配逻辑 block；
ModelRunner 把 block table / slot mapping / query lens / prefix 信息转换成 attention backend 可用的 metadata。
```

---

## 16. 生成模型 forward 参数

attention metadata 构造后，ModelRunner 组装 `model_inputs`：

```python
model_inputs = {
    "input_ids": input_ids,
    "positions": input_batch.positions,
    "inputs_embeds": inputs_embeds,
    "intermediate_tensors": None,
    **self.model_state.prepare_inputs(input_batch, self.req_states),
}
```

其中：

```text
input_ids：本轮 token ids；
inputs_embeds：如果请求使用 prompt embeds 或多模态 embeds；
positions：position ids；
intermediate_tensors：PP 场景上游传来的中间张量；
model_state.prepare_inputs()：模型状态特有的额外参数。
```

`inputs_embeds` 的生成路径：

```python
inputs_embeds = self.model_state.prepare_inputs_embeds(
    scheduled_encoder_inputs, input_batch, self.req_states
)
```

它外面包着 EC connector：

```python
with self.ec_connector.maybe_get_output(scheduler_output) as ec_connector_output:
    ...
```

非 first PP rank 会把 `input_ids` / `inputs_embeds` 置空，并用 `pp_handler.prepare_intermediate_tensors()` 准备上游张量：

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

到这一步，ModelRunner 才真正具备调用模型的全部输入。

---

## 17. 真正模型 forward 在这里发生

真正 forward 根据 batch descriptor 分三条路径：

```python
if batch_desc.cg_mode == CUDAGraphMode.FULL:
    model_output = self.cudagraph_manager.run_fullgraph(batch_desc)
elif batch_desc.cg_mode == CUDAGraphMode.PIECEWISE:
    model_output = self.cudagraph_manager.run_pw_graph(
        self.model, model_inputs
    )
else:
    model_output = self.model(**model_inputs)
```

eager / piecewise 路径外面包了 forward context：

```python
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
```

这说明模型 forward 不只是传 `input_ids`，还依赖全局 forward context 中的：

```text
attention metadata；
CUDA graph runtime mode；
batch descriptor；
slot mapping；
ubatch slices；
DP token 数；
encoder-decoder 有 encoder input 时跳过 compiled forward；
padding 标记。
```

因此：

```text
ModelRunner 是模型 forward 的真正编排者。
```

---

## 18. forward 后：PP、pooling、generation 三种分支

forward 得到 `model_output` 后，ModelRunner 会进入 postprocess。

### 18.1 非 last PP rank 返回 IntermediateTensors

如果不是 last pipeline rank：

```python
assert isinstance(model_output, IntermediateTensors)
hidden_states = None
aux_hidden_states = None
output_intermediate_tensors = model_output
```

保存 `execute_model_state` 后返回：

```python
return self.pp_handler.send_positions(
    output_intermediate_tensors, model_inputs["positions"]
)[: input_batch.num_tokens]
```

这表示当前 rank 只负责模型的一部分层，输出中间张量给下一个 PP stage。

### 18.2 pooling model 返回 pooling output

如果是 pooling model，Worker 会在 `execute_model()` 返回 `None` 后调用 `model_runner.pool()`：

```python
pooler_output, finished_mask = self.pooling_runner.pool(
    hidden_states, input_batch, self.req_states
)
```

这类请求不走 token sampling，而是直接返回 pooling output。

### 18.3 generation model 计算 logits

普通 generation 路径不在 `execute_model()` 里采样，而是把 `hidden_states` 存进 `execute_model_state`，等 `sample_tokens()` 再算 logits 并采样。

采样阶段的 logits 计算在 `sample()` 中：

```python
sample_hidden_states = hidden_states[input_batch.logits_indices]
logits = self.model_state.compute_sample_logits(sample_hidden_states)
```

这里说明：

```text
forward 输出 hidden states；
ModelRunner 根据 logits_indices 取需要采样的位置；
再调用 model_state.compute_sample_logits() 得到 logits。
```

---

## 19. execute_model_state：为什么 execute_model 经常返回 None

generation / pooling 路径下，ModelRunner 不一定在 `execute_model()` 中直接采样。

它会保存临时状态：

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

last PP rank 然后：

```python
return None
```

为什么？

因为采样前可能需要 Scheduler 提供 grammar bitmask：

```text
execute_model()
  → forward
  → 返回 None
  → Scheduler.get_grammar_bitmask()
  → sample_tokens(grammar_output)
  → ModelRunnerOutput
```

这就是 `execute_model()` 和 `sample_tokens()` 分阶段的原因。

---

## 20. sample_tokens：从 hidden states 到 ModelRunnerOutput

`sample_tokens()` 入口：

```python
@torch.inference_mode()
@step_eplb_after()
def sample_tokens(
    self, grammar_output: GrammarOutput | None
) -> AsyncModelRunnerOutput | ModelRunnerOutput | None:
```

如果没有 `execute_model_state`，则直接返回 `None`（表示上一次 execute_model 失败）。

正常 generation 路径会取出 `execute_model_state` 并清空：

```python
input_batch = self.execute_model_state.input_batch
attn_metadata = self.execute_model_state.attn_metadata
slot_mappings_by_layer = self.execute_model_state.slot_mappings_by_layer
hidden_states = self.execute_model_state.hidden_states
...
self.execute_model_state = None
```

非 last PP rank 只接收 sampled tokens、更新状态并返回 connector 输出：

```python
all_decode_next = self.pp_handler.receive(
    input_batch, recv_drafts=num_spec_tokens > 0
)
self.postprocess_num_computed_tokens(input_batch)
...
output = ModelRunnerOutput.with_kv_conn_output_only(kv_connector_output)
output = ModelRunnerOutput.with_ec_conn_output(output, ec_connector_output)
return self.kv_connector.add_kv_checksums(output)
```

last PP rank 则采样：

```python
sampler_output, num_sampled, num_rejected = self.sample(
    hidden_states, input_batch, grammar_output
)
```

`sample()` 内部应用 grammar bitmask：

```python
if grammar_output is not None and logits.shape[0] > 0:
    self.structured_outputs_worker.apply_grammar_bitmask(
        logits,
        input_batch,
        grammar_output.structured_output_request_ids,
        grammar_output.grammar_bitmask,
    )
```

然后：

```python
sampler_output = self.sampler(logits, input_batch)
```

spec decode 时改用：

```python
sampler_output = self.rejection_sampler(
    logits, input_batch, self.speculator.draft_logits
)
```

采样后：

```python
self.postprocess_sampled(
    input_batch.idx_mapping,
    sampler_output.sampled_token_ids,
    num_sampled,
    num_rejected,
    input_batch.query_start_loc,
)
```

后续还会处理：

```text
async scheduling 下 PP sampled token 广播；
speculative decoding draft 提案（speculator.propose）；
bookkeeping；
spec decode 后 finalize KV connector；
logprobs / prompt logprobs；
ModelRunnerOutput 构造；
async scheduling 下构造 AsyncOutput。
```

因此采样阶段的职责边界是：

```text
Scheduler：生成 grammar bitmask；
Worker：调用 sample_tokens()；
ModelRunner：应用 grammar bitmask，调用 Sampler / RejectionSampler，更新 worker batch 状态，构造 ModelRunnerOutput。
```

---

## 21. ModelRunnerOutput 包含什么

`ModelRunnerOutput` 定义在 `vllm/v1/outputs.py`：

```python
@dataclass(slots=True)
class ModelRunnerOutput:
    req_ids: list[str]
    sampled_token_ids: list[list[int]] = field(default_factory=list)
    logprobs: LogprobsLists | None = None
    prompt_logprobs_dict: dict[str, LogprobsTensors | None] = field(
        default_factory=dict
    )
    prompt_token_id_logprobs_dict: dict[str, torch.Tensor] = field(
        default_factory=dict
    )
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

它是 Worker / ModelRunner 返回给 Scheduler 的 batch 级执行结果。

字段含义：

| 字段 | 含义 |
|---|---|
| `req_ids` | 本轮输出涉及的 request id 顺序 |
| `sampled_token_ids` | 每个请求本轮生成 token，spec decode 下可能多个 |
| `logprobs` | sampled token logprobs |
| `prompt_logprobs_dict` | prompt logprobs |
| `prompt_token_id_logprobs_dict` | prompt token id 级别的 logprobs |
| `pooler_output` | pooling / embedding 输出 |
| `kv_connector_output` | KV transfer worker 侧输出 |
| `ec_connector_output` | encoder cache transfer 输出 |
| `num_nans_in_logits` | logits NaN 统计 |
| `cudagraph_stats` | CUDA graph 执行统计 |
| `num_drafted_tokens_per_req` | 每个请求提出的 draft token 数 |
| `num_verified_tokens_per_req` | 每个请求送入 target forward 的 draft token 数 |
| `aux_output_connector_output` | aux output connector 输出 |
| `sampling_masks` | return_sampling_mask 打开时的采样掩码 |
| `iteration_records` | 已完成 GPU 计时的迭代记录 |

注意：

```text
ModelRunnerOutput 不是用户输出；
Scheduler.update_from_output() 会把它转成 EngineCoreOutputs；
OutputProcessor 才会最终转成 RequestOutput。
```

---

## 22. ModelRunner 和 Scheduler 的职责边界

### Scheduler 负责

```text
维护 waiting / running 队列；
决定本轮哪些请求执行；
决定每个请求调度多少 token；
分配逻辑 KV blocks；
处理 prefix cache / external KV 命中；
处理 preemption；
构造 SchedulerOutput；
用 ModelRunnerOutput 更新请求状态。
```

### ModelRunner 负责

```text
消费 SchedulerOutput；
维护 worker 侧 RequestState；
构造当前 batch 的 InputBatch；
把逻辑 block ids 变成 block table / slot mapping；
准备模型输入；
构造 attention metadata；
执行 forward / logits / pooling / sampling；
构造 ModelRunnerOutput。
```

边界一句话：

```text
Scheduler 决定“这轮跑什么”，ModelRunner 决定“这轮怎么跑”。
```

---

## 23. ModelRunner 和 Worker 的职责边界

### Worker 负责

```text
初始化 device；
初始化 distributed；
创建 ModelRunner；
调用 ModelRunner.load_model()；
调用 ModelRunner.initialize_kv_cache()；
调用 ModelRunner.execute_model() / sample_tokens() / pool()；
管理 profile、sleep、wake_up、shutdown 等生命周期。
```

### ModelRunner 负责

```text
模型实例和权重；
KV cache tensor；
attention backend；
block table / InputBatch；
请求状态；
forward 输入准备；
模型执行；
sampling；
ModelRunnerOutput。
```

边界一句话：

```text
Worker 是设备侧生命周期壳；ModelRunner 是模型执行内核。
```

---

## 24. ModelRunner 和 Executor 的职责边界

Executor 不直接理解模型输入，也不直接构造 attention metadata。

Executor 负责：

```text
创建 worker；
向所有 worker 广播 execute_model / sample_tokens；
收集输出；
处理 uni / mp / ray / external_launcher 差异。
```

ModelRunner 负责：

```text
单个 worker / rank 上具体如何执行这一轮 SchedulerOutput。
```

所以：

```text
Executor 是调用分发器；
ModelRunner 是被调用后的实际模型执行器。
```

---

## 25. 特殊能力如何插入 ModelRunner 主链路

### 25.1 Structured Output

Structured output 的 grammar bitmask 在 `sample_tokens()` → `sample()` 里应用：

```python
self.structured_outputs_worker.apply_grammar_bitmask(
    logits,
    input_batch,
    grammar_output.structured_output_request_ids,
    grammar_output.grammar_bitmask,
)
```

这说明结构化输出不是 OutputProcessor 后处理，而是在采样前限制 logits。

### 25.2 Speculative Decoding

spec decode 在 `load_model()` 中创建 speculator 和 rejection sampler：

```python
if self.speculative_config is not None:
    if self.is_last_pp_rank:
        self.speculator = init_speculator(
            self.vllm_config, self.device, self.req_states
        )
...
if self.speculative_config is not None:
    self.rejection_sampler = RejectionSampler(
        self.sampler, self.speculative_config, self.device, ...
    )
```

采样后提出 draft tokens：

```python
draft_tokens = self.speculator.propose(...)
...
self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens
self.draft_tokens_handler.set_draft_tokens(
    input_batch, draft_tokens[:, :num_spec_tokens]
)
```

### 25.3 Mamba / hybrid model

Mamba / hybrid 的预处理在 forward 前：

```python
self.model_state.preprocess_state(
    input_batch,
    block_tables,
    self.kv_cache_config,
    self.req_states.num_computed_tokens.gpu,
)
```

采样后的状态后处理通过 `postprocess_sampled()` / `postprocess_num_computed_tokens()` / `model_state.postprocess_state()` 完成。

### 25.4 KV Connector

execute_model 前处理 preemption / metadata：

```python
self.kv_connector.handle_preemptions(scheduler_output)
```

forward 前后：

```python
self.kv_connector.pre_forward(
    scheduler_output, input_batch, attn_metadata=attn_metadata
)
model_output = ...
self.kv_connector.finish_forward()
```

采样后收集 KV connector output：

```python
model_runner_output.kv_connector_output = self.kv_connector.post_forward(
    finished_req_ids, defer_finalize=defer_kv_finalize
)
```

### 25.5 EC Connector / Encoder

encoder 输出通过 `self.ec_connector` 处理：

```python
with self.ec_connector.maybe_get_output(scheduler_output) as ec_connector_output:
    inputs_embeds = self.model_state.prepare_inputs_embeds(
        scheduled_encoder_inputs, input_batch, self.req_states
    )
```

无 token 的 step 则由 `_merge_ec_connector_no_forward()` 把 EC connector 的 no-forward 输出合进空结果。

---

## 26. 一个完整例子：普通 generation 请求

假设一个普通文本生成请求本轮被 Scheduler 调度。

ModelRunner 侧链路：

```text
1. finish_requests() / free_states() / add_requests() / update_requests()
   → 更新 RequestState
   → 更新 block table
   → 更新 num_computed_tokens

2. prepare_inputs()
   → 构造 InputBatch
   → 准备 input_ids / positions / logits_indices

3. prepare_attn()
   → 构造 block table / slot mapping
   → model_state.prepare_attn() 构造 attention metadata

4. model_state.prepare_inputs()
   → 生成 input_ids / inputs_embeds / positions / model_kwargs

5. forward（FULL / PIECEWISE / eager）
   → 模型 forward，得到 hidden states

6. 保存 execute_model_state
   → execute_model() 返回 None

7. sample_tokens(grammar_output)
   → compute_sample_logits()
   → 可选应用 grammar bitmask
   → sampler / rejection_sampler
   → postprocess_sampled()
   → ModelRunnerOutput(sampled_token_ids=...)
```

这就是普通 generation 的完整 ModelRunner 主线。

---

## 27. 一个完整例子：pooling / embedding 请求

如果模型是 pooling model：

```python
self.is_pooling_model = self.model_config.runner_type == "pooling"
```

forward 后不走 sampling，而是由 `pool()` 调用 `pooling_runner.pool()`：

```python
pooler_output, finished_mask = self.pooling_runner.pool(
    hidden_states, input_batch, self.req_states
)
```

因此 pooling 请求链路是：

```text
SchedulerOutput
  → finish/add/update requests
  → prepare_inputs
  → forward
  → pool()
  → ModelRunnerOutput(pooler_output=...)
```

它不会像 generation 那样进入 `sample_tokens()`。

---

## 28. 一个完整例子：Pipeline Parallel 非 last rank

如果启用 PP，当前 rank 不是 last rank，则 forward 后返回中间张量：

```python
assert isinstance(model_output, IntermediateTensors)
output_intermediate_tensors = model_output
...
return self.pp_handler.send_positions(
    output_intermediate_tensors, model_inputs["positions"]
)[: input_batch.num_tokens]
```

然后 Worker 会把这些中间张量发给下一个 PP rank。

所以 PP 非 last rank 的 ModelRunner：

```text
只负责自己这一段模型层的 forward；
不计算最终 logits；
不采样 token；
不直接产生最终 ModelRunnerOutput。
```

最终 logits / sampling 通常发生在 last PP rank。

---

## 29. 容易疑惑的点

### 29.1 ModelRunner 是不是 Worker？

不是。

```text
Worker 持有 ModelRunner；
Worker 接收 Executor RPC；
ModelRunner 执行模型细节。
```

### 29.2 ModelRunner 是不是 Scheduler？

不是。

```text
Scheduler 决定 batch 计划；
ModelRunner 执行 batch 计划。
```

### 29.3 execute_model() 为什么经常返回 None？

因为 generation 路径中，forward 和 sampling 被拆开。

```text
execute_model()：forward / 保存 execute_model_state
sample_tokens()：compute_sample_logits / grammar bitmask / sampling / ModelRunnerOutput
```

### 29.4 RequestState 和 InputBatch 有什么区别？

```text
RequestState：单请求长期状态；
InputBatch：当前 persistent batch 的张量化视图。
```

### 29.5 ModelRunnerOutput 是最终用户输出吗？

不是。

```text
ModelRunnerOutput
  → Scheduler.update_from_output()
  → EngineCoreOutputs
  → OutputProcessor.process_outputs()
  → RequestOutput
```

### 29.6 KV cache 是 Scheduler 管还是 ModelRunner 管？

两者都参与，但层次不同：

```text
Scheduler / KVCacheManager：逻辑 block 分配；
ModelRunner：物理 KV cache tensor、block table、slot mapping、attention backend 使用。
```

---

## 30. 从“回答问题”的角度总结

如果要问：

```text
ModelRunner 在 vLLM V1 里负责什么？
```

可以回答：

```text
ModelRunner 是 Worker 内部真正执行模型的组件。

它接收 SchedulerOutput，先通过 finish_requests() / free_states() / add_requests() / update_requests() 更新 worker 侧 RequestState，
再把本轮 batch 建成 InputBatch，通过 prepare_inputs()、prepare_attn()、model_state.prepare_inputs() 构造模型 forward 所需的 input_ids、positions、block table、slot mapping、attention metadata 和 model_kwargs。
随后它执行模型 forward，
对于 generation 模型在 sample_tokens() 中计算 logits 并采样，
对于 pooling 模型通过 pool() 直接生成 pooling output，
最后构造 ModelRunnerOutput 返回给 Scheduler。
```

职责关系可以概括为：

```text
Executor：负责分发执行调用；
Worker：负责设备侧生命周期和控制面；
ModelRunner：负责一次 batch 的模型执行细节；
Scheduler：负责调度决策和状态账本；
OutputProcessor：负责最终用户输出。
```

---

## 31. 最关键流程图

```text
EngineCore.step()
  → Scheduler.schedule()
  → SchedulerOutput
  → Executor.execute_model()
  → Worker.execute_model()
  → GPUModelRunner.execute_model()
      │
      ├─ finish_requests()
      │    ├─ finished_req_ids 清理
      │    └─ preempted_req_ids 清理
      │
      ├─ free_states()
      │    └─ encoder cache 释放
      │
      ├─ add_requests()
      │    ├─ RequestState.add_request()
      │    ├─ block table / model_state / lora / sampler 初始化
      │    └─ apply_staged_writes()
      │
      ├─ update_requests()
      │    ├─ block ids
      │    ├─ num_computed_tokens
      │    ├─ KV zero
      │    └─ CoW block copy
      │
      ├─ dispatch_cg_and_sync_dp()
      │    ├─ CUDA graph mode
      │    ├─ padding
      │    └─ ubatching
      │
      ├─ prepare_inputs()
      ├─ prepare_attn()
      ├─ model_state.prepare_attn()
      ├─ model_state.prepare_inputs()
      │
      ├─ forward（FULL / PIECEWISE / eager）
      │
      ├─ if non-last PP rank:
      │    └─ return IntermediateTensors
      │
      ├─ if pooling model:
      │    └─ execute_model() 返回 None → pool()
      │
      └─ if generation model:
           ├─ save execute_model_state
           └─ return None
                ↓
           GPUModelRunner.sample_tokens(grammar_output)
             ├─ sample()
             ├─ compute_sample_logits()
             ├─ structured_outputs_worker.apply_grammar_bitmask()
             ├─ sampler / rejection_sampler
             ├─ postprocess_sampled()
             ├─ speculator.propose()
             └─ ModelRunnerOutput / AsyncOutput
```

---

## 32. 最关键对象关系

```text
SchedulerOutput
  Scheduler 发来的本轮执行计划。

RequestState
  ModelRunner 侧保存的单请求长期状态。

InputBatch
  ModelRunner 侧当前 batch 的张量化状态。

AttentionMetadata
  attention backend 需要的执行元数据。

ExecuteModelState
  execute_model() 和 sample_tokens() / pool() 之间暂存的 hidden states / metadata。

ModelRunnerOutput
  ModelRunner 返回给 Scheduler 的 batch 级真实结果。
```

---

## 33. 和后续专题的关系

本篇回答的是 ModelRunner 的总定位。

后续专题可以继续拆：

```text
04_execute_model_flow.md
  详细串起 EngineCore → Executor → Worker → ModelRunner 的 execute_model 调用链。

05_input_batch_and_state_update.md
  详细解释 finish/add/update requests、RequestState、InputBatch。

06_prepare_inputs_and_attention_metadata.md
  详细解释 token ids、positions、block table、slot mapping、attention metadata。

07_model_forward_and_logits.md
  详细解释模型 forward、hidden states、compute_sample_logits、pooling。

08_sampling_and_model_runner_output.md
  详细解释 sample_tokens()、Sampler、grammar、spec decode、ModelRunnerOutput。

09_worker_kv_cache_interaction.md
  详细解释 KV cache tensor、block table、slot mapping、KV connector。
```

最终最小心智模型：

```text
ModelRunner = RequestState 维护 + InputBatch 构造 + 输入张量准备 + attention metadata 构造 + 模型 forward + logits/pooling + sampling + ModelRunnerOutput。
```
