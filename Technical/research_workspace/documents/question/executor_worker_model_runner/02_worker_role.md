# 02. Worker 在 vLLM V1 里负责什么？

源码位置：

- `vllm/v1/worker/worker_base.py`
- `vllm/v1/worker/gpu_worker.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/cpu_worker.py`
- `vllm/v1/executor/abstract.py`

本问题关注：`Worker` 在 Executor / ModelRunner 中间到底负责什么，Worker 如何初始化设备、加载模型、profile 显存、初始化 KV cache、执行 `SchedulerOutput`、处理 pipeline parallel 中间张量、管理 sleep / wake_up / profile / LoRA / shutdown，以及它和 `Executor`、`ModelRunner` 的职责边界。

---

## 0. 梳理规划

参考 Scheduler 文档的写法，本篇按“先定边界，再走主链路，再拆关键能力”的方式梳理 Worker。

要回答的问题分成 8 组：

```text
1. Worker 是哪一层？
2. WorkerBase / WorkerWrapperBase / GPU Worker 分别是什么？
3. Worker 如何被 Executor 创建？
4. Worker 初始化 device、distributed、ModelRunner 的流程是什么？
5. Worker 如何加载模型、profile 显存、初始化 KV cache、warmup / CUDA graph？
6. Worker.execute_model() 如何把 SchedulerOutput 交给 ModelRunner？
7. Worker.sample_tokens()、LoRA、profile、sleep / wake_up、shutdown 如何转发？
8. Worker 和 Executor / ModelRunner / Scheduler 的边界是什么？
```

阅读顺序建议：

```text
worker_base.py
  → gpu_worker.py 的 Worker.__init__ / init_device / load_model
  → gpu_worker.py 的 determine_available_memory / initialize_from_config / compile_or_warm_up_model
  → gpu_worker.py 的 execute_model / sample_tokens
  → gpu/model_runner.py 的 GPUModelRunner.execute_model / sample_tokens
```

本篇不会展开 `ModelRunner` 内部的输入准备、attention metadata、forward、sampling 细节，这些留给后续：

```text
03_model_runner_role.md
04_execute_model_flow.md
05_input_batch_and_state_update.md
06_prepare_inputs_and_attention_metadata.md
07_model_forward_and_logits.md
08_sampling_and_model_runner_output.md
09_worker_kv_cache_interaction.md
```

---

## 1. 一句话回答

Worker 是 vLLM V1 执行层的“设备侧承载对象”。

它不负责调度策略，也不直接决定本轮哪些请求执行；这些由 Scheduler 完成。它也不把 `SchedulerOutput` 细拆成 token ids、positions、attention metadata；这些由 ModelRunner 完成。

Worker 的核心职责是：

```text
接收 Executor 发来的 RPC；
初始化设备和分布式环境；
创建并持有 ModelRunner；
加载模型权重；
profile 可用显存；
初始化 KV cache；
做 warmup / CUDA graph capture；
执行 execute_model / sample_tokens；
管理 profile、sleep、wake_up、LoRA、weight transfer、shutdown 等设备侧生命周期能力。
```

最小链路是：

```text
EngineCore
  → model_executor.execute_model(scheduler_output)
  → Executor.collective_rpc("execute_model")
  → Worker.execute_model(scheduler_output)
  → ModelRunner.execute_model(scheduler_output, intermediate_tensors)
  → ModelRunnerOutput / IntermediateTensors / None
```

所以可以这样记：

```text
Executor 负责分发；
Worker 负责设备侧承载和生命周期；
ModelRunner 负责真正把 SchedulerOutput 变成模型执行。
```

---

## 2. Worker 在执行链路中的位置

从 EngineCore 视角看，执行层入口是 `model_executor`：

```python
self.model_executor = executor_class(vllm_config)
```

KV cache 初始化完成后，EngineCore 再创建 Scheduler：

```python
kv_cache_config = self._initialize_kv_caches(vllm_config)
...
self.scheduler: SchedulerInterface = Scheduler(
    vllm_config=vllm_config,
    kv_cache_config=kv_cache_config,
    ...
)
```

一轮执行时，EngineCore 不直接找 Worker，而是调用 Executor：

```text
EngineCore.step()
  → Scheduler.schedule()
  → SchedulerOutput
  → model_executor.execute_model(scheduler_output)
  → Worker.execute_model()
  → ModelRunner.execute_model()
```

Executor 的 `execute_model()` 本质上是 RPC 到 Worker：

```python
output = self.collective_rpc(
    "execute_model", args=(scheduler_output,), non_block=non_block
)
return output[0]
```

这说明 Worker 的上游是 Executor，下游是 ModelRunner：

```text
Executor
  → Worker
  → ModelRunner
```

Worker 处在“执行分发”和“模型运行”之间。

---

## 3. WorkerBase：Worker 的统一接口

`WorkerBase` 是不同硬件 Worker 的抽象接口。

源码注释说明：

```python
class WorkerBase:
    """Worker interface that allows vLLM to cleanly separate implementations for
    different hardware. Also abstracts control plane communication, e.g., to
    communicate request metadata to other workers.
    """
```

它保存了通用配置：

```python
self.vllm_config = vllm_config
self.model_config = vllm_config.model_config
self.cache_config = vllm_config.cache_config
self.lora_config = vllm_config.lora_config
self.load_config = vllm_config.load_config
self.parallel_config = vllm_config.parallel_config
self.scheduler_config = vllm_config.scheduler_config
self.device_config = vllm_config.device_config
self.speculative_config = vllm_config.speculative_config
self.observability_config = vllm_config.observability_config
self.kv_transfer_config = vllm_config.kv_transfer_config
self.compilation_config = vllm_config.compilation_config
```

同时记录 rank 信息和设备槽位：

```python
self.parallel_config.rank = rank
self.local_rank = local_rank
self.rank = rank
self.distributed_init_method = distributed_init_method
self.is_driver_worker = is_driver_worker

self.device: torch.device | None = None
self.model_runner: nn.Module | None = None
```

并定义了 Worker 必须实现或暴露的核心能力：

```text
get_kv_cache_layer_configs()
set_mamba_block_size()
get_supported_kv_cache_layouts()
set_kv_cache_layout()
compile_or_warm_up_model()
extensible_kv_cache_unsupported_reason()
disable_extensible_kv_cache()
extend_kv_cache()
check_health()
next_kv_transfer_poll_time()
poll_kv_transfers()
probe_forward()
notify_kv_cache_ready()
synchronize_device()
init_device()
load_model()
execute_model()
sample_tokens()
add_lora() / remove_lora() / pin_lora() / list_loras()
reset_mm_cache()
flush_aux_output()
release_late_interaction_query_cache()
get_model()
supports_draft_weight_updates()
has_incomplete_weight_update()
apply_model()
get_model_inspection()
shutdown()
```

其中执行相关接口是：

```python
def execute_model(
    self, scheduler_output: SchedulerOutput
) -> ModelRunnerOutput | AsyncModelRunnerOutput | None:
    """If this method returns None, sample_tokens should be called immediately after
    to obtain the ModelRunnerOutput.

    Note that this design may be changed in future if/when structured outputs
    parallelism is re-architected.
    """
```

以及：

```python
def sample_tokens(
    self, grammar_output: GrammarOutput
) -> ModelRunnerOutput | AsyncModelRunnerOutput:
    """Should be called immediately after execute_model iff it returned None."""
```

这两个注释很关键：

```text
Worker.execute_model() 可能不直接返回 ModelRunnerOutput；
如果返回 None，EngineCore / Executor 随后要调用 sample_tokens() 拿输出。
```

这个设计主要服务于：

```text
forward / logits 和 grammar bitmask / sampling 分阶段执行。
```

注意：`determine_available_memory()` 和 `initialize_from_config()` 并不在 `WorkerBase` 里声明，它们是具体 `Worker` 提供、由 Executor 按方法名 RPC 调用的接口。

---

## 4. WorkerWrapperBase：Worker 进程里的懒初始化包装

`WorkerWrapperBase` 不是 Worker 本体，而是 Executor / worker process 侧的包装器。

源码注释：

```python
class WorkerWrapperBase:
    """This class represents one process in an executor/engine. It is responsible
    for lazily initializing the worker and handling the worker's lifecycle.
    We first instantiate the WorkerWrapper, which remembers the worker module
    and class name. Then, when we call `update_environment_variables`, and the
    real initialization happens in `init_worker`.
    """
```

它的作用是：

```text
1. 保存 rpc_rank / global_rank；
2. 根据 parallel_config.worker_cls 动态解析 Worker 类；
3. 加载插件、注册平台 Triton kernel override；
4. 注入 worker extension；
5. 创建多模态 receiver cache；
6. 真正实例化 Worker；
7. 把 initialize_from_config / init_device / execute_model 等调用转发给 Worker。
```

`worker_cls` 只接受字符串：

```python
worker_class: type[WorkerBase] = resolve_obj_by_qualname(
    parallel_config.worker_cls
)
```

如果传入类对象会直接报错，要求用户改成“模块里的限定名”。

真正创建 Worker 的地方：

```python
with set_current_vllm_config(self.vllm_config):
    # To make vLLM config available during worker initialization
    self.worker = worker_class(**kwargs)
```

执行入口转发也在 wrapper 中：

```python
def execute_model(
    self, scheduler_output: SchedulerOutput
) -> ModelRunnerOutput | AsyncModelRunnerOutput | None:
    self._apply_mm_cache(scheduler_output)

    return self.worker.execute_model(scheduler_output)
```

这里还有一个多模态细节：

```python
for req_data in scheduler_output.scheduled_new_reqs:
    req_data.mm_features = mm_cache.get_and_update_features(
        req_data.mm_features
    )
```

也就是说，Wrapper 在把 `SchedulerOutput` 交给 Worker 前，可能会把 EngineCore 侧传来的多模态特征替换为 worker receiver cache 中的版本。

另外，`initialize_from_config(kv_cache_configs)` 会按 `global_rank` 取出属于本 rank 的配置：

```python
kv_cache_config = kv_cache_configs[self.global_rank]
```

---

## 5. GPU Worker 是什么

GPU Worker 的具体类是：

```python
class Worker(WorkerBase):
```

它继承 `WorkerBase`，代表一个 GPU 设备侧执行实体。CPU 后端则是 `CPUWorker(Worker)`，复用同一套设备生命周期框架。

它在 `__init__()` 中做的是轻量初始化：

```text
super().__init__(...)
torch.set_float32_matmul_precision(...)
self.elastic_ep_executor = self._make_elastic_ep_executor()
self.worker_sentinel = WorkerSentinel(...)    # 仅开启 fault tolerance 时
self.weight_transfer_engine = None            # 在 load_model 中创建
self._weight_update_active = False
self._incomplete_weight_updates: set[bool] = set()
self._kv_cache_reclaimable = False
self._weight_update_kv_cache_loan = ExitStack()
self.profiler = None
self.profiler_config = vllm_config.profiler_config
self._pp_transport = None                     # 在 load_model 中选择
self._sleep_mode_backend = None               # 首次 sleep/wake 时解析
self.iteration_timer = make_iteration_timer(vllm_config, rank)
```

注意：这里还没有真正创建 device、加载模型、分配 KV cache。

GPU Worker 的重活分布在后续几个阶段：

```text
init_device()：初始化 CUDA device / distributed / ModelRunner；
load_model()：加载权重，创建 PP transport 与 weight transfer engine；
determine_available_memory()：profile 可用于 KV cache 的显存；
initialize_from_config()：分配 KV cache；
compile_or_warm_up_model()：warmup / CUDA graph capture；
execute_model()：执行 SchedulerOutput；
sample_tokens()：采样并返回 ModelRunnerOutput；
shutdown()：释放资源。
```

---

## 6. Worker 如何被 Executor 创建

### 6.1 UniProcExecutor 路径

单进程执行器创建一个 driver worker：

```python
self.driver_worker = WorkerWrapperBase(rpc_rank=0)
```

然后准备参数：

```python
kwargs = dict(
    vllm_config=self.vllm_config,
    local_rank=local_rank,
    rank=rank,
    distributed_init_method=distributed_init_method,
    is_driver_worker=True,
    shared_worker_lock=Lock(),
)
```

初始化顺序是：

```python
set_worker_net_device(local_rank, self.vllm_config)
self.driver_worker.init_worker(all_kwargs=[kwargs])
self.driver_worker.init_device()
...
self.driver_worker.load_model()
```

如果开启 `VLLM_ELASTIC_EP_SCALE_UP_LAUNCH`，则改成 `elastic_ep_execute("load_model")`。

所以 UniProc 路径是：

```text
UniProcExecutor._init_executor()
  → WorkerWrapperBase(rpc_rank=0)
  → init_worker()
  → Worker(...)
  → init_device()
  → load_model()
```

### 6.2 MultiprocExecutor 路径

多进程执行器会创建多个 worker 进程。

类定义：

```python
class MultiprocExecutor(Executor):
    supports_pp: bool = True
```

初始化时会根据 TP / PP / PCP 等并行度计算 world size：

```python
tp_size, pp_size, pcp_size = self._get_parallel_sizes()
assert self.world_size == tp_size * pp_size * pcp_size
```

并创建用于广播 `SchedulerOutput`、收集 `ModelRunnerOutput` 的消息队列：

```python
# Initialize worker and set up message queues for SchedulerOutputs
# and ModelRunnerOutputs
```

因此，多进程路径可以理解为：

```text
MultiprocExecutor
  → WorkerProc.make_worker_process()
  → 每个进程里 WorkerWrapperBase(rpc_rank=local_rank, global_rank=rank)
  → 每个 Worker 绑定一个 rank / local_rank
  → collective_rpc 广播控制调用
  → worker busy loop 执行 execute_model / sample_tokens
```

`WorkerProc` 还会在 busy loop 中穿插 KV transfer 轮询：

```python
while (poll_time := self.worker.next_kv_transfer_poll_time()) is not None:
    ...
    self.worker.poll_kv_transfers()
```

---

## 7. init_device：Worker 初始化设备和分布式环境

GPU Worker 的设备初始化入口是：

```python
@instrument(span_name="Init device")
def init_device(self):
```

### 7.1 选择 CUDA device

只有 `device_config.device_type == "cuda"` 才走这条路径，否则直接抛 `Unsupported device type`。

选择设备时，Worker 会根据 local rank / DP rank 修正 device index：

```python
self.local_rank = parallel_config.get_local_gpu_index(self.local_rank)
...
visible_device_index = (
    current_platform.logical_device_id_to_visible_device_id(self.local_rank)
)
self.device = torch.device(f"cuda:{visible_device_index}")
torch.accelerator.set_device_index(self.device)
current_stream()
```

并检查 dtype 是否被当前平台支持：

```python
current_platform.check_if_supports_dtype(self.model_config.dtype)
```

### 7.2 初始化分布式环境

Worker 会在 memory snapshot 前初始化分布式环境：

```python
init_worker_distributed_environment(
    self.vllm_config,
    self.rank,
    self.distributed_init_method,
    self.local_rank,
    current_platform.dist_backend,
)
```

源码注释说明为什么要在 snapshot 前做：

```text
Initialize the distributed environment BEFORE taking
memory snapshot
This ensures NCCL buffers are allocated before we measure
available memory
```

`init_worker_distributed_environment()` 内部会：

```python
init_batch_invariance()
override_envs_for_eplb(...)
set_custom_all_reduce(...)
init_distributed_environment(...)
ensure_model_parallel_initialized(
    tensor_parallel_size,
    pipeline_parallel_size,
    prefill_context_parallel_size,
    decode_context_parallel_size,
)
ensure_ec_transfer_initialized(vllm_config)
```

### 7.3 设置随机种子和显存快照

Worker 设置随机种子：

```python
set_random_seed(self.model_config.seed)
```

然后做一系列“让基线稳定”的动作：初始化 localized resources、提前创建 cuBLAS / cuBLASLt handle、`freeze_gc_heap()`、`torch.accelerator.empty_cache()`。

之后读取外部权重占用并记录初始显存：

```python
with self._external_weight_charges.track():
    external_weight_memory = get_model_loader(
        self.load_config
    ).get_external_weight_memory(self.vllm_config)

self.init_snapshot = init_snapshot = MemorySnapshot(device=self.device)
if self.cache_config.enable_extensible_kv_cache:
    self.init_free_memory = current_platform.free_device_memory(self.device)
self.requested_memory = request_memory(
    init_snapshot, self.cache_config, external_weight_memory
)
```

这个 snapshot 会在 `determine_available_memory()` 中用于计算 KV cache 可用显存。

### 7.4 创建 ModelRunner

记录显存快照后，Worker 初始化 workspace manager，再创建 ModelRunner：

```python
init_workspace_manager(
    self.device,
    num_ubatches,
    _num_workspace_lanes(self.vllm_config),
    alloc_context=lambda: self._maybe_get_memory_pool_context("workspace"),
)
with self._maybe_get_memory_pool_context(tag="runtime"):
    self.model_runner: GPUModelRunner = self._make_model_runner()
```

`_make_model_runner()` 决定具体 runner：

```python
if self.vllm_config.is_mm_encoder_only:
    return MMEncoderModelRunner(self.vllm_config, self.device)
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
return GPUModelRunner(self.vllm_config, self.device)
```

这说明：

```text
Worker 持有 ModelRunner；
真正的输入准备、forward、sampling 后面都交给 ModelRunner。
```

---

## 8. load_model：Worker 让 ModelRunner 加载模型权重

Worker 的 `load_model()` 很薄，核心是调用 ModelRunner：

```python
def load_model(self, *, load_dummy_weights: bool = False) -> None:
    with (...):
        self.model_runner.load_model(load_dummy_weights=load_dummy_weights)
```

除了加载权重，它还会：

```text
- 释放 checkpoint page cache（release_weight_page_cache 且不是 dummy 权重）；
- 外部权重回退后重算 requested_memory；
- PP 场景创建 self._pp_transport = create_pp_transport(...)；
- 启动 EC transfer worker services；
- 若配置了 weight_transfer_config，创建 self.weight_transfer_engine；
- 设置 runtime 线程数。
```

weight transfer engine 的创建：

```python
if self.vllm_config.weight_transfer_config is not None:
    self.weight_transfer_engine = WeightTransferEngineFactory.create_engine(
        self.vllm_config.weight_transfer_config,
        self.vllm_config,
        self.device,
        self.model_runner.get_model(),
    )
```

真正加载模型发生在 `GPUModelRunner.load_model()`：

```python
model_loader = get_model_loader(self.vllm_config.load_config)
self.model = model or model_loader.load_model(
    vllm_config=self.vllm_config,
    model_config=self.vllm_config.model_config,
)
```

如果启用 LoRA，会包装模型：

```python
if self.lora_config:
    self.model = self.load_lora_model(
        self.model, self.vllm_config, self.device
    )
```

如果启用 speculative decoding 的 draft model，会通过 `self.speculator` 加载：

```python
if isinstance(self.speculator, DraftModelSpeculator):
    with self.draft_context(), self.jit_warmup_registry.activate():
        self.speculator.load_model(self.model)
```

加载后会记录模型内存，并初始化 model state、sampler / rejection sampler、pooling runner、EPLB、PP intermediate tensors 和 offloader：

```python
self.model_memory_usage = m.consumed_memory
...
self.model_state = init_model_state(
    self.vllm_config, self.model, self.encoder_cache, self.device
)
```

因此：

```text
Worker.load_model() 负责生命周期入口；
GPUModelRunner.load_model() 负责真正模型实例化、权重加载和 runner 内各组件的建立。
```

---

## 9. determine_available_memory：Worker 负责 profile 可用 KV cache 显存

Worker 通过 `determine_available_memory()` 计算可用于 KV cache 的显存：

```python
@torch.inference_mode()
def determine_available_memory(self) -> int:
    """Profiles the peak memory usage of the model to determine how much
    memory can be used for KV cache without OOMs.
    ...
    """
```

如果用户显式设置了 `kv_cache_memory_bytes`，仍然会做一次 profile run 来编译模型：

```python
if kv_cache_memory_bytes := self.cache_config.kv_cache_memory_bytes:
    # still need a profile run which compiles the model for
    # max_num_batched_tokens
    with set_current_vllm_config(self.vllm_config):
        self.model_runner.profile_run(
            randomize_inputs=self.randomize_dummy_inputs
        )
        self._reserve_dbo_workspaces()
    ...
    return reserve_mm_ipc_gpu_memory(kv_cache_memory_bytes, ...)
```

普通情况下，Worker 会执行 dummy forward profile，并在需要时估算 CUDA graph 显存：

```python
with memory_profiling(
    self.init_snapshot,
    weights_memory=int(self.model_runner.model_memory_usage),
) as profile_result:
    self.model_runner.profile_run(randomize_inputs=self.randomize_dummy_inputs)
    self._reserve_dbo_workspaces()

...
if may_capture_graphs and envs.VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS:
    cudagraph_memory_estimate = self.model_runner.profile_cudagraph_memory()
```

然后计算：

```python
self.available_kv_cache_memory_bytes = (
    self.requested_memory
    - profile_result.non_kv_cache_memory
    - cudagraph_memory_estimate
)
```

所以 profile 阶段的含义是：

```text
先估算权重、激活、非 torch 内存、CUDA graph 等非 KV 开销；
再从目标可用显存中扣掉这些开销；
剩下的才是 KV cache 可以用的空间。
```

这个值会被 EngineCore 用来生成 `KVCacheConfig`，再传回 Worker 初始化 KV cache。

---

## 10. initialize_from_config：Worker 分配 KV cache

KV cache 初始化入口：

```python
@instrument(span_name="Allocate KV cache")
def initialize_from_config(self, kv_cache_config: KVCacheConfig) -> None:
    """Allocate GPU KV cache with the specified kv_cache_config."""
```

它先把 profile 后的 block 数写回本地 cache config：

```python
self.cache_config.num_gpu_blocks = kv_cache_config.num_blocks
```

并把 EngineCore 解析出的 layout / block 粒度同步到本地：

```python
record_kv_cache_layout(self.cache_config, kv_cache_config.kv_cache_layout)
self.cache_config.hash_block_size = kv_cache_config.hash_block_size
self.cache_config.cache_hit_alignment_tokens = ...
```

然后初始化 KV transfer（extensible KV cache 场景延后到 `extend_kv_cache()`）：

```python
if self.cache_config.enable_extensible_kv_cache:
    ...
    self._kv_cache_config = kv_cache_config
else:
    ensure_kv_transfer_initialized(self.vllm_config, kv_cache_config)
```

再让 ModelRunner 初始化 KV cache，并在需要时初始化 KV-zero metadata：

```python
self.model_runner.initialize_kv_cache(
    kv_cache_config, kv_cache_allocation_context=allocation_context
)
...
if kv_cache_config.needs_kv_cache_zeroing and hasattr(
    self.model_runner, "_init_kv_zero_meta"
):
    self.model_runner._init_kv_zero_meta()
```

`GPUModelRunner.initialize_kv_cache()` 内部会：

```text
1. 保存 kv_cache_config，必要时创建 ExtensibleKVCache；
2. 计算每个 KV cache group 的 block table 宽度；
3. 处理 draft / target attention layer 集合；
4. 初始化 attention backend，得到 attn_groups / kernel_block_sizes；
5. 创建或接入 adaptive verification manager；
6. 创建 BlockTables；
7. 创建 ubatch runner、初始化 Mamba backend；
8. 解析 cudagraph mode，创建 ModelCudaGraphManager；
9. 分配 KV cache tensors；
10. 初始化 model_state 的 KV 相关状态；
11. 创建 KV connector / aux output connector。
```

所以：

```text
Scheduler 负责 KV block 的逻辑分配；
Worker / ModelRunner 负责物理 KV cache tensor 的创建和使用。
```

---

## 11. compile_or_warm_up_model：Worker 做 warmup 和 CUDA graph capture

Worker 的 warmup 入口：

```python
@instrument(span_name="Warmup (GPU)")
def compile_or_warm_up_model(self) -> CompilationTimes:
```

主要做这些事：

```text
1. 根据 compilation config 计算 warmup sizes；
2. 对这些 size 做 dummy run，触发 compile / kernel 初始化；
3. 调 kernel_warmup；
4. 需要时跑 warmup_kernels；
5. capture CUDA graph；
6. last PP rank 预热 sampler（非 pooling 模型）；
7. 重置随机种子；
8. 触发 inductor lazy init；
9. 启动 JIT monitor；
10. freeze worker heap，减少 GC 影响；
11. 启用 VLLM_GPU_SYNC_CHECK 后续检查；
12. extensible KV cache 场景测量可提交 block 数。
```

部分关键代码：

```python
for size in sorted(warmup_sizes, reverse=True):
    logger.info("Compile and warming up model for size %d", size)
    self.model_runner._dummy_run(
        size,
        skip_eplb=True,
        remove_lora=False,
        randomize_inputs=self.randomize_dummy_inputs,
    )
...
kernel_warmup(self)
...
if not self.model_config.enforce_eager:
    with self._get_cudagraph_capture_context():
        cuda_graph_memory_bytes = self.model_runner.capture_model()
```

last PP rank 还会预热 sampler：

```python
_, sample_hidden_states = self.model_runner._dummy_run(
    num_tokens=max_num_reqs, skip_eplb=True
)
if get_pp_group().is_last_rank:
    self.model_runner._dummy_sampler_run(hidden_states=sample_hidden_states)
```

因此，Worker 的初始化不是“加载完模型就结束”，而是：

```text
load weights
  → profile memory
  → allocate KV cache
  → warmup kernels
  → CUDA graph capture
  → sampler buffer 预热
```

返回值是：

```python
CompilationTimes(
    language_model=...,
    encoder=...,
    num_kv_blocks=...,
)
```

---

## 12. execute_model：Worker 如何执行 SchedulerOutput

Worker 的执行入口是：

```python
@torch.inference_mode()
@with_gpu_sync_check
@start_iteration_timing
def execute_model(
    self, scheduler_output: "SchedulerOutput"
) -> ModelRunnerOutput | AsyncModelRunnerOutput | None:
```

### 12.1 等待上一次 pipeline parallel 发送完成

开头先处理上一次非阻塞 PP send：

```python
if self._pp_transport is not None:
    self._pp_transport.wait_sends()
```

含义：

```text
如果上一次这个 worker 作为非 last PP rank 异步发送了 intermediate tensors，
下一次执行前要确保发送完成，避免中间张量生命周期或通信顺序出问题。
```

### 12.2 判断是否有 forward pass

```python
forward_pass = scheduler_output.total_num_scheduled_tokens > 0
```

如果本轮没有 token，ModelRunner 会返回空输出或仅处理 KV connector 输出。

### 12.3 pipeline parallel 接收中间张量

如果启用 PP，且当前 rank 不是 first rank，会接收上游 intermediate tensors：

```python
if forward_pass and not get_pp_group().is_first_rank:
    assert self._pp_transport is not None
    intermediate_tensors = self._pp_transport.recv(get_pp_group())
```

### 12.4 调用 ModelRunner.execute_model()

核心调用：

```python
with self.annotate_profile(scheduler_output):
    output = self.model_runner.execute_model(
        scheduler_output, intermediate_tensors
    )
    if self.model_runner.is_pooling_model and output is None:
        output = self.model_runner.pool()
    if isinstance(
        output, ModelRunnerOutput | AsyncModelRunnerOutput | NoneType
    ):
        return output
```

注意 pooling 分支：如果 ModelRunner 返回 `None` 且是 pooling model，Worker 会调用 `model_runner.pool()` 生成最终输出。

### 12.5 非 last PP rank 发送中间张量

如果返回的是 `IntermediateTensors`，说明当前不是 last PP rank，需要发给下一个 PP stage：

```python
assert isinstance(output, IntermediateTensors)
...
self._pp_transport.send(output.tensors, get_pp_group())

if self.model_runner.is_pooling_model:
    return self.model_runner.pool()
return None
```

因此，Worker.execute_model() 的返回值有几种情况：

| 返回值 | 含义 |
|---|---|
| `ModelRunnerOutput` | 本轮已经完成 forward / sampling / pooling，可返回 Scheduler |
| `AsyncModelRunnerOutput` | 异步输出包装，Executor 后续取结果 |
| `None` | 要么需要随后 `sample_tokens()`，要么当前 PP rank 只是发送 intermediate tensors |
| `IntermediateTensors` | ModelRunner 返回给 Worker，Worker 会发送给下一个 PP rank，不直接回 EngineCore |

---

## 13. Worker.execute_model() 和 GPUModelRunner.execute_model() 的关系

Worker 只是执行入口，真正把 `SchedulerOutput` 变成模型输入的是 `GPUModelRunner.execute_model()`。

ModelRunner 的入口：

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

它首先更新 worker 侧请求状态：

```python
self.kv_connector.handle_preemptions(scheduler_output)
if not dummy_run:
    self.draft_tokens_handler.begin_step(scheduler_output)
    has_forward = scheduler_output.total_num_scheduled_tokens > 0
    self.update_pp_decode_requests(has_forward)
    self.finish_requests(scheduler_output)
    self.free_states(scheduler_output)
    self.add_requests(scheduler_output)
    self.update_requests(scheduler_output)
    ...
```

如果本轮无 token：

```python
if scheduler_output.total_num_scheduled_tokens == 0:
    empty_output = self.kv_connector.no_forward(scheduler_output)
    output = self._merge_ec_connector_no_forward(scheduler_output, empty_output)
    return self.kv_connector.add_kv_checksums(output)
```

普通有 token 的流程包括：

```text
gather_batch_req_state()
  → dispatch_cg_and_sync_dp()
  → prepare_inputs()
  → prepare_attn()
  → model_state.preprocess_state()
  → LoRA 激活
  → model_state.prepare_inputs_embeds() / ec_connector.maybe_get_output()
  → model_state.prepare_inputs()
  → PP intermediate tensors 准备
  → eplb.prepare_forward()
  → cudagraph / ubatch / eager forward
  → kv_connector.finish_forward()
  → 保存 ExecuteModelState
  → return None
```

关键代码：

```python
input_batch = self.prepare_inputs(
    scheduler_output, batch_req_state, batch_desc, num_active_loras
)
block_tables, slot_mappings = self.prepare_attn(input_batch)
...
attn_metadata = self.model_state.prepare_attn(...)
...
model_inputs = {
    "input_ids": input_ids,
    "positions": input_batch.positions,
    "inputs_embeds": inputs_embeds,
    "intermediate_tensors": None,
    **self.model_state.prepare_inputs(input_batch, self.req_states),
}
```

真正 forward 根据 batch descriptor 走三条路：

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

如果是 last PP rank 且使用 aux hidden states，会拆出 hidden_states / aux_hidden_states；否则非 last rank 得到 `IntermediateTensors`。

然后保存临时状态：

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

非 last PP rank 返回：

```python
return self.pp_handler.send_positions(
    output_intermediate_tensors, model_inputs["positions"]
)[: input_batch.num_tokens]
```

last rank 则返回 `None`。

这解释了为什么 WorkerBase 说：

```text
如果 execute_model() 返回 None，后面要马上调用 sample_tokens()。
```

因为 generation 路径中，ModelRunner 可能先完成 forward，并把采样所需状态存在 `execute_model_state` 中，等 EngineCore 拿到 grammar bitmask 后再采样。

---

## 14. sample_tokens：Worker 如何触发采样

Worker 的 `sample_tokens()` 非常薄：

```python
@torch.inference_mode()
@with_gpu_sync_check
@finish_iteration_timing
def sample_tokens(
    self, grammar_output: "GrammarOutput | None"
) -> ModelRunnerOutput | AsyncModelRunnerOutput:
    return self.model_runner.sample_tokens(grammar_output)
```

真正采样在 `GPUModelRunner.sample_tokens()`。

入口：

```python
@torch.inference_mode()
@step_eplb_after()
def sample_tokens(
    self, grammar_output: GrammarOutput | None
) -> AsyncModelRunnerOutput | ModelRunnerOutput | None:
```

如果没有 `execute_model_state`，说明上一次 `execute_model()` 失败或没有采样状态，直接返回 `None`：

```python
if self.execute_model_state is None:
    # The prior execute_model call must have failed.
    return None
```

正常路径会取出 `execute_model_state` 并清空：

```python
input_batch = self.execute_model_state.input_batch
attn_metadata = self.execute_model_state.attn_metadata
...
self.execute_model_state = None
```

非 last PP rank 会接收 last rank 广播的 sampled tokens，更新本地状态，并只返回 KV / EC connector 输出：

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

last PP rank 则真正采样：

```python
sampler_output, num_sampled, num_rejected = self.sample(
    hidden_states, input_batch, grammar_output
)
```

`sample()` 内部会：

```text
- 可选 batch-sharded sampling；
- 用 model_state.compute_sample_logits() 计算 logits；
- 应用 masked_token_ids；
- 通过 structured_outputs_worker.apply_grammar_bitmask() 应用 grammar；
- 调 sampler 或 rejection_sampler；
- 需要时 gather 各 TP rank 的 sampler 输出。
```

采样后：

```text
- PP broadcast sampled tokens；
- 计算 prompt logprobs；
- 构造 ModelRunnerOutput 与 AsyncOutput；
- postprocess_sampled() 更新请求状态；
- speculator.propose() 提出 draft tokens；
- draft_tokens_handler.set_draft_tokens()；
- kv_connector.post_forward() / finalize_step()；
- 返回 add_kv_checksums(async_output)。
```

因此采样阶段的职责边界是：

```text
Scheduler：生成 grammar bitmask；
Worker：调用 sample_tokens()；
ModelRunner：应用 grammar bitmask，调用 Sampler，更新 worker batch 状态，构造 ModelRunnerOutput。
```

---

## 15. profile / sleep / wake_up：Worker 的设备侧控制能力

### 15.1 profile

Worker 的 profile 入口：

```python
def profile(
    self,
    is_start: bool = True,
    profile_prefix: str | None = None,
    *,
    delay_iterations: int | None = None,
    max_iterations: int | None = None,
    profiler_kwargs: dict | None = None,
):
```

如果没配置 profiler，会直接报错：

```python
if self.profiler_config is None or self.profiler_config.profiler is None:
    raise RuntimeError(...)
```

start 时会根据 rank 生成 trace name，并在首次 start 时创建 profiler wrapper：

```python
rank_suffix = get_worker_rank_suffix(global_rank=self.rank)
...
self.profiler = create_worker_profiler(
    self.profiler_config,
    worker_name=trace_name,
    local_rank=self.local_rank,
    profiler_kwargs=profiler_kwargs,
)
```

`profile_config.profiler` 支持 torch / cuda / proton 等，由 `create_worker_profiler` 统一创建。

### 15.2 sleep

Worker 的 sleep：

```python
def sleep(self, level: int = 1) -> None:
```

它先通知 model loader，再通过 sleep mode backend 暂停对应内存资源：

```python
if loader := _bound_model_loader(self.model_runner):
    loader.on_sleep(level)
...
self.sleep_mode_backend.suspend(discardable)
```

如果是 level 2，会先计算可丢弃参数集合：

```python
discardable = (
    self._discardable_parameters(self.model_runner.model)
    if level == 2
    else set()
)
```

`_discardable_parameters()` 会保留 `sleep_preserve_parameter_names` 命中的参数，其余参数存储允许被释放。

sleep 还会处理 KV transfer group 与 extensible KV cache：

```python
if has_kv_transfer_group():
    get_kv_transfer_group().unregister_kv_caches()
extensible_kv_cache = getattr(self.model_runner, "extensible_kv_cache", None)
if extensible_kv_cache is not None:
    extensible_kv_cache.release_physical()
```

### 15.3 wake_up

Worker 的 wake_up：

```python
def wake_up(self, tags: list[str] | None = None) -> None:
```

它会通过 sleep mode backend 恢复资源：

```python
self.sleep_mode_backend.resume(tags)
```

如果唤醒 KV cache，会先恢复 extensible KV cache，再让 connector 重新注册：

```python
wake_kv_cache = tags is None or "kv_cache" in tags
if extensible_kv_cache is not None and wake_kv_cache:
    extensible_kv_cache.recommit()
if has_kv_transfer_group() and wake_kv_cache:
    get_kv_transfer_group().restore_kv_caches()
```

最后同步设备并通知 model loader：

```python
self.synchronize_device()
if loader := _bound_model_loader(self.model_runner):
    loader.on_wake_up(tags)
```

### 15.4 discard

Worker 还提供 `discard(tags)`：

```python
self.sleep_mode_backend.discard(tags)
```

它用于丢弃某些 tag 对应的资源（例如暂停后丢弃 KV cache），并把对应 tag 记为 sleeping。

所以 sleep / wake_up / discard 是典型的 Worker 职责：

```text
EngineCore / Executor 发起控制；
Worker 操作设备内存和 ModelRunner 状态。
```

---

## 16. LoRA / reset cache / weight transfer：Worker 作为控制 API 转发点

Worker 提供 LoRA 控制接口：

```python
def add_lora(self, lora_request: LoRARequest) -> bool:
    return self.model_runner.add_lora(lora_request)

def remove_lora(self, lora_id: int) -> bool:
    return self.model_runner.remove_lora(lora_id)

def list_loras(self) -> set[int]:
    return self.model_runner.list_loras()

def pin_lora(self, lora_id: int) -> bool:
    return self.model_runner.pin_lora(lora_id)
```

reset cache 也转给 ModelRunner：

```python
def reset_mm_cache(self) -> None:
    self.model_runner.reset_mm_cache()

def reset_encoder_cache(self) -> None:
    self.model_runner.reset_encoder_cache()
```

weight transfer 相关能力则由 Worker 持有 `weight_transfer_engine`，并以 session 方式管理一次权重更新：

```python
self.weight_transfer_engine.start_weight_update()
...
self.weight_transfer_engine.update_weights(update_info)
...
self.weight_transfer_engine.finish_weight_update()
self.weight_transfer_engine.reset_weight_update_target()
```

此外还有 draft 权重更新入口 `start_draft_weight_update()`、初始化入口 `init_weight_transfer_engine()`、关闭入口 `shutdown_weight_transfer_engine()`，以及状态查询 `has_incomplete_weight_update()`。

这类接口共同体现了 Worker 的控制面职责：

```text
Executor 统一调用；
Worker 找到本 rank / 本 device 的模型和缓存；
ModelRunner 或 weight_transfer_engine 做具体操作。
```

---

## 17. shutdown：Worker 释放设备侧资源

Worker shutdown：

```python
def shutdown(self) -> None:
    ...
    gc.unfreeze()

    if ensure_kv_transfer_shutdown is not None:
        ensure_kv_transfer_shutdown()
    if ensure_ec_transfer_shutdown is not None:
        ensure_ec_transfer_shutdown()
    if self.profiler is not None:
        self.profiler.shutdown()

    if weight_transfer_engine := getattr(self, "weight_transfer_engine", None):
        weight_transfer_engine.shutdown()

    self.elastic_ep_executor.shutdown()

    if model_runner := getattr(self, "model_runner", None):
        unbind_model_loader(getattr(model_runner, "model", None))
        model_runner.shutdown()

    if current_platform.is_cuda_alike():
        ...
        CuMemAllocator.instance.release_pools()
```

释放对象包括：

```text
EPLB async loop；
GC freeze 状态；
KV transfer group；
EC transfer group；
profiler；
weight transfer engine；
elastic EP executor；
ModelRunner 持有的 GPU tensors、模型权重、KV cache、workspace；
CUDA-like 平台上的 CuMem allocator kept-alive pools。
```

这说明 Worker 是设备侧资源生命周期的归口。

---

## 18. Worker 和 Executor 的职责边界

### 18.1 Executor 负责什么

Executor 是分发层，负责：

```text
选择后端：uni / mp / ray / external_launcher；
创建 WorkerWrapper / Worker 进程；
实现 collective_rpc；
把 execute_model / sample_tokens / profile / sleep / LoRA 等调用广播到 workers；
聚合返回值；
管理 executor 级 failure callback。
```

Executor 抽象注释：

```python
class Executor(ABC):
    """Abstract base class for vLLM executors.

    An executor is responsible for executing the model on one device,
    or it can be a distributed executor that can execute the model on multiple devices.
    """
```

### 18.2 Worker 负责什么

Worker 负责：

```text
本 rank / 本 device 的初始化；
本 rank / 本 device 的模型加载；
本 rank / 本 device 的 KV cache tensor 分配；
本 rank / 本 device 的 ModelRunner 调用；
本 rank / 本 device 的 profiler / sleep / wake / LoRA / shutdown。
```

### 18.3 边界总结

```text
Executor 不知道每个 batch 如何变成 attention metadata；
Worker 不决定请求调度策略；
Executor 负责“调用哪些 Worker”；
Worker 负责“这个 Worker 在自己的设备上怎么准备并执行”。
```

---

## 19. Worker 和 ModelRunner 的职责边界

### 19.1 Worker 不做什么

Worker 不直接做：

```text
根据 SchedulerOutput 更新请求状态；
构造 token ids / positions；
构造 slot mapping / block table；
构造 attention metadata；
调用模型 forward 的具体参数组织；
计算 logits；
调用 sampler；
构造 ModelRunnerOutput 的细节。
```

这些都在 ModelRunner。

### 19.2 Worker 做什么

Worker 做的是：

```text
创建 ModelRunner；
调用 ModelRunner.load_model()；
调用 ModelRunner.initialize_kv_cache()；
调用 ModelRunner.profile_run() / capture_model()；
调用 ModelRunner.execute_model()；
调用 ModelRunner.sample_tokens()；
转发 reset / LoRA / sleep 后修复等控制动作。
```

### 19.3 边界总结

```text
Worker 是设备侧生命周期壳；
ModelRunner 是模型执行器。
```

更形象地说：

```text
Worker 管“这张卡/这个 rank 怎么启动、怎么活、怎么停”；
ModelRunner 管“这一批 token 到底怎么喂进模型”。
```

---

## 20. Worker 和 Scheduler 的关系

Worker 不直接访问 Scheduler 的 waiting / running 队列，也不做 token budget 决策。

它只消费 Scheduler 产出的 `SchedulerOutput`。

`SchedulerOutput` 对 Worker 来说是执行计划，里面包含：

```text
scheduled_new_reqs；
scheduled_cached_reqs；
num_scheduled_tokens；
total_num_scheduled_tokens；
scheduled_spec_decode_tokens；
scheduled_encoder_inputs；
encoder_input_updates；
kv_connector_metadata；
ec_connector_metadata；
finished_req_ids；
free_encoder_mm_hashes；
new_block_ids_to_zero；
kv_cache_block_copies；
num_spec_tokens_to_schedule；
skip_drafts；
```

Worker / ModelRunner 根据这些字段更新本地 batch 状态、准备输入、执行 forward。

执行后，Worker / ModelRunner 返回 `ModelRunnerOutput`，再由 Scheduler 在 `update_from_output()` 中回收。

所以关系是：

```text
SchedulerOutput：Scheduler 给 Worker 的计划
ModelRunnerOutput：Worker 给 Scheduler 的结果
```

Worker 不修改 Scheduler 的队列状态；Scheduler 根据返回结果自己更新请求状态。

---

## 21. Worker 的完整生命周期

可以把 Worker 生命周期串成一条线：

```text
Executor._init_executor()
  → WorkerWrapperBase.init_worker()
  → Worker.__init__()
  → Worker.init_device()
      → 设置 CUDA device
      → 初始化 distributed / TP / PP / PCP / DCP / EC transfer
      → 记录显存 snapshot
      → 初始化 workspace manager
      → 创建 GPUModelRunner
  → Worker.load_model()
      → GPUModelRunner.load_model()
      → 加载模型权重 / LoRA / draft model / MoE / compile wrapper
      → 创建 PP transport 与 weight transfer engine
  → EngineCore._initialize_kv_caches()
      → model_executor.get_kv_cache_layer_configs()
      → model_executor.determine_available_memory()
      → 生成 KVCacheConfig
  → Executor.initialize_from_config()
      → Worker.initialize_from_config()
      → GPUModelRunner.initialize_kv_cache()
  → Executor.compile_or_warm_up_model()
      → Worker.compile_or_warm_up_model()
      → dummy run / kernel warmup / CUDA graph capture
  → 推理循环
      → Worker.execute_model(scheduler_output)
      → GPUModelRunner.execute_model()
      → Worker.sample_tokens(grammar_output)
      → GPUModelRunner.sample_tokens()
  → 控制 API
      → profile / sleep / wake_up / discard / reset / LoRA / weight transfer
  → shutdown
      → KV / EC transfer shutdown
      → profiler shutdown
      → weight transfer shutdown
      → elastic EP executor shutdown
      → model_runner shutdown
```

---

## 22. 一个完整例子：普通单 GPU generation 请求

假设使用 `UniProcExecutor`、单 GPU、非 PP、generation model。

初始化：

```text
UniProcExecutor
  → WorkerWrapperBase
  → Worker.init_device()
  → GPUModelRunner(...)
  → Worker.load_model()
  → GPUModelRunner.load_model()
  → determine_available_memory()
  → initialize_from_config()
  → compile_or_warm_up_model()
```

执行一轮：

```text
EngineCore.step()
  → Scheduler.schedule()
  → SchedulerOutput(total_num_scheduled_tokens > 0)
  → Executor.execute_model(non_block=True)
  → Worker.execute_model()
  → GPUModelRunner.execute_model()
      → finish_requests() / free_states() / add_requests() / update_requests()
      → prepare_inputs()
      → prepare_attn()
      → model_state.prepare_inputs()
      → forward（FULL/PIECEWISE cudagraph 或 eager）
      → 保存 execute_model_state
      → return None
  → EngineCore 得到 None
  → Scheduler.get_grammar_bitmask()
  → Executor.sample_tokens(grammar_output)
  → Worker.sample_tokens()
  → GPUModelRunner.sample_tokens()
      → sample()（含 apply_grammar_bitmask）
      → postprocess_sampled()
      → draft token proposal
      → ModelRunnerOutput / AsyncOutput
  → Scheduler.update_from_output()
```

这里 Worker 主要负责把调用送到 ModelRunner，并保证设备侧环境、缓存、profile、PP 通信等都处于正确状态。

---

## 23. 一个完整例子：Pipeline Parallel 中间 rank

如果启用 pipeline parallel，某个 Worker 不是 first rank，也不是 last rank。

它的执行路径可能是：

```text
Worker.execute_model()
  → _pp_transport.wait_sends()
  → _pp_transport.recv(get_pp_group())
  → ModelRunner.execute_model(scheduler_output, intermediate_tensors)
  → 得到 IntermediateTensors
  → _pp_transport.send(output.tensors, get_pp_group())
  → return None
```

关键代码：

```python
if forward_pass and not get_pp_group().is_first_rank:
    intermediate_tensors = self._pp_transport.recv(get_pp_group())
```

发送中间张量：

```python
self._pp_transport.send(output.tensors, get_pp_group())
```

这说明：

```text
PP 中间 rank 的 Worker 不产生最终 sampled token；
它只是执行自己负责的模型 stage，并把 intermediate tensors 传下去。
```

最终 logits / sampling 通常发生在 last PP rank。

---

## 24. 一个完整例子：sleep / wake_up

如果外层调用 sleep：

```text
LLMEngine / AsyncLLM 控制 API
  → EngineCoreClient
  → EngineCore.sleep()
  → model_executor.sleep(level)
  → Executor.collective_rpc("sleep")
  → Worker.sleep(level)
```

Worker 内部：

```text
level 1：主要 offload weights；
level 2：先算出可丢弃参数集合，再释放更多内存；
sleep_mode_backend.suspend(discardable)
可选 suspend_device_comms()
记录释放了多少显存。
```

wake_up 时：

```text
model_executor.wake_up(tags)
  → Worker.wake_up(tags)
  → sleep_mode_backend.resume(tags)
  → 如唤醒 kv_cache，extensible KV cache recommit、connector restore_kv_caches
  → 可选 resume_device_comms()
  → synchronize_device()
  → model loader on_wake_up(tags)
```

这说明 sleep / wake_up 的真实设备操作发生在 Worker。

---

## 25. 容易疑惑的点

### 25.1 Worker 是不是直接执行模型 forward？

不是直接执行。

Worker 调用：

```python
self.model_runner.execute_model(...)
```

真正 model forward 在 ModelRunner 中，由 `self.model(**model_inputs)`、`cudagraph_manager.run_fullgraph()` 或 `run_pw_graph()` / `ubatch_runner.run()` 完成。

### 25.2 Worker 是不是 Scheduler 的一部分？

不是。

Scheduler 生成 `SchedulerOutput`，Worker 消费它。

Worker 不维护 `waiting` / `running` 队列，也不决定 token budget。

### 25.3 Worker 和 Executor 谁更靠近设备？

Worker 更靠近设备。

```text
Executor：分发和 RPC 抽象；
Worker：具体 rank / device 上的执行实体。
```

### 25.4 Worker 和 ModelRunner 谁负责 KV cache？

两者都有关系，但层次不同：

```text
Worker：负责初始化入口和生命周期控制；
ModelRunner：负责物理 KV cache tensor、attention backend、block table、slot mapping、forward 使用。
Scheduler：负责逻辑 block 分配。
```

### 25.5 为什么 Worker.execute_model() 可能返回 None？

常见原因有两个：

```text
1. generation 路径中，ModelRunner 先完成 forward，保存 execute_model_state，等待 sample_tokens()；
2. pipeline parallel 非 last rank 只发送 intermediate tensors，不产生最终 ModelRunnerOutput。
```

### 25.6 WorkerWrapperBase 是不是 Worker？

不是。

`WorkerWrapperBase` 是 worker process 里的包装器，负责懒初始化和转发调用；真正设备逻辑在 `Worker`。

---

## 26. 从“回答问题”的角度总结

如果要问：

```text
Worker 在 vLLM V1 里负责什么？
```

可以回答：

```text
Worker 是 vLLM V1 执行层里的设备侧承载对象。

它由 Executor 创建和调用，持有具体的 ModelRunner；
负责初始化 CUDA device 和分布式环境，加载模型，profile 可用显存，
根据 EngineCore 生成的 KVCacheConfig 分配 KV cache，做 warmup / CUDA graph capture，
并在推理循环中接收 SchedulerOutput，调用 ModelRunner.execute_model() 和 sample_tokens()。

Worker 不负责调度策略，不维护 Scheduler 的 waiting / running 队列，
也不负责把用户输出 detokenize 成 RequestOutput；
它的核心职责是把 Executor 发来的执行和控制 RPC，落到本 rank / 本 device 的模型、KV cache 和 ModelRunner 上。
```

---

## 27. 最关键流程图

```text
Executor 初始化
  │
  ├─ WorkerWrapperBase.init_worker()
  │    └─ Worker(...)
  │
  ├─ Worker.init_device()
  │    ├─ 设置 CUDA device
  │    ├─ 初始化 distributed / model parallel / EC transfer
  │    ├─ 记录显存 snapshot
  │    └─ 创建 GPUModelRunner
  │
  ├─ Worker.load_model()
  │    └─ GPUModelRunner.load_model()
  │         ├─ get_model_loader()
  │         ├─ load_model()
  │         ├─ LoRA / draft model / MoE
  │         └─ compile / cudagraph wrapper
  │
  ├─ Worker.determine_available_memory()
  │    └─ GPUModelRunner.profile_run()
  │
  ├─ Worker.initialize_from_config()
  │    └─ GPUModelRunner.initialize_kv_cache()
  │         ├─ init_attn_backend()
  │         ├─ BlockTables
  │         ├─ init_kv_cache()
  │         └─ get_kv_connector()
  │
  ├─ Worker.compile_or_warm_up_model()
  │    ├─ dummy run
  │    ├─ kernel_warmup
  │    ├─ capture_model
  │    └─ sampler warmup
  │
  └─ 推理循环
       ├─ Worker.execute_model(SchedulerOutput)
       │    ├─ PP recv intermediate tensors
       │    ├─ GPUModelRunner.execute_model()
       │    ├─ PP send intermediate tensors
       │    └─ return ModelRunnerOutput / None
       │
       └─ Worker.sample_tokens(grammar_output)
            └─ GPUModelRunner.sample_tokens()
                 ├─ apply_grammar_bitmask
                 ├─ sampler
                 ├─ update worker-side batch state
                 └─ ModelRunnerOutput
```

---

## 28. 最关键对象关系

```text
Executor
  分发执行请求和控制请求。

WorkerWrapperBase
  worker process 包装器，负责懒初始化 Worker 和调用转发。

Worker / CPUWorker
  本 rank / 本 device 的执行实体，负责设备、模型、KV cache、profile、sleep、shutdown 等生命周期。

GPUModelRunner / CPUModelRunner
  真正消费 SchedulerOutput，准备输入、attention metadata、forward、sampling、ModelRunnerOutput。

SchedulerOutput
  Scheduler 发给执行层的一轮计划。

ModelRunnerOutput
  Worker / ModelRunner 返回给 Scheduler 的一轮结果。
```

---

## 29. 和其它专题的关系

本篇只回答 Worker 的定位和主职责。

后续专题可以这样衔接：

```text
01_executor_role.md
  重点看 Executor 如何选择 uni / mp / ray 后端、如何 collective_rpc。

03_model_runner_role.md
  重点看 ModelRunner 如何真正消费 SchedulerOutput。

04_execute_model_flow.md
  重点串起 Executor.execute_model → Worker.execute_model → ModelRunner.execute_model。

05_input_batch_and_state_update.md
  重点看 ModelRunner 的 finish_requests / add_requests / update_requests 和 InputBatch。

06_prepare_inputs_and_attention_metadata.md
  重点看 token ids、positions、block table、slot mapping、attention metadata。

07_model_forward_and_logits.md
  重点看模型 forward 与 compute_sample_logits()。

08_sampling_and_model_runner_output.md
  重点看 sample_tokens()、Sampler、ModelRunnerOutput。

09_worker_kv_cache_interaction.md
  重点看 Worker / ModelRunner 如何使用 Scheduler 分配好的 KV blocks。

10_executor_worker_lifecycle.md
  重点看初始化、warmup、sleep、shutdown、异常传播。
```

最终最小心智模型：

```text
Worker 是设备侧执行壳；
Executor 通过 RPC 调它；
它持有 ModelRunner；
它负责把本 rank / 本 device 的模型、KV cache、profile、sleep、LoRA、shutdown 管起来；
真正的 batch 输入准备、forward、sampling 交给 ModelRunner。
```
