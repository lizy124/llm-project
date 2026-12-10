# 09. Engine 初始化时如何配置 EngineCore？

源码位置：

- `vllm/v1/engine/llm_engine.py`
- `vllm/v1/engine/async_llm.py`
- `vllm/v1/engine/core_client.py`
- `vllm/v1/engine/core.py`
- `vllm/v1/engine/utils.py`
- `vllm/v1/engine/input_processor.py`
- `vllm/v1/executor/abstract.py`

本问题关注：外层 Engine 初始化时如何创建 `InputProcessor`、`OutputProcessor`、`EngineCoreClient`，以及如何把配置和 executor 选择传给内部 EngineCore。

---

## 1. 一句话回答

vLLM V1 中，外层 Engine 初始化的核心任务是：

```text
用 vllm_config 创建外层输入输出处理器，
选择 executor_class，
再通过 EngineCoreClient 创建通往 EngineCore 的访问路径。
```

同步路径是：

```text
LLMEngine
  → InputProcessor
  → OutputProcessor
  → EngineCoreClient.make_client(...)
      → InprocClient / SyncMPClient
      → EngineCore / EngineCoreProc
```

异步路径是：

```text
AsyncLLM
  → InputProcessor
  → OutputProcessor
  → EngineCoreClient.make_async_mp_client(...)
      → AsyncMPClient / DPAsyncMPClient / DPLBAsyncMPClient
      → 后台 EngineCoreProc
```

而真正的模型执行环境、KV cache profiling、Scheduler 创建等内部初始化发生在 `EngineCore.__init__()` 中。

一句话：

```text
LLMEngine / AsyncLLM 负责外层 Engine 初始化；
EngineCoreClient 负责选择同进程或多进程访问方式；
EngineCore 负责内部 executor、KV cache、Scheduler 和执行闭环初始化。
```

---

## 2. 初始化链路总览

完整初始化可以分成四层。

### 2.1 参数层：EngineArgs / AsyncEngineArgs

外部通常先有：

```text
EngineArgs / AsyncEngineArgs
```

它们创建：

```text
VllmConfig
```

同步路径：

```python
vllm_config = engine_args.create_engine_config(usage_context)
executor_class = Executor.get_class(vllm_config)
```

位置：`vllm/v1/engine/llm_engine.py` 中的 `LLMEngine.from_engine_args`

异步路径：

```python
vllm_config = engine_args.create_engine_config(usage_context)
executor_class = Executor.get_class(vllm_config)
```

位置：`vllm/v1/engine/async_llm.py` 中的 `AsyncLLM.from_engine_args`

`create_engine_config()` 定义在 `vllm/engine/arg_utils.py` 的 `EngineArgs.create_engine_config`，负责构造 `VllmConfig` 并在不兼容时抛错。

### 2.2 外层 Engine 层：LLMEngine / AsyncLLM

外层 Engine 使用 `vllm_config` 创建：

```text
renderer；
InputProcessor；
OutputProcessor；
EngineCoreClient；
logger / tracing / profiler；
```

### 2.3 Client 层：EngineCoreClient

`EngineCoreClient` 根据同步 / 异步、多进程 / 同进程、DP 配置决定实际 client：

```text
InprocClient；
SyncMPClient；
AsyncMPClient；
DPAsyncMPClient；
DPLBAsyncMPClient。
```

### 2.4 内部 EngineCore 层

`EngineCore` 使用传入的 `vllm_config` 和 `executor_class` 初始化：

```text
model_executor；
KV cache；
StructuredOutputManager；
Scheduler；
batch_queue；
request_block_hasher；
step_fn；
```

总图：

```text
EngineArgs / AsyncEngineArgs
  → VllmConfig
  → Executor.get_class(vllm_config)
  → LLMEngine / AsyncLLM
      → InputProcessor(vllm_config, renderer)
      → OutputProcessor(tokenizer, ...)
      → EngineCoreClient(..., vllm_config, executor_class)
          → EngineCore(vllm_config, executor_class)
              → executor_class(vllm_config)
              → initialize KV cache
              → Scheduler(...)
```

---

## 3. vllm_config 的作用

`vllm_config` 是贯穿整个初始化链路的核心配置对象。

它会被传给：

```text
LLMEngine / AsyncLLM；
InputProcessor；
OutputProcessor 的部分参数；
EngineCoreClient；
EngineCore；
Executor；
Scheduler；
Worker / ModelRunner。
```

在不同层里使用的字段不同。

### 3.1 外层 Engine 使用的配置

`LLMEngine.__init__()` 保存：

```python
self.vllm_config = vllm_config
self.model_config = vllm_config.model_config
self.observability_config = vllm_config.observability_config
```

位置：`vllm/v1/engine/llm_engine.py` 中的 `LLMEngine.__init__`

`AsyncLLM.__init__()` 也保存：

```python
self.vllm_config = vllm_config
self.model_config = vllm_config.model_config
self.scheduler_config = vllm_config.scheduler_config
self.observability_config = vllm_config.observability_config
```

位置：`vllm/v1/engine/async_llm.py` 中的 `AsyncLLM.__init__`

外层主要用这些配置做：

```text
renderer / tokenizer 初始化；
InputProcessor 初始化；
OutputProcessor 的 stream_interval / tracing / stats 配置；
stats logger 初始化；
profile / tracing 设置；
data parallel frontend 行为控制；
```

### 3.2 InputProcessor 使用的配置

`InputProcessor.__init__()` 会拆出很多配置：

```python
self.vllm_config = vllm_config
self.model_config = model_config = vllm_config.model_config
self.cache_config = vllm_config.cache_config
self.lora_config = vllm_config.lora_config
self.scheduler_config = vllm_config.scheduler_config
self.speculative_config = vllm_config.speculative_config
self.structured_outputs_config = vllm_config.structured_outputs_config
self.observability_config = vllm_config.observability_config
self.diffusion_config = vllm_config.diffusion_config
```

位置：`vllm/v1/engine/input_processor.py` 中的 `InputProcessor.__init__`

它还会创建 / 保存：

```text
renderer；
MultiModalBudget 推导出的 mm_encoder_cache_size / skip_prompt_length_check；
validate_logits_processors_params；
generation_config_fields；
process_inputs_async 使用的线程池入口。
```

它主要用来：

```text
校验 SamplingParams / PoolingParams；
校验 LoRA；
校验 prompt 长度；
处理多模态输入；
根据 generation_config / tokenizer 更新 sampling params；
解析 watermarking；
构造 EngineCoreRequest。
```

### 3.3 EngineCore 使用的配置

`EngineCore.__init__()` 里保存：

```python
self.vllm_config = vllm_config
self.collect_stats = collect_stats
```

位置：`vllm/v1/engine/core.py` 中的 `EngineCore.__init__`

它使用 `vllm_config` 完成内部初始化：

```text
加载 engine / scheduler 层插件；
创建 model_executor；
初始化 KV cache；
创建 StructuredOutputManager；
选择 Scheduler 类；
设置 scheduler block size / hash_block_size；
必要时禁用不适用的 chunked prefill / prefix caching；
配置 KV / EC connector output aggregator 与 handshake；
配置 batch queue / step_fn；
判断 spec decode / diffusion draft-token 检查；
创建 request block hasher / prefix hash config；
冻结 startup heap 并启用 env cache。
```

### 3.4 Executor 使用的配置

`Executor.__init__()` 中会保存：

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
```

位置：`vllm/v1/executor/abstract.py` 中的 `Executor.__init__`

Executor 使用这些配置初始化 Worker / ModelRunner 执行环境。

---

## 4. executor_class 如何选择

外层 Engine 不直接写死使用哪个 executor，而是通过：

```python
Executor.get_class(vllm_config)
```

同步路径：

```python
executor_class = Executor.get_class(vllm_config)
```

位置：`vllm/v1/engine/llm_engine.py` 中的 `LLMEngine.from_engine_args`

异步路径：

```python
executor_class = Executor.get_class(vllm_config)
```

位置：`vllm/v1/engine/async_llm.py` 中的 `AsyncLLM.from_engine_args`

### 4.1 Executor.get_class()

入口：

```python
@staticmethod
def get_class(vllm_config: VllmConfig) -> type["Executor"]:
```

位置：`vllm/v1/executor/abstract.py` 中的 `Executor.get_class`

核心依据是：

```python
parallel_config = vllm_config.parallel_config
distributed_executor_backend = parallel_config.distributed_executor_backend
```

### 4.2 backend 到 executor_class 的映射

`Executor.get_class()` 主要映射如下：

```text
backend 是 Executor 子类
  → 直接使用

backend = "ray"
  → RayExecutorV2

backend = "mp"
  → MultiprocExecutor

backend = "uni"
  → UniProcExecutor

backend = "external_launcher"
  → ExecutorWithExternalLauncher

backend = qualname 字符串
  → resolve_obj_by_qualname(...)
```

对应源码：

```python
if isinstance(distributed_executor_backend, type):
    ...
    executor_class = distributed_executor_backend
elif distributed_executor_backend == "ray":
    from vllm.v1.executor.ray_executor_v2 import RayExecutorV2
    executor_class = RayExecutorV2
elif distributed_executor_backend == "mp":
    from vllm.v1.executor.multiproc_executor import MultiprocExecutor
    executor_class = MultiprocExecutor
elif distributed_executor_backend == "uni":
    from vllm.v1.executor.uniproc_executor import UniProcExecutor
    executor_class = UniProcExecutor
elif distributed_executor_backend == "external_launcher":
    executor_class = ExecutorWithExternalLauncher
elif isinstance(distributed_executor_backend, str):
    executor_class = resolve_obj_by_qualname(distributed_executor_backend)
```

位置：`vllm/v1/executor/abstract.py` 中的 `Executor.get_class`

### 4.3 executor_class 什么时候真正实例化

`Executor.get_class()` 只是选类。

真正实例化发生在 `EngineCore.__init__()`：

```python
self.model_executor = executor_class(vllm_config)
```

位置：`vllm/v1/engine/core.py` 中的 `EngineCore.__init__`

所以：

```text
LLMEngine / AsyncLLM：
  选择 executor_class。

EngineCore：
  实例化 executor_class，得到 model_executor。
```

### 4.4 executor 的职责

Executor 抽象注释说明：

```python
class Executor(ABC):
    """Abstract base class for vLLM executors.

    An executor is responsible for executing the model on one device,
    or it can be a distributed executor that can execute the model on multiple devices.
    """
```

位置：`vllm/v1/executor/abstract.py` 中的 `Executor`

也就是说：

```text
executor_class 决定 EngineCore 后面如何执行模型：
单进程、本地多进程、Ray 分布式，或外部 launcher。
```

---

## 5. LLMEngine 初始化链路

同步外层 Engine 是 `LLMEngine`。

源码定义：

```python
class LLMEngine:
    """Legacy LLMEngine for backwards compatibility."""
```

位置：`vllm/v1/engine/llm_engine.py` 中的 `LLMEngine`

### 5.1 from_engine_args()

从 EngineArgs 构造时：

```python
vllm_config = engine_args.create_engine_config(usage_context)
executor_class = Executor.get_class(vllm_config)
```

位置：`vllm/v1/engine/llm_engine.py` 中的 `LLMEngine.from_engine_args`

如果环境变量开启 V1 multiprocessing：

```python
if envs.VLLM_ENABLE_V1_MULTIPROCESSING:
    logger.debug("Enabling multiprocessing for LLMEngine.")
    enable_multiprocessing = True
```

最后构造：

```python
return cls(
    vllm_config=vllm_config,
    executor_class=executor_class,
    log_stats=not engine_args.disable_log_stats,
    usage_context=usage_context,
    stat_loggers=stat_loggers,
    multiprocess_mode=enable_multiprocessing,
)
```

### 5.2 from_vllm_config()

如果已经有 `VllmConfig`：

```python
return cls(
    vllm_config=vllm_config,
    executor_class=Executor.get_class(vllm_config),
    log_stats=(not disable_log_stats),
    usage_context=usage_context,
    stat_loggers=stat_loggers,
    multiprocess_mode=envs.VLLM_ENABLE_V1_MULTIPROCESSING,
)
```

位置：`vllm/v1/engine/llm_engine.py` 中的 `LLMEngine.from_vllm_config`

### 5.3 LLMEngine.__init__ 保存配置并确定 stats

```python
configure_logging_if_needed(vllm_config.logging_config)
self.vllm_config = vllm_config
self.model_config = vllm_config.model_config
self.observability_config = vllm_config.observability_config
...
self.log_stats = log_stats
# Tracing reads the collected stats without enabling stat logging.
self.collect_stats = log_stats or tracing_endpoint is not None
```

位置：`vllm/v1/engine/llm_engine.py` 中的 `LLMEngine.__init__`

这里区分了两个开关：

```text
log_stats：是否输出 stat 日志；
collect_stats：是否收集 stats，tracing 也会用到它。
```

### 5.4 data parallel group 初始化

如果不是 multiprocess_mode，并且 data parallel size > 1，会先初始化 DP group：

```python
self.external_launcher_dp = (
    parallel_config.data_parallel_size > 1
    and executor_backend == "external_launcher"
)
# important: init dp group before init the engine_core
# In the decoupled engine case this is handled in EngineCoreProc.
if (
    not multiprocess_mode
    and parallel_config.data_parallel_size > 1
    and not self.external_launcher_dp
):
    self.dp_group = parallel_config.stateless_init_dp_group()
else:
    self.dp_group = None
```

位置：`vllm/v1/engine/llm_engine.py` 中的 `LLMEngine.__init__`

这说明：

```text
同进程 LLMEngine 需要前端先初始化 DP group；
多进程解耦模式下，这件事由 EngineCoreProc 处理。
```

如果是 external launcher DP，`LLMEngine` 会在 `EngineCoreClient` 创建后复用已有 DP group 的 CPU group：

```python
if self.external_launcher_dp:
    self.dp_group = get_dp_group().cpu_group
```

### 5.5 创建 renderer

```python
self.renderer = renderer = renderer_from_config(self.vllm_config)
```

位置：`vllm/v1/engine/llm_engine.py` 中的 `LLMEngine.__init__`

renderer 提供 tokenizer 和多模态渲染相关能力。

### 5.6 创建 InputProcessor

```python
# Convert EngineInput --> EngineCoreRequest.
self.input_processor = InputProcessor(self.vllm_config, renderer)
```

### 5.7 创建 OutputProcessor

```python
# Converts EngineCoreOutputs --> RequestOutput.
self.output_processor = OutputProcessor(
    renderer.tokenizer,
    collect_stats=self.collect_stats,
    stream_interval=self.vllm_config.scheduler_config.stream_interval,
    tracing_enabled=tracing_endpoint is not None,
)
```

位置：`vllm/v1/engine/llm_engine.py` 中的 `LLMEngine.__init__`

### 5.8 创建 EngineCoreClient

```python
# EngineCore (gets EngineCoreRequests and gives EngineCoreOutputs)
self.engine_core = EngineCoreClient.make_client(
    multiprocess_mode=multiprocess_mode,
    asyncio_mode=False,
    vllm_config=vllm_config,
    executor_class=executor_class,
    collect_stats=self.collect_stats,
    renderer=renderer,
)
```

位置：`vllm/v1/engine/llm_engine.py` 中的 `LLMEngine.__init__`

注意：字段名叫 `engine_core`，但类型是 `EngineCoreClient`。

根据 `multiprocess_mode`，它可能是：

```text
InprocClient：同进程直接持有 EngineCore；
SyncMPClient：通过 ZMQ 访问后台 EngineCoreProc。
```

### 5.9 统计日志初始化

```python
self.logger_manager: StatLoggerManager | None = None
if self.log_stats:
    self.logger_manager = StatLoggerManager(
        vllm_config=vllm_config,
        custom_stat_loggers=stat_loggers,
        enable_default_loggers=log_stats,
        aggregate_engine_logging=aggregate_engine_logging,
    )
    self.logger_manager.log_engine_initialized()
```

位置：`vllm/v1/engine/llm_engine.py` 中的 `LLMEngine.__init__`

### 5.10 in-process 兼容字段

如果不是 multiprocess_mode：

```python
self.model_executor = self.engine_core.engine_core.model_executor
```

位置：`vllm/v1/engine/llm_engine.py` 中的 `LLMEngine.__init__`

这主要是为了 v0 兼容。

同一分支还会捕获 driver model 并注册 finalizer，用于在 engine 删除时清理 bytecode hooks 持有的模型引用：

```python
model = self._get_driver_model_for_cleanup()
if model is not None:
    self._finalizer = weakref.finalize(
        self, LLMEngine._cleanup_instance_caches, weakref.ref(model)
    )
```

它说明在 inproc 下结构是：

```text
LLMEngine.engine_core = InprocClient
InprocClient.engine_core = EngineCore
EngineCore.model_executor = executor_class(vllm_config)
```

### 5.11 清理多模态 cache

初始化末尾：

```python
self.reset_mm_cache()
```

注释：

```python
# Don't keep the dummy data in memory
```

`reset_mm_cache()` 会先 join 后台 MM warmup，再清理 renderer 和 EngineCore 两侧的 MM cache。

### 5.12 LLMEngine 初始化总图

```text
LLMEngine.from_engine_args()
  → engine_args.create_engine_config()
  → Executor.get_class(vllm_config)
  → LLMEngine.__init__()
      → 保存 vllm_config / model_config
      → 初始化 tracing
      → 计算 log_stats / collect_stats
      → 必要时初始化 DP group
      → renderer_from_config()
      → InputProcessor(vllm_config, renderer)
      → OutputProcessor(tokenizer, collect_stats, stream_interval, tracing)
      → EngineCoreClient.make_client(...)
          → InprocClient 或 SyncMPClient
      → StatLoggerManager
      → reset_mm_cache()
```

---

## 6. AsyncLLM 初始化链路

异步外层 Engine 是 `AsyncLLM`。

源码定义：

```python
class AsyncLLM(EngineClient):
    """An asynchronous wrapper for the vLLM engine."""
```

位置：`vllm/v1/engine/async_llm.py` 中的 `AsyncLLM`

### 6.1 from_engine_args()

异步路径从 `AsyncEngineArgs` 构造：

```python
vllm_config = engine_args.create_engine_config(usage_context)
executor_class = Executor.get_class(vllm_config)
```

位置：`vllm/v1/engine/async_llm.py` 中的 `AsyncLLM.from_engine_args`

然后：

```python
return cls(
    vllm_config=vllm_config,
    executor_class=executor_class,
    log_requests=engine_args.enable_log_requests,
    log_stats=not engine_args.disable_log_stats,
    start_engine_loop=start_engine_loop,
    usage_context=usage_context,
    stat_loggers=stat_loggers,
)
```

### 6.2 from_vllm_config()

```python
return cls(
    vllm_config=vllm_config,
    executor_class=Executor.get_class(vllm_config),
    start_engine_loop=start_engine_loop,
    stat_loggers=stat_loggers,
    log_requests=enable_log_requests,
    log_stats=not disable_log_stats,
    aggregate_engine_logging=aggregate_engine_logging,
    client_addresses=client_addresses,
    client_count=client_count,
    client_index=client_index,
)
```

位置：`vllm/v1/engine/async_llm.py` 中的 `AsyncLLM.from_vllm_config`

### 6.3 注册配置序列化

```python
maybe_register_config_serialize_by_value()
```

位置：`vllm/v1/engine/async_llm.py` 中的 `AsyncLLM.__init__`

异步路径通常会启动后台 EngineCoreProc，因此序列化能力很重要。

### 6.4 保存配置和 tracing

```python
self.vllm_config = vllm_config
self.model_config = vllm_config.model_config
self.scheduler_config = vllm_config.scheduler_config
self.observability_config = vllm_config.observability_config
```

位置：`vllm/v1/engine/async_llm.py` 中的 `AsyncLLM.__init__`

如果 tracing endpoint 存在：

```python
init_tracer("vllm.llm_engine", tracing_endpoint)
```

### 6.5 创建 renderer / InputProcessor / OutputProcessor

```python
self.renderer = renderer = renderer_from_config(self.vllm_config)

# Convert EngineInput --> EngineCoreRequest.
self.input_processor = InputProcessor(self.vllm_config, renderer)

# Converts EngineCoreOutputs --> RequestOutput.
self.output_processor = OutputProcessor(
    renderer.tokenizer,
    collect_stats=self.collect_stats,
    stream_interval=self.vllm_config.scheduler_config.stream_interval,
    tracing_enabled=tracing_endpoint is not None,
    admission_stats=self.admission_stats,
)
```

位置：`vllm/v1/engine/async_llm.py` 中的 `AsyncLLM.__init__`

`admission_stats` 只在多前端共享 admission 计数时创建。

### 6.6 创建异步 EngineCoreClient

```python
# EngineCore (starts the engine in background process).
self.engine_core = EngineCoreClient.make_async_mp_client(
    vllm_config=vllm_config,
    executor_class=executor_class,
    collect_stats=self.collect_stats,
    client_addresses=client_addresses,
    client_count=client_count,
    client_index=client_index,
    renderer=renderer,
)
```

位置：`vllm/v1/engine/async_llm.py` 中的 `AsyncLLM.__init__`

异步路径固定走 async mp client 系列：

```text
AsyncMPClient；
DPAsyncMPClient；
DPLBAsyncMPClient。
```

### 6.7 创建 logger_manager

创建 logger 前，AsyncLLM 会先加载自定义 stat logger 插件；如果存在自定义 logger，即使入参 `log_stats=False`，也会打开 `self.log_stats`，但不启用默认 logger：

```python
custom_stat_loggers = list(stat_loggers or [])
custom_stat_loggers.extend(load_stat_logger_plugin_factories())
...
has_custom_loggers = bool(custom_stat_loggers)
self.log_stats = log_stats or has_custom_loggers
# Tracing reads the collected stats without enabling stat logging.
self.collect_stats = self.log_stats or tracing_endpoint is not None
```

位置：`vllm/v1/engine/async_llm.py` 中的 `AsyncLLM.__init__`

然后通过预先构造的 partial 创建 `StatLoggerManager`：

```python
self._new_logger_manager = partial(
    StatLoggerManager,
    vllm_config=vllm_config,
    custom_stat_loggers=custom_stat_loggers,
    enable_default_loggers=log_stats,
    client_count=client_count,
    aggregate_engine_logging=aggregate_engine_logging,
)
if self.log_stats:
    self.logger_manager = self._new_logger_manager(
        engine_idxs=self.engine_core.engine_ranks_managed
    )
    self.logger_manager.log_engine_initialized()
```

这里使用 `engine_ranks_managed`，说明异步路径可能管理多个 EngineCore rank。

### 6.8 output_handler 生命周期

初始化时：

```python
self.output_handler: asyncio.Task | None = None
try:
    # Start output handler eagerly if we are in the asyncio eventloop.
    asyncio.get_running_loop()
    self._run_output_handler()
except RuntimeError:
    pass
```

位置：`vllm/v1/engine/async_llm.py` 中的 `AsyncLLM.__init__`

含义：

```text
如果当前已经在 event loop 中，就立即启动 output_handler；
否则等第一次 add_request() 再启动。
```

### 6.9 profiler

初始化末尾会处理 frontend profiler：

```python
self.profiler = profiler
self._frontend_profiler_injected = profiler is not None
...
if (
    not self._frontend_profiler_injected
    and vllm_config.profiler_config.should_profile_frontend
):
    ...
    self.profiler = create_frontend_profiler(...)
```

位置：`vllm/v1/engine/async_llm.py` 中的 `AsyncLLM.__init__`

多 API server 共享同一个 engine 时，frontend CPU profiling 会被禁用。

### 6.10 AsyncLLM 初始化总图

```text
AsyncLLM.from_engine_args()
  → engine_args.create_engine_config()
  → Executor.get_class(vllm_config)
  → AsyncLLM.__init__()
      → maybe_register_config_serialize_by_value()
      → 保存 vllm_config / model_config / scheduler_config
      → 初始化 tracing
      → 加载自定义 stat logger，计算 log_stats / collect_stats
      → renderer_from_config()
      → InputProcessor(vllm_config, renderer)
      → OutputProcessor(tokenizer, collect_stats, stream_interval, tracing)
      → EngineCoreClient.make_async_mp_client(...)
          → AsyncMPClient / DPAsyncMPClient / DPLBAsyncMPClient
          → 后台 EngineCoreProc
      → StatLoggerManager
      → output_handler 准备 / 启动
      → frontend profiler
```

---

## 7. EngineCoreClient 如何选择运行方式

`EngineCoreClient` 是外层 Engine 和内部 EngineCore 的桥。

注释说明：

```python
EngineCoreClient: subclasses handle different methods for pushing
    and pulling from the EngineCore for asyncio / multiprocessing.

Subclasses:
* InprocClient: In process EngineCore (for V0-style LLMEngine use)
* SyncMPClient: ZMQ + background proc EngineCore (for LLM)
* AsyncMPClient: ZMQ + background proc EngineCore w/ asyncio (for AsyncLLM)
```

位置：`vllm/v1/engine/core_client.py` 中的 `EngineCoreClient`

### 7.1 make_client()

入口：

```python
def make_client(
    multiprocess_mode: bool,
    asyncio_mode: bool,
    vllm_config: VllmConfig,
    executor_class: type[Executor],
    collect_stats: bool,
    renderer: BaseRenderer | None = None,
) -> "EngineCoreClient":
```

位置：`vllm/v1/engine/core_client.py` 中的 `EngineCoreClient.make_client`

选择逻辑：

```python
if asyncio_mode and not multiprocess_mode:
    raise NotImplementedError(...)

if multiprocess_mode and asyncio_mode:
    return EngineCoreClient.make_async_mp_client(...)

if multiprocess_mode and not asyncio_mode:
    return SyncMPClient(...)

return InprocClient(vllm_config, executor_class, collect_stats)
```

因此：

```text
同步 + 非多进程：InprocClient
同步 + 多进程：SyncMPClient
异步 + 多进程：AsyncMPClient 系列
异步 + 非多进程：不支持
```

### 7.2 make_async_mp_client()

异步 client 选择逻辑：

```python
parallel_config = vllm_config.parallel_config
...
if parallel_config.data_parallel_size > 1:
    if parallel_config.data_parallel_external_lb:
        return DPAsyncMPClient(*client_args, renderer=renderer)
    return DPLBAsyncMPClient(*client_args, renderer=renderer)
return AsyncMPClient(*client_args, renderer=renderer)
```

位置：`vllm/v1/engine/core_client.py` 中的 `EngineCoreClient.make_async_mp_client`

所以：

```text
无 DP：AsyncMPClient
DP + external load balancer：DPAsyncMPClient
DP + internal load balancer：DPLBAsyncMPClient
```

### 7.3 InprocClient：直接创建 EngineCore

```python
self.engine_core = EngineCore(
    vllm_config,
    executor_class,
    collect_stats,
    executor_fail_callback=executor_fail_callback,
)
```

位置：`vllm/v1/engine/core_client.py` 中的 `InprocClient.__init__`

也就是说 inproc 初始化时，`EngineCore.__init__()` 就在当前进程执行。

### 7.4 MPClient：启动后台 EngineCoreProc

多进程 client 初始化时会创建 ZMQ socket，并启动 core engines。

如果不是外部传入 client_addresses，会执行：

```python
bind_addresses = get_engine_zmq_bind_addresses(vllm_config)
...
with launch_core_engines(
    vllm_config, executor_class, collect_stats, addresses
) as engine_launch:
    self.resources.coordinator = engine_launch.coordinator
    self.resources.engine_manager = engine_launch.engine_manager
    ...
```

位置：`vllm/v1/engine/core_client.py` 中的 `MPClient.__init__`

然后等待每个 EngineCore ready：

```python
while identities:
    ...
    identity, payload = sync_input_socket.recv_multipart()
    identities.remove(identity)
    self._apply_ready_response(payload)
```

这说明多进程初始化包括：

```text
创建前端 ZMQ socket；
启动后台 EngineCoreProc；
等待每个 EngineCoreProc 完成模型 / KV cache 初始化；
接收 EngineCoreReadyResponse；
把初始化后的配置同步回 frontend vllm_config。
```

---

## 8. 后台 EngineCoreProc 如何启动

多进程启动由 `CoreEngineProcManager` 或 Ray actor manager 负责。

### 8.1 CoreEngineProcManager

`CoreEngineProcManager` 注释：

```python
class CoreEngineProcManager:
    """
    Utility class to handle creation, readiness, and shutdown
    of background processes used by the AsyncLLM and LLMEngine.
    """
```

位置：`vllm/v1/engine/utils.py` 中的 `CoreEngineProcManager`

它会启动 `EngineCoreProc.run_engine_core`：

```python
context.Process(
    target=EngineCoreProc.run_engine_core,
    name=f"EngineCore_DP{global_index}" if is_dp else "EngineCore",
    kwargs=common_kwargs
    | {"dp_rank": global_index, "local_dp_rank": local_index},
)
```

位置：`vllm/v1/engine/utils.py` 中的 `CoreEngineProcManager.__init__`

其中 `common_kwargs` 包含：

```python
common_kwargs = {
    "vllm_config": vllm_config,
    "local_client": local_client,
    "handshake_address": handshake_address,
    "executor_class": executor_class,
    "collect_stats": collect_stats,
    "tensor_queue": tensor_queue,
}
```

所以后台进程拿到的关键初始化参数也是：

```text
vllm_config；
executor_class；
collect_stats；
ZMQ handshake 地址；
DP rank 信息；
tensor IPC queue。
```

### 8.2 CoreEngineActorManager

Ray 场景下使用 `CoreEngineActorManager`。

注释：

```python
class CoreEngineActorManager:
    """
    Utility class to handle creation, readiness, and shutdown
    of core engine Ray actors used by the AsyncLLM and LLMEngine.

    Different from CoreEngineProcManager, this class manages
    core engines for both local and remote nodes.
    """
```

位置：`vllm/v1/engine/utils.py` 中的 `CoreEngineActorManager`

它会根据 DP / MoE 选择 actor class：

```python
actor_class = (
    DPMoEEngineCoreActor
    if dp_size > 1 and vllm_config.model_config.is_moe
    else EngineCoreActor
)
```

Ray actor 初始化时也传入：

```text
vllm_config；
executor_class；
collect_stats；
local_client；
addresses。
```

---

## 9. EngineCore 内部初始化链路

无论是 inproc 还是多进程，最终都会创建 `EngineCore` 或 `EngineCoreProc`。

`EngineCoreProc` 继承自 `EngineCore`：

```python
class EngineCoreProc(EngineCore):
    """ZMQ-wrapper for running EngineCore in background process."""
```

位置：`vllm/v1/engine/core.py` 中的 `EngineCoreProc`

所以核心内部初始化都在 `EngineCore.__init__()`。

### 9.1 EngineCore.__init__ 参数

```python
def __init__(
    self,
    vllm_config: VllmConfig,
    executor_class: type[Executor],
    collect_stats: bool,
    executor_fail_callback: Callable | None = None,
    include_finished_set: bool = False,
):
```

位置：`vllm/v1/engine/core.py` 中的 `EngineCore.__init__`

### 9.2 创建 model_executor

```python
self.model_executor = executor_class(vllm_config)
```

如果有 executor fail callback：

```python
self.model_executor.register_failure_callback(executor_fail_callback)
```

位置：`vllm/v1/engine/core.py` 中的 `EngineCore.__init__`

### 9.3 初始化 KV cache

```python
kv_cache_config = self._initialize_kv_caches(vllm_config)
```

位置：`vllm/v1/engine/core.py` 中的 `EngineCore.__init__`

`_initialize_kv_caches()` 中会：

```text
注册 / 获取 KV cache layer configs；
解析 mamba block size；
必要时禁用不可用的 extensible KV cache；
解析 KV cache layout；
计算 global KV cache groups；
profile 可用 GPU memory，attention-free 模型则可用 KV memory 记为 0；
生成 per-worker KV cache config 和 scheduler KV cache config；
无 KV cache group 时调用 resolve_unchunked_prefill(no_kv_cache=True)；
必要时更新 max_model_len，并通过 collective_rpc("update_max_model_len") 同步给 workers；
更新 cache_config.num_gpu_blocks / block_size；
非 extensible 情况下更新 KV cache capacity；
调用 model_executor.initialize_from_config(...) 初始化 worker KV cache 并 warmup model。
```

关键代码：

```python
layer_configs = self.model_executor.get_kv_cache_layer_configs()
...
has_kv_cache = any(layer_configs)
if has_kv_cache:
    available_gpu_memory = self.model_executor.determine_available_memory()
    self.available_gpu_memory_for_kv_cache = available_gpu_memory[0]
else:
    available_gpu_memory = [0] * len(layer_configs)

max_model_len_before = vllm_config.model_config.max_model_len
kv_cache_configs = get_kv_cache_configs(
    vllm_config, layer_configs, available_gpu_memory, global_kv_cache_groups
)
scheduler_kv_cache_config = generate_scheduler_kv_cache_config(kv_cache_configs)
if not scheduler_kv_cache_config.kv_cache_groups:
    vllm_config.resolve_unchunked_prefill(no_kv_cache=True)

max_model_len_after = vllm_config.model_config.max_model_len
if max_model_len_after != max_model_len_before:
    self.collective_rpc("update_max_model_len", args=(max_model_len_after,))
```

位置：`vllm/v1/engine/core.py` 中的 `EngineCore._initialize_kv_caches`

### 9.4 创建 StructuredOutputManager

```python
self.structured_output_manager = StructuredOutputManager(vllm_config)
```

位置：`vllm/v1/engine/core.py` 中的 `EngineCore.__init__`

### 9.5 选择并创建 Scheduler

先从配置里取 Scheduler 类：

```python
Scheduler = vllm_config.scheduler_config.get_scheduler_cls()
```

解析 block size：

```python
scheduler_block_size, hash_block_size = resolve_kv_cache_block_sizes(
    kv_cache_config, vllm_config
)
```

最后创建 Scheduler：

```python
self.scheduler: SchedulerInterface = Scheduler(
    vllm_config=vllm_config,
    kv_cache_config=kv_cache_config,
    structured_output_manager=self.structured_output_manager,
    include_finished_set=include_finished_set,
    collect_stats=self.collect_stats,
    block_size=scheduler_block_size,
    hash_block_size=hash_block_size,
)
```

位置：`vllm/v1/engine/core.py` 中的 `EngineCore.__init__`

注意顺序：

```text
先初始化 executor / KV cache；
再创建 Scheduler。
```

原因是 Scheduler 初始化需要 `kv_cache_config`、block size 等信息。

无 KV cache 时禁用 chunked prefill 的动作已经提前在 `_initialize_kv_caches()` 中通过 `resolve_unchunked_prefill(no_kv_cache=True)` 完成。

### 9.6 KV / EC connector handshake

如果 Scheduler 有 KV connector，会让 executor 初始化 output aggregator：

```python
if self.scheduler.connector is not None:
    self.model_executor.init_kv_output_aggregator(self.scheduler.connector)
if self.scheduler.ec_connector is not None:
    self.model_executor.init_ec_output_aggregator()
```

位置：`vllm/v1/engine/core.py` 中的 `EngineCore.__init__`

还会通过 `self._set_kv_connector_handshake_metadata()` 从 workers 收集 KV connector handshake metadata 并设置到 connector。

### 9.7 batch queue

```python
self.batch_queue_size = vllm_config.max_concurrent_batches
self.batch_queue = None
if self.batch_queue_size > 1:
    self.batch_queue = deque(maxlen=self.batch_queue_size)
self.deferred_step: tuple[SchedulerOutput, Future[Any]] | None = None
```

位置：`vllm/v1/engine/core.py` 中的 `EngineCore.__init__`

batch queue 用于 pipeline parallelism 下的异步调度 / 执行，减少 pipeline bubble。

### 9.8 request_block_hasher / prefix_hash_config

如果启用 prefix caching 或 KV connector，会创建 block hasher：

```python
if vllm_config.cache_config.enable_prefix_caching or kv_connector is not None:
    caching_hash_fn = get_hash_fn_by_name(
        vllm_config.cache_config.prefix_caching_hash_algo
    )
    init_none_hash(caching_hash_fn)
    self.request_block_hasher = get_request_block_hasher(
        hash_block_size,
        caching_hash_fn,
        vllm_config.num_hash_lookahead_tokens,
    )
    self.prefix_hash_config = PrefixHashConfig(...)
```

位置：`vllm/v1/engine/core.py` 中的 `EngineCore.__init__`

这个 hasher 后续会在：

```text
Request.from_engine_core_request(request, self.request_block_hasher, frontend_hashes)
```

时传入，用于 prefix cache / block hash；`prefix_hash_config` 会回传给前端，让前端预计算 prompt block hashes。

### 9.9 step_fn / async_scheduling / aborts_queue

request block hasher 初始化后，EngineCore 再决定 step function：

```python
self.step_fn = (
    self.step if self.batch_queue is None else self.step_with_batch_queue
)
scheduler_config = vllm_config.scheduler_config
self.async_scheduling = scheduler_config.async_scheduling
self.prefill_schedule_interval = scheduler_config.prefill_schedule_interval
self.num_executed_steps = 0

self.aborts_queue = queue.Queue[list[str]]()
```

位置：`vllm/v1/engine/core.py` 中的 `EngineCore.__init__`

最后还会冻结 startup heap、挂 GC debug callback，并启用 envs cache：

```python
freeze_gc_heap()
maybe_attach_gc_debug_callback()
enable_envs_cache()
```

### 9.10 EngineCore 初始化总图

```text
EngineCore.__init__(vllm_config, executor_class, collect_stats)
  → load_general_plugins()
  → self.model_executor = executor_class(vllm_config)
  → 可选 EEP scale-up before KV init
  → _initialize_kv_caches(vllm_config)
      → get_kv_cache_layer_configs()
      → resolve_mamba_block_size()
      → 处理 extensible / non_causal KV cache 情况
      → resolve_kv_cache_layout()
      → get_global_kv_cache_groups()
      → determine_available_memory()
      → get_kv_cache_configs()
      → generate_scheduler_kv_cache_config()
      → 无 KV cache 时 resolve_unchunked_prefill(no_kv_cache=True)
      → 可选 collective_rpc("update_max_model_len")
      → model_executor.initialize_from_config()
  → StructuredOutputManager(vllm_config)
  → Scheduler = scheduler_config.get_scheduler_cls()
  → resolve_kv_cache_block_sizes()
  → Scheduler(vllm_config, kv_cache_config, structured_output_manager, ...)
  → KV / EC connector handshake
  → mm_receiver_cache
  → batch_queue
  → request_block_hasher / prefix_hash_config
  → step_fn / async_scheduling / aborts_queue
  → freeze_gc_heap() / enable_envs_cache()
```

---

## 10. 配置如何从 EngineCore 回写到 frontend

多进程初始化中，后台 EngineCore 可能在 KV cache profiling 后调整配置。

比如：

```text
max_model_len 可能因为 KV cache auto-fitting 变小；
cache_config.num_gpu_blocks 会在 EngineCore 初始化后确定；
block_size / mamba_block_size 可能被 worker 对齐调整；
kv_cache_size_tokens / kv_cache_max_concurrency 也在初始化后才知道；
effective_attention_block_size 由 KV cache 布局决定。
```

因此 EngineCoreProc 会在 ready 阶段返回 `EngineCoreReadyResponse`。

前端 MPClient 接收后调用：

```python
self._apply_ready_response(payload)
```

位置：`vllm/v1/engine/core_client.py` 中的 `MPClient._apply_ready_response`

### 10.1 _apply_ready_response()

它先 decode：

```python
response = (
    msgspec.msgpack.decode(payload, type=EngineCoreReadyResponse)
    if payload
    else None
)
```

然后同步 max_model_len：

```python
vllm_config.model_config.max_model_len = min(
    vllm_config.model_config.max_model_len, response.max_model_len
)
```

累加 num_gpu_blocks：

```python
num_gpu_blocks = vllm_config.cache_config.num_gpu_blocks or 0
num_gpu_blocks += response.num_gpu_blocks
vllm_config.cache_config.num_gpu_blocks = num_gpu_blocks
```

同步 block_size 和 KV cache capacity：

```python
cache_config.block_size = response.block_size
cache_config.mamba_block_size = response.mamba_block_size
# Keep these as per-engine cache_config_info values; do not sum across DP.
cache_config.kv_cache_size_tokens = (
    getattr(cache_config, "kv_cache_size_tokens", None)
    if getattr(cache_config, "kv_cache_size_tokens", None) is not None
    else response.kv_cache_size_tokens
)
cache_config.kv_cache_max_concurrency = (
    getattr(cache_config, "kv_cache_max_concurrency", None)
    if getattr(cache_config, "kv_cache_max_concurrency", None) is not None
    else response.kv_cache_max_concurrency
)
```

位置：`vllm/v1/engine/core_client.py` 中的 `MPClient._apply_ready_response`

所以多进程初始化不是单向配置下发，还包括：

```text
EngineCore 初始化后，把 profiling / cache 结果回写给 frontend；
DP 场景下 num_gpu_blocks 会累加所有 engine 的值；
kv_cache_size_tokens / kv_cache_max_concurrency 保持 per-engine cache_config_info 语义，不跨 DP 累加。
```

---

## 11. 初始化时各组件职责边界

### 11.1 LLMEngine / AsyncLLM 负责

```text
创建外层 renderer；
创建 InputProcessor；
创建 OutputProcessor；
选择 executor_class；
创建 EngineCoreClient；
初始化 stats / tracing / profiler；
启动或准备 output handler；
管理 frontend 生命周期。
```

### 11.2 EngineCoreClient 负责

```text
决定访问 EngineCore 的方式；
InprocClient 直接创建 EngineCore；
MPClient 创建 ZMQ socket；
MPClient 启动 / 连接后台 EngineCoreProc；
等待 EngineCore ready；
同步 ready response 到 frontend config；
提供 add_request / get_output / utility 统一接口。
```

### 11.3 EngineCore 负责

```text
创建 model_executor；
初始化 KV cache；
创建 StructuredOutputManager；
创建 Scheduler；
配置 batch queue / step_fn；
准备 request block hashing；
管理内部执行闭环。
```

### 11.4 Executor 负责

```text
初始化 Worker / ModelRunner；
获取 KV cache layer configs；
profile 可用显存；
初始化 worker 侧 KV cache；
warmup / compile model；
后续执行 execute_model / sample_tokens。
```

### 11.5 Scheduler 负责

```text
基于 EngineCore 提供的 kv_cache_config 初始化调度状态；
管理 waiting / running 请求队列；
后续执行 schedule() / update_from_output()。
```

---

## 12. 容易混淆的点

### 12.1 executor_class 是在哪里创建出来的？

在外层 Engine 构造前通过：

```text
Executor.get_class(vllm_config)
```

选出来。

### 12.2 executor_class 是在哪里实例化的？

在 `EngineCore.__init__()` 中：

```text
self.model_executor = executor_class(vllm_config)
```

外层 Engine 只是传入 class，不直接创建 executor 实例。

### 12.3 LLMEngine.engine_core 是不是一定是 EngineCore？

不是。

```text
LLMEngine.engine_core 实际是 EngineCoreClient。
```

如果是 `InprocClient`，内部才有真实 `EngineCore`。

### 12.4 AsyncLLM 是否支持 in-process EngineCore？

`EngineCoreClient.make_client()` 里明确：

```text
asyncio_mode=True 且 multiprocess_mode=False 不支持。
```

所以异步路径使用 `AsyncMPClient` 系列。

### 12.5 Scheduler 是外层 Engine 创建的吗？

不是。

Scheduler 在 `EngineCore.__init__()` 中创建。

外层 Engine 只创建 `EngineCoreClient`。

### 12.6 KV cache 是外层 Engine 初始化的吗？

不是。

KV cache 初始化发生在 `EngineCore._initialize_kv_caches()`，并通过 executor 调用 Worker 侧初始化。

### 12.7 为什么 Scheduler 要在 KV cache 初始化之后创建？

因为 Scheduler 初始化需要：

```text
kv_cache_config；
block_size；
hash_block_size；
```

这些必须等 KV cache profiling / config 生成后才知道。

### 12.8 多进程下前端配置会不会更新？

会。

后台 EngineCoreProc 初始化后通过 `EngineCoreReadyResponse` 把 max_model_len、num_gpu_blocks、block_size 等信息回传给 MPClient，MPClient 再更新 frontend 的 `vllm_config`。

---

## 13. 最关键的关系图

### 13.1 同步 in-process 初始化

```text
LLMEngine.from_engine_args()
  → EngineArgs.create_engine_config()
  → Executor.get_class(vllm_config)
  → LLMEngine.__init__(multiprocess_mode=False)
      → renderer
      → InputProcessor
      → OutputProcessor
      → EngineCoreClient.make_client(...)
          → InprocClient
              → EngineCore(vllm_config, executor_class, collect_stats)
                  → model_executor = executor_class(vllm_config)
                  → KV cache init
                  → Scheduler init
```

### 13.2 同步 multi-process 初始化

```text
LLMEngine.__init__(multiprocess_mode=True)
  → renderer
  → InputProcessor
  → OutputProcessor
  → EngineCoreClient.make_client(...)
      → SyncMPClient
          → MPClient
              → create ZMQ sockets
              → launch_core_engines(...)
                  → EngineCoreProc.run_engine_core
                      → EngineCore.__init__()
              → wait EngineCoreReadyResponse
              → _apply_ready_response()
```

### 13.3 异步初始化

```text
AsyncLLM.from_engine_args()
  → AsyncEngineArgs.create_engine_config()
  → Executor.get_class(vllm_config)
  → AsyncLLM.__init__()
      → maybe_register_config_serialize_by_value()
      → renderer
      → InputProcessor
      → OutputProcessor
      → EngineCoreClient.make_async_mp_client(...)
          → AsyncMPClient / DPAsyncMPClient / DPLBAsyncMPClient
              → MPClient
                  → ZMQ sockets
                  → launch_core_engines(...)
                  → wait ready response
      → output_handler 准备 / 启动
```

### 13.4 EngineCore 内部初始化

```text
EngineCore.__init__()
  → executor_class(vllm_config)
  → model_executor
  → model_executor.get_kv_cache_layer_configs()
  → 处理 non_causal / attention-free KV cache 情况
  → model_executor.determine_available_memory()
  → get_kv_cache_configs()
  → generate_scheduler_kv_cache_config()
  → 可选同步 auto-fit 后的 max_model_len 到 workers
  → model_executor.initialize_from_config()
  → StructuredOutputManager
  → scheduler_config.get_scheduler_cls()
  → resolve_kv_cache_block_sizes()
  → Scheduler(...)
  → batch_queue / request_block_hasher / step_fn
  → aborts_queue / env cache
```

---

## 14. 从“回答问题”的角度总结

如果问：

```text
Engine 初始化时如何配置 EngineCore？
```

可以回答：

```text
外层 Engine 初始化时首先拿到 vllm_config，并通过 Executor.get_class(vllm_config) 选出 executor_class。
同步路径由 LLMEngine 初始化，异步路径由 AsyncLLM 初始化。它们都会创建 renderer、InputProcessor 和 OutputProcessor，分别负责输入转换和输出转换。

随后外层 Engine 会创建 EngineCoreClient。LLMEngine 通过 EngineCoreClient.make_client() 根据 multiprocess_mode 选择 InprocClient 或 SyncMPClient；AsyncLLM 通过 EngineCoreClient.make_async_mp_client() 选择 AsyncMPClient 或 DP 版本的 async client。

如果是 InprocClient，会在当前进程直接创建 EngineCore；如果是 MPClient，会启动后台 EngineCoreProc，并通过 ZMQ 与它通信。后台 EngineCoreProc 初始化完成后会回传 EngineCoreReadyResponse，把 max_model_len、num_gpu_blocks、block_size 等实际初始化结果同步回前端 vllm_config，其中 num_gpu_blocks 在 DP 场景下累加，KV cache capacity 字段保持 per-engine 语义。

真正的 EngineCore 内部初始化发生在 EngineCore.__init__()。它会用 executor_class(vllm_config) 创建 model_executor，profile 并初始化 KV cache；KV cache 初始化可能禁用不适用的 chunked prefill / prefix caching，也可能把 auto-fit 后的 max_model_len 同步给 workers。之后 EngineCore 再根据 scheduler_config.get_scheduler_cls() 创建 Scheduler。Scheduler 需要 KV cache 配置，所以必须在 KV cache 初始化之后创建。
```

最小心智模型：

```text
外层 Engine：准备配置、输入输出处理器和 EngineCoreClient。
EngineCoreClient：决定同进程还是多进程访问 EngineCore。
EngineCore：真正创建 executor、KV cache 和 Scheduler。
Executor：真正管理 Worker / ModelRunner 执行环境。
```
