# 10. 从配置到运行时对象的生命周期顺序是什么？

源码位置：

- `vllm/engine/arg_utils.py`
- `vllm/engine/protocol.py`
- `vllm/config/vllm.py`
- `vllm/config/model.py`
- `vllm/config/compilation.py`
- `vllm/platforms/interface.py`
- `vllm/v1/engine/llm_engine.py`
- `vllm/v1/engine/async_llm.py`
- `vllm/v1/engine/core_client.py`
- `vllm/v1/engine/core.py`
- `vllm/v1/executor/abstract.py`
- `vllm/v1/executor/uniproc_executor.py`
- `vllm/v1/worker/worker_base.py`
- `vllm/v1/worker/gpu_worker.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/model_executor/model_loader/`

本问题关注：把配置和模型加载专题串成一条完整生命周期链，说明 vLLM V1 从用户参数到可执行模型，中间对象按什么顺序创建、校验、加载、profile、分配 KV cache、warmup / compile / CUDA graph capture，最后进入 `EngineCore.step()` 的运行时闭环。

---

## 1. 一句话回答

vLLM V1 的启动顺序可以概括为：

```text
先把用户参数变成 VllmConfig，
再用 VllmConfig 创建 EngineCore / Executor / Worker / ModelRunner，
然后加载模型权重，
再基于真实模型 profile 可用显存并分配 KV cache，
最后 warmup / compile / CUDA graph capture，
进入可执行的 step 循环。
```

最小主链是：

```text
用户参数
  → EngineArgs
  → EngineArgs.create_engine_config()
  → VllmConfig
  → LLMEngine / AsyncLLM
  → EngineCoreClient
  → EngineCore（executor_class 由调用方传入）
  → Executor
  → WorkerWrapperBase / Worker
  → GPUModelRunner
  → load_model()
  → get_kv_cache_layer_configs()
  → determine_available_memory() / profile_run()
  → get_kv_cache_configs()
  → initialize_from_config() / initialize_kv_cache()
  → compile_or_warm_up_model()
  → capture_model()
  → EngineCore.step() / step_with_batch_queue()
```

一句话压缩：

```text
配置先决定“能怎么跑”，启动阶段再把这些配置逐层固化成 engine、executor、worker、model、KV cache 和 compiled runtime。
```

---

## 2. 总体生命周期顺序

从冷启动到第一轮执行，可以分成 8 个阶段：

```text
1. 参数阶段：用户参数 → EngineArgs；
2. 配置阶段：EngineArgs → VllmConfig 和各子配置；
3. Engine 阶段：LLMEngine / AsyncLLM / EngineCoreClient / EngineCore 创建；
4. 执行层阶段：Executor 创建 Worker；
5. 设备阶段：Worker 初始化 device / distributed / ModelRunner；
6. 模型阶段：ModelRunner 加载模型类和权重；
7. KV cache 阶段：查询 layer config、profile 显存、生成 KVCacheConfig、分配物理 KV cache；
8. 预热阶段：compile / warmup / CUDA graph capture，之后进入 step。
```

完整链路图：

```text
EngineArgs
  → create_engine_config()
  → VllmConfig.__post_init__()
  → LLMEngine.from_engine_args() 或 AsyncLLM.from_engine_args()
  → EngineCoreClient.make_client()
  → EngineCore.__init__()
  → Executor.__init__() / _init_executor()
  → WorkerWrapperBase.init_worker()
  → Worker.init_device()
  → GPUModelRunner.__init__()
  → Worker.load_model()
  → GPUModelRunner.load_model()
  → BaseModelLoader.load_model()
  → initialize_model() + load_weights() + process_weights_after_loading()
  → EngineCore._initialize_kv_caches()
  → get_kv_cache_layer_configs()
  → determine_available_memory() / profile_run()
  → get_kv_cache_configs()
  → initialize_from_config() / initialize_kv_cache()
  → compile_or_warm_up_model()
  → capture_model()
  → LLMEngine.step() / EngineCore.step()
```

---

## 3. 为什么这个顺序不能乱

这个生命周期顺序不是随便组织的。

关键依赖是：

```text
ModelConfig 必须先于模型类解析；
ParallelConfig 必须先于 Executor / Worker 拓扑；
LoadConfig 必须先于 model loader 选择；
模型必须先加载，才能知道真实权重占用和 attention layers；
KV cache layer config 必须来自真实模型结构；
显存 profile 必须在模型加载后进行；
KV cache block 数必须在 profile 后才能确定；
物理 KV cache 必须在真实 forward 前初始化；
warmup / compile / CUDA graph capture 必须在模型和 KV cache ready 后进行；
Scheduler 必须拿到 KV cache config 后才能调度逻辑 blocks。
```

如果顺序打乱，会出现典型问题：

```text
- 还没加载模型就 profile 显存：不知道模型权重实际占用；
- 还没拿 KV cache layer config 就分配 cache：不知道每层需要什么 cache；
- 还没初始化 distributed 就构造模型：TP / PP rank 信息不完整；
- 还没分配 KV cache 就 capture：capture 的 forward 缺少真实 cache 张量；
- 还没确定 runner / convert 就解析模型类：可能拿错 generation / pooling class。
```

---

## 4. 第一阶段：用户参数进入 EngineArgs

`EngineArgs` 是用户参数进入 vLLM 配置系统的入口，定义在 `vllm/engine/arg_utils.py`。

它的 `__post_init__()` 负责对用户输入做第一层整理，例如：

```text
- 处理 model / tokenizer / revision；
- 处理 quantization 相关参数；
- 加载插件；
- 规范化部分参数默认值；
- 把 dict 形式的子配置（例如 watchdog_config）转成对应 Config 对象；
- 为后续 create_engine_config() 准备字段。
```

这一阶段还不是运行时对象创建阶段。

可以理解为：

```text
EngineArgs = 用户参数的结构化容器。
```

---

## 5. 第二阶段：EngineArgs 创建 VllmConfig

核心入口是 `EngineArgs.create_engine_config(self, usage_context=None, headless=False)`。

它按固定顺序准备配置，关键步骤是：

```text
1. create_logging_config() → configure_logging_if_needed()
2. current_platform.pre_register_and_update()
3. DeviceConfig(device=current_platform.device_type)
4. current_platform.validate_environ(...)
5. maybe_override_with_speculators(...)（判断模型本身是否是 speculator）
6. create_model_config() → ModelConfig
7. _check_feature_supported()
8. _set_default_chunked_prefill_and_prefix_caching_args(model_config)
   _set_default_reasoning_config_args()
9. CacheConfig(...)
10. ParallelConfig(...)
11. create_speculative_config()
12. SchedulerConfig(...)
13. lora_config
14. attention_config / mamba_config / kernel_config（deepcopy）
15. create_load_config()
16. create_observability_config()
17. compilation_config = copy.deepcopy(self.compilation_config)
18. OffloadConfig(...)
19. VllmConfig(...)
```

`VllmConfig(...)` 的构造参数覆盖了完整配置面：

```text
model / cache / parallel / scheduler / device / load / offload / attention
aux_output / engram / mamba / kernel / lora / speculative / watermark / diffusion
structured_outputs / observability / logging / compilation
kv_transfer / kv_events / ec_events / ec_transfer / ec_manager
reasoning / profiler / additional_config
optimization_level / performance_mode / weight_transfer / watchdog / shutdown_timeout
```

这一阶段最重要的是：

```text
用户参数不再是一堆 CLI flag，
而是变成了 VllmConfig 聚合对象。
```

---

## 6. VllmConfig 是什么

`VllmConfig` 定义在 `vllm/config/vllm.py`，是一个带 `config(...)` 装饰的 dataclass，聚合了启动和运行时需要的大部分子配置。

`VllmConfig.__post_init__()` 负责“配置账本”的收尾工作，主要动作包括：

```text
1. 生成 instance_id（时间戳）；
2. 若 model_config.is_submodel_config，只解析少量派生值后提前返回；
3. _resolve_specialized_decode_switch()、_resolve_mm_encoder_only()；
4. mm_encoder_only 时关闭 prefix caching；
5. _limit_max_model_len_to_draft()（draft 的 max_model_len 先生效）；
6. try_verify_and_update_config()：调用按 architecture 注册的模型配置钩子；
7. _reject_mismatched_float_kv_cache()、_resolve_and_verify_engram_config()；
8. _check_supports_watermarking()、parallel_config.set_dcp_defaults()；
9. EPLB 冗余专家归一化、model_config.verify_with_parallel_config()；
10. LoRA 侧 verify_with_parallel_config / kernel / compilation / model / speculative；
11. quant_config 解析（_get_quantization_config）、_verify_direct_reload_compat()；
12. current_platform.apply_config_platform_defaults()；
13. cudagraph mode 归一化与 _set_cudagraph_sizes()；
14. current_platform.check_and_update_config()；
15. _post_init_kv_transfer_config()（按 cache offloading 派生 connector）；
16. _verify_aux_output_compatibility()、_maybe_disable_dynamic_sd_for_data_parallel() 等。
```

其中 `try_verify_and_update_config()` 的职责很具体：按 `MODELS_CONFIG_MAP` 找到 architecture 对应的配置类并调用 `verify_and_update_config(self)`，另外还会处理 hybrid attention/mamba（`HybridAttentionMambaModelConfig`）、`convert_type == "classify"`（`SequenceClassificationConfig`）以及 Run:ai 对象存储的 `load_format` 覆盖。

平台钩子在 `vllm/platforms/interface.py` 的 `Platform` 上：

```text
pre_register_and_update()          配置创建前的注册 / 更新
apply_config_platform_defaults()   平台默认值
check_and_update_config()          平台兼容性检查与最终改写
validate_environ()                 环境变量校验
get_compile_backend()              torch.compile backend
support_static_graph_mode()        是否支持静态图 / cudagraph
```

因此：

```text
VllmConfig = 启动前最终配置账本。
```

后续 EngineCore、Executor、Worker、ModelRunner 都会从同一个 `VllmConfig` 中取配置。

---

## 7. ModelConfig 在生命周期中的特殊地位

虽然 `VllmConfig` 是总配置，但 `ModelConfig` 是最早触发大量模型相关解析的子配置。

`ModelConfig.__post_init__()` 会：

```text
1. 规范化 served_model_name / tokenizer / revision；
2. 拆分 dict 形式与 flat 形式的 hf_overrides；
3. 读取 HF config（get_config）；
4. 提取 hf_text_config（get_hf_text_config）；
5. 生成 ModelArchitectureConfig（get_model_arch_config）；
6. 读取 architectures；
7. 决定 runner_type / convert_type；
8. 通过 ModelRegistry.inspect_model_cls() 得到 _ModelInfo，并保存 _model_info / arch；
9. 初始化 pooling / multimodal 相关配置；
10. 推导 dtype / max_model_len / attention 类型等。
```

关键符号：

```text
get_config()                  vllm/transformers_utils/config.py
get_hf_text_config()          vllm/config/model.py
get_model_arch_config()       vllm/config/model.py
ModelRegistry.inspect_model_cls()  vllm/model_executor/models/registry.py
supports_multimodal_inputs    vllm/config/model.py
is_lora_supported             vllm/config/model.py
verify_with_parallel_config   vllm/config/model.py
```

这说明：

```text
模型类的能力信息在模型真正实例化前就已经被检查过。
```

后续很多运行时配置都依赖 `_model_info`：

```text
pooling 默认策略；
multimodal_config 是否创建；
PP 是否支持；
attention 类型；
prefix caching / chunked prefill 是否支持。
```

---

## 8. 第三阶段：LLMEngine / AsyncLLM 创建 EngineCoreClient

V1 有两类前端入口：

```text
LLMEngine：vllm/v1/engine/llm_engine.py，类注释写明是
           “Legacy LLMEngine for backwards compatibility”，
           面向 add_request() / step() 同步用法；
AsyncLLM：vllm/v1/engine/async_llm.py，实现 EngineClient 协议
          （vllm/engine/protocol.py），面向异步 generate() / encode()。
```

两者的 `from_engine_args()` 都先创建配置：

```python
vllm_config = engine_args.create_engine_config(usage_context)
executor_class = Executor.get_class(vllm_config)
```

然后创建 `EngineCoreClient`：

```python
self.engine_core = EngineCoreClient.make_client(...)
```

这说明外层 Engine 本身不是直接加载模型的地方。

它的职责更像：

```text
1. 持有 VllmConfig；
2. 创建 EngineCoreClient；
3. 接请求、加请求、拉输出；
4. 调用 EngineCore 的 step 结果。
```

---

## 9. EngineCoreClient 到 EngineCore

`EngineCoreClient.make_client()` 在 `vllm/v1/engine/core_client.py`，不同运行模式创建不同 client：

```text
InprocClient      同进程直接持有 EngineCore，供 LLMEngine 的 add_request / step 使用
MPClient          多进程 client 基类
SyncMPClient      同步多进程 client
AsyncMPClient     异步多进程 client
DPAsyncMPClient   DP 场景的异步 client
DPLBAsyncMPClient DP + 负载均衡（hybrid lb）场景的异步 client
```

单进程 inproc 路径里：

```text
EngineCoreClient.make_client()
  → InprocClient
  → EngineCore(...)
```

`InprocClient.__init__()` 直接构造 `EngineCore(vllm_config, executor_class, collect_stats, ...)`，并用 `weakref.finalize` 在回收时关闭 engine core。

这一步开始进入真正的核心运行时对象创建。

---

## 10. 第四阶段：EngineCore 初始化

`EngineCore` 定义在 `vllm/v1/engine/core.py`，构造签名是：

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

注意：`executor_class` 是由调用方（前端或 client）选好后传进来的，`EngineCore` 自己不再选择 executor 类型。

关键动作顺序：

```text
1. 记录 checkpoint 状态、加载插件（load_general_plugins）；
2. self.model_executor = executor_class(vllm_config)；
3. measure_encoder_output_widths(...)；
4. kv_cache_config = self._initialize_kv_caches(vllm_config)；
5. StructuredOutputManager(vllm_config)；
6. Scheduler = vllm_config.scheduler_config.get_scheduler_cls()；
7. 用 resolve_kv_cache_block_sizes() 得到 scheduler/hash block size；
8. 构造 Scheduler(vllm_config=..., kv_cache_config=..., ...)；
9. batch_queue_size = vllm_config.max_concurrent_batches；
10. self.step_fn = self.step 或 self.step_with_batch_queue。
```

这个顺序很关键：

```text
Executor / Worker / ModelRunner / model 先创建；
KV cache profiling 和初始化随后发生；
Scheduler 最后拿着 KV cache config 初始化。
```

因为 Scheduler 需要知道：

```text
KV cache blocks 有多少、每组 cache 怎么组织、能调度多少请求/token。
```

---

## 11. 第五阶段：Executor 选择和初始化

Executor 类选择入口：`Executor.get_class(vllm_config)`（`vllm/v1/executor/abstract.py`）。

它根据 `parallel_config.distributed_executor_backend` 选择：

```text
ray               → RayExecutorV2
mp                → MultiprocExecutor
uni               → UniProcExecutor
external_launcher → ExecutorWithExternalLauncher
Executor 子类      → 直接使用该类
其他字符串         → resolve_obj_by_qualname，并要求是 Executor 子类
```

`Executor.__init__(vllm_config)` 会保存关键配置：

```text
model_config
cache_config
lora_config
load_config
parallel_config
scheduler_config
device_config
speculative_config
observability_config
```

然后调用具体后端的 `self._init_executor()`。

也就是说：

```text
Executor 抽象层保存配置，具体子类负责创建 Worker 和通信后端。
```

抽象层同时提供跨 Worker 的 RPC 入口，例如：

```text
initialize_from_config(kv_cache_configs)
compile_or_warm_up_model()
determine_available_memory()
get_kv_cache_layer_configs()
get_supported_kv_cache_layouts()
set_kv_cache_layout(...)
extend_kv_cache(num_blocks)
execute_model(...) / sample_tokens(...)
```

---

## 12. UniProcExecutor 示例：创建 Worker 并加载模型

以单进程路径为例。

`UniProcExecutor._init_executor()` 的关键步骤：

```text
1. self.driver_worker = WorkerWrapperBase(rpc_rank=0)
2. init_worker(all_kwargs=[kwargs])
3. init_device()
4. load_model()（弹性 EP 扩缩时改为 elastic_ep_execute("load_model")）
5. current_platform.update_block_size_for_backend(self.vllm_config)
```

注意这里有一个非常重要的顺序：

```text
Worker 在 Executor 初始化期间就会 load_model。
```

也就是说，到 `EngineCore._initialize_kv_caches()` 执行显存 profile 时，模型权重已经在设备上了。

---

## 13. WorkerWrapperBase 如何创建真实 Worker

`WorkerWrapperBase.init_worker()`（`vllm/v1/worker/worker_base.py`）会：

```text
1. 从 kwargs 取 vllm_config 并保存；
2. 打开 trace function call、加载插件；
3. current_platform.register_triton_kernel_overrides()；
4. 解析 parallel_config.worker_cls（必须是字符串 qualname，
   传类对象会直接报错“passing worker_cls is no longer supported”）；
5. 若配置了 worker_extension_cls，则动态注入为基类，
   并检查属性冲突；
6. 处理 assigned_physical_gpu_ids 等启动参数。
```

然后实例化真实 worker：

```text
Worker（vllm/v1/worker/gpu_worker.py）/ CPUWorker / 其它平台 worker
```

所以 worker 类型不是写死在 executor 里，而是由配置和平台共同决定。

可以理解为：

```text
Executor 持有 WorkerWrapper；
WorkerWrapper 根据 worker_cls 创建真实 Worker；
真实 Worker 再持有 ModelRunner。
```

---

## 14. 第六阶段：Worker 初始化 device

GPU worker 的 device 初始化入口是 `Worker.init_device()`（`vllm/v1/worker/gpu_worker.py`）。

它做的关键事情：

```text
1. 处理 local rank / 物理 GPU 映射，设置 cuda device；
2. current_platform.check_if_supports_dtype(...)；
3. init_worker_distributed_environment(...)（在显存快照之前，让 NCCL buffer 计入基线）；
4. set_random_seed(model_config.seed)；
5. 预热 cuBLAS / cuBLASLt handle，freeze_gc_heap()；
6. MemorySnapshot + request_memory()，记录 init_snapshot / requested_memory；
7. _init_workspace_and_model_runner()：初始化 workspace manager，
   并构造 self.model_runner。
```

`_make_model_runner()` 决定 runner 类型：

```text
vllm_config.is_mm_encoder_only → MMEncoderModelRunner
否则                            → GPUModelRunner
```

这个阶段还没有加载模型权重。

它的目标是让当前 rank / device 准备好：

```text
device ready + distributed ready + model_runner object ready
```

---

## 15. GPUModelRunner 初始化

`GPUModelRunner` 定义在 `vllm/v1/worker/gpu/model_runner.py`，构造签名是 `__init__(self, vllm_config: VllmConfig, device: torch.device)`。

它会保存几乎所有执行相关配置：

```text
vllm_config / model_config / cache_config / compilation_config
lora_config / load_config / parallel_config / scheduler_config
speculative_config / observability_config
```

同时初始化：

```text
- max_model_len / max_num_tokens / max_num_reqs；
- PP 状态（use_pp / is_first_pp_rank / is_last_pp_rank / pp_handler）；
- DCP 状态（dcp_size / dcp_rank / cp_interleave）；
- 多模态：supports_mm_inputs、encoder_cache（首个 PP rank）、ec_connector；
- speculator（最后一个 PP rank，init_speculator）；
- req_states（RequestState）与 input_buffers（InputBuffers）；
- lora_state 与 lora_capture_cases；
- kv_connector（默认 NO_OP_KV_CONNECTOR）；
- eplb（EPLBController）、aux_output_connector（初始为 None）；
- cudagraph_manager（初始为 None，capture 前创建）；
- execute_model_state（用于 execute_model → sample_tokens 之间传状态）。
```

但注意：

```text
GPUModelRunner.__init__() 创建的是执行容器，
真正模型权重还没加载，物理 KV cache 也还没分配。
```

---

## 16. 第七阶段：Worker.load_model 加载模型

`Worker.load_model()` 在内存池上下文里调用：

```python
self.model_runner.load_model(load_dummy_weights=load_dummy_weights)
```

上下文包括权重内存池、`set_current_vllm_config(vllm_config)`、allocator 配置与外部权重计量。加载结束后如果配置了 `load_config.release_weight_page_cache`，还会做全局 barrier 后释放 checkpoint 页缓存。

`GPUModelRunner.load_model()` 的核心逻辑：

```python
model_loader = get_model_loader(self.vllm_config.load_config)
self.model = model or model_loader.load_model(
    vllm_config=self.vllm_config,
    model_config=self.vllm_config.model_config,
)
```

之后还会处理：

```text
- LoRA model 包装（load_lora_model）；
- aux hidden states 输出层（set_eagle3_aux_hidden_state_layers）；
- speculator 加载（DraftModelSpeculator.load_model）；
- EPLB 注册（maybe_register_model / maybe_register_speculator）；
- model_state 构造（init_model_state）；
- sampler / rejection_sampler / batch_sharder / pooling_runner；
- offloader post_init；
- stock torch.compile（compile_model_with_stock_torch）；
- 模型内存使用统计。
```

因此，模型加载不是单纯 `from_pretrained()`，而是 vLLM 的模型类解析、权重加载、包装和执行优化准备的集合。

---

## 17. model loader 内部发生什么

model loader 选择入口：`vllm/model_executor/model_loader/__init__.py` 的 `get_model_loader(load_config)`（内部是 `get_model_loader_cls()` 查表后实例化）。

基础加载流程在 `vllm/model_executor/model_loader/base_loader.py` 的 `BaseModelLoader.load_model()`：

```text
1. create_model()：initialize_model() 创建模型对象；
2. load_weights() 加载权重；
3. process_weights_after_loading() 做量化 / attention 后处理；
4. model.eval() + bind_model_loader() 并返回。
```

`create_model()` 还会调用 `log_online_quantization()` 与 `log_model_inspection()`。

`initialize_model()` 定义在 `vllm/model_executor/model_loader/utils.py`，它会先解析模型类：

```python
if model_class is None:
    model_class, _ = get_model_architecture(model_config)
```

然后按新式接口实例化：

```python
model = model_class(vllm_config=vllm_config, prefix=prefix)
```

如果模型类不接受 `vllm_config` / `prefix`，会退化为老式参数猜测并给出 DeprecationWarning。

这条链路把前面 registry 解析到的模型类真正变成可执行的模型实例。

---

## 18. 第八阶段：EngineCore 初始化 KV caches

模型加载完成后，`EngineCore.__init__()` 会调用：

```python
kv_cache_config = self._initialize_kv_caches(vllm_config)
```

这一步是启动过程中最关键的资源规划阶段，主流程是：

```text
1. 向 Worker 查询 KV cache layer configs；
2. 解析 mamba block size、KV cache layout、global KV cache groups；
3. 按需关闭 extensible KV cache；
4. profile 可用显存；
5. 用 layer configs + 可用显存生成 KVCacheConfig；
6. 生成 scheduler 侧 KV cache config 并回写 cache_config.num_gpu_blocks；
7. 让 worker / model runner 分配物理 KV cache（initialize_from_config）；
8. 调用 compile_or_warm_up_model() 做 warmup / compile / capture；
9. extensible KV cache 场景下再做最终容量测量与 extend_kv_cache。
```

---

## 19. 查询 KV cache layer config

EngineCore 先调用：

```python
layer_configs = self.model_executor.get_kv_cache_layer_configs()
```

对应实现链路：

```text
Executor.get_kv_cache_layer_configs()      vllm/v1/executor/abstract.py（collective_rpc）
Worker.get_kv_cache_layer_configs()        vllm/v1/worker/gpu_worker.py
GPUModelRunner.get_kv_cache_layer_configs()
```

返回值是每个 worker 的 `dict[str, KVCacheLayerConfig]`。它会基于真实模型里的 attention layers 生成每层 KV cache 需求。

这一步必须在模型加载后发生，因为：

```text
只有模型实例存在后，才能遍历 attention layers，知道每个 layer 的 KV cache spec。
```

---

## 20. profile 可用显存

EngineCore 随后调用：

```python
available_gpu_memory = self.model_executor.determine_available_memory()
```

Worker 侧实现是 `Worker.determine_available_memory()`，关键动作：

```text
1. 清理缓存并进入 memory profiling 上下文；
2. 调用 model_runner.profile_run()；
3. 结合 init_snapshot / requested_memory / 峰值占用，
   估算可用于 KV cache 的显存（返回 int 字节数）。
```

为什么要 profile？

```text
模型权重占用、激活峰值、临时 buffer、编译相关开销，
都不是只靠配置字段就能精确知道的。
```

所以 vLLM 会先实际跑一次 profile，再决定 KV cache 能分多少 blocks。

---

## 21. 生成 KVCacheConfig 和 scheduler cache config

profile 完成后，EngineCore 会生成 KV cache 配置：

```text
get_kv_cache_configs(vllm_config, layer_configs, available_gpu_memory, global_kv_cache_groups)
generate_scheduler_kv_cache_config(kv_cache_configs)
update_kv_cache_capacity(...)（非 extensible 场景）
```

这一阶段会把：

```text
KV cache layer config
可用 GPU memory
cache_config
parallel_config
model_config
```

合并成最终的 KV cache 规划，并把 `num_blocks`、`block_size` 回写到 `vllm_config.cache_config`。

这里有两个层面的配置：

```text
Worker / ModelRunner 侧：物理 KV cache 怎么分配；
Scheduler 侧：逻辑 block 怎么管理和调度。
```

两者来自同一个规划结果，但用途不同。

---

## 22. 分配物理 KV cache

EngineCore 调用：

```python
self.model_executor.initialize_from_config(kv_cache_configs)
```

Executor 抽象实现是通过 `collective_rpc` 转发到每个 Worker；Worker 侧 `initialize_from_config(kv_cache_config)` 会：

```text
1. 把 num_gpu_blocks / kv_cache_layout / hash_block_size 等写回 cache_config；
2. 非 extensible 场景调用 ensure_kv_transfer_initialized() 建立 KV transfer group；
3. 调用 model_runner.initialize_kv_cache(..., extensible=...)。
```

`GPUModelRunner.initialize_kv_cache()` 会：

```text
1. 保存 KVCacheConfig；
2. extensible 场景先创建 ExtensibleKVCache（先保留地址空间，只提交 null block）；
3. 初始化 attention backend（init_attn_backend）与 metadata builders；
4. 构造 adaptive verification manager；
5. 让 model_state 初始化随 KV cache layout 变化的内部结构；
6. 分配 KV cache tensors、bind 到 attention layers；
7. 创建 UBatchRunner（batch overlap，maybe_build_ubatch_runner）；
8. 构造 kv_connector = get_kv_connector(...)（无 connector 时为 NO_OP_KV_CONNECTOR）；
9. 按需初始化 aux_output_connector 并注册输出存储。
```

这一步完成后，模型 forward 所需的 KV cache 才真正存在。

---

## 23. warmup / compile / CUDA graph capture

warmup 不在 `initialize_from_config()` 内部，而是由 EngineCore 在 KV cache 分配后显式调用：

```python
compilation_times = self.model_executor.compile_or_warm_up_model()
```

Executor 侧仍是 `collective_rpc("compile_or_warm_up_model")`，并把各 worker 的编译耗时取最大值写回 `compilation_config.compilation_time`。

Worker 侧 `Worker.compile_or_warm_up_model()` 的关键动作：

```text
1. 计算需要单独 compile/warmup 的 batch size（compile_sizes 去掉 cudagraph capture sizes，
   并补齐 compile ranges 端点）；
2. 对每个 size 调 model_runner._dummy_run(...)；
3. maybe_remove_all_loras()；
4. kernel_warmup(self)；
5. 按需 warmup_kernels() / KV cache sizing warmup（extensible 场景）；
6. 非 enforce_eager 时 model_runner.capture_model()；
7. 非 pooling 模型再做一次 _dummy_run，并在最后一个 PP rank 调 _dummy_sampler_run() 预热 sampler；
8. 重置随机种子；
9. 需要时触发 Inductor 的进程内 lazy init。
```

这一步结束后，运行时才进入：

```text
模型已加载；
KV cache 已分配；
attention backend ready；
编译 / graph capture ready；
sampler / pooler warmup ready。
```

也就是 ready 状态。

---

## 24. Scheduler 为什么在 KV cache 后创建

在 `EngineCore.__init__()` 中，Scheduler 创建发生在 `_initialize_kv_caches()` 之后。

Scheduler 类来自 `vllm_config.scheduler_config.get_scheduler_cls()`，构造时直接拿到：

```text
vllm_config
kv_cache_config
structured_output_manager
block_size / hash_block_size
```

更具体地说，Scheduler 要知道：

```text
- 总共有多少 KV blocks；
- 每个 request 最多能占多少 token；
- 每轮 max_num_batched_tokens；
- max_num_seqs；
- 是否启用 prefix caching；
- 是否有 encoder cache / multimodal cache；
- 是否有 external KV transfer。
```

所以 Scheduler 不是纯配置对象，它依赖初始化阶段产生的 runtime KV cache 规划。

---

## 25. 启动完成后的第一轮 step

外层 `LLMEngine.step()` 会先取 EngineCore 输出：

```python
outputs = self.engine_core.get_output()
```

`InprocClient.get_output()` 内部调用：

```python
outputs, model_executed = self.engine_core.step_fn()
self.engine_core.post_step(model_executed=model_executed)
```

其中 `step_fn` 在 EngineCore 初始化时选定：无 batch queue 时是 `step`，有 batch queue（PP / async scheduling）时是 `step_with_batch_queue`。

`EngineCore.step()` 主流程：

```python
scheduler_output = self.scheduler.schedule(self._should_throttle_prefills())
future = self.model_executor.execute_model(scheduler_output, non_block=True)
grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)
model_output = self._wait_for_output(future)
if model_output is None:
    model_output = self.model_executor.sample_tokens(grammar_output)
engine_core_outputs = self.scheduler.update_from_output(
    scheduler_output, model_output
)
```

`post_step()` 在异步调度关闭且本轮确实执行了模型时，还会通过 `model_executor.take_draft_token_ids()` 取回 draft token 并更新 scheduler。

这时启动阶段创建的对象开始进入运行时闭环：

```text
Scheduler 使用 KV cache manager 做调度；
Executor 把 SchedulerOutput 发给 Worker；
Worker 调用 ModelRunner；
ModelRunner 使用模型实例、InputBatch、attention backend、KV cache 执行 forward；
输出返回 Scheduler 更新状态。
```

---

## 26. execute_model 运行时链路

Executor 抽象层通过 `collective_rpc("execute_model", ...)` 分发（`non_block=True` 时返回 Future）。

UniProc 路径直接 `run_method(self.driver_worker, "execute_model", ...)`；`Worker.execute_model()` 再调用：

```python
output = self.model_runner.execute_model(scheduler_output, intermediate_tensors)
```

`GPUModelRunner.execute_model()` 内部关键阶段：

```text
kv_connector.handle_preemptions(scheduler_output)
draft_tokens_handler.begin_step()（非 dummy run）
finish_requests / free_states / add_requests / update_requests
encoder_cache.update_encoder_inputs()
block_tables.apply_staged_writes()
aux_output_connector.begin_step()
0-token 时 kv_connector.no_forward() 直接返回
gather_batch_req_state()
prepare_inputs()（含 LoRA active adapter 设置）
prepare_attn()
kv_connector.pre_forward()
set_forward_context(...)（或 FULL cudagraph 下 cudagraph_manager.run_fullgraph）
model forward / run_pw_graph / ubatch_runner.run
kv_connector.finish_forward() / post_forward()
暂存 ExecuteModelState 并返回 None
EngineCore 侧调用 sample_tokens(grammar_output)
ModelRunnerOutput
```

这说明启动阶段的所有准备最终都会汇聚到 `GPUModelRunner.execute_model()`。

---

## 27. 各子配置在生命周期中的使用位置

### 27.1 ModelConfig

主要影响：

```text
- HF config 加载；
- architecture / registry 解析；
- runner_type / convert_type；
- dtype / max_model_len；
- multimodal / pooling / attention 类型；
- 模型类实例化；
- ModelRunner forward 行为。
```

使用阶段：

```text
配置阶段、模型加载阶段、KV layer config 阶段、运行时 forward 阶段。
```

### 27.2 LoadConfig

主要影响：

```text
- 选择 model loader；
- 权重格式；
- download / safetensors / pt / dummy weights 等加载路径；
- draft 模型可用 draft_load_config 覆盖。
```

主要使用阶段：

```text
GPUModelRunner.load_model()
  → get_model_loader(load_config)
  → model_loader.load_model()
```

运行时每轮 step 通常不再直接依赖 LoadConfig。

### 27.3 ParallelConfig

主要影响：

```text
- executor backend；
- worker_cls；
- TP / PP / DP / DCP / PCP；
- distributed groups；
- 每个 rank 的模型层范围；
- PP 是否需要 intermediate tensors；
- EPLB 冗余专家。
```

使用阶段：

```text
Executor 创建、Worker 初始化 distributed、ModelRunner 初始化、模型 forward、KV cache 分布。
```

### 27.4 CacheConfig

主要影响：

```text
- block size；
- GPU memory utilization；
- num_gpu_blocks；
- prefix caching；
- mamba cache；
- KV cache dtype / layout；
- kv_offloading_size / kv_offloading_backend。
```

使用阶段：

```text
profile 前提供约束；
profile 后写回 num_gpu_blocks / block_size；
initialize_kv_cache 分配物理 cache；
runtime step 中由 Scheduler / ModelRunner 共同使用。
```

### 27.5 SchedulerConfig

主要影响：

```text
- max_num_batched_tokens；
- max_num_seqs；
- max_model_len 调度边界；
- chunked prefill；
- async scheduling / async_scheduling_depth；
- structured output 相关调度配合。
```

使用阶段：

```text
Scheduler 创建、ModelRunner InputBatch 大小、每轮 schedule。
```

### 27.6 CompilationConfig

主要影响：

```text
- compile sizes；
- CUDA graph capture sizes / mode；
- cudagraph dispatch；
- torch.compile 行为；
- warmup / capture 策略。
```

使用阶段：

```text
VllmConfig post_init 归一化、GPUModelRunner 初始化、load_model 接 compile、
compile_or_warm_up_model、capture_model、runtime cudagraph replay。
```

### 27.7 其他配置

```text
AuxOutputConfig         AuxOutputWorkerConnector 的 begin_step / prepare_output / close
WatermarkConfig         采样阶段包装 sampler
KernelConfig            kernel 选择与 JIT warmup
AttentionConfig         attention backend 选择
OffloadConfig           权重 offload（get_offloader().post_init()）
LoggingConfig           启动日志初始化
WatchdogConfig          EngineCoreProc / MultiprocExecutor 的堆栈 dump 监控
WeightTransferConfig    reload / 权重传输兼容性校验
ECEventsConfig / ECTransferConfig / EncoderCacheManagerConfig
                        encoder cache 事件、跨实例传输、自定义 manager
```

---

## 28. 启动对象和运行时对象的边界

### 配置对象

```text
EngineArgs
VllmConfig
ModelConfig
CacheConfig
ParallelConfig
SchedulerConfig
LoadConfig
CompilationConfig
```

这些对象回答：

```text
应该怎么构建运行时。
```

### 运行时控制对象

```text
LLMEngine / AsyncLLM
EngineCoreClient
EngineCore
Executor
WorkerWrapper
Worker
```

这些对象回答：

```text
谁负责调度、分发、设备生命周期和控制面。
```

### 执行对象

```text
GPUModelRunner
model instance
InputBatch / RequestState
KV cache tensors
attention backend
Sampler / RejectionSampler / PoolingRunner
cudagraph manager
```

这些对象回答：

```text
一次 batch 如何真正跑进模型。
```

边界一句话：

```text
配置对象决定结构，控制对象组织生命周期，执行对象完成 forward / sampling。
```

---

## 29. 一个完整启动例子：单进程 GPU V1

以最常见的单进程 GPU V1 为例，顺序是：

```text
1. 用户传入 model、dtype、max_model_len、gpu_memory_utilization 等参数；
2. EngineArgs 保存用户参数；
3. create_engine_config() 创建 logging / device / ModelConfig / CacheConfig /
   ParallelConfig / SpeculativeConfig / SchedulerConfig / LoRA / attention /
   mamba / kernel / LoadConfig / ObservabilityConfig / CompilationConfig /
   OffloadConfig，并构造 VllmConfig；
4. ModelConfig 读取 HF config，解析 architectures，inspect 模型能力；
5. VllmConfig.__post_init__ 做跨配置校验、平台钩子、cudagraph 归一化；
6. LLMEngine.from_engine_args() 用 Executor.get_class() 选 executor class；
7. EngineCoreClient 创建 InprocClient；
8. InprocClient 创建 EngineCore；
9. EngineCore 构造 UniProcExecutor；
10. UniProcExecutor 创建 WorkerWrapper；
11. WorkerWrapper 创建 Worker；
12. Worker.init_device() 设置 device / distributed，并创建 GPUModelRunner；
13. Worker.load_model() 调 GPUModelRunner.load_model()；
14. ModelRunner 选择 model loader，initialize_model() 解析 model class 并实例化；
15. model loader 加载权重并 process_weights_after_loading()；
16. EngineCore._initialize_kv_caches() 查询 KV cache layer configs；
17. Worker determine_available_memory() 估算可用 KV cache 显存；
18. EngineCore 生成 KVCacheConfig 与 scheduler KV cache config；
19. Worker / ModelRunner initialize_kv_cache() 分配物理 KV cache；
20. Worker compile_or_warm_up_model() 做 dummy run、kernel warmup、CUDA graph capture；
21. Scheduler 创建完成，Engine 进入 ready；
22. 第一次 step 时 SchedulerOutput 被发给 ModelRunner 执行。
```

---

## 30. 容易混淆的点

### 30.1 VllmConfig 创建后模型是否已经加载？

没有。

`VllmConfig` 只是配置聚合和校验结果。

模型加载发生在：

```text
Executor._init_executor()
  → Worker.load_model()
  → GPUModelRunner.load_model()
```

### 30.2 ModelConfig inspect 了模型类，是否等于实例化模型？

不是。

`ModelConfig` 阶段只是通过 registry 获取 `_ModelInfo`。

真正实例化发生在：

```text
BaseModelLoader.create_model()
  → initialize_model()
```

### 30.3 Scheduler 是最早创建的吗？

不是。

在 V1 `EngineCore` 中，Scheduler 创建在 KV cache 初始化之后。

原因是 Scheduler 需要 KV cache block 规划。

### 30.4 为什么 load_model 在 determine_available_memory 前？

因为 profile 显存必须包含模型权重占用。

如果不先加载模型，profile 出来的可用显存会过高，KV cache block 数会不真实。

### 30.5 initialize_from_config 与 warmup 是什么关系？

当前实现里两者是 EngineCore 显式串联的两步：

```text
model_executor.initialize_from_config(kv_cache_configs)   # 分配物理 KV cache
model_executor.compile_or_warm_up_model()                 # 编译 / warmup / capture
```

`initialize_from_config()` 只负责“按 KVCacheConfig 把 KV cache 装好”，不再隐式包含 warmup。

### 30.6 LoadConfig 是否影响每轮 step？

通常不直接影响。

`LoadConfig` 主要在启动加载阶段使用。

每轮 step 更多依赖：

```text
SchedulerConfig
CacheConfig
ModelConfig
ParallelConfig
CompilationConfig
```

---

## 31. 从“回答问题”的角度总结

如果要问：

```text
从配置到运行时对象的生命周期顺序是什么？
```

可以回答：

```text
vLLM 先用 EngineArgs 承接用户参数，再通过 create_engine_config() 构造 VllmConfig 和各子配置。
ModelConfig 会在这个阶段读取 HF config、解析 architecture、inspect 模型能力，并决定 runner / convert / multimodal / pooling 等关键属性。

随后 LLMEngine 或 AsyncLLM 创建 EngineCoreClient，EngineCore 按调用方传入的 executor_class 创建 Executor。
Executor 创建 Worker，Worker 初始化 device 和 distributed，再创建 GPUModelRunner 并加载模型。
模型加载完成后，EngineCore 查询模型的 KV cache layer configs，调用 Worker profile 显存，生成 KVCacheConfig 和 scheduler KV cache config。
接着 Worker / ModelRunner 分配物理 KV cache，再执行 warmup、compile、CUDA graph capture。
最后 Scheduler 和执行层进入 ready 状态，每轮 EngineCore.step() 由 Scheduler 生成 SchedulerOutput，经 Executor / Worker 送到 ModelRunner 执行；当前实现中 forward 可先返回 None 并由 EngineCore 再调用 sample_tokens() 取出 ModelRunnerOutput，随后更新 Scheduler 状态。
```

最短心智模型：

```text
配置构造 → 运行时对象创建 → 模型加载 → KV cache 规划和分配 → 编译预热 → step 闭环。
```

---

## 32. 最关键流程图

```text
用户参数 / CLI / API
  ↓
EngineArgs
  ↓ create_engine_config()
VllmConfig
  ├─ ModelConfig
  │    ├─ get_config()
  │    ├─ architectures
  │    ├─ ModelRegistry.inspect_model_cls()
  │    ├─ runner_type / convert_type
  │    └─ _model_info / model_arch_config
  ├─ CacheConfig
  ├─ ParallelConfig
  ├─ SchedulerConfig
  ├─ LoadConfig
  ├─ SpeculativeConfig
  ├─ ObservabilityConfig
  └─ CompilationConfig
  ↓
LLMEngine.from_engine_args() / AsyncLLM.from_engine_args()
  ↓
EngineCoreClient.make_client()
  ↓
EngineCore.__init__()
  ├─ executor_class(vllm_config)
  │    ↓
  │  Executor.__init__()
  │    ↓ _init_executor()
  │  WorkerWrapperBase.init_worker()
  │    ↓
  │  Worker
  │    ├─ init_device()
  │    │    ├─ set device
  │    │    ├─ init distributed
  │    │    └─ GPUModelRunner.__init__()
  │    └─ load_model()
  │         ↓
  │       GPUModelRunner.load_model()
  │         ↓
  │       get_model_loader(load_config)
  │         ↓
  │       BaseModelLoader.load_model()
  │         ├─ create_model() → initialize_model()
  │         │    ├─ get_model_architecture()
  │         │    └─ model_class(vllm_config, prefix)
  │         ├─ load_weights()
  │         └─ process_weights_after_loading()
  │
  ├─ _initialize_kv_caches()
  │    ├─ get_kv_cache_layer_configs()
  │    ├─ determine_available_memory()
  │    │    └─ GPUModelRunner.profile_run()
  │    ├─ get_kv_cache_configs()
  │    ├─ generate_scheduler_kv_cache_config()
  │    └─ model_executor.initialize_from_config()
  │         ├─ Worker.initialize_from_config()
  │         └─ GPUModelRunner.initialize_kv_cache()
  │              ├─ init attention backend
  │              ├─ allocate KV cache tensors
  │              └─ bind KV cache / 创建 kv_connector
  │
  ├─ model_executor.compile_or_warm_up_model()
  │    ├─ dummy run
  │    ├─ kernel warmup
  │    └─ GPUModelRunner.capture_model()
  │
  └─ Scheduler(...)
       ↓
ready
       ↓
LLMEngine.step()
  ↓
EngineCoreClient.get_output()
  ↓
EngineCore.step_fn()（step 或 step_with_batch_queue）
  ├─ scheduler.schedule()
  ├─ model_executor.execute_model()
  │    ↓
  │  Worker.execute_model()
  │    ↓
  │  GPUModelRunner.execute_model()
  │    ├─ 更新请求状态
  │    ├─ gather_batch_req_state()
  │    ├─ prepare_inputs() / prepare_attn()
  │    ├─ model forward
  │    └─ 暂存 ExecuteModelState / 返回 None
  ├─ model_executor.sample_tokens()
  └─ scheduler.update_from_output()
```

---

## 33. 最小心智模型

只记一条线：

```text
EngineArgs 把用户输入变成 VllmConfig；
VllmConfig 决定运行时对象怎么创建；
Executor / Worker / ModelRunner 把配置变成真实 device 上的模型实例；
EngineCore 用模型 profile 出 KV cache 规模并完成分配；
warmup / compile / capture 之后，EngineCore.step() 才进入稳定执行闭环。
```

再压缩成一句：

```text
vLLM 的启动不是“加载模型然后跑”，而是“配置解析 → 对象拓扑创建 → 模型加载 → 资源规划 → 执行优化 → 调度闭环”。
```
