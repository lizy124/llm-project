# 10. Executor / Worker / ModelRunner 的生命周期如何管理？

源码位置：

- `vllm/v1/executor/abstract.py`
- `vllm/v1/executor/uniproc_executor.py`
- `vllm/v1/executor/multiproc_executor.py`
- `vllm/v1/executor/ray_executor_v2.py`
- `vllm/v1/worker/worker_base.py`
- `vllm/v1/worker/gpu_worker.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/startup_plan.py`
- `vllm/v1/worker/workspace.py`
- `vllm/v1/engine/core.py`

本问题关注：Executor / Worker / ModelRunner 从初始化、KV cache 构建、模型 warmup、profile、sleep / wake_up，到 shutdown、异常监控和恢复，是如何组织成完整生命周期闭环的。

---

## 1. 一句话回答

vLLM V1 的生命周期可以压缩成：

```text
Executor 创建 Worker
  → Worker init_device()
  → Worker.load_model()
  → EngineCore determine_available_memory() 并推导 KV cache 配置
  → Worker initialize_from_config()
  → Worker compile_or_warm_up_model()
  → 正常 execute_model / sample_tokens 循环
  → profile / sleep / wake_up / control APIs
  → shutdown / failure callback / process cleanup
```

更细一点说：

```text
EngineCore 负责协调生命周期阶段；
Executor 负责把生命周期控制广播给所有 Worker；
Worker / ModelRunner 负责真正的设备初始化、模型加载、KV cache 分配、profiling 和资源释放。
```

---

## 2. 生命周期总览

可以按时间顺序拆成六段：

```text
1. 初始化前准备
2. Worker 启动与设备初始化
3. 模型加载与 KV cache 初始化
4. warmup / compile / profiling
5. 运行期控制：sleep / wake_up / profile / utility APIs
6. shutdown / 异常处理 / 资源回收
```

下面按这六段展开。

---

## 3. 初始化前准备：Executor 是怎么选出来的

Executor 的具体实现由配置决定：

```python
Executor.get_class(vllm_config)
```

它会根据 `parallel_config.distributed_executor_backend` 选择：

```text
UniProcExecutor
MultiprocExecutor
RayExecutorV2
ExecutorWithExternalLauncher
自定义 Executor 子类（可以是类对象，也可以是限定名）
```

对应关系是：

```text
- "uni"：UniProcExecutor；
- "mp"：MultiprocExecutor；
- "ray"：RayExecutorV2；
- "external_launcher"：ExecutorWithExternalLauncher；
- 传入类对象或字符串限定名：按该实现加载。
```

这一步决定了生命周期的通信方式：

```text
- 单进程：本地直接调用；
- 多进程：MessageQueue + WorkerProc 子进程；
- Ray：RayWorkerProc actor，但仍复用 MultiprocExecutor 的 MQ 控制面；
- external_launcher：torchrun 兼容启动器，distributed_init_method 为 env://。
```

---

## 4. Worker 启动与设备初始化

### 4.1 Worker 是如何被创建的

在多进程路径里，`MultiprocExecutor` 会启动 `WorkerProc`，再在子进程里创建真实 Worker。

在单进程路径里，`UniProcExecutor` 直接创建 `WorkerWrapperBase`，再初始化真实 Worker。

#### UniProcExecutor

`UniProcExecutor._init_executor()` 的逻辑：

```text
1. 创建 driver_worker = WorkerWrapperBase(rpc_rank=0)；
2. 由 _distributed_args() 计算 distributed_init_method / rank / local_rank；
3. 调用 set_worker_net_device() 设置网卡环境；
4. 调用 init_worker()，在进程内实例化配置的 Worker 类；
5. 调用 init_device()；
6. 调用 load_model()（弹性 EP 扩容启动时走 elastic_ep_execute("load_model")）；
7. 调用 current_platform.update_block_size_for_backend()。
```

#### MultiprocExecutor

多进程初始化中会：

```text
1. 父进程创建 distributed_init_method、RPC broadcast queue 和 WorkerProc 句柄；
2. 父进程启动 WorkerProc 子进程，并保留 death_writer 用于通知子进程退出；
3. 子进程 WorkerProc.__init__ 中创建 WorkerWrapperBase，并执行 init_worker / init_device / load_model；
4. 子进程在 init_device / load_model 之后初始化 message queues（多节点场景需要分布式组已就绪）；
5. WorkerProc.worker_main 发送 READY，并等待 MQ ready 后进入 worker_busy_loop；
6. 父进程 wait_for_ready() 等到所有 worker ready，启动 worker monitor，再等待 rpc_broadcast_mq / response_mqs ready。
```

子进程的 busy loop 还会在两次 RPC 之间轮询 `poll_kv_transfers()`，避免 KV transfer 的完成信号被长时间 RPC 阻塞。

---

### 4.2 init_device() 做什么

`WorkerBase.init_device()` 是设备初始化接口，GPU 实现由 `Worker.init_device()` 完成。

关键步骤：

```text
1. 设置当前 device，并处理 DP local rank / visible device 映射；
2. 发布 assigned_physical_gpu_ids 供拓扑查询；
3. 初始化分布式环境（先于 memory snapshot，让 NCCL buffer 计入基线）；
4. 检查 dtype 支持、设置随机种子、初始化 localized resources；
5. 预热 cuBLAS / cuBLASLt handle，冻结启动期 GC 堆；
6. 清理缓存并记录 memory snapshot / requested memory；
7. 通过 _init_workspace_and_model_runner() 建立 workspace manager；
8. 创建 ModelRunner（GPUModelRunner；多模态 encoder-only 场景为 MMEncoderModelRunner）；
9. 在 rank 0 上报告 usage stats。
```

其中最关键的是：

```python
init_worker_distributed_environment(...)
```

它会：

```text
- 初始化 batch invariance；
- 按 EPLB 配置覆盖环境变量；
- 设置 custom all-reduce；
- 初始化 distributed environment，并应用分布式超时；
- 初始化 TP / PP / prefill CP / decode CP model parallel；
- 初始化 EC transfer。
```

workspace manager 由 `init_workspace_manager()` 建立，参数包含 ubatch 数量、lane 数量和分配上下文；实际上限和扩缩容由 `WorkspaceManager` 自己维护，`lock_workspace()` 在 profiling / warmup 之后锁住，禁止继续增长。

### 4.3 为什么先 init_device 再 load_model

因为模型加载需要：

```text
- 已知 device；
- 已初始化分布式环境；
- 已配置 memory allocator / workspace；
- 已创建 model runner。
```

所以 `init_device()` 是“设备侧环境搭建”，`load_model()` 才是“模型权重真正装载”。

---

## 5. 模型加载：load_model()

### 5.1 Worker.load_model()

```python
with (
    self._maybe_get_memory_pool_context(tag="weights"),
    set_current_vllm_config(self.vllm_config),
    self._scoped_allocator_max_split(max_split_size_mb=_MAX_SPLIT_SIZE_MB),
    self._external_weight_charges.track(),
):
    self.model_runner.load_model(load_dummy_weights=load_dummy_weights)
```

这说明模型加载期间还会做：

```text
- 使用 weights 内存池；
- 设置当前 VllmConfig；
- 调整 allocator 分裂策略（_MAX_SPLIT_SIZE_MB）；
- 跟踪外部权重加载进程占用的显存；
- 让 ModelRunner 真正加载权重。
```

加载之后还会处理：

```text
- 可选地释放 checkpoint page cache；
- 外部权重回退时重算 requested_memory；
- 创建 PP transport；
- 启动 EC transfer 的 worker 服务；
- 创建 weight transfer engine；
- 切换到 serving 的 torch 线程数。
```

### 5.2 载入后可能还要初始化 weight transfer engine

如果配置了 `weight_transfer_config`：

```python
self.weight_transfer_engine = WeightTransferEngineFactory.create_engine(...)
```

这说明模型加载之后，Worker 还可能参与后续权重热更新。

---

## 6. KV cache 初始化：initialize_from_config()

### 6.1 EngineCore 先做 KV cache 配置推导

`EngineCore._initialize_kv_caches()` 是这一阶段的总调度者，主要步骤：

```python
layer_configs = self.model_executor.get_kv_cache_layer_configs()
...
# 存在 KV cache 时；注意力无关模型直接用 0 填充
available_gpu_memory = self.model_executor.determine_available_memory()
kv_cache_configs = get_kv_cache_configs(...)
scheduler_kv_cache_config = generate_scheduler_kv_cache_config(kv_cache_configs)
...
self.model_executor.initialize_from_config(kv_cache_configs)
compilation_times = self.model_executor.compile_or_warm_up_model()
```

这说明：

```text
EngineCore 先从 Worker 读取 KV cache layer config 和可用显存；
再解析 mamba block size、KV cache layout；
然后算出 kv cache 配置和 scheduler 侧配置；
把配置下发给 Worker 初始化真正的 KV cache；
最后再统一触发 compile / warmup。
```

这里还会处理几类初始化边界：

```text
- extensible KV cache 不可用时，先由 Executor 全局关闭；
- 如果 auto-fit 调整了 max_model_len，会通过 collective_rpc("update_max_model_len") 同步到 worker；
- 回写 cache_config.num_gpu_blocks / block_size；
- extensible KV cache 在 warmup 之后用 extend_kv_cache(num_blocks) 提交最终大小。
```

### 6.2 Worker 侧 initialize_from_config()

`Worker.initialize_from_config()` 负责：

```text
1. 更新 cache_config.num_gpu_blocks；
2. 采纳 EngineCore 解析出的 KV cache layout、hash block size、cache hit alignment；
3. 初始化 KV transfer（extensible 路径延后到 extend_kv_cache）；
4. 进入 KV cache memory pool；
5. 让 ModelRunner 初始化 KV cache；
6. 为 extensible KV cache 记录 headroom / 可提交 block 上限；
7. 初始化 KV zero metadata。
```

### 6.3 为什么要先初始化 KV transfer

因为 KV cache 初始化前，连接器可能就需要知道：

```text
- KV cache 配置；
- block size；
- group layout；
- 何时可开始 transfer。
```

所以 `ensure_kv_transfer_initialized(vllm_config, kv_cache_config)` 必须在 `initialize_kv_cache()` 之前。

---

## 7. compile / warmup

### 7.1 初始化之后立即 warmup

在 EngineCore 里，`Executor.initialize_from_config()` 之后会紧接着调用：

```python
compilation_times = self.model_executor.compile_or_warm_up_model()
```

`Executor.compile_or_warm_up_model()` 把 `"compile_or_warm_up_model"` 广播给所有 Worker，并收集每个 Worker 返回的 `CompilationTimes`。

### 7.2 Worker.compile_or_warm_up_model()

这个过程由 `compile_or_warm_up_model()` 包一层 EPLB 抑制，再进入 `_compile_or_warm_up_model()`，主要包含：

```text
1. 对不在 cudagraph capture sizes 里的 compile sizes 做 warmup；
2. kernel_warmup() 预热并调优 kernel；
3. warmup_kernels() 跑完整 execute_model + sample_tokens；
4. extensible KV cache 场景下做 KV cache sizing warmup 并记录 transient peak；
5. capture CUDA graph，并对比实际 / 估算 CUDA graph memory；
6. 在使用 memory profiling 时给出 kv-cache-memory 建议，并可选保存 startup plan；
7. 非 pooling 模型跑 dummy forward，并在 last PP rank 预热 sampler / logits buffer；
8. 重置随机种子；
9. eager 触发 inductor lazy init；
10. 启动 JIT monitor；
11. freeze GC heap 并开启 GPU sync check gate。
```

这说明 “模型能跑” 和 “模型已 warmup 到适合 serving” 是两件事。

### 7.3 EngineCore 为什么要传播 compilation time

`Executor.compile_or_warm_up_model()` 会把 worker 里记录的 compilation time 回写到 `vllm_config.compilation_config`，取各 worker 的最大值。

原因是：

```text
- compile 在 worker 进程里发生；
- 主进程的 config 需要同步这个统计；
- 以便日志和后续判断使用。
```

---

## 8. profiling

### 8.1 Executor 层的 profile()

`Executor.profile()` 只是广播控制，并支持 `delay_iterations` / `max_iterations` / `profiler_kwargs` 覆盖：

```python
self.collective_rpc("profile", args=(is_start, profile_prefix), kwargs=kwargs or None)
```

这些覆盖参数在真正分发前会用 `_check_worker_profile_kwargs()` 校验 worker 的 `profile` 签名，避免失败的 RPC 留下未读回复。

### 8.2 Worker.profile()

GPU 侧 profiling 逻辑：

```text
1. 检查 profiler_config / profiler 是否启用，未启用直接报错；
2. start 时校验 prefix，生成 rank suffix / trace name；
3. 首次 start 时创建 profiler wrapper；
4. 设置输出名和 profiler kwargs；
5. start / stop profiling；
6. proton 且未进行 CUDA graph session 时，stop 后重建 profiler。
```

### 8.3 profile 的生命周期特点

```text
- 不是每次调用都重建 profiler；
- 第一次 start 时创建 wrapper；
- 后续 start/stop 复用同一个实例；
- stop 时若没有 profiler，会 warning。
```

### 8.4 profile 和 dummy run / warmup 的关系

`Worker.determine_available_memory()` 会调用 `model_runner.profile_run()`，`compile_or_warm_up_model()` 会调用 `capture_model()`；CUDA graph capture 也可以被 profiler 通过 `_get_cudagraph_capture_context()` 观察。但 profiling API 本身是控制面能力，不等同于 warmup。

---

## 9. sleep / wake_up

sleep / wake_up 是生命周期里最容易被误解的一组接口。

### 9.1 Executor 统一广播

```python
self.collective_rpc("sleep", kwargs=dict(level=level))
self.collective_rpc("wake_up", kwargs=dict(tags=tags))
```

Executor 会维护：

```text
sleeping_tags：初始为空集合
SLEEP_TAGS = {"weights", "kv_cache"}
is_sleeping：sleeping_tags 非空
```

`sleep()` 会拒绝重复睡眠，成功后把 `SLEEP_TAGS` 合并进 `sleeping_tags`；`wake_up(tags)` 会检查 tag 是否存在，成功后从 `sleeping_tags` 中移除对应 tag（`tags` 为空则全部清空）。此外还有 `discard(tags)`，只丢弃指定 tag 且不保留内容。

### 9.2 sleep 的层级

Executor 的 `sleep(level)` 会把 `level` 转发给 worker。

`Worker.sleep()` 中：

```python
loader.on_sleep(level)
...
discardable = (
    self._discardable_parameters(self.model_runner.model)
    if level == 2
    else set()
)
...
self.sleep_mode_backend.suspend(discardable)
```

此外还会：

```text
- 注销 KV transfer group 的 KV cache；
- 让 extensible KV cache release_physical()；
- 可选 suspend_device_comms()；
- 校验睡眠后显存确实被释放。
```

这意味着：

```text
level 1：由 SleepModeBackend 把 weights / runtime / cudagraph 等分配 offload 到 host；
level 2：额外把“权重更新会重写的参数”标记为 discardable，跳过备份；
可配置 sleep_preserve_parameter_names 保留指定参数（未保留的 draft 权重会被丢弃并给出 warning）。
```

关键点：level 2 不是把 buffer 拷一份 CPU 副本，而是告诉 allocator 哪些参数无需备份。

### 9.3 wake_up 的恢复逻辑

```python
self.sleep_mode_backend.resume(tags)
if extensible_kv_cache is not None and wake_kv_cache:
    extensible_kv_cache.recommit()
if has_kv_transfer_group() and wake_kv_cache:
    get_kv_transfer_group().restore_kv_caches()
if enable_nccl_comm_suspend:
    resume_device_comms()
self.synchronize_device()
loader.on_wake_up(tags)
```

这说明 wake_up 不只是“把内存搬回来”，还要恢复 extensible KV cache 的物理映射、重新注册 KV transfer 的 cache、恢复通信资源，并把 tag 交给 model loader 处理。

### 9.4 Executor 的睡眠状态管理

Executor 会在 sleep / wake / discard 之间维护 tags：

```text
sleeping_tags 只记录当前已睡眠的资源 tag；
wake_up 只恢复 tags 指定的部分，未指定的继续保留；
discard 只对尚未睡眠的 tag 生效。
```

这样上层可以分阶段唤醒 weights 或 kv_cache，而不会错误恢复未睡眠的资源。

---

## 10. 运行期控制接口

除了 profile 和 sleep / wake_up，Executor 还统一暴露一批控制接口：

```text
add_lora()
remove_lora()
pin_lora()
list_loras()
reset_mm_cache()
reset_encoder_cache()
execute_dummy_batch()
probe_forward()
take_draft_token_ids()
save_sharded_state()
check_health()
reinitialize_distributed()
extend_kv_cache()
```

这些接口本质上都是把生命周期之外的控制操作统一通过 Executor 转发到 Worker / ModelRunner。

权重更新相关能力则是由 Engine 层直接通过 `collective_rpc` 调到 Worker 上：

```text
init_weight_transfer_engine()
start_weight_update()
start_draft_weight_update()
update_weights()
finish_weight_update()
reload_weights()
```

Worker 会检查并驱动 `weight_transfer_engine` 的 session 状态，并记录未完成的权重更新。`save_tensorized_model()` 同样是 Worker 侧方法，由调用方通过 `collective_rpc` 触发。

---

## 11. shutdown

### 11.1 Executor shutdown

抽象层的默认实现：

```python
self.collective_rpc("shutdown")
```

### 11.2 多进程 executor 的 shutdown

`MultiprocExecutor.shutdown()` 会：

```text
1. 标记 shutting_down，避免重复执行；
2. 关闭 death_writer，通知 worker 子进程退出；
3. _ensure_worker_termination()：先等优雅退出，再 SIGTERM，最后 SIGKILL；
4. 关闭 worker_response_mq；
5. 关闭 rpc_broadcast_mq / response_mqs。
```

`RayExecutorV2.shutdown()` 则改为 `ray.kill()` 所有 worker actor，等待 monitor 线程退出，再关闭 MQ。

`WorkerProc.shutdown()` 在子进程内还会关闭自己的 MQ，调用 `worker.shutdown()`，并销毁 model parallel / distributed environment。

### 11.3 Worker shutdown

`Worker.shutdown()` 会：

```text
1. 停止 EPLB 异步循环；
2. gc.unfreeze()；
3. shutdown KV transfer / EC transfer；
4. 停止 profiler；
5. 停止 weight transfer engine；
6. 停止 elastic EP executor；
7. 解绑 model loader，调用 model_runner.shutdown()；
8. CUDA-like 平台释放 kept-alive CuMem pools。
```

### 11.4 ModelRunner shutdown

`GPUModelRunner.shutdown()` 会：

```text
1. 停止 EPLB 异步循环并同步设备；
2. ROCm 场景清理 captured graphs；
3. 关闭 aux output connector，清空 offloader；
4. 释放 cudagraph manager / fast_prefill / pooling runner；
5. 清空 kv_caches / kv_caches_by_layer / attn_groups / kv_cache_config；
6. 清空 multimodal encoder runner，释放 model_state；
7. 关闭 speculator；
8. 清理 layer-level KV cache、移除 bytecode hooks、删除 model；
9. 释放 extensible KV cache；
10. gc.collect()、清理 cuBLAS workspace、empty_cache()。
```

### 11.5 关闭顺序为什么重要

生命周期里通常是：

```text
Executor shutdown
  → WorkerProc shutdown
  → Worker shutdown
  → ModelRunner shutdown
  → device resources / queues / transfer groups cleanup
```

原因是：

```text
- 先让 worker 收到退出信号并执行自身 shutdown；
- 再确保进程终止并关闭 message queues；
- 避免队列或进程还在使用时提前删掉关键资源。
```

---

## 12. 异常传播与恢复

### 12.1 worker 意外退出怎么发现

`MultiprocExecutor.start_worker_monitor()` 里有 worker monitor：

```python
died = multiprocessing.connection.wait(sentinels)
_self.is_failed = True
_self.shutdown()
callback()
```

这说明多进程路径有主动监控 worker 存活的机制；shutdown 已经开始时 monitor 会直接返回。

### 12.2 失败后的行为

一旦 `is_failed` 被设置，后续 `collective_rpc()` 会拒绝执行：

```python
raise RuntimeError("Executor failed.")
```

### 12.3 failure callback

Executor 支持注册 failure callback：

```python
register_failure_callback(callback)
```

在 `MultiprocExecutor` 中，如果 worker 已经失败，会直接触发 callback；否则保存 callback，等 monitor 检测到异常时触发并清空。

### 12.4 EngineCore 如何感知异常

EngineCore 在构造 `model_executor` 时可以传入 `executor_fail_callback`，构造后立即注册到 Executor。

这表示：

```text
Worker 崩溃 → Executor monitor 检测到 → 回调 EngineCore/Engine 层 → 上层感知失败并停止。
```

### 12.5 timeout 与 RPC 失败

`collective_rpc()` 会为消息队列接收设置 timeout；超时后会抛出：

```text
TimeoutError("RPC call to ... timed out.")
```

Worker 侧的异常会转换成 FAILURE 响应，再由父进程还原成 RuntimeError。

### 12.6 为什么恢复不是自动的

vLLM V1 的生命周期恢复更偏向：

```text
- 失败后上层重建；
- 而不是自动在同一 executor 中无限重试。
```

这能避免不一致的 worker 状态继续污染运行。

---

## 13. determine_available_memory()

这也是生命周期的一部分，因为它直接决定 KV cache 能分多少。

### 13.1 Worker 的职责

`Worker.determine_available_memory()` 会：

```text
1. 先尝试应用持久化的 startup plan（VLLM_ENABLE_STARTUP_PLAN 打开且未显式设置 kv_cache_memory_bytes）；
2. 如果显式设置 kv_cache_memory_bytes，仍会先跑 profile_run 编译 max_num_batched_tokens 路径，然后按配置预留 KV cache memory；
3. 否则在 memory_profiling 上下文中执行 profile / dummy run；
4. 可选执行 profile_cudagraph_memory() 估算 CUDA graph memory；
5. 统计 weights、activation、non-torch、cudagraph memory；
6. 算出可用于 KV cache 的 bytes；
7. 为前端多模态 GPU 解码预留 mm_ipc / decoder 相关显存；
8. 返回给 EngineCore。
```

warmup 结束后，`maybe_save_startup_plan()` 还可以把这次测得的 `kv_cache_memory_bytes` 持久化，供后续启动直接复用。

### 13.2 EngineCore 为什么需要它

`EngineCore._initialize_kv_caches()` 依赖这个结果来构造：

```text
kv_cache_configs
scheduler_kv_cache_config
cache_config.num_gpu_blocks
cache_config.block_size
```

所以 memory profiling 是生命周期初始化的重要一环。

---

## 14. init_kv_cache 和 warmup 的关系

### 14.1 Worker.initialize_from_config 只负责 KV cache 初始化相关工作

`Worker.initialize_from_config()` 包含：

```text
- 更新 cache_config.num_gpu_blocks 和 layout / block size 相关字段；
- kv transfer 初始化；
- 在 kv_cache memory pool 中调用 model_runner.initialize_kv_cache()；
- extensible KV cache 的 headroom / committable blocks 设置；
- KV zero metadata 初始化。
```

真正的 warmup / compile / CUDA graph capture 不在这个 Worker 方法里，而是在 EngineCore 随后通过 `Executor.compile_or_warm_up_model()` 调用 `Worker.compile_or_warm_up_model()` 完成。

### 14.2 为什么 warmup 在 KV cache 初始化之后

因为 warmup 依赖：

```text
- 已知 batch size / cache 配置；
- 已分配好 KV cache；
- 已初始化模型和 attention backend。
```

所以顺序必须是：

```text
load_model
  → initialize_kv_cache
  → compile_or_warm_up_model
```

---

## 15. 一个完整的生命周期时间线

可以把整个生命周期记成如下顺序：

```text
1. EngineCore 选择 Executor
2. Executor 创建 Worker / WorkerProc / Ray actor
3. Worker init_device()
4. Worker load_model()
5. EngineCore determine_available_memory() 并计算 KV cache 配置
6. Worker initialize_from_config(kv_cache_config)
7. Worker compile_or_warm_up_model()
8. 正常 execute_model / sample_tokens 循环
9. profile / sleep / wake_up / control APIs
10. shutdown 或 worker failure monitor 触发退出
11. 释放 queues / profiler / kv cache / model / workspace
```

---

## 16. 容易疑惑的点

### 16.1 initialize_from_config 是初始化模型还是 KV cache？

在 Worker 侧它主要是 KV cache 初始化；模型权重已经在 `load_model()` 阶段加载。

EngineCore 会在 `initialize_from_config()` 之后单独调用 `compile_or_warm_up_model()`，所以从 EngineCore 的视角看这一大阶段包含“初始化 KV cache + warmup / compile”。

### 16.2 sleep 会不会影响模型权重？

会，至少在 level 1 下会把 weights 等分配 offload 到 host；level 2 还会把权重更新会重写的参数标记为 discardable，恢复时需要依靠权重重载。

### 16.3 wake_up 后模型一定完全恢复吗？

依赖 tags。

如果只唤醒部分 tag，Executor 会只恢复对应资源；如果 tags 为空或包含 kv_cache，则还会重新提交 extensible KV cache、恢复 KV transfer 的 cache。

### 16.4 shutdown 是不是只关进程？

不是。

它还会关闭 profiler、KV transfer、EC transfer、weight transfer、model runner、队列和 GPU 资源。

### 16.5 worker 崩溃后能自动恢复吗？

默认不是自动热恢复，而是通过 failure callback 通知上层失败，通常由上层重建。

---

## 17. 总结

生命周期可以压缩成：

```text
创建 Executor
  → 启动 Worker
  → init_device
  → load_model
  → determine_available_memory / initialize_kv_cache
  → compile / warmup / JIT monitor / GC freeze
  → 正常运行
  → profile / sleep / wake_up / weight update
  → shutdown / failure callback
```

如果只记住一句话：

```text
Executor 负责生命周期控制面，Worker 负责设备侧资源，ModelRunner 负责真正的模型执行和资源释放。
```
