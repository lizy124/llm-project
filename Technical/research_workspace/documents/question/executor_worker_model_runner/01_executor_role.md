# 01. Executor 在 vLLM V1 里负责什么？

源码位置：

- `vllm/v1/executor/abstract.py`
- `vllm/v1/executor/uniproc_executor.py`
- `vllm/v1/executor/multiproc_executor.py`
- `vllm/v1/executor/ray_executor_v2.py`
- `vllm/v1/engine/core.py`

这个问题关注：`Executor` 在 vLLM V1 的执行链路里到底处于哪一层、负责什么、不负责什么；它如何根据配置选择单进程 / 多进程 / Ray 后端；它如何把 `SchedulerOutput` 送到 Worker；它如何把 Worker 的结果取回来；以及 profile、sleep、LoRA、KV transfer、distributed control 等控制面能力如何统一通过它转发。

---

## 1. 一句话回答

`Executor` 是 **EngineCore 和 Worker 之间的执行分发层**。

它负责：

```text
1. 根据配置选择执行后端；
2. 创建并管理 Worker；
3. 用 collective RPC 把控制命令发到所有 Worker；
4. 把 SchedulerOutput 分发给 Worker 执行；
5. 把 ModelRunnerOutput 收回来；
6. 转发 profile / sleep / wake_up / LoRA / health / shutdown / KV 相关控制接口。
```

它不负责：

```text
1. 调度决策（这是 Scheduler 的事）；
2. token budget / request state 管理（这是 Scheduler 的事）；
3. 模型 forward 的具体细节（这是 Worker / ModelRunner 的事）；
4. 采样算法本身（这是 ModelRunner / Sampler 的事）。
```

可以把它理解成：

```text
EngineCore 决定“这一轮要跑什么”；
Executor 决定“把这轮交给哪些 Worker 去跑”；
Worker / ModelRunner 决定“具体怎么跑”。
```

---

## 2. 一句话总览链路

```text
EngineCore
  → SchedulerOutput
  → Executor.execute_model()
  → Worker.execute_model()
  → ModelRunner.execute_model()
  → forward / logits / pooling
  → sample_tokens()
  → ModelRunnerOutput
```

如果是控制类接口，链路通常是：

```text
EngineCore / 外层 Engine
  → Executor.collective_rpc()
  → WorkerBase / Worker
```

---

## 3. Executor 的抽象定义

核心抽象在 `vllm/v1/executor/abstract.py` 的 `Executor`：

```python
class Executor(ABC):
    """Abstract base class for vLLM executors.

    An executor is responsible for executing the model on one device,
    or it can be a distributed executor that can execute the model on multiple devices.
    """

    uses_ray: bool = False  # whether the executor uses Ray for orchestration.
    supports_pp: bool = False  # whether the executor supports PP
```

这里有两个关键信息：

1. `Executor` 是抽象基类，不是具体执行后端；
2. 它既可以表示单设备执行，也可以表示分布式执行；
3. 能力由两个类属性声明：`uses_ray` 和 `supports_pp`。

### 3.1 初始化时拿到的配置

`Executor.__init__()` 会把 `VllmConfig` 中的关键子配置缓存到成员变量里：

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

随后调用子类实现的 `_init_executor()`。

这说明 Executor 并不是“纯转发器”，它需要理解：

```text
模型配置、缓存配置、并行配置、LoRA、投机解码、可观测性
```

这些信息会影响它怎么创建 Worker、怎么走 RPC、怎么执行和控制。

### 3.2 运行状态

Executor 还维护一些运行态：

```python
self.sleeping_tags: set[str] = set()
self.kv_output_aggregator: KVOutputAggregator | None = None
self.ec_output_aggregator: ECOutputAggregator | None = None
```

模块级常量声明了可睡眠的资源标签：

```python
SLEEP_TAGS = frozenset(("weights", "kv_cache"))
```

`is_sleeping` 不是独立字段，而是由 `sleeping_tags` 推导出来的属性：

```python
@property
def is_sleeping(self) -> bool:
    return bool(self.sleeping_tags)
```

这说明它除了执行，还承担一部分 lifecycle 状态管理。

---

## 4. Executor 怎么选具体后端

入口是静态方法：

```python
Executor.get_class(vllm_config)
```

它根据 `parallel_config.distributed_executor_backend` 选择实现。

### 4.1 选择规则

```text
- type 且是 Executor 子类 → 直接使用
- "ray"     → RayExecutorV2
- "mp"      → MultiprocExecutor
- "uni"     → UniProcExecutor
- "external_launcher" → ExecutorWithExternalLauncher
- 其他字符串 → 按 qualname 动态解析，并校验是 Executor 子类
- 其他类型 → 抛 ValueError
```

对应实现位于 `Executor.get_class`：它会按需 import 具体后端类，避免顶层循环依赖。

### 4.2 这意味着什么

Executor 的选择不是写死的，而是由配置驱动：

```text
VllmConfig.parallel_config.distributed_executor_backend
```

因此，`Executor` 实际上是一个后端工厂接口 + 统一控制面抽象。

---

## 5. 具体 Executor 形态

### 5.1 UniProcExecutor：单进程执行

源码：`vllm/v1/executor/uniproc_executor.py`

它的特点是：

```text
- driver 和 worker 在同一进程；
- 通过 WorkerWrapperBase 直接调用；
- collective_rpc 用 run_method 同步执行，支持 single_value；
- 若返回 AsyncModelRunnerOutput，用 AsyncOutputFuture 延迟取回；
- supports_async_scheduling() = True
```

`_init_executor()` 的顺序是：

```text
1. 创建 driver_worker = WorkerWrapperBase(rpc_rank=0)；
2. _distributed_args() 计算 distributed_init_method / rank / local_rank；
3. set_worker_net_device(local_rank, vllm_config)；
4. init_worker(all_kwargs=[kwargs])；
5. init_device()；
6. load_model()（elastic EP 扩缩容场景走 elastic_ep_execute("load_model")）；
7. current_platform.update_block_size_for_backend()。
```

这条路径最简单，适合单机单进程或轻量部署。

`UniProcExecutor` 还覆写了 `execute_model()` / `sample_tokens()` / `take_draft_token_ids()`，传入 `single_value=True`，让 `collective_rpc` 返回单值而不是列表。

### 5.2 MultiprocExecutor：多进程执行

源码：`vllm/v1/executor/multiproc_executor.py`

它的特点是：

```text
- 每个 Worker 在独立进程中（WorkerProc）；
- 通过 MessageQueue 做控制面通信；
- 支持 TP / PP / PCP / DP 相关并行拓扑；
- 有 worker monitor 监控子进程存活；
- supports_pp = True
```

初始化时会：

```text
1. 计算 world size / TP / PP / PCP，并断言 world_size == tp * pp * pcp；
2. 由 DP leader 创建 broadcast MessageQueue，导出 scheduler_output_handle；
3. 启动多个 WorkerProc 进程；
4. wait_for_ready 等待 worker ready，构造 WorkerProcHandle；
5. 收集 response_mqs，等待队列就绪；
6. 建立 futures_queue；
7. _post_init_executor()；
8. 计算 output_rank。
```

这是 vLLM 里最典型的多进程执行后端。

### 5.3 RayExecutorV2：Ray actor 后端

源码：`vllm/v1/executor/ray_executor_v2.py`

它继承 `MultiprocExecutor`，复用同一套 MQ 控制面和 NCCL 数据面，只是把 Worker 放进 Ray actor 里：

```text
- class RayExecutorV2(MultiprocExecutor)；
- uses_ray = True, supports_pp = True；
- 继承 MultiprocExecutor 的 async scheduling 能力；
- RayWorkerProc 继承 WorkerProc，但把初始化拆成两步：
  1) actor 创建时只保存参数，不做 device / model 初始化；
  2) 拿到 GPU 后调用 initialize_worker() 完成完整初始化。
```

`_init_executor()` 的主线：

```text
1. initialize_ray_cluster(parallel_config)；
2. 从 placement_group 生成 bundle 分配（或按 VLLM_RAY_BUNDLE_INDICES）；
3. 创建 rpc_broadcast_mq；
4. 把 RayWorkerProc actor 放进对应 placement group bundle；
5. 发现每个 worker 的 node_id / physical_gpu_ids；
6. 传入 assigned_physical_gpu_ids 完成 initialize_worker()；
7. 计算 output_rank。
```

它不在 actor 创建时改写 `CUDA_VISIBLE_DEVICES`，而是在布局确定后把逻辑到物理的 GPU 映射传给 worker，这样多个 vLLM 实例可以共存于同一节点。

### 5.4 ExecutorWithExternalLauncher

在 `uniproc_executor.py` 中定义，继承 `UniProcExecutor`。

它主要面向：

```text
- torchrun / external launcher 场景；
- SPMD 风格 offline inference；
- 要求 deterministic execution。
```

特点是：

```text
- 要求 VLLM_ENABLE_V1_MULTIPROCESSING=0；
- distributed_init_method 固定为 "env://"，从 RANK / LOCAL_RANK 读取 rank；
- determine_available_memory() 会对所有 rank 取 min；
- shutdown() 额外调用 destroy_model_parallel()。
```

---

## 6. Executor 的核心职责

从接口上看，Executor 负责以下几类事。

### 6.1 初始化 Worker 与 KV cache 容量

典型入口：

```python
initialize_from_config(kv_cache_configs)
```

它只是把每个 worker 的 `initialize_from_config` 通过 collective RPC 发下去：

```python
self.collective_rpc("initialize_from_config", args=(kv_cache_configs,))
```

真正收集编译时间的是另一个接口：

```python
compile_or_warm_up_model() -> list[CompilationTimes]
```

它会调用所有 worker 的 `compile_or_warm_up_model`，并把各 worker 的编译时间取 max 回写到 `vllm_config.compilation_config`：

```text
compilation_time = max(worker 的 language_model 编译时间)
encoder_compilation_time = max(worker 的 encoder 编译时间)
```

extensible KV cache 场景下，EngineCore 在 warmup 后还会调用 `extend_kv_cache(num_blocks)` 提交最终容量。

### 6.2 分发模型执行

核心接口：

```python
execute_model(scheduler_output, non_block=False)
```

抽象实现是：

```python
output = self.collective_rpc(
    "execute_model", args=(scheduler_output,), non_block=non_block
)
return output[0]
```

也就是说，抽象层只取第一个 worker 的返回结果；具体后端会决定“第一个”是谁，以及是否要先聚合各 rank 的 connector 输出。

### 6.3 采样阶段

核心接口：

```python
sample_tokens(grammar_output, non_block=False)
```

它的参数类型是 `GrammarOutput | None`。

这个接口的存在说明：

```text
execute_model() 不一定总是直接返回最终输出；
sample_tokens() 可能需要单独调用。
```

### 6.4 运行时控制

Executor 还统一提供：

```text
initialize_from_config()
compile_or_warm_up_model()
determine_available_memory()
get_kv_cache_layer_configs()
set_mamba_block_size()
get_supported_kv_cache_layouts()
set_kv_cache_layout()
extensible_kv_cache_unsupported_reason()
disable_extensible_kv_cache()
extend_kv_cache()
get_kv_connector_handshake_metadata()
profile()
save_sharded_state()
execute_dummy_batch()
probe_forward()
take_draft_token_ids()
sleep()
wake_up()
discard()
shutdown()
check_health()
add_lora()
remove_lora()
pin_lora()
list_loras()
reset_mm_cache()
reset_encoder_cache()
reinitialize_distributed()
supports_draft_weight_updates()
```

这些方法本质上都是把控制命令发给 Worker，或在本地做少量汇总。

---

## 7. collective_rpc 是什么

`collective_rpc()` 是 Executor 的核心底层接口，在抽象层声明为抽象方法。

它的语义是：

```text
对所有 worker 执行同一个方法，或执行同一个可序列化 callable。
```

### 7.1 参数含义

```text
method      方法名或 callable
args        位置参数
kwargs      关键字参数
timeout     超时
non_block   是否异步返回 Future
```

具体实现还会增加后端特有参数：

```text
UniProcExecutor:   single_value
MultiprocExecutor: unique_reply_rank / kv_output_aggregator / ec_output_aggregator
```

### 7.2 为什么它重要

因为 Executor 的大多数能力都可以归纳成：

```text
- 广播控制命令
- 收集 Worker 返回值
```

例如：

```text
initialize_from_config()
determine_available_memory()
get_kv_cache_layer_configs()
compile_or_warm_up_model()
shutdown()
profile()
sleep()
wake_up()
```

都建立在 `collective_rpc()` 上。

### 7.3 返回值形态

抽象层里返回 worker 结果列表；
具体实现里可能：

```text
- 返回单个值（single_value / unique_reply_rank）；
- 返回 Future（non_block=True）；
- 聚合多个 worker 的 connector 输出；
- 只取 output_rank 的结果。
```

这取决于后端实现。

---

## 8. execute_model() 的主链路

### 8.1 抽象层语义

```text
EngineCore
  → SchedulerOutput
  → Executor.execute_model()
  → Worker.execute_model()
  → ModelRunner.execute_model()
```

Executor 的工作不是做 forward，而是把一轮 `SchedulerOutput` 送到 worker。

### 8.2 不同后端的执行差异

#### UniProcExecutor

直接调用本地 worker：

```python
run_method(self.driver_worker, "execute_model", args, kwargs)
```

如果返回 `AsyncModelRunnerOutput`，会先 `get_output()` 或包装成 `AsyncOutputFuture`。

#### MultiprocExecutor

通过 `rpc_broadcast_mq` 广播到所有 worker，然后从 `response_mqs` 收结果。

它的 `execute_model()` 明确指定：

```python
unique_reply_rank=self.output_rank
kv_output_aggregator=self.kv_output_aggregator
ec_output_aggregator=self.ec_output_aggregator
timeout=envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS
```

因此适合真正的分布式环境。

#### RayExecutorV2

完全复用 `MultiprocExecutor` 的这一套 execute_model / sample_tokens 逻辑，只是 worker 进程变成 Ray actor。

### 8.3 一个关键细节：`None`

`Worker.execute_model()` / `Executor.execute_model()` 可能返回 `None`。

这表示：

```text
当前还没有最终 ModelRunnerOutput，需要紧接着调用 sample_tokens()。
```

这个设计在异步 scheduling / structured output / pipeline parallel 场景里很重要。

---

## 9. sample_tokens() 的角色

`sample_tokens()` 不是“可有可无的辅助函数”，而是执行链路的一部分。

### 9.1 它什么时候被调用

常见于：

```text
execute_model() 返回 None
  → 立刻调用 sample_tokens(grammar_output)
```

### 9.2 它为什么独立出来

因为有些后端会把：

```text
forward
和
sampling
```

拆成两个阶段。

这样做的原因通常是：

```text
- 支持 async scheduling
- 支持 pipeline parallel
- 支持 structured output 的 grammar 约束
- 支持 Ray / 进程间异步执行
```

### 9.3 与 grammar_output 的关系

Executor 会把：

```python
grammar_output: GrammarOutput | None
```

传给 worker。

它来自：

```text
Scheduler.get_grammar_bitmask(scheduler_output)
```

也就是说，Executor 并不自己决定 grammar；它只是把 Scheduler 的约束继续传给 Worker。

---

## 10. Executor 和 Worker 的边界

这是最容易混淆的地方。

### 10.1 Executor 负责

```text
- 管 worker 的生命周期
- 广播控制命令
- 分发 SchedulerOutput
- 收集 ModelRunnerOutput
- 聚合多 worker 结果
- 处理多进程 / Ray 通信差异
```

### 10.2 Worker 负责

```text
- 初始化 device
- 加载模型
- 管理 model_runner
- 初始化 KV cache
- 真正执行模型
- 采样
- 管理 LoRA / profiler / sleep / wake_up
```

### 10.3 ModelRunner 负责

```text
- 把 SchedulerOutput 转成 batch 输入
- 准备 attention metadata
- 执行 forward
- 生成 logits / pooling output
- sample_tokens()
- 构造 ModelRunnerOutput
```

### 10.4 这个边界如何记

```text
Executor = orchestration
Worker = device runtime
ModelRunner = model execution
```

---

## 11. 初始化链路：从配置到可执行

### 11.1 `initialize_from_config()`

它只做一件事：把每个 rank 的 `KVCacheConfig` 通过 collective RPC 交给对应 worker。

```text
先把 KV cache 分配下去，
让 worker 进入真正可服务状态的前置条件。
```

### 11.2 `determine_available_memory()`

它通过 worker 计算可用显存，用于：

```text
KV cache 大小估计 / profiling / auto-fit。
```

### 11.3 `get_kv_cache_layer_configs()`

这是 EngineCore 初始化 KV cache 的关键输入之一。它按 rank 返回每层 KV cache 的 spec，EngineCore 据此生成 `KVCacheConfig`。

### 11.4 `EngineCore` 如何使用它

在 `vllm/v1/engine/core.py` 的 `_initialize_kv_caches` 中：

```python
layer_configs = self.model_executor.get_kv_cache_layer_configs()
available_gpu_memory = self.model_executor.determine_available_memory()
kv_cache_configs = get_kv_cache_configs(
    vllm_config, layer_configs, available_gpu_memory, global_kv_cache_groups
)
self.model_executor.initialize_from_config(kv_cache_configs)
compilation_times = self.model_executor.compile_or_warm_up_model()
...
self.model_executor.extend_kv_cache(num_blocks)
```

也就是说，Executor 是 EngineCore 初始化模型执行环境的直接接口。

---

## 12. 控制面能力

### 12.1 LoRA 管理

接口：

```text
add_lora(lora_request)
remove_lora(lora_id)
pin_lora(lora_id)
list_loras()
```

`add_lora` / `remove_lora` / `pin_lora` 用 `all(...)` 合并各 worker 的布尔结果；`list_loras` 断言所有 worker 的集合一致后返回。

Executor 只负责转发，具体实现由 Worker / ModelRunner 完成。

### 12.2 多模态缓存

接口：

```text
reset_mm_cache()
reset_encoder_cache()
```

这说明 Executor 也要照顾多模态和 encoder cache 的控制接口。

### 12.3 profile

接口：

```text
profile(is_start=True, profile_prefix=None, *,
        delay_iterations=None, max_iterations=None, profiler_kwargs=None)
```

当传入可选参数时，Executor 会先用 `_check_worker_profile_kwargs()` 检查 worker 的 `profile` 签名能否接受这些 override，再统一广播，避免失败后留下未读的 worker 回复。

### 12.4 save_sharded_state / sleep / wake_up / discard

`save_sharded_state(path, pattern, max_size)` 通过 collective RPC 转发到 worker 保存分片权重状态。

`sleep()` / `wake_up()` / `discard()` 的逻辑是：

```text
1. sleep：广播 sleep(level)，并把 SLEEP_TAGS 记入 sleeping_tags；
2. wake_up：广播 wake_up(tags)，成功后从 sleeping_tags 移除对应 tag；
3. discard：广播 discard(tags)，把对应 tag 记为 sleeping。
```

`Worker` 侧会把这个控制落到内存池、权重、KV cache 等资源层。

### 12.5 shutdown

接口：

```python
shutdown()
```

抽象层只要求广播 shutdown；
多进程实现还要负责真正杀 worker 进程和回收队列。

---

## 13. 多进程执行里 Executor 具体做了什么

以 `MultiprocExecutor` 为例，它除了继承 Executor 的通用接口，还负责：

```text
- 创建 message queues
- 启动 worker process
- wait_for_ready
- worker health monitor
- worker_response_mq / rpc_broadcast_mq 管理
- output_rank 选择
- worker termination
```

### 13.1 worker 监控

如果 worker 异常退出，`start_worker_monitor()` 会：

```text
1. 标记 executor is_failed；
2. shutdown executor；
3. 调用 failure callback。
```

### 13.2 结果收集策略

`collective_rpc()` 会：

```text
- 通过广播队列发送 (call_id, method, args, kwargs, output_rank)；
- 从 response_mqs 接收结果；
- 支持 unique_reply_rank；
- 支持 kv_output_aggregator / ec_output_aggregator；
- 支持 FutureWrapper 异步返回与 poll()。
```

### 13.3 为什么要有 output_rank

在 TP / PP 场景里，不是每个 worker 的结果都要回传给上层。

`ModelRunnerOutput` 往往只需要从：

```text
last PP stage + first TP rank
```

取回。

`MultiprocExecutor._get_output_rank()` 因此计算：

```python
self.world_size - tensor_parallel_size * prefill_context_parallel_size
```

---

## 14. Ray 后端里的 Executor 逻辑

Ray 路径的特点和 multiprocessing 略不同。

### 14.1 RayExecutorV2

它强调：

```text
- Ray cluster 初始化
- placement group / bundle index 决定 worker 落点
- actor 创建与 device 初始化分离
- 复用 MultiprocExecutor 的 MQ 广播与 FutureWrapper
- 复用同一套 execute_model / sample_tokens 语义
```

### 14.2 为什么 execute_model 和 sample_tokens 分开

因为执行层里，某些情况下：

```text
execute_model() 可能只完成 forward / logits 并返回 None；
sample_tokens() 才真正完成采样并返回结果。
```

这与 async scheduling 配合得比较紧。

### 14.3 KV connector 场景

MultiprocExecutor / RayExecutorV2 都要考虑：

```text
- connector 是否存在
- 是否需要聚合各 worker 的 KV 输出
- 是否只从一个 rank 取结果
```

这也是 Executor 不只是“call worker”的原因：它还要做结果收束和协议适配。

---

## 15. 和 EngineCore 的关系

### 15.1 EngineCore 怎么依赖 Executor

在 `vllm/v1/engine/core.py` 中，EngineCore 用 Executor 做这些事：

```text
get_kv_cache_layer_configs()
set_mamba_block_size()
get_supported_kv_cache_layouts()
set_kv_cache_layout()
extensible_kv_cache_unsupported_reason()
disable_extensible_kv_cache()
determine_available_memory()
initialize_from_config()
compile_or_warm_up_model()
extend_kv_cache()
supported_tasks
execute_model()
sample_tokens()
take_draft_token_ids()
execute_dummy_batch()
probe_forward()
profile()
reset_mm_cache()
reset_encoder_cache()
get_kv_connector_handshake_metadata()
sleep()
wake_up()
discard()
is_sleeping
add_lora() / remove_lora() / pin_lora() / list_loras()
supports_draft_weight_updates()
shutdown()
```

`EngineCore.step()` 的主链路是：

```python
scheduler_output = self.scheduler.schedule(...)
future = self.model_executor.execute_model(scheduler_output, non_block=True)
grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)
model_output = self._wait_for_output(future)
if model_output is None:
    model_output = self.model_executor.sample_tokens(grammar_output)
self._process_aborts_queue()
engine_core_outputs = self.scheduler.update_from_output(scheduler_output, model_output)
```

### 15.2 这说明什么

EngineCore 本身不直接接触 worker 细节，它只认识 Executor。

也就是说：

```text
EngineCore 负责 schedule / execute / update 的闭环；
Executor 负责把 execute 这一步真正落到 worker 上。
```

---

## 16. 容易混淆的点

### 16.1 Executor 是不是模型执行器？

不是。

它不做 forward，不做 attention，不做采样算法本身。

它更像：

```text
执行层的控制面 / 运行时桥接器。
```

### 16.2 `execute_model()` 是不是一定同步返回结果？

不是。

它可能返回：

```text
- ModelRunnerOutput
- Future[ModelRunnerOutput]
- None
```

取决于后端和调度模式。

### 16.3 `sample_tokens()` 是不是总会被调用？

也不是。

只有当 `execute_model()` 没有直接产出最终结果，或者后端设计要求分离采样时，才会单独调用。

### 16.4 `collective_rpc()` 是不是只用于多进程？

不是。

它是 Executor 的统一抽象，即便单进程后端也会沿用同样的接口语义。

### 16.5 `get_kv_cache_layer_configs()` 是什么？

当前代码里 Executor 暴露的是 `get_kv_cache_layer_configs()`，返回每层的 `KVCacheLayerConfig`；ModelRunner 侧对应的也是 `get_kv_cache_layer_configs()`。

---

## 17. 最小心智模型

如果只记一条主线，可以记：

```text
Executor 是 vLLM V1 的执行桥：
它把 EngineCore 的调度结果送到 Worker，
把 Worker 的执行结果收回来，
并统一处理分布式、生命周期和控制面操作。
```

再压缩成一句话：

```text
Scheduler 决定跑什么，Executor 决定怎么把它发给 Worker，Worker / ModelRunner 决定真正怎么跑。
```
