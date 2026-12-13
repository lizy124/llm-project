# vLLM V1 EngineCore 逻辑梳理

源码位置：`vllm/v1/engine/core.py`

本文用于总览 `EngineCore` 的职责、主执行循环、Scheduler / Worker 的协作关系、同步 / 异步 / 多进程模式，以及 `EngineCoreOutputs` 如何返回给上层。

---

## 1. EngineCore 是什么

`EngineCore` 是 vLLM V1 Engine 内部的执行核心。

源码里的定位非常直接：

```python
class EngineCore:
    """Inner loop of vLLM's Engine."""
```

一句话：

```text
EngineCore 是 vLLM V1 的内部执行闭环总控。
```

它主要负责把下面几件事串成一轮一轮的执行：

```text
接收外层已经处理好的 EngineCoreRequest；
转换成 Scheduler 使用的内部 Request；
把 Request 交给 Scheduler；
调用 Scheduler.schedule() 生成 SchedulerOutput；
把 SchedulerOutput 交给 model_executor / Worker / ModelRunner 执行；
拿到 ModelRunnerOutput；
调用 Scheduler.update_from_output() 更新请求状态；
得到 EngineCoreOutputs；
返回给外层 LLMEngine / AsyncLLM。
```

它不负责：

```text
不直接处理用户原始 prompt；
不直接 detokenize token；
不直接实现 token 级调度；
不直接执行模型 forward；
不直接构造最终 RequestOutput。
```

这些职责分别属于：

```text
InputProcessor：
  把用户输入转成 EngineCoreRequest。

Scheduler：
  管理请求状态、token budget、KV block、抢占、stop、资源释放。

model_executor / Worker / ModelRunner：
  准备模型输入、执行 forward / sample / pooling。

OutputProcessor：
  把 EngineCoreOutputs 转成 RequestOutput / PoolingRequestOutput。
```

所以 EngineCore 的核心边界是：

```text
它不是 Scheduler；
它不是 Worker；
它是 Scheduler 和 Worker 之间的一轮执行闭环编排者。
```

---

## 2. EngineCore 主链路

EngineCore 的主链路可以概括为：

```text
Engine / API
  → InputProcessor.process_inputs()
  → EngineCoreRequest
  → EngineCoreClient.add_request()
  → EngineCore.preprocess_add_request()
  → Request.from_engine_core_request()
  → EngineCore.add_request()
  → Scheduler.add_request()
  → EngineCore.step()
  → Scheduler.schedule()
  → SchedulerOutput
  → model_executor.execute_model(scheduler_output)
  → Worker / ModelRunner forward
  → ModelRunnerOutput
  → Scheduler.update_from_output(scheduler_output, model_output)
  → EngineCoreOutputs
  → EngineCoreClient.get_output()
  → OutputProcessor.process_outputs()
  → RequestOutput / PoolingRequestOutput
```

最核心的是 `EngineCore.step()`。

源码注释直接说明：

```python
def step(self) -> tuple[dict[int, EngineCoreOutputs], bool]:
    """Schedule, execute, and make output.

    Returns tuple of outputs and a flag indicating whether the model
    was executed.
    """
```

普通 `step()` 的代码主线是：

```python
if not self.scheduler.has_requests():
    return {}, False
scheduler_output = self.scheduler.schedule(self._should_throttle_prefills())
if scheduler_output.total_num_scheduled_tokens > 0:
    self.num_executed_steps += 1
future = self.model_executor.execute_model(scheduler_output, non_block=True)
grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)
with self.log_error_detail(scheduler_output):
    model_output = self._wait_for_output(future)
    if model_output is None:
        model_output = self.model_executor.sample_tokens(grammar_output)
iteration_details = self._untimed_iteration_details(scheduler_output)

self._process_aborts_queue()
engine_core_outputs = self.scheduler.update_from_output(
    scheduler_output, model_output
)
self._attach_iteration_details(engine_core_outputs, iteration_details)
self._attach_weight_version(engine_core_outputs)

return engine_core_outputs, scheduler_output.total_num_scheduled_tokens > 0
```

这一段可以拆成三步：

```text
Schedule：
  Scheduler.schedule() 生成本轮执行计划 SchedulerOutput。

Execute：
  model_executor.execute_model() 把计划交给 Worker / ModelRunner 执行。

Make output：
  Scheduler.update_from_output() 用 Worker 结果更新请求状态并生成 EngineCoreOutputs。
```

所以：

```text
SchedulerOutput 是计划；
ModelRunnerOutput 是结果；
EngineCoreOutputs 是回给外层 Engine 的内部输出。
```

---

## 3. 请求如何进入 EngineCore

外层 `LLMEngine` / `AsyncLLM` 不直接把用户输入塞给 Scheduler。

请求入口先经过 `InputProcessor`：

```text
用户输入 prompt / params
  → InputProcessor.process_inputs()
  → EngineCoreRequest
```

同步 `LLMEngine.add_request()` 中，主线是：

```python
request = self.input_processor.process_inputs(...)
...
self.input_processor.assign_request_id(request)
...
self.output_processor.add_request(request, prompt_text, None, 0)
self.engine_core.add_request(request)
```

EngineCore 内部再由 `preprocess_add_request()` 把 `EngineCoreRequest` 转成 Scheduler 使用的 `Request`：

```python
frontend_hashes = frontend_block_hashes(request, self.prefix_hash_config)
req = Request.from_engine_core_request(
    request, self.request_block_hasher, frontend_hashes
)
```

如果请求使用结构化输出，还会初始化 grammar：

```python
if req.use_structured_output:
    self.structured_output_manager.grammar_init(req)
```

最后进入 Scheduler：

```python
self.scheduler.add_request(request)
```

所以请求对象分两层：

```text
EngineCoreRequest：
  外层 Engine 交给 EngineCore 的请求对象。

Request：
  EngineCore 转换后交给 Scheduler 的内部请求对象，带有更多调度状态。
```

边界是：

```text
外层 Engine / AsyncLLM：EngineCoreRequest
EngineCore 内部：Request
Scheduler：Request
```

---

## 4. EngineCore 和 Scheduler 的关系

`Scheduler` 是 EngineCore 内部的调度和状态管理组件。

EngineCore 初始化时会创建 Scheduler：

```python
Scheduler = vllm_config.scheduler_config.get_scheduler_cls()

scheduler_block_size, hash_block_size = resolve_kv_cache_block_sizes(
    kv_cache_config, vllm_config
)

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

初始化顺序是：

```text
EngineCore
  → 创建 model_executor
  → 初始化 / profile KV cache
  → 得到 kv_cache_config
  → 创建 structured_output_manager
  → 创建 Scheduler
```

Scheduler 需要 `kv_cache_config`，所以必须在 KV cache 初始化之后创建。

在一轮执行中，Scheduler 做两件核心事：

```text
1. schedule()：
   根据 waiting / running 请求、KV block、token budget、spec decode、encoder input 等状态，
   生成本轮执行计划 SchedulerOutput。

2. update_from_output()：
   用 Worker 返回的 ModelRunnerOutput 更新请求状态，
   处理 stop、spec decode 接受/拒绝、logprobs、pooling、KV transfer、资源释放，
   最终生成 EngineCoreOutputs。
```

对应 EngineCore 调用是：

```python
scheduler_output = self.scheduler.schedule(self._should_throttle_prefills())
```

以及：

```python
engine_core_outputs = self.scheduler.update_from_output(
    scheduler_output, model_output
)
```

可以这样理解：

```text
EngineCore 负责调用 Scheduler；
Scheduler 负责决定怎么调度，以及如何根据结果更新状态。
```

EngineCore 不直接判断：

```text
每个请求调度多少 token；
KV block 是否够；
是否需要抢占；
prefix cache 命中多少；
spec token 接受 / 拒绝后如何回退；
请求是否 finished；
何时释放 block。
```

这些都属于 Scheduler。

---

## 5. SchedulerOutput 在 EngineCore 中如何流动

`SchedulerOutput` 是 Scheduler 生成的一轮执行计划。

它定义在：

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
    iteration_details: IterationDetails | None = None
    preempted_req_ids: set[str] | None = None
    has_structured_output_requests: bool = False
    has_structured_output_spec_decode: bool = False
    pending_structured_output_tokens: bool = False
    kv_connector_metadata: KVConnectorMetadata | None = None
    ec_connector_metadata: ECConnectorMetadata | None = None
    num_spec_tokens_to_schedule: int = 0
```

实际结构还包含 sync/pending KV transfer 标记、KV checksum、Mamba prefill checkpoint、encoder cache events 等字段。

它的作用可以分成两层：

```text
向下：
  告诉 Worker / ModelRunner 本轮要执行哪些请求、多少 token、哪些 block、哪些 encoder input。

向上：
  在 Worker 返回后，作为本轮计划账本交给 Scheduler.update_from_output() 对账。
```

EngineCore 拿到它后会做三件事：

```text
1. execute_model(scheduler_output)：
   发给 model_executor / Worker 执行。

2. get_grammar_bitmask(scheduler_output)：
   为结构化输出计算 grammar bitmask。

3. update_from_output(scheduler_output, model_output)：
   和 Worker 真实结果一起交给 Scheduler 回收。
```

所以 `SchedulerOutput` 不是一次性发给 Worker 就结束。

它还是后续 `update_from_output()` 的对账凭证。

---

## 6. EngineCore 和 ModelExecutor / Worker / ModelRunner 的关系

EngineCore 不直接执行模型 forward。

它只调用：

```python
future = self.model_executor.execute_model(scheduler_output, non_block=True)
```

`model_executor` 是 Executor 抽象，负责把调用分发到 Worker。

Executor 抽象里说明：

```python
class Executor(ABC):
    """Abstract base class for vLLM executors.

    An executor is responsible for executing the model on one device,
    or it can be a distributed executor that can execute the model on multiple devices.
    """
```

Executor 的 `execute_model()` 本质上是调用 Worker 的 `execute_model`：

```python
output = self.collective_rpc(
    "execute_model", args=(scheduler_output,), non_block=non_block
)
return output[0]
```

GPU Worker（`vllm/v1/worker/gpu_worker.py` 的 `Worker.execute_model`）再调用 ModelRunner：

```python
output = self.model_runner.execute_model(
    scheduler_output, intermediate_tensors
)
if self.model_runner.is_pooling_model and output is None:
    output = self.model_runner.pool()
```

GPU ModelRunner（`vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.execute_model`）里才是真正的模型输入准备和 forward：

```text
kv_connector.handle_preemptions(scheduler_output)
draft_tokens_handler.begin_step(scheduler_output)
finish_requests / free_states / add_requests / update_requests
encoder_cache 更新 / block_tables.apply_staged_writes()
aux_output_connector.begin_step()
total_num_scheduled_tokens == 0 → kv_connector.no_forward()
否则 gather_batch_req_state → 准备输入 → 模型 forward
compute_logits / pool
sample_tokens(...)
ModelRunnerOutput
```

对于 generation 模型，`execute_model()` 可能只完成 forward / logits，然后返回 `None`（或 `AsyncModelRunnerOutput`）。

EngineCore 看到 `None` 后会调用：

```python
model_output = self.model_executor.sample_tokens(grammar_output)
```

这一步会应用 grammar bitmask、执行采样，并构造 `ModelRunnerOutput`。

所以执行链路是：

```text
EngineCore
  → model_executor
  → Worker
  → ModelRunner
  → model forward / sample
  → ModelRunnerOutput
```

---

## 7. ModelRunnerOutput 如何回到 Scheduler

`ModelRunnerOutput` 是 Worker / ModelRunner 返回的 batch 级执行结果。

它包含：

```python
@dataclass(slots=True)
class ModelRunnerOutput:
    req_ids: list[str]
    sampled_token_ids: list[list[int]] = field(default_factory=list)
    logprobs: LogprobsLists | None = None
    prompt_logprobs_dict: dict[str, LogprobsTensors | None] = field(default_factory=dict)
    prompt_token_id_logprobs_dict: dict[str, torch.Tensor] = field(default_factory=dict)
    pooler_output: list[torch.Tensor | None] | None = None
    kv_connector_output: KVConnectorOutput | None = None
    ec_connector_output: ECConnectorOutput | None = None
    num_nans_in_logits: dict[str, int] | None = None
    cudagraph_stats: CUDAGraphStat | None = None
    num_drafted_tokens_per_req: list[int] | None = None
    num_verified_tokens_per_req: list[int] | None = None
    aux_output_connector_output: dict[str, AuxRequestOutput] | None = None
```

EngineCore 不自己解释它，而是调用：

```python
self.scheduler.update_from_output(scheduler_output, model_output)
```

为什么要同时传 `SchedulerOutput` 和 `ModelRunnerOutput`？

```text
SchedulerOutput：
  本轮计划账本，说明哪些请求被调度、每个请求调度多少 token、哪些 spec tokens / encoder inputs 被处理。

ModelRunnerOutput：
  真实执行结果，说明实际生成了哪些 token、logprobs / pooling output / connector output 是什么。
```

`update_from_output()` 会把两者对齐：

```text
用 SchedulerOutput.num_scheduled_tokens 遍历本轮请求；
用 ModelRunnerOutput.req_ids 找到请求对应输出；
append sampled token；
检查 stop；
处理 spec decode 接受 / 拒绝；
处理 logprobs / prompt logprobs；
处理 pooling output；
处理 KV connector output / KV stats / KV events；
处理 EC connector request_finished / ec_transfer_params；
释放 finished request 资源；
构造 EngineCoreOutput；
按 client_index 组装 EngineCoreOutputs。
```

所以：

```text
schedule() 是发任务；
execute_model() 是执行任务；
update_from_output() 是收结果并对账。
```

---

## 8. EngineCoreOutputs 如何返回上层

`Scheduler.update_from_output()` 返回：

```text
dict[int, EngineCoreOutputs]
```

其中 key 是 `client_index`。

`EngineCoreOutput` 是单个请求的一次增量输出：

```python
class EngineCoreOutput(
    msgspec.Struct,
    array_like=True,
    omit_defaults=True,
    gc=False,
):
    request_id: str
    new_token_ids: list[int]
    new_prompt_logprobs_tensors: LogprobsTensors | None = None
    pooling_output: torch.Tensor | None = None
    finish_reason: FinishReason | None = None
    stop_reason: int | str | None = None
    events: list[EngineCoreEvent] | None = None
    kv_transfer_params: dict[str, Any] | None = None
    ec_transfer_params: dict[str, Any] | None = None
    ...
```

`EngineCoreOutputs` 是一组输出和统计信息：

```python
class EngineCoreOutputs(
    msgspec.Struct,
    array_like=True,
    omit_defaults=True,
    gc=False,
):
    engine_index: int = 0
    outputs: list[EngineCoreOutput] = []
    scheduler_stats: SchedulerStats | None = None
    timestamp: float = 0.0
    utility_output: UtilityOutput | None = None
    finished_requests: set[str] | None = None
    wave_complete: int | None = None
    start_wave: int | None = None
    weight_version: str | None = None
    packed_logprobs: LogprobsLists | None = None
```

同步 `LLMEngine.step()` 消费方式是：

```python
outputs = self.engine_core.get_output()
processed_outputs = self.output_processor.process_outputs(
    outputs.outputs,
    engine_core_timestamp=outputs.timestamp,
    iteration_stats=iteration_stats,
)
...
self.output_processor.update_scheduler_stats(outputs.scheduler_stats)
```

异步 `AsyncLLM` 则在后台 `output_handler()` 中消费：

```python
outputs = await engine_core.get_output_async()
...
processed_outputs = output_processor.process_outputs(
    outputs_slice,
    outputs.timestamp,
    iteration_stats,
    weight_version=outputs.weight_version,
    packed_logprobs=outputs.packed_logprobs,
    first_output_idx=start,
)
```

所以输出层级是：

```text
ModelRunnerOutput
  → Scheduler.update_from_output()
  → EngineCoreOutput
  → EngineCoreOutputs
  → OutputProcessor.process_outputs()
  → RequestOutput / PoolingRequestOutput
```

注意：

```text
EngineCoreOutputs 不是最终用户输出；
它是 EngineCore 返回给外层 Engine 的内部输出协议。
```

---

## 9. 同步、异步和多进程模式

外层 Engine 通常不是直接持有 `EngineCore`，而是持有 `EngineCoreClient`。

`EngineCoreClient` 的注释说明：

```python
EngineCoreClient: subclasses handle different methods for pushing
    and pulling from the EngineCore for asyncio / multiprocessing.

Subclasses:
* InprocClient: In process EngineCore (for V0-style LLMEngine use)
* SyncMPClient: ZMQ + background proc EngineCore (for LLM)
* AsyncMPClient: ZMQ + background proc EngineCore w/ asyncio (for AsyncLLM)
```

### 9.1 InprocClient

in-process 模式下，Client 直接创建 EngineCore：

```python
self.engine_core = EngineCore(
    vllm_config,
    executor_class,
    collect_stats,
    executor_fail_callback=executor_fail_callback,
)
```

拉输出时直接 step：

```python
outputs, model_executed = self.engine_core.step_fn()
self.engine_core.post_step(model_executed=model_executed)
self.last_step_model_executed = model_executed
return outputs and outputs.get(0) or EngineCoreOutputs()
```

### 9.2 EngineCoreProc

多进程模式下，后台运行的是：

```python
class EngineCoreProc(EngineCore):
    """ZMQ-wrapper for running EngineCore in background process."""
```

它有自己的 input / output queue：

```python
self.input_queue = queue.Queue[tuple[EngineCoreRequestType, Any]]()
self.output_queue = queue.Queue[tuple[int, EngineCoreOutputs] | bytes]()
self._deferred_inputs = deque[tuple[EngineCoreRequestType, Any]]()
```

后台 busy loop 是：

```python
def run_busy_loop(self):
    """Core busy loop of the EngineCore."""
    while self._handle_shutdown():
        self._process_input_queue()
        self._maybe_publish_request_counts()
        self._process_engine_step()
        self._maybe_publish_request_counts()

    raise SystemExit
```

`_process_engine_step()` 会把输出放进 output queue：

```python
outputs, model_executed = self.step_fn()
for output in outputs.items() if outputs else ():
    self.output_queue.put_nowait(output)
self.post_step(model_executed)
```

输出线程再按 `client_index` 发给对应 client socket：

```python
client_index, outputs = output
outputs.engine_index = engine_index
...
tracker = self._send_msg_tracking_payload(
    sockets[client_index], buffers
)
```

所以多进程路径是：

```text
Frontend EngineCoreClient
  → ZMQ input socket
  → EngineCoreProc input thread
  → input_queue
  → run_busy_loop()
  → EngineCore.step_fn()
  → output_queue
  → output thread
  → ZMQ output socket
  → Frontend EngineCoreClient
```

---

## 10. batch queue 和异步调度

EngineCore 支持 batch queue，用于 pipeline parallel 等场景。

初始化时：

```python
self.batch_queue_size = vllm_config.max_concurrent_batches
self.batch_queue = None
if self.batch_queue_size > 1:
    logger.debug("Batch queue is enabled with size %d", self.batch_queue_size)
    self.batch_queue = deque(maxlen=self.batch_queue_size)
self.deferred_step: tuple[SchedulerOutput, Future[Any]] | None = None
```

然后选择：

```python
self.step_fn = (
    self.step if self.batch_queue is None else self.step_with_batch_queue
)
scheduler_config = vllm_config.scheduler_config
self.async_scheduling = scheduler_config.async_scheduling
self.prefill_schedule_interval = scheduler_config.prefill_schedule_interval
```

普通 `step()` 是同步闭环：

```text
schedule → execute → result → update_from_output
```

`step_with_batch_queue()` 则允许：

```text
先 schedule 新 batch 入队；
不一定立刻等 Worker 输出；
等队列里最早的 future 完成后再 update_from_output。
```

这让调度和模型执行可以更好地 overlap，尤其用于 pipeline parallel 减少 pipeline bubble。

如果本轮存在 `pending_structured_output_tokens`，当前源码会把 sampling 延后成 `deferred_step`，等前一个 batch 的输出处理完成后，再计算 grammar bitmask 并调用 `sample_tokens()`：

```python
if not scheduler_output.pending_structured_output_tokens:
    grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)
    future = self.model_executor.sample_tokens(grammar_output, non_block=True)
else:
    # We need to defer sampling until we have processed the model
    # outputs from the prior steps.
    self.deferred_step = (scheduler_output, exec_future)
```

核心区别：

```text
普通 step：SchedulerOutput 和 ModelRunnerOutput 通常在同一次 step 中配对。

batch queue：SchedulerOutput 会和 future 一起暂存在 batch_queue，
稍后 Worker 返回时再和对应 ModelRunnerOutput 配对。
```

---

## 11. abort、utility、sleep、shutdown

EngineCore 除了主执行链路，还负责控制类能力。

### 11.1 abort

EngineCore 有 abort queue：

```python
self.aborts_queue = queue.Queue[list[str]]()
```

普通 step 在处理 Worker 输出前先处理 abort：

```python
self._process_aborts_queue()
engine_core_outputs = self.scheduler.update_from_output(
    scheduler_output, model_output
)
```

这样可以保证执行期间到达的取消请求，在 Scheduler 回收输出前生效。

### 11.2 utility

后台进程中，client request 会按类型分发：

```text
ADD：添加请求；
ABORT：取消请求；
UTILITY：profile / reset / sleep / LoRA 等工具调用；
EXECUTOR_FAILED：executor 异常；
WAKEUP：唤醒 loop；
FT_PAUSE：进入故障恢复暂停点。
```

utility 输出通过 `EngineCoreOutputs(utility_output=...)` 返回，而不是走请求输出列表。

### 11.3 profile / reset / sleep / wakeup

`profile()` 直接转发到 executor：

```python
self.model_executor.profile(
    is_start,
    profile_prefix,
    delay_iterations=delay_iterations,
    max_iterations=max_iterations,
    profiler_kwargs=profiler_kwargs,
)
```

`reset_mm_cache()` 清 EngineCore 侧 MM cache，并通知 Worker：

```python
if self.mm_receiver_cache is not None:
    self.mm_receiver_cache.clear_cache()

self.model_executor.reset_mm_cache()
```

`reset_prefix_cache()` 交给 Scheduler：

```python
return self.scheduler.reset_prefix_cache(
    reset_running_requests, reset_connector
)
```

`reset_encoder_cache()` 同时清 Scheduler 逻辑状态和 Worker 物理缓存：

```python
self.scheduler.reset_encoder_cache()
self.model_executor.reset_encoder_cache()
```

`sleep()` 先暂停 Scheduler，再根据 level 让 executor 管理 GPU 内存：

```python
pause_future = self.pause_scheduler(
    mode=mode,
    clear_cache=clear_prefix_cache,
    reset_connector=reset_connector,
)
...
model_executor.sleep(level)
```

`wake_up()` 会先剔除只用于恢复调度的 `"scheduling"` tag，再按需唤醒 executor；只有 executor 已经完全不处于 sleeping 状态时，才恢复 Scheduler：

```python
if tags is not None and "scheduling" in tags:
    tags = [t for t in tags if t != "scheduling"]

if tags is None or tags:
    self.model_executor.wake_up(tags)
    if tags is None or "kv_cache" in tags:
        self._set_kv_connector_handshake_metadata()

fully_awake = not self.model_executor.is_sleeping
if fully_awake:
    self.resume_scheduler()
return fully_awake
```

### 11.4 shutdown

普通 EngineCore shutdown 会释放：

```text
structured output backend；
model_executor / Worker；
Scheduler；
GC freeze 状态；
distributed environment / cached memory。
```

对应代码：

```python
self.structured_output_manager.clear_backend()
if self.model_executor:
    self.model_executor.shutdown()
if self.scheduler:
    self.scheduler.shutdown()
gc.unfreeze()
cleanup_dist_env_and_memory()
```

后台进程模式还有 shutdown state：

```python
class EngineShutdownState(IntEnum):
    RUNNING = 0
    REQUESTED = 1
    SHUTTING_DOWN = 2
```

`_handle_shutdown()` 会根据 `shutdown_timeout` 决定 abort 还是 drain。

---

## 12. 容易混淆的几个边界

### 12.1 EngineCore 是不是 Scheduler

不是。

```text
EngineCore：
  调用 Scheduler，编排执行闭环。

Scheduler：
  管理请求状态、调度策略、KV block、stop、资源释放。
```

### 12.2 EngineCore 是不是 Worker

不是。

```text
EngineCore：
  调用 model_executor.execute_model()。

Worker / ModelRunner：
  真正准备输入并执行模型 forward / sample / pooling。
```

### 12.3 EngineCoreOutputs 是不是最终用户输出

不是。

```text
EngineCoreOutputs：
  EngineCore 返回给外层 Engine 的内部输出。

RequestOutput / PoolingRequestOutput：
  OutputProcessor 转换后的上层用户可见输出。
```

### 12.4 SchedulerOutput 和 ModelRunnerOutput 的区别

```text
SchedulerOutput：
  Scheduler 发出的计划。

ModelRunnerOutput：
  Worker 返回的结果。

update_from_output()：
  把计划和结果对账。
```

### 12.5 InprocClient 和 EngineCoreProc 的区别

```text
InprocClient：
  同进程直接调用 EngineCore。

EngineCoreProc：
  后台进程运行 EngineCore，额外管理 ZMQ、input/output queue、busy loop、shutdown。
```

---

## 13. 从“回答问题”的角度总结

如果问：

```text
EngineCore 在 vLLM V1 里负责什么？
```

可以回答：

```text
EngineCore 是 vLLM V1 Engine 内部的执行闭环总控。

它接收外层 Engine 处理好的 EngineCoreRequest，
转换成内部 Request 后交给 Scheduler；
每轮 step 中调用 Scheduler.schedule() 得到 SchedulerOutput，
再把 SchedulerOutput 交给 model_executor / Worker / ModelRunner 执行；
Worker 返回 ModelRunnerOutput 后，
EngineCore 把 SchedulerOutput 和 ModelRunnerOutput 一起交给 Scheduler.update_from_output()，
由 Scheduler 更新请求状态并生成 EngineCoreOutputs；
最后 EngineCoreOutputs 被 EngineCoreClient 返回给 LLMEngine / AsyncLLM，
再由 OutputProcessor 转成最终 RequestOutput / PoolingRequestOutput。
```

角色关系可以概括为：

```text
LLMEngine / AsyncLLM：
  外层用户接口、输入处理、输出处理。

EngineCoreClient：
  屏蔽 in-process / multi-process / async 通信差异。

EngineCore：
  内部执行闭环总控。

Scheduler：
  请求队列、调度决策、KV block、请求状态账本、输出回收。

model_executor / Worker / ModelRunner：
  模型 forward、sampling、pooling、KV / encoder 实际执行。

OutputProcessor：
  detokenize、stop string、RequestOutput 构造、异步队列推送。
```

---

## 14. 最关键的关系图

### 14.1 请求进入

```text
LLMEngine / AsyncLLM
  → InputProcessor.process_inputs()
  → EngineCoreRequest
  → EngineCoreClient.add_request()
  → EngineCore.preprocess_add_request()
  → Request.from_engine_core_request()
  → EngineCore.add_request()
  → Scheduler.add_request()
  → waiting / deferred_waiting / kv_holding_waiting / running
```

### 14.2 一轮 EngineCore.step

```text
EngineCore.step()
  → scheduler.has_requests()
  → scheduler.schedule()
  → SchedulerOutput
  → model_executor.execute_model(scheduler_output)
  → scheduler.get_grammar_bitmask(scheduler_output)
  → _wait_for_output(future)
  → model_executor.sample_tokens(grammar_output)  # 如果 execute_model 返回 None
  → _process_aborts_queue()
  → scheduler.update_from_output(scheduler_output, model_output)
  → dict[client_index, EngineCoreOutputs]
```

### 14.3 Worker 执行

```text
model_executor.execute_model()
  → Executor 实现分发到 Worker / ModelRunner
  → Worker.execute_model()
  → ModelRunner.execute_model()
  → handle_preemptions / begin_step / add_requests / update_requests
  → 准备输入 / 模型 forward
  → compute_logits / pool
  → sample_tokens(grammar_output)
  → ModelRunnerOutput
```

### 14.4 输出返回

```text
ModelRunnerOutput
  → Scheduler.update_from_output()
  → EngineCoreOutput
  → EngineCoreOutputs
  → EngineCoreClient.get_output() / get_output_async()
  → LLMEngine.step() / AsyncLLM output_handler
  → OutputProcessor.process_outputs()
  → RequestOutput / PoolingRequestOutput
```

### 14.5 多进程后台模式

```text
Frontend EngineCoreClient
  → ZMQ input socket
  → EngineCoreProc input thread
  → input_queue
  → run_busy_loop()
  → _process_input_queue()
  → _process_engine_step()
  → output_queue
  → output thread
  → ZMQ output socket
  → Frontend EngineCoreClient
```

---

## 15. 推荐阅读顺序

如果第一次看 EngineCore，可以按下面顺序读：

```text
01_engine_core_role.md
  → 02_request_entry.md
  → 03_step_loop.md
  → 04_scheduler_output_flow.md
  → 05_worker_execution.md
  → 06_update_from_output_bridge.md
  → 07_engine_core_outputs.md
  → 08_lifecycle_and_async.md
```

如果重点想理解主执行链路：

```text
03_step_loop.md
  → 04_scheduler_output_flow.md
  → 05_worker_execution.md
  → 06_update_from_output_bridge.md
  → 07_engine_core_outputs.md
```

如果想和 Scheduler 文档联动：

```text
01_engine_core_role.md
  → ../scheduler/vllm_scheduler.md
  → 04_scheduler_output_flow.md
  → ../scheduler/08_update_after_worker_output.md
  → 07_engine_core_outputs.md
```

核心记忆点：

```text
EngineCore 负责编排一轮执行闭环；
Scheduler 负责调度决策和请求状态账本；
Worker / ModelRunner 负责真正 forward / sampling / pooling；
EngineCoreOutputs 是返回给上层 Engine 的内部结果；
OutputProcessor 才把内部结果变成用户可见输出。
```
