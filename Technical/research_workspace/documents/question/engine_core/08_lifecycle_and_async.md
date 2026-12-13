# 08. EngineCore 的异步、并发和生命周期管理

源码位置：`vllm/v1/engine/core.py`

本问题关注：EngineCore 除主执行链路外的异步、并发、Worker 生命周期、profile / reset / sleep / wakeup / shutdown 等辅助能力。

---

## 1. 一句话回答

`EngineCore` 不只是 `step()` 主循环。

它还负责：

```text
创建 model_executor / Scheduler；
初始化 KV cache；
管理 batch queue / async scheduling / prefill 节流；
处理 abort 队列；
转发 profile / reset / sleep / wakeup / LoRA 等 utility 调用；
在后台进程模式下运行 ZMQ input / output 线程和 busy loop；
处理 executor failure 和 shutdown。
```

一句话：

```text
EngineCore 是 vLLM V1 内部执行闭环的生命周期管理者；
EngineCoreProc 则是在多进程模式下给 EngineCore 加上 ZMQ 通信、后台 busy loop、输入输出线程和 shutdown 协议。
```

主线可以分成两类：

```text
in-process：
  外层 EngineCoreClient 直接调用 EngineCore.step() / add_request() / utility 方法。

multi-process：
  EngineCoreProc 在后台进程 busy loop 中运行，
  前端通过 ZMQ 发送 ADD / ABORT / UTILITY，
  EngineCoreProc 通过 output_queue + ZMQ 返回 EngineCoreOutputs。
```

另外要区分两个“异步”：

```text
async scheduling：
  Scheduler 配置项，属于调度与执行的流水线重叠；
  开启后 Scheduler 由 AsyncScheduler 实现，draft / 采样令牌在 worker 侧更新与传递。

async client：
  AsyncMPClient + AsyncLLM 的 asyncio 输出任务，属于通信与输出处理异步；
  LLMEngine 使用 SyncMPClient，同样可以开启 async scheduling。
```

---

## 2. EngineCore 初始化时管理什么

`EngineCore` 初始化入口是：

```python
class EngineCore:
    """Inner loop of vLLM's Engine."""
```

符号：`EngineCore.__init__()`

初始化时先加载插件并创建 `model_executor`：

```python
self.model_executor = executor_class(vllm_config)
if executor_fail_callback is not None:
    self.model_executor.register_failure_callback(executor_fail_callback)
```

然后探测并初始化 KV cache：

```python
kv_cache_config = self._initialize_kv_caches(vllm_config)
self.structured_output_manager = StructuredOutputManager(vllm_config)
```

再解析 Scheduler 类并创建 Scheduler：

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

这说明初始化顺序是：

```text
EngineCore
  → load_general_plugins()
  → 创建 model_executor
  → 初始化 / profile KV cache
  → 创建 structured_output_manager
  → 从 scheduler_config 解析 Scheduler 类并创建 Scheduler
  → 初始化 connector / multimodal receiver cache / 模型类型标记（pooling、mm encoder only）
  → 初始化 prefix cache hashing、abort queue、GC / env cache 状态
```

`get_scheduler_cls()` 会根据配置返回 `Scheduler` 或 `AsyncScheduler`；后者用于 async scheduling。

如果 Scheduler 有 connector，会先让 model executor 初始化 KV / EC output aggregator：

```python
if self.scheduler.connector is not None:
    self.model_executor.init_kv_output_aggregator(self.scheduler.connector)
if self.scheduler.ec_connector is not None:
    self.model_executor.init_ec_output_aggregator()
```

EngineCore 还会按多模态配置创建 engine 侧 receiver cache：

```python
self.mm_receiver_cache = engine_receiver_cache_from_config(vllm_config)
```

如果 Scheduler 有 KV connector，还会把 Worker 侧 handshake metadata 收集到 Scheduler connector：

```python
kv_connector = self.scheduler.get_kv_connector()
self._set_kv_connector_handshake_metadata()
```

`_set_kv_connector_handshake_metadata()` 内部会调用 `get_kv_connector_handshake_metadata()`，按 `(pp_rank, tp_rank)` 合并各 worker 的返回，再交给 connector。

初始化还会建立这些运行时状态：

```text
spec decode 标记：use_spec_decode、check_for_draft_tokens
batch_queue_size / batch_queue
deferred_step
prefix hash 配置：request_block_hasher、prefix_hash_config
step_fn
async_scheduling、prefill_schedule_interval、num_executed_steps
aborts_queue
_idle_state_callbacks
_weight_version（默认 "default"）
```

最后还有全局状态处理：

```python
freeze_gc_heap()
maybe_attach_gc_debug_callback()
enable_envs_cache()
```

所以 EngineCore 初始化不仅是创建对象，还要完成：

```text
模型执行环境初始化；
KV cache 配置探测；
Scheduler 状态账本初始化；
KV / EC / MM connector 上下文同步；
Worker 和 Scheduler 之间的元信息对齐；
GC 与 env cache 的进程级状态固定。
```

---

## 3. 同步 EngineCore：InprocClient 直接调用

in-process 模式中，`EngineCore` 和外层 `LLMEngine` 在同一进程。

`InprocClient` 初始化时直接创建 EngineCore，并注册 finalizer 在客户端回收时释放 executor：

```python
self.engine_core = EngineCore(
    vllm_config,
    executor_class,
    collect_stats,
    executor_fail_callback=executor_fail_callback,
)
self._finalizer = weakref.finalize(self, self.engine_core.shutdown)
```

拉输出时直接执行一步：

```python
def get_output(self) -> EngineCoreOutputs:
    outputs, model_executed = self.engine_core.step_fn()
    self.engine_core.post_step(model_executed=model_executed)
    # Read by LLMEngine.step() to keep the DP ranks' collectives aligned.
    self.last_step_model_executed = model_executed
    return outputs and outputs.get(0) or EngineCoreOutputs()
```

请求进入时也直接调用 EngineCore：

```python
req, request_wave = self.engine_core.preprocess_add_request(request)
self.engine_core.add_request(req, request_wave)
```

所以同步 in-process 路径是：

```text
LLMEngine.step()
  → InprocClient.get_output()
  → EngineCore.step_fn()
  → EngineCore.post_step()
  → EngineCoreOutputs
```

这里没有后台 busy loop，也没有 ZMQ 输入输出线程。

注意 in-process 的 `sleep()` 不支持 `"wait"` 暂停模式，`InprocClient.sleep()` 会直接抛 `ValueError`。

---

## 4. batch queue、async scheduling 和 prefill 节流

EngineCore 支持 batch queue，用于 pipeline parallel 等场景减少 pipeline bubble。

初始化时会读取：

```python
self.batch_queue_size = vllm_config.max_concurrent_batches
self.batch_queue = None
if self.batch_queue_size > 1:
    self.batch_queue = deque(maxlen=self.batch_queue_size)
self.deferred_step = None
self._pp_admission = (
    self.batch_queue_size > 1
    and parallel_config.pipeline_parallel_size > 1
    and parallel_config.data_parallel_size == 1
)
```

然后选择 step 函数，并记录调度相关配置：

```python
self.step_fn = (
    self.step if self.batch_queue is None else self.step_with_batch_queue
)
scheduler_config = vllm_config.scheduler_config
self.async_scheduling = scheduler_config.async_scheduling
self.prefill_schedule_interval = scheduler_config.prefill_schedule_interval
self.num_executed_steps = 0
```

普通 `step()` 是：

```text
schedule → execute → get grammar bitmask → wait result → 必要时 sample_tokens
→ _process_aborts_queue → update_from_output
```

源码中是先拿 grammar bitmask，再等模型输出：

```python
future = self.model_executor.execute_model(scheduler_output, non_block=True)
grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)
with self.log_error_detail(scheduler_output):
    model_output = self._wait_for_output(future)
    if model_output is None:
        model_output = self.model_executor.sample_tokens(grammar_output)
```

而 `step_with_batch_queue()` 是：

```text
优先 schedule 新 batch 入队；
如果队列未满且不需要立刻返回输出，可以先返回 None；
之后再 pop 最早完成的 future，拿 model_output 做 update_from_output。
```

源码注释说明：

```text
Schedule and execute batches with the batch queue.
Note that if nothing to output in this step, None is returned.

The execution flow is as follows:
1. Try to schedule a new batch if the batch queue is not full.
...
2. If there is no new scheduled batch ... we block until the first
batch in the job queue is finished.
3. Update the scheduler from the output.
```

所以 batch queue 改变的是：

```text
SchedulerOutput 和 ModelRunnerOutput 不一定在同一次 step 调用中立即配对；
SchedulerOutput 会和 future 一起暂存在 batch_queue，
等对应 future 完成后再回到 update_from_output。
```

当前源码还要区分 generation sampling 是否能立即执行：

```python
if self.is_pooling_model or not model_executed:
    future = cast(Future[ModelRunnerOutput], exec_future)
else:
    if not scheduler_output.pending_structured_output_tokens:
        ...
        grammar_output = self.scheduler.get_grammar_bitmask(
            scheduler_output
        )
        future = self.model_executor.sample_tokens(
            grammar_output, non_block=True
        )
    else:
        self.deferred_step = (scheduler_output, exec_future)
```

如果结构化输出需要等待前一个 batch 的结果，sampling 会被推迟到 `deferred_step`；等当前 batch 出队并完成 `update_from_output()` 后，并且队列里没有与它共享请求的 step 时，再处理 deferred step：

```python
if deferred_scheduler_output.has_structured_output_spec_decode:
    draft_token_ids = self.model_executor.take_draft_token_ids()
    if draft_token_ids is not None:
        self.scheduler.update_draft_token_ids_in_output(
            draft_token_ids, deferred_scheduler_output
        )
grammar_output = self.scheduler.get_grammar_bitmask(
    deferred_scheduler_output
)
future = self.model_executor.sample_tokens(grammar_output, non_block=True)
batch_queue.appendleft((future, deferred_scheduler_output, exec_future))
```

`async scheduling` 则不同：

```text
它是 Scheduler 配置项，开启后 get_scheduler_cls() 返回 AsyncScheduler；
AsyncScheduler 在 _update_after_schedule() 里为请求预占输出位置（占位 -1），
真实 draft / spec token ids 在 worker 进程里更新；
因此 EngineCore.post_step() 只在未开启 async scheduling 时
才从 executor 取 draft token ids 并调用 scheduler.update_draft_token_ids()。
```

`post_step()` 代码如下：

```python
if self.check_for_draft_tokens and not self.async_scheduling and model_executed:
    draft_token_ids = self.model_executor.take_draft_token_ids()
    if draft_token_ids is not None:
        self.scheduler.update_draft_token_ids(draft_token_ids)
```

另外，`prefill_schedule_interval` 用来做 prefill 节流：

```python
def _should_throttle_prefills(self) -> bool:
    interval = self.prefill_schedule_interval
    return interval > 1 and self.num_executed_steps % interval != 0
```

只有真正调度了 token 的 step 才会增加 `num_executed_steps`。

需要再次强调：

```text
async scheduling 解决的是“调度 / 采样与 GPU 执行重叠”，
async client 解决的是“ZMQ 通信与上层输出处理异步”。
二者独立：SyncMPClient + LLMEngine 也可以开启 async scheduling；
AsyncMPClient 也不强制 async scheduling。
```

---

## 5. 多进程 EngineCoreProc：后台 busy loop

多进程模式中，真正跑的是：

```python
class EngineCoreProc(EngineCore):
    """ZMQ-wrapper for running EngineCore in background process."""
```

它在 EngineCore 外面加了：

```text
ZMQ input sockets；
ZMQ output sockets；
input_queue；
output_queue；
_deferred_inputs；
input thread；
output thread；
background busy loop；
shutdown state。
```

初始化时创建队列和失败回调：

```python
self.input_queue = queue.Queue[tuple[EngineCoreRequestType, Any]]()
self.output_queue = queue.Queue[tuple[int, EngineCoreOutputs] | bytes]()
self._deferred_inputs = deque[tuple[EngineCoreRequestType, Any]]()

executor_fail_callback = lambda: self.input_queue.put_nowait(
    (EngineCoreRequestType.EXECUTOR_FAILED, b"")
)
```

然后启动输入线程和输出线程：

```python
input_thread = threading.Thread(
    target=self.process_input_sockets,
    args=(
        addresses.inputs,
        addresses.coordinator_input,
        identity,
        ready_event,
    ),
    daemon=True,
)
input_thread.start()

self.output_thread = threading.Thread(
    target=self.process_output_sockets,
    args=(
        addresses.outputs,
        addresses.coordinator_output,
        self.engine_index,
    ),
    daemon=True,
)
self.output_thread.start()
```

启动完成后，如果 `make_stats()` 有结果，会先把一次初始 scheduler stats 放进 output queue，让前端在第一个请求前就能导出调度器状态指标。

真正的后台主循环是：

```python
@fault_tolerant_wrapper
def run_busy_loop(self):
    """Core busy loop of the EngineCore."""
    while self._handle_shutdown():
        # 1) Poll the input queue until there is work to do.
        self._process_input_queue()
        # Publish request counts before and after GPU step to ensure freshness.
        self._maybe_publish_request_counts()
        # 2) Step the engine core and return the outputs.
        self._process_engine_step()
        self._maybe_publish_request_counts()

    raise SystemExit
```

可以理解为：

```text
EngineCoreProc 自己不断循环：
  先处理前端输入；
  再执行一轮 EngineCore step；
  再把输出送回前端。
```

`_maybe_publish_request_counts()` 只在内部 DP 负载均衡时向 coordinator 发布 `SchedulerStats`，使用 `client_index = -1`。

---

## 6. 输入队列如何驱动 step

`EngineCoreProc._process_input_queue()` 会先处理上一步遗留的 deferred 输入，然后在没有工作时阻塞等待输入：

```python
while self._deferred_inputs:
    self._handle_client_request(*self._deferred_inputs.popleft())

waited = False
while not self.has_work() and self.is_running():
    self._notify_idle_state_callbacks()
    self._report_idle(True)
    if self.input_queue.empty():
        # Drain aborts queue; all aborts are also processed via input_queue.
        with self.aborts_queue.mutex:
            self.aborts_queue.queue.clear()
        ...
    block = self.process_input_queue_block
    try:
        with get_watch_dog().disable():
            req = self.input_queue.get(block=block)
        self._handle_client_request(*req)
    except queue.Empty:
        break
    if not block:
        break
```

之后会把队列里剩余输入也处理掉：

```python
while not self.input_queue.empty():
    req = self.input_queue.get_nowait()
    self._handle_client_request(*req)
```

`has_work()` 的定义是：

```python
return (
    self.engines_running
    or self.scheduler.has_requests()
    or bool(self.batch_queue)
)
```

处理完输入后，`_process_engine_step()` 调用 `step_fn()`：

```python
outputs, model_executed = self.step_fn()
for output in outputs.items() if outputs else ():
    self.output_queue.put_nowait(output)
self.post_step(model_executed)
```

如果没有实际模型执行，但 Scheduler 还有请求，会短暂 sleep 让后台传输线程推进：

```python
if not model_executed and self.scheduler.has_requests():
    time.sleep(0.001)
```

所以后台 loop 的节奏是：

```text
input_queue 有请求 / Scheduler 有请求 / batch_queue 有任务 / DP engines_running
  → has_work() 为 True
  → 执行 step_fn()
  → 产出 EngineCoreOutputs
  → output_queue
```

等待一步输出期间，`EngineCoreProc._handle_inputs_while_waiting()` 还会在 future 支持 `poll` / `wait_briefly` 时忙转一小段时间，优先处理 ADD / ABORT / EXECUTOR_FAILED / WAKEUP，把 UTILITY 等输入先放进 `_deferred_inputs`，等 step 完成后再处理。

---

## 7. client request 如何分发

后台进程中，前端发来的请求会统一进入 `_handle_client_request()`：

```python
def _handle_client_request(
    self, request_type: EngineCoreRequestType, request: Any
) -> None:
```

主要分发类型是：

```python
if request_type == EngineCoreRequestType.WAKEUP:
    return
elif request_type == EngineCoreRequestType.ADD:
    req, request_wave = request
    if self._reject_add_in_shutdown(req) or self._reject_add_while_paused(req):
        return
    self.add_request(req, request_wave)
elif request_type == EngineCoreRequestType.ABORT:
    self.abort_requests(request)
elif request_type == EngineCoreRequestType.UTILITY:
    client_idx, call_id, method_name, args = request
    ...
elif request_type == EngineCoreRequestType.EXECUTOR_FAILED:
    raise RuntimeError("Executor failed.")
elif request_type == EngineCoreRequestType.FT_PAUSE:
    ...
```

含义是：

```text
ADD：添加请求；shutdown / 暂停期间会被拒绝并直接回错误输出；
ABORT：取消请求；
UTILITY：profile / reset / sleep / wakeup / LoRA / collective_rpc 等辅助调用；
EXECUTOR_FAILED：Worker / executor 失败信号；
WAKEUP：唤醒 input queue；
FT_PAUSE：故障恢复流程要求暂停。
```

`START_DP_WAVE` 由 `DPEngineCoreProc._handle_client_request()` 处理，用来启动下一轮 DP wave。

如果是 utility 调用，EngineCoreProc 会把结果包装成 `UtilityOutput`，再放进 `EngineCoreOutputs` 发回客户端：

```python
enqueue_output = lambda out: self.output_queue.put_nowait(
    (client_idx, EngineCoreOutputs(utility_output=out))
)
```

shutdown 期间收到的 utility 调用不会执行，而是立刻返回失败：

```python
output = UtilityOutput(call_id, failure_message="Server shutting down")
```

---

## 8. utility 调用如何支持 Future

有些 utility 调用可能立即返回，有些可能返回 `Future`。

`_invoke_utility_method()` 会统一处理：

```python
try:
    result = get_result()
    if isinstance(result, Future):
        # Defer utility output handling until future completion.
        callback = lambda future: EngineCoreProc._invoke_utility_method(
            name, future.result, output, enqueue_output
        )
        result.add_done_callback(callback)
        return
    output.result = UtilityResult(result)
except Exception as e:
    logger.exception("Invocation of %s method failed", name)
    output.failure_message = f"Call to {name} method failed: {str(e)}"
enqueue_output(output)
```

如果调用失败，会返回 failure message。

这说明 utility 调用和普通 request 输出不同：

```text
普通 request 输出走 EngineCoreOutput / EngineCoreOutputs.outputs；
utility 输出走 EngineCoreOutputs.utility_output。
```

前端客户端会识别 `utility_output`，把结果填回等待的 future，而不是交给 OutputProcessor 当作请求输出处理。

---

## 9. profile / reset / sleep / wakeup

EngineCore 还暴露一组运行时控制能力。

### 9.1 profile

`profile()` 直接转发给 model executor：

```python
def profile(
    self,
    is_start: bool = True,
    profile_prefix: str | None = None,
    delay_iterations: int | None = None,
    max_iterations: int | None = None,
    profiler_kwargs: dict | None = None,
):
    self.model_executor.profile(
        is_start,
        profile_prefix,
        delay_iterations=delay_iterations,
        max_iterations=max_iterations,
        profiler_kwargs=profiler_kwargs,
    )
```

也就是说：

```text
EngineCore 接收 profile utility；
真正 profiler 控制在 Worker / model_executor 侧执行。
```

### 9.2 reset_mm_cache

`reset_mm_cache()` 会先检查是否还有未完成请求：

```python
if self.scheduler.has_unfinished_requests():
    logger.warning(
        "Resetting the multi-modal cache when requests are "
        "in progress may lead to desynced internal caches."
    )
```

然后清理 EngineCore 侧 cache，并通知 executor：

```python
if self.mm_receiver_cache is not None:
    self.mm_receiver_cache.clear_cache()

self.model_executor.reset_mm_cache()
```

### 9.3 reset_prefix_cache

prefix cache reset 交给 Scheduler：

```python
def reset_prefix_cache(
    self, reset_running_requests: bool = False, reset_connector: bool = False
) -> bool:
    return self.scheduler.reset_prefix_cache(
        reset_running_requests, reset_connector
    )
```

因为 prefix cache 的逻辑状态和 KV block 管理在 Scheduler / KV cache manager 侧。

### 9.4 reset_encoder_cache

encoder cache reset 同时清 Scheduler 侧逻辑状态和 Worker 侧物理存储：

```python
self.scheduler.reset_encoder_cache()
self.model_executor.reset_encoder_cache()
```

文档注释也说明：

```text
Clears both the scheduler's cache manager and the GPU model runner's cache.
```

---

## 10. pause / sleep / wakeup

`sleep()` 是更高层的暂停和显存管理接口。

源码注释说明三种 level：

```text
level: Sleep level.
    - Level 0: Pause scheduling only. Requests are still accepted
               but not processed. No GPU memory changes.
    - Level 1: Offload model weights to CPU, discard KV cache.
    - Level 2: Discard model parameters and KV cache.
```

`sleep()` 先 pause scheduler：

```python
clear_prefix_cache = level >= 1
pause_future = self.pause_scheduler(
    mode=mode,
    clear_cache=clear_prefix_cache,
    reset_connector=reset_connector,
)
if level < 1:
    return pause_future
```

level 1 以上再交给 executor 管理 GPU 内存：

```python
model_executor = self.model_executor
if pause_future is None:
    model_executor.sleep(level)
    return None
```

如果 pause 需要等待，会在 Future 完成后再 sleep：

```python
def pause_complete(f: Future):
    try:
        f.result()  # propagate any exception
        future.set_result(model_executor.sleep(level))
    except Exception as e:
        future.set_exception(e)

pause_future.add_done_callback(pause_complete)
```

`wake_up()` 则反过来。它会先处理只恢复调度用的 `"scheduling"` tag，再按需唤醒 executor；只有 executor 已经完全不处于 sleeping 状态时，才恢复 scheduler，partial wake 会继续保持调度暂停：

```python
if tags is not None and "scheduling" in tags:
    tags = [t for t in tags if t != "scheduling"]

if tags is None or tags:
    self.model_executor.wake_up(tags)
    if tags is None or "kv_cache" in tags:
        # Peers must load the re-registered KV cache.
        self._set_kv_connector_handshake_metadata()

fully_awake = not self.model_executor.is_sleeping
if fully_awake:
    self.resume_scheduler()
return fully_awake
```

`is_sleeping()` 会同时看 scheduler pause 状态和 executor sleeping 状态：

```python
return self.is_scheduler_paused() or self.model_executor.is_sleeping
```

另外，`release_kv_cache_memory()` 可以在已完成 pause、且 executor 内存都在位时单独丢弃 KV cache 物理内存，保留的请求会在唤醒后重新计算。

所以 sleep / wakeup 的边界是：

```text
Scheduler pause/resume：由 EngineCore 控制；
GPU memory sleep/wakeup：委托给 model_executor / Worker。
```

---

## 11. pause_scheduler 的模式

`pause_scheduler()` 支持不同暂停模式：

```text
- ``abort``: Set PAUSED_NEW, abort all requests, wait for abort
  outputs to be sent ..., optionally clear caches.
- ``wait``: Set PAUSED_NEW (queue adds, keep stepping); when drained,
  optionally clear caches.
- ``keep``: Set PAUSED_ALL; return a Future that completes when the
  output queue is empty.
```

in-process 的普通 EngineCore 不支持 wait：

```python
if mode == "wait":
    raise ValueError("'wait' mode can't be used in inproc-engine mode")
```

如果是 abort 模式，会让 Scheduler 结束所有请求：

```python
if mode == "abort":
    self.scheduler.finish_requests(None, RequestStatus.FINISHED_ABORTED)
```

然后设置 pause state：

```python
pause_state = PauseState.PAUSED_ALL if mode == "keep" else PauseState.PAUSED_NEW
self.scheduler.set_pause_state(pause_state)
```

in-process 的 `pause_scheduler()` 同步完成 pause，返回 `None`。

多进程 `EngineCoreProc` 会覆盖 `pause_scheduler()`，支持 `wait` 模式：如果 `_pause_complete()` 显示还有工作，就把 `engine_idle_callback` 注册到 `_idle_state_callbacks`，等 busy loop 真正 idle 时再完成 Future：

```python
future = Future[Any]()
self._idle_state_callbacks.append(partial(engine_idle_callback, future=future))
return future
```

`pause_generation()` 是给用户调用的版本：`"abort"` 和 `"wait"` 模式下还会置位 `reject_new_requests`，让新请求收到可重试错误而不是排队；`resume_scheduler()` 会清掉这个标记。

可以理解为：

```text
PAUSED_NEW：新请求排队，但允许已有请求按模式处理；
PAUSED_ALL：全部暂停，不继续 step；
UNPAUSED：恢复正常调度。
```

---

## 12. abort 队列和并发安全

EngineCore 有一个 abort queue：

```python
self.aborts_queue = queue.Queue[list[str]]()
```

普通 `step()` 在 Worker 执行完成后、处理输出前，会先处理执行期间到达的 abort：

```python
self._process_aborts_queue()
engine_core_outputs = self.scheduler.update_from_output(
    scheduler_output, model_output
)
```

`_process_aborts_queue()` 会批量取出 request ids：

```python
if not self.aborts_queue.empty():
    request_ids = []
    while not self.aborts_queue.empty():
        ids = self.aborts_queue.get_nowait()
        request_ids.extend((ids,) if isinstance(ids, str) else ids)
    self.abort_requests(request_ids)
```

这样做的原因是：

```text
Worker forward 期间，前端可能发来 abort；
这些 abort 无法在中途改变已提交的这一轮执行，
因此在 update_from_output() 前统一处理，
避免 Scheduler 给已取消请求继续产出正常输出。
```

后台进程空闲等待时也会清理 abort queue：

```python
# Drain aborts queue; all aborts are also processed via input_queue.
with self.aborts_queue.mutex:
    self.aborts_queue.queue.clear()
```

---

## 13. shutdown 流程

普通 EngineCore 的资源释放在 `shutdown()`：

```python
def shutdown(self):
    logger.debug_once("[shutdown] EngineCore: tearing down local resources")
    self.structured_output_manager.clear_backend()
    if self.model_executor:
        self.model_executor.shutdown()
    if self.scheduler:
        self.scheduler.shutdown()

    gc.unfreeze()
    cleanup_dist_env_and_memory()
    logger.debug_once("[shutdown] EngineCore: local resource teardown complete")
```

它释放：

```text
structured output backend；
model_executor / Worker；
Scheduler；
GC freeze 状态；
distributed environment / cached memory。
```

后台进程模式还有 shutdown state：

```python
class EngineShutdownState(IntEnum):
    RUNNING = 0
    REQUESTED = 1
    SHUTTING_DOWN = 2
```

busy loop 每轮都会调用 `_handle_shutdown()`：

```python
while self._handle_shutdown():
    self._process_input_queue()
    self._process_engine_step()
```

如果 shutdown 被请求，会根据 `shutdown_timeout` 决定 abort 还是 drain：

```python
shutdown_timeout = self.vllm_config.shutdown_timeout
mode = "abort" if shutdown_timeout == 0 else "drain"
```

timeout 为 0 时，直接 abort 所有 in-flight 请求：

```python
aborted_reqs = self.scheduler.finish_requests(
    None, RequestStatus.FINISHED_ABORTED
)
self._send_abort_outputs(aborted_reqs)
```

随后状态切到 `SHUTTING_DOWN`，并通知 EC connector 关闭：

```python
if (ec_connector := self.scheduler.get_ec_connector()) is not None:
    ec_connector.request_shutdown()
```

如果还有工作，就继续 loop；没有工作后退出：

```python
if not self.has_work():
    logger.info(
        "[shutdown] EngineCore: request processing complete; "
        "starting resource teardown"
    )
    return False
```

---

## 14. 异常传播和 executor failure

EngineCoreProc 初始化时注册 executor failure callback：

```python
executor_fail_callback = lambda: self.input_queue.put_nowait(
    (EngineCoreRequestType.EXECUTOR_FAILED, b"")
)
```

如果 executor 进入失败状态，会向 input_queue 放入 `EXECUTOR_FAILED`。

`_handle_client_request()` 收到后直接抛异常：

```python
elif request_type == EngineCoreRequestType.EXECUTOR_FAILED:
    raise RuntimeError("Executor failed.")
```

utility 调用失败则不会直接当作普通请求输出，而是写入 `UtilityOutput.failure_message`：

```python
output.failure_message = f"Call to {name} method failed: {str(e)}"
```

如果后台进程需要通知前端 EngineCore 已死，会发送特殊字节，并等待输出线程把它发出去：

```python
def _send_engine_dead(self):
    """Send EngineDead status to the EngineCoreClient."""
    self.output_queue.put_nowait(EngineCoreProc.ENGINE_CORE_DEAD)

    self.output_thread.join(timeout=5.0)
```

所以异常传播大致分为：

```text
Worker / executor permanent failure：
  executor_fail_callback → input_queue EXECUTOR_FAILED → RuntimeError。

utility 调用失败：
  UtilityOutput.failure_message → 前端等待的 future 抛异常。

EngineCoreProc 死亡：
  ENGINE_CORE_DEAD → 前端 EngineCoreClient 感知 EngineDeadError / 连接失效。
```

---

## 15. 输出线程和跨进程返回

后台 EngineCoreProc 的 step 结果先进 `output_queue`：

```python
for output in outputs.items() if outputs else ():
    self.output_queue.put_nowait(output)
```

输出线程 `process_output_sockets()` 取出后设置 `engine_index`，再按 `client_index` 发给对应 client socket：

```python
client_index, outputs = output
outputs.engine_index = engine_index

if client_index == -1:
    assert coord_socket is not None
    coord_socket.send_multipart(encoder.encode(outputs))
    continue
...
tracker = self._send_msg_tracking_payload(
    sockets[client_index], buffers
)
```

如果 `client_index == -1`，输出会发给 DP coordinator socket，而不是普通前端 client。

所以跨进程返回路径是：

```text
EngineCore.step_fn()
  → dict[client_index, EngineCoreOutputs]
  → EngineCoreProc.output_queue
  → process_output_sockets thread
  → ZMQ socket for client_index
  → EngineCoreClient output queue
  → LLMEngine / AsyncLLM
```

这也是为什么前面文档里一直强调 `EngineCoreOutputs` 按 `client_index` 分组。

---

## 16. 总结

`EngineCore` 的生命周期和异步能力可以按层次理解：

```text
EngineCore 基础层：
  初始化 model_executor / KV cache / Scheduler；
  维护 step_fn、batch_queue、deferred_step、abort queue；
  转发 profile / reset / sleep / wakeup / LoRA 等 utility；
  shutdown 时释放 executor、scheduler、distributed state。

EngineCoreProc 后台层：
  增加 ZMQ handshakes、input/output socket threads、input_queue/output_queue；
  run_busy_loop() 中反复 process input + step engine；
  处理 ADD / ABORT / UTILITY / EXECUTOR_FAILED / WAKEUP / FT_PAUSE；
  通过 output_queue + ZMQ 返回 EngineCoreOutputs。

外层 Client 层：
  InprocClient 直接调用 EngineCore；
  SyncMPClient / AsyncMPClient 通过 ZMQ 与 EngineCoreProc 通信。
```

如果要回答：

```text
EngineCore 的异步、并发和生命周期管理是什么？
```

可以概括为：

```text
EngineCore 本身负责初始化执行环境、维护 Scheduler 和 model_executor、选择普通 step 或 batch queue step、处理 abort、转发 utility 调用并释放资源。
多进程场景下，EngineCoreProc 继承 EngineCore，并额外管理 ZMQ 输入输出线程、input_queue / output_queue、后台 run_busy_loop、client request 分发、executor failure 和 shutdown 状态。
同步模式下外层通过 InprocClient 直接调用 EngineCore；异步 / 多进程模式下外层通过 EngineCoreClient 与后台 EngineCoreProc 通信。
async scheduling 是调度与执行的流水线重叠，async client 是通信与输出处理的异步，两者相互独立。
```
