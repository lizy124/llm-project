# 10. Engine 的 abort、profile、sleep、shutdown 如何接入？

源码位置：

- `vllm/v1/engine/llm_engine.py`
- `vllm/v1/engine/async_llm.py`
- `vllm/v1/engine/core_client.py`
- `vllm/v1/engine/core.py`
- `vllm/v1/engine/checkpoint_resources.py`

本问题关注：外层 Engine 除了 `add_request` / `step` 之外，如何接入取消请求、profile、reset、sleep、wake_up、pause、shutdown、LoRA、collective_rpc 等控制能力。

---

## 1. 一句话回答

外层 Engine 暴露控制类接口，但大部分真正动作不在外层完成，而是通过 `EngineCoreClient` 转发到 `EngineCore` / `EngineCoreProc`。

主线是：

```text
LLMEngine / AsyncLLM 控制 API
  → OutputProcessor 先处理外层请求状态（部分接口需要）
  → EngineCoreClient 同步或异步转发
  → InprocClient 直接调用 EngineCore
     或 MPClient 发送 UTILITY / ABORT 消息到 EngineCoreProc
  → EngineCore 操作 Scheduler / model_executor / cache / LoRA / distributed resources
```

一句话：

```text
外层 Engine 负责提供用户可调用的控制入口；
EngineCoreClient 负责屏蔽同进程、多进程、同步、异步差异；
EngineCore 负责真正操作 Scheduler、model_executor 和资源生命周期。
```

---

## 2. 控制接口分几类

从外层 Engine 看，控制类接口可以分成几类：

```text
请求控制：
  abort_request / abort
  notify_kv_transfer_request_rejected

运行状态控制：
  has_unfinished_requests
  get_num_unfinished_requests
  check_health / check_health_generate
  is_running / is_stopped / errored

调度暂停控制：
  pause_generation
  resume_generation
  is_paused

资源控制：
  sleep
  wake_up
  is_sleeping
  release_kv_cache_memory
  reset_mm_cache
  reset_prefix_cache
  reset_encoder_cache

性能和观测：
  start_profile
  stop_profile
  get_metrics
  do_log_stats

模型扩展和执行器控制：
  add_lora / remove_lora / list_loras / pin_lora
  collective_rpc
  apply_model
  save_sharded_state（EngineCoreClient / EngineCore 支持；当前 LLMEngine / AsyncLLM 外层未直接暴露）

进程和后台任务生命周期：
  shutdown
  __del__
  EngineCoreClient.shutdown
  EngineCore.shutdown
```

核心模式是：

```text
外层 Engine 方法
  → EngineCoreClient 方法
  → EngineCore 方法
```

但也有一些外层额外逻辑，例如：

```text
abort：先清理 OutputProcessor；
reset_mm_cache / sleep(level >= 1)：先清理 renderer 的多模态 cache；
profile：AsyncLLM 还可能同时启动 Python profiler；
shutdown：AsyncLLM 还要关闭 renderer、EngineCoreClient、output_handler。
```

---

## 3. 同步 LLMEngine 的控制入口总览

同步 `LLMEngine` 的控制方法集中在 `llm_engine.py`。

### 3.1 请求状态

```python
def get_num_unfinished_requests(self) -> int:
    return self.output_processor.get_num_unfinished_requests()
```

```python
def has_unfinished_requests(self) -> bool:
    has_unfinished = self.output_processor.has_unfinished_requests()
    if self.dp_group is None:
        return has_unfinished or self.engine_core.dp_engines_running()
    return self.has_unfinished_requests_dp(has_unfinished)
```

同步 Engine 的 unfinished 主要看 `OutputProcessor` 是否还有外层请求状态；DP 场景还会考虑全局 engines 是否仍在运行。

### 3.2 abort

```python
def abort_request(self, request_ids: list[str], internal: bool = False) -> None:
    """Remove request_ids from EngineCore and Detokenizer."""

    request_ids = self.output_processor.abort_requests(request_ids, internal)
    self.engine_core.abort_requests(request_ids)
```

### 3.3 profile / reset / sleep / wake

```python
def start_profile(
    self,
    profile_prefix: str | None = None,
    *,
    delay_iterations: int | None = None,
    max_iterations: int | None = None,
    profiler_kwargs: dict | None = None,
):
    if self._profile_session_active:
        raise ProfilerAlreadyActiveError()
    validate_profile_prefix(profile_prefix)
    validate_profile_iteration_bounds(delay_iterations, max_iterations)

    self._profile_session_active = True
    try:
        self.engine_core.profile(
            True,
            profile_prefix,
            delay_iterations,
            max_iterations,
            profiler_kwargs=profiler_kwargs,
        )
    except BaseException:
        self._profile_session_active = False
        raise

def stop_profile(self):
    self.engine_core.profile(False)
    self._profile_session_active = False
```

```python
def reset_mm_cache(self):
    # Join the background MM warmup first: the mm_processor_cache is not
    # safe for concurrent access with its apply/clear.
    self.renderer._join_mm_warmup()
    self.renderer.clear_mm_cache()
    self.engine_core.reset_mm_cache()
```

```python
def sleep(
    self, level: int = 1, mode: PauseMode = "abort", reset_connector: bool = True
):
    if level >= 1:
        self.renderer.clear_mm_cache()
    self.engine_core.sleep(level, mode, reset_connector)

    if self.logger_manager is not None:
        self.logger_manager.record_sleep_state(1, level)
```

```python
def wake_up(self, tags: list[str] | None = None) -> bool:
    fully_awake = self.engine_core.wake_up(tags)

    if self.logger_manager is not None and fully_awake:
        self.logger_manager.record_sleep_state(0, 0)

    return fully_awake
```

### 3.4 LoRA / RPC

```python
def add_lora(self, lora_request: LoRARequest) -> bool:
    """Load a new LoRA adapter into the engine for future requests."""
    self._register_lora(lora_request)
    return self.engine_core.add_lora(lora_request)
```

```python
def collective_rpc(...):
    return self.engine_core.collective_rpc(method, timeout, args, kwargs)
```

同步 `LLMEngine` 的控制接口大多是 thin wrapper；`add_lora` 额外在本地登记 `lora_int_id -> (lora_name, lora_path)`，用于拒绝 id 冲突。

---

## 4. 异步 AsyncLLM 的控制入口总览

`AsyncLLM` 的控制接口对应异步版本。

### 4.1 abort

```python
async def abort(
    self, request_id: str | Iterable[str], internal: bool = False
) -> None:
    """Abort RequestId in OutputProcessor and EngineCore."""

    request_ids = (
        (request_id,) if isinstance(request_id, str) else as_list(request_id)
    )
    all_request_ids = self.output_processor.abort_requests(request_ids, internal)
    await self.engine_core.abort_requests_async(all_request_ids)
```

### 4.2 pause / resume

```python
async def pause_generation(
    self,
    *,
    mode: PauseMode = "abort",
    clear_cache: bool = True,
) -> None:
```

核心转发：

```python
if clear_cache and mode != "keep":
    await self.renderer.clear_mm_cache_async()
await self.engine_core.pause_generation_async(
    mode=mode, clear_cache=clear_cache
)
await asyncio.sleep(0.02)
```

恢复和查询：

```python
async def resume_generation(self) -> None:
    """Resume generation after :meth:`pause_generation`."""
    await self.engine_core.resume_scheduler_async()

async def is_paused(self) -> bool:
    """Return whether the engine is currently paused."""
    return await self.engine_core.is_scheduler_paused_async()
```

### 4.3 profile / reset / sleep / wake

```python
async def start_profile(
    self,
    profile_prefix: str | None = None,
    *,
    delay_iterations: int | None = None,
    max_iterations: int | None = None,
    profiler_kwargs: dict[str, Any] | None = None,
) -> None:
    async with self._profile_lock:
        if self._profile_session_guard_enabled and self._profile_session_active:
            raise ProfilerAlreadyActiveError()
        validate_profile_prefix(profile_prefix)
        validate_profile_iteration_bounds(delay_iterations, max_iterations)

        if self._profile_session_guard_enabled:
            self._profile_session_active = True
        try:
            await self.engine_core.profile_async(
                True,
                profile_prefix,
                delay_iterations,
                max_iterations,
                profiler_kwargs=profiler_kwargs,
            )
        except Exception:
            self._profile_session_active = False
            raise
        if self.profiler is not None:
            ...
            await asyncio.to_thread(self.profiler.start)
```

```python
async def reset_mm_cache(self) -> None:
    # Join the background MM warmup first: the mm_processor_cache is not
    # safe for concurrent access with its apply/clear.
    self.renderer._join_mm_warmup()
    await self.renderer.clear_mm_cache_async()
    await self.engine_core.reset_mm_cache_async()
```

```python
async def sleep(
    self, level: int = 1, mode: PauseMode = "abort", reset_connector: bool = True
) -> None:
    if level >= 1:
        await self.renderer.clear_mm_cache_async()
    await self.engine_core.sleep_async(level, mode, reset_connector)

    if self.logger_manager is not None:
        self.logger_manager.record_sleep_state(1, level)
```

### 4.4 health / stopped 状态

```python
async def check_health(self) -> None:
    logger.debug("Called check_health.")
    if get_elastic_ep_rank_retired():
        return
    if self.errored:
        raise self.dead_error
```

```python
@property
def is_running(self) -> bool:
    # Is None before the loop is started.
    return self.output_handler is None or not self.output_handler.done()

@property
def is_stopped(self) -> bool:
    return self.errored

@property
def errored(self) -> bool:
    return self.engine_core.resources.engine_dead or not self.is_running
```

---

## 5. abort 请求如何接入

abort 是最典型的跨层控制流。

### 5.1 同步 abort 主线

```text
LLMEngine.abort_request(request_ids, internal=False)
  → OutputProcessor.abort_requests(request_ids, internal)
  → 得到 internal request ids
  → EngineCoreClient.abort_requests(internal_ids)
  → EngineCore.abort_requests(internal_ids)
  → Scheduler.finish_requests(..., FINISHED_ABORTED)
```

同步外层入口：

```python
request_ids = self.output_processor.abort_requests(request_ids, internal)
self.engine_core.abort_requests(request_ids)
```

### 5.2 异步 abort 主线

```text
AsyncLLM.abort(request_id, internal=False)
  → OutputProcessor.abort_requests()
  → EngineCoreClient.abort_requests_async()
  → EngineCoreProc / EngineCore.abort_requests()
  → Scheduler.finish_requests(..., FINISHED_ABORTED)
```

异步外层入口：

```python
all_request_ids = self.output_processor.abort_requests(request_ids, internal)
await self.engine_core.abort_requests_async(all_request_ids)
```

### 5.3 为什么先经过 OutputProcessor

因为用户可能传的是 external request id。

`OutputProcessor.abort_requests()` 会处理：

```text
external id → internal ids；
parallel sampling parent id → child ids；
清理 RequestState；
异步 queue 中放入 abort final output。
```

然后才把内部 request ids 交给 EngineCore。

### 5.4 EngineCore.abort_requests()

EngineCore 内部入口是：

```python
def abort_requests(self, request_ids: list[str]):
    """Abort requests from the scheduler."""
    self.scheduler.finish_requests(request_ids, RequestStatus.FINISHED_ABORTED)
```

所以真正的请求状态迁移发生在 Scheduler：

```text
running / waiting / kv_holding_waiting / async_kv_waiting
  → FINISHED_ABORTED
  → 释放或延迟释放资源
  → 返回 abort output 或清理状态
```

---

## 6. abort 在 EngineCoreClient 中如何转发

### 6.1 InprocClient

同进程模式直接调用 EngineCore：

```python
def abort_requests(self, request_ids: list[str]) -> None:
    if len(request_ids) > 0:
        self.engine_core.abort_requests(request_ids)
```

### 6.2 SyncMPClient

多进程同步模式发送 `ABORT` 消息：

```python
def abort_requests(self, request_ids: list[str]) -> None:
    if request_ids and not self.resources.engine_dead:
        self._send_input(EngineCoreRequestType.ABORT, request_ids)
```

### 6.3 AsyncMPClient

异步模式发送异步 `ABORT` 消息：

```python
async def abort_requests_async(self, request_ids: list[str]) -> None:
    if request_ids and not self.resources.engine_dead:
        await self._send_input(EngineCoreRequestType.ABORT, request_ids)
```

DP load-balancing 场景下，`DPLBAsyncMPClient` 会覆盖该方法：单请求且能查到所属 engine 时走快路径；否则按 `reqs_in_flight` / `streaming_reqs` 分组，把 request id 路由到所属 `EngineIdentity`，再发送给对应 engine：

```python
async def abort_requests_async(self, request_ids: list[str]) -> None:
    ...
    if (
        len(request_ids) == 1
        and (req_id := request_ids[0]) not in self.streaming_reqs
        and (engine := self.reqs_in_flight.get(req_id))
    ):
        # Fast-path common case.
        await self._abort_requests(request_ids, engine)
        return

    by_engine = defaultdict[EngineIdentity, list[str]](list)
    for req_id in request_ids:
        if req_id in self.streaming_reqs:
            self.streaming_reqs.discard(req_id)
            for engine in self.core_engines:
                by_engine[engine].append(req_id)
        elif engine := self.reqs_in_flight.get(req_id):
            by_engine[engine].append(req_id)
    for engine, req_ids in by_engine.items():
        await self._abort_requests(req_ids, engine)
```

所以 abort 的 client 层差异是：

```text
Inproc：直接函数调用；
SyncMP：ZMQ ABORT；
AsyncMP：await ZMQ ABORT；
DPLBAsyncMPClient：按 request 所属 engine 路由 ABORT。
```

---

## 7. 执行期间 abort 的处理

多进程场景下，ABORT 进入 EngineCoreProc input socket 后，会同时进入两个队列：

```text
input_queue：
  保证和 ADD 等输入事件的顺序关系。

aborts_queue：
  允许模型 forward 期间更早处理 abort。
```

EngineCore step 在 Worker 输出回来后、`update_from_output()` 前调用：

```python
# Before processing the model output, process any aborts that happened
# during the model execution.
self._process_aborts_queue()
engine_core_outputs = self.scheduler.update_from_output(
    scheduler_output, model_output
)
```

`_process_aborts_queue()`：

```python
if not self.aborts_queue.empty():
    request_ids = []
    while not self.aborts_queue.empty():
        ids = self.aborts_queue.get_nowait()
        request_ids.extend((ids,) if isinstance(ids, str) else ids)
    # More efficient to abort all as a single batch.
    self.abort_requests(request_ids)
```

作用是：

```text
如果请求在模型执行期间被取消，
EngineCore 会先把 abort 应用到 Scheduler，
再处理 Worker 输出，避免继续给已取消请求 append token。
```

---

## 8. stop string 触发的内部 abort

除了用户主动 abort，还有一种由输出处理触发的 abort。

当 `OutputProcessor` detokenize 后发现 stop string，但 EngineCore 还没 finished：

```text
OutputProcessor.process_outputs()
  → reqs_to_abort.append(req_id)
```

同步 `LLMEngine.step()` 会：

```python
self.engine_core.abort_requests(processed_outputs.reqs_to_abort)
```

异步 output handler 会：

```python
if processed_outputs.reqs_to_abort:
    await engine_core.abort_requests_async(
        processed_outputs.reqs_to_abort
    )
```

这条路径说明：

```text
输出层也可能产生控制信号，反向通知 EngineCore 停止请求。
```

---

## 9. notify_kv_transfer_request_rejected 特殊 abort_immediately 路径

异步 Engine 有一个特殊控制入口：

```python
async def notify_kv_transfer_request_rejected(
    self,
    request_id: str,
    kv_transfer_params: dict[str, Any],
    *,
    data_parallel_rank: int | None = None,
) -> None:
```

它会构造一个 `abort_immediately=True` 的 `EngineCoreRequest`：

```python
request = EngineCoreRequest(
    request_id=request_id,
    prompt_token_ids=[0],
    mm_features=None,
    sampling_params=SamplingParams(
        max_tokens=1,
        extra_args={"kv_transfer_params": dict(kv_transfer_params)},
        watermarking=False,
    ),
    pooling_params=None,
    arrival_time=time.time(),
    lora_request=None,
    cache_salt=None,
    data_parallel_rank=data_parallel_rank,
    abort_immediately=True,
)
await self.engine_core.add_request_async(request)
```

注释说明：

```python
"""Submit a pre-aborted request so the connector's request_finished
hook runs to free any pre-admission KV-transfer resources (e.g. NIXL
prefill blocks pinned on the P node)."""
```

EngineCore.add_request() 中看到 `abort_immediately` 会立即 abort：

```python
self.scheduler.add_request(request)
if request.abort_immediately:
    # Immediately abort so the connector's request_finished hook runs
    # to free any pre-admission KV-transfer resources.
    self.abort_requests([request.request_id])
```

这类请求目的不是生成，而是：

```text
走标准 request_finished / connector cleanup 路径，
释放预接纳阶段占用的 KV transfer 资源。
```

---

## 10. profile 如何接入

### 10.1 同步 LLMEngine

同步 profile 入口：

```python
def start_profile(self, profile_prefix: str | None = None, *, ...):
    if self._profile_session_active:
        raise ProfilerAlreadyActiveError()
    ...
    self.engine_core.profile(
        True,
        profile_prefix,
        delay_iterations,
        max_iterations,
        profiler_kwargs=profiler_kwargs,
    )

def stop_profile(self):
    self.engine_core.profile(False)
    self._profile_session_active = False
```

### 10.2 异步 AsyncLLM

异步 profile 同时可能启动 EngineCore profile 和外层 profiler：

```python
async def start_profile(self, profile_prefix: str | None = None, *, ...) -> None:
    async with self._profile_lock:
        ...
        await self.engine_core.profile_async(
            True,
            profile_prefix,
            delay_iterations,
            max_iterations,
            profiler_kwargs=profiler_kwargs,
        )
        if self.profiler is not None:
            ...
            await asyncio.to_thread(self.profiler.start)
```

停止类似：

```python
async def stop_profile(self) -> None:
    async with self._profile_lock:
        coros = [self.engine_core.profile_async(False)]
        if self.profiler is not None:
            coros.append(asyncio.to_thread(self.profiler.stop))
        await asyncio.gather(*coros)
        self._profile_session_active = False
```

### 10.3 EngineCore.profile

EngineCore 内部只是转给 model executor：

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

所以 profile 链路是：

```text
LLMEngine.start_profile()
  → EngineCoreClient.profile()
  → EngineCore.profile()
  → model_executor.profile(True)
```

异步路径则多一层 `await profile_async()` 和可选外层 profiler。

---

## 11. reset_mm_cache 如何接入

同步路径：

```python
def reset_mm_cache(self):
    self.renderer._join_mm_warmup()
    self.renderer.clear_mm_cache()
    self.engine_core.reset_mm_cache()
```

异步路径：

```python
async def reset_mm_cache(self) -> None:
    self.renderer._join_mm_warmup()
    await self.renderer.clear_mm_cache_async()
    await self.engine_core.reset_mm_cache_async()
```

EngineCore 内部：

```python
def reset_mm_cache(self):
    if self.scheduler.has_unfinished_requests():
        logger.warning(...)

    # The cache either exists in EngineCore or WorkerWrapperBase
    if self.mm_receiver_cache is not None:
        self.mm_receiver_cache.clear_cache()

    self.model_executor.reset_mm_cache()
```

含义：

```text
外层 renderer 清理前端多模态 processor cache；
EngineCore 清理 receiver cache；
model_executor 清理 Worker / ModelRunner 侧 mm cache。
```

如果仍有未完成请求，会警告可能导致内部 cache 不同步。

---

## 12. reset_prefix_cache 如何接入

同步路径：

```python
def reset_prefix_cache(
    self, reset_running_requests: bool = False, reset_connector: bool = False
) -> bool:
    return self.engine_core.reset_prefix_cache(
        reset_running_requests, reset_connector
    )
```

异步路径：

```python
async def reset_prefix_cache(
    self, reset_running_requests: bool = False, reset_connector: bool = False
) -> bool:
    return await self.engine_core.reset_prefix_cache_async(
        reset_running_requests, reset_connector
    )
```

EngineCore 内部：

```python
def reset_prefix_cache(
    self, reset_running_requests: bool = False, reset_connector: bool = False
) -> bool:
    return self.scheduler.reset_prefix_cache(
        reset_running_requests, reset_connector
    )
```

所以 prefix cache reset 主要由 Scheduler / KV cache manager 处理。

参数含义可以概括为：

```text
reset_running_requests：
  是否影响正在运行中的请求。

reset_connector：
  是否同时重置外部 KV connector 相关状态。
```

---

## 13. reset_encoder_cache 如何接入

同步路径：

```python
def reset_encoder_cache(self) -> None:
    """Reset the encoder cache to invalidate all cached encoder outputs.

    This should be called when model weights are updated to ensure
    stale vision embeddings computed with old weights are not reused.
    """
    self.engine_core.reset_encoder_cache()
```

异步路径：

```python
async def reset_encoder_cache(self) -> None:
    await self.engine_core.reset_encoder_cache_async()
```

EngineCore 内部：

```python
def reset_encoder_cache(self) -> None:
    if self.scheduler.has_unfinished_requests():
        logger.warning(...)

    # Reset the scheduler's encoder cache manager (logical state)
    self.scheduler.reset_encoder_cache()
    # Reset the GPU model runner's encoder cache (physical storage)
    self.model_executor.reset_encoder_cache()
```

含义：

```text
scheduler.reset_encoder_cache()：
  清理逻辑 encoder cache 管理状态。

model_executor.reset_encoder_cache()：
  清理 GPU ModelRunner 侧物理 encoder cache。
```

---

## 14. _reset_caches：pause / sleep 中的组合重置

EngineCore 内部有组合重置方法：

```python
def _reset_caches(
    self,
    reset_running_requests: bool = True,
    reset_connector: bool = True,
    reset_mm_cache: bool = True,
) -> None:
    if not self.reset_prefix_cache(
        reset_running_requests=reset_running_requests,
        reset_connector=reset_connector,
    ):
        raise RuntimeError("Failed to reset the KV connector cache.")
    if reset_mm_cache:
        self.reset_mm_cache()
    self.reset_encoder_cache()
```

注释说明：

```text
reset_connector=True 时，外部 connector 会随本地 cache 一起清理，
符合 pause_generation(clear_cache=True) 的语义。
```

这个方法主要由 `_finish_pause()`（pause / sleep 相关路径）使用；`reset_mm_cache=False` 时用于保留多模态 processor cache 的场景（例如 `keep` 模式）。

---

## 15. pause_generation / pause_scheduler 如何接入

`pause_generation()` 是异步外层 API，`pause_scheduler()` 是 EngineCore 内部执行点。

### 15.1 AsyncLLM.pause_generation()

```python
async def pause_generation(
    self,
    *,
    mode: PauseMode = "abort",
    clear_cache: bool = True,
) -> None:
```

注释说明三种 mode：

```text
abort：立即 abort 所有 in-flight requests。
wait：等待 in-flight requests 完成。
keep：冻结队列中的请求，resume 后继续。
```

外层逻辑：

```python
if clear_cache and mode != "keep":
    await self.renderer.clear_mm_cache_async()
await self.engine_core.pause_generation_async(
    mode=mode, clear_cache=clear_cache
)
await asyncio.sleep(0.02)
```

### 15.2 EngineCore.pause_scheduler() 同进程版本

基础 EngineCore 中：

```python
def pause_scheduler(
    self,
    mode: PauseMode = "abort",
    clear_cache: bool = True,
    reset_connector: bool = True,
    reset_mm_cache: bool = True,
) -> Future | None:
```

同进程版本不支持 wait：

```python
if mode == "wait":
    raise ValueError("'wait' mode can't be used in inproc-engine mode")
```

abort 模式会结束所有请求：

```python
if mode == "abort":
    self.scheduler.finish_requests(None, RequestStatus.FINISHED_ABORTED)
```

然后设置 pause state：

```python
pause_state = PauseState.PAUSED_ALL if mode == "keep" else PauseState.PAUSED_NEW
self.scheduler.set_pause_state(pause_state)
if clear_cache and not reset_connector:
    while self.scheduler.has_requests() or self.batch_queue:
        _, model_executed = self.step_fn()
        self.post_step(model_executed)
        if not model_executed:
            time.sleep(0.001)
self._finish_pause(clear_cache, reset_connector, reset_mm_cache)

return None
```

`_finish_pause()` 负责：同步设备、按需 `_reset_caches()`、标记 KV cache reclaimable、刷新 aux output，并在 checkpoint 准备流程中调用 `checkpoint_resources.prepare()`。

### 15.3 EngineCoreProc.pause_scheduler() 多进程版本

多进程 `EngineCoreProc` 覆盖了 `pause_scheduler()`，支持 wait / 异步完成：

```python
def pause_scheduler(
    self,
    mode: PauseMode = "abort",
    clear_cache: bool = True,
    reset_connector: bool = True,
    reset_mm_cache: bool = True,
) -> Future | None:
```

注释概括：

```text
abort：先 finish_requests(None, FINISHED_ABORTED) 并发送 abort outputs，随后设置 PAUSED_NEW，再根据 _pause_complete() 决定立即清 cache 或注册 idle callback；
wait：设置 PAUSED_NEW，继续 step，让 in-flight 请求 drain；
keep：设置 PAUSED_ALL，冻结请求，等 output queue 空。
```

abort 模式会发送 abort outputs：

```python
if mode == "abort":
    aborted_reqs = self.scheduler.finish_requests(
        None, RequestStatus.FINISHED_ABORTED
    )
    self._send_abort_outputs(aborted_reqs)
```

如果当前已经 pause complete，则可立即 reset cache 并返回：

```python
if self._pause_complete():
    self._finish_pause(clear_cache, reset_connector, reset_mm_cache)
    return None
```

否则注册 idle callback，等 EngineCore 空闲后再清 cache、resolve Future：

```python
future = Future[Any]()
self._idle_state_callbacks.append(partial(engine_idle_callback, future=future))
return future
```

`EngineCoreProc.pause_generation()` 在 `pause_scheduler()` 之上增加 `reject_new_requests` 策略：`abort` / `wait` 期间拒绝新请求，`keep` 仍然接收；`resume_scheduler()` 会把 `reject_new_requests` 复位。

---

## 16. pause_state 的语义

`pause_scheduler()` 最终设置 Scheduler 的 pause state：

```python
pause_state = PauseState.PAUSED_ALL if mode == "keep" else PauseState.PAUSED_NEW
self.scheduler.set_pause_state(pause_state)
```

可以理解为：

| mode | pause_state | 行为 |
|---|---|---|
| `abort` | `PAUSED_NEW` | 不接纳新调度，abort 已有请求 |
| `wait` | `PAUSED_NEW` | 不接纳新请求调度，但允许已有请求 drain |
| `keep` | `PAUSED_ALL` | 所有请求冻结，resume 后继续 |

其中：

```text
PAUSED_NEW：
  running 可继续推进，waiting 不再进入 running。

PAUSED_ALL：
  Scheduler 不继续调度请求。
```

---

## 17. resume_generation / resume_scheduler 如何接入

异步外层恢复：

```python
async def resume_generation(self) -> None:
    """Resume generation after :meth:`pause_generation`."""
    await self.engine_core.resume_scheduler_async()
```

EngineCore 恢复：

```python
def resume_scheduler(self) -> None:
    """Resume the scheduler and flush any requests queued while paused."""
    if not self._checkpoint_state.is_restored:
        raise RuntimeError(
            f"Cannot resume scheduling while the checkpoint state is "
            f"{self._checkpoint_state}"
        )
    self._set_kv_cache_reclaimable(False)
    self.scheduler.set_pause_state(PauseState.UNPAUSED)
    if self._checkpoint_state == CheckpointState.RESTORING:
        self._checkpoint_state = CheckpointState.RUNNING
```

查询 pause：

```python
def is_scheduler_paused(self) -> bool:
    """Return whether the scheduler is in any pause state."""
    return self.scheduler.pause_state != PauseState.UNPAUSED
```

DP 场景下 `DPEngineCoreProc.resume_scheduler()` 还会检查 `pending_pause` / `ignore_start_dp_wave`，并通过 `ParallelConfig.has_unfinished_dp()` 做一次 DP 同步。

---

## 18. sleep 如何接入

sleep 是更强的资源控制接口，它先 pause scheduler，再按 level 处理 GPU 资源。

### 18.1 外层 sleep

同步：

```python
def sleep(
    self, level: int = 1, mode: PauseMode = "abort", reset_connector: bool = True
):
    if level >= 1:
        self.renderer.clear_mm_cache()
    self.engine_core.sleep(level, mode, reset_connector)

    if self.logger_manager is not None:
        self.logger_manager.record_sleep_state(1, level)
```

异步：

```python
async def sleep(
    self, level: int = 1, mode: PauseMode = "abort", reset_connector: bool = True
) -> None:
    if level >= 1:
        await self.renderer.clear_mm_cache_async()
    await self.engine_core.sleep_async(level, mode, reset_connector)

    if self.logger_manager is not None:
        self.logger_manager.record_sleep_state(1, level)
```

### 18.2 EngineCore.sleep()

EngineCore sleep 入口：

```python
def sleep(
    self,
    level: int = 1,
    mode: PauseMode = "abort",
    reset_connector: bool = True,
) -> None | Future:
    """Put the engine to sleep at the specified level.
```

注释说明 level：

```text
Level 0：只暂停 scheduling，不改变 GPU memory。
Level 1：offload model weights 到 CPU，丢弃 KV cache。
Level 2：丢弃 model parameters 和 KV cache。
```

核心流程：

```python
if self._checkpoint_state != CheckpointState.RUNNING:
    raise RuntimeError(
        f"Cannot sleep while the checkpoint state is {self._checkpoint_state}"
    )
# Pause scheduler before sleeping.
clear_prefix_cache = level >= 1
pause_future = self.pause_scheduler(
    mode=mode,
    clear_cache=clear_prefix_cache,
    reset_connector=reset_connector,
)
if level < 1:
    return pause_future

# Level 1+: Delegate to executor for GPU memory management
model_executor = self.model_executor
if pause_future is None:
    model_executor.sleep(level)
    return None
```

如果 pause 需要异步等待，则 callback 中执行 executor sleep：

```python
def pause_complete(f: Future):
    try:
        f.result()  # propagate any exception
        future.set_result(model_executor.sleep(level))
    except Exception as e:
        future.set_exception(e)
...
pause_future.add_done_callback(pause_complete)
return future
```

因此 sleep 的关键公式是：

```text
sleep(level)
  → pause_scheduler(mode, clear_cache=(level >= 1))
  → level 0: 只暂停调度
  → level >= 1: model_executor.sleep(level)
```

---

## 19. wake_up 如何接入

外层同步：

```python
def wake_up(self, tags: list[str] | None = None) -> bool:
    fully_awake = self.engine_core.wake_up(tags)
    if self.logger_manager is not None and fully_awake:
        self.logger_manager.record_sleep_state(0, 0)
    return fully_awake
```

外层异步：

```python
async def wake_up(self, tags: list[str] | None = None) -> bool:
    fully_awake = await self.engine_core.wake_up_async(tags)
    if self.logger_manager is not None and fully_awake:
        self.logger_manager.record_sleep_state(0, 0)
    return fully_awake
```

EngineCore 内部：

```python
def wake_up(self, tags: list[str] | None = None) -> bool:
    """Wake up the engine from sleep.

    Args:
        tags: Tags to wake up. Use ["scheduling"] for level 0 wake up.

    Returns:
        Whether all executor memory is resident again (fully awake).
    """
    if not self._checkpoint_state.is_restored:
        raise RuntimeError(
            f"Cannot wake up while the checkpoint state is {self._checkpoint_state}"
        )
    if tags is not None and "scheduling" in tags:
        # Remove "scheduling" from tags if there are other tags to process.
        tags = [t for t in tags if t != "scheduling"]

    if tags is None or tags:
        self.model_executor.wake_up(tags)
        if tags is None or "kv_cache" in tags:
            # Peers must load the re-registered KV cache.
            self._set_kv_connector_handshake_metadata()

    # Partial wakes intentionally keep the remaining allocations asleep.
    # Resume scheduling only once all executor memory is resident again.
    fully_awake = not self.model_executor.is_sleeping
    if fully_awake:
        self.resume_scheduler()
    return fully_awake
```

含义：

```text
如果 tags 包含 scheduling，会先从 tags 中移除；
如果 tags is None 或仍有其它资源 tag，则唤醒 model_executor 对应资源；
只有 model_executor 不再 sleeping 时才 resume_scheduler()。
```

因此 `tags=["scheduling"]` 适合 level 0 的只恢复调度；level 1 / 2 的 partial wake 如果 executor 仍处于 sleeping 状态，Scheduler 仍保持 paused。

`is_sleeping()`：

```python
def is_sleeping(self) -> bool:
    """Check if engine is sleeping at any level."""
    return self.is_scheduler_paused() or self.model_executor.is_sleeping
```

---

## 20. control API 在 EngineCoreClient 中如何转发

### 20.1 InprocClient：直接调用 EngineCore

```python
def profile(self, is_start: bool = True, profile_prefix: str | None = None, ...) -> None:
    self.engine_core.profile(...)

def reset_mm_cache(self) -> None:
    self.engine_core.reset_mm_cache()

def sleep(
    self, level: int = 1, mode: PauseMode = "abort", reset_connector: bool = True
) -> None:
    if mode == "wait":
        raise ValueError("'wait' pause mode is not supported in inproc-engine mode")
    result = self.engine_core.sleep(level, mode, reset_connector)
    assert result is None
```

同进程模式下所有控制方法基本都是直接函数调用。

### 20.2 SyncMPClient：UTILITY 消息

同步 MP 通过 `call_utility()`：

```python
def call_utility(self, method: str, *args) -> Any:
    call_id = uuid.uuid1().int >> 64
    future: Future[Any] = Future()
    self.utility_results[call_id] = future
    self._send_input(EngineCoreRequestType.UTILITY, (0, call_id, method, args))

    return future.result()
```

例如：

```python
def profile(...):
    self.call_utility("profile", is_start, profile_prefix, ...)

def reset_prefix_cache(...):
    return self.call_utility("reset_prefix_cache", reset_running_requests, reset_connector)

def sleep(...):
    self.call_utility("sleep", level, mode, reset_connector)
```

### 20.3 AsyncMPClient：异步 UTILITY 消息

异步 utility：

```python
async def _call_utility_async(
    self, method: str, *args, engine: EngineIdentity
) -> Any:
    call_id = uuid.uuid1().int >> 64
    future = asyncio.get_running_loop().create_future()
    self.utility_results[call_id] = future
    message = (
        EngineCoreRequestType.UTILITY.value,
        *self.encoder.encode((self.client_index, call_id, method, args)),
    )
    await self._send_input_message(message, engine)
    self._ensure_output_queue_task()
    return await future
```

对应控制方法：

```python
async def pause_scheduler_async(...):
    await self.call_utility_async("pause_scheduler", mode, clear_cache)

async def pause_generation_async(...):
    await self.call_utility_async("pause_generation", mode, clear_cache)

async def resume_scheduler_async(self) -> None:
    await self.call_utility_async("resume_scheduler")

async def sleep_async(...):
    await self.call_utility_async("sleep", level, mode, reset_connector)
```

所以 MP 控制接口统一模式是：

```text
frontend method
  → UTILITY(client_idx, call_id, method_name, args)
  → EngineCoreProc._handle_client_request(UTILITY)
  → getattr(self, method_name)(*converted_args)
  → _invoke_utility_method()
      → 普通结果：UtilityOutput(call_id, result)
      → Future 结果：注册 callback，完成后再发 UtilityOutput
  → frontend Future.set_result()
```

DP load-balancing 场景下，`DPLBAsyncMPClient.call_utility_async()` 会向所有 `core_engines` 并发发送 utility call，并只返回第一个结果；`is_scheduler_paused_async` / `is_sleeping_async` 这类查询走 `call_utility_consensus_async`，要求所有 engine 结果一致。

---

## 21. LoRA 和 collective_rpc 如何接入

LoRA 控制接口外层只是转发。

同步：

```python
def add_lora(self, lora_request: LoRARequest) -> bool:
    self._register_lora(lora_request)
    return self.engine_core.add_lora(lora_request)

def remove_lora(self, lora_id: int) -> bool:
    removed = self.engine_core.remove_lora(lora_id)
    if removed:
        self._lora_adapters.pop(lora_id, None)
    return removed

def list_loras(self) -> set[int]:
    return self.engine_core.list_loras()

def pin_lora(self, lora_id: int) -> bool:
    return self.engine_core.pin_lora(lora_id)
```

异步：

```python
async def add_lora(self, lora_request: LoRARequest) -> bool:
    return await self.engine_core.add_lora_async(lora_request)
```

EngineCore 内部转给 model executor：

```python
def add_lora(self, lora_request: LoRARequest) -> bool:
    return self.model_executor.add_lora(lora_request)

def remove_lora(self, lora_id: int) -> bool:
    return self.model_executor.remove_lora(lora_id)

def list_loras(self) -> set[int]:
    return self.model_executor.list_loras()

def pin_lora(self, lora_id: int) -> bool:
    return self.model_executor.pin_lora(lora_id)
```

collective_rpc 也类似：

```python
def collective_rpc(...):
    return self.model_executor.collective_rpc(method, timeout, args, kwargs)
```

同步 `LLMEngine.apply_model()` 只是 `collective_rpc("apply_model", args=(func,))` 的封装：

```python
def apply_model(self, func: Callable[[nn.Module], _R]) -> list[_R]:
    return self.collective_rpc("apply_model", args=(func,))
```

所以这类控制接口的最终执行者是 `model_executor`。

---

## 22. get_supported_tasks 和缓存

同步 `LLMEngine`：

```python
def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
    if not hasattr(self, "_supported_tasks"):
        # Cache the result
        self._supported_tasks = self.engine_core.get_supported_tasks()

    return self._supported_tasks
```

异步 `AsyncLLM`：

```python
async def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
    if not hasattr(self, "_supported_tasks"):
        # Cache the result
        self._supported_tasks = await self.engine_core.get_supported_tasks_async()

    return self._supported_tasks
```

这说明 supported tasks 是从 EngineCore 查询后缓存在外层 Engine 的。

---

## 23. has_unfinished_requests 和 DP dummy batch

同步 `LLMEngine.has_unfinished_requests()`：

```python
has_unfinished = self.output_processor.has_unfinished_requests()
if self.dp_group is None:
    return has_unfinished or self.engine_core.dp_engines_running()
return self.has_unfinished_requests_dp(has_unfinished)
```

DP 场景：

```python
aggregated_has_unfinished = ParallelConfig.has_unfinished_dp(
    self.dp_group, has_unfinished
)
if not has_unfinished and aggregated_has_unfinished:
    self.should_execute_dummy_batch = True
return aggregated_has_unfinished
```

这说明：

```text
本地没有 unfinished 请求，但 DP 全局仍有其它 rank 未完成时，
当前 rank 可能需要执行 dummy batch 来维持 collective / DP 同步。
```

对应 `LLMEngine.step()` 开头：

```python
if self.should_execute_dummy_batch:
    self.should_execute_dummy_batch = False
    self.engine_core.execute_dummy_batch()
    return []
```

---

## 24. shutdown 如何接入：AsyncLLM 外层

`AsyncLLM` 有显式 shutdown：

```python
def shutdown(self, timeout: float | None = None) -> None:
    """Shutdown, cleaning up the background proc and IPC."""
    shutdown_prometheus()

    if renderer := getattr(self, "renderer", None):
        renderer.shutdown()

    if engine_core := getattr(self, "engine_core", None):
        engine_core.shutdown(timeout=timeout)

    handler = getattr(self, "output_handler", None)
    if handler is not None:
        cancel_task_threadsafe(handler)
```

析构时也会调用：

```python
def __del__(self):
    self.shutdown()
```

因此 AsyncLLM shutdown 会处理：

```text
Prometheus shutdown；
renderer shutdown；
EngineCoreClient shutdown；
output_handler task cancel。
```

---

## 25. shutdown 如何接入：EngineCoreClient

### 25.1 InprocClient.shutdown()

同进程：

```python
def shutdown(self, timeout: float | None = None) -> None:
    if self._finalizer.detach() is not None:
        self.engine_core.shutdown()
```

`_finalizer` 是 `weakref.finalize(self, self.engine_core.shutdown)`，避免对象仍可达时漏掉 executor 释放。

### 25.2 MPClient.shutdown()

多进程：

```python
def shutdown(self, timeout: float | None = None) -> None:
    """Shutdown engine manager under timeout and clean up resources."""
    if self._finalizer.detach() is not None:
        self.resources.stop_requested = not self.resources.engine_dead
        ...
        if self.resources.engine_manager is not None:
            self.resources.engine_manager.shutdown(timeout=timeout)
        self.resources()
```

`BackgroundResources.__call__()` 会：

```text
engine_dead = True；
shutdown engine_manager；
shutdown coordinator；
关闭 socket；
取消 async output / stats tasks；
同步模式下通知 output thread 退出。
```

所以多进程 shutdown 不只是关闭 EngineCore，还要关闭：

```text
后台进程 / actor；
ZMQ input / output sockets；
output queue task / thread；
DP coordinator；
stats update socket/task。
```

---

## 26. shutdown 如何接入：EngineCore 内部

EngineCore 内部 shutdown：

```python
def shutdown(self):
    logger.debug_once("[shutdown] EngineCore: tearing down local resources")
    self.structured_output_manager.clear_backend()
    if self.model_executor:
        self.model_executor.shutdown()
    if self.scheduler:
        self.scheduler.shutdown()

    # Undo the gc.freeze() from __init__ ...
    gc.unfreeze()
    # Tear down distributed state initialized in this EngineCore process ...
    cleanup_dist_env_and_memory()
    logger.debug_once("[shutdown] EngineCore: local resource teardown complete")
```

它释放：

```text
structured output backend；
model_executor / worker 资源；
Scheduler 资源；
startup 阶段 freeze 的 GC 对象；
distributed process group / GPU memory cache 等环境资源。
```

DP EngineCoreProc 还会额外销毁 DP group：

```python
def shutdown(self):
    super().shutdown()
    if dp_group := getattr(self, "dp_group", None):
        stateless_destroy_torch_distributed_process_group(dp_group)
```

---

## 27. EngineCoreProc 的 shutdown 状态机

后台 `EngineCoreProc` 有 shutdown 状态：

```python
class EngineShutdownState(IntEnum):
    RUNNING = 0
    REQUESTED = 1
    SHUTTING_DOWN = 2
```

busy loop 中 `_handle_shutdown()` 会根据状态处理：

```text
RUNNING：继续运行；
REQUESTED：根据 shutdown_timeout 选择 abort 或 drain 模式；
SHUTTING_DOWN：等 has_work() 为 False 后退出。
```

在 shutdown timeout 为 0 时，会 abort 所有 in-flight 请求：

```python
aborted_reqs = self.scheduler.finish_requests(
    None, RequestStatus.FINISHED_ABORTED
)
self._send_abort_outputs(aborted_reqs)
```

当没有 work 时退出：

```python
if not self.has_work():
    logger.info(
        "[shutdown] EngineCore: request processing complete; "
        "starting resource teardown"
    )
    return False
```

这说明后台进程 shutdown 不是简单 kill，而是可以：

```text
abort in-flight；
或 drain in-flight；
等待 output / cleanup 完成；
再释放资源。
```

---

## 28. 异常和 health 状态如何传播

多进程 client 用 `engine_dead` 标记后台死亡。

`BackgroundResources.validate_alive()`：

```python
def validate_alive(self, frames: Sequence[zmq.Frame]):
    if len(frames) == 1 and (frames[0].buffer == EngineCoreProc.ENGINE_CORE_DEAD):
        self.engine_dead = True
        raise EngineDeadError()
```

发送前检查：

```python
def ensure_alive(self):
    if self.resources.engine_dead:
        raise EngineDeadError()
```

AsyncLLM health：

```python
async def check_health(self) -> None:
    logger.debug("Called check_health.")
    if get_elastic_ep_rank_retired():
        return
    if self.errored:
        raise self.dead_error
```

`errored` 判定：

```python
return self.engine_core.resources.engine_dead or not self.is_running
```

所以异常传播是：

```text
EngineCoreProc dead / output task failed
  → EngineCoreClient.resources.engine_dead 或 output handler done
  → AsyncLLM.errored
  → check_health() 抛 EngineDeadError
```

---

## 29. scale_elastic_ep 控制入口

异步 Engine 还支持 elastic EP scaling。

外层入口：

```python
async def scale_elastic_ep(
    self, new_data_parallel_size: int, drain_timeout: int = 300
):
    """Scale the elastic EP data parallel size."""
    async with self._elastic_ep_lock:
        await self._scale_elastic_ep(new_data_parallel_size, drain_timeout)
```

如果新旧 DP size 相同，会直接跳过；如果是 scale up 且启用了 `log_stats`，会先重建 `StatLoggerManager`、更新 `_logger_ref` 并记录 engine initialized；然后进入 prepare → drain → commit 流程：

```python
await self.engine_core.prepare_elastic_ep(new_data_parallel_size)

set_scaling_elastic_ep(True)
if envs.VLLM_ELASTIC_EP_DRAIN_REQUESTS:
    await self._drain_requests_for_elastic_ep(drain_timeout)
...
commit_succeeded = False
try:
    await self.engine_core.commit_elastic_ep()
    parallel_config.data_parallel_size = new_data_parallel_size
    commit_succeeded = True
    ...
finally:
    ...
    if commit_succeeded:
        set_scaling_elastic_ep(False)
```

`DPLBAsyncMPClient` 负责真正扩缩 engine cores：

```python
async def prepare_elastic_ep(self, new_data_parallel_size: int) -> None:
    ...

async def commit_elastic_ep(self) -> None:
    ...
```

这类接口属于多进程 / DP 高级生命周期控制。

---

## 30. 完整流程图：abort

```text
用户调用 abort
  │
  ├─ LLMEngine.abort_request() / AsyncLLM.abort()
  │    ├─ OutputProcessor.abort_requests()
  │    │    ├─ external id → internal ids
  │    │    ├─ parent id → child ids
  │    │    ├─ 清理 RequestState
  │    │    └─ async queue 放 abort output（如有）
  │    │
  │    └─ EngineCoreClient.abort_requests(_async)
  │         ├─ InprocClient: EngineCore.abort_requests()
  │         └─ MPClient: ZMQ ABORT → EngineCoreProc
  │
  └─ EngineCore.abort_requests()
       └─ Scheduler.finish_requests(..., FINISHED_ABORTED)
```

---

## 31. 完整流程图：pause / sleep / wake

```text
AsyncLLM.pause_generation(mode, clear_cache)
  ├─ renderer.clear_mm_cache_async()  # clear_cache and mode != "keep"
  └─ EngineCoreClient.pause_generation_async()
       └─ UTILITY pause_generation(mode, clear_cache)
            └─ EngineCoreProc.pause_scheduler()
                 ├─ mode=abort: Scheduler.finish_requests(..., ABORTED)
                 ├─ set_pause_state(PAUSED_NEW / PAUSED_ALL)
                 ├─ wait/drain if needed
                 └─ clear caches when complete
```

```text
sleep(level, mode)
  ├─ 外层 level >= 1: renderer.clear_mm_cache()
  └─ EngineCore.sleep(level, mode)
       ├─ pause_scheduler(mode, clear_cache=(level >= 1))
       ├─ level 0: only pause scheduling
       └─ level >= 1: model_executor.sleep(level)
```

```text
wake_up(tags)
  └─ EngineCore.wake_up(tags)
       ├─ model_executor.wake_up(tags)  # if needed
       └─ if not model_executor.is_sleeping:
            └─ resume_scheduler()
                 └─ Scheduler.pause_state = UNPAUSED
```

---

## 32. 完整流程图：profile / reset / LoRA

```text
profile
  → LLMEngine.start_profile() / AsyncLLM.start_profile()
  → EngineCoreClient.profile(_async)
  → EngineCore.profile()
  → model_executor.profile()
```

```text
reset_mm_cache
  → outer renderer.clear_mm_cache()
  → EngineCore.reset_mm_cache()
       ├─ mm_receiver_cache.clear_cache()
       └─ model_executor.reset_mm_cache()
```

```text
reset_prefix_cache
  → EngineCore.reset_prefix_cache()
  → Scheduler.reset_prefix_cache()
```

```text
reset_encoder_cache
  → EngineCore.reset_encoder_cache()
       ├─ Scheduler.reset_encoder_cache()
       └─ model_executor.reset_encoder_cache()
```

```text
LoRA
  → Engine.add_lora / remove_lora / list_loras / pin_lora
  → EngineCoreClient（Inproc 直接调用；MP 走 UTILITY；DPLBAsyncMPClient 会广播 utility）
  → EngineCore
  → model_executor
```

---

## 33. 完整流程图：shutdown

```text
AsyncLLM.shutdown(timeout)
  ├─ shutdown_prometheus()
  ├─ renderer.shutdown()
  ├─ EngineCoreClient.shutdown(timeout)
  │    ├─ InprocClient:
  │    │    └─ EngineCore.shutdown()
  │    │         ├─ structured_output_manager.clear_backend()
  │    │         ├─ model_executor.shutdown()
  │    │         ├─ scheduler.shutdown()
  │    │         ├─ gc.unfreeze()
  │    │         └─ cleanup_dist_env_and_memory()
  │    │
  │    └─ MPClient:
  │         ├─ engine_manager.shutdown(timeout)
  │         ├─ coordinator.shutdown()
  │         ├─ close sockets
  │         ├─ cancel output / stats tasks
  │         └─ mark engine_dead=True
  │
  └─ cancel output_handler task
```

后台 EngineCoreProc：

```text
shutdown requested
  → _handle_shutdown()
  → abort or drain in-flight requests
  → wait until not has_work()
  → EngineCore.shutdown()
  → send ENGINE_CORE_DEAD if needed
  → process exits
```

---

## 34. 容易疑惑的点

### 34.1 外层 Engine 是否直接操作 Scheduler？

通常不直接操作。

外层通过：

```text
EngineCoreClient
  → EngineCore
  → Scheduler
```

只有 OutputProcessor 会先处理外层请求状态，例如 abort。

### 34.2 abort 为什么要先经过 OutputProcessor？

因为用户传入的可能是 external request id，而 Scheduler 使用的是 internal request id。

OutputProcessor 负责：

```text
external id → internal ids；
parent id → child ids；
清理外层 RequestState；
异步路径生成 abort output。
```

### 34.3 pause 和 sleep 有什么区别？

```text
pause：
  控制 Scheduler 是否继续调度请求，可选择 abort / wait / keep。

sleep：
  先 pause，再根据 level 释放或 offload GPU 资源。
```

### 34.4 sleep level 0 和 level 1/2 的区别？

```text
level 0：
  只暂停 scheduling，不改变 GPU memory。

level 1：
  offload model weights 到 CPU，丢弃 KV cache。

level 2：
  丢弃 model parameters 和 KV cache。
```

### 34.5 为什么 inproc 不支持 wait pause mode？

基础 `EngineCore.pause_scheduler()` 中明确拒绝：

```python
if mode == "wait":
    raise ValueError("'wait' mode can't be used in inproc-engine mode")
```

多进程 `EngineCoreProc` 有 busy loop 和 idle callback，因此可以支持 wait / Future 完成。

### 34.6 reset cache 是否安全？

如果有 unfinished requests，`reset_mm_cache()` 和 `reset_encoder_cache()` 会警告，因为可能造成内部 cache 不同步。

所以这类接口更适合：

```text
调试；
模型权重更新后；
pause / drain 后；
确认没有 in-flight requests 时。
```

### 34.7 shutdown 是否等价于 abort？

不是。

shutdown 是进程 / executor / scheduler / socket / background task 生命周期清理。

它可能先 abort 或 drain 请求，但目标是释放整个 Engine 资源。

### 34.8 EngineCoreClient 的 utility 调用是什么？

多进程模式下，profile / reset / sleep / LoRA 等不是普通 Python 调用，而是：

```text
UTILITY(method_name, args)
  → EngineCoreProc._handle_client_request()
  → getattr(self, method_name)(*args)
  → UtilityOutput(call_id)
```

### 34.9 check_health 看什么？

AsyncLLM 的 health 看：

```text
engine_core.resources.engine_dead
或 output_handler 是否已经结束。
```

任何一个异常都会让 `check_health()` 抛 `EngineDeadError`；elastic EP 已退休的 rank 直接返回。

### 34.10 OutputProcessor 清理和 Scheduler 清理是一回事吗？

不是。

```text
OutputProcessor.abort_requests() / _finish_request()
  → 清理外层输出状态。

Scheduler.finish_requests() / _free_request()
  → 清理内部调度状态和 KV / encoder 资源。
```

abort / finish 路径通常要两边都处理。

---

## 35. 从“回答问题”的角度总结

如果要问：

```text
Engine 的 abort、profile、sleep、shutdown 如何接入？
```

可以回答：

```text
外层 LLMEngine / AsyncLLM 暴露控制类 API，但真正执行大多通过 EngineCoreClient 转发到 EngineCore。

abort 比较特殊，会先经过 OutputProcessor，把用户 external request id 转成内部 request id，并清理外层输出状态；然后再调用 EngineCore.abort_requests()，最终由 Scheduler.finish_requests(..., FINISHED_ABORTED) 修改内部请求状态。

profile、reset、LoRA、collective_rpc 等接口通常直接转发给 EngineCore，EngineCore 再转给 model_executor 或 Scheduler。

pause / sleep / wake_up 属于资源和调度控制：pause 设置 Scheduler pause_state；sleep 先 pause，再按 level 释放或 offload GPU 资源；wake_up 按 tags 唤醒 model_executor，并且只有 executor 不再 sleeping 时才恢复 Scheduler。

shutdown 则负责释放完整生命周期资源：AsyncLLM 关闭 renderer、EngineCoreClient 和 output_handler；EngineCoreClient 关闭后台进程、socket 和任务；EngineCore 关闭 structured output backend、model_executor、Scheduler 和 distributed / GPU 相关资源。
```

核心公式是：

```text
请求控制：
  Engine abort
    → OutputProcessor
    → EngineCoreClient
    → EngineCore
    → Scheduler

资源控制：
  Engine profile/reset/sleep/wake
    → EngineCoreClient
    → EngineCore
    → Scheduler / model_executor

生命周期：
  Engine shutdown
    → EngineCoreClient.shutdown
    → EngineCore.shutdown 或 EngineCoreProc shutdown
    → executor / scheduler / sockets / tasks cleanup
```

---

## 36. 最关键流程图

```text
控制入口总览

LLMEngine / AsyncLLM
  ├─ abort
  │    ├─ OutputProcessor.abort_requests()
  │    └─ EngineCoreClient.abort_requests(_async)
  │         └─ EngineCore.abort_requests()
  │              └─ Scheduler.finish_requests(..., FINISHED_ABORTED)
  │
  ├─ profile
  │    └─ EngineCoreClient.profile(_async)
  │         └─ EngineCore.profile()
  │              └─ model_executor.profile()
  │
  ├─ reset_mm_cache
  │    ├─ renderer.clear_mm_cache()
  │    └─ EngineCore.reset_mm_cache()
  │         ├─ mm_receiver_cache.clear_cache()
  │         └─ model_executor.reset_mm_cache()
  │
  ├─ reset_prefix_cache
  │    └─ EngineCore.reset_prefix_cache()
  │         └─ Scheduler.reset_prefix_cache()
  │
  ├─ reset_encoder_cache
  │    └─ EngineCore.reset_encoder_cache()
  │         ├─ Scheduler.reset_encoder_cache()
  │         └─ model_executor.reset_encoder_cache()
  │
  ├─ pause_generation / sleep
  │    └─ EngineCore.pause_scheduler() / sleep()
  │         ├─ Scheduler.set_pause_state(...)
  │         ├─ optional Scheduler.finish_requests(...)
  │         ├─ optional _reset_caches()
  │         └─ optional model_executor.sleep(level)
  │
  ├─ wake_up
  │    └─ EngineCore.wake_up()
  │         ├─ model_executor.wake_up(tags)
  │         └─ if not model_executor.is_sleeping:
  │              └─ Scheduler.set_pause_state(UNPAUSED)
  │
  └─ shutdown
       ├─ renderer.shutdown()
       ├─ EngineCoreClient.shutdown()
       │    ├─ Inproc: EngineCore.shutdown()
       │    └─ MP: engine_manager / sockets / tasks cleanup
       └─ output_handler cancel
```

---

## 37. 和其它文档的关系

`02_llm_engine_sync.md` 解释的是：

```text
同步 LLMEngine 如何接入请求和输出主路径。
```

本篇补充：

```text
主路径之外的控制接口如何进入 EngineCore / Scheduler / model_executor。
```

`06_engine_core_client_bridge.md` 解释的是：

```text
EngineCoreClient 如何屏蔽同进程、多进程、同步、异步差异。
```

本篇中的 profile / reset / sleep / LoRA 等控制接口在多进程下基本都依赖 `UTILITY` 消息机制。

`engine_core/02_request_entry.md` 解释的是：

```text
请求如何 add / abort 进入 EngineCore。
```

本篇展开 abort、pause、sleep、shutdown 等更完整生命周期控制。

`scheduler/01_request_states.md` 和 `scheduler/08_update_after_worker_output.md` 解释的是：

```text
Scheduler 中请求如何处在 waiting / kv_holding_waiting / async_kv_waiting / running / finished，
以及 Worker 输出回来后如何释放资源。
```

本篇中的 abort / pause / shutdown 最终都会影响这些 Scheduler 状态和资源释放路径。
