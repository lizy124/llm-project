# 07. EngineCoreOutputs 如何返回给上层？

源码位置：`vllm/v1/engine/core.py`、`vllm/v1/engine/__init__.py`

本问题关注：`Scheduler.update_from_output()` 产生的 `EngineCoreOutputs` 如何被 EngineCore 返回给上层 `LLMEngine` / `AsyncLLM`，以及它和最终用户可见的 `RequestOutput` 是什么关系。

---

## 1. 一句话回答

`EngineCoreOutputs` 是 EngineCore 一轮 `step()` 返回给外层 Engine 的内部输出。

它由 Scheduler 在 `update_from_output()` 中生成：

```text
Scheduler.update_from_output()
  → EngineCoreOutput          # 单个请求的一次增量输出
  → EngineCoreOutputs         # 某个 client 本轮的一组输出
  → dict[int, EngineCoreOutputs]
```

EngineCore 拿到它后，会在启用 iteration 明细时补上 iteration 记录，并统一写入 weight version，然后返回：

```python
engine_core_outputs = self.scheduler.update_from_output(
    scheduler_output, model_output
)
self._attach_iteration_details(engine_core_outputs, iteration_details)
self._attach_weight_version(engine_core_outputs)

return engine_core_outputs, scheduler_output.total_num_scheduled_tokens > 0
```

符号：`EngineCore.step()`、`EngineCore._attach_iteration_details()`、`EngineCore._attach_weight_version()`

一句话：

```text
EngineCoreOutputs 是 EngineCore 和外层 Engine 之间的内部输出协议；
它不是最终用户输出，
外层还要经过 OutputProcessor 才会变成 RequestOutput / PoolingRequestOutput。
```

---

## 2. EngineCoreOutput 和 EngineCoreOutputs 的关系

先区分两个对象：

```text
EngineCoreOutput：
  单个 request 在某一轮 step 中产生的一条增量输出。

EngineCoreOutputs：
  某个 client 在某一轮 step 中收到的一组 EngineCoreOutput，
  以及本轮 scheduler_stats / timestamp / finished_requests / wave 等附加信息。
```

### 2.1 EngineCoreOutput：单个请求输出

`EngineCoreOutput` 定义在 `vllm/v1/engine/__init__.py`：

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

    trace_headers: Mapping[str, str] | None = None

    prefill_stats: PrefillStats | None = None

    routed_experts: np.ndarray | None = None
    num_nans_in_logits: int = 0

    mm_cache_miss_hashes: list[str] | None = None
    new_sampling_mask: SamplingMaskLists | None = None
    spec_decode_metrics: RequestSpecDecodeMetrics | None = None
    prompt_token_id_logprobs: torch.Tensor | None = None
    error: RequestError | None = None
    watermarking: bool | None = None
    aux_objects: list[tuple[str, int, int]] | None = None
```

核心字段含义：

```text
request_id：
  这条输出属于哪个内部请求。

new_token_ids：
  本轮新增 token ids。

new_prompt_logprobs_tensors：
  prompt logprobs 张量。

pooling_output：
  pooling / embedding 类任务的输出。

finish_reason / stop_reason：
  请求是否结束，以及结束原因。

events：
  请求级事件，用于统计和观测。

kv_transfer_params：
  KV transfer 相关返回参数。

ec_transfer_params：
  EC transfer / encoder cache connector 相关返回参数。

trace_headers：
  tracing 相关 headers。

prefill_stats：
  prefill 阶段统计。

routed_experts：
  MoE routed experts 信息。

num_nans_in_logits：
  logits 中 NaN 数量，非 0 表示输出可能损坏。

mm_cache_miss_hashes：
  P0/P1 多模态接收缓存漂移缺失的 hash；非空表示可重试，
  前端会丢弃发送侧缓存并携带数据重发。

new_sampling_mask：
  sampling mask 相关输出，仅在对该请求返回 sampling mask 时携带。

spec_decode_metrics：
  单请求 spec-decode 接受情况，只挂在最终输出上。

prompt_token_id_logprobs：
  prompt token 级 logprobs，形状为 [num_scored_rows, num_token_ids]。

error：
  与 FinishReason.ERROR 一起发送的请求级错误对象。

watermarking：
  本请求是否被 sampler 打水印，配置了 watermark 时只在第一条输出上发送。

aux_objects：
  aux output connector 写出的对象清单。
```

需要特别注意两点：

```text
1) 新字段都追加在末尾，以保持 array_like 位置序列化的向后兼容。
2) 采样 logprobs 不在 EngineCoreOutput 上逐条携带，
   而是由 Scheduler 收集成 EngineCoreOutputs.packed_logprobs。
```

它还有一个便捷属性：

```python
@property
def finished(self) -> bool:
    return self.finish_reason is not None
```

也就是说：

```text
EngineCoreOutput.finished 为 True，表示这个请求在 EngineCore 层已经结束。
```

---

### 2.2 EngineCoreOutputs：一组请求输出

`EngineCoreOutputs` 同样定义在 `vllm/v1/engine/__init__.py`：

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

核心字段含义：

```text
engine_index：
  多 engine / DP 场景中标识输出来自哪个 engine。

outputs：
  本轮请求输出列表，每个元素是 EngineCoreOutput。

scheduler_stats：
  Scheduler 本轮统计信息。

timestamp：
  EngineCoreOutputs 创建时间，用于外层统计延迟。

utility_output：
  profile / reset / sleep / LoRA 等 utility 调用的返回。

finished_requests：
  一批已经结束的 request ids，用于多 engine / 多 client 生命周期追踪。

wave_complete / start_wave：
  DP wave 控制信息，由 DPEngineCoreProc 发往 coordinator。

weight_version：
  本轮使用的权重版本；EngineCore 在返回前统一写入。

packed_logprobs：
  本 client 所有输出的采样 logprobs，按输出顺序打包成一批；
  cu_num_generated_tokens 记录每个输出的起始行，slice_request(i) 取第 i 个输出的行。
```

如果创建时没有传 `timestamp`，会自动填当前 monotonic 时间：

```python
def __post_init__(self):
    if self.timestamp == 0.0:
        self.timestamp = time.monotonic()
```

可以理解为：

```text
EngineCoreOutput 是“请求级输出”；
EngineCoreOutputs 是“EngineCore 本轮返回给某个 client 的批量输出”。
```

---

## 3. EngineCoreOutputs 是谁生成的

`EngineCoreOutputs` 不是 EngineCore 自己手动拼出来的，而是 Scheduler 在 `update_from_output()` 中生成。

Scheduler 先按 `client_index` 收集单请求输出：

```python
outputs: dict[int, list[EngineCoreOutput]] = defaultdict(list)
logprob_rows: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
```

符号：`Scheduler.update_from_output()` 中的 `outputs` / `logprob_rows`

当某个请求本轮应该产生输出时，Scheduler 添加一条 `EngineCoreOutput`：

```python
client_outputs = outputs[request.client_index]
if num_logprob_positions is not None:
    logprob_rows[request.client_index].append(
        (len(client_outputs), req_index, num_logprob_positions)
    )
client_outputs.append(
    EngineCoreOutput(
        request_id=req_id,
        new_token_ids=new_token_ids,
        finish_reason=finish_reason,
        new_sampling_mask=new_sampling_mask,
        new_prompt_logprobs_tensors=prompt_logprobs_tensors,
        prompt_token_id_logprobs=prompt_token_id_logprobs,
        pooling_output=pooler_output,
        stop_reason=request.stop_reason,
        events=request.take_events(),
        prefill_stats=prefill_stats,
        spec_decode_metrics=(
            request.spec_decode_metrics
            if finish_reason is not None
            else None
        ),
        kv_transfer_params=kv_transfer_params,
        ec_transfer_params=ec_transfer_params,
        trace_headers=request.trace_headers,
        routed_experts=routed_experts,
        num_nans_in_logits=request.num_nans_in_logits,
        watermarking=watermarking,
        aux_objects=aux_objects,
    )
)
```

最后把每个 client 的输出列表包装成 `EngineCoreOutputs`：

```python
engine_core_outputs = {
    client_index: EngineCoreOutputs(outputs=outs)
    for client_index, outs in outputs.items()
}
```

再把采样 logprobs 按 client 打包到对应的 `EngineCoreOutputs` 上：

```python
for client_index, rows in logprob_rows.items():
    client_eco = engine_core_outputs[client_index]
    client_eco.packed_logprobs = logprobs.gather_requests(
        rows, len(client_eco.outputs)
    )
```

然后补两类附加信息：

```text
finished_requests：
  把自上次输出以来结束的 request ids 填到对应 client 的 EngineCoreOutputs；
  该 client 本轮没有其它输出时，也会单独创建一个只剩下 finished_requests 的对象。

scheduler_stats：
  make_stats() 有结果时，挂到本轮第一个 EngineCoreOutputs；
  本轮没有任何 request 输出时，则创建 engine index 0 的空对象来承载 stats。
```

所以返回给 EngineCore 的是：

```text
dict[int, EngineCoreOutputs]
```

其中：

```text
key：client_index
value：这个 client 本轮要收到的 EngineCoreOutputs
```

---

## 4. 为什么按 client_index 分组

`EngineCore.step()` 返回的是：

```python
tuple[dict[int, EngineCoreOutputs], bool]
```

为什么不是直接返回一个 `EngineCoreOutputs`？

因为 EngineCore 可能同时服务多个前端 client。

请求进入 EngineCore 时，`EngineCoreRequest` 带有 `client_index`，Scheduler 内部 Request 也保留这个信息。

在生成输出时，Scheduler 使用：

```python
client_outputs = outputs[request.client_index]
```

这样可以保证：

```text
client 0 的请求输出只回到 client 0；
client 1 的请求输出只回到 client 1；
多客户端共用 EngineCore 时，输出不会混淆。
```

### 4.1 InprocClient 只取 client 0

in-process 模式下，通常只有一个 client。

`InprocClient.get_output()` 会取 `outputs.get(0)`：

```python
def get_output(self) -> EngineCoreOutputs:
    outputs, model_executed = self.engine_core.step_fn()
    self.engine_core.post_step(model_executed=model_executed)
    # Read by LLMEngine.step() to keep the DP ranks' collectives aligned.
    self.last_step_model_executed = model_executed
    return outputs and outputs.get(0) or EngineCoreOutputs()
```

符号：`InprocClient.get_output()`、`InprocClient.last_step_model_executed`

也就是说：

```text
同步 inproc 场景只关心 client_index = 0 的输出。
```

如果没有输出，会返回一个空的 `EngineCoreOutputs()`。

### 4.2 MPClient 按 client socket 返回

多进程模式下，`EngineCoreProc._process_engine_step()` 会把 `(client_index, EngineCoreOutputs)` 放入 output queue：

```python
outputs, model_executed = self.step_fn()
for output in outputs.items() if outputs else ():
    self.output_queue.put_nowait(output)
self.post_step(model_executed)
```

输出线程 `EngineCoreProc.process_output_sockets()` 取出时，会设置 `engine_index`，再按 `client_index` 发送到对应 socket：

```python
client_index, outputs = output
outputs.engine_index = engine_index
...
tracker = self._send_msg_tracking_payload(
    sockets[client_index], buffers
)
```

其中 `_send_msg_tracking_payload()` 负责零拷贝发送 multipart，并返回第一帧的 `MessageTracker`，以便复用编码缓冲区。

所以多进程场景中，`client_index` 是路由输出的关键字段。

另外，`client_index == -1` 是发给 DP coordinator 的特殊分支，不走普通前端 client socket：

```python
if client_index == -1:
    assert coord_socket is not None
    coord_socket.send_multipart(encoder.encode(outputs))
    continue
```

DP 场景下 coordinator 会收到 `wave_complete` / `start_wave` 两类通知：前者表示当前 wave 已结束、引擎暂停；后者表示收到旧 wave 的请求、需要让其它引擎启动下一 wave。这部分由 `DPEngineCoreProc` 产生，输出线程只负责按 `client_index = -1` 转发。

---

## 5. EngineCoreOutputs 如何回到同步 LLMEngine

同步 `LLMEngine.step()` 的第一步就是从 EngineCoreClient 拉输出：

```python
outputs = self.engine_core.get_output()
```

符号：`LLMEngine.step()`

DP 场景下还会检查 `last_step_model_executed`；如果这一步没有真正执行 forward，就补一个 dummy batch，保证各 DP rank 的 collective 对齐。

然后交给 `OutputProcessor`：

```python
processed_outputs = self.output_processor.process_outputs(
    outputs.outputs,
    engine_core_timestamp=outputs.timestamp,
    iteration_stats=iteration_stats,
    weight_version=outputs.weight_version,
    packed_logprobs=outputs.packed_logprobs,
)
...
self.output_processor.update_scheduler_stats(outputs.scheduler_stats)
```

如果输出里带 `mm_cache_miss_hashes`，同步路径会直接让多模态处理器缓存失效：

```python
for engine_core_output in outputs.outputs:
    if engine_core_output.mm_cache_miss_hashes:
        for mm_hash in engine_core_output.mm_cache_miss_hashes:
            mm_processor_cache.invalidate(mm_hash)
```

也就是说，同步路径是：

```text
LLMEngine.step()
  → EngineCoreClient.get_output()
  → EngineCoreOutputs
  → OutputProcessor.process_outputs(outputs.outputs)
  → RequestOutput / PoolingRequestOutput
```

如果某些请求因为 stop string 在 OutputProcessor 中被判定需要 abort，LLMEngine 会再通知 EngineCore：

```python
self.engine_core.abort_requests(processed_outputs.reqs_to_abort)
```

最后同步 `LLMEngine.step()` 返回的是：

```python
return processed_outputs.request_outputs
```

所以：

```text
EngineCoreOutputs 是同步 Engine 的内部输入；
RequestOutput / PoolingRequestOutput 才是 LLMEngine.step() 返回给调用方的输出。
```

---

## 6. EngineCoreOutputs 如何回到异步 AsyncLLM

异步路径中，`AsyncLLM` 通过 `EngineCoreClient.make_async_mp_client()` 创建客户端，并有一个后台 `output_handler()`。

它循环从 EngineCoreClient 拉输出：

```python
outputs = await engine_core.get_output_async()
num_outputs = len(outputs.outputs)
```

符号：`AsyncLLM.output_handler()`、`AsyncMPClient.get_output_async()`

然后按 `VLLM_V1_OUTPUT_PROC_CHUNK_SIZE` 分 chunk 交给 OutputProcessor，避免长时间占住 event loop：

```python
processed_outputs = output_processor.process_outputs(
    outputs_slice,
    outputs.timestamp,
    iteration_stats,
    weight_version=outputs.weight_version,
    packed_logprobs=outputs.packed_logprobs,
    first_output_idx=start,
)
```

在分 chunk 之前，异步路径会把本 chunk 中出现的 `mm_cache_miss_hashes` 交给 renderer 标记失效：

```python
missing_hashes = [
    mm_hash
    for eco in outputs_slice
    for mm_hash in eco.mm_cache_miss_hashes or ()
]
renderer.queue_mm_cache_invalidations(missing_hashes)
```

异步模式下，`OutputProcessor.process_outputs()` 一般不会把 `RequestOutput` 直接返回给 `output_handler()`，而是推入每个请求自己的队列：

```python
# NOTE: RequestOutputs are pushed to their queues.
assert not processed_outputs.request_outputs
```

如果有 stop string 触发的 abort，也会异步通知 EngineCore：

```python
await engine_core.abort_requests_async(
    processed_outputs.reqs_to_abort
)
```

所有 chunk 处理完后，再更新 scheduler stats：

```python
output_processor.update_scheduler_stats(outputs.scheduler_stats)
```

异步路径可以概括为：

```text
AsyncLLM output_handler
  → await EngineCoreClient.get_output_async()
  → EngineCoreOutputs
  → OutputProcessor.process_outputs()
  → 每个请求的 async queue
  → async generator yield RequestOutput
```

所以同步和异步的区别是：

```text
同步 LLMEngine：process_outputs() 返回 RequestOutput 列表；
异步 AsyncLLM：process_outputs() 把 RequestOutput 推进请求队列，由 generate() 异步消费。
```

但二者共同点是：

```text
都先消费 EngineCoreOutputs，
再由 OutputProcessor 转成上层输出。
```

---

## 7. MPClient 如何接收 EngineCoreOutputs

多进程同步客户端 `SyncMPClient` 有一个输出线程，负责从 ZMQ socket 读 `EngineCoreOutputs`：

```python
frames = out_socket.recv_multipart(copy=False)
resources.validate_alive(frames)
outputs: EngineCoreOutputs = decoder.decode(frames)
if outputs.utility_output:
    _process_utility_output(outputs.utility_output, utility_results)
else:
    outputs_queue.put_nowait(outputs)
```

符号：`SyncMPClient.__init__()` 内定义的 `process_outputs_socket()`

也就是说，普通请求输出进入 `outputs_queue`，utility 输出则用于完成等待中的 utility future。

同步 `get_output()` 再从队列里取，并根据 `wave_complete` 更新 `engines_running`：

```python
outputs = self.outputs_queue.get()
...
if outputs.wave_complete is not None:
    self.engines_running = False
return outputs
```

异步 `AsyncMPClient` 也有类似任务，从 socket 接收并 decode：

```python
frames = await output_socket.recv_multipart(copy=False)
resources.validate_alive(frames)
outputs: EngineCoreOutputs = decoder.decode(frames)
```

它先处理 utility 输出，其中有两条特殊分支：

```text
call_id == EEP_NOTIFICATION_CALL_ID：
  Elastic EP 的 EngineCore 通知，交给 eep_process_engine_core_notification。

call_id == FT_STATUS_CALL_ID：
  故障恢复状态，写入客户端的 _engine_status。
```

其余 utility 输出仍通过 `_process_utility_output()` 唤醒对应 future，然后 `continue`。

普通输出先交给可选的 `process_engine_outputs()` 回调，再只把真正需要 `AsyncLLM.output_handler()` 处理的请求输出或 scheduler stats 放入队列：

```python
if outputs.outputs or outputs.scheduler_stats:
    outputs_queue.put_nowait(outputs)
```

这说明：

```text
EngineCoreOutputs 是 EngineCoreProc 跨进程返回给 EngineCoreClient 的序列化消息。
```

---

## 8. 没有 token 的 prefill step 是否返回输出

不一定。

Scheduler 在构造 `EngineCoreOutput` 前先判断 `should_emit_output`：

```python
should_emit_output = bool(
    new_token_ids or pooler_output is not None or stopped
)
if should_emit_output:
    ...
else:
    # Invariant: EngineCore returns no partial prefill outputs.
    assert not prompt_logprobs_tensors
    assert prompt_token_id_logprobs is None
```

符号：`Scheduler.update_from_output()` 中的 `should_emit_output`

这里最关键的是注释：

```text
EngineCore returns no partial prefill outputs.
```

也就是说：

```text
如果某个 prefill chunk 没有生成 token、没有 pooling output、也没有停止，
那这一轮不会给上层返回这个请求的 EngineCoreOutput。
```

为什么？

因为上层用户关心的是：

```text
新生成 token；
请求结束；
pooling 输出；
必要的 KV / EC transfer 或状态事件。
```

单纯的中间 prefill 进度不需要作为用户输出返回。

但是没有 token 不代表一定没有 `EngineCoreOutputs`。

下面几种情况仍可能返回：

```text
pooling_output 不为空；
请求 stopped / finished；
request error 需要返回；
scheduler_stats 需要返回；
finished_requests 需要通知；
utility_output 需要返回；
DP wave_complete / start_wave 需要通知。
```

所以要区分：

```text
没有 token：不一定没有 EngineCoreOutputs；
没有任何输出 / stats / utility / wave：才可能返回空或不入队。
```

---

## 9. EngineCoreOutputs 和 RequestOutput 的区别

容易混淆的一点是：`EngineCoreOutputs` 不是最终用户看到的输出。

它还没有做完整的上层处理，例如：

```text
token detokenization；
stop string 判断；
RequestOutput 对象构造；
async queue 推送；
外部 request_id 映射；
输出统计更新。
```

这些由 `OutputProcessor.process_outputs()` 完成。

它的注释说明它会：

```text
Process the EngineCoreOutputs:
1) Compute stats for logging
2) Detokenize
3) Create and handle RequestOutput objects:
    * If there is a queue (for usage with AsyncLLM),
      put the RequestOutput objects into the queue ...

    * If there is no queue (for usage with LLMEngine),
      return a list of RequestOutput objects.
```

符号：`OutputProcessor.process_outputs()`

注意它现在的入参还包括 `weight_version`、`packed_logprobs` 和 `first_output_idx`：前者用于记录请求跨越的权重版本区间，`packed_logprobs` 按 `first_output_idx` 偏移切片回每个请求。

所以对象层级是：

```text
ModelRunnerOutput
  Worker / ModelRunner 返回的 batch 级模型结果。

EngineCoreOutput
  Scheduler 转换后的单请求内部输出。

EngineCoreOutputs
  EngineCore 返回给某个 client 的一组内部输出。

RequestOutput / PoolingRequestOutput
  OutputProcessor 转换后的上层用户可见输出。
```

---

## 10. 总结

`EngineCoreOutputs` 的返回路径是：

```text
ModelRunnerOutput
  → Scheduler.update_from_output()
  → EngineCoreOutput
  → dict[client_index, EngineCoreOutputs]
  → EngineCore.step() return
  → EngineCoreClient.get_output() / get_output_async()
  → LLMEngine.step() / AsyncLLM output_handler
  → OutputProcessor.process_outputs()
  → RequestOutput / PoolingRequestOutput
```

关键点：

```text
EngineCoreOutput 是单请求增量输出，采样 logprobs 不在这里逐条携带；
EngineCoreOutputs 是某个 client 的一批内部输出，带 stats / packed_logprobs / weight_version；
EngineCore.step() 返回 dict[int, EngineCoreOutputs]，用于多 client 路由；
InprocClient 通常只取 client 0；
MPClient 会按 client_index 把输出发回对应前端，-1 发给 DP coordinator；
OutputProcessor 才会把 EngineCoreOutputs 转成最终 RequestOutput。
```

如果要回答：

```text
EngineCoreOutputs 如何返回给上层？
```

可以概括为：

```text
Scheduler.update_from_output() 会把 Worker 的 ModelRunnerOutput 转成请求级 EngineCoreOutput，
再按 request.client_index 分组为 dict[int, EngineCoreOutputs]，
并在 EngineCore 侧补上 iteration details 与 weight version 后返回给 EngineCoreClient。
in-process 模式下 InprocClient 取 client 0 的 EngineCoreOutputs，
多进程模式下 EngineCoreProc 通过 output_queue 和 ZMQ 按 client_index 发回前端。
上层 LLMEngine / AsyncLLM 拿到 EngineCoreOutputs 后，
再交给 OutputProcessor.process_outputs() 转成 RequestOutput / PoolingRequestOutput。
```
