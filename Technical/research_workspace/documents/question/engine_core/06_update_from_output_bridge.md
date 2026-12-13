# 06. EngineCore 如何使用 Scheduler.update_from_output()？

源码位置：`vllm/v1/engine/core.py`

本问题关注：EngineCore 在拿到 Worker 返回的 `ModelRunnerOutput` 后，为什么要把 `SchedulerOutput` 和 `ModelRunnerOutput` 一起交回 `Scheduler.update_from_output()`，以及这个调用如何把“模型执行结果”转换成上层可消费的 `EngineCoreOutputs`。

---

## 1. 一句话回答

`SchedulerOutput` 是本轮执行计划，`ModelRunnerOutput` 是 Worker / ModelRunner 的真实执行结果。

EngineCore 在一轮 `step()` 末尾调用：

```python
engine_core_outputs = self.scheduler.update_from_output(
    scheduler_output, model_output
)
```

位置：`vllm/v1/engine/core.py` 中的 `EngineCore.step()`。

它的作用是：

```text
把本轮“发出去的计划”和“实际执行结果”合并，
交给 Scheduler 更新请求状态、处理 stop / spec decode / logprobs / pooling / KV / EC transfer / 资源释放，
最后生成 EngineCoreOutputs 返回给 EngineCore。
```

主线是：

```text
EngineCore.step()
  → scheduler.schedule()
  → SchedulerOutput  # 本轮计划
  → model_executor.execute_model(scheduler_output)
  → ModelRunnerOutput  # 真实结果
  → scheduler.update_from_output(scheduler_output, model_output)
  → dict[int, EngineCoreOutputs]
  → EngineCore 返回给上层 EngineCoreClient
```

一句话：

```text
EngineCore 是桥；
它不自己解释 Worker 输出，
而是把 SchedulerOutput 和 ModelRunnerOutput 一起交回 Scheduler，
让 Scheduler 完成状态对账和输出构造。
```

---

## 2. update_from_output 在 EngineCore 中的位置

普通 `EngineCore.step()` 的核心代码是：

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

位置：`vllm/v1/engine/core.py` 中的 `EngineCore.step()`。

这个顺序很重要：

```text
1. schedule()：Scheduler 先发出计划；
2. execute_model() / sample_tokens()：Worker 按计划执行；
3. _process_aborts_queue()：先处理执行期间到达的 abort；
4. update_from_output()：最后用 Worker 结果更新 Scheduler 状态。
```

为什么 abort 要在 `update_from_output()` 前处理？

因为模型执行期间，外部可能取消某些请求。

如果先处理 Worker 输出，再处理 abort，Scheduler 可能会给已经取消的请求继续生成输出或继续保留状态。

所以 EngineCore 在进入 `update_from_output()` 前先调用：

```python
self._process_aborts_queue()
```

位置：`vllm/v1/engine/core.py` 中的 `EngineCore.step()`。

这样 Scheduler 回收输出时可以看到最新的请求状态。

---

## 3. 为什么需要 SchedulerOutput

`SchedulerOutput` 是本轮执行计划。

它告诉 Scheduler：

```text
这一轮原本调度了哪些请求；
每个请求原本调度了多少 token；
哪些 spec decode tokens 被送去执行；
哪些 encoder inputs 被处理；
是否有 KV connector metadata / EC metadata / KV checksum 调度；
哪些请求是本轮通知 Worker 清理的 finished request。
```

`Scheduler.update_from_output()` 的签名是：

```python
def update_from_output(
    self,
    scheduler_output: SchedulerOutput,
    model_runner_output: ModelRunnerOutput,
) -> dict[int, EngineCoreOutputs]:
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.update_from_output()`。

函数一开始就取出 SchedulerOutput 的关键字段：

```python
num_scheduled_tokens = scheduler_output.num_scheduled_tokens
```

这个字段是后续遍历请求的基础：

```python
for req_id, num_tokens_scheduled in num_scheduled_tokens.items():
    assert num_tokens_scheduled > 0
    ...
```

也就是说，Scheduler 不是遍历 Worker 返回的所有字段来决定谁被调度，而是以 `SchedulerOutput.num_scheduled_tokens` 为准。

原因是：

```text
SchedulerOutput 才是 Scheduler 自己发出去的账本；
ModelRunnerOutput 只是 Worker 返回的结果。
```

### 3.1 对 spec decode 的对账

Spec decode 场景下，Scheduler 需要知道本轮原本发出了哪些 draft tokens：

```python
scheduled_spec_token_ids = (
    scheduler_output.scheduled_spec_decode_tokens.get(req_id)
)
```

然后根据 Worker 返回的 `generated_token_ids` 判断接受 / 拒绝数量：

```python
if num_drafted_tokens_per_req is not None:
    num_draft_tokens = num_drafted_tokens_per_req[req_index]
    num_verified = num_verified_tokens_per_req[req_index]
else:
    num_draft_tokens = num_verified = len(scheduled_spec_token_ids)
num_sampled = self.num_sampled_tokens_per_step
num_accepted = max(len(generated_token_ids) - num_sampled, 0)
num_rejected = len(scheduled_spec_token_ids) - num_accepted
```

如果有 draft token 被拒绝，Scheduler 会把之前乐观推进的进度扣回来：

```python
if not output_is_stale:
    if request.num_computed_tokens > 0:
        request.num_computed_tokens -= num_rejected
    if request.num_output_placeholders > 0:
        request.num_output_placeholders -= num_rejected
```

这里必须依赖 `SchedulerOutput`。

因为只有它知道：

```text
本轮到底发出了几个 scheduled_spec_decode_tokens。
```

### 3.2 对 encoder input 的释放

Scheduler 还会在确认本轮执行后释放已经安全的 encoder inputs：

```python
if request.has_encoder_inputs:
    self._free_encoder_inputs(request)
```

释放是否安全，依赖请求当前进度，而这个进度与本轮 `SchedulerOutput` 中的 token 调度密切相关。

### 3.3 对 deferred free 的推进

如果开启 deferred block free，Scheduler 会根据本轮是否实际执行 token 来推进 fence：

```python
if self.defer_block_free and scheduler_output.total_num_scheduled_tokens > 0:
    self.processed_step_seq += 1
    self._drain_deferred_frees()
    self._drain_deferred_loads()
```

这也必须依赖 `SchedulerOutput.total_num_scheduled_tokens`。

含义是：

```text
只有本轮确实有 GPU 写入完成后，
之前延迟释放的 KV blocks 才可能变得安全。
```

### 3.4 对性能统计的生成

Scheduler 还可能用 `SchedulerOutput` 生成 step 级性能统计：

```python
perf_stats = self.perf_metrics.get_step_perf_stats_per_gpu(scheduler_output)
```

所以 `SchedulerOutput` 不只是 Worker 的输入，也是 Scheduler 回收阶段的依据。

可以概括为：

```text
没有 SchedulerOutput，Scheduler 就不知道自己上一轮到底发出了什么任务；
也就无法正确修正进度、处理 spec decode、释放资源和生成统计。
```

---

## 4. 为什么需要 ModelRunnerOutput

`ModelRunnerOutput` 是 Worker / ModelRunner 的真实执行结果。

`update_from_output()` 开头会取出这些字段：

```python
sampled_token_ids = model_runner_output.sampled_token_ids
logprobs = model_runner_output.logprobs
prompt_logprobs_dict = model_runner_output.prompt_logprobs_dict
prompt_token_id_logprobs_dict = model_runner_output.prompt_token_id_logprobs_dict
num_drafted_tokens_per_req = model_runner_output.num_drafted_tokens_per_req
num_verified_tokens_per_req = model_runner_output.num_verified_tokens_per_req
pooler_outputs = model_runner_output.pooler_output
num_nans_in_logits = model_runner_output.num_nans_in_logits
kv_connector_output = model_runner_output.kv_connector_output
ec_connector_output = model_runner_output.ec_connector_output
cudagraph_stats = model_runner_output.cudagraph_stats
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.update_from_output()`。

这些信息回答的是：

```text
Worker 实际生成了哪些 token；
这些 token 的 logprobs 是什么；
prompt logprobs / prompt token id logprobs 是什么；
pooling 模型是否有 pooling output；
KV connector 是否完成 / 失败；
EC connector 是否有输出；
logits 是否出现 NaN；
CUDA graph 执行统计是什么。
```

### 4.1 取出每个请求的输出

Scheduler 先建立 Worker 输出顺序的索引，因为 Worker 的输出顺序跟随它的 batch，而不是 `num_scheduled_tokens`：

```python
req_indices = {
    req_id: i for i, req_id in enumerate(model_runner_output.req_ids)
}
```

遍历时按 `req_id` 找到这个请求在 Worker 输出中的位置：

```python
req_index = req_indices[req_id]
generated_token_ids = (
    sampled_token_ids[req_index] if sampled_token_ids else []
)
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.update_from_output()`。

这里体现了两个输入的配合：

```text
SchedulerOutput.num_scheduled_tokens：告诉 Scheduler 本轮哪些请求需要处理；
ModelRunnerOutput.req_ids：告诉 Scheduler 去 Worker 输出的哪个位置取结果。
```

### 4.2 更新请求 token 并检查停止

对于生成出来的新 token，Scheduler 调用：

```python
new_token_ids, stopped = self._update_request_with_output(
    request, new_token_ids, is_stale=output_is_stale
)
```

内部会 append token，并检查 stop：

```python
request.append_output_token_ids(output_token_id)
stopped = check_stop(request, self.max_model_len)
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler._update_request_with_output()`。

所以 stop 判断不是 Worker 做最终决定，而是 Scheduler 用 Worker 结果更新请求状态后判断。

如果本轮的 grammar 校验拒绝了已采样 token，请求会被置为 `FINISHED_ERROR` 并停止；也就是说 structured output 的 token 校验同样发生在 Scheduler 侧。

### 4.3 pooling 输出

如果是 pooling 模型，Scheduler 会从 `pooler_outputs` 取结果：

```python
pooler_output = pooler_outputs[req_index] if pooler_outputs else None
```

如果请求是 pooling request 且有输出，则直接停止：

```python
elif request.pooling_params and pooler_output is not None:
    request.status = RequestStatus.FINISHED_STOPPED
    stopped = True
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.update_from_output()`。

encoder-only 实例也有类似的停止条件：请求的 prompt 全部计算完成即停止。

### 4.4 logprobs 和 prompt logprobs

logprobs 不再是逐请求直接切片，而是先记录每个 client 的输出行：

```python
num_logprob_positions = len(new_token_ids)
logprob_rows[request.client_index].append(
    (len(client_outputs), req_index, num_logprob_positions)
)
```

最后按 client 一次性 gather，挂到 `EngineCoreOutputs` 上：

```python
client_eco.packed_logprobs = logprobs.gather_requests(
    rows, len(client_eco.outputs)
)
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.update_from_output()`。

这样 logprobs 按 client 批量打包，调用方通过 `packed_logprobs.slice_request(i)` 取第 i 个 output 的 logprobs。

prompt logprobs 则通过 req_id 查：

```python
prompt_logprobs_tensors = prompt_logprobs_dict.get(req_id)
prompt_token_id_logprobs = prompt_token_id_logprobs_dict.get(req_id)
```

### 4.5 aux output 与 routed experts

MoE routed experts 不再由 Scheduler 直接从 Worker 的 batch 数据里切分，而是交给 aux output connector：

```python
routed_experts = self.aux_output_connector.take_output(
    request, model_runner_output.aux_output_connector_output
)
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.update_from_output()`。

只有本轮确实要产出输出（有新 token、pooling output 或 stopped）时才调用。若某条流水线在交付前被丢弃，Scheduler 会把 `aux_dropped_objects` 交给 connector：

```python
self.aux_output_connector.objects_dropped(
    model_runner_output.aux_dropped_objects
)
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.update_from_output()`。

这说明 routed experts 不是直接原样透传整个 batch，而是由 connector 按请求取出。

### 4.6 KV / EC connector 输出

如果 Worker 返回了 KV connector 输出，Scheduler 会先处理 KV checksum 和加载失败：

```python
if kv_connector_output and self.kv_checksum is not None:
    self.kv_checksum.update_from_output(kv_connector_output)
if kv_connector_output and kv_connector_output.failed_recving:
    failed_kv_load_req_ids.update(
        self._handle_failed_recving(kv_connector_output.failed_recving)
    )
if kv_connector_output and kv_connector_output.invalid_block_ids:
    failed_kv_load_req_ids.update(
        self._handle_invalid_blocks(
            kv_connector_output.invalid_block_ids,
            num_scheduled_tokens,
        )
    )
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.update_from_output()`。

之后统一更新 KV transfer 完成状态：

```python
if kv_connector_output:
    self._update_from_kv_xfer_finished(kv_connector_output)
```

EC connector 则用 worker 侧的输出更新自己的状态：

```python
if self.ec_connector is not None and ec_connector_output:
    self.ec_connector.update_connector_output(ec_connector_output)
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.update_from_output()`。

Worker 侧 KV connector stats 也会从 `ModelRunnerOutput` 取出，并与 Scheduler 侧 connector stats 聚合：

```python
kv_connector_stats: KVConnectorStats | None = (
    kv_connector_output.kv_connector_stats if kv_connector_output else None
)
if self.connector:
    scheduler_kv_connector_stats = self.connector.get_kv_connector_stats()
    if (
        scheduler_kv_connector_stats is not None
        and not scheduler_kv_connector_stats.is_empty()
    ):
        kv_connector_stats = (
            kv_connector_stats.aggregate(scheduler_kv_connector_stats)
            if kv_connector_stats is not None
            else scheduler_kv_connector_stats
        )
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.update_from_output()`。

EC connector stats 也走同样的“worker 侧 + scheduler 侧聚合”方式。

随后 Scheduler 还会收集 KV cache manager 和 connector 的事件，并通过 `kv_event_publisher` 发布：

```python
events = self.kv_cache_manager.take_events()
if self.connector is not None:
    connector_events = list(self.connector.take_events())
    if connector_events:
        if events is None:
            events = connector_events
        else:
            events.extend(connector_events)
if events:
    batch = KVEventBatch(ts=time.time(), events=events)
    self.kv_event_publisher.publish(batch)
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.update_from_output()`。

EC 事件则通过 `_publish_ec_events()` 发布，输入来自 `scheduler_output.encoder_cache_events`（epoch 匹配时）以及 EC connector 自己排队的事件。

如果请求最终停止，Scheduler 在 `_free_request()` 中还会让 EC connector 的 `request_finished()` 先于 encoder cache 释放执行，并把返回的 `ec_transfer_params` 放进 `EngineCoreOutput`：

```python
if self.ec_connector is not None:
    ec_delay_free, ec_xfer_params = self.ec_connector.request_finished(request)
    connector_delay_free_blocks |= ec_delay_free
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler._free_request()`。

所以 `ModelRunnerOutput` 是真实结果来源。

可以概括为：

```text
没有 ModelRunnerOutput，Scheduler 只有计划，没有结果；
它不知道生成了什么 token、是否有 pooling output、KV transfer 是否失败、EC transfer 是否需要回传参数、routed experts / logprobs 是什么。
```

---

## 5. update_from_output 如何生成 EngineCoreOutput

在 `update_from_output()` 内部，Scheduler 会按 `client_index` 收集输出：

```python
outputs: dict[int, list[EngineCoreOutput]] = defaultdict(list)
```

当某个请求有新 token、pooling output、KV transfer params、EC transfer params，或者 stopped 时，会构造 `EngineCoreOutput`：

```python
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
            request.spec_decode_metrics if finish_reason is not None else None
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

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.update_from_output()`。

这里的 `EngineCoreOutput` 是单个请求的一次输出。

它的定义包括：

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

位置：`vllm/v1/engine/__init__.py` 中的 `class EngineCoreOutput`。

可以理解为：

```text
ModelRunnerOutput 是 Worker 维度的原始执行结果；
EngineCoreOutput 是面向某个请求的增量输出。
```

Scheduler 在这里完成了从“batch 输出”到“request 输出”的转换。

sample logprobs 通过 `EngineCoreOutputs.packed_logprobs` 按 client 批量返回；`EngineCoreOutput` 只携带逐请求的 token、finish reason、pooling、transfer 等字段。

---

## 6. update_from_output 返回什么

`update_from_output()` 返回：

```python
dict[int, EngineCoreOutputs]
```

其中：

```text
key：client_index
value：这个 client 本轮要收到的 EngineCoreOutputs
```

最终构造发生在：

```python
engine_core_outputs = {
    client_index: EngineCoreOutputs(outputs=outs)
    for client_index, outs in outputs.items()
}
```

`EngineCoreOutputs` 的定义是：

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

位置：`vllm/v1/engine/__init__.py` 中的 `class EngineCoreOutputs`。

### 6.1 为什么按 client_index 分组

因为 EngineCore 可能服务多个前端 client。

请求进入 EngineCore 时，`EngineCoreRequest` 里有：

```text
client_index
```

Scheduler 在构造输出时使用：

```python
client_outputs = outputs[request.client_index]
```

所以返回值按 client 分组：

```text
client 0 的请求输出返回给 client 0；
client 1 的请求输出返回给 client 1；
不同 client 的输出不会混在同一个 EngineCoreOutputs 里。
```

### 6.2 finished_requests

Scheduler 会把自上次发送输出以来 finished 的请求 ID 放进 `EngineCoreOutputs`：

```python
finished_req_ids = self.finished_req_ids_dict
if finished_req_ids:
    for client_index, finished_set in finished_req_ids.items():
        if (eco := engine_core_outputs.get(client_index)) is not None:
            eco.finished_requests = finished_set
        else:
            engine_core_outputs[client_index] = EngineCoreOutputs(
                finished_requests=finished_set
            )
    finished_req_ids.clear()
```

这用于多 engine / 多 client 场景下高效追踪请求生命周期。

### 6.3 scheduler_stats

如果本轮产生 stats，Scheduler 会把 stats 放到其中一个 `EngineCoreOutputs`：

```python
if (
    stats := self.make_stats(
        spec_decoding_stats,
        kv_connector_stats,
        cudagraph_stats,
        perf_stats,
        ec_connector_stats=ec_connector_stats,
    )
) is not None:
    if (eco := next(iter(engine_core_outputs.values()), None)) is None:
        engine_core_outputs[0] = eco = EngineCoreOutputs()
    stats.iteration_records = model_runner_output.iteration_records
    eco.scheduler_stats = stats
```

注意：

```text
即使本轮没有 request output，也可能为了返回 stats 构造一个空 EngineCoreOutputs。
```

---

## 7. EngineCore 自己做什么，不做什么

在这个桥接点上，EngineCore 做的事情很少，但很关键。

它做：

```text
保存 scheduler_output；
调用 Worker 得到 model_output；
处理执行期间到达的 abort；
调用 scheduler.update_from_output(scheduler_output, model_output)；
补上 iteration 统计和 weight version；
把返回的 EngineCoreOutputs 原样交给上层。
```

其中 `_attach_iteration_details()` 只在需要时把 iteration 记录挂到第一个 client 的 `scheduler_stats` 上，`_attach_weight_version()` 给每个 `EngineCoreOutputs` 填当前权重版本。

它不做：

```text
不自己 append token 到 Request；
不自己判断 stop；
不自己释放 KV blocks；
不自己处理 spec decode 接受 / 拒绝；
不自己切 logprobs；
不自己把 batch output 拆成 request output；
不自己按 client_index 分组。
```

这些都由 Scheduler 在 `update_from_output()` 里完成。

所以 EngineCore 的职责边界是：

```text
EngineCore：桥接计划和结果，驱动闭环；
Scheduler：维护请求状态账本，做调度后对账；
Worker / ModelRunner：真实执行模型计算并返回结果。
```

---

## 8. 和 scheduler/08 文档的关系

本文重点讲 EngineCore 视角的桥接关系。

也就是回答：

```text
EngineCore 为什么要调用 update_from_output？
为什么要同时传 SchedulerOutput 和 ModelRunnerOutput？
update_from_output 返回的 EngineCoreOutputs 如何回到 EngineCore？
```

更细的 Scheduler 内部逻辑见：

```text
../scheduler/08_update_after_worker_output.md
```

那里关注的是 `Scheduler.update_from_output()` 内部细节，例如：

```text
deferred free / deferred load；
KV load failure / invalid blocks / failed recving；
spec decode 接受 / 拒绝；
structured output grammar 校验；
stop 检查；
_free_request()；
KV / EC Connector 状态更新；
EngineCoreOutputs 组装；
stats / KV events / EC events 发布。
```

可以这样区分：

```text
engine_core/06：讲 EngineCore 如何把计划和结果交回 Scheduler；
scheduler/08：讲 Scheduler 拿到计划和结果后内部怎么处理。
```

---

## 9. 总结

`Scheduler.update_from_output()` 是 EngineCore 一轮执行闭环的“收结果”阶段。

完整链路是：

```text
Scheduler.schedule()
  → SchedulerOutput
  → EngineCore 保存这份计划
  → model_executor.execute_model(scheduler_output)
  → Worker / ModelRunner 执行
  → ModelRunnerOutput
  → EngineCore._process_aborts_queue()
  → Scheduler.update_from_output(scheduler_output, model_output)
  → 更新 Request / Scheduler 状态
  → 构造 dict[client_index, EngineCoreOutputs]
  → EngineCore 返回上层
```

关键点：

```text
SchedulerOutput 是计划账本；
ModelRunnerOutput 是实际结果；
update_from_output() 是对账和状态更新；
EngineCoreOutputs 是返回给外层 Engine 的内部输出。
```

如果要回答：

```text
EngineCore 如何使用 Scheduler.update_from_output()？
```

可以概括为：

```text
EngineCore 在每轮 step 中先调用 Scheduler.schedule() 得到 SchedulerOutput，
再把它交给 model_executor / Worker 执行得到 ModelRunnerOutput。
执行结束后，EngineCore 先处理执行期间到达的 abort，
然后把 SchedulerOutput 和 ModelRunnerOutput 一起传给 Scheduler.update_from_output()。
Scheduler 以 SchedulerOutput 为本轮计划账本，以 ModelRunnerOutput 为真实执行结果，
更新请求状态、处理 stop / spec decode / logprobs / pooling / aux output / KV / EC transfer，
最后按 client_index 返回 EngineCoreOutputs。
```
