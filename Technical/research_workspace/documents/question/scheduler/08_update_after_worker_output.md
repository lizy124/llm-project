# 08. Worker 执行完后，如何更新请求状态、释放 block、返回输出？

源码文件：`vllm/v1/core/sched/scheduler.py`

本问题关注：Scheduler 发出 `SchedulerOutput` 后，Worker / ModelRunner 执行完返回 `ModelRunnerOutput`，Scheduler 如何处理 sampled token、logprobs、pooling output、spec decode 接受/拒绝、structured output grammar、KV Connector output、请求停止、资源释放，并最终返回 `EngineCoreOutputs`。

一句话概括：

```text
schedule() 是“发任务”；
update_from_output() 是“收结果”。

Scheduler 在 update_from_output() 中把 Worker 的真实执行结果合并回请求状态，
修正 schedule 阶段的乐观进度，处理 stop / spec / grammar / KV transfer，
释放或延迟释放资源，最后按 client_index 返回 EngineCoreOutputs。
```

---

## 1. 一句话回答

Worker 执行完后，Scheduler 通过：

```python
def update_from_output(
    self,
    scheduler_output: SchedulerOutput,
    model_runner_output: ModelRunnerOutput,
) -> dict[int, EngineCoreOutputs]:
```

源码文件：`vllm/v1/core/sched/scheduler.py`

来回收这一轮执行结果。

整体流程可以概括为：

```text
update_from_output()
  → 清空 idle step 标记，处理 aux dropped objects / prefill hold
  → 处理 deferred free 与 deferred async loads
  → 处理 KV load 失败 / invalid blocks
  → 遍历本轮 num_scheduled_tokens 中的请求
  → 从 ModelRunnerOutput 取 sampled token / pooling output / logprobs
  → 修正 spec decode 接受 / 拒绝
  → 释放已经安全的 encoder inputs
  → append 输出 token 并检查 stop
  → 推进 structured output grammar（structured_output_manager.accept_tokens）
  → 请求停止后处理 streaming / resumable
  → 请求真正结束则 _free_request()
  → 从各等待队列 / running 移除 stopped 请求，把继续的请求重新入队
  → 把 grammar / encoder mismatch / KV load 失败请求结束为 error
  → 更新 KV / EC transfer 状态与 KV Connector finished_recving / finished_sending
  → 收集 KV events / connector stats
  → 返回 dict[client_index, EngineCoreOutputs]
```

返回值是：

```text
dict[int, EngineCoreOutputs]
```

其中 key 是 `client_index`，value 是这个 client 本轮要收到的输出集合。

---

## 2. `schedule()` 和 `update_from_output()` 的关系

`Scheduler.schedule()` 负责生成一轮执行计划：

```text
哪些请求执行；
每个请求执行多少 token；
需要哪些 KV blocks；
需要哪些 encoder inputs；
需要哪些 connector metadata。
```

这些信息被打包成 `SchedulerOutput` 发给 Worker / ModelRunner。

但是 `schedule()` 在构造完输出后，会立即调用：

```python
self._update_after_schedule(scheduler_output)
```


其中会先推进请求进度：

```python
request.num_computed_tokens += num_scheduled_token
request.num_in_flight_tokens += num_scheduled_token
request.is_prefill_chunk = request.num_computed_tokens < (
    request.num_tokens + request.num_output_placeholders
)
```


这是一种“乐观推进”；同时 `num_in_flight_tokens` 会记录已发出但尚未由 `update_from_output()` 回收的 token 数。

`AsyncScheduler` 会覆盖 `_update_after_schedule()`，在父类逻辑之上为 async 输出加占位：

```python
request.num_output_placeholders += (
    self.num_sampled_tokens_per_step + cur_num_spec_tokens
)
request.num_output_placeholder_steps += 1
request.spec_token_ids = spec_token_placeholders
request.next_decode_eligible_step = self.current_step + self.decode_stagger
```


为什么要这样？

```text
async scheduling / pipeline parallel 下，
下一轮 schedule() 可能在上一轮 Worker 输出回来之前就发生。
如果不先更新 num_computed_tokens，Scheduler 可能重复调度同一段 token。
```

`update_from_output()` 的作用就是：

```text
把 Worker 的真实结果和 Scheduler 的乐观状态对齐。
```

例如：

```text
spec decode 中有 draft token 被拒绝，
update_from_output() 会把 num_computed_tokens 扣回来。

外部 KV load 失败，
update_from_output() 会把请求进度回退到失败 block 之前。
```

---

## 3. `update_from_output()` 的输入输出

入口参数有两个：

```python
scheduler_output: SchedulerOutput
model_runner_output: ModelRunnerOutput
```


可以理解为：

```text
SchedulerOutput：
  Scheduler 本轮发出去的“计划”。

ModelRunnerOutput：
  Worker / ModelRunner 本轮执行后的“结果”。
```

`update_from_output()` 开头会取出这些字段：

```python
sampled_token_ids = model_runner_output.sampled_token_ids
logprobs = model_runner_output.logprobs
prompt_logprobs_dict = model_runner_output.prompt_logprobs_dict
prompt_token_id_logprobs_dict = (
    model_runner_output.prompt_token_id_logprobs_dict
)
num_scheduled_tokens = scheduler_output.num_scheduled_tokens
num_drafted_tokens_per_req = model_runner_output.num_drafted_tokens_per_req
num_verified_tokens_per_req = model_runner_output.num_verified_tokens_per_req
pooler_outputs = model_runner_output.pooler_output
num_nans_in_logits = model_runner_output.num_nans_in_logits
kv_connector_output = model_runner_output.kv_connector_output
ec_connector_output = model_runner_output.ec_connector_output
cudagraph_stats = model_runner_output.cudagraph_stats
```


这里把“计划”和“实际输出”汇合到一起：

```text
num_scheduled_tokens 告诉 Scheduler 本轮哪些请求被执行了；
sampled_token_ids / pooler_output 告诉 Scheduler Worker 实际产出了什么；
logprobs / prompt_logprobs_dict / prompt_token_id_logprobs_dict 提供采样相关附加结果；
num_drafted_tokens_per_req / num_verified_tokens_per_req 提供 spec decode 的统计口径；
kv_connector_output / ec_connector_output 告诉 Scheduler 外部 KV / encoder
cache transfer 是否完成或失败；`cudagraph_stats` 用于执行统计。
```

`sampling_masks` 不在开头统一取出，而是在循环里按 `self.return_sampling_mask` 条件读取；routed experts 也改由 `aux_output_connector` 提供（见第 13 节）。

---

## 4. deferred free：先释放已经安全的 blocks

`update_from_output()` 开头先处理 deferred free 与延迟启动的 async load：

```python
if self.defer_block_free and scheduler_output.total_num_scheduled_tokens > 0:
    self.processed_step_seq += 1
    self._drain_deferred_frees()
    self._drain_deferred_loads()
```


含义是：

```text
之前某些请求结束或被抢占时，KV blocks 可能没有立即归还 block pool。
因为 GPU 上还有 in-flight step 可能正在写这些 blocks。
```

现在 Worker 返回了这一轮输出，说明对应 GPU write 已经完成，可以推进：

```text
processed_step_seq
```

并尝试释放已经安全的 deferred blocks、启动 fence 已过的 async load。

`_drain_deferred_frees()` 会检查 fence：

```python
while self.deferred_frees:
    fence, _ = self.deferred_frees[0]
    if fence > self.processed_step_seq:
        break
    _, blocks = self.deferred_frees.popleft()
    self.kv_cache_manager.block_pool.free_blocks(reversed(blocks))
```


`_drain_deferred_loads()` 则对 `deferred_loads` 中 fence 已过的请求补调
`connector.update_state_after_alloc()`，让 async KV load 真正开始。

这和 `06_kv_block_allocation_and_preemption.md` 中的 deferred free 逻辑形成闭环。

---

## 5. KV load failure / invalid blocks 处理

外部 KV load 可能失败。Worker 会通过 `kv_connector_output.failed_recving` 报告失败请求，通过 `kv_connector_output.invalid_block_ids` 报告无效 blocks。

`update_from_output()` 中先处理这两类失败：

```python
failed_kv_load_req_ids: set[str] = set()
if kv_connector_output and self.kv_checksum is not None:
    # Adds the loads that fail verification to failed_recving.
    self.kv_checksum.update_from_output(kv_connector_output)
if kv_connector_output and kv_connector_output.failed_recving:
    failed_kv_load_req_ids.update(
        self._handle_failed_recving(kv_connector_output.failed_recving)
    )
if kv_connector_output and kv_connector_output.invalid_block_ids:
    # These blocks contain externally computed tokens that failed to
    # load. Identify affected requests and adjust their computed token
    # count to trigger recomputation of the invalid blocks.
    failed_kv_load_req_ids.update(
        self._handle_invalid_blocks(
            kv_connector_output.invalid_block_ids,
            num_scheduled_tokens,
        )
    )
```


含义是：

```text
某些 external KV blocks load 失败后，
Scheduler 要找出受影响请求，
并把请求的 num_computed_tokens 回退到失败 block 之前，
让后续 schedule 重新计算这些 token。
```

如果配置不允许 recompute KV load failure，后面会把这些请求直接结束为 error：

```python
if failed_kv_load_req_ids and not self.recompute_kv_load_failures:
    error_req_ids.update(failed_kv_load_req_ids)
```


所以 KV load failure 有两类处理方式：

```text
recompute：
  回退 num_computed_tokens，后续重新计算失败部分。

fail：
  直接将请求标记为 FINISHED_ERROR，并返回错误结束输出。
```

`_handle_invalid_blocks()` 会分别扫描 `self.kv_holding_waiting` 中的 async load 请求（`WAITING_FOR_REMOTE_KVS`）和 `self.running` 中的 sync load 请求；`_update_requests_with_invalid_blocks()` 把 `num_computed_tokens` 截断到第一个失效 block 之前。它要求只有一个 KV cache group，多 group 时会抛错，提示 connector 改用 `failed_recving` 报告失败请求。recompute 策略下 async 失败请求会先进入 `failed_recving_kv_req_ids`，等 remote load 完成后再由 `_update_waiting_for_remote_kv()` 缓存有效前缀或释放已分配 blocks；fail 策略下返回的请求 id 会走 `finish_requests(..., RequestStatus.FINISHED_ERROR)`。

另外，`kv_connector_output.mrope_position_deltas` 会在主循环之前写回请求，避免请求先被释放。

---

## 6. 只遍历本轮真正被调度的请求

`update_from_output()` 的核心循环是：

```python
for req_id, num_tokens_scheduled in num_scheduled_tokens.items():
```


这里的 `num_scheduled_tokens` 来自 `SchedulerOutput`。

这说明：

```text
update_from_output() 只处理本轮真正调度了 token 的请求。
```

如果某个 request 在 `self.running` 中，但本轮因为 PP cadence、DP prefill balancing、encoder budget、Mamba 对齐等原因没有被调度，它不会出现在 `num_scheduled_tokens` 中，因此本轮也没有 Worker 输出要处理。

循环开头会先回收 in-flight 计数、消化 stale share，再处理跳过条件：

```python
assert num_tokens_scheduled > 0
request = self.requests.get(req_id)
output_is_stale = False
if request is not None:
    request.num_in_flight_tokens -= num_tokens_scheduled
    if request.num_stale_output_tokens > 0:
        output_is_stale = True
        request.num_stale_output_tokens -= num_tokens_scheduled
        assert request.num_stale_output_tokens >= 0
if failed_kv_load_req_ids and req_id in failed_kv_load_req_ids:
    continue
if request is None or request.is_finished():
    continue
```


第二个条件很重要：

```text
请求可能在 Worker 执行期间被外部 abort；
或者因为 async / pipeline 场景，Scheduler 收到输出时请求已经 finished。
```

这种情况下直接跳过，不再 append 输出。

---

## 7. 从 ModelRunnerOutput 取 sampled token

每个请求通过 model runner 的 `req_ids` 找到自己在 batch 中的行：

```python
req_indices = {
    req_id: i for i, req_id in enumerate(model_runner_output.req_ids)
}
...
req_index = req_indices[req_id]
generated_token_ids = (
    sampled_token_ids[req_index] if sampled_token_ids else []
)
```


含义：

```text
ModelRunnerOutput 是按 batch row 返回 sampled tokens；
Scheduler 通过 req_ids 的顺序把 batch row 映射回 request_id。
```

不同请求类型的输出可能不同：

```text
prefill chunk：
  通常没有 sampled token，只是写 KV。

普通 decode：
  通常返回一个 sampled token。

spec decode：
  可能返回多个 token，包含接受的 draft token 和 target sampled token。

pooling request：
  可能没有 sampled token，但有 pooler_output。
```

---

## 8. Spec decode 接受 / 拒绝修正

如果本轮调度了 spec tokens：

```python
scheduled_spec_token_ids = (
    scheduler_output.scheduled_spec_decode_tokens.get(req_id)
)
```


则根据 Worker 返回的 `generated_token_ids` 判断接受了多少 draft tokens：

```python
num_sampled = self.num_sampled_tokens_per_step
num_accepted = max(len(generated_token_ids) - num_sampled, 0)
num_rejected = len(scheduled_spec_token_ids) - num_accepted
```


普通自回归场景中：

```text
num_sampled_tokens_per_step = 1
```

所以：

```text
num_accepted = len(generated_token_ids) - 1
```

也就是：

```text
Worker 返回 token 数 = accepted draft tokens + target sampled token
```

draft / verified 的统计口径来自 `num_drafted_tokens_per_req` 与
`num_verified_tokens_per_req`；外部 model runner 不提供时退化为
`len(scheduled_spec_token_ids)`。

当前源码会先把本轮 in-flight 输出中属于 stale share 的 token 计入
`output_is_stale`，并在 `num_stale_output_tokens` 中逐步消化。如果是
`drop_stale_output` 模式，这一帧会直接 `continue` 丢弃；如果 stale output 仍需交付，
则仍可 append，但不会用它执行 spec reject 回退，避免旧输出把计数扣错。

如果有 draft token 被拒绝，Scheduler 要回退之前乐观推进的进度：

```python
if not output_is_stale:
    if request.num_computed_tokens > 0:
        request.num_computed_tokens -= num_rejected
    if request.num_output_placeholders > 0:
        request.num_output_placeholders -= num_rejected
```


如果 async scheduling 中 output placeholders 也包含 spec tokens，也要同步回退。

这说明 spec decode 的状态更新是两阶段：

```text
schedule 阶段：
  先乐观地把 draft tokens 算进 num_computed_tokens。

update_from_output 阶段：
  根据实际接受 / 拒绝数，把 rejected tokens 扣回来。
```

---

## 9. 释放已经安全的 encoder inputs

在处理 token 输出前，Scheduler 会释放已经不再需要的 encoder input：

```python
if request.has_encoder_inputs:
    self._free_encoder_inputs(request)
```


为什么不能在 schedule 阶段马上释放？

```text
schedule 阶段只是发出执行计划；
Worker 还没真正执行完。
只有 update_from_output() 收到结果后，才能确认本轮相关 encoder output 已被使用。
```

`_free_encoder_inputs()` 会遍历 encoder cache 中该请求关联的 input：

```python
cached_encoder_input_ids = self.encoder_cache_manager.get_cached_input_ids(
    request
)
```


如果是 encoder-decoder 模型，并且已经生成过 decoder token：

```python
if self.is_encoder_decoder and request.num_computed_tokens > 0:
    self._free_encoder_input(request, input_id)
```


对于普通多模态 placeholder，如果 decoder 进度已经越过该 placeholder，并且不会被 pending draft rejection 回退到里面，也会释放：

```python
elif (
    start_pos + num_tokens
    <= request.num_computed_tokens - request.num_output_placeholders
):
    self._free_encoder_input(request, input_id)
```


释放时会同时通知 ECConnector：

```python
self.encoder_cache_manager.free_encoder_input(request, input_id)
if self.ec_connector is not None:
    self.ec_connector.update_state_after_free(request, input_id)
```

注意 `_update_after_schedule()` 里也会对每个被调度请求调用一次 `_free_encoder_inputs()`；注释说明这在本 step 真正执行前是安全的，因为 worker 按 step 顺序执行，被释放的条目在后续 step 淘汰前仍然存在于 worker 侧 cache。

---

## 10. append 输出 token 并检查 stop

核心处理函数是：

```python
new_token_ids, stopped = self._update_request_with_output(
    request, new_token_ids, is_stale=output_is_stale
)
```


内部逻辑：

```python
for num_new, output_token_id in enumerate(new_token_ids, 1):
    request.append_output_token_ids(output_token_id)
    stopped = check_stop(request, self.max_model_len)
    if stopped:
        if not is_stale:
            request.num_computed_tokens -= len(new_token_ids) - num_new
        del new_token_ids[num_new:]
        break

if not is_stale and request.num_output_placeholders > 0:
    request.num_output_placeholders -= num_new_tokens
```


也就是说：

```text
Scheduler 把 Worker 返回的新 token 逐个 append 到 request；
每 append 一个 token，就检查是否触发 stop；
如果触发 stop，裁剪掉后面多余 token，并把 num_computed_tokens 退回到最后一个已保留 token；
非 stale 帧还会按返回 token 数结清 num_output_placeholders。
```

stop 条件可能包括：

```text
EOS；
stop token；
max_tokens；
max_model_len；
其它 sampling / request 级停止条件。
```

源码注释还说明：

```python
# a request is still being prefilled, we expect the model runner
# to return empty token ids for the request.
```


所以 prefill chunk 中间阶段通常不会产生 EngineCoreOutput token。

---

## 11. pooling request 如何结束

如果没有 `new_token_ids`，但请求是 pooling request，并且 Worker 返回了 pooler output：

```python
elif request.pooling_params and pooler_output is not None:
    # Pooling stops as soon as there is output.
    request.status = RequestStatus.FINISHED_STOPPED
    stopped = True
```


含义是：

```text
pooling 请求不是自回归生成 token；
只要 pooler output 已经返回，请求就可以结束。
```

这种请求的输出会通过 `EngineCoreOutput.pooling_output` 返回给上层。

另外，`is_mm_encoder_only` 的 encoder 实例在 `num_computed_tokens >= num_prompt_tokens` 时也会直接停止：它只负责编码并发布 embedding，不采样。

---

## 12. Structured output grammar 如何推进

如果请求使用结构化输出，生成 token 后还要推进 grammar 状态：

```python
if new_token_ids and not self.structured_output_manager.accept_tokens(
    request, new_token_ids
):
    logger.error(
        "Unexpected: grammar rejected tokens %s for request %s. "
        "Terminating request.",
        new_token_ids,
        req_id,
    )
    request.status = RequestStatus.FINISHED_ERROR
    request.resumable = False
    stopped = True
```


含义：

```text
结构化输出不只是 decode 前生成 grammar bitmask；
decode 后也要把实际生成的 token 喂给 grammar，推进 grammar 状态。
accept_tokens() 内部会先定位 reasoning 结束位置，只把 grammar 约束覆盖的
token 交给底层 grammar。
```

如果 grammar 拒绝这些 token：

```text
说明输出违反结构约束；
Scheduler 会把请求标记为 FINISHED_ERROR，并停止请求。
```

---

## 13. Routed experts 等辅助输出如何处理

辅助输出改由 `aux_output_connector` 承载。只有本轮确实要产生输出时才会取：

```python
routed_experts = None
aux_objects = None
should_emit_output = bool(
    new_token_ids or pooler_output is not None or stopped
)
if self.aux_output_connector is not None and should_emit_output:
    routed_experts = self.aux_output_connector.take_output(
        request, model_runner_output.aux_output_connector_output
    )
```


同时 `update_from_output()` 开头会调用
`self.aux_output_connector.objects_dropped(model_runner_output.aux_dropped_objects)`
回收被丢弃的对象；`_free_request()` 与 `_preempt_request()` 也会通知它请求结束。

这不是 Scheduler 主调度逻辑的核心，但它体现了一个模式：

```text
Scheduler 会把 Worker 返回的附加信息按 request_id 重新对齐，
再封装进 EngineCoreOutput。
```

---

## 14. 请求停止后如何处理 resumable / streaming

如果 `stopped=True`，Scheduler 会先记录 finish reason：

```python
finish_reason = request.get_finished_reason()
```


然后调用：

```python
finished = self._handle_stopped_request(request)
```


`_handle_stopped_request()` 的逻辑是：

```python
if not request.resumable:
    return True

safe_frontier = request.num_computed_tokens - request.num_output_placeholders
request.num_computed_tokens = safe_frontier
request.spec_token_ids = []
request.drop_stale_output = True
request.num_stale_output_tokens = request.num_in_flight_tokens
request.num_output_placeholders = 0
request.num_output_placeholder_steps = 0

while request.streaming_queue:
    update = request.streaming_queue.popleft()
    if update is None:
        # Streaming request finished.
        return True
    if self._update_request_as_session(request, update):
        return False

request.status = RequestStatus.WAITING_FOR_STREAMING_REQ
self.num_waiting_for_streaming_input += 1
return False
```


含义是：

```text
非 resumable 请求：
  stop 就是真的 finished。

resumable / streaming 请求：
  先把上一轮在途输出标记为 stale，进度回退到已物化的 frontier；
  如果 streaming_queue 里已经有下一段输入，就更新 session，继续调度；
  如果队列为空，就进入 WAITING_FOR_STREAMING_REQ，等待用户继续输入；
  如果取到 None，说明 streaming 真正结束。
```

返回 `False` 的请求不会立刻入队，而是由 `update_from_output()` 收集到 `continuing_reqs`，在循环结束后统一调用 `_enqueue_waiting_request()`，保证每个请求最终只落在一个队列里。

所以 stop 不一定等于整个请求结束。

对于 streaming request，可能只是当前 chunk 暂停，后续还会继续。

---

## 15. 请求真正结束后调用 `_free_request()`

如果 `_handle_stopped_request()` 返回 True，说明请求真的结束，可以释放资源：

```python
if finished:
    kv_transfer_params, ec_transfer_params = self._free_request(request)
```


`_free_request()` 核心逻辑是：

```python
if self.aux_output_connector is not None:
    self.aux_output_connector.request_finished(request)
self._inflight_prefills.discard(request)
self._unreserve_parked(request)
self._set_kv_fetch_stage(request, None)
connector_delay_free_blocks, kv_xfer_params = self._connector_finished(request)

ec_xfer_params: dict[str, Any] | None = None
if self.ec_connector is not None:
    ec_delay_free, ec_xfer_params = self.ec_connector.request_finished(request)
    connector_delay_free_blocks |= ec_delay_free

self.encoder_cache_manager.free(request)
self._pending_encoder_input_ids.pop(request.request_id, None)
request_id = request.request_id
self.finished_req_ids.add(request_id)
...
delay_free_blocks |= connector_delay_free_blocks
if not delay_free_blocks:
    self._free_blocks(request)

return kv_xfer_params, ec_xfer_params
```


它做了几件事：

```text
1. 通知 aux output connector 请求结束；
2. 从 _inflight_prefills / parked reservation / KV fetch 统计中移除；
3. 通知 KV Connector 请求结束；
4. 如果配置了 EC Connector，也调用 ec_connector.request_finished()；
5. 释放 encoder cache 与待回传的 encoder input payload；
6. 记录 finished request id；
7. 如果不需要延迟释放 blocks，则真正 free blocks；
8. 返回 kv_transfer_params 和 ec_transfer_params，随 EngineCoreOutput 传给上层。
```

---

## 16. `_connector_finished()`：请求结束时可能保存 / 发送 KV

`_free_request()` 中会调用：

```python
connector_delay_free_blocks, kv_xfer_params = self._connector_finished(request)
```


`_connector_finished()` 会先处理 producer 侧 partial-tail 交接，再释放 out-of-window prefix blocks：

```python
self.kv_cache_manager.remove_skipped_blocks(
    request_id=request.request_id,
    processed_computed_tokens=max(
        0, request.num_computed_tokens - request.num_in_flight_tokens
    ),
    num_prompt_tokens=request.num_prompt_tokens,
)
```


然后取 block ids：

```python
block_ids = self.kv_cache_manager.get_block_ids_for_computed_tokens(
    request_id=request.request_id,
    num_computed_tokens=request.num_computed_tokens,
)
```


再调用 connector：

```python
if not isinstance(self.connector, SupportsHMA):
    delay_free, kv_xfer_params = self.connector.request_finished(
        request, block_ids[0]
    )
else:
    delay_free, kv_xfer_params = self.connector.request_finished_all_groups(
        request, block_ids
    )
```


这一步的意义是：

```text
请求结束时，KV Connector 可以决定是否把该请求的 KV 保存 / 发送到外部系统。
```

注意这里交给 connector 的 block ids 来自已计算 token 范围；释放 skipped prefix blocks 时也用 `num_computed_tokens - num_in_flight_tokens` 作为 processed-token basis，避免把仍在 in-flight 的部分当作已经安全处理。如果 connector 需要异步发送 KV，就可能返回 `delay_free=True`。

这时请求虽然 finished，但 KV blocks 不能马上释放。

---

## 17. 为什么 finished 请求可能还留在 `self.requests`

真正删除请求索引发生在：

```python
def _free_blocks(self, request: Request):
    assert request.is_finished()
    self._free_request_blocks(request)
    del self.requests[request.request_id]
    self._kv_transfer_req_ids.discard(request.request_id)
```


如果 `_free_request()` 中因为 connector 或其它原因设置了 `delay_free_blocks=True`，就不会立即调用 `_free_blocks()`。

因此：

```text
请求可能已经 finished，
也已经从 running / waiting 队列移除，
但仍然保留在 self.requests 中，
通常是在等待 KV Connector finished_sending，使 `_free_request()` 暂时不能调用 `_free_blocks()`。deferred free 只延迟 block 归还 block pool；一旦执行 `_free_blocks()`，请求索引已经会从 `self.requests` 删除。
```

这和 `01_request_states.md` 中的结论一致：

```text
self.requests 不是 unfinished requests 的简单集合。
```

---

## 18. 从 running / waiting 队列移除 stopped 请求

`update_from_output()` 在循环中不会直接修改 `self.running`，而是先收集：

```python
stopped_running_reqs: set[Request] = set()
stopped_preempted_reqs: set[Request] = set()
continuing_reqs: list[Request] = []
```


请求 stop 后，根据 stop 前状态加入不同集合：

```python
if status_before_stop == RequestStatus.RUNNING:
    stopped_running_reqs.add(request)
else:
    stopped_preempted_reqs.add(request)
```


循环结束后批量移除，再把继续的请求重新入队：

```python
if stopped_running_reqs:
    self.running = remove_all(self.running, stopped_running_reqs)
if stopped_preempted_reqs:
    self.waiting.remove_requests(stopped_preempted_reqs)
    self.kv_holding_waiting.remove_requests(stopped_preempted_reqs)
    self.async_kv_waiting.remove_requests(stopped_preempted_reqs)
    self.deferred_waiting.difference_update(stopped_preempted_reqs)
for request in continuing_reqs:
    self._enqueue_waiting_request(request)
```


这样做可以避免在遍历过程中修改 running / 各等待队列。

---

## 19. 构造 EngineCoreOutput

如果本轮有可返回内容，Scheduler 会构造：

```python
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
```


触发条件是：

```python
should_emit_output = bool(
    new_token_ids or pooler_output is not None or stopped
)
```


也就是说：

```text
有新 token；
或有 pooling output；
或请求停止；
才会产生 EngineCoreOutput。

KV / EC transfer params 只有在请求本轮已经产生可发送的
`EngineCoreOutput` 时才会随该输出返回；它们本身不会单独触发一条输出。
```

如果只是中间 prefill chunk，没有 token、没有 pooling、没有 stop，就不会返回 partial prefill output：

```python
# Invariant: EngineCore returns no partial prefill outputs.
assert not prompt_logprobs_tensors
assert prompt_token_id_logprobs is None
```


---

## 20. logprobs / prompt logprobs / NaN 统计

如果请求需要 sample logprobs，Scheduler 只记录行位置，不在循环里切片：

```python
if (
    request.sampling_params is not None
    and request.sampling_params.num_logprobs is not None
    and logprobs
):
    num_logprob_positions = len(new_token_ids)
```


循环结束后按 client 批量聚合：

```python
logprob_rows[request.client_index].append(
    (len(client_outputs), req_index, num_logprob_positions)
)
...
client_eco.packed_logprobs = logprobs.gather_requests(
    rows, len(client_eco.outputs)
)
```


prompt logprobs 通过：

```python
prompt_logprobs_tensors = prompt_logprobs_dict.get(req_id)
prompt_token_id_logprobs = prompt_token_id_logprobs_dict.get(req_id)
```


如果 Worker 报告 logits 中 NaN 数量：

```python
if num_nans_in_logits is not None and req_id in num_nans_in_logits:
    request.num_nans_in_logits = num_nans_in_logits[req_id]
```


这些信息都会被封装进 `EngineCoreOutput` / `EngineCoreOutputs`。

---

## 21. KV Connector finished_recving / finished_sending

处理完请求输出后，如果 Worker 返回了 KV connector output：

```python
if kv_connector_output:
    self._update_from_kv_xfer_finished(kv_connector_output)
```


`_update_from_kv_xfer_finished()` 中，如果有远端 KV load 完成：

```python
for req_id in kv_connector_output.finished_recving or ():
    assert req_id in self.requests
    self._kv_transfer_req_ids.discard(req_id)
    req = self.requests[req_id]
    if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
        self.finished_recving_kv_req_ids.add(req_id)
        self._set_kv_fetch_stage(req, KV_FETCH_COMPLETED_WAITING)
    else:
        assert RequestStatus.is_finished(req.status)
        self._aborted_kv_loads.discard(req_id)
        self._free_blocks(self.requests[req_id])
```


含义是：

```text
Worker 完成 remote KV load 后，Scheduler 不会立刻把请求 append 到 running；
它只是把 req_id 加入 finished_recving_kv_req_ids。
```

下一轮 `schedule()` 调度 waiting 时，会在：

```python
_handle_blocked_waiting_request()
```

中看到这个 req_id，然后调用 `_update_waiting_for_remote_kv()`，把请求从 `WAITING_FOR_REMOTE_KVS` 恢复成 `WAITING` 或 `PREEMPTED`。

如果是 KV save / send 完成：

```python
for req_id in kv_connector_output.finished_sending or ():
    self._free_blocks(self.requests[req_id])
```


这会释放之前因 connector async send 而延迟释放的 blocks，并从 `self.requests` 删除请求。

---

## 22. KV cache events 和 connector stats

`update_from_output()` 还会聚合 KV / EC connector stats。

Worker 侧 stats：

```python
kv_connector_stats = (
    kv_connector_output.kv_connector_stats if kv_connector_output else None
)
ec_connector_stats = (
    ec_connector_output.ec_connector_stats if ec_connector_output else None
)
```


Scheduler 侧 stats：

```python
scheduler_kv_connector_stats = self.connector.get_kv_connector_stats()
scheduler_ec_connector_stats = self.ec_connector.get_ec_connector_stats()
```


然后分别聚合。

KV cache events 来自 KV cache manager：

```python
events = self.kv_cache_manager.take_events()
```


也可能来自 connector：

```python
connector_events = list(self.connector.take_events())
```


最后发布：

```python
batch = KVEventBatch(ts=time.time(), events=events)
self.kv_event_publisher.publish(batch)
```


encoder cache 事件则通过 `_publish_ec_events()` 发布，并会带上 `scheduler_output.encoder_cache_events`（只有 epoch 匹配时才使用，避免 batch 在 encoder cache reset 之后完成时发布过期事件）。

---

## 23. 按 client_index 返回 EngineCoreOutputs

循环里每个 request 的输出先放入：

```python
outputs[request.client_index].append(...)
```


最后构造：

```python
engine_core_outputs = {
    client_index: EngineCoreOutputs(outputs=outs)
    for client_index, outs in outputs.items()
}
```


如果启用了 `finished_req_ids_dict`，还会给每个 client 附加 finished request ids：

```python
eco.finished_requests = finished_set
```


最后如果有 scheduler stats，会附加到其中一个 `EngineCoreOutputs`：

```python
eco.scheduler_stats = stats
```


最终返回：

```python
return engine_core_outputs
```


注意 stats 即使本轮没有任何请求输出也要返回，此时会创建 `engine_core_outputs[0]`。

---

## 24. 一个完整例子：普通 decode token 返回

假设：

```text
req-a 在 running 中；
本轮 SchedulerOutput 中 num_scheduled_tokens[req-a] = 1；
Worker 返回 sampled token [42]。
```

`update_from_output()` 过程：

```text
1. 从 req_ids 找到 req-a 的 batch row；
2. generated_token_ids = [42]；
3. 没有 scheduled_spec_token_ids，不做 spec 回退；
4. _update_request_with_output(req-a, [42], is_stale=False)；
5. append token 42；
6. check_stop 返回 False；
7. 构造 EngineCoreOutput(new_token_ids=[42])；
8. req-a 继续留在 self.running。
```

结果：

```text
客户端收到 token 42；
请求继续等待下一轮 decode。
```

---

## 25. 一个完整例子：达到 stop 后释放

假设：

```text
req-b 本轮返回 EOS token；
check_stop 返回 True；
req-b 不是 resumable 请求。
```

流程：

```text
1. append EOS token；
2. check_stop 设置 stopped=True；
3. finish_reason = request.get_finished_reason()；
4. _handle_stopped_request(req-b) 返回 True；
5. _free_request(req-b)：
   - aux_output_connector.request_finished(req-b)
   - _inflight_prefills.discard(req-b)
   - _connector_finished(req-b)
   - encoder_cache_manager.free(req-b)
   - finished_req_ids.add(req-b)
   - 如果不延迟释放，_free_blocks(req-b)
6. req-b 加入 stopped_running_reqs；
7. 循环结束后从 self.running 移除；
8. 返回带 finish_reason 的 EngineCoreOutput。
```

状态迁移：

```text
RUNNING
  → FINISHED_STOPPED / FINISHED_LENGTH / 其它 finished status
  → 释放资源
  → 从 running 移除
  → 从 self.requests 删除，或等待 connector async send 完成后删除
```

---

## 26. 一个完整例子：spec decode 部分接受

假设：

```text
本轮 scheduled_spec_decode_tokens[req-c] = 4 个 draft tokens；
num_sampled_tokens_per_step = 1；
Worker 返回 generated_token_ids 长度为 3。
```

则：

```text
num_accepted = len(generated_token_ids) - 1 = 2
num_rejected = 4 - 2 = 2
```

Scheduler 会执行：

```text
request.num_computed_tokens -= 2
如果 num_output_placeholders > 0：
  request.num_output_placeholders -= 2
```

然后再把 Worker 返回的 3 个 token append 到请求输出中。

这说明：

```text
spec decode 中 schedule 阶段先乐观推进，
update_from_output 阶段再按实际接受数修正。
```

---

## 27. 一个完整例子：async KV load 完成

假设：

```text
req-d 当前状态是 WAITING_FOR_REMOTE_KVS；
Worker 完成远端 KV load；
kv_connector_output.finished_recving = {req-d}。
```

`update_from_output()` 中：

```text
1. 调用 _update_from_kv_xfer_finished(kv_connector_output)；
2. 看到 req-d.status == WAITING_FOR_REMOTE_KVS；
3. self.finished_recving_kv_req_ids.add(req-d)。
```

本轮不会马上把 req-d 放入 running。

下一轮 `schedule()` 中：

```text
1. 从等待队列（kv_holding_waiting 优先）选中 req-d；
2. _handle_blocked_waiting_request(req-d)；
3. req-d 在 finished_recving_kv_req_ids 中；
4. _update_waiting_for_remote_kv(req-d)；
5. status 恢复为 WAITING 或 PREEMPTED；
6. 后续再按 waiting → running 流程调度。
```

---

## 28. 一个完整例子：streaming request 等下一段输入

假设：

```text
req-e 是 resumable / streaming request；
当前 chunk 生成到了 stop；
streaming_queue 暂时为空。
```

`_handle_stopped_request()` 会：

```text
1. 把在途输出标记为 stale，进度回退到 safe frontier；
2. request.status = WAITING_FOR_STREAMING_REQ；
3. num_waiting_for_streaming_input += 1；
4. return False，表示请求还没有真正 finished。
```

随后 `update_from_output()` 把 req-e 放进 `continuing_reqs`，循环结束后：

```text
5. _enqueue_waiting_request(req-e)；
6. 因为是 blocked waiting status，同时加入 deferred_waiting；
7. 按是否持有 KV blocks 放进对应等待队列。
```

所以：

```text
这类 stop 不是最终结束；
请求会等待 add_request() 收到同 request_id 的下一段输入后继续。
```

---

## 29. 容易疑惑的点

### 29.1 `update_from_output()` 会处理所有 running 请求吗？

不会。

它只处理：

```python
scheduler_output.num_scheduled_tokens
```

中的请求。

仍在 `self.running` 里但本轮没有被调度的请求，没有 Worker 输出要处理。

### 29.2 prefill chunk 为什么没有输出？

prefill chunk 的主要作用是计算 KV Cache。

中间 prefill chunk 通常不会 sampled token，因此不会返回 partial prefill output。

源码中也有断言：

```text
EngineCore returns no partial prefill outputs.
```


### 29.3 为什么 schedule 先增加 `num_computed_tokens`，update 再回退？

为了避免 async / PP 场景重复调度。

Scheduler 先乐观认为发出去的 token 已经进入计算进度；如果后续发现 spec token 被拒绝或 KV load 失败，再在 `update_from_output()` 中修正。

### 29.4 请求 stop 后一定马上从 `self.requests` 删除吗？

不一定。

如果 KV Connector 需要异步保存 / 发送 KV，请求可能 finished 但仍暂留在 `self.requests`。普通 deferred free 只延迟 KV block 归还 block pool；走到 `_free_blocks()` 时，请求索引已经会从 `self.requests` 删除。

真正删除发生在：

```python
del self.requests[request.request_id]
```


### 29.5 `finished_recving` 后为什么不立刻进入 running？

`finished_recving` 只表示远端 KV load 完成。

Scheduler 会先记录：

```python
finished_recving_kv_req_ids.add(req_id)
```

下一轮 schedule 再通过 `_handle_blocked_waiting_request()` 把请求从 `WAITING_FOR_REMOTE_KVS` 恢复为 `WAITING` / `PREEMPTED`。

### 29.6 stop 是否一定表示请求结束？

不一定。

对于 resumable / streaming 请求，stop 可能只是当前 input chunk 结束。

如果还有下一段输入，Scheduler 会更新 session；如果没有，就进入 `WAITING_FOR_STREAMING_REQ`。

---

## 30. 从“回答问题”的角度总结

如果要问：

```text
Worker 执行完后，Scheduler 如何更新请求状态、释放 block、返回输出？
```

Scheduler 的回答是：

```text
通过 update_from_output() 把 SchedulerOutput 和 ModelRunnerOutput 对齐。

它会处理 Worker 返回的 sampled tokens、pooling outputs、logprobs、KV connector outputs，
回收 `num_in_flight_tokens`，修正 spec decode 中被拒绝的 draft tokens，
释放已经安全的 encoder inputs 和 deferred blocks，
append 输出 token 并检查 stop，
对真正 finished 的请求调用 _free_request()，拿到 KV / EC transfer params，
最后构造按 client_index 分组的 EngineCoreOutputs 返回给上层。
```

状态闭环是：

```text
schedule()
  → _update_after_schedule() 乐观推进 num_computed_tokens
  → Worker forward
  → update_from_output()
  → in-flight 回收 / append token / spec 回退 / grammar 推进 / KV transfer 状态更新
  → stop 则 _handle_stopped_request()
  → finished 则 _free_request()
  → 返回 EngineCoreOutputs
```

---

## 31. 最关键流程图

```text
update_from_output()
  │
  ├─ 读取 ModelRunnerOutput
  │    ├─ sampled_token_ids
  │    ├─ logprobs / prompt_logprobs
  │    ├─ pooler_output
  │    ├─ num_drafted_tokens_per_req / num_verified_tokens_per_req
  │    └─ kv_connector_output / ec_connector_output
  │
  ├─ deferred free / deferred async load
  │    ├─ _drain_deferred_frees()
  │    └─ _drain_deferred_loads()
  │
  ├─ KV load failure
  │    ├─ _handle_failed_recving()
  │    └─ _handle_invalid_blocks()
  │
  ├─ for req_id in scheduler_output.num_scheduled_tokens
  │    ├─ 跳过已 finished / aborted / 失效请求
  │    ├─ 取 generated_token_ids
  │    ├─ spec decode accepted / rejected 修正
  │    ├─ _free_encoder_inputs()
  │    ├─ _update_request_with_output()
  │    │    ├─ append_output_token_ids
  │    │    └─ check_stop
  │    ├─ pooling output 结束 pooling request
  │    ├─ structured_output_manager.accept_tokens()
  │    ├─ stopped ?
  │    │    ├─ _handle_stopped_request()
  │    │    └─ finished ? _free_request()
  │    ├─ 提取 logprobs / prompt logprobs / aux output
  │    └─ 构造 EngineCoreOutput
  │
  ├─ 批量移除 stopped running / waiting 请求，重新入队 continuing 请求
  ├─ 处理 grammar / encoder mismatch / failed KV load error 输出
  ├─ _update_from_kv_xfer_finished()
  │    ├─ finished_recving → finished_recving_kv_req_ids
  │    └─ finished_sending → _free_blocks()
  ├─ 收集 KV / EC events、connector stats、perf stats
  └─ 返回 dict[client_index, EngineCoreOutputs]
```

---

## 32. 最关键的判断公式

```text
本轮处理哪些请求：
  for req_id in scheduler_output.num_scheduled_tokens

取 Worker 输出：
  req_index = req_indices[req_id]  # req_indices 由 model_runner_output.req_ids 构建
  generated_token_ids = sampled_token_ids[req_index]

spec decode：
  num_accepted = max(len(generated_token_ids) - num_sampled_tokens_per_step, 0)
  num_rejected = len(scheduled_spec_token_ids) - num_accepted
  request.num_computed_tokens -= num_rejected        # if not output_is_stale
  request.num_output_placeholders -= num_rejected    # if > 0

append token：
  request.append_output_token_ids(output_token_id)
  stopped = check_stop(request, max_model_len)

streaming / resumable：
  stopped and resumable and no next input
    → WAITING_FOR_STREAMING_REQ
    → continuing_reqs → _enqueue_waiting_request()

真正 finished：
  finished = _handle_stopped_request(request)
  if finished:
      kv_transfer_params, ec_transfer_params = _free_request(request)

删除请求：
  _free_blocks(request)
    → _free_request_blocks(request)
    → del self.requests[request_id]

远端 KV load 完成：
  kv_connector_output.finished_recving
    → finished_recving_kv_req_ids.add(req_id)
    → 下一轮 schedule 由 _handle_blocked_waiting_request() 恢复

远端 KV send 完成：
  kv_connector_output.finished_sending
    → _free_blocks(request)
```

---

## 33. 和前面问题的关系

前几篇讲的是 Scheduler 如何把请求发出去：

```text
01_request_states.md：请求在哪些队列和状态中
02_token_budget.md：本轮最多能调度多少 token
03_running_decode_prefill.md：running 请求如何继续推进
04_waiting_to_running.md：waiting 请求如何进入 running
05_prefix_and_external_kv_hits.md：cache 命中如何减少计算
06_kv_block_allocation_and_preemption.md：KV block 如何分配与抢占
07_auxiliary_scheduling_features.md：encoder / grammar / spec / LoRA 等如何插入调度
```

本篇讲的是 Scheduler 如何把结果收回来：

```text
Worker 执行 SchedulerOutput 后，
Scheduler 如何处理真实输出、修正乐观状态、推进请求状态机、释放资源、返回 EngineCoreOutputs。
```

至此，一个请求的主生命周期闭环就是：

```text
add_request
  → waiting
  → schedule
  → running
  → SchedulerOutput
  → Worker / ModelRunner
  → ModelRunnerOutput
  → update_from_output
  → 继续 running / 回到 waiting / finished free
```
