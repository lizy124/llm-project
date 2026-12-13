# 06. 请求结束后 KV 如何保存到外部 KVPool？

源码位置：

- `vllm/v1/core/sched/scheduler.py`
- `vllm/v1/core/sched/output.py`
- `vllm/v1/worker/gpu/kv_connector.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/outputs.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/base.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/lmcache_connector.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_scheduler.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/nixl/push_scheduler.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/nixl/push_worker.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/offloading/worker.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/offloading_connector.py`
- `vllm/model_executor/layers/attention/kv_transfer_utils.py`

本文梳理请求结束时 external KV save 的完整路径：Scheduler 如何在释放请求前调用 connector，connector 如何决定是否延迟释放 blocks，Worker 侧如何执行 KV 保存 / 发送，以及 `finished_sending` 如何让 Scheduler 最终释放 KV blocks。

---

## 1. 一句话回答

请求结束后，Scheduler 不会直接无条件释放 KV blocks；如果配置了 KV Connector，它会先调用 connector 的 `request_finished()` / `request_finished_all_groups()`，让 connector 有机会把本地 KV blocks 保存或发送到外部 KVPool / 远端节点。

主链路是：

```text
Scheduler.update_from_output()
  → request stop
  → _handle_stopped_request()
  → _free_request()
      → _connector_finished()
          → finalize_partial_tail_offloads()（仅 producer）
          → remove_skipped_blocks()
          → get_block_ids_for_computed_tokens()
          → connector.request_finished(...)
             或 connector.request_finished_all_groups(...)
          → kv_checksum.request_finished(...)
      → connector_delay_free_blocks ? 暂不释放 : _free_blocks()
  → 下一轮 schedule()
      → connector.build_connector_meta()
      → SchedulerOutput.kv_connector_metadata
  → Worker / ModelRunner execute_model()
      → handle_preemptions() / pre_forward()
      → start_load_kv() / wait_for_layer_load() / save_kv_layer() / wait_for_save()
      → post_forward() → get_transfer_results()
      → ModelRunnerOutput.kv_connector_output.finished_sending
  → Scheduler.update_from_output()
      → _update_from_kv_xfer_finished()
      → _free_blocks()
```

所以：

```text
request_finished() 是 Scheduler 侧“请求结束、blocks 即将释放前”的保存决策点；
finished_sending 是 Worker 侧“异步保存/发送已完成，可以最终释放 blocks”的回执。
```

---

## 2. 本文要回答的问题

```text
请求什么时候触发 external KV save？
Scheduler._free_request() 和 _connector_finished() 做什么？
request_finished() / request_finished_all_groups() 返回什么？
connector_delay_free_blocks 如何影响 block 释放？
Worker 侧 KV save 在哪里发生？
finished_sending 如何回到 Scheduler？
NIXL push / LMCache / Offloading 的 save 语义有什么差异？
KV save 和 prefix cache / sliding window / deferred free 有什么关系？
```

---

## 3. 最小心智模型

可以把 external KV save 分成两类：

```text
A. 请求结束时保存 / 发送：
   Scheduler 在 _free_request() 里调用 connector.request_finished*()；
   connector 如果要异步保存，就返回 delay_free_blocks=True；
   Scheduler 暂时保留 request 和 blocks，等 finished_sending 后释放。

B. 执行过程中逐步 store：
   Worker 在 attention forward 后调用 connector.save_kv_layer()；
   connector 在 forward context 退出时 wait_for_save() 或把完成信息通过 worker meta 回传；
   Scheduler 根据 connector 类型维护 store job / flush / block reuse 安全。
```

本文标题里的“请求结束后保存”主要指 A，但实际 vLLM connector API 同时支持 A 和 B。

这里有两个容易混淆的点：

```text
1. request_finished*() 发生在 Scheduler 认为请求生成结束之后。

   这里的“请求结束”只表示：这个 request 不再继续生成 token。
   它不表示：request 的 KV blocks 已经释放，也不表示 KV save/send 已完成。

   如果 connector 返回 delay_free_blocks=True，Scheduler 会继续保留这些 blocks，
   后续通过 SchedulerOutput.kv_connector_metadata 把 save/send 计划交给
   Worker / ModelRunner 侧 connector 执行。

2. finished_sending 不是 Worker 直接调用 Scheduler 方法。

   Worker / ModelRunner 侧 connector 在 get_transfer_results(...) 中得到发送完成的 request ids，
   填入 ModelRunnerOutput.kv_connector_output.finished_sending；
   Scheduler 在下一次 update_from_output() 中消费这个 KVConnectorOutput，
   再调用 _free_blocks() 释放对应 request 的本地 blocks。
```

因此，完整心智模型应当是：

```text
某个 scheduler step 的 Worker forward 产出 sampled token
  → Scheduler.update_from_output() 处理输出
  → 发现 request 满足 stop / max_tokens / EOS
  → Scheduler 标记 request finished
  → Scheduler 调用 connector.request_finished*()
  → connector 登记：这个已结束 request 的 KV blocks 需要保存 / 发送
  → connector 返回 delay_free_blocks=True，Scheduler 暂不释放 blocks
  → 后续 SchedulerOutput 携带 save/send metadata
  → Worker / ModelRunner 侧 connector bind_connector_metadata(...)
  → attention forward 后调用 save_kv_layer(...)
  → wait_for_save() 提交保存 / 发送
  → post_forward() 里 get_transfer_results(...) 生成 finished_sending
  → ModelRunnerOutput.kv_connector_output 回传 Scheduler
  → Scheduler._update_from_kv_xfer_finished() 释放 blocks
```

一句话记忆：

```text
request finished = 不再继续生成 token；
不等于 KV blocks 已释放，也不等于 KV save/send 已完成。
```

---

## 4. KV Connector 抽象层如何定义 save

抽象定义在：`vllm/distributed/kv_transfer/kv_connector/v1/base.py`。

文件顶部注释把接口分成 Scheduler-side 和 Worker-side。

### 4.1 Scheduler 侧请求结束钩子

`KVConnectorBase_V1` 注释说明：

```text
request_finished() - called once when a request is finished,
with the computed kv cache blocks for the request.
Returns whether KV cache should be freed now or if the
connector now assumes responsibility for freeing the blocks asynchronously.
```

普通单 group 接口：

```python
def request_finished(
    self,
    request: Request,
    block_ids: list[int],
) -> tuple[bool, dict[str, Any] | None]:
```

位置：`vllm/distributed/kv_transfer/kv_connector/v1/base.py` 中的 `KVConnectorBase_V1.request_finished()`。

HMA / 多 KV group 接口定义在 `SupportsHMA` mixin 上，Scheduler 通过 `isinstance(self.connector, SupportsHMA)` 分支决定是否调用它：

```python
def request_finished_all_groups(
    self,
    request: "Request",
    block_ids: tuple[list[int], ...],
) -> tuple[bool, dict[str, Any] | None]:
```

位置：`vllm/distributed/kv_transfer/kv_connector/v1/base.py` 中的 `SupportsHMA.request_finished_all_groups()`；调用分支见 `vllm/v1/core/sched/scheduler.py` 中的 `Scheduler._connector_finished()`。

返回值含义：

```text
(bool delay_free_blocks, dict | None kv_transfer_params)

bool=True：connector 正在异步 save/send，Scheduler 不能立即释放 blocks；
bool=False：connector 不需要保留 blocks，Scheduler 可以正常释放；
kv_transfer_params：随 EngineCoreOutput 返回给上层，用于远端 decode/prefill 后续请求。
```

HMA 接口注释还补充了一条语义：

```text
Called exactly once when a request has finished for all kv cache groups,
before its blocks are freed for each group.
```

### 4.2 Worker 侧保存接口

Worker-side 抽象里有：

```text
save_kv_layer() - starts saving KV for layer i (maybe async)
wait_for_save() - submits saves and performs required synchronization
get_finished() - called with ids of finished requests, returns ids of requests that have completed async sending/recving
get_transfer_results() - returns async send/receive completions and receive failures in one snapshot
```

接口定义：

```python
def save_kv_layer(
    self,
    layer_name: str,
    kv_layer: torch.Tensor,
    attn_metadata: AttentionMetadata,
    **kwargs: Any,
) -> None:
```

```python
def wait_for_save(self):
```

```python
def get_finished(
    self, finished_req_ids: set[str]
) -> tuple[set[str] | None, set[str] | None]:
```

```python
def get_transfer_results(
    self, finished_req_ids: set[str]
) -> KVConnectorTransferResults:
```

位置：`vllm/distributed/kv_transfer/kv_connector/v1/base.py` 中 `KVConnectorBase_V1` 的 Worker-side methods。

`wait_for_save()` 的注释明确了保存的两种合法策略：

```text
Async saves must retain their source blocks until completion is reported to the scheduler.
Otherwise, wait for saves to finish before returning.
```

`get_finished()` 的注释明确了 finished_sending 的报告规则：

```text
Report each completed send only once per worker.
A connector reporting sends earlier must defer their release in update_connector_output() until
request_finished() and discard completions for requests whose blocks have already been freed.
```

---

## 5. 请求正常结束时的 Scheduler 主链路

### 5.1 update_from_output 中检测 stopped

模型执行结束后，Scheduler 在 `update_from_output()` 中遍历本轮调度请求。

入口：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.update_from_output()`。

当请求生成新 token 后，会更新请求状态并检查 stop：

```python
if new_token_ids:
    new_token_ids, stopped = self._update_request_with_output(
        request, new_token_ids
    )
elif request.pooling_params and pooler_output is not None:
    request.status = RequestStatus.FINISHED_STOPPED
    stopped = True
```

如果 stopped：

```python
if stopped:
    finish_reason = request.get_finished_reason()
    finished = self._handle_stopped_request(request)
    if finished:
        kv_transfer_params, ec_transfer_params = self._free_request(request)
```

含义：

```text
请求 stop 后不会马上 del request；
先经过 _handle_stopped_request()；
只有确认是真的 finished，才进入 _free_request()。
```

### 5.2 resumable / streaming 请求不一定马上 finished

`_handle_stopped_request()`：

```python
def _handle_stopped_request(self, request: Request) -> bool:
    """Return True if finished (can be False for resumable requests)."""
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler._handle_stopped_request()`。

如果请求不是 resumable，直接返回 True。

如果是 streaming session，还有下一段输入，则会更新 session 并重新入队，不触发最终释放。

所以：

```text
只有请求真正结束时，才会触发 _free_request() 和 connector.request_finished*()。
```

---

## 6. abort / 外部 finish 时的 Scheduler 主链路

除了正常生成 stop，API server 断连、abort、错误等会走 `finish_requests()`。

入口：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.finish_requests()`。

`finish_requests()` 会：

```text
1. 从 running / waiting / kv_holding_waiting / async_kv_waiting / deferred_waiting 中移除请求；
2. 设置 request.status = finished_status；
3. 调用 _free_request(request, delay_free_blocks=...)
```

关键代码：

```python
for request in valid_requests:
    delay_free_blocks = False
    if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
        # A deferred load never started, so it will not report done.
        delay_free_blocks = (
            self.deferred_loads.pop(request.request_id, None) is None
            and request.request_id not in self.finished_recving_kv_req_ids
        )
        self.finished_recving_kv_req_ids.discard(request.request_id)
        self.failed_recving_kv_req_ids.discard(request.request_id)

    request.status = finished_status
    self._free_request(request, delay_free_blocks=delay_free_blocks)
    if delay_free_blocks:
        self._aborted_kv_loads.add(request.request_id)
```

如果请求正在 `WAITING_FOR_REMOTE_KVS`，abort 时可能还在异步 load，本地 blocks 不能立即释放。

这和 save 的延迟释放是同一种安全原则：

```text
只要外部 transfer 还可能读写这些 blocks，就不能把 blocks 还给 BlockPool。
```

---

## 7. _free_request() 做什么

核心代码：

```python
def _free_request(
    self, request: Request, delay_free_blocks: bool = False
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    assert request.is_finished()

    if self.aux_output_connector is not None:
        self.aux_output_connector.request_finished(request)
    self._inflight_prefills.discard(request)
    self._unreserve_parked(request)
    self._set_kv_fetch_stage(request, None)
    connector_delay_free_blocks, kv_xfer_params = self._connector_finished(request)

    # EC Connector: mirror the KV hook. The contract requires firing
    # before the encoder cache is freed so the connector can inspect
    # per-request state ...
    ec_xfer_params: dict[str, Any] | None = None
    if self.ec_connector is not None:
        ec_delay_free, ec_xfer_params = self.ec_connector.request_finished(request)
        connector_delay_free_blocks |= ec_delay_free

    self.encoder_cache_manager.free(request)
    self._pending_encoder_input_ids.pop(request.request_id, None)
    request_id = request.request_id
    self.finished_req_ids.add(request_id)
    if self.finished_req_ids_dict is not None:
        self.finished_req_ids_dict[request.client_index].add(request_id)

    if connector_delay_free_blocks:
        self._kv_transfer_req_ids.add(request_id)
    delay_free_blocks |= connector_delay_free_blocks
    if not delay_free_blocks:
        self._free_blocks(request)

    return kv_xfer_params, ec_xfer_params
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler._free_request()`。

它做六件事：

```text
1. 清理 in-flight prefill 记账与 parked 预留；
2. 调用 _connector_finished()，让 KV connector 决定是否保存/发送 KV；
3. 若配置 EC connector，也在 encoder cache 释放前调用 EC request_finished() 并合并 delay 标志；
4. 释放 encoder cache；
5. 记入 finished_req_ids（会进入 SchedulerOutput.finished_req_ids）；
6. 如果不需要延迟释放 blocks，就调用 _free_blocks()。
```

注意：

```text
finished_req_ids 会加入 SchedulerOutput.finished_req_ids，通知 Worker 清理请求状态；
但如果 connector_delay_free_blocks=True，请求仍保留在 self.requests 里，直到 finished_sending 回来，
同时它会被记进 _kv_transfer_req_ids，让 SchedulerOutput.has_pending_kv_transfers 保持为真。
```

---

## 8. _connector_finished() 做什么

入口：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler._connector_finished()`。

### 8.1 没有 connector 时直接返回

```python
if self.connector is None:
    return False, None
```

含义：

```text
没有 KV connector，就没有 external KV save，blocks 走普通释放流程。
```

### 8.2 producer 侧 partial tail 收尾

```python
finished_partial_tails: list[tuple[int, int, int]] = []
kv_transfer_config = self.vllm_config.kv_transfer_config
if kv_transfer_config is not None and kv_transfer_config.is_kv_producer:
    finished_partial_tails = (
        self.kv_cache_manager.finalize_partial_tail_offloads(request)
    )
```

这部分只在 KV producer 侧存在：把尚未收尾的 partial-tail offload 源登记给 connector。

```python
partial_tail_delay = False
if finished_partial_tails:
    partial_tail_delay = self.connector.register_finished_partial_tail(
        request,
        block_ids,
        finished_partial_tails,
    )
```

`register_finished_partial_tail()` 返回 True 表示 connector 接手这些源，请求 blocks 必须保留到 `get_finished()` 报告完成。最终返回值是 `delay_free or partial_tail_delay`。

### 8.3 先移除窗口外 blocks

```python
# Free any out-of-window prefix blocks before we hand the block table to
# the connector, on the processed-token basis (see `allocate_slots`).
self.kv_cache_manager.remove_skipped_blocks(
    request_id=request.request_id,
    processed_computed_tokens=max(
        0, request.num_computed_tokens - request.num_in_flight_tokens
    ),
    num_prompt_tokens=request.num_prompt_tokens,
)
```

这个步骤很关键：

```text
在把 block table 交给 connector 之前，先让 KVCacheManager 清理 attention 不再需要的 skipped blocks；
例如 sliding window / chunked local attention / Mamba 可能不需要保存整个历史序列的所有 blocks。
```

这里用的是 processed-token basis：`num_computed_tokens` 里可能含尚未真正落盘的 in-flight token，必须先减掉。

### 8.4 读取 request 当前 block_ids

```python
block_ids = self.kv_cache_manager.get_block_ids_for_computed_tokens(
    request_id=request.request_id,
    num_computed_tokens=request.num_computed_tokens,
)
```

此时拿到的是：

```text
request 结束时仍然归它持有、且位于 request.num_computed_tokens 已计算范围内、connector 应该看到的 KV block table。
```

### 8.5 根据是否 SupportsHMA 选择接口

如果 connector 不支持 HMA：

```python
assert len(self.kv_cache_config.kv_cache_groups) == 1
delay_free, kv_xfer_params = self.connector.request_finished(
    request, block_ids[0]
)
```

如果支持 HMA：

```python
delay_free, kv_xfer_params = self.connector.request_finished_all_groups(
    request, block_ids
)
```

源码注释也说明这条单 group 路径是待废弃的兼容路径：

```text
NOTE(Kuntai): We should deprecate this code path after we enforce
all connectors to support HMA.
```

因此：

```text
单 group 旧接口：request_finished(request, list[int])
多 group / HMA 接口：request_finished_all_groups(request, tuple[list[int], ...])
```

### 8.6 M-RoPE delta 与 KV checksum

```python
if kv_xfer_params is not None and request.mrope_position_delta is not None:
    kv_xfer_params = {
        **kv_xfer_params,
        MROPE_POSITION_DELTA_KEY: request.mrope_position_delta,
    }
if self.kv_checksum is not None:
    self.kv_checksum.request_finished(request, kv_xfer_params)
return delay_free or partial_tail_delay, kv_xfer_params
```

含义：

```text
如果请求带 M-RoPE 位置增量，Scheduler 会把它塞进 kv_transfer_params，
让没有多模态输入的 decode 实例也能摆对位置；
启用 KV checksum 时，还要把本请求的 checksum 记录交给 checksum 模块。
```

---

## 9. connector_delay_free_blocks 如何影响释放

`_connector_finished()` 返回的第一个值会并入 `delay_free_blocks`：

```python
delay_free_blocks |= connector_delay_free_blocks
if not delay_free_blocks:
    self._free_blocks(request)
```

如果为 False：

```text
Scheduler 立即调用 _free_blocks(request)
  → _free_request_blocks(request)
  → del self.requests[request_id]
```

`_free_blocks()`：

```python
def _free_blocks(self, request: Request):
    assert request.is_finished()
    self._free_request_blocks(request)
    del self.requests[request.request_id]
    self._kv_transfer_req_ids.discard(request.request_id)
```

如果为 True：

```text
Scheduler 不调用 _free_blocks()；
request 继续留在 self.requests；
blocks 继续被 request 持有；
等待后续 Worker 汇报 finished_sending；
_update_from_kv_xfer_finished() 再调用 _free_blocks()。
```

这就是 external KV save 的核心安全机制：

```text
异步保存期间，GPU block 不能被 BlockPool 重新分配，否则外部 transfer 可能读到被覆盖的数据。
```

---

## 10. Worker 侧如何执行 KV save / send

### 10.1 SchedulerOutput 携带 connector metadata

每轮 schedule 末尾，如果有 connector：

```python
meta = self._build_kv_connector_meta(self.connector, scheduler_output)
scheduler_output.kv_connector_metadata = meta
```

`_build_kv_connector_meta()` 本质调用：

```python
return connector.build_connector_meta(scheduler_output)
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler._build_kv_connector_meta()`。

所以请求结束后，如果 connector 在 `request_finished()` 里记录了“要保存/发送哪些 blocks”，这些状态会在下一轮 `build_connector_meta()` 里进入 `SchedulerOutput.kv_connector_metadata`。

### 10.2 GPU ModelRunner 绑定 metadata 并执行 connector 生命周期

`vllm/v1/worker/gpu/model_runner.py` 的 `execute_model()` 一开始先处理 preemption / evicted blocks：

```python
# Drain transfers that still read pages this step may reuse.
self.kv_connector.handle_preemptions(scheduler_output)
```

真正 forward 前后由 connector 自己的钩子包住：

```python
self.kv_connector.pre_forward(
    scheduler_output, input_batch, attn_metadata=attn_metadata
)
model_output = ...   # forward
...
# Post-step KV connector related operations.
kv_connector_output = self.kv_connector.post_forward(finished_req_ids)
```

如果本轮没有 token 需要 forward，但仍有 KV transfer 要推进：

```python
if scheduler_output.total_num_scheduled_tokens == 0:
    # No need to run the model.
    empty_output = self.kv_connector.no_forward(scheduler_output)
    output = self._merge_ec_connector_no_forward(
        scheduler_output, empty_output
    )
    return self.kv_connector.add_kv_checksums(output)
```

这说明：

```text
KV save/load 可以在 0-token step 中推进；
execute_model 不一定等于模型 forward，它也承担 connector transfer 驱动。
```

### 10.3 ActiveKVConnector 的 pre_forward / post_forward 做什么

入口：`vllm/v1/worker/gpu/kv_connector.py` 中的 `ActiveKVConnector`。

`pre_forward()` 核心：

```python
self._has_pending_transfers = scheduler_output.has_pending_kv_transfers
kv_connector_metadata = scheduler_output.kv_connector_metadata
assert kv_connector_metadata is not None
self.kv_connector.bind_connector_metadata(kv_connector_metadata)
self._pending_load_kwargs = self._build_load_kwargs(
    scheduler_output, input_batch, attn_metadata
)
if self.kv_checksum_worker is not None:
    self.kv_checksum_worker.bind(scheduler_output.kv_checksum_scheduled)

self._has_sync_loads = scheduler_output.has_sync_kv_loads
if self._has_sync_loads:
    # Leave the loads' failures to this step's post_forward().
    self._polls_paused = True
    # Sync loads need to run before this step's forward.
    self._start_load_kv()
# Otherwise start the async load after forward to keep submission
# off the critical path.
```

`post_forward()` 核心：

```python
if self._pending_load_kwargs is not None:
    self._start_load_kv()

if not defer_finalize:
    self.kv_connector.wait_for_save()
transfer_results = self.kv_connector.get_transfer_results(finished_req_ids)
output = self._build_transfer_output(transfer_results)
output.kv_connector_worker_meta = (
    self.kv_connector.build_connector_worker_meta()
)
...
output.kv_connector_stats = self.kv_connector.get_kv_connector_stats()
output.kv_cache_events = self.kv_connector.get_kv_connector_kv_cache_events()
...
if not defer_finalize:
    self.kv_connector.clear_connector_metadata()
return output
```

这里几个点很重要：

```text
1. start_load_kv() 名字偏 load，但它是 connector 每轮唯一的“推进 transfer”入口，
   很多 connector 也借这个入口提交 save / send；
2. attention wrapper 会在 forward 前调用 wait_for_layer_load(layer_name)，在 forward 后调用 save_kv_layer()；
3. post_forward() 里的 wait_for_save() 保证必要保存已提交 / 完成，避免 KV buffer 被覆盖；
4. 有 speculator（draft 模型）时 ModelRunner 会传 defer_finalize=True，
   这里跳过 wait_for_save/clear，等 draft 也跑完后由 finalize_step() 补上；
5. no-forward step 同样走 pre_forward() / post_forward()，只是没有模型 forward；
6. 开启 transfer polling 时，完成结果会先被 hold，由输出按 step 顺序取走，
   保证 Scheduler 看到的结果顺序与 step 顺序一致。
```

`finalize_step()`：

```python
def finalize_step(self) -> None:
    if self._disabled:
        return
    self.kv_connector.wait_for_save()
    self.kv_connector.clear_connector_metadata()
```

### 10.4 attention wrapper 在 forward 前等待 load、forward 后保存

attention 层的 KV transfer wrapper 是一个装饰器 `maybe_transfer_kv_layer`：

```python
# Wait for KV layer on entry
connector.wait_for_layer_load(layer_name)

# Execute the function
result = func(*args, **kwargs)

# Save KV cache layer on exit
connector.save_kv_layer(layer_name, kv_cache, attn_metadata)
```

位置：`vllm/model_executor/layers/attention/kv_transfer_utils.py` 中的 `maybe_transfer_kv_layer()`。

它在这些情况下直接透传、不做任何 transfer：

```text
没有 kv transfer group，或不是 v1 kv transfer group；
该层取不到 attn_metadata；
connector 当前没有绑定 metadata（has_connector_metadata() 为假）。
```

也就是说：

```text
逐层 save 的时间点在该 attention layer 计算完、KV 已经写入 paged KV cache 之后；逐层 load 的等待点在该 layer forward 之前。
```

---

## 11. finished_sending 如何回到 Scheduler

### 11.1 Worker 输出 KVConnectorOutput

`KVConnectorOutput` 定义：

```python
@dataclass(slots=True)
class KVConnectorOutput:
    # [req_ids]
    finished_sending: set[str] | None = None
    finished_recving: set[str] | None = None
    kv_connector_stats: KVConnectorStats | None = None
    kv_cache_events: KVConnectorKVEvents | None = None
    kv_connector_worker_meta: KVConnectorWorkerMetadata | None = None
    # IDs of externally computed KV blocks that failed to load.
    # Requests referencing these blocks should be rescheduled to recompute them
    invalid_block_ids: set[int] = field(default_factory=set)
    # Receive failures keyed by request identity. This remains unambiguous for
    # hybrid/multi-pool cache layouts where numeric block IDs overlap.
    failed_recving: set[str] = field(default_factory=set)
    ...
    expected_finished_count: int = 0
    # KV checksum records produced this step, concatenated across workers.
    kv_checksums: list[KVChecksumRecord] | None = None
```

其中 `expected_finished_count` 用于 handshake-based connector（例如 NIXL）告知 output aggregator 每个请求应等待多少个 send/recv 完成通知。

位置：`vllm/v1/outputs.py` 中的 `KVConnectorOutput`。

这个对象会挂在 `ModelRunnerOutput.kv_connector_output` 上返回 Scheduler。

### 11.2 Scheduler.update_from_output 消费 kv_connector_output

`update_from_output()` 里取出：

```python
kv_connector_output = model_runner_output.kv_connector_output
```

最后更新 connector 状态：

```python
# KV Connector: update state for finished KV Transfers.
if kv_connector_output:
    self._update_from_kv_xfer_finished(kv_connector_output)
```

### 11.3 _update_from_kv_xfer_finished 释放 delayed blocks

先让 Scheduler-side connector 消费 Worker 输出：

```python
if self.connector is not None:
    self.connector.update_connector_output(kv_connector_output)
```

然后处理 finished_recving：

```python
for req_id in kv_connector_output.finished_recving or ():
    ...
    if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
        self.finished_recving_kv_req_ids.add(req_id)
        self._set_kv_fetch_stage(req, KV_FETCH_COMPLETED_WAITING)
    else:
        assert RequestStatus.is_finished(req.status)
        self._aborted_kv_loads.discard(req_id)
        self._free_blocks(self.requests[req_id])
```

再处理 finished_sending：

```python
for req_id in kv_connector_output.finished_sending or ():
    logger.debug("Finished sending KV transfer for request %s", req_id)
    assert req_id in self.requests
    self._free_blocks(self.requests[req_id])
```

所以：

```text
finished_sending 是释放 request blocks 的最终信号；
它必须对应之前 request_finished*() 返回 delay_free_blocks=True 的请求。
```

---

## 12. NIXL push 模式：请求结束后真正异步 WRITE

NIXL push 是最符合“请求结束后 KV 保存/发送”的例子。

### 12.1 facade 转发 request_finished_all_groups

`NixlBaseConnector` 支持 HMA：

```python
class NixlBaseConnector(KVConnectorBase_V1, SupportsHMA):
```

`request_finished_all_groups()` 直接转发给 scheduler 侧实现：

```python
def request_finished_all_groups(
    self,
    request: "Request",
    block_ids: tuple[list[int], ...],
) -> tuple[bool, dict[str, Any] | None]:
    assert self.connector_scheduler is not None
    return self.connector_scheduler.request_finished(request, block_ids)
```

位置：`vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py`。

### 12.2 Push Scheduler 在 request_finished 中记录 finished blocks

入口：`vllm/distributed/kv_transfer/kv_connector/v1/nixl/push_scheduler.py` 中的 `NixlPushConnectorScheduler.request_finished()`。

关键逻辑：

```python
if not params:
    return False, None

is_p_node = bool(params.get("do_remote_decode"))

self._stop_heartbeat(request.request_id)
self._push_registration_deadlines.pop(request.request_id, None)

if params.get("do_remote_prefill"):
    # do_remote_prefill 仍为 True 说明 update_state_after_alloc 从未执行，
    # 请求在能被调度前就被 abort 了。为了不让 P 侧 prefill blocks 被搁置，
    # 这里仍登记一个空 recv，让 worker 发出 notif 通知 P 释放。
    params["remote_block_ids"] = ()
    self._reqs_need_recv[request.request_id] = (request, [], (), False)
    params["do_remote_prefill"] = False
    return False, None

# Push connector only acts on the P-side terminal path; D-side
# finishing without a remote prefill is a no-op.
if not is_p_node:
    return False, None

transfer_id = None
if request.status in (
    RequestStatus.FINISHED_LENGTH_CAPPED,
    RequestStatus.FINISHED_STOPPED,
):
    transfer_id = get_transfer_id(params)
    ...
if transfer_id is None:
    self._reqs_not_processed.add(request.request_id)
    self._reqs_need_save.pop(request.request_id, None)
    return False, None
```

也就是说：

```text
NIXL push 只在 P-side、且请求正常 stopped / length capped 时保存；
D-side 如果 do_remote_prefill 仍为 True，说明请求尚未调度就被 abort，会登记一个空 recv 通知，避免 P 侧 blocks stranded；
缺少 transfer_id 时无法与 D 配对，P 侧直接放弃推送并记入 reqs_not_processed；
abort / error 等状态通常不保存。
```

如果有 blocks：

```python
delay_free_blocks = any(len(group) > 0 for group in block_ids)
remote_num_tokens = 0
if delay_free_blocks:
    self._reqs_need_send[request.request_id] = (
        time.perf_counter() + self._kv_lease_duration
    )

    block_ids = self.get_exchange_clipped_blocks(block_ids)
    remote_num_tokens = request.num_computed_tokens

    # Store finished blocks for worker-level matching with D
    # registrations (via NIXL notifications).
    self._finished_request_blocks[request.request_id] = block_ids
    self._newly_finished_push_blocks[request.request_id] = (
        block_ids,
        transfer_id,
    )
```

返回：

```python
return delay_free_blocks, dict(
    do_remote_prefill=True,
    do_remote_decode=False,
    remote_block_ids=block_ids,
    remote_engine_id=self.engine_id,
    remote_request_id=request.request_id,
    remote_host=self.side_channel_host,
    remote_port=self.side_channel_port,
    tp_size=self.transfer_tp_size,
    dcp_size=self.vllm_config.parallel_config.decode_context_parallel_size,
    pp_size=self.vllm_config.parallel_config.pipeline_parallel_size,
    remote_num_tokens=remote_num_tokens,
    transfer_mode=self._TRANSFER_MODE,
)
```

这个返回值有两层意义：

```text
delay_free_blocks=True：P 侧 blocks 不能释放，等待 WRITE 完成；
kv_transfer_params：告诉上层/远端 decode 请求，后续可以从这个 P 节点获取 KV。
```

### 12.3 build_connector_meta 把 finished blocks 交给 Worker

```python
# D side: package pending registrations for D workers to send out.
if self._push_pending_registrations:
    meta.push_registrations = dict(self._push_pending_registrations)
    self._push_pending_registrations.clear()

# P side: package newly finished blocks for P workers to match against
# any D registrations they have received via NIXL notifications.
if self._newly_finished_push_blocks:
    meta.push_finished_blocks = dict(self._newly_finished_push_blocks)
    self._newly_finished_push_blocks.clear()
    # Their KV checksums, sent with the WRITE's completion notif.
    meta.push_finished_kv_checksums = (
        scheduler_output.kv_checksums_to_send or {}
    )
```

`build_connector_meta()` 里还有一个 registration 超时看门狗：`_push_registration_deadlines` 中过期的 D 侧 registration 会被丢弃并打 warning，避免无限重试。

同时：

```python
def has_pending_push_work(self) -> bool:
    # Keep the engine main loop alive while we have:
    # - finished P blocks awaiting WRITE completion, or
    # - pending D registrations the worker has not yet shipped, or
    # - newly finished blocks not yet shipped to P workers.
    return bool(self._finished_request_blocks or self._push_pending_registrations)
```

Scheduler 的 `has_requests()` 会检查这个状态：

```python
return (
    self.has_unfinished_requests()
    or self.has_finished_requests()
    or bool(self.dropped_streaming_updates)
    or (self.connector is not None and self.connector.has_pending_push_work())
    or (
        self.ec_connector is not None
        and self.ec_connector.has_pending_push_work()
    )
)
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.has_requests()`。

含义：

```text
即使没有正常请求可跑，只要 push save 还没完成，engine loop 也要继续 step；
否则 Worker 没机会收到 metadata / 轮询完成状态。
```

`update_connector_output()` 里做对应清理：

```python
for req_id in connector_output.finished_sending or ():
    self._finished_request_blocks.pop(req_id, None)
for req_id in connector_output.finished_recving or ():
    self._push_registration_deadlines.pop(req_id, None)
```

### 12.4 Push Worker 用 writer thread 执行 WRITE

`NixlPushConnectorWorker.start_load_kv()` 会处理 `metadata.push_finished_blocks`：

```python
if metadata.push_finished_blocks:
    for req_id, (blocks, transfer_id) in metadata.push_finished_blocks.items():
        checksums = metadata.push_finished_kv_checksums.get(req_id)
        self._finished_blocks_inbox.put(
            (req_id, blocks, transfer_id, checksums)
        )
    self._push_writer_wake.set()
```

后台 `nixl-push-writer` 线程负责：

```text
1. 发送 D 侧 registration（_reg_send_inbox）；
2. 处理 handshake 刚完成的延迟 P→D push（_deferred_push_inbox）；
3. 处理 P 侧 finished blocks（_finished_blocks_inbox），与 D registration 匹配；
4. 清理已结束 / 租约过期的 finished blocks（_evict_finished_inbox）；
5. 处理 NIXL notif：PUSH_REG 自己做，其余转交完成通知队列。
```

匹配逻辑在 `_handle_finished_blocks()` / `_pop_matching_finished_blocks()`：

```text
有匹配的 D registration → _do_start_push_kv(rid, blocks, matched)
没有匹配 → 先挂在 _push_finished_blocks 里等 registration 到达
```

真正提交 WRITE 时，`_xfer_blocks()` 返回 handle；外层 `_xfer_blocks_for_req()` 会把同一请求的所有 WRITE handles 一次性加入 `_sending_transfers[req_id]`，避免部分 handles 被提前判定完成：

```python
with self._sending_transfers_lock:
    self._sending_transfers[req_id].extend(handles)
```

`_xfer_blocks()` 内部通过 NIXL 提交 WRITE 并返回 handle：

```python
handle = self.nixl_wrapper.make_prepped_xfer(
    "WRITE",
    local_xfer_side_handle,
    local_block_descs_ids,
    remote_xfer_side_handle,
    remote_block_descs_ids,
    notif_msg=notif_id,
)
self.nixl_wrapper.transfer(handle)
return handle
```

位置：`vllm/distributed/kv_transfer/kv_connector/v1/nixl/push_worker.py`。

### 12.5 Push Worker 汇报 finished_sending

`get_transfer_results()` 中：

```python
results = super().get_transfer_results()
done_sending = results.finished_sending

with self._sending_transfers_lock:
    done_pushing, failed_pushing = self._pop_done_transfers(
        self._sending_transfers
    )
    for req_id in done_pushing:
        self._inflight_pushes.pop(req_id, None)
    # Remember failures until the final sibling WRITE completes.
    self._send_failures.update(failed_pushing)
    successful = {
        req_id
        for req_id in done_pushing - self._send_failures
        if req_id in self._reqs_to_send or req_id in self._reqs_to_process
    }
    self._send_failures.difference_update(done_pushing | done_sending)
done_pushing = successful
for req_id in done_pushing:
    self._reqs_to_send.pop(req_id, None)
    self._reqs_to_process.discard(req_id)
    done_sending.add(req_id)
```

这最终进入：

```text
KVConnectorOutput.finished_sending
  → Scheduler._update_from_kv_xfer_finished()
  → Scheduler._free_blocks()
```

---

## 13. LMCache：connector 自己决定是否异步保存

LMCache connector facade 的 request_finished：

```python
def request_finished(
    self,
    request: Request,
    block_ids: list[int],
) -> tuple[bool, dict[str, Any] | None]:
    return self._lmcache_engine.request_finished(request, block_ids)
```

位置：`vllm/distributed/kv_transfer/kv_connector/v1/lmcache_connector.py` 中的 `LMCacheConnectorV1.request_finished()`。

它把具体策略交给 LMCache engine：

```text
是否需要保存；
保存哪些 block；
是否异步；
是否返回 kv_transfer_params；
是否需要 delay_free_blocks。
```

Worker 侧逐层保存也是 facade 转发：

```python
self._lmcache_engine.save_kv_layer(
    layer_name, kv_layer, attn_metadata, **kwargs
)
```

保存等待：

```python
self._lmcache_engine.wait_for_save()
```

完成状态：

```python
return self._lmcache_engine.get_finished(finished_req_ids)
```

load 失败上报则做了兼容回退：

```python
method = getattr(self._lmcache_engine, "get_block_ids_with_load_errors", None)
if callable(method):
    return method()

# Fallback for older versions that don't support this method
return set()
```

所以 LMCache 路径的心智模型是：

```text
vLLM 提供 request_finished / save_kv_layer / wait_for_save / get_finished 框架；
具体保存策略由 LMCache engine 决定。
```

---

## 14. Offloading connector：store job 不一定用 finished_sending

Offloading connector 比 NIXL push 特殊：它更多是“执行过程中逐步 store”，并通过 worker meta 的 completed jobs 更新 Scheduler-side 状态。

### 14.1 build_connector_meta 构造 store jobs

`OffloadingConnectorScheduler.build_connector_meta()` 会先打开本 step 的 manager 作用域，再在 `_build_connector_meta()` 里做事：

```python
# Flush jobs for preempted requests.
for req_id in scheduler_output.preempted_req_ids or ():
    ...
    self._current_batch_jobs_to_flush.update(jobs_to_flush)

# Fence stores whose source blocks may be written in this step.
if (
    self._block_id_to_pending_jobs
    and not self._block_id_to_pending_jobs.keys().isdisjoint(
        self._current_batch_write_candidate_block_ids
    )
):
    self._current_batch_jobs_to_flush.update(...)

store_jobs: dict[int, TransferJob] = {}
if self._offloading_enabled and self.access_mode.can_write:
    for handler in self._store_handlers.values():
        sink = _StoreJobSink(self, handler.trigger)
        handler.build_store_jobs(scheduler_output, self._req_status, sink)
        store_jobs |= sink.jobs

meta = OffloadingConnectorMetadata(
    load_jobs=self._current_batch_load_jobs,
    store_jobs=store_jobs,
    jobs_to_flush=self._current_batch_jobs_to_flush,
    offloading_enabled=self._offloading_enabled,
)
```

也就是说 store job 不是由 connector 一刀切生成的，而是由各个 store handler（on_compute / on_handoff 等触发器）按本轮 scheduled tokens、block hash / offload key、sliding window / EAGLE 等规则决定。

随后 metadata 里的批次状态被清空：

```python
self._current_batch_load_jobs = {}
self._current_batch_sync_loads = set()
self._current_batch_sync_load_bytes = 0
self._current_batch_jobs_to_flush = set()
self._current_batch_write_candidate_block_ids = set()
```

### 14.2 Worker 侧提交 store job

`OffloadingConnectorWorker.prepare_store_kv()`：

```python
for job_id, entry in metadata.store_jobs.items():
    if not self._is_store_writer:
        # Gate before queueing: no _unsubmitted_store_jobs entry.
        self._connector_worker_meta.mark_completed(job_id)
        continue
    # NOTE(orozery): defer the store to the beginning of the next
    # engine step, so that offloading starts AFTER transfers related
    # to token sampling, thereby avoiding delays to token generation.
    assert isinstance(entry.src_spec, GPULoadStoreSpec)
    self._unsubmitted_store_jobs.append(
        (job_id, entry.src_spec, entry.dst_spec)
    )
```

而 `prepare_store_kv()` 是从 facade 的 `wait_for_save()` 进来的：

```python
def wait_for_save(self):
    assert self.connector_worker is not None
    assert isinstance(self._connector_metadata, OffloadingConnectorMetadata)
    # Defer store jobs to the next step's start_kv_transfers.
    self.connector_worker.prepare_store_kv(self._connector_metadata)
```

也就是说，Offloading store 会被延迟到下一步开始提交。当前实现会在 worker 侧 `handle_preemptions()` 或 `start_kv_transfers()` 开头把 `_unsubmitted_store_jobs` 提交给底层 offloading worker；如果本轮 metadata 带有 `jobs_to_flush`，`handle_preemptions()` 还会先 `worker.wait(jobs_to_flush)`，确保相关 block 被复用前 store 已经完成。

### 14.3 Offloading get_finished 不用 finished_sending 表示 store 完成

`OffloadingConnectorWorker.get_finished()` 注释：

```text
Stores never emit finished_sending — the scheduler tracks store completion
via kv_connector_worker_meta.completed_jobs and fences any block reuse via jobs_to_flush.
```

它返回：

```python
return set(), finished_recving
```

完成 job 通过：

```python
return meta
```

即 `build_connector_worker_meta()` 在有 completed jobs 或 ready ranks 时返回 `OffloadingWorkerMetadata`；否则返回 `None`。

失败的异步 load 会走 `take_failed_recving()` → `get_transfer_results().failed_recving`，并同时出现在 `finished_recving` 里，让 Scheduler 能释放等待状态。

### 14.4 Scheduler 侧用 completed_jobs 更新 store 状态

`OffloadingConnectorScheduler.update_connector_output()` 读取：

```python
meta = connector_output.kv_connector_worker_meta
```

遍历 completed jobs：

```python
for job_id, count in meta.completed_jobs.items():
    ...
    job_status = self._job_statuses[job_id]
    if job_id in meta.failed_jobs:
        job_status.failed = True
    job_status.pending_count -= count
    if job_status.pending_count > 0:
        continue
    ...
    if job_status.is_store:
        transfers.append(CompletedTransfer(keys=..., trigger=..., success=not job_status.failed))
    else:
        if job_status.failed:
            req_status.load_failed = True
        transfers.append(CompletedTransfer(keys=..., trigger=None, success=...))
```

最后统一交给 offload manager：

```python
self._manager_results.add(
    self.manager.on_step_end(StepEndContext(transfers=transfers))
)
```

也就是说，store / load 的完成不是通过 Scheduler 的 `finished_sending` 表达，而是通过 manager 的 step 结果统一结算。

请求结束时，标准 connector facade 仍接收 `block_ids`，但会转发为 scheduler 侧的 `request_finished(request)`：

```python
# offloading_connector.py
return self.connector_scheduler.request_finished(request)
```

scheduler 侧实现不接收 `block_ids`，并且所有路径都返回 `False, None`：

```python
req_status = self._req_status.get(request.request_id)
req_context = (...)
req_context.set_state(...)

if req_status is None:
    # Untracked request (offloading never started): no in-flight jobs,
    # nothing was deferred, so finalize immediately.
    with self._manager_locked():
        self.manager.on_new_request(req_context)
        self.manager.on_request_finished(req_context)
    return False, None

self._maybe_observe_lookup_async_delay(req_status)

# Keep req_status alive: the store handlers process finished_req_ids
# on the next step, and the cleanup follows their store jobs.
# Register deferred fences so future block reuse triggers a flush via
# _block_id_to_pending_jobs.
for job_id in req_status.transfer_jobs:
    job_status = self._job_statuses[job_id]
    for bid in job_status.deferred_fence_block_ids or ():
        self._block_id_to_pending_jobs.setdefault(bid, set()).add(job_id)

return False, None
```

注意它始终返回 False：

```text
Offloading connector 请求结束时不通过 delay_free_blocks 保留整个 request；
未跟踪请求会立刻完成 manager 侧 request_finished 处理；
仍有 in-flight jobs 的请求会把 deferred fence blocks 记入 _block_id_to_pending_jobs，
后续通过 pending jobs + jobs_to_flush 保护 block 复用安全。
```

这和 NIXL push 的 `finished_sending → _free_blocks()` 模式不同。

此外，Offloading scheduler 也实现了 `has_pending_push_work()`：

```python
return (
    bool(self._job_statuses)
    or bool(self._reset_fence)
    or self._retry_drains
    or self._manager_results.pending
)
```

虽然方法名仍叫 push work，但这里的作用是让 engine loop 在还有 offloading jobs、cache reset flush、待重试 drain 或 manager pending work 时继续 step，从而继续推进 completed_jobs / flush。

---

## 15. block 释放的三层安全机制

external KV save 里“什么时候能释放 block”有三层机制，容易混淆。

### 15.1 connector_delay_free_blocks

来自：

```text
connector.request_finished*() 返回 True
```

作用：

```text
整个请求的 KV blocks 暂不释放；
等 finished_sending / finished_recving 回来后再 _free_blocks()。
```

典型：

```text
NIXL push P-side WRITE。
```

### 15.2 defer_block_free

Scheduler 初始化时，如果多个 in-flight batch 且 connector 是 KV consumer 或存在无序 load，会启用：

```python
multiple_inflight_batches = self.vllm_config.max_concurrent_batches > 1
if multiple_inflight_batches and (
    kv_transfer_config.is_kv_consumer or self.connector.has_unordered_loads
):
    self.defer_block_free = True
```

`_free_request_blocks()` 会根据 in-flight step fence 决定是否真正归还 BlockPool：

```python
def _request_blocks_can_be_freed(self, request: Request) -> bool:
    # We must defer freeing blocks if an async kv connector may
    # write to them immediately (not ordered with GPU stream).
    return not self.defer_block_free or (
        request.last_sched_seq <= self.processed_step_seq
    )

def _free_request_blocks(self, request: Request):
    """Free the request's KV blocks, deferring the return to the block
    pool when an in-flight GPU step may still write them.
    """
    if self._request_blocks_can_be_freed(request):
        self.kv_cache_manager.free(request)
        return
    blocks = self.kv_cache_manager.pop_blocks_for_free(request)
    if blocks:
        self.deferred_frees.append((self.sched_step_seq, blocks))
```

真正的归还发生在 `update_from_output()` 里 `processed_step_seq` 追平 fence 之后：

```python
if self.defer_block_free and scheduler_output.total_num_scheduled_tokens > 0:
    self.processed_step_seq += 1
    self._drain_deferred_frees()
    self._drain_deferred_loads()
```

作用：

```text
防止异步/流水并发下，某个 GPU step 还在写 block，但 Scheduler 已经把 block 还给 BlockPool。
```

这和 connector save 延迟释放是不同层面的保护。

### 15.3 connector jobs_to_flush / block_id_to_pending_jobs

Offloading connector 用：

```text
_block_id_to_pending_jobs
_current_batch_write_candidate_block_ids
_current_batch_jobs_to_flush
jobs_to_flush
```

在 block 可能复用前强制 flush 对应 store jobs。

作用：

```text
不是阻止 request 释放；
而是当 block 将被重新分配时，确保还没完成的 store job 先完成。
```

---

## 16. KV save 和 prefix cache / sliding window 的关系

### 16.1 保存前先 remove_skipped_blocks

`_connector_finished()` 在交给 connector 前先调用：

```python
self.kv_cache_manager.remove_skipped_blocks(
    request_id=request.request_id,
    processed_computed_tokens=max(
        0, request.num_computed_tokens - request.num_in_flight_tokens
    ),
    num_prompt_tokens=request.num_prompt_tokens,
)
```

这保证 connector 看到的 block table 已经反映当前 attention 类型的保留窗口。

### 16.2 NIXL push 会再做 exchange-side clip

NIXL base scheduler 有：

```python
def get_exchange_clipped_blocks(self, block_ids: BlockIds) -> BlockIds:
```

位置：`vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_scheduler.py`。

它把每个使用滑窗（SWA）的 kv cache group 的 block 数裁剪到窗口大小，避免把远端用不到的旧 block 也参与交换。

Push request_finished 中也调用：

```python
block_ids = self.get_exchange_clipped_blocks(block_ids)
```

NIXL pull 的 `update_state_after_alloc()` 里同样用它裁剪待拉取的本地 block。

### 16.3 Offloading store 会用 block hash / offload key

Offloading Scheduler 会根据 `request.block_hashes` 生成 offload keys，并决定哪些 block 需要 store。

例如 `_VllmReqContext._update_hash_index()` / `get_prefix_keys()` 会把命中前缀映射成 `OffloadKey`，再由各 store handler 决定提交哪些 chunk。

所以 external KV save 和 prefix cache 的共同基础是：

```text
full block hash / block id / KV group id 三者的对应关系。
```

---

## 17. 常见例子

### 17.1 没有 connector

```text
request stopped
  → _free_request()
  → _connector_finished() 返回 (False, None)
  → _free_blocks()
  → kv_cache_manager.free(request)
  → del self.requests[req_id]
```

没有 external KV save。

### 17.2 NIXL push 正常保存

```text
P-side request stopped
  → _connector_finished()
  → NixlPushConnectorScheduler.request_finished()
  → delay_free_blocks=True
  → Scheduler 不释放 blocks，并记入 _kv_transfer_req_ids
  → build_connector_meta() 下发 push_finished_blocks（含 transfer_id）
  → P Worker writer thread 等 D registration
  → NIXL WRITE P blocks 到 D blocks
  → get_transfer_results() 返回 finished_sending={req_id}
  → Scheduler._update_from_kv_xfer_finished()
  → _free_blocks(req)
```

### 17.3 LMCache 保存

```text
request stopped
  → LMCacheConnectorV1.request_finished(request, block_ids)
  → LMCache engine 决定是否保存、是否异步、是否延迟释放
  → Worker 侧 save_kv_layer / wait_for_save / get_finished 按 LMCache 实现推进
  → 如果返回 finished_sending，Scheduler 释放 blocks
```

### 17.4 Offloading store

```text
request running / prefill chunk
  → build_connector_meta()
  → store handler.build_store_jobs(...)
  → Worker wait_for_save() → prepare_store_kv()
  → 下一 step start_kv_transfers() 提交 transfer
  → Worker meta.completed_jobs 回传
  → Scheduler manager.on_step_end(StepEndContext(transfers=...))

request finished
  → request_finished() 通知 manager.on_request_finished()
  → 返回 delay_free_blocks=False
  → pending store 通过 jobs_to_flush / block_id_to_pending_jobs 保护
```

---

## 18. 容易疑惑的点

### 18.1 请求结束时一定会保存 KV 吗？

不一定。

取决于：

```text
是否配置 KV connector；
request.kv_transfer_params 是否存在；
请求结束状态是否允许保存；
connector 类型和策略；
是否有可保存 blocks；
是否 prompt-only / offload policy / sliding window 过滤后还有 blocks。
```

### 18.2 `request_finished()` 返回 True 表示保存已经完成吗？

不是。

```text
True 表示 connector 请求 Scheduler 延迟释放 blocks，等待异步保存/发送完成；
request 和 blocks 仍由 Scheduler 持有，完成信号是后续 Worker 返回 finished_sending。
```

### 18.3 `finished_sending` 和 `finished_recving` 有什么区别？

```text
finished_sending：本地 blocks 向外部/远端发送或保存完成，通常用于释放已 finished request 的 blocks；
finished_recving：外部 KV load 到本地完成，通常用于恢复 WAITING_FOR_REMOTE_KVS 请求。
```

在 `_update_from_kv_xfer_finished()` 中：

```text
finished_sending → _free_blocks()
finished_recving → 如果请求还在 WAITING_FOR_REMOTE_KVS，则加入 finished_recving_kv_req_ids；如果请求已经 finished，则 _free_blocks()
```

### 18.4 Worker 侧为什么在 0-token step 也要执行 connector？

因为可能只有 KV transfer 需要推进，没有模型 token 要 forward。

`no_forward()` 会完整走一遍 `pre_forward()` / `finish_forward()` / `post_forward()`，只是不跑模型。

### 18.5 `save_kv_layer()` 和 `request_finished()` 是同一个保存点吗？

不是。

```text
save_kv_layer()：Worker 侧 attention layer forward 后，保存当前层 KV；
request_finished()：Scheduler 侧请求结束时，把 request/block_ids 交给 connector 决策。
```

有的 connector 主要依赖 `save_kv_layer()`，有的 connector 主要依赖 `request_finished()` 生成 finished blocks / lease / transfer params。

### 18.6 为什么 `_connector_finished()` 要先 remove_skipped_blocks？

因为 sliding window / local attention / Mamba 等场景下，有些历史 blocks 对后续 attention 已经不可达。

```text
先清理 skipped blocks，可以避免 connector 保存不需要或不正确的 block 范围。
```

### 18.7 为什么 Offloading store 不走 finished_sending？

Offloading 的 store job 是持续的后台 offload，不一定和请求结束一一对应。

它通过：

```text
kv_connector_worker_meta.completed_jobs
jobs_to_flush
block_id_to_pending_jobs
```

来确保外部 store 完成和 block 复用安全，而不是用 `finished_sending` 释放整个 request。

### 18.8 为什么请求都结束后 engine loop 还要继续 step？

因为 `Scheduler.has_requests()` 除了看 unfinished / finished 请求，还会看：

```text
connector.has_pending_push_work()
ec_connector.has_pending_push_work()
dropped_streaming_updates
```

否则请求全部结束后 engine loop 会停，Worker 再也拿不到 metadata，异步 save / WRITE 就永远推进不下去。

---

## 19. 总结

请求结束后 external KV save 的核心链路是：

```text
request finished
  → Scheduler._free_request()
  → Scheduler._connector_finished()
      → finalize_partial_tail_offloads()（producer）
      → remove_skipped_blocks()
      → get_block_ids_for_computed_tokens()
      → connector.request_finished*()
      → kv_checksum.request_finished()
  → connector_delay_free_blocks ? keep request/blocks : free immediately
  → build_connector_meta()
  → Worker connector 执行 save/send
  → KVConnectorOutput.finished_sending
  → Scheduler._update_from_kv_xfer_finished()
  → _free_blocks()
```

最关键的边界是：

```text
Scheduler 负责决定“请求结束时 blocks 能不能释放”；
Connector 负责决定“这些 blocks 是否需要保存/发送，以及是否异步”；
Worker 负责真正执行 KV save/send 并回传完成状态；
finished_sending 是 delayed-free 请求最终释放 blocks 的信号。
```

如果只记一句话：

```text
external KV save 是一套跨 Scheduler 和 Worker 的延迟释放协议：请求结束时 connector 可以请求延迟释放 KV blocks，Scheduler 暂不释放，Worker 完成 save/send 后用 finished_sending 通知 Scheduler 归还 blocks。
```
