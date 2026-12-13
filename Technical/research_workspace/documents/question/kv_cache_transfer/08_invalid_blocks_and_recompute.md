# 08. 外部 KV load 失败后如何回退重算？

源码位置：

- `vllm/v1/core/sched/scheduler.py`
- `vllm/v1/outputs.py`
- `vllm/v1/worker/gpu/kv_connector.py`
- `vllm/v1/worker/cpu/kv_connector.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/base.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/lmcache_connector.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/flexkv_connector.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py`
- `vllm/distributed/kv_transfer/kv_connector/utils.py`
- `vllm/distributed/kv_transfer/kv_checksum/scheduler.py`
- `vllm/config/kv_transfer.py`
- `tests/v1/kv_connector/unit/test_kv_load_failure_recovery.py`
- `tests/v1/kv_connector/unit/test_error_propagation.py`

本问题关注：外部 KV load 失败时，Worker connector 如何把失败回传给 Scheduler；Scheduler 如何区分请求级失败（`failed_recving`）与 block 级失败（`invalid_block_ids`）；如何根据 block id 找到受影响请求和 token 位置；`num_computed_tokens` 为什么可以回退到第一个失败 block 之前；`kv_load_failure_policy=recompute/fail` 如何影响后续请求状态；以及为什么 recompute policy 下 async load 失败仍要等 `finished_recving` 才做最终提交。

---

## 1. 一句话回答

外部 KV load 失败时，Worker 不直接决定请求失败或重算，而是把失败信息放在 `ModelRunnerOutput.kv_connector_output` 的两个字段里：

```text
KVConnectorOutput.failed_recving     # 按请求身份上报：这些请求的 receive 失败
KVConnectorOutput.invalid_block_ids  # 按 block 上报：这些本地 KV block 不可信
```

Scheduler 在 `update_from_output()` 早期处理这些失败：

```text
failed_recving（请求级）
  → 只处理仍处于 WAITING_FOR_REMOTE_KVS 的请求
  → recompute：num_computed_tokens = 0，记入 failed_recving_kv_req_ids
  → fail：返回给 update_from_output，请求 FINISHED_ERROR

invalid_block_ids（block 级）
  → 找到引用这些 block 的请求
  → 定位第一个失败 block 的 block index
  → request.num_computed_tokens 回退到 block_index * block_size
  → 根据 kv_load_failure_policy 决定：
      recompute：后续重新本地计算失败 block 及其后续 tokens
      fail：请求直接 FINISHED_ERROR
```

最小心智模型：

```text
失败上报是 Worker 对“这些外部 KV 不可信”的回报；Scheduler 通过回退 num_computed_tokens，
把不可信的 KV 从“已 computed”集合中剔除，让后续调度重新计算或直接失败。
```

---

## 2. 总体主链路

完整链路可以压缩成：

```text
Worker connector load 外部 KV
  → 某些 load 失败
  → connector.get_transfer_results(finished_req_ids)
      → KVConnectorTransferResults.failed_recving
  → connector.get_block_ids_with_load_errors()
      → KVConnectorOutput.invalid_block_ids
  → ModelRunnerOutput.kv_connector_output
  → Scheduler.update_from_output()
  → _handle_failed_recving(failed_recving)              # 请求级
  → _handle_invalid_blocks(invalid_block_ids, num_scheduled_tokens)  # block 级
  → 扫描 kv_holding_waiting 中的 WAITING_FOR_REMOTE_KVS 请求
  → 扫描 running 请求
  → _update_requests_with_invalid_blocks()
  → request.num_computed_tokens 回退
  → failure_policy == recompute：保留/恢复请求，后续重算
  → failure_policy == fail：finish_requests(... FINISHED_ERROR)
```

其中最核心的分界是：

```text
async load：请求已不在 waiting，而在 kv_holding_waiting，状态是 WAITING_FOR_REMOTE_KVS；
sync load：请求已经在 running，本轮也出现在 SchedulerOutput.num_scheduled_tokens 中。
```

---

## 3. failed_recving 与 invalid_block_ids 分别是什么

两者都定义在 `vllm/v1/outputs.py` 的 `KVConnectorOutput`。

`invalid_block_ids` 的字段说明：

```text
IDs of externally computed KV blocks that failed to load.
Requests referencing these blocks should be rescheduled to recompute them.
```

它表示的是：

```text
Scheduler / KVCacheManager 本地 block table 中的 block id。
```

以 NIXL 为例，上报的是 `ReqMeta.local_block_ids` 中的 logical block ids，而不是 remote block id，也不是用于 kernel 传输 / 后处理的 `local_physical_block_ids`。

不是：

```text
token id；
远端 block id；
request id；
hash key。
```

`failed_recving` 的字段说明：

```text
Receive failures keyed by request identity. This remains unambiguous for
hybrid/multi-pool cache layouts where numeric block IDs overlap.
```

它表示的是：

```text
哪些 request 的外部 KV receive 失败。
```

两者是并行通道，不是替代关系：

```text
invalid_block_ids：可以精确定位“从哪个 block 开始不可信”，但要求 block id 全局唯一（单一 KV cache group）；
failed_recving：只能表达“这个请求整体失败”，但在 hybrid / 多 pool 布局下也成立。
```

Scheduler 对多 KV cache group + `invalid_block_ids` 的组合是直接报错（见第 10 节），所以新 connector 在多 group 场景下必须用 `failed_recving`。

---

## 4. 失败信息从哪里来

Worker / ModelRunner 侧的采集点只有一个：`ActiveKVConnector.post_forward()` 里构造 `KVConnectorOutput`。

GPU 版本：

```python
def _build_transfer_output(self, results) -> KVConnectorOutput:
    return KVConnectorOutput(
        finished_sending=results.finished_sending or None,
        finished_recving=results.finished_recving or None,
        failed_recving=results.failed_recving,
        invalid_block_ids=self.kv_connector.get_block_ids_with_load_errors(),
    )
```

位置：`vllm/v1/worker/gpu/kv_connector.py` 的 `ActiveKVConnector._build_transfer_output`

CPU 版本在 `vllm/v1/worker/cpu/kv_connector.py` 的 `ActiveKVConnector.post_forward()` 里直接写字段：

```python
output.finished_sending = transfer_results.finished_sending or None
output.finished_recving = transfer_results.finished_recving or None
output.failed_recving = transfer_results.failed_recving
output.invalid_block_ids = self.kv_connector.get_block_ids_with_load_errors()
```

这说明：

```text
具体 connector 负责发现 load 错误；
ModelRunner 只负责把失败请求和失败 block ids 塞进 KVConnectorOutput。
```

注意 Worker 侧收集顺序是先调用 `get_transfer_results()`（得到 finished_sending / finished_recving / failed_recving），再调用 `get_block_ids_with_load_errors()`；而 Scheduler 侧消费顺序相反，会在 `update_from_output()` 早期先处理失败，最后再处理 finished KV transfer。

另外，如果启用了 KV checksum，`Scheduler.kv_checksum.update_from_output()` 会把校验失败的请求追加进 `failed_recving`，所以 `failed_recving` 不仅表达传输失败，也表达“数据不可信”。

---

## 5. connector 抽象接口如何定义 load failure

接口在 `vllm/distributed/kv_transfer/kv_connector/v1/base.py`：

```python
def get_block_ids_with_load_errors(self) -> set[int]:
```

接口说明强调：

```text
- 适用于 sync loading 和 async loading；
- async loading 的失败 block 可以在任意 forward pass 中报告；
- 最迟必须在该请求由 get_transfer_results() 返回 finished receiving 的同一 pass 报告；
- 即使失败，请求也必须通过 get_transfer_results() 报告完成；
- sync loading 的失败应在发现失败的那个 forward pass 报告。
```

与之配套的是请求级接口：

```python
def get_transfer_results(
    self, finished_req_ids: set[str]
) -> KVConnectorTransferResults:
    """Return completed sends, receives, and receive failures together."""
```

`KVConnectorTransferResults` 的三个集合分别是 `finished_sending`、`finished_recving`、`failed_recving`。默认实现只是包装 `get_finished()`，`failed_recving` 为空；NIXL 等实现会真正填充它。

这几个约束很重要：

```text
失败上报告诉 Scheduler “哪些 KV 不可信”；
finished_recving 告诉 Scheduler “这次 async transfer 已经收尾，可以推进状态”。
```

二者不是互斥关系，async load 失败时通常两者都需要出现，只是可能不在同一轮出现。

---

## 6. NIXL 如何收集失败

NIXL facade：`vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py` 的 `get_block_ids_with_load_errors()` 直接委托给 `self.connector_worker.get_block_ids_with_load_errors()`。

Worker 实现在 `vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py`：

```text
1. NIXL worker 内部维护 _invalid_block_ids 队列；
2. handshake / transfer 失败时走 _handle_failed_transfer()；
3. _handle_failed_transfer() 记录失败请求；
4. 请求完成 receive 时，若 _report_invalid_block_ids 为真，把 recving metadata 中的本地 logical block ids 放入该队列；
5. get_block_ids_with_load_errors() drain 队列并返回 set[int]。
```

关键点：

```text
失败的请求同时进入 failed_recving，并在 get_transfer_results() 里随 finished_recving 一起返回；
失败请求跳过 KV sync 与 post-processing；
get_block_ids_with_load_errors() 返回后会清空这批 invalid block ids，避免重复上报。
```

`_report_invalid_block_ids` 的判定条件是：

```python
self._report_invalid_block_ids = (
    not self._is_hma_required and len(kv_cache_config.kv_cache_groups) == 1
)
```

也就是“单一 KV cache group 且不需要 HMA”时才上报 block 级失败；否则只上报 `failed_recving`，因为 Scheduler 无法把扁平 block id 映射回请求。

---

## 7. LMCache / FlexKV / MultiConnector 如何处理

不同 connector 的实现不同，但都遵循同一个抽象。

### 7.1 LMCache

`LMCacheConnector.get_block_ids_with_load_errors()`（`vllm/distributed/kv_transfer/kv_connector/v1/lmcache_connector.py`）会尝试调用底层 engine 的：

```text
get_block_ids_with_load_errors()
```

如果底层旧版本没有这个方法，则返回空 set。

### 7.2 FlexKV

`FlexKVConnector.get_block_ids_with_load_errors()`（`vllm/distributed/kv_transfer/kv_connector/v1/flexkv_connector.py`）直接委托给底层 FlexKV connector。

### 7.3 MultiConnector / KVOutputAggregator

多 connector 和多 worker 场景都会合并 invalid ids，但发生在不同层：

```text
MultiConnector：同一个 worker 进程内，多个 child connector 的 invalid block ids 取 union。
KVOutputAggregator：多个 worker 的 KVConnectorOutput 取 union，并合并 failed_recving。
```

MultiConnector 逻辑（`vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py`）：

```python
agg_block_ids: set[int] = set()
for c in self._connectors:
    agg_block_ids |= c.get_block_ids_with_load_errors()
return agg_block_ids
```

`vllm/distributed/kv_transfer/kv_connector/utils.py` 的 `KVOutputAggregator` 对多 worker 聚合：

```python
invalid_block_ids |= kv_output.invalid_block_ids
self._failed_recving_pending |= kv_output.failed_recving
...
failed_recving = self._failed_recving_pending & finished_recving
self._failed_recving_pending -= failed_recving
```

最终写入聚合后的：

```text
KVConnectorOutput.invalid_block_ids / KVConnectorOutput.failed_recving
```

也就是说，只要任意 worker / connector 报告某个 block 失败，Scheduler 就会看到这个 block id；而 `failed_recving` 会被暂存到该请求同时出现在 `finished_recving` 里才上报，避免“完成先于失败”的乱序。

---

## 8. Scheduler 什么时候处理失败

处理入口在：

```python
Scheduler.update_from_output(scheduler_output, model_runner_output)
```

它在主循环处理每个请求输出之前，先处理 KV 失败：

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
    failed_kv_load_req_ids.update(
        self._handle_invalid_blocks(
            kv_connector_output.invalid_block_ids,
            num_scheduled_tokens,
        )
    )
```

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler.update_from_output`

顺序很重要：

```text
1. 先校验 checksum，可能把请求追加进 failed_recving；
2. 再处理请求级失败 failed_recving；
3. 最后处理 block 级失败 invalid_block_ids。
```

为什么要这么早？

```text
因为一旦发现某些 externally computed KV 不可信，
后续对这些请求的 sampled tokens / stop / output 更新都不能按正常路径继续处理。
```

后面主循环里会跳过受影响请求：

```python
if failed_kv_load_req_ids and req_id in failed_kv_load_req_ids:
    # skip failed or rescheduled requests from KV load failure
    continue
```

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler.update_from_output` 主循环

---

## 9. failure policy 在哪里配置

配置字段：

```python
kv_load_failure_policy: Literal["recompute", "fail"] = "fail"
```

位置：`vllm/config/kv_transfer.py` 的 `KVTransferConfig`

含义：

```text
recompute：回退请求进度，后续重算失败部分；
fail：直接把受影响请求标记为 FINISHED_ERROR。
```

Scheduler 初始化时读取：

```python
recompute_kv_load_failures = True
...
kv_load_failure_policy = kv_transfer_config.kv_load_failure_policy
self.recompute_kv_load_failures = kv_load_failure_policy == "recompute"
```

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler.__init__`

如果没有 KV connector，默认值虽然初始化为 True，但这条逻辑不会实际触发。

---

## 10. _handle_invalid_blocks() 的职责

入口：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler._handle_invalid_blocks`

它负责：

```text
1. 检查 KV cache group 数量：多 group 直接抛错，要求 connector 改用 failed_recving；
2. 根据 policy 判断 should_fail；
3. 处理 async load 请求；
4. 处理 sync load 请求；
5. 汇总失败请求数和受影响 token 数；
6. fail policy 下返回所有失败请求 id；
7. recompute policy 下标记 async failed req，返回 sync failed req。
```

多 group 的处理是硬失败：

```python
if len(self.kv_cache_config.kv_cache_groups) > 1:
    raise RuntimeError(
        "A KV connector reported block-level load failures "
        "(invalid_block_ids) which is not supported for models "
        "with multiple KV cache groups. "
        "Connectors must report failed requests via "
        "KVConnectorTransferResults.failed_recving instead."
    )
```

核心变量：

```text
should_fail = not self.recompute_kv_load_failures
```

---

## 11. async load 失败如何扫描

async load 请求不在 `self.running`，也不在普通 waiting 队列，而是在：

```text
self.kv_holding_waiting
```

并且状态是：

```text
RequestStatus.WAITING_FOR_REMOTE_KVS
```

`_handle_invalid_blocks()` 先构造：

```python
async_load_reqs = (
    req
    for req in self.kv_holding_waiting
    if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
)
```

然后调用：

```python
_update_requests_with_invalid_blocks(
    async_load_reqs,
    invalid_block_ids,
    num_scheduled_tokens,
    evict_blocks=False,
)
```

为什么 `evict_blocks=False`？

```text
因为 async load 的 blocks 还没有 cache_blocks()，
还没有正式进入本地 prefix cache，
只需要回退请求进度，不需要从 prefix cache hash map 驱逐。
```

---

## 12. sync load 失败如何扫描

sync load 请求已经进入：

```text
self.running
```

`_handle_invalid_blocks()` 对 running 请求再次调用：

```python
sync_failed_req_ids, num_failed_tokens, sync_blocks_to_evict = (
    self._update_requests_with_invalid_blocks(
        self.running, invalid_block_ids, num_scheduled_tokens, evict_blocks=True
    )
)
```

为什么 `evict_blocks=True`？

```text
sync load 的 blocks 可能已经被 cache，
如果后续 policy=fail，就要把失败 block 及其后续依赖 blocks 从 prefix cache 中驱逐，
避免污染后续请求。
```

实际驱逐在：

```python
if sync_blocks_to_evict and not self.recompute_kv_load_failures:
    self.kv_cache_manager.evict_blocks(sync_blocks_to_evict)
```

---

## 13. 如何根据 block id 定位失败 token 位置

核心函数：

```python
_update_requests_with_invalid_blocks(
    requests, invalid_block_ids, num_scheduled_tokens, evict_blocks=True
) -> tuple[set[str], int, set[int]]
```

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler._update_requests_with_invalid_blocks`

返回值依次是：

```text
affected_req_ids：受影响的请求 id
total_affected_tokens：需要重算的 token 总数（用于日志）
blocks_to_evict：需要从 prefix cache 驱逐的 block ids
```

它对每个请求做：

```python
# One block-id list per KV cache group; single-group layouts are
# enforced by _handle_invalid_blocks.
(req_block_ids,) = self.kv_cache_manager.get_block_ids(req_id)
req_num_computed_tokens = (
    request.num_computed_tokens - num_scheduled_tokens.get(req_id, 0)
)
req_num_computed_blocks = (
    req_num_computed_tokens + self.block_size - 1
) // self.block_size
```

这里的解包 `(req_block_ids,)` 也说明当前 invalid block 恢复逻辑仍按单 KV group 路径处理；多 group 在 `_handle_invalid_blocks()` 入口就被拒绝。

然后遍历：

```python
for idx, block_id in zip(range(req_num_computed_blocks), req_block_ids):
    if block_id not in invalid_block_ids:
        continue
```

一旦发现第一个失败 block：

```python
request.num_computed_tokens = idx * self.block_size
num_affected_tokens = req_num_computed_tokens - request.num_computed_tokens
total_affected_tokens += num_affected_tokens
```

也就是说：

```text
失败 block index = idx
安全 computed token 数 = idx * block_size
```

因为第 idx 个 block 里的 KV 已经不可信，所以只能保留它之前的完整 blocks。

---

## 14. 为什么要减掉本轮 num_scheduled_tokens

计算失败影响范围时使用：

```python
req_num_computed_tokens = (
    request.num_computed_tokens - num_scheduled_tokens.get(req_id, 0)
)
```

原因是：

```text
_update_after_schedule() 在 schedule() 末尾就把 request.num_computed_tokens 提前推进了；
但 invalid blocks 针对的是外部 computed KV 的已加载部分，
不应该把本轮刚 schedule 的新 token 也算进外部 load 失败定位里。
```

所以要扣掉本轮 scheduled tokens，得到：

```text
进入本轮 forward 之前，被认为已经 computed 的外部 / prefix 范围。
```

---

## 15. 为什么可以回退 num_computed_tokens 后重算

vLLM Scheduler 的基本模型是：

```text
request.num_computed_tokens 表示该请求已有多少 token 的 KV 可以被信任并复用。
```

如果某个外部 block load 失败，那么从这个 block 开始的 KV 都不能再信任。

所以回退到：

```text
第一个失败 block 的起始 token
```

就等价于告诉 Scheduler：

```text
从这里开始还没算过，下一次 schedule 时重新分配/调度这些 token。
```

后续调度会按普通逻辑计算：

```text
num_new_tokens = request.num_tokens - request.num_computed_tokens
```

这样失败部分自然回到本地 prefill / decode 路径。

---

## 16. downstream dependent blocks 为什么也要处理

如果 block i 失败，那么 i 之后的 blocks 也不能直接信任。

原因是 prefix cache block hash 是链式依赖：

```text
block_hash[i] = hash(parent_block_hash[i-1], block_tokens[i], extra_keys)
```

后续 block 的语义依赖前缀成立。

所以 sync load 且需要 evict 时，会收集：

```python
blocks_to_evict.update(req_block_ids[idx:])
```

这表示：

```text
失败 block 以及它后面所有依赖 block 都要被视为不可信。
```

---

## 17. shared block 如何避免重复重算

`_update_requests_with_invalid_blocks()` 使用：

```python
# If a block is invalid and shared by multiple requests in the batch,
# these requests must be rescheduled, but only the first will recompute
# it. This set tracks blocks already marked for recomputation.
marked_invalid_block_ids: set[int] = set()
```

如果多个请求共享同一个 invalid block：

```text
第一个请求会被标记为从该 block 开始重算；
后续请求遇到同一个 block 时，知道它已经由前面的请求负责重算。
```

对应逻辑：

```python
if block_id in marked_invalid_block_ids:
    # This invalid block is shared with a previous request
    # and was already marked for recomputation.
    # This means this request can still consider this block
    # as computed when rescheduled.
    # Currently this only applies to sync loading; Async
    # loading does not yet support block sharing
    continue
```

如果一个请求的 invalid blocks 全部都是“已由前面请求标记”的共享 block，则它会回退到：

```python
total_affected_tokens += (
    request.num_computed_tokens - req_num_computed_tokens
)
request.num_computed_tokens = req_num_computed_tokens
```

源码注释说明：

```text
目前这个共享 block 优化只适用于 sync loading；async loading does not yet support block sharing。
```

---

## 18. recompute policy 下 async load 失败如何恢复

当：

```text
kv_load_failure_policy = recompute
```

`_handle_invalid_blocks()` 不会直接失败请求，而是：

```python
# Mark async requests with KV load failures for retry once loading completes
self.failed_recving_kv_req_ids |= async_failed_req_ids
# Return sync affected IDs to skip in update_from_output
return sync_failed_req_ids
```

对 async load 来说，请求仍然处在：

```text
WAITING_FOR_REMOTE_KVS
```

它必须等 connector 报告：

```text
finished_recving
```

之后才会在 `_update_waiting_for_remote_kv()` 中提交状态。

如果是请求级失败（`failed_recving`），`_handle_failed_recving()` 的处理更彻底：

```python
if self.recompute_kv_load_failures:
    request.num_computed_tokens = 0
    self._refresh_queued_workload(request)
    self.failed_recving_kv_req_ids.add(req_id)
return set() if self.recompute_kv_load_failures else affected_req_ids
```

即：

```text
只接受“仍在 WAITING_FOR_REMOTE_KVS”的请求；
recompute：直接清零已 computed token，整段重新计算；
fail：把这些请求 id 返回给 update_from_output，后续统一 FINISHED_ERROR。
```

因为 `failed_recving` 在 `invalid_block_ids` 之前处理，NIXL 这种“两者都报”的 connector 实际走的是“整段重算”，不会出现“先截断到某 block、再清零”的叠加。

---

## 19. failed_recving_kv_req_ids 的作用

`failed_recving_kv_req_ids` 是 Scheduler 记录 async load 失败请求的集合。

定义位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler.__init__`（与 `finished_recving_kv_req_ids`、`_aborted_kv_loads` 并列）

它的作用是：

```text
在失败已经使 num_computed_tokens 回退后，
等该请求后续 finished_recving 时，
走失败提交路径，而不是把全部外部 tokens 当成成功 load 并 cache。
```

提交逻辑在 `_update_waiting_for_remote_kv()`：

```python
load_failed = request.request_id in self.failed_recving_kv_req_ids
if load_failed:
    # Request had KV load failures; num_computed_tokens was already
    # updated in _update_requests_with_invalid_blocks
    if request.num_computed_tokens:
        # Cache any valid computed tokens.
        self.kv_cache_manager.cache_blocks(request, request.num_computed_tokens)
        ...
    else:
        # No valid computed tokens, release allocated blocks.
        self.kv_cache_manager.free(request)
    self.failed_recving_kv_req_ids.remove(request.request_id)
else:
    self.kv_cache_manager.cache_blocks(request, request.num_computed_tokens)
```

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler._update_waiting_for_remote_kv`

也就是说：

```text
1. request.num_computed_tokens > 0：
   cache 有效前缀 blocks（请求级失败时这里是 0，不会走到）；
2. request.num_computed_tokens == 0：
   释放该请求已经分配的 blocks；
3. 从 failed_recving_kv_req_ids 移除。
```

这避免了一个严重错误：

```text
load 失败后还把原本的 external computed tokens 全部 cache 成可复用 prefix。
```

---

## 20. recompute policy 下 sync load 失败如何恢复

sync load 请求在 `running` 中。

如果发生 invalid block：

```text
_update_requests_with_invalid_blocks()
  → request.num_computed_tokens 回退
  → sync_failed_req_ids 返回给 update_from_output()
```

`update_from_output()` 主循环遇到这些请求会：

```text
continue
```

这表示：

```text
本轮这个请求的 sampled tokens / stop 判断 / output 生成全部跳过，
请求保留在 running 中，下一轮按回退后的 num_computed_tokens 继续调度。
```

单测 `test_sync_load_failure()` 验证了：

```text
失败请求保留在 scheduler.running；
num_computed_tokens == min_invalid_block_idx * block_size；
其他未失败请求正常完成。
```

`test_sync_load_failure_with_shared_blocks()` 进一步验证了共享 block 场景下只有第一个请求负责重算。

---

## 21. fail policy 下会发生什么

当：

```text
kv_load_failure_policy = fail
```

Scheduler 初始化得到：

```text
self.recompute_kv_load_failures = False
```

`_handle_invalid_blocks()` 中：

```python
should_fail = True
...
if should_fail:
    all_failed_req_ids = async_failed_req_ids | sync_failed_req_ids
    ...
    return all_failed_req_ids
```

`_handle_failed_recving()` 则直接把请求 id 返回：

```python
return set() if self.recompute_kv_load_failures else affected_req_ids
```

回到 `update_from_output()` 后：

```python
if failed_kv_load_req_ids and not self.recompute_kv_load_failures:
    error_req_ids.update(failed_kv_load_req_ids)
    ...
if error_req_ids:
    error_reqs = self.finish_requests(error_req_ids, RequestStatus.FINISHED_ERROR)
    for request in error_reqs:
        outputs[request.client_index].append(
            EngineCoreOutput(
                request_id=request.request_id,
                new_token_ids=[],
                finish_reason=request.get_finished_reason(),
                ...
            )
        )
```

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler.update_from_output`

单测覆盖：

```text
test_error_propagation_sync_load()
test_error_propagation_async_load()
test_failed_receive_completion_honors_failure_policy()
```

位置：`tests/v1/kv_connector/unit/test_error_propagation.py` 和 `tests/v1/kv_connector/unit/test_kv_load_failure_recovery.py`

预期结果是：

```text
request.status == FINISHED_ERROR
request.get_finished_reason() == FinishReason.ERROR
输出中 finish_reason == ERROR
```

---

## 22. fail policy 下为什么要 evict sync blocks

sync load 失败时，某些失败 blocks 可能已经进入本地 prefix cache。

如果 policy 是 fail，Scheduler 不会通过 recompute 修复这些 blocks，因此必须把它们从 prefix cache 中移除。

对应逻辑：

```python
if sync_blocks_to_evict and not self.recompute_kv_load_failures:
    self.kv_cache_manager.evict_blocks(sync_blocks_to_evict)
```

这里 evict 的范围是：

```text
失败 block + 后续 dependent blocks
```

这样可以防止：

```text
后续请求命中已经失败 / 不可信的 prefix cache block。
```

---

## 23. recompute policy 下为什么不立即 evict sync blocks

源码注释：

```text
evict invalid blocks and downstream dependent blocks from cache
only when not using recompute policy
(where blocks will be recomputed and reused by other requests sharing them)
```

含义是：

```text
recompute policy 下，失败 block 所在请求会重新计算；
如果有共享请求，重算结果可继续修复/复用这条链；
因此不直接 evict，避免破坏共享重算路径。
```

这个逻辑主要服务 sync load + shared blocks 场景。

---

## 24. async load 失败为什么不能马上 free blocks

async load 失败请求仍处于：

```text
WAITING_FOR_REMOTE_KVS
```

Worker connector 可能还在完成 transfer 或收尾。

即使已经上报失败，也必须等：

```text
finished_recving
```

原因是 connector 抽象要求：

```text
Async loading: failed blocks may be reported in any forward pass up to and including
the pass where the request ID is returned by get_transfer_results(); even if failures
occur, the request must still be reported as finished receiving, and the failed block
IDs must appear here no later than that same pass.
```

所以在 recompute policy 下，Scheduler 的动作分两段：

```text
失败到达（failed_recving / invalid_block_ids）：
  回退 num_computed_tokens，记录 failed_recving_kv_req_ids。

finished_recving 到达：
  _update_waiting_for_remote_kv() 提交有效前缀或释放 blocks。
```

如果 policy 是 fail，`update_from_output()` 会立即把受影响请求置为 `FINISHED_ERROR`；若 transfer 还没 `finished_recving`，blocks 的实际释放仍会延迟到 connector 收尾后（`finish_requests()` 会设置 `delay_free_blocks=True`）。

---

## 25. async load 失败后的下一轮调度

本节描述 recompute policy 下的恢复路径。

完成 `finished_recving` 后，下一轮 `schedule()` 会在扫描 blocked waiting 请求时 promote：

```text
_handle_blocked_waiting_request()
  → request_id in finished_recving_kv_req_ids
  → _update_waiting_for_remote_kv()
  → status = WAITING 或 PREEMPTED
```

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler._handle_blocked_waiting_request`

如果失败导致 `request.num_computed_tokens` 回退到 0：

```text
_update_waiting_for_remote_kv()
  → kv_cache_manager.free(request)
```

这样后续请求会像普通新请求一样重新走：

```text
local prefix cache lookup
external KV lookup
allocate_slots
```

如果还有部分有效前缀（只上报 block 级失败的 connector）：

```text
cache_blocks(request, request.num_computed_tokens)
```

后续只重算失败 block 之后的 token。

---

## 26. sync load 和 async load 的对比

```text
sync load 失败：
  请求已经在 running；
  失败在当前轮 update_from_output 处理；
  recompute 下请求留在 running，跳过本轮输出处理；
  fail 下请求 FINISHED_ERROR；
  可能需要 evict prefix cache blocks。

async load 失败：
  请求在 kv_holding_waiting / WAITING_FOR_REMOTE_KVS；
  请求级失败把 num_computed_tokens 置 0，block 级失败回退到失败 block 之前；
  recompute 下记录 failed_recving_kv_req_ids；
  仍等待 finished_recving；
  promote 时 cache 有效前缀或释放 blocks；
  fail 下请求立即 FINISHED_ERROR，但 blocks 释放仍可能等 transfer 收尾。
```

两者共同点：

```text
都用 num_computed_tokens 回退来表达“哪些 KV 不可信”；
都会让 update_from_output() 跳过本轮输出处理。
```

不同点：

```text
sync load 失败发生在正在执行的一轮，可以用 block id 精确截断；
async load 失败发生在等待远端 KV 的 blocked 请求上，通常以请求为单位（failed_recving）失败，
只有单 KV cache group 的 connector 才能给出 block 级截断。
```

---

## 27. 与 finished_recving 的关系

`finished_recving` 在：

```text
Scheduler._update_from_kv_xfer_finished()
```

中处理。

如果请求仍是：

```text
WAITING_FOR_REMOTE_KVS
```

则加入：

```text
finished_recving_kv_req_ids
```

并更新 KV fetch 阶段：

```python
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

这只是“transfer 完成”的标记，不代表没有失败。

是否失败由：

```text
failed_recving_kv_req_ids
```

决定。

最终在 `_update_waiting_for_remote_kv()` 中同时考虑：

```text
finished_recving_kv_req_ids：允许 promote；
failed_recving_kv_req_ids：走失败提交逻辑。
```

---

## 28. 与 request_finished / abort 的关系

如果外部请求被 abort 或 finish，而它还处于：

```text
WAITING_FOR_REMOTE_KVS
```

`finish_requests()` 会判断：

```python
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

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler.finish_requests`

含义是：

```text
如果 transfer 还没 finished_recving，不能立即释放 blocks；
同时要清理 finished / failed recving 集合，避免悬挂状态污染后续逻辑；
被延迟释放的请求记入 _aborted_kv_loads，其数量继续计入 --max-num-inflight-kv-loads
（见 Scheduler._admits_inflight_kv_load），直到 transfer 真正结束。
```

这和 invalid blocks 的恢复链路是一致的：

```text
异步 transfer 的 block 生命周期必须等 Worker connector 收尾。
```

---

## 29. 一个 async recompute 例子（block 级失败）

假设：

```text
block_size = 16
外部 KV 命中 99 个 blocks
失败 block index = 50
policy = recompute
connector 只上报 invalid_block_ids（不报 failed_recving）
```

### 29.1 schedule 阶段

```text
connector.get_num_new_matched_tokens()
  → (99 * 16, True)

Scheduler:
  → allocate_slots(... num_external_computed_tokens=1584, delay_cache_blocks=True)
  → request.status = WAITING_FOR_REMOTE_KVS（进入 kv_holding_waiting）
  → request.num_computed_tokens = 1584
```

### 29.2 Worker 回报失败

```text
KVConnectorOutput.invalid_block_ids = {req_block_ids[50]}
finished_recving 暂时未返回或稍后返回
```

### 29.3 Scheduler 处理 invalid blocks

```text
_update_requests_with_invalid_blocks()
  → idx = 50
  → request.num_computed_tokens = 50 * 16 = 800
  → affected_req_ids = {request_id}

_handle_invalid_blocks()
  → failed_recving_kv_req_ids.add(request_id)
```

单测 `test_async_load_failure()` 与 `test_async_progressive_load_failure()` 覆盖了这一路径。

### 29.4 finished_recving 后 promote

```text
_update_waiting_for_remote_kv()
  → request_id 在 failed_recving_kv_req_ids
  → request.num_computed_tokens == 800 > 0
  → cache_blocks(request, 800)
  → status = WAITING
```

后续调度会从 token 800 开始本地重算。

### 29.5 如果 connector 同时报了 failed_recving

```text
_handle_failed_recving()
  → num_computed_tokens = 0
  → failed_recving_kv_req_ids.add(request_id)

_update_waiting_for_remote_kv()
  → num_computed_tokens == 0
  → kv_cache_manager.free(request)
```

请求整体从头重算（可能有本地 prefix cache 命中）。这是 NIXL 单 group 场景下的实际路径，由 `test_failed_receive_completion_honors_failure_policy()` 覆盖。

---

## 30. 一个 sync fail 例子

假设：

```text
policy = fail
sync load 请求已经进入 running
失败 block index = 50
```

### 30.1 Worker 回报失败

```text
ModelRunnerOutput.kv_connector_output.invalid_block_ids = {req_block_ids[50]}
```

### 30.2 Scheduler 处理

```text
_handle_invalid_blocks()
  → 扫描 self.running
  → request.num_computed_tokens = 50 * block_size
  → sync_blocks_to_evict = req_block_ids[50:]
  → evict_blocks(sync_blocks_to_evict)
  → return {request_id}
```

### 30.3 update_from_output 失败请求

```text
finish_requests({request_id}, FINISHED_ERROR)
EngineCoreOutput.finish_reason = ERROR
```

这个行为由 `test_error_propagation_sync_load()` 覆盖。

---

## 31. 容易疑惑的点

### 31.1 invalid_block_ids 是远端 block id 吗？

不是。

它是 Worker 侧本地 KV block id。Scheduler 用它在本地 `req_to_blocks` / block table 中定位请求和 token 范围。

### 31.2 失败一定会让请求失败吗？

不一定。

取决于 `kv_load_failure_policy`：

```text
recompute：回退并重算；
fail：FINISHED_ERROR。
```

### 31.3 async load 失败后为什么还要等 finished_recving？

因为 connector 需要完成 transfer 收尾；接口要求即使失败也必须通过 `get_transfer_results()` 报告完成。

### 31.4 回退到失败 block 前是否会丢掉有效 KV？

不会丢掉失败 block 之前的完整有效 blocks（block 级失败路径）。回退点是 `idx * block_size`，只保留失败 block 之前的完整 prefix。请求级失败（`failed_recving`）则整体重算。

### 31.5 为什么后续 blocks 也要 evict？

因为后续 prefix cache blocks 依赖前面的 block hash 链。前面的 block 失败，后续 block 的语义也不能直接信任。

### 31.6 sync load 下为什么要跳过本轮 output 更新？

因为这个请求本轮使用了不可信 KV，sampled tokens / stop 判断都不能作为有效结果。跳过后下一轮按回退后的进度重新执行。

### 31.7 async load 失败且 num_computed_tokens 为 0 时为什么 free request blocks？

因为没有任何有效外部 KV prefix 可以保留，已分配 blocks 没有可提交内容，释放后让请求重新从头走普通调度。

### 31.8 recompute policy 下为什么不总是 evict invalid blocks？

sync shared-block 场景下，失败 block 可能由某个请求重算后继续被共享。源码只在非 recompute policy 下 evict sync failed blocks。

### 31.9 多 KV cache group 时为什么不能上报 invalid_block_ids？

因为 block id 只在 group 内唯一，扁平集合无法反查到请求。Scheduler 会直接抛错，connector 必须用 `failed_recving`。

---

## 32. 最小心智模型

invalid blocks 的恢复链路可以记成：

```text
Worker 发现外部 KV load 失败
  → 上报失败请求（failed_recving）和/或失败 block（invalid_block_ids）
  → Scheduler 找到受影响请求
  → 请求级失败：num_computed_tokens = 0
    block 级失败：num_computed_tokens 回退到第一个失败 block 前
  → recompute：重新调度失败部分
  → fail：请求 FINISHED_ERROR
```

再压缩成一句话：

```text
失败上报不是最终错误处理结果，而是 Scheduler 用来修正“哪些 KV 可以信任”的证据；真正的结果由 kv_load_failure_policy 决定。
```
