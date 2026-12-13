# 09. deferred free 如何避免异步 KV 竞态？

源码位置：

- `vllm/config/vllm.py`
- `vllm/v1/core/sched/scheduler.py`
- `vllm/v1/core/kv_cache_manager.py`
- `vllm/v1/core/kv_cache_coordinator.py`
- `vllm/v1/core/single_type_kv_cache_manager.py`
- `vllm/v1/core/block_pool.py`
- `vllm/v1/request.py`
- `vllm/v1/outputs.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/base.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/offloading/worker.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/nixl/push_scheduler.py`

本文梳理 vLLM V1 中 deferred free 的安全语义：为什么异步调度 / pipeline parallel / KV consumer 场景下不能立即把 KV block 还给 `BlockPool`，`last_sched_seq / processed_step_seq / deferred_frees` 如何构成 step fence，`deferred_loads` 如何用同一套 fence 推迟异步 load 的启动，KV block CoW copy 的 retained blocks 为什么也复用这套 fence，以及它和 KV connector delayed-free、offloading flush 的区别。

---

## 1. 一句话回答

`deferred free` 是 Scheduler 在“可能还有 in-flight GPU step 正在写 KV block”时，把 block 从请求 bookkeeping 里摘出来，但暂时不还给 `BlockPool` 的延迟归还机制。

主链路是：

```text
启用条件：KV consumer（或 connector 有 unordered load）+ max_concurrent_batches > 1

schedule() 产生非空 step
  → sched_step_seq += 1
  → _update_after_schedule()
      → request.last_sched_seq = sched_step_seq

request finished / preempted / finished_sending
  → _free_blocks() / _preempt_request()
  → _free_request_blocks(request)
      → _request_blocks_can_be_freed() 为真：立即 kv_cache_manager.free(request)
      → 否则：pop_blocks_for_free()，放入 deferred_frees

update_from_output(scheduler_output, model_output)
  → 该非空 step 的 GPU 写已完成
  → processed_step_seq += 1
  → _drain_deferred_frees()
      → fence <= processed_step_seq 的 blocks 真正归还 BlockPool
  → _drain_deferred_loads()
      → fence <= processed_step_seq 的异步 load 才真正启动
```

所以：

```text
deferred free 保护的是“block 归还给 BlockPool 的时间”；
它不阻止请求从 running/waiting 中移除，也不等价于 connector 的异步 save delayed-free。
```

---

## 2. 本文要回答的问题

```text
为什么某些 block 不能立即释放？
defer_block_free 什么时候开启？
max_concurrent_batches 和 async / PP 有什么关系？
sched_step_seq / processed_step_seq / last_sched_seq 分别表示什么？
deferred_frees / deferred_loads 里保存什么？
_free_request_blocks() 如何判断是否安全？
CoW retained blocks 为什么也复用这套 fence？
_drain_deferred_frees() / _drain_deferred_loads() 什么时候执行？
它和 finished_sending / WAITING_FOR_REMOTE_KVS / offloading flush 有什么区别？
```

---

## 3. 最小心智模型

可以把 block 释放分成两步：

```text
1. 从 request bookkeeping 中摘掉：
   req_to_blocks 不再认为这个 request 持有这些 blocks。

2. 还给 BlockPool：
   block.ref_cnt 减少，ref_cnt 为 0 的 block 进入 free queue，之后可被新请求复用。
```

普通同步场景这两步可以连续发生：

```text
request finished
  → kv_cache_manager.free(request)
  → pop req_to_blocks
  → block_pool.free_blocks(...)
```

但异步 / PP / KV consumer 场景下可能存在：

```text
Scheduler 已经决定释放 request A 的 block；
但某个 in-flight GPU step 仍在写 request A 的 KV；
同时 KV consumer 又可能把这些刚释放的 block 分配给 request B，准备 load remote KV；
如果 load 写入和旧 step 写入没有顺序约束，就会发生 block 数据竞态。
```

`deferred free` 的做法是：

```text
request A 的 bookkeeping 先清掉；
但 blocks 暂时不进入 BlockPool free queue；
等对应 in-flight step 的 output 被 update_from_output() 处理后，才真正归还。
```

---

## 4. 为什么会有异步释放竞态

### 4.1 多个 batch 可能同时 in-flight

`max_concurrent_batches` 定义在 `vllm/config/vllm.py` 的 `VllmConfig`：

```python
@property
def max_concurrent_batches(self) -> int:
    # PP requires PP-size concurrent batches to fill the pipeline.
    # Async scheduling requires 2 concurrent batches to overlap.
    pp_size = self.parallel_config.pipeline_parallel_size
    if self.scheduler_config.async_scheduling:
        return pp_size + self.scheduler_config.async_scheduling_depth - 1
    return pp_size
```

含义：

```text
PP：为了填满 pipeline，允许 PP-size 个 batch 在不同 stage 中重叠；
async scheduling：为了 schedule / execute 重叠，至少需要 2 个 batch；
async scheduling 且 pipeline_parallel_size > 1 时，重叠深度进一步按 async_scheduling_depth 累加。
```

只要 `max_concurrent_batches > 1`，Scheduler 就不能再假设：

```text
我处理当前输出时，之前所有 GPU 写都已经完全结束，且不会再碰旧 block。
```

### 4.2 KV consumer 让“释放后立即复用”更危险

Scheduler 初始化 connector 时有注释：

```python
# With overlapping batches (async scheduling or PP), a step may
# still be writing a freed request's KV blocks. A connector that
# receives KV can reallocate and fill those blocks via a load that
# isn't ordered against that write, so defer freeing them.
multiple_inflight_batches = self.vllm_config.max_concurrent_batches > 1
if multiple_inflight_batches and (
    kv_transfer_config.is_kv_consumer or self.connector.has_unordered_loads
):
    self.defer_block_free = True
```

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler.__init__`

这段注释已经把问题说清楚：

```text
旧 step 仍可能写 block X；
Scheduler 如果提前释放 block X；
KV consumer 可能立刻把 block X 分给另一个请求并 load remote KV；
旧 step 写入和 remote KV load 写入之间没有天然 ordering；
结果就是 KV 数据被覆盖或污染。
```

因此 deferred free 只在这个组合下开启：

```text
kv_transfer_config 存在；
当前实例是 KV consumer，或 connector 的 has_unordered_loads 为真；
max_concurrent_batches > 1。
```

`has_unordered_loads` 的默认语义是“consumer 角色”，connector 可以覆盖它来表达“我会在未与 compute stream 对齐的情况下往 block 里写 KV”。

---

## 5. defer_block_free 什么时候开启

Scheduler 初始化里：

```python
self.recompute_kv_load_failures = True
self.defer_block_free = False
self.defer_async_loads = False
...
kv_transfer_config = self.vllm_config.kv_transfer_config
if kv_transfer_config is not None:
    ...
    multiple_inflight_batches = self.vllm_config.max_concurrent_batches > 1
    if multiple_inflight_batches and (
        kv_transfer_config.is_kv_consumer or self.connector.has_unordered_loads
    ):
        self.defer_block_free = True
    # HiSparse keeps reading a released page until the pool reuses it,
    # so a load into a reused page must also wait for in-flight steps.
    self.defer_async_loads = (
        self.defer_block_free
        and kv_cache_config.hisparse_host_num_blocks is not None
    )
```

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler.__init__`

可以整理成表：

| 场景 | `defer_block_free` |
|---|---|
| 没有 KV connector | False |
| KV producer，但 connector 的 `has_unordered_loads` 为 False | False |
| KV consumer / unordered load，单 in-flight batch | False |
| KV consumer / unordered load，async scheduling / PP 导致多 in-flight batch | True |

`defer_async_loads` 是更窄的一档：只有开了 deferred free、并且 KV cache 配置了 HiSparse host blocks 时才为 True，它推迟的是“异步 load 的启动”，不是 block 归还。

注意：

```text
deferred free 不是所有 async scheduling 都开启；
它专门保护“remote KV load 与旧 GPU write 可能写到同一 block”的竞态。
```

---

## 6. deferred free 的核心状态

Scheduler 初始化时创建这些字段：

```python
# Counts of non-empty steps scheduled / processed. update_from_output
# is called once per scheduled step in FIFO order, so these stay in sync.
self.sched_step_seq = 0
self.processed_step_seq = 0
# FIFO of (fence_seq, blocks): blocks become safe to free once
# processed_step_seq >= fence_seq.
self.deferred_frees: deque[tuple[int, list[KVCacheBlock]]] = deque()
# Request id -> (fence_seq, num_external_tokens, connector prefix cache
# queries, hits): async KV loads started once processed_step_seq >=
# fence_seq.
self.deferred_loads: dict[str, tuple[int, int, int, int]] = {}
```

### 6.1 `sched_step_seq`

表示 Scheduler 已经发出去的非空执行 step 序号。

```text
非空 step：total_num_scheduled_tokens > 0；
只有真正会写 KV / 执行模型的 step 才推进 fence。
```

### 6.2 `processed_step_seq`

表示 Scheduler 已经处理完输出的非空 step 序号。

```text
update_from_output() 处理完某个非空 SchedulerOutput 后推进；
意味着这一步以及更早步骤的 GPU 写入已经完成。
```

### 6.3 `request.last_sched_seq`

记录某个 request 最近一次被调度到哪个非空 step。

```text
如果 request.last_sched_seq > processed_step_seq，说明它最近一次调度的 GPU 写还没被 Scheduler 确认完成；
此时不能把它的 blocks 还给 BlockPool。
```

字段定义在 `Request`：

```python
# Seq of the most recent step this request was scheduled in; fences
# deferred block freeing (see Scheduler._free_request_blocks).
self.last_sched_seq = 0
```

位置：`vllm/v1/request.py` 的 `Request`

### 6.4 `deferred_frees`

保存：

```text
(fence_seq, blocks)
```

其中：

```text
fence_seq：这些 blocks 最早可以归还的 step 序号；
blocks：已经从 req_to_blocks 摘出来，但还没有 free_blocks() 的 KVCacheBlock 列表。
```

### 6.5 `deferred_loads`

保存：

```text
request_id -> (fence_seq, num_external_tokens, prefix_cache_queries, prefix_cache_hits)
```

它表示“这个请求的异步 load 已经分配了 blocks，但 load 还没提交”，必须等 fence 对应的 step 处理完才真正通知 connector 去 load，避免 load 写入与仍在 in-flight 的旧 step 抢同一批 page。

---

## 7. schedule() 如何建立 fence

### 7.1 构造 SchedulerOutput 后推进 sched_step_seq

`Scheduler.schedule()` 末尾构造 `SchedulerOutput` 后：

```python
# Advance the fence only for non-empty steps (those that actually
# write KV and have their output processed later in update_from_output).
if self.defer_block_free and total_num_scheduled_tokens > 0:
    self.sched_step_seq += 1
```

关键点：

```text
只有 total_num_scheduled_tokens > 0 才推进；
因为 0-token step 不执行模型 forward，也不会写新的 KV。
```

### 7.2 _update_after_schedule 记录 request.last_sched_seq

之后进入 `_update_after_schedule()`：

```python
for req_id, num_scheduled_token in num_scheduled_tokens.items():
    request = self.requests[req_id]
    request.num_computed_tokens += num_scheduled_token
    request.num_in_flight_tokens += num_scheduled_token
    if self.defer_block_free:
        # Record the in-flight step, to fence deferred block freeing.
        request.last_sched_seq = self.sched_step_seq
```

这一步建立了 request 与 step fence 的关系：

```text
request 最近一次被安排写 KV 的 step = 当前 sched_step_seq。
```

如果这个 request 在该 step output 回来前被 abort / preempt / 结束，那么 `_free_request_blocks()` 会看到：

```text
request.last_sched_seq > processed_step_seq
```

于是进入 deferred free。

### 7.3 异步 load 的启动也受同一套 fence 约束

当 `defer_async_loads` 为真、且当前还有未处理完的非空 step 时，`schedule()` 不会立刻调用 `connector.update_state_after_alloc()`，而是先登记：

```python
defer_load = (
    load_kv_async
    and self.defer_async_loads
    and self.sched_step_seq > self.processed_step_seq
)
if defer_load:
    request.last_sched_seq = self.sched_step_seq
    self.deferred_loads[request_id] = (
        self.sched_step_seq,
        num_external_computed_tokens,
        connector_prefix_cache_queries,
        connector_prefix_cache_hits,
    )
else:
    self.connector.update_state_after_alloc(
        request,
        self.kv_cache_manager.get_blocks(request_id),
        num_external_computed_tokens,
    )
```

这样 load 目标 blocks 不会在旧 step 仍在写的时候就启动 remote load。

### 7.4 CoW / checkpoint retained blocks 也使用同一套 fence

Scheduler 在构造 `SchedulerOutput` 时会 drain KV cache manager 暂存的 CoW block copy 与 Mamba prefill checkpoint：

```python
kv_cache_block_copies, cow_retained_blocks = (
    self.kv_cache_manager.take_kv_cache_block_copies()
)
mamba_prefill_checkpoints, checkpoint_retained_blocks = (
    self.kv_cache_manager.take_mamba_prefill_checkpoints()
)
step_retained_blocks = cow_retained_blocks + checkpoint_retained_blocks
if step_retained_blocks:
    # The copies and checkpoints run with this step's execution; the
    # first non-empty step at or after it gets seq `sched_step_seq + 1`
    # (0-token steps do not advance the seq), and its completion implies
    # they have run.
    self._free_cow_retained_blocks(
        step_retained_blocks, self.sched_step_seq + 1
    )
```

`KVCacheManager.take_kv_cache_block_copies()` 会把 pending CoW copy 转成 `KVCacheBlockCopy(src_block_id, dst_block_id)`，同时返回 source / destination 两端 retained blocks：

```python
pending_copies: list[tuple[KVCacheBlock, KVCacheBlock]] = []
for mgr in self.coordinator.single_type_managers:
    pending_copies.extend(mgr.take_pending_cow_copies())
copies = [
    KVCacheBlockCopy(src_block_id=source_block.block_id, dst_block_id=cow_block.block_id)
    for source_block, cow_block in pending_copies
]
retained_blocks = [block for pair in pending_copies for block in pair]
```

位置：`vllm/v1/core/kv_cache_manager.py` 的 `KVCacheManager.take_kv_cache_block_copies`

这条路径不是 request finished 的释放路径，而是为了保证 block copy / checkpoint 对应的 retained 引用至少保留到执行该 copy 的非空 step 完成。它复用 `deferred_frees` 队列和 `processed_step_seq` fence。

---

## 8. _free_request_blocks() 如何判断是否安全

入口：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler._free_request_blocks`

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

它有两条路径。

### 8.1 安全路径：立即释放

满足任一条件就立即释放：

```text
defer_block_free == False；
或 request.last_sched_seq <= processed_step_seq。
```

调用：

```python
self.kv_cache_manager.free(request)
```

`KVCacheManager.free()` 最终会释放 request blocks：

```python
def free(self, request: Request) -> None:
    self.coordinator.free(request)
```

位置：`vllm/v1/core/kv_cache_manager.py` 的 `KVCacheManager.free`

`KVCacheCoordinator.free()` 会对每个 single-type manager 先做“只在释放时才 cache”的收尾，再真正 free：

```python
for manager in self.single_type_managers:
    manager.cache_blocks_on_free(request)
    manager.free(request.request_id)
```

位置：`vllm/v1/core/kv_cache_coordinator.py` 的 `KVCacheCoordinator.free`

`SingleTypeKVCacheManager.free()` 会：

```python
# Free blocks in reverse order, so that the tail blocks are freed first.
self.block_pool.free_blocks(reversed(self.pop_blocks_for_free(request_id)))
```

位置：`vllm/v1/core/single_type_kv_cache_manager.py` 的 `SingleTypeKVCacheManager.free`

### 8.2 不安全路径：先 pop，后延迟归还

如果：

```text
defer_block_free == True；
且 request.last_sched_seq > processed_step_seq。
```

说明该 request 最近调度的 step 还没确认完成。

这时：

```python
blocks = self.kv_cache_manager.pop_blocks_for_free(request)
if blocks:
    self.deferred_frees.append((self.sched_step_seq, blocks))
```

`pop_blocks_for_free()` 的语义是：

```text
从 request 的 req_to_blocks bookkeeping 中移除 blocks；
但不调用 block_pool.free_blocks()；
调用方必须稍后自己归还。
```

`KVCacheManager.pop_blocks_for_free()`：

```python
def pop_blocks_for_free(self, request: Request) -> list[KVCacheBlock]:
    """Pop the request's bookkeeping and return its blocks without
    returning them to the block pool. The caller must eventually free
    them in reverse order (so that tail blocks are evicted first).
    """
    return self.coordinator.pop_blocks_for_free(request)
```

位置：`vllm/v1/core/kv_cache_manager.py` 的 `KVCacheManager.pop_blocks_for_free`

`KVCacheCoordinator.pop_blocks_for_free()` 会跨所有 single-type manager 聚合 blocks：

```python
blocks: list[KVCacheBlock] = []
for manager in self.single_type_managers:
    manager.cache_blocks_on_free(request)
    blocks.extend(manager.pop_blocks_for_free(request.request_id))
return blocks
```

位置：`vllm/v1/core/kv_cache_coordinator.py` 的 `KVCacheCoordinator.pop_blocks_for_free`

`SingleTypeKVCacheManager.pop_blocks_for_free()`：

```python
# Default to [] in case a request is freed (aborted) before alloc.
req_blocks = self.req_to_blocks.pop(request_id, [])
self.num_cached_block.pop(request_id, None)
self._partial_hit_reqs.pop(request_id, None)
return trim_null_head(req_blocks)
```

位置：`vllm/v1/core/single_type_kv_cache_manager.py` 的 `SingleTypeKVCacheManager.pop_blocks_for_free`

这就是 deferred free 的核心：

```text
request 已经不再持有这些 blocks；
但 blocks 也还没进入 BlockPool free queue；
因此不会被新请求重新分配。
```

---

## 9. _drain_deferred_frees() / _drain_deferred_loads() 什么时候释放

### 9.1 update_from_output 确认 GPU 写完成

`Scheduler.update_from_output()` 开头：

```python
# Every GPU write enqueued by this and earlier steps has completed, so it is
# safe to return deferred-free blocks to the pool.
if self.defer_block_free and scheduler_output.total_num_scheduled_tokens > 0:
    self.processed_step_seq += 1
    self._drain_deferred_frees()
    self._drain_deferred_loads()
```

含义：

```text
只要某个非空 SchedulerOutput 的 ModelRunnerOutput 回来了，说明这个 step 的 GPU 写已经完成；
processed_step_seq 前进；
所有 fence <= processed_step_seq 的 deferred blocks 都可以归还；
所有 fence <= processed_step_seq 的 deferred loads 都可以启动。
```

### 9.2 _drain_deferred_frees 按 FIFO drain

```python
def _drain_deferred_frees(self):
    """Return deferred blocks whose fence step has completed.

    Fences are appended in near-monotonic order (a CoW retention fence
    can lead request-free fences by one step), so stop at the first
    pending one; any satisfied entry behind it is merely freed later.
    """
    while self.deferred_frees:
        fence, _ = self.deferred_frees[0]
        if fence > self.processed_step_seq:
            break
        _, blocks = self.deferred_frees.popleft()
        # Free in reverse order so that the tail blocks are evicted first.
        self.kv_cache_manager.block_pool.free_blocks(reversed(blocks))
```

这里有几个关键细节：

```text
1. deferred_frees 是 FIFO；
2. request-free fence 单调不下降，CoW retention fence 可能领先 request-free fence 一步；
3. 遇到第一个未完成 fence 就停止，后面即使有已满足的 entry 也只是晚一点释放；
4. 真正归还时直接调用 block_pool.free_blocks(reversed(blocks))；
5. request-free entry 不再经过 req_to_blocks，因为 request bookkeeping 已经在 pop_blocks_for_free() 中移除了。
```

`_free_cow_retained_blocks()` 与 request-free 路径的入队顺序不同，注意不要混用：

```python
def _free_cow_retained_blocks(self, blocks, fence_seq: int) -> None:
    if not self.defer_block_free or fence_seq <= self.processed_step_seq:
        self.kv_cache_manager.block_pool.free_blocks(blocks)
        return
    self.deferred_frees.append((fence_seq, blocks[::-1]))
```

也就是说 retained blocks 入队时已经倒序存放，drain 时的 `reversed(blocks)` 把它还原成原始顺序；request-free blocks 以分配顺序入队，drain 时会尾块先归还。

### 9.3 _drain_deferred_loads 启动被推迟的异步 load

```python
def _drain_deferred_loads(self) -> None:
    """Start deferred async loads whose fence step has completed."""
    for request_id, (fence, num_tokens, queries, hits) in list(
        self.deferred_loads.items()
    ):
        if fence > self.processed_step_seq:
            break
        del self.deferred_loads[request_id]
        assert self.connector is not None
        request = self.requests[request_id]
        self.connector.update_state_after_alloc(
            request, self.kv_cache_manager.get_blocks(request_id), num_tokens
        )
        if self.connector_prefix_cache_stats is not None and queries != 0:
            ...
```

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler._drain_deferred_loads`

它做两件事：

```text
1. 让 connector 真正开始 load（update_state_after_alloc）；
2. 补记 connector prefix cache 统计。
```

---

## 10. BlockPool.free_blocks 真正做什么

入口：`vllm/v1/core/block_pool.py` 的 `BlockPool.free_blocks`

```python
def free_blocks(self, ordered_blocks, evict_first: bool = False) -> None:
```

核心逻辑：

```python
for block in ordered_blocks:
    if block.is_null:  # never pooled; its ref_cnt is not maintained
        continue
    if block.pool is not None and block.pool is not self._weak_self:
        pool = block.pool()
        if pool is not None:
            other_pools.setdefault(pool, []).append(block)
        continue
    block.ref_cnt -= 1
    if block.ref_cnt == 0:
        if block.block_hash is None or not self.enable_caching or evict_first:
            # LIFO reuse of non-cached blocks for better GPU locality,
            # and of cached ones when asked to evict them first.
            blocks_to_evict_first.append(block)
        else:
            # FIFO reuse of cached blocks for LRU eviction behavior.
            blocks_to_evict_last.append(block)

# Blocks to reuse first are prepended to the front of the free queue.
self.free_block_queue.prepend_n(blocks_to_evict_first)
# Blocks to reuse last are appended to the end of the free queue.
self.free_block_queue.append_n(blocks_to_evict_last)
```

这说明：

```text
free_blocks 只是减少 ref_cnt；
null block 不参与 ref_cnt / free queue；
归属其他 BlockPool（如 host 侧）的 block 会被转发给那个 pool；
只有 ref_cnt 归零才进入 free queue；
不带 hash（或关闭 caching、或要求 evict_first）的 blocks 放队首，优先复用；
带 block_hash 的 cached blocks 放队尾，保留 hash 作为 prefix cache eviction candidate。
```

因此 deferred free 延迟的是：

```text
ref_cnt-- 和进入 free queue 的时间。
```

它不是简单延迟删除 Python 对象，而是延迟 block 可复用性。

---

## 11. 哪些路径会触发 _free_request_blocks()

### 11.1 正常请求结束

`update_from_output()` 检测 stopped 后：

```python
if stopped:
    finished = self._handle_stopped_request(request)
    if finished:
        kv_transfer_params = self._free_request(request)
```

`_free_request()` 中会先问 connector 要不要延迟，再决定是否立刻释放：

```python
connector_delay_free_blocks, kv_xfer_params = self._connector_finished(request)
...
if connector_delay_free_blocks:
    self._kv_transfer_req_ids.add(request_id)
delay_free_blocks |= connector_delay_free_blocks
if not delay_free_blocks:
    self._free_blocks(request)
```

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler._free_request`

`_free_blocks()` 会调用：

```python
def _free_blocks(self, request: Request):
    assert request.is_finished()
    self._free_request_blocks(request)
    del self.requests[request.request_id]
    self._kv_transfer_req_ids.discard(request.request_id)
```

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler._free_blocks`

### 11.2 外部 abort / finish_requests

`finish_requests()` 设置状态后调用：

```python
request.status = finished_status
self._free_request(request, delay_free_blocks=delay_free_blocks)
if delay_free_blocks:
    self._aborted_kv_loads.add(request.request_id)
```

如果请求正在 `WAITING_FOR_REMOTE_KVS`，可能会额外设置 `delay_free_blocks=True`：

```python
# A deferred load never started, so it will not report done.
delay_free_blocks = (
    self.deferred_loads.pop(request.request_id, None) is None
    and request.request_id not in self.finished_recving_kv_req_ids
)
self.finished_recving_kv_req_ids.discard(request.request_id)
self.failed_recving_kv_req_ids.discard(request.request_id)
```

### 11.3 preemption

`_preempt_request()` 中：

```python
self._free_request_blocks(request)
self.encoder_cache_manager.free(request)
self._pending_encoder_input_ids.pop(request.request_id, None)
self._inflight_prefills.discard(request)
request.status = RequestStatus.PREEMPTED
request.num_computed_tokens = 0
```

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler._preempt_request`

这说明 preemption 也会释放 request 当前 KV blocks。

如果该 request 最近调度的 step 还没完成，释放同样会进入 deferred free。

### 11.4 KV transfer 完成后的 delayed request 释放

`_update_from_kv_xfer_finished()` 中，`finished_sending` 会触发：

```python
for req_id in kv_connector_output.finished_sending or ():
    logger.debug("Finished sending KV transfer for request %s", req_id)
    assert req_id in self.requests
    self._free_blocks(self.requests[req_id])
```

`finished_recving` 如果对应请求已经 finished，也会：

```python
else:
    assert RequestStatus.is_finished(req.status)
    self._aborted_kv_loads.discard(req_id)
    self._free_blocks(self.requests[req_id])
```

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler._update_from_kv_xfer_finished`

这意味着：

```text
connector delayed-free 完成后，最终释放仍然会经过 _free_request_blocks()；
如果 step fence 仍未满足，依旧可能进入 deferred_frees。
```

---

## 12. deferred free 和 connector delayed-free 的区别

这两个概念很容易混淆。

### 12.1 connector delayed-free

来源：

```text
connector.request_finished*() 返回 delay_free_blocks=True。
```

作用：

```text
请求结束后，connector 还要异步 save/send 这个 request 的 KV blocks；
Scheduler 暂时不调用 _free_blocks()；
request 继续留在 self.requests；
等 Worker 返回 finished_sending / finished_recving 后再释放。
```

典型：

```text
NIXL push P-side WRITE。
```

### 12.2 deferred free

来源：

```text
_free_request_blocks() 判断 request.last_sched_seq > processed_step_seq。
```

作用：

```text
Scheduler 已经决定释放 blocks；
request bookkeeping 已经 pop；
但 blocks 暂时不还给 BlockPool；
等对应 in-flight GPU step output 被处理后再 free_blocks()。
```

### 12.3 二者关系

顺序上可能叠加：

```text
request finished
  → connector_delay_free_blocks=True
  → 暂时不进入 _free_blocks()
  → later finished_sending
  → _free_blocks()
      → _free_request_blocks()
          → 如果 step fence 未完成，再进入 deferred_frees
```

所以：

```text
connector delayed-free：推迟“开始释放 request blocks”；
deferred free：推迟“把已摘出的 blocks 归还 BlockPool”。
```

---

## 13. deferred free 和 WAITING_FOR_REMOTE_KVS 的关系

异步 external KV load 会让请求进入：

```text
RequestStatus.WAITING_FOR_REMOTE_KVS
```

调度时：

```python
if load_kv_async:
    # If loading async, allocate memory and put request
    # into the WAITING_FOR_REMOTE_KV state.
    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    self._kv_transfer_req_ids.add(request.request_id)
    num_async_kv_loads += 1
    ...
    request.num_computed_tokens = num_computed_tokens
    ...
    self._reserve_parked(request)
    self._set_kv_fetch_stage(request, KV_FETCH_IN_PROGRESS)
    skip_request(request_queue)
    continue
```

请求会留在 `kv_holding_waiting` 这类“持有 KV blocks 的等待队列”里，而不是普通 waiting。

如果这个请求在 remote KV load 完成前被 abort：

```python
if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
    # A deferred load never started, so it will not report done.
    delay_free_blocks = (
        self.deferred_loads.pop(request.request_id, None) is None
        and request.request_id not in self.finished_recving_kv_req_ids
    )
```

含义：

```text
remote KV load 还没完成时，也不能释放目标 blocks；
否则 worker / connector 可能还在把远端 KV 写入这些 blocks。
```

load 完成后：

```python
for req_id in kv_connector_output.finished_recving or ():
    ...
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

这里和 deferred free 的关系是：

```text
WAITING_FOR_REMOTE_KVS 的 delay_free_blocks 保护的是“remote load 正在写”；
deferred free 保护的是“旧 GPU step 可能仍在写”；
两者都可能阻止 blocks 过早进入 BlockPool。
```

---

## 14. deferred free 和 offloading flush 的区别

Offloading connector 还有另一套安全机制：

```text
_block_id_to_pending_jobs
_current_batch_jobs_to_flush
jobs_to_flush
```

`OffloadingConnectorScheduler.build_connector_meta()` 中，先收集被抢占请求的未提交 job，再 fence 源 block 可能在本 step 被写的 store job：

```python
# Flush jobs for preempted requests.
for req_id in scheduler_output.preempted_req_ids or ():
    ...
    jobs_to_flush = (
        req_status.transfer_jobs - self._current_batch_load_jobs.keys()
    )
    ...
    self._current_batch_jobs_to_flush.update(jobs_to_flush)

# Fence stores whose source blocks may be written in this step.
if (
    self._block_id_to_pending_jobs
    and not self._block_id_to_pending_jobs.keys().isdisjoint(
        self._current_batch_write_candidate_block_ids
    )
):
```

位置：`vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py` 的 `build_connector_meta`

最终写进 metadata：

```python
meta = OffloadingConnectorMetadata(
    load_jobs=self._current_batch_load_jobs,
    store_jobs=store_jobs,
    jobs_to_flush=self._current_batch_jobs_to_flush,
    offloading_enabled=self._offloading_enabled,
)
```

Worker 侧在 `handle_preemptions()` 中把 `jobs_to_flush` 从 `store_jobs` 取出、提交后 `wait()`：

```python
if kv_connector_metadata.jobs_to_flush:
    for job_id in kv_connector_metadata.jobs_to_flush:
        entry = kv_connector_metadata.store_jobs.pop(job_id, None)
        ...
        self._unsubmitted_store_jobs.append((job_id, entry.src_spec, entry.dst_spec))

# Submit deferred stores from previous step (and jobs_to_flush above).
...
if kv_connector_metadata.jobs_to_flush:
    self.worker.wait(kv_connector_metadata.jobs_to_flush)
```

位置：`vllm/distributed/kv_transfer/kv_connector/v1/offloading/worker.py` 的 `handle_preemptions`

这个机制解决的是：

```text
某个 offload store job 还没完成；
它依赖的 block 即将被重新分配 / 被本 step 写入；
那就让 worker flush 对应 job，确保 store 完成后再复用。
```

它和 deferred free 的区别：

```text
deferred free：阻止 block 进入 BlockPool free queue；
offloading flush：block 可能已经要被复用，但复用前强制完成依赖它的 store job。
```

二者可以共同存在，但保护的竞态不同。

---

## 15. 为什么 _drain_deferred_frees 在 update_from_output 开头执行

`update_from_output()` 一开始就：

```python
if self.defer_block_free and scheduler_output.total_num_scheduled_tokens > 0:
    self.processed_step_seq += 1
    self._drain_deferred_frees()
    self._drain_deferred_loads()
```

原因是：

```text
拿到 model_runner_output，说明这个 scheduler_output 对应的 worker 执行已经结束；
此时该 step 写过的 KV blocks 不会再被旧 step 写入；
可以尽早归还满足 fence 的 blocks，增加本轮后续调度可用 block 数；
同时可以尽早启动被推迟的异步 load。
```

注意：

```text
update_from_output 是按 scheduled step FIFO 调用；
sched_step_seq / processed_step_seq 才能用简单单调计数作为 fence。
```

源码注释：

```text
update_from_output is called once per scheduled step in FIFO order, so these stay in sync.
```

---

## 16. 为什么 append 的 fence 用 sched_step_seq

不安全释放时：

```python
self.deferred_frees.append((self.sched_step_seq, blocks))
```

直觉上可能会问：为什么不用 `request.last_sched_seq`？

源码使用 `sched_step_seq` 的效果是更保守：

```text
如果 request 最近写入在 step N；
当前 Scheduler 已经发出了 step M（M >= N）；
把 fence 设为 M，意味着等到当前已发出的更晚 step 也 processed 后再归还；
这样不会早于 request.last_sched_seq，安全但可能稍微晚一点释放。
```

因此时间线示例里的 `deferred_frees.append((1, A_blocks))` 只对应“当前已发出的最新非空 step 仍是 1”的情况；如果释放发生时 Scheduler 已经发出后续非空 step，实际 fence 会是更大的 `sched_step_seq`。

这和注释保持一致：

```text
FIFO of (fence_seq, blocks): blocks become safe to free once processed_step_seq >= fence_seq.
```

---

## 17. 常见时间线示例

### 17.1 单 batch，同步执行

```text
defer_block_free = False

step 1 schedule request A
step 1 output returns
request A finished
_free_request_blocks(A)
  → kv_cache_manager.free(A)
  → blocks 立即进入 BlockPool
```

没有 deferred free。

### 17.2 KV consumer + async scheduling，abort in-flight 请求

```text
defer_block_free = True
processed_step_seq = 0

schedule step 1:
  sched_step_seq = 1
  request A.last_sched_seq = 1
  Worker 正在执行 step 1

用户 abort A:
  finish_requests(A)
  _free_request_blocks(A)
  A.last_sched_seq=1 > processed_step_seq=0
  → pop_blocks_for_free(A)
  → deferred_frees.append((1, A_blocks))
  → A_blocks 不在 req_to_blocks，也不在 BlockPool free queue

step 1 output returns:
  update_from_output(step 1)
  processed_step_seq = 1
  _drain_deferred_frees()
  fence=1 <= processed_step_seq=1
  → block_pool.free_blocks(A_blocks)
```

核心安全点：

```text
在 step 1 output 回来前，A_blocks 不会被 request B 的 external KV load 复用。
```

### 17.3 KV consumer + PP 场景下 preempt running 请求

```text
KV consumer + PP 允许多个 batch 处在不同 pipeline stage；
request A 被 preempt；
_preempt_request(A)
  → _free_request_blocks(A)
  → 如果 A 最近 step 还没 processed，则进入 deferred_frees；
后续按 processed_step_seq drain。
```

这避免：

```text
前一 pipeline stage 还可能写 A 的 KV；
但 block 已经被后续 batch 复用。
```

### 17.4 connector delayed-free 后再 deferred free

```text
request A finished
connector.request_finished*() 返回 delay_free_blocks=True
Scheduler 暂不 _free_blocks(A)

later Worker 返回 finished_sending={A}
_update_from_kv_xfer_finished()
  → _free_blocks(A)
  → _free_request_blocks(A)
      → 如果 A.last_sched_seq 仍未 processed，则进入 deferred_frees
      → 否则立即归还 BlockPool
```

这说明：

```text
finished_sending 只是 connector transfer 完成；
最终能否立刻归还 BlockPool，还要看 step fence。
```

### 17.5 HiSparse + deferred async load

```text
defer_block_free = True，且配置了 HiSparse host blocks → defer_async_loads = True

step 1 schedule 一个 async load 请求 R（load_kv_async=True）
  → sched_step_seq=1 > processed_step_seq=0
  → request R.last_sched_seq = 1
  → deferred_loads[R] = (1, num_external_tokens, queries, hits)

step 1 output returns:
  processed_step_seq = 1
  _drain_deferred_loads()
  → connector.update_state_after_alloc(R, blocks, num_external_tokens)
  → load 此时才真正开始
```

这避免 load 在旧 step 仍在读同一 page 时写入。

---

## 18. 容易疑惑的点

### 18.1 deferred free 是否会删除 request？

`_free_blocks()` 会删除 request：

```python
self._free_request_blocks(request)
del self.requests[request.request_id]
self._kv_transfer_req_ids.discard(request.request_id)
```

即使 blocks 进入 `deferred_frees`，request 也会从 `self.requests` 删除。

所以：

```text
request 生命周期可以结束；
block 归还 BlockPool 可以延后。
```

### 18.2 deferred_frees 里的 blocks 还属于 request 吗？

不属于。

`pop_blocks_for_free()` 已经把它们从 `req_to_blocks` 中移除。

它们处于中间状态：

```text
不属于 request；
也不在 BlockPool free queue；
只由 deferred_frees 持有，等待 fence 完成。
```

### 18.3 为什么不直接等 output 回来再释放 request？

因为 request 的调度状态、队列状态、输出回收可以先完成。

只要 block 不被复用，就能避免 KV 数据竞态。

```text
deferred free 只延迟资源归还，不延迟整个请求状态机。
```

### 18.4 0-token step 会推进 fence 吗？

不会。

`schedule()` 里：

```python
if self.defer_block_free and total_num_scheduled_tokens > 0:
    self.sched_step_seq += 1
```

`update_from_output()` 里也只有非空 step 才：

```python
if self.defer_block_free and scheduler_output.total_num_scheduled_tokens > 0:
    self.processed_step_seq += 1
```

因为 0-token step 不写 KV。

### 18.5 deferred free 是否会减少可用 blocks，导致调度更保守？

会短暂减少。

进入 `deferred_frees` 的 blocks 不在 free queue 中，因此 `block_pool.get_num_free_blocks()` 看不到它们。

这是有意的：

```text
宁愿短暂少用一些 blocks，也不能把仍可能被旧 GPU step 写入的 blocks 分给新请求。
```

### 18.6 为什么 free 时要 reversed(blocks)？

`SingleTypeKVCacheManager.free()` 的注释：

```text
Free blocks in reverse order, so that the tail blocks are freed first.
```

`_drain_deferred_frees()` 也保持同样规则：

```python
self.kv_cache_manager.block_pool.free_blocks(reversed(blocks))
```

但 CoW / checkpoint retained blocks 是例外：它们入队时已经倒序（`blocks[::-1]`），drain 时的 `reversed()` 只是还原原始顺序。

### 18.7 has_requests 为什么还要看 finished requests / pending push work？

Scheduler 里：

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

原因：

```text
请求可能已经 finished，但 connector delayed-free 还没结束；
也可能 NIXL push 还有 pending work；
engine loop 必须继续 step，Worker 才能推进 transfer 并返回 finished_sending/finished_recving。
```

这不是 deferred free 本身，但会影响 delayed blocks 最终能不能被释放。

---

## 19. 总结

`deferred free` 主链路可以压缩成：

```text
KV consumer / unordered load + 多 in-flight batch
  → defer_block_free=True
  → schedule 非空 step 时 sched_step_seq++
  → scheduled request 记录 last_sched_seq
  → request finished / preempted / transfer done 时尝试 free
  → 如果 last_sched_seq 尚未 processed：
        pop_blocks_for_free()
        deferred_frees.append((sched_step_seq, blocks))
    否则：
        kv_cache_manager.free()
  → 若本 step 携带 KV block CoW copy / Mamba prefill checkpoint，
    retained blocks 也按 sched_step_seq + 1 建 fence
  → update_from_output 非空 step 时 processed_step_seq++
  → drain fence <= processed_step_seq 的 blocks
  → block_pool.free_blocks(reversed(blocks))
  → drain fence <= processed_step_seq 的 deferred loads，通知 connector 启动 load
```

最关键的边界是：

```text
deferred free 不是“请求不结束”；
也不是“connector save 还没完成”；
它是“blocks 已经从 request 中摘掉，但暂时不能进入 BlockPool free queue”。
```

如果只记一句话：

```text
在 KV consumer 的 async / PP 场景下，deferred free 用 step fence 保证旧 in-flight GPU 写完成之后，才把已释放请求的 KV blocks 重新交给 BlockPool，从而避免 remote KV load 和旧 batch 写入复用同一 block 的竞态。
```
