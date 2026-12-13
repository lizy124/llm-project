# 05. 外部 KV Cache 如何 load 回本地？

源码位置：

- `vllm/v1/core/sched/scheduler.py`
- `vllm/v1/core/sched/output.py`
- `vllm/v1/core/kv_cache_manager.py`
- `vllm/v1/core/kv_cache_coordinator.py`
- `vllm/v1/core/single_type_kv_cache_manager.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/base.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_scheduler.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/offloading/worker.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/offloading_connector.py`
- `vllm/v1/worker/gpu/kv_connector.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/outputs.py`

本问题关注：外部 KV Cache 命中后，Scheduler 如何把“远端已有 KV”转成本地 block 分配和 load 计划；`load_kv_async=True` 为什么会让本轮不 forward；`delay_cache_blocks=True` 为什么必须存在；Worker / ModelRunner 如何发起 load；`finished_recving` 如何回到 Scheduler 并让 `WAITING_FOR_REMOTE_KVS` 请求恢复调度；以及 load 失败时如何进入 invalid blocks / recompute 链路。

---

## 1. 一句话回答

外部 KV load 的本质是：

```text
把原本需要本地 prefill forward 的一段 prompt token，
转换成“先分配本地 KV blocks，再由 Worker connector 从外部系统把 KV 写回这些 blocks”。
```

如果 connector 返回：

```text
(num_external_computed_tokens > 0, load_kv_async=True)
```

Scheduler 会：

```text
1. 给这些外部 KV token 分配本地 block；
2. 构造 SchedulerOutput.kv_connector_metadata；
3. 把请求置为 WAITING_FOR_REMOTE_KVS；
4. 本轮不把它加入 running，也不 forward；
5. 等 Worker 报告 finished_recving 后，再把请求恢复成 WAITING / PREEMPTED 继续调度。
```

最小心智模型：

```text
外部 KV load = Scheduler 先预留本地 KV block，Worker 异步填充这些 block，Scheduler 收到 finished_recving 后再承认这些 token 已经 computed。
```

---

## 2. 总体主链路

完整链路可以压缩成：

```text
WAITING request
  → Scheduler 查询本地 prefix cache
  → connector.get_num_new_matched_tokens(request, block_aligned_local_hit)
  → 得到 num_external_computed_tokens / load_kv_async
  → KVCacheManager.allocate_slots(... num_external_computed_tokens, delay_cache_blocks=load_kv_async)
  → 为远端 KV 分配本地 blocks
  → connector.update_state_after_alloc(request, blocks, num_external_tokens)
  → connector.build_connector_meta(scheduler_output)
  → SchedulerOutput.kv_connector_metadata
  → Executor / Worker / ModelRunner.execute_model()
  → kv_connector.pre_forward(...) → bind_connector_metadata(...)
  → kv_connector.start_load_kv(forward_context, ...)
  → Worker connector 发起外部 KV load
  → kv_connector.post_forward(...) → get_transfer_results(...)
  → ModelRunnerOutput.kv_connector_output.finished_recving
  → Scheduler.update_from_output()
  → _update_from_kv_xfer_finished()
  → finished_recving_kv_req_ids.add(req_id)
  → 下一轮 schedule() promote WAITING_FOR_REMOTE_KVS
  → _update_waiting_for_remote_kv()
  → cache_blocks() / 调整 num_computed_tokens
  → 请求重新进入 WAITING / PREEMPTED
  → 后续按普通请求继续 schedule
```

关键点是：

```text
load 的发起发生在 Worker / ModelRunner 侧；
load 的完成闭环发生在 Scheduler.update_from_output() 之后的下一轮 schedule()。
```

---

## 3. 涉及的核心对象

### 3.1 Request.kv_transfer_params

外部 KV load 通常由请求上的 `kv_transfer_params` 驱动。V1 `Request` 初始化时会从 `sampling_params.extra_args["kv_transfer_params"]` 读取它；pooling params 目前不会设置这个字段。同一处还会读取 `ec_transfer_params`。

位置：`vllm/v1/request.py` 中的 `Request.__init__()`。

以 NIXL pull 为例，常见字段包括：

```text
do_remote_prefill
remote_block_ids
remote_engine_id
remote_request_id
remote_host
remote_port
remote_num_tokens
do_remote_decode
transfer_id
```

这些字段告诉 Scheduler 侧 connector：

```text
远端是否有可读 KV；
远端请求是谁；
远端 block ids 是什么；
需要从哪个 engine / host / port 读取；
push 模式下本次 transfer 的唯一标识。
```

另外 `Request.skip_reading_external_kv` 为真时（例如请求设置了 `prefix_cache_hit_limit`），Scheduler 会忽略 connector 的外部命中，只用本地 prefix cache。

### 3.2 Scheduler 侧 connector

抽象接口在：`vllm/distributed/kv_transfer/kv_connector/v1/base.py` 中的 `KVConnectorBase_V1`。

与 load 直接相关的是：

```text
get_num_new_matched_tokens(request, num_computed_tokens)
get_loaded_kv_cache_group_ids(request)
update_state_after_alloc(request, blocks, num_external_tokens)
build_connector_meta(scheduler_output)
update_connector_output(connector_output)
```

Scheduler 侧 connector 不真正搬 KV 数据。它只做：

```text
命中判断、状态记录、metadata 构造、worker 回报处理。
```

### 3.3 Worker 侧 connector

抽象接口在：`vllm/distributed/kv_transfer/kv_connector/v1/base.py` 中的 Worker-side methods。

与 load 直接相关的是：

```text
handle_preemptions(kv_connector_metadata)
bind_connector_metadata(metadata)
start_load_kv(forward_context, **kwargs)
wait_for_layer_load(layer_name)
get_transfer_results(finished_req_ids)
get_block_ids_with_load_errors()
build_connector_worker_meta()
clear_connector_metadata()
```

Worker 侧 connector 负责真正把外部 KV 写入本地 paged KV buffer。

### 3.4 SchedulerOutput.kv_connector_metadata

定义在：`vllm/v1/core/sched/output.py` 中的 `SchedulerOutput.kv_connector_metadata`。

它是：

```text
Scheduler connector → Worker connector 的一轮 KV transfer 计划。
```

不同 connector 的 metadata 类型不同。例如 NIXL 使用 `NixlConnectorMetadata`，Offloading 使用 `OffloadingConnectorMetadata`。

与 load 一起下发的还有：

```text
has_sync_kv_loads         本轮是否有同步 load，需要 Worker 在 forward 前启动
has_pending_kv_transfers  是否还有异步 transfer 在飞，Worker 可轮询完成状态
kv_checksum_scheduled     KV checksum 需要校验哪些 block
```

### 3.5 KVConnectorOutput

定义在：`vllm/v1/outputs.py` 中的 `KVConnectorOutput`。

与 load 相关的字段：

```text
finished_recving        哪些请求的 async load 完成（失败也计入）
failed_recving          哪些请求的 load 失败（按 request 标识）
invalid_block_ids       哪些外部 KV block load 失败（仅单 KV group 布局）
kv_connector_stats      worker 侧 connector 统计
kv_cache_events         connector 产生的 KV cache events
kv_connector_worker_meta worker → scheduler 的附加 metadata
kv_checksums            本步产生的 KV checksum 记录
```

---

## 4. Scheduler 什么时候查询外部 KV

外部 KV 查询发生在 WAITING 请求调度阶段（`Scheduler.schedule()` 的 waiting 循环）。

核心前提是：

```text
request.num_computed_tokens == 0
```

这说明这是一个尚未在本地跑起来的新请求，或者是被抢占后重新等待的请求，需要重新判断本地 / 外部 prefix 命中。async load 完成后回到 WAITING 的请求通常已经带着 `num_computed_tokens > 0`，会走“KVTransfer: WAITING reqs have num_computed_tokens > 0”分支，不再重新查询 connector。

流程是：

```text
1. 先查本地 prefix cache；
2. 再把 block 对齐后的本地命中 token 数传给 connector；
3. connector 只返回“本地已 computed 之后，外部还能补多少 token”。
```

对应代码：

```text
(new_computed_blocks, num_new_local_computed_tokens,
 request.shared_prefix_boundary, hit_diverged)
    = self._get_local_prefix_cache_hit(request, max_cache_hit_length)

partial_tail = num_new_local_computed_tokens % self.block_size
block_aligned_local = num_new_local_computed_tokens - partial_tail

ext_tokens, load_kv_async =
    connector.get_num_new_matched_tokens(request, block_aligned_local)

num_external_computed_tokens = ext_tokens
num_computed_tokens = num_new_local_computed_tokens + num_external_computed_tokens
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.schedule()`。

---

## 5. 本地 prefix hit 和外部 KV hit 如何合并

Scheduler 把已计算 token 分成两段：

```text
local computed tokens：
  本地 prefix cache 已命中的 token。

external computed tokens：
  外部 KV cache 命中的 token，需要 load 回本地 block。
```

最终：

```text
num_computed_tokens = num_new_local_computed_tokens + num_external_computed_tokens
```

注意：

```text
connector.get_num_new_matched_tokens() 的 num_computed_tokens 参数是 block 对齐后的本地命中 token 数。
```

也就是说，connector 不能重复计算本地 prefix cache 已经命中的部分，它只负责回答：

```text
从 block_aligned_local_hit 之后开始，外部还能提供多少 token 的 KV？
```

还有一个 sub-block tail 的处理细节：如果本地命中停在一个 block 中间，而远端命中严格超过本地命中，Scheduler 会丢掉这段 tail，让远端 load 直接覆盖它：

```python
if partial_tail and ext_tokens > partial_tail:
    new_computed_blocks = (
        self.kv_cache_manager.truncate_computed_blocks(
            new_computed_blocks, block_aligned_local
        )
    )
    num_new_local_computed_tokens = block_aligned_local
    num_external_computed_tokens = ext_tokens
elif partial_tail:
    num_external_computed_tokens = 0
    load_kv_async = False
else:
    num_external_computed_tokens = ext_tokens
```

这样做的好处是：

```text
避免本地 tail block 的 copy-on-write 与远端 load 写入竞争；
远端不占优势时则保留本地 tail，不做任何外部 load。
```

---

## 6. get_num_new_matched_tokens() 返回什么

接口返回：

```text
(tuple[int | None, bool])
```

含义是：

```text
第一个值：外部 KV cache 可提供的新增 token 数。
  0     → 没有外部命中；
  N>0   → 有 N 个 token 可以从外部 load；
  None  → connector 暂时无法确定，Scheduler 稍后再查。

第二个值：是否异步 load。
  True  → 这些 token 会在 scheduler step 之间异步加载；
  False → 不需要进入 WAITING_FOR_REMOTE_KVS。
```

接口约束：

```text
如果第一个值是 0，第二个值必须是 False。
```

### 6.1 返回 None 的含义

如果返回：

```text
ext_tokens is None
```

Scheduler 用 `skip_request(request_queue)` 把请求移出当前队列并记入 `deferred_waiting`，稍后再尝试。

这表示 connector 还没准备好判断命中，而不是请求失败。

### 6.2 NIXL pull 示例

`NixlPullConnectorScheduler.get_num_new_matched_tokens()`：`vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_scheduler.py`。

remote prefill 场景：

```text
如果 kv_transfer_params.do_remote_prefill=True：
  actual = self._get_remote_prefill_token_count(request)
  count = actual - num_computed_tokens
  如果 count > 0：返回 (count, True)
```

其中 `_get_remote_prefill_token_count()` 给出的是 `num_prompt_tokens` 减去 P/D 双方约定的 prefill backoff：prefiller 故意少算尾部若干 token，让 decoder 侧本地重算。Mamba 模型在开启 `mamba_checkpoint_backoff` 时会把 backoff 扩大到最近的 state checkpoint，让 decoder 重算尾部并缓存该 state。

remote decode / block ids 场景：

```text
如果 do_remote_decode=True 且带 remote_block_ids 与 remote engine/request/host/port：
  count = min(remote_num_tokens, num_prompt_tokens) - num_computed_tokens
  如果 count 低于 kv_recompute_threshold，返回 (0, False) 选择本地重算；
  否则返回 (count, True)。
```

没有远端 prefill 需求时返回 `(0, False)`。

### 6.3 Offloading 示例

`OffloadingConnectorScheduler.get_num_new_matched_tokens()`：`vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py`。

它会：

```text
1. 打开本 step 的 manager 作用域（_acquire_step()）；
2. 清空上一轮 group state 的 block_ids；
3. 如果请求仍有 in-flight transfers，返回 (None, False) 延后重试；
4. 记录本地 computed tokens；
5. 在 offloading 不可读 / 已 load 失败 / 未就绪时直接给 0；
6. 否则查 offload manager 是否命中（_lookup），命中后提交（_commit_load）；
7. 如果这次命中要走同步 load，第二个返回值会是 False，否则是 bool(num_hit_tokens)。
```

这说明 offloading connector 的外部 KV load 既可能是同步也可能是异步，取决于 `_reserve_sync_load()` 的判定。

---

## 7. load_kv_async=True 表示什么

当：

```text
load_kv_async=True
```

Scheduler 的语义是：

```text
这批外部 KV 不能在当前 schedule() 内同步视为就绪；
必须先分配本地 blocks，发起 Worker 侧 load，
等后续 finished_recving 回来后才能继续调度这个请求。
```

对应分支：

```python
if load_kv_async:
    # KVTransfer: loading remote KV, do not allocate for new work.
    assert num_external_computed_tokens > 0
    num_new_tokens = 0
```

这就是为什么异步 load 时本轮不 forward：

```text
本轮只有“为外部 KV 准备落地点 + 发起 load”的意义，
没有本地要计算的新 token。
```

---

## 8. 为什么 load_kv_async 时 num_new_tokens = 0

因为外部 KV 命中的 token 已经在远端算过，它们本轮不需要本地模型 forward。

Scheduler 把本轮动作拆成：

```text
num_external_computed_tokens：
  需要分配本地 KV slot，并由 connector load 内容。

num_new_tokens：
  需要本地 forward 计算的 token。
```

异步 load 的第一步只做前者，所以：

```text
num_new_tokens = 0
```

这样有两个结果：

```text
1. allocate_slots() 仍然允许执行，因为 num_external_computed_tokens > 0；
2. SchedulerOutput.total_num_scheduled_tokens 不会因为这个请求增加。
```

`KVCacheManager.allocate_slots()` 特意允许这种情况：

```python
# A step may need no slots of its own while still adopting computed
# tokens: an async KV load, or a chunk that ends inside the replayed
# range of a hit (SWA bounded replay).
if (
    num_new_tokens == 0
    and num_external_computed_tokens == 0
    and num_new_computed_tokens == 0
):
    raise ValueError(
        "num_new_tokens must be greater than 0 when there are no "
        "computed tokens to adopt"
    )
```

也就是说：

```text
num_new_tokens == 0 是合法的，前提是存在 external computed tokens 或本地已命中的 computed tokens。
```

---

## 9. allocate_slots() 如何为外部 KV 分配本地 block

调用位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.schedule()`。

异步 load 时关键参数是：

```text
num_new_tokens=0
num_new_computed_tokens=num_new_local_computed_tokens
new_computed_blocks=new_computed_blocks
num_external_computed_tokens=num_external_computed_tokens
delay_cache_blocks=True
num_lookahead_tokens=0 if load_kv_async and num_lookahead_tokens > 0 else normal lookahead
skip_zeroing_group_ids=connector.get_loaded_kv_cache_group_ids(request)
full_sequence_must_fit=scheduler_reserve_full_isl
reserved_blocks=_inflight_prefill_reserved_blocks() + _spec_decode_step_blocks
has_scheduled_reqs=bool(self.running)
```

`allocate_slots()` 内部会：

```text
1. 计算 total_computed_tokens = local + external；
2. remove_skipped_blocks() 释放窗口外 blocks；
3. get_num_blocks_to_allocate() 计算需要分配多少本地 block；
4. allocate_new_computed_blocks()：
   - touch 本地 prefix-hit blocks；
   - 为 external computed tokens 分配本地 blocks；
5. allocate_new_blocks()：本轮 new token 为 0 时通常不再为 forward token 分配；
6. 因 delay_cache_blocks=True，直接返回新 blocks，不 cache。
```

位置：`vllm/v1/core/kv_cache_manager.py` 中的 `KVCacheManager.allocate_slots()`。

---

## 10. external computed tokens 对 block 的含义

`num_external_computed_tokens` 表示：

```text
这些 token 的 KV 不在 vLLM 本地 prefix cache 中，
但外部 connector 认为它们可用。
```

因此 Scheduler 需要做两件事：

```text
1. 给它们分配本地 block ids；
2. 让 Worker connector 知道应该把远端 KV 写入哪些本地 block ids。
```

真正分配本地 blocks 的路径是：

```text
KVCacheCoordinator.allocate_new_computed_blocks()
  → 第一阶段：对所有 KV group 调 SingleTypeKVCacheManager.add_local_computed_blocks()
  → 第二阶段：对所有 KV group 调 SingleTypeKVCacheManager.allocate_external_computed_blocks()
```

这里采用 two-phase allocation：先 touch 每个 group 的本地 prefix-hit blocks，再给每个 group 分配 external blocks，避免前一个 group 分配 external blocks 时驱逐后一个 group 尚未 touch 的 cache-hit blocks。

其中 `allocate_external_computed_blocks()` 会：

```text
1. 根据 local + external computed tokens 计算需要多少 blocks；
2. block_pool.get_new_blocks(...) 分配本地 blocks；
3. req_to_blocks[request_id].extend(allocated_blocks)；
4. 对部分 attention 类型记录 new_block_ids；
5. 跳过 skip_zeroing_group_ids 中列出的 group 的清零登记。
```

位置：`vllm/v1/core/single_type_kv_cache_manager.py` 与 `vllm/v1/core/kv_cache_coordinator.py` 中对应的 `allocate_external_computed_blocks()` / `allocate_new_computed_blocks()`。

---

## 11. delay_cache_blocks=True 的含义

`delay_cache_blocks=True` 只在 KV transfer 这类场景下使用。

它表示：

```text
这些 blocks 虽然已经分配给请求，
但其 KV 内容还没有真正 load 到本地 GPU cache，
因此不能立刻写入 prefix cache hash map。
```

`KVCacheManager.allocate_slots()` 中：

```python
# P/D: delay caching blocks if we have to recv from
# remote. Update state for locally cached blocks.
if delay_cache_blocks:
    return self.create_kv_cache_blocks(new_blocks)
```

如果没有这个延迟，可能出现错误：

```text
Scheduler 把尚未填充完成的 blocks 标记为 prefix cache；
后续其他请求命中这些 blocks；
Worker 读取到未完成或错误的 KV 内容。
```

所以外部 KV load 的缓存提交必须等：

```text
Worker finished_recving
  → Scheduler._update_waiting_for_remote_kv()
  → kv_cache_manager.cache_blocks(...)
```

---

## 12. connector.update_state_after_alloc() 做什么

Scheduler 分配完本地 blocks 后，会调用：

```python
connector.update_state_after_alloc(
    request,
    kv_cache_manager.get_blocks(request_id),
    num_external_computed_tokens,
)
```

这个调用非常关键，因为 connector 只有在 block 分配之后才知道：

```text
远端 KV 应该 load 到哪些本地 block ids。
```

两种例外值得记住：

```text
1. HiSparse + defer_block_free 且还有在飞 step 时，Scheduler 会把这次调用推迟，
   先记进 deferred_loads，等 _drain_deferred_loads() 在 fence 满足后再补调；
2. num_external_tokens == 0 时，blocks 仍可能是非空的（MultiConnector 未选中的子 connector），
   所以 connector 必须按 num_external_tokens 判断要不要 load，而不是按 blocks 是否为空。
```

### 12.1 NIXL pull 示例

`NixlPullConnectorScheduler.update_state_after_alloc()`：`vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_scheduler.py`。

它会把请求加入：

```text
_reqs_need_recv[request_id] = (request, local_block_ids, local_num_computed_blocks, awaiting_kvs)
```

其中 `local_block_ids` 的生成方式是：

```text
如果 num_external_tokens > 0：
  unhashed_local_block_ids = blocks.get_unhashed_block_ids_all_groups()
否则：
  unhashed_local_block_ids = ()

local_block_ids = self.get_exchange_clipped_blocks(unhashed_local_block_ids)
```

含义是：

```text
只拉取那些还没有本地 prefix cache hash 的 blocks，并按交换侧窗口裁剪。
```

`local_num_computed_blocks` 记录每个 group 已被本地前缀缓存覆盖的 block 数，worker 用它确定该 group 的 DCP slice 起点。

如果本地已经 full prefix cache hit，`num_external_tokens=0`，仍会保留一个空 recv 任务，用于后续 `send_notif` 通知远端释放；但 `awaiting_kvs=False`，请求不会被 park 到 `WAITING_FOR_REMOTE_KVS`。

### 12.2 Offloading 示例

`OffloadingConnectorScheduler.update_state_after_alloc()`：`vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py`。

`num_external_tokens == 0` 时它只登记“这些 block 可能被后续 store 覆盖”，并释放 `get_num_new_matched_tokens()` 阶段已提交的命中，直接返回。

`num_external_tokens > 0` 时它会构造：

```text
keys_to_load      外部存储中的 KV keys
dst_block_ids     本地 GPU block ids
group_sizes       每个 KV group 要 load 的 block 数
block_indices     每个 group 从哪个 block index 开始写
load_job_id       这次 load 任务 id
```

然后写入：

```text
_current_batch_load_jobs[load_job_id] = TransferJob(...)
```

这就是后续 `build_connector_meta()` 发送给 Worker 的 load job。

---

## 13. WAITING_FOR_REMOTE_KVS 如何回到等待队列

`update_state_after_alloc()` 后，Scheduler 把请求置为 `WAITING_FOR_REMOTE_KVS` 并用 `skip_request()` 移出当前队列：

```python
if load_kv_async:
    # If loading async, allocate memory and put request
    # into the WAITING_FOR_REMOTE_KV state.
    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    self._kv_transfer_req_ids.add(request.request_id)
    num_async_kv_loads += 1
    # Set num_computed_tokens even though KVs are not yet loaded.
    # request.num_computed_tokens will not be used anywhere until
    # the request finished the KV transfer.
    request.num_computed_tokens = num_computed_tokens
    ...
    self._reserve_parked(request)
    self._set_kv_fetch_stage(request, KV_FETCH_IN_PROGRESS)
    skip_request(request_queue)
    continue
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.schedule()`。

几个关键点：

```text
1. 请求不进入 self.running；
2. 不加入 scheduled_new_reqs / scheduled_cached_reqs；
3. 不消耗 token_budget，因为 num_new_tokens=0；
4. request.num_computed_tokens 先设置成 local + external；
5. 这个值在 transfer 完成前不会被用于 forward；
6. skip_request() 把它记入 deferred_waiting；因为它此时持有 KV blocks，
   下一轮 _enqueue 时会进 kv_holding_waiting，并被优先 drain。
```

这里的 `num_computed_tokens` 是“预期完成后”的进度，而不是“当前本地已经可用”的进度。

源码注释也强调：

```text
request.num_computed_tokens will not be used anywhere until the request finished the KV transfer.
```

另外 `_kv_transfer_req_ids` 的作用是让 `SchedulerOutput.has_pending_kv_transfers` 为真：

```python
has_pending_kv_transfers=bool(self._kv_transfer_req_ids),
```

Worker 据此在 step 之间继续轮询 connector 的完成状态。

---

## 14. build_connector_meta() 如何把 load 计划放进 SchedulerOutput

Scheduler 在构造完 `SchedulerOutput` 后调用：

```python
meta = self._build_kv_connector_meta(self.connector, scheduler_output)
scheduler_output.kv_connector_metadata = meta
```

`_build_kv_connector_meta()` 本质就是：

```python
return connector.build_connector_meta(scheduler_output)
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler._build_kv_connector_meta()`。

### 14.1 NIXL metadata

`NixlBaseConnectorScheduler.build_connector_meta()`：`vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_scheduler.py`。

它会把 `_reqs_need_recv` 写入：

```text
NixlConnectorMetadata.reqs_to_recv
```

并附带：

```text
request_id
local_block_ids
kv_transfer_params
local_num_computed_blocks
awaiting_kvs
```

同时写入：

```text
reqs_to_send        待发（WRITE / 心跳租约）请求
scheduler_clock     本进程 perf_counter 基准，供跨节点 worker 对齐 deadline
reqs_in_batch       本批参与 transfer 的请求
reqs_not_processed  未处理的请求
heartbeat_by_engine 按 engine 打包的心跳
```

随后清空：

```text
_reqs_need_recv
_reqs_in_batch
_reqs_not_processed
_reqs_need_send
```

### 14.2 Offloading metadata

`OffloadingConnectorScheduler.build_connector_meta()`：`vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py`。

它会构造：

```text
OffloadingConnectorMetadata(
  load_jobs=current_batch_load_jobs,
  store_jobs=...,
  jobs_to_flush=...
)
```

然后清空当前批次的 load jobs 与 jobs_to_flush 集合。

---

## 15. 0-token step 如何也能驱动 KV load

异步 load 请求本身不产生 scheduled tokens，但 Scheduler 仍然可能输出带有 `kv_connector_metadata` 的 `SchedulerOutput`。

Worker / ModelRunner 对 0-token step 有专门路径。`vllm/v1/worker/gpu/model_runner.py` 的 `execute_model()` 中：

```python
if scheduler_output.total_num_scheduled_tokens == 0:
    # No need to run the model.
    empty_output = self.kv_connector.no_forward(scheduler_output)
    output = self._merge_ec_connector_no_forward(
        scheduler_output, empty_output
    )
    return self.kv_connector.add_kv_checksums(output)
```

DP 场景下所有 rank 都没有 token 时也走同一入口：

```python
if batch_desc.num_tokens == 0:
    # All DP ranks have zero tokens to run.
    empty_output = self.kv_connector.no_forward(scheduler_output)
    output = self._merge_ec_connector_no_forward(scheduler_output, empty_output)
    return self.kv_connector.add_kv_checksums(output)
```

这表示：

```text
即使本轮没有模型 forward，
只要有 KV connector，Worker 仍然会消费 connector metadata，
发起或推进 KV load / save。
```

`ActiveKVConnector.no_forward()` 的实现是一个完整的 connector 生命周期：

```python
def no_forward(self, scheduler_output: "SchedulerOutput") -> ModelRunnerOutput:
    if self._disabled:
        return EMPTY_MODEL_RUNNER_OUTPUT

    self.pre_forward(scheduler_output)
    self.finish_forward()
    finished_req_ids = scheduler_output.finished_req_ids
    kv_connector_output = self.post_forward(finished_req_ids)
    output = ModelRunnerOutput.with_kv_conn_output_only(kv_connector_output)
    ...
    return output
```

位置：`vllm/v1/worker/gpu/kv_connector.py` 中的 `ActiveKVConnector.no_forward()`。

它同样只推进 connector，不跑模型。

---

## 16. Worker / ModelRunner 如何发起 load

Worker 侧 connector 生命周期被包在 `ActiveKVConnector` 里，由 `execute_model()` 在三个时间点调用：

```text
execute_model() 开头
  → kv_connector.handle_preemptions(scheduler_output)

forward 之前
  → kv_connector.pre_forward(scheduler_output, input_batch, attn_metadata)

forward 之后
  → kv_connector.post_forward(finished_req_ids, defer_finalize=...)
  → 若 defer_finalize：稍后 kv_connector.finalize_step()
```

`pre_forward()` 的核心步骤：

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

这是本链路里最容易记错的一点：

```text
同步 load（has_sync_kv_loads=True）在 forward 之前启动；
异步 load 在 forward 之后由 post_forward() 里的 _start_load_kv() 启动，
目的是把 load 提交移出关键路径。
```

`post_forward()` 的核心步骤：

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

`_start_load_kv()` 最终调用：

```python
self.kv_connector.start_load_kv(get_forward_context(), **load_kwargs)
```

如果没有可用的 forward context（例如 0-token no-forward 路径），会临时建一个空的：

```python
with set_forward_context(None, self.vllm_config):
    self.kv_connector.start_load_kv(get_forward_context(), **load_kwargs)
```

`load_kwargs` 在 `_build_load_kwargs()` 中按 runner 状态构造，可能包含 `scheduler_output`、`request_state_indices`、`request_ids`、`num_tokens`、`attn_metadata`；没有 forward 时为空。

这说明 load 是在 forward context 建好后启动的；如果是 0-token no-forward 路径，则会用空 forward context 驱动 connector。

---

## 17. NIXL Worker 如何执行 load

NIXL pull 的 Worker 入口：

```text
NixlPullConnector.start_load_kv()
  → NixlPullConnectorWorker.start_load_kv(metadata)
```

位置：`vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py` 与 `vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py`。

Worker 侧会先发心跳，再遍历：

```text
metadata.reqs_to_recv
```

对每个请求：

```text
1. 把 local logical block ids 转成 kernel block ids；
2. 若 awaiting_kvs 或确实有本地 block，保存 recving metadata 供失败恢复；
3. _read_blocks_for_req()：如远端 agent 未 handshake，则发起 background handshake；
   handshake 已完成则直接读；
4. 处理 ready_requests 中 handshake 刚完成的请求；
5. 处理 reqs_to_send / reqs_in_batch 等控制信息（心跳、租约）。
```

真正 READ transfer 在：

```text
_read_blocks_for_req()
  → 计算 TP mapping / remote ranks / local_block_ids / remote_block_ids
  → _read_blocks(...)
```

这条路径说明：

```text
Scheduler 只传 logical block ids；
Worker 会根据本地/远端 block size、TP/DCP mapping、物理布局把它们转成真实传输计划。
```

---

## 18. Offloading Worker 如何执行 load

Offloading 的 Worker 侧入口先经过 wrapper：

```text
OffloadingConnector.start_load_kv()
  → OffloadingConnectorWorker.start_kv_transfers(metadata)
```

Worker 在 metadata 中看到：

```text
metadata.load_jobs
```

`start_kv_transfers()` 会：

```text
1. 先把上一轮攒下的 _unsubmitted_store_jobs 提交给底层 offloading worker；
2. 遍历 metadata.load_jobs；
3. 同步 load（entry.sync）标记 _load_jobs[job_id] = None，并用 expedited=True 提交，
   提交后立刻 worker.wait(...)，不会产生 finished_recving；
4. 异步 load 记录 _load_jobs[job_id] = req_id，再 worker.submit_load(...)。
```

load 完成后，wrapper 的 `get_finished()` 会从底层 worker 拉取完成的 transfer：

```text
OffloadingConnectorWorker.get_finished()
  → 遍历 worker.get_finished()
  → job 成功：mark_completed(job_id)，若属于异步 load 则 finished_recving.add(req_id)
  → job 失败：mark_completed(job_id, success=False)；
              同步 load 直接抛 RuntimeError；
              异步 load 记入 _failed_recving 并同样 finished_recving.add(req_id)
  → 返回 (set(), finished_recving)
```

失败请求通过 wrapper 的 `get_transfer_results()` 补进 `failed_recving`：

```python
def get_transfer_results(
    self, finished_req_ids: set[str]
) -> KVConnectorTransferResults:
    results = super().get_transfer_results(finished_req_ids)
    results.failed_recving = self.connector_worker.take_failed_recving()
    return results
```

位置：`vllm/distributed/kv_transfer/kv_connector/v1/offloading/worker.py` 与 `vllm/distributed/kv_transfer/kv_connector/v1/offloading_connector.py`。

---

## 19. finished_recving 从哪里回来

`ActiveKVConnector.post_forward()` 调用：

```python
transfer_results = self.kv_connector.get_transfer_results(finished_req_ids)
```

`get_transfer_results()` 的默认实现就是包一层 `get_finished()`：

```python
finished_sending, finished_recving = self.get_finished(finished_req_ids)
return KVConnectorTransferResults(
    finished_sending=set(finished_sending or ()),
    finished_recving=set(finished_recving or ()),
)
```

位置：`vllm/distributed/kv_transfer/kv_connector/v1/base.py` 中的 `KVConnectorBase_V1.get_transfer_results()`。

然后这个 output 被放进：

```text
ModelRunnerOutput.kv_connector_output
```

`KVConnectorOutput.finished_recving` 定义在：`vllm/v1/outputs.py` 中的 `KVConnectorOutput`。

含义是：

```text
这些请求的外部 KV load 已经在 Worker 侧完成，可以由 Scheduler 恢复调度。
```

注意两点：

```text
1. finished_recving 不等于本轮请求已经 forward；
   它只表示本地 blocks 已经被外部 KV 填好。

2. load 失败的请求也会出现在 finished_recving 里，
   失败信息另走 failed_recving / invalid_block_ids。
   这样 Scheduler 才能把请求从 transfer 等待状态放出来，
   再按 failure policy 决定重算还是报错。
```

---

## 20. Scheduler 如何处理 finished_recving

Scheduler 在 `update_from_output()` 末尾处理 connector output：

```python
# KV Connector: update state for finished KV Transfers.
if kv_connector_output:
    self._update_from_kv_xfer_finished(kv_connector_output)
```

`_update_from_kv_xfer_finished()` 中：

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

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler._update_from_kv_xfer_finished()`。

这说明：

```text
如果请求还在 WAITING_FOR_REMOTE_KVS，先只记录 finished_recving；
真正把请求状态恢复，发生在下一次 schedule() 遍历 waiting 队列时。
```

为什么不在 update_from_output() 里直接恢复？

```text
因为 Scheduler 的 admission、token budget、LoRA 限制、block 分配等统一发生在 schedule()；
把恢复动作放在 schedule() 开头，可以复用同一套调度入口。
```

---

## 21. WAITING_FOR_REMOTE_KVS 如何恢复调度

下一轮 `Scheduler.schedule()` 遍历 waiting 队列时，先调用 `_handle_blocked_waiting_request()`：

```python
ready_to_schedule = self._handle_blocked_waiting_request(request)
if not ready_to_schedule:
    skip_request(request_queue)
    continue
```

`WAITING_FOR_REMOTE_KVS` 属于 blocked waiting status：

```python
return status in (
    RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR,
    RequestStatus.WAITING_FOR_REMOTE_KVS,
    RequestStatus.WAITING_FOR_STREAMING_REQ,
)
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler._is_blocked_waiting_status()`。

恢复逻辑在 `_handle_blocked_waiting_request()`：

```text
如果 req_id 不在 finished_recving_kv_req_ids：
  返回 False，请求继续留在等待队列。

如果 req_id 已 finished_recving：
  调 _update_waiting_for_remote_kv(request)；
  重新计算并缓存这个 parked load 的 block reservation；
  如果 request.num_preemptions > 0，状态置 PREEMPTED；
  否则状态置 WAITING；
  返回 True，继续走普通 WAITING 调度逻辑。
```

请求恢复后因为 `num_computed_tokens > 0`，会走“waited request 已有进度”的分支，不重新查询 connector。

---

## 22. _update_waiting_for_remote_kv() 做了什么

`_update_waiting_for_remote_kv()` 是外部 KV load 完成后的提交点。

正常成功路径：

```text
1. kv_cache_manager.cache_blocks(request, request.num_computed_tokens)
2. 若启用 SWA bounded replay，回退命中尾部一小段 token 重新计算；
   否则如果 request.num_computed_tokens == request.num_tokens：
     request.num_computed_tokens = request.num_tokens - 1
3. finished_recving_kv_req_ids.remove(request_id)
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler._update_waiting_for_remote_kv()`。

### 22.1 为什么这里才 cache_blocks()

因为只有到 `finished_recving` 后，Worker 才确认外部 KV 已经写入本地 blocks。

这时才可以：

```text
给这些 full blocks 设置 block_hash；
放入本地 prefix cache；
让后续请求复用。
```

### 22.2 为什么 full prompt hit 要回退最后一个 token

如果：

```text
request.num_computed_tokens == request.num_tokens
```

说明整个 prompt 都来自外部 KV。

但生成下一个 token 仍需要最后一个 prompt token 的 logits，所以 vLLM 会把进度改成：

```text
request.num_tokens - 1
```

让下一轮保留最后 token 的 forward，用于产生 next-token logits。

这个逻辑与本地 prefix cache full hit 的处理一致。

---

## 23. load 失败时如何处理

Worker connector 有两条失败上报通道：

```text
KVConnectorOutput.failed_recving     按 request 报告 load 失败
KVConnectorOutput.invalid_block_ids  按 block id 报告 load 失败（仅单 KV group）
```

`failed_recving` 相比 `invalid_block_ids` 更通用：它在 hybrid / 多 pool 布局下仍然无歧义，因此多 KV group 模型要求 connector 用它上报。

Scheduler 在 `update_from_output()` 开头处理：

```python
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

### 23.1 async load 失败

`_handle_invalid_blocks()` 会先扫描：

```text
self.kv_holding_waiting 中 status == WAITING_FOR_REMOTE_KVS 的请求
```

并调用：

```text
_update_requests_with_invalid_blocks(... evict_blocks=False)
```

这会把受影响请求的 `num_computed_tokens` 回退到第一个失败 block 之前。

`_handle_failed_recving()` 则直接把 `num_computed_tokens` 归零。

### 23.2 finished_recving 后如何提交失败结果

如果启用了 recompute policy（`recompute_kv_load_failures=True`），async 请求有失败 block 时，Scheduler 会记录：

```text
self.failed_recving_kv_req_ids |= async_failed_req_ids
```

随后请求仍要等 `finished_recving`，因为 connector 必须完成/收尾这次 transfer。

等 `_update_waiting_for_remote_kv()` 执行时：

```text
如果 request_id 在 failed_recving_kv_req_ids：
  如果 request.num_computed_tokens > 0：cache 有效 prefix；
    需要清零时还要把失败 block 之后的部分登记为待清零；
  否则：kv_cache_manager.free(request) 释放已分配 blocks；
  从 failed_recving_kv_req_ids 移除。
```

也就是说，在 recompute policy 下：

```text
load 失败不是立刻让请求消失；
Scheduler 会尽量保留失败 block 之前的有效 prefix，然后后续本地重算失败部分。
```

如果配置的 failure policy 是 fail（`recompute_kv_load_failures=False`，也是 `KVTransferConfig` 的默认值），`_handle_failed_recving()` / `_handle_invalid_blocks()` 会直接返回受影响请求，`update_from_output()` 随后用 `FINISHED_ERROR` 结束它们；相关细节见 `08_invalid_blocks_and_recompute.md`。

---

## 24. 同步 load 和异步 load 的区别

从 Scheduler 角度：

```text
load_kv_async=True：
  本轮只分配 blocks + 发起 load；
  请求进入 WAITING_FOR_REMOTE_KVS；
  has_pending_kv_transfers=True；
  finished_recving 后下一轮恢复。

load_kv_async=False：
  不进入 WAITING_FOR_REMOTE_KVS；
  请求可以继续作为普通 scheduled request 进入 running；
  has_sync_kv_loads=True，Worker 在本轮 forward 前完成必要 load。
```

抽象接口允许两种模式；NIXL pull 的外部命中通常走 async，Offloading 则可能走其中任一种（取决于是否命中同步 load 通道）。

判断关键不是 `num_external_computed_tokens` 是否大于 0，而是 connector 返回的第二个值：

```text
load_kv_async
```

---

## 25. 为什么 async load 要 reserved_blocks

async load 会占用本地 blocks，但请求暂时不 forward，也不容易通过普通 preemption 释放进度。

为了避免它吃掉其他 in-flight prefill 继续执行所需的 blocks，Scheduler 会在 async load 时计算：

```python
reserved_blocks = (
    self._inflight_prefill_reserved_blocks()
    + self._spec_decode_step_blocks
)
```

`allocate_slots()` 会用：

```text
available_blocks = block_pool.get_num_free_blocks() - reserved_blocks
```

这样可以避免：

```text
async load 请求占住大量 KV blocks，
导致已经在进行的 prefill 请求无法完成，
进而产生死锁或频繁抢占。
```

---

## 26. 与 preemption 的关系

async load 请求进入：

```text
WAITING_FOR_REMOTE_KVS + kv_holding_waiting
```

它不在 `self.running` 中，因此不会作为普通 running request 被 `_preempt_request()` 抢占。

但它仍然持有已经分配的 blocks。

如果外部中止 / finish 请求时，`finish_requests()` 会特殊判断：

```python
if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
    # A deferred load never started, so it will not report done.
    delay_free_blocks = (
        self.deferred_loads.pop(request.request_id, None) is None
        and request.request_id not in self.finished_recving_kv_req_ids
    )
    self.finished_recving_kv_req_ids.discard(request.request_id)
    self.failed_recving_kv_req_ids.discard(request.request_id)
```

含义是：

```text
如果 load 还没完成，不能随便释放 blocks；
要等 connector 完成并回报，否则 Worker 可能还在写这些 blocks。

如果这次 load 只是被 deferred_loads 延后、根本没启动，就不会有完成回报，
这种情况不延迟释放。
```

延迟释放的请求会被记进 `_aborted_kv_loads`，用于 `max_num_inflight_kv_loads` 的额度统计。

---

## 27. 与 Worker forward 的关系

外部 KV load 并不等价于本轮模型 forward。

三种常见情况：

```text
1. 只有 async load，没有 scheduled tokens：
   ModelRunner 走 kv_connector.no_forward()，不跑模型。

2. 有其他请求 scheduled tokens，同时某个请求在 async load：
   Worker 正常 forward 其他请求；post_forward() 里再启动/推进 async load。

3. 有请求需要同步 load：
   pre_forward() 在 forward 之前启动 load，保证 forward 读到的是已填好的 KV。
```

所以外部 KV load 是独立于 forward 的 transfer 子流程，但它借用了 execute_model 这一轮的 Worker 调用来推进。

---

## 28. 外部 KV load 与本地 prefix cache 的关系

外部 KV load 完成前：

```text
blocks 已分配给请求，但 delay_cache_blocks=True，不能进入本地 prefix cache。
```

外部 KV load 完成后：

```text
_update_waiting_for_remote_kv()
  → kv_cache_manager.cache_blocks(request, request.num_computed_tokens)
  → full blocks 写入本地 prefix cache
```

因此，一个远端 KV 命中请求会在完成 load 后反过来“暖”本地 prefix cache。

后续相同 prefix 的请求可能不再需要外部 KV load，而是直接走本地 `get_computed_blocks()` 命中。

---

## 29. 与 SchedulerOutput 的关系

在 async load 发起那一轮：

```text
该 load 请求通常不会出现在 scheduled_new_reqs / scheduled_cached_reqs 中，
因为它没有 scheduled tokens，也没有进入 running。
```

但它的 load 计划会出现在：

```text
scheduler_output.kv_connector_metadata
```

同时会有：

```text
scheduler_output.has_pending_kv_transfers = True
```

这也是为什么 Worker 侧必须在 0-token step 仍然处理 connector metadata。

对于 Worker 来说：

```text
SchedulerOutput 的 token 调度部分可能为空，
但 KV connector metadata 仍然有实际工作。
```

---

## 30. 一个完整例子

假设请求 prompt 长度 1024，本地 prefix cache 命中 256 token，外部 KV cache 可提供后续 768 token。

### 30.1 Scheduler 查询命中

```text
local_hit = 256
connector.get_num_new_matched_tokens(request, 256)
  → (768, True)
num_computed_tokens = 256 + 768 = 1024
```

### 30.2 Scheduler 分配 blocks

```text
allocate_slots(
  num_new_tokens=0,
  num_new_computed_tokens=256,
  new_computed_blocks=<local hit blocks>,
  num_external_computed_tokens=768,
  delay_cache_blocks=True,
)
```

结果：

```text
本地 prefix-hit blocks 被 touch；
外部 KV 对应的本地 blocks 被分配；
但不 cache 这些 external blocks。
```

### 30.3 Connector 构造 load 计划

```text
update_state_after_alloc()
  → 记录 req_id、remote info、本地 block ids
build_connector_meta()
  → SchedulerOutput.kv_connector_metadata
```

### 30.4 请求进入等待

```text
request.status = WAITING_FOR_REMOTE_KVS
request.num_computed_tokens = 1024
_kv_transfer_req_ids.add(req_id)
skip_request()
```

### 30.5 Worker 执行 load

```text
ModelRunner.execute_model()
  → pre_forward(): bind_connector_metadata()
  → forward 其他请求（若有）
  → post_forward(): start_load_kv() → NIXL READ / offloading submit_load
  → post_forward(): get_transfer_results()
  → finished_recving={req_id}
```

### 30.6 Scheduler 恢复请求

```text
update_from_output()
  → _update_from_kv_xfer_finished()
  → finished_recving_kv_req_ids.add(req_id)
下一轮 schedule()
  → _handle_blocked_waiting_request()
  → _update_waiting_for_remote_kv()
  → cache_blocks(request, 1024)
  → num_computed_tokens = 1023
  → status = WAITING
```

下一轮普通调度会保留最后 token 的 forward 来计算 next-token logits，然后继续 decode。

---

## 31. 容易疑惑的点

### 31.1 外部 KV 命中后是不是马上能进入 running？

不一定。

如果 `load_kv_async=True`，请求会先进入 `WAITING_FOR_REMOTE_KVS`，等 Worker 回报 `finished_recving` 后才恢复调度。

### 31.2 load_kv_async=True 时为什么 num_new_tokens=0？

因为本轮不做本地 forward，只为外部 KV 分配本地 block 并发起 load。

### 31.3 request.num_computed_tokens 提前设置会不会误用？

Scheduler 注释明确说明，这个值在 KV transfer 完成前不会被用于 forward。请求处于 `WAITING_FOR_REMOTE_KVS`，会被 blocked status 逻辑跳过。

### 31.4 delay_cache_blocks=True 是不是不分配 block？

不是。

它仍然分配 block，只是不把这些 block 立刻写入本地 prefix cache。

### 31.5 finished_recving 是否表示请求完成？

不是。

它只表示外部 KV load 完成。请求还需要重新进入 Scheduler，可能保留最后 token 的 forward，继续 prefill suffix 或 decode。

### 31.6 为什么 0-token step 还要调用 Worker？

因为 KV connector 的 load/save 可以独立于模型 forward 推进。没有 scheduled tokens 时，`kv_connector.no_forward()` 仍会消费 metadata 并返回 connector output。

### 31.7 load 失败后为什么还要等 finished_recving？

因为 connector 需要完成 transfer 收尾并报告哪些 block / 请求失败。Scheduler 会先记录失败信息，再在 finished_recving 后提交可用 prefix 或释放 blocks。

### 31.8 外部 KV load 后会不会进入本地 prefix cache？

会，但必须等 `finished_recving` 后由 `_update_waiting_for_remote_kv()` 调 `cache_blocks()`，不能在分配 block 时提前 cache。

### 31.9 异步 load 什么时候真正发起？

在 forward 之后（`post_forward()`）。只有 `has_sync_kv_loads=True` 的同步 load 才会在 `pre_forward()` 里、forward 之前发起。

---

## 32. 最小心智模型

外部 KV load 的主线可以记成：

```text
Scheduler 查到外部 KV 命中
  → 分配本地 blocks 作为落地点
  → connector metadata 告诉 Worker 从哪里读、写到哪里
  → 请求进入 WAITING_FOR_REMOTE_KVS
  → Worker connector 异步 load KV
  → finished_recving 回到 Scheduler
  → Scheduler cache loaded blocks 并恢复请求
```

再压缩成一句话：

```text
外部 KV load 不是“跳过 Scheduler”，而是 Scheduler 先把远端 KV 映射成本地 block 账本，Worker 再把真实 KV 内容填进去，最后 Scheduler 根据 finished_recving 把请求重新放回普通调度链路。
```
