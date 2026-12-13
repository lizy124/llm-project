# 04. 哪些 waiting 请求可以进入运行态？

源码文件：`vllm/v1/core/sched/scheduler.py`

本问题关注：Scheduler 在处理完 `self.running` 后，如何从 `self.waiting` / `self.kv_holding_waiting` / `self.async_kv_waiting` 中选择请求，判断它是否可以进入 `self.running`，以及哪些条件会导致 waiting 请求本轮不能进入运行态。

一句话概括：

```text
waiting 请求能否进入 running，取决于：
本轮是否允许接纳新请求、model-runner slot 是否未满、token budget 是否还有剩余、
blocked 状态能否恢复、LoRA / KV Connector / encoder / Mamba 等约束是否满足，
以及 KV Cache block 是否能分配成功。
```

---

## 1. 一句话回答

Scheduler 每轮先调度 running 请求，然后才考虑 waiting 请求。

waiting 阶段入口是：

```python
if not preempted_reqs and self._pause_state != PauseState.PAUSED_ALL:
```

源码文件：`vllm/v1/core/sched/scheduler.py`

这说明 waiting 请求能进入 running 的第一前提是：

```text
本轮 running 阶段没有发生抢占；
并且 Scheduler 没有处于 PAUSED_ALL。
```

进入 waiting 扫描循环后：

```python
while True:
    num_running = len(self.running) + self.num_waiting_for_streaming_input
    loads_only = num_running >= self.max_num_active_reqs or token_budget <= 0
    ...
```

所以 waiting 请求进入 running 的必要条件可以概括为：

```text
1. 本轮没有 preempted_reqs；
2. pause_state 不是 PAUSED_ALL，且新请求接纳要求 UNPAUSED；
3. 还有 model-runner slot 或 token budget：否则只允许启动 async KV load；
4. token_budget / input_budget 还能容纳本请求的计算 token 与 draft_slots；
5. 能从 kv_holding_waiting / waiting / async_kv_waiting 中选出一个队头请求；
6. 如果请求是 blocked waiting status，需要先恢复成功；
7. 没有因为 LoRA 限制被本轮跳过；
8. prefix cache / external KV cache 查询能得到确定结果；
9. 如果有 ECConnector / encoder cache 约束，需要满足；
10. 能计算出本轮要调度的 num_new_tokens；
11. chunked prefill / token budget / encoder / Mamba 等限制后仍可调度；
12. KV Cache block 分配成功；
13. 如果不是 async remote KV load，才会 append 到 self.running 并设置 RUNNING。
```

调度成功后的核心动作是：

```python
request = request_queue.pop_request()
self.running.append(request)
request.status = RequestStatus.RUNNING
```

---

## 2. waiting 调度只发生在 running 阶段之后

`schedule()` 的主流程是：

```text
schedule()
  → 初始化 token_budget / input_budget
  → 先调度 self.running
  → 如果没有抢占且不是 PAUSED_ALL，再扫描 waiting 队列
  → 构造 SchedulerOutput
  → _update_after_schedule()
```

waiting 阶段在 running 阶段之后：

```python
# Next, schedule the WAITING requests.
stopped_on_kv = bool(preempted_reqs)
if not preempted_reqs and self._pause_state != PauseState.PAUSED_ALL:
```

这有两个重要含义。

### 2.1 running 请求优先使用 token_budget

在 waiting 阶段开始前，running 请求已经消耗了一部分甚至全部 `token_budget`。

因此 waiting 请求只能使用：

```text
running 阶段之后剩余的 token_budget。
```

这和 `02_token_budget.md` 中的结论一致：

```text
本轮预算先给 running，再给 waiting。
```

### 2.2 running 阶段发生抢占后，不再接纳 waiting

如果 running 阶段因为 KV Cache block 不够发生过抢占，`preempted_reqs` 非空，waiting 阶段不会执行。

这可以避免一种资源震荡：

```text
刚因为 block 不够把 running 请求抢占回 waiting，
又在同一轮把新的 waiting 请求拉进 running。
```

所以只要本轮发生抢占，本轮就不会再接纳新的 waiting 请求。

---

## 3. pause 状态对 waiting 调度的影响

`PauseState` 有三种状态：

| 状态 | waiting 调度行为 |
|---|---|
| `UNPAUSED` | 可以调度全部 waiting 队列 |
| `PAUSED_NEW` | 不接纳新的 waiting 请求，但持有 KV blocks 的 waiting 请求（`kv_holding_waiting`）仍会被推进 |
| `PAUSED_ALL` | 不调度任何请求，`token_budget` 会被置为 0，waiting 阶段整段跳过 |

`PAUSED_ALL` 在 `schedule()` 开头处理：

```python
if self._pause_state == PauseState.PAUSED_ALL:
    # Do not schedule any requests when paused.
    token_budget = 0
```

`PAUSED_NEW` 不会直接把 `token_budget` 置 0，因为 running 请求仍然可以继续推进。waiting 循环中，只有 `_pause_state == PauseState.UNPAUSED` 时才会用 `_next_waiting_queue()` 去取普通 waiting 请求；`kv_holding_waiting` 在 `PAUSED_NEW` 下仍然优先被 drain（例如已经分配了 block、正在等远端 KV 的请求）。

因此：

```text
PAUSED_NEW：running 继续，kv_holding_waiting 继续，普通 waiting 不进入 running。
PAUSED_ALL：running 和 waiting 都不推进。
```

---

## 4. waiting 循环入口：队列选择与预算

waiting 扫描是 `while True` 循环，而不是以 `token_budget > 0` 作为循环条件：

```python
while True:
    num_running = len(self.running) + self.num_waiting_for_streaming_input
    loads_only = (
        num_running >= self.max_num_active_reqs or token_budget <= 0
    )
    if not loads_only:
        request_queue = self.kv_holding_waiting
        if not request_queue and self._pause_state == PauseState.UNPAUSED:
            request_queue = self._next_waiting_queue(take_async_kv)
    elif (
        take_async_kv
        and self.scheduler_config.max_num_inflight_kv_loads
        and self._pause_state == PauseState.UNPAUSED
    ):
        request_queue = self.async_kv_waiting
    else:
        break
    if not request_queue or (
        not loads_only and input_budget <= draft_slots
    ):
        break
```

也就是说：

```text
1. 有 slot / budget 时，先看 kv_holding_waiting，再看普通 waiting / async_kv_waiting；
2. slot 或 budget 用尽时（loads_only），只有在配置了
   max_num_inflight_kv_loads 时才允许继续启动 async KV load；
3. 否则本轮 waiting 扫描结束。
```

`token_budget` 用完并不等于完全停止扫描：async KV load 的 `num_new_tokens = 0`，不消耗 token budget，因此在 `loads_only` 路径下仍可能被启动。

---

## 5. 请求数量限制：`max_num_active_reqs` 与 `max_num_running_reqs`

waiting 循环每一步都会计算：

```python
num_running = len(self.running) + self.num_waiting_for_streaming_input
loads_only = (
    num_running >= self.max_num_active_reqs or token_budget <= 0
)
```

这里有两层限制：

```text
max_num_active_reqs：
  是否还能 admission 一个会进入 running 的新请求。
  取自 scheduler_config.max_num_active_seqs，未配置时等于 max_num_seqs。

max_num_running_reqs：
  真正允许留在 self.running 里的请求上限，等于 scheduler_config.max_num_seqs。
```

`WAITING_FOR_STREAMING_REQ` 的暂停 streaming session 虽然不在 `self.running` 中，但仍占用一个 model-runner request slot，因此被计入 `num_running`。

因此：

```text
即使 token_budget 还有剩余，
只要 running 请求数加上等待 streaming input 的 session 数已经达到 max_num_active_reqs，
Scheduler 就不会再从普通 waiting 队列接纳新请求（但仍可能在配置了 max_num_inflight_kv_loads 时启动 async KV load）。
```

这体现了 Scheduler 同时受两个维度限制：

```text
token 维度：max_num_scheduled_tokens / token_budget / input_budget
sequence 维度：max_num_active_reqs / max_num_running_reqs / max_num_seqs
```

---

## 6. 从哪个 waiting 队列里取请求

waiting 请求分布在三个队列中：

| 队列 | 内容 |
|---|---|
| `self.kv_holding_waiting` | 已经持有 KV blocks 的 waiting 请求（如 `WAITING_FOR_REMOTE_KVS`、async KV load 占位） |
| `self.waiting` | 普通 waiting 请求 |
| `self.async_kv_waiting` | 可能需要异步加载 KV 的请求（配置了 `max_num_inflight_kv_loads` 或 `max_async_kv_loads_per_step` 且 `connector.may_load_async()` 为真） |

另有 `self.deferred_waiting`，记录本轮被跳过的请求集合，用于统计与判断容量是否受限。

每次循环先选择队列：

```python
request = request_queue.peek_request()
```

### 6.1 `kv_holding_waiting` 优先

只要不是 `loads_only`，Scheduler 总是先看 `self.kv_holding_waiting`。

原因写在字段注释里：

```text
a block-holder must never sit behind a request whose failed allocation
would stop the scheduling scan.
```

### 6.2 普通队列的选择：`_next_waiting_queue()`

```python
def _next_waiting_queue(self, take_async_kv: bool) -> RequestQueue:
    async_kv = self.async_kv_waiting
    if not take_async_kv or not async_kv:
        return self.waiting
    if not self.waiting:
        return async_kv
    async_head, head = async_kv.peek_request(), self.waiting.peek_request()
    if self.policy == SchedulingPolicy.PRIORITY:
        return async_kv if async_head < head else self.waiting
    return async_kv if async_head.arrival_time < head.arrival_time else self.waiting
```

这说明：

```text
FCFS 策略下，比较两个队头的 arrival_time，更早到达者先调度。
PRIORITY 策略下，使用 Request.__lt__（priority、arrival_time、request_id 依次比较）。
```

### 6.3 cache-aware 重排

如果启用了 `cache_aware_admission_window` 且本轮不是 defer_prefills，Scheduler 会先调用：

```python
self._reorder_waiting_by_cached_prefix()
```

它只在 `self.waiting` 队头窗口内、且仅对状态为 `WAITING` 且 `num_computed_tokens == 0` 的请求，按缓存前缀长度从深到浅重排；blocked 或已部分计算的请求保持原位。

### 6.4 `peek_request()` 而不是立即 `pop_request()`

这里先 `peek_request()`，不是马上 `pop_request()`。

原因是：

```text
后续还有很多检查可能导致 skip / break；
只有确认请求要进入 running，或在 skip_request() 中确认要放回队列时，才会真正 pop。
```

`skip_request()` 会 pop 请求、加入 `self.deferred_waiting`，再按“是否持有 block / 来自哪个队列”放入本轮对应的临时队列。

---

## 7. blocked waiting 请求要先尝试恢复

队头请求可能处于 blocked waiting 状态。

blocked 状态判断函数是：

```python
@staticmethod
def _is_blocked_waiting_status(status: RequestStatus) -> bool:
    return status in (
        RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR,
        RequestStatus.WAITING_FOR_REMOTE_KVS,
        RequestStatus.WAITING_FOR_STREAMING_REQ,
    )
```

waiting 循环中，如果队头请求是 blocked 状态，会先尝试恢复：

```python
ready_to_schedule = self._handle_blocked_waiting_request(request)
if not ready_to_schedule:
    skip_request(request_queue)
    continue
```

含义是：

```text
blocked 请求不会直接进入 running；
Scheduler 每轮会尝试把它恢复到 WAITING / PREEMPTED；
如果恢复失败，就跳过它，等待下一轮再试，不阻塞后面的请求。
```

此外还有一个 stale output 保护：

```python
if request.num_stale_output_tokens and not request.drop_stale_output:
    # Deliverable stale output still in flight: resuming now
    # could resample a position that output later delivers.
    skip_request(request_queue)
    continue
```

---

## 8. 三类 blocked waiting 状态如何恢复

恢复逻辑集中在：

```python
def _handle_blocked_waiting_request(self, request: Request) -> bool:
```

另有一个不产生副作用的判断函数 `_can_start_waiting()`，供 prefill 估算等场景使用。

### 8.1 `WAITING_FOR_REMOTE_KVS`

远端 KV 异步加载完成前，请求不能进入 running。

判断条件是：

```python
if request_id not in self.finished_recving_kv_req_ids:
    logger.debug("%s is still in WAITING_FOR_REMOTE_KVS state.", request_id)
    return False
```

如果 Worker 还没报告 finished_recving，则恢复失败，继续留在 `kv_holding_waiting`。

如果已经完成，则：

```python
self._update_waiting_for_remote_kv(request)
self._reserve_parked(request)
if request.num_preemptions:
    request.status = RequestStatus.PREEMPTED
else:
    request.status = RequestStatus.WAITING
return True
```

迁移关系：

```text
WAITING_FOR_REMOTE_KVS
  → Worker 报告 finished_recving
  → _update_waiting_for_remote_kv()
  → WAITING 或 PREEMPTED
```

这里恢复的是 `request.status`；队列位置不一定立即搬回 `self.waiting`，它仍会从 `kv_holding_waiting` 队头继续尝试调度。

### 8.2 `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR`

结构化输出请求需要 grammar 准备好。

```python
struct_output_req = request.structured_output_request
if not struct_output_req or struct_output_req.grammar is None:
    return False
if isinstance(struct_output_req.grammar, Exception):
    self.grammar_compile_error_reqs[request.request_id] = RequestError(...)
    return False
request.status = RequestStatus.WAITING
```

迁移关系：

```text
WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
  → grammar ready
  → WAITING
```

grammar 编译失败则记为 per-request error，并在后续输出中结束该请求。

### 8.3 `WAITING_FOR_STREAMING_REQ`

streaming input 等待不会在普通 schedule 循环中自动恢复：

```python
if request.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
    # Streaming input request waiting for more input.
    assert not request.streaming_queue
    return False
```

它需要 `add_request()` 收到同一个 request id 的新 input chunk，再通过 `_update_request_as_session()` 改回 `WAITING`，或者由 `_handle_stopped_request()` 把 resumable 请求置为等待状态。

迁移关系：

```text
WAITING_FOR_STREAMING_REQ
  -- add_request 收到新输入 --> WAITING
```

---

## 9. LoRA 数量限制可能导致本轮跳过

如果启用了 LoRA，Scheduler 要保证一轮调度中的 LoRA 种类不超过 `max_loras`。

running 阶段结束后会先收集所有 running 请求（包括本轮未调度的）的 LoRA：

```python
scheduled_loras = set(
    req.lora_request.lora_int_id
    for req in self.running
    if req.lora_request and req.lora_request.lora_int_id > 0
)
assert len(scheduled_loras) <= self.lora_config.max_loras
```

waiting 阶段检查：

```python
if (
    self.lora_config
    and request.lora_request
    and (
        len(scheduled_loras) == self.lora_config.max_loras
        and request.lora_request.lora_int_id not in scheduled_loras
    )
):
    # Scheduling would exceed max_loras, skip.
    skip_request(request_queue)
    continue
```

含义是：

```text
如果本轮已经调度了 max_loras 种 LoRA，
而当前 waiting 请求使用的是一种新的 LoRA，
则本轮不能调度这个请求。
```

注意：这不是 blocked status。

请求的状态可能仍然是：

```python
RequestStatus.WAITING
```

只是本轮由于 LoRA 并发种类限制被临时跳过。

---

## 10. waiting 请求先查本地 prefix cache

waiting 请求被接纳进入 running 前，会先计算已经可复用的 token。

只有当：

```python
if request.num_computed_tokens == 0:
```

才会查询本地 prefix cache 和外部 KV cache。

普通路径下，本地 prefix cache 查询是：

```python
(
    new_computed_blocks,
    num_new_local_computed_tokens,
    request.shared_prefix_boundary,
    hit_diverged,
) = self._get_local_prefix_cache_hit(request, max_cache_hit_length)
```

其中 `max_cache_hit_length` 可能被 aux output connector 收紧：

```python
max_cache_hit_length = (
    self.aux_output_connector.max_cache_hit(request)
    if self.aux_output_connector is not None
    else None
)
```

含义是：

| 字段 | 含义 |
|---|---|
| `new_computed_blocks` | 本地 prefix cache 命中的 KV blocks |
| `num_new_local_computed_tokens` | 本地 prefix cache 命中的 token 数 |
| `request.shared_prefix_boundary` | 稀疏 KV group（如 Mamba / sliding window）尚未缓存、需要在 chunk 边界停下的共享前缀位置；普通模型通常为 0 |
| `hit_diverged` | 各 group 命中长度不一致，需要 connector 补 Mamba state 才能使用更深的命中 |

如果是 Hybrid + Mamba 且 connector 支持 divergent local hit，`_get_local_prefix_cache_hit()` 会走：

```python
if connector is not None and connector.supports_divergent_local_hybrid_hits:
    return self.kv_cache_manager.get_computed_blocks_for_connector(
        request, max_cache_hit_length
    )
```

这部分细节会在 `05_prefix_and_external_kv_hits.md` 中专门展开。这里先抓住主线：

```text
waiting 请求不是一定从第 0 个 token 开始 prefill；
Scheduler 会先用本地 prefix cache 命中来减少本轮需要计算的 token。
```

---

## 11. 再查外部 KV cache

如果配置了 KV Connector，Scheduler 还会查询外部 KV cache：

```python
partial_tail = num_new_local_computed_tokens % self.block_size
block_aligned_local = num_new_local_computed_tokens - partial_tail
ext_tokens, load_kv_async = (
    self.connector.get_num_new_matched_tokens(
        request, block_aligned_local
    )
)
if request.skip_reading_external_kv:
    ext_tokens, load_kv_async = 0, False
```

这里传给 connector 的是“block 对齐后的本地命中 token 数”，而不是原始命中数。原因是：远端命中如果严格长于本地命中，Scheduler 可以丢掉本地 sub-block tail，让远端 load 覆盖它，避免触发 copy-on-write。

随后有三种情况：

```text
partial_tail 且 ext_tokens > partial_tail：
  truncate_computed_blocks() 截掉本地 partial block，
  num_new_local_computed_tokens 回退到 block 对齐值，
  num_external_computed_tokens = ext_tokens。

partial_tail 且 ext_tokens <= partial_tail：
  保留本地 sub-block tail，外部命中按 0 处理。

没有 partial tail：
  num_external_computed_tokens = ext_tokens。
```

如果 `hit_diverged` 且没有任何外部 token 支撑更深的本地命中，Scheduler 会回退到每个 group 都能同意的边界：

```python
(
    new_computed_blocks,
    num_new_local_computed_tokens,
    request.shared_prefix_boundary,
) = self.kv_cache_manager.get_computed_blocks(
    request, max_cache_hit_length
)
```

最后总命中是：

```python
num_computed_tokens = (
    num_new_local_computed_tokens + num_external_computed_tokens
)
```

并且必须满足：

```python
assert num_computed_tokens <= request.num_tokens
```

---

## 12. external KV 查询不确定时，waiting 请求会被跳过

KV Connector 可能暂时无法确定外部命中数量。

如果返回：

```python
ext_tokens is None
```

Scheduler 会执行：

```python
skip_request(request_queue)
continue
```

含义是：

```text
当前请求本轮无法继续判断，
先放回对应队列（并记入 deferred_waiting），
不要阻塞整个 waiting 调度循环。
```

这类请求通常仍然可能是 `WAITING` 状态，不是 blocked status。

---

## 13. ECConnector / encoder cache 与未落盘命中不可用时跳过

在计算出 `num_computed_tokens` 后，Scheduler 会做两个跳过检查。

其一，某些 group 本轮还不能接管这次命中：

```python
if (
    num_new_local_computed_tokens > 0
    and self.kv_cache_manager.defers_hit(new_computed_blocks)
):
    skip_request(request_queue)
    continue
```

其二，请求依赖的远端 encoder cache 还没准备好：

```python
if self._ec_transfer_pending(request, effective_computed_tokens):
    skip_request(request_queue)
    continue
```

`_ec_transfer_pending()` 的定义是：

```python
return (
    self.ec_connector is not None
    and bool(request.mm_features)
    and not self.ec_connector.ensure_cache_available(
        request, num_computed_tokens
    )
)
```

含义是：

```text
如果当前请求依赖的 encoder cache / 多模态预取还没准备好，
本轮先跳过这个 waiting 请求，后续再尝试。
```

这同样是临时跳过，不一定改变 `Request.status`。

---

## 14. async remote KV load：特殊的 waiting 路径

外部 KV cache 命中后，connector 可能要求异步加载远端 KV。

此时：

```python
if load_kv_async:
    # KVTransfer: loading remote KV, do not allocate for new work.
    assert num_external_computed_tokens > 0
    num_new_tokens = 0
```

在真正处理前还有一道 async load 准入检查：

```python
if (
    load_kv_async
    and (
        num_async_kv_loads >= max_async_kv_loads
        or not self._admits_inflight_kv_load()
    )
) or (loads_only and not load_kv_async):
    if request_queue is not self.async_kv_waiting:
        break
    take_async_kv = False
    continue
```

这里限制了两个维度：

```text
max_async_kv_loads_per_step：单个 step 最多启动多少个 async load；
max_num_inflight_kv_loads：同时在途的 async load 总数上限。
```

如果超限，请求留在队列头部，其它请求（尤其是本地计算请求）可以继续被调度。

async remote KV load 的迁移关系是：

```text
self.waiting / WAITING
  → 查询外部 KV 命中，load_kv_async=True
  → allocate_slots(delay_cache_blocks=True)
  → RequestStatus.WAITING_FOR_REMOTE_KVS
  → kv_holding_waiting
  → Worker 完成 KV load
  → 下轮 schedule 尝试恢复为 WAITING / PREEMPTED
```

这个路径很关键：

```text
分配了 KV block，不代表请求一定进入 running；
async remote KV load 会先进入 WAITING_FOR_REMOTE_KVS。
```

---

## 15. DP prefill balancing 可能停止接纳新 prefill

如果不是 async KV load，并且当前开启了 prefill defer：

```python
elif (
    defer_prefills
    and effective_computed_tokens < request.num_tokens - 1
):
    # DP prefill balancing: defer this step's local prefill
    # compute to a cadence-aligned step.
    break
```

其中 `defer_prefills` 的定义是：

```python
defer_prefills = (
    hold.hold
    if hold is not None
    else throttle_prefills and not self.prefill_capacity_bound
) and any(not r.is_prefill_chunk for r in self.running)
```

也就是说：

```text
在被 throttle 的 step 上，Scheduler 可以启动 async KV load，
但不会提交新的本地 prefill 计算。
```

注意这里用的是 `effective_computed_tokens`（扣掉 prefix replay 之后的有效进度）。

这里是 `break`，不是 `continue`。

也就是说：

```text
当前队头 waiting prefill 不调度时，
本轮 waiting 阶段停止，不绕过它去调度后面的 waiting 请求。
```

---

## 16. 普通 waiting 请求如何计算 `num_new_tokens`

如果不是 async KV load，也没有因为 defer prefill 停止，则计算：

```python
num_new_tokens = request.num_tokens - num_computed_tokens
```

这里用的是 `request.num_tokens`，不是 `request.num_prompt_tokens`。

源码注释解释：

```python
# We use `request.num_tokens` instead of
# `request.num_prompt_tokens` to consider the resumed
# requests, which have output tokens.
```

原因是 PREEMPTED / resumed 请求可能已经有 output token。恢复时不只是重新 prefill prompt，还要把当前请求已有的 token 序列考虑进去。

因此：

```text
num_new_tokens = 当前请求已有 token 总数 - 本地/外部已计算 token 数
```

例子：

```text
request.num_tokens = 12000
本地 prefix cache 命中 = 4000
外部 KV cache 命中 = 3000
num_computed_tokens = 7000
num_new_tokens = 12000 - 7000 = 5000
```

Scheduler 本轮只需要安排剩余 5000 token。

---

## 17. waiting 请求 token 数的第一层裁剪：spec padding 与 long prefill threshold

普通 waiting 请求算出 `num_new_tokens` 后，如果本轮还没有 prefill 请求、且需要保持固定 spec decode / cudagraph 形状，Scheduler 可能先把 1 个 token 扩成 `1 + self.num_spec_tokens`：

```python
if (
    (self.num_spec_tokens > 0 and self.dynamic_sd_lookup is None)
    and self.num_sampled_tokens_per_step > 0
    and num_new_tokens == 1
    and not prefill_scheduled
    and (scheduled_running_reqs or num_computed_tokens > 0)
):
    padded_num_tokens = 1 + self.num_spec_tokens
    if (
        num_computed_tokens
        + padded_num_tokens
        + self.num_sampled_tokens_per_step
        <= self.max_model_len
    ):
        if padded_num_tokens > request_token_budget:
            # Prefer to not schedule than schedule un-padded.
            break
        num_new_tokens = padded_num_tokens
        pad_spec_decode = True
```

如果 padding 会超过 `max_model_len`，则不 padding；如果 padding 后超过本轮 `request_token_budget`，这里会直接 `break`，避免在本轮调度一个未 padding 的新 decode 请求。

之后才会受 long prefill threshold 限制：

```python
if 0 < long_prefill_token_threshold < num_new_tokens:
    num_new_tokens = long_prefill_token_threshold
```

其中 `long_prefill_token_threshold` 在 `schedule()` 开头由 `_effective_long_prefill_threshold(num_running + num_waiting)` 计算：关闭 chunked prefill 或只有一个可调度请求时返回 0，否则取配置值（启用 adaptive 时还会以 `max_num_batched_tokens // num_eligible_reqs` 兜底）。

这和 running 阶段类似，用于避免单个长 prompt 一次吃掉太多 token budget。

例如：

```text
num_new_tokens = 12000
long_prefill_token_threshold = 4096
```

裁剪后：

```text
num_new_tokens = 4096
```

---

## 18. chunked prefill 对 waiting 调度的影响

接下来是一个非常重要的分支：

```python
if (
    not self.scheduler_config.enable_chunked_prefill
    and num_new_tokens > request_token_budget
    and not self.is_mm_encoder_only
):
    # If chunked_prefill is disabled, we can stop the scheduling here.
    break
```

含义是：

```text
`request_token_budget = min(token_budget, input_budget - draft_slots)`。

如果关闭 chunked prefill，
waiting 请求必须能在本轮完整安排它剩余的 prefill token；
如果剩余 token 超过当前 `request_token_budget`，本轮 waiting 调度停止。
```

如果启用了 chunked prefill，则允许只安排一部分：

```python
num_new_tokens = min(num_new_tokens, request_token_budget)
assert num_new_tokens > 0
```

### 18.1 为什么关闭 chunked prefill 时是 break

这里是 `break`，不是 `continue`。

原因是：

```text
队头 waiting 请求无法完整 prefill，
如果绕过它去调度后面的 waiting 请求，会破坏 FCFS / priority 队列语义，
也可能让长 prompt 长期饥饿。
```

所以 Scheduler 选择停止 waiting 阶段。

---

## 19. encoder input 可能缩短或阻止 waiting 调度

如果 waiting 请求有 encoder input，会调用：

```python
if request.has_encoder_inputs:
    (
        encoder_inputs_to_schedule,
        num_new_tokens,
        new_encoder_compute_budget,
        external_load_encoder_input,
        duplicate_encoder_inputs,
        evictions,
    ) = self._plan_encoder_inputs(
        request,
        num_computed_tokens,
        num_new_tokens,
        encoder_compute_budget,
        shift_computed_tokens=self.num_prefill_lookahead,
        publication_inputs=publication_inputs,
    )
```

`_plan_encoder_inputs()` 内部通过 `plan_evictions()` 包住 `_try_schedule_encoder_inputs()`，并额外返回本步的 eviction 列表。

`_try_schedule_encoder_inputs()` 会检查本轮 decoder token 范围是否覆盖 image/audio/video 等 encoder input。

如果覆盖到了某个必须先处理的 encoder input，但：

```text
encoder compute budget 不够；
或 encoder cache 没有空间；
或不允许切分多模态输入；
```

那么 `num_new_tokens` 可能被缩短到 encoder input 之前。

如果缩短后为 0：

```python
if num_new_tokens == 0:
    if (
        request.has_encoder_inputs
        and not self.is_encoder_decoder
        and request_id not in self.encoder_cache_mismatch_reqs
    ):
        self.encoder_cache_manager.free(request)
    skip_request(request_queue)
    continue
```

这里会释放刚 pin 住的 encoder cache，并跳过该请求，而不是停止整个 waiting 阶段。

另外，关闭 chunked prefill 时还会有一次检查：

```python
if (
    request.has_encoder_inputs
    and not self.scheduler_config.enable_chunked_prefill
    and not self.is_mm_encoder_only
    and num_new_tokens > 0
    and num_new_tokens < request.num_tokens - num_computed_tokens
):
    num_new_tokens = 0
```

即 encoder cache 压力不能把一个必须完整 prefill 的 prompt 切成两半。

所以：

```text
token_budget 够，不代表 waiting 请求一定能进入 running；
如果它前方依赖无法安排的 encoder input，本轮也不能调度。
```

---

## 20. Mamba block 对齐可能继续裁剪 waiting token 数

如果需要 Mamba block 对齐，且不是 async KV load：

```python
if self.need_mamba_block_aligned_split:
    num_new_tokens = self._mamba_block_aligned_split(
        request,
        num_new_tokens,
        num_new_local_computed_tokens,
        num_external_computed_tokens,
    )
    if num_new_tokens == 0:
        break
```

Mamba 对齐的目标是让 prefill chunk 尽量结束在 Mamba state 必须被缓存的位置：block 边界、prompt 的 partial-tail hash 边界、以及 `request.shared_prefix_boundary` 指示的共享前缀 junction。

如果对齐后 `num_new_tokens` 变成 0，Scheduler 会停止 waiting 调度。

这里同样是 `break`。

另外，如果本轮做过 spec padding 而对齐把 padded 行裁短，Scheduler 会放弃 padding 而不是缩短它：

```python
if pad_spec_decode and num_new_tokens != 1 + self.num_spec_tokens:
    num_new_tokens = 1
    pad_spec_decode = False
```

---

## 21. lookahead tokens 与 async KV load 的特殊处理

在分配 KV block 前，Scheduler 会计算本轮有效的 lookahead token 数：

```python
limit_lookahead_tokens = load_kv_async and self.num_lookahead_tokens > 0
effective_lookahead_tokens = (
    0 if limit_lookahead_tokens else self.num_lookahead_tokens
)
```

注释说明这是为处理 P/D Disaggregation + Spec Decoding 的边界情况：

```text
async KV load 与 spec decode / lookahead 同时存在时，
额外 lookahead block 可能导致本地和远端 block 数不匹配，
因此在该场景下限制 lookahead tokens。
```

普通 waiting 请求则使用：

```text
effective_lookahead_tokens = self.num_lookahead_tokens
```

---

## 22. encoder-decoder cross-attention block 数

对于 encoder-decoder 模型，如果本轮安排了 encoder input，还要计算 cross-attention 需要的 block：

```python
num_encoder_tokens = 0
if (
    self.is_encoder_decoder
    and request.has_encoder_inputs
    and encoder_inputs_to_schedule
):
    num_encoder_tokens = sum(
        request.get_num_encoder_embeds(i)
        for i in encoder_inputs_to_schedule
    )
```

这些 `num_encoder_tokens` 会传给 KV cache manager 的 `allocate_slots()`。

含义是：

```text
waiting 请求进入 running 前，不只要考虑 decoder token 的 KV block，
encoder-decoder 模型还要考虑 cross-attention 相关 block。
```

---

## 23. async KV load 的 reserved blocks

如果是 async KV load，Scheduler 会计算 reserved blocks：

```python
reserved_blocks = 0
if load_kv_async:
    reserved_blocks = (
        self._inflight_prefill_reserved_blocks()
        + self._spec_decode_step_blocks
    )
```

注释解释：

```python
# An async load holds its blocks for the whole transfer with
# no forward progress and isn't preemptible here. Admit it
# only if it fits in (free - other in-flight reservations)
# plus its own spec decode step blocks, to avoid deadlock and
# predictable preemptions.
```

含义是：

```text
async load 会长期占用 block，且在这里不能像普通 running 请求一样被抢占；
因此 Scheduler 要预留其它 in-flight prefill 的 block，
以及本请求 spec decode 一步需要的 block，
避免 async load 占满空间后造成死锁或必然抢占。
```

---

## 24. waiting 请求分配 KV block

经过前面的所有判断后，Scheduler 调用：

```python
num_tokens_past_hit = max(num_new_tokens - num_replay_tokens, 0)
new_blocks = self.kv_cache_manager.allocate_slots(
    request,
    num_tokens_past_hit,
    num_new_computed_tokens=num_new_local_computed_tokens,
    new_computed_blocks=new_computed_blocks,
    num_lookahead_tokens=effective_lookahead_tokens,
    num_external_computed_tokens=num_external_computed_tokens,
    delay_cache_blocks=load_kv_async,
    skip_zeroing_group_ids=(
        self.connector.get_loaded_kv_cache_group_ids(request)
        if load_kv_async and self.connector is not None
        else ()
    ),
    num_encoder_tokens=num_encoder_tokens,
    full_sequence_must_fit=self.scheduler_reserve_full_isl,
    reserved_blocks=reserved_blocks,
    has_scheduled_reqs=bool(self.running),
)
```

waiting 阶段的 block 分配比 running 阶段复杂，因为它要同时处理：

| 参数 | 含义 |
|---|---|
| `num_tokens_past_hit` | 本轮要实际计算、且落在命中范围之外的 token 数 |
| `num_new_computed_tokens` | 本地 prefix cache 命中的 token 数 |
| `new_computed_blocks` | 本地 prefix cache 命中的 block |
| `num_external_computed_tokens` | 外部 KV cache 命中的 token 数 |
| `delay_cache_blocks` | async KV load 时，先分配 block 但延迟正式 cache |
| `skip_zeroing_group_ids` | async load 会写这些 group 的 block，不能在此时清零 |
| `num_lookahead_tokens` | spec decode / lookahead 需要预留的 token |
| `num_encoder_tokens` | encoder-decoder cross-attention 相关 block |
| `reserved_blocks` | async load 场景下为其它 in-flight 请求预留的 block |
| `has_scheduled_reqs` | 当前是否已经有 scheduled/running 请求影响分配策略 |

如果分配失败：

```python
if new_blocks is None:
    if request.has_encoder_inputs and not self.is_encoder_decoder:
        self.encoder_cache_manager.free(request)
    stopped_on_kv = True
    break
```

也就是说：

```text
KV block 分配失败时，当前 waiting 请求不能进入 running，
waiting 阶段停止，并记录本轮是因为 KV 不足而停止。
```

注意：waiting 阶段分配失败不会像 running 阶段那样在这里抢占 running 请求。

---

## 25. 分配后通知 KV Connector

如果存在 KV Connector，分配 block 成功后会通知 connector：

```python
if self.connector is not None:
    ...
    defer_load = (
        load_kv_async
        and self.defer_async_loads
        and self.sched_step_seq > self.processed_step_seq
    )
    if defer_load:
        request.last_sched_seq = self.sched_step_seq
        self.deferred_loads[request_id] = (...)
    else:
        self.connector.update_state_after_alloc(
            request,
            self.kv_cache_manager.get_blocks(request_id),
            num_external_computed_tokens,
        )
```

这一步非常关键。

它告诉 connector：

```text
1. 当前请求本地分配到了哪些 KV block；
2. 有多少 token 来自外部 KV cache；
3. connector 后续可以根据这些信息构造 load / save metadata。
```

如果 async scheduling 下这一步需要推迟到某个 GPU step 之后，会先记入 `self.deferred_loads`，由 `_drain_deferred_loads()` 在 fence 通过后补调 `update_state_after_alloc()`。

对于 KVPool / P-D disaggregation 场景，这里就是 Scheduler 和外部 KV 系统对接的重要插入点。

---

## 26. async KV load 分配成功后不会进入 running

block 分配成功后，async KV load 不会 pop 请求，而是：

```python
if load_kv_async:
    # If loading async, allocate memory and put request
    # into the WAITING_FOR_REMOTE_KV state.
    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    self._kv_transfer_req_ids.add(request.request_id)
    num_async_kv_loads += 1
    request.num_computed_tokens = num_computed_tokens
    if self.aux_output_connector is not None:
        self.aux_output_connector.request_loading(request, num_computed_tokens)
    self._reserve_parked(request)
    self._set_kv_fetch_stage(request, KV_FETCH_IN_PROGRESS)
    skip_request(request_queue)
    continue
```

这里有几个关键点：

```text
1. 请求本轮不从队列里“出队到 running”，而是由 skip_request() 放回 kv_holding_waiting；
2. 请求状态变为 WAITING_FOR_REMOTE_KVS；
3. 记入 self._kv_transfer_req_ids，使 SchedulerOutput.has_pending_kv_transfers 为真；
4. request.num_computed_tokens 先设置为命中 token 数；
5. 通过 _reserve_parked() 为它占用的 block 记账；
6. 本轮不会记录 num_scheduled_tokens；
7. 后续等 Worker 完成 KV load 后再恢复。
```

注释中特别说明：

```text
虽然 KV 还没真正加载完成，但先设置 num_computed_tokens；
如果后续 connector 报告 transfer error，会在 _update_requests_with_invalid_blocks 中修正；
transfer 完成后，_update_waiting_for_remote_kv 会只 cache 成功加载的 token。
```

这说明 async KV load 是一种介于 waiting 和 running 之间的特殊状态。

---

## 27. 普通 waiting 请求正式进入 running

如果不是 async KV load，则 block 分配成功后请求会进入 running：

```python
request = request_queue.pop_request()
self.deferred_waiting.discard(request)
self.running.append(request)
if num_external_computed_tokens > 0:
    # load_kv_async is False here
    has_sync_kv_loads = True
if self.collect_stats:
    request.record_event(
        EngineCoreEventType.SCHEDULED, scheduled_timestamp
    )
```

`has_sync_kv_loads` 会写入 `SchedulerOutput`，告诉 Worker 本轮有请求使用同步加载的 KV。

然后区分新请求和恢复请求：

```python
# A resumed request is re-sent in full, like a new one: its
# blocks were freed and its worker state dropped at preemption.
if request.status not in (
    RequestStatus.WAITING,
    RequestStatus.PREEMPTED,
):
    raise RuntimeError(f"Invalid request status: {request.status}")
scheduled_new_reqs.append(request)
```

注意：当前代码没有单独的“恢复请求”列表，`WAITING` 和 `PREEMPTED` 请求都进入 `scheduled_new_reqs`。

最后设置状态和调度记录：

```python
req_to_new_blocks[request_id] = self.kv_cache_manager.get_blocks(
    request_id
)
num_scheduled_tokens[request_id] = num_new_tokens
token_budget -= num_new_tokens
input_budget -= num_new_tokens + draft_slots
request.status = RequestStatus.RUNNING
request.num_computed_tokens = num_computed_tokens
```

迁移关系是：

```text
self.waiting / WAITING
  → block 分配成功
  → scheduled_new_reqs
  → self.running / RUNNING

self.waiting / PREEMPTED
  → block 分配成功
  → scheduled_new_reqs（按新请求完整重发）
  → self.running / RUNNING
```

如果请求来自 `kv_holding_waiting`，只要它已经恢复成 `WAITING` 或 `PREEMPTED`，也遵循同样逻辑。

---

## 28. 为什么先设置 `num_computed_tokens` 为 cache 命中数

进入 running 后：

```python
request.num_computed_tokens = num_computed_tokens
```

这里的 `num_computed_tokens` 是：

```text
本地 prefix cache 命中 token 数 + 外部 KV cache 命中 token 数
```

也就是说，Scheduler 先把已经可复用的 KV 计入请求进度。

然后本轮实际调度的新 token 会记录在：

```python
num_scheduled_tokens[request_id] = num_new_tokens
```

等 `SchedulerOutput` 构造完成后，`_update_after_schedule()` 会再执行：

```python
request.num_computed_tokens += num_scheduled_token
request.num_in_flight_tokens += num_scheduled_token
```

所以 waiting 请求进入 running 的进度更新分两步：

```text
进入 running 时：
  request.num_computed_tokens = cache 命中 token 数

_update_after_schedule()：
  request.num_computed_tokens += 本轮实际调度 token 数
  request.num_in_flight_tokens += 本轮实际调度 token 数
```

例子：

```text
prompt = 10000
本地 prefix cache 命中 = 3000
外部 KV cache 命中 = 4000
本轮调度 num_new_tokens = 3000
```

进入 running 时：

```text
num_computed_tokens = 7000
```

调度后：

```text
num_computed_tokens = 7000 + 3000 = 10000
```

这样下一轮 Scheduler 就知道 prompt 已经 prefill 完成，可以进入 decode。

---

## 29. `_inflight_prefills` 如何记录 waiting 请求

如果本轮调度后仍然没有 prefill 完：

```python
if (
    num_computed_tokens + num_new_tokens < request.num_tokens
    or request in self._parked_reservations
):
    self._inflight_prefills.add(request)
```

含义是：

```text
这个请求已经进入 running，
但当前仍然只是完成了部分 prefill，
后续还需要继续 chunked prefill。
```

async KV load 的记账方式略有不同：

```python
self._reserve_parked(request)
```

`_reserve_parked()` 会把该请求还需要的 block 数记入 `_parked_reservations` / `_parked_reserved_blocks`；只有在 HiSparse 这类按需统计 host block 的配置下，才直接把请求加入 `_inflight_prefills`。

二者语义略有不同：

```text
普通 chunked prefill：请求已经在 running 中，并且本轮做了本地计算。
async KV load：请求在 WAITING_FOR_REMOTE_KVS 中，等待远端 KV load 完成。
```

---

## 30. waiting 请求的 encoder input 记录

如果本轮需要本地计算 encoder input，或需要从外部 encoder cache 加载：

```python
if encoder_inputs_to_schedule or external_load_encoder_input:
    self._allocate_encoder_inputs(
        request,
        encoder_inputs_to_schedule or [],
        external_load_encoder_input,
        duplicate_encoder_inputs,
        evictions,
    )
```

`_allocate_encoder_inputs()` 会先提交 eviction 计划，再按 external / local 两类分别调用：

```python
self.encoder_cache_manager.allocate(request, input_id)
if self.ec_connector is not None:
    self.ec_connector.on_encoder_cache_allocated(
        request, input_id, external_load=external_load
    )
```

对于本地已存在、需要复查的输入，会调用 `check_and_update_cache()`。

这些信息会进入 `SchedulerOutput.scheduled_encoder_inputs` 或 ECConnector metadata，供 Worker / connector 执行。

---

## 31. 本轮 skipped 请求如何合并回队列

waiting 阶段开始时创建三个临时容器：

```python
step_skipped_waiting: deque[Request] = deque()
step_skipped_kv_holding: deque[Request] = deque()
step_skipped_async_kv: deque[Request] = deque()
step_started_kv_loads: list[Request] = []
```

本轮临时跳过的请求会按来源进入不同容器，例如：

```text
blocked 状态恢复失败；
stale output 尚未交付；
LoRA 种类超过 max_loras；
KV Connector 暂时无法确定命中；
ECConnector / encoder cache 暂不可用；
async remote KV load 进入 WAITING_FOR_REMOTE_KVS。
```

waiting 阶段结束后合并回：

```python
# re-queue requests skipped in this pass ahead of older skipped items.
if step_skipped_kv_holding:
    self.kv_holding_waiting.prepend_requests(step_skipped_kv_holding)
for request in step_started_kv_loads:
    self.kv_holding_waiting.add_request(request)
if step_skipped_waiting:
    self.waiting.prepend_requests(step_skipped_waiting)
if step_skipped_async_kv:
    self.async_kv_waiting.prepend_requests(step_skipped_async_kv)
```

也就是说：

```text
本轮刚跳过的请求会被放回原队列，
并按“排在更早的 skipped items 前面”的顺序恢复。
```

下一轮 `schedule()` 会再次根据策略尝试它们。

---

## 32. DP prefill balancing 如何记录是否 capacity-bound

waiting 阶段最后还有一段：

```python
if not defer_prefills:
    _, num_waiting = self.get_request_counts()
    self.prefill_capacity_bound = num_waiting > len(self.deferred_waiting)
```

其中 `get_request_counts()` 统计的是：

```text
running 数 + (waiting + kv_holding_waiting + async_kv_waiting) 数
```

含义是：

```text
如果当前不是 defer_prefills 的 step，
且还有请求没有被本轮接纳（不在 deferred_waiting 中），
说明本轮可能受容量限制。
```

同时还会记录本轮等待是否因为 KV 不足而停止：

```python
if not defer_prefills:
    self.prefill_kv_stopped = stopped_on_kv
```

这个状态会影响后续 DP prefill balancing：

```python
defer_prefills = (
    hold.hold
    if hold is not None
    else throttle_prefills and not self.prefill_capacity_bound
) and any(not r.is_prefill_chunk for r in self.running)
```

也就是说：

```text
waiting 阶段是否能接纳足够 prefill，会反过来影响后续 step 是否继续 defer prefill。
```

---

## 33. waiting 请求如何进入 SchedulerOutput

成功进入 running 的 waiting 请求会被记录为“新请求”。

### 33.1 只使用 `scheduled_new_reqs`

无论原状态是：

```python
RequestStatus.WAITING
```

还是：

```python
RequestStatus.PREEMPTED
```

都会进入：

```python
scheduled_new_reqs.append(request)
```

源码注释解释：

```text
A resumed request is re-sent in full, like a new one: its
blocks were freed and its worker state dropped at preemption.
```

也就是说：

```text
被抢占请求在抢占时 block 已释放、Worker 侧状态已丢弃，
因此重新调度时按新请求完整下发。
```

### 33.2 输出构造

构造 `SchedulerOutput` 时：

```python
scheduled_new_reqs=new_reqs_data
scheduled_cached_reqs=cached_reqs_data
```

`new_reqs_data` 由 `NewRequestData.from_request()` 生成，包含完整 block ids；`cached_reqs_data` 只来自本轮 `scheduled_running_reqs`，只携带增量 block ids。

语义上可以理解为：

```text
WAITING → scheduled_new_reqs → running
PREEMPTED → scheduled_new_reqs（完整重发）→ running
RUNNING（本步被调度）→ scheduled_cached_reqs（追加 blocks）
```

---

## 34. 一个完整例子：普通 waiting 进入 running

假设当前状态：

```text
token_budget = 8192
len(self.running) < max_num_active_reqs
preempted_reqs = []
pause_state = UNPAUSED

waiting 队头 req-a:
  status = WAITING
  request.num_tokens = 12000
  本地 prefix cache 命中 = 4000
  外部 KV cache 命中 = 0
  enable_chunked_prefill = True
```

调度过程：

```text
1. waiting 阶段入口条件成立；
2. running 数未达上限，不是 loads_only；
3. 选择 self.waiting 队列；
4. req-a 不是 blocked status；
5. LoRA 限制通过；
6. 本地 prefix cache 命中 4000；
7. num_computed_tokens = 4000；
8. num_new_tokens = 12000 - 4000 = 8000；
9. token_budget 够；
10. allocate_slots 成功；
11. request_queue.pop_request()；
12. self.running.append(req-a)；
13. scheduled_new_reqs.append(req-a)；
14. request.status = RUNNING；
15. request.num_computed_tokens = 4000；
16. num_scheduled_tokens[req-a] = 8000。
```

之后 `_update_after_schedule()` 会把：

```text
request.num_computed_tokens = 4000 + 8000 = 12000
```

这说明 prompt 已经完成 prefill，后续可以进入 decode。

---

## 35. 一个完整例子：关闭 chunked prefill 导致 waiting 停止

假设：

```text
token_budget = 4096
waiting 队头 req-b:
  request.num_tokens = 12000
  num_computed_tokens = 0
  enable_chunked_prefill = False
```

则：

```text
num_new_tokens = 12000
num_new_tokens > request_token_budget
not enable_chunked_prefill
```

触发：

```python
break
```

结果：

```text
req-b 本轮不进入 running；
后面的 waiting 请求也不会被绕过调度；
本轮 waiting 阶段结束。
```

如果开启 chunked prefill，则会变成：

```text
num_new_tokens = min(12000, 4096) = 4096
```

然后只 prefill 一部分。

---

## 36. 一个完整例子：external KV async load

假设：

```text
waiting 队头 req-c:
  status = WAITING
  request.num_tokens = 10000
  本地 prefix cache 命中 = 0
  外部 KV cache 命中 = 10000
  load_kv_async = True
```

则：

```text
num_external_computed_tokens = 10000
num_computed_tokens = 10000
num_new_tokens = 0
```

Scheduler 会：

```text
1. allocate_slots(..., delay_cache_blocks=True)；
2. connector.update_state_after_alloc(...)；
3. request.status = WAITING_FOR_REMOTE_KVS；
4. request.num_computed_tokens = 10000；
5. 请求进入 kv_holding_waiting；
6. req-c 不进入 self.running；
7. 本轮不消耗 token_budget 做本地 forward。
```

后续：

```text
Worker 完成远端 KV load
  → update_from_output() 记录 finished_recving_kv_req_ids
  → 下一轮 schedule() 中 _handle_blocked_waiting_request()
  → 恢复为 WAITING / PREEMPTED
  → 再尝试进入 running
```

---

## 37. 一个完整例子：PREEMPTED 请求恢复 running

假设：

```text
req-d 之前在 running 中，后来因为 KV block 不够被抢占；
_preempt_request() 已经把它放回 waiting；
状态是 PREEMPTED；
num_preemptions > 0。
```

后续某轮 waiting 调度中：

```text
1. req-d 被选中；
2. prefix cache / external KV cache 重新查询；
3. 重新分配 KV block；
4. 分配成功；
5. self.running.append(req-d)；
6. 因为 request.status == PREEMPTED，仍进入 scheduled_new_reqs；
7. request.status = RUNNING。
```

迁移关系：

```text
RUNNING
  → 被抢占
  → PREEMPTED / waiting
  → 重新调度成功
  → RUNNING
```

注意：PREEMPTED 请求恢复时，也可能通过 prefix cache / external KV cache 复用之前已经算过的 KV。

---

## 38. 容易疑惑的点

### 38.1 waiting 阶段一定会执行吗？

不一定。

以下情况 waiting 阶段不会执行或几乎不执行：

```text
1. running 阶段发生了抢占；
2. pause_state 是 PAUSED_ALL；
3. pause_state 是 PAUSED_NEW：只 drain kv_holding_waiting，不接纳普通 waiting；
4. running 阶段已经耗尽 token_budget 且未配置 max_num_inflight_kv_loads；
5. 三个 waiting 队列都为空。
```

### 38.2 被跳过的请求会重新尝试吗？

会。

被跳过的请求会按来源回到 `kv_holding_waiting`、`waiting` 或 `async_kv_waiting`。

### 38.3 cache 命中后是不是一定进入 running？

不是。

cache 命中只是减少 `num_new_tokens`。

请求仍然可能因为以下原因不能进入 running：

```text
external KV async load；
LoRA 限制；
encoder cache / ECConnector 不可用；
chunked prefill 关闭且 token_budget 不够；
Mamba 对齐后 num_new_tokens 为 0；
KV block 分配失败；
model-runner slot 达到 max_num_active_reqs。
```

### 38.4 async KV load 为什么不进入 running？

因为 async KV load 本轮不做本地模型 forward。

它只是：

```text
分配本地 block；
生成 connector metadata；
等待 Worker 从远端加载 KV；
加载完成后再恢复调度。
```

所以它进入：

```python
RequestStatus.WAITING_FOR_REMOTE_KVS
```

而不是：

```python
RequestStatus.RUNNING
```

### 38.5 为什么有些地方是 `continue`，有些地方是 `break`？

大致规则是：

```text
continue：
  当前请求只是临时跳过，不应该阻塞后面的 waiting 请求。
  例如 blocked 恢复失败、LoRA 限制、KV Connector 暂时无法确定命中、
  encoder cache 暂不可用。

break：
  当前队头请求无法调度，且不应该绕过它继续调度后面的请求，
  或者资源已经不足以继续 waiting 调度。
  例如 loads_only 且无法启动 async load、关闭 chunked prefill 且 budget 不够、
  defer_prefills、Mamba 对齐后 num_new_tokens 为 0、KV block 分配失败。
```

### 38.6 PREEMPTED 请求算新请求吗？

在输出层面算新请求。

它会重新从 waiting 进入 running，并记录到：

```python
scheduled_new_reqs
```

因此 Worker 会收到完整的 `NewRequestData`，用新的 block ids 替换旧状态。

---

## 39. 从“回答问题”的角度总结

如果要问：

```text
哪些 waiting 请求可以进入运行态？
```

Scheduler 的回答是：

```text
在 running 阶段没有抢占、Scheduler 不是 PAUSED_ALL、还有 model-runner slot 或 token budget、
running 数量未达上限时，
从 kv_holding_waiting / waiting / async_kv_waiting 中选择队头请求，
先恢复 blocked 状态，再检查 stale output、LoRA、prefix cache、external KV cache、encoder、Mamba、KV block 等约束。
只有普通本地计算路径分配 block 成功后，才会进入 self.running 并变成 RUNNING。
```

正式进入 running 的动作是：

```python
request = request_queue.pop_request()
self.running.append(request)
request.status = RequestStatus.RUNNING
```

同时记录：

```python
num_scheduled_tokens[request_id] = num_new_tokens
req_to_new_blocks[request_id] = self.kv_cache_manager.get_blocks(request_id)
```

而以下请求不会在本轮进入 running：

```text
blocked 状态恢复失败的请求；
stale output 尚未交付的请求；
因 LoRA 限制临时跳过的请求；
KV Connector 无法确定命中数的请求；
ECConnector / encoder cache 暂不可用的请求；
async remote KV load 请求；
chunked prefill 关闭且本轮 budget 不够完整 prefill 的请求；
encoder / Mamba 限制后 num_new_tokens 为 0 的请求；
KV block 分配失败的请求。
```

---

## 40. 最关键的判断公式

```text
waiting 阶段入口：
  not preempted_reqs
  and self._pause_state != PauseState.PAUSED_ALL

队列选择：
  先 kv_holding_waiting
  UNPAUSED 时再用 _next_waiting_queue() 选择 waiting / async_kv_waiting

slot / budget 限制：
  num_running = len(self.running) + self.num_waiting_for_streaming_input
  loads_only = num_running >= self.max_num_active_reqs or token_budget <= 0

blocked 请求：
  if _is_blocked_waiting_status(request.status):
    must _handle_blocked_waiting_request(request) == True

cache 命中：
  num_computed_tokens = (
      num_new_local_computed_tokens
      + num_external_computed_tokens
  )

普通 waiting 请求本轮 token 数：
  num_new_tokens = request.num_tokens - num_computed_tokens

进入 running 的核心条件：
  not load_kv_async
  and num_new_tokens after clipping > 0
  and allocate_slots(...) succeeds

进入 running 后：
  request = request_queue.pop_request()
  self.running.append(request)
  request.status = RUNNING
  request.num_computed_tokens = num_computed_tokens
  num_scheduled_tokens[request_id] = num_new_tokens
  token_budget -= num_new_tokens
```

---

## 41. 和前几个问题的关系

`01_request_states.md` 解释了：

```text
waiting / running / kv_holding_waiting 分别是什么。
```

`02_token_budget.md` 解释了：

```text
一轮 schedule 总共有多少 token budget，以及 running / waiting 如何共同消耗它。
```

`03_running_decode_prefill.md` 解释了：

```text
已经在 running 里的请求如何继续 decode / prefill。
```

本篇解释的是：

```text
还没进入 running 的 waiting 请求，
如何被 Scheduler 接纳进入 running，
以及哪些条件会让它们本轮继续等待或被跳过。
```

接下来 `05_prefix_and_external_kv_hits.md` 可以继续深入：

```text
waiting 请求进入 running 前，
本地 prefix cache 和外部 KV cache 到底如何计算命中 token。
```
