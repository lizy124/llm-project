# 01. 当前有哪些请求在等待、运行、阻塞？

源码文件：`vllm/v1/core/sched/scheduler.py`

本问题关注：Scheduler 如何知道当前系统里有哪些请求、哪些请求正在运行、哪些请求还在等待、哪些请求暂时阻塞，以及这些状态如何迁移。

---

## 1. 一句话回答

Scheduler 不是通过一个单独字段回答这个问题，而是通过“保存请求集合的实例属性 + Request.status”共同回答：

```text
self.requests            保存 Scheduler 仍然持有的请求全集
self.running             保存已经进入执行流的请求
self.waiting             保存可以正常尝试调度的等待请求
self.kv_holding_waiting  保存已经持有 KV block 的等待请求
self.async_kv_waiting    保存可能发起异步 KV load 的等待请求
self.deferred_waiting    记录本轮被跳过或处于阻塞状态的请求
Request.status           标识请求当前语义状态
```

所以：

```text
正在运行的请求        = self.running
正常等待的请求        = self.waiting
持有 KV block 的等待  = self.kv_holding_waiting
等待异步 KV load 的   = self.async_kv_waiting
本轮被跳过/阻塞的请求 = self.deferred_waiting
所有未彻底释放的请求  = self.requests
```

这里的 `self.requests` 可以理解为 Scheduler 持有的请求全集索引。正常情况下：

```text
self.requests ⊇ self.running
self.requests ⊇ self.waiting
self.requests ⊇ self.kv_holding_waiting
self.requests ⊇ self.async_kv_waiting
```

`self.waiting`、`self.kv_holding_waiting`、`self.async_kv_waiting` 这三个等待队列是平级且互斥的调度队列：

```text
self.waiting ∩ self.kv_holding_waiting = ∅
self.waiting ∩ self.async_kv_waiting = ∅
self.kv_holding_waiting ∩ self.async_kv_waiting = ∅
self.running ∩ self.waiting = ∅
self.running ∩ self.kv_holding_waiting = ∅
self.running ∩ self.async_kv_waiting = ∅
```

一个请求同一时刻只会处在一个等待队列中。`_enqueue_waiting_request()` 的判定顺序是：

```text
持有 KV block           → self.kv_holding_waiting
否则可异步加载 KV        → self.async_kv_waiting
否则                     → self.waiting
```

而 `self.deferred_waiting` 不是调度队列，而是一个 `set[Request]`，记录“本轮被调度扫描跳过”或“入队时处于阻塞状态”的请求。它与上述队列是交叉关系：请求被跳过后仍会被放回原来的等待队列，同时留在 `self.deferred_waiting` 中，用于统计和 DP prefill 容量判断。

`self.requests` 里也可能存在已经不在任何队列中的请求：

```text
self.requests - (self.running ∪ 三个等待队列)
```

这部分通常表示：

```text
已经 finished，或者已经移出调度队列，但资源清理尚未完成的请求。
```

常见原因是 KV Connector 还在异步发送 / 保存 KV，导致 `_free_request()` 暂时不能调用 `_free_blocks()`。需要区分的是，deferred free 只延迟 block 归还 block pool；一旦执行 `_free_blocks()`，请求索引已经会从 `self.requests` 中删除。

典型迁移是：

```text
waiting / kv_holding_waiting / async_kv_waiting → running
running → waiting                     # 被抢占
waiting → running                     # 成功调度
running → WAITING_FOR_REMOTE_KVS      # 异步 KV load
running → WAITING_FOR_STREAMING_REQ   # streaming session 暂停
running → finished → 从 running 移除
```

但要特别注意：`self.deferred_waiting` 不完全等于“阻塞请求”，它还包含一些只是本轮因为调度约束被临时跳过的请求。

---

## 2. Scheduler 初始化时建立的请求容器

在 `Scheduler.__init__()` 中，请求相关状态主要初始化在以下位置。

### 2.1 `self.requests`：请求全集索引

```python
self.requests: dict[str, Request] = {}
```

源码文件：`vllm/v1/core/sched/scheduler.py`

`self.requests` 是 `request_id -> Request` 的字典。

它的作用不是表示“正在调度的请求”，而是表示：

```text
Scheduler 当前还需要记住的所有请求
```

它包括：

1. 正常 waiting 的请求；
2. 持有 KV block 或等待异步 KV load 的等待请求；
3. running 请求；
4. 已经 finished 但还不能完全删除的请求。

第 4 种容易被忽略：如果 KV Connector 还在异步发送 KV，那么请求可能已经不在 `running` / waiting 队列里，但仍保留在 `self.requests` 中，直到 connector 通知可以释放。deferred free 只延迟 block 归还 block pool；一旦执行 `_free_blocks()`，请求索引已经会从 `self.requests` 删除。

因此：

```text
self.requests 是全集索引，不是调度队列。
```

---

### 2.2 `self.waiting`：普通等待队列

```python
self.waiting = create_request_queue(self.policy, tally)
```

源码文件：`vllm/v1/core/sched/scheduler.py`

`self.waiting` 保存没有被上述两类特殊条件命中、可以正常尝试调度的请求。

典型状态包括：

```python
RequestStatus.WAITING
RequestStatus.PREEMPTED
RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
```

含义：

- `WAITING`：新请求或恢复后的请求，等待进入 running；
- `PREEMPTED`：之前运行过，但因为 KV Cache block 不够被抢占，现在回到 waiting 等待重新调度；
- `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR`：等 grammar 编译完成，期间没有 KV block，因此也停在 `self.waiting`。

---

### 2.3 `self.kv_holding_waiting`：持有 KV block 的等待队列

```python
self.kv_holding_waiting = create_request_queue(self.policy, tally)
```

源码文件：`vllm/v1/core/sched/scheduler.py`

入队条件是 `_holds_kv_blocks()`：

```python
return (
    request.num_computed_tokens > 0
    or request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
)
```

源码文件：`vllm/v1/core/sched/scheduler.py`

这些请求已经占用 KV block，但还没有进入 running。典型状态包括：

```python
RequestStatus.WAITING_FOR_REMOTE_KVS
RequestStatus.WAITING_FOR_STREAMING_REQ
RequestStatus.WAITING
RequestStatus.PREEMPTED
```

后两种出现在“已经计算过一段、block 还在”的场景，例如流式会话恢复、KV 传输失败后等待回收。

`__init__` 中的注释说明了这个队列为什么单独存在：持有 block 的请求必须在 `self.waiting` 之前被处理，否则一个持有 block 的请求排在某个“分配失败会中断扫描”的请求后面，会长期得不到调度。因此调度循环总是先取 `self.kv_holding_waiting`。

---

### 2.4 `self.async_kv_waiting`：可异步加载 KV 的等待队列

```python
self.async_kv_waiting = create_request_queue(self.policy, tally)
```

源码文件：`vllm/v1/core/sched/scheduler.py`

只有在配置了 `max_num_inflight_kv_loads` 或 `max_async_kv_loads_per_step`，并且 connector 的 `may_load_async()` 返回真时，请求才进入这里。把这类请求单独排队，是为了限制异步 load 并发时不会阻塞本地请求的调度。

---

### 2.5 `self.deferred_waiting`：被跳过 / 阻塞请求的集合

```python
self.deferred_waiting: set[Request] = set()
```

源码文件：`vllm/v1/core/sched/scheduler.py`

两类请求会进入这个集合：

1. 入队时处于阻塞状态（`_is_blocked_waiting_status()` 为真）；
2. 调度扫描中被 `skip_request()` 跳过，包括 LoRA 上限、connector 返回 `None`、encoder 资源不足、stale output 未交付等。

它主要服务于统计与 DP prefill 容量判断，例如 `prefill_capacity_bound` 的比较对象就是 `len(self.deferred_waiting)`。

---

### 2.6 `self.running`：运行中请求列表

```python
self.running: list[Request] = []
```

源码文件：`vllm/v1/core/sched/scheduler.py`

`running` 中的请求已经进入模型执行流。

通常它们已经：

1. 被 Scheduler 从某个等待队列取出；
2. 分配过 KV Cache block；
3. 加入过某一轮 `SchedulerOutput`；
4. 状态设置为 `RequestStatus.RUNNING`。

每轮 `schedule()` 会先扫描 `self.running`，再考虑等待请求。

---

## 3. Request.status 如何参与判断

队列告诉 Scheduler “请求在哪里”，`Request.status` 告诉 Scheduler “请求为什么在这里”。

阻塞状态判断函数是：

```python
@staticmethod
def _is_blocked_waiting_status(status: RequestStatus) -> bool:
    return status in (
        RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR,
        RequestStatus.WAITING_FOR_REMOTE_KVS,
        RequestStatus.WAITING_FOR_STREAMING_REQ,
    )
```

源码文件：`vllm/v1/core/sched/scheduler.py`

这三个状态的含义如下。

| 状态 | 含义 | 一般所在队列 | 如何恢复 |
|---|---|---|---|
| `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR` | 等结构化输出 grammar 准备完成 | `waiting`（无 block 时） | grammar 构造好后变回 `WAITING` |
| `WAITING_FOR_REMOTE_KVS` | 等远端 KV Cache 加载完成 | `kv_holding_waiting` | Worker 报告 finished_recving 后恢复 |
| `WAITING_FOR_STREAMING_REQ` | 等 streaming input 下一段输入 | `kv_holding_waiting` | `add_request()` 收到同 request id 新输入后恢复 |

当前分支的 finished 状态包括：

```text
FINISHED_STOPPED
FINISHED_LENGTH_CAPPED
FINISHED_ABORTED
FINISHED_IGNORED
FINISHED_ERROR
FINISHED_REPETITION
```

`RequestStatus.is_finished()` 以枚举顺序判断：

```python
return status > RequestStatus.PREEMPTED
```

源码文件：`vllm/v1/request.py`

因此，严格判断“阻塞请求”时应该看：

```text
request in self.deferred_waiting
and _is_blocked_waiting_status(request.status)
```

而不能简单把 `deferred_waiting` 全部当成阻塞。

---

## 4. 新请求进入 Scheduler 时如何分类

入口：

```python
def add_request(self, request: Request) -> None:
```

源码文件：`vllm/v1/core/sched/scheduler.py`

### 4.1 全新 request_id

如果 `request_id` 不存在：

```python
self._enqueue_waiting_request(request)
self.requests[request.request_id] = request
```

源码文件：`vllm/v1/core/sched/scheduler.py`

`_enqueue_waiting_request()` 决定进入哪个队列：

```python
def _enqueue_waiting_request(self, request: Request) -> None:
    if self._is_blocked_waiting_status(request.status):
        self.deferred_waiting.add(request)
    if self._holds_kv_blocks(request):
        self.kv_holding_waiting.add_request(request)
    elif (
        self.connector is not None
        and (
            self.scheduler_config.max_num_inflight_kv_loads
            or self.scheduler_config.max_async_kv_loads_per_step
        )
        and self.connector.may_load_async(request)
    ):
        self.async_kv_waiting.add_request(request)
    else:
        self.waiting.add_request(request)
```

源码文件：`vllm/v1/core/sched/scheduler.py`

也就是说：

```text
持有 KV block 的请求 → self.kv_holding_waiting
可异步加载 KV 的请求 → self.async_kv_waiting
普通请求 → self.waiting
阻塞状态请求 → 额外记入 self.deferred_waiting
所有请求 → self.requests
```

### 4.2 已存在 request_id：streaming input 场景

如果同一个 request id 再次进入：

```python
existing = self.requests.get(request.request_id)
```

源码文件：`vllm/v1/core/sched/scheduler.py`

这一般表示 streaming input 的后续 chunk。

如果已有请求还没进入 `WAITING_FOR_STREAMING_REQ`，新的 streaming chunk 会先进入 `streaming_queue`：

```python
if existing.status != RequestStatus.WAITING_FOR_STREAMING_REQ:
    assert existing.streaming_queue is not None, "duplicate request id"
    existing.streaming_queue.append(update)
```

源码文件：`vllm/v1/core/sched/scheduler.py`

如果已有请求正在等输入，并且本次 update 不是结束哨兵，则会立即恢复 session：

```python
elif update is not None:
    self._update_request_as_session(existing, update)
```

源码文件：`vllm/v1/core/sched/scheduler.py`

`_update_request_as_session()` 返回 `bool`：如果拼接后序列超过 `max_model_len`，本次 update 会被丢弃并记入 `dropped_streaming_updates`，返回 `False`；否则把状态设置为 `WAITING` 并返回 `True`：

```python
session.status = RequestStatus.WAITING
```

源码文件：`vllm/v1/core/sched/scheduler.py`

这表示请求从：

```text
WAITING_FOR_STREAMING_REQ → WAITING
```

然后后续会重新参与调度。

如果 update 是结束哨兵，则 Scheduler 会结束这个 streaming session：

```python
self.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
```

源码文件：`vllm/v1/core/sched/scheduler.py`

---

## 5. `schedule()` 每轮如何处理 running 请求

每轮调度先处理 running。

```python
while req_index < len(self.running) and token_budget > 0:
    request = self.running[req_index]
```

源码文件：`vllm/v1/core/sched/scheduler.py`

这说明：

```text
只要请求在 self.running 里，它就是 Scheduler 认为的运行中请求。
```

但 running 不代表本轮一定会执行。running 请求可能因为以下原因被跳过。

### 5.1 已经达到可确定的最大输出，不再调度

```python
if self._needs_no_more_steps(request):
    req_index += 1
    continue
```

源码文件：`vllm/v1/core/sched/scheduler.py`

这是 async scheduling 下避免多调度一步。

async scheduling 中，Scheduler 可能在上一轮 Worker 结果还没返回时，就提前开始下一轮调度。`num_output_placeholders > 0` 表示已经有输出 token 被调度出去了，但 sampled token 还没真正返回并写入 request。

这时如果根据 `num_computed_tokens` 和 `num_output_placeholders` 能判断：在路上的输出回来后，请求已经会达到 `prompt_len + max_tokens`，那么当前这次 `schedule()` 就不能再给它追加调度下一步 decode。否则可能出现：最后一个允许生成的 token 已经在路上，Scheduler 又额外调度了一个 token，导致多跑一次 forward。

注意，这个判断不是在取消已经发出去的那一步 forward，而是在阻止当前这次 `schedule()` 再发出下一步 forward。时间线上是：

```text
T0: 第 N 次 schedule 发出 decode / spec decode forward
T0: _update_after_schedule() 先把 num_computed_tokens 乐观推进
T0: AsyncScheduler 再增加 num_output_placeholders
T1: 第 N 步 Worker 结果还没回来，Scheduler 已经进入第 N+1 次 schedule
T1: Scheduler 看到 num_output_placeholders > 0，知道已有输出占位在路上
T1: 如果这批输出回来后已经达到 max_tokens，就跳过该请求，不再发第 N+1 步 decode
```

所以这里说“避免多调度一步”，避免的是异步场景下的下一步重复调度，而不是当前已经在路上的那一步。

实际判断被封装在：

```python
def _needs_no_more_steps(self, request: Request) -> bool:
    return (
        request.num_output_placeholders > 0
        and request.num_computed_tokens
        + (1 + self._min_in_flight_output_tokens(request))
        - request.num_output_placeholders
        >= request.num_prompt_tokens + request.max_tokens
    )
```

源码文件：`vllm/v1/core/sched/scheduler.py`

其中 `_min_in_flight_output_tokens()` 是“即使所有 draft 都被拒绝，在途步骤也至少会产生的输出数”：

```python
return max(
    1, request.num_output_placeholder_steps * self.num_sampled_tokens_per_step
)
```

源码文件：`vllm/v1/core/sched/scheduler.py`

更直观的理解是：在 `num_output_placeholders > 0` 的判断点，`num_computed_tokens` 已经被 async schedule 乐观推进过了，里面包含了在路上的 output placeholders 对应的计算进度。因此先看：

```text
num_computed_tokens - num_output_placeholders
```

这会退回到“已确认输出对应的已计算输入位置”。对普通自回归 decode 来说，这个位置比当前已确认序列长度少 1，因为最后一个已确认 token 被 forward 后才会产生下一个 token。

所以再加 1，再加上在途步骤至少产生的输出数：

```text
+1：从已计算输入位置回到当前已确认序列长度
+_min_in_flight_output_tokens：在途步骤至少会产生的 sampled token 数
```

因此：

```text
num_computed_tokens + 1 + _min_in_flight_output_tokens
- num_output_placeholders
```

表示“即使 speculative draft token 全部被拒绝，这些在途 forward 返回后，请求至少会达到的序列长度”。如果这个长度已经达到 `num_prompt_tokens + max_tokens`，就不应该再调度下一步。

以普通自回归 decode（`num_sampled_tokens_per_step = 1`、一个在途步骤）为例，当前已确认序列长度为 `H`，上一轮已调度一个 decode：

```text
num_tokens = H
num_computed_tokens = H（已被乐观推进）
num_output_placeholders = 1
num_output_placeholder_steps = 1
```

当前这次 schedule 判断：

```text
H + 1 + 1 - 1 = H + 1
```

表示在途 forward 返回后，序列至少达到 `H + 1`。

### 5.2 Pipeline Parallel / async cadence 限制

```python
if self.current_step < request.next_decode_eligible_step:
    req_index += 1
    continue
```

源码文件：`vllm/v1/core/sched/scheduler.py`

表示这个 running 请求还没到下一次 decode 的节奏。`next_decode_eligible_step` 在 `AsyncScheduler._update_after_schedule()` 中按 `self.current_step + self.decode_stagger` 设置。

### 5.3 DP prefill balancing 暂缓 prefill chunk

```python
if defer_prefills and request.is_prefill_chunk:
    req_index += 1
    continue
```

源码文件：`vllm/v1/core/sched/scheduler.py`

这时请求仍在 `running`，只是当前 step 不推进。

### 5.4 encoder cache 传输未完成

```python
if self._ec_transfer_pending(
    request, request.num_computed_tokens - request.num_output_placeholders
):
    req_index += 1
    continue
```

源码文件：`vllm/v1/core/sched/scheduler.py`

本轮跳过，等待 ECConnector 的传输完成。

### 5.5 本轮没有可调度 token

```python
if num_new_tokens == 0:
    req_index += 1
    continue
```

源码文件：`vllm/v1/core/sched/scheduler.py`

可能原因包括 encoder budget 不足、encoder cache 不足、Mamba block 对齐后不能形成合法 chunk、multi-module MTP 的 prefill lookahead 窗口限制等。

---

## 6. running 请求如何变成 waiting：抢占

当 running 请求申请 KV block 失败时，Scheduler 会抢占某个 running 请求。

申请 block：

```python
new_blocks = self.kv_cache_manager.allocate_slots(
    request,
    num_new_tokens,
    num_lookahead_tokens=self.num_lookahead_tokens,
)
```

源码文件：`vllm/v1/core/sched/scheduler.py`

失败后选择被抢占请求。

PRIORITY 策略：

```python
preempted_req = max(
    self.running,
    key=lambda r: (r.priority, r.arrival_time),
)
```

源码文件：`vllm/v1/core/sched/scheduler.py`

非 PRIORITY 策略：

```python
preempted_req = self.running[-1]
```

源码文件：`vllm/v1/core/sched/scheduler.py`

选出后先检查它的 block 是否能立即回收：

```python
if not self._request_blocks_can_be_freed(preempted_req):
    break
```

源码文件：`vllm/v1/core/sched/scheduler.py`

如果只是 deferred free（GPU 上还有在途 step 可能写这些 block），抢占也拿不到空间，于是停止本轮抢占。

抢占处理：

```python
self._preempt_request(
    preempted_req,
    scheduled_timestamp,
    drop_stale_output=self.requires_kv_delivery,
)
```

源码文件：`vllm/v1/core/sched/scheduler.py`

`_preempt_request()` 做的事情：

```python
def _preempt_request(
    self, request: Request, timestamp: float, drop_stale_output: bool = False
) -> None:
    ...
    self._free_request_blocks(request)
    self.encoder_cache_manager.free(request)
    self._pending_encoder_input_ids.pop(request.request_id, None)
    self._inflight_prefills.discard(request)
    request.status = RequestStatus.PREEMPTED
    request.num_computed_tokens = 0
    if request.spec_token_ids:
        request.spec_token_ids = []
    request.drop_stale_output = drop_stale_output or (
        request.drop_stale_output and request.num_stale_output_tokens > 0
    )
    request.num_stale_output_tokens = request.num_in_flight_tokens
    request.num_output_placeholders = 0
    request.num_output_placeholder_steps = 0
    request.num_preemptions += 1
    self.waiting.prepend_request(request)
    self.reset_preempted_req_ids.add(request.request_id)
```

源码文件：`vllm/v1/core/sched/scheduler.py`

`drop_stale_output` 由调用场景决定：KV delivery 需要保留旧输出时由 `self.requires_kv_delivery` 决定，
reset_prefix_cache 的同 step 恢复场景也会要求丢弃。

状态迁移：

```text
self.running / RUNNING
  → block 不够，被抢占
  → self.waiting / PREEMPTED
```

注意：抢占会重置 `num_computed_tokens = 0`。后续重新调度时，会重新走 prefix cache / external KV cache 查询，尽可能复用已缓存的 KV。如果启用了 KV Connector，且已计算 KV 已被外部 KV 池保存，恢复调度时可以命中远端 KV；必要时请求会先进入 `WAITING_FOR_REMOTE_KVS` 等 Worker 加载完成，再回到 `PREEMPTED` / `WAITING` 继续进入 running。

---

## 7. 等待队列的选择逻辑

调度等待请求前，Scheduler 会选择一个队列，优先级固定为：

```python
request_queue = self.kv_holding_waiting
if not request_queue and self._pause_state == PauseState.UNPAUSED:
    request_queue = self._next_waiting_queue(take_async_kv)
```

源码文件：`vllm/v1/core/sched/scheduler.py`

即：

- 只要 `kv_holding_waiting` 非空，就优先处理它；
- 只有它为空的正常状态下，才在 `waiting` 和 `async_kv_waiting` 之间选择。

选择函数：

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

源码文件：`vllm/v1/core/sched/scheduler.py`

解释：

- 没有可用 async KV 名额时，只用 `waiting`；
- PRIORITY：比较两个队列头部请求的优先级；
- FCFS：比较两个队列头部请求的 `arrival_time`，早到者先调度。

此外还有一个“只发 load、不占 running slot”的路径：当 `len(self.running) + self.num_waiting_for_streaming_input >= self.max_num_active_reqs` 或 `token_budget <= 0` 时，本轮只允许从 `async_kv_waiting` 发起异步 KV load（且要求配置了 `max_num_inflight_kv_loads` 且状态为 `UNPAUSED`），否则直接结束等待调度。

---

## 8. 阻塞请求如何尝试恢复

在等待调度循环中，每个队头请求都会先经过：

```python
ready_to_schedule = self._handle_blocked_waiting_request(request)
if not ready_to_schedule:
    skip_request(request_queue)
    continue
```

源码文件：`vllm/v1/core/sched/scheduler.py`

`skip_request()` 会把请求放进 `self.deferred_waiting`，并按类放回对应的队列。

这段逻辑说明：

```text
阻塞请求每轮都会被检查；如果恢复条件不满足，就继续放回等待队列。
```

恢复逻辑集中在：

```python
def _handle_blocked_waiting_request(self, request: Request) -> bool:
```

源码文件：`vllm/v1/core/sched/scheduler.py`

### 8.1 远端 KV load 阻塞恢复

```python
if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
    request_id = request.request_id
    if request_id not in self.finished_recving_kv_req_ids:
        return False
    self._update_waiting_for_remote_kv(request)
    self._reserve_parked(request)
    if request.num_preemptions:
        request.status = RequestStatus.PREEMPTED
    else:
        request.status = RequestStatus.WAITING
```

源码文件：`vllm/v1/core/sched/scheduler.py`

含义：

1. Worker 还没报告 finished_recving：继续阻塞；
2. Worker 报告完成：把远端 KV 标记为可用；
3. 如果请求之前被抢占过，恢复为 `PREEMPTED`；否则恢复为 `WAITING`。

状态迁移：

```text
WAITING_FOR_REMOTE_KVS → WAITING / PREEMPTED
```

这里恢复的是 `request.status`；队列位置不一定立即搬回 `self.waiting`，仍可能从 `kv_holding_waiting` 队头继续尝试调度。

### 8.2 结构化输出 grammar 阻塞恢复

```python
elif request.status == RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR:
    struct_output_req = request.structured_output_request
    if not struct_output_req or struct_output_req.grammar is None:
        return False
    if isinstance(struct_output_req.grammar, Exception):
        self.grammar_compile_error_reqs[request.request_id] = RequestError(...)
        return False
    request.status = RequestStatus.WAITING
```

源码文件：`vllm/v1/core/sched/scheduler.py`

状态迁移：

```text
WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR → WAITING
```

grammar 编译失败不会被当成“还没准备好”，而是记录到 `grammar_compile_error_reqs`，在 `update_from_output()` 中以请求级错误结束。

### 8.3 streaming input 阻塞不会在 schedule 中自动恢复

```python
elif request.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
    assert not request.streaming_queue
    return False
```

源码文件：`vllm/v1/core/sched/scheduler.py`

它需要通过 `add_request()` 收到新的 streaming input chunk 后恢复。

状态迁移：

```text
WAITING_FOR_STREAMING_REQ --add_request 同 request_id 新输入--> WAITING
```

---

## 9. waiting 请求如何进入 running

等待请求被成功调度后，会从原队列弹出：

```python
request = request_queue.pop_request()
self.deferred_waiting.discard(request)
self.running.append(request)
```

源码文件：`vllm/v1/core/sched/scheduler.py`

随后做状态校验：

```python
if request.status not in (
    RequestStatus.WAITING,
    RequestStatus.PREEMPTED,
):
    raise RuntimeError(f"Invalid request status: {request.status}")
```

源码文件：`vllm/v1/core/sched/scheduler.py`

也就是说，无论是新请求还是被抢占后恢复的请求，都统一追加进 `scheduled_new_reqs`：

```python
scheduled_new_reqs.append(request)
```

源码文件：`vllm/v1/core/sched/scheduler.py`

代码注释说明了原因：被抢占的请求在 Worker 侧的 request state 已经被丢弃，block 也已释放，因此恢复时必须像新请求一样完整重发。当前 `SchedulerOutput` 只有 `scheduled_new_reqs` 和 `scheduled_cached_reqs` 两类请求记录，不存在单独的 resumed 记录。

最后设置为 running：

```python
request.status = RequestStatus.RUNNING
request.num_computed_tokens = num_computed_tokens
```

源码文件：`vllm/v1/core/sched/scheduler.py`

状态迁移：

```text
self.waiting / WAITING
  → schedule 成功
  → self.running / RUNNING

self.waiting / PREEMPTED
  → schedule 成功
  → self.running / RUNNING
```

两类 scheduled 列表的区别是：

```text
scheduled_new_reqs:
  本轮第一次进入调度，或从抢占中恢复。Worker 侧需要按新请求路径创建 request state 和 block table。

scheduled_running_reqs:
  已在 running 中连续推进，Worker 侧已有 request state，旧 KV block table 仍有效，本轮 blocks 可以追加。
```

两者最终都会写进 `SchedulerOutput`：前者进 `scheduled_new_reqs`，后者进 `scheduled_cached_reqs`。

---

## 10. waiting 请求如何进入阻塞队列

### 10.1 外部 KV 异步加载

如果 KV Connector 表示外部 KV 命中，并且可以异步 load：

```python
if load_kv_async:
    num_new_tokens = 0
```

源码文件：`vllm/v1/core/sched/scheduler.py`

分配 block 后，不加入 running，而是：

```python
request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
self._kv_transfer_req_ids.add(request.request_id)
request.num_computed_tokens = num_computed_tokens
self._reserve_parked(request)
skip_request(request_queue)
continue
```

源码文件：`vllm/v1/core/sched/scheduler.py`

状态迁移：

```text
WAITING
  → 远端 KV async load
  → WAITING_FOR_REMOTE_KVS
  → kv_holding_waiting
```

### 10.2 streaming input 等下一段输入

当请求是 resumable，当前输入 chunk 结束但后续输入还没到，`_handle_stopped_request()` 会：

```python
request.status = RequestStatus.WAITING_FOR_STREAMING_REQ
self.num_waiting_for_streaming_input += 1
```

源码文件：`vllm/v1/core/sched/scheduler.py`

随后 `update_from_output()` 通过 `continuing_reqs` 调 `_enqueue_waiting_request()` 重新入队。由于这类请求 `num_computed_tokens > 0`，会进入 `kv_holding_waiting`。

状态迁移：

```text
RUNNING
  → 当前 chunk 结束
  → WAITING_FOR_STREAMING_REQ
  → kv_holding_waiting
```

### 10.3 结构化输出 grammar 等待

结构化输出 grammar 未准备好时，请求状态会是：

```text
WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
```

这类请求没有 KV block，通过 `_enqueue_waiting_request()` 进入 `self.waiting`，同时记入 `self.deferred_waiting`。

源码文件：`vllm/v1/core/sched/scheduler.py`

---

## 11. 请求结束后如何从队列中移除

### 11.1 正常生成结束

在 `update_from_output()` 中，如果请求 stop：

```python
finished = self._handle_stopped_request(request)
if finished:
    kv_transfer_params, ec_transfer_params = self._free_request(request)
```

源码文件：`vllm/v1/core/sched/scheduler.py`

`_handle_stopped_request()` 返回 `True` 表示整个请求真的结束；返回 `False` 表示这只是 resumable / streaming 请求的一个 turn 结束，已经准备了下一段输入或转入 `WAITING_FOR_STREAMING_REQ`。只有真正结束时，才会通知 KV / EC connector、释放 encoder cache、记录 finished id，并释放或延迟释放 KV blocks。

之后从 running 中批量删除：

```python
if stopped_running_reqs:
    self.running = remove_all(self.running, stopped_running_reqs)
```

源码文件：`vllm/v1/core/sched/scheduler.py`

如果是 preempted / waiting 中停止，会从所有等待队列中删除：

```python
self.waiting.remove_requests(stopped_preempted_reqs)
self.kv_holding_waiting.remove_requests(stopped_preempted_reqs)
self.async_kv_waiting.remove_requests(stopped_preempted_reqs)
self.deferred_waiting.difference_update(stopped_preempted_reqs)
```

源码文件：`vllm/v1/core/sched/scheduler.py`

### 11.2 外部 abort

外部取消请求时调用：

```python
def finish_requests(
    self, request_ids: str | Iterable[str] | None, finished_status: RequestStatus
) -> list[Request]:
```

源码文件：`vllm/v1/core/sched/scheduler.py`

它会分别从 running 和等待队列中移除：

```python
self.running = remove_all(self.running, running_requests_to_remove)
self.waiting.remove_requests(waiting_requests_to_remove)
self.kv_holding_waiting.remove_requests(waiting_requests_to_remove)
self.async_kv_waiting.remove_requests(waiting_requests_to_remove)
self.deferred_waiting.difference_update(waiting_requests_to_remove)
```

源码文件：`vllm/v1/core/sched/scheduler.py`

然后设置 finished 状态并调用 `_free_request()`。如果请求正在 `WAITING_FOR_REMOTE_KVS`，会根据延迟 load 与是否已经 finished_recving 决定是否延迟释放 block：

```python
if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
    delay_free_blocks = (
        self.deferred_loads.pop(request.request_id, None) is None
        and request.request_id not in self.finished_recving_kv_req_ids
    )
...
self._free_request(request, delay_free_blocks=delay_free_blocks)
```

源码文件：`vllm/v1/core/sched/scheduler.py`

被延迟释放的请求会记入 `self._aborted_kv_loads`。

---

## 12. 为什么 finished 请求可能还在 self.requests 里

`_free_request()` 的关键逻辑：

```python
connector_delay_free_blocks, kv_xfer_params = self._connector_finished(request)
...
if self.ec_connector is not None:
    ec_delay_free, ec_xfer_params = self.ec_connector.request_finished(request)
    connector_delay_free_blocks |= ec_delay_free
...
delay_free_blocks |= connector_delay_free_blocks
if not delay_free_blocks:
    self._free_blocks(request)
```

源码文件：`vllm/v1/core/sched/scheduler.py`

如果 KV / EC connector 需要异步发送或保存缓存，`delay_free_blocks=True`，则不会立即调用 `_free_blocks()`。

`_free_blocks()` 才会真正删除：

```python
del self.requests[request.request_id]
```

源码文件：`vllm/v1/core/sched/scheduler.py`

所以：

```text
finished 但等待 connector 清理的请求：
  不在 running / waiting / kv_holding_waiting / async_kv_waiting 中
  但还在 self.requests 中
```

这解释了为什么 `self.requests` 不能简单等同于 unfinished requests。

Scheduler 也专门用这个差异判断是否还有 finished 请求需要处理：

```python
if self.connector is None:
    return False
num_running, num_waiting = self.get_request_counts()
return len(self.requests) > (num_running + num_waiting)
```

源码文件：`vllm/v1/core/sched/scheduler.py`

`has_finished_requests()` 还包含 `self.finished_req_ids` 非空的情况，用于把 finished id 通知给 Worker。

---

## 13. 对外统计接口如何回答数量

### 13.1 `get_request_counts()`

```python
def get_request_counts(self) -> tuple[int, int]:
    return len(self.running), (
        len(self.waiting)
        + len(self.kv_holding_waiting)
        + len(self.async_kv_waiting)
    )
```

源码文件：`vllm/v1/core/sched/scheduler.py`

返回：

```text
running 数量 = len(self.running)
waiting 数量 = len(self.waiting) + len(self.kv_holding_waiting) + len(self.async_kv_waiting)
```

注意：这里的 waiting 数量包含阻塞 / 跳过请求，也不扣除等待 streaming input 的 session。

### 13.2 `get_num_unfinished_requests()`

```python
def get_num_unfinished_requests(self) -> int:
```

源码文件：`vllm/v1/core/sched/scheduler.py`

核心逻辑：

```python
if self._pause_state == PauseState.PAUSED_ALL:
    return 0
num_running, num_waiting = self.get_request_counts()
if self._pause_state == PauseState.PAUSED_NEW:
    # 只有持有 KV block 的请求还会被推进
    num_waiting = len(self.kv_holding_waiting)
num_waiting -= self.num_waiting_for_streaming_input
return num_waiting + num_running
```

源码文件：`vllm/v1/core/sched/scheduler.py`

这里有一个重要细节：

```text
WAITING_FOR_STREAMING_REQ 的请求会被减掉。
```

因为这类请求在等用户继续输入，不是 Scheduler 当前能够推进的计算任务。

`PAUSED_NEW` 下则只把 `kv_holding_waiting` 计入 unfinished：普通等待请求仍然排在队列里，但 Scheduler 不会接纳它们。

---

## 14. 容易疑惑的点

### 14.1 `deferred_waiting` 是不是都阻塞？

不是。

真正阻塞要看 status 是否属于：

```python
WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
WAITING_FOR_REMOTE_KVS
WAITING_FOR_STREAMING_REQ
```

`deferred_waiting` 还可能包含普通 `WAITING` 或 `PREEMPTED`，只是本轮因为 LoRA、KV 查询、encoder cache、stale output 等约束被跳过。

### 14.2 `running` 里的请求本轮一定会执行吗？

不一定。

它可能因为：

- PP/async cadence；
- prefill balancing；
- encoder budget / encoder cache；
- ECConnector 传输未完成；
- Mamba block 对齐；
- 已达到 max tokens；

在本轮被跳过，但仍留在 `running`。

### 14.3 `requests` 里的请求一定还没结束吗？

不一定。

如果 KV Connector 还有异步发送/清理，finished 请求也可能暂时留在 `self.requests`。

### 14.4 `waiting` 和 `PREEMPTED` 是什么关系？

`PREEMPTED` 请求通常在 `waiting` 队列中；如果它仍持有 block（例如 KV 传输失败后尚未回收），则可能在 `kv_holding_waiting` 中。

它表示这个请求之前运行过，但被抢占后回到等待队列，等待重新调度。

### 14.5 为什么 streaming request 要从 unfinished 计数里减掉？

因为它当前没有可执行的输入，Scheduler 无法推进它。它更像是在等外部用户输入，而不是等 GPU 资源。

---

## 15. 总结

Scheduler 回答“当前有哪些请求在等待、运行、阻塞”依赖以下映射：

```text
运行中：
  self.running

正常等待：
  self.waiting

持有 KV block 的等待：
  self.kv_holding_waiting

可异步加载 KV 的等待：
  self.async_kv_waiting

本轮被跳过或阻塞：
  self.deferred_waiting

请求全集：
  self.requests

真正阻塞：
  request in self.deferred_waiting
  and request.status in {
      WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR,
      WAITING_FOR_REMOTE_KVS,
      WAITING_FOR_STREAMING_REQ,
  }
```

请求状态的主要迁移是：

```text
新请求：
  add_request → waiting → running → finished/free

抢占请求：
  running → PREEMPTED → waiting → running

远端 KV 异步加载：
  waiting → WAITING_FOR_REMOTE_KVS → kv_holding_waiting → waiting/running

结构化输出等待：
  WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR → waiting → WAITING → running

streaming input：
  running → WAITING_FOR_STREAMING_REQ → kv_holding_waiting → 收到新输入 → waiting
```

因此，Scheduler 的请求状态管理不是简单的一个状态机，而是：

```text
队列位置 + Request.status + connector/streaming/grammar 等外部条件
```

共同决定当前请求属于等待、运行、阻塞还是待清理。
