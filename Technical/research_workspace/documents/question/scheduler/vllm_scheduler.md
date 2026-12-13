# vLLM V1 Scheduler 逻辑梳理

源码文件：`vllm/v1/core/sched/scheduler.py`

本文按“由浅入深”的方式梳理 `Scheduler` 的职责、核心状态、主调度循环、输出回收、KV Connector、Encoder Cache、Spec Decode 等逻辑。

---

## 1. Scheduler 是什么

`Scheduler` 是 vLLM V1 EngineCore 里的调度中心。它不直接执行模型 forward，而是决定每一步应该让哪些请求进入模型、每个请求本步计算多少 token、要分配哪些 KV Cache block、要携带哪些辅助元数据。

它主要回答这些问题：

1. 当前有哪些请求在等待、运行、阻塞？
2. 本轮最多能调度多少 token？
3. 哪些 running 请求继续 decode / prefill？
4. 哪些 waiting 请求可以进入运行态？
5. prefix cache / 外部 KV cache 命中了多少 token？
6. KV Cache block 是否够用，不够时是否需要抢占？
7. 多模态 encoder 输入、结构化输出、投机解码等附加能力如何同步调度？
8. Worker 执行完后，如何更新请求状态、释放 block、返回输出？

核心类入口：

```python
class Scheduler(SchedulerInterface):
```

源码文件：`vllm/v1/core/sched/scheduler.py`

---

## 2. Scheduler 的核心队列和状态

Scheduler 内部最重要的是三类请求容器。

### 2.1 `self.requests`

```python
self.requests: dict[str, Request] = {}
```

保存所有还没有彻底释放的请求，key 是 `request_id`。

注意：请求即使已经从 `running` / `waiting` 队列移除，也可能因为 KV Connector 还有异步发送/接收没完成，暂时仍然留在 `self.requests` 中。


### 2.2 `self.waiting`

```python
self.waiting = create_request_queue(self.policy, tally)
```

正常等待调度的请求队列。

新请求通过 `add_request()` → `_enqueue_waiting_request()` 进入这里，除非它持有 KV
blocks，或可能发起 async KV load。


### 2.3 `self.kv_holding_waiting` / `self.async_kv_waiting`

```python
self.kv_holding_waiting = create_request_queue(self.policy, tally)
self.async_kv_waiting = create_request_queue(self.policy, tally)
```

两个专门队列：

- `kv_holding_waiting`：仍持有 KV blocks 的请求，永远优先于 `waiting` 被扫描；
- `async_kv_waiting`：可能发起 async KV load 的请求，单独排队，避免限流时阻塞本地请求。

本轮被跳过的请求不建常驻队列，而是记在 `self.deferred_waiting`（`set[Request]`），
并在本轮末尾按原队列重新 `prepend` 回去。常见原因是：

- 等结构化输出 grammar 初始化完成；
- 等远端 KV load 完成；
- 等 streaming input 的下一段输入；
- LoRA 数量限制；
- KV Connector 暂时无法确定命中数；
- EC / Encoder cache 暂时不可用。


### 2.4 `self.running`

```python
self.running: list[Request] = []
```

已经进入模型执行流、后续可继续调度的请求列表。


### 2.5 调度策略

Scheduler 支持不同 policy：

```python
self.policy = SchedulingPolicy(self.scheduler_config.policy)
```

常见为：

- `FCFS`：先到先服务；
- `PRIORITY`：按优先级排序。


---

## 3. 初始化逻辑

`__init__()` 做的事情很多，可以分成几组。

### 3.1 读取配置

主要配置包括：

```python
self.scheduler_config = vllm_config.scheduler_config
self.cache_config = vllm_config.cache_config
self.lora_config = vllm_config.lora_config
self.kv_cache_config = kv_cache_config
self.parallel_config = vllm_config.parallel_config
```


其中最核心的调度限制是：

```python
self.max_num_running_reqs = self.scheduler_config.max_num_seqs
self.max_num_active_reqs = (
    self.scheduler_config.max_num_active_seqs
    if self.scheduler_config.max_num_active_seqs is not None
    else self.max_num_running_reqs
)
self.max_num_scheduled_tokens = ...
self.max_model_len = vllm_config.model_config.max_model_len
```

含义：

- `max_num_running_reqs`：model runner 的请求槽位数；
- `max_num_active_reqs`：允许进入 RUNNING 的请求数，单独于 runner 槽位；
- `max_num_scheduled_tokens`：单步最多调度 token 数，未配置时回退到
  `max_num_batched_tokens`；
- `max_model_len`：模型最大上下文长度。


### 3.2 创建 KV Connector

如果配置了 `kv_transfer_config`，Scheduler 会创建一个 Scheduler 侧的 KV Connector：

```python
self.connector = KVConnectorFactory.create_connector(
    config=self.vllm_config,
    role=KVConnectorRole.SCHEDULER,
    kv_cache_config=self.kv_cache_config,
)
```


它负责和外部 KV Cache / P-D disaggregation / offloading 交互。

Scheduler 侧主要调用：

- `connector.get_num_new_matched_tokens()`：查询外部 KV 命中；
- `connector.update_state_after_alloc()`：分配 block 后更新 connector 状态；
- `connector.build_connector_meta()`：构造给 Worker 的 KV 传输元数据；
- `connector.request_finished()`：请求结束时决定是否保存/发送 KV。

### 3.3 创建 KVCacheManager

Scheduler 自己不直接管理 block 细节，而是交给 `KVCacheManager`：

```python
self.kv_cache_manager = KVCacheManager(...)
```


它负责：

- prefix cache 查询；
- block 分配；
- block 释放；
- block cache / evict；
- common prefix 计算；
- KV cache events。

### 3.4 Encoder Cache

多模态或 encoder-decoder 模型会使用 encoder cache：

```python
manager_cls_obj = vllm_config.ec_manager_config.get_encoder_cache_manager_obj()
if manager_cls_obj is None:
    manager_cls_obj = (
        EncoderDecoderCacheManager
        if self.is_encoder_decoder
        else EncoderCacheManager
    )
self.encoder_cache_manager = manager_cls_obj.create_manager(
    cache_size=encoder_cache_size, vllm_config=vllm_config
)
```


它用于缓存 image/audio 等 encoder 输出，避免重复编码。

### 3.5 Spec Decode 状态

投机解码相关字段：

```python
self.num_spec_tokens = vllm_config.num_scheduled_spec_tokens
self.num_lookahead_tokens = vllm_config.num_lookahead_tokens
self.num_prefill_lookahead = vllm_config.num_prefill_lookahead_tokens
self.can_skip_drafts = self.num_lookahead_tokens > 0
self.dynamic_sd_lookup: list[int] | None = None
```


这些都来自 `VllmConfig` 的属性，由 speculative config 推导：

- `num_spec_tokens`：speculator 请求、target 能验证的 draft 数；
- `num_lookahead_tokens`：target query 范围之外、为 drafter 预留的 KV 槽位；
- `num_prefill_lookahead`：prefill 中 drafter 会提前读取的 token 数，用于
  prefill chunk 边界、encoder scheduling 偏移和 cache 释放；
- `can_skip_drafts`：只有自带 forward 的 drafter 才需要预留 lookahead，也才有
  跳过 drafting 的余地。

配置了 `num_speculative_tokens_per_batch_size` 时，`dynamic_sd_lookup` 会通过
`build_dynamic_sd_schedule_lookup()` 按 batch size 选择下一轮的 spec token 数。

---

## 4. 最核心方法：`schedule()` 总览

`schedule()` 是整个文件最关键的函数。

源码入口：`scheduler.py`

它每调用一次，就生成一个 `SchedulerOutput`，交给 ModelRunner 执行。

简化流程如下：

```text
schedule()
  │
  ├─ 初始化本轮预算 token_budget / input_budget / draft_slots
  ├─ 调度 running 请求
  │    ├─ 计算本轮要处理多少 token
  │    ├─ 处理 encoder input
  │    ├─ 分配 KV block
  │    ├─ 不够 block 时抢占其他请求
  │    └─ 记录本轮调度信息
  │
  ├─ 调度 waiting 请求
  │    ├─ 查询本地 prefix cache
  │    ├─ 查询外部 KV cache
  │    ├─ 计算还需要 prefill 的 token
  │    ├─ 分配 KV block
  │    ├─ 可能进入 WAITING_FOR_REMOTE_KVS
  │    └─ 加入 running
  │
  ├─ 组装 SchedulerOutput
  ├─ 构建 KVConnector / ECConnector metadata
  ├─ 更新调度后状态
  └─ 返回 SchedulerOutput
```

---

## 5. `schedule()` 的本轮预算

每轮调度开始时：

```python
token_budget = self.max_num_scheduled_tokens
```

同一轮还会初始化输入预算：

```python
spec = self.vllm_config.speculative_config
draft_slots = spec.max_num_new_slots_for_drafting if spec is not None else 0
input_budget = self.scheduler_config.max_num_batched_tokens
```


如果 Scheduler 被整体 pause：

```python
if self._pause_state == PauseState.PAUSED_ALL:
    token_budget = 0
if self.pp_microbatch_cap is not None and token_budget > 0:
    token_budget = self.pp_microbatch_cap.apply(token_budget)
```


所以本轮能调度多少 token，首先受 `max_num_scheduled_tokens` 限制；同时
模型输入总量还受 `input_budget` 限制，每个已调度请求会扣除
`num_new_tokens + draft_slots`。单个请求的计算 token 上限至少要取：

```text
min(token_budget, input_budget - draft_slots)
```

另外还有 encoder budget：

```python
encoder_compute_budget = self.max_num_encoder_input_tokens
```


这表示本轮最多能处理多少 encoder input token / embed。

---

## 6. 第一阶段：调度 RUNNING 请求

Scheduler 会优先处理已经 running 的请求。

入口：

```python
while req_index < len(self.running) and token_budget > 0:
```


### 6.1 为什么先处理 running 请求

running 请求通常已经占用了 KV block。如果不继续推进它们，可能导致：

- decode 延迟变大；
- 已占用 block 长时间不释放；
- batch 中已有请求无法继续生成。

所以 Scheduler 先给 running 请求分配本轮 token 预算。

### 6.2 计算 running 请求本轮要处理的 token 数

核心公式：

```python
num_new_tokens = (
    request.num_tokens_with_spec
    + request.num_output_placeholders
    - request.num_computed_tokens
)
```


含义：

- `num_tokens_with_spec`：prompt + output + speculative tokens；
- `num_output_placeholders`：异步调度 / PP 场景中预留但还没返回的输出 token；
- `num_computed_tokens`：Scheduler 认为该请求已经安排 / 计算到的 token 位置；async / PP 下可能先于 Worker 真实返回。

差值就是本轮还需要补算的 token。当前源码还用 `num_in_flight_tokens` 记录这条乐观进度中尚未由 `update_from_output()` 回收的 token 数，但它不直接参与这个公式。

然后会受四个限制：

1. `long_prefill_token_threshold` 限制长 prefill chunk；
2. `token_budget` 限制本轮总 token；
3. `input_budget - draft_slots` 为 speculative drafter 预留输入位置；
4. `max_model_len` 限制上下文长度。


### 6.3 Encoder input 调度

如果请求有 encoder input：

```python
if request.has_encoder_inputs:
    ... = self._try_schedule_encoder_inputs(...)
```


这会决定本轮需要处理哪些多模态输入，以及是否需要缩短 `num_new_tokens`。

### 6.4 Mamba block 对齐

如果模型含 Mamba 层，并且 `self.need_mamba_block_aligned_split` 为真
（Mamba 层 + 开启 prefix caching），会执行：

```python
num_new_tokens = self._mamba_block_aligned_split(request, num_new_tokens)
```


目的是让 Mamba state 的 cache chunk 尽量按 block 边界对齐。

### 6.5 分配 KV block

running 请求本轮调度前，需要为新增 token 分配 KV block：

```python
new_blocks = self.kv_cache_manager.allocate_slots(
    request,
    num_new_tokens,
    num_lookahead_tokens=self.num_lookahead_tokens,
)
```


如果分配成功，该请求可以被调度。

如果失败，就进入抢占逻辑。

### 6.6 KV block 不够时抢占

当 `allocate_slots()` 返回 `None`，说明 KV Cache 空间不足。

如果是 PRIORITY 策略：

```python
preempted_req = max(self.running, key=lambda r: (r.priority, r.arrival_time))
```


会选择优先级最低的 running 请求抢占。

如果不是 PRIORITY：

```python
preempted_req = self.running.pop()
```


通常就是 running 队尾请求。

抢占调用：

```python
self._preempt_request(preempted_req, scheduled_timestamp)
```


被抢占的请求会：

- 释放 KV blocks；
- 释放 encoder cache；
- 状态改成 `PREEMPTED`；
- `num_computed_tokens` 重置为 0；
- 清空 `spec_token_ids`；
- 把在途输出记为 stale（`num_stale_output_tokens = num_in_flight_tokens`），
  并清零 `num_output_placeholders` / `num_output_placeholder_steps`；
- `num_preemptions` 加 1；
- 放回 waiting 队列头部。


### 6.7 running 请求调度成功后的记录

成功后会记录：

```python
scheduled_running_reqs.append(request)
req_to_new_blocks[request_id] = new_blocks
num_scheduled_tokens[request_id] = num_new_tokens
token_budget -= num_new_tokens
```


这些信息之后会被打包到 `SchedulerOutput`。

---

## 7. 第二阶段：调度 WAITING 请求

只有在本轮没有发生抢占，并且 Scheduler 没有 `PAUSED_ALL` 时，才会调度 waiting 请求：

```python
if not preempted_reqs and self._pause_state != PauseState.PAUSED_ALL:
```


### 7.1 从哪个 waiting 队列取请求

候选队列有三类：

- `kv_holding_waiting`：仍持有 KV blocks 的请求，始终最先被取；
- `async_kv_waiting`：可能发起 async KV load 的请求；
- `waiting`：其余正常等待的请求。

普通入队请求的选择逻辑在：

```python
request_queue = self._next_waiting_queue(take_async_kv)
```


FCFS 下比较两个队列头部请求的 `arrival_time`；PRIORITY 下用 `Request.__lt__`
（优先级、到达时间、request id）比较。若 running 槽位或 token budget 已耗尽，
则只允许继续启动 async KV load，此时扫描的是 `async_kv_waiting`。

### 7.2 阻塞状态提升

waiting 请求可能处于阻塞状态：

```python
WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
WAITING_FOR_REMOTE_KVS
WAITING_FOR_STREAMING_REQ
```

判断逻辑：`_handle_blocked_waiting_request()`

如果是阻塞状态，会尝试提升：

```python
ready_to_schedule = self._handle_blocked_waiting_request(request)
```


比如远端 KV load 完成后，`WAITING_FOR_REMOTE_KVS` 可以恢复成 `WAITING` 或 `PREEMPTED`。这也覆盖被抢占请求的恢复：PREEMPTED 请求重新调度时会重新查本地 prefix cache 和外部 KV Connector；如果已计算 KV 已在远端 KV 池中，Scheduler 可以先触发 async load，等 Worker 加载完成后再继续进入 running。

blocked 状态恢复后，Scheduler 还会检查 stale output：

```python
if request.num_stale_output_tokens and not request.drop_stale_output:
    skip_request(request_queue)
    continue
```

`skip_request()` 会把请求记进 `deferred_waiting`，并在本轮结束时按原队列重新
`prepend`。这是为了等待仍可交付的旧输出帧排空，避免请求恢复后对同一位置重新采样。

### 7.3 LoRA 限制

如果启用了 LoRA，一轮调度里不能超过 `max_loras`：

```python
if len(scheduled_loras) == self.lora_config.max_loras
```


超过则暂时跳过该请求。

---

## 8. WAITING 请求的 prefix cache / KV cache 命中逻辑

waiting 请求第一次被调度时，`request.num_computed_tokens == 0`。

这时 Scheduler 会先查本地 prefix cache。

### 8.1 本地 prefix cache

普通路径：

```python
(
    new_computed_blocks,
    num_new_local_computed_tokens,
    shared_prefix_boundary,
    hit_diverged,
) = self._get_local_prefix_cache_hit(request)
```


含义：

- `new_computed_blocks`：本地已经缓存命中的 block；
- `num_new_local_computed_tokens`：本地命中的 token 数；
- `shared_prefix_boundary`：稀疏 KV group 需要保留的共享前缀边界；普通模型通常为 0；
- `hit_diverged`：connector 允许分组不一致命中时，本地命中是否深于各组一致的边界；
  普通路径为 `False`。

`_get_local_prefix_cache_hit()` 对普通模型调用
`self.kv_cache_manager.get_computed_blocks(request)`；connector 支持 divergent
local hybrid hit 时改用 `get_computed_blocks_for_connector()`。Hybrid + Mamba 的
分组命中在 KVCacheManager 内部按 group 处理。


### 8.2 外部 KV Connector 命中

如果配置了 KV Connector，还会查外部 KV cache：

```python
partial_tail = num_new_local_computed_tokens % self.block_size
block_aligned_local = num_new_local_computed_tokens - partial_tail
ext_tokens, load_kv_async = self.connector.get_num_new_matched_tokens(
    request, block_aligned_local
)
```


这里把本地命中的 block 对齐长度传给 connector，connector 只需要返回“外部额外可用”
的 token 数；本地不足一个 block 的尾部不会掩盖更长的远端命中。

例如：

```text
prompt 总长度 = 10000
本地 prefix cache 命中 = 3000
外部 KVPool 中该请求可加载的前缀 = 8000
connector 返回“超出本地已计算部分”的新增命中 = 5000
```

最终：

```python
num_computed_tokens = (
    num_new_local_computed_tokens + num_external_computed_tokens
)
```


### 8.3 外部 KV 查询失败时跳过

如果 connector 返回 `ext_tokens is None`，说明暂时无法确定命中数：

```python
if ext_tokens is None:
    skip_request(request_queue)
    continue
```


请求会被记入 `deferred_waiting` 并放回原队列，等待后续再试。

---

## 9. WAITING 请求的 token 计算逻辑

如果不是异步 KV load，waiting 请求需要计算的 token 数是：

```python
request_token_budget = min(token_budget, input_budget - draft_slots)
num_new_tokens = request.num_tokens - num_computed_tokens
```


这里的 `request.num_tokens` 不只是 prompt token，也可能包含 resumed request 的 output token。

然后受以下限制：

1. `long_prefill_token_threshold`；
2. `enable_chunked_prefill`；
3. `token_budget`；
4. encoder input budget；
5. Mamba block 对齐。

此外，新进入 decode 的请求还会被 pad 到 `1 + num_spec_tokens`，以保持固定的
spec decode 图形；对应的 `scheduled_spec_decode_tokens` 会填入 `-1` 作为
draft slot 占位（`pad_spec_decode`）。

### 9.1 chunked prefill 开关

如果没有启用 chunked prefill，并且当前 prompt 剩余 token 超过本轮
`request_token_budget`：

```python
if (
    not self.scheduler_config.enable_chunked_prefill
    and num_new_tokens > request_token_budget
    and not self.is_mm_encoder_only
):
    break
```


这意味着：如果一个请求无法完整 prefill，就先不调度后续 waiting 请求。

如果启用了 chunked prefill，则可以只调度一部分：

```python
num_new_tokens = min(num_new_tokens, request_token_budget)
```


### 9.2 异步 KV load

如果 connector 告诉 Scheduler 可以异步加载远端 KV：

```python
if load_kv_async:
    num_new_tokens = 0
```


这表示本轮不做模型计算，只分配 block 并发起远端 KV load。

之后请求状态变为：

```python
request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
```


随后请求被 skip 出本轮扫描，等 KV 到齐后再恢复：

```python
skip_request(request_queue)
```

held KV blocks 的请求会在本轮结束时进入 `kv_holding_waiting`，普通请求回到
`waiting` 或 `async_kv_waiting`。


---

## 10. WAITING 请求的 block 分配

waiting 请求分配 block 的调用更复杂：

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
    skip_zeroing_group_ids=(...),
    num_encoder_tokens=num_encoder_tokens,
    full_sequence_must_fit=self.scheduler_reserve_full_isl,
    reserved_blocks=reserved_blocks,
    has_scheduled_reqs=bool(self.running),
)
```


这些参数的含义：

- `num_tokens_past_hit`：本轮命中范围之外、要实际计算的 token 数；
- `num_new_computed_tokens`：本地 prefix cache 命中的 token 数；
- `new_computed_blocks`：本地命中的 block；
- `num_external_computed_tokens`：外部 KV 命中的 token 数；
- `delay_cache_blocks`：异步 KV load 时，先分配但暂不正式 cache；
- `skip_zeroing_group_ids`：async load 已写入的 group，无需再清零；
- `num_encoder_tokens`：encoder-decoder cross-attention 需要的 block；
- `reserved_blocks`：异步 load 场景下，为其它 in-flight prefill 保留的 block。

如果分配失败，则当前 waiting 调度停止。


---

## 11. Connector 在分配后的更新

分配 block 成功后，如果有 KV Connector：

```python
self.connector.update_state_after_alloc(
    request,
    self.kv_cache_manager.get_blocks(request_id),
    num_external_computed_tokens,
)
```


这一步非常关键。

对于外部 KVPool 场景，它告诉 connector：

1. 这个请求本地分配到了哪些 block；
2. 有多少 token 需要从外部 KV cache load；
3. connector 后续可以在 `build_connector_meta()` 里生成 load 元数据。

---

## 12. waiting 请求进入 running

如果不是异步 KV load，分配成功后会把请求放进 running，并记录到 `scheduled_new_reqs`：

```python
request = request_queue.pop_request()
self.deferred_waiting.discard(request)
self.running.append(request)
scheduled_new_reqs.append(request)
```


new 与 resumed 请求都走同一个列表：被抢占请求的 block 已释放、worker 侧状态已丢弃，
所以恢复时按新请求重新下发完整数据，而不是只发增量。


最后更新：

```python
request.status = RequestStatus.RUNNING
request.num_computed_tokens = num_computed_tokens
```

同一次成功调度还会扣除本轮两个全局预算：

```python
token_budget -= num_new_tokens
input_budget -= num_new_tokens + draft_slots
```


注意这里先把 prefix cache / external cache 命中的 token 记到 `num_computed_tokens`，后续 `_update_after_schedule()` 会再加上本轮实际调度的 token 数。

---

## 13. SchedulerOutput 是什么

`schedule()` 最终会构建 `SchedulerOutput`：

```python
scheduler_output = SchedulerOutput(...)
```


里面包含：

- `scheduled_new_reqs`：本轮进入模型的请求，含 resumed 请求；
- `scheduled_cached_reqs`：已经在 running batch 中、继续推进的请求；
- `num_scheduled_tokens`：每个请求本轮调度 token 数；
- `total_num_scheduled_tokens`：本轮总 token 数；
- `scheduled_spec_decode_tokens`：本轮投机解码 token；
- `scheduled_encoder_inputs`：本轮 encoder 输入；
- `encoder_input_updates`：encoder 输入 payload 的请求级更新；
- `preempted_req_ids`：本轮被抢占的请求；
- `finished_req_ids`：上轮到本轮之间完成的请求；
- `kv_connector_metadata`：KV Connector 元数据；
- `ec_connector_metadata`：Encoder Cache Connector 元数据；
- `new_block_ids_to_zero`：需要清零的新 KV block；
- `kv_cache_block_copies`：本轮需要执行的 KV cache block copy；
- `has_sync_kv_loads` / `has_pending_kv_transfers`：本轮是否有同步 / 在途 KV 传输；
- `num_spec_tokens_to_schedule`：动态 spec decode 下本轮建议的 spec token 数；
- `skip_drafts`：本轮没有请求能用上后续 draft，drafter 可跳过 proposal。

---

## 14. cached request 数据构造

对于已经在 running batch 里的请求，Scheduler 构造 `CachedRequestData`：

```python
cached_reqs_data = self._make_cached_request_data(...)
```


入口：`scheduler.py`

它会输出：

- `req_ids`：本轮继续执行的请求 ID；
- `new_token_ids`：PP 场景下需要传回的 token；
- `new_block_ids`：本轮新增 block；
- `num_computed_tokens`：调度前已计算 token 数；
- `num_output_tokens`：已有输出 token 数，包含 `num_output_placeholders`。

PP 场景下，`new_token_ids` 只包含本轮非 spec 的已调度 token：

```python
num_tokens = num_scheduled_tokens[req_id] - len(
    spec_decode_tokens.get(req_id, ())
)
token_ids = req.all_token_ids[
    req.num_computed_tokens : req.num_computed_tokens + num_tokens
]
```


`num_output_tokens` 把在途 placeholder 也算进去：

```python
num_output_tokens.append(
    req.num_output_tokens + req.num_output_placeholders
)
```


除 PP 外，ModelRunner 自己缓存 sampled token，不需要 Scheduler 回传完整 token ids。
resumed 请求按新请求重新下发完整数据，因此不会出现在 `scheduled_cached_reqs` 里。

---

## 15. 调度后状态更新 `_update_after_schedule()`

`schedule()` 构造完输出后，会调用：

```python
self._update_after_schedule(scheduler_output)
```


入口：`scheduler.py`

核心逻辑：

```python
request.num_computed_tokens += num_scheduled_token
request.num_in_flight_tokens += num_scheduled_token
```


也就是说：

1. `SchedulerOutput` 里保留的是调度前状态和本轮调度量；
2. Scheduler 内部状态会立刻向前推进；
3. 如果后续 Worker 输出发现投机 token 被拒绝，再在 `update_from_output()` 里回退。

同时更新：

```python
request.is_prefill_chunk = request.num_computed_tokens < (
    request.num_tokens + request.num_output_placeholders
)
```


如果请求已经不再是 prefill chunk，就从 `_inflight_prefills` 移除。

最后清空 `finished_req_ids`：

```python
self.finished_req_ids = set()
```


注意：不能直接 clear 老 set，因为 `SchedulerOutput` 还引用着旧的 finished set。

---

## 16. Worker 输出回收：`update_from_output()`

`schedule()` 只负责“发任务”，`update_from_output()` 负责“收结果”。

入口：`scheduler.py`

输入：

```python
scheduler_output: SchedulerOutput
model_runner_output: ModelRunnerOutput
```

返回：

```python
dict[int, EngineCoreOutputs]
```

key 是 client index，value 是该 client 本轮要收到的输出。

整体流程：

```text
update_from_output()
  │
  ├─ 处理 deferred free
  ├─ 处理 KV load 失败 block
  ├─ 遍历本轮调度的 req_id
  │    ├─ 回收 num_in_flight_tokens
  │    ├─ 取 sampled token
  │    ├─ 处理 spec decode 接受/拒绝
  │    ├─ 释放已用 encoder input
  │    ├─ append 输出 token
  │    ├─ 检查 stop 条件
  │    ├─ 处理 structured output grammar（必要时先 trim reasoning token）
  │    ├─ 请求结束则 free request，并返回 KV / EC transfer params
  │    └─ 构造 EngineCoreOutput
  │
  ├─ 从 running / waiting 移除已停止请求
  ├─ 更新 KV Connector 完成状态
  ├─ 发布 KV cache events
  ├─ 附加 stats
  └─ 返回 EngineCoreOutputs
```

---

## 17. sampled token 处理

每个本轮调度的请求都会从 `model_runner_output` 里取生成 token：

```python
req_index = model_runner_output.req_id_to_index[req_id]
generated_token_ids = sampled_token_ids[req_index] if sampled_token_ids else []
```


对于 prefill chunk，通常没有 sampled token；对于 decode，则会返回新生成 token。

### 17.1 append 输出并检查 stop

```python
new_token_ids, stopped = self._update_request_with_output(
    request, new_token_ids, is_stale=output_is_stale
)
```


内部逻辑是逐 token append 并检查 stop：

```python
for num_new, output_token_id in enumerate(new_token_ids, 1):
    request.append_output_token_ids(output_token_id)
    stopped = check_stop(request, self.max_model_len)
    if stopped:
        del new_token_ids[num_new:]
        break
```


如果遇到 stop，会裁剪多余 token，并把 `num_computed_tokens` 回退到最后一个保留
token 之后；stale 输出不做这次回退。


---

## 18. 投机解码 Spec Decode 逻辑

### 18.1 调度阶段

running 请求如果带有 `request.spec_token_ids`，会先计算本轮可调度的 spec token 数，必要时裁剪后再记录：

```python
num_scheduled_spec_tokens = (
    num_new_tokens
    + request.num_computed_tokens
    - request.num_tokens
    - request.num_output_placeholders
)
if num_scheduled_spec_tokens > 0:
    spec_token_ids = request.spec_token_ids
    if len(spec_token_ids) > num_scheduled_spec_tokens:
        spec_token_ids = spec_token_ids[:num_scheduled_spec_tokens]
    scheduled_spec_decode_tokens[request.request_id] = spec_token_ids
```


waiting 请求刚进入 decode、且需要保持固定 spec decode 图形时，也可能直接把 `[-1] * self.num_spec_tokens` 放入 `scheduled_spec_decode_tokens`，作为本轮 spec padding / placeholder。


### 18.2 输出阶段

Worker 返回后，Scheduler 会计算接受了多少 draft token（stale 交付帧不做回退）：

```python
if scheduled_spec_token_ids and (
    generated_token_ids or self.num_sampled_tokens_per_step == 0
):
    num_draft_tokens = num_drafted_tokens_per_req[req_index]
    num_verified = num_verified_tokens_per_req[req_index]
    num_sampled = self.num_sampled_tokens_per_step
    num_accepted = max(len(generated_token_ids) - num_sampled, 0)
    num_rejected = len(scheduled_spec_token_ids) - num_accepted
```


`num_drafted_tokens_per_req` / `num_verified_tokens_per_req` 来自
`ModelRunnerOutput`；Worker 不报送时退回 `len(scheduled_spec_token_ids)`。


被拒绝的 token 要从 `num_computed_tokens` 回退：

```python
request.num_computed_tokens -= num_rejected
```


如果 async scheduling 中有 output placeholders，也要同步扣掉：

```python
request.num_output_placeholders -= num_rejected
```


这两步只在 `not output_is_stale` 时执行；stale 交付帧只交付 token，不回退计数。

### 18.3 draft token 更新

外部 draft model 生成的 token 通过：

```python
update_draft_token_ids()
```

写回 request；prefill chunk 会忽略并清空。structured output 请求在写回前会经
`structured_output_manager.trim_spec_tokens()` 裁掉 padding 和 grammar 无效后缀。

async output 中的 spec placeholder 通过 `update_draft_token_ids_in_output()`
回填：裁剪到原本 scheduled 的数量，不足部分用 `-1` pad 回原长度，保持 draft
slot 数不变（grammar 违规交给 rejection sampling 处理）。

---

## 19. 结构化输出 Structured Output

Scheduler 会为结构化输出请求生成 grammar bitmask：

```python
get_grammar_bitmask()
```


只对非 prefill chunk 的结构化输出请求生效：

```python
req.use_structured_output and not req.is_prefill_chunk
```


生成 token 后，还会推进 grammar 状态：

```python
if new_token_ids and not self.structured_output_manager.accept_tokens(
    request, new_token_ids
):
    ...
```


如果 grammar 拒绝已经生成的 token，会把请求标记为 error：

```python
request.status = RequestStatus.FINISHED_ERROR
request.resumable = False
```


---

## 20. Encoder / 多模态输入调度

入口：

```python
_try_schedule_encoder_inputs(...)
```


它的目标是判断本轮 decoder token 范围内，哪些 encoder input 必须先计算。

### 20.1 查找本轮覆盖的 mm feature

```python
lo, hi = get_mm_features_in_window(
    mm_features,
    start=num_computed_tokens,
    end=num_computed_tokens + num_new_tokens + shift_computed_tokens,
)
```


即：本轮 decoder 要处理的 token 范围，如果覆盖了 image/audio placeholder，就必须安排 encoder。

### 20.2 已缓存则跳过

```python
if self.encoder_cache_manager.check_and_update_cache(request, i):
    continue
```


### 20.3 不允许切分多模态输入时回退

如果 `disable_chunked_mm_input` 开启，并且本轮只覆盖了 mm input 的一部分，会把 `num_new_tokens` 回退到 mm input 之前：

```python
num_new_tokens = min(num_new_tokens, start_pos - num_computed_tokens)
```


### 20.4 encoder cache / budget 不够时回退

如果 encoder cache 或 encoder compute budget 不够：

```python
if not self.encoder_cache_manager.can_allocate(...):
```


则只调度到该 encoder input 之前，或者本轮不调度该请求。

### 20.5 ECConnector 外部 encoder cache

如果配置了 ECConnector，并且远端有该 encoder item：

```python
if self.ec_connector is not None and self.ec_connector.has_cache_item(item_identifier):
    external_load_encoder_input.append(i)
```


表示本轮不是本地计算 encoder，而是从远端加载 encoder cache。

---

## 21. 请求结束与释放

### 21.1 外部主动结束请求

API server 或客户端断开时，会调用：

```python
finish_requests(request_ids, finished_status)
```


它会：

1. 从 running / waiting / kv_holding_waiting / async_kv_waiting 中移除请求；
2. 设置 finished status；
3. 调用 `_free_request()` 释放资源。

### 21.2 正常生成停止

在 `update_from_output()` 中，如果 `check_stop()` 判断请求结束：

```python
finished = self._handle_stopped_request(request)
if finished:
    kv_transfer_params, ec_transfer_params = self._free_request(request)
```


### 21.3 `_free_request()`

```python
self._inflight_prefills.discard(request)
connector_delay_free_blocks, kv_xfer_params = self._connector_finished(request)
if self.ec_connector is not None:
    ec_delay_free, ec_xfer_params = self.ec_connector.request_finished(request)
    connector_delay_free_blocks |= ec_delay_free
self.encoder_cache_manager.free(request)
self.finished_req_ids.add(request_id)
```


如果 connector 要异步发送 KV，可能不会立即释放 block：

```python
delay_free_blocks |= connector_delay_free_blocks
if not delay_free_blocks:
    self._free_blocks(request)
```


---

## 22. KV Connector 相关逻辑

Scheduler 文件底部专门有一组 KV Connector 方法。


### 22.1 请求结束时通知 connector

```python
_connector_finished(request)
```


它会先按 processed-token basis 移除 sliding window 等场景中已经不需要的 skipped blocks：

```python
self.kv_cache_manager.remove_skipped_blocks(
    request_id=request.request_id,
    processed_computed_tokens=max(
        0, request.num_computed_tokens - request.num_in_flight_tokens
    ),
    num_prompt_tokens=request.num_prompt_tokens,
)
```


然后取已计算 token 范围对应的 block ids，调用 connector：

```python
block_ids = self.kv_cache_manager.get_block_ids_for_computed_tokens(
    request_id=request.request_id,
    num_computed_tokens=request.num_computed_tokens,
)
return self.connector.request_finished_all_groups(request, block_ids)
```


对于 AscendStore / KVPool 类 connector，这里通常会决定是否把请求的 KV 保存到外部池。

### 22.2 异步远端 KV load 完成后恢复请求

当 Worker 报告远端 KV 接收完成后：

```python
self.finished_recving_kv_req_ids.add(req_id)
```


下次调度 waiting 队列时，会在：

```python
_handle_blocked_waiting_request()
```

里恢复。


真正更新状态的是：

```python
_update_waiting_for_remote_kv(request)
```


成功时：

```python
self.kv_cache_manager.cache_blocks(request, request.num_computed_tokens)
```


如果 full prompt 都从远端命中，需要回退一个 token：

```python
if request.num_computed_tokens == request.num_tokens:
    request.num_computed_tokens = request.num_tokens - 1
```


原因：decode 阶段至少需要重新计算最后一个 token，才能采样下一个 token。

### 22.3 KV load 失败处理

如果 Worker 返回 invalid block ids：

```python
failed_kv_load_req_ids = self._handle_invalid_blocks(...)
```


核心逻辑在：

```python
_update_requests_with_invalid_blocks()
```


它会扫描请求使用的 block，如果某个 externally loaded block 失败：

```python
request.num_computed_tokens = idx * self.block_size
```


也就是把请求回退到第一个失败 block 之前，后面 token 重新计算。对 connector 通过
`failed_recving` 直接报告的请求，`_handle_failed_recving()` 会把
`num_computed_tokens` 清零。

当前实现会分别扫描 `kv_holding_waiting` 中处于 `WAITING_FOR_REMOTE_KVS` 的 async
load 请求和 `running` 中的 sync load 请求；recompute 策略下 async 失败请求会进入
`failed_recving_kv_req_ids`，等 remote load 完成后由
`_update_waiting_for_remote_kv()` 缓存有效前缀或释放已分配 blocks。如果配置为
failure policy = fail，则直接失败请求。

---

## 23. pause / reset 逻辑

### 23.1 pause state

Scheduler 有三种 pause 状态，定义来自 `PauseState`：

- `UNPAUSED`：正常；
- `PAUSED_NEW`：不接新的普通请求，仍调度 running 和持有 KV blocks 的请求；
- `PAUSED_ALL`：全部暂停。

`schedule()` 开头如果是 `PAUSED_ALL`，本轮 token budget 直接为 0。


`get_num_unfinished_requests()` 也会根据 pause 状态返回不同数量：


### 23.2 reset prefix cache

```python
reset_prefix_cache(reset_running_requests=False, reset_connector=False)
```


如果 `reset_running_requests=True`，会先抢占所有 running 请求：

```python
while self.running:
    request = self.running.pop()
    self._preempt_request(request, timestamp, drop_stale_output=True)
```


同时，对于 async scheduling 中仍在途的 output，preempt 会记录
`num_stale_output_tokens` 并清零 `num_output_placeholders`。`drop_stale_output`
决定 stale frame 是直接丢弃还是仍然交付；交付模式不会用 stale frame 做
spec reject 回退。

然后重置 KV prefix cache。

如果 `reset_connector=True`，还会重置外部 connector cache。

---

## 24. Mamba block 对齐逻辑

入口：

```python
_mamba_block_aligned_split(...)
```


这个函数只在：

```python
self.need_mamba_block_aligned_split
# = self.has_mamba_layers and self.cache_config.enable_prefix_caching
```

时使用。


它会用 `get_reusable_prefix_length()` 求出下一个可缓存的 SSM state 位置，把
prefill chunk 截断在 block 边界或更早的强制停点（prompt 的 partial-tail hash
边界、检测到的共享前缀 junction）；如果 block 大于配置的 prefill chunk 上限，
中间 chunk 保留私有 running state，直到走到下一个可缓存位置。


原因是 Mamba state cache 对 chunk 边界更敏感，如果 chunk 不对齐，可能导致 Mamba cache miss 或无法缓存。

同时也有 Marconi cache admission 优化：如果发现未缓存 common prefix 足够长，可以只调度 common prefix 长度，先把公共前缀缓存起来，并把边界记在 `request.shared_prefix_boundary`。


---

## 25. deferred free：异步场景下延迟释放 block

如果存在多个 in-flight batches，且本节点是 KV consumer 或 connector 存在
unordered loads：

```python
multiple_inflight_batches = self.vllm_config.max_concurrent_batches > 1
if multiple_inflight_batches and (
    kv_transfer_config.is_kv_consumer or self.connector.has_unordered_loads
):
    self.defer_block_free = True
```


原因：异步调度 / pipeline parallel 下，一个 batch 的 GPU 写操作可能还没完成，如果此时把 block 释放并复用，另一个 KV load 可能写入同一 block，产生竞态。

释放逻辑：

```python
_free_request_blocks()
```


如果 block 对应的 scheduled step 还没被 `update_from_output()` 确认完成，就放进：

```python
self.deferred_frees
```


在后续 `update_from_output()` 开头：

```python
self._drain_deferred_frees()
```


确认安全后再真正归还 block pool。

---

## 26. add_request：新请求入口

新请求进入 Scheduler 的入口：

```python
add_request(request)
```


如果 request id 已存在，说明这是 streaming input 的后续 chunk：

```python
existing = self.requests.get(request.request_id)
```


它会更新已有 session，而不是创建新请求。

如果是全新请求：

```python
self._enqueue_waiting_request(request)
self.requests[request.request_id] = request
```


如果配置了 KV Connector，还会通知 connector：

```python
self.connector.on_new_request(request)
```


---

## 27. 完整生命周期

一个普通文本请求的生命周期如下：

```text
add_request()
  │
  ▼
进入 waiting 队列
  │
  ▼
schedule() 调度 waiting
  │
  ├─ 查本地 prefix cache
  ├─ 查外部 KV cache（如果有 connector）
  ├─ 分配 KV blocks
  ├─ 加入 running
  └─ 生成 SchedulerOutput
  │
  ▼
ModelRunner 执行 forward
  │
  ▼
update_from_output()
  │
  ├─ append sampled token
  ├─ 检查 stop
  ├─ 未结束：继续留在 running
  └─ 结束：_free_request()
          ├─ 通知 connector
          ├─ 释放 encoder cache
          ├─ 释放或延迟释放 KV blocks
          └─ 从 self.requests 删除，或等待 connector async send 完成后删除
```

如果是异步外部 KV load 请求，中间会多一段：

```text
waiting 请求
  │
  ├─ connector 命中外部 KV
  ├─ allocate_slots(delay_cache_blocks=True)
  ├─ 状态变为 WAITING_FOR_REMOTE_KVS
  └─ 记入 deferred_waiting 并放回 kv_holding_waiting
       │
       ▼
Worker 完成 KV load
       │
       ▼
update_from_output() 记录 finished_recving
       │
       ▼
下一轮 schedule()
       │
       ├─ _handle_blocked_waiting_request()
       ├─ _update_waiting_for_remote_kv()
       └─ 重新进入 WAITING / PREEMPTED 后继续调度
```

---

## 28. 从 KVPool 视角看 Scheduler 的关键插入点

如果关注你前面看的 KVPool / AscendStore，这个 Scheduler 文件中最关键的是以下几处。

### 28.1 查询外部 KV 命中

```python
ext_tokens, load_kv_async = self.connector.get_num_new_matched_tokens(
    request, num_new_local_computed_tokens
)
```


这里会进入 KVPoolScheduler 的 `get_num_new_matched_tokens()`。

### 28.2 分配 block 后通知 connector

```python
self.connector.update_state_after_alloc(
    request,
    self.kv_cache_manager.get_blocks(request_id),
    num_external_computed_tokens,
)
```


这里会进入 KVPoolScheduler 的 `update_state_after_alloc()`。

### 28.3 构造 connector metadata

```python
meta = self._build_kv_connector_meta(self.connector, scheduler_output)
scheduler_output.kv_connector_metadata = meta
```


这里会进入 KVPoolScheduler 的 `build_connector_meta()`。

### 28.4 请求结束时保存 KV

```python
connector_delay_free_blocks, kv_xfer_params = self._connector_finished(request)
```


这里最终会进入 connector 的 `request_finished()` / `request_finished_all_groups()`，用于决定 KV 是否保存到外部池。

---

## 29. 关键数据结构关系

### 29.1 Request

Scheduler 操作的核心对象。重要字段包括：

- `request_id`：请求 ID；
- `status`：请求状态；
- `prompt_token_ids`：prompt tokens；
- `_all_token_ids` / `all_token_ids`：prompt + output；
- `num_tokens`：当前总 token 数；
- `num_prompt_tokens`：prompt 长度；
- `num_computed_tokens`：Scheduler 认为已推进的计算进度；
- `num_in_flight_tokens`：乐观推进中尚未由 `update_from_output()` 回收的 token 数；
- `spec_token_ids`：投机 token；
- `num_output_placeholders`：异步/PP 占位输出；
- `num_output_placeholder_steps`：增加过 placeholder 的已调度 step 数；
- `is_prefill_chunk`：当前是否仍处于非最终 prefill chunk；
- `num_stale_output_tokens`：reset / force-preempt 后仍在途的 stale output token 数；
- `drop_stale_output`：是否丢弃 stale output，而不是交付给客户端；
- `kv_transfer_params` / `ec_transfer_params`：KV / Encoder Cache connector 返回上层的 transfer 参数；
- `block_hashes`：prefix cache / KV connector 查找用 hash；
- `mm_features`：多模态输入；
- `streaming_queue`：streaming input 后续 chunk。

### 29.2 SchedulerOutput

Scheduler 发给 Worker / ModelRunner 的一轮执行计划，同时也是 `Scheduler.update_from_output()` 回收阶段的对账凭证。

它不是最终输出，而是“本轮该怎么跑，以及回收时如何对账”。

### 29.3 ModelRunnerOutput

Worker / ModelRunner 执行完后返回的结果。

包含 sampled token、logprobs、pooling output、KV connector output、routing experts 等。

### 29.4 EngineCoreOutput

Scheduler 把 `ModelRunnerOutput` 消化后，返回给上层客户端的输出。

---

## 30. 一句话总结

`Scheduler` 的本质是一个“带 KV Cache 管理能力的 token 预算分配器”。它每一轮先推进 running 请求，再尝试接纳 waiting 请求；每个请求调度前先查本地/外部缓存，再分配 KV block，必要时抢占；Worker 返回后再更新请求状态、处理 stop/spec/grammar/KV transfer，并释放资源。

最核心的主链路是：

```text
add_request
  → waiting
  → schedule
  → prefix/KV cache lookup
  → allocate_slots
  → SchedulerOutput
  → ModelRunner forward
  → update_from_output
  → in-flight 回收 / append token / spec / grammar / KV&EC transfer / stop / free
```
