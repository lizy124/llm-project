# 07. EncoderCacheManager 如何缓存和释放 encoder output？

源码位置：

- `vllm/v1/core/encoder_cache_manager.py`
- `vllm/v1/core/sched/scheduler.py`
- `vllm/v1/core/sched/output.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/mm/encoder_cache.py`
- `vllm/v1/worker/gpu/mm/encoder_runner.py`
- `vllm/v1/worker/gpu/model_states/default.py`
- `vllm/v1/worker/gpu/model_states/encoder_decoder.py`
- `vllm/v1/worker/gpu/ec_connector.py`
- `vllm/v1/worker/mm_encoder_model_runner.py`
- `vllm/v1/outputs.py`
- `vllm/multimodal/encoder_budget.py`
- `vllm/v1/engine/core.py`
- `vllm/config/ec_manager_config.py`
- `vllm/config/ec_events.py`
- `vllm/distributed/ec_transfer/ec_events.py`

本问题关注：vLLM V1 多模态 / encoder-decoder 场景下，encoder output 如何被调度、缓存、复用、释放和失效。这里的 encoder cache 不是 decoder KV cache；它缓存的是图像、音频、视频、`prompt_embeds` 等 encoder 侧产物，并由 Scheduler 的逻辑账本和 Worker 的物理 tensor cache 共同完成生命周期闭环。

---

## 1. 一句话回答

`EncoderCacheManager` 是 Scheduler 侧的逻辑账本，负责判断某个 multimodal input 是否已经有 encoder output、是否还有容量、哪些 hash 可以淘汰；`EncoderCache` 是 Worker 侧的物理缓存，真正保存 `identifier -> encoder_output tensor`。

主链路是：

```text
请求带着 mm_features 进入 Scheduler
  → Scheduler._plan_encoder_inputs() 找出本轮需要 encoder 的 input_id
  → EncoderCacheManager 检查命中 / 容量 / 引用计数 / 可淘汰项
  → SchedulerOutput.scheduled_encoder_inputs 发送给 Worker
  → EncoderRunner.execute_mm_encoder() 执行 multimodal encoder
  → encoder output 写入 EncoderCache.encoder_outputs[identifier]
  → EncoderRunner.gather_mm_embeddings() 从 cache 取 output 并拼回模型输入
  → Scheduler.update_from_output() 在请求推进后释放 request 引用
  → 后续分配空间不足时 EncoderCacheManager 淘汰 freeable hash
  → SchedulerOutput.free_encoder_mm_hashes 通知 Worker 删除物理 tensor
```

所以：

```text
Scheduler 管“该不该算、能不能放、何时可淘汰、发什么事件”；
Worker 管“真正算出 tensor、保存 tensor、消费 tensor、删除 tensor”。
```

---

## 2. 两个 cache：逻辑账本和物理存储

### 2.1 Scheduler 侧：`EncoderCacheManager`

入口：`vllm/v1/core/encoder_cache_manager.py` 的 `EncoderCacheManager`。

它管理的是 cache 状态，不保存 tensor。

核心字段：

```text
cache_size:
  encoder cache 总容量，单位是 encoder embeddings 数量。

num_free_slots:
  当前还没有被占用的容量。

num_freeable_slots:
  当前可以通过淘汰无引用条目回收的容量。

cached:
  identifier -> set(request_id)
  表示某个 encoder output 当前被哪些请求引用。

num_embeds_by_hash:
  identifier -> 该 cache entry 存了多少个 encoder embeddings。

request_cached_ids:
  request_id -> set(input_id)
  表示某个请求已经引用了哪些 encoder input cache。

request_hash_refs:
  request_id -> identifier -> 该 hash 上未释放的 input_id 个数。

freeable:
  OrderedDict[identifier, num_encoder_embeds]
  表示没有请求引用、但物理 tensor 还留在 worker cache 里的条目。

freed:
  list[identifier]
  表示本轮逻辑淘汰掉、需要通知 worker 删除物理 tensor 的 hash。

events:
  list[ECCacheEvent]
  打开了 EC cache events 后累积的事件，取走后清空。
```

这几个字段说明一个关键点：

```text
“释放 request 引用”不等于“删除 GPU tensor”；
只有当未来容量不足并触发淘汰时，才会把 identifier 放进 freed，
随后通过 SchedulerOutput.free_encoder_mm_hashes 通知 Worker 删除 tensor。
```

### 2.2 Worker 侧：`EncoderCache`

入口：`vllm/v1/worker/gpu/mm/encoder_cache.py` 的 `EncoderCache`。

Worker 侧真正保存 encoder output：

```python
class EncoderCache:
    def __init__(self):
        # req_id -> MM features
        self.mm_features: dict[str, list[MultiModalFeatureSpec]] = {}
        # MM hash -> encoder outputs
        self.encoder_outputs: dict[str, torch.Tensor] = {}
```

它的 key 是 multimodal item 的 `identifier`，也就是文档和代码里常说的 `mm_hash`。

`GPUModelRunner` 只在 `supports_mm_inputs and is_first_pp_rank` 时创建它：

```python
self.encoder_cache = None
if self.supports_mm_inputs and self.is_first_pp_rank:
    self.encoder_cache = EncoderCache()
self.ec_connector = get_ec_connector(vllm_config, self.encoder_cache)
```

Worker 侧会在这些地方操作它：

```text
1. EncoderRunner.prepare_mm_inputs()：跳过已在 encoder_outputs 的 hash，处理 prompt_embeds passthrough；
2. ModelState.execute_mm_encoder()：把 encoder_outputs 写入 encoder_cache.encoder_outputs；
3. EncoderRunner.gather_mm_embeddings()：读取 encoder_outputs 并拼回输入 embeddings；
4. free_states()：根据 free_encoder_mm_hashes 调 free_encoder_cache() 删除；
5. add_requests()：add_request() 缓存新请求的 mm_features；
6. _remove_request() / finish_requests()：remove_request() 丢掉请求特征；
7. encoder_input_updates：update_encoder_inputs() 替换单个 feature 的 CPU payload。
```

---

## 3. encoder cache 和 KV cache 的区别

可以先用这个表抓住区别：

```text
维度                 Encoder cache                         Decoder KV cache
管理对象             multimodal / encoder output            decoder self-attention KV blocks
逻辑 key             mm_feature.identifier / mm_hash         token block hash / request block
物理内容             encoder output tensor                   KV block tensor
Scheduler 职责       引用计数、容量、命中、淘汰 hash          KV block 分配、prefix cache、抢占、释放
Worker 职责          保存 / 读取 / 删除 encoder output        使用 block table / slot mapping 访问 KV
释放粒度             multimodal item                         KV block
复用场景             相同图片/音频/视频/embedding             相同 token prefix
消费方式             拼回 inputs_embeds 或传 encoder_outputs   attention backend 读 KV cache
```

最容易误解的是：

```text
EncoderCacheManager 的容量单位是 encoder embeddings 数量，
不是原始图片大小，也不是 placeholder token 中所有文本/分隔 token 的数量。
```

源码 NOTE 明确说明：它按 multimodal embeddings 粒度管理，不把 multimodal embeddings 之间的 break/text tokens 算入 cache size。

---

## 4. cache 容量和预算从哪里来

Scheduler 初始化时会先判断模型是否支持 multimodal inputs。

核心流程：

```text
model_config.supports_multimodal_inputs
  → MultiModalBudget(vllm_config, mm_registry)
  → mm_budget.encoder_compute_budget
  → mm_budget.encoder_cache_size
  → manager_cls_obj.create_manager(cache_size=..., vllm_config=...)
```

### 4.1 `MultiModalBudget`

入口：`vllm/multimodal/encoder_budget.py` 的 `MultiModalBudget`。

它会：

```text
1. 创建 multimodal processor（可选带 processor-only cache）；
2. 读取模型支持的 modality limits；
3. 区分 tower modalities 和 embedding-only modalities；
4. 估算每种 modality 单个 item 最多需要多少 placeholder / embeds；
5. 调用 compute_mm_encoder_budget() 得到 compute budget 和 cache size；
6. 推导每个 prompt / batch 最多能放多少 multimodal item。
```

关键点：

```text
embedding-only modality 不经过 encoder tower，
但仍然需要 encoder cache 空间，因为后续会走统一的 gather / splice 路径。
```

### 4.2 `compute_mm_encoder_budget()`

入口：`vllm/v1/core/encoder_cache_manager.py` 的 `compute_mm_encoder_budget()`。

它返回两个值：

```text
encoder_compute_budget:
  一轮最多允许计算多少 encoder input embeddings。

encoder_cache_size:
  encoder cache 总容量。
```

逻辑是：

```text
max_tokens_per_mm_item = max(mm_max_toks_per_item.values())
encoder_compute_budget = max(max_num_encoder_input_tokens, max_tokens_per_mm_item)
requested_cache_size = encoder_cache_size or max_num_batched_tokens
encoder_cache_size = max(requested_cache_size, max_tokens_per_mm_item)
```

这保证至少一个最大的 multimodal item 能被调度和缓存；如果 cache size 因此被抬高，会打一条 warning。

如果 `mm_max_toks_per_item` 为空，直接返回 `(0, 0)`，encoder cache 不会初始化。

如果 `disable_chunked_mm_input=True`，并且单个 multimodal item 比 `max_num_batched_tokens` 还大，会直接报错，避免后续永远无法调度完整 item。

### 4.3 `ec_manager_config` 和 `ec_events_config`

`vllm/config/ec_manager_config.py` 的 `EncoderCacheManagerConfig` 允许指定自定义 manager：

```text
encoder_cache_manager_cls：自定义 manager 的全限定类名；
manager_config：由自定义 manager 自己解释的配置字典。
```

Scheduler 通过 `get_encoder_cache_manager_obj()` 解析出类，再调 `create_manager(cache_size=..., vllm_config=...)`。`EncoderCacheManager.create_manager()` 在构造后按 `ec_events_config.enable_ec_cache_events` 设置 `enable_events`，因为自定义 manager 可能只接受 `cache_size`。

`vllm/config/ec_events.py` 的 `ECEventsConfig.enable_ec_cache_events` 打开后，manager 会记录三类事件（定义在 `vllm/distributed/ec_transfer/ec_events.py`）：

```text
ECStored：某个 medium 上存入了若干 mm_hash；
ECRemoved：某个 medium 上移除了若干 mm_hash；
AllECCleared：整个 encoder cache 被清空。
```

Scheduler 会在 `update_from_output()` 里发布这些事件，发布时还会并入 EC connector 自己产生的事件：

```python
def _publish_ec_events(self, ec_events):
    if self.ec_connector is not None:
        ec_events = [*ec_events, *self.ec_connector.take_events()]
    if ec_events:
        self.ec_event_publisher.publish(ECEventBatch(ts=time.time(), events=ec_events))
```

发布前会检查 `scheduler_output.encoder_cache_epoch == self._encoder_cache_epoch`，丢弃 reset 之前产生的过期事件。

---

## 5. Scheduler 如何决定本轮要不要跑 encoder

核心入口是：

```text
Scheduler.schedule()
  → _plan_encoder_inputs(...)
      → plan_evictions() + _try_schedule_encoder_inputs(...)
```

`Scheduler.schedule()` 每轮会初始化：

```python
scheduled_encoder_inputs: dict[str, list[int]] = {}
running_encoder_evictions: dict[str, list[tuple[str, int]]] = {}
num_scheduled_encoder_inputs = 0
encoder_compute_budget = self.max_num_encoder_input_tokens
```

`scheduled_encoder_inputs` 的含义是：

```text
req_id -> 本轮需要 worker 处理的 encoder input_id 列表
```

它最终会进入 `SchedulerOutput.scheduled_encoder_inputs`。

---

## 6. `_try_schedule_encoder_inputs()` 的核心逻辑

它做的不是直接执行 encoder，而是回答四个问题：

```text
1. 当前 scheduled token window 会覆盖哪些 mm_features？
2. 这些 mm_features 是否已经在 encoder cache 中？
3. 如果没有命中，本轮 encoder compute budget 和 cache capacity 是否够？
4. 如果启用了 EC connector，是否可以从外部 encoder cache 加载，而不是本地计算？
```

`_plan_encoder_inputs()` 返回 6 项：

```text
encoder_inputs_to_schedule:
  本轮需要本地执行 encoder 的 input_id。

num_new_tokens:
  可能被 encoder 约束回退后的本轮 token 数。

encoder_compute_budget:
  扣减后的 encoder 计算预算。

external_load_encoder_input:
  本轮不本地计算、但需要为外部加载的 encoder cache 分配逻辑引用的 input_id。

duplicate_encoder_inputs:
  本轮因同 identifier 已被调度、只需补一次引用计数的 input_id。

evictions:
  规划期摘出来的候选淘汰项，等请求确认调度后才 commit。
```

### 6.1 先找当前 token window 覆盖的 multimodal items

```python
lo, hi = get_mm_features_in_window(...)
```

也就是说，只有当前调度 token 范围会用到的 multimodal placeholder，才需要考虑 encoder output。

对 encoder-decoder 模型，encoder input 统一放在起点，所以 `lo = 0`。

### 6.2 encoder-decoder 的跳过规则

如果是 encoder-decoder，并且 `num_computed_tokens > 0`，说明 encoder input 已经在最开始处理过，后续 decoder token 不再重复调度 encoder。

这和普通 VLM 不同：

```text
普通 multimodal 模型：encoder output 会替换 prompt 中的 multimodal placeholder；
encoder-decoder 模型：encoder output 作为 encoder_outputs 传给 decoder。
```

### 6.3 同一步内去重与一致性校验

普通 multimodal 模型会先检查：

```python
if item_identifier in mm_hashes_to_schedule:
    ...
    duplicate_encoder_inputs.append(i)
    continue
```

`mm_hashes_to_schedule` 是 `dict[str, int]`（identifier → 已调度 embedding 数），所以这里还能顺便校验同一个 identifier 的 embedding 数是否一致。不一致时 `_reject_on_encoder_cache_embed_mismatch()` 会把请求加入 `encoder_cache_mismatch_reqs` 并让本函数立刻返回空结果。

这避免同一个 identifier 在同一 scheduler step 中被重复加入 `scheduled_encoder_inputs`，也避免客户端复用 multimodal UUID 造成错配。

### 6.4 cache 命中：只更新引用，不再调度 encoder

```python
if self.encoder_cache_manager.check_and_update_cache(request, i):
    continue
```

`check_and_update_cache()` 的行为是：

```text
- 如果 identifier 不在 cached：返回 False；
- 如果 identifier 在 cached 但没有 request 引用：从 freeable 移除，减少 num_freeable_slots；
- 把当前 request_id 加入 cached[identifier]；
- 把 input_id 加入 request_cached_ids[request_id]，并同步 request_hash_refs；
- 返回 True。
```

所以 cache 命中后：

```text
SchedulerOutput.scheduled_encoder_inputs 不会包含这个 input_id，
Worker 不会重新执行 encoder，
但 gather_mm_embeddings() 后续仍会从 worker 的 encoder_outputs 中读取这个 identifier。
```

### 6.5 禁止 chunked multimodal input 时，不能只调度半个 item

如果 `disable_chunked_mm_input=True`，并且当前 token budget 覆盖不到 multimodal item 的结尾，Scheduler 会把 `num_new_tokens` 回退到 item 开始前；如果 prefix cache 让当前 chunk 已经落在 item 内部，则直接置 0。

这避免出现：

```text
decoder token 已经进入 multimodal placeholder，
但 encoder output 还没完整算出来。
```

### 6.6 容量检查：`can_allocate()`

如果 cache 未命中，就检查能否为这个 encoder output 预留 cache 容量：

```python
self.encoder_cache_manager.can_allocate(
    request,
    i,
    num_encoder_embeds if load_from_connector else encoder_compute_budget,
    num_embeds_to_schedule,
    pending_evictions=pending_evictions,
)
```

`can_allocate()` 会检查两件事：

```text
1. 单个 item 的 embeds 数不能超过本轮剩余 encoder_compute_budget；
2. cache 的 free slots 或 freeable slots 必须足够。
```

如果 free slots 不够，但 freeable slots 够，它会按 FIFO 顺序淘汰最旧的 freeable 条目：

```text
next(iter(freeable))
  → _evict(mm_hash, report=pending_evictions is None)
  → num_free_slots += num_free_embeds
```

注意 `pending_evictions` 非空时 `report=False`：

```text
只把条目从 freeable / cached / num_embeds_by_hash 摘出来并归还 num_free_slots，
不写进 freed，也不上报 EC 事件。
```

真正的上报发生在 `commit_evictions()`。如果本次请求最终没被调度，`plan_evictions()` 的 `finally` 会把候选淘汰项按 FIFO 顺序放回 freeable 头部。

### 6.7 EC connector 外部命中与重新准入

如果启用了 EC connector，并且外部 encoder cache 已有该 item：

```python
load_from_connector = (
    not needs_readmission
    and self.ec_connector is not None
    and self.ec_connector.has_cache_item(item_identifier)
)
```

其中 `needs_readmission` 表示「本地账本认为有、但 runner 侧已经被更早的分配挤掉」，这种情况下本轮不做外部加载，让请求下一轮重新尝试准入。

外部命中时：

```text
本地 worker 不需要重新执行 encoder；
Scheduler 仍然要为这个 input_id 分配 encoder cache 逻辑引用，
因为 worker 后续会通过 EC connector 把远端 encoder output 加载进 encoder_outputs。
```

另外，mm-encoder-only 场景会走 `get_cache_publication_rows()` 的 publication 路径：命中时把 input_id 放进 `publication_inputs`，稍后由 `commit_cache_publication()` 提交。

---

## 7. Scheduler 何时真正 allocate encoder cache

`_plan_encoder_inputs()` 只做可行性判断并返回 input_id；真正调用 `allocate()` 是在 KV slots 成功分配、请求确定被调度之后，由 `_allocate_encoder_inputs()` 完成：

```python
def _allocate_encoder_inputs(
    self, request, local_input_ids, external_load_ids, duplicate_input_ids, pending_evictions
):
    self.encoder_cache_manager.commit_evictions(pending_evictions)
    for input_ids, external_load in (
        (external_load_ids, True),
        (local_input_ids, False),
    ):
        for input_id in input_ids:
            self.encoder_cache_manager.allocate(request, input_id)
            if self.ec_connector is not None:
                self.ec_connector.on_encoder_cache_allocated(
                    request, input_id, external_load=external_load
                )

    for input_id in duplicate_input_ids:
        self.encoder_cache_manager.check_and_update_cache(request, input_id)
```

`allocate()` 会：

```text
- 创建 cached[identifier] 的 request set；
- 记录 num_embeds_by_hash[identifier]（若已有则断言一致）；
- 把 request_id 加进去；
- 记录 request_cached_ids[request_id].add(input_id)，并同步 request_hash_refs；
- 扣减 num_free_slots；
- 扣减 num_freeable_slots；
- 记录一个 ECStored 事件。
```

为什么不在 `_try_schedule_encoder_inputs()` 里立即 allocate？

```text
因为请求后面还可能因为 KV block 分配失败而无法调度。
只有 KV slots 也成功分配后，Scheduler 才能确认本轮真的会执行这个 encoder input。
```

如果 waiting 请求因为 encoder budget / cache 或 KV slot 分配失败被跳过，Scheduler 会调用：

```python
self.encoder_cache_manager.free(request)
```

退回本轮已经 touch 到的 cache 命中引用。

preempt 时也会释放引用；如果被抢占请求本轮已经被调度过，还会先走：

```text
try_rollback_allocations()：撤销尚未执行的分配（有别的请求依赖则放弃）；
rollback_pending_loads()：取消本步 connector 加载中已无存活引用的部分。
```

一轮结束时 `restore_unused_evictions()` 会把「因回滚不再需要的淘汰项」放回 freeable，并从 freed / ECRemoved 事件里剔除。

---

## 8. `SchedulerOutput` 如何表达 encoder cache 状态

`SchedulerOutput` 中和 encoder cache 生命周期直接相关的字段：

```python
scheduled_encoder_inputs: dict[str, list[int]]
free_encoder_mm_hashes: list[str]
encoder_input_updates: dict[str, dict[int, MultiModalKwargsItem | None]]
encoder_cache_events: list[ECCacheEvent] | None
encoder_cache_epoch: int
ec_connector_metadata: ECConnectorMetadata | None
```

含义分别是：

```text
scheduled_encoder_inputs:
  告诉 Worker：这些 request 的这些 encoder input_id 本轮需要处理。

free_encoder_mm_hashes:
  告诉 Worker：这些 identifier 对应的 encoder output tensor 可以从 worker cache 删除。

encoder_input_updates:
  告诉 Worker：这些 item 的 CPU payload 要释放（None）还是放回（payload）。

encoder_cache_events:
  本步 worker 输出处理完后要发布的 EC 事件，即使该步没有调度任何 token 也要发。

encoder_cache_epoch:
  encoder cache reset 的代数，用于丢弃 reset 之前产生的过期事件。

ec_connector_metadata:
  EC connector 的调度元数据。
```

Scheduler 构造 output 时：

```python
free_encoder_mm_hashes=self.encoder_cache_manager.get_freed_mm_hashes(),
encoder_cache_events=self.encoder_cache_manager.take_events() or None,
encoder_cache_epoch=self._encoder_cache_epoch,
```

`get_freed_mm_hashes()` 会返回并清空 `freed`，但先过滤掉同一轮里被重新分配回去的 hash：

```python
freed = [mm_hash for mm_hash in self.freed if mm_hash not in self.cached]
```

所以 `freed` 是一次性的通知队列，而 `events` 由 `take_events()` 单独取走。

---

## 9. Worker 如何执行 encoder 并写入 cache

执行入口在 `GPUModelRunner.execute_model()`。

在进入 forward 前，会先更新 worker 侧请求状态：

```text
draft_tokens_handler.begin_step()
update_pp_decode_requests()
finish_requests()   → _remove_request()
free_states()       → free_encoder_cache()
add_requests()      → encoder_cache.add_request()
update_requests()
encoder_input_updates → update_encoder_inputs()
```

### 9.1 先删除 scheduler 通知释放的物理 cache

`free_states()` 里会消费：

```python
for mm_hash in scheduler_output.free_encoder_mm_hashes:
    self.encoder_cache.free_encoder_cache(mm_hash)
```

`EncoderCache.free_encoder_cache()` 就是 `self.encoder_outputs.pop(mm_hash, None)`。

这就是 encoder cache 的物理释放点。

`encoder_input_updates` 则在 `add_requests()` 之后应用，用 `dataclasses.replace()` 替换单个 feature 的 `data`，保持 EngineCore 侧原始 payload 不被改动。

### 9.2 从 `scheduled_encoder_inputs` 组装 multimodal batch

入口：`EncoderRunner.prepare_mm_inputs()`。

它会遍历：

```text
scheduler_output.scheduled_encoder_inputs
  → req_id
  → encoder_input_ids
  → encoder_cache.mm_features[req_id][mm_input_id]
```

然后产出：

```text
mm_hashes:
  每个 multimodal item 的 identifier。

mm_kwargs:
  传给 model.embed_multimodal() 的 modality + data。
```

以下情况会被跳过：

```text
data is None（processor cache 命中）；
identifier 已在 encoder_outputs（已有输出）；
modality == "prompt_embeds"（passthrough，直接写入 encoder_outputs）。
```

### 9.3 `EncoderRunner.execute_mm_encoder()` 执行 encoder

核心流程：

```text
1. 按 modality 稳定排序，尽量把同 modality 的 item 放在一起；
2. group_and_batch_mm_kwargs() 分批；
3. 如果启用 encoder CUDA graph 且形状被支持，走 cudagraph_manager.execute()；
4. 否则调用 model.embed_multimodal(**mm_kwargs_batch)；
5. sanity_check_mm_encoder_outputs()；
6. 按输入顺序还原输出。
```

写入 cache 由 `ModelState.execute_mm_encoder()` 完成：

```python
self.encoder_cache.encoder_outputs.update(zip(mm_hashes, encoder_outputs))
```

### 9.4 cache 命中时为什么 Worker 不会重新 encode

如果 Scheduler 发现 identifier 已经缓存，`scheduled_encoder_inputs` 不会包含这个 input_id。

因此 `prepare_mm_inputs()` 不会把它放进 `mm_kwargs`，`execute_mm_encoder()` 不会重新计算。

但后续 `EncoderRunner.gather_mm_embeddings()` 仍然会在当前 token window 中看到这个 `mm_feature`，并从 `encoder_cache.encoder_outputs[identifier]` 读取已有 output。

这就是 cache 复用的实际路径。

---

## 10. Worker 如何消费 encoder output

普通 multimodal 模型和 encoder-decoder 模型的消费方式不同。

### 10.1 普通 multimodal 模型：拼回 `inputs_embeds`

在 `DefaultModelState.prepare_inputs_embeds()` 中：

```python
self.execute_mm_encoder(scheduled_encoder_inputs)
...
mm_embeds, is_mm_embed = self.gather_mm_embeddings(input_batch)
inputs_embeds = self.encoder_runner.get_inputs_embeds(
    input_ids_unpadded, mm_embeds, is_mm_embed
)
```

`EncoderRunner.gather_mm_embeddings()` 会：

```text
1. 遍历当前 input_batch 中每个 req；
2. 找当前 scheduled token window 覆盖的 mm_features；
3. 根据 mm_position 计算当前 window 对应的 embeds 范围；
4. 用 mm_feature.identifier 从 encoder_outputs 取 tensor；
5. 构造 mm_embeds 和 is_mm_embed mask；
6. 交给 model.embed_input_ids() 把 text token embedding 和 multimodal embedding 合并。
```

关键读取：

```python
encoder_output = self.encoder_cache.encoder_outputs.get(mm_hash, None)
if encoder_output is None:
    if start_pos + draft_lookahead >= cur_query_end:
        continue
    raise RuntimeError(f"Encoder cache miss for {mm_hash}.")
```

这个检查体现了 Scheduler 和 Worker 的契约：

```text
只要当前 token window 真实需要某个 identifier，
Scheduler 要么本轮安排它执行 encoder，
要么之前已经保证它在 worker encoder_outputs 中。
```

drafter 的 look-ahead 可能提前扫到尚未 encode 的边界 feature；这类 `start_pos` 已经落在本轮真实 scheduled range 之后的情况会跳过，其他 cache miss 才抛 `RuntimeError`。

此外 `gather_mm_embeddings()` 还会调 `set_mm_embedding_modality()`，把 modality 和 placement 挂在返回的 embedding 片段上，供 Omni 这类交错输入在 merge 时使用。

### 10.2 encoder-decoder 模型：传入 `encoder_outputs`

encoder-decoder 分支不做 prompt replacement，走 `EncoderDecoderModelState`。

在 `EncoderDecoderModelState.prepare_inputs_embeds()` 里：

```python
_, mm_kwargs = self.encoder_runner.prepare_mm_inputs(encoder_inputs)
if mm_kwargs:
    self.encoder_outputs = self.encoder_runner.execute_mm_encoder(mm_kwargs)
else:
    self.encoder_outputs = []
```

然后在 `prepare_inputs()` 里：

```python
model_inputs = {"encoder_outputs": self.encoder_outputs}
self.encoder_outputs = []
return model_inputs
```

也就是说：

```text
普通 VLM：encoder output 变成 inputs_embeds 的一部分；
encoder-decoder：encoder output 作为 encoder_outputs 传给 decoder，
              cross-attention K/V 在第一步就写进 KV cache，decode 步直接用 cache。
```

---

## 11. Scheduler 何时释放 encoder cache 引用

执行完成后，`Scheduler.update_from_output()` 会推进请求状态，并在合适时机释放 request 对 encoder input 的引用：

```python
if request.has_encoder_inputs:
    self._free_encoder_inputs(request)
```

同样的调用也出现在 `_update_after_schedule()` 里，用于释放被 pending output placeholders 挡住的输入。

### 11.1 `_free_encoder_inputs()` 的释放条件

入口：`Scheduler._free_encoder_inputs()`。

它先取当前 request 已经引用的 encoder input ids：

```python
cached_encoder_input_ids = self.encoder_cache_manager.get_cached_input_ids(request)
```

然后逐个判断是否可以释放引用。

encoder-decoder：

```text
只要 request.num_computed_tokens > 0，说明 encoder 已经完成，
Whisper 这类模型的 cross-attention KV 已经算好，可以释放 encoder input 引用。
```

普通 multimodal：

```text
当 start_pos + num_tokens <= request.num_computed_tokens - request.num_output_placeholders，
说明 decoder 已经越过该 multimodal placeholder 区间，
并且 pending rejection 也不会再退回这个区间，
就可以释放该 request 对 encoder output 的引用。
drafter 只读取 num_computed_tokens 之后的位置，因此它也不会再引用这段输入。
```

### 11.2 `free_encoder_input()` 做什么

入口：`EncoderCacheManager.free_encoder_input()`。

它会：

```text
1. 从 request_cached_ids[req_id] 移除 input_id；
2. 减少 request_hash_refs[req_id][identifier]，必要时删掉对应 key；
3. 如果 request_cached_ids[req_id] 为空，删除该 req_id 的两份记录；
4. 如果该 request 在这个 identifier 上还有别的未释放 input_id，先返回；
5. 从 cached[identifier] 的 request set 中移除 req_id；
6. 如果 cached[identifier] 变成空 set：
   - freeable[identifier] = num_embeds_by_hash[identifier]
   - num_freeable_slots += num_encoder_embeds
```

注意第 4 步：`cached` 记的是引用它的 request 集合，一个 request 重复携带同一个 item（例如多轮对话里反复出现的图）只算一个引用，必须等最后一次出现也释放后才允许淘汰。否则会在请求还需要它的时候变成可淘汰，导致 encoder 重算。

同时：

```text
这里没有把 identifier 加入 freed，
也没有要求 Worker 删除 tensor。
它只是把该条目变成 freeable，也就是“无人引用、可被未来淘汰”。
```

`Scheduler._free_encoder_input()` 还会顺带通知 connector：

```python
self.ec_connector.update_state_after_free(request, input_id)
```

---

## 12. 结束、取消、抢占时如何释放

### 12.1 请求正常结束 / abort

当请求被标记 finished 后，Scheduler 会调用 `_free_request()`。

里面会：

```python
self.encoder_cache_manager.free(request)
self.finished_req_ids.add(request_id)
```

如果当前有 EC connector，还会先问它是否要延后释放：

```python
ec_delay_free, ec_xfer_params = self.ec_connector.request_finished(request)
```

`free(request)` 会释放这个 request 持有的所有 encoder input 引用。

### 12.2 请求被外部 finish / abort

`finish_requests()` 会把 request 状态设置为传入的 finished status，并调用 `_free_request()`。

所以外部取消也会释放 encoder cache 引用。

### 12.3 请求被抢占

`_preempt_request()` 会：

```text
1. 释放 KV blocks；
2. encoder_cache_manager.free(request)；
3. 把 request 状态置为 PREEMPTED；
4. num_computed_tokens 重置为 0；
5. 放回 waiting 队列。
```

这意味着被抢占的请求不会继续持有 encoder cache 引用。之后如果恢复调度，需要重新通过 cache 命中或重新 encoder 来建立引用。

---

## 13. 物理删除为什么是延迟的

完整释放链路是两阶段的：

```text
阶段一：释放 request 引用
  Scheduler.update_from_output() / _update_after_schedule()
    → _free_encoder_inputs() / _free_request() / _preempt_request()
    → EncoderCacheManager.free_encoder_input()
    → cached[identifier] 变空
    → freeable[identifier] = num_encoder_embeds

阶段二：容量不足时淘汰 freeable 条目
  EncoderCacheManager.can_allocate()
    → 取出 freeable 里最旧的 identifier
    → _evict(..., report=False) 进 pending_evictions
  Scheduler._allocate_encoder_inputs()
    → commit_evictions(pending_evictions)
    → _evict(..., report=True)
    → freed.append(identifier) + ECRemoved 事件

阶段三：通知 worker 删除物理 tensor
  SchedulerOutput.free_encoder_mm_hashes = get_freed_mm_hashes()
    → GPUModelRunner.free_states()
    → EncoderCache.free_encoder_cache(identifier)
```

为什么要这样设计？

```text
1. 已经无人引用的 encoder output 仍然可能被后续请求复用；
2. 只有容量真的不足时才删除，能提高相同多模态输入的复用率；
3. Scheduler 不持有 GPU tensor，只能通过 SchedulerOutput 通知 Worker 删除；
4. 淘汰分「规划 / 提交」两步，请求调度失败时可以无损回滚。
```

淘汰顺序是 oldest freeable first，因为 `freeable` 是 `OrderedDict`，`next(iter(...))` / `popitem(last=False)` 都会取最早进入 freeable 的条目；`plan_evictions()` 回滚时用 `move_to_end(..., last=False)` 把它们放回头部，保持 FIFO 顺序。

---

## 14. EC connector 如何接入 encoder cache 生命周期

EC connector 是 encoder cache 的外部传输 / 共享通道。

Scheduler 初始化时，如果配置了 `ec_transfer_config`，会创建 scheduler 侧 connector：

```python
self.ec_connector = ECConnectorFactory.create_connector(
    config=self.vllm_config, role=ECConnectorRole.SCHEDULER
)
```

非 encoder-decoder 时还会把本地账本查询函数交给 connector：

```python
self.ec_connector.bind_encoder_cache_query(
    self.encoder_cache_manager.get_cached_num_encoder_embeds
)
```

### 14.1 Scheduler 侧：判断是否可外部加载

waiting 请求路径中，Scheduler 会先检查外部 encoder cache 是否已经可用：

```python
self.ec_connector.ensure_cache_available(request, num_computed_tokens)
```

如果外部 encoder cache 还没 ready，请求会被暂时跳过，重新放回 waiting/skipped 队列。

### 14.2 Scheduler 侧：分配后更新 connector 状态

当 encoder input 被本地调度或外部加载时，`_allocate_encoder_inputs()` 都会调用：

```python
self.ec_connector.on_encoder_cache_allocated(
    request, input_id, external_load=external_load
)
```

请求被调度成功、batch 最终确定后，本地 encode 还要登记给 connector：

```python
for req_id, input_ids in scheduled_encoder_inputs.items():
    request = self.requests[req_id]
    for input_id in input_ids:
        self.ec_connector.commit_local_encode(request, input_id)
```

构造 `SchedulerOutput` 后，Scheduler 会生成 connector metadata：

```python
ec_meta = self.ec_connector.build_connector_meta(scheduler_output)
scheduler_output.ec_connector_metadata = ec_meta
```

新请求进入 Scheduler 时也会通知 connector（`on_new_request()`），释放输入时通知 `update_state_after_free()`，请求结束时可返回 `ec_delay_free`。

### 14.3 Worker 侧：加载 / 保存 encoder cache

`vllm/v1/worker/gpu/ec_connector.py` 定义了 worker 侧生命周期。

`ActiveECConnector` 直接持有 `EncoderCache.encoder_outputs` 这个 dict（`get_ec_connector()` 传的是 `encoder_cache.encoder_outputs`），在 `maybe_get_output()` 里用 context manager 包住 preprocess：

```python
with self.ec_connector.maybe_get_output(
    scheduler_output
) as ec_connector_output:
    inputs_embeds = self.model_state.prepare_inputs_embeds(
        scheduled_encoder_inputs, input_batch, self.req_states
    )
```

context manager 内部会：

```text
1. bind_connector_metadata(scheduler_output.ec_connector_metadata)；
2. producer 侧 start_save_caches(encoder_cache)；
3. consumer 侧 start_load_caches(encoder_cache)；
4. yield，让 encoder / gather 执行；
5. 记录进入时的 hash 集合，yield 之后把新出现的 hash 逐个 save_caches()；
6. finally 中收集 finished_sending / finished_recving / stats / worker meta，并 clear_connector_metadata()。
```

只有 producer（`is_producer`）会做第 5 步的保存，`ec_both` 节点也会把本地新算出的 embedding 推出去。

### 14.4 encoder-only 实例

`vllm/v1/worker/mm_encoder_model_runner.py` 的 `MMEncoderModelRunner` 是「只跑多模态 encoder」的实例：`--mm-encoder-only`，或 encoder-cache 分离里的 producer 侧。

它的 `execute_model()` 走：

```text
更新请求状态 → 无 token 则 _no_forward() → 准备 batch descriptor
→ prepare_inputs()
→ set_active_mm_loras()（可选）
→ ec_connector.maybe_get_output() 上下文里调 model_state.execute_mm_encoder()
→ ModelRunnerOutput.with_ec_conn_output(make_empty_encoder_model_runner_output(...))
```

也就是说这个角色只负责执行 / 保存 encoder cache，不跑语言模型：没有 KV cache、sampler 和 decoder graph。

`make_empty_encoder_model_runner_output()`（在 `vllm/v1/outputs.py`）会构造一个只有 request bookkeeping、没有真正采样输出的 `ModelRunnerOutput`；Scheduler 会在 prompt 全部编码完后自行结束这些请求。

---

## 15. encoder-decoder 模型的特殊 CacheManager

encoder-decoder 模型使用 `EncoderDecoderCacheManager`（继承自 `EncoderCacheManager`）。

入口：`vllm/v1/core/encoder_cache_manager.py` 的 `EncoderDecoderCacheManager`。

它和普通 `EncoderCacheManager` 的差异很大：

```text
- check_and_update_cache() 永远返回 False；
- 当前并不复用 encoder-decoder 的 encoder output；
- allocate() 只扣减 num_free_slots，并把 identifier 记进 allocated；
- get_cached_input_ids() 返回所有 mm_features 的 input_id；
- free() 对每个 input_id 调 free_encoder_input()，后者只把 num_free_slots 加回来；
- get_freed_mm_hashes() 用 allocated / to_free 模拟“执行后释放”的状态迁移。
```

源码注释说明：这是临时实现，encoder-decoder 当前主要用它做 scheduling purpose，后续可能和普通 encoder cache 收敛。

所以文档里提到 encoder cache 时要区分：

```text
普通 multimodal：真的按 identifier 复用 encoder output；
encoder-decoder：目前主要通过类似接口约束调度和释放，不做同样的缓存复用。
```

---

## 16. reset_encoder_cache 如何失效旧缓存

当模型权重更新或调试接口要求清空 encoder cache 时，需要同时清两边：

```text
Scheduler 侧 EncoderCacheManager 逻辑状态；
Worker 侧 EncoderCache 物理 tensor。
```

入口：`EngineCore.reset_encoder_cache()`。

它会：

```python
self.scheduler.reset_encoder_cache()
self.model_executor.reset_encoder_cache()
```

如果还有请求在跑，会打 warning：

```text
Resetting the encoder cache when requests are in progress may lead to desynced internal caches.
```

Scheduler 侧 reset 除了清账本，还会推进代数并清 connector：

```python
self.encoder_cache_manager.reset()
self._encoder_cache_epoch += 1
if self.ec_connector is not None:
    self.ec_connector.reset()
self._publish_ec_events(self.encoder_cache_manager.take_events())
```

`EncoderCacheManager.reset()` 会清空 `cached` / `num_embeds_by_hash` / `request_cached_ids` / `request_hash_refs` / `freeable` / `freed` / `events`，把两个 free slot 计数恢复成 `cache_size`，并记录一个 `AllECCleared` 事件。空闲引擎不调 `update_from_output`，所以这里会直接发布这批事件。

Worker 侧 reset：

```python
self.encoder_cache.reset_encoder_cache()   # encoder_outputs.clear()
self.pooling_runner.clear()
self.ec_connector.reset()
```

Executor 只是广播控制命令：

```python
self.collective_rpc("reset_encoder_cache")
```

---

## 17. 一个完整例子：两个请求复用同一张图片

假设两个请求都带同一张图片，图片 identifier 是 `H`。

### 17.1 第一个请求 R1

```text
Scheduler._try_schedule_encoder_inputs(R1)
  → check_and_update_cache(H) 返回 False
  → can_allocate(R1, input_id) 返回 True
  → scheduled_encoder_inputs[R1] = [input_id]
  → _allocate_encoder_inputs() → EncoderCacheManager.allocate(R1, input_id)

Worker.EncoderRunner.execute_mm_encoder()
  → model.embed_multimodal(image)
  → encoder_cache.encoder_outputs[H] = output

Worker.EncoderRunner.gather_mm_embeddings()
  → 从 encoder_outputs[H] 取 output
  → 拼回 inputs_embeds
```

### 17.2 R1 走过图片 placeholder 后

```text
Scheduler.update_from_output(R1)
  → _free_encoder_inputs(R1)
  → free_encoder_input(R1, input_id)
  → cached[H] 变成空 set
  → freeable[H] = num_encoder_embeds
```

此时：

```text
Scheduler 认为 H 无人引用、可淘汰；
Worker 仍然保留 encoder_outputs[H] tensor。
```

### 17.3 第二个请求 R2 使用同一张图片

```text
Scheduler._try_schedule_encoder_inputs(R2)
  → check_and_update_cache(H) 返回 True
  → H 从 freeable 移除
  → cached[H].add(R2)
  → scheduled_encoder_inputs 不包含 H

Worker.EncoderRunner.execute_mm_encoder()
  → 不重新计算 H

Worker.EncoderRunner.gather_mm_embeddings()
  → 直接读取 encoder_outputs[H]
```

这就是 encoder cache 的复用收益。

### 17.4 后续空间不足时淘汰 H

如果 R2 也释放引用，H 再次进入 freeable。之后某个新请求需要空间：

```text
EncoderCacheManager.can_allocate(new_item)
  → free slots 不够
  → freeable slots 够
  → 把最旧的 freeable H 摘进 pending_evictions
_allocate_encoder_inputs()
  → commit_evictions() → freed.append(H) + ECRemoved

SchedulerOutput.free_encoder_mm_hashes = [H]

GPUModelRunner.free_states()
  → encoder_cache.free_encoder_cache(H)
```

这时 H 的物理 tensor 才真正从 Worker cache 中删除。

---

## 18. 常见问题

### 18.1 encoder cache key 是什么？

key 是：

```text
request.mm_features[input_id].identifier
```

在文档和代码注释里通常叫 `mm_hash`。

### 18.2 一个 request 可以有多个 encoder input 吗？

可以。

`SchedulerOutput.scheduled_encoder_inputs` 是：

```text
req_id -> list[input_id]
```

例如一个请求有两张图片，本轮可能是：

```text
{"req-1": [0, 1]}
```

### 18.3 cache 命中后 SchedulerOutput 如何表达？

命中的 input 不会出现在 `scheduled_encoder_inputs` 中。

它的表达方式是隐式的：

```text
Scheduler 已经通过 check_and_update_cache() 建立 request 引用；
Worker 后续 gather 时会从已有 encoder_outputs[identifier] 读取。
```

如果 Worker 实际没有这个 hash，`gather_mm_embeddings()` 会先允许 drafter look-ahead 扫到尚未 encode 的边界 feature；其他情况会触发：

```python
raise RuntimeError(f"Encoder cache miss for {mm_hash}.")
```

### 18.4 `free_encoder_mm_hashes` 表示什么？

它表示：

```text
Scheduler 已经逻辑淘汰、Worker 可以物理删除的 identifier 列表。
```

它不是“请求刚刚结束”的列表，也不是“刚刚释放引用”的列表。

只有当 freeable 条目被 `commit_evictions()` 淘汰后，才会进入 `freed`，并在下一个 `SchedulerOutput` 中通过 `free_encoder_mm_hashes` 发给 Worker。而且 `get_freed_mm_hashes()` 会滤掉同一轮里又被重新分配回去的 hash。

### 18.5 为什么 `num_freeable_slots` 初始等于 `cache_size`？

初始化时：

```python
self.num_free_slots = cache_size
self.num_freeable_slots = cache_size
```

这里的 `num_freeable_slots` 表示“当前可用于满足分配的容量上限”，包括真实 free slots 和可回收 slots 的综合账本。分配时它会随 `num_free_slots` 一起扣减；释放 request 引用时，只增加 `num_freeable_slots`，不增加 `num_free_slots`，因为物理空间还没删。

### 18.6 `prompt_embeds` 为什么也进入 encoder cache？

`prompt_embeds` 已经是模型 embedding 空间中的 tensor，不需要 encoder tower。

但为了复用统一的 gather / splice 路径，`EncoderRunner.prepare_mm_inputs()` 会直接把它写入：

```python
self.encoder_cache.encoder_outputs[mm_feature.identifier] = async_tensor_h2d(
    embeds, device=self.device
)
```

所以它也走 `identifier -> encoder output` 的缓存通道。

### 18.7 为什么释放时要考虑 `num_output_placeholders`？

普通 multimodal 释放条件里用了：

```text
request.num_computed_tokens - request.num_output_placeholders
```

原因是 speculative decoding / async scheduling 可能有占位输出 token，后续 rejection 会回退 computed token 语义；只有扣掉 placeholders 后仍然越过 multimodal placeholder 区间，才确认不会再需要该 encoder output。

---

## 19. 生命周期总览图

完整生命周期可以压缩成：

```text
初始化
  → MultiModalBudget 计算 encoder_compute_budget / encoder_cache_size
  → Scheduler 通过 create_manager() 创建 EncoderCacheManager
  → Worker 创建 EncoderCache（mm_features + encoder_outputs）
  → 如配置 EC，Scheduler / Worker 分别创建 EC connector

调度
  → schedule() 初始化 scheduled_encoder_inputs / encoder_compute_budget
  → _plan_encoder_inputs() 扫当前 token window（规划期淘汰在 plan_evictions() 里回滚）
  → check_and_update_cache() 命中则复用
  → can_allocate() 未命中则检查预算和容量
  → _allocate_encoder_inputs()：commit_evictions() → allocate() → connector 回调
  → SchedulerOutput 携带 scheduled_encoder_inputs / free_encoder_mm_hashes /
    encoder_input_updates / encoder_cache_events

执行
  → GPUModelRunner.free_states() 删除 free_encoder_mm_hashes
  → add_requests() / update_encoder_inputs() 维护 mm_features
  → EncoderRunner.prepare_mm_inputs() 组装 mm inputs
  → EncoderRunner.execute_mm_encoder() 执行或 passthrough prompt_embeds
  → encoder_cache.encoder_outputs[identifier] = output
  → EncoderRunner.gather_mm_embeddings() 从 cache 读取
  → 普通 VLM 拼进 inputs_embeds
  → encoder-decoder 放进 model_kwargs["encoder_outputs"]

回收
  → Scheduler.update_from_output() / _update_after_schedule()
  → _free_encoder_inputs() 释放已经消费完的 input 引用
  → 请求 finish / abort / preempt 时 free(request)
  → 无引用条目进入 freeable（同一 request 重复 item 要等最后一次释放）
  → 后续 can_allocate() 容量不足时规划淘汰
  → commit_evictions() 之后 freed 进入下一次 SchedulerOutput.free_encoder_mm_hashes
  → Worker free_states() 物理 pop

失效
  → EngineCore.reset_encoder_cache()
  → Scheduler.reset_encoder_cache()（清账本、推进 epoch、重置 connector、发布 AllECCleared）
  → Executor / Worker / EncoderCache.reset_encoder_cache()
```

---

## 20. 一句话总结

Encoder cache 的生命周期不是“算完立即释放”，而是一个三段式协议：Scheduler 用 `EncoderCacheManager` 维护 identifier 的引用和容量账本（淘汰分规划 / 提交两步），Worker 用 `EncoderCache` 保存真正的 tensor；请求消费完 encoder output 后只释放引用，等未来空间不足时才淘汰 freeable 条目，并通过 `SchedulerOutput.free_encoder_mm_hashes` 让 Worker 删除物理缓存，同时用 `encoder_cache_events` / `ECCacheEvent` 把增删信息发布出去。
