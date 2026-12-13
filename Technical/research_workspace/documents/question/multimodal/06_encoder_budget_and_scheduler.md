# 06. Scheduler 如何调度多模态 encoder input？

源码位置：

- `vllm/multimodal/encoder_budget.py`
- `vllm/multimodal/utils.py`
- `vllm/v1/core/encoder_cache_manager.py`
- `vllm/v1/core/sched/scheduler.py`
- `vllm/v1/core/sched/output.py`
- `vllm/v1/request.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/mm/encoder_cache.py`
- `vllm/v1/worker/gpu/mm/encoder_runner.py`
- `vllm/v1/worker/gpu/model_states/default.py`
- `vllm/v1/worker/gpu/ec_connector.py`
- `vllm/config/ec_manager_config.py`

本问题关注：多模态请求除了 decoder token budget，还可能需要 encoder compute budget 和 encoder cache budget。Scheduler 如何判断本轮哪些 image / video / audio / prompt_embeds 等 encoder input 必须处理，如何把它们写入 `SchedulerOutput.scheduled_encoder_inputs`，以及 encoder cache 命中、cache 容量不足、chunked prefill、外部 encoder cache 这些因素如何影响调度。

---

## 1. 一句话回答

Scheduler 调度多模态请求时，不只看本轮能跑多少 decoder token，还会检查本轮 token window 是否覆盖某个 multimodal placeholder，并同时满足：

```text
1. 这个 encoder input 没有命中本地 encoder cache；
2. 没有被本轮同 identifier 的输入重复调度；
3. 有足够 encoder compute budget（或走外部加载，不消耗本地 compute）；
4. encoder cache 有足够空间保存输出；
5. 如果 disable_chunked_mm_input=True，则不能只覆盖 multimodal item 的一部分。
```

满足条件的 input index 会进入：

```python
SchedulerOutput.scheduled_encoder_inputs: dict[str, list[int]]
```

含义是：

```text
req_id -> 本轮需要执行 encoder 的 mm input 下标列表
```

然后 Worker / `EncoderRunner` 会：

```text
scheduled_encoder_inputs
  → EncoderRunner.prepare_mm_inputs()
  → EncoderRunner.execute_mm_encoder()
  → EncoderCache.encoder_outputs[identifier] = encoder_output
  → EncoderRunner.gather_mm_embeddings()
  → 把 encoder output 拼回本轮 inputs_embeds
  → model forward
```

所以 `scheduled_encoder_inputs` 不是“请求有哪些多模态输入”，而是“本轮哪些多模态输入需要实际跑 encoder”。

---

## 2. 为什么需要 encoder budget

多模态请求里，文本 token 和 encoder input 的成本不是同一类资源。

文本侧调度主要受这些限制：

```text
max_num_batched_tokens
max_num_seqs
KV cache block
max_model_len
prefix cache / chunked prefill / spec decode
```

多模态 encoder 侧还要额外受这些限制：

```text
encoder_compute_budget：本轮最多执行多少 encoder embeddings
encoder_cache_size：GPU 侧最多缓存多少 encoder output
mm item 粒度：一个 image / video / audio 通常要整体跑 encoder
encoder cache 命中：命中后不需要重复执行 encoder
外部 encoder cache：可能只需要加载，不需要本地计算
```

如果只按 decoder token budget 调度，会出现两个问题：

```text
1. Scheduler 可能把大量图片 / 视频同时塞进一轮，导致 encoder compute 或显存峰值失控；
2. Scheduler 可能推进到某个 multimodal placeholder 区间，但对应 encoder output 还不存在，Worker 在 gather_mm_embeddings() 时会 cache miss。
```

因此 vLLM V1 把 encoder input 调度放在 scheduler 里，和 token budget、KV block 分配一起做成一个一致的计划。

---

## 3. 最小主链路

整体链路是：

```text
EngineCoreRequest.mm_features
  → Request.mm_features
  → Scheduler.schedule()
      → token_budget = max_num_scheduled_tokens
      → encoder_compute_budget = max_num_encoder_input_tokens
      → _plan_encoder_inputs()
          → plan_evictions() + _try_schedule_encoder_inputs()
      → scheduled_encoder_inputs[req_id] = [mm_input_id, ...]
      → _allocate_encoder_inputs()
          → commit_evictions() + allocate() + connector 回调
  → SchedulerOutput.scheduled_encoder_inputs
  → Worker / GPUModelRunner.execute_model()
      → finish_requests() / free_states() / add_requests() / update_requests()
      → encoder_input_updates 应用到 EncoderCache.mm_features
  → EncoderRunner.prepare_mm_inputs()
  → EncoderRunner.execute_mm_encoder()
      → model.embed_multimodal(...)
      → EncoderCache.encoder_outputs[identifier] = output
  → EncoderRunner.gather_mm_embeddings()
      → 从 encoder_outputs 按当前 token window 取 embedding
      → 生成 inputs_embeds / is_mm_embed
  → model forward
```

关键边界：

```text
Scheduler 只决定“哪些 encoder input 本轮要处理”；
Worker 才真正执行 encoder，并把输出放入 GPU 侧 EncoderCache。
```

---

## 4. Request 上 encoder input 如何表达

`Request` 定义在 `vllm/v1/request.py` 的 `Request`。

多模态输入挂在：

```python
self.mm_features = mm_features or []
```

相关辅助属性：

```python
@property
def num_encoder_inputs(self) -> int:
    return len(self.mm_features)

@property
def has_encoder_inputs(self) -> bool:
    return self.num_encoder_inputs > 0

def get_num_encoder_embeds(self, input_id: int) -> int:
    assert input_id < len(self.mm_features)
    return self.mm_features[input_id].mm_position.get_num_embeds()
```

每个 `mm_feature` 至少会被 scheduler 使用这些信息：

| 信息 | 用途 |
|---|---|
| `mm_feature.identifier` | encoder cache key，也就是代码里的 `mm_hash` 变量 |
| `mm_feature.modality` | Worker 侧按 modality batch encoder input |
| `mm_feature.data` | Worker 侧实际喂给 encoder 的 multimodal kwargs |
| `mm_feature.mm_position.offset` | placeholder 在 prompt token 序列中的起点 |
| `mm_feature.mm_position.length` | placeholder 覆盖的 token 长度 |
| `mm_feature.mm_position.get_num_embeds()` | encoder output / cache 占用的 embedding 数 |
| `mm_feature.mm_position.get_embeds_indices_in_range()` | 当前 token window 对应 encoder output 的哪段 embedding |

因此 scheduler 并不是直接理解图片或视频内容，而是基于 `mm_features` 中的位置信息、hash 和 embedding 数进行预算与 cache 判断。

另外，`Request` 上还有 `ec_transfer_params`，它由 `sampling_params.extra_args["ec_transfer_params"]` 传入，用于 EC connector 相关路径判断。

---

## 5. MultiModalBudget 如何计算预算

`MultiModalBudget` 定义在 `vllm/multimodal/encoder_budget.py`。

初始化时会做这些事：

```text
1. 创建 multimodal processor（可选带 processor-only cache）；
2. 读取模型支持的 modality limits，分出 tower modalities 和 embed-only modalities；
3. 根据 processor / dummy mm inputs 计算每种 modality 的最大 token 数；
4. 调用 compute_mm_encoder_budget() 得到 encoder_compute_budget 和 encoder_cache_size；
5. 计算每个 prompt / 每个 batch 最多允许多少个 mm item。
```

核心代码：

```python
encoder_compute_budget, encoder_cache_size = compute_mm_encoder_budget(
    scheduler_config,
    active_mm_max_toks_per_item,
)

self.encoder_compute_budget = encoder_compute_budget
self.encoder_cache_size = encoder_cache_size
```

### 5.1 每个 item 最大 token 数

入口是：

```python
def get_mm_max_toks_per_item(processor, mm_counts, cache)
```

优先从 processor info 读取：

```python
max_tokens_per_item = processor.info.get_mm_max_tokens_per_item(
    seq_len=processor.info.ctx.model_config.max_model_len,
    mm_counts=mm_counts,
)
```

如果 processor 没直接提供，则构造 dummy multimodal inputs，再对 placeholder 的 `get_num_embeds()` 求和：

```python
return {
    modality: sum(item.get_num_embeds() for item in placeholders)
    for modality, placeholders in mm_inputs["mm_placeholders"].items()
}
```

### 5.2 active / tower / embed-only modality

`MultiModalBudget` 会区分两类 modality：

```text
tower_modalities：limit > 0、需要经过多模态 encoder tower 的输入；
embed_only_modalities：limit 为 0 且 is_mm_embeds_enabled，只传入预计算 embedding 的输入。
```

当前实现还会把没有独立 placeholder token 的共享 modality 从 `active_mm_max_toks_per_item` 中过滤掉，例如部分模型的 audio/video placeholder 共享场景。

注意：

```text
encoder budget / encoder cache size 使用过滤后的 active modalities 计算；
per-prompt / per-batch 的 mm item 限制只对 tower modalities 计算。
```

对应代码：

```python
# Encoder budget is computed from all active modalities (including
# embedding-only ones that need encoder cache space).
encoder_compute_budget, encoder_cache_size = compute_mm_encoder_budget(
    scheduler_config,
    active_mm_max_toks_per_item,
)

# Per-prompt/per-batch limits are only relevant for tower modalities
for modality, max_toks_per_item in tower_mm_max_toks_per_item.items():
    ...
```

### 5.3 compute_mm_encoder_budget()

`compute_mm_encoder_budget()` 定义在 `vllm/v1/core/encoder_cache_manager.py`。

逻辑是：

```python
max_tokens_per_mm_item = max(mm_max_toks_per_item.values())

encoder_compute_budget = max(
    scheduler_config.max_num_encoder_input_tokens,
    max_tokens_per_mm_item,
)

requested_cache_size = (
    scheduler_config.encoder_cache_size or scheduler_config.max_num_batched_tokens
)
encoder_cache_size = max(requested_cache_size, max_tokens_per_mm_item)
```

也就是说：

```text
encoder_compute_budget 至少要容纳最大的单个 mm item；
encoder_cache_size 也至少要容纳最大的单个 mm item。
```

否则一个合法的单图 / 单视频请求永远无法被调度。如果 `encoder_cache_size` 因为这条规则被抬高，会打一条 warning。

如果 `mm_max_toks_per_item` 为空（所有非文本 modality 都被 `limit_mm_per_prompt` 关掉），直接返回 `(0, 0)` 并提示 encoder cache 不会被初始化。

如果禁用 multimodal input chunking，且最大单 item token 数已经超过 `max_num_batched_tokens`，会直接报错：

```python
if (
    scheduler_config.disable_chunked_mm_input
    and max_tokens_per_mm_item > scheduler_config.max_num_batched_tokens
):
    raise ValueError(...)
```

原因是：禁用 chunking 意味着一个 mm item 对应的 placeholder token 不能拆轮处理。如果单 item 比 batch token budget 还大，就无法形成合法调度。

### 5.4 get_encoder_budget()

`MultiModalBudget.get_encoder_budget()` 返回：

```python
return min(self.encoder_compute_budget, self.encoder_cache_size)
```

这个值用于计算每批最多能放多少个 mm item：

```python
max_encoder_items_per_batch = encoder_budget // max_tokens_per_item
```

也会用于 encoder profiling 时决定 dummy 输入规模（`get_dummy_encoder_profile_inputs()` 等）。

但 Scheduler 每轮真正消耗的 compute budget 用的是 `mm_budget.encoder_compute_budget`，cache 是否够由 `EncoderCacheManager` 单独判断。

---

## 6. Scheduler 初始化 encoder 相关状态

核心代码：

```python
supports_mm_inputs = vllm_config.model_config.supports_multimodal_inputs
mm_budget = (
    MultiModalBudget(vllm_config, mm_registry) if supports_mm_inputs else None
)

self.max_num_encoder_input_tokens = (
    mm_budget.encoder_compute_budget if mm_budget else 0
)
encoder_cache_size = mm_budget.encoder_cache_size if mm_budget else 0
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

含义：

```text
- 非多模态模型：encoder budget = 0，encoder cache size = 0；
- 多模态 decoder-only 模型：使用 EncoderCacheManager；
- encoder-decoder 模型：使用临时的 EncoderDecoderCacheManager；
- 配了 ec_manager_config 时，可以换成自定义 manager 类。
```

`EncoderCacheManager.create_manager()` 会在构造后按 `ec_events_config.enable_ec_cache_events` 设置 `enable_events`，因为自定义 manager 可能只接受 `cache_size`。

Scheduler 还会顺便算出 `max_mm_embeds_per_request`：关闭 chunked prefill 且不是 encoder-decoder / mm-encoder-only 时，等于 `encoder_cache_size`，用于在请求入口就拒绝一个 prompt 内多模态 embedding 总和超限的请求。

encoder-decoder 分支特殊，是因为当前实现把 text-only encoder-decoder 也暂时包装成 multimodal interface，并且 encoder output 还不是按普通 multimodal cache 复用；初始化时还会断言它最多只有一个 modality。

---

## 7. 每轮 schedule() 中 encoder budget 的位置

`schedule()` 每轮开始时：

```python
scheduled_encoder_inputs: dict[str, list[int]] = {}
running_encoder_evictions: dict[str, list[tuple[str, int]]] = {}
num_scheduled_encoder_inputs = 0
encoder_compute_budget = self.max_num_encoder_input_tokens
```

也就是说：

```text
encoder_compute_budget 是每个 scheduler step 重置的 compute 预算；
scheduled_encoder_inputs 是本轮输出给 Worker 的 encoder 执行计划；
running_encoder_evictions 记录 PRIORITY 策略下 running 分支中被规划淘汰的条目，供抢占时回滚。
```

同一轮里，Scheduler 会先调度 RUNNING 队列，再调度 WAITING 队列。两个分支都会在 request 有 encoder input 时调用同一个入口：

```python
self._plan_encoder_inputs(
    request,
    num_computed_tokens,
    num_new_tokens,
    encoder_compute_budget,
    shift_computed_tokens=self.num_prefill_lookahead,
    publication_inputs=publication_inputs,
)
```

`_plan_encoder_inputs()` 只是在外层套一个 `plan_evictions()` 上下文，把 `_try_schedule_encoder_inputs()` 的返回值和一个 `evictions` 列表一起返回，共 6 项：

```text
encoder_inputs_to_schedule,
num_new_tokens,
new_encoder_compute_budget,
external_load_encoder_input,
duplicate_encoder_inputs,
evictions,
```

其中：

| 返回值 | 含义 |
|---|---|
| `encoder_inputs_to_schedule` | 本轮需要本地执行 encoder 的 input index |
| `num_new_tokens` | 可能被 encoder 预算 / cache 限制回退后的 decoder token 数 |
| `new_encoder_compute_budget` | 扣除本轮 encoder input 后剩余的 compute budget |
| `external_load_encoder_input` | 命中外部 encoder cache，需要分配本地 cache 状态但不放入本地执行列表的 input index |
| `duplicate_encoder_inputs` | 本轮已经因为同 identifier 被调度过、只需要补一次引用计数的 input index |
| `evictions` | 规划阶段摘出来的候选淘汰项 |

`plan_evictions()` 的语义是：规划期把候选淘汰项从 `freeable` 摘出来，让本次规划看到“淘汰后的空闲容量”；如果本次请求最终没被调度，`plan_evictions()` 会把它们按 FIFO 顺序放回 `freeable` 头部。只有请求确认被调度后，`commit_evictions()` 才真正淘汰。

---

## 8. _try_schedule_encoder_inputs() 的核心逻辑

`_try_schedule_encoder_inputs()` 的 docstring 已经概括了一个 encoder input 被调度的条件：

```text
- 它的 output token 范围和本轮计算 token 范围重叠；
- 它还没有在 encoder cache 中算好；
- 它不存在于远端 encoder cache；
- 有足够 encoder token budget；
- encoder cache 有空间保存它。
```

函数入口还有一个快速返回：`num_new_tokens == 0` 或 `not request.has_encoder_inputs` 时直接返回原值。

### 8.1 先找本轮 token window 覆盖哪些 mm_features

```python
encoder_window_end = num_computed_tokens + num_new_tokens + shift_computed_tokens
lo, hi = get_mm_features_in_window(
    mm_features,
    start=num_computed_tokens,
    end=encoder_window_end,
)
```

`shift_computed_tokens` 传的是 `self.num_prefill_lookahead`，用于避免投机解码 / MTP 场景下遗漏即将需要的 encoder input。

对于 encoder-decoder 模型，所有 encoder input 都在开头处理，所以强制：

```python
if self.is_encoder_decoder:
    lo = 0
```

如果配了 EC connector、请求带 `ec_transfer_params` 且不是 encoder-decoder，还会先算一个 `cached_inputs` 集合，记录窗口内「本地账本里 embedding 数与请求要求一致」的 input，用于后面判断是否需要重新准入。

### 8.2 本地 encoder cache 命中则跳过执行

对每个 `i in range(lo, hi)`，先取：

```text
start_pos = mm_feature.mm_position.offset
num_encoder_tokens = mm_feature.mm_position.length
num_encoder_embeds = mm_feature.mm_position.get_num_embeds()
item_identifier = mm_feature.identifier
```

encoder-decoder 特判：

```text
如果 is_encoder_decoder 且 num_computed_tokens > 0：
  断言 start_pos == 0，然后 continue（encoder input 已经在第一步算过）。
```

decoder-only 多模态模型会先去重、再查本地 encoder cache：

```python
if item_identifier in mm_hashes_to_schedule:
    # 校验 embedding 数是否一致，然后记入 duplicate_encoder_inputs
    continue

if self.encoder_cache_manager.check_and_update_cache(request, i):
    continue
```

注意 `mm_hashes_to_schedule` 现在是 `dict[str, int]`（identifier → 已调度的 embedding 数），不只是集合。这样同一步内重复出现的同 identifier 可以做一致性校验：

```text
`_reject_on_encoder_cache_embed_mismatch()` 会在
「同一步已调度」或「本地 cache 已有」两种情况下，
比较已知 embedding 数与当前请求要求；
不一致就把请求加入 encoder_cache_mismatch_reqs，并让本函数直接返回空结果。
```

含义是：

```text
同一轮同一个 identifier 只调度一次；
如果 encoder output 已在本地 cache 中，只更新引用关系，不加入 scheduled_encoder_inputs。
```

因此 cache 命中的多模态输入不会触发 encoder 执行，但后续 `gather_mm_embeddings()` 仍会从 GPU 侧 `EncoderCache.encoder_outputs` 读取它。

### 8.3 disable_chunked_mm_input 会阻止半个 item 被调度

如果配置了：

```text
disable_chunked_mm_input=True
```

并且本轮 token window 覆盖不到某个 multimodal item 的结尾，Scheduler 会把 `num_new_tokens` 回退：

```python
if (
    self.scheduler_config.disable_chunked_mm_input
    and not self.is_encoder_decoder
    and (num_computed_tokens + num_new_tokens) < (start_pos + num_encoder_tokens)
):
    if num_computed_tokens < start_pos:
        num_new_tokens = max(
            0, start_pos - (num_computed_tokens + shift_computed_tokens)
        )
    else:
        num_new_tokens = 0
    break
```

直观理解：

```text
如果这轮 token budget 不够覆盖完整图片 / 视频 placeholder，
并且配置禁止 mm input chunking，
那就先只跑到图片 / 视频前面，下一轮再尝试完整处理该 item；
如果 prefix cache 让当前 chunk 已经落在 item 内部，就没有可回退的位置，只能本轮不调度。
```

### 8.4 只在当前范围确实需要 embedding 时才调度

即使 token window 和 mm feature 重叠，也不一定需要 encoder embedding。代码会把 placeholder token range 映射到 embedding range：

```python
start_idx_rel = max(0, num_computed_tokens - start_pos)
end_idx_rel = min(num_encoder_tokens, encoder_window_end - start_pos)
curr_embeds_start, curr_embeds_end = (
    mm_feature.mm_position.get_embeds_indices_in_range(start_idx_rel, end_idx_rel)
)

if curr_embeds_start == curr_embeds_end:
    continue
```

这处理的是某些 placeholder token 不对应真实 embedding 的情况。

### 8.5 encoder compute budget / cache 不足时回退 token 数

真正的预算判断在：

```python
self.encoder_cache_manager.can_allocate(
    request,
    i,
    num_encoder_embeds if load_from_connector else encoder_compute_budget,
    num_embeds_to_schedule,
    pending_evictions=pending_evictions,
)
```

外部加载路径把 `num_encoder_embeds` 当作 budget 传进去，因为外部加载占 cache 空间但不消耗本地 encoder compute。`pending_evictions` 让淘汰在规划期只被“摘出来”，不立即上报给 runner。

如果不能分配，Scheduler 不会硬塞这个 request，而是调整 `num_new_tokens`：

```python
if num_computed_tokens < start_pos:
    num_new_tokens = min(num_new_tokens, start_pos - num_computed_tokens)
else:
    num_new_tokens = 0
break
```

含义分两种：

```text
1. 当前还没走到这个 mm item：
   本轮可以先跑 item 之前的文本 token。

2. 由于 prefix cache 等原因，num_computed_tokens 已经越过了 item 起点，
   但 encoder output 不可用：
   本轮不能调度这个 request，num_new_tokens=0。
```

这就是为什么 `schedule()` 里会把 `num_new_tokens == 0` 解释为：

```text
encoder budget exhausted / encoder cache exhausted
```

### 8.6 EC connector：外部命中、重新准入、发布

EC connector 相关逻辑有三条分支。

第一，publication 路径（mm-encoder-only 场景）：

```python
if publication_inputs is not None and self.ec_connector is not None:
    publication_num_embeds = self.ec_connector.get_cache_publication_rows(request, i)
    if publication_num_embeds is not None:
        publication_inputs.append(i)
        mm_hashes_to_schedule[item_identifier] = num_encoder_embeds
        continue
```

第二，外部加载路径：

```python
needs_readmission = (
    i in cached_inputs
    and self.ec_connector is not None
    and self.ec_connector.requires_encoder_cache_readmission(request, i)
)
load_from_connector = (
    not needs_readmission
    and self.ec_connector is not None
    and self.ec_connector.has_cache_item(item_identifier)
)
```

如果 `needs_readmission` 为真（本地账本认为有、但 runner 侧已经被更早的分配挤掉），本轮不做外部加载，直接走 `can_allocate()` 失败分支，让请求下一轮重新尝试准入。

如果 `load_from_connector` 为真，`can_allocate()` 通过后走：

```python
mm_hashes_to_schedule[item_identifier] = num_encoder_embeds
external_load_encoder_input.append(i)
num_embeds_to_schedule += num_encoder_embeds
continue
```

这类 input 不会加入 `scheduled_encoder_inputs`，因为本轮不需要本地跑 encoder；但稍后还是会调用 `allocate()`，让 scheduler 的本地 cache 状态和外部加载后的 Worker 状态保持一致。

第三，真正本地执行前还要确认这次 encode 有真实输入：

```text
_reject_on_missing_encoder_input() 在 allow_missing_mm_embeddings 打开时，
检查 feature 是只有 placeholder 元数据、还是真的有 encoder 输入；
如果既没有 EC connector 也没有 transferred KV 覆盖它，就把请求判错，
避免在没有像素数据的情况下本地 encode 把 engine core 打挂。
```

### 8.7 真正加入 scheduled_encoder_inputs

最终本地需要执行 encoder 的 input 会走到：

```python
num_embeds_to_schedule += num_encoder_embeds
encoder_compute_budget -= num_encoder_embeds
mm_hashes_to_schedule[item_identifier] = num_encoder_embeds
encoder_inputs_to_schedule.append(i)
```

返回给 `schedule()` 后，RUNNING / WAITING 分支都会写入：

```python
if encoder_inputs_to_schedule:
    scheduled_encoder_inputs[request_id] = encoder_inputs_to_schedule
    encoder_compute_budget = new_encoder_compute_budget
if encoder_inputs_to_schedule or external_load_encoder_input:
    self._allocate_encoder_inputs(
        request,
        encoder_inputs_to_schedule or [],
        external_load_encoder_input,
        duplicate_encoder_inputs,
        evictions,
    )
```

`_allocate_encoder_inputs()` 的顺序是：

```text
1. commit_evictions(pending_evictions)：真正淘汰规划期摘出来的条目；
2. 先处理 external_load_ids，再处理 local_input_ids：
   encoder_cache_manager.allocate(request, input_id)
   ec_connector.on_encoder_cache_allocated(request, input_id, external_load=...)
3. 对 duplicate_input_ids 调 check_and_update_cache()，只补引用计数。
```

---

## 9. EncoderCacheManager 的状态机

`EncoderCacheManager` 定义在 `vllm/v1/core/encoder_cache_manager.py`。

它管理的是 scheduler 侧的 encoder cache 元数据，不直接保存 GPU tensor。GPU tensor 保存在 Worker 的 `EncoderCache`：

```python
self.mm_features: dict[str, list[MultiModalFeatureSpec]] = {}
self.encoder_outputs: dict[str, torch.Tensor] = {}
```

Scheduler 侧主要状态：

| 字段 | 含义 |
|---|---|
| `cache_size` | encoder cache 总容量，单位是 encoder embeddings |
| `num_free_slots` | 当前真实空闲容量 |
| `num_freeable_slots` | 当前可通过驱逐无引用项回收的容量 |
| `cached` | `identifier -> 引用它的 request_id 集合` |
| `num_embeds_by_hash` | `identifier -> 该 entry 的 encoder embeddings 数` |
| `request_cached_ids` | `request_id -> 该请求已持有 cache 引用的 input_id 集合` |
| `request_hash_refs` | `request_id -> identifier -> 该 hash 上未释放的 input_id 个数` |
| `freeable` | 无请求引用、可被驱逐的 `identifier -> num_encoder_embeds` |
| `freed` | 本轮因驱逐产生、需要通知 Worker 删除 tensor 的 identifier |
| `events` | 打开了 EC cache events 后累积的事件 |

### 9.1 check_and_update_cache()

逻辑：

```text
1. 如果 identifier 不在 cached：返回 False；
2. 如果 identifier 在 cached 但当前没有请求引用：从 freeable 移除，并减少 num_freeable_slots；
3. 把当前 request_id 加到引用集合；
4. 把 input_id 加到 request_cached_ids，并同步 request_hash_refs；
5. 返回 True。
```

它的作用是：

```text
命中本地 encoder cache 时，不重新执行 encoder，只更新引用关系。
```

### 9.2 can_allocate()

它同时检查两类约束：

```text
1. 单个 input 的 embedding 数不能超过本轮剩余 encoder_compute_budget；
2. encoder cache 要能容纳这个 input，加上本轮已经准备调度但还没 allocate 的 input。
```

核心判断：

```python
num_embeds = request.get_num_encoder_embeds(input_id)

if num_embeds > encoder_compute_budget:
    return False

num_embeds += num_embeds_to_schedule

if num_embeds <= self.num_free_slots:
    return True

if num_embeds > self.num_freeable_slots:
    return False
```

如果真实空闲不足，但可回收空间足够，会按 oldest-first 逐个 `_evict()`：

```python
while num_embeds > self.num_free_slots:
    mm_hash = next(iter(self.freeable))
    num_free_embeds = self._evict(mm_hash, report=pending_evictions is None)
    if pending_evictions is not None:
        pending_evictions.append((mm_hash, num_free_embeds))
```

注意：

```text
report=False 时只是把条目从 freeable / cached / num_embeds_by_hash 摘出来并归还 num_free_slots，
不写进 freed，也不上报 EC 事件；
真正的上报发生在 commit_evictions()。
```

### 9.3 allocate()

在 scheduler 已经决定调度某个 input 后调用：

```python
self.cached[mm_hash].add(request_id)
self._add_cached_input_id(request_id, input_id, mm_hash)
self.num_free_slots -= num_encoder_embeds
self.num_freeable_slots -= num_encoder_embeds
self._record_event(ECStored([mm_hash], MEDIUM_GPU))
```

它还会用 `num_embeds_by_hash` 记录该 hash 的 embedding 数，并对已有记录做一致性断言。它只是保留 cache 容量和引用关系，不负责实际 encoder 计算。

### 9.4 free() / free_encoder_input()

当请求完成、取消、abort 或调度失败需要回滚时，会释放请求对 encoder input 的引用。

```python
def free(self, request: Request) -> None:
    for input_id in list(self.get_cached_input_ids(request)):
        self.free_encoder_input(request, input_id)
```

`free_encoder_input()` 会把 request 从引用集合移除。如果某个 identifier 没有任何请求引用，就进入 `freeable`，但不会马上物理删除：

```text
无引用 -> freeable；
需要腾空间时 -> can_allocate() 驱逐 -> freed；
SchedulerOutput.free_encoder_mm_hashes -> Worker 删除 GPU tensor。
```

如果同一个 request 在同一个 identifier 上还有未释放的重复 item，这一步会保留引用，等最后一次释放才允许淘汰。

### 9.5 回滚与事件

除了正常的 free，还有三个回滚入口：

```text
try_rollback_allocations(request, input_ids, invalidate=True)：
  撤销尚未执行的分配。只要有任何 hash 被其他 request 引用就整体放弃；
  否则释放这些 input_id、归还 num_free_slots、删掉 cached / num_embeds_by_hash，
  必要时把 hash 追加进 freed 以通知 runner 失效，并丢弃对应的 ECStored 事件。

rollback_pending_loads(request, cancel_pending_load)：
  对本轮 connector 加载且已无存活引用的 hash，先尝试取消加载，再回滚分配。

restore_unused_evictions(evictions)：
  同一步里先淘汰又被回滚的条目，如果最终 batch 还有空间，就把它们放回 freeable，
  并从 freed / ECRemoved 事件里剔除。
```

`get_freed_mm_hashes()` 返回前会过滤掉同一轮内被重新分配的 hash，避免 Worker 删掉还要用的 tensor。

---

## 10. SchedulerOutput 中 encoder 相关字段

`SchedulerOutput` 定义在 `vllm/v1/core/sched/output.py`。

encoder 相关字段：

```python
# req_id -> encoder input indices that need processing.
scheduled_encoder_inputs: dict[str, list[int]]

# list of mm_hash strings associated with the encoder outputs to be
# freed from the encoder cache.
free_encoder_mm_hashes: list[str]

# Request-local CPU payload updates: None releases a consumed input...
encoder_input_updates: dict[str, dict[int, MultiModalKwargsItem | None]]

# Publish these events once this step's worker output is processed...
encoder_cache_events: list[ECCacheEvent] | None = None
encoder_cache_epoch: int = 0

# EC Cache Connector metadata
ec_connector_metadata: ECConnectorMetadata | None = None
```

构造位置在 `Scheduler.schedule()` 里的 `SchedulerOutput(...)`：

```python
scheduler_output = SchedulerOutput(
    ...
    scheduled_encoder_inputs=scheduled_encoder_inputs,
    ...
    free_encoder_mm_hashes=self.encoder_cache_manager.get_freed_mm_hashes(),
    encoder_cache_events=self.encoder_cache_manager.take_events() or None,
    encoder_cache_epoch=self._encoder_cache_epoch,
    encoder_input_updates=self._get_encoder_input_updates(
        num_scheduled_tokens, new_reqs_data, scheduled_encoder_inputs
    ),
    ...
)
```

这里要注意各字段的方向：

```text
scheduled_encoder_inputs：告诉 Worker 本轮要新增哪些 encoder output；
free_encoder_mm_hashes：告诉 Worker 哪些旧 encoder output 可以删除；
encoder_input_updates：告诉 Worker 哪些 item 的 CPU payload 要清掉或放回；
encoder_cache_events：本步处理 worker 输出后要发布的 EC 事件。
```

都由 Scheduler 侧的 `EncoderCacheManager` 决定，但真正 tensor 的新增 / 删除都发生在 Worker 侧。

`_get_encoder_input_updates()` 的逻辑是：

```text
1. 对每个新请求，记录「data 非空且不是 address item」的 input_id 为 pending；
2. 对已调度请求，如果 pending 里没有该 input_id、data 仍有真实 payload，
   就下发一次 payload 更新（running 请求可能回卷但没被重新安装）；
3. 对 pending 里剩下的 input_id，如果不在本轮编码列表里，
   且 placeholder 已经越过 confirmed 进度（num_computed_tokens 扣掉 output placeholders
   和 in-flight tokens），就下发 None 释放这份 CPU payload。
```

---

## 11. Worker 如何消费 scheduled_encoder_inputs

### 11.1 先清理被驱逐的 encoder output

`GPUModelRunner.execute_model()` 在更新状态阶段调用 `free_states()`：

```python
for mm_hash in scheduler_output.free_encoder_mm_hashes:
    self.encoder_cache.free_encoder_cache(mm_hash)
```

也就是说，Scheduler 在 `can_allocate()` / `commit_evictions()` 里标记的 freed hash，会在 Worker 更新状态时真正从 `EncoderCache.encoder_outputs` 删除。

同一步里还会应用 payload 更新：

```python
for req_id, updates in scheduler_output.encoder_input_updates.items():
    self.encoder_cache.update_encoder_inputs(req_id, updates)
```

`EncoderCache.update_encoder_inputs()` 用 `dataclasses.replace()` 替换单个 feature，保持 EngineCore 侧的原始 payload 不变（便于 replay）。

### 11.2 从 scheduled_encoder_inputs 收集 mm kwargs

`EncoderRunner.prepare_mm_inputs()` 定义在 `vllm/v1/worker/gpu/mm/encoder_runner.py`。

核心逻辑：

```python
for req_id, encoder_input_ids in scheduled_encoder_inputs.items():
    mm_features = self.encoder_cache.mm_features[req_id]
    for mm_input_id in encoder_input_ids:
        mm_feature = mm_features[mm_input_id]
        if mm_feature.data is None:
            continue
        if mm_feature.identifier in self.encoder_cache.encoder_outputs:
            continue
        if mm_feature.modality == "prompt_embeds":
            # passthrough
            ...
            continue
        mm_hashes.append(mm_feature.identifier)
        mm_kwargs.append((mm_feature.modality, mm_feature.data))
```

所以 `scheduled_encoder_inputs` 只传 index，不传大对象。Worker 根据自己缓存的 `EncoderCache.mm_features` 找回真正的 multimodal data。

### 11.3 执行 encoder 并写 EncoderCache

`EncoderRunner.execute_mm_encoder()` 定义在同一个文件。

普通多模态输入会按 modality 稳定排序、分批后调用：

```python
batch_outputs = model.embed_multimodal(**mm_kwargs_batch)
```

如果启用了 encoder CUDA graph 并且该 batch 形状被支持，会改走 `cudagraph_manager.execute()`。执行完成后由 `ModelState.execute_mm_encoder()` 写入：

```python
self.encoder_cache.encoder_outputs.update(zip(mm_hashes, encoder_outputs))
```

`prompt_embeds` 是特殊 passthrough modality，不跑 encoder，直接写进 `encoder_outputs`。

### 11.4 从 EncoderCache 拼回主模型输入

`EncoderRunner.gather_mm_embeddings()` 遍历当前 batch 中每个 request 的本轮 token window：

```python
lo, hi = get_mm_features_in_window(
    mm_features,
    start=cur_query_start,
    end=cur_query_end,
)
```

然后按 identifier 从 `encoder_outputs` 取 output；如果缺失且不是 drafter look-ahead 刚好越过已处理边界的情况，会直接报错：

```python
encoder_output = self.encoder_cache.encoder_outputs.get(mm_hash, None)
if encoder_output is None:
    if start_pos + draft_lookahead >= cur_query_end:
        continue
    raise RuntimeError(f"Encoder cache miss for {mm_hash}.")
```

这里的错误检查说明 Scheduler 必须保证：

```text
只要本轮 token window 需要某段 multimodal embedding，
对应 encoder output 要么之前已在 Worker EncoderCache，
要么本轮已通过 scheduled_encoder_inputs 执行并写入 encoder_outputs，
要么通过 EC connector 加载进 encoder_outputs。
```

最后它返回：

```python
return mm_embeds, is_mm_embed
```

主模型输入构造处会把这些 embedding 替换进 token embedding：

```python
inputs_embeds = self.encoder_runner.get_inputs_embeds(
    input_ids_unpadded, mm_embeds, is_mm_embed
)
```

它内部调用：

```python
self.model.embed_input_ids(
    input_ids, multimodal_embeddings=mm_embeds, is_multimodal=is_mm_embed
)
```

---

## 12. RUNNING 和 WAITING 两条调度路径的差异

### 12.1 RUNNING 请求

RUNNING 请求已经在 `self.running` 中。Scheduler 会先给它算本轮 `num_new_tokens`，再尝试 schedule encoder input：

```text
request.num_tokens_with_spec + output_placeholders - request.num_computed_tokens
  → long_prefill_token_threshold
  → token_budget
  → max_model_len
  → Mamba 对齐
  → _plan_encoder_inputs()
  → _reserve_prefill_lookahead()
```

如果 encoder 预算或 cache 使 `num_new_tokens == 0`，当前请求本轮跳过，但 scheduler 会继续尝试后面的 running 请求：

```python
req_index += 1
continue
```

这意味着 RUNNING 队列在 encoder 资源不足时不严格阻塞整个 step。

后续 KV block 分配如果触发抢占，且被抢占请求本轮已经占用了 encoder budget，Scheduler 会把预算加回来；如果它同时是 PRIORITY 策略下的受害者，还会先尝试 `try_rollback_allocations()`：

```python
if (
    preempted_encoder_inputs
    and not self.is_encoder_decoder
    and not self.encoder_cache_manager.try_rollback_allocations(
        preempted_req, preempted_encoder_inputs
    )
):
    # Let the scheduled encode run if another request in this step relies on its output.
    break
```

被抢占请求如果本轮已经被调度过，还会：

```text
rollback_pending_loads()：取消本步 connector 加载中已无存活引用的部分；
删掉 scheduled_encoder_inputs[req_id]；
把该请求已占的 encoder embeddings 加回 encoder_compute_budget。
```

一轮结束时，`restore_unused_evictions()` 会把「因抢占回滚而不再需要的淘汰项」放回 freeable。

### 12.2 WAITING 请求

WAITING 请求需要同时考虑 prefix cache、KVConnector、chunked prefill、是否允许 prefill 延迟等。进入 encoder 调度前，Scheduler 已经得到：

```text
num_computed_tokens = local prefix cache 命中 + external KV 命中
num_new_tokens = request.num_tokens - num_computed_tokens
```

然后调用 `_plan_encoder_inputs()`。

WAITING 分支里有几处额外约束：

```text
1. 关闭 chunked prefill 时，如果 encoder cache 压力导致 num_new_tokens 只能覆盖 prompt 的一部分，
   直接把它置 0，避免把一个必须一次性 prefill 的 prompt 拆开；
2. num_new_tokens == 0 时，如果本轮已经 touch 过 encoder cache 命中，
   调用 encoder_cache_manager.free(request) 退回引用，然后 skip_request() 重新排队，
   避免队首请求卡住后面的请求；
3. KV slot 分配失败时同样调用 encoder_cache_manager.free(request)；
4. encoder-decoder 模型跳过第 2、3 步的 free，因为它们只在调度成功后才 allocate。
```

`ec_transfer_pending` 也在这条路径上生效：如果外部 encoder cache 还没 ready，请求会被跳过并重新排队。

---

## 13. encoder input 与 prefill / decode 的关系

Scheduler 的注释明确说：V1 scheduler 没有独立的 prefill phase / decode phase，而是统一用：

```text
request.num_computed_tokens
request.num_tokens_with_spec
```

来计算本轮还要补多少 token。

多模态 encoder input 也遵循这个统一模型：

```text
如果本轮 token window 覆盖了某个 mm placeholder 对应的 embedding 区间，
那这个 encoder input 必须已经可用。
```

因此：

```text
- prefill 阶段通常会触发 encoder input；
- chunked prefill 可能分多轮逐步走到不同 mm item；
- decode 阶段通常不再触发 encoder input，因为 decode token window 已经越过 prompt multimodal placeholder；
- 但 prefix cache / spec decode lookahead / encoder-decoder 等特殊路径会影响窗口边界。
```

一个典型 chunked prefill 示例：

```text
prompt:
  text_0 ... text_99 [image placeholder: 100 tokens] text_200 ...

step 1:
  token window = [0, 80)
  没覆盖 image，不调度 encoder。

step 2:
  token window = [80, 160)
  覆盖 image placeholder，Scheduler 尝试调度 image encoder。
  如果 budget / cache 足够：scheduled_encoder_inputs[req_id] = [0]
  如果不够且当前还在 image 前：num_new_tokens 回退到 image 起点前。

step 3:
  image encoder output 已在 EncoderCache，后续覆盖 image 剩余区间时不再重复执行 encoder。
```

---

## 14. cache 命中时是否还需要执行 encoder

分三种情况：

| 情况 | 是否进入 scheduled_encoder_inputs | 是否执行 encoder | 说明 |
|---|---:|---:|---|
| 本地 encoder cache 命中 | 否 | 否 | `check_and_update_cache()` 更新引用即可 |
| 本轮同 identifier 已经调度过 | 否 | 否 | 记入 `duplicate_encoder_inputs`，只补引用 |
| 外部 encoder cache 命中 | 否 | 否 | 加入 `external_load_encoder_input`，分配本地 cache 状态，实际加载由 ECConnector 路径处理 |
| 未命中且预算 / cache 足够 | 是 | 是 | 加入 `scheduled_encoder_inputs` |
| 未命中但预算 / cache 不足 | 否 | 否 | 回退 `num_new_tokens` 或本轮不调度该请求 |

重点：

```text
scheduled_encoder_inputs 只表示“本轮本地执行 encoder”。
它不是 encoder cache 中所有可用 input 的列表。
```

---

## 15. encoder-decoder 模型的特殊处理

encoder-decoder 模型默认使用 `EncoderDecoderCacheManager`（`vllm/v1/core/encoder_cache_manager.py`）。

它和普通 `EncoderCacheManager` 的差异是：

```text
- check_and_update_cache() 永远返回 False；
- get_cached_input_ids() 返回所有 input；
- allocate() 只扣 num_free_slots 并把 identifier 记进 allocated；
- get_freed_mm_hashes() 用 to_free / allocated 模拟延迟释放；
- free_encoder_input() 只把 num_free_slots 加回来。
```

Scheduler 侧 `_try_schedule_encoder_inputs()` 对 encoder-decoder 还有特殊判断：

```python
if self.is_encoder_decoder and num_computed_tokens > 0:
    assert start_pos == 0
    continue
```

含义：

```text
encoder-decoder 的 encoder input 应该在 decoder 开始前处理；
一旦已经计算过 decoder token，就认为 encoder input 已经处理过，本轮不再重复调度。
```

Worker 侧也单独处理：

```text
execute_model() 里如果 is_encoder_decoder 且有 scheduled_encoder_inputs，
会 skip_compiled，强制走 eager，因为这一步会动态更新 cross-attention cache；
EncoderDecoderModelState.prepare_inputs_embeds() 用 encoder_runner 跑 encoder，
结果存进 self.encoder_outputs；
prepare_inputs() 返回 {"encoder_outputs": self.encoder_outputs} 交给 decoder。
```

与 decoder-only 多模态模型不同，encoder-decoder 不做 prompt replacement，而是把 `encoder_outputs` 直接传给 decoder。

---

## 16. 一轮调度的具体伪代码

可以把 encoder 相关部分简化为：

```python
def schedule():
    token_budget = max_num_scheduled_tokens
    encoder_compute_budget = max_num_encoder_input_tokens
    scheduled_encoder_inputs = {}
    running_encoder_evictions = {}

    for request in running_then_waiting:
        num_new_tokens = compute_decoder_tokens(request, token_budget)
        evictions = []
        encoder_input_ids = []
        external_load_ids = []
        duplicate_ids = []

        if request.has_encoder_inputs:
            (
                encoder_input_ids,
                num_new_tokens,
                encoder_compute_budget_after,
                external_load_ids,
                duplicate_ids,
                evictions,
            ) = _plan_encoder_inputs(
                request,
                num_computed_tokens=request.num_computed_tokens,
                num_new_tokens=num_new_tokens,
                encoder_compute_budget=encoder_compute_budget,
            )

        if num_new_tokens == 0:
            skip_or_break()

        new_blocks = kv_cache_manager.allocate_slots(request, num_new_tokens)
        if new_blocks is None:
            encoder_cache_manager.free(request)   # 仅 waiting 路径
            skip_or_preempt_or_break()

        num_scheduled_tokens[request_id] = num_new_tokens
        token_budget -= num_new_tokens

        if encoder_input_ids:
            scheduled_encoder_inputs[request_id] = encoder_input_ids
            encoder_compute_budget = encoder_compute_budget_after
        if encoder_input_ids or external_load_ids:
            _allocate_encoder_inputs(
                request, encoder_input_ids, external_load_ids, duplicate_ids, evictions
            )

    return SchedulerOutput(
        num_scheduled_tokens=num_scheduled_tokens,
        scheduled_encoder_inputs=scheduled_encoder_inputs,
        free_encoder_mm_hashes=encoder_cache_manager.get_freed_mm_hashes(),
        encoder_cache_events=encoder_cache_manager.take_events() or None,
        encoder_input_updates=get_encoder_input_updates(...),
    )
```

这个伪代码体现了几个关键顺序：

```text
1. 先试探 encoder input 是否可调度（含规划期淘汰），再真正分配 KV block；
2. 只有请求最终被调度后，才 commit 淘汰、写入 scheduled_encoder_inputs 并 allocate encoder cache；
3. 被抢占 / 失败时要回滚 encoder cache 引用、预算和淘汰项。
```

---

## 17. 最容易混淆的点

### 17.1 encoder_compute_budget 和 encoder_cache_size 不是同一个东西

```text
encoder_compute_budget：限制一轮能算多少 encoder embedding；
encoder_cache_size：限制可以缓存多少 encoder output。
```

`can_allocate()` 会同时看 compute budget 和 cache 空间，但 compute budget 每轮重置，cache 空间跨请求 / 跨 step 保持状态。

### 17.2 scheduled_encoder_inputs 不包含 cache 命中的输入

命中本地 cache 的 input 已经可用，不需要 Worker 再跑 encoder，所以不会进入 `scheduled_encoder_inputs`。

但 `gather_mm_embeddings()` 仍会在本轮需要这些 embedding 时从 `EncoderCache.encoder_outputs` 读取。

### 17.3 Scheduler 侧 cache manager 不保存 tensor

Scheduler 侧只维护：

```text
hash、引用关系、容量、可驱逐集合、需要释放的 hash 列表、待发布事件。
```

Worker 侧才保存：

```python
self.encoder_cache.encoder_outputs[identifier] = torch.Tensor
```

### 17.4 cache 驱逐是延迟物理删除

`can_allocate()` 中驱逐 freeable 项时，只是：

```text
从 Scheduler 元数据删除；
把 identifier 放进 freed（规划期则先只放进 pending_evictions）。
```

真正的 GPU tensor 删除发生在 Worker 收到：

```python
scheduler_output.free_encoder_mm_hashes
```

之后。

### 17.5 token budget 不够时可能先跑到 mm item 前

如果当前 step 不能处理某个 encoder input，Scheduler 不一定完全跳过 request。只要当前位置还没到 mm item 起点，它可以把 `num_new_tokens` 回退到 `start_pos` 前，先处理纯文本部分。

### 17.6 prefix cache 可能让问题更严格

如果 prefix cache 让 `num_computed_tokens` 已经越过了某个 multimodal placeholder，但 encoder output 又不在 cache 中，那么 Scheduler 不能只跑后续 token，因为 Worker 会在拼 embedding 时 cache miss。此时 `_try_schedule_encoder_inputs()` 会把 `num_new_tokens` 置 0。

---

## 18. 总结

多模态 encoder input 的调度可以理解成 Scheduler 对 token window 的额外校验：

```text
本轮要计算的 token 区间中，凡是需要 multimodal embedding 的地方，
Scheduler 必须保证对应 encoder output 已经存在，或本轮会被执行 / 加载。
```

实现上分三层：

```text
预算层：
  MultiModalBudget / compute_mm_encoder_budget
  计算每轮 encoder compute 上限和 encoder cache 容量。

调度层：
  Scheduler._plan_encoder_inputs() / _try_schedule_encoder_inputs()
  根据 token window、cache 命中、ECConnector、compute budget、cache space 决定 input index，
  并把淘汰决策分成「规划」和「提交」两步。

执行层：
  SchedulerOutput.scheduled_encoder_inputs
    → EncoderRunner.prepare_mm_inputs()
    → EncoderRunner.execute_mm_encoder()
    → EncoderRunner.gather_mm_embeddings()
  把 encoder output 写入 EncoderCache，并拼回模型输入。
```

最终，`scheduled_encoder_inputs` 是连接调度层和执行层的核心字段：

```text
它只记录“本轮需要本地执行 encoder 的 input index”，
不记录已经 cache 命中的 input，
也不直接携带图片 / 视频数据。
```
