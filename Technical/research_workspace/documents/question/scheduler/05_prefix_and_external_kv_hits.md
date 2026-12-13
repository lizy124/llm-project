# 05. prefix cache / 外部 KV cache 命中了多少 token？

源码文件：`vllm/v1/core/sched/scheduler.py`

本问题关注：Scheduler 在把 waiting 请求调度进 running 之前，如何判断本地 prefix cache 命中了多少 token、外部 KV cache 又额外命中了多少 token，以及这些命中结果如何影响本轮要计算的 `num_new_tokens`、KV block 分配和 KV Connector metadata。

一句话概括：

```text
waiting 请求第一次被调度时，Scheduler 先查本地 prefix cache，
再把 block 对齐后的本地命中 token 数传给 KV Connector 查询外部额外命中，
最终用：

num_computed_tokens = num_new_local_computed_tokens + num_external_computed_tokens

表示已经可复用的 token 数，
再用：

num_new_tokens = request.num_tokens - num_computed_tokens

表示本轮还需要本地模型实际计算的 token 数。
```

---

## 1. 一句话回答

prefix cache / 外部 KV cache 命中逻辑发生在 waiting 请求调度阶段。

入口条件是：

```python
if request.num_computed_tokens == 0:
```

源码文件：`vllm/v1/core/sched/scheduler.py`

也就是说，只有请求还没有任何已计算进度时，Scheduler 才会执行这一轮本地 prefix cache 和外部 KV cache 查询。

核心流程是：

```text
waiting request
  → 查询本地 prefix cache
  → 得到 num_new_local_computed_tokens 和 shared_prefix_boundary
  → 如果有 KV Connector，用 block 对齐的本地命中查询外部 KV cache
  → 得到 num_external_computed_tokens 和 load_kv_async
  → 合并为 num_computed_tokens
  → 用 request.num_tokens - num_computed_tokens 计算剩余要 prefill 的 token
  → 分配 KV block
  → 必要时通知 connector 构造远端 KV load metadata
```

核心源码是：

```python
(
    new_computed_blocks,
    num_new_local_computed_tokens,
    request.shared_prefix_boundary,
    hit_diverged,
) = self._get_local_prefix_cache_hit(request, max_cache_hit_length)

ext_tokens, load_kv_async = (
    self.connector.get_num_new_matched_tokens(
        request, block_aligned_local
    )
)

num_computed_tokens = (
    num_new_local_computed_tokens + num_external_computed_tokens
)
```

最终效果是：

```text
cache 命中越多，本轮要实际计算的 num_new_tokens 越少；
如果外部 KV 支持 async load，本轮甚至可以 num_new_tokens = 0，只发起远端 KV 加载。
```

---

## 2. 这个逻辑只在 waiting 调度阶段发生

running 请求已经进入执行流，它本轮要继续计算多少 token，主要看：

```python
request.num_tokens_with_spec + request.num_output_placeholders - request.num_computed_tokens
```

而 prefix cache / external KV cache 查询主要发生在 waiting 请求第一次进入 running 之前。

对应 `Scheduler.schedule()` 的 waiting 调度阶段：

```python
# Get already-cached tokens.
if request.num_computed_tokens == 0:
```

这里的含义是：

```text
只有当请求还没有已计算 token 时，才需要查询 prefix cache / external KV cache；
如果 request.num_computed_tokens 已经大于 0，说明这个请求已经有可用进度，
例如 async KV recv 完成后重新回来，就不再重复查询。
```

对应的 else 分支是：

```python
else:
    # KVTransfer: WAITING reqs have num_computed_tokens > 0
    # after async KV recvs are completed.
    new_computed_blocks = self.kv_cache_manager.empty_kv_cache_blocks
    num_new_local_computed_tokens = 0
    num_computed_tokens = request.num_computed_tokens
    effective_computed_tokens = num_computed_tokens
```

也就是说：

```text
request.num_computed_tokens == 0：
  第一次调度，查询本地 / 外部 cache。

request.num_computed_tokens > 0：
  通常是 KVTransfer / async recv 完成后的请求，复用已有进度，不重复查 cache。
```

---

## 3. 本地 prefix cache 查询入口

普通本地 prefix cache 查询是：

```python
blocks, num_local, shared_prefix_boundary = (
    self.kv_cache_manager.get_computed_blocks(request, max_cache_hit_length)
)
```

`KVCacheManager.get_computed_blocks()` 当前返回三个值：

```python
def get_computed_blocks(
    self, request: Request, max_cache_hit_length: int | None = None
) -> tuple[KVCacheBlocks, int, int]:
```

源码文件：`vllm/v1/core/kv_cache_manager.py`

它返回三个值：

| 返回值 | 含义 |
|---|---|
| `new_computed_blocks` | 本地 prefix cache 命中的 KV blocks |
| `num_new_local_computed_tokens` | 本地 prefix cache 命中的 token 数 |
| `shared_prefix_boundary` | 稀疏保留组（Mamba / sliding window）尚未缓存、需要在 chunk 边界停下的共享前缀位置；普通模型为 0 |

函数注释说：

```python
# A tuple containing:
# - A list of blocks that are computed for the request.
# - The number of computed tokens.
# - `shared_prefix_boundary`: the block-aligned token position of
#   a shared prefix that a sparse-retention group (Mamba / sliding
#   window) has not cached yet (Marconi-style APC), or 0 if none.
```

因此，本地 prefix cache 的回答是：

```text
这个请求的前缀中，有多少 token 的 KV 已经在本地 vLLM KV Cache 里，可以直接复用。
```

`_get_local_prefix_cache_hit()` 是 Scheduler 侧的薄封装：普通模型直接把 `get_computed_blocks()` 的结果补一个 `hit_diverged=False` 返回；只有 connector 声明支持 divergent local hybrid hit 时，才走 `get_computed_blocks_for_connector()`。

---

## 4. 什么时候不会查本地 prefix cache

`get_computed_blocks()` 里有一个前置判断：

```python
if not self.prefix_cache_lookup_enabled(request):
    return self.empty_kv_cache_blocks, 0, 0
```

`prefix_cache_lookup_enabled()` 的定义是：

```python
return self.enable_caching and request.prefix_cache_hit_limit != 0
```

也就是说，以下情况本地 prefix cache 命中直接为 0：

```text
1. prefix caching 没启用；
2. request.prefix_cache_hit_limit == 0，
   即 sampling / pooling 参数里开启了 skip_reading_prefix_cache。
```

源码注释解释了 `skip_reading_prefix_cache` 的典型来源：

```python
# which happens when the request requires prompt logprobs
# or calls a pooling model with all pooling
```

`Request.get_prefix_cache_hit_limit()` 会把这类请求映射为 0；prompt logprobs / prompt logprob token ids 场景则会映射为首个需要打分的 prompt 行。

所以即使 KV Cache 里可能存在相同前缀，如果该请求不能读 prefix cache，也会返回：

```text
new_computed_blocks = empty
num_new_local_computed_tokens = 0
```

---

## 5. 为什么 full cache hit 也要重算最后一个 token

本地 prefix cache 查询时，最大命中长度由：

```python
max_cache_hit_length = request.get_max_cache_hit_length(max_cache_hit_length)
```

`Request.get_max_cache_hit_length()` 的定义是：

```python
limits = (self.num_tokens - 1, self.prefix_cache_hit_limit, bound)
return min(limit for limit in limits if limit is not None)
```

注释解释：

```python
# When all tokens hit the cache, we must recompute the last token
# to obtain logits. Thus, set max_cache_hit_length to prompt_length - 1.
```

意思是：

```text
即使请求的全部 prompt KV 都在 cache 里，
Scheduler 也不能直接认为本轮完全不用算。
为了采样下一个 token，需要至少重新计算最后一个 token 的 logits。
```

所以本地 prefix cache 的最大命中长度通常是：

```text
request.num_tokens - 1
```

而不是：

```text
request.num_tokens
```

这也解释了为什么：

```text
一个看起来 100% 命中的 prompt，仍可能需要本地计算 1 个 token 或一个 block 对齐后的 token 范围。
```

源码注释还提到，由于 `allocate_slots()` 要求 `num_computed_tokens` block-size aligned，最后一个 token 的重算可能触发整个 block 的重算。

---

## 6. 本地 prefix cache 如何找最长命中

普通路径中，`get_computed_blocks()` 调用：

```python
computed_blocks, num_new_computed_tokens, num_uncached = (
    self.coordinator.find_longest_cache_hit(
        request.block_hashes, max_cache_hit_length, request.num_tokens
    )
)
```

这里的输入是：

| 参数 | 含义 |
|---|---|
| `request.block_hashes` | 请求 token 按 block 形成的 hash，用于 prefix cache 查找 |
| `max_cache_hit_length` | 最多允许命中的 token 长度，通常是 `request.num_tokens - 1`，并受 `prefix_cache_hit_limit` 与外部 bound 收紧 |
| `request.num_tokens` | 请求长度，用于在 hybrid / sparse 场景下判断共享前缀边界 |

输出是：

```text
从请求开头开始，最长连续可复用的本地 KV blocks，
它们对应的 token 数，以及尚未被稀疏保留组缓存的共享前缀长度。
```

`shared_prefix_boundary` 由这两部分相加得到：

```python
shared_prefix_boundary = (
    num_new_computed_tokens + num_uncached if num_uncached else 0
)
```

注意是“prefix” cache，所以它关心的是从开头连续命中，而不是任意中间片段命中。

---

## 7. prefix cache stats 如何记录

Scheduler 在 block 分配成功后，通过 KV Cache Manager 记录本地 prefix cache 统计：

```python
if did_prefix_cache_lookup:
    self.kv_cache_manager.record_prefix_cache_stats(
        request, num_new_local_computed_tokens
    )
```

源码文件：`vllm/v1/core/kv_cache_manager.py`

```python
def record_prefix_cache_stats(self, request: Request, num_hits: int) -> None:
    # Don't count a request that skipped the cache lookup.
    if not self.collect_stats or not self.prefix_cache_lookup_enabled(request):
        return
    assert self.prefix_cache_stats is not None
    self.prefix_cache_stats.record(
        num_tokens=request.num_tokens,
        num_hits=num_hits,
        preempted=request.num_preemptions > 0,
    )
```

这里统计的是：

```text
本地 prefix cache 查询了多少 token，命中了多少 token，
以及这个请求是否是被抢占后重新调度的请求。
```

`preempted` 很重要，因为被抢占请求重新调度时，可能通过 prefix cache 复用之前已经计算并缓存的 blocks。

如果启用了 KV Connector，并且之前算完的 KV 已经被外部 KV 池 / 远端 KV 系统保存，PREEMPTED 请求重新进入 waiting 调度时也会继续走 `get_num_new_matched_tokens()`。这时 connector 可以返回 `num_external_computed_tokens`，必要时触发 `load_kv_async=True`，先把远端 KV 加载回本地 blocks，再恢复调度。

因此抢占后的恢复不是只能重算：

```text
PREEMPTED / num_computed_tokens = 0
  → 查询本地 prefix cache
  → 查询外部 KV Connector
  → 命中则复用或异步加载 KV
  → 未命中部分再重新 prefill
```

---

## 8. Hybrid + Mamba + Connector 的特殊本地命中路径

当配置了 KV Connector，并且 connector 声明支持 divergent local hybrid hit 时，Scheduler 会走：

```python
if connector is not None and connector.supports_divergent_local_hybrid_hits:
    return self.kv_cache_manager.get_computed_blocks_for_connector(
        request, max_cache_hit_length
    )
```

`get_computed_blocks_for_connector()` 只在 Hybrid + Mamba 且存在 full-attention group 时才做特殊处理：

```python
coordinator = self.coordinator
if not (
    self.kv_cache_config.has_mamba_layers
    and isinstance(coordinator, HybridKVCacheCoordinator)
    and coordinator.full_attention_group_id is not None
):
    return *self.get_computed_blocks(request, max_cache_hit_length), False
```

否则它按 group 独立查询：

```python
computed, per_group_hits = coordinator.find_longest_cache_hit_per_group(
    request.block_hashes, max_cache_hit_length, request.num_tokens
)
```

然后取 full-attention group 的命中长度作为本地命中：

```python
num_local = per_group_hits[fa_group_id]
```

源码注释解释：

```text
Report the full-attention hit as the local prefix - the connector
transfers the remaining suffix and the Mamba state is transferred
unconditionally by nixl's `_apply_prefix_caching`.
```

这里的关键点是：

```text
Hybrid/Mamba 下，不同 group 的 cache 命中可能不同；
Scheduler 用 full-attention 命中长度告诉 connector 本地已经命中了多少，
connector 再基于它计算外部还需要补多少。
避免重新传输 D-side 已经缓存的 FA blocks；
Mamba state 仍由 worker 侧 _apply_prefix_caching 无条件处理。
```

如果某个 lagging group 的命中反而比 full attention 更深，说明 full-attention blocks 已被驱逐，此时会回退到所有 group 都能同意的边界：

```python
if any(hit > per_group_hits[fa_group_id] for hit in per_group_hits):
    return *self.get_computed_blocks(request, max_cache_hit_length), False
```

返回值第四个字段 `hit_diverged` 表示 `min(per_group_hits) < num_local`，即更深的本地命中需要 connector 补 Mamba state 才有效。

这属于特殊模型路径，普通 decoder-only full attention 模型一般走 `get_computed_blocks()`。

---

## 9. Mamba 下的 shared prefix boundary

在 Hybrid / Mamba 场景中，`get_computed_blocks()` 会把 `shared_prefix_boundary` 写回请求：

```python
request.shared_prefix_boundary
```

这个值后续传给：

```python
self._mamba_block_aligned_split(
    request,
    num_new_tokens,
    num_new_local_computed_tokens,
    num_external_computed_tokens,
)
```

它不是外部 KV 命中数，而是 Mamba / Marconi-style APC 逻辑使用的提示：

```text
如果存在足够长的尚未缓存公共前缀，
Scheduler 可以把本轮 chunk 切到公共前缀边界，
优先把公共前缀缓存起来。
```

在 `_mamba_block_aligned_split()` 内部，这个位置作为 `junction`，并在 `start < junction < end` 时成为 chunk 的强制停止点（按 block 对齐或按 prompt 内 junction 处理）。

因此它属于 prefix cache 调度优化的辅助信息。

---

## 10. 外部 KV cache 查询入口

如果配置了 KV Connector，Scheduler 会在本地 prefix cache 之后查询外部 KV cache：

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

这个接口返回两个值：

| 返回值 | 含义 |
|---|---|
| `ext_tokens` | 外部 KV cache 额外命中的 token 数；如果是 `None` 表示暂时无法确定 |
| `load_kv_async` | 是否通过异步方式从外部加载这些 KV |

注意，传给 connector 的第二个参数是：

```text
block_aligned_local
```

也就是本地 prefix cache 已经命中的 token 数，向下对齐到 block 边界。

这非常关键：

```text
外部 KV cache 不应该重复计算本地已经命中的部分；
它返回的是相对本地命中之外的额外命中。
向下对齐是为了让严格更长的远端命中可以覆盖本地 sub-block tail，
而不触发 copy-on-write。
```

`request.skip_reading_external_kv` 在 `prefix_cache_hit_limit` 非空时为真，即被限制读缓存长度的请求只复用本地 prefix cache，不查外部 KV。

### 10.1 partial tail 的三种处理

拿到 `ext_tokens` 后，Scheduler 会结合本地命中是否落在 block 中间做决策：

```text
partial_tail 且 ext_tokens > partial_tail：
  远端命中严格超过完整本地命中，
  用 truncate_computed_blocks() 截掉本地 partial block，
  num_new_local_computed_tokens 回退到 block 对齐值，
  num_external_computed_tokens = ext_tokens。

partial_tail 且 ext_tokens <= partial_tail：
  保留本地 sub-block tail，不加载外部 KV，
  num_external_computed_tokens = 0，
  load_kv_async 清零。

没有 partial tail：
  num_external_computed_tokens = ext_tokens。
```

如果 `hit_diverged` 且最终 `num_external_computed_tokens == 0`，Scheduler 会重新用 `get_computed_blocks()` 把边界调和到所有 group 都同意的位置，避免更深本地命中的 resume 边界没有有效 Mamba state。

---

## 11. 外部命中数为什么叫 `num_external_computed_tokens`

Scheduler 拿到 connector 返回值后：

```python
num_external_computed_tokens = ext_tokens
```

之后合并：

```python
num_computed_tokens = (
    num_new_local_computed_tokens + num_external_computed_tokens
)
```

这里把外部 KV cache 命中的 token 也叫 computed tokens，因为从 Scheduler 的角度看：

```text
这些 token 的 KV 已经存在，不需要本轮本地模型 forward 再计算。
```

但它们和本地 prefix cache 有区别：

| 类型 | KV 在哪里 | 本轮是否需要本地计算 | 是否需要本地 block |
|---|---|---|---|
| 本地 prefix cache hit | 本地 vLLM KV Cache | 不需要 | 已有 cached blocks |
| 外部 KV cache hit | 外部 KV 系统 / CPU / 远端 | 不需要重新计算 | 需要分配本地 blocks 接收或映射 |
| 未命中 token | 没有 KV | 需要本地 forward | 需要新 blocks |

所以外部 KV 命中节省的是模型计算，但通常仍然会涉及本地 KV block 分配和 KV 传输。

---

## 12. 外部 KV 查询可能返回 `None`

connector 可以返回：

```python
ext_tokens is None
```

Scheduler 对应处理是：

```python
if ext_tokens is None:
    # The request cannot be scheduled because
    # the KVConnector couldn't determine
    # the number of matched tokens.
    skip_request(request_queue)
    continue
```

含义：

```text
connector 暂时还不能回答这个请求外部命中了多少 token；
Scheduler 不会猜测，也不会阻塞整个 waiting 队列；
而是把请求临时放回原队列，后续再问。
```

这类请求不一定是 blocked status。它可能仍然是：

```python
RequestStatus.WAITING
```

只是当前本轮因为外部 KV 查询不确定而被跳过。

---

## 13. 外部 KV 查询统计

如果 connector 返回了确定结果，Scheduler 会记录外部查询统计需要的两个值：

```python
connector_prefix_cache_queries = (
    request.num_tokens - num_new_local_computed_tokens
)
connector_prefix_cache_hits = num_external_computed_tokens
```

含义是：

```text
外部 KV cache 查询范围 = request.num_tokens - 本地已命中 token 数；
外部 KV cache 命中数 = connector 返回的额外命中 token 数。
```

分配 block 成功后，如果统计对象存在且本轮不是 deferred load，会记录：

```python
self.connector_prefix_cache_stats.record(
    num_tokens=connector_prefix_cache_queries,
    num_hits=connector_prefix_cache_hits,
    preempted=preempted,
    hits_by_source=(
        self.connector.get_external_cache_hit_sources(
            request, connector_prefix_cache_hits
        )
        if connector_prefix_cache_hits and not preempted
        else None
    ),
)
```

其中 `preempted = request.num_preemptions > 0`，`hits_by_source` 让 connector 进一步报告命中来自哪一层缓存。

这说明外部 KV cache 的统计是在：

```text
查询得到确定命中数，并且本轮 block 分配成功后记录。
```

如果本轮走了 async scheduling 下的 deferred load，这条统计会推迟到 `_drain_deferred_loads()` 中补记。

---

## 14. 一个例子：本地与外部命中如何合并

假设：

```text
request.num_tokens = 10000
本地 prefix cache 命中 = 3000
外部 KV cache 总共可覆盖到 8000
```

Scheduler 先得到：

```text
num_new_local_computed_tokens = 3000
```

3000 是 block 对齐的，因此调用 connector：

```python
get_num_new_matched_tokens(request, 3000)
```

connector 应返回“相对本地额外命中”：

```text
num_external_computed_tokens = 5000
```

最终：

```text
num_computed_tokens = 3000 + 5000 = 8000
num_new_tokens = 10000 - 8000 = 2000
```

也就是说，本轮只需要本地 prefill 剩下 2000 token。

---

## 15. `num_computed_tokens` 必须不超过请求 token 数

合并本地和外部命中后，有一个断言：

```python
assert num_computed_tokens <= request.num_tokens
```

这保证：

```text
本地命中 + 外部命中，不能超过请求当前已有 token 总数。
```

如果 connector 返回的是“总命中数”而不是“外部额外命中数”，就可能导致：

```text
num_new_local_computed_tokens + num_external_computed_tokens > request.num_tokens
```

因此 connector 接口语义必须清楚：

```text
get_num_new_matched_tokens(request, local_hit)
返回的是 local_hit 之后额外可用的 token 数。
```

---

## 16. prefill stats 如何记录 local / external 命中

如果请求带有 prefill stats，并且这是首次调度（未被抢占过）：

```python
# Track first scheduled prefill, not post-preemption repeat prefills
if request.prefill_stats and request.num_preemptions <= 0:
    assert num_computed_tokens <= request.num_prompt_tokens
    request.prefill_stats.set(
        num_prompt_tokens=request.num_prompt_tokens,
        num_local_cached_tokens=num_new_local_computed_tokens,
        num_external_cached_tokens=num_external_computed_tokens,
    )
```

这说明 Scheduler 会把三类信息记录到请求统计里：

```text
prompt 总 token 数；
本地 prefix cache 命中的 token 数；
外部 KV cache 命中的 token 数。
```

也就是说，这里的 prefill stats 更关注第一次进入 prefill 时的 cache 命中，而不是每次被抢占后重复 prefill 的命中。

---

## 17. 命中结果如何影响本轮 `num_new_tokens`

普通 waiting 请求会用：

```python
num_new_tokens = request.num_tokens - num_computed_tokens
```

所以：

```text
本地 / 外部命中越多，num_computed_tokens 越大；
num_computed_tokens 越大，本轮要实际计算的 num_new_tokens 越小。
```

几个例子：

```text
prompt = 10000
无缓存命中：
  num_computed_tokens = 0
  num_new_tokens = 10000

本地命中 3000：
  num_computed_tokens = 3000
  num_new_tokens = 7000

本地命中 3000，外部额外命中 5000：
  num_computed_tokens = 8000
  num_new_tokens = 2000
```

这就是 KVPool / 外部 KV cache 对 Scheduler 的核心价值：

```text
把原本要消耗 GPU forward 的 token，转换成已经 computed 的 token。
```

---

## 18. external KV async load 时 `num_new_tokens = 0`

如果 connector 返回：

```text
load_kv_async = True
```

Scheduler 会走特殊路径：

```python
if load_kv_async:
    # KVTransfer: loading remote KV, do not allocate for new work.
    assert num_external_computed_tokens > 0
    num_new_tokens = 0
```

含义：

```text
本轮不做本地模型 forward；
本轮只负责为外部 KV load 分配本地 block，
并让 connector / worker 后续把远端 KV 加载进来。
```

这时虽然不消耗 token budget 做计算，但仍然需要分配 KV blocks。

async KV load 还会做两件事：

```text
临时禁用 speculative lookahead slots：
  effective_lookahead_tokens = 0；
在分配前用 _inflight_prefill_reserved_blocks() + _spec_decode_step_blocks
计算 reserved_blocks，避免 async load 占满可用空间。
```

后续分配时会传：

```python
delay_cache_blocks=load_kv_async
```

表示：

```text
这些 blocks 是给异步 KV transfer 用的，暂时延迟正式 cache。
```

同时会传 `skip_zeroing_group_ids`，让 async load 将要写入的 group 不被并发清零。

---

## 19. external KV async load 不会直接进入 running

async load 分配 block 成功后：

```python
if load_kv_async:
    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    self._kv_transfer_req_ids.add(request.request_id)
    request.num_computed_tokens = num_computed_tokens
    self._reserve_parked(request)
    self._set_kv_fetch_stage(request, KV_FETCH_IN_PROGRESS)
    skip_request(request_queue)
    continue
```

也就是说：

```text
外部 KV async load 请求不会 append 到 self.running；
它会进入 WAITING_FOR_REMOTE_KVS，并由 skip_request() 放回 kv_holding_waiting。
```

它的状态迁移是：

```text
WAITING
  → 本地/外部 cache 查询
  → load_kv_async=True
  → allocate_slots(delay_cache_blocks=True)
  → WAITING_FOR_REMOTE_KVS
  → kv_holding_waiting
```

Worker 完成加载后，会在后续输出中报告 `finished_recving`，Scheduler 再把请求状态恢复成 `WAITING` 或 `PREEMPTED`。这里恢复的是 `request.status`；请求仍从 `kv_holding_waiting` 队头继续尝试调度。

`_kv_transfer_req_ids` 非空会让 `SchedulerOutput.has_pending_kv_transfers` 为真，提示 Worker 在 step 之间轮询 connector 的传输完成情况。

---

## 20. async KV load 完成后如何更新命中结果

当 async KV load 完成后，Scheduler 会调用：

```python
_update_waiting_for_remote_kv(request)
```

这个函数里会真正 cache blocks：

```python
self.kv_cache_manager.cache_blocks(request, request.num_computed_tokens)
```

如果加载失败（请求在 `failed_recving_kv_req_ids` 中），`request.num_computed_tokens` 已在 `_update_requests_with_invalid_blocks()` / `_handle_failed_recving()` 中修正：

```text
num_computed_tokens > 0：
  只 cache 已成功加载的部分，并按需记录剩余 block 需要清零。

num_computed_tokens == 0：
  释放已分配的 blocks，允许重试时命中本地 cache。
```

如果完整 prompt 都从远端命中，还要回退一个 token：

```python
if request.num_computed_tokens == request.num_tokens:
    request.num_computed_tokens = request.num_tokens - 1
```

原因和本地 full prefix hit 一样：

```text
即使远端 KV 覆盖了整个 prompt，
为了采样下一个 token，也需要重新计算最后一个 token 的 logits。
```

另外，如果启用了 SWA bounded replay 且这次 load 没有带回窗口，`_mark_prefix_replay()` 会把命中末尾的 replay 窗口计为需要重算，并回退 `num_computed_tokens`。

---

## 21. 命中结果如何传入 `allocate_slots()`

无论是本地命中还是外部命中，最终都要参与 KV block 分配。

waiting 请求调用：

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

这些参数的含义是：

| 参数 | 含义 |
|---|---|
| `num_tokens_past_hit` | 本轮需要本地模型实际计算、且落在命中范围之外的 token 数 |
| `num_new_computed_tokens` | 本地 prefix cache 命中的 token 数 |
| `new_computed_blocks` | 本地 prefix cache 命中的 KV blocks |
| `num_external_computed_tokens` | 外部 KV cache 额外命中的 token 数 |
| `delay_cache_blocks` | 是否异步加载外部 KV，延迟正式 cache blocks |
| `skip_zeroing_group_ids` | 会被 async load 写入的 group，暂不清零 |

所以 `allocate_slots()` 不是只为未命中 token 分配 block。它还要把：

```text
本地已命中的 blocks 接到请求上；
为外部命中的 token 分配接收 blocks；
为本轮新计算 token 分配新 blocks。
```

当 chunk 完全落在 replay 范围内时，`num_tokens_past_hit` 可以是 0，此时分配仍然有效，因为它需要“接管”已命中的 computed blocks。

---

## 22. local / external blocks 在 KVCacheManager 里的处理

`KVCacheManager.allocate_slots()` 会把命中信息交给 coordinator。

coordinator 中有：

```python
def allocate_new_computed_blocks(
    self,
    request_id: str,
    new_computed_blocks: tuple[Sequence[KVCacheBlock], ...],
    num_local_computed_tokens: int,
    num_external_computed_tokens: int,
    num_tokens_main_model: int,
    skip_zeroing_group_ids: tuple[int, ...] = (),
) -> None:
```

源码文件：`vllm/v1/core/kv_cache_coordinator.py`

这个函数会先处理本地 cache-hit blocks：

```python
manager.add_local_computed_blocks(...)
```

对应实现：`KVCacheCoordinator`

如果外部命中数大于 0，再分配外部 computed tokens 对应的 blocks：

```python
if num_external_computed_tokens > 0:
    for i, manager in enumerate(self.single_type_managers):
        manager.allocate_external_computed_blocks(
            request_id,
            num_local_computed_tokens,
            num_external_computed_tokens,
            record_for_zeroing=i not in skip_zeroing_group_ids,
            num_tokens_main_model=num_tokens_main_model,
        )
```

对应实现：`KVCacheCoordinator`

注释说明这是 two-phase allocation：

```text
先 touch 每个 group 的本地 cache-hit blocks，
再为每个 group 分配 external blocks，
避免某个 group 分配 external blocks 时把另一个 group 还没 touch 的 cache-hit blocks 驱逐掉。
```

这说明 local prefix hit 和 external KV hit 在 block 层面不是简单加数字，而是要非常小心地维护 block 引用和驱逐顺序。

---

## 23. 本地命中 blocks 如何加入请求

单个 KV cache manager 里，本地命中处理函数是：

```python
def add_local_computed_blocks(
    self,
    request_id: str,
    new_computed_blocks: Sequence[KVCacheBlock],
    num_local_computed_tokens: int,
    num_external_computed_tokens: int,
) -> None:
```

源码文件：`vllm/v1/core/single_type_kv_cache_manager.py`

它会做几件事：

```text
1. 计算 sliding window / Mamba 等场景中需要跳过的 token/block；
2. touch 本地命中的 blocks，避免被 evict；
3. 对 skipped blocks 填 null block；
4. 把剩余本地命中 blocks 接到 req_blocks；
5. 更新 num_cached_block，避免后续重复 cache；
6. 如果命中落在 block 中间，记录 partial-hit 请求，后续 allocate_new_blocks 会用私有 CoW block 重定向共享尾块。
```

关键代码包括：

```python
if self.enable_caching:
    self.block_pool.touch(new_computed_blocks)
req_blocks.extend([self._null_block] * num_skipped_blocks)
req_blocks.extend(new_computed_blocks)
self.num_cached_block[request_id] = len(req_blocks)
```

对应实现：`SingleTypeKVCacheManager`

所以本地 prefix cache hit 不是复制 KV，而是：

```text
让当前请求引用已有 cache blocks，并增加/维护这些 blocks 的引用状态。
```

---

## 24. 外部命中 token 如何分配 blocks

外部 KV 命中的 token 不在本地 KV block pool 里，因此需要为它们分配新的本地 blocks。

函数是：

```python
def allocate_external_computed_blocks(
    self,
    request_id: str,
    num_local_computed_tokens: int,
    num_external_computed_tokens: int,
    record_for_zeroing: bool = True,
    num_tokens_main_model: int = 0,
) -> None:
```

对应实现：`SingleTypeKVCacheManager`

它会计算总 computed tokens：

```python
num_total_computed_tokens = (
    num_local_computed_tokens + num_external_computed_tokens
)
```

对应实现：`SingleTypeKVCacheManager`

然后先补齐 leading null blocks，再为外部 computed tokens 对应的 block 范围分配新 blocks：

```python
num_computed_blocks = cdiv(num_total_computed_tokens, self.block_size)
num_null_blocks = min(
    self._num_unbacked_leading_blocks(num_tokens_main_model),
    num_computed_blocks,
) - len(req_blocks)
req_blocks.extend([self._null_block] * max(num_null_blocks, 0))
num_new_blocks = max(0, num_computed_blocks - len(req_blocks))
allocated_blocks = self.block_pool.get_new_blocks(num_new_blocks)
req_blocks.extend(allocated_blocks)
```

对应实现：`SingleTypeKVCacheManager`

含义：

```text
本地 prefix hit 使用已有 cached blocks；
外部 KV hit 需要本地新 blocks 承接远端 KV；
leading null block 是 attention 跳过的位置，connector 会跳过它们只加载有 backing 的 block。
```

如果当前 manager 需要记录新 block id，外部分配出来的新 block id 会追加到 `new_block_ids`，后续用于需要 zeroing 的新 block 处理：

```python
if self._record_new_block_ids and record_for_zeroing:
    self.new_block_ids.extend(b.block_id for b in allocated_blocks)
```

对应实现：`SingleTypeKVCacheManager`

这些 id 最终会通过 `SchedulerOutput.new_block_ids_to_zero` 下发给 Worker。

---

## 25. 分配后为什么要调用 `connector.update_state_after_alloc()`

block 分配成功后，Scheduler 会通知 connector：

```python
self.connector.update_state_after_alloc(
    request,
    self.kv_cache_manager.get_blocks(request_id),
    num_external_computed_tokens,
)
```

这一步的作用是：

```text
Scheduler 已经为请求分配好了本地 KV blocks；
connector 现在可以知道：
  外部命中的 token 要加载到哪些本地 block 里。
```

例如 offloading connector 的接口说明中，`get_num_new_matched_tokens()` 返回的是可以在本地 computed tokens 之后继续 load 的 token 数：

```python
# Get number of new tokens that can be loaded beyond the
# num_computed_tokens.
```

源码文件：`vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py`

而 `update_state_after_alloc()` 会根据 `blocks` 和 `num_external_tokens` 构造后续 load 需要的源 key、目标 block id 等信息。

所以外部 KV cache 的完整链路不是只返回命中数：

```text
get_num_new_matched_tokens()
  → 回答命中了多少 token、是否 async load

allocate_slots()
  → 为这些 token 分配本地 blocks

update_state_after_alloc()
  → 告诉 connector 外部 KV 应该加载到哪些 blocks

build_connector_meta()
  → 把 load metadata 放进 SchedulerOutput 给 Worker
```

如果本轮的 `update_state_after_alloc()` 需要推迟到某个 GPU step 之后（`defer_async_loads`），Scheduler 会先把参数记入 `self.deferred_loads`，由 `_drain_deferred_loads()` 在 fence 通过后补调。

---

## 26. SimpleCPUOffloadScheduler 的例子

以 `SimpleCPUOffloadScheduler` 为例，connector scheduler 的查询函数是：

```python
def get_num_new_matched_tokens(
    self, request: "Request", num_computed_tokens: int
) -> tuple[int | None, bool]:
```

源码文件：`vllm/v1/simple_kv_offload/manager.py`

它会先处理“不能读外部 KV”的情况：

```python
if request.skip_reading_external_kv:
    return 0, False
```

然后根据本地已经 computed 的 token 数跳过前面的 hashes：

```python
num_skipped_hashes = num_computed_tokens // self.hash_block_size
remaining_hashes = request.block_hashes[num_skipped_hashes:]
```

对应实现：`SimpleCPUOffloadScheduler`

然后设置最大命中长度：

```python
max_hit_len = request.num_tokens - 1 - num_computed_tokens
```

对应实现：`SimpleCPUOffloadScheduler`

这和本地 prefix cache 的逻辑一致：即使全命中，也要保留最后 token 重新计算 logits。

如果 CPU cache 命中：

```python
cpu_hit_blocks, hit_length, num_uncached = (
    self.cpu_coordinator.find_longest_cache_hit(remaining_hashes, max_hit_len)
)
```

对应实现：`SimpleCPUOffloadScheduler`

命中后会 pin 住 CPU blocks，避免在 `update_state_after_alloc()` 前被 LRU 回收：

```python
if hit_length > 0:
    pin_blocks = [
        blk for grp in cpu_hit_blocks for blk in grp if not blk.is_null
    ]
    self.cpu_block_pool.touch(pin_blocks)
    self._pending_cpu_hits[request.request_id] = (
        cpu_hit_blocks,
        hit_length,
        num_computed_tokens,
    )
    return hit_length, True
return 0, False
```

对应实现：`SimpleCPUOffloadScheduler`

这个例子说明：

```text
外部 KV cache 查询不仅是算命中数，
还可能临时 pin 住远端 / CPU cache blocks，
等 Scheduler 分配好 GPU blocks 后再真正生成 load 计划。
```

---

## 27. OffloadingConnector 的例子

Offloading connector 的 scheduler 接口是：

```python
def get_num_new_matched_tokens(
    self,
    request: Request,
    num_computed_tokens: int,
    max_num_new_tokens: int | None = None,
) -> tuple[int | None, bool]:
```

源码文件：`vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py`

注释说明返回值：

```text
- 可以在 already computed 之外额外加载的 token 数；
- 如果是 None，说明 connector 还需要更多时间判断命中；
- 如果第二个值是 True，表示 token 会异步加载。
```

对应源码：`offloading/scheduler.py`

这个实现里，`None` 的常见来源包括：请求还有 in-flight transfer 时直接延迟返回，或者 `_lookup()` 因 backend deferred lookup / hit blocks 正在加载而暂时无法收敛。

它会保存本地 computed token 数：

```python
req_status.num_locally_computed_tokens = num_computed_tokens
```

对应实现：`OffloadingConnector scheduler`

然后查询外部命中；如果请求被标记为不能读外部 KV，或此前加载失败、manager 不可读，则直接视为 0 命中：

```python
if (
    request.skip_reading_external_kv
    or req_status.load_failed
    or not self._offloading_enabled
    or not self.access_mode.can_read
):
    num_hit_tokens = 0
else:
    num_hit_tokens = self._lookup(req_status, max_num_new_tokens, probe=probe)
```

对应实现：`OffloadingConnector scheduler`

最后返回：

```python
sync_load = self._reserve_sync_load(
    req_status, num_computed_tokens, num_hit_tokens
)
return num_hit_tokens, bool(num_hit_tokens) and not sync_load
```

对应实现：`OffloadingConnector scheduler`

也就是说，在这个实现里，外部命中不一定走 async load：能一次性同步加载时 `sync_load=True`，第二个返回值为 False。

---

## 28. full prompt 外部命中为什么还要回退一个 token

外部 async load 完成后，如果：

```python
request.num_computed_tokens == request.num_tokens
```

会执行：

```python
request.num_computed_tokens = request.num_tokens - 1
```

这和本地 prefix cache 的：

```python
max_cache_hit_length = request.num_tokens - 1
```

是一致的。

原因都是：

```text
为了生成下一个 token，模型需要最后一个输入位置的 logits；
即使 KV 全部命中，也必须重新计算最后一个 token。
```

所以：

```text
full hit 不等于本地 forward 完全为 0；
在进入真正 decode 前，通常还需要至少补算最后一个 token。
```

---

## 29. 对 token budget 的影响

cache 命中最终影响的是本轮 `num_new_tokens`。

普通路径：

```python
num_new_tokens = request.num_tokens - num_computed_tokens
```

所以：

```text
本地 prefix cache hit：减少本轮需要 prefill 的 token；
外部 KV cache hit：进一步减少本轮需要 prefill 的 token；
async external KV load：本轮本地计算 token 可以是 0。
```

但要注意：

```text
不消耗 token budget 不等于不消耗资源。
```

外部 KV 命中仍可能消耗：

```text
本地 KV blocks；
KV transfer 带宽；
connector metadata；
异步 load 的 in-flight 状态；
reserved blocks。
```

因此，prefix / external KV cache 的收益主要是减少 GPU forward 计算量，但它仍然受 KV block 容量和 connector 状态约束。

---

## 30. 对请求状态的影响

不同命中路径对请求状态的影响不同。

### 30.1 只有本地 prefix cache / 同步外部命中

如果不是 async load，并且 block 分配成功：

```text
request.status: WAITING / PREEMPTED → RUNNING
```

进入 running 时：

```python
request.num_computed_tokens = num_computed_tokens
```

同步外部命中还会让 `SchedulerOutput.has_sync_kv_loads` 为真。

然后 `_update_after_schedule()` 再加上本轮调度 token。

### 30.2 async external KV load

如果 `load_kv_async=True`：

```text
request.status: WAITING / PREEMPTED → WAITING_FOR_REMOTE_KVS
```

请求不会进入 running，而是放回 `kv_holding_waiting`，等待 Worker 报告 KV load 完成。

---

## 31. 对 SchedulerOutput 的影响

prefix / external KV 命中结果会影响多个输出字段。

普通进入 running 的请求会影响：

```text
num_scheduled_tokens[request_id]
req_to_new_blocks[request_id]
scheduled_new_reqs
scheduled_cached_reqs
```

外部 KV connector 还会影响：

```python
scheduler_output.kv_connector_metadata = meta
```

这个 metadata 来自：

```python
meta = self._build_kv_connector_meta(self.connector, scheduler_output)
```

作用是：

```text
把本轮需要 load / save 的 KV transfer 信息传给 Worker。
```

此外还有两个与外部 KV 直接相关的布尔字段：

```python
has_sync_kv_loads=has_sync_kv_loads,
has_pending_kv_transfers=bool(self._kv_transfer_req_ids),
```

含义是：

```text
has_sync_kv_loads：
  本轮有请求消费了 connector 在本 step 内同步加载的 KV。

has_pending_kv_transfers：
  还有 async KV load / send 在途，Worker 需要在 step 之间轮询 connector。
```

如果 async load 写入的 block 需要避免与其他路径竞争清零，还会通过 `new_block_ids_to_zero` 和 `kv_cache_block_copies` 等字段下发 block 级信息。

---

## 32. 一个完整例子：没有任何 cache 命中

假设：

```text
request.num_tokens = 10000
本地 prefix cache 命中 = 0
没有 KV Connector
```

则：

```text
num_new_local_computed_tokens = 0
num_external_computed_tokens = 0
num_computed_tokens = 0
num_new_tokens = 10000
```

如果开启 chunked prefill 且 token budget 为 4096：

```text
本轮 num_new_tokens = 4096
```

请求进入 running 后：

```text
request.num_computed_tokens = 0
_update_after_schedule 后变成 4096
```

---

## 33. 一个完整例子：本地 prefix cache 部分命中

假设：

```text
request.num_tokens = 10000
本地 prefix cache 命中 = 4096
没有外部 KV cache
```

则：

```text
num_new_local_computed_tokens = 4096
num_external_computed_tokens = 0
num_computed_tokens = 4096
num_new_tokens = 10000 - 4096 = 5904
```

如果 token budget 足够，本轮只需要计算 5904 token。

如果 token budget 只有 2048 且开启 chunked prefill：

```text
本轮只计算 2048 token；
调度后 num_computed_tokens = 4096 + 2048 = 6144。
```

---

## 34. 一个完整例子：本地 + 外部 KV 命中

假设：

```text
request.num_tokens = 16000
本地 prefix cache 命中 = 4000
外部 KV cache 额外命中 = 8000
```

则：

```text
num_computed_tokens = 4000 + 8000 = 12000
num_new_tokens = 16000 - 12000 = 4000
```

相比没有外部 KV cache：

```text
只靠本地命中：需要计算 12000 token；
本地 + 外部命中：只需要计算 4000 token。
```

这就是外部 KV cache 对 prefill 计算量的直接削减。

---

## 35. 一个完整例子：外部 KV async load

假设：

```text
request.num_tokens = 10000
本地 prefix cache 命中 = 0
外部 KV cache 额外命中 = 9999
load_kv_async = True
```

则：

```text
num_external_computed_tokens = 9999
num_computed_tokens = 9999
num_new_tokens = 0
```

Scheduler 会：

```text
1. allocate_slots(..., delay_cache_blocks=True)；
2. connector.update_state_after_alloc(...)；
3. request.status = WAITING_FOR_REMOTE_KVS；
4. request.num_computed_tokens = 9999；
5. 请求进入 kv_holding_waiting；
6. 本轮不进入 running。
```

等 Worker load 完成后，下一轮再恢复调度，并通常会补算最后一个 token 以产生 logits。

---

## 36. 容易疑惑的点

### 36.1 外部 KV cache 返回的是总命中数吗？

不是。

Scheduler 传给 connector 的参数是本地已经命中的 token 数（向下对齐到 block 边界）：

```python
get_num_new_matched_tokens(request, block_aligned_local)
```

connector 应返回的是：

```text
在本地命中之后，外部还能额外提供多少 token。
```

最终才相加：

```text
num_computed_tokens = local_hit + external_hit
```

### 36.2 full prefix cache hit 后为什么还要计算？

因为要采样下一个 token，需要最后一个 token 位置的 logits。

所以本地 prefix cache 查询限制为：

```text
request.num_tokens - 1
```

async 外部 KV full hit 完成后也会把：

```text
num_computed_tokens 从 request.num_tokens 回退到 request.num_tokens - 1。
```

### 36.3 外部 KV 命中是否消耗 token budget？

外部 KV 命中的 token 不需要本地 forward，因此不消耗 `num_new_tokens` 对应的计算预算。

但是它可能消耗：

```text
KV block 容量；
KV transfer 时间；
connector metadata；
异步 load 状态。
```

### 36.4 `ext_tokens is None` 和 `ext_tokens = 0` 有什么区别？

区别很大。

```text
ext_tokens = 0：
  connector 已经确定没有外部命中，可以继续按普通路径调度。

ext_tokens is None：
  connector 暂时无法确定命中数，Scheduler 会跳过该请求，后续再问。
```

### 36.5 async KV load 为什么 `num_new_tokens = 0`？

因为本轮不做本地模型 forward，只启动远端 KV 加载。

```text
num_new_tokens = 0
```

表示本轮没有本地计算 token，但仍会为 external computed tokens 分配 block。

### 36.6 被抢占请求会重新利用 prefix cache 吗？

会。

被抢占请求通常会把 `num_computed_tokens` 重置为 0，重新进入 waiting 后会再次走 prefix / external KV 查询。

如果之前计算的 blocks 已经被 cache，后续可以通过本地 prefix cache 命中复用。

---

## 37. 从“回答问题”的角度总结

如果要问：

```text
prefix cache / 外部 KV cache 命中了多少 token？
```

Scheduler 的回答是：

```python
num_new_local_computed_tokens
num_external_computed_tokens
num_computed_tokens = num_new_local_computed_tokens + num_external_computed_tokens
```

其中：

```text
num_new_local_computed_tokens：
  本地 vLLM prefix cache 命中的 token 数。

num_external_computed_tokens：
  KV Connector 报告的、在本地命中之后外部额外可用的 token 数。

num_computed_tokens：
  Scheduler 认为本轮调度前已经可复用的 token 总数。
```

普通 waiting 请求剩余要计算：

```python
num_new_tokens = request.num_tokens - num_computed_tokens
```

如果 `load_kv_async=True`，则：

```python
num_new_tokens = 0
request.status = WAITING_FOR_REMOTE_KVS
```

也就是说：

```text
本地 / 外部 cache 命中决定了 Scheduler 还需要计算多少 token；
async external KV load 则把“计算”变成“加载”，请求先进入 WAITING_FOR_REMOTE_KVS。
```

---

## 38. 最关键的判断公式

```text
本地 prefix cache 查询：
  new_computed_blocks, num_new_local_computed_tokens, shared_prefix_boundary =
      kv_cache_manager.get_computed_blocks(request, max_cache_hit_length)
  （connector 支持 divergent local hybrid hit 时走
    get_computed_blocks_for_connector，额外返回 hit_diverged）

外部 KV cache 查询：
  block_aligned_local = num_new_local_computed_tokens - partial_tail
  ext_tokens, load_kv_async = connector.get_num_new_matched_tokens(
      request,
      block_aligned_local,
  )

外部查询不确定：
  if ext_tokens is None:
      skip_request(request_queue)
      continue

合并命中：
  num_external_computed_tokens = ext_tokens
  num_computed_tokens = (
      num_new_local_computed_tokens
      + num_external_computed_tokens
  )

普通本地计算路径：
  num_new_tokens = request.num_tokens - num_computed_tokens

async external KV load：
  if load_kv_async:
      num_new_tokens = 0
      allocate_slots(..., delay_cache_blocks=True)
      request.status = WAITING_FOR_REMOTE_KVS
      skip_request(request_queue)

进入 running 前：
  request.num_computed_tokens = num_computed_tokens

调度后：
  request.num_computed_tokens += num_scheduled_tokens[request_id]
```

---

## 39. 和前后问题的关系

`04_waiting_to_running.md` 解释了：

```text
waiting 请求如何经过一系列检查后进入 running。
```

本篇解释的是其中最关键的 cache 命中子流程：

```text
进入 running 前，Scheduler 如何判断已有多少 token 不需要再算。
```

接下来 `06_kv_block_allocation_and_preemption.md` 可以继续深入：

```text
拿到 prefix / external KV 命中数和 num_new_tokens 后，
KV Cache block 到底如何分配；
如果 block 不够，什么时候抢占，什么时候停止调度。
```
