# 02 查询与裁剪：可加载长度是怎么算出来的

读完本篇应能回答：

1. 整块路径的查询为什么必须绕到 rank 0，而 layerwise 不需要？
2. 为什么查询到的长度经常被“裁剪”，裁剪规则由谁决定？
3. `LoadSpec.can_load` 为真，是否意味着数据一定能读？

## 1. 本篇位置

对应主线的第 1–3 步：Core 问“能跳过多少 token”，connector 给出可恢复长度，Core 按这个长度分配 block。数据还没有动。

参与者与契约：

| 参与方 | 入口 | 输出 |
|---|---|---|
| Core | `KVConnectorBase_V1.get_num_new_matched_tokens` | — |
| Connector Scheduler | `BaseKVPoolScheduler.get_num_new_matched_tokens` | `(need_to_allocate, load_async)` |
| 查询通道（整块） | `LookupKeyClient.lookup` → `LookupKeyServer` → `BaseKVPoolWorker.lookup_scheduler` | `StoreLookupResult(hit_length, tail_key_boundaries)` |
| 查询通道（layerwise） | `LayerwiseKVPoolScheduler._lookup_external_hit_tokens` → `Backend.batch_is_readable` | 同上 |
| 命中仲裁 | `AscendStoreCoordinator.find_reachable_hit_tokens` / `find_partial_hit_tokens` | 可达前缀长度 |

## 2. 触发：先清旧账

`get_num_new_matched_tokens` 的第一件事是 `self.load_specs.pop(request.request_id, None)`。原因是一个 waiting 请求可能在真正被调度前被查询多次：如果不在入口清除，上一轮的命中计划会跨越 miss 或提前返回，变成一次“幽灵恢复”。

随后两个门：

- `enable_lookup=False` → 直接 `(0, False)`。默认值不是常量，而是 `kv_role != "kv_consumer"`，见 [12 配置矩阵](../reference/12_config_matrix.md)。
- 本次查询长度先由 `_max_pool_prefix_tokens` 收口：非 0.34 版本会减去 `num_hash_lookahead_tokens`，因为最后一页虽然可查，仍要为 logits 留出重算 token。

## 3. 决策：三条查询路径

路径由“执行粒度 + backend 数据面”决定，不由配置字符串决定。

**A. 整块路径（默认）。**
Scheduler 没有真实地址，也不该持有 worker 的 backend 连接，于是它把查询委托给 rank 0 worker：

```text
Scheduler(LookupKeyClient) --ipc REQ--> rank0 Worker(LookupKeyServer)
        --> BaseKVPoolWorker.lookup_scheduler
        --> coordinator 或 m_store.exists
```

`LookupKeyServer` 只在 `not use_layerwise and rank == 0` 时创建，因此整块路径天然只有一个查询入口，不会出现每个 TP rank 各查一遍。

应答内容不止长度，还有 `TailKeyBoundary`：分组仲裁可能把命中截断在某一页内部，而池里存的是更靠后的哈希边界。这个字段告诉 worker “这一组最后的可读页对应哪个键”，避免恢复时按错误的边界找对象。

**B. layerwise block-key。**
Scheduler 自己就能构造键（`backend.bind_layerwise_keys` 返回的 `LayerwiseKeyBuilder`），所以直接 `batch_is_readable`：

- 单组、非 hybrid：`_lookup_block_key_contiguous` 只扫第一组，因为 block-key 平面没有“每组本地前缀状态”，一组对象即代表全部；
- hybrid / 多 group：`_lookup_layerwise_with_coordinator` 先按各组的 lookup mask 过滤，再逐块探测，最后交给 coordinator 求可达前缀。

**C. layerwise GVA。**
同样由 Scheduler 直连，但走 `_get_layerwise_hit_tokens`：有 coordinator 时用可达性查询，没有时用连续扫描；`layerwise_offload` 分支会跳过本地已计算部分。

三条路径共用一个语义：**任何一块的所有物理键都可读，才算这一块命中**。`_query_layerwise_block_hits` 对每块的键做 `all(readable)`，而不是 `any`。

## 4. 执行：命中长度如何被裁剪

查询结果不是最终的可加载长度，接下来要过四道裁剪，顺序不能换：

| 裁剪 | 触发条件 | 目的 |
|---|---|---|
| EAGLE 末块 | `use_eagle and not enable_partial_hash_hits`，且命中伸进最后一个粒度块 | 保证 MTP draft/verify 会重写的那块 KV 不在命中范围内 |
| 末 token | `hit == request.num_tokens` | 至少留一个 token 给引擎重算，避免“整段命中但无 logits” |
| 粒度对齐 | `discard_partial_chunks` 或存在不可缓存组 | 只计入完整传输页；压缩状态必须整页重建 |
| 本地前缀 | `num_external_tokens < num_computed_tokens` | 不能比 Core 已经算完的还少 |

裁剪之后写 `LoadSpec`：

- `vllm_cached_tokens`：Core 已计算的 token 数；
- `kvpool_cached_tokens`：裁剪后的可恢复上界；
- `kvpool_store_skip_tokens`：**裁剪前**的原始命中，用于保存时跳过已有对象；
- `can_load`：`_process_hit_without_alloc` 的结果。基类返回 `False`；layerwise 返回 `store_skip_tokens > 0`，允许“没有新块可分配但仍有命中”的步骤保留恢复计划；
- `tail_key_boundaries`：分组尾页边界。

注意 `kvpool_cached_tokens` 与 `kvpool_store_skip_tokens` 必须分开：前者是报给调度的可加载长度，后者是给保存的去重依据。把两者混用，会导致 EAGLE 场景下把不该重存的前缀又写一遍。

## 5. 收尾：Core 分配后的一致性校验

`update_state_after_alloc` 做三件事：

1. 记录本请求的 block 表（`_unfinished_requests`），即使 `num_external_tokens == 0` 也要记录，因为 layerwise 可能仍需要命中元数据；
2. 若 `num_external_tokens > 0`，断言它恰好等于 `kvpool_cached_tokens - vllm_cached_tokens`。不一致直接抛 `Mismatch in number of tokens`，这是 Core 与 connector 对“可加载长度”理解不一致的最早暴露点；
3. 置 `can_load = True`，并在 `load_async` 时把请求加入 `_async_loading_req_ids`。

`num_external_tokens == 0` 时不清 `LoadSpec`，这是有意为之：Core 可能因为本地 prefix 已覆盖而不分配新块，但 layerwise 仍要用命中信息决定是否复用已有层数据。

## 6. 不变量

- **I2 的前置条件**：查询只回答“键是否存在且可读”，不改变任何对象状态。
- 查询失败必须退化为 0 命中，而不是抛出到调度循环。整块路径的 ZMQ 超时为 1 秒，超时后关闭客户端并返回 `StoreLookupResult(0)`；layerwise 的可读性探测若返回长度不符或类型不是 `bool`，抛 `Layerwise readability probe returned invalid results`，属于实现错误而非网络错误。
- 命中长度在整块路径要取各组交集（`_max_intersection_hit_position`），因为所有组必须同时可恢复；layerwise 的 coordinator 路径由 `find_longest_cache_hit` 统一保证。

## 7. 失效模式

| 症状 | 归因 | 该看哪里 |
|---|---|---|
| 命中恒为 0，日志有 `KV pool lookup failed; reporting 0 hit tokens` | ZMQ 连接失败或 rank0 未起 server | `LookupKeyClient.lookup`、`LookupKeyServer` 创建条件 |
| 命中比预期短 | EAGLE 末块裁剪或粒度对齐 | `get_num_new_matched_tokens` 的四道裁剪 |
| 命中正常但恢复报 `Mismatch in number of tokens` | Core 与 connector 的 `LoadSpec` 不一致 | `update_state_after_alloc` 断言 |
| 单组命中、多组不命中 | 某组键缺 rank/PP 因子 | [06 键与身份](../topics/06_key_and_identity.md) |
| 查询成功、load 失败 | 键可读但 GET 资源不足 | `_failed_external_load_req_ids`、[05](05_release_and_safety.md) |

## 8. 证据入口

- [pool_scheduler.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py)：`get_num_new_matched_tokens`、`update_state_after_alloc`、`_lookup_external_hit_tokens`（整块路径）
- [layerwise/pool_scheduler.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/pool_scheduler.py)：`_lookup_external_hit_tokens`、`_query_contiguous_group_hits`、`_query_layerwise_block_hits`
- [lookup_key.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/lookup_key.py)：`LookupKeyClient.lookup`、`LookupKeyServer`
- [pool_worker.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py)：`lookup_scheduler`、`_lookup_with_coordinator`
- [coordinator.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/coordinator.py)：`find_reachable_hit_tokens`、`find_partial_hit_tokens`
- [metadata.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/metadata.py)：`LoadSpec`、`StoreLookupResult`、`TailKeyBoundary`

## 9. 自测

1. 为什么整块路径的查询只在 rank 0 起 server，而 layerwise 不需要？
2. `kvpool_store_skip_tokens` 与 `kvpool_cached_tokens` 在 EAGLE 场景下分别是什么值？
3. 一个块的部分 rank 键存在、部分不存在，命中判定为什么是“整块不命中”？
