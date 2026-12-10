# 08 复用通道：HiSparse 与 DSpark

读完本篇应能回答：

1. 这两种通道为什么不复用普通 prefix 键？
2. HiSparse 为什么要求 `kv_role=kv_both` 和 `load_async=true`？
3. DSpark 的“联合命中”到底联的是什么？

## 1. 为什么需要独立通道

普通 prefix 键假设一件事：一个哈希块对应一段注意力 KV。但有两类数据打破了这个假设：

- **HiSparse**：真正被复用的是 Host 常驻页，设备侧只是工作副本；一次传输的单位是整块，且页的几何由 Host 池决定；
- **DSpark**：要复用的是草稿模型的 companion 状态，它与 target 的 KV 不是同一份数据，命中条件也不同。

把它们硬塞进普通键，会导致“键存在但数据不全”或“恢复后草稿状态与 target 不匹配”。因此各自有独立的命名空间与命中规则。

## 2. HiSparse

**识别。** `has_hisparse_cache_layout` 在缓存配置出现 `host_resident` 组、`role == "hisparse_source"` 或 `hisparse_host_num_blocks` 时为真；再叠加 `is_hisparse_ascendstore_enabled`（connector 必须是 AscendStore）才真正启用。

**传输形态。** 整块传输，不做 layerwise。Host 页作为源，设备 slab 作为工作区；`HiSparseTransferLayout` 描述 Host 池的块数、层数、每个 storage 指针与内存组 id，`buffer_descriptors` 按 storage 指针区分 HOST / DEVICE。

**命名空间。** `build_pool_key_namespace` 在 HiSparse 布局下返回 `hisparse-ascendstore-v1:<sha256[:24]>`，指纹包含：

- target 与 draft 的模型缓存身份（权重来源、revision、code revision、dtype、量化方式、HF 配置）；
- 页几何（dtype、block size、page bytes、head 数、scale 等）；
- PCP 拓扑（`pcp_size`、`tp_size`、组分片）。

不含 worker 本地层成员，保证各 rank 算出同一 namespace。非 HiSparse 布局通常直接用模型名；若 DCP 让组块大小跨页，会用 `cp-span-v2` 标记，避免旧边界对象被误命中。

**准入。** `AscendStoreHiSparseResidentManager` 把每请求可分配块数限制为 `min(window + 1, ceil(max_model_len / block_size))`，且只在“已有池导入前缀”（`total_computed_tokens > num_local_computed_tokens`）时截断未缓存后缀。目的是防止导入前缀后继续按窗口无界扩张。

**草稿镜像。** `draft_host_mirror` 在 Core `finalize_step` 之后，用 `_draft_layers` 把本步草稿行 DMA 到 Host，并等 `host_write_event`。原因是整块 PUT 读取的是 Host 页，必须在发布前保证页内数据完整；如果等异步拷贝完成再 PUT，PUT 可能先看到旧页。

**强制约束**（不满足时一次性列出全部原因并 `ValueError`）：

- 必须整块传输且 `kv_role=kv_both`；
- `load_async=true`，因为导入的 Host Source 页在接收完成时才发布；
- `discard_partial_chunks=true`，只保存完整块；
- `hisparse_config.eager_host_mirror=true`，否则一拍 prefill 可能走 decode 路径，后续 PUT 先发布了该行；
- backend 必须通过 `validate_hisparse_colocated_config`，即支持 Host/Device 混合整块传输。

## 3. DSpark

**身份。** `DSparkPrefixKeys.from_config` 只在 `speculative.method == "dspark"` 时返回值，identity 是 target 模型身份、draft 模型身份、`num_speculative_tokens`、aux 层、TP/PP、block size、`prefix_match_unit` 的 sha256。键形态：

```text
dspark-prefix-v1@{identity}@pp{pp_size-1}@tp{tp_rank}@{block_hash}
```

**companion 对象。** `DSparkPrefixCache` 每个 token block 一个对象，target 的 scratch buffer 不放进同一对象。注册时要求每个 draft cache 都有对应组、组块大小一致、页连续；scaled 页必须相邻。发布依赖 `batch_alloc` + `batch_write_finish`，因此要求 backend 具备原子发布能力，否则构造期就报错。

**联合命中。** `LayerwiseKVPoolScheduler._make_layerwise_hit_check_keys` 在普通 target 键后 `extend` 草稿键；`_query_layerwise_block_hits` 对整块要求全部可读。因此一个块命中意味着：

- target 的所有 rank/PP 键可读；
- 草稿的所有 TP 键可读；
- 如果是 `draft_only_group_ids` 中的组，则只查草稿键，因为该组本来就没有 target 对象。

恢复还要满足 `load_spec.can_load` 且 `kvpool_cached_tokens >= offset`，否则即使键存在也不执行 restore。

**保存。** `save_dspark_prefix` 在 speculator 写完 context KV 后调用，`restore_dspark_prefix` 在恢复阶段调用；两者都通过 connector 暴露，由 MultiConnector 的 SFA 子路径触发。

## 4. 交互矩阵

| 组合 | 是否允许 | 约束 |
|---|---|---|
| HiSparse + layerwise | 否 | HiSparse 要求整块；connector 直接拒绝 |
| HiSparse + DSpark | 否 | 前者禁 layerwise，后者要求 layerwise + GVA |
| DSpark + block-key layerwise | 否 | DSpark 要求 `layerwise_data_plane == "gva"` |
| DSpark + GVA + producer | 是 | `configure_dspark_prefix_cache` 的唯一入口 |
| HiSparse + AscendStore | 是 | `kv_both`、`load_async`、`discard_partial_chunks`、`eager_host_mirror` |

## 5. 不变量

- 复用通道的对象必须自带“身份指纹”，不能只靠模型名。
- HiSparse 的 Host 页在 PUT 之前必须写完；DSpark 的 companion 必须在 target 命中之外单独可读。
- 取消或失败的导入不能被发布成有效页（见 [05](../lifecycle/05_release_and_safety.md)）。
- 通道之间不能叠加时，必须在构造期失败，而不是运行时静默降级。

## 6. 失效模式

| 症状 | 归因 | 该看哪里 |
|---|---|---|
| `HiSparse with AscendStore has incompatible configuration` | 约束未满足，消息里逐条列出 | `AscendStoreConnector.__init__` |
| HiSparse 命中但数据是旧页 | Host 镜像未等写完就 PUT | `draft_host_mirror`、`host_write_event` |
| DSpark 命中但草稿输出异常 | 只查了 target 键 | `_make_layerwise_hit_check_keys` |
| DSpark 构造报“requires MemCache atomic write publication” | backend 不支持 write_finish | `DSparkPrefixCache.register` |
| 同一模型换 revision 后互相命中 | namespace 未包含权重身份 | `build_pool_key_namespace` |

## 7. 证据入口

- [hisparse/layout.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/hisparse/layout.py)：`has_hisparse_cache_layout`、`build_pool_key_namespace`、`HiSparseTransferLayout`
- [hisparse/admission.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/hisparse/admission.py)：`AscendStoreHiSparseResidentManager`
- [hisparse/draft_host_mirror.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/hisparse/draft_host_mirror.py)：Host 镜像钩子
- [dspark_prefix_cache.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/dspark_prefix_cache.py)：`DSparkPrefixKeys`、`DSparkPrefixCache`
- [dspark_prefix_layout.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/dspark_prefix_layout.py)：`draft_only_group_ids`
- [ascend_store_connector.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/ascend_store_connector.py)：HiSparse 校验、`configure_dspark_prefix_cache`

## 8. 自测

1. HiSparse 的 namespace 为什么要包含 draft 模型身份？
2. DSpark 为什么不能跑在 Mooncake block-key 上？
3. 如果 HiSparse 允许 `load_async=false`，会在哪一步出错？
