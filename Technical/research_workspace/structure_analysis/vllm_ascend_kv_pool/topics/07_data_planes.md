# 07 数据面：整块、block-key、GVA 三种协议

读完本篇应能回答：

1. 为什么“layerwise”不等于“每层一个对象”？
2. 三种协议各自的“发布”动作是什么，失败后如何清理？
3. 换一个 backend 时，哪些行为会变，哪些不会变？

## 1. 先分清协议与实现

数据面不是按后端名字分的，而是按**寻址与发布协议**分的：

| 协议 | 由谁声明 | 对象粒度 | 寻址 | 发布 |
|---|---|---|---|---|
| 整块 | 所有 backend 都支持 | 一个 `PoolKey` 聚合多个内存段 | 键 + 地址数组 | `put` 返回 |
| block-key | `layerwise_data_plane == "block_key"`（Mooncake） | 一个 block/group/stage 一个对象 | 对象内多层 range offset | `batch_commit` |
| GVA | `layerwise_data_plane == "gva"`（MemCache） | 一个完整 stack 对象 | GVA + 对象内 offset | `batch_write_finish` |

`YuanrongBackend` 不声明数据面，因此不支持 layerwise；`MooncakeBackend` 与 `MemcacheBackend` 分别声明 block-key 与 GVA。选择发生在构造期，`LayerwiseKVPoolScheduler.__init__` 对不支持的组合直接 `ValueError`。

## 2. Backend 协议：九组方法

| 组 | 方法 | 语义 |
|---|---|---|
| 初始化 | `ensure_initialized`、`close`、`set_device` | 懒初始化、释放、绑设备 |
| 登记 | `register_buffer` | 登记 typed range；Host buffer 需校验 |
| 存在性 | `exists`、`batch_is_exist`、`batch_get_key_info` | 键是否存在、元数据 |
| 可读性 | `batch_is_readable` | 已发布且可读（layerwise 查询用） |
| 对象 | `put`、`get` | 整块批量读写 |
| block-key 写 | `batch_put_start`、`batch_copy_put`、`batch_commit`、`batch_revoke` | 开写、分段写、发布、撤销 |
| block-key 读 | `batch_get_start`、`batch_copy_get`、`batch_get_end` | 开读、分段读、结束 |
| GVA | `batch_alloc`、`batch_add_lease`、`batch_remove_lease`、`batch_write_finish` | 分配、租约、发布 |
| 能力 | `validate_layerwise_support`、`bind_layerwise_keys`、`fence_drains_recv`、`send_fence_backlog`、`validate_hisparse_colocated_config` | 协议能力与调优 |

返回值约定：批量结果必须“一键一值”，由 `require_aligned_batch_results` 校验；长度不符抛 `BatchResultShapeError`。实现层多数用状态码而非异常，调用方把 `None`/非 0/`False` 视为失败。

## 3. 整块平面

对象就是 `PoolKey`。写路径在 `KVCacheStoreSendingThread`：

- 入队按请求，执行时按组批量；
- `requires_exists_before_put=True` 的后端会先 `exists` 过滤已存在键，避免重复写；
- 一个对象包含该块的所有段（K/V/scale/state），地址数组由 worker 构造；
- 读路径在 `KVCacheStoreRecvingThread`，同步或异步取决于 `load_async`。

整块路径下 layerwise 的能力仍在：`put_step` 去重、TP mismatch 键展开、partial tail 保存、`BoundaryPut` 精确边界。这些是“按块传”，不是“按层传”。

## 4. block-key 平面

**写。** `prepare_sessions` 分三种情况：

- 单组：`_prepare_single_put_session` 计算 `start_block/end_block`，`load_spec.clamp_save_start` 跳过池中已有前缀，逐块生成 full key；尾块用 partial key；`batch_put_start` 一次开写；
- 混合组：`_prepare_hybrid_sessions` 为每组分别开 session，失败整体回滚并 revoke；
- offload：交给 `block_key_offload.prepare_offload_sessions`，用 `offload_v1:<scope>` 私有快照键，解决 prefill scratch buffer 被复用时“读覆盖”。

**写各层。** 每层 `batch_copy_put(keys, buffers, sizes, offsets)`，同一对象的不同层只是 offset 不同。当前层写完先 `sync_save_events[layer]`，保证计算完成再拷。

**发布。** 只在 `final_group_layer` 或模型最后一层 `batch_commit`；失败键 `batch_revoke`；整步异常 revoke 本步全部已 start 键。commit 之后对象才进入可读集合。

**读。** 在 step 开始时 `batch_get_start` 打开会话，逐层 `batch_copy_get`，组结束或 step 结束 `batch_get_end`。读失败会标记坏块、置 abort，并把失败请求交给 Core 重算。

**可见性边界。** 注释明确：未 commit 的对象对读者不可见，Mooncake 对已提交对象拒绝重写（`MMC_UNMATCHED_KEY`）。因此“写线程落后计算”是安全的，“重复写同一键”不是。

## 5. GVA 平面

**写。** `prepare_sessions` 分两步：先 `_prepare_load_gvas`（解析读目标），再 `_alloc_gvas_for_save`（分配写目标）。顺序不能反：读准备要查上一步 partial 的 GVA，而写分配会把 partial 键指向新地址。

分配语义：

- `batch_alloc` 幂等；返回 0 表示失败，`UINT64_MAX` 表示 SSD 命中（需要从 SSD 恢复）；
- 写入完成后 `batch_write_finish(keys, results)`，`results=0` 即发布；
- 失败时清空 `write_finish_keys`，未发布对象由 TTL 回收，不删除共享键。

**读。** `_LoadGroup` 保存 `gvas`、`block_indices`、`keys`、`has_partial`、`snapshot_fallbacks`；`_LoadPlan` 是 `(ReqMeta, groups, keys)`。读之前 `batch_add_lease`，TTL 5 分钟；`get_finished` 与 `shutdown` 里 `batch_remove_lease`。

**partial 对象。** GVA 的尾块先以 partial key 分配，最后一次 range 写完成后才“转正”为完整哈希键；中断的写入不会满足命中。

## 6. 三者对比

| 维度 | 整块 | block-key | GVA |
|---|---|---|---|
| 对象数 | 每块每 rank 一个 | 每 block/group/stage 一个 | 每块一个完整对象 |
| 层如何定位 | 不存在“层对象” | 对象内 range | 对象内 offset |
| 发布动作 | `put` 返回 | `batch_commit` | `batch_write_finish` |
| 失败清理 | 由后端决定 | `batch_revoke` | TTL / 不发布 |
| 读保护 | 无 session | session + `batch_get_end` | lease |
| 典型后端 | 全部 | Mooncake | MemCache |

## 7. 不变量

- 未发布对象不可读；发布动作只能有一次。
- 写入失败必须撤销或让其过期，不能删除“可能被别人引用”的共享键。
- 地址数组必须与键一一对应，长度不符立即失败，不能截断。
- GVA 的 alloc 与 lease 分离：分配成功不代表可读，必须 lease 后才读。

## 8. 失效模式

| 症状 | 归因 | 该看哪里 |
|---|---|---|
| 读到半截数据 | 读者绕过 commit/lease | `_handle_range_request`、`_LoadGroup` |
| `MMC_UNMATCHED_KEY` | 重复写已提交对象 | `_prepare_single_put_session` 的 exists 过滤 |
| `batch_copy_put` 返回负值 | 段地址/大小不匹配 | `LayerBatchBuilder.build_addrs` |
| SSD key 恢复失败 | 未处理 `UINT64_MAX` 哨兵 | `GvaDataPlane` 的 snapshot fallbacks |
| offload 下读到下一 chunk 数据 | 未用私有快照键 | `block_key_offload._make_snapshot` |
| layerwise 直接报不支持 | backend 未声明 `layerwise_data_plane` | `LayerwiseKVPoolScheduler.__init__` |

## 9. 证据入口

- [backend/base.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/base.py)：`Backend` 协议、`require_aligned_batch_results`
- [layerwise/planes/base.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/planes/base.py)：`LayerwiseDataPlane`
- [layerwise/planes/block_key.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/planes/block_key.py)：`prepare_sessions`
- [layerwise/planes/gva.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/planes/gva.py)：`GvaDataPlane`、`_LoadGroup`、`LAYERWISE_READ_LEASE_TTL_MS`
- [layerwise/planes/block_key_offload.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/planes/block_key_offload.py)：`prepare_offload_sessions`、`_make_snapshot`
- [kv_transfer.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/kv_transfer.py)：`KVCacheStoreSendingThread`、`KVCacheStoreRecvingThread`
- [layerwise/kv_transfer.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/kv_transfer.py)：`_handle_range_request`

## 10. 自测

1. 为什么 block-key 的“一层”不是“一个对象”？
2. GVA 写入失败后为什么不删除键？
3. 如果 backend 把 `batch_is_readable` 实现成“键存在即真”，会发生什么？
