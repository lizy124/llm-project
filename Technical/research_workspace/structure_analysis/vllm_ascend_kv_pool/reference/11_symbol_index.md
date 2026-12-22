# 11 符号索引：从文件反查篇目

用途：已知一个类或方法，快速定位它属于哪一层、由哪篇解释。链接一律指向仓库相对路径。

## 1. 入口与注册

| 文件 | 关键符号 | 作用 | 篇目 |
|---|---|---|---|
| `kv_transfer/__init__.py` | `register_connector` | 注册 connector 与 offloading spec | [10](../topics/10_offload_paths.md) |
| `ascend_store_connector.py` | `AscendStoreConnector` | 唯一池化入口 | [01](../01_mental_model.md) |
| `ascend_store_connector.py` | `create_kv_pool_scheduler` / `create_kv_pool_worker` | 按 `use_layerwise` 选实现 | [01](../01_mental_model.md) |
| `ascend_store_connector.py` | `AscendStoreKVEvents` | block 发布 quorum | [05](../lifecycle/05_release_and_safety.md) |
| `ascend_multi_connector.py` | `AscendMultiConnector` | 多 connector 协调 | [09](../topics/09_composition.md) |

## 2. 调度侧

| 文件 | 关键符号 | 作用 | 篇目 |
|---|---|---|---|
| `pool_scheduler.py` | `BaseKVPoolScheduler.get_num_new_matched_tokens` | 查询入口与裁剪 | [02](../lifecycle/02_lookup_and_commit.md) |
| `pool_scheduler.py` | `update_state_after_alloc` | 分配后一致性校验 | [02](../lifecycle/02_lookup_and_commit.md) |
| `pool_scheduler.py` | `build_connector_meta` | 生成 `ReqMeta` | [03](../lifecycle/03_metadata_and_layout.md) |
| `pool_scheduler.py` | `retain_blocks_for_save` | 保存源块保活 | [05](../lifecycle/05_release_and_safety.md) |
| `pool_scheduler.py` | `KVPoolScheduler` | 整块路径调度器 | [07](../topics/07_data_planes.md) |
| `layerwise/pool_scheduler.py` | `LayerwiseKVPoolScheduler` | layerwise 调度器 | [02](../lifecycle/02_lookup_and_commit.md) |
| `layerwise/pool_scheduler.py` | `_lookup_external_hit_tokens` | 直连 backend 查询 | [02](../lifecycle/02_lookup_and_commit.md) |
| `layerwise/pool_scheduler.py` | `_make_layerwise_hit_check_keys` | 全 rank/PP/PCP/DCP 键 | [06](../topics/06_key_and_identity.md) |
| `coordinator.py` | `AscendStoreCoordinator` | 混合组命中与掩码 | [02](../lifecycle/02_lookup_and_commit.md) |
| `coordinator.py` | `find_reachable_hit_tokens` | 可达性命中 | [02](../lifecycle/02_lookup_and_commit.md) |
| `coordinator.py` | `store_mask` / `lookup_mask` | 保存/查询掩码 | [09](../topics/09_composition.md) |

## 3. 描述层

| 文件 | 关键符号 | 作用 | 篇目 |
|---|---|---|---|
| `metadata.py` | `KeyMetadata`、`PoolKey` | 整块键 | [06](../topics/06_key_and_identity.md) |
| `metadata.py` | `ChunkedTokenDatabase` | 键/地址/分段 | [03](../lifecycle/03_metadata_and_layout.md) |
| `metadata.py` | `LoadSpec` | 命中后可加载范围 | [02](../lifecycle/02_lookup_and_commit.md) |
| `metadata.py` | `ReqMeta` | 单请求传输描述 | [03](../lifecycle/03_metadata_and_layout.md) |
| `metadata.py` | `AscendConnectorMetadata` | 一步的 metadata 容器 | [03](../lifecycle/03_metadata_and_layout.md) |
| `metadata.py` | `infer_group_block_sizes` | DCP 对块大小的作用 | [03](../lifecycle/03_metadata_and_layout.md) |
| `layerwise/metadata.py` | `LayerPoolKey` | 无协议分支的逐层键 | [07](../topics/07_data_planes.md) |
| `layerwise/metadata.py` | `LayerTransferTask`、`LayerLoadTask` | 层任务 | [03](../lifecycle/03_metadata_and_layout.md) |
| `layerwise/metadata.py` | `LayerRangeReqMeta` | 线程间线格式 | [03](../lifecycle/03_metadata_and_layout.md) |
| `buffer.py` | `BufferDescriptor`、`MemoryLocation` | 内存登记 | [03](../lifecycle/03_metadata_and_layout.md) |

## 4. 执行侧

| 文件 | 关键符号 | 作用 | 篇目 |
|---|---|---|---|
| `pool_worker.py` | `BaseKVPoolWorker` | 公共注册、查询、完成 | [01](../01_mental_model.md) |
| `pool_worker.py` | `lookup_scheduler` | rank0 查询实现 | [02](../lifecycle/02_lookup_and_commit.md) |
| `pool_worker.py` | `KVPoolWorker` | 整块路径 worker | [07](../topics/07_data_planes.md) |
| `layerwise/pool_worker.py` | `LayerwiseKVPoolWorker` | layerwise 执行 | [04](../lifecycle/04_execution.md) |
| `layerwise/pool_worker.py` | `prepare_layerwise_step` | 每步预排 | [04](../lifecycle/04_execution.md) |
| `layerwise/pool_worker.py` | `process_layer_data` | 生成层任务 | [04](../lifecycle/04_execution.md) |
| `layerwise/pool_worker.py` | `wait_for_layer_load` / `save_kv_layer` | 层钩子 | [04](../lifecycle/04_execution.md) |
| `layerwise/pool_worker.py` | `_is_layerwise_save_owner/leader` | 写入者判定 | [06](../topics/06_key_and_identity.md) |
| `kv_transfer.py` | `KVTransferThread` | 线程基类 | [04](../lifecycle/04_execution.md) |
| `kv_transfer.py` | `KVCacheStoreSendingThread` / `KVCacheStoreRecvingThread` | 整块线程 | [07](../topics/07_data_planes.md) |
| `layerwise/kv_transfer.py` | `LayerBatchBuilder` | 地址与请求数组 | [03](../lifecycle/03_metadata_and_layout.md) |
| `layerwise/kv_transfer.py` | `KVCacheStoreLayerSendingThread` | 逐层写与 commit | [04](../lifecycle/04_execution.md) |
| `layerwise/kv_transfer.py` | `KVCacheStoreLayerRecvingThread` | 逐层读 | [04](../lifecycle/04_execution.md) |
| `attention_fence.py` | `AttentionLoadGate` | 预取门控 | [04](../lifecycle/04_execution.md) |
| `in_flight_save_blocks.py` | `InFlightSaveBlockTracker` | 保存源块保活 | [05](../lifecycle/05_release_and_safety.md) |
| `layerwise/cache_planner.py` | `LayerwiseCachePlanner` | 共享 buffer 布局决策 | [03](../lifecycle/03_metadata_and_layout.md) |
| `layerwise/layerwise_cache_layout.py` | `LayerwiseCacheConfig` | 复用/预取参数 | [03](../lifecycle/03_metadata_and_layout.md) |

## 5. 后端与协议

| 文件 | 关键符号 | 作用 | 篇目 |
|---|---|---|---|
| `backend/base.py` | `Backend` | 九组协议 | [07](../topics/07_data_planes.md) |
| `backend/layerwise_keys.py` | `LayerwiseKeyBuilder` | full/partial/hit-check 键 | [06](../topics/06_key_and_identity.md) |
| `backend/mooncake_layerwise.py` | `layerwise_topology_namespace` | PP/布局命名空间 | [06](../topics/06_key_and_identity.md) |
| `backend/mooncake_backend.py` | `MooncakeBackend` | block-key 实现 | [07](../topics/07_data_planes.md) |
| `backend/memcache_backend.py` | `MemcacheBackend` | GVA 实现 | [07](../topics/07_data_planes.md) |
| `backend/yuanrong_backend.py` | `YuanrongBackend` | 整块实现 | [07](../topics/07_data_planes.md) |
| `backend/session_tracker.py` | `LayerwiseSessionTracker` | 跨 chunk 会话 | [05](../lifecycle/05_release_and_safety.md) |
| `layerwise/planes/base.py` | `LayerwiseDataPlane` | 数据面接口 | [07](../topics/07_data_planes.md) |
| `layerwise/planes/block_key.py` | `BlockKeyDataPlane` | session 协议 | [07](../topics/07_data_planes.md) |
| `layerwise/planes/gva.py` | `GvaDataPlane` | alloc/lease 协议 | [07](../topics/07_data_planes.md) |
| `layerwise/planes/block_key_offload.py` | `prepare_offload_sessions` | 私有快照键 | [07](../topics/07_data_planes.md) |
| `lookup_key.py` | `LookupKeyClient` / `LookupKeyServer` | 整块查询 RPC | [02](../lifecycle/02_lookup_and_commit.md) |

## 6. 复用与 offload

| 文件 | 关键符号 | 作用 | 篇目 |
|---|---|---|---|
| `hisparse/layout.py` | `build_pool_key_namespace`、`HiSparseTransferLayout` | Host 页命名与描述 | [08](../topics/08_reuse_channels.md) |
| `hisparse/admission.py` | `AscendStoreHiSparseResidentManager` | 准入上限 | [08](../topics/08_reuse_channels.md) |
| `hisparse/draft_host_mirror.py` | Host 镜像钩子 | 草稿行 DMA | [08](../topics/08_reuse_channels.md) |
| `dspark_prefix_cache.py` | `DSparkPrefixKeys`、`DSparkPrefixCache` | 草稿 companion | [08](../topics/08_reuse_channels.md) |
| `dspark_prefix_layout.py` | `draft_only_group_ids` | 仅草稿组 | [08](../topics/08_reuse_channels.md) |
| `kv_offload/native/offloading_connector.py` | `AscendOffloadingConnectorWorker` | canonical 布局 | [10](../topics/10_offload_paths.md) |
| `kv_offload/preempt_offload/preempt_offload_connector.py` | `PreemptOffloadConnectorV1` | 抢占保存 | [10](../topics/10_offload_paths.md) |
| `ucm_connector/connector.py` | `UCMConnectorV1` | 外部委托 | [10](../topics/10_offload_paths.md) |

## 7. 观测

| 文件 | 关键符号 | 作用 | 篇目 |
|---|---|---|---|
| `metrics.py` | `AscendStoreKVConnectorStats` | 统计聚合 | [05](../lifecycle/05_release_and_safety.md) |
| `metrics.py` | `AscendStorePromMetrics` | Prometheus 指标 | [05](../lifecycle/05_release_and_safety.md) |
