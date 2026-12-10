# 13 测试地图：每个用例证明了什么

用途：改代码前先找“谁会因为你而红”；排障时用测试名反推设计意图。路径前缀为 `tests/ut/distributed/ascend_store/`，除非另注。

## 1. 连接器与控制面

| 测试 | 验证的行为 | 相关篇目 |
|---|---|---|
| `test_ascend_store_connector` | 角色分流、事件 quorum、reset | [01](../01_mental_model.md)、[05](../lifecycle/05_release_and_safety.md) |
| `test_pool_scheduler` | lookup、metadata、掩码、动态分配 | [02](../lifecycle/02_lookup_and_commit.md) |
| `test_pool_worker` | 全路径、TP mismatch、懒初始化 | [04](../lifecycle/04_execution.md) |
| `test_metadata` | key、token 库、组归一化 | [03](../lifecycle/03_metadata_and_layout.md) |
| `test_coordinator` | 命中搜索与仲裁 | [02](../lifecycle/02_lookup_and_commit.md) |
| `test_recovery_coordinator` | store/lookup 掩码、EAGLE、SWA 恢复 | [02](../lifecycle/02_lookup_and_commit.md)、[09](../topics/09_composition.md) |
| `test_request_lifecycle` | CPU 侧端到端生命周期 | [05](../lifecycle/05_release_and_safety.md) |

## 2. 键、布局与地址

| 测试 | 验证的行为 | 相关篇目 |
|---|---|---|
| `test_layerwise_keys` | 键格式、PP/rank 覆盖 | [06](../topics/06_key_and_identity.md) |
| `test_layerwise_cache_layout` | 复用/预取参数解析与校验 | [03](../lifecycle/03_metadata_and_layout.md) |
| `test_layerwise_strided_roundtrip` | 跨步字节往返 | [03](../lifecycle/03_metadata_and_layout.md)、[07](../topics/07_data_planes.md) |
| `test_segmented_cache_transfer` | 分段地址往返 | [03](../lifecycle/03_metadata_and_layout.md) |
| `test_coalesced_cache_transfer` | MLA 组件合并 | [03](../lifecycle/03_metadata_and_layout.md) |
| `test_mooncake_dcp` | DCP 分片键与地址 | [06](../topics/06_key_and_identity.md) |
| `test_mooncake_pcp` | PCP 多组 | [06](../topics/06_key_and_identity.md) |
| `test_memcache_pcp_dcp_cpu` | PCP=DCP 的键与地址 | [06](../topics/06_key_and_identity.md) |

## 3. 数据面与传输

| 测试 | 验证的行为 | 相关篇目 |
|---|---|---|
| `test_backend` | 三后端配置与 QoS 注入 | [07](../topics/07_data_planes.md) |
| `test_kv_transfer` | 传输线程、批量 GET | [04](../lifecycle/04_execution.md) |
| `test_mooncake_layerwise` | range 调试、会话 | [07](../topics/07_data_planes.md) |
| `test_mooncake_hybrid` | 混合组字节布局 | [09](../topics/09_composition.md) |
| `test_mooncake_pipeline` | 多阶段流水 | [04](../lifecycle/04_execution.md) |
| `test_mooncake_pcp_kvpp` | PCP×KVPP 组合 | [09](../topics/09_composition.md) |
| `test_qsa_basic_pooling` | QSA/GDN 池化 | [07](../topics/07_data_planes.md) |
| `test_layerwise_strided_roundtrip` | 逐层跨步读写 | [04](../lifecycle/04_execution.md) |

## 4. 复用、快照与并发

| 测试 | 验证的行为 | 相关篇目 |
|---|---|---|
| `test_mooncake_offload` | scratch 复用、失败栅栏 | [07](../topics/07_data_planes.md)、[05](../lifecycle/05_release_and_safety.md) |
| `test_mooncake_offload_put_conflicts` | PUT 冲突归属 | [07](../topics/07_data_planes.md) |
| `test_mooncake_sliding_window_offload` | SWA 轮转续存 | [04](../lifecycle/04_execution.md) |
| `test_reuse_publication_fence` | 复用前发布栅栏 | [05](../lifecycle/05_release_and_safety.md) |
| `test_reuse_snapshot_blocks` | 私有窗口快照 | [07](../topics/07_data_planes.md) |
| `test_reuse_snapshot_identity` | 快照身份 | [06](../topics/06_key_and_identity.md) |
| `test_in_flight_save_blocks` | 在途保存的引用与释放 | [05](../lifecycle/05_release_and_safety.md) |
| `test_invalid_block_ids_concurrency` | 失效块并发 | [05](../lifecycle/05_release_and_safety.md) |
| `test_shared_source_hooks` | 共享源标准 attention hook | [04](../lifecycle/04_execution.md) |
| `test_shared_source_layerwise` | 共享源调度 | [04](../lifecycle/04_execution.md) |

## 5. 复用通道

| 测试 | 验证的行为 | 相关篇目 |
|---|---|---|
| `test_dspark_prefix_cache` | 草稿前缀租约与发布 | [08](../topics/08_reuse_channels.md) |
| `test_hisparse_memcache_registration` | HiSparse 注册与回滚 | [08](../topics/08_reuse_channels.md) |
| `test_hash_recovery` | 哈希命中复用 | [02](../lifecycle/02_lookup_and_commit.md) |
| `test_glm53_store` | GLM-5.3 全生命周期 | [01](../01_mental_model.md) |

## 6. 指标

| 测试 | 验证的行为 | 相关篇目 |
|---|---|---|
| `test_metrics` | 聚合、reduce、observe | [05](../lifecycle/05_release_and_safety.md) |

## 7. 集成与场景

| 位置 | 覆盖场景 |
|---|---|
| `tests/ut/kv_transfer/test_ascend_store_layerwise_lifecycle.py` | connector 生命周期 |
| `tests/ut/kv_transfer/test_attention_gates.py` | attention gate 行为 |
| `tests/ut/kv_transfer/test_layerwise_dcp_sharding.py` | DCP 分片 |
| `tests/ut/kv_transfer/test_layerwise_multi_cache_spec.py` | 多 cache spec |
| `tests/ut/kv_transfer/test_layerwise_pp_global_layers.py` | PP 全局层 |
| `tests/SIT/cases/features/kv_pool/test_kvpp_pool.py` | KVPP 重载（PCP 1/2） |
| `tests/SIT/cases/features/kv_pool/test_kvpp_dspark.py` | DSpark×KVPP 输出一致性 |
| `tests/SIT/cases/features/kv_pool/test_kvpp_mooncake_layerwise.py` | owner 分片写回读 |
| `tests/SIT/cases/features/kv_pool/test_deepseek_v41_flash_kv_pool_ab_a2.py` | 池开/关 A/B，含 SSD 层 |
| `tests/SIT/cases/features/kv_pool/test_dsv4_flash_0731_w8a8_a3.py` | 单机 DP4 Mooncake 共置 |
| `tests/SIT/cases/features/kv_pool/test_dsv41_flash_w4a8_a3.py` | 单机 DP4 Memcache 共置 |
| `tests/SIT/cases/features/kv_pool/test_qwen38_27B_w8a8_a3.py` | layerwise Memcache 无 MTP |
| `tests/SIT/cases/features/kv_pool/test_qwen3_30b_acc.py` | Qwen3-30B 精度 |

## 8. 使用建议

- 改键或地址：先跑 `test_layerwise_keys`、`test_mooncake_dcp`、`test_segmented_cache_transfer`。
- 改发布/提交：先跑 `test_mooncake_layerwise`、`test_reuse_publication_fence`。
- 改回收：先跑 `test_in_flight_save_blocks`、`test_invalid_block_ids_concurrency`。
- 改复用通道：先跑 `test_dspark_prefix_cache`、`test_hisparse_memcache_registration`。

测试覆盖的是代码路径，不代表已在 NPU 上跑过；SIT 用例需要真实环境。
