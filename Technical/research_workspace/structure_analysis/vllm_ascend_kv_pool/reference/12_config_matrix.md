# 12 配置矩阵：开关、默认值与互斥关系

用途：查一个键“默认是什么、改了会怎样、非法在哪里报错”。所有键都位于 `kv_transfer_config.kv_connector_extra_config`，除非另注。

## 1. 主开关

| 键 | 默认 | 语义 | 约束与校验 |
|---|---|---|---|
| `backend` | `"mooncake"` | 选择 `MooncakeBackend` / `MemcacheBackend` / `YuanrongBackend` | 未知值抛 `Unsupported KV pool backend`（`BaseKVPoolScheduler.__init__`） |
| `use_layerwise` | `false` | 逐层执行 | 要求 PIECEWISE 图；backend 必须声明 `layerwise_data_plane` 为 `block_key` 或 `gva`，否则 `does not support layerwise KV pooling` |
| `save_decode_cache` | `false` | consumer 在 decode 阶段也保存 | 与 `kv_role` 共同决定 `can_put`；HiSparse 场景另有要求 |
| `enable_lookup` | `kv_role != "kv_consumer"` | 是否查询外部池 | consumer 默认只写不查；显式设 `true` 可覆盖 |
| `load_async` | `false` | load 是否与计算异步 | 非 layerwise 时才启用 mamba load 后拷贝；HiSparse 强制 `true` |
| `discard_partial_chunks` | `true` | 只保存完整传输块 | 设 `false` 会关闭 MLA 合并；HiSparse 强制 `true` |
| `qos_priority` | 未设置 | 池传输优先级 0–7 | 非整数/越界抛 `Invalid qos_priority`（`parse_qos_from_extra_config`） |

## 2. 查询与拓扑

| 键 | 默认 | 语义 | 说明 |
|---|---|---|---|
| `lookup_rpc_port` | 无 | 整块查询的 ipc 端口 | 与 `VLLM_RPC_BASE_PATH` 拼成 `ipc://.../lookup_rpc_port_{port}_dp_rank{n}` |
| `mooncake_rpc_port` | 无 | 旧键 | 仍可用但告警，建议迁移 |
| `prefill_pp_size` | `1` | P 侧 PP 大小 | 仅 `kv_consumer and can_put` 时使用 |
| `prefill_pp_layer_partition` | 无 | P 侧层区间 | 与实际分区不符时报 `prefill_pp_layer_partition ... does not match` |
| `prefill_tp_size` / `decode_tp_size` | 本地值 | 对端 TP | TP mismatch 路径使用 |
| `prefill_dcp_size` / `decode_dcp_size` | 本地值 | 对端 DCP | 同上 |
| `prefill_pcp_size` / `decode_pcp_size` | 本地值 | 对端 PCP | 同上 |

## 3. layerwise 调优

| 键 | 默认 | 语义 | 约束 |
|---|---|---|---|
| `layerwise_num_shared_buffers` | `None` | 共享物理 buffer 数 | 仅 `kv_role=kv_producer`，否则 `assert`；值必须 ≥1 |
| `layerwise_prefetch_layers` | `min(shared_buffers 或 stage 层数, 8)` | load 提前层数 | ≥1；过大增加显存与队列压力 |
| `layerwise_independent_layers` | `[0]` | 不参与轮转的层 | 整数列表或 `"all"`；越界报错；负值按从尾部计 |

内部键 `_layerwise_reuse_backing_bytes`、`_layerwise_reuse_layout` 由计划器写入，不应手工配置。

## 4. KVPP 与调试

| 键 | 位置 | 语义 | 约束 |
|---|---|---|---|
| `enable_kvpp` | `additional_config` | 层分片持久化，`size = tp * pcp` | DCP 必须为 1；decode-only 禁 V2/Push；eager 或 PIECEWISE；仅非 hybrid MLA |
| `kv_pool_range_debug` | `additional_config` | 打印 range/commit 调试事件 | 默认 `false`；日志关键词 `[KVPOOL_RANGE_DEBUG]` |
| `enable_offload_prefix_caching` | `extra_config` | preempt offload 是否启用前缀缓存 | 必须为 bool |
| `offload_host_memory_ratio` | `extra_config` | preempt 的 Host 内存比例 | 正有限数 |
| `cpu_bytes_to_use` / `cpu_bytes_to_use_per_rank` | `extra_config` | preempt 的 CPU 容量 | 有效值必须为正 |

## 5. 环境变量

| 变量 | 作用 | 读取位置 |
|---|---|---|
| `VLLM_RPC_BASE_PATH` | lookup ipc 根路径 | `lookup_key.get_zmq_rpc_path_lookup` |
| `MOONCAKE_MASTER` | Mooncake master 地址 | `MooncakeBackend` |
| `MOONCAKE_CONFIG_PATH` | Mooncake 配置；未设时报错 | `MooncakeBackend` |
| `MOONCAKE_GLOBAL_SEGMENT_SIZE` | 全局段大小 | `MooncakeBackend` |
| `ASCEND_ENABLE_USE_FABRIC_MEM` | 启用 fabric 内存 | `MooncakeBackend` |
| `ASCEND_GLOBAL_RESOURCE_CONFIG` | QoS 注入目标；必须是合法 JSON | `MooncakeBackend` |
| `MMC_LOCAL_CONFIG_PATH` | MemCache 配置；未设时报错 | `MemcacheBackend` |
| `MF_DEVICE_UB_QOS` | MemCache QoS | `MemcacheBackend` |
| `YR_CONFIG_PATH` | Yuanrong 配置；未设时报错 | `YuanrongBackend` |
| `LOCAL_RANK` | 本进程 rank | `BaseKVPoolWorker` |

## 6. 已废弃或会直接报错的键

| 键/入口 | 现状 |
|---|---|
| `consumer_is_to_put` | `ValueError("... has been replaced by save_decode_cache")` |
| `consumer_is_to_load` | `ValueError("... has been replaced by enable_lookup")` |
| `MooncakeConnectorStoreV1` | 仍注册，但仅弃用告警 |
| `kv_offload/simple/` | 已删除，配置不会生效 |

## 7. 真实配置样例

| 场景 | 文件 |
|---|---|
| 2 节点 1P1D，Prefill layerwise、Decode 不启用 | `tests/SIT/cases/features/kv_pool/DSv4-Flash-Memcache-PD-layerwise.yaml` |
| MemCache PD 精度 | `tests/SIT/cases/features/kv_pool/DeepSeek-V4-Flash-Memcache-PD-acc.yaml` |
| Mooncake 单机 | `tests/SIT/cases/features/kv_pool/DS-V4-Flash-W8A8-A3-Mooncake.yaml` |
| Qwen3.5 性能 | `tests/SIT/cases/features/kv_pool/Qwen3.5-397B-Memcache-perf.yaml` |
| 用户文档参数表 | `docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md` |

## 8. 读配置的顺序建议

1. 先看 `backend` 与 `use_layerwise`，确定数据面；
2. 再看 `kv_role` / `save_decode_cache` / `enable_lookup`，确定读写方向；
3. 然后看并行轴（TP/PP/DCP/PCP/KVPP）与对端大小；
4. 最后看 layerwise 调优与 offload 容量。

反过来查（先调参再看协议）最容易出现“参数生效但语义不对”的问题。
