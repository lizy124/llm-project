# 14 失效模式：症状 → 归因 → 该看的符号

用途：排障时先查症状，再跳到唯一符号，不要从文件头读起。报错文本是可检索关键词，代码位置用符号表示。

## 1. 启动期

| 症状/报错关键词 | 归因 | 符号 |
|---|---|---|
| `consumer_is_to_put has been replaced` | 旧配置未迁移 | `AscendStoreConnector.__init__` |
| `consumer_is_to_load has been replaced` | 同上 | 同上 |
| `Unsupported KV pool backend` | backend 名拼错或未注册 | `BaseKVPoolScheduler.__init__` |
| `Backend ... does not support layerwise KV pooling` | 后端未声明数据面 | `LayerwiseKVPoolScheduler.__init__` |
| `Mooncake layerwise does not yet support prefill/decode TP mismatch` | P/D TP 不一致 | 同上 |
| `AscendStore private KV state requires Mooncake block-key or non-layerwise` | 私有状态 + 非 block-key | 同上 |
| `Mooncake block-key layerwise supports PCP or DCP, not both` | 并行轴冲突 | `MooncakeBackend.bind_layerwise_keys` |
| `... DCP does not support enable_kvpp` | KVPP 与 DCP 冲突 | 同上 |
| `HiSparse with AscendStore has incompatible configuration` | 约束清单未满足 | `AscendStoreConnector.__init__` |
| `Invalid qos_priority` | QoS 非 0–7 整数 | `parse_qos_from_extra_config` |
| `ASCEND_GLOBAL_RESOURCE_CONFIG is not valid JSON` | 环境变量格式错误 | `MooncakeBackend` |
| `The environment variable 'MMC_LOCAL_CONFIG_PATH' is not set.` | MemCache 缺配置 | `MemcacheBackend` |
| `'MOONCAKE_CONFIG_PATH' is not set.` | Mooncake 缺配置 | `MooncakeBackend` |
| `'YR_CONFIG_PATH' is not set.` | Yuanrong 缺配置 | `YuanrongBackend` |
| `Layerwise shared-buffer KV reuse requires kv_role=kv_producer` | 共享 buffer 角色错误 | `get_layerwise_ascend_store_config` |
| `layerwise_num_shared_buffers must be at least 1` | 参数非法 | `LayerwiseCacheConfig.parse` |
| `Mooncake PP requires contiguous, nonempty model layer partitions` | PP 分区非法 | `layerwise_topology_namespace` |
| `Mooncake PP partitions must cover every model layer` | PP 分区不完整 | 同上 |
| `Each global cache group must have at least one PP owner` | PP 下某组没有 owner 层 | `BaseKVPoolWorker._collect_group_pp_ranks` |
| `block_size must be divisible by hash_block_size` | 模型/缓存配置不匹配 | `BaseKVPoolScheduler.__init__`、`coordinator`、`pool_worker` |
| `prefill_pp_layer_partition ... does not match` | P 侧分区声明与实际不符 | `KVPoolWorker._init_metadata` |
| `KVPP and DCP cannot be enabled at the same time.` | 配置互斥 | `KVPPConfig.validate` |
| `KVPP must be disabled on the decode-only node.` | 配置互斥 | 同上 |
| `KVPP supports eager execution or PIECEWISE only.` | 图模式不符 | 同上 |
| `KVPP currently supports only non-hybrid MLA models.` | 模型不符 | 同上 |
| `Layerwise offload requires a slot-release fence for every PD connector.` | 多 connector 缺 fence | `AscendMultiConnector.__init__` |
| `HiSparse with AscendStore requires kv_role='kv_both' ...` | 组合约束 | 同上 |

## 2. 查询期

| 症状 | 归因 | 符号 |
|---|---|---|
| 命中恒 0，日志 `KV pool lookup failed; reporting 0 hit tokens` | ipc 连接失败或超时 | `LookupKeyClient.lookup` |
| `KV pool lookup response ... hit_tokens=0` 但池里确有对象 | 键身份不一致 | [06](../topics/06_key_and_identity.md) 的身份因子 |
| `Mismatch in number of tokens: X vs Y` | Core 与 `LoadSpec` 不一致 | `update_state_after_alloc` |
| `Layerwise readability probe returned invalid results` | backend 返回长度/类型不符 | `_query_layerwise_block_hits` |
| `token_len=... no pooled blocks found` | 掩码把候选全过滤 | `find_reachable_hit_tokens` |
| 命中长度被截短 | EAGLE 末块 / 粒度对齐 | `get_num_new_matched_tokens` 四道裁剪 |
| 反复 miss 后突然命中旧数据 | 查询缓存过期 | `_query_contiguous_group_hits` 明确不做命中缓存 |

## 3. 传输期

| 症状 | 归因 | 符号 |
|---|---|---|
| `Layerwise batch_get_start failed keys=...` | 会话打开失败 | `_open_layerwise_get_sessions` |
| `batch_copy_put ... FAILED res=...` | 分段地址/大小不匹配 | `_handle_range_request`、`LayerBatchBuilder.build_addrs` |
| `MMC_UNMATCHED_KEY` | 重复写已提交对象 | `_prepare_single_put_session` |
| `Layerwise backend revoke failed` | 撤销也失败，对象可能残留 | `_revoke_range_keys` |
| `load_gvas: key=... lease failed` | GVA 租约获取失败 | `GvaDataPlane` |
| `AscendStore lease cleanup returned ...; backend TTL will reclaim leases` | 正常释放失败，走 TTL | `LayerwiseKVPoolWorker.get_finished` |
| attention 每层卡约 10 秒 | load gate 超时 | `AttentionLoadGate.wait` |
| `... exited with N unfinished saves` | 关闭时仍有保存未排空 | `KVCacheStoreSendingThread`、`drain_queued_saves` |
| `Layerwise range metadata must contain ...` | 任务对象缺字段 | `layerwise/kv_transfer` 的校验 |
| `RecoverSSM pooling requires ...` | 恢复 SSM 条件不满足 | `pool_worker` |
| `No recoverable tail value for group ...` | 尾块边界缺失 | `pool_worker` |
| `Missing committed hash for a Store chunk` | 未提交块被当作已保存 | `metadata` |
| `raw tensor ptr must be align to 2MB` | 地址未对齐 | `pool_worker` |
| `Segmented KV pool transfer requires contiguous data` | 分段寻址不连续 | `pool_worker` |

## 4. 回收期

| 症状 | 归因 | 符号 |
|---|---|---|
| `worker reports an invalid event` | event id 不匹配，可能重复上报 | `InFlightSaveBlockTracker.complete` |
| `Null block cannot back a boundary save` | 边界源块为 0 | `InFlightSaveBlockTracker.retain` |
| `reset_store refused; blocks still referenced` | 仍有加载中的请求 | `BaseKVPoolScheduler.reset_store` |
| `reset_store refused; in-flight saves still track ...` | 仍有在途保存 | `KVPoolScheduler.reset_store` |
| 请求迟迟不结束 | 取消路径没写终态 | `get_finished` 的 `cancelled_load_req_ids` |
| 块被复用后数据错 | 保存源未保活 | `retain_blocks_for_save` |

## 5. 复用通道

| 症状 | 归因 | 符号 |
|---|---|---|
| HiSparse 命中但读到旧页 | Host 镜像未等写完 | `draft_host_mirror`、`host_write_event` |
| DSpark 命中但草稿异常 | 只查了 target 键 | `_make_layerwise_hit_check_keys` |
| `DSpark prefix caching requires MemCache atomic write publication` | backend 不支持 write_finish | `DSparkPrefixCache.register` |
| 换模型 revision 后互相命中 | namespace 未含权重身份 | `build_pool_key_namespace` |

## 6. 观测缺口

以下现象不是 bug，但会让人误判：

- 两个 delayed-release Gauge 全仓库没有调用点，恒为 0；
- 没有 save 耗时、layerwise 耗时、lease/session/retry 指标；
- `tests/e2e/pull_request/kv_pool_watch.py` 抓的是 `vllm:ascend_store_load_get_keys`，代码实际暴露 `..._keys_total`，可能抓不到。

遇到“指标正常但体验异常”，先确认指标是否覆盖该路径，再怀疑实现。
