# 10 本地 offload：native、preempt 与 UCM 委托

读完本篇应能回答：

1. `native` offload 复用了上游什么，替换了什么？
2. 抢占 offload 保存的是 metadata 还是真实 KV？
3. UCM 这一层在 Ascend 仓库里到底做了什么？

## 1. 三条路径的位置

它们都不进共享池，只在单机内搬运 KV，属于“池化之外的容量扩展”。放在同一篇，是为了避免与 AscendStore 的语义混淆。

| 路径 | 触发 | 数据去向 | 与池的关系 |
|---|---|---|---|
| native（OffloadingConnector） | 请求被换出/换入 | CPU 内存 | 无关，可与池并存为不同 connector |
| preempt（PreemptOffloadConnector） | 请求被抢占 | CPU block | 无关，保存被抢占请求的真实 KV |
| UCM | 由 UCM 包决定 | 外部系统 | 仅包装，不含 Ascend 实现 |

## 2. native offload

**复用什么。** 上游的 scheduler、manager、metrics 与传输生命周期完全保留；Ascend 只替换 worker 侧的 canonicalization 边界。注册入口在 `kv_transfer/__init__.py`：把 `CPUOffloadingSpec` / `TieringOffloadingSpec` 换成 `NPUOffloadingSpec` / `NPUTieringOffloadingSpec`，并把 `OffloadingConnector` 换成 `AscendOffloadingConnector`。

**为什么需要替换。** 上游假设注意力 KV 被打包成一个 tensor；Ascend 的 cache 可能是 K/V 分离、带 scale、Mamba 是列表。`AscendOffloadingConnectorWorker.register_kv_caches` 会检测这种差异，必要时构造 `CanonicalKVCacheTensor` / `CanonicalKVCacheRef`：

- 把 cache 拆成 K、V、scale、Mamba 等独立段；
- 每段用 `data_ptr + stride` 去重，避免同一底层 tensor 重复登记；
- 页大小取未 padding 的逻辑大小，映射回上游的 `GPULoadStoreSpec`；
- `hisparse_indexer` 走单独视图，不混入普通注意力段。

**搬运。** `cpu_npu.py` 用 `swap_blocks_batch`：store 方向是 D2H，先等模型 stream；load 方向是 H2D。由上游 `submit_store` / `submit_load` 触发，调度器不感知 NPU 细节。

## 3. preempt offload

**它保存真实 KV。** 这一点是旧版文档的纠错重点：不是只存 metadata。`PreemptOffloadWorker` 在 `handle_preemptions` 里阻塞执行 D2H，把被抢占请求的 KV 与 Mamba conv 状态拷到 CPU block；恢复时 `start_load_kv` 执行 H2D。

**账本。** `PreemptOffloadScheduler` 维护一个 CPU `BlockPool`，分配与释放按 block 计；`get_num_new_matched_tokens` 只在请求 `ready` 后返回可恢复长度，`update_state_after_alloc` 建立 CPU→NPU 映射。

**就绪条件。** 保存完成由全 rank 聚合后置 `ready`，不是单 rank 完成就算；load 完成通过 `get_finished` 返回。这样避免“某 rank 还没写完就开始恢复”。

**配置。** `offload_host_memory_ratio`、`cpu_bytes_to_use(_per_rank)`、`enable_offload_prefix_caching` 在构造期校验，非法值直接 `ValueError`。

## 4. UCM

`UCMConnectorV1` 是包装层：

- 真正的实现来自外部 `ucm` 包（`UCMConnector`）；
- 本地只做 reserved hook 转发：`shutdown`、`set_host_xfer_buffer_ops`、`handle_preemptions`、`build_connector_worker_meta`、`take_events`、`stats/events`、`handshake`、`reset_cache`、`get_loaded_kv_cache_group_ids`；
- 转发规则：优先用 dispatcher 自己声明的方法；没有则落到 inner `.connector`，避免基类空实现遮住真实钩子。

因此本仓库对 UCM 没有自己的键、布局或传输实现。分析 UCM 行为应读外部包，不能从这里的包装推断。

## 5. 与 kv_p2p 的边界

`kv_p2p/`（Mooncake SFA、push/pull、heartbeat、`hisparse_pd`）解决的是 **P/D 实例之间的传输**，不是“把 KV 存进共享池再复用”。两者可以同场出现（MultiConnector），但语义不同：

- 池化关心“键是否存在且可读”，可以跨请求复用；
- PD 传输关心“这一次请求的 KV 从 P 送到 D”，通常一次性。

本体系只在 [09 组合形态](09_composition.md) 提到它们的协作点，不展开内部协议。

## 6. 不变量

- native 只改 worker 侧 canonical 边界，调度语义必须与上游一致。
- preempt 的保存与恢复必须成对，且以全 rank 聚合为就绪条件。
- UCM 的行为不在本仓库，不能把包装层当实现。
- 三条路径都不能假设自己独占 block；与池共存时仍受 [05](../lifecycle/05_release_and_safety.md) 的块账本约束。

## 7. 失效模式

| 症状 | 归因 | 该看哪里 |
|---|---|---|
| offload 启动后 block id 错位 | 注册了非 offload 组 | `AscendOffloadingConnectorWorker.register_kv_caches` 的 `selected_groups` |
| Mamba 状态恢复错乱 | 只搬了注意力 KV | `derive_canonical_mappings`、`cpu_npu` |
| 抢占恢复读到半份数据 | 单 rank 完成即置 ready | `PreemptOffloadScheduler` 的 ready 聚合 |
| `offload_host_memory_ratio must be...` | 配置非法 | `PreemptOffloadConnectorV1._resolve_offload_capacity` |
| UCM 钩子无效 | 转发到了 dispatcher 的空实现 | `_get_ucm_delegate_for` |

## 8. 证据入口

- [kv_transfer/__init__.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/__init__.py)：spec 与 connector 注册
- [native/offloading_connector.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/kv_offload/native/offloading_connector.py)：`AscendOffloadingConnectorWorker.register_kv_caches`、`derive_canonical_mappings`
- [native/cpu_npu.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/kv_offload/native/cpu_npu.py)：D2H/H2D
- [preempt_offload/manager.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/kv_offload/preempt_offload/manager.py)：`PreemptOffloadScheduler`
- [preempt_offload/worker.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/kv_offload/preempt_offload/worker.py)：`handle_preemptions`、`start_load_kv`
- [ucm_connector/connector.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ucm_connector/connector.py)：`UCMConnectorV1`、`_call_ucm_reserved_hook`

## 9. 自测

1. native offload 为什么必须替换 worker 而不是 scheduler？
2. preempt offload 的“就绪”为什么必须全 rank 聚合？
3. 看到 UCM 相关问题时，第一步应该确认什么？
