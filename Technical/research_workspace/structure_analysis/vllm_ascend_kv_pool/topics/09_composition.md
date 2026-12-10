# 09 组合形态：MultiConnector、KVPP 与并行轴

读完本篇应能回答：

1. 多个 connector 同时存在时，谁决定一个请求走哪条路？
2. 复用共享物理槽时，保存与等待为什么必须分两阶段？
3. KVPP、DCP、PCP 分别改变了什么，为什么不能随意叠加？

## 1. 组合为什么难

单 connector、单缓存组、单一并行轴是最简单的情况。一旦出现下列任一情况，就多出一层“协调契约”：

- 多个 connector 共享同一批 block（例如 AscendStore + HiSparse + PD 传输）；
- 一个模型有多个缓存组（full attention、SWA、Mamba、压缩组）；
- 并行轴改变布局（PP 分层、DCP 切 token、PCP 切状态、KVPP 切层）。

这些组合的共同风险是：**两个组件都认为自己拥有某个资源**。本篇按“谁拥有、谁等待、谁先写”来梳理。

## 2. MultiConnector

`AscendMultiConnector` 覆盖上游 `MultiConnector`，主要做四件事。

**2.1 子 connector 展开。** 子配置来自 `connectors` 列表；`_get_connector_classes_and_configs` 会把 `MooncakeConnectorV2` / `MooncakePullConnector` 替换为实际实现类，并在 HiSparse 共存且 `transfer_backend == "memfabric"` 时改用 HiSparse 版本。SFA 包装在展开前就做能力检查，避免创建一半再失败。

**2.2 请求路由。** 每个请求有一个 `chosen_connector`。`update_state_after_alloc` 会把真实 block 表发给**所有**子 connector（上游契约），但 `num_external_tokens` 只给被选中的 connector，或声明了 `requires_full_blocks_on_update_after_alloc` 的 connector。这样 offloading 子 connector 能感知其他 connector 分配的块并刷新引用，又不会误以为自己命中了外部前缀。

**2.3 槽位复用分两阶段。** layerwise 共享 buffer 时：

- `save_kv_layer` 先让“能报告槽位可复用”的 provider 关闭新槽 gate，再让其他 connector 发布可能启用复用的工作；
- `on_kv_cache_written` 同样先 provider 后 sibling；
- `wait_for_layer_load` 如果 AscendStore 已经接住外部 waiter，就跳过 provider 的重复等待，否则保留 provider 等待以保护共享槽；
- 若存在共享 buffer 且子 connector 多于一个，要求每个 PD connector 都提供 slot-release fence，否则构造期报错。

**2.4 关闭顺序。** HiSparse + AscendStore 共存时，先关 Store 再关 HiSparse，因为 Store 的传输还在读 Host 页；其他组合先关 provider 再关普通 connector。

失败隔离是有限的：子 connector 的异常会向上抛；Copy-SFA 槽位冲突直接 `RuntimeError`；不支持的组合在构造期就拒绝，而不是运行时降级。

## 3. KVPP

KVPP 把“层”作为并行轴：每个 owner 只持久化自己负责的层分片。

- `KVPPConfig.size = tensor_parallel_size * prefill_context_parallel_size`；
- worker 用 `kvpp_rank = pcp_rank * tp + tp_rank` 进入键与 rank 计算；
- 只注册 owner 层，`group_tp_size` 变为 `tp * pcp`，复制因子为 1；
- `put_step = 1`，因为各 owner 写的是不相交分片。

强制约束（`KVPPConfig.validate`）：

| 约束 | 原因 |
|---|---|
| DCP 必须为 1 | layer 分片与 token 分片叠加后无法唯一寻址 |
| decode-only 节点禁用 Mooncake V2 / Push | 该节点没有 owner 层可写 |
| 仅 eager 或 PIECEWISE | 图捕获无法表达逐层 owner |
| 仅非 hybrid MLA | 混合组的层归属不稳定 |

namespace 也要变：PP=1 且启用 KVPP 时，`layerwise_topology_namespace` 返回 `kvpp-tp{tp}-pcp{pcp}`，与普通复制布局区分。

## 4. PCP 与 DCP

| 轴 | 切什么 | 对块的影响 | 对键的影响 |
|---|---|---|---|
| DCP | 切 token 上下文 | token-sharded 组 block size × dcp | 追加 `@dcp_size/@dcp_rank` |
| PCP | 切状态头 / 复制 KV | 只影响 sharded state 组的分片 | 追加 `@pcp_size/@pcp_rank` |

两条推论：

- DCP 下不能用 `tp_rank % put_step == 0` 选写入者，必须按 `(dcp_rank, head)` 组取最小 rank，否则非 0 分片会被全部丢弃；
- PCP 副本只在 DCP 关闭时去重；DCP 打开后副本内容不再相同。

Mooncake block-key 明确拒绝 `PCP + DCP` 同时开启，以及 `KVPP + DCP`。

## 5. 混合缓存组

一个模型可能同时有 full attention、SWA、Mamba align、压缩组：

- 每组有自己的 block size，传输粒度取所有可缓存组的最小公倍数；
- SWA 组的可保存块由 mask 决定，不能按“前缀连续”假设；
- Mamba 组要求 `mamba_cache_mode="align"`，否则直接 `NotImplementedError`；
- `sharded_mamba_group_ids` 中的组每个 rank 都写自己的状态分片，不能按 TP 去重。

## 6. 不变量

- 一个资源只能有一个“最终写入者”；共享槽必须由 provider 先关 gate。
- 所有子 connector 必须看到真实 block 表，否则引用刷新会漏。
- 组合不兼容时构造期失败，不能等到第一次传输。
- 并行轴必须同时进入键、块大小、去重规则三处，只改一处会产生“能跑但命中异常”。

## 7. 失效模式

| 症状 | 归因 | 该看哪里 |
|---|---|---|
| `Layerwise offload requires a slot-release fence for every PD connector` | 多 connector 共享 buffer 但缺少 fence | `AscendMultiConnector.__init__` |
| 某 connector 的保存引用了已释放块 | 未把真实 block 表发给所有子 connector | `update_state_after_alloc` |
| KVPP 启动即报 DCP/DECODE 冲突 | 配置组合非法 | `KVPPConfig.validate` |
| PCP+DCP 启动报错 | Mooncake block-key 不支持 | `MooncakeBackend.bind_layerwise_keys` |
| 混合组某些前缀永不命中 | 某组 mask 未参与保存 | `store_mask`、SWA 掩码 |

## 8. 证据入口

- [ascend_multi_connector.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/ascend_multi_connector.py)：`_get_connector_classes_and_configs`、`update_state_after_alloc`、`save_kv_layer`、`shutdown`
- [ascend_config.py](../../../../../../code/vllm-ascend/vllm_ascend/ascend_config.py)：`KVPPConfig`
- [metadata.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/metadata.py)：`infer_group_block_sizes`、`infer_group_cache_families`、`get_sharded_mamba_group_ids`
- [layerwise/pool_worker.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/pool_worker.py)：`_is_layerwise_save_leader`、`_groups_for_layerwise_transfer`
- [coordinator.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/coordinator.py)：`store_mask`、`load_mask`

## 9. 自测

1. 为什么外部 token 数只发给被选中的 connector？
2. KVPP 为什么必须关闭 DCP？
3. 共享槽复用时，如果 sibling 先于 provider 写，会发生什么？
