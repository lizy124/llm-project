# 00 基线、证据规则与术语

本篇不解释机制，只回答三个问题：这套文档描述的是哪一份代码、结论凭什么可信、同一个词在各篇里是什么意思。所有其他篇目都默认以本篇为唯一口径。

## 1. 本版快照

| 对象 | 值 | 说明 |
|---|---|---|
| vllm-ascend HEAD | `8d122f462d99a0144d96226fa6761cf6ec86cbf5` | 2026-12-06，本版全部结论的代码依据 |
| vLLM 仓库 | 未在本地检出 | 只记录 Ascend 侧 `main verified` 配对：`65ada0c40e18d1100deee9c3deb351326a309e82` |
| 分析范围 | `vllm_ascend/distributed/kv_transfer/kv_pool/` | `ascend_store` 为主线，`kv_offload`、`ucm_connector` 为支线 |
| 明确不覆盖 | `kv_p2p/`、`sparse_kv_offload/` | 仅在 [10 offload](topics/10_offload_paths.md) 的边界一节各用一段说明 |

本版没有运行 NPU 推理、后端服务或精度测试。文中“能读到/能恢复/会报错”均指当前代码提供的路径与校验，不代表已在硬件上验证。

## 2. 与上一版的关系

上一版基于 `2982425cc7cc00249feda1eaaab3b9bf40432c11`（2026-10-19）。到本版快照之间：

- 仓库共 1540 个提交，其中 149 个触及 `kv_transfer/`；
- 该目录净变化 `+19074 / −9096`，91 个文件。

因此本次是重建而非修订。以下结构变更直接决定篇目划分：

| 变更 | 代表提交 | 对阅读的影响 |
|---|---|---|
| AscendStore 拆出 `lookup_key.py` 与 `layerwise/` 子包 | `fe05b40f1`（#19885，10-28） | `LayerBatchBuilder`、layerwise 线程与键不再在顶层 `kv_transfer.py` |
| `layerwise_cache_layout.py` 移入 `layerwise/`，新增布局决策 `cache_planner.py` | 同上 | “布局”与“布局决策”成为两个概念 |
| 删除 `kv_offload/simple/` | `babe7c69f`（#21276，11-17） | 本地 offload 只剩 native 与 preempt 两条 |
| 新增 `hisparse/`（layout / admission / draft_host_mirror） | #23156 等 | Host 常驻页的整块传输成为独立通道 |
| 新增 `in_flight_save_blocks.py`、`buffer.py`、`dspark_prefix_layout.py` | 多个 | 覆盖保护、内存登记、DSpark 分组各有独立载体 |
| 新增 `layerwise/planes/`（base / block_key / gva / block_key_offload） | `fe05b40f1` 之后 | 数据面从“if backend == mooncake”变成按协议实现 |

## 3. 证据规则

1. 每条机制结论都写“文件 + 符号”，正文不写行号：行号随代码漂移，符号相对稳定。
2. 链接一律相对本目录，前缀为 `../../../../../code/vllm-ascend/`（子目录多一级 `../`）。
3. vLLM 侧接口只写到契约名（如 `KVConnectorBase_V1`、`SupportsHMA`）。本地没有 vLLM 仓库，故不展开上游内部实现，只记录 verified commit 作为配对依据。
4. 结论分三类，措辞必须区分：
   - **强制**：代码里有 `raise`/`assert`/显式校验；
   - **默认**：配置默认值决定的行为；
   - **推导**：由两处代码组合得出，文中标注“推导”。
5. 旧版中已被本版取代的结论统一收进第 5 节，不在各篇重复维护。

## 4. 术语表（全体系唯一来源）

| 术语 | 定义 | 为什么容易混淆 |
|---|---|---|
| Core / vLLM 调度器 | 上游 `Scheduler` 与 `KVCacheManager`，负责 block 分配、prefix cache、请求生命周期 | 它不感知池的存在，只通过 connector 返回值决策 |
| Connector Scheduler | `BaseKVPoolScheduler` 及其子类，跑在调度进程 | 与 Core 调度器同名不同物，文中一律带“Connector”限定 |
| Connector Worker | `BaseKVPoolWorker` 及其子类，跑在模型执行进程 | 它持有真实 tensor 地址，Core 看不到 |
| Backend | `Backend` 抽象类及其实现（Mooncake / MemCache / Yuanrong） | 既指“存储服务”，也指“本进程内的客户端封装” |
| 数据面（data plane） | 一类传输协议：整块 `put/get`、block-key session/range、GVA alloc/lease | 不是“网络平面”，是“同一批 KV 用什么寻址和发布协议搬” |
| 整块传输 | 以 `PoolKey` 为对象、一次 `put/get` 多个内存片段 | 与 layerwise 相对，不是“一次搬一个 block”的意思 |
| layerwise | 按模型层推进 load/save 的执行粒度 | **不保证**一层一个外部对象，见 [07](topics/07_data_planes.md) |
| block-key | 一个 block/group/stage 一个对象，层数据是对象内 range | 与 GVA 的区别在寻址与发布协议，不在“是否分层” |
| GVA | 后端分配的对象地址（不是本地 tensor 指针） | 名字像“虚拟地址”，实际是池内对象句柄 |
| session | 一次写入或读取的生命周期，必须 start 后 commit/end | session 未结束，对象对其他进程不可见 |
| lease | 读取期间保护对象不被回收的租约 | 与 hit cache 的短 TTL 不是一回事 |
| publication | 对象从“写入中”变为“全局可读”的那一步 | block-key 是 commit，GVA 是 write_finish |
| 承诺（matched） | 调度器答应 Core 可以从池恢复的 token 数 | 不等于数据已到 HBM，见 [02](lifecycle/02_lookup_and_commit.md) |
| 恢复（loaded） | worker 完成拷贝、attention 可安全消费 | 以 fence/event 为准，不以方法返回为准 |
| released fence | 本地 block 已释放，物理覆盖前等待旧保存完成 | 解决“账本释放 ≠ 物理写完” |
| private KV state | 每 rank 私有、不能跨 rank 复用的状态（如部分压缩/线性注意力状态） | 决定能否用整块传输，见 [07](topics/07_data_planes.md) |
| reuse channel | 不走普通 prefix 键的复用通道：HiSparse、DSpark | 见 [08](topics/08_reuse_channels.md) |
| KVPP | 以 `tp*pcp` 为 owner 轴的层分片持久化 | 与 DCP 互斥，见 [09](topics/09_composition.md) |

## 5. 上一版结论勘误

| 上一版写法 | 本版正确读法 |
|---|---|
| `kv_transfer.py` 是大一统执行体 | 顶层只剩整块线程与拼装；layerwise 线程在 [layerwise/kv_transfer.py](../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/kv_transfer.py) |
| `layerwise_cache_layout.py` 在 `ascend_store/` 顶层 | 已移入 `layerwise/`，且布局决策在 `cache_planner.py` |
| metadata 通过 ZMQ 跨进程传输 | 只有 **查询** 走 ipc ZMQ；请求 metadata 走 vLLM 原生 `scheduler_output` 通道 |
| 存在 `kv_offload/simple/` | 已在 #21276 删除；本地 offload 只剩 native 与 preempt |
| 三种数据面由 connector 配置选择 | 由 backend 类属性 `layerwise_data_plane` 声明，connector 不自行判断 |
| layerwise 每层一个 key | Mooncake 是 block-key（对象内 range）；MemCache 是一个 GVA 对象内 offset；`LayerPoolKey` 仅剩无协议分支 |
| 外部池只有 DRAM | Mooncake 有可选 SSD 卸载；MemCache 对 SSD key 有专门恢复路径 |
| `consumer_is_to_put/load` 可用 | 构造期直接 `ValueError`，改为 `save_decode_cache` / `enable_lookup` |
| `MooncakeConnectorStoreV1` 是主入口 | 仅保留弃用告警；统一入口 `AscendStoreConnector` |
| `mooncake_rpc_port` 是正式配置 | 可用但告警，正式键为 `lookup_rpc_port` |
| 池命中即可恢复 | 还要过 `can_load`、EAGLE 裁剪、粒度对齐、`batch_is_readable` |

## 6. 维护流程

1. 更新第 1 节快照与 verified 配对。
2. 只 diff `kv_pool/`、注册入口 `kv_transfer/__init__.py`、`ascend_multi_connector.py`，先看新增/删除文件，再看类属性变化。
3. 改动涉及键或地址时，同步 [03](lifecycle/03_metadata_and_layout.md)、[06](topics/06_key_and_identity.md)、[07](topics/07_data_planes.md) 三处，避免只改一处。
4. 新增 `raise`/`assert` 时，补进 [14](reference/14_failure_modes.md)。
5. 改完跑一次链接与符号校验（见 [README](README.md) 第 4 节），确认没有指向已删文件的链接。
