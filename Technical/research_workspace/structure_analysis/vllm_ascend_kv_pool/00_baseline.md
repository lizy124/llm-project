# 00 基线、证据规则与术语

本篇不解释机制，只确定三件事：文档对应哪份代码、结论按什么标准分级、术语的唯一含义。其余篇目默认以本篇为口径。

## 1. 代码快照

| 对象 | 值 | 说明 |
|---|---|---|
| vllm-ascend | `8d122f462d99a0144d96226fa6761cf6ec86cbf5` | 2026-12-06，全部结论的代码依据 |
| vLLM 上游 | `65ada0c40e18d1100deee9c3deb351326a309e82` | Ascend 侧 main verified 配对；只用于核对 `KVConnectorBase_V1`、`SupportsHMA` 等契约 |
| 分析范围 | `vllm_ascend/distributed/kv_transfer/kv_pool/` | `ascend_store` 为主线，`kv_offload`、`ucm_connector` 为支线 |
| 不覆盖 | `kv_p2p/`、`sparse_kv_offload/` | 只在 [10 offload](topics/10_offload_paths.md) 的边界一节各用一段说明 |

## 2. 结论分级

本快照只做静态源码分析，未运行 NPU 推理、后端服务或精度测试。正文中“能读到 / 能恢复 / 会报错”均指当前代码提供的路径与校验，不代表已在硬件上验证。

| 级别 | 判定标准 | 正文写法 |
|---|---|---|
| 强制 | 存在 `raise` / `assert` / 显式校验 | 直接陈述，不附加限定 |
| 默认 | 由配置默认值决定的行为 | 标明“默认” |
| 推导 | 由两处以上代码组合得出 | 标明“推导” |

## 3. 证据规则

1. 每条结论定位到「文件 + 符号」，不写行号：行号随代码漂移，符号相对稳定。
2. 链接一律相对本目录，前缀 `../../../../../code/vllm-ascend/`（子目录多一级 `../`）。
3. vLLM 侧只写契约名（`KVConnectorBase_V1`、`SupportsHMA`），不展开上游内部实现，配对版本以第 1 节为准。
4. 抽象层不越界：主线段不写 backend 内部细节，backend 内部只在专题展开。
5. 同一事实只在一处定义，其余篇目引用；术语只在本篇定义。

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
| 可加载长度（can be loaded） | 调度器判定能从池加载、并据此记入 `num_computed_tokens` 的 token 数，对应 `num_external_computed_tokens`，由 `get_num_new_matched_tokens()` 返回 | 不等于数据已到 HBM：裁剪后可能变小，分配后 load 也可能失败，见 [02](lifecycle/02_lookup_and_commit.md) |
| 恢复（loaded） | worker 完成拷贝、attention 可安全消费 | 以 fence/event 为准，不以方法返回为准 |
| released fence | 本地 block 已释放，物理覆盖前等待旧保存完成 | 解决“账本释放 ≠ 物理写完” |
| private KV state | 每 rank 私有、不能跨 rank 复用的状态（如部分压缩/线性注意力状态） | 决定能否用整块传输，见 [07](topics/07_data_planes.md) |
| reuse channel | 不走普通 prefix 键的复用通道：HiSparse、DSpark | 见 [08](topics/08_reuse_channels.md) |
| KVPP | 以 `tp*pcp` 为 owner 轴的层分片持久化 | 与 DCP 互斥，见 [09](topics/09_composition.md) |
