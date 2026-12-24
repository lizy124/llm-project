# 01 心智模型：谁在什么位置、对什么负责

读完本篇应能回答：

1. 一次池化命中，哪几个角色必须达成一致，才能让 Core 跳过计算？
2. 为什么“Scheduler 说命中了”与“数据已经可用”是两件事？
3. 看到一个新 backend 或新开关时，应该先判断它属于哪一维？

本篇只给模型，不给实现。每条结论在后续篇目中都有对应机制。

## 1. 一句话模型

AscendStore 做的事，是把 vLLM Core 分配的 **HBM block** 按“外部对象”存进一个共享池；需要时先把外部对象的可加载长度**报**回 Core，再由 worker 在真正消费前把数据搬回指定的 block。Core 只认这个数，数据是否到位由 connector 自己用 session / lease / fence 保证。

## 2. 五个角色

（Excalidraw 版角色图见 [01_mental_model.excalidraw.md](../../../diagrams/vllm_ascend_kv_pool/01_mental_model.excalidraw.md)）

| 角色 | 所在进程 | 代码入口 | 它能看见什么 | 它看不见什么 |
|---|---|---|---|---|
| Core Scheduler | 调度进程 | 上游 `Scheduler`、`KVCacheManager` | token、block 分配、prefix cache、请求状态 | pool 对象、HBM 地址、传输线程 |
| Connector Scheduler | 调度进程 | [AscendStoreConnector](../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/ascend_store_connector.py) 的 SCHEDULER 角色 → `BaseKVPoolScheduler` | 请求哈希、block 表、命中长度、池客户端 | 真实 tensor 指针、写线程进度 |
| Connector Worker | 每个模型执行 rank | 同文件 WORKER 角色 → `BaseKVPoolWorker` | 注册的 KV tensor、地址、本地 block id | Core 的调度决策 |
| Backend | 调度与执行进程各一份客户端 | `backend/` 下的 `MooncakeBackend` / `MemcacheBackend` / `YuanrongBackend` | 池内对象的键、元数据、可读性 | 本地 block 的生命周期 |
| 存储服务 / 传输引擎 | 独立进程或设备侧 | Mooncake Master、MemCache、元数据服务 | 对象与分片 | 请求语义 |

关键分界：**调度进程只报可加载长度，执行进程才碰数据**。两者通过 vLLM 原生的 `scheduler_output.kv_connector_metadata` 传递 `AscendConnectorMetadata`，不存在第二条 RPC 通道。

```text
调度进程                                  执行进程（每个 TP/PP rank）
┌──────────────┐   metadata   ┌──────────────────────────────┐
│ Core Scheduler│ ──────────> │ Connector Worker             │
│      │        │             │  ├─ send thread（save）      │
│      ▼        │             │  ├─ recv thread（load）      │
│ Connector     │             │  └─ backend client           │
│ Scheduler     │             └──────────┬───────────────────┘
│  ├─ backend client                     │ put/get/session
│  └─ lookup client（仅整块）             ▼
└──────┬──────────────────────── 共享池（DRAM / SSD）
       │ ipc ZMQ lookup（仅整块路径，rank0 的 LookupKeyServer 应答）
       └────────────────────────> rank0 Worker
```

layerwise 路径不经过这条 ZMQ：Scheduler 直接用 backend 的 `batch_is_readable` 探测，因为 layerwise 的键由 backend 协议模块统一生成，调度侧本来就能构造。

## 3. 一次请求的十个动作

（分阶段 Excalidraw 图见 [request_lifecycle_ten_actions.excalidraw.md](../../../diagrams/vllm_ascend_kv_pool/request_lifecycle_ten_actions.excalidraw.md)：1～5 是准备顺序，6/7 共享 attention 边界并跨层流水，8 触发 9/10 收尾。）

| # | 动作 | 谁做 | 详见 |
|---|---|---|---|
| 1 | 查询外部命中长度 | Connector Scheduler | [02](lifecycle/02_lookup_and_commit.md) |
| 2 | 裁剪命中（EAGLE、末 token、粒度）并写 `LoadSpec` | Connector Scheduler | [02](lifecycle/02_lookup_and_commit.md) |
| 3 | Core 分配 block，`update_state_after_alloc` 置 `can_load` | Core + Scheduler | [02](lifecycle/02_lookup_and_commit.md) |
| 4 | 生成 `ReqMeta`，进入 `AscendConnectorMetadata` | Connector Scheduler | [03](lifecycle/03_metadata_and_layout.md) |
| 5 | 绑定 metadata，layerwise 预排本步任务 | Connector Worker | [04](lifecycle/04_execution.md) |
| 6 | 逐层 load，attention 消费前等待 fence | Worker + recv 线程 | [04](lifecycle/04_execution.md) |
| 7 | save 入队，commit / write_finish 发布 | Worker + send 线程 | [04](lifecycle/04_execution.md) |
| 8 | 回传完成事件、失败请求、块错误 | Worker → Scheduler | [05](lifecycle/05_release_and_safety.md) |
| 9 | 释放本地块，覆盖前等待旧保存 | Core + `InFlightSaveBlockTracker` | [05](lifecycle/05_release_and_safety.md) |
| 10 | 会话/租约归还，异常路径回收 | Worker | [05](lifecycle/05_release_and_safety.md) |

## 4. 四条不变量

这四条是后面所有“为什么”的根。任何一条被破坏，症状都在别处出现。

**I1 可加载长度 ≠ 数据已就位。**
`get_num_new_matched_tokens` 返回的是“可以恢复多少 token”，Core 据此跳过计算；数据要等 worker 的 load 完成才在 HBM 里。因此所有等待点必须挂在真正消费之前，而不是方法返回时。

**I2 对外可见性只有两种来源。**
block-key 对象在 `batch_commit` 之后才可读；GVA 对象在 `batch_write_finish` 之后才可读。没有第二条“写完了”的信号，`get_finished`、`exists` 都不能替代 publication。

**I3 本地 block 的释放必须晚于两类事实。**
(a) 该块作为 load 目标已经完成；(b) 该块作为 save 源已被引用保护或写完。前者由 `get_finished` 的 recving 部分保证，后者由 `InFlightSaveBlockTracker.retain/complete` 保证。Core 的 `request_finished` 返回 `False`，正是承认“connector 不额外拖延请求生命周期，改用自己的块账本”。

**I4 键身份必须跨进程可重建。**
键由“模型身份 + 分组 + 并行轴 + 布局命名空间 + 块哈希”组成。Scheduler 与 Worker 各自独立构造，任何一方漏掉 PP/DCP/PCP/KVPP 因子，表现为命中率异常而不是报错。

## 5. 三个正交维度

看任何开关或新 backend，先归到下面某一维，避免把“执行粒度”当成“数据面”。

| 维度 | 取值 | 由什么决定 |
|---|---|---|
| 执行粒度 | 整块 / layerwise | `use_layerwise`；layerwise 还要求 PIECEWISE 图 |
| 数据面 | 整块 `put/get` / block-key / GVA | backend 类属性 `layerwise_data_plane` |
| 复用通道 | 普通 prefix 键 / HiSparse / DSpark | 缓存布局、模型能力与 connector 组合 |

三者可以叠加，但有限制：HiSparse 要求整块且 `kv_role=kv_both`；DSpark 要求 layerwise + GVA + producer；Mooncake layerwise 不支持 prefill/decode TP mismatch。

## 6. 三个高频误读

1. **“layerwise 就是一层一个 key”。** 只有没有专用协议的分支才用 `LayerPoolKey` 逐层建键；Mooncake 是一个 block/group/stage 对象内多层 range，MemCache 是一个 GVA 对象内多层 offset。
2. **“查到命中就能恢复”。** 还要过 EAGLE 末块裁剪、`can_load`（`_process_hit_without_alloc`）、传输粒度对齐、可读性探测。任何一项不满足，命中长度会被缩短或退回 0。
3. **“Scheduler 知道数据在哪”。** 它只知道键和长度；地址在 worker 注册 KV cache 时才存在，`ReqMeta` 里的地址数组由 worker 侧构造。

## 7. 自测

1. 为什么 lookup 走 ZMQ，而 load 的 metadata 不走？（提示：谁需要在本进程外获取信息）
2. 如果 `request_finished` 返回 `True` 会发生什么？返回 `False` 后谁负责防止块被覆盖？
3. 一个 backend 只实现 `put/get`，它能否支持 layerwise？在哪一行被拒绝？
