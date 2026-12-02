# 单机 8 卡 Memcache 池化：默认 `device_urma` 的 CLOS 依赖与 FULL_MESH 路径

## 1. 问题与核心结论

问题：单机 8 卡运行 Memcache KV Pool，如果不设置 `TEST_MF_TRANSPORT_FULL_MESH=1`，为什么在 CLOS 不可用的机器上跑不起来？

核心结论：

> **“单机 8 卡”只是部署形态。当前默认 `device_urma` 实现仍按 CLOS fabric 路径构建端点并建立通道，不会因为 rank 位于同一台机器就自动改走板内 FullMesh。CLOS 不可用时，默认路径会在拓扑/EID 初始化或通道建链阶段失败。设置 `TEST_MF_TRANSPORT_FULL_MESH=1` 后，实测会跳过 `peer2net` 依赖，改走板内 mesh，因此可以绕开 CLOS 缺口。**

这属于**当前软件传输路径的选择问题**，不是“单机池化在物理上天然必须经过 CLOS”。

为避免术语歧义，本文将：

- 板内 8 卡 FullMesh 单独称为“板内 FullMesh”或“板内 mesh”；
- UDIE0 出框后的 UB CLOS 称为“出框 CLOS”或“窄义超平面”；
- 不把“出框 CLOS 不通”写成“整个 Scale-up 都不通”。

## 2. 单机 8 卡池化为什么需要 NPU 间传输？

8 个 DP rank 各自运行 LocalService、贡献 Pool DRAM 并处理请求。某个 rank 命中的 KV 可能位于另一个 rank 贡献的 Pool 段中，因此需要跨 NPU 读取：

```text
rank 0 发起 Pool 查询
        ↓
命中 rank 3 贡献的 Pool 段
        ↓
通过 NPU 间传输路径读取 KV
        ↓
目标引擎继续计算
```

单机 8 卡物理上存在板内 FullMesh，但软件必须明确选择这条路径。默认选择 CLOS、而 CLOS 又不可用时，Pool 就无法完成启动。

## 3. 默认 `device_urma` 的实际初始化链

既有排查记录中的调用栈为：

```text
Memcache LocalService
  ↓
SMEM / HYBM
  ↓
InitTransManager
  ↓
device_urma OpenDevice(UB_CTP)
  ↓
BuildLocalEndpointDescLocked
  ↓
urma_topo_manager::GetPeer2NetEid(protocol=UB_CTP)
  ↓
查找 layer-1 CLOS 的 PEER2NET 拓扑和 plane_0 EID
```

这条路径依赖以下资源同时成立：

| 资源 | 默认路径要求 |
|---|---|
| 驱动 topo | 存在 `PEER2NET / layer=1 / CLOS` 边 |
| 出框端口 | 对应 UDIE0 的 `0/1–0/8` 等 CLOS 端口描述 |
| rootinfo | 存在与 CLOS 边端口相匹配的 `plane_0` EID |
| 实际 fabric | CLOS 通道能够正常建链，而不只是配置文件中存在地址 |

因此，**即使所有 rank 都在同一台机器中，默认初始化路径仍会查找 CLOS 出框资源。**

## 4. 不设置 FULL_MESH 时的两类失败

### 4.1 第一类：topo 或 EID 缺失，端点构造直接失败

典型日志：

```text
GetPeer2NetEid no peer2net edge, protocol=UB_CTP
get peer2net EID failed ret=-100
```

这表示软件在构造本地端点描述时，就找不到 CLOS 方向的 `peer2net` 资源，Pool 在初始化阶段失败。

在既有 `lab-worker-a5-02` 记录中，曾观察到：

- 驱动 topo 缺少 8 条 `PEER2NET / layer=1 / CLOS` 边；
- 缺失边对应端口为 `0/1–0/8`；
- rootinfo 也曾缺少 `plane_0` EID；
- 即使 rootinfo 后来重新出现，topo 与 rootinfo 仍可能不一致。

这类证据支持“UDIE0 出框 CLOS 配置缺失会导致默认 `device_urma` 初始化失败”。

### 4.2 第二类：配置补齐，但实际 CLOS 不可达，通道永久等待

同一旧机补齐 topo 和 rootinfo 后，初始化可以继续向前：

```text
Prepare success
ImportRemoteMemKeysLocked ... success
WaitForChannelsReady ... pendingPeerCount: 1
```

但通道一直无法 ready。进一步 `ub_ping` 结果为：

| 路径 | 结果 |
|---|---|
| 板内 `plane_1`，dev0 → dev1 | 正常 |
| 板内 `plane_1`，dev1 → dev0 | 正常 |
| CLOS `plane_0`，dev0 → dev1 | 100% 丢包 |
| CLOS `plane_0`，dev1 → dev0 | 100% 丢包 |

因此，完整故障链是：

1. topo/EID 缺失解释前期的端点初始化失败；
2. 补齐配置后仍无法建链；
3. `ub_ping` 进一步证明出框 CLOS 实际不可达。

不能只把最终问题归结为“配置文件少了几行”，还需要考虑 CLOS 链路、交换网络、路由、固件或物理连接。

## 5. 设置 `TEST_MF_TRANSPORT_FULL_MESH=1` 后发生什么？

既有同机对照实验显示：

| 阶段 | 默认 `device_urma` | `TEST_MF_TRANSPORT_FULL_MESH=1` |
|---|---|---|
| 端点构建 | 调用 `GetPeer2NetEid`，依赖 `plane_0` CLOS | 跳过 `peer2net` 查找 |
| 内存注册 | 只能推进部分 rank | 8 个 `localId`（0–7）全部注册 |
| 通道状态 | `WaitForChannelsReady` 永久 pending | 正常完成 |
| 服务状态 | 启动失败或卡住 | `Application startup complete` |

路径可简化为：

```text
默认 device_urma
  → GetPeer2NetEid
  → plane_0 / 出框 CLOS
  → CLOS 不可用时初始化失败或建链卡住

FULL_MESH=1
  → 跳过 peer2net
  → 使用板内 mesh
  → 8 个 localId 注册并完成建链
```

这里的机制描述来自实测日志和路径对照。它证明该开关能够绕开当前机器的 CLOS 依赖，不应被扩展解释为所有版本、所有规模下的通用自动回退机制。

## 6. 为什么系统不自动回退到 FullMesh？

从当前实测行为看，**默认路径没有因 CLOS 不可用而自动回退到 FullMesh**。`TEST_MF_TRANSPORT_FULL_MESH` 是显式的传输路径选择开关，而不是失败后的自动备用路径。

以下配置或事实都不能代替拓扑选择：

- `world_size=256` 只是规模或容量上限，不表示软件已经确认实际部署是单机 8 卡；
- rank 位于同一操作系统或同一容器，不等于传输层自动选择板内 mesh；
- `urma_admin show` 中端点全为 ACTIVE，不等于 CLOS fabric 已可用；
- 板内 FullMesh 物理存在，不等于默认 `device_urma` 会使用它。

是否应在单机场景自动选择 FullMesh，可以作为软件设计优化讨论，但不是当前已验证的行为。

## 7. FULL_MESH 的适用范围与限制

### 可以证明

- 单机 8 卡板内 mesh 能够提供 Pool 所需的 NPU 间数据通路；
- 可以绕开默认 `device_urma` 对出框 CLOS 的端点构建依赖；
- 当前 12.28 上，P2 的 Memcache full-mesh 变体已完整通过语义、命中、隔离和性能检查。

### 不能证明

- 出框 CLOS 已恢复；
- 跨刀片、跨节点的原生 `device_urma` 已可用；
- 原 Mooncake/HIXL 路径也已通过；
- 所有单机部署都可以不考虑版本、拓扑和资源配置直接使用该变量。

跨刀片或跨节点 Pool 不能仅依靠板内 FullMesh，仍需要 CLOS、UBoE 或其他跨域传输路径。

## 8. “依赖 CLOS 建链”不等于“本地 KV 一定绕出机框”

目前直接证据是：

- 默认初始化会调用 `GetPeer2NetEid`；
- 该过程需要 CLOS 拓扑和 EID；
- CLOS 不可达时通道无法 ready。

因此可以确定的是**默认实现依赖 CLOS 完成端点构建和建链**。

不能仅凭这些日志进一步断言：每一个只在本机 NPU 间传输的 KV 数据包，都一定经过外部 CLOS 交换机绕行。实际数据转发路径需要更底层的链路统计、路由或抓包证据。

## 9. 与当前 P4 启动失败的边界

当前 12.28 的 P4 Memcache full-mesh 变体中：

- `mfcli benchmark` 的 8 卡 full-mesh 数据面门禁已通过；
- 随后 DP4×TP2 模型启动超时；
- 失败发生在任何 Pool 请求之前；
- 尚未产生 P4 的 Pool 命中、语义、隔离或性能结果。

因此，P4 当前启动超时不能直接归因于 CLOS 或 Memcache 读写，需要无 Pool 的 DP4×TP2 对照实验进一步区分模型启动问题与 Pool/TP2 交互问题。

本轮没有单独在 12.28 复测“去掉 FULL_MESH 后 8 卡 Memcache 必然失败”。默认路径的 CLOS 依赖结论来自既有调用栈、旧机同机对照和 `ub_ping` 证据；当前机器上的 FULL_MESH 成功则由 P2 实测确认。

## 10. 推荐排查顺序

1. 明确后端和协议：`backend=memcache`、`ock.mmc.local_service.protocol=device_urma`。
2. 确认是否显式设置 `TEST_MF_TRANSPORT_FULL_MESH=1`，不要把默认路径与 full-mesh 路径混为一次实验。
3. 用 `mfcli benchmark` 验证实际数据面，而不只检查设备文件或 ACTIVE 状态。
4. 只读检查驱动 topo 中的 layer-1 CLOS 边、UDIE0 出框端口和 rootinfo 的 `plane_0` EID，确认端口存在交集。
5. 分别验证板内 `plane_1` 和出框 `plane_0` 的 `ub_ping`，避免把板内正常误判为 CLOS 正常。
6. 将失败区分为 topo/EID 初始化失败、通道建链等待、模型启动超时和实际 Pool 请求失败，不跨阶段归因。

## 11. 最终记忆版

```text
单机 8 卡只是部署位置，不会自动改变传输实现。

默认 device_urma：
  构造 UB_CTP 端点
  → 查找 peer2net / plane_0
  → 依赖出框 CLOS
  → CLOS 不可用时初始化失败或建链等待

TEST_MF_TRANSPORT_FULL_MESH=1：
  跳过 peer2net
  → 使用板内 mesh
  → 8 个 localId 完成注册和建链
  → 可以绕开 CLOS，但不代表 CLOS 已修复

所以：
单机默认路径跑不了，是“当前软件默认选择 CLOS + 当前 CLOS 不可用”的共同结果，
不是单机池化的物理必然要求。
```

## 参考资料

- [A5 Pool device_urma 排查记录](../../Proposals/ascend_project/pool_ci/a5_watch/a5_pool_device_urma_investigation.md)：默认调用栈、topo/rootinfo 要求、两类失败、`ub_ping` 和 FULL_MESH 同机对照。
- [A5 产品形态与端口分配](../base_docs/target/01_product/02_Product_Forms_and_Specifications.md)：18 个 UB Port、FullMesh 与出框口的产品口径。
- [超平面与参数面的组网定义](../base_docs/target/03_networking_and_datacenter/01_cluster_networking_solution.md)：Scale-up、Scale-out 及各网络平面的逻辑划分。
