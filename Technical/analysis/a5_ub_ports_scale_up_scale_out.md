# A5 UB 端口、FullMesh/CLOS 与 Scale-up/Scale-out 辨析

## 1. 核心结论

1. 资料中的“18 口/D”指 **950PR/950DT 每个 NPU/模组具有 18 个 UB Port**，不是整台 8 卡服务器总共 18 个。
2. 18 个物理 Port 可以按用途理解为：**7 个 X 轴 FullMesh 口、8 个 FM/出框口、2 个 H2D 相关口、1 个 H2D/参数面复用口**。这些描述体现端口能力，不能理解为所有机型都固定采用同一种接线方式。
3. FullMesh 和 UB CLOS 都可以属于 **Scale-up**；是否使用交换机、是否跨服务器，都不是 Scale-up 与 Scale-out 的判断标准。
4. Scale-up 与 Scale-out 的本质区别是**计算域边界**：前者把 NPU 组织成一个紧耦合的大计算域，后者把多个相对独立的计算节点或超节点组织成集群。
5. 原 Mooncake/HIXL 用例中的 UB 拓扑门禁失败，只能证明当前环境无法获取所需拓扑，不能直接证明 CLOS 物理链路未连接或损坏。

## 2. 每个 NPU 的 18 个 UB Port

### 2.1 端口分组

按 8 卡标准机的端口分配资料，可以先使用下面的逻辑视图：

```text
一个 950PR/950DT NPU 的 18 个 UB Port
├─ 7 个：X 轴 FullMesh
├─ 8 个：FullMesh 或出框，部分口也可用于出框参数面
├─ 2 个：H2D 相关主机通路
└─ 1 个：H2D / 参数面复用
```

更具体的端口表为：

| 端口 | 资料中的用途标注 |
|---|---|
| UDIE1 Port0 | H2D(N) |
| UDIE1 Port1–7 | X 轴 FullMesh |
| UDIE1 Port8 | H2D / 参数面 |
| UDIE0 Port0 | H2D |
| UDIE0 Port1–8 | FullMesh 或出框，其中 6 口可作出框参数面 |

这里的 `H2D(N)` 沿用资料原文，不在缺少进一步资料时扩展 `N` 的含义。

### 2.2 端口带宽与 15 个数据口的关系

资料采用的单 Port 标称速率为 448Gbps：

```text
448 Gbps ÷ 8 = 56 GB/s（单向）
双向合计约为 112 GB/s
```

刀片内 FullMesh 与出框方向常用的带宽口径为：

```text
7 个 FullMesh 数据口：7 × 112 GB/s = 784 GB/s（双向）
8 个出框数据口：     8 × 112 GB/s = 896 GB/s（双向）
15 个数据口合计：                  1680 GB/s ≈ 1.68 TB/s（双向）
```

因此，**18 个物理 UB Port 不等于 18 个 Port 全部用于 NPU 间数据面带宽**。H2D、参数面和出框复用需要按产品形态区分。

上述数字是资料的标称带宽口径，不应直接当作特定业务可获得的实际吞吐。

## 3. 7 个 FullMesh 口：8 卡刀片内两两直连

8 个 NPU 组成 FullMesh 时，每个 NPU 都要直接连接另外 7 个 NPU，因此每个 NPU 使用 7 个 FullMesh 口：

```text
NPU0 ───────── NPU1
  │ ╲          ╱ │
  │   ╲ NPU2 ╱   │
  │  ╱    │    ╲ │
NPU7 ───  …  ─── NPU3
```

其特点是：

- NPU 之间点到点直连，不经过外部交换设备；
- 跳数少、时延低，适合小规模紧耦合通信；
- 属于超节点内部的 Scale-up 超平面；
- 可承载 TP/EP 集合通信、NPU 间数据读写以及单机 KV Pool 的跨 NPU 传输等流量。

FullMesh 的限制也很明确：NPU 数量增加时，每个 NPU 所需的对等连接和端口数快速增加，不适合无限横向扩展。

## 4. 8 个出框口：CLOS 只是其中一种用途

### 4.1 在标准 PoD 中用于 UB CLOS

在标准 CLOS 组网中，NPU 的 UB 出框口连接灵衢交换设备、总线板或 Union，把多个 8 卡刀片组织成更大的超节点：

```text
8 卡刀片 A                         8 卡刀片 B
NPU 的 UB 出框口                   NPU 的 UB 出框口
        │                               │
        └────── UB CLOS 交换网络 ───────┘
```

其作用是：

- 从单机 8 卡扩展到 64 卡、1024 卡等规模；
- 让不同刀片或计算框内的 NPU 互相通信；
- 支撑大规模 AllReduce、All2All、大 EP 和跨刀片 KV 传输。

与 FullMesh 对比：

| 对比项 | FullMesh | UB CLOS |
|---|---|---|
| 连接方式 | NPU 两两直连 | 经过 UB 交换网络 |
| 典型范围 | 刀片内 8 卡 | 多刀片、多计算框 |
| 主要优势 | 跳数少、时延低 | 可扩展到更大规模 |
| 主要代价 | 端口数限制规模 | 多跳，依赖交换、路由和拓扑配置 |

两者都可以属于 Scale-up。**CLOS 描述拓扑组织方式，不代表它必然属于 Scale-out。**

### 4.2 出框口并不永远等于 CLOS 口

不同产品形态可能采用不同接法：

- FM16 可以使用出框光口构建双机 16 卡 FullMesh；
- 850E-Lite 单机 8 卡 FullMesh，不支持 UB 超节点出框；
- 定制 PoD 可能只使用部分出框口，或者采用不同的 CLOS 端口配置；
- 部分出框口还可以配置为出框参数面。

所以“8 个 CLOS 口”只是标准 PoD 语境下的简化说法，更准确的名称是 **8 个具有多种配置能力的 UB 出框口**。

## 5. 两个 H2D 相关口：主机与 NPU 之间的数据通路

**H2D = Host to Device**，表示主机侧到 NPU 设备侧的数据方向，实际系统也通常存在反向的 D2H 数据搬运。

典型路径为：

```text
磁盘 → CPU DDR → H2D 通路 → NPU HBM
```

H2D 只负责其中的“主机内存到 NPU 内存”一段。典型业务包括：

- 模型权重从 CPU DDR 加载到 NPU HBM；
- CPU offload 的权重或 KV cache 在主机 DDR 与 NPU HBM 之间搬运；
- 其他主机内存与 NPU 内存之间的数据交换。

H2D 不是：

- 8 卡 NPU 之间的 FullMesh；
- 跨刀片的 UB CLOS；
- 跨服务器或超节点的参数面集合通信。

端口表只能说明 UDIE0、UDIE1 两侧存在 H2D 相关端口。不能仅凭端口表把两个口认定为固定“一收一发”，也不能在缺少主板拓扑时断言它们分别连接哪个 CPU、是否主备或如何分担带宽。

## 6. 参数面：Scale-out 集合通信平面

### 6.1 参数面不是什么

“参数面”不是存放模型参数的磁盘，也不是权重文件加载本身。这个名称主要来自训练场景中的参数、梯度等集合通信流量。

资料中的集群网络平面可简化为：

| 平面 | 主要作用 |
|---|---|
| 超平面（Scale-up） | 超节点内部 NPU 互联，FullMesh 和 UB CLOS 属于这里 |
| 参数面（Scale-out） | 跨 Scale-up 域的服务器或超节点集合通信 |
| 数据面 | 存储读写、Checkpoint |
| 业务面 | 用户请求和业务流量 |
| 管理面 | 配置、监控、告警和运维 |

### 6.2 参数面的两种常见实现

- **RoCE**：NPU 经 1825 网卡接入 RoCE 数据中心网络；
- **UBoE**：NPU 通过出框口直接接入以太网，实现 UB over Ethernet 方向的 Scale-out 通信。

端口表中的 `H2D/参数面` 是复用能力标注，不表示该口同时固定承担两种业务，也不表示所有机器永远只有一个参数面物理口。UDIE0 的部分出框口同样可以配置为出框参数面。

## 7. Scale-up 与 Scale-out 的本质区别

最简洁的定义是：

> **Scale-up：在一个紧耦合计算域内增加 NPU，把“一台机器”做大。**  
> **Scale-out：把多个相对独立的计算节点或超节点联网，把“一个集群”做大。**

| 维度 | Scale-up | Scale-out |
|---|---|---|
| 扩展对象 | 在计算域内增加 NPU、刀片或计算框 | 增加独立服务器或超节点 |
| 系统形态 | 多个 NPU 紧耦合，像一台大计算机 | 多个节点相对独立，组成集群 |
| 通信重点 | 高带宽、低时延、NPU 间直接通信 | 跨节点路由、扩展性和故障隔离 |
| 典型拓扑 | FullMesh、UB CLOS | RoCE/UBoE、Leaf-Spine |
| 典型协议与接口 | UB、URMA、EID、HCCL | RoCE、UBoE、Ethernet/IP |
| 故障关系 | 耦合紧，局部故障可能影响整个超节点 | 节点边界更清晰，便于隔离和替换 |
| 扩展目标 | 提升单计算域的算力、显存和通信能力 | 扩大集群规模和总体容量 |

Scale-up 不等于所有 NPU 共享一块缓存一致的统一内存。各 NPU 仍拥有自己的 HBM，只是通过高速互联更紧密地交换和访问数据。

### 7.1 不能用“是否跨服务器”判断

一个 64 卡超节点可以由多个 8 卡刀片组成。刀片 A 的 NPU 经 UB CLOS 访问刀片 B 的 NPU，物理上已经跨刀片，但两端仍属于同一个 Scale-up 域，所以仍是 Scale-up。

双机 FM16 也是类似情况：物理上跨了服务器，逻辑上仍是 FullMesh Scale-up。

只有当通信跨越不同的 Scale-up 计算域时，才进入典型的 Scale-out 场景。

### 7.2 不能用“是否经过交换机”判断

- Scale-up 可以不经过交换机，例如 8 卡 FullMesh；
- Scale-up 也可以经过专用 UB 交换设备，例如 UB CLOS；
- Scale-out 大规模组网通常也经过 Leaf-Spine 以太网交换机。

因此，应区分：

- **UB CLOS 中的交换设备**：灵衢、UB Union 等 Scale-up 互联设备；
- **Scale-out 中的交换设备**：CloudEngine 等数据中心 Leaf/Spine 交换机。

数据中心 RoCE 网络也可以使用 CLOS/Leaf-Spine 拓扑。看到“CLOS”时，还需要继续确认它使用的是哪套协议、交换设备和计算域。

### 7.3 不能用“是否使用 RDMA”判断

Scale-up 和 Scale-out 都可能使用 RDMA 类语义。需要判断的是两端的计算域、协议、拓扑、路由和管理体系，而不是只看某一种通信 API 或硬件能力。

## 8. 为什么同一批出框口可能进入不同平面？

“出框”只描述物理链路离开 NPU 或服务器，并不决定逻辑网络归属：

| 场景 | 物理通路 | 逻辑归属 |
|---|---|---|
| 本机 8 卡 FullMesh | 7 个口直连另外 7 个 NPU | Scale-up |
| 双机 FM16 | 出框口连接另一台机器 | Scale-up |
| 64/1024 卡超节点 | 出框口接入 UB CLOS | Scale-up |
| 跨超节点集合通信 | NPU 直出 UBoE，或经 1825 网卡走 RoCE | Scale-out 参数面 |

可以概括为：

- **出框口**回答“物理链路从哪里出去”；
- **FullMesh/CLOS**回答“Scale-up 拓扑怎么组织”；
- **参数面**回答“跨 Scale-up 域的 Scale-out 集合通信走哪张逻辑网络”。

## 9. 对当前 8 卡 Pool 验证的启示

### 9.1 8 卡业务本身不天然依赖跨刀片 CLOS

当前验证使用 8 张 950DT，DeepSeek 模型、DP8×TP1、DP4×TP2 和单机 KV Pool 的 NPU 间业务通信都可以落在刀片内 FullMesh 上。

因此，不能简单说“这个 8 卡用例必须经过 CLOS”。原 P2/P4 Mooncake 用例检查 UB 拓扑，是因为其 **Mooncake/HIXL 初始化和自动通信资源配置路径**需要拓扑信息，而不是模型或 DP/TP 并行方式天然要求跨刀片 CLOS。

### 9.2 `urma_admin show topo` 失败的结论边界

原用例通过 `ensure_hixl_topology()` 执行：

```bash
urma_admin show topo
```

实际观察到返回码非零，并出现：

```text
Failed to recv netlink msg, ret:-1
Failed to get topo info, ret=-1
urma_admin: libnl-3.so.200: no version information available
```

这些证据只能支持：

- 当前容器或系统无法取得 HIXL 所需的 UB 拓扑；
- 原 Mooncake/HIXL 自动配置路径不可用，因此被门禁跳过；
- 问题可能来自驱动、用户态库、固件、配置、挂载或物理链路中的某一环。

不能仅凭这些信息认定 CLOS 物理链路一定未连接或损坏。

### 9.3 Memcache full-mesh 与 P4 启动失败的边界

Memcache 变体改用 `device_urma + TEST_MF_TRANSPORT_FULL_MESH=1`，门禁通过 `mfcli benchmark` 执行真实 full-mesh 数据拷贝。

P2 完整通过，证明该机的 **8 卡 FullMesh + Memcache 数据面可用**，但不证明原 Mooncake/HIXL 路径可用，也不证明 CLOS 的物理状态。

P4 在 Memcache 门禁通过后，停在 DP4×TP2 模型启动阶段，尚未发出 Pool 请求。因此，当前不能把 P4 的启动超时直接归因于 CLOS 或 Memcache 读写。需要使用无 Pool 的 DP4×TP2 对照实验，区分 DP4×TP2 启动问题与 Memcache/TP2 交互问题。

## 10. 最终记忆版

```text
Scale-up：把更多 NPU 组织成一个紧耦合的大计算域。
Scale-out：把多个独立计算域组织成更大的集群。

7 个 FullMesh 口：本机 8 卡两两直连。
8 个出框口：可接 UB CLOS，也可按产品形态用于 FM16、参数面等。
2 个 H2D 相关口：主机内存与 NPU HBM 之间的数据通路。
1 个 H2D/参数面复用口：按机型和配置承担不同用途。

是否跨服务器、是否经过交换机、是否使用 RDMA，
都不能单独用来判断 Scale-up 或 Scale-out。
```

## 参考资料

- [产品形态与 18 口分配](../base_docs/target/01_product/02_Product_Forms_and_Specifications.md)
- [Scale-up 基于 UB、Scale-out 基于 RoCE/UBoE](../base_docs/target/01_product/README.md)
- [FullMesh + CLOS 分层架构](../base_docs/target/02_super/01_SuperPoD_Architecture_and_LingQu_Bus.md)
- [超平面、参数面、数据面、业务面和管理面](../base_docs/target/03_networking_and_datacenter/01_cluster_networking_solution.md)
