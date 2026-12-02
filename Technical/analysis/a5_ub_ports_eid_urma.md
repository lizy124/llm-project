# A5 中 UB、18 个 UB Port、EID 与 URMA 的关系

## 1. 核心结论

**UB 不是指“18 个 UB 口”。**

这里的 **UB（Unified Bus，统一总线）** 指灵衢互联所基于的总线与通信体系；**18 个 UB Port** 则是 A5 950DT 单颗 NPU 接入这套通信体系的物理端口资源。

两者是“通信体系”和“物理接口”的关系：

| 概念 | 含义 | 类比 |
|---|---|---|
| **UB** | NPU 间互联使用的总线、链路和通信体系 | 整个道路网络 |
| **UB Port** | NPU 接入 UB 的物理端口 | 道路上的出入口 |
| **EID** | UB 通信端点的逻辑地址 | 通信双方的地址 |
| **URMA** | 基于 UB 进行远端内存访问和通信的机制 | 使用道路运送货物的运输机制 |

最简洁的理解是：

> **18 个 UB 口是“物理接口”，UB 是“互联体系”，EID 是“这个互联体系里的逻辑通信地址”。**

## 2. 18 个 UB Port 是什么？

对于当前讨论的 A5 950DT，每颗 NPU 有 **18 个 UB Port**。它们是芯片实际拥有的硬件接口，不是软件生成的逻辑编号，也不是 EID。

当前讨论的端口分配为：

```text
18 个 UB Port
├── 7 个：板内 FullMesh
├── 8 个：UDIE0 出框 CLOS
├── 2 个：H2D
└── 1 个：H2D / 参数面复用
```

其中：

- 板内 FullMesh 端口用于 NPU 之间的板内直连；
- UDIE0 出框端口用于连接出框 CLOS 交换网络；
- H2D 及复用端口承担相应的主机侧或参数面连接能力；
- 端口的具体用途需要结合产品形态、驱动 topo 和实际配置判断，不能只根据端口数量推断当前软件一定使用哪条路径。

产品资料中的端口分配见 [产品形态与规格](../base_docs/target/01_product/02_Product_Forms_and_Specifications.md) §3；FullMesh 与 CLOS 的分层互联关系见 [超节点架构与灵衢总线](../base_docs/target/02_super/01_SuperPoD_Architecture_and_LingQu_Bus.md) §2。

## 3. UB 与 UB Port 的区别

可以把二者分别理解为：

```text
UB
= 总线协议 + 物理链路 + 交换与路由 + 通信端点 + 相关软件机制
```

```text
UB Port
= NPU 接入 UB 的一个物理接口
```

### 3.1 “总线”不只是物理上的线

**物理导线只是 UB 的一部分。**“总线”在这里指一套完整的互联架构，类似 PCIe 也不只是插槽和铜线，而是包含物理接口、链路、控制器和通信协议的一整套体系。

UB 可以分层理解为：

```text
UB 互联体系
├── 物理层
│   ├── NPU 上的 UB Port
│   ├── 高速 SerDes / Lane
│   ├── PCB 走线、连接器、电缆
│   └── 光模块、光纤、交换设备物理接口
│
├── 链路层
│   ├── 链路建立与训练
│   ├── 数据编码与传输
│   ├── 链路检错、重传
│   └── 链路状态管理
│
├── 网络与寻址层
│   ├── FullMesh / CLOS 拓扑
│   ├── UB 交换与路由
│   └── EID 端点寻址
│
└── 通信与软件层
    ├── UB_CTP 等协议
    ├── URMA 通道与远端内存访问
    ├── HCCL / HYBM / Memcache
    └── topo、rootinfo 等配置
```

物理线、电缆或光纤只负责承载信号；完整的 UB 还包括链路建立、数据传输、拓扑与路由、EID 寻址以及上层软件通信机制。

因此：

- “NPU 有 18 个 UB Port”描述的是**硬件接口数量**；
- “NPU 通过 UB 通信”描述的是**使用哪套互联体系**；
- “使用 UB_CTP / URMA 建链”描述的是**软件采用哪种通信协议和机制**；
- 这三句话处在不同层次，不能互相替换。

### 3.2 SerDes 与 Lane 是什么？

**SerDes 和 Lane 都是物理层概念，但 SerDes 是芯片里的收发电路，Lane 是高速串行传输通道。**

#### SerDes：串行器 / 解串器

**SerDes = Serializer / Deserializer，串行器 / 解串器。** 它负责在芯片内部并行数据和链路上的高速串行数据之间转换：

```text
发送方向：
NPU 内部的并行数据
        ↓
SerDes 串行化
        ↓
转换为高速串行比特流
        ↓
通过 Lane 发出

接收方向：
从 Lane 收到高速串行比特流
        ↓
SerDes 解串、恢复数据
        ↓
转换为 NPU 内部可处理的并行数据
```

可以简化为：

```text
并行数据 → SerDes → 串行数据 → 链路
链路 → 串行数据 → SerDes → 并行数据
```

使用 SerDes 的原因是：芯片内部数据位宽很大，如果直接为每一位都引出一根线，会导致引脚和布线数量过多。SerDes 将数据转换成高速串行流，用较少的物理通道实现高带宽传输。

所以，**SerDes 是 NPU 或交换芯片中的硬件电路，不是 PCB 上的导线。**

#### Lane：高速串行传输通道

**Lane 指一条独立的高速串行传输通道。** SerDes 转换出的高速串行数据，就通过 Lane 在两块芯片之间传输。

在板内电互联场景中，可以直接把 Lane 理解成“线”，但通常不是单独一根普通电线，而是**一对差分信号线以及两端的 SerDes 收发电路**。一个传输方向可以简单画成：

```text
NPU A 发送端                         NPU B 接收端
SerDes TX                              SerDes RX
    │                                      │
    ├── P 信号线 ═══════════════════════→ P
    └── N 信号线 ═══════════════════════→ N
```

这里：

- 中间的 `P/N` 两根物理信号线构成一个**差分线对**；
- 数据通过这对线从 NPU A 传到 NPU B；
- 这一对线和两端的收发电路合起来，形成一条单向的高速串行 Lane。

因此，在电互联场景下可以先记住：

```text
一条单向 Lane ≈ 一对差分铜线 + 两端 SerDes
```

**“通道”不是另一个额外的物理器件，而是在强调“这是一条能够传输一路高速串行数据的完整路径”。**“线”主要指中间的物理介质，“Lane”则描述由物理介质和两端收发电路共同形成的完整传输路径。

如果采用双向同时传输，可能还会有独立的发送线对和接收线对：

```text
发送方向：TX_P / TX_N → RX_P / RX_N
接收方向：RX_P / RX_N ← TX_P / TX_N
```

不过，不同总线对 Lane 的定义不完全相同：有些把单向通道称为 Lane，有些把一对收发通道合称为 Lane。**UB 的具体引脚数量、单双向组织方式，需要以 950DT 的 UB 电气和封装规范为准，不能只根据 `4 × 112 Gbps` 推断。**

光互联时，Lane 的中间承载介质不再是铜线，而是光链路：

```text
发送端 SerDes
      ↓
光模块完成电光转换
      ↓
光纤传输
      ↓
对端光模块完成光电转换
      ↓
接收端 SerDes
```

这时 Lane 仍然存在，只是物理承载从 PCB 差分线换成了光模块和光纤。

所以，“Lane 不是线”的说法不够直观。更准确的表述是：

> **在电互联中，Lane 通常落实在一对差分信号线上；它不是单独一根普通电线，而是由物理线对和两端 SerDes 收发电路构成的一条数据传输路径。**

#### UB Port、SerDes 和 Lane 的关系

一个 UB Port 通常聚合多条 Lane，并配备相应的 SerDes 收发通道：

```text
一个 UB Port
├── Lane 0 ← 对应的 SerDes 收发通道
├── Lane 1 ← 对应的 SerDes 收发通道
├── Lane 2 ← 对应的 SerDes 收发通道
└── Lane 3 ← 对应的 SerDes 收发通道
```

按照当前 A5 资料的带宽口径：

```text
1 个 UB Port = 4 × 112 Gbps = 448 Gbps
```

可以直观理解为：**一个 UB Port 聚合了 4 条 112 Gbps 级别的高速 Lane。**

所以：

```text
18 个 UB Port ≠ 18 条 Lane
```

18 是**端口数量**，每个端口内部还包含多条 Lane。

可以用下面的类比帮助理解：

```text
UB Port  = 一条多车道公路
Lane     = 公路中的一条车道
SerDes   = 把芯片内部数据组织成高速车流、再在接收端还原数据的转换电路
PCB/光纤 = 车道所依托的物理道路
```

最终记忆版：

> **UB Port 是完整端口，Lane 是端口内的一条高速串行通道，SerDes 是驱动和接收这些高速串行数据的芯片电路，PCB 走线、电缆或光纤则是物理承载介质。**

## 4. EID 与 18 个端口也不是一回事

**EID（Endpoint Identifier，端点标识符）是 UB 通信端点的逻辑地址。** 它不是端口号，也不和 18 个物理端口一一对应。

NPU 通过物理 UB 端口接入 UB 通信域后，还需要用 EID 标识通信端点，URMA 才能确定本端和对端的通信地址，并建立相应通道。

在当前 rootinfo 配置中，一条 EID 记录可以同时关联一个平面和一组端口，例如：

```text
plane_1 EID → 关联 1/1–1/7 → 板内 FullMesh
plane_0 EID → 关联 0/1–0/8 → 出框 CLOS
```

所以不能理解成：

```text
第 1 个 UB 口 = 第 1 个 EID
第 2 个 UB 口 = 第 2 个 EID
……
第 18 个 UB 口 = 第 18 个 EID
```

正确的理解是：

> **物理端口提供链路连接能力，EID 提供通信寻址能力；一个 EID 可以根据配置关联一个平面和一组物理端口。**

EID 的具体定义见 [A5 UB/URMA 中的 EID 是什么](a5_ub_urma_eid.md)。

## 5. URMA 在这里承担什么角色？

如果说 UB Port 和链路解决了“物理上如何连接”，EID 解决了“通信端点如何寻址”，那么 URMA 解决的是：

> **通信双方如何基于这套互联体系建立通道，并对远端注册内存进行访问。**

在 Memcache KV Pool 中，可以把整个过程简化为：

```text
NPU 的 UB Port 提供物理连接
        ↓
UB 总线及交换网络提供互联能力
        ↓
EID 标识本端和对端的通信端点
        ↓
URMA 根据端点信息建立通信通道
        ↓
remote memory key / 内存地址确定要访问的远端内存
        ↓
读取或写入对端 Pool 中的 KV 数据
```

因此，EID 和 remote memory key 也不能混为一谈：

- **EID** 回答“数据送到哪个通信端点”；
- **remote memory key / 内存地址** 回答“访问对端哪一块内存”。

## 6. 放回默认 device_urma 与 FULL_MESH 的问题中

默认 `device_urma` 路径需要：

1. 通过驱动 topo 找到 layer-1 `PEER2NET / CLOS` 边；
2. 找到与这些 CLOS 边端口相匹配的 `plane_0` EID；
3. 构造本地 UB_CTP 端点并建立 URMA 通道；
4. 使用对应出框 CLOS 资源完成通信。

如果 UDIE0 的 8 个出框端口没有完整的 topo/EID 配置，默认路径可能在端点构造阶段失败；如果配置存在但实际 CLOS 不可达，则可能在建链阶段持续等待。

设置 `TEST_MF_TRANSPORT_FULL_MESH=1` 后，当前实测路径会跳过 `peer2net` 查找，改用板内 FullMesh 资源。它绕开的是默认路径对出框 CLOS 拓扑和 EID 的依赖，**并不意味着修复了 8 个出框端口或其 EID 配置**。

详细故障链见 [单机 8 卡 Memcache 池化：默认 device_urma 的 CLOS 依赖与 FULL_MESH 路径](a5_memcache_full_mesh_vs_default_urma.md)。

## 7. 最终记忆版

```text
UB       = 灵衢互联所基于的总线与通信体系
UB Port  = NPU 接入 UB 的物理接口；950DT 单颗 NPU 共 18 个
EID      = UB 通信端点的逻辑地址，不是物理端口号
URMA     = 基于 UB 建立通道并访问远端内存的通信机制
```

> **18 个 UB Port 决定芯片有哪些物理连接能力；topo 和 EID 配置决定软件如何描述、选择这些通信资源；URMA 使用选定的端点建立通道并传输数据。**

## 参考资料

- [A5 UB/URMA 中的 EID 是什么](a5_ub_urma_eid.md)
- [单机 8 卡 Memcache 池化：默认 device_urma 的 CLOS 依赖与 FULL_MESH 路径](a5_memcache_full_mesh_vs_default_urma.md)
- [A5 Pool device_urma 排查记录](../../Proposals/ascend_project/pool_ci/a5_watch/a5_pool_device_urma_investigation.md)
- [产品形态与规格](../base_docs/target/01_product/02_Product_Forms_and_Specifications.md)
- [超节点架构与灵衢总线](../base_docs/target/02_super/01_SuperPoD_Architecture_and_LingQu_Bus.md)
- [集群组网方案](../base_docs/target/03_networking_and_datacenter/01_cluster_networking_solution.md)
