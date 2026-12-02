# A5 UB/URMA 中的 EID 是什么

## 1. 一句话理解

**EID（Endpoint Identifier，端点标识符）是 UB/URMA 通信端点的逻辑地址。**

可以把它类比成 IP 网络里的 **IP 地址**：通信双方要先知道本端和对端的 EID，才能建立 UB 通道、传输数据。但它**不是 IP 地址，也不是 MAC 地址、NPU ID 或 rank ID**。

在 Memcache KV Pool 场景中，可以简单理解为：

> **EID 用来确定“KV 数据要从哪个 UB 通信端点发出、发送到哪个 UB 通信端点”。**

## 2. EID 长什么样？

现有排查记录中的 UB EID 是 **128 bit**，采用 8 组十六进制数表示，例如：

```text
0000:0000:003f:0300:0010:0000:df01:0b00
```

形式上类似 IPv6，但只是表示形式相似，**不能把它当作 IPv6 地址，也不能直接用普通 IP 路由知识解释它**。

base_docs 也把 EID 明确列为 UB 端口的配置和运维对象：可以通过 `npu-smi`、`hccn_tool` 等工具配置或查询 UB 端口 EID、路由和拓扑，参见 [机房与交付要求](../base_docs/target/03_networking_and_datacenter/02_datacenter_and_delivery_requirements.md) §5.2。

## 3. 一个 NPU 可以有多个 EID

**EID 不是简单的一张 NPU 对应一个地址。** 同一个 NPU 可以面向不同通信平面、不同端口拥有不同 EID，类似一台服务器安装多块网卡后拥有多个 IP。

在当前排查环境中：

| EID 所属平面 | 关联端口 | 对应通信路径 |
|---|---|---|
| `plane_1` | `1/1–1/7` | 板内 FullMesh |
| `plane_0` | `0/1–0/8` | UDIE0 出框 CLOS |

所以日志里会看到同一台设备存在 `df01:0b00`、`df01:1200` 等不同 EID。它们不是互相矛盾的设备编号，而是面向不同通信平面的端点地址。

这里的 `plane_0/plane_1` 含义是**当前机器和配置中的具体对应关系**，不宜直接推广为所有 A5 产品永远固定的编号规则。

## 4. EID 在 Memcache 初始化中做什么？

默认 `device_urma` 的初始化过程可以简化为：

```text
确定本地 NPU / rank
        ↓
读取驱动 topo：有哪些 PEER2NET / CLOS 路径
        ↓
读取 rootinfo：各 rank 有哪些 EID、属于哪个 plane、关联哪些端口
        ↓
选择与 CLOS 拓扑边端口匹配的 EID
        ↓
构造本地 UB_CTP 端点
        ↓
与对端交换信息并建立通道
        ↓
通过通道传输 Pool 中的 KV
```

其中：

- **topo** 描述“理论上存在哪条通信路径”；
- **rootinfo** 描述“每个 rank 的 EID、端口和平面配置”；
- **EID** 是最终放进端点描述、用于 UB 通信寻址的地址。

因此，`GetPeer2NetEid` 不是在创建一个新的 EID，也不能简单理解成“查询对端 NPU 的地址”。结合当前调用位置，它主要是在本地端点构建过程中，**找到与指定协议和 `PEER2NET` 拓扑边相匹配的 EID**。具体调用链见 [单机 8 卡 Memcache 池化：默认 device_urma 的 CLOS 依赖与 FULL_MESH 路径](a5_memcache_full_mesh_vs_default_urma.md) §3。

## 5. 为什么缺少 EID 就跑不起来？

当前默认路径要求两项同时成立：

1. topo 中存在 UB_CTP 对应的 layer-1 `PEER2NET / CLOS` 边；
2. rootinfo 中存在与这些 CLOS 边端口有交集的 `plane_0` EID。

例如 CLOS 边关联端口是：

```text
0/1–0/8
```

但运行时只有板内 FullMesh 的 EID：

```text
plane_1，端口 1/1–1/7
```

两边端口没有交集，就无法选出用于 CLOS 端点的 EID，于是出现：

```text
GetPeer2NetEid no EID with overlapping ports
```

这类错误的本质是：

> **软件找到了某种拓扑描述，却找不到能绑定到这条拓扑路径上的端点地址，因此连本地通信端点都无法完整构造。**

更详细的 EID、topo 和 rootinfo 关系记录在 [A5 Pool device_urma 排查记录](../../Proposals/ascend_project/pool_ci/a5_watch/a5_pool_device_urma_investigation.md) §1.3–§1.4。

## 6. 有 EID，不代表网络一定通

这是最容易混淆的一点。需要区分三个层次：

| 观察结果 | 能证明什么 | 不能证明什么 |
|---|---|---|
| rootinfo 中配置了 EID | 软件声明了这个地址 | 地址已真实下发并生效 |
| `urma_admin show` 显示端点 ACTIVE | 本地端点处于活动状态 | 对端可达、CLOS fabric 正常 |
| `ub_ping` 成功 | 指定源/目的 EID 间实际可达 | 其他平面或其他路径也可达 |

之前的现象正是：

```text
plane_0 EID 已配置
→ 本地端点构造成功
→ Prepare 成功
→ WaitForChannelsReady 一直 pending
→ plane_0 ub_ping 100% 丢包
```

而板内 `plane_1` 的 `ub_ping` 正常。这说明：

> **EID 是寻址和建链的必要条件，但“EID 存在”不等于“对应物理网络可达”。**

## 7. EID 和 KV 内存地址也不是一回事

在 Pool 数据传输中，两者回答的是不同问题：

- **EID**：数据要发到哪个 UB 通信端点，即“送到哪里”；
- **remote memory key / 内存地址**：对端哪一段注册内存要被读取或写入，即“读写哪块数据”。

所以 `ImportRemoteMemKeysLocked success` 只说明对端内存信息导入成功，并不代表基于 EID 的 UB 通道已经可用。

## 8. 放回 FULL_MESH 问题里理解

当前两条路径的差异可以概括为：

```text
默认 device_urma
→ 查找 CLOS 对应的 plane_0 EID
→ 依赖出框 CLOS 拓扑和端点地址
→ EID/拓扑缺失时初始化失败
→ EID 存在但 CLOS 不可达时建链等待
```

```text
TEST_MF_TRANSPORT_FULL_MESH=1
→ 跳过 peer2net EID 查找
→ 使用板内 FullMesh 对应的通信资源
→ 绕开 plane_0 CLOS 的 EID 和链路依赖
```

因此，FULL_MESH 路径跑通**不代表原来的 `plane_0` EID 或 CLOS 已修复**，只是换了一条不再依赖它们的通信路径。

## 9. 最终记忆版

> **rank ID 表示“这是几号计算进程”，EID 表示“这个进程通过哪个 UB 网络地址通信”，remote memory key 表示“对端允许访问哪块内存”。三者不能互相替代。**

## 参考资料

- [单机 8 卡 Memcache 池化：默认 device_urma 的 CLOS 依赖与 FULL_MESH 路径](a5_memcache_full_mesh_vs_default_urma.md)
- [A5 Pool device_urma 排查记录](../../Proposals/ascend_project/pool_ci/a5_watch/a5_pool_device_urma_investigation.md)
- [机房与交付要求](../base_docs/target/03_networking_and_datacenter/02_datacenter_and_delivery_requirements.md)
- [超节点架构与灵衢总线](../base_docs/target/02_super/01_SuperPoD_Architecture_and_LingQu_Bus.md)
- [产品形态与规格](../base_docs/target/01_product/02_Product_Forms_and_Specifications.md)
