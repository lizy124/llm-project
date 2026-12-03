# A5 的 18 个 UB Port 是什么

## 1. 一句话结论

**18 Port 是单颗 950 NPU 模组的 UB 物理端口规格：两颗 die 各 9 个端口，合计 18 个。**

它不是整台 8 卡服务器的端口总数，不是 TCP 端口，也不是 PCIe 端口。

```text
一个 950PR/950DT NPU 模组
├── UDIE0：Port0 – Port8   （9 个）
└── UDIE1：Port0 – Port8   （9 个）
合计 18 个物理 UB Port
```

## 2. 端口按用途分三类

| 所属 die | 端口 | 用途 |
|---|---|---|
| UDIE1 | Port0 | H2D(N) |
| UDIE1 | Port1–7 | X 轴板内 FullMesh |
| UDIE1 | Port8 | H2D / 参数面 |
| UDIE0 | Port0 | H2D |
| UDIE0 | Port1–8 | FullMesh 或出框，其中 6 口可作出框参数面 |

合并后：

```text
18 个 UB Port
├─ 7 个：X 轴板内 FullMesh
├─ 8 个：FullMesh 或出框
└─ 3 个：H2D / 参数面相关
```

前 15 个参与 NPU 间互联，后 3 个用于主机侧搬运或参数面连接。

## 3. 单个 Port 的速率

```text
1 Port = 4 lanes × 112 Gbps/lane = 448 Gbps（标称）
单向：448 Gbps ÷ 8 = 56 GB/s
双向：56 × 2 = 112 GB/s
```

SerDes 是 Lane 两端的收发电路，Lane 才是传输通道，因此按 `4 lanes` 描述比按 `4 SerDes` 更准确。

## 4. 15 个互联口的聚合带宽

```text
7 个 FullMesh 口：7 × 112 GB/s = 784 GB/s（双向）
8 个出框方向口：  8 × 112 GB/s = 896 GB/s（双向）
15 口合计：       15 × 112 GB/s = 1680 GB/s ≈ 1.68 TB/s（双向）
单向合计：        840 GB/s
```

这是标称双向聚合带宽，不等于单向出口带宽，也不等于业务实际吞吐。

## 5. 三个容易混淆的带宽数字

| 数字 | 含义 |
|---|---|
| **1.68 TB/s** | 15 个 NPU 间互联口的双向标称聚合带宽 |
| **2.016 TB/s** | 18 个口全部按双向计算的理论聚合带宽，与芯片页 2 TB/s IO 出口带宽量级一致 |
| **4 TB/s** | 950DT 的 **HBM 带宽**（HiZQ），与 UB 互联无关 |

**4 TB/s 不能和 1.68 TB/s 或 2.016 TB/s 直接比较**，它们是不同指标。

## 6. 8 个 UDIE0 口不永远等于 CLOS 口

准确名称是：**具备 FullMesh 或出框能力的 UDIE0 端口**。

| 形态 | 实际用法 |
|---|---|
| 标准 8 卡服务器 | 7 口板内 FullMesh + 8 口出框 |
| 850E | 每 NPU 出 6 或 8 个 UB 口 |
| 850E-Lite | 单机 8 卡 FullMesh，不支持 UB 超节点出框 |
| 850/850E-FM16 | 8 个光口做双机 16 卡 FullMesh |
| 标准 A5 PoD（64D） | 每芯片 8 个 UB Port 接 4 个总线板 × 2 平面 |

只有在标准 CLOS 组网下，这 8 个口才称为出框 CLOS 口。

## 7. 3 个非互联口与 `63` 编号

3 个非互联口是 `UDIE1 P0`、`UDIE0 P0`、`UDIE1 P8`，用途为 H2D 或 H2D/参数面。

H2D 指主机到 NPU 的数据通路，典型业务是权重从 CPU DDR 加载到 HBM，**不属于 NPU 间互联**。

设备枚举中可能看到 `0/63`、`1/63`，但它们不在每 die `Port0–8` 的编号范围内，应视为特殊或保留编号，**不能计入这 18 个物理 Port**，也不能未经证实就标为管理口。

## 8. 对池化排障的意义

- UDIE0 出框口对应的 topo 或 `plane_0` EID 缺失时，默认 `device_urma` 会在端点构造或建链阶段失败；
- UDIE1 板内 mesh 正常时，单机 8 卡可以通过 FullMesh 路径绕开出框 CLOS；
- 出框 CLOS 不可用的准确结论是**依赖该路径的跨刀片/跨节点 UB 传输不可用**，不能扩大为所有跨机池化都不可用，UBoE、RoCE 等后端不在该结论范围内。

## 9. topo 与 `plane_0` / `plane_1`

默认 `device_urma` 构造端点时，需要两份配置对得上：

| 文件 | 作用 |
|---|---|
| `/usr/local/Ascend/driver/topo/950/atlas_850_1.json` | 静态拓扑描述，说明存在哪些边，如 `PEER2NET / layer=1 / CLOS / protocols=["UB_CTP","UB_MEM"] / ports 0/1–0/8` |
| `/etc/hccl_rootinfo.json` | 每个 rank 的 EID、所属平面和关联端口 |

平面划分：

| 平面 | 含义 | 关联端口 |
|---|---|---|
| `plane_0` | 出框 CLOS 平面（`net_layer=1` / `net_type=CLOS`） | `0/1–0/8`（UDIE0） |
| `plane_1` | 板内 1D-mesh 平面 | `1/1–1/7`（UDIE1） |

`GetPeer2NetEid` 要求 topo 中存在 CLOS 边，且 rootinfo 的 `plane_0` EID 与该边端口有交集，缺一即失败。

需要注意：**topo 只是静态拓扑描述，不代表链路已使能或实际可达。** 实际顺序是「配置存在 → 端点构造成功 → 通道真正 ready」，三者不能互相替代。

## 10. 相关文档

- [A5 中 UB、18 个 UB Port、EID 与 URMA 的关系](a5_ub_ports_eid_urma.md)
- [A5 UB 端口、FullMesh/CLOS 与 Scale-up/Scale-out 辨析](a5_ub_ports_scale_up_scale_out.md)
- [A5 UB/URMA 中的 EID 是什么](a5_ub_urma_eid.md)
- [单机 8 卡 Memcache 池化：默认 device_urma 的 CLOS 依赖与 FULL_MESH 路径](a5_memcache_full_mesh_vs_default_urma.md)
- [产品形态与规格](../base_docs/target/01_product/02_Product_Forms_and_Specifications.md)
- [昇腾 950 芯片架构](../base_docs/target/01_product/01_Ascend950_Chip_Architecture.md)
- [Atlas 850E（风冷超节点）](../base_docs/target/02_super/03_Atlas850E_Air_Cooled_SuperPoD.md)
