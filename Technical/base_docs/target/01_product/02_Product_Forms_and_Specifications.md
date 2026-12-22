# 产品形态与规格

> 来源：`Atlas 950 SuperPoD 产品技术` p4/p15-p20、`Atlas 850E` p8-p14、`昇腾A5推理解决方案-0320` p21-p34

## 1. 产品全景（昇腾 950 系列）

| 产品 | 形态 | NPU 规格 | 最大规模 | 主要场景 |
|---|---|---|---|---|
| Atlas 350 | PCIe 标卡 | 950PR，425T FP16 / 1.56P FP4 / 112GB / 1.4TB/s | 单机 2/4 卡 FullMesh | 推荐推理、生态卡、一体机 |
| Atlas 850 | A+K 标准服务器 | 950PR/DT，8 卡 FullMesh | 多机 32~1K 卡 | 中心推理 |
| Atlas 850E | A+K 标准服务器（风冷超节点） | 950DT，486T / 96GB / 4TB/s | 96 / 768 卡超节点 | 企业风冷机房训推 |
| Atlas 850E-Lite | 降成本单机 | 950DT/PR，8 卡 FullMesh，不出 UB | 单机（选配 1825 RoCE） | 成本敏感推理 |
| Atlas 850/850E-FM16 | 双机 16 卡 FullMesh | 950PR/DT | 16 卡直连 | 背靠背低时延 |
| Atlas 950 SuperPoD | 液冷标准 PoD | 950DT，547T / 144GB / 4TB/s | 64 / 1024 卡 | 万亿模型训练 + 中心推理 |
| ZJ UBX | 定制 Server（A+X） | 950PR，16 卡（4 卡 Mesh + 4 口 CLOS） | 单机 16 卡 | 字节 Prefill / 多模态 |
| ZJ 大禹 PoD | 定制 PoD（A+X） | 950DT，64 卡 12 口 CLOS | 不跨框 | 字节 |
| TX 天河 PoD | 定制 PoD（A+X） | 950DT，32 卡 8 口 CLOS | 64 卡背靠背 / 最大 512 | 腾讯 |
| 腾讯银河 v1 | 定制 PoD（A+X） | 950DT，32 卡（8 刀片 × 4 NPU），4 × 5808 L1 | 2 POD/柜，最大 512 卡 / 16 POD | 腾讯 |

> 配置说明：950PR 有 425T/128GB-1.6TB/s 与 425T/112GB-1.4TB/s；950DT 有 547T/144GB、547T/96GB、486T/144GB、486T/96GB 等组合（0320 p32）。上表只列主推配置，选型以源表为准。

## 2. Atlas 850E 单机规格

| 项 | 参数 |
|---|---|
| 形态 | 14U，618.8 × 447 × 920 mm |
| CPU | 2 × 鲲鹏 950 / 1650，96C，2.3GHz，440W |
| NPU | 8 × 950DT，14.27 PFLOPS@mxFP4 / 7.35 PF@mxFP8 / 3.88 PF@FP16 |
| 片上内存 | 8 × 96GB HBM，最大 4.0TB/s |
| 系统内存 | 24 × DDR5，最高 6400MT/s，典配 1.5TB，最大 2.4TB（源文档口径；按 96GB×24 约 2.3TB） |
| 单机互联 | 8 × 1.68TB/s（双向），框内 8 卡 FullMesh |
| 出框 | 每 NPU 6 或 8 个 UB 口 |
| 参数面 | UBoE：NPU 直出 400Gbps；RoCE：1825 网卡 400Gbps |
| 存储 | 2 × SATA 480GB + 最大 8 × NVMe 3.84/7.98TB |
| 电源 | 6 × 3.0kW，5+1 冗余，最大 ~15.6kW |
| 散热 | VCE 气液相变 + 风冷鳍片，散热效率 +40% |

## 3. 服务器内部拓扑（A5 标卡服务器）

- NPU 经 PCIe-SW 或直连第三方 CPU；PCIe-SW 支持环形或双上行
- NPU 支持 2 卡 / 4 卡经桥接板 UB 互联，**不支持直出 RoCE**
- 4P UB Mesh、跨 PCIe-SW、跨 CPU 三种机内通信路径
- 标卡形态：前置/后置安装到标卡服务器底座；NPU 板 + 金手指转接板分板设计，GenZ / MirrorMezz 连接器；NPU 板 PCB 3.6mm、转接板 1.57mm；支持 UB 2/4 卡互连（0320 p21）
- 8 卡标准机 Port 分配：UDIE1 侧 Port0=H2D(N)、Port1-7=X 轴 FM、Port8=H2D/参数面；UDIE0 侧 Port0=H2D、Port1-8=FM 或出框（其中 6 口可作出框参数面）（0320 p24，与 [18 口说明](../../../analysis/a5_ub_18port_spec_clarification.md) 对应）
- 集合通信支持状态：
  - 4P UB 集合通信：**已支持**
  - PCIe 集合通信（Ring）：开发中
  - 第三方网卡 RoCE 跨服务器 + NDR/NDA：开发中

## 4. Atlas 950 SuperPoD 规格

| 项 | 计算柜 | 灵衢互联柜 |
|---|---|---|
| 尺寸 | 0.6 × 1.4 × 2.25 m | 同 |
| 重量 | ≤1700 kg | ≤1150 kg |
| 功耗 | ~100kW | ~21kW |
| 供电 | 3+3 AC 380V 63A | 1+1 AC 380V 63A |
| 液冷占比 | ~80% | ~60% |
| 流量 | ~128 lpm @88kPa@40℃ | ~24 lpm |
| 单柜 NPU | 64 × 950DT | — |
| 单柜算力 | 35P FP16 / 58-66P FP8 / 114-128P mxFP4 | — |
| 片上内存 | 6TB 或 9TB | — |

> 重量口径：计算柜 `≤1700kg` 为规格页写法；源文档另一页写 `1700kg+`。机房承重与运输按 `≥1700kg` 预留（见 [03/02 §1](../03_networking_and_datacenter/02_datacenter_and_delivery_requirements.md)）。
> 流量口径：表中 `128lpm / 24lpm` 为 40℃ 工况；35℃ 进水推荐值约 `108lpm / 16lpm`（见 [03/02 §2](../03_networking_and_datacenter/02_datacenter_and_delivery_requirements.md)）。

典型配置：
- 64 卡超节点 = 1 计算柜
- 1024 卡超节点 = 16 计算柜 + 4 灵衢互联柜

## 5. 产品形态汇总（Scale-up / Scale-out）

| 场景 | 产品 | Scale-up | Scale-out |
|---|---|---|---|
| 推荐 | Atlas 350 | 单机 2/4 卡 FullMesh | Host 第三方网卡 |
| 降成本 | 850/850E-Lite | 单机 8 卡 FullMesh | 选配 1825，最大 1.6W/6.4W |
| 双机 | 850/850E-FM16 | 16 卡 FullMesh | 1825 / NPU 直出 UBoE |
| 标准服务器 | 850/850E | 单机 8 卡 FullMesh | 32/64/128/1K 卡，1825 / UBoE |
| 标准 PoD | 950 SuperPoD | 板内 8 卡 + 框内 64 卡 + 跨框 1K | 1825，最大 6.4W/13W |
| 定制 | UBX / 大禹 / 天河 | 16 卡 / 64 卡 / 32 卡 | 1825 |

## 6. 大 EP 形态组合

### 同构
- 850/E 8 卡 FullMesh → 大 EP-FM16-32 卡 → 大 EP-64/128/256 卡（UB 全互联）→ 大 EP-Pod 128/256/512/1024 卡

### 异构
1. 高性能：P 节点 850（950PR）+ D 节点 850E（950DT）
2. 高性价比：P 用 850-Lite + D 用 FM16
3. 存量利旧：A2/A3 作 P + A5 作 D（优先级最高）
- 约束：**不支持风冷与液冷之间的异构**

## 7. 产品规格补充（源文档 0320 p21-p34）

> §1 的全景表只保留选型主参数；本节补齐被压缩的标准服务器、FM16、UBX、PoD 与定制机型规格。未列出的板级/结构细节以源胶片为准。

### 7.1 标准服务器：850 / 850E / 850E-Lite / FM16

| 项 | 规格 |
|---|---|
| NPU（DT） | 8 × 950DT，486T FP16，18 口/D，448Gbps/口，HBM 96GB-4.0TB/s |
| NPU（PR） | 8 × 950PR，486T FP16（服务器页口径），18 口/D，448Gbps/口，HBM 128GB-1.6TB/s 或 112GB-1.4TB/s |
| CPU | 2 × 鲲鹏 1650 / Kunpeng920G，96C，2.3GHz，440W，HCCS 100GB/s（单向） |
| DDR5 | 24 槽，典配 1.5TB（64GB×24），最大 2.4TB（96GB×24）；6400/5600MHz，600/525GB/s |
| 系统盘 | 2 × SATA U.2 480GB（需 RAID 卡） |
| 数据盘 | CPU0 4 × NVMe U.2 + CPU1 4 × NVMe U.2；典配 15TB（3.84TB×4），单侧最大 30TB（7.68TB×4） |
| Host 网卡 | 最大 5 × 标准 PCIe；典配 1823（2×200/100G）或 BF3 DPU（2×200G；SDI6.0 占 2 槽） |
| RoCE | 1825 × 4，400Gbps/D；4KByte Write 5.7us（PoD 6.9us） |
| 互联 | X 轴 8 卡 FullMesh 7 × 448Gbps；出框 8 × 448Gbps（电）/ 8 × 425Gbps（光）；H2D 1 × 448Gbps |
| 功耗 | 单模组 900W |

- **850E-Lite**：单机 8 卡 FullMesh，不支持 UB 超节点出框；1825 RoCE 为选配。
- **850/850E-FM16**：双机 16 卡 FullMesh，7 × 448Gbps + 8 × 425Gbps（光，不支持电缆）；H2D 1 × 448Gbps；单模组 900W。

> DDR 容量注：源文档写“最大 2.4TB（96GB×24）”；按 96GB×24 = 2304GB（约 2.3TB）计算，二者不完全一致，选型以实际配置为准。

### 7.2 定制机型与 PoD

| 机型 | 关键规格 |
|---|---|
| ZJ UBX | 950PR × 16，425T FP16，18 口/D，448Gbps/口，HBM 128GB-1.6TB/s；CPU 2 × AMD Zen5 9A75（XGMI 32 × 48Gbps）；DDR5 24 × 96GB，6400MHz，600GB/s；SSD 4 × 3.84TB NVMe U.2；PCIe-SW Broadcom BEX89144 144 Lane PCIe5.0；DPU BF3 2 × 400Gbps；RoCE 1825 × 4 |
| ZJ 大禹 PoD（64D） | 950DT × 64，486T，18 口/D，448Gbps/口，HBM 96GB-4.0TB/s（主发）/ 144GB-4.0TB/s；x86；交换 5808 128 × 400Gbps；网卡 1825 / PCIe RNIC；32 Lane 全 CLOS；无 POD 间超平面交换，64-128 卡规模；1825 4NIC 400G/D 或 PCIe RNIC 4NIC 200G/D |
| TX 天河 PoD（32D） | 每 POD 8 个 NPU 刀片 × 4 NPU = 32 NPU；4 个 CPU 刀片（实际配置 2 个）；L1 总线 4 × 5808；每柜 2 POD；POD 间经 L2 5808 组超平面，最大 512 卡 / 16 POD；64 卡场景 L1 背靠背直连 |
| 腾讯银河 v1（32D） | 原天河 v3 定制；32D/POD，每 POD 8 NPU 刀片 × 4 NPU；4 × 5808 L1；2 POD/柜；POD 间 L2 5808 最大 512 卡 / 16 POD；64 卡 L1 背靠背 |
| 标准 A5 PoD（64D） | 950DT × 64，547/486T；1D FullMesh 7x(x-mesh) + 8 出框；8D 内部 FullMesh，框内独立 4 口/D 交换（叠加 5808 绕行，板间 D2D 可达 8 口带宽）；框间平均 4 口/D，热点共享可达 8 口；每芯片 8 个 UB Port（400Gbps/Port）接 4 个总线板 × 2 平面 = 8 平面；柜内每 L1 Unions 下行 8 口、上行 4 口出柜至 L2 + 4 口至柜内 L2 Unions |

> 口径说明：§1 中“12 口 CLOS”“8 口 CLOS”来自 0320 p32 产品形态汇总，指框内 CLOS 端口数；本节“32 Lane 全 CLOS”“8 × UB Port”来自 0320 p28/p30 的拓扑页，口径层级不同，不要直接混算。

## 8. 相关文件

- 芯片架构：[01_Ascend950_Chip_Architecture.md](01_Ascend950_Chip_Architecture.md)
- 超节点：[../02_super/01_SuperPoD_Architecture_and_LingQu_Bus.md](../02_super/01_SuperPoD_Architecture_and_LingQu_Bus.md)
