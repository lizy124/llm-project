# 机房与交付要求

> 来源：`Atlas 950 SuperPoD 产品技术` p23-p26、`Atlas 950 SuperPoD 典配和组网` p14-p15、`Atlas 850E` p15-p16、`昇腾A5推理解决方案-0320` p47-p51

## 1. 三代超节点机房对比

| 项 | Atlas 950 SuperPoD | Atlas 900 A3 SuperPoD | Atlas 900 A2 PoD |
|---|---|---|---|
| 单柜重量 | 1700kg+ | 1450kg | 1200kg |
| 单柜功耗 | 100kW | 54kW | 41.4kW |
| 液冷流量 | 128lpm | 60lpm | 48lpm |
| 机房承重 | 16kN/m² | 12kN/m² | 10kN/m² |
| 机房净高 | 5m | 4.5m | 4m |
| 小母线 | 1200A | 800A | 630A |
| 风冷部分 | 18kW | 16.2kW | 12.4kW |

## 2. 950 机房提资要点

| 分类 | 要求 |
|---|---|
| 架空地板 | 二次液冷侧 ≥0.8m 净空 |
| 柜顶走线空间 | ≥1500mm |
| 机柜对水电网总空间 | ≥4600mm |
| 楼板承重 | ≥16kN/m² |
| 计算柜供电 | N+N：(3+3) × 63A × 380VAC |
| 互联柜供电 | N+N：(1+1) × 63A × 380VAC |
| 计算柜液冷 | 35℃ 进水，~108lpm |
| 互联柜液冷 | 35℃ 进水，~16lpm |
| 工质液 | 20% 乙二醇 / 去离子水 |
| 过滤器 | ≥270 目 |
| 超平面光纤 | 800G SR8，MPO，φ3.5mm，≤50m |

> 典型布局：1024 卡超节点 = 16 计算柜 + 4 灵衢互联柜，按列布置；源文档 p26 为布局示意图，施工以机房工程 CheckList 为准。
> 流量口径：35℃ 进水推荐计算柜 ~108lpm、互联柜 ~16lpm；40℃ 工况源文档写 ~128lpm / ~24lpm（见 [01/02 §4](../01_products_and_chips/02_product_forms_and_specifications.md)）。

## 3. 850E 机柜要求

| 项 | 要求 |
|---|---|
| 机柜功耗 | ≥20kW（768 卡双层）/ ≥16kW（96 卡单层） |
| 机柜尺寸 | 600 × ≥1200 × ≥40U/2000mm |
| 前门 | 单开门，开启角 ≥120° |
| 开孔率 | 总 ≥55%，开孔区域 ≥70% |
| 承重 | ≥8kN/m²（建议 10） |
| 列间距 | ≥1200mm |

> 一柜一框：单柜部署 1 个计算框；768 卡双层组网时 L1 交换机与计算框同柜（≥20kW），仅单层 96 卡灵衢组网时 ≥16kW。

## 4. 交付工具链

| 工具 | 职责 |
|---|---|
| Computing ToolKit LLD | 布局规划、连线规划、IP 规划、配置规划 |
| Computing ToolKit | 硬件配置、软件部署、固件升级、采集巡检、验收测试、诊断分析 |
| SuperPodManager | 超节点计算设备 + 总线设备统一运维入口 |
| CCAE | 直管 UB 域内网络设备，北向开放接口 |
| Ascend-FD | 超节点级定界定位 |
| PodManager | 框级汇聚管理（A5 PoD 新增） |

## 5. 运维分层（A5 PoD）

| 层级 | 组件 | 能力 |
|---|---|---|
| 板级 | iBMC + UBM | 单板配置/部署/升级、告警/日志/性能 |
| 框级 | PodManager | 框内汇聚、算网协同、一键整框日志/升级/上下电 |
| 超节点级 | Ascend-FD | 超节点内计算单元与总线单元定界定位 |
| 集群级 | LLD / Computing ToolKit / CCAE | 规划设计、交付运维、全栈网络运维 |

### 5.1 带内 / 带外管理

- 带外：Redfish / SNMP；带内：REST。
- iBMC 与 UBM 分别管理计算单元和灵衢交换单元，统一对外提供配置、升级、监控接口；两者之间预留 GE 通道，iBMC 可查询 UBM 的告警、日志、配置与资产信息。
- CCAE 直管 UB 域内网络设备，汇聚各设备接口并北向开放；A+K 推理集群运维总体继承 A3，针对 UB 网络适配增强。

### 5.2 A5 标卡 DV100 维测（带内为主）

- 安装：固件 / 驱动 / 工具安装升级（HDK）；源文档待确认 UB 驱动/工具是否需要单独安装。
- 配置：NPU 参数、UB 端口 EID、路由等初始化与导入导出（`npu-smi`、`hccn_tool`）。
- 调测：HBM / AICore / AICPU / 功耗压测，UB P2P 压测；HBM 带宽/算力测试，UB/PCIe 端口眼图与 UB 链路打流。
- 查询：NPU 硬件/配置/告警/性能/日志，UB 端口（含 EID）/拓扑/带宽/配置/告警/性能/日志。
- 已知缺失：掉卡后无法采集日志。

### 5.3 UBX 定制机型运维

- UB 总线带外管理：带外设置 CtrlCPU，管理 NPU/CPU 的 U-Die、1825 的 UDie 和 Unions，提供类网络设备管理接口。
- 两级 BMC：NPU 抽屉提供 AMC（原 nBMC），与主板 HBMC 对接，由 HBMC 完成 NPU 抽屉管理。
- 上层由 SuperPodManager / MindCluster 纳管。

### 5.4 A5 PoD 分层分级运维

- 服务交付工具：Computing ToolKit LLD；运维系统：带内 REST + CCAE。
- 计算设备/总线设备：故障管理、告警监控、性能监控、日志管理、网络拓扑、配置部署、升级/纳管。
- 跨层跨域：健康检查、拓扑质量可视、统一监控、跨层跨域诊断。
- 框级：管控板 PodManager 汇聚框内算网，支持一键整框日志、统一升级、上下电管理。

## 6. A3 → A5 的关键变化

| 维度 | A3 | A5 |
|---|---|---|
| NPU 互联 | 一层 CLOS | FullMesh + CLOS（框内 Mesh） |
| 互联协议 | HCCS | UB（灵衢总线） |
| 管理协议 | LCNE | CCAE + UBM + PodManager |
| 开局配置 | iBMC + LCNE；A5 Server 同 A3 | A5 PoD 由 PodManager 开局；单框 64 卡，集群开局效率更高 |
| 软件部署 | HostOS，单节点约 40 分钟 | 方案同 A3 |
| 验收测试 | LCNE 连线检查；HostOS 单机/集合通信/训练/推理测试 | 方案同 A3 |
| 固件升级 | 单节点 90min，NPU 不支持纯带外 | i3C 通道 + 带外并行，整框 <60min |
| 运维对接 | 计算/总线两套系统（iBMC+LCNE），告警不互通、日志两次收集 | PodManager 算网协同，一键整框日志/升级/上下电，北向分域 |
| 日志采集 | IIC 通道，带外不全 | NPUD 经 UB 网络上报，带外全量 |
| 备件更换 | 需重新下发配置和升级 | 无状态备件，自动拉取配置/固件 |
| 故障诊断 | CCAE/MindCluster/iBMC/LCNE/HDK 分层 | 增加 PodManager；百毫秒性能数据、Ping 增强、标卡带内 UB 维测、框级算网跨域定界 |
| 故障容错 | 带内带外结合感知硬件故障 | BMC 转发带内请求到 PodManager，感知 UB 总线故障，支撑断点续训 |

## 7. 运维指标

> 口径：单节点固件升级 <1.5 小时为 Server 口径；PoD 通过 PodManager 并行升级，整框 <60min（见 §6），二者不矛盾。

| 指标 | 数值 |
|---|---|
| 单节点固件升级 | <1.5 小时 |
| 万卡固件升级 | 4 小时（Server）/ 2 小时（PoD） |
| 万卡软件部署 | 3 小时（Server）/ 2 小时（PoD） |
| 整框启动 | <20 分钟（挑战 15 分钟） |
| 单系统软件部署 | 40 分钟 |
| 整框日志收集 | <20 分钟 |
| 性能监控粒度 | 百毫秒级（挑战毫秒级） |
| 集群故障诊断准确度 | 挑战 90%，覆盖率 >90%，时长 <10 分钟 |

## 8. 相关文件

- 组网方案：[01_cluster_networking_solution.md](01_cluster_networking_solution.md)
- RAS 特性：[../04_inference_solutions/05_quantization_and_ras_operations.md](../04_inference_solutions/05_quantization_and_ras_operations.md)
