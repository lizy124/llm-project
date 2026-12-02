# 集群组网方案

> 来源：`Atlas 950 SuperPoD 典配和组网` p5-p16、`Atlas 850E` p13-p14、`昇腾A5推理解决方案-0320` p31、`华为CloudEngine XH9230-128DQ 数据中心交换机详版彩页.pdf` p1-p11

## 1. 五个网络平面

| 平面 | 作用 | 速率 | 交换机 |
|---|---|---|---|
| 超平面（Scale-up） | 超节点内 NPU 互联 | UB 448GB/s per NPU | 灵衢互联设备 / 5808 |
| 参数面（Scale-out） | 超节点间集合通信 | 200G/D 出框，RoCE 400/800G | XH9230 / XH9330 |
| 数据面 | 存储读写、Checkpoint | 2 × 200GE/节点 | XH9230 |
| 业务面 | 业务流量、推理请求 | 2 × 25GE | 25G 交换机 |
| 管理面 | 带内/带外管理 | 带内 2×10GE，带外 GE | CE6857F 等 |

> 单位口径：超平面 `448GB/s`、刀片内 `784GB/s`、刀片间 `896GB/s` 为源胶片写法；按 `1 Port = 4 × 112Gbps = 448Gbps` 换算，15 个数据口双向约 `1.68TB/s`。两种口径并存，引用时不要混算，详见 [tips/A5_UB_Port_18口说明.md](../../tips/A5_UB_Port_18口说明.md) §6。

## 2. 参数面组网

### 接入方式
```
NPU → 200G 口 → 1825 网卡 → 2 × 400G → 2 × 800G 光模块 → 双归 Leaf
```

### 规模与交换机配比

| 组网方式 | 最大规模 | Spine | Leaf |
|---|---|---|---|
| XH9230 盒盒 2 层 | 16K @200G | 8~64 | 16~128 |
| XH9230 + XH9330 | 32K @200G / 32K@400G | 4~64 | 16~256 |
| 两级 XH9330（单平面） | 64K @200G | 4~128 | 8~256 |
| XH9330 双平面 | **128K @200G** | 256 | 512 |

### 超平面与每 POD 上行
- **64 卡超节点**：8 × D*8 超平面单元；每单元含 SFU1 C×2、8 × 1825 与灵活 IO 板，16 × OSFP / 8 × OSFP 上联（p6）。
- **1024 卡超节点**：超平面用 5808 液冷交换机（SW1，2 × 5808），Node-1 128 × 800G（p6）。
- **参数面**：每个 A5 POD 上行 16 × 800GE 双轨接入 Leaf（可选 4/8 轨）；Leaf 为 XH9330 128 × 800GE，上下行 1:1（p11）。

### 1024 超节点示例（16 套）
- 参数面 Leaf：XH9330 × 64（每台 128 × 800GE，上下行 1:1）
- 参数面 Spine：XH9330 × 32
- 连接规则：
  - 1 个 Leaf 连接 4 个 POD，每 POD 一半光模块
  - 2 个 Leaf 汇聚 4 个 POD 所有 NPU 流量（Leaf 侧 2 平面，POD 侧 2 轨）
  - Spine 与 Leaf 全互联（1 平面）
- 扩容约束：扩容需更换 Spine 并重新连线，**会中断业务**

> 口径：p11 文字为“每 A5 POD 上行 16×800GE、双轨接入 Leaf（可选 4/8 轨）、Leaf 128×800GE、1:1、64 Leaf/32 Spine”；上方“1 个 Leaf 连 4 个 POD”为组网图读法，细节以源图为准。

## 3. 数据面组网

| 项 | 规格 |
|---|---|
| 计算节点上行 | 2 × 200GE |
| 存储服务器上行 | 28 × 200GE/框（A800） |
| Leaf | XH9230，64 × 400GE 下行（另 64 口上行），1:1 收敛 |
| 计算侧 Leaf 数量 | 32 台（16 套 1024 超节点） |
| 存储侧 Leaf 数量 | 26 台 |
| Spine | XH9230 × 32 |

算存比按 100:1 评估：112 框 A800，存储集群上行 3136 × 200GE。

**存储业务面**：A800 每框 4 × 25GE 分别接入 2 台业务面交换机，上下行收敛比 1:2.5；每对交换机上行 4 × 100GE、下行 40 × 25GE，并做 M-LAG。

## 4. 业务面与管理面

- 业务面：计算节点/通算服务器每台 2 × 25GE；性能型存储每框 4 × 25GE，容量型 2 × 25GE
- 管理区（以 16 套 1024 超节点为例）：网络管理节点、系统运维管理节点、存储集群、管理交换机；网络控制器 3 台、网络分析器 5 台、CCAE 5 台、DME 3 台
- 管理面（带内）：计算节点 2 × 10GE；NCE 4 × 10/25GE；CCAE 6 × 10/25GE（3 组 bond）；DME 6 × 10/25GE（3 组 bond）；A800 每台 2 × GE 带内管理口
- 管理面（带外）：计算柜 2 × 10GE + 2 × GE；总线设备柜 5 × GE

## 5. 6.4 万卡集群示例

| 项 | 配置 |
|---|---|
| 集群规模 | 63 个 1024 NPU 超节点 |
| RoCE 参数面 | 400GE，Leaf-Spine，1:1 无收敛；XH9330 504 Leaf + 252 Spine |
| 灵衢平面 | 每超节点 5808 交换机互联 |
| 存储面 | 2 × 200GE RoCE；CE16808 334（计算侧）+ 126（存储侧），CE16816 20 Spine |
| 业务面（带内） | 2 × 10GE TCP/IP，Spine 100GE |
| 存储区 | OceanStor Pacific A800 × 214，9550 × 200 |

## 6. 大 EP 组网形态

| 形态 | 规模 | 互联 |
|---|---|---|
| 大 EP-FM16 | 32 卡 | 2 × 16 卡 FullMesh |
| 大 EP-Lite | 32/64 卡 | 850/E 多机 UB |
| 大 EP-64/128/256 | 64~256 卡 | UB 全互联 |
| 大 EP-Pod | 64~1024 卡 | 950 SuperPoD |

## 7. 交换机规格：CloudEngine XH9230-128DQ

> 来源：`华为CloudEngine XH9230-128DQ 数据中心交换机详版彩页.pdf` p1-p11。

### 7.1 产品定位与硬件规格

- 定位：面向数据中心 AI 场景的高密度 400GE 接入交换机，配合 XH16800 系列构建 100GE/200GE/400GE 全联接网络。
- 端口：128 × 400GE QSFP-112 + 2 × 10GE SFP+；400GE 口向下兼容 200GE，支持 4×100G / 2×200G 拆分；不区分上下行。
- 交换容量 102.4Tbps；包转发率 21000 Mpps。
- 尺寸 442 × 765 × 175 mm；满配重量 45 kg（不含包材）；仅端口侧进风。
- 功耗：典型 1699W（半端口短距光模块）、最大 3197W（全端口长距光模块，4 个 AC 电源）。
- 环境：工作温度 0~40℃（0~1800m），存储 -40~+70℃，相对湿度 5%~95% 非凝露。

### 7.2 关键特性

| 类别 | 能力 |
|---|---|
| 可靠性 | M-LAG、DPCF/DPFR、LACP、STP/RSTP/VBST/MSTP、硬件 BFD（最小 3.3ms）、VRRP、闪启（转发面/控制面独立重启） |
| RoCEv2 无损 | iLossless 智能无损、PFC 死锁预防、AI ECN、PFC/AI ECN 协同 |
| 负载均衡 | 独家 NSLB 算法，缓解 AI 训练大象流拥塞；NSLB-S / NSLB-CP |
| 运维 | Telemetry、IFIT（接口级丢包/流量/时延）、Packet Event（丢包/超长时延可视）、ERSPAN、缓存微突发统计 |
| 部署 | ZTP 零配置、NetConf/SNMP、Open API、iMaster NCE-Fabric/FabricInsight 对接 |
| 其他 | Jumbo Frame、OPS 可编程、Netstream、1588v2 PTP、光模块单通道抗损 |

### 7.3 License 与订购

- License：XH9000 AI 标准包、AI 增强包（昇腾）、AI 增强包（英伟达）；增强包含 NSLB-CP、光链路亚健康/PFC 死锁/PFC 风暴分析、卡间通信路径分析、CCAE 端网协同等。
- 主设备：`XH9230-128DQ`（不含电源风扇）、`XH9230-128DQ-B`（4 × AC 电源、6 × 风机盒、端口侧进风）。
- 电源：PAC2KS12-PB（2000W AC/240V DC）、PDC2K2S12-PB（2200W DC）、PHD2KS12-PB（2000W HVDC）。
- 软件：N1-XH9230-LIC-STD / LIC-ENH 及对应 SnS 订阅。

## 8. 相关文件

- 超节点架构：[../02_superpod_and_interconnect/01_superpod_architecture_and_lingqu_bus.md](../02_superpod_and_interconnect/01_superpod_architecture_and_lingqu_bus.md)
- 机房要求：[02_datacenter_and_delivery_requirements.md](02_datacenter_and_delivery_requirements.md)
