# 02 super

本目录回答：**超节点为什么这样设计**、**两款超节点产品各是什么形态**。

| 文档 | 内容 |
|---|---|
| [01_SuperPoD_Architecture_and_LingQu_Bus.md](01_SuperPoD_Architecture_and_LingQu_Bus.md) | FullMesh+CLOS 融合、灵衢设备、光电互联、供电散热、可靠性 |
| [02_Atlas950_SuperPoD.md](02_Atlas950_SuperPoD.md) | 液冷 64/1024 卡：计算柜、互联柜、典配、机房要求 |
| [03_Atlas850E_Air_Cooled_SuperPoD.md](03_Atlas850E_Air_Cooled_SuperPoD.md) | 风冷 96/768 卡：规格、VCE 散热、机柜要求 |

## 关键数字

| 项 | 数值 |
|---|---|
| 刀片内 FullMesh | 784GB/s（7 × 112GB/s） |
| 刀片间 CLOS | 896GB/s（8 × 112GB/s） |
| 跨柜光互联 | 448GB/s（4 × 112GB/s） |
| 最大超节点 | 1024 NPU 无收敛全互联 |
| 单计算柜 | 64 × 950DT，35P FP16，100kW |
| 灵衢互联柜 | 512 × 800G 端口，409.6T 交换容量 |

> 单位口径：以上 GB/s 为源胶片写法；按 1 Port = 4 × 112Gbps = 448Gbps 换算，15 个数据口双向约 1.68TB/s。详见 [A5 18 口说明](../../../analysis/a5_ub_18port_spec_clarification.md) 与 [03/01 §1](../03_networking_and_datacenter/01_cluster_networking_solution.md)。

## 与其他目录的关系

- 往上：芯片与产品规格见 [../01_product/](../01_product/README.md)
- 往下：五平面组网与机房交付见 [../03_networking_and_datacenter/](../03_networking_and_datacenter/README.md)
