# 03 组网与机房

本目录回答：**集群怎么连**、**机房怎么建**、**怎么交付和运维**。

| 文档 | 内容 |
|---|---|
| [01_cluster_networking_solution.md](01_cluster_networking_solution.md) | 超平面 / 参数面 / 数据面 / 业务面 / 管理面，XH9230-128DQ 规格，交换机配比与规模 |
| [02_datacenter_and_delivery_requirements.md](02_datacenter_and_delivery_requirements.md) | 承重/供电/液冷/机柜要求，交付工具链，运维分层，A3→A5 变化 |

## 关键数字

| 项 | 数值 |
|---|---|
| 参数面最大规模 | 128K @200G（XH9330 双平面） |
| 参数面接入 | 200G/D → 1825 → 2×400G → 2×800G 双归 Leaf |
| 数据面 | 计算 2×200GE，存储 28×200GE/框，1:1 无收敛 |
| XH9230-128DQ | 128 × 400GE + 2 × 10GE，102.4Tbps，21000Mpps |
| 950 机房承重 | 16kN/m²，净高 5m |
| 850E 机柜功耗 | ≥20kW（768 卡）/ ≥16kW（96 卡） |

## 与其他目录的关系

- 上层：超节点架构见 [../02_superpod_and_interconnect/](../02_superpod_and_interconnect/README.md)
- 下层：推理业务对网络的使用见 [../04_inference_solutions/](../04_inference_solutions/README.md)
