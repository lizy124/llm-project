# 01 product

本目录回答两个问题：**昇腾 950 芯片有什么能力**、**它被做成哪些产品形态**。

| 文档 | 内容 |
|---|---|
| [01_Ascend950_Chip_Architecture.md](01_Ascend950_Chip_Architecture.md) | 950PR/950DT 规格、AI Core/Memory/IO 三子系统、低精收益、CCU、与 H200 对比、训练性能 |
| [02_Product_Forms_and_Specifications.md](02_Product_Forms_and_Specifications.md) | 标卡/服务器/FM16/PoD/UBX/定制机型规格，大 EP 形态组合；§7 为 0320 p21-p34 规格补充 |

## 关键结论速览

1. 950 代际的核心差异化是 **MXFP4/MXFP8 原生支持** + **CCU 通信卸载**；
2. 产品矩阵按场景分层：350 标卡打推荐、850/850E 打中心推理、950 SuperPoD 打万亿训练 + 低时延推理；
3. 所有产品的 Scale-up 都基于 UB（灵衢总线），Scale-out 走 1825 网卡 RoCE 或 NPU 直出 UBoE。
