# 昇腾 950 芯片架构

> 来源：`Atlas 950 SuperPoD 超节点产品技术主打胶片V2.0` p5-p8/p22、`Atlas 850E产品技术主打胶片` p7、`昇腾A5推理解决方案-0320` p20/p37

## 1. 两款芯片

| 项 | Ascend 950PR | Ascend 950DT |
|---|---|---|
| 定位 | 搜索推荐，兼顾成本与性能 | 大模型训推全流程，极致加速 |
| FP16 算力 | 486T（芯片页）/ 425T（标卡页） | 547T（芯片页）/ 486T（服务器页） |
| FP8 算力 | 919T | 1034T |
| HBM | 128GB @ 1.6TB/s（HiBL） | 144GB @ 4TB/s（HiZQ） |
| 出口带宽 | 2TB/s | 2TB/s |
| 上市 | 2026 H1（标卡已上市） | 2026 Q4（风冷/液冷） |

> 口径差异：源文档产品全景页用整卡/整机口径（425T/486T/547T 三档），芯片页用芯片口径。以具体机型规格表为准。

## 2. 三大子系统

### AI Core：第三代 Da Vinci
- 最大 36 × Cube Core（16×16×16）
- 最大 72 × Vector Core（2048×2），算力翻倍
- Cube 与 Vector 数据直通 + Memory 共享，消除片上搬运
- 精度：FP32 / BF16 / FP16 / FP8 / HiF8 / MXFP8 / MXFP4 / INT8
- Vector 支持 SIMD + SIMT 混合编程：
  - SIMD：32Byte 数据组统一执行，高性能并行
  - SIMT：单 byte 执行，亲和离散访存
  - 可按算子特征在两种模式间切换

### Memory
- 128MB 全局 L2 Cache，管理粒度 128B Sector
- 两款自研 HBM：HiBL（1.6TB/s）、HiZQ（4TB/s）
- 内存池化共享，支持更长输入、更多并发

### IO
- 2TB/s 出口带宽（较上代提升 2.5 倍）
- 支持消息语义 + 内存语义，协议含 PCIe、UBoE、UB
- 集成 **CCU（Collective Communication Unit）**：
  - 硬件卸载集合通信，规约在 CCU 片上 Buffer 完成
  - 减少 AI Core 占用和内存带宽消耗
  - ALL2ALL 集合通信性能提升 **138%**
- Chiplet 间 5TB/s 高速互联，实现内存统一访问

## 3. 低精度是核心收益来源

源文档给出的逻辑链：

```
计算量 ∝ 序列长度²（Attention）  → 算力 Bound
权重内存 ∝ 参数量               → 内存 Bound
KV Cache ∝ 序列长度×层数×头数×Batch → 内存 Bound
```

| 精度 | 相对 FP16 内存占用 | 相对 FP16 计算效率 |
|---|---|---|
| FP8 | 50% | 100% |
| FP4 | 40% | 80% |

收益路径：低精计算降耗时、低精格式降内存、低精格式降通信开销。

## 4. 与 H200 的单芯片对比（超节点域内）

| 项 | 昇腾 950 | H200 |
|---|---|---|
| MXFP4/MXFP8 算力 | 2 / 1 PFLOPS | 不支持 |
| 片上内存 | 144GB | 141GB |
| 片上内存速率 | 4.0TB/s | 4.8TB/s |
| 模组功耗 | 900W | 700W |
| 跨柜互联 | 448GB/s（源口径，换算见 02/01 §2） | 100GB/s（4.5x） |

> 结论（源文档口径）：950 是业界唯一支持 MXFP4/MXFP8 的芯片；单芯片内存容量/带宽持平，超节点规模与跨柜带宽绝对领先。

### 训练性能对比（源文档 p22 口径）

| 场景 | 950 相对 A3 | 950 相对 H200 |
|---|---|---|
| 预训练（mxFP8） | 1.0x | 0.7x |
| 后训练（mxFP8） | 1.2x | 0.9x |
| 后训练（mxFP4） | 1.5x | — |

> 源文档 p22 为对比图，另含 `1.0X+ / 1.2X+ / 1.5X+ / 0.7X / 0.9X` 标注；上表按图中文字口径整理。该页属训练性能，推理场景优先看第 5 节与 04/04。

## 5. 新硬件特性与性能架构的对应关系

| 硬件特性 | 支撑的上层能力 |
|---|---|
| mxFP8/mxFP4 矩阵乘硬件加速 | 量化推理、W4A4 |
| Vector 支持 INT64 / 宽指令 | 随机数生成、稀疏访存 |
| Cube:Vector 算力比 16:1 → 8:1 | Vector Bound 算子效率 |
| Cube/Vector UB 高速互联 | CV 融合算子 |
| AtomicAdd 细粒度核间同步 | 并行统计类算子 |
| DCI（Data Cache Invalidation） | 消除算子尾开销 |
| 128B Sector Cache | 512B 非对齐访存 |
| SIMT | 多条件分支、离散访存 |
| CCU | 通算融合、内存语义通信 |

## 6. 相关文件

- 产品形态与规格：[02_Product_Forms_and_Specifications.md](02_Product_Forms_and_Specifications.md)
- 超节点架构：[../02_super/01_SuperPoD_Architecture_and_LingQu_Bus.md](../02_super/01_SuperPoD_Architecture_and_LingQu_Bus.md)
