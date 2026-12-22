# Ascend Project

这里存放 Ascend/vLLM-Ascend 相关**项目提案与开发规划**（需求分析、设计、实施计划、测试方案、PR 描述与走读）。定位是"方案/规划"区，只放稳定可评审的提议文档；与单个专项强耦合的复现脚本、配置和运行记录可随专项目录保留。

## 子目录

| 目录 | 内容 |
|---|---|
| `A3_HCCS_TEST/` | A3 560T 双机 HCCS PD 分离 + KV 池化验证（128G / 64G 两条机型流） |
| `dts/` | DTS 相关止血代码与方案记录 |
| `KVPoolLayerwiseSave/` | KV 池逐层保存专项归档（需求、开发、验证五文档） |
| `KVPoolPrefillThroughputAB/` | Prefill 吞吐 A/B 专项归档（需求、开发、验证五文档） |
| `layerwise_lookup/` | Layerwise 池化查询耗时分析与 P0+P1 开发实施方案 |
| `pd_pool_deepseekv41/` | DSV4.1-Flash 双机 1P1D + mooncake 池化复验 |
| `pool_ci/` | KV Cache 池化 CI 看护（A2/A3/A5 用例、watch、验证运行记录） |
| `pool_nightly/` | Nightly 池化看护方案（DeepSeek-V4-Flash，a3 & a5） |
| `pool_watch/` | KV Pool 池化可观测性现状审计与建设方案 |
| `profiling/` | Qwen3.8 单机 TP8 Profiling 采集记录与复用脚本 |
| `pr_15832_test/` | PR #15832 在 139 服务器的 DSV4-Flash 性能验证报告 |
| `vllm-api-compat/` | vllm-ascend 全量参数兼容性验收总报告与修复记录 |

## 命名约定

- 已有历史目录名保持不动，避免破坏既有链接。
- 新增专项目录统一使用小写 snake_case 命名（如 `layerwise_lookup/`）。

## 边界说明（与其它分区的关系）

- **本区 vs `Proposals/archive/`**：已关闭或迁出的历史专项（`Layerwise-Pooling-Optimization/`、`vLLM-Observability/`、`pool_requirement/`、`dongguan/`）放 `archive/`，不再在本目录维护。
- **本区 vs `Technical/transfer_data/`**：本区放**方案/规划**（需求、设计、计划）；`transfer_data/` 放**落地重构的完整记录**（含 `refactor/layerwise/archive/` 的审核、开发、E2E 证据与脚本）。方案 → 落地两个区互斥存放，不重复维护同一结论。
- **本区 vs `Technical/llm_knowledge_base/` / `Technical/research_workspace/`**：本区是"立项与计划"，知识库/研究区是沉淀后的"长期知识"；规划结论稳定后按需链接过去，不复制整篇。
