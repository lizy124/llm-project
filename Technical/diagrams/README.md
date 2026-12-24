# diagrams — 架构图与流程图（Excalidraw）

存放本项目产出的可编辑图（Obsidian Excalidraw 格式，`.excalidraw.md`），按专题分层。

## 1. 约定

- 图格式统一为 Obsidian + Excalidraw：`框 / 文字 / 箭头 / 徽章` 均为独立可编辑元素，不使用 mermaid 或静态截图替代。
- 目录按**专题**分层（`<topic>/<name>.excalidraw.md`），文件名用小写 snake_case，尽量与对应文档或图的主题同名。
- 编辑方式：用 Obsidian 打开本目录作为 vault（`打开其他仓库 → 打开文件夹作为仓库`，选择 `Technical/diagrams`），装好 Excalidraw 插件后即可编辑；`.obsidian/` 为本地配置，已在 `.gitignore` 中忽略，不提交。
- 生成/改图方法、文件格式原理与踩坑见 [utils/obsidian_excalidraw.md](../../utils/obsidian_excalidraw.md)。

## 2. 图索引

| 专题 | 图文件 | 对应文档 | 说明 |
|---|---|---|---|
| `vllm_ascend_kv_pool` | [vllm_ascend_kv_pool/01_mental_model.excalidraw.md](vllm_ascend_kv_pool/01_mental_model.excalidraw.md) | [01 心智模型](../research_workspace/structure_analysis/vllm_ascend_kv_pool/01_mental_model.md) | 调度进程 / 执行进程 / 共享池 / LookupKeyServer 的角色与连接 |
| `vllm_ascend_kv_pool` | [vllm_ascend_kv_pool/request_lifecycle_ten_actions.excalidraw.md](vllm_ascend_kv_pool/request_lifecycle_ten_actions.excalidraw.md) | [01 心智模型 · 十个动作](../research_workspace/structure_analysis/vllm_ascend_kv_pool/01_mental_model.md#3-一次请求的十个动作) | 分阶段生命周期：1～5 准备、6/7 共享 attention 边界并跨层流水、8 触发 9/10 收尾 |
| `atlas` | [atlas/architecture_and_collaboration.excalidraw.md](atlas/architecture_and_collaboration.excalidraw.md) | —（按用户提供的架构图截图绘制） | Atlas 整体架构与协作 |

新增图时在上表补一行，并在对应文档中链接到本目录的图文件。
