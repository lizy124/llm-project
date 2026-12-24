# vLLM Ascend KV Pool 源码知识体系

本目录以 **2026-12-06 的 vllm-ascend 快照**为基线。基线、结论分级、证据规则与术语见 [00 基线](00_baseline.md)。

目标不是“把代码翻成中文”，而是让读者建立一套可迁移的判断力：看到一个新开关、新 backend 或一次异常命中，能立刻判断它落在哪一层、受哪条不变量约束。

## 1. 三条阅读路线

**新接手：从模型到闭环。**
[01 心智模型](01_mental_model.md) → [02 查询与裁剪](lifecycle/02_lookup_and_commit.md) → [03 描述与布局](lifecycle/03_metadata_and_layout.md) → [04 执行](lifecycle/04_execution.md) → [05 回收](lifecycle/05_release_and_safety.md)。

**要改代码：先找边界。**
[00 基线](00_baseline.md) 的术语 → [06 键与身份](topics/06_key_and_identity.md) → [07 数据面](topics/07_data_planes.md) → 对应专题 → [13 测试地图](reference/13_test_map.md)。

**排障：从症状入口。**
[14 失效模式](reference/14_failure_modes.md) → [12 配置矩阵](reference/12_config_matrix.md) → [11 符号索引](reference/11_symbol_index.md)。

## 2. 目录

```text
vllm_ascend_kv_pool/
├── 00_baseline.md                  快照、结论分级、证据规则、术语
├── 01_mental_model.md              角色、进程、四条不变量、三个正交维度
├── lifecycle/                      一条请求的横向流程
│   ├── 02_lookup_and_commit.md     命中长度如何算、如何裁剪、如何变成可加载长度
│   ├── 03_metadata_and_layout.md   三个 token 轴、键与地址、任务对象、布局
│   ├── 04_execution.md             bind 预排、逐层 load/save、发布与门控
│   └── 05_release_and_safety.md    完成上报、块保活、会话/租约、关闭顺序
├── topics/                         纵向机制
│   ├── 06_key_and_identity.md      键族、身份因子、写入者判定
│   ├── 07_data_planes.md           整块 / block-key / GVA 三种协议
│   ├── 08_reuse_channels.md        HiSparse、DSpark
│   ├── 09_composition.md           MultiConnector、KVPP、PCP/DCP、混合组
│   └── 10_offload_paths.md         native、preempt、UCM、kv_p2p 边界
└── reference/
    ├── 11_symbol_index.md          文件 → 符号 → 篇目
    ├── 12_config_matrix.md         配置键、默认值、互斥、环境变量
    ├── 13_test_map.md              测试 → 行为 → 篇目
    └── 14_failure_modes.md         症状 → 归因 → 符号
```

01 的角色与进程图为 Obsidian + Excalidraw 图，见 [Technical/diagrams/vllm_ascend_kv_pool/01_mental_model.excalidraw.md](../../../diagrams/vllm_ascend_kv_pool/01_mental_model.excalidraw.md)。

主线与专题的关系：`lifecycle/` 是“一次请求怎么走”，`topics/` 是“某个机制为什么这样设计”。交叉点用契约名对齐（`Backend`、`ReqMeta`、`LayerTransferTask`），不互相复述。

## 3. 六道验收题

读完全部篇目后，应能不查代码回答；每题有唯一归属篇目：

| 问题 | 篇目 |
|---|---|
| 为什么查询命中了还要分配 block？ | [02](lifecycle/02_lookup_and_commit.md) |
| 为什么 layerwise 不是“一层一个对象”？ | [07](topics/07_data_planes.md) |
| 为什么 `request_finished` 返回 `False` 更安全？ | [05](lifecycle/05_release_and_safety.md) |
| 为什么 PP>1 要重写布局命名空间？ | [06](topics/06_key_and_identity.md) |
| 多个 connector 共享槽位时谁先写？ | [09](topics/09_composition.md) |
| HiSparse 为什么要求 `kv_both` 与 `load_async`？ | [08](topics/08_reuse_channels.md) |

若有题目无法在单篇内定位，说明该篇主线断了，应优先修文而不是补内容。

## 4. 约定与校验

- 结论只写“文件 + 符号”，正文不写行号；链接前缀为 `../../../../../code/vllm-ascend/`（子目录多一级 `../`）。
- 结论分强制 / 默认 / 推导三类；推导必须标明。
- 同一事实只在一篇定义，其他篇引用；术语只在 [00](00_baseline.md) 定义。
- 校验三项：
  1. 所有相对链接目标存在；
  2. 文中类名/方法名在仓库中存在，找不到要标“未确认”；
  3. 抽象层不越界：L0 不写实现细节，主线段不展开 backend 内部。

## 5. 维护

1. `kv_pool/` 代码变动时，先改 [00](00_baseline.md) 第 1 节的 HEAD 与 verified 配对；
2. diff 只看 `kv_pool/`、`kv_transfer/__init__.py`、`ascend_multi_connector.py`，先看增删文件；
3. 键或地址变化，同步改 03、06、07 三处；
4. 新增校验补进 [14](reference/14_failure_modes.md)；
5. 最后跑链接与符号校验。

本目录是静态源码分析，未运行 NPU、后端服务或精度测试。
