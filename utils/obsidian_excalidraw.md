# Obsidian + Excalidraw 绘图沉淀

记录如何用 Obsidian 的 Excalidraw 插件画图，以及用脚本直接生成可编辑 Excalidraw 图的完整流程。示例为 `Atlas 整体架构与协作` 图。

## 1. 环境与位置

| 项 | 值 |
|---|---|
| 图库目录（作为 Obsidian vault） | `D:\vllm_work_space\project\llm-project\Technical\diagrams` |
| vault 配置目录 | `<vault>\.obsidian\`（已在 `.gitignore` 忽略，不提交） |
| Excalidraw 插件 | `obsidian-excalidraw-plugin` 2.30.1 |
| 插件文件目录 | `<vault>\.obsidian\plugins\obsidian-excalidraw-plugin\`（`main.js` / `manifest.json` / `styles.css`） |
| 启用插件清单 | `<vault>\.obsidian\community-plugins.json`，内容 `["obsidian-excalidraw-plugin"]` |
| 生成脚本 | [obsidian_excalidraw_draw.ps1](obsidian_excalidraw_draw.ps1) |
| 示例成品 | `Technical/diagrams/atlas/architecture_and_collaboration.excalidraw.md`、`Technical/diagrams/vllm_ascend_kv_pool/01_mental_model.excalidraw.md` |
| 图库索引 | `Technical/diagrams/README.md` |

图文件按专题分层存放在 `Technical/diagrams/<topic>/<name>.excalidraw.md`；在 Obsidian 里把 `Technical/diagrams` 作为 vault 打开即可编辑。

### 1.1 插件安装步骤（手动安装）

1. 从 GitHub Release 取最新版本（`https://api.github.com/repos/zsviczian/obsidian-excalidraw-plugin/releases/latest`），下载 `main.js`、`manifest.json`、`styles.css`。
2. 放到 `<vault>\.obsidian\plugins\obsidian-excalidraw-plugin\`。
3. 新建/修改 `<vault>\.obsidian\community-plugins.json` 为 `["obsidian-excalidraw-plugin"]`。
4. 重启 Obsidian（或 `Ctrl+P` → `Reload app without saving`）。
5. 验证：插件目录下生成 `data.json`（插件加载后写入默认设置），`设置 → 第三方插件` 能看到 Excalidraw 已启用，命令面板有 `Excalidraw: Create new drawing`。

> 插件运行中安装不会热加载；必须重启或 reload，否则文件放好了也不会生效。

## 2. 文件格式原理：`.excalidraw.md`

一张图对应 **一个 Markdown 文件**，不是 mermaid，里面存的是 **Excalidraw 场景 JSON**。

```markdown
---
excalidraw-plugin: parsed
tags: [excalidraw]
---
==⚠ Switch to EXCALIDRAW VIEW in the MORE OPTIONS menu of this document. ⚠==

# Excalidraw Data

## Text Elements
Atlas 整体架构与协作 ^e1

程序 可独立启动 ^e3

## Drawing
```compressed-json
N4KAkARALgngDgUwg...
```
%%
```

### 2.1 各段落作用

| 部分 | 作用 |
|---|---|
| frontmatter `excalidraw-plugin: parsed` | 告诉插件这是 Excalidraw 图，Obsidian 用画布视图打开 |
| `## Text Elements` | 所有文字元素按 `文字内容 ^元素id` 列出的纯文本副本，供 Obsidian 搜索/反向链接，不参与布局 |
| `## Drawing` 代码块 | 真正的图形数据：未压缩时是 ` ```json `，压缩时是 ` ```compressed-json `（LZ-string 压成 base64） |
| 结尾 `%%` | 插件文件格式的收尾标记 |

### 2.2 压缩与解压

- 插件设置 `compress = true` 时，保存为 `compressed-json`；为 `false` 时保存为可读的 `json`。
- 插件能识别两种形态：**生成脚本直接写未压缩 `json` 也能被正常打开**，Obsidian 打开该文件后会自动重存为压缩形态（文件体积明显变小，内容等价）。
- 手工读/改压缩块没意义；在命令面板执行 `Excalidraw: Decompress current Excalidraw file` 可恢复成可读 JSON。

### 2.3 场景 JSON 结构

```json
{
  "type": "excalidraw",
  "version": 2,
  "source": "https://github.com/zsviczian/obsidian-excalidraw-plugin/releases/tag/2.30.1",
  "elements": [ ... ],
  "appState": { "gridSize": null, "viewBackgroundColor": "#ffffff" },
  "files": {}
}
```

每个图形是 `elements` 数组中的一个对象，坐标与样式全部显式记录。常用元素字段示例：

```json
// 矩形
{ "type": "rectangle", "x": 40, "y": 112, "width": 360, "height": 622.6,
  "strokeColor": "#2f9e44", "backgroundColor": "#eefbf1", "fillStyle": "solid",
  "strokeStyle": "solid", "strokeWidth": 1, "roughness": 0, "opacity": 100,
  "roundness": { "type": 3 }, "groupIds": [], "boundElements": null }

// 文字
{ "type": "text", "x": 40, "y": 14, "width": 270, "height": 34.5,
  "text": "Atlas 整体架构与协作", "rawText": "Atlas 整体架构与协作",
  "originalText": "Atlas 整体架构与协作",
  "fontSize": 26, "fontFamily": 2, "textAlign": "left", "verticalAlign": "top",
  "lineHeight": 1.25, "containerId": null, "autoResize": true }

// 箭头（points 相对元素起点）
{ "type": "arrow", "x": 402, "y": 150, "width": 294, "height": 0,
  "points": [[0, 0], [294, 0]], "strokeStyle": "dashed",
  "endArrowhead": "arrow", "startArrowhead": null,
  "startBinding": null, "endBinding": null }
```

要点：

- 每个元素必须带 `id`、`seed`、`version`、`versionNonce` 等字段；脚本里用递增计数器生成即可，`id` 保持短（≤8 字符）避免插件重命名。
- `fontFamily`：`2` = Helvetica（中文走系统字体回退），`3` = Cascadia（等宽，放文件路径/代码名）；`fontSize` 为整数或小数均可。
- 文字元素没有自动换行；需要换行时显式用 `\n` 并按估算宽度排版，同时把 `width`/`height` 填成估算值。
- `roughness: 0` 得到干净的直线/直角，适合架构图；默认 `1` 是手绘风格。
- `strokeStyle: "dashed"` 表示运行时通信，`"solid"` 表示调用与依赖。

### 2.4 与 Mermaid 的对比

| | Mermaid | Excalidraw |
|---|---|---|
| 源格式 | 文本语法（`flowchart TB`、`A --> B`） | 场景 JSON（每个元素绝对坐标） |
| 排版 | 引擎自动布局 | 坐标固定，手动拖拽 |
| 修改 | 改一行自动重排 | 画布上自由改，或脚本重算坐标 |
| 版本控制 | diff 可读 | 压缩块不可读，但 `## Text Elements` 能看出文字变化 |
| 适用 | 逻辑图/结构图 | 汇报图、架构示意图、精修视觉稿 |

两者可组合：逻辑设计用 Mermaid，需要视觉呈现时用插件的 `Mermaid to Excalidraw` 转成画布图再手动调整。

## 3. 用脚本生成 Excalidraw 图

思路：**脚本里先算好版面坐标 → 逐个 append 元素对象 → 序列化成场景 JSON → 写进 `.excalidraw.md` → 用 Obsidian 打开验证**。

脚本见 [obsidian_excalidraw_draw.ps1](obsidian_excalidraw_draw.ps1)，运行方式：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File "D:\vllm_work_space\project\llm-project\utils\obsidian_excalidraw_draw.ps1"
```

脚本内部结构（可复用模板）：

1. **常量与样式**：`$STYLE` 定义 program(绿)/library(蓝)/module(紫) 三套 `fill/stroke/header` 颜色。
2. **元素工厂**：`New-Rect`、`New-Ellipse`、`New-LineOrArrow`、`Add-Text`、`Add-Badge`，统一补全 Excalidraw 必需字段并追加到 `$script:elements`。
3. **文字度量**：`Char-Width`（CJK 按 1.0em，ASCII 按 0.32~0.64em 估算）、`Measure-Line`、`Wrap-Text`（按最大宽度逐字换行）。用于排版和把 `width`/`height` 算得接近真实渲染，避免文字溢出和重叠。
4. **复合组件**：`Add-Item`（标题 + 右侧文件标签 + 描述 + 可选编号徽章）、`Add-ProgramBox`（带标题栏的容器 + 分隔线）、`Add-Card`（独立卡片，支持 extra 行）。
5. **版面布局**：按列/行手动给定坐标，用函数返回的 `bottom` 串起下一个块，保证间距。
6. **输出**：拼 frontmatter + `## Text Elements` + `## Drawing`（未压缩 `json`）+ `%%`，以 **UTF-8 无 BOM** 写入目标 md。

自定义方法：复制脚本，改 `$outPath`、各块坐标和文字内容即可；一般只需调各列宽度/间距。

## 4. 踩坑记录

1. **PowerShell 5 读 `.ps1` 的编码**：没有 UTF-8 BOM 时按系统 ANSI(GBK) 解析，中文字符串会乱码并引发一堆 parse error。含中文的脚本必须存为 **UTF-8 with BOM**。
2. **`$host` 是只读自动变量**：脚本里不能把局部变量命名为 `$host`，改用 `$hostBox` 之类。
3. **函数调用参数里的算术要加括号**：`New-LineOrArrow "arrow" $hostBox.x + $hostBox.w ...` 会被拆成多个参数，必须写 `($hostBox.x + $hostBox.w)`。
4. **`ConvertTo-Json` 需加 `-Depth`**：场景嵌套较深，用 `-Depth 20`；PS5 会把非 ASCII 输出为 `\uXXXX`，JSON 合法，Excalidraw 能正常解析。
5. **插件安装后必须重启 Obsidian**：放置 `plugins/` 与 `community-plugins.json` 后，如果 Obsidian 已运行，需 `Ctrl+P` → `Reload app without saving` 或彻底退出重开；加载成功的标志是插件目录出现 `data.json`。
6. **Obsidian 打开后文件会被重存**：未压缩 `json` 会被插件换成 `compressed-json`，体积骤变（约 108 KB → 46 KB），属正常现象；不要因此以为文件损坏。
7. **文字尺寸靠估算**：Excalidraw 不会按文字重新撑开框，需在脚本里显式控制换行和宽高；宽度宁可留余量，`Wrap-Text` 按盒子可用宽度换行即可。
8. **运行时协作 vs 调用依赖**：图例约定实线 = 调用与依赖，虚线 = 运行时通信，脚本里分别用 `strokeStyle: "solid"/"dashed"`。

## 5. 示例记录：Atlas 整体架构与协作

- 成品文件：`D:\vllm_work_space\project\llm-project\Technical\diagrams\atlas\architecture_and_collaboration.excalidraw.md`
- 来源：用户提供的架构图截图（四列分层 + 底部 atlas-core 底座）
- 画布规模：宽约 1570 px、高约 1070 px
- 元素统计（生成时未压缩场景）：共 183 个 —— 文字 125、矩形 23、箭头 21、分隔线 8、徽章圆 6

### 5.1 配色约定

| 类型 | fill | stroke | 头部底色 |
|---|---|---|---|
| 程序（可独立启动） | `#eefbf1` | `#2f9e44` | `#c9edd3` |
| 库（供程序调用） | `#edf5fe` | `#1971c2` | `#cfe4fb` |
| 模块（按职责划分的代码） | `#faf9ff` | `#7048e8` | `#e9e2fb` |
| 标注步骤框 | `#f8f9fa` | `#adb5bd` | — |
| 编号徽章 | `#5f3dc4` 圆底 + 白字 | | |

### 5.2 版面结构

| 区域 | 坐标范围（约） | 内容 |
|---|---|---|
| 顶部 | y 14~52 | 标题 `Atlas 整体架构与协作` + 图例（程序/库/模块/调用与依赖/运行时通信） |
| 列标题 | y 76 | `Core 工具端` / `运行时协作` / `Human 阅读端` / `Web 交互与内容` |
| Core 工具端 | x 40~400，y 112~735 | Agent 工具（atlas）容器，8 个条目 |
| 运行时协作 | x 402~698，y 150~685 | 6 条 Core↔Human 通信箭头 + `Agent 怎样看到你的标注` 步骤框 |
| Human 阅读端 | x 700~1030，y 112~606 | macOS 桌面、离屏验稿、画布、平台接口 |
| Web 交互与内容 | x 1150~1530，y 112~606 | 交互层、版本页、内容层 |
| 下部横向 | y 632~775 | macOS 宿主、浏览器预览、阅读与会话 |
| atlas-core 底座 | x 40~1530，y 815~965 | 资料访问 atlas-core（4 个模块卡片） |
| 底部输出 | y 1013 起 | 资料库文件、本机记录、系统能力 |

### 5.3 全图内容清单

**Core 工具端（Agent 工具 · atlas，程序）**

- CLI 与 MCP（`main.rs · mcp.rs`）：MCP 分别授权写入与现场访问
- 现场请求（`tools/human.rs`）：核对版本与现场标识，限时请求展示；核验 shown 状态和返回模式
- 验稿请求（`tools/pictures.rs`）：选择草稿或待审提案；复核正文与配图的版本和可见性
- 资料工具（`tools/definitions.rs`）：CLI 与 MCP 共用 tools.rs 注册的工具；统一校验与分发，无需打开阅读窗口
- 检索与引用（`query · context · search`）：查找文章、段落与配图，核对引用原文
- 编辑与审阅（`edit · propose · decide`）：预览修改，接受或放弃候选修订
- 标注与截图（徽章 03，`marks · mark_image`）：用 resolve_marks 更新解决状态
- 阅读位置（`current`）：窗口关闭后仍可查询上次保存的位置

**运行时协作**

- 消息（虚线箭头）：scene 读取同库实时现场 →；分屏、可见行与选区 ←；show 定位并展示目标 →；shown 与最新现场 ←；proof 请求指定版本 →；PNG 与实际渲染的资源清单 ←
- Agent 怎样看到你的标注（两个程序共用一套读写规则）：
  - 01 桌面端 Atlas：你框选并保存标注；桌面端截取选中区域
  - 02 核心库 atlas-core：marks.rs 记录标注；绑定位置、版本与截图
  - 03 工具端 atlas：marks 查出这条标注；mark_image 取回截图

**Human 阅读端**

- macOS 桌面（Atlas，程序）：应用层（`app.tsx · workspace.ts`，首页、标签、分屏与位置恢复）；现场与展示（`live.ts`，目标可见、绘制稳定后确认；目标失效或请求过期则取消）
- 离屏验稿（atlas-render，程序）：验稿页（`proof.tsx`，只读指定版本，保持阅读会话不变）
- 画布（`canvas.tsx`，模块）：独立加载 Excalidraw；缩放、平移与视图复位
- 平台接口（`platform.ts · desktop-host.ts`，库）：应用、交互、内容与验稿页共用宿主能力

**Web 交互与内容**

- 交互层（`detail.tsx`，模块）：查看详情、缩放图片、框选区域；徽章 01 + `collaboration.ts` 读写标注与评语
- 版本页（`revision-page.tsx`，模块）：按版本加载正文与配图；审阅 对照原文与候选，定位差异；验稿 只呈现指定的一侧
- 内容层（`document.tsx · media.tsx`，模块）：排版 Markdown 正文、表格与内嵌图片；展示独立媒体，向画布发送图稿

**下部宿主与预览**

- macOS 宿主（`Atlas.swift · Render.swift`，库）：AppKit 管理窗口、控件、动效与画面交接；WebKit 承载阅读界面与离屏验稿页
- 浏览器预览（atlas-human view，库）：viewers 提供本机 HTTP 服务；浏览器复用主界面，保存标签会话
- 阅读与会话（atlas-human，库）：管理工作区与会话，读取快照，校验引用，生成审阅内容；直接链接 atlas-core，不依赖命令行程序

**资料访问 atlas-core（底座）**

- 说明：工具端与阅读端各自在进程内调用以下模块，共用路径、版本和写入规则。Core 可独立构建。
- 路径与内容（`library.rs · embed.rs`）：限定库根与可见范围；解析正文、图稿与图片引用
- 检索与变更（`query.rs · watch.rs`）：维护目录、结构和全文索引；按文件标识跟踪改名
- 编辑与修订（`edit.rs · evidence.rs`）：选择原文或候选，核验写入依据；逐文件替换，失败时按条件回滚
- 标注与截图（徽章 02，`marks.rs · capture.rs`）：绑定原文位置、版本与区域截图；按字段合并评语与解决状态

**底部输出**

- 资料库文件：原文、图稿、图片与同步偏好设置
- 本机记录：会话、提案、标注、截图、备份与缓存
- 系统能力：文件锁、云端占位检测与原子替换

### 5.4 连线关系

- Core 容器底 → atlas-core：调用 Library，通过 live.rs 连接桌面端
- 阅读与会话 → atlas-core：直接链接 atlas-core，不依赖命令行程序
- 交互层 → 版本页 → 内容层（纵向调用箭头）
- 内容层 ⇢ 画布：图稿与指令（虚线）；画布 ⇢ 内容层：画面状态（虚线）
- 平台接口 → macOS 宿主；macOS 宿主 ⇢ 浏览器预览：本机 HTTP
- macOS 宿主 → 阅读与会话：进程内调用 FFI；浏览器预览 → 阅读与会话：进程内调用
- atlas-core → 资料库文件 / 本机记录 / 系统能力（三条实线向下箭头）
