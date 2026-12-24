# ============================================================
# Obsidian Excalidraw 绘图生成脚本（Atlas 整体架构与协作 示例）
# 作用：用 PowerShell 生成 .excalidraw.md（内含未压缩 Excalidraw 场景 JSON）
# 用法：powershell -NoProfile -ExecutionPolicy Bypass -File obsidian_excalidraw_draw.ps1
# 说明：详见同目录 obsidian_excalidraw.md；含中文的 .ps1 需保存为 UTF-8 with BOM
# ============================================================

$ErrorActionPreference = "Stop"

$outPath = "D:\vllm_work_space\project\llm-project\Technical\diagrams\atlas\architecture_and_collaboration.excalidraw.md"

$script:elements = New-Object System.Collections.ArrayList
$script:counter = 0
$script:seed = 100000
$script:now = 1766500000000

function Next-Id {
    $script:counter += 1
    return "e" + $script:counter
}
function Next-Seed {
    $script:seed += 7919
    return $script:seed
}
function Round1($v) { return [math]::Round([double]$v, 1) }
function Add-El($el) { [void]$script:elements.Add($el) }

$STYLE = @{
    program = @{ fill = "#eefbf1"; stroke = "#2f9e44"; header = "#c9edd3" }
    library = @{ fill = "#edf5fe"; stroke = "#1971c2"; header = "#cfe4fb" }
    module  = @{ fill = "#faf9ff"; stroke = "#7048e8"; header = "#e9e2fb" }
}

$C_TEXT = "#1b1b1b"
$C_SUB = "#343a40"
$C_MUTED = "#5c677d"
$C_LINE = "#495057"

function New-Rect($x, $y, $w, $h, $fill, $stroke, $dash = "solid", $sw = 1, $round = 3, $rough = 0) {
    $roundness = $null
    if ($round -gt 0) { $roundness = [ordered]@{ type = $round } }
    $el = [ordered]@{
        id             = (Next-Id)
        type           = "rectangle"
        x              = (Round1 $x)
        y              = (Round1 $y)
        width          = (Round1 $w)
        height         = (Round1 $h)
        angle          = 0
        strokeColor    = $stroke
        backgroundColor = $fill
        fillStyle      = "solid"
        strokeWidth    = $sw
        strokeStyle    = $dash
        roughness      = $rough
        opacity        = 100
        groupIds       = @()
        frameId        = $null
        roundness      = $roundness
        seed           = (Next-Seed)
        version        = 1
        versionNonce   = (Next-Seed)
        isDeleted      = $false
        boundElements  = $null
        updated        = $script:now
        link           = $null
        locked         = $false
    }
    Add-El $el
}

function New-Ellipse($x, $y, $w, $h, $fill, $stroke, $sw = 1) {
    $el = [ordered]@{
        id             = (Next-Id)
        type           = "ellipse"
        x              = (Round1 $x)
        y              = (Round1 $y)
        width          = (Round1 $w)
        height         = (Round1 $h)
        angle          = 0
        strokeColor    = $stroke
        backgroundColor = $fill
        fillStyle      = "solid"
        strokeWidth    = $sw
        strokeStyle    = "solid"
        roughness      = 0
        opacity        = 100
        groupIds       = @()
        frameId        = $null
        roundness      = $null
        seed           = (Next-Seed)
        version        = 1
        versionNonce   = (Next-Seed)
        isDeleted      = $false
        boundElements  = $null
        updated        = $script:now
        link           = $null
        locked         = $false
    }
    Add-El $el
}

function New-LineOrArrow($type, $x1, $y1, $x2, $y2, $color, $dash = "solid", $sw = 1, $head = $null) {
    $dx = $x2 - $x1
    $dy = $y2 - $y1
    $el = [ordered]@{
        id                 = (Next-Id)
        type               = $type
        x                  = (Round1 $x1)
        y                  = (Round1 $y1)
        width              = (Round1 ([math]::Abs($dx)))
        height             = (Round1 ([math]::Abs($dy)))
        angle              = 0
        strokeColor        = $color
        backgroundColor    = "transparent"
        fillStyle          = "solid"
        strokeWidth        = $sw
        strokeStyle        = $dash
        roughness          = 0
        opacity            = 100
        groupIds           = @()
        frameId            = $null
        roundness          = $null
        seed               = (Next-Seed)
        version            = 1
        versionNonce       = (Next-Seed)
        isDeleted          = $false
        boundElements      = $null
        updated            = $script:now
        link               = $null
        locked             = $false
        points             = @(@(0, 0), @((Round1 $dx), (Round1 $dy)))
        lastCommittedPoint = $null
        startBinding       = $null
        endBinding         = $null
        startArrowhead     = $null
        endArrowhead       = $head
        elbowed            = $false
    }
    Add-El $el
}

function Char-Width($c, $fs) {
    $code = [int][char]$c
    if ($code -ge 0x2E80) { return ([double]$fs) }
    if ($c -eq ' ') { return (0.28 * $fs) }
    $s = [string]$c
    if ($s -match "^[ilI.,:;'\|\!\?\[\]\(\)]$") { return (0.32 * $fs) }
    if ($s -match "^[A-Z]$") { return (0.64 * $fs) }
    if ($s -match "^[0-9mwMW]$") { return (0.60 * $fs) }
    return (0.52 * $fs)
}

function Measure-Line($text, $fs) {
    $sum = 0.0
    foreach ($ch in $text.ToCharArray()) { $sum += Char-Width $ch $fs }
    return $sum
}

function Wrap-Text($text, $maxWidth, $fs) {
    $result = New-Object System.Collections.ArrayList
    foreach ($para in ($text -split "`n")) {
        if ($maxWidth -le 0 -or (Measure-Line $para $fs) -le $maxWidth) {
            [void]$result.Add($para)
            continue
        }
        $line = ""
        foreach ($ch in $para.ToCharArray()) {
            $candidate = $line + [string]$ch
            if ($line -ne "" -and (Measure-Line $candidate $fs) -gt $maxWidth) {
                [void]$result.Add($line)
                $line = [string]$ch
            } else {
                $line = $candidate
            }
        }
        [void]$result.Add($line)
    }
    return $result
}

function Add-Text($x, $y, $text, $fs, $color, $font = 2, $maxWidth = 0, $align = "left") {
    $lines = Wrap-Text $text $maxWidth $fs
    $w = 0.0
    foreach ($ln in $lines) {
        $m = Measure-Line $ln $fs
        if ($m -gt $w) { $w = $m }
    }
    if ($w -lt 1) { $w = 1 }
    $w = $w + 2
    $lh = 1.25
    $h = [math]::Round($lines.Count * $fs * $lh + 2, 1)
    $str = ($lines -join "`n")
    $el = [ordered]@{
        id             = (Next-Id)
        type           = "text"
        x              = (Round1 $x)
        y              = (Round1 $y)
        width          = (Round1 $w)
        height         = $h
        angle          = 0
        strokeColor    = $color
        backgroundColor = "transparent"
        fillStyle      = "solid"
        strokeWidth    = 1
        strokeStyle    = "solid"
        roughness      = 0
        opacity        = 100
        groupIds       = @()
        frameId        = $null
        roundness      = $null
        seed           = (Next-Seed)
        version        = 1
        versionNonce   = (Next-Seed)
        isDeleted      = $false
        boundElements  = $null
        updated        = $script:now
        link           = $null
        locked         = $false
        fontSize       = $fs
        fontFamily     = $font
        text           = $str
        rawText        = $str
        originalText   = $str
        textAlign      = $align
        verticalAlign  = "top"
        containerId    = $null
        autoResize     = $true
        lineHeight     = $lh
    }
    Add-El $el
    return [pscustomobject]@{ width = $w; height = $h; bottom = ($y + $h) }
}

function Add-TextCentered($cx, $y, $text, $fs, $color, $font = 2) {
    $w = Measure-Line $text $fs
    return (Add-Text ($cx - $w / 2) $y $text $fs $color $font 0 "left")
}

function Add-Badge($cx, $cy, $num) {
    New-Ellipse ($cx - 9) ($cy - 9) 18 18 "#5f3dc4" "#5f3dc4" 1
    $numW = Measure-Line $num 9
    Add-Text ($cx - $numW / 2) ($cy - 6.5) $num 9 "#ffffff" 2 0 | Out-Null
}

function Get-ItemLayout($w, $desc, $titleSize = 13, $descSize = 12) {
    $titleH = [math]::Round($titleSize * 1.25 + 2, 1)
    $descLines = Wrap-Text $desc ($w - 28) $descSize
    $descH = [math]::Round($descLines.Count * $descSize * 1.25 + 2, 1)
    $h = 8 + $titleH + 3 + $descH + 9
    return @{ titleH = $titleH; descH = $descH; h = $h }
}

function Add-Item($x, $y, $w, $title, $tag, $desc, $badge = $null, $titleSize = 13, $descSize = 12) {
    $layout = Get-ItemLayout $w $desc $titleSize $descSize
    $padX = 14
    Add-Text ($x + $padX) ($y + 8) $title $titleSize $C_TEXT 2 0 | Out-Null
    $tagW = Measure-Line $tag 10
    $tagX = $x + $w - $padX - $tagW - 1
    Add-Text $tagX ($y + 11) $tag 10 $C_MUTED 3 0 | Out-Null
    if ($badge) { Add-Badge ($tagX - 14) ($y + 8 + $layout.titleH / 2) $badge }
    Add-Text ($x + $padX) ($y + 8 + $layout.titleH + 3) $desc $descSize $C_SUB 2 ($w - 28) | Out-Null
    return $layout.h
}

function Add-ProgramBox($x, $y, $w, $headerTitle, $headerTag, $items, $styleKey = "program") {
    $st = $STYLE[$styleKey]
    $headerH = 46
    $total = $headerH + 10
    foreach ($it in $items) {
        $lh = Get-ItemLayout $w $it.d 13 12
        $total += $lh.h + 10
    }
    New-Rect $x $y $w $total $st.fill $st.stroke "solid" 1 3 0
    New-Rect $x $y $w $headerH $st.header $st.stroke "solid" 1 3 0
    $titleH = [math]::Round(15 * 1.25 + 2, 1)
    Add-Text ($x + 14) ($y + ($headerH - $titleH) / 2) $headerTitle 15 $C_TEXT 2 0 | Out-Null
    $tagW = Measure-Line $headerTag 10
    Add-Text ($x + $w - 14 - $tagW - 1) ($y + 16) $headerTag 10 $C_MUTED 3 0 | Out-Null

    $curY = $y + $headerH + 10
    for ($i = 0; $i -lt $items.Count; $i++) {
        $it = $items[$i]
        $ih = Add-Item $x $curY $w $it.t $it.tag $it.d $it.badge 13 12
        if ($i -lt ($items.Count - 1)) {
            New-LineOrArrow "line" ($x + 14) ($curY + $ih + 5) ($x + $w - 14) ($curY + $ih + 5) "#d0d7de" "solid" 1 $null
        }
        $curY += $ih + 10
    }
    return [pscustomobject]@{ x = $x; y = $y; w = $w; h = $total; bottom = ($y + $total) }
}

function Add-Card($x, $y, $w, $title, $tag, $desc, $styleKey, $badge = $null, $titleSize = 13, $descSize = 12, $extra = $null) {
    $st = $STYLE[$styleKey]
    $padX = 14
    $titleH = [math]::Round($titleSize * 1.25 + 2, 1)
    $descLines = Wrap-Text $desc ($w - 2 * $padX) $descSize
    $descH = [math]::Round($descLines.Count * $descSize * 1.25 + 2, 1)
    $extraH = 0
    if ($extra) { $extraH = 26 }
    $h = 8 + $titleH + 3 + $descH + $extraH + 9

    New-Rect $x $y $w $h $st.fill $st.stroke "solid" 1 3 0
    Add-Text ($x + $padX) ($y + 8) $title $titleSize $C_TEXT 2 0 | Out-Null
    $tagW = Measure-Line $tag 10
    $tagX = $x + $w - $padX - $tagW - 1
    Add-Text $tagX ($y + 11) $tag 10 $C_MUTED 3 0 | Out-Null
    if ($badge) { Add-Badge ($tagX - 14) ($y + 8 + $titleH / 2) $badge }

    $curY = $y + 8 + $titleH + 3
    if ($descLines.Count -gt 0) {
        $r = Add-Text ($x + $padX) $curY $desc $descSize $C_SUB 2 ($w - 2 * $padX)
        $curY = $r.bottom
    }
    if ($extra) {
        $ey = $curY + 4
        Add-Badge ($x + $padX + 9) ($ey + 9) $extra.badge
        $ex = $x + $padX + 24
        Add-Text $ex ($ey) $extra.tag 10 $C_MUTED 3 0 | Out-Null
        $tagw2 = Measure-Line $extra.tag 10
        Add-Text ($ex + $tagw2 + 12) ($ey + 1) $extra.label 11 $C_SUB 2 0 | Out-Null
    }
    return [pscustomobject]@{ x = $x; y = $y; w = $w; h = $h; bottom = ($y + $h) }
}

# ===================== 顶部标题与图例 =====================
Add-Text 40 14 "Atlas 整体架构与协作" 26 $C_TEXT 2 0 | Out-Null

function Add-LegendItem($x, $fill, $stroke, $label) {
    New-Rect $x 37 12 12 $fill $stroke "solid" 1 0 0
    Add-Text ($x + 18) 34 $label 11 $C_SUB 2 0 | Out-Null
    return ($x + 18 + (Measure-Line $label 11) + 22)
}

$lx = 340
$lx = Add-LegendItem $lx "#c9edd3" "#2f9e44" "程序 可独立启动"
$lx = Add-LegendItem $lx "#cfe4fb" "#1971c2" "库 供程序调用"
$lx = Add-LegendItem $lx "#e9e2fb" "#7048e8" "模块 按职责划分的代码"
New-LineOrArrow "arrow" $lx 44 ($lx + 46) 44 $C_TEXT "solid" 1 "arrow"
Add-Text ($lx + 54) 34 "调用与依赖" 11 $C_SUB 2 0 | Out-Null
$lx = $lx + 54 + (Measure-Line "调用与依赖" 11) + 24
New-LineOrArrow "arrow" $lx 44 ($lx + 46) 44 $C_LINE "dashed" 1 "arrow"
Add-Text ($lx + 54) 34 "运行时通信" 11 $C_SUB 2 0 | Out-Null

# ===================== 列标题 =====================
Add-Text 40 76 "Core 工具端" 17 $C_TEXT 2 0 | Out-Null
Add-TextCentered 555 76 "运行时协作" 17 $C_TEXT 2 | Out-Null
Add-Text 700 76 "Human 阅读端" 17 $C_TEXT 2 0 | Out-Null
Add-Text 1150 76 "Web 交互与内容" 17 $C_TEXT 2 0 | Out-Null

# ===================== Core 工具端 =====================
$coreItems = @(
    @{ t = "CLI 与 MCP"; tag = "main.rs · mcp.rs"; d = "MCP 分别授权写入与现场访问" },
    @{ t = "现场请求"; tag = "tools/human.rs"; d = "核对版本与现场标识，限时请求展示`n核验 shown 状态和返回模式" },
    @{ t = "验稿请求"; tag = "tools/pictures.rs"; d = "选择草稿或待审提案`n复核正文与配图的版本和可见性" },
    @{ t = "资料工具"; tag = "tools/definitions.rs"; d = "CLI 与 MCP 共用 tools.rs 注册的工具`n统一校验与分发，无需打开阅读窗口" },
    @{ t = "检索与引用"; tag = "query · context · search"; d = "查找文章、段落与配图，核对引用原文" },
    @{ t = "编辑与审阅"; tag = "edit · propose · decide"; d = "预览修改，接受或放弃候选修订" },
    @{ t = "标注与截图"; tag = "marks · mark_image"; d = "用 resolve_marks 更新解决状态"; badge = "03" },
    @{ t = "阅读位置"; tag = "current"; d = "窗口关闭后仍可查询上次保存的位置" }
)
$core = Add-ProgramBox 40 112 360 "Agent 工具" "atlas" $coreItems "program"

# ===================== 运行时协作消息（Core <-> Human） =====================
$msgs = @(
    @{ y = 150; dir = "right"; text = "scene 读取同库实时现场" },
    @{ y = 194; dir = "left";  text = "分屏、可见行与选区" },
    @{ y = 238; dir = "right"; text = "show 定位并展示目标" },
    @{ y = 282; dir = "left";  text = "shown 与最新现场" },
    @{ y = 326; dir = "right"; text = "proof 请求指定版本" },
    @{ y = 370; dir = "left";  text = "PNG 与实际渲染的资源清单" }
)
foreach ($m in $msgs) {
    Add-TextCentered 550 ($m.y - 18) $m.text 11 $C_SUB 2 | Out-Null
    if ($m.dir -eq "right") {
        New-LineOrArrow "arrow" 402 $m.y 696 $m.y $C_LINE "dashed" 1 "arrow"
    } else {
        New-LineOrArrow "arrow" 698 $m.y 404 $m.y $C_LINE "dashed" 1 "arrow"
    }
}

# ===================== Agent 怎样看到你的标注 =====================
$annoX = 425
$annoY = 440
$annoW = 255
$titleH = [math]::Round(13 * 1.25 + 2, 1)
$subH = [math]::Round(11 * 1.25 + 2, 1)
$stepTitleH = [math]::Round(12 * 1.25 + 2, 1)
$stepDescH = [math]::Round(2 * 10 * 1.25 + 2, 1)
$stepH = $stepTitleH + 3 + $stepDescH + 4
$annoH = 12 + $titleH + 4 + $subH + 10 + 3 * $stepH + 2 * 10 + 12

New-Rect $annoX $annoY $annoW $annoH "#f8f9fa" "#adb5bd" "solid" 1 3 0
Add-Text ($annoX + 14) ($annoY + 12) "Agent 怎样看到你的标注" 13 $C_TEXT 2 0 | Out-Null
Add-Text ($annoX + 14) ($annoY + 12 + $titleH + 4) "两个程序共用一套读写规则" 11 $C_MUTED 2 0 | Out-Null

$steps = @(
    @{ num = "01"; name = "桌面端"; tag = "Atlas"; d = "你框选并保存标注`n桌面端截取选中区域" },
    @{ num = "02"; name = "核心库"; tag = "atlas-core"; d = "marks.rs 记录标注`n绑定位置、版本与截图" },
    @{ num = "03"; name = "工具端"; tag = "atlas"; d = "marks 查出这条标注`nmark_image 取回截图" }
)
$sy = $annoY + 12 + $titleH + 4 + $subH + 10
foreach ($stp in $steps) {
    Add-Badge ($annoX + 24) ($sy + 9) $stp.num
    Add-Text ($annoX + 42) $sy $stp.name 12 $C_TEXT 2 0 | Out-Null
    $nw = Measure-Line $stp.name 12
    Add-Text ($annoX + 42 + $nw + 8) ($sy + 2) $stp.tag 10 $C_MUTED 3 0 | Out-Null
    Add-Text ($annoX + 42) ($sy + $stepTitleH + 3) $stp.d 10 $C_SUB 2 ($annoW - 56) | Out-Null
    $sy += $stepH + 10
}

# ===================== Human 阅读端 =====================
$hItems1 = @(
    @{ t = "应用层"; tag = "app.tsx · workspace.ts"; d = "首页、标签、分屏与位置恢复" },
    @{ t = "现场与展示"; tag = "live.ts"; d = "目标可见、绘制稳定后确认`n目标失效或请求过期则取消" }
)
$h1 = Add-ProgramBox 700 112 330 "macOS 桌面" "Atlas" $hItems1 "program"

$hItems2 = @(
    @{ t = "验稿页"; tag = "proof.tsx"; d = "只读指定版本，保持阅读会话不变" }
)
$h2 = Add-ProgramBox 700 ($h1.bottom + 14) 330 "离屏验稿" "atlas-render" $hItems2 "program"

$h3 = Add-Card 700 ($h2.bottom + 16) 330 "画布" "canvas.tsx" "独立加载 Excalidraw`n缩放、平移与视图复位" "module"
$h4 = Add-Card 700 ($h3.bottom + 16) 330 "平台接口" "platform.ts · desktop-host.ts" "应用、交互、内容与验稿页共用宿主能力" "library"

# ===================== Web 交互与内容 =====================
$w1 = Add-Card 1150 112 380 "交互层" "detail.tsx" "查看详情、缩放图片、框选区域" "module" $null 13 12 @{ badge = "01"; tag = "collaboration.ts"; label = "读写标注与评语" }
$w2 = Add-Card 1150 ($w1.bottom + 14) 380 "版本页" "revision-page.tsx" "按版本加载正文与配图`n审阅  对照原文与候选，定位差异`n验稿  只呈现指定的一侧" "module"
$w3 = Add-Card 1150 ($w2.bottom + 16) 380 "内容层" "document.tsx · media.tsx" "排版 Markdown 正文、表格与内嵌图片`n展示独立媒体，向画布发送图稿" "module"

# Web 列内部纵向调用箭头
New-LineOrArrow "arrow" 1340 $w1.bottom 1340 ($w2.y - 2) $C_TEXT "solid" 1 "arrow"
New-LineOrArrow "arrow" 1340 $w2.bottom 1340 ($w3.y - 2) $C_TEXT "solid" 1 "arrow"

# 画布 <-> 内容层（运行时通信，虚线）
$p1y = $w3.y + $w3.h * 0.35
$p2y = $h3.y + $h3.h * 0.35
New-LineOrArrow "arrow" 1150 $p1y 1030 $p2y $C_LINE "dashed" 1 "arrow"
$lab1 = "图稿与指令"
Add-TextCentered 1090 (((($p1y + $p2y) / 2) - 16)) $lab1 10 $C_SUB 2 | Out-Null

$p3y = $h3.y + $h3.h * 0.72
$p4y = $w3.y + $w3.h * 0.72
New-LineOrArrow "arrow" 1030 $p3y 1150 $p4y $C_LINE "dashed" 1 "arrow"
$lab2 = "画面状态"
Add-TextCentered 1090 (((($p3y + $p4y) / 2) - 16)) $lab2 10 $C_SUB 2 | Out-Null

# ===================== 下部宿主、浏览器预览、阅读与会话 =====================
$hostY = [math]::Max($h4.bottom, $w3.bottom) + 26
$hostBox = Add-Card 700 $hostY 390 "macOS 宿主" "Atlas.swift · Render.swift" "AppKit 管理窗口、控件、动效与画面交接`nWebKit 承载阅读界面与离屏验稿页" "library"
$browser = Add-Card 1150 $hostY 380 "浏览器预览" "atlas-human view" "viewers 提供本机 HTTP 服务`n浏览器复用主界面，保存标签会话" "library"

$readY = [math]::Max($hostBox.bottom, $browser.bottom) + 18
$read = Add-Card 700 $readY 830 "阅读与会话" "atlas-human" "管理工作区与会话，读取快照，校验引用，生成审阅内容" "library"

# 平台接口 -> macOS 宿主
New-LineOrArrow "arrow" 865 $h4.bottom 865 ($hostBox.y - 2) $C_TEXT "solid" 1 "arrow"

# macOS 宿主 -> 浏览器预览（本机 HTTP）
$hostMidY = $hostBox.y + $hostBox.h / 2
New-LineOrArrow "arrow" ($hostBox.x + $hostBox.w) $hostMidY ($browser.x - 2) $hostMidY $C_LINE "dashed" 1 "arrow"
Add-TextCentered 1120 ($hostMidY - 18) "本机 HTTP" 10 $C_SUB 2 | Out-Null

# macOS 宿主 -> 阅读与会话（进程内调用 FFI）
New-LineOrArrow "arrow" 865 $hostBox.bottom 865 ($read.y - 2) $C_TEXT "solid" 1 "arrow"
Add-Text 875 (($hostBox.bottom + $read.y) / 2 - 8) "进程内调用 FFI" 10 $C_SUB 2 0 | Out-Null

# 浏览器预览 -> 阅读与会话（进程内调用）
New-LineOrArrow "arrow" 1340 $browser.bottom 1340 ($read.y - 2) $C_TEXT "solid" 1 "arrow"
Add-Text 1350 (($browser.bottom + $read.y) / 2 - 8) "进程内调用" 10 $C_SUB 2 0 | Out-Null

# ===================== 资料访问 atlas-core =====================
$atlasX = 40
$atlasW = 1490
$atlasY = 815
$atlasH = 150
$atlasBottom = $atlasY + $atlasH
New-Rect $atlasX $atlasY $atlasW $atlasH $STYLE.library.fill $STYLE.library.stroke "solid" 1 3 0
Add-Text ($atlasX + 14) ($atlasY + 10) "资料访问   atlas-core" 15 $C_TEXT 2 0 | Out-Null
Add-Text ($atlasX + 14) ($atlasY + 32) "工具端与阅读端各自在进程内调用以下模块，共用路径、版本和写入规则。Core 可独立构建。" 11 $C_SUB 2 0 | Out-Null

$acCardY = $atlasY + 60
$acCards = @(
    @{ t = "路径与内容"; tag = "library.rs · embed.rs"; d = "限定库根与可见范围`n解析正文、图稿与图片引用"; badge = $null },
    @{ t = "检索与变更"; tag = "query.rs · watch.rs"; d = "维护目录、结构和全文索引`n按文件标识跟踪改名"; badge = $null },
    @{ t = "编辑与修订"; tag = "edit.rs · evidence.rs"; d = "选择原文或候选，核验写入依据`n逐文件替换，失败时按条件回滚"; badge = $null },
    @{ t = "标注与截图"; tag = "marks.rs · capture.rs"; d = "绑定原文位置、版本与区域截图`n按字段合并评语与解决状态"; badge = "02" }
)
$acCardW = 355
for ($i = 0; $i -lt $acCards.Count; $i++) {
    $c = $acCards[$i]
    $cx = $atlasX + 14 + $i * ($acCardW + 14)
    Add-Card $cx $acCardY $acCardW $c.t $c.tag $c.d "module" $c.badge | Out-Null
}

# ===================== 上下连接箭头与说明 =====================
# Core -> atlas-core
Add-Text 48 ($core.bottom + 12) "调用 Library，通过 live.rs 连接桌面端" 11 $C_SUB 2 0 | Out-Null
New-LineOrArrow "arrow" 360 $core.bottom 360 ($atlasY - 4) $C_TEXT "solid" 1 "arrow"

# 阅读与会话 -> atlas-core
New-LineOrArrow "arrow" 1000 $read.bottom 1000 ($atlasY - 4) $C_TEXT "solid" 1 "arrow"
Add-Text 1008 ($read.bottom + 6) "直接链接 atlas-core，不依赖命令行程序" 11 $C_SUB 2 0 | Out-Null

# ===================== 底部三个输出 =====================
$labY = $atlasBottom + 48
$outs = @(
    @{ cx = 220;  title = "资料库文件"; desc = "原文、图稿、图片与同步偏好设置" },
    @{ cx = 760;  title = "本机记录";   desc = "会话、提案、标注、截图、备份与缓存" },
    @{ cx = 1290; title = "系统能力";   desc = "文件锁、云端占位检测与原子替换" }
)
foreach ($o in $outs) {
    New-LineOrArrow "arrow" $o.cx $atlasBottom $o.cx ($labY - 8) $C_TEXT "solid" 1 "arrow"
    Add-TextCentered $o.cx $labY $o.title 14 $C_TEXT 2 | Out-Null
    Add-TextCentered $o.cx ($labY + 24) $o.desc 11 $C_SUB 2 | Out-Null
}

# ===================== 生成 .excalidraw.md =====================
$scene = [ordered]@{
    type      = "excalidraw"
    version   = 2
    source    = "https://github.com/zsviczian/obsidian-excalidraw-plugin/releases/tag/2.30.1"
    elements  = @($script:elements)
    appState  = [ordered]@{ gridSize = $null; viewBackgroundColor = "#ffffff" }
    files     = @{}
}

$json = $scene | ConvertTo-Json -Depth 20 -Compress

$textLines = New-Object System.Text.StringBuilder
foreach ($el in $script:elements) {
    if ($el.type -eq "text") {
        $flat = ($el.rawText -replace "`n", " ")
        [void]$textLines.Append($flat + " ^" + $el.id + "`n`n")
    }
}

$sb = New-Object System.Text.StringBuilder
$fence = ([string][char]96) * 3
[void]$sb.Append("---`n")
[void]$sb.Append("excalidraw-plugin: parsed`n")
[void]$sb.Append("tags: [excalidraw]`n")
[void]$sb.Append("---`n")
[void]$sb.Append("==⚠  Switch to EXCALIDRAW VIEW in the MORE OPTIONS menu of this document. ⚠== You can decompress Drawing data with the command palette: 'Decompress current Excalidraw file'. For more info check in plugin settings under 'Saving'`n")
[void]$sb.Append("`n`n")
[void]$sb.Append("# Excalidraw Data`n`n")
[void]$sb.Append("## Text Elements`n")
[void]$sb.Append($textLines.ToString())
[void]$sb.Append("`n## Drawing`n")
[void]$sb.Append("$fence" + "json`n")
[void]$sb.Append($json)
[void]$sb.Append("`n" + $fence + "`n")
[void]$sb.Append("%%`n")

$content = $sb.ToString()
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllText($outPath, $content, $utf8NoBom)

Write-Output ("elements=" + $script:elements.Count)
Write-Output ("core.bottom=" + $core.bottom)
Write-Output ("h4.bottom=" + $h4.bottom)
Write-Output ("w3.bottom=" + $w3.bottom)
Write-Output ("host=" + $hostBox.y + ".." + $hostBox.bottom)
Write-Output ("read=" + $read.y + ".." + $read.bottom)
Write-Output ("atlas=" + $atlasY + ".." + $atlasBottom)
Write-Output ("written=" + $outPath)
