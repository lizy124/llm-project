# vLLM-Ascend 在线 Profiling 采集指南（torch_npu profiler）

> **这份文档解决什么问题**：服务已经能正常跑推理，你想知道"一次请求的时间到底花在哪"——是 CPU 提交慢、某个算子慢、还是在等通信/传输。办法是在**正式请求进行中**打开 profiler 采几秒，然后看 timeline。
>
> **读完后你能做到**：在自己的 vLLM-Ascend 环境里，安全地采一段 trace、判断采集是否完整、解析并看懂结果，同时不踩已知的坑。
>
> **预计耗时**：首次准备约 30–60 分钟（主要是核对环境和版本），之后每次采集约 5–10 分钟（不含服务启动）。
>
> **产出**：`<RUN_DIR>/raw/` 下的 profiler 原始数据（每个 worker 一个目录）、解析后的 `trace_view.json` / `kernel_details.csv`，以及一份可归档的运行记录。
>
> **一句话原则**：profiling 数据只用来**找开销**。采集那几秒的吞吐不代表服务性能，性能结论要另跑不带 profiler 的对照测试。

---

## 0. 先认识几个东西（30 秒术语表）

| 名词 | 是什么 | 你需要关心什么 |
|---|---|---|
| `torch_npu.profiler` | 昇腾上的 PyTorch profiler，记录每个算子/通信在哪个时刻、花了多久 | 通过 vLLM 的 `--profiler-config` 打开，不用自己写代码 |
| `*_ascend_pt/` 目录 | 每个推理 worker（进程）采集后落盘的原始目录 | **一个 worker 一个目录**，缺一个就说明该 rank 没采到 |
| `trace_view.json` | 解析后的时间轴文件，能在 Chrome/Perfetto 里当 timeline 看 | 是最常用的结果；文件可能很大（GB 级） |
| `kernel_details.csv` | 每个算子的耗时明细表 | 用来排序找热点算子 |
| `analyse_flag` | profiler 的一个开关：采集结束是否**自动解析** | 不同镜像默认值不同，决定你 stop 后要不要手动解析 |
| `with_modules` / `with_stack` | 是否记录调用栈/模块信息 | Ascend wrapper 的参数映射和名字不完全对应，**以容器内源码为准** |

---

## 1. 准备：确认环境和记录身份

这一步要回答：**我现在用的是哪套软件？采完的数据将来还能不能复现？**

进入容器，加载 CANN 环境，打印版本：

```bash
source /usr/local/Ascend/cann/set_env.sh
python3 -c "import vllm, vllm_ascend, torch, torch_npu; \
print('vllm', vllm.__version__); print('vllm_ascend', vllm_ascend.__version__); \
print('torch', torch.__version__); print('torch_npu', torch_npu.__version__)"
```

把下面几项记到运行记录里（后面归档要用）：

- 容器镜像名 + digest（`docker images --digests`）
- 上面的四个版本号，以及 CANN / 驱动版本
- 启动脚本的 `sha256sum <脚本>`
- 模型路径，以及本次跑的数据集/输入的哈希（如果要做前后对照）
- 采集输出目录 `<RUN_DIR>`：**给每一轮采集一个独立目录**，不要和历史数据混放

同时确认资源没被别人占用：

```bash
npu-smi info      # 看目标卡是否空闲
ss -lntp          # 看要用的端口是否被占
```

> ⚠️ 共享服务器上不要停别人的进程。采之前先确认"这些卡和端口现在归本轮使用"。

---

## 2. 核对 profiler wrapper（很容易踩的坑，别跳过）

这一步要回答：**我这个镜像里，参数是怎么映射的？stop 之后会不会自动解析？**

Ascend 的 profiler 包装层和原生 `torch_npu` 有两处常见差异，不同镜像还不一样：

1. `torch_profiler_with_stack=true` 可能实际映射成 `with_stack=False, with_modules=True`（记录模块信息而不是完整调用栈）；
2. 有的镜像加了 `analyse_flag=False`（stop 后不自动解析），有的没有（默认自动解析）。

用只读命令直接看源码，不要猜：

```bash
python3 - <<'PY'
import inspect, vllm_ascend.profiler.torch_npu_profiler as m
src = inspect.getsource(m)
print("with_stack lines:", [l.strip() for l in src.splitlines() if "with_stack" in l][:3])
print("analyse_flag lines:", [l.strip() for l in src.splitlines() if "analyse_flag" in l])
PY
```

怎么读结果：

- 打印出 `analyse_flag=False` → 采集结束后**需要你手动解析**（见 §7）。
- 没有 `analyse_flag` 或等于 `True` → stop 后会自动解析，`stop_profile` 可能因此变慢；**stop 超时不一定代表没采到**，先看数据目录。
- 把这两行输出原样贴进运行记录。

> ⚠️ 如果你的镜像和别人的共享，**不要改这个源码文件**。确实需要改，就复制一份独立环境改，并记录差异。

---

## 3. 给服务加上 profiler 配置

这一步要回答：**数据存到哪？开不开调用信息？**

在原来能正常启动的 vLLM 启动命令里，只加一个参数：

```bash
--profiler-config '{"profiler":"torch","torch_profiler_dir":"<RUN_DIR>/raw","torch_profiler_with_stack":true}'
```

字段含义：

| 字段 | 建议值 | 说明 |
|---|---|---|
| `profiler` | `torch` | 表示走昇腾 torch_npu 的 profiler |
| `torch_profiler_dir` | `"<RUN_DIR>/raw"` | **写绝对路径，且每轮独立**，避免覆盖历史数据 |
| `torch_profiler_with_stack` | `true` | 记录模块/调用信息，方便定位到代码层；开销和文件体积会变大 |

其他可选字段（如记录内存、算子 shape）不同镜像支持程度不同：第一次用先在测试实例上确认能启动，再加进正式脚本。

> 提示：只给**真正要观察的那个实例**加 profiler（通常是 Prefill/P）。同一个 P/D 组里其他实例保持普通启动，避免数据量翻倍、负载被影响。

---

## 4. 拉起服务，等到"正式请求正在跑"

这一步要回答：**现在能不能开采集？**

顺序是：

1. 用改好的脚本启动服务，等 readiness 通过（`/health` 或 `/v1/models` 返回 200）。
2. 把预热/数据准备跑完（比如长前缀灌入缓存）。**预热阶段不要采**，采到的不是正式负载。
3. 确认正式请求已经在执行——看负载工具日志是否在持续输出请求进度，或看服务 `/metrics` 的请求计数是否在涨。
4. 记下此刻时间 **T0**（连日志行号或请求计数一起记），后面判断"采集窗口里有没有正式请求"要用它。

> ⚠️ 不要为了采集额外插几条 Hello 请求，也不要临时换一套负载。采到的数据必须来自本次正式流量。

---

## 5. 采集：打开 → 等 5 秒 → 关闭

这一步要回答：**能不能稳定采到一个有正式请求的短窗口？**

在**另一个终端**里执行（不要阻塞正在跑负载的进程）：

```bash
# 1) 开始采集。注意端口是 vLLM 实例自己的端口（例如 8910），不是 proxy/前端端口
curl --noproxy '*' --fail --show-error --max-time 120 \
  -X POST http://<HOST>:<PORT>/start_profile

# 2) 采 5 秒。计时从“start 成功返回”开始，不是从负载启动开始
sleep 5

# 3) 停止采集
curl --noproxy '*' --fail --show-error --max-time 300 \
  -X POST http://<HOST>:<PORT>/stop_profile
```

操作纪律（每条都来自实际踩过的坑）：

- **只发实例端口**。历史上把 `start_profile` 发到 proxy 端口会返回 404，白等。
- **start 没成功就别 sleep/stop**。如果 start 超时，先去服务日志里确认采集到底有没有启动，再决定怎么停；**不要直接重发 start**（可能已经开了）。
- **窗口里必须真的有正式请求**。对照 T0 之后的日志进度或 metrics；如果那 5 秒正好没有流量，这轮作废，回到 §4 重新找时机，不能补请求凑数。
- **保存证据**：start/stop 的 HTTP 返回体（含 rank 状态）存到 `<RUN_DIR>/raw/`，同时记下实际开始/停止时间。
- stop 返回后**先等落盘**：目录大小不再变化、没有临时文件，再去解析或停服务。

> 如果 stop 之后进程崩溃（历史上出现过 SIGSEGV，其他 rank 随后断连）：不要反复重启重试。先把日志、core 和已落盘的数据全部保存，按 §6 逐个 rank 登记完整性，本轮只能当"部分 rank 采样"使用，崩溃根因目前未证实。

---

## 6. 检查完整性：每个 worker 都要看

这一步要回答：**这次采集到底完整吗？能用来下结论吗？**

采集会在 `<torch_profiler_dir>` 下生成若干个 `*_ascend_pt/` 目录（命名以实际为准），**预期数量 = 你的并行拓扑的 worker 数**（例如 DP4×TP4 就是 16 个）。

对每个目录检查三样东西：

```bash
# 以某个 worker 目录为例
ls <torch_profiler_dir>/*_ascend_pt/                       # 看有哪些 worker
ls <worker>_ascend_pt/profiler_metadata_*.json             # 采集元数据，应存在且非空
ls -lh <worker>_ascend_pt/ASCEND_PROFILER_OUTPUT/trace_view.json    # timeline，应非零
wc -l <worker>_ascend_pt/ASCEND_PROFILER_OUTPUT/kernel_details.csv  # 行数应 > 0
```

然后在运行记录里画一张登记表（按实际拓扑填）：

| DP \ TP | TP0 | TP1 | TP2 | TP3 |
|---|---|---|---|---|
| DP0 | trace ✅ / kernel ✅ | … | … | … |
| DP1 | … | … | … | … |
| DP2 | … | … | … | … |
| DP3 | … | … | … | … |

判定标准很简单：

- **全部 worker 都有 trace 且 kernel 非空** → 这轮完整，可以正常分析。
- 缺任何一个 → 在记录里列出缺失 rank，结论降级为"部分 rank 采样"。**不要因为看到一个 rank 有文件就宣布成功**。

---

## 7. 解析（如果 stop 后没有自动生成结果）

这一步要回答：**原始目录怎么变成能看的 trace？**

- 如果 §2 里看到默认会**自动解析**（没有 `analyse_flag=False`），先看 `ASCEND_PROFILER_OUTPUT/` 有没有生成；有就跳过本步。
- 如果需要手动解析，对**每个** `*_ascend_pt` 目录**逐个串行**执行：

```bash
python3 - <<'PY'
import torch_npu
torch_npu.profiler.profiler.analyse('<RUN_DIR>/raw/<worker>_ascend_pt')
PY
```

注意：

- 在**相同 CANN/NPU 环境**里解析，不要换机器版本。
- 原始目录**保留**，解析结果另存，不要移动或覆盖。
- **不要同时开十几个解析任务**——解析吃 CPU/内存，并发会让大家都变慢甚至失败。

---

## 8. 看数据：到底看什么

这一步要回答：**从 trace 里能得出什么、不能得出什么？**

打开 `trace_view.json`（Chrome `chrome://tracing` 或 Perfetto 都能加载），重点看：

1. **CPU 提交间隙**：CPU 是不是经常闲着等 NPU，或者反过来 NPU 等 CPU；
2. **热点算子**：用 `kernel_details.csv` 按耗时排序，看是计算算子还是通信/同步；
3. **通信等待**：HCCL 集合通信、P2P 传输是否占了大块时间；
4. **重叠情况**：池写入/传输有没有和计算并行，还是串行阻塞。

对比两组数据（比如池化 vs 无池化）时：

- 先拿**相同 DP/TP 位置的 rank** 对比，再看其他 rank。不要拿一组的 NPU0 和另一组的 NPU14 直接相减下结论。
- 采样窗口不同、rank 不同、开了 stack 的额外开销，都会影响周期数字。**"某个函数在 trace 里看起来耗时"不等于"它就是性能回退的原因"**，需要对照实验或多 rank 一致证据。

> 记住开头那句话：trace 里算出来的周期差，不能当作正式吞吐回退率。那要另跑不带 profiler 的配对测试。

---

## 9. 归档：让别人（和未来的你）能复现

在任务的 `05_verification_process_and_results/runs/<run_id>/` 下建一个目录，至少放这些：

| 文件/目录 | 内容 |
|---|---|
| `README.md` | 环境身份（镜像 digest、四个版本、脚本 sha256）、数据哈希、时间线（T0、start/stop 时间）、完整性登记表、结论与限制 |
| `raw/` | start/stop 返回体、服务启动日志、负载日志、预热 JSON、`/metrics` 快照 |
| `files/` | 启动脚本、配置文件、（如有）补丁，统一附 `sha256sum`；解析命令与报错原文 |
| 采集数据 | 原始 `*_ascend_pt/`；太大就 tar 分卷并记录 SHA256；或保留解析后的 `trace_view.json` + `kernel_details.csv` |

README 里请明确写一句："本轮为 profiling 采样，不用于正式性能判定"，避免后来的人误用。

---

## 10. 常见问题（FAQ）

**Q1：start 返回 200 了，但数据目录是空的？**
先确认是不是发错了实例（发到 proxy 会 404，但代理也可能返回别的状态）；再看服务日志里 profiler 是否真的初始化；确认 stop 也已经执行且等到了落盘。

**Q2：stop 卡了很久没返回？**
如果 `analyse_flag=True`，stop 里包含自动解析，大文件会慢。先看数据目录是否在增长，不要重复发 stop。

**Q3：只有一部分 rank 有 trace？**
常见于某个 worker 崩溃/断连（历史上有 stop 后 SIGSEGV）。别重跑掩盖问题：保留现场、登记缺失 rank、本轮按部分证据使用。

**Q4：trace_view.json 太大打不开？**
先看 `kernel_details.csv` 排序热点；或者把 trace 拷到内存更大的机器上看。不要用 Excel 打开超大 JSON。

**Q5：能不能用采集期间的吞吐对比两组性能？**
不能。profiler 有额外开销，窗口也可能覆盖不同请求。性能判定用不带 profiler 的配对测试。

**Q6：我改了 `torch_npu_profiler.py` 想关掉自动解析，可以吗？**
共享环境不要改。复制独立环境、记录差异后再用。

---

## 11. 红线（这几件事不要做）

1. **不要把 start/stop 发到 proxy 或前端端口**——只发目标 vLLM 实例端口，否则大概率 404。
2. **start 未确认成功不要继续 sleep/stop**；**stop 超时不要重复发送**。
3. **不要为采集插入额外请求或更换负载**——数据必须来自正式流量。
4. **不要并发跑大量离线解析**。
5. **不要用 profiling 窗口的吞吐做正式性能结论**。
6. **不要在共享安装上改源码**（`analyse_flag` 等）；要改用独立副本并记录差异。
7. **不要停不属于本轮的进程**；**不要把"单个 rank 有文件"当成采集成功**。

---

## 12. 执行前检查清单

- [ ] 镜像 digest、四个版本号、脚本 sha256 已记录
- [ ] wrapper 的 `with_stack` 映射和 `analyse_flag` 状态已核对并写进 README
- [ ] `<RUN_DIR>` 是本轮独立目录，`torch_profiler_dir` 是绝对路径
- [ ] 服务 `/health` 200，预热完成，正式请求已在跑，T0 已记录
- [ ] start/stop 返回体和起止时间已保存
- [ ] 已确认采集窗口内确有正式请求
- [ ] 全部预期 worker 的 trace/kernel 完整性已登记
- [ ] 解析按 worker 串行完成，原始目录保留
- [ ] README 已声明"profiling 数据仅用于定位开销"