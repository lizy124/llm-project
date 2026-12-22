# Qwen3.8 单机 TP8 Profiling 采集记录（26 / 27，2026-12-07）

> 本文记录 2026-12-07 在 A5 两台机器上实际执行过的 profiling 采集过程：怎么起服务、什么时候开采集、窗口多长、数据落在哪里、怎么检查完整性、怎么离线解析、结果怎么看。
> 方法论文档见 [Templates/06_test_method/profilinf_guide.md](../../../Templates/06_test_method/profilinf_guide.md)；本文只记录这两轮的实际执行。
> **两轮数据均只用于定位开销，不作为正式性能判定。**

## 0. 两轮概览

| 项 | 第一轮 | 第二轮 |
|---|---|---|
| 机器 | 26（`195.121.10.26`） | 27（`195.121.11.27`） |
| 容器 | `pd26-norootinfo` | `pd27-norootinfo` |
| 模型 | Qwen3.8-27B w8a8-mxfp8 | 同左 |
| 并行 | TP8 | TP8 |
| 池后端 | memcache `device_uboe` | 同左 |
| 负载开始（T0，CST） | 11:50:24 | 14:14:11 |
| 采集窗口 | 5 s | 6 s |
| 完整性 | 8/8 rank | 8/8 rank |
| 原始数据 | `/home/dsv41-pd/profile_runs/20261207_qwen38/raw/` | `/home/dsv41-pd/profile_runs/20261207_qwen38_27/raw/` |

两轮都是"正式请求跑起来 1 秒后开采集"，采集期间负载为 4 并发 × 20 请求、`max_tokens=256`、`temperature=0`。

### 0.1 脚本清单

可复用脚本统一放在 [scripts/](scripts/)；大体积原始 trace 不进仓库，统一存放在 `data/profiling/20261207_qwen38/traces/`，见 0.2 节。

| 脚本 | 作用 | 用法 |
|---|---|---|
| [client.py](scripts/client.py) | 负载客户端：`warmup` 发 1 条，`load` 按 4 并发发 20 条 | `python3 scripts/client.py load --url http://<IP>:8000/v1/chat/completions` |
| [start_vllm.sh](scripts/start_vllm.sh) | 启动 TP8 服务并挂 profiler | `HOST_IP=<IP> RUN_DIR=<RUN_DIR> bash scripts/start_vllm.sh` |
| [start_meta.sh](../pool_ci/05_verification_process_and_results/runs/20261207_qwen38_profile_27/files/start_meta.sh) | 启动独占 MetaService | `RUN_DIR=<RUN_DIR> bash scripts/start_meta.sh` |
| [meta.conf](../pool_ci/05_verification_process_and_results/runs/20261207_qwen38_profile_27/files/meta.conf) / [mmc-local.conf](../pool_ci/05_verification_process_and_results/runs/20261207_qwen38_profile_27/files/mmc-local.conf) | MetaService / 客户端池配置（`device_uboe`） | 复制到 `$RUN_DIR/conf/` |
| [sample.sh](../pool_ci/05_verification_process_and_results/runs/20261207_qwen38_profile_27/files/sample.sh) | 记录 T0 并执行 start → 等待 → stop | `HOST_IP=<IP> RUN_DIR=<RUN_DIR> WINDOW=5 bash scripts/sample.sh` |
| [parse.py](../pool_ci/05_verification_process_and_results/runs/20261207_qwen38_profile_27/files/parse.py) | 按 rank 串行离线解析 | `python3 scripts/parse.py <RUN_DIR>/raw` |
| [kernel_summary.py](../pool_ci/05_verification_process_and_results/runs/20261207_qwen38_profile_27/files/kernel_summary.py) | 聚合 `kernel_details.csv` 热点 | `python3 scripts/kernel_summary.py <kernel_details.csv>` |

`RUN_DIR` 约定包含 `raw/`、`logs/`、`conf/` 三个子目录。

### 0.2 本地留存位置

两个整机 trace 单文件分别约 1.1 G，超过 GitHub 100 MB 单文件上限，因此不放在本仓库，统一落在工作区数据目录：

```text
data/profiling/20261207_qwen38/traces/trace_view_26_rank0.json
data/profiling/20261207_qwen38/traces/trace_view_27_rank0.json
```

（`data/` 与 `llm-project/` 同级。）该目录的 `README.md` 记录文件清单与用途。

仓库内只保留本文和 `scripts/`，用于复现与追溯；每轮的 `raw/*.log`、完整性检查结论仍归档在 `pool_ci/05_verification_process_and_results/runs/`。

## 1. 环境身份

| 项 | 26 | 27 |
|---|---|---|
| 镜像 | `swr.cn-north-12.myhuaweicloud.com/base_image/ascend-ci/vllm-ascend:nightly-ci-main-a5-cann9.3.0_20261125184600-20261126-r190` | `nightly-ci-main-a5-cann9.3.0_20261125184600-20261126-r190`（同 tag） |
| 镜像 digest | `sha256:275418c888e9c9747ad21380f08a2c07f3bc60d6d6d74bbcbdb56f4726fe0751` | 未单独记录 |
| vllm | `0.34.0+empty` | 未单独记录 |
| vllm_ascend | `0.19.1rc2.dev4034+gca2ba6904`（源码安装） | 未单独记录 |
| torch / torch_npu | `2.10.0+cpu` / `2.10.0.post7` | 未单独记录 |
| CANN / 驱动 | CANN 9.3.0 / npu-smi 25.6.rc3.1 | 同左 |
| 模型路径 | `/home/weight/Qwen3.8-27B-w8a8-mxfp8` | 同左 |
| MetaService | 26 本地独占（5000/6000/18000） | 27 本地独占（127.0.0.1:5000/6000/18000） |
| 启动脚本 | `files/qwen_profile_1207.sh`，sha256 `aa975a3d1e9f28531a700f5c1132d5a32edabcba90734d6c0fa0409403660077` | `files/start_vllm.sh` |

本地归档目录：
- 26：[05_verification_process_and_results/runs/20261207_qwen38_profile/](../pool_ci/05_verification_process_and_results/runs/20261207_qwen38_profile/)
- 27：[05_verification_process_and_results/runs/20261207_qwen38_profile_27/](../pool_ci/05_verification_process_and_results/runs/20261207_qwen38_profile_27/)

## 2. 采集前确认 profiler wrapper 行为

不猜参数映射，直接在容器内看源码里 `with_stack` 和 `analyse_flag` 两处（26 容器路径为 `/vllm-workspace/vllm-ascend/vllm_ascend/profiler/torch_npu_profiler.py`）：

```bash
grep -nE "with_stack|analyse_flag" \
  /vllm-workspace/vllm-ascend/vllm_ascend/profiler/torch_npu_profiler.py
```

两轮都是同一套结论：

- `torch_profiler_with_stack=true` 实际映射为 `with_stack=False, with_modules=True`，记录的是模块信息，不是完整调用栈；
- 源码里没有 `analyse_flag=False`，但 daemon 进程内不允许解析，stop 时日志明确报：
  `The profiling data cannot be parsed during the daemon process ... use an offline parsing interface`
  → 必须手动离线解析（见第 7 节）。

## 3. 启动服务

在两台机器各自容器内用 [scripts/start_vllm.sh](scripts/start_vllm.sh) 拉起服务，只增加 `--profiler-config`，其余参数不变。关键参数：

```text
--host <本机管理 IP> --port 8000 --tensor-parallel-size 8 --quantization ascend
--max-model-len 4096 --max-num-seqs 8 --gpu-memory-utilization 0.85
--enforce-eager --no-enable-prefix-caching
--kv-transfer-config '{"kv_connector":"AscendStoreConnector","kv_role":"kv_both",
  "kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":false}}'
--profiler-config '{"profiler":"torch",
  "torch_profiler_dir":"/home/dsv41-pd/profile_runs/<RUN>/raw",
  "torch_profiler_with_stack":true}'
```

字段说明：

- `torch_profiler_dir` 写绝对路径，且每轮独立（26 用 `20261207_qwen38`，27 用 `20261207_qwen38_27`），避免覆盖；
- 只给目标实例加 profiler，同组其他实例保持普通启动；
- 每轮 MetaService 独占，避免 rank 域污染影响启动（单机 memcache 的已知约束）。

两轮的实际启动命令：

```bash
# 26
HOST_IP=195.121.10.26 RUN_DIR=/home/dsv41-pd/profile_runs/20261207_qwen38 bash scripts/start_vllm.sh
# 27
HOST_IP=195.121.11.27 RUN_DIR=/home/dsv41-pd/profile_runs/20261207_qwen38_27 bash scripts/start_vllm.sh
```

MetaService 用 [scripts/start_meta.sh](../pool_ci/05_verification_process_and_results/runs/20261207_qwen38_profile_27/files/start_meta.sh) 起，`RUN_DIR` 与上面一致；`meta.conf`、`mmc-local.conf` 放在 `$RUN_DIR/conf/`。

## 4. 采集步骤

顺序固定：健康检查 → 预热完成 → 正式负载开始 → 开采集 → 等窗口 → 停采集。

### 4.1 等服务和预热完成

```bash
curl -s -o /dev/null -w '%{http_code}\n' http://<本机 IP>:8000/health   # 期望 200
```

预热只打 1 条短请求（27 记录为 `max_tokens=32`），预热阶段不采集。

### 4.2 正式负载开始后 1 秒开采集

正式负载用 [scripts/client.py](scripts/client.py)：`load` 模式按 4 并发发 20 条请求，`max_tokens=256`、`temperature=0`，每条完成后打印耗时，全部结束打印 `LOAD_DONE`；`warmup` 模式只发 1 条，用于预热。两轮的实际调用：

```bash
# 26
python3 scripts/client.py load --url http://195.121.10.26:8000/v1/chat/completions
# 27
python3 scripts/client.py load --url http://195.121.11.27:8000/v1/chat/completions
```

确认负载日志已在持续输出请求进度后，记下 T0，再执行：

```bash
# 26：窗口 5 s
curl --noproxy '*' --fail --show-error --max-time 120 -X POST http://195.121.10.26:8000/start_profile
sleep 5
curl --noproxy '*' --fail --show-error --max-time 300 -X POST http://195.121.10.26:8000/stop_profile

# 27：窗口 6 s
curl --noproxy '*' --fail --show-error --max-time 120 -X POST http://195.121.11.27:8000/start_profile
sleep 6
curl --noproxy '*' --fail --show-error --max-time 300 -X POST http://195.121.11.27:8000/stop_profile
```

注意：

- 只发 vLLM 实例端口 `8000`，不要发到 proxy/前端端口；
- start 必须返回 200 再 sleep；stop 超时不要重复发；
- start/stop 返回体均为空（0 B），实际起止时间记录在 `raw/profile_window.log`。

### 4.3 两轮实际时间线

26（容器时钟 UTC，CST = UTC+8）：

| 事件 | 时间（UTC） | 时间（CST） |
|---|---|---|
| 服务 health 200 | 03:48:58 | 11:48:58 |
| 预热请求（`max_tokens=32`） | 03:49 前后 | 11:49 前后 |
| 正式负载开始（T0） | 03:50:24 | 11:50:24 |
| `start_profile` | 03:50:25 | 11:50:25 |
| `stop_profile` | 03:50:31 | 11:50:31 |
| 采集窗口 | 5 s | — |
| 负载结束 | 20/20 请求 200 | 单请求 22.77–28.97 s |

27（容器时钟 UTC，CST = UTC+8）：

| 事件 | 时间（UTC） | 时间（CST） |
|---|---|---|
| MetaService 就绪 | 06:11:11 | 14:11:11 |
| vllm 启动 | 06:11:37 | 14:11:37 |
| 8/8 worker `init bm success` | 06:12:48–06:12:56 | 14:12:48–14:12:56 |
| health 200 / 启动完成 | 约 06:13:00 | 约 14:13:00 |
| 预热请求（`max_tokens=32`） | 06:13 前后，20.92 s | 14:13 前后 |
| 正式负载开始（T0） | 06:14:11 | 14:14:11 |
| `start_profile` | 06:14:12 | 14:14:12 |
| `stop_profile` | 06:14:18 | 14:14:18 |
| 采集窗口 | 6 s | — |
| 负载结束 | 20/20 请求 200 | 单请求 21.3–22.6 s |

窗口都覆盖在正式负载开始后的 prefill/早期 decode 阶段，不是空窗。

## 5. 落盘与完整性检查

采集结束后先等目录大小稳定，再逐个 worker 检查：`*_ascend_pt/` 目录数、`profiler_metadata_*.json`、`ASCEND_PROFILER_OUTPUT/trace_view.json`、`kernel_details.csv` 行数。

```bash
ls <RUN_DIR>/raw/*_ascend_pt/
ls -lh <RUN_DIR>/raw/*_ascend_pt/ASCEND_PROFILER_OUTPUT/trace_view.json
wc -l <RUN_DIR>/raw/*_ascend_pt/ASCEND_PROFILER_OUTPUT/kernel_details.csv
```

| 项 | 26 | 27 |
|---|---|---|
| worker 目录 | 8/8 | 8/8 |
| trace_view.json | 8/8，单 rank 0.98–1.2 G | 8/8，单 rank 0.98–1.2 G |
| kernel_details.csv | 8/8，各 67,236 行 | 8/8，各 71,078 行 |
| 额外 trace | API server `async_llm` 379 KB | — |
| 原始数据总量 | 约 9 G | 约 15 G（README 记录） |

判定：两轮都是 **8/8 完整**，可以正常分析；不存在"只有部分 rank 有数据"的情况。

## 6. 已知告警

26 的 stop 阶段日志里，8 个 worker 都出现：

```text
Incorrect schedule: Stop profiler while current state is RECORD which may result in incomplete parsed data.
```

这是"stop 时 profiler 仍在 RECORD 状态"的告警。本轮 8/8 rank 的 trace 和 kernel 都完整，未观察到解析缺失；但后续采集应尽量保证窗口内负载仍在执行时再 stop，并继续以第 5 节的完整性登记为准。

## 7. 离线解析

daemon 内自动解析不可用（见第 2 节），在相同 CANN/NPU 环境里按 rank 串行解析。直接把本轮 raw 目录传给 [scripts/parse.py](../pool_ci/05_verification_process_and_results/runs/20261207_qwen38_profile_27/files/parse.py)：

```bash
python3 scripts/parse.py <RUN_DIR>/raw
```

脚本会按 rank 顺序逐个调用 `torch_npu.profiler.profiler.analyse`，解析产物写入各目录的 `ASCEND_PROFILER_OUTPUT/`。

- 26：单 rank 44.5–54.2 s，8/8 成功；
- 27：单 rank 48.3–52.8 s，8/8 成功。

不要并发跑大量解析任务；原始目录保留，不要移动或覆盖。

## 8. 结果摘要

26（5 s 窗口，decode 为主）：

- `HcclLaunchAicpuKernel`：约 4,550 次，累计约 4.55 s；
- `hcom_allReduce_AicpuKernel`：累计约 5.01 s；
- 计算类很小：`QuantBatchMatmulV3` 约 47 ms、`MatMulV3` 约 41 ms、`DynamicMxQuant` 约 21 ms、`AddRmsNorm` 约 14 ms。

27（6 s 窗口，decode 为主）：

| Rank | 总时长 | `hcom_allReduce_AicpuKernel` | `HcclLaunchAicpuKernel` |
|---|---|---|---|
| rank0 | 4,794.1 ms | 3,915.71 ms | 619.62 ms |
| rank7 | 9,242.2 ms | 4,946.33 ms | 4,032.39 ms |

- 计算类与 26 基本一致：`QuantBatchMatmulV3` 约 50 ms、`MatMulV3` 约 43 ms、`DynamicMxQuant` 约 22 ms、`AddRmsNorm` 约 15 ms；
- rank7 的 `HcclLaunch` 累计明显高于 rank0，值得结合 `trace_view.json` 看该 rank 的通信排队/调度差异。

热点聚合可以直接用 [scripts/kernel_summary.py](../pool_ci/05_verification_process_and_results/runs/20261207_qwen38_profile_27/files/kernel_summary.py)：

```bash
python3 scripts/kernel_summary.py <RUN_DIR>/raw/<rank>_ascend_pt/ASCEND_PROFILER_OUTPUT/kernel_details.csv
```

解读注意：

- `kernel_details.csv` 是多 stream 累加时长，可以大于墙钟窗口，不能直接当占比或吞吐结论；
- 窗口只有 5–6 s，且以 decode 的 TP8 all-reduce 为主，不代表 prefill 或其他负载；
- profiling 窗口的吞吐不能用于性能判定。

## 9. 复现清单

- [ ] 确认目标机器 / 容器 / 8 卡空闲，端口 8000 可用
- [ ] 每轮使用独立 `torch_profiler_dir` 绝对路径
- [ ] MetaService 独占，`init bm success` 8/8
- [ ] health 200，预热完成，正式负载已开始并记录 T0
- [ ] `start_profile` 返回 200 后再计时，窗口内确有正式请求
- [ ] `stop_profile` 后等落盘，登记 8/8 worker 的 trace/kernel 完整性
- [ ] 按 rank 串行离线解析，保留原始目录
- [ ] README 声明"profiling 数据仅用于定位开销"

两轮采集结束后 profiler 均已停止；26/27 上的服务仍在运行（未采集时 profiler 开销很小），恢复干净环境需另行停服。
