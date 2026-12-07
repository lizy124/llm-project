# Qwen3.8 单机 TP8 Profiling 运行记录（2026-12-07）

> **本轮为 profiling 采样，不用于正式性能判定。**
> 采集窗口吞吐受 profiler 开销与请求阶段影响，性能结论需另跑不带 profiler 的配对测试。

## 1. 环境身份

| 项 | 值 |
|---|---|
| 机器 | 26（195.121.10.26），A5 / Atlas 850，8×Ascend950DT |
| 容器 | `pd26-norootinfo` |
| 镜像 | `swr.cn-north-12.myhuaweicloud.com/base_image/ascend-ci/vllm-ascend:nightly-ci-main-a5-cann9.3.0_20261125184600-20261126-r190` |
| 镜像 digest | `sha256:275418c888e9c9747ad21380f08a2c07f3bc60d6d6d74bbcbdb56f4726fe0751` |
| vllm | 0.34.0+empty |
| vllm_ascend | 0.19.1rc2.dev4034+gca2ba6904（源码安装，`/vllm-workspace/vllm-ascend`） |
| torch | 2.10.0+cpu |
| torch_npu | 2.10.0.post7 |
| CANN / 驱动 | CANN 9.3.0 / npu-smi 25.6.rc3.1 |
| 模型 | `/home/weight/Qwen3.8-27B-w8a8-mxfp8` |
| 池后端 | memcache `device_uboe`，独占 MetaService（26:5000/6000/18000） |

## 2. Profiler wrapper 核对

源码：`/vllm-workspace/vllm-ascend/vllm_ascend/profiler/torch_npu_profiler.py`

- `with_stack=False`，`torch_profiler_with_stack` 实际映射到 `with_modules=...`（不是完整调用栈）；
- 源码中没有 `analyse_flag=False`，但 daemon 进程内不允许解析，stop 时日志明确报：
  `The profiling data cannot be parsed during the daemon process ... use an offline parsing interface`
  → 本轮按指南 §7 手动离线解析。

## 3. 启动与采集配置

启动脚本：`files/qwen_profile_1207.sh`（sha256 `aa975a3d1e9f28531a700f5c1132d5a32edabcba90734d6c0fa0409403660077`）

关键参数：

```text
--port 8000 --tensor-parallel-size 8 --quantization ascend
--max-model-len 4096 --max-num-seqs 8 --gpu-memory-utilization 0.85
--kv-transfer-config AscendStoreConnector(backend=memcache, lookup_rpc_port=0, use_layerwise=false)
--profiler-config {"profiler":"torch",
  "torch_profiler_dir":"/home/dsv41-pd/profile_runs/20261207_qwen38/raw",
  "torch_profiler_with_stack":true}
```

## 4. 时间线（容器时钟，UTC；本地为 CST = UTC+8）

| 事件 | 时间 |
|---|---|
| 服务 health 200 就绪 | 03:48:58（本地 11:48:58） |
| 预热请求（1 次，max_tokens=32） | 03:49 前后，HTTP 200 |
| 正式负载启动（T0） | 03:50:24（本地 11:50:24） |
| start_profile | 03:50:25，HTTP 200 |
| stop_profile | 03:50:31，HTTP 200 |
| 采集窗口 | 5 s（03:50:25–03:50:31） |
| 负载结束 | 20/20 请求全部 200，`LOAD_DONE` |

采集窗口内服务日志显示 `Running: 4 reqs`，4 个并发请求确实在执行；第一批请求在窗口结束后约 22.8 s 才完成，说明窗口覆盖的是 prefill/早期 decode 阶段。

## 5. 负载构成

- `files/client.py`：4 并发 × 20 请求，`max_tokens=256`，`temperature=0`；
- 全部 HTTP 200，单请求耗时 22.77–28.97 s；
- 采集窗口位于第 1 波请求执行期间（请求完成时间 03:50:53 之后）。

## 6. 采集返回

- `start_profile` / `stop_profile` 均 HTTP 200；返回体为空（0 B，见 `raw/start_profile.json`、`raw/stop_profile.json`）；
- 实际起止时间记录在 `raw/profile_window.log`。

## 7. 完整性登记（TP8 → 预期 8 个 worker）

| Rank | trace_view.json | kernel_details.csv | 结论 |
|---|---|---|---|
| TP0 | 1.2 G | 67236 行 | ✅ |
| TP1 | 1.1 G | 67236 行 | ✅ |
| TP2 | 1.1 G | 67236 行 | ✅ |
| TP3 | 1.1 G | 67236 行 | ✅ |
| TP4 | 1.2 G | 67236 行 | ✅ |
| TP5 | 1.1 G | 67236 行 | ✅ |
| TP6 | 977 M | 67236 行 | ✅ |
| TP7 | 1.2 G | 67236 行 | ✅ |

额外：API server 自身有一条 `195.121.10.26_454557.async_llm.*.trace.json.gz`（379 KB）。
**8/8 worker 全部有 trace 且 kernel 非空，本轮完整。**

## 8. 解析

- daemon 内自动解析失败（预期行为，见 §2）；
- 使用 `files/parse.py` 对 8 个 `*_ascend_pt` 目录串行离线解析，单 rank 44.5–54.2 s，全部成功；
- 原始目录保留，解析结果写入各 rank 的 `ASCEND_PROFILER_OUTPUT/`。

## 9. 热点摘要（粗略，仅用于定位开销）

rank0 与 rank7 的 `kernel_details.csv` 聚合结果见 `files/kernel_summary_rank0_rank7.txt`，两份高度一致：

- `HcclLaunchAicpuKernel`：约 4550 次，累计约 4.55 s（窗口内）；
- `hcom_allReduce_AicpuKernel`：累计约 5.01 s；
- 计算类：`QuantBatchMatmulV3` 约 47 ms、`MatMulV3` 约 41 ms、`DynamicMxQuant` 约 21 ms、`AddRmsNorm` 约 14 ms；
- 采集窗口以 decode 阶段 TP8 all-reduce 为主，计算算子占比很小。

> 注意：kernel_details 是所有 stream 的累加时长，可大于 5 s 墙钟窗口，不能直接当占比或吞吐结论。

## 10. 数据位置

远端（26 容器内，约 15 G）：

```text
/home/dsv41-pd/profile_runs/20261207_qwen38/
├── raw/rank0_454689_20261207035025070_ascend_pt/ ... rank7_..._ascend_pt/
│   ├── profiler_metadata.json
│   └── ASCEND_PROFILER_OUTPUT/{trace_view.json,kernel_details.csv}
├── raw/start_profile.json / stop_profile.json
└── logs/{service.log,load.log,profile_window.log}
```

本地归档（本目录）：

- `raw/profile_window.log`、`raw/load.log`、`raw/service_tail.log`、`raw/start_profile.json`、`raw/stop_profile.json`
- `files/qwen_profile_1207.sh`、`files/sample.sh`、`files/client.py`、`files/parse.py`、`files/kernel_summary.py`、`files/kernel_summary_rank0_rank7.txt`

## 11. 限制

- 单次 5 s 窗口，负载为 4 并发短 prompt + 256 output tokens，以 decode 为主，不代表其他负载形态；
- 开启 `with_modules` 有额外开销；
- trace 体积大（单 rank 约 1.1–1.2 G），建议用 Perfetto 打开，或用 `kernel_details.csv` 排序分析；
- 服务当前仍在运行（带 profiler 配置，未采集时开销很小），如需恢复干净环境需另行停服。
