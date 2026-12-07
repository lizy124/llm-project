# Qwen3.8 单机 TP8 Profiling 运行记录（27，2026-12-07）

> **本轮为 profiling 采样，不用于正式性能判定。**
> 采集窗口内 profiler 有额外开销，性能结论需另跑不带 profiler 的配对测试。

## 1. 环境身份

| 项 | 值 |
|---|---|
| 机器 | 27（195.121.11.27），A5 / Atlas 850，8×Ascend950DT |
| 容器 | `pd27-norootinfo`（host network） |
| 镜像 | `nightly-ci-main-a5-cann9.3.0_20261125184600-20261126-r190` |
| 模型 | `/home/weight/Qwen3.8-27B-w8a8-mxfp8` |
| 池后端 | memcache `device_uboe`，27 本地独占 MetaService（127.0.0.1:5000/6000/18000） |
| DRAM | 25GB / rank，world_size=256 |

## 2. 启动与采集配置

启动脚本：`files/start_vllm.sh`；MetaService：`files/start_meta.sh`。

```text
--host 195.121.11.27 --port 8000 --tensor-parallel-size 8 --quantization ascend
--max-model-len 4096 --max-num-seqs 8 --gpu-memory-utilization 0.85
--enforce-eager --no-enable-prefix-caching
--kv-transfer-config AscendStoreConnector(backend=memcache, lookup_rpc_port=0, use_layerwise=false)
--profiler-config {"profiler":"torch",
  "torch_profiler_dir":"/home/dsv41-pd/profile_runs/20261207_qwen38_27/raw",
  "torch_profiler_with_stack":true}
```

## 3. 时间线（容器时钟，UTC；本地 CST = UTC+8）

| 事件 | 时间 |
|---|---|
| MetaService 就绪（127.0.0.1:5000/6000/18000） | 06:11:11 |
| vllm 启动 | 06:11:37 |
| health 200 / `Application startup complete` | 约 06:13:00 |
| 8/8 worker `init bm success`（rank 0–7） | 06:12:48–06:12:56 |
| 预热请求（max_tokens=32） | 06:13:xx，HTTP 200，20.92s |
| 正式负载启动（T0） | 06:14:11 |
| start_profile | 06:14:12，HTTP 200 |
| stop_profile | 06:14:18，HTTP 200 |
| 采集窗口 | 6 s |
| 负载结束 | 20/20 请求全部 200，`LOAD_DONE` |

负载：`files/client.py`，4 并发 × 20 请求，`max_tokens=256`，`temperature=0`；本轮请求耗时约 21.3–22.6 s。

## 4. 采集完整性

| Rank | trace_view.json | kernel_details.csv | 结论 |
|---|---|---|---|
| TP0–TP7 | 8/8 存在 | 8/8 存在，各 71078 行 | ✅ |

- 原始目录（27 容器内）：`/home/dsv41-pd/profile_runs/20261207_qwen38_27/raw/rank*_ascend_pt/`
- 解析产物：各 rank `ASCEND_PROFILER_OUTPUT/`（`trace_view.json`、`kernel_details.csv` 等）
- 总大小约 15G；已用 `files/parse.py` 离线解析，8/8 成功（单 rank 48.3–52.8 s）。

## 5. 热点摘要（粗粒度）

`files/kernel_summary_rank0.txt` / `kernel_summary_rank7.txt`：

- **rank0**：TOTAL 4794.1 ms；`hcom_allReduce_AicpuKernel` 3915.71 ms、`HcclLaunchAicpuKernel` 619.62 ms；计算类 `QuantBatchMatmulV3` 49.88 ms、`MatMulV3` 43.29 ms、`DynamicMxQuant` 21.64 ms、`AddRmsNorm` 14.6 ms。
- **rank7**：TOTAL 9242.2 ms；`hcom_allReduce_AicpuKernel` 4946.33 ms、`HcclLaunchAicpuKernel` 4032.39 ms；计算类数值与 rank0 基本一致。

采集窗口以 decode 阶段 TP8 all-reduce 为主，计算算子占比很小；rank7 的 `HcclLaunch` 累计明显高于 rank0，建议结合 `trace_view.json` 看该 rank 的通信排队/调度差异。`kernel_details` 为多 stream 累加时长，可大于墙钟窗口，不能直接当占比或吞吐结论。

## 6. 数据位置

远端（27 容器内，约 15G）：

```text
/home/dsv41-pd/profile_runs/20261207_qwen38_27/
├── raw/rank0_*_ascend_pt/ ... rank7_*_ascend_pt/
│   ├── profiler_metadata.json
│   └── ASCEND_PROFILER_OUTPUT/{trace_view.json,kernel_details.csv}
├── raw/start_profile.json / stop_profile.json
├── logs/{meta.log,service.log,service_tail.log,load.log,profile_window.log,parse.log}
├── conf/{meta.conf,mmc-local.conf}
└── files/{start_meta.sh,start_vllm.sh,client.py,sample.sh,parse.py,kernel_summary.py}
```

本地归档（本目录）：`raw/` 下窗口/负载/解析/服务尾部日志；`files/` 下脚本与 rank0/rank7 热点摘要。

## 7. 限制

- 单次 6 s 窗口，负载为 4 并发短 prompt + 256 output tokens，以 decode 为主；
- 开启 `with_modules` 有额外开销；
- trace 体积大（8 rank 合计约 15G），建议用 Perfetto 打开，或按 `kernel_details.csv` 排序分析；
- 服务当前仍在 27 上运行（profiling 已停止、未激活），如需释放 8 卡需另行停服。
