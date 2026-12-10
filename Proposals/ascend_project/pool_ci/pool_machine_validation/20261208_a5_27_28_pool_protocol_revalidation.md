# A5 单机池化协议复验：uboe:device vs PEER2PEER（2026-12-08，27/28）

环境：A5 / Atlas 850，8×Ascend950DT，CANN 9.3.0，镜像
`vllm-ascend:nightly-ci-main-a5-cann9.3.0_20261125184600-20261126-r190`。

目的：确认“单机只能走 PEER2PEER”是否成立，并分别验证：

1. 27 单机 **DSV4.1-Flash DP8 多进程**（8 个独立 `vllm serve`）：`uboe:device` vs `PEER2PEER`；
2. 28 单机 **GLM-5.3-Flash TP8 单进程**（1 个 `vllm serve`）：`PEER2PEER` 写池/读池。

## 一句话结论

- **单机可以用 uboe:device**：27 上 DSV4.1 DP8 用 uboe 写池（86→107 keys）、跨 rank 读命中 2688 tokens；同形态 PEER2PEER 写池为 0、两次请求各 44 s。
- **GLM TP8 单进程用 PEER2PEER 可用**：28 上写池 27 keys、第二次 `kvpool hit tokens=1920`、耗时 4.29 s → 1.40 s，`TRANSFER_FAIL/HixlCSClientConnect/Failed to put` 全 0。
- 适用边界是**进程拓扑**，不是模型或“单机/双机”本身：单进程 TP8 可用 PEER2PEER；多进程 DP8 必须 uboe:device；跨机必须 uboe:device。

---

## 1. 27：DSV4.1 DP8 多进程，uboe vs PEER2PEER

### 1.1 环境与配置

| 项 | 值 |
|---|---|
| 机器 | 27（`195.121.11.27`） |
| 容器 | `dsv41-mc-27`（不映射 rootinfo；`/etc/hccn.conf` + hccn_tool shim） |
| 模型 | `/home/weight/DeepSeek-V4.1-Flash-1017` |
| 并行 | DP8×TP1 / EP8，8 个独立 `vllm serve`（7100–7107），proxy 8200 |
| 池 | `AscendStoreConnector` + `backend=mooncake` + `use_layerwise=false`，master `127.0.0.1:50051` |
| 本地缓存 | `--no-enable-prefix-caching` |
| 探针 | 唯一前缀长 prompt（约 2800 tokens），经 proxy 写一次、读一次 |

### 1.2 uboe:device

`ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["uboe:device"]}'`

| 项 | 结果 |
|---|---|
| 写请求 | 200，0.96 s，prompt 2803 tokens |
| master keys | **86 → 107**（+21 块 = 2688 tokens），allocated 11.4 MB → 14.2 MB |
| 读请求 | 200，0.79 s |
| 跨 rank 读命中 | rank1 `external hits +2688`、`queries +2803` |
| load_keys | 0（layerwise=false 下该指标未增长，判定以 external hits 为准） |

### 1.3 PEER2PEER

`ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.link_priority":"PEER2PEER"}'`

| 项 | 结果 |
|---|---|
| 写请求 | 200，**44.36 s** |
| master keys | **0**（before/after 均为 0，allocated 0） |
| 读请求 | 200，**44.44 s** |
| external hits | **0**（rank dq=2803、dh=0） |
| 结论 | 请求不报错，但池写/池读完全未发生 |

说明：master 在 rank 重启后 key 归零，属“key 绑定生产者实例”的预期行为。

### 1.4 判定

27 单机 DSV4.1 DP8 多进程：**uboe:device 可用，PEER2PEER 不可用**。

---

## 2. 28：GLM-5.3-Flash TP8 单进程，PEER2PEER

### 2.1 环境与配置

| 项 | 值 |
|---|---|
| 机器 | 28（`195.121.12.28`） |
| 容器 | `pd28-norootinfo` |
| 模型 | `/home/weight/GLM-5.3-Flash-w8a8-mxfp8`（权重直接在目录下） |
| 并行 | TP8 单进程，一个 `vllm serve`，端口 8000 |
| 池 | `AscendStoreConnector` + `backend=mooncake` + `use_layerwise=false`，master `127.0.0.1:50051` |
| 本地缓存 | `--no-enable-prefix-caching` |
| 其他 | `--quantization ascend --max-model-len 4096 --gpu-memory-utilization 0.85 --enforce-eager`，`VLLM_WORKER_MULTIPROC_METHOD=spawn` |
| 协议 | `{"comm_resource_config.link_priority":"PEER2PEER"}` |

关键启动参数（完整脚本见行内命令）：

```bash
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.link_priority":"PEER2PEER"}'
export MOONCAKE_MASTER=127.0.0.1:50051
vllm serve /home/weight/GLM-5.3-Flash-w8a8-mxfp8 \
  --host 195.121.12.28 --port 8000 --served-model-name glm \
  --tensor-parallel-size 8 --trust-remote-code \
  --max-model-len 4096 --gpu-memory-utilization 0.85 \
  --quantization ascend --enforce-eager --no-enable-prefix-caching \
  --kv-transfer-config '{"kv_connector":"AscendStoreConnector","kv_role":"kv_both",
    "kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"1","use_layerwise":false}}'
```

### 2.2 结果

| 项 | 结果 |
|---|---|
| PEER2PEER 生效 | `[AscendTE] init adxl ... GlobalResourceConfig: {"comm_resource_config.link_priority":"PEER2PEER"}` |
| 写请求 | 200，**4.29 s**，prompt 2486 tokens |
| master keys | **0 → 27**，allocated 170.6 MB |
| 读请求 | 200，**1.40 s**（约 3×） |
| 池命中 | 日志 `Total tokens 2486, kvpool hit tokens: 1920`（15×128） |
| 传输错误 | `TRANSFER_FAIL=0`、`HixlCSClientConnect=0`、`Failed to put=0` |

指标说明：TP8 单进程下 API `/metrics` 的 `external_prefix_cache_hits_total`、
`ascend_store_load_get_keys_total` 均为 0，**不能**据此判池坏；本次以 `pool_scheduler.py`
的 `kvpool hit tokens` 日志、master keys 和端到端加速为准（与 2026-12-04 N14 矩阵一致）。

### 2.3 与 12-04 N14 对照

| 项 | 12-04 N14（28） | 本次（28） |
|---|---|---|
| 配置 | GLM TP8、mooncake+PEER2PEER、lw=0 | 同左 |
| 写池 | Keys 25 | Keys 27 |
| 加速 | 3.5 s → 1.9 s | 4.29 s → 1.40 s |
| 传输错误 | 0 | 0 |

结论一致：**GLM TP8 单进程 + PEER2PEER 写读通过**；mooncake 默认（不设 PEER2PEER）在 12-04 已记录失败（`TRANSFER_FAIL -800`、`HixlCSClientConnect` 超时）。

---

## 3. 协议适用边界

| 拓扑 | 可用协议 | 依据 |
|---|---|---|
| 单机 + 单进程 TP8（Qwen/GLM） | **PEER2PEER** | 本次 28 GLM；12-04 N14 矩阵 |
| 单机 + 多进程 DP8（DSV4.1） | **uboe:device** | 本次 27；PEER2PEER 写池为 0 |
| 双机 1P1D | **uboe:device**（显式 `protocol_desc`） | 26/27、26/28 验证；PEER2PEER 是框内绕过，跨机不适用 |

PEER2PEER 只改变链路优先级为板内 FM，不改变底层端点类型；跨进程/跨机场景需要 UBoE 端点。

## 4. 现场状态

- 28：GLM 服务与 master 已停止，8000/50052 无监听，HBM 回落约 4.8–5.2 GB/卡。
- 27：**仍停留在 PEER2PEER + DSV4.1 DP8 状态**（8 个 rank 在线、master 0 keys），待恢复为 uboe:device。
- 复验脚本与配置：28 上 `/home/dsv41-pd/glm_peer_1208/`；27 上 `/home/dsv41-pd/mc_single_1208/`。
