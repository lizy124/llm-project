# 03 验证脚本

宿主统一安装目录：`/home/dsv41-pd/pd_26_28`（26、28 同名同结构）。脚本按“人的入口 / agent 编排”分开。

## 1. 索引

| 路径 | 用途 | 运行位置 | 输入/配置 | 输出 | 状态 |
|---|---|---|---|---|---|
| [config/mooncake.json](config/mooncake.json) | mooncake 客户端配置（master 指向 26:30050） | 26、28 容器内 | — | — | 已实际运行 |
| [launch/start_master.sh](launch/start_master.sh) | 启动 mooncake master（30050 / 30052） | 26 容器内 | — | `master.log` | 已实际运行 |
| [launch/start_p.sh](launch/start_p.sh) | 28 上拉起 8 个 DP prefill 引擎 | 28 容器内 | `run_dp_template.sh` | `launcher_p.log` | 已实际运行 |
| [launch/start_d.sh](launch/start_d.sh) | 26 上拉起 8 个 DP decode 引擎 | 26 容器内 | `run_dp_template.sh` | `launcher_d.log` | 已实际运行 |
| [launch/run_dp_template.p.pool.sh](launch/run_dp_template.p.pool.sh) | P 模板：PD 直传 + mooncake 池 | 28 容器内（由 launcher 调用） | 参数见文件头 | vLLM 服务 7100–7107 | 已实际运行 |
| [launch/run_dp_template.d.pool.sh](launch/run_dp_template.d.pool.sh) | D 模板：PD 直传 + mooncake 池 | 26 容器内 | 同上 | 同上 | 已实际运行 |
| [launch/run_dp_template.p.nopool.sh](launch/run_dp_template.p.nopool.sh) | P 基线模板：仅 PD 直传（关池） | 28 容器内 | 同上 | 同上 | 已实际运行 |
| [launch/run_dp_template.d.nopool.sh](launch/run_dp_template.d.nopool.sh) | D 基线模板：仅 PD 直传（关池） | 26 容器内 | 同上 | 同上 | 已实际运行 |
| [launch/run_dp_template.p.pool.nolocal.sh](launch/run_dp_template.p.pool.nolocal.sh) | P：开池 + 关本地 prefix cache（A 腿） | 28 容器内 | 同上 | 同上 | 已实际运行 |
| [launch/run_dp_template.d.pool.nolocal.sh](launch/run_dp_template.d.pool.nolocal.sh) | D：开池 + 关本地 prefix cache（A 腿） | 26 容器内 | 同上 | 同上 | 已实际运行 |
| [launch/run_dp_template.p.nopool.nolocal.sh](launch/run_dp_template.p.nopool.nolocal.sh) | P：关池 + 关本地缓存（备用） | 28 容器内 | 同上 | 同上 | 已编写（未运行） |
| [launch/run_dp_template.d.nopool.nolocal.sh](launch/run_dp_template.d.nopool.nolocal.sh) | D：关池 + 关本地缓存（备用） | 26 容器内 | 同上 | 同上 | 已编写（未运行） |
| [launch/start_proxy.sh](launch/start_proxy.sh) | PD 负载均衡 proxy（8200，8 P@28 + 8 D@26） | 26 容器内 | — | `proxy.log` | 已实际运行 |
| [tests/health.sh](tests/health.sh) | 16 端点 + proxy + master 健康检查 | 26 宿主 | — | 标准输出 | 已实际运行 |
| [tests/probe.py](tests/probe.py) | 冷 rank 池命中探针（含指标前后快照） | 26 宿主（python3 stdlib） | proxy 地址、prompt 长度 | JSON | 已实际运行（v2） |
| [tests/perf_64k_32x16.py](tests/perf_64k_32x16.py) | 64K/32K 单前缀性能 A/B 客户端（32 条 / 并发 16，可等池 key 提交） | 26 容器内 | proxy 地址、tokenizer、prompt 长度 | JSON | 已实际运行 |
| [tests/collect_metrics.sh](tests/collect_metrics.sh) | 抓取 P/D/master 指标快照 | 26 宿主 | 输出路径 | 文本 | 已实际运行 |
| [agent/deploy_container.sh](agent/deploy_container.sh) | 创建 no-rootinfo 容器 | 26、28 宿主 | 容器名 | 容器 | 已实际运行 |
| [agent/stop_services.sh](agent/stop_services.sh) | 停止服务（方括号模式避免 pkill 自匹配） | 26、28 宿主 | 容器名、角色 | — | 已实际运行 |

## 2. 场景切换

启动器固定调用 `/home/dsv41-pd/pd_26_28/run_dp_template.sh`。切换场景只需替换该文件：

```bash
# 开池
cp templates/run_dp_template.p.pool.sh   run_dp_template.sh   # 在 28
cp templates/run_dp_template.d.pool.sh   run_dp_template.sh   # 在 26
# 关池基线
cp templates/run_dp_template.p.nopool.sh run_dp_template.sh   # 在 28
cp templates/run_dp_template.d.nopool.sh run_dp_template.sh   # 在 26
```

## 3. 关键配置说明

- 两腿共同：DP8 / TP1 / EP8、`--max-model-len 1048576`、`--block-size 128`、`--quantization deepseek_v4_fp8`、
  `--enable-prefix-caching`、`--speculative-config dspark`、`ASCEND_GLOBAL_RESOURCE_CONFIG=uboe:device`。
- P 腿：`--max-num-batched-tokens 5120 --max-num-seqs 16 --gpu-memory-utilization 0.90 --swa-bounded-replay --enforce-eager`，`HCCL_BUFFSIZE=1024`。
- D 腿：`--max-num-batched-tokens 1024 --max-num-seqs 64 --gpu-memory-utilization 0.92 --no-swa-bounded-replay`，`HCCL_BUFFSIZE=1600`，`cudagraph_mode=FULL_DECODE_ONLY`。
- 与 12-04 记录的唯一有意差异：本轮 P 由 27 换成 28，`local_ip` / proxy 地址 / `MOONCAKE_MASTER` 相应调整。
- 26 上遗留的 `run_dp_template.sh` 含 `--no-enable-prefix-caching` 与 `VLLM_SERVER_DEV_MODE=1`，与本轮记录的 12-04 口径不同，本轮不采用。

## 4. 版本记录

| 版本 | 差异 | 使用运行 |
|---|---|---|
| probe.py v1 | filler 同步等待完成后再 sleep 0.8 s，热 rank 已空闲，probe 落回热 rank | run_01 |
| probe.py v2 | filler 改为后台线程，0.8 s 后发 probe；输出 `served_p_ports` 与 `cold_rank_valid` | run_02、run_03、S2 |

v1 已被 v2 取代，不再保留第二份入口；run_01 的 v1 行为已在 05 与运行记录中说明。
