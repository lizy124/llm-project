# 04 环境与操作

按顺序执行即可从零复现。所有命令标注运行位置（宿主 / 容器）。

## 1. 环境身份与起点

| 项 | 26 | 28 |
|---|---|---|
| 管理 IP | `195.121.10.26` | `195.121.12.28` |
| 角色 | D（decode） | P（prefill） |
| 网卡 | `enp161s0f0` | `enp161s0f0` |
| 内存 | 2261 GB | 2261 GB |
| `/home` 可用 | 1.6 TB（2026-12-08） | 912 GB（2026-12-08） |
| NPU | 8×Ascend950DT，空闲（HBM < 5 GB/卡） | 同左 |
| 容器 | `pd26-norootinfo`（本轮新建） | `pd28-norootinfo`（本轮新建） |
| 权重 | `/home/weight/DeepSeek-V4.1-Flash-1017`（48 shards） | 同左 |
| 镜像 | `swr.cn-north-12.myhuaweicloud.com/base_image/ascend-ci/vllm-ascend:nightly-ci-main-a5-cann9.3.0_20261125184600-20261126-r190` | 同左 |
| UBoE 地址 | 20.0.236.101–104 / 20.0.238.101–104 | 20.0.236.121–124 / 20.0.238.121–124 |
| 容器内 hccn_tool | `/root/pd1p1d/hccn_tool_shim` → `/usr/local/Ascend/driver/tools/hccn_tool` | 同左 |

- 两台宿主机 `firewalld` 未启用；26↔28 管理网 ping 正常（0.1 ms）。
- 容器**不映射** rootinfo / hixlep / route.conf；`MOONCAKE_MASTER=195.121.10.26:30050`。
- 宿主机脚本目录统一为 `/home/dsv41-pd/pd_26_28`。

## 2. 环境准备

### 2.1 确认镜像（26、28 宿主）

```bash
docker images | grep nightly-ci-main-a5-cann9.3.0_20261125184600-20261126-r190
```

### 2.2 创建容器

```bash
# 26 宿主
bash deploy_container.sh pd26-norootinfo
# 28 宿主
bash deploy_container.sh pd28-norootinfo
```

脚本见 03 `agent/deploy_container.sh`。执行后会打印 shim 的 `ipaddr:` / `netmask:`，非空即挂载正确。

### 2.3 安装任务脚本（26、28 宿主，各一次）

```bash
mkdir -p /home/dsv41-pd/pd_26_28/templates
cp /home/dsv41-pd/launch_online_dp.py /home/dsv41-pd/pd_26_28/
# 从任务目录拷贝：config/mooncake.json、launch/*.sh、tests/
chmod +x /home/dsv41-pd/pd_26_28/*.sh
```

最终目录：

```text
/home/dsv41-pd/pd_26_28/
├── launch_online_dp.py  mooncake.json
├── start_master.sh  start_d.sh  start_p.sh  start_proxy.sh
├── run_dp_template.sh                  # 当前生效模板（由 templates 拷贝）
├── templates/
│   ├── run_dp_template.{p,d}.pool.nolocal.sh   # A 腿：开池 + 关本地缓存
│   ├── run_dp_template.{p,d}.pool.sh           # 开池 + 本地缓存
│   └── run_dp_template.{p,d}.nopool.sh         # B 腿：关池 + 开本地缓存
├── health.sh  collect_metrics.sh  probe.py  perf_64k_32x16.py
└── runs/                                       # 每次运行的 raw 证据
```

### 2.4 资源检查

```bash
npu-smi info | grep -E '^\| [0-7] '          # HBM 应接近 0
ss -lntp | grep -E ':(710[0-7]|8200|12321|26010|27010|30050|30052)\b'   # 应为空
df -h /home                                   # 权重与日志空间
```

## 3. 配置与启动

顺序：**master → D（26）→ P（28）→ proxy（26）**。

### 3.1 选择场景模板

```bash
# A 腿（开池 + 关本地缓存，N5 口径）
cp /home/dsv41-pd/pd_26_28/templates/run_dp_template.d.pool.nolocal.sh /home/dsv41-pd/pd_26_28/run_dp_template.sh  # 26
cp /home/dsv41-pd/pd_26_28/templates/run_dp_template.p.pool.nolocal.sh /home/dsv41-pd/pd_26_28/run_dp_template.sh  # 28
# B 腿（关池 + 开本地缓存）
cp /home/dsv41-pd/pd_26_28/templates/run_dp_template.d.nopool.sh /home/dsv41-pd/pd_26_28/run_dp_template.sh  # 26
cp /home/dsv41-pd/pd_26_28/templates/run_dp_template.p.nopool.sh /home/dsv41-pd/pd_26_28/run_dp_template.sh  # 28
# 开池 + 本地缓存（只用于探针，不用于 A/B）
cp /home/dsv41-pd/pd_26_28/templates/run_dp_template.d.pool.sh   /home/dsv41-pd/pd_26_28/run_dp_template.sh  # 26
cp /home/dsv41-pd/pd_26_28/templates/run_dp_template.p.pool.sh   /home/dsv41-pd/pd_26_28/run_dp_template.sh  # 28
```

换模板后必须重启 D/P 才生效。

### 3.2 启动 master（26 宿主）

```bash
docker exec -d pd26-norootinfo bash -lc 'cd /home/dsv41-pd/pd_26_28 && nohup bash start_master.sh > master.log 2>&1'
```

### 3.3 启动 D（26 宿主）

```bash
docker exec -d pd26-norootinfo bash -lc 'cd /home/dsv41-pd/pd_26_28 && nohup bash start_d.sh > launcher_d.log 2>&1'
```

### 3.4 启动 P（28 宿主）

```bash
docker exec -d pd28-norootinfo bash -lc 'cd /home/dsv41-pd/pd_26_28 && nohup bash start_p.sh > launcher_p.log 2>&1'
```

### 3.5 启动 proxy（26 宿主，等 16 端点 200 之后）

```bash
docker exec -d pd26-norootinfo bash -lc 'cd /home/dsv41-pd/pd_26_28 && nohup bash start_proxy.sh > proxy.log 2>&1'
```

## 4. 就绪与场景有效性

分三层检查，不能只看 health：

| 检查 | 判据 | 命令 |
|---|---|---|
| 服务可访问 | 16/16 `health=200`，`P=8/8 D=8/8` | `bash health.sh` |
| master 就绪 | `master_key_count` 可读，`active_clients=16` | `curl -s http://127.0.0.1:30052/metrics \| grep '^master_'` |
| proxy 就绪 | `/healthcheck` 返回 8 P + 8 D | `curl -s http://195.121.10.26:8200/healthcheck` |
| 请求可完成 | 经 proxy 的 warmup 请求成功返回 | `probe.py` 的 warmup 阶段 |
| 池生效 | 见 05 的有效性判据 | `probe.py` / `collect_metrics.sh` |

- **最容易漏的是 proxy**：重启流程只启 master/D/P 时，8200 没有监听，所有请求立即 `connection refused`，容易被误判成 P 故障。冒烟报连接拒绝时先查 proxy。
- 池场景还要确认 `master_key_count` 是否与预期一致：为 0 说明 P 没写入或残留 key 已被清空；长期停在旧值（如 284）说明有孤儿 key（见 6.2）。

启动日志观察点：

```bash
docker exec pd26-norootinfo bash -lc 'tail -50 /home/dsv41-pd/pd_26_28/launcher_d.log'
docker exec pd28-norootinfo bash -lc 'tail -50 /home/dsv41-pd/pd_26_28/launcher_p.log'
docker exec pd26-norootinfo bash -lc 'tail -20 /home/dsv41-pd/pd_26_28/master.log'
```

## 5. 测试入口

```bash
# 在 26 宿主，先记录端口与指标基线
bash /home/dsv41-pd/pd_26_28/health.sh            > <run>/raw/health.txt
bash /home/dsv41-pd/pd_26_28/collect_metrics.sh <run>/raw/metrics_pre.txt

# 冷 rank 池命中探针（probe 文本在 S1/S2 中保持一致）
python3 /home/dsv41-pd/pd_26_28/probe.py --out <run>/raw/probe.json

# 结束后再抓一次
bash /home/dsv41-pd/pd_26_28/collect_metrics.sh <run>/raw/metrics_post.txt
```

32K A/B 性能采样（容器内执行，需要 transformers；参数与 05 的 N5 口径一致）：

```bash
docker exec pd26-norootinfo python3 /home/dsv41-pd/pd_26_28/perf_64k_32x16.py \
  --base-url http://195.121.10.26:8200 \
  --tokenizer-path /home/weight/DeepSeek-V4.1-Flash-1017 \
  --total-tokens 36408 --shared-tokens 32768 \
  --requests 32 --concurrency 16 --seed-concurrency 16 \
  --warmup-rounds 2 --warmup-requests 2 --settle 1 \
  --wait-pool-keys-min 256 --wait-pool-keys-timeout 900 \
  --out <run>/raw/perf.json
```

- A 腿（开池）用 `--wait-pool-keys-min 256`；B 腿（关池）改为 `--wait-pool-keys-min 0`。
- 冷池首轮 wave1 可能到 ~100 s（首次全量拉 KV），这是正常冷启动成本；A/B 结论用热池复跑那一轮。
- **A 腿首轮建议 `--seed-concurrency 8`**：16 并发 × 284 block 的大块池读写会让 P worker 偶发段错误（`exit -11`）；seed 只负责灌池，计时阶段仍保持 32 条 × 并发 16。

字段与判读方法见 05。

## 6. 停止与故障恢复

### 6.1 正常停止

优先用 03 的 `agent/stop_services.sh`（方括号模式，避免 `pkill` 匹配到自身命令行导致只杀掉第一个进程）：

```bash
# 26：proxy + D + master
cd /home/dsv41-pd/pd_26_28
bash stop_services.sh pd26-norootinfo proxy
bash stop_services.sh pd26-norootinfo d
bash stop_services.sh pd26-norootinfo master
# 28：P
bash stop_services.sh pd28-norootinfo p
```

再用 6.2 的三条 `pkill` 补一刀，确认没有残留。等 20–30 s，`npu-smi info` 的 HBM-Usage 应回落到约 4.8 GB/卡。
停止 P 会使 `master_key_count` 归零（池 key 绑定生产者实例）。

### 6.2 故障态判定与恢复（2026-12-09 实测，重点）

**出现以下任一信号，直接走本流程，不要反复重试**：

| 信号 | 含义 |
|---|---|
| `health` 不是 16/16，某 P 端口 000 | 该 rank 引擎已死 |
| 每请求约 60 s、`-800 TRANSFER_FAIL`、`Transfer timeout`、`EE1002`、`EngineDead` | 池读走了失效副本 |
| `master_key_count` 长期停在旧值、`put_start_object_already_exists > 0` | master 有孤儿 key |
| 日志反复 `No available shared memory broadcast block found in 60 seconds` | 上一代 EngineCore 卡死 |
| `VllmWorker-0 died unexpectedly (exit code: -11)` | P worker 段错误（16 并发大块池读写时出现） |
| 重启 P 报 `Free memory on device ... less than desired` | 残留 Worker 还占着 HBM |

**恢复步骤（严格按序）**：

```bash
# 1) 彻底清理：三类进程名都要清，否则漏掉的 EngineCore/Worker 继续占满 HBM
docker exec <容器> pkill -9 -f 'vllm serve'
docker exec <容器> pkill -9 -f 'VLLM::EngineCore'
docker exec <容器> pkill -9 -f 'VLLM::Worker'
docker exec <容器> pkill -9 -f launch_online_dp
docker exec <容器> pkill -9 -f mooncake_master      # 仅 master 所在容器

# 2) 等 20–30 s，确认 HBM 回落到 ~4.8 GB/卡、无监听端口

# 3) 起 master（26），确认 key_count=0、metrics=200
curl -s http://127.0.0.1:30052/metrics | grep -E '^master_(key_count|active_clients)'

# 4) 起 D（26），等 8/8
# 5) 起 P（28），等 8/8
# 6) 起 proxy（26），确认 healthcheck = 8 P + 8 D
curl -s http://195.121.10.26:8200/healthcheck
```

**为什么必须这样**（今天的三个真实坑）：

1. `EngineCore` / `Worker` 是 spawn 出来的子进程，进程名被改成 `VLLM::EngineCore_DPx` / `VLLM::Worker_DPx_EPx`，只按 `vllm serve` 清会漏掉；残留进程继续占满 HBM，下一次启动必然报 `Free memory ... less than desired`。
2. `pkill -9` 硬杀 P 后，master 会残留孤儿 key（今天 284 个）：新 P 写入报 `already exists`，D 读取走失效副本约 60 s/次。必须重启 master 清 key。正常停 P（SIGTERM 走完注销）不会残留。
3. 重启流程容易漏 proxy：8200 没监听时所有请求立即 `connection refused`，别误判成 P 不写池。

**注意**：
- **不要杀容器 PID1**（`tail -f /dev/null`），那等于停容器；只清容器内的 vllm 进程。
- 冷池重启后的第一轮 A 腿 wave1 可能 ~100 s（首次全量拉 KV），属正常冷启动成本；A/B 结论用紧接着的热池复跑轮。
- 遇到 P worker 段错误（`exit -11`）按 6.2 全量清理；A 腿改用 `--seed-concurrency 8` 重跑，计时 16 并发不变，2026-12-09 实测可稳定通过。
- 本案不改宿主 rootinfo / hixlep / route.conf，无需恢复这些文件。
- 如需彻底清理：`docker rm -f pd26-norootinfo pd28-norootinfo`（仅在确认无其他用途时执行），并删除 `/home/dsv41-pd/pd_26_28`。

### 6.3 现场状态（2026-12-09 17:50）

- 26/28 上的 master、D、P、proxy 均在运行；生效模板为 `run_dp_template.{p,d}.nopool.sh`（B 腿口径）。
- 容器 `pd26-norootinfo` / `pd28-norootinfo` 与 `/home/dsv41-pd/pd_26_28` 保留；模板已同时放在根目录和 `templates/`。
- master `key_count` 仍为 704（A 腿遗留，B 不写池）；恢复 A 腿前先重启 master 清 key。
- 2026-12-08 15:45 与 2026-12-09 13:55 的停机记录保留在 05 §7。
- 需要停机按 6.1 执行；残留 `Z` 僵尸进程不占 HBM、不监听端口，属已知限制。

## 7. 复现限制

- 容器为**已有镜像 + 新建容器**，镜像 tag 固定；若远端镜像被覆盖，需以 02 记录的 commit 复核。
- 权重为机器本地 `DeepSeek-V4.1-Flash-1017`，未记录逐文件哈希；复现时需保证 48 shards 与 `model.safetensors.index.json` 齐全。
- 26/28 的 UBoE 地址随机器固定；换机器必须同步修改 `local_ip`、proxy 地址与 `MOONCAKE_MASTER`。
