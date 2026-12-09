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
├── launch_online_dp.py
├── mooncake.json
├── start_master.sh  start_p.sh  start_d.sh  start_proxy.sh
├── run_dp_template.sh                  # 当前生效模板（由 templates 拷贝）
├── templates/
│   ├── run_dp_template.p.pool.sh       run_dp_template.d.pool.sh
│   └── run_dp_template.p.nopool.sh     run_dp_template.d.nopool.sh
└── health.sh  probe.py  collect_metrics.sh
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
# 开池（S1）
cp /home/dsv41-pd/pd_26_28/templates/run_dp_template.d.pool.sh   /home/dsv41-pd/pd_26_28/run_dp_template.sh  # 26
cp /home/dsv41-pd/pd_26_28/templates/run_dp_template.p.pool.sh   /home/dsv41-pd/pd_26_28/run_dp_template.sh  # 28
# 关池基线（S2）
cp /home/dsv41-pd/pd_26_28/templates/run_dp_template.d.nopool.sh /home/dsv41-pd/pd_26_28/run_dp_template.sh  # 26
cp /home/dsv41-pd/pd_26_28/templates/run_dp_template.p.nopool.sh /home/dsv41-pd/pd_26_28/run_dp_template.sh  # 28
```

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
| proxy 就绪 | `/healthcheck` 返回 8 P + 8 D | `curl -s http://195.121.10.26:8200/healthcheck` |
| 请求可完成 | 经 proxy 的 warmup 请求成功返回 | `probe.py` 的 warmup 阶段 |
| 池生效 | 见 05 的有效性判据 | `probe.py` / `collect_metrics.sh` |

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

字段与判读方法见 05。

## 6. 停止与恢复

使用 03 的 `agent/stop_services.sh`（方括号模式，避免 `pkill` 匹配到自身命令行导致只杀掉第一个进程）：

```bash
# 26：proxy + D + master
cd /home/dsv41-pd/pd_26_28
bash stop_services.sh pd26-norootinfo proxy
bash stop_services.sh pd26-norootinfo d
bash stop_services.sh pd26-norootinfo master
# 28：P
bash stop_services.sh pd28-norootinfo p
```

**清理必须覆盖三类进程名**（2026-12-09 实测）：

```bash
docker exec <容器> pkill -9 -f 'vllm serve'
docker exec <容器> pkill -9 -f 'VLLM::EngineCore'
docker exec <容器> pkill -9 -f 'VLLM::Worker'
```

- `EngineCore` / `Worker` 是 spawn 出来的子进程，进程名被改成 `VLLM::EngineCore_DPx` / `VLLM::Worker_DPx_EPx`，只按 `vllm serve` 清会漏掉，残留进程继续占满 HBM，下一次启动报 `Free memory on device ... less than desired`。
- **不要杀容器 PID1**（`tail -f /dev/null`）：那等于停容器。只清容器内的 vllm 进程。
- 以 `pkill -9` 硬杀 P 后，master 会残留孤儿 key（2026-12-09 为 284 个）：新 P 写入报 `already exists`，D 读取走失效副本约 60 s/次。此时需重停 master 再按 master→D→P→proxy 顺序重启。正常停 P（SIGTERM 走完注销）不会残留。

- 等 20–30 s 让 HBM 释放；`npu-smi info` 的 HBM-Usage 应回落到约 4.8 GB/卡。
- 停止 P 会使 `master_key_count` 归零（池 key 绑定生产者实例）。
- 本轮不修改宿主 rootinfo / hixlep / route.conf，无需恢复这些文件。
- 如需彻底清理：`docker rm -f pd26-norootinfo pd28-norootinfo`（仅在确认无其他用途时执行），并删除 `/home/dsv41-pd/pd_26_28`。
- 当前（2026-12-08 15:45）现场已全部停止，HBM 回落约 5.0–5.2 GB/卡；容器与 `/home/dsv41-pd/pd_26_28` 保留；生效模板为 **pool.nolocal**（开池 + 关本地缓存）。恢复开池需按 3.1 选择模板后再启动。

## 7. 复现限制

- 容器为**已有镜像 + 新建容器**，镜像 tag 固定；若远端镜像被覆盖，需以 02 记录的 commit 复核。
- 权重为机器本地 `DeepSeek-V4.1-Flash-1017`，未记录逐文件哈希；复现时需保证 48 shards 与 `model.safetensors.index.json` 齐全。
- 26/28 的 UBoE 地址随机器固定；换机器必须同步修改 `local_ip`、proxy 地址与 `MOONCAKE_MASTER`。
