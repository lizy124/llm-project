# 27 单机 DSV4.1-Flash + mooncake 池化验证（2026-12-08）

> **结论：成功。** 单机 DP8×TP1/EP8 + DSpark5 + mooncake layerwise，写池 17 个 block，同一 prompt 二次请求池命中 2176 tokens，8 个 rank `TRANSFER_FAIL=0`。
>
> 三条决定成败的前提，先记住：
> 1. 容器**不映射** rootinfo / hixlep / route.conf；
> 2. 容器内用只读 `hccn_tool` shim；
> 3. 协议用 `protocol_desc=["uboe:device"]`，**不是** `PEER2PEER`。

---

## 1. 结论与关键数字

| 项 | 结果 |
|---|---|
| 服务 | 8/8 rank health 200，proxy 8200 轮转正常 |
| 池客户端 | mooncake master `active_clients=8` |
| 写池 | `master_key_count` 0 → **17**，`allocated_bytes` **2,258,688** |
| 池读 | rank2 `kvpool hit tokens: 2176`（17×128），`external_prefix_cache_hits_total` 0 → **2176** |
| 传输错误 | 8 个 rank `TRANSFER_FAIL` / `Range write failed` 全部 **0** |
| 多前缀/并发 | 8 个前缀全部命中；并发 8 读 wall **1.30 s**，单请求 1.04–1.30 s |
| 耗时 | 首次写 25–26 s；池命中 1.04–1.30 s（约 20×）；见 6.3 |

17 = 2238 prompt tokens 里的完整 128-token block 数；2176 = 17×128，读命中与写池块数严格对齐。

---

## 2. 环境与拓扑

| 项 | 值 |
|---|---|
| 机器 | 27（`195.121.11.27`），8×Ascend950DT，CANN 9.3.0 |
| 容器 | `dsv41-mc-27`，镜像 `nightly-ci-main-a5-cann9.3.0_20261125184600-20261126-r190` |
| 模型 | `/home/weight/DeepSeek-V4.1-Flash-1017`（476 GB / 48 shards） |
| 并行 | DP8 × TP1，EP8，DSpark 5 tokens |
| 池后端 | `AscendStoreConnector` + `backend=mooncake` + `use_layerwise=true` |
| mooncake | 镜像自带 `mooncake-transfer-engine-npu 0.3.14.post1`，master 50051 / metrics 50052 |
| vLLM | 0.34.0 + vllm_ascend 0.19.1rc2.dev4034+gca2ba6904（镜像内源码） |
| 运行目录 | `/home/dsv41-pd/mc_single_1208/`（`raw` 同级的 `logs/` 存 8 个 rank 日志） |

拓扑：

```text
            probe.py / 外部请求
                    |
              proxy 8200（轮转）
       /     /     |     |     \     \
    7100  7101  7102 ... 7106  7107   （8 个 DP rank，各自 --data-parallel-size 8 --local 1）
                    |
        AscendStoreConnector（mooncake, layerwise）
                    |
        mooncake master 127.0.0.1:50051（容器内）
```

---

## 3. 最终生效配置（可直接复现）

### 3.1 容器启动

关键点：不挂 rootinfo；挂 `/etc/hccn.conf`；shim 只读覆盖 `hccn_tool`。

```bash
docker run -d --name dsv41-mc-27 --privileged --network host --ipc host \
  --shm-size 100G --ulimit memlock=-1 \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/sbin:/usr/local/sbin \
  -v /var/log/npu:/usr/slog \
  -v /mnt:/mnt \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/bin/urma_admin:/usr/bin/urma_admin \
  -v /tmp:/tmp -v /home:/home -v /data:/data \
  -v /etc/hccn.conf:/etc/hccn.conf \
  -v /root/pd1p1d/hccn_tool_shim:/usr/local/Ascend/driver/tools/hccn_tool:ro \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware \
  swr.cn-north-12.myhuaweicloud.com/base_image/ascend-ci/vllm-ascend:nightly-ci-main-a5-cann9.3.0_20261125184600-20261126-r190 \
  tail -f /dev/null
```

验证 shim：

```bash
docker exec dsv41-mc-27 /usr/local/Ascend/driver/tools/hccn_tool -g -ip -i 0 -d bond0
# ipaddr:20.0.236.111
# netmask:255.255.255.0
```

### 3.2 mooncake master

`mooncake.json`（`MOONCAKE_CONFIG_PATH`）：

```json
{
  "metadata_server": "P2PHANDSHAKE",
  "protocol": "ascend",
  "master_server_address": "127.0.0.1:50051",
  "global_segment_size": "4GB",
  "local_buffer_size": "5GB",
  "preferred_segment": false,
  "prefer_alloc_in_same_node": true
}
```

`start_master.sh`：

```bash
#!/usr/bin/env bash
set -euo pipefail
RUN_DIR=/home/dsv41-pd/mc_single_1208
mkdir -p "$RUN_DIR/logs"
pkill -f "[m]ooncake_master" 2>/dev/null || true
sleep 2
nohup /usr/local/python3.12.13/bin/mooncake_master \
  --rpc_port 50051 --metrics_port 50052 \
  --eviction_high_watermark_ratio 0.8 --eviction_ratio 0.05 \
  --default_kv_lease_ttl 120000 \
  > "$RUN_DIR/logs/master.log" 2>&1 &
echo $! > "$RUN_DIR/logs/master.pid"
```

### 3.3 vLLM 启动模板（核心）

```bash
#!/usr/bin/env bash
# 参数：$1 devices  $2 api port  $3 dp size  $4 dp rank  $5 dp address  $6 dp rpc port  $7 tp size
set -u
nic_name="enp161s0f0"
local_ip="195.121.11.27"
MODEL_PATH="/home/weight/DeepSeek-V4.1-Flash-1017"
RUN_DIR="/home/dsv41-pd/mc_single_1208"

export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_HOST_IP="$local_ip"
export HCCL_IF_IP="$local_ip"
export GLOO_SOCKET_IFNAME="$nic_name"
export TP_SOCKET_IFNAME="$nic_name"
export HCCL_SOCKET_IFNAME="$nic_name"
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export HCCL_BUFFSIZE=1024
export HCCL_CONNECT_TIMEOUT=1200
export HCCL_EXEC_TIMEOUT=3600
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

export ASCEND_RT_VISIBLE_DEVICES="$1"
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
# 单机 DP8 + mooncake：用 UBoE 协议（不是 PEER2PEER）
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["uboe:device"]}'

export MOONCAKE_MASTER=127.0.0.1:50051
export MOONCAKE_CONFIG_PATH="$RUN_DIR/mooncake.json"

mkdir -p "$RUN_DIR/logs"

vllm serve "$MODEL_PATH" \
  --host "$local_ip" --port "$2" --served-model-name dsv41 \
  --data-parallel-size "$3" --data-parallel-size-local 1 --data-parallel-rank "$4" \
  --data-parallel-address "$5" --data-parallel-rpc-port "$6" --tensor-parallel-size "$7" \
  --enable-expert-parallel \
  --max-model-len 1048576 \
  --max-num-batched-tokens 5120 \
  --max-num-seqs 16 \
  --gpu-memory-utilization 0.90 \
  --block-size 128 \
  --quantization deepseek_v4_fp8 \
  --tokenizer-mode deepseek_v41 \
  --tool-call-parser deepseek_v41 \
  --reasoning-parser deepseek_v41 \
  --enable-auto-tool-choice \
  --trust-remote-code \
  --no-enable-prefix-caching \
  --swa-bounded-replay \
  --enforce-eager \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":true}' \
  --additional-config '{"multistream_engram_overlap": false,"multistream_overlap_shared_expert": true}' \
  --kv-transfer-config '{"kv_connector":"AscendStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"1","use_layerwise":true}}' \
  > "$RUN_DIR/logs/rank_$4.log" 2>&1
```

> 说明：`--no-enable-prefix-caching` 是验证池命中的必要条件；`use_layerwise=true` 是本次选定口径。

### 3.4 启动与代理

```bash
# 8 个 rank
python3 launch_online_dp.py --dp-size 8 --tp-size 1 --dp-size-local 8 \
  --dp-rank-start 0 --dp-address 195.121.11.27 \
  --dp-rpc-port 12321 --vllm-start-port 7100

# 轮转代理（DP8/EP8 不要只打单个 rank）
python3 proxy.py 8200
```

`proxy.py` 逻辑：监听 8200，POST/GET 按 `itertools.cycle` 轮转转发到 `7100..7107`；`/health` 汇总 8 个 rank。

### 3.5 验证客户端

`probe.py` 三步：短请求预热 → 长 prompt（约 2238 token）写池 → 同 prompt 再发读池；每步后抓 master 与 8 个 rank 指标。

```bash
python3 probe.py full
```

---

## 4. 关键结论与踩坑（按重要性排序）

### 4.1 协议必须是 `uboe:device`，不是 `PEER2PEER`

这是本次最关键的结论。

| 协议 | 现象 |
|---|---|
| `{"comm_resource_config.link_priority":"PEER2PEER"}` | 写池失败：`TransferSync` 跨 worker、`HixlCSClientConnect failed`、`-800`，master keys 恒 0；`hccn_tool` 未被调用 |
| `{"comm_resource_config.protocol_desc":["uboe:device"]}` | 写池与读池全部成功，`TRANSFER_FAIL=0` |

原因：`PEER2PEER` 只改变链路优先级，底层仍是 `ub_ctp`（纯 URMA）端点；单机 DP8 的跨 worker 写入需要 UBoE 端点。runbook 第 3 节的 `PEER2PEER` 成功案例是 **Qwen/GLM TP8 单进程**形态，不能直接套到 **DSV4.1 DP8 多进程**。

### 4.2 不要挂 rootinfo

本次中途曾重建容器挂 `/etc/hccl_rootinfo.json`，现象与不挂完全一致 —— 印证 runbook 结论：rootinfo 只影响默认选路，不是建链必要条件。最终容器**不映射** rootinfo / hixlep / route.conf。

### 4.3 hccn_tool 只读 shim 仍然要保留

shim 覆盖 `/usr/local/Ascend/driver/tools/hccn_tool`，数据源是挂载的 `/etc/hccn.conf`，只实现 HIXL 用到的 `-g -ip -i <dev> -d bond<dev>`：

```bash
#!/bin/bash
DEVID=""; BOND=""
while [ $# -gt 0 ]; do
  case "$1" in
    -g|-ip) shift ;;
    -i) DEVID="${2:-}"; shift 2 ;;
    -d) BOND="${2:-}"; shift 2 ;;
    *) shift ;;
  esac
done
[ -z "$DEVID" ] && DEVID=0
if [ -n "$BOND" ]; then
  IDX=${BOND#bond}
  [ "$IDX" != "$DEVID" ] && { echo "Invalid input: The device name is invalid, please check." >&2; exit 1; }
fi
ADDR=$(grep -m1 -E "^address_${DEVID}=" /etc/hccn.conf | cut -d= -f2)
[ -z "$ADDR" ] && { echo "hccn_tool shim: no address_${DEVID} in /etc/hccn.conf" >&2; exit 1; }
echo "ipaddr:${ADDR}"
echo "netmask:255.255.255.0"
```

切到 `uboe:device` 后，HIXL 生成 UBoE 端点会调用它；PEER2PEER 模式下它不会被调用。

### 4.4 27 的 Docker 与 runc 不兼容（环境前置）

27 上 dockerd 是 12-01 手动升级的 **29.7.2**，runc 仍是 **1.1.8**，任何 `docker run` 都报：

```text
namespace {"time"} does not exist: unknown
```

26/28 是 docker 25.0.3 + runc 1.1.8，正常。修复方式：用镜像 snapshot 里自带的 **runc 1.5.2** 替换系统 runc，重启 docker（备份原文件）：

```bash
cp -a /usr/bin/runc /root/runc.1.1.8.bak.$(date +%Y%m%d%H%M%S)
install -m 755 \
  /var/lib/containerd/io.containerd.snapshotter.v1.overlayfs/snapshots/84/fs/usr/bin/runc \
  /usr/bin/runc
systemctl restart docker
```

### 4.5 判定写池/读池用哪些指标

layerwise 模式下 `master_put_start_requests_total` 一直是 0，**不能**用它判断写池；要看：

- `master_key_count`、`master_allocated_bytes` 增长；
- rank 日志 `pool_scheduler.py` 的 `kvpool hit tokens`；
- `vllm:external_prefix_cache_hits_total` 增长；
- `TRANSFER_FAIL` / `Range write failed` 为 0。

`ascend_store_load_get_keys_total` 在 layerwise 路径下可能保持 0，不能作为唯一判据。

---

## 5. 复现步骤

```bash
# 0) 前置：27 docker 已修（runc >= 1.5），8 卡空闲
# 1) 起容器（3.1 的 docker run），验证 shim
# 2) 容器内起 master
docker exec dsv41-mc-27 bash /home/dsv41-pd/mc_single_1208/start_master.sh
# 3) 容器内起 8 个 rank
docker exec -d dsv41-mc-27 bash -lc \
  'cd /home/dsv41-pd/mc_single_1208 && nohup bash start.sh > logs/launcher.log 2>&1'
# 4) 等 8/8 health 200（约 4-6 分钟，权重 476GB）
# 5) 起 proxy
docker exec -d dsv41-mc-27 bash -lc \
  'cd /home/dsv41-pd/mc_single_1208 && nohup python3 proxy.py 8200 > logs/proxy.log 2>&1'
# 6) 验证
docker exec dsv41-mc-27 bash -lc 'cd /home/dsv41-pd/mc_single_1208 && python3 probe.py full'
```

预期：`after_write` 时 master `key_count=17`；`after_read` 时某个 rank `external_prefix_cache_hits_total=2176`。

---

## 6. 验证证据

### 6.1 写池

```text
master: key_count 0 -> 17, allocated_bytes 0 -> 2,258,688
```

### 6.2 池读

rank2 日志：

```text
[pool_scheduler.py:319] Reqid: chatcmpl-af9f3ec243b8f751-b98ad7da,
Total tokens 2238, kvpool hit tokens: 2176, need to load: 2176
```

rank2 指标：`external_prefix_cache_queries_total=2238`，`external_prefix_cache_hits_total=2176`。

### 6.3 耗时与解释

单请求顺序场景：写 26.14 s → 读 27.80 s，没有明显加速。原因是 DP8/EP8 + DSpark 下单请求 prefill 受专家并行与投机解码影响，池命中只省掉 2176 token 的重复计算。

并发场景差异明显（见 6.4）：首次写 25–26 s，池命中读只要 1.04–1.30 s。**耗时强依赖并发形态，判定仍以命中计数为准。**

### 6.4 多前缀与并发

两轮验证，均经 proxy 8200 轮转分发，读请求会落到不同 rank：

| 轮次 | 写 | 读 | 结果 |
|---|---|---|---|
| 4 前缀 | 顺序写 4 个（1005–1285 token） | 并发 4 | 全部命中；`key_delta=35` 与 block 数吻合 |
| 8 前缀 | 并发 4 写 | 并发 8 读 | 全部命中；读 wall **1.30 s** |

第一轮 4 前缀读命中：

| 前缀 | prompt tokens | 池命中 | 块数校验 |
|---|---|---|---|
| 00 | 1285 | 1280 | 10×128 |
| 01 | 1245 | 1152 | 9×128 |
| 02 | 1205 | 1152 | 9×128 |
| 03 | 1005 | 896 | 7×128 |

第二轮 8 前缀（并发写 4 / 并发读 8）：

- 写入：`keys` 52 → 86，`key_delta=34`，正好等于新 4 个前缀的 block 数（8+9+8+9）；前 4 个前缀已存在，重复写不产生新 key。
- 读取：8 个前缀全部命中 1280 / 1152 / 1152 / 896 / 1024 / 1152 / 1024 / 1152，均为整块；
- 读 wall **1.30 s**，单请求 1.04–1.30 s；对照首次写 25–26 s，约 **20×** 加速；
- 写阶段中已存在的前 4 个前缀只花 1.2–1.7 s（写请求 prefill 前先查池命中），新 4 个前缀 10.3–10.5 s（需计算并写池）；
- `external_prefix_cache_hits_total` 分布在 8 个 rank（1792–4096），说明池是**跨 rank 共享**的；
- 8 个 rank `TRANSFER_FAIL` 仍全部为 0。

---

## 7. 遗留与注意事项

1. 已验证单请求写读、4/8 前缀、并发写 4 / 并发读 8；尚未做长稳与正式性能基线，耗时只作量级参考。
2. `preferred_segment` 保持 `false`；本次未验证 `true` 的差异。
3. 27 的 docker 是手动安装的非标准组件，runc 已被替换为 1.5.2；如需回滚，使用 `/root/runc.1.1.8.bak.*`。
4. 若后续切回 Qwen/GLM TP8 单机口径，`PEER2PEER` 仍可用；**DSV4.1 DP8 请固定用 `uboe:device`**。
5. 相关背景结论见 [`20261204_pool_watch_key_operations_runbook.md`](../diagnostics/20261204_pool_watch_key_operations_runbook.md)（4.1、第 8 节）。
