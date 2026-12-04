# A5 池化看护关键操作手册：rootinfo、框内绕过、参数面与双机 1P1D

记录 2026-12-03 ~ 2026-12-04 在 A5（Atlas 850，8×Ascend950DT）上实际执行过、可复现的关键步骤。
结论与证据见同目录 `20261202_p4_dp4_pp2_hccl_4rank_allgather_hang.md`。

机器与模型约定：

- `195.121.12.28`（28）：主力验证机，容器 `cjw-a5-1126` / `pr22953-dsv41`
- `195.121.11.27`（27）：第二台，容器 `vllm27`
- `195.121.10.26`（26）、`195.121.13.29`（29）：备机，均已配置 root 免密
- 模型：`/home/weight/Qwen3.8-27B-w8a8-mxfp8`（26/27/28/29 均有）；
  `/home/weight/GLM-5.3-Flash-w8a8-mxfp8/dir`（仅 28，跨机不可用）

---

## 1. rootinfo 重新生成（27/28 通用）

用于补齐 `plane_uboe`（`net_layer=2 / CLOS`）地址层。**必须在宿主机执行**（`mindcluster-tools`
装在宿主机，不在容器内）。

```bash
# 1) 备份
TS=$(date +%Y%m%d%H%M%S)
cp -a /etc/hccl_rootinfo.json /root/hccl_rootinfo.json.bak.$TS
echo "BACKUP=/root/hccl_rootinfo.json.bak.$TS"

# 2) 生成（-r 8 表示 8 个 rank/die）
mindcluster-tools rootinfo \
  -t /usr/local/Ascend/driver/topo/950/atlas_850_1.json \
  -r 8 --output /tmp/rootinfo_new.json

# 3) 安装
cp /tmp/rootinfo_new.json /etc/hccl_rootinfo.json
chmod 644 /etc/hccl_rootinfo.json
python3 -m json.tool /etc/hccl_rootinfo.json >/dev/null && echo JSON_OK
```

校验（生成后文件约 22440 B，比旧文件 19328 B 多出 `plane_uboe` 层）：

```bash
python3 - /etc/hccl_rootinfo.json <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
print("version", d.get("version"), "ranks", d.get("rank_count"))
print("rank0 level2:", [a["addr"] for lv in d["rank_list"][0]["level_list"]
                         if lv.get("net_layer") == 2 for a in lv["rank_addr_list"]])
EOF
```

期望：rank0 出现 `20.0.236.x` / `20.0.238.x` 的 IPv4 地址。可选冒烟：`PROBE_MODE=world8`
跑 8 rank HCCL barrier，全部 `barrier ok`。

**重要限制**：重生成只修复“选路/控制面”。rootinfo 里的 EID 仍是 `df32`（27）/`df33`（28），
而硬件实际 URMA 端点是 `df38/df3a`。两者不一致会让 HIXL `CreateChannel` 失败，
所以 **rootinfo 是必要条件，不是充分条件**。对照命令：

```bash
ip -br addr | grep ipourma          # 实际端点，如 ::3f:200:10:0:df38:6b03
grep -oE 'df[0-9a-f]{2}' /etc/hccl_rootinfo.json | sort | uniq -c
```

---

## 2. 单机 memcache 走框内 full mesh

适用：单机 8 die、出框口不可用；`TEST_MF_TRANSPORT_FULL_MESH=1` 让 memfabric 走板内 full mesh。

环境变量（必须在启动 vLLM 的同一进程环境里，worker 会继承）：

```bash
export TEST_MF_TRANSPORT_FULL_MESH=1
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export MF_HYBM_ENABLE_4K_PAGE=1
```

池配置（`AscendStoreConnector` + memcache 后端）：

```json
{
  "meta": {"ock.mmc.log_level": "error"},
  "local": {
    "ock.mmc.log_level": "error",
    "ock.mmc.local_service.world_size": 256,
    "ock.mmc.local_service.protocol": "device_urma",
    "ock.mmc.local_service.dram.size": "4GB"
  }
}
```

KV transfer config：

```json
{
  "kv_connector": "AscendStoreConnector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "backend": "memcache",
    "lookup_rpc_port": "1",
    "use_layerwise": false
  }
}
```

启动前先跑数据面门禁（失败应 skip，而不是让引擎卡死）：

```bash
TEST_MF_TRANSPORT_FULL_MESH=1 MF_HYBM_ENABLE_4K_PAGE=1 \
mfcli benchmark --protocol device_urma --device 0 --local-rank-size 8 \
  --copysize 2097152 --copy-count 10 read
```

注意：full mesh 是**框内**路径，跨机不适用。

---

## 3. 单机 mooncake 走框内 FM（PEER2PEER）

mooncake/HIXL 默认选出框口 CLOS；单机没有可用出框口，设置 `link_priority=PEER2PEER`
强制走板内 FM 口。

```bash
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.link_priority":"PEER2PEER"}'
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
```

mooncake master（容器内）：

```bash
export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:$LD_LIBRARY_PATH
mooncake_master \
  --port 50051 --metrics_port 50052 \
  --eviction_high_watermark_ratio 0.8 \
  --eviction_ratio 0.05 \
  --default_kv_lease_ttl 120000
```

客户端配置（`MOONCAKE_CONFIG_PATH` 指向该 JSON，`MOONCAKE_MASTER=host:port`）：

```json
{
  "metadata_server": "P2PHANDSHAKE",
  "protocol": "ascend",
  "global_segment_size": "4GB",
  "local_buffer_size": "5GB",
  "preferred_segment": false,
  "prefer_alloc_in_same_node": true,
  "master_server_address": "127.0.0.1:50051"
}
```

KV transfer config：

```json
{
  "kv_connector": "AscendStoreConnector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "backend": "mooncake",
    "lookup_rpc_port": "1",
    "use_layerwise": false
  }
}
```

判定成功的信号：日志无 `TRANSFER_FAIL` / `Failed to put` / `HixlCSClientConnect`；
master `Keys` 增长；同一 prompt 第二次生成明显加速（GLM TP8 实测 3.5 s → 1.9 s）。

注意：PEER2PEER 同样是**框内**绕过，跨机不适用。

---

## 4. 池化走参数面（默认路径）

要点：**不要**设置任何框内绕过，让 HIXL/memfabric 按 rootinfo 选 CLOS/参数面。

```bash
# 不要设置：
#   TEST_MF_TRANSPORT_FULL_MESH
#   ASCEND_GLOBAL_RESOURCE_CONFIG=...link_priority=PEER2PEER
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
```

前置：`/etc/hccl_rootinfo.json` 必须已重新生成且包含 `plane_uboe`（见第 1 节）。

当前实测状态（GLM TP8，28）：

| 后端 | 现象 |
|---|---|
| memcache（`device_urma`） | SMEM 控制面 8/8 `smem_bm_init success`；随后 rank0 卡在 `MemcacheBackend.register_buffer`（>9 min），数据面不通 |
| mooncake（默认选路） | `HixlCSClientConnect failed`（10 s）、`TRANSFER_FAIL (-800)`、`PutEnd=0` |

结论：参数面是目标路径，但在 rootinfo EID 与实际端点对齐之前不可用；CI 暂时继续使用
第 2/3 节的框内绕过。

---

## 5. 双机 1P1D + mooncake（27=P，28=D）

### 5.1 网络前提

2026-12-04 实测：

| 从 \ 到 | 26 | 27 | 28 | 29 |
|---|---|---|---|---|
| 26 | — | ping/TCP 通 | ping 不通* / TCP 通 | ping/TCP 通 |
| 27 | ping/TCP 通 | — | ping 不通* / TCP 通 | ping/TCP 通 |
| 28 | ping/TCP 通 | ping/TCP 通 | — | ping/TCP 通 |
| 29 | ping/TCP 通 | ping/TCP 通 | ping 不通* / TCP 通 | — |

\* 28 不回任何来源的 ICMP，但 TCP 双向可达，不是链路隔离。

关键：27→28 是**目的端口白名单**，只有 `30000–32000+` 段放行，`8000/8100/8200/16007/20001/50051`
被挡。因此：

- 28 上需要被 27 访问的监听端口（mooncake master、D 的 kv_port）必须落在 30000 段；
- 27→28 的 HTTP 服务端口不通，但 28→27 宽放行，proxy 放 28 即可访问 P(27:8000)。

### 5.2 mooncake master（28）

```bash
mooncake_master --port 30050 --metrics_port 30052 \
  --eviction_high_watermark_ratio 0.8 --eviction_ratio 0.05 \
  --default_kv_lease_ttl 120000
```

客户端 `mooncake.json` 里 `master_server_address` 与 `MOONCAKE_MASTER` 都用
`195.121.12.28:30050`（27/28 都要设置）。

### 5.3 P（27，prefill / producer）

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export MOONCAKE_MASTER=195.121.12.28:30050
export MOONCAKE_CONFIG_PATH=/tmp/pd1p1d/mooncake.json

vllm serve /home/weight/Qwen3.8-27B-w8a8-mxfp8 \
  --served-model-name qwen38 --host 0.0.0.0 --port 8000 \
  --tensor-parallel-size 8 --quantization ascend \
  --max-model-len 4096 --max-num-seqs 8 --gpu-memory-utilization 0.85 \
  --trust-remote-code --enforce-eager --enable-request-id-headers \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"20001","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":8},"decode":{"dp_size":1,"tp_size":8}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"mooncake","use_layerwise":false}}]}}'
```

### 5.4 D（28，decode / consumer）

与 P 相同，差异项：

- `--port 8100`、`--no-enable-prefix-caching`
- `kv_role` 全部改成 `kv_consumer`
- `MooncakeConnectorV2.kv_port` 用 `30100`（必须在 27→28 白名单段内）

### 5.5 proxy（28）

```bash
python3 examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
  --host 0.0.0.0 --port 8200 \
  --prefiller-hosts 195.121.11.27 --prefiller-ports 8000 \
  --decoder-hosts 195.121.12.28 --decoder-ports 8100
```

### 5.6 验证与已知失败

```bash
curl -s http://127.0.0.1:8000/health   # P
curl -s http://127.0.0.1:8100/health   # D
curl -s http://127.0.0.1:8200/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen38","messages":[{"role":"user","content":"Hello, my name is"}],"max_tokens":8,"temperature":0}'
curl -s http://127.0.0.1:30052/metrics | grep -E 'master_active_clients|master_key_count'
```

2026-12-04 实测结果：

- 控制面全部通：P/D `health=200`，master `master_active_clients=16`（8 P + 8 D），
  P prefill 返回 `200 OK`；
- D 拉 KV 失败：`[Channel] Create failed ... EID[df330b03] ↔ EID[df320b02]`，
  `HixlCSClientConnect failed` 33 s 超时 → proxy 500；
- 根因：rootinfo EID（27 `df32` / 28 `df33`）与实际 URMA 端点（`df38/df3a`）差一代。
  跨机没有框内口可绕，**必须先把 EID 对齐**。

---

## 6. 常用验证命令

端口探测要区分“被 ACL 挡（超时）”和“无监听（拒绝）”，拒绝也说明路径可达：

```bash
probe() {  # probe <peer> <port...>
  peer=$1; shift
  for p in "$@"; do
    s=$(date +%s%N)
    if timeout 1 bash -c "</dev/tcp/$peer/$p" 2>/dev/null; then
      echo "$p OPEN"
    else
      e=$(date +%s%N); ms=$(( (e - s) / 1000000 ))
      if [ "$ms" -lt 300 ]; then echo "$p REFUSED(${ms}ms, path OK)"; else echo "$p BLOCKED"; fi
    fi
  done
}
```

日志关键字：

- 池写入失败：`TRANSFER_FAIL`、`Failed to put`、`PutEnd=0`
- HIXL 建链失败：`HixlCSClientConnect failed`、`Channel Create failed`
- layerwise 生效：`layerwise config: num_layers=45 num_groups=5`
- vLLM 池指标：`vllm:ascend_store_load_get_keys_total`、`vllm:ascend_store_save_put_keys_total`

---

## 7. 踩坑与约定

1. **PowerShell 引号**：`|`、`</dev/tcp>`、JSON 里的双引号会被吞。统一做法是本地写 `.sh`
   脚本，`scp` 到宿主机，再 `bash /tmp/xxx.sh`，不要用 `ssh "..."` 直接拼复杂命令。
2. **pkill 自匹配**：`pkill -f "mooncake_master"` 会匹配到自己的命令行，导致 SSH 退出码 -1；
   用 `pkill -f "[m]ooncake_master"`。
3. **spawn**：TP 多进程必须 `VLLM_WORKER_MULTIPROC_METHOD=spawn`，脚本要有
   `if __name__ == "__main__":`，否则子进程会重复执行顶层代码。
4. **full mesh / PEER2PEER 都是框内**：跨机场景不能使用，必须走参数面 CLOS。
5. **28 不回 ICMP**：用 TCP 探测判断互通，不要只看 ping。
6. **rootinfo 重生成 ≠ 全部修复**：控制面可能通过，数据面仍会被 EID 代差阻塞；
   排查顺序是 rootinfo → 实际 URMA 端点 → HIXL `CreateChannel` 日志。
