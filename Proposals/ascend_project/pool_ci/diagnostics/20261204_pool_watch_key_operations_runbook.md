# A5 池化看护关键操作手册：rootinfo、框内绕过、参数面与双机 1P1D

记录 2026-12-03 ~ 2026-12-04 在 A5（Atlas 850，8×Ascend950DT）上实际执行过、可复现的关键步骤。
结论与证据见同目录 `20261202_p4_dp4_pp2_hccl_4rank_allgather_hang.md`。

机器与模型约定：

- `195.121.12.28`（28）：主力验证机，容器 `cjw-a5-1126` / `pr22953-dsv41`（旧容器带 rootinfo 映射）
- `195.121.11.27`（27）：第二台；DSV4.1 验证用容器 `pd27-norootinfo`（无 rootinfo 映射）
- `195.121.10.26`（26）：备机，root 免密；DSV4.1 验证用容器 `pd26-norootinfo`（2026-12-04 新建，无 rootinfo 映射）
- `195.121.13.29`（29）：备机，root 免密
- 模型：
  - `/home/weight/Qwen3.8-27B-w8a8-mxfp8`（26/27/28/29 均有）
  - `/home/weight/DeepSeek-V4.1-Flash-1017`（26/27/28 均有，476 GB / 48 shards）
  - `/home/weight/GLM-5.3-Flash-w8a8-mxfp8/dir`（仅 28，跨机不可用）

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

**重要限制**：重生成只修复“选路/控制面”，不会改变 HIXL 运行时实际使用的 URMA 端点。
曾把 `CreateChannel` 失败归因于 rootinfo EID（`df32/df33`）与硬件端点（`df38/df3a`）不一致，
该归因已于 2026-12-04 被推翻：真正的根因与修复见 4.1（容器内 hccn_tool shim）。
**rootinfo 只影响默认 CLOS/参数面选路，既不是 HIXL/mooncake 控制面的必要条件，也不是数据面的
充分条件**：HIXL 端点由驱动运行时动态生成，容器不映射 rootinfo 也能建链。
memcache 现已走 MetaService + `device_uboe` 方案，不依赖 rootinfo（容器不映射 rootinfo 也能跑通）。
对照命令：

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

要点：参数面是 Scale-out 平面；A5 上走 NPU 直出 UBoE（`20.0.236.x/238.x`），承载在出框 CLOS
（Leaf-Spine）组网上。跨机 UBoE 池化**必须**显式声明 `protocol_desc=["uboe:device"]`——不设时
HIXL 默认生成 `ub_ctp:device`（纯 URMA），不是 UBoE 端点。同时**不要**设置任何框内绕过。

```bash
# 跨机 UBoE 池化：显式声明 UBoE ScaleOut 端点
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["uboe:device"]}'
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'

# 不要设置框内绕过：
#   TEST_MF_TRANSPORT_FULL_MESH
#   ASCEND_GLOBAL_RESOURCE_CONFIG 中不要带 link_priority=PEER2PEER
```

前置：容器内 `hccn_tool` 可执行（否则用 4.1 的只读 shim），且能从 `/etc/hccn.conf` 读到 UBoE 地址，
使 UBoE 端点正常生成。rootinfo 只影响默认选路，不是建链的必要条件。

单机 memcache 的 `device_uboe` 不走 HIXL 这套协议描述：协议在 `mmc-local.conf` 的 `protocol`
中指定，不需要 `ASCEND_GLOBAL_RESOURCE_CONFIG`（见 8.8）。

当前实测状态（GLM TP8，28）：

| 后端 | 现象 |
|---|---|
| memcache（`device_urma`，单机默认选路） | SMEM 控制面 8/8 `smem_bm_init success`；随后 rank0 卡在 `MemcacheBackend.register_buffer`（>9 min），单机 peer2net/CLOS 选路不成立。现改用 `device_uboe` + 独占 MetaService（见 8.8） |
| mooncake（UBoE 参数面） | `HixlCSClientConnect failed`（10 s）、`TRANSFER_FAIL (-800)`、`PutEnd=0`；已由 4.1 的 hccn_tool shim 修复 |

结论：参数面是跨机池化的目标路径；上表的建链/传输失败根因是容器内 `hccn_tool` 不可用导致
UBoE 端点生成失败，而不是 rootinfo EID 代差。部署 4.1 的只读 shim 后参数面可正常建链，
不再需要框内绕过（跨机本来也没有框内口）。

### 4.1 关键修复（2026-12-04）：容器内 hccn_tool shim

**结论先行**：跨机 `HixlCSClientConnect failed` / `EID[df33...] ↔ EID[df32...]` 的直接原因
不是 rootinfo 里的 EID 代差，而是**容器内 HIXL 调用宿主驱动自带的 `hccn_tool` 时 glibc
不兼容、执行失败**，导致 `GenDefaultUboeEndpointConfig` 生成 UBoE 端点失败、Mooncake TE
初始化返回 -1。`df33` 是 HIXL/驱动运行时动态生成的，和 `urma_admin show` 看到的
`df38/df3a` 对不上只是失败的表象。

失败链：`hccn_tool` 执行失败 → 拿不到 UBoE 地址 → `GenDefaultUboeEndpointConfig` 失败 →
TE 初始化返回 -1 → `HixlCSClientConnect failed`。

证据链：

1. 用 `mindcluster-tools rootinfo` 重生成（新增 `plane_uboe` 层）只修复控制面选路，
   `CreateChannel` 仍然失败；
2. 去掉容器内 `/etc/hccl_rootinfo.json` 映射后，失败现象完全一致 → EID 并非来自 rootinfo；
3. 容器内直接执行宿主驱动版本的 `/usr/local/Ascend/driver/tools/hccn_tool` 报 glibc 版本错误。

**修复方式**：在容器内用只读 shim 覆盖 `hccn_tool`，数据源为挂载进容器的 `/etc/hccn.conf`；
容器仍**不映射** rootinfo / hixlep / route.conf。

**shim 是什么**：我们自己写的约 10 行 bash 脚本（非官方工具，放在宿主机），只实现 HIXL
用到的那一种调用 `hccn_tool -g -ip -i <dev> -d bond<dev>`：从 `/etc/hccn.conf` 读取
`address_<dev>=`，按原工具格式输出 `ipaddr:` / `netmask:`。挂在原路径上，HIXL 无感知。

shim 源文件（宿主机 `/root/pd1p1d/hccn_tool_shim`，chmod 755）：

```bash
#!/bin/bash
# 精确模拟: hccn_tool -g -ip -i <dev> -d bond<dev>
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

容器挂载（`docker run` 时）：

```bash
-v /etc/hccn.conf:/etc/hccn.conf \
-v /root/pd1p1d/hccn_tool_shim:/usr/local/Ascend/driver/tools/hccn_tool:ro
```

验证：

```bash
docker exec <ct> /usr/local/Ascend/driver/tools/hccn_tool -g -ip -i 0 -d bond0
# ipaddr:20.0.236.xxx
# netmask:255.255.255.0
```

效果（27/28，qwen3.8 TP8 1P1D + mooncake）：TE 初始化返回 0，16 个 store 客户端全部注册，
写池 master Keys 正常增长，同 prompt 二次推理 2.85 s → 1.24 s，
`external_prefix_cache_hits_total=2560`。2026-12-04 在 26/27 DSV4.1（DP8/EP8）复测：
3k token prompt 后 master `master_key_count` 0 → 23，同 prompt 第二次 29.6 s → 2.90 s。

注意：

- shim 必须**只读挂载**，避免容器内进程改写宿主文件；
- 必须支持 `-g -ip -i <dev> -d bond<dev>` 这组参数，否则 HIXL 生成端点时仍会失败；
- 容器仍不要映射 rootinfo/hixlep/route.conf，避免与宿主配置版本混淆。

---

## 5. 双机 1P1D + mooncake（27=P，28=D）

> 历史记录：本节是 qwen3.8 在 27/28 上的早期验证。DSV4.1 在 26/27 上的复测见第 8 节，
> 两者模型、启动参数与结论不同，勿混用。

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
- 当时的错误归因：rootinfo EID（27 `df32` / 28 `df33`）与实际 URMA 端点（`df38/df3a`）差一代。
  2026-12-04 复核已推翻：真因是容器内 `hccn_tool` glibc 不兼容导致 UBoE 端点生成失败。
  按 4.1 部署只读 shim 后，27/28 1P1D + mooncake UBoE 池化读写已跑通（hits 2560，2.85 s → 1.24 s）。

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
- UBoE 端点生成失败：`GenDefaultUboeEndpointConfig`、`TE initialize ... ret=-1`、
  容器内 `hccn_tool` 报 glibc 版本错误（见 4.1）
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
6. **rootinfo 重生成 ≠ 全部修复，“EID 代差”也可能是误判**：先检查容器内 `hccn_tool` 是否可执行
   （glibc 兼容性）以及 `GenDefaultUboeEndpointConfig` / TE 初始化是否成功，shim 修复见 4.1；
   排查顺序：容器内 hccn_tool → TE 初始化返回值 → rootinfo/选路 → HIXL `CreateChannel` 日志。

---

## 8. 2026-12-04 26/27 DSV4.1-Flash 双机 1P1D 验证记录

> 拓扑：27 = P（prefill/producer），26 = D（decode/consumer）。
> 镜像：`nightly-ci-main-a5-cann9.3.0_20261125184600-20261126-r190`（2026-11-26 nightly）。
> 两容器均**不映射** rootinfo / hixlep / route.conf；`hccn_tool` 使用 4.1 的只读 shim。

### 8.1 环境与拓扑

| 项 | 26（D） | 27（P） |
|---|---|---|
| 管理 IP / 网卡 | `195.121.10.26` / `enp161s0f0` | `195.121.11.27` / `enp161s0f0` |
| 容器 | `pd26-norootinfo`（2026-12-04 新建） | `pd27-norootinfo` |
| 权重 | `/home/weight/DeepSeek-V4.1-Flash-1017`（476 GB / 48 shards） | 同左 |
| vLLM 实例 | 8 × `vllm serve`，端口 7100–7107 | 同左 |
| 并行 | DP8 / TP1 / EP8，DP RPC 12321 | 同左 |
| KV 端口 | `kv_port=27010`（consumer） | `kv_port=26010`（producer） |

公共配置：

- `--kv-transfer-config` 用 `MultiConnector`：`MooncakeHybridConnector`（PD 直传）
  + `AscendStoreConnector`（`backend=mooncake`, `use_layerwise=false`）；
  P 侧两级连接器都 `kv_producer`，D 侧都 `kv_consumer`。
- `MOONCAKE_MASTER=195.121.10.26:30050`，`MOONCAKE_CONFIG_PATH=/home/dsv41-pd/mooncake.json`；
  master 跑在 26 容器内（30050 / metrics 30052，`default_kv_lease_ttl 900000`，eviction 0.8/0.05）。
- proxy 跑在 26 容器内：8200，8 P + 8 D。
- 关键环境变量：`VLLM_USE_V2_MODEL_RUNNER=1`、`VLLM_HOST_IP/HCCL_IF_IP=本机管理 IP`、
  `GLOO/TP/HCCL_SOCKET_IFNAME=enp161s0f0`、`HCCL_OP_EXPANSION_MODE=CCU_SCHED`、
  `HCCL_CONNECT_TIMEOUT=1200`、`HCCL_EXEC_TIMEOUT=3600`、
  `ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'`、
  `ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["uboe:device"]}'`。
- 公共模型参数：`--max-model-len 1048576 --block-size 128 --quantization deepseek_v4_fp8
  --tokenizer-mode deepseek_v41 --enable-prefix-caching`、`--engram-config
  '{"cpu_offload":true,"dp_shared_memory":true}'`、
  `--speculative-config '{"method":"dspark","num_speculative_tokens":5}'`。
- P 侧差异：`--max-num-batched-tokens 5120 --max-num-seqs 16 --gpu-memory-utilization 0.90
  --swa-bounded-replay --enforce-eager`，`HCCL_BUFFSIZE=1024`，
  `--additional-config '{"multistream_engram_overlap": false,"multistream_overlap_shared_expert": true}'`。
- D 侧差异：`--max-num-batched-tokens 1024 --max-num-seqs 64 --gpu-memory-utilization 0.92
  --no-swa-bounded-replay --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'`，
  `HCCL_BUFFSIZE=1600`，`--additional-config '{"multistream_overlap_shared_expert":
  true,"combine_quant_mode": 4,"scheduler_config":{"recompute_scheduler_enable": true}}'`。

### 8.2 可复现部署

26 上创建 no-rootinfo 容器（27 同构，仅 `--name` 不同）：

```bash
docker run -d --name pd26-norootinfo --privileged --network host --ipc host --shm-size 100G \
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
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware \
  -v /root/pd1p1d/hccn_tool_shim:/usr/local/Ascend/driver/tools/hccn_tool:ro \
  swr.cn-north-12.myhuaweicloud.com/base_image/ascend-ci/vllm-ascend:nightly-ci-main-a5-cann9.3.0_20261125184600-20261126-r190 \
  tail -f /dev/null
```

两机 `/home/dsv41-pd/` 文件：`launch_online_dp.py`、`run_dp_template.sh`、
`start_d.sh` / `start_p.sh`、`mooncake.json`、`proxy.sh`、`health.sh`、`start_master.sh`。

启动顺序 **master → D → P → proxy**：

```bash
# master（26 容器内）
docker exec -d pd26-norootinfo bash -lc 'cd /home/dsv41-pd && nohup bash start_master.sh > master.log 2>&1'
# D / P（宿主机执行，内部 docker exec -d 拉起 8 个 vllm serve）
bash /home/dsv41-pd/start_node.sh pd26-norootinfo d
bash /tmp/dsv41_start_node.sh pd27-norootinfo p
# proxy（26 容器内，等 16 端点全 200 后再起）
docker exec -d pd26-norootinfo bash -lc 'nohup bash /home/dsv41-pd/proxy.sh > /home/dsv41-pd/proxy.log 2>&1'
```

健康检查：`bash /home/dsv41-pd/health.sh`（脚本见 8.7）。

### 8.3 验证结果

| 项目 | 实测 |
|---|---|
| 端点健康 | 16/16（P=8/8，D=8/8）；proxy `{"status":"ok","prefill_instances":8,"decode_instances":8}` |
| 首个请求（36 token） | 59.0 s（首个进程首次编译）；之后热请求 0.45–0.93 s |
| 3k prompt（3046 token） | 冷 29.60 s；**同 prompt 第二次 2.90 s（≈10×）** |
| P 重启后首请求 | 54.98 s（重新编译），可作为“冷启动”参考 |
| 池写入 | master `key_count` 0 → 23（3046/128 = 23 个 block）；两个 prompt 后 46 |
| 池读取（冷 rank） | P7101：external queries **3045**、hits **2944**、`ascend_store_load_get_keys_total=23` |
| key 生命周期 | producer 存活时 >16 min 未消失（观察至 16:07）；P 重启后 `key_count` 归零 |
| UBoE 事件 | 26 上 15:36:59 / 15:57:19 两次 `ipourma0` NETDEV WATCHDOG（11–48 s），服务仍 16/16、请求 0.5 s |

### 8.4 池命中的正确判定方法

**不能只看“同 prompt 第二次变快”**：本地 prefix cache 和 PD 直传都会让第二次变快，会掩盖池读。
必须同时看：

1. `master_key_count`（池里是否有 key）；
2. P 侧 `vllm:external_prefix_cache_queries_total` / `_hits_total`（查询覆盖的 token 是否命中）；
3. `vllm:ascend_store_load_get_keys_total`（AscendStore 实际从池 get 了多少 key）。

本次做法（冷 rank 法）：

- 先发一个**不同内容**的 filler 长 prompt（约 3042 token，`max_tokens=256`）占住热 rank 7100；
- 0.8 s 后发 probe（同一 3046 token prompt，`max_tokens=8`），proxy 会把 probe 分到冷 rank 7101；
- 结果：P7101 由 `q=0/h=0/load=0` 变为 `q=3045/h=2944/load=23`，证明池读成立；
- 2944 = 23×128 个完整 block，尾部 102 token 不在池覆盖内；
- 注意：该次 probe 端到端仍耗时 25.81 s，说明池命中不等于端到端一定快，
  还受 D 侧 KV 接收、编译与并发影响，不能只用单次时延判定池命中。

**proxy 粘滞**：8 个 P 端点里只有 7100 有流量（其余 7 个 `queries=0`），D 同理。
不做并发/占位时，第二次请求仍会落到同一 rank，看到的是本地缓存而不是池。

### 8.5 关键坑与边界

1. **只能经 proxy，禁止直连单个 DP rank（7100–7107）**。直连 D 7101 发 3k prompt 后：
   请求 202.7 s 后断开、proxy 全部超时；`EngineCore_DP1` 反复报
   `No available shared memory broadcast block found in 60 seconds`；worker 栈停在
   `Event.synchronize ← TokenDispatcherWithAll2AllV._dispatch_preprocess ← ... MoE`，
   其余 rank 在 `worker_busy_loop` 空闲。恢复只能重启该腿 8 个实例。
   DP8/EP8 下单个 APIServer 不构成独立服务。
2. **`ipourma0` NETDEV WATCHDOG ≠ 服务不可用**：26 上两次 watchdog 后请求仍 0.5 s 正常；
   28 那次死锁当时被误归因于 watchdog，实际触发是直连单 rank。watchdog 仍需长期观察。
3. **D 侧 `load_get_keys=0` 是 PD 设计使然**：D 的 KV 由 `MooncakeHybridConnector` P→D 直传满足
   （D external hits 3080/3115），AscendStore 读路径不触发，不能据此判池坏。
4. **池 key 绑定生产者实例**：不能靠“重启 P 再读”验证池读（重启后 key 归零）；
   `default_kv_lease_ttl=900000` 在 16+ 分钟内没有删除 key，所以归零是实例退出，不是 TTL。
5. **metrics 必须用管理 IP**：D 的 `vllm serve --host` 绑定 `195.121.10.26`，
   `127.0.0.1:7100/health` 会 connection refused；P/D 指标一律用 `195.121.1x.xx:端口`。
6. **首次请求 30–60 s 是编译开销**：每个进程首次遇到新 batch shape 会编译，不要当成池或性能问题。
7. **PowerShell 引号**：同第 7 节第 1 条，复杂命令一律本地写脚本 → scp → `bash`。

### 8.6 遗留问题

- `ipourma0` TX queue 卡住（11–80 s）的根因未定位，长稳影响未知；建议抓
  `ethtool -S ipourma0`、`dmesg` 与驱动日志。
- 真正的“**跨机池读**”未验证：D 不读池（P2P 直传满足），而直连单 rank 会死锁；
  若要验证需单 DP1/独立 decode-only 实例，不能用当前 DP8/EP8 + 多端点 APIServer 形态。
- proxy LB 粘滞（8 个端点只用第一个）导致 7/8 P、7/8 D 空闲；需确认
  `load_balance_proxy_server_example.py` 的选择策略或改为轮转。
- DP8/EP8 下直连单端点触发 EP all-to-all 失步的机制建议反馈上游。

### 8.7 可复现脚本

`/home/dsv41-pd/health.sh`：

```bash
#!/bin/bash
p=0; d=0
for i in $(seq 7100 7107); do
  c=$(curl -s -o /dev/null -w '%{http_code}' -m 3 http://195.121.11.27:$i/health)
  [ "$c" = "200" ] && p=$((p+1))
done
for i in $(seq 7100 7107); do
  c=$(curl -s -o /dev/null -w '%{http_code}' -m 3 http://195.121.10.26:$i/health)
  [ "$c" = "200" ] && d=$((d+1))
done
echo "healthy=$((p+d))/16 (P=$p/8 D=$d/8)"
curl -s -o /dev/null -w 'proxy: %{http_code}\n' -m 3 http://195.121.10.26:8200/healthcheck
```

池读关键判定（cold-rank，核心逻辑）：

```python
# filler 占住热 rank，probe 落到冷 rank
t = threading.Thread(target=ask, args=(filler, 256, "filler")); t.start()
time.sleep(0.8)
ask(probe, 8, "probe")
t.join()
# 判定：P<冷端口> 的 external_prefix_cache_hits_total 与
#       ascend_store_load_get_keys_total 是否同步增长
```

脚本位置（26）：`/home/dsv41-pd/{health.sh, pool_probe.py, p_read.py, coldrank.py, dist.sh}`。

### 8.8 单机 memcache `store.init` 挂死的根因（2026-12-04 晚）

**结论**：单机 `device_uboe` 默认路径本身可用；此前挂死是**跨作业共用 MetaService/ConfigStore** 导致
的全局 rank 域污染，不是单机 memcache 不支持。

机制与证据：

1. memcache 客户端 rank 由 ConfigStore **自动排号**：空闲时 8 个 worker 拿 0–7；若已有别的作业在线
   （27 的 DSV4.1 P 腿占 0–7），单机 Qwen 的 8 个 worker 被顺延到 **8–15**（两次运行均如此）。
2. 失败路径：`smem_bm_init success` ×8 → `OpenDevice` rankId 8–15 → 之后无任何
   `HandleBmRegister` 到 MetaService、无 `init bm success`，worker 永久卡在
   `MemcacheBackend._setup_store`（`memcache_backend.py:275`）。
3. MetaService 重启（清空）不能解除：旧作业客户端会在 1 s 内自动重连并重新占号
   （08:53:45 一秒内 12 条 `BmRegister`，其中 rank 0/1/3/4 重复注册、`rebuild blob size` 1/3/4）。
4. 决定性对照（26）：
   - 停掉 27 P 腿 + 全新 MetaService：`OpenDevice` rank 0–7、8/8 `init bm success`、
     `Registering KV_Caches`、health 200，约 30–40 s；
   - 同一脚本不带 `ASCEND_GLOBAL_RESOURCE_CONFIG`（原 `qwen_single_uboe.sh`）同样 40 s 通过，
     说明该环境变量不是因素；
   - 共享 MetaService（27 P 腿在线）：同一脚本卡死。
5. `device_urma` 在独占 MetaService 下仍不通，但故障点不同：8 rank 全部 `OpenDevice` 成功（0–7），
   7 个 worker 停在 `smem_bm_join → SmemBmEntry::Join`（futex），仅 1 个完成 `InitBm`，
   无 peer/白名单报错。属 memfabric 默认 `device_urma` 选路（peer2net/CLOS）在单机不成立，
   与本次 rank 污染无关；绕过用 `TEST_MF_TRANSPORT_FULL_MESH=1` 或改 `device_uboe`。

**操作规则**：每个池化作业必须独占一套 MetaService/ConfigStore（独立端口或独立容器）。
同容器内 MetaService 是单例（`/tmp/mmc_meta_service.lock`），不能并行起第二个；
切换作业要停旧起新，并确认 MetaService 日志在新作业启动前没有 `HandleBmRegister`。

