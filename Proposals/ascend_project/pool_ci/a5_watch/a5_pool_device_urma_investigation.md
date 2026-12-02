# A5 池化 `device_urma` 定位报告（背景 / 过程 / 证据 / 结论）

- 日期：2026-11-26
- 机器：CI 宿主 `lab-worker-a5-02`（Atlas 850，8×Ascend950DT，96 GiB/die）；同构复现见 §7.1（`.7` `lab-worker-a5-03`、`.5` `lab-worker-a5-01`、`6.3` `lab-worker-a5-04`）
- 驱动：`25.6.rc3.1` / ascendhal `7.35.23` / `V100R001C12SPC105B200`
- 镜像：`vllm-ascend:nightly-ci-main-a5-openeuler-cann9.3.0_20261113161300-20261118-r120`
  （CANN 9.3.0，`memfabric_hybrid 1.3.0`，`memcache_hybrid 1.3.0`）
- 目标：把 `AscendStoreConnector` + memcache `device_urma` 的池化 A 腿拉起来，并验证 16K 命中

---

## 1. 背景技术

### 1.1 KV Cache 池化与 AscendStoreConnector

vLLM-Ascend 的 KV 池把 KV cache 从单引擎 HBM 扩展到"池"（DRAM/远端），命中后可跳过 prefill。
PR e2e 用 A/B 腿对照：

- B 腿：不开池，只有本地 prefix cache，作为性能/正确性基线
- A 腿：开 `kv_transfer_config`，本地缓存为空时从池加载

连接器配置（本仓库 e2e 用例）：

```json
{"kv_connector":"AscendStoreConnector","kv_role":"kv_both",
 "kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"1",
 "use_layerwise":false,"load_async":false}}
```

`use_layerwise=false` 是 DSV4.1 / hybrid Mamba 的要求；`load_async=false` 保证 Mamba state 在
load 之后被复制，否则命中结果会静默错误。

关键指标（`/metrics`）：

| 指标 | 含义 |
|---|---|
| `vllm:prefix_cache_queries_total` / `_hits_total` | 本地前缀缓存查询/命中（token 数） |
| `vllm:external_prefix_cache_queries_total` / `_hits_total` | 向池子查询/命中 |
| `vllm:ascend_store_load_get_keys_total` | 从池子实际加载的 key 数 |
| `vllm:ascend_store_load_get_duration_seconds_count` | 加载次数 |
| `vllm:ascend_store_delayed_release_blocks` | 延迟释放块数 |

**lcm block**：池化路径按 `lcm(attention block, mamba page)` 对齐传输。Qwen3.8-27B 上
attention block 会被调到 896，所以 16,388 tokens 的 prompt 只有 `18 × 896 = 16,128` 可命中，
尾部 260 tokens 永不命中 —— 这正是 P9 的 `POOL_EXPECTED_HIT_TOKENS = 16128`。

### 1.2 memcache / memfabric-hybrid 体系

```
MetaService (mmc-meta.conf, 47001)
  └── ConfigStore (47002)
        └── LocalService × N（嵌入每个引擎进程，mmc-local.conf）
              └── SMEM → HYBM → 传输层（device_urma / device_sdma / ...）
```

- 元数据：`MMC_META_CONFIG_PATH`，启动 `python3 -c 'from memcache_hybrid import MetaService; MetaService.main()'`
- 本地服务：`MMC_LOCAL_CONFIG_PATH`，关键项
  - `ock.mmc.local_service.world_size`（本仓库用例写 256，只是上限）
  - `ock.mmc.local_service.protocol`：`device_urma`（A5 目标）、`device_sdma`（A3 本地 DMA）、
    `device_uboe`、`device_rdma`、`host_shm/host_tcp/host_urma/host_rdma`
  - `ock.mmc.local_service.dram.size`：本地 DRAM 贡献量
- 协议语义：A5 上只有 `device_urma` 走 UB；`device_sdma` 不经过 UB，不能作为 A5 兜底
- `mfcli` 是 memfabric 自带的传输 benchmark，用于在起池前判定数据面是否可用

### 1.3 HYBM / SMEM 调用栈

失败时统一收敛到：

```
smem_bm_create2
 └─ hybm_create_entity
     └─ InitTransManager
         └─ compose_transport_manager::OpenDevice(protocol)
             └─ device_urma_transport_manager::OpenEndpointResourcesLocked
                 ├─ BuildLocalEndpointDescLocked
                 │    └─ urma_topo_manager::GetPeer2NetEid(protocol=UB_CTP)
                 ├─ Prepare（与对端交换 mem key）
                 └─ WaitForChannelsReady
```

EID 概念：

- UB 端点用 128-bit **EID** 寻址，格式如 `0000:0000:003f:0300:0010:0000:df01:0b00`
- `plane_0` = CLOS 上行（跨板/跨节点）；`plane_1` = 板内 1D-mesh（die 间）
- `protocol` 数值：`256` = UB_CTP（`device_urma` 用），`512` = UBOE（`device_uboe`）
- `GetPeer2NetEid` 必须同时满足：topo 里有该协议的 `PEER2NET` 边 + 运行时 EID 与该边的端口有交集

### 1.4 驱动侧拓扑与 rootinfo（两者必须一致）

| 文件 | 作用 | 结构 |
|---|---|---|
| `/usr/local/Ascend/driver/topo/950/atlas_850_1.json` | 拓扑边描述 | `edge_list`：`PEER2PEER/1DMESH`（layer 0）、`PEER2NET`（layer 1 CLOS、layer 2 UBOE、layer 3 ROCE） |
| `/etc/hccl_rootinfo.json` | 每个 rank 的 EID/端口 | `rank_list[] → level_list[] → rank_addr_list[]`，含 `addr_type=EID`、`ports`、`plane_id` |

HCCL 与 HYBM 都读它们：HCCL 用 layer-0 mesh 做 TP，HYBM 的 `device_urma` 还需要 layer-1 CLOS
（`GetPeer2NetEid`）。**rootinfo 声明了 CLOS 层而 topo 没有对应边（或反之），HCCL 会报
`error code is 4 (internal error)`。**

检查命令：

```bash
urma_admin show          # 端点列表（全 ACTIVE 不代表 fabric 可用）
urma_admin show topo     # netlink 取拓扑，失败即 UB stack 未就绪
hccn_tool -t -ub_ping -i <npu> -src_eid <eid> -dst_eid <eid> -cnt 3 -pkt 1024
```

### 1.5 PD 分离 / HIXL（同一物理缺口）

PD 分离的 `MooncakeConnectorV1` 走 HIXL，本地端点来自：

- `ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'`：HIXL 按 rootinfo/topo 自动生成（A5 UB 路径）
- 或 `kv_connector_extra_config.ascend_local_comm_res_path`：读取
  `ub_endpoint_npu_<physical_id>.json`（RoCE 时填 host RoCE IP）

自动生成同样依赖 plane-0 CLOS，因此池化和 PD 在这台机器上卡在**同一个物理缺口**
（`CollectMinNetLayerClosLinks: No CLOS edge for npu_id=0`）。

---

## 2. 环境与初始异常

| 项 | 值 |
|---|---|
| `/etc/hccn.conf` | **0 字节**（2026-11-12 创建后未写入）→ 无 NPU 数据面 IP |
| `/etc/hixlep`、`/lib/route.conf` | 空目录 |
| `urma_admin show` | rc=0，26 个端点全 ACTIVE |
| `urma_admin show topo` | rc=1，`Failed to recv netlink msg` / `Failed to get topo info` |
| HugePages | `Total 0` |
| 容器 | `--privileged --net=host --ipc=host --shm-size=100g`，挂 firmware/driver/npu-smi/hccn.conf/mnt/share |

两次**外部**改动（非本次操作，均已记入操作日志）：

1. **2026-11-21 19:53–19:57**：`atlas_850_1.json` 从 18,687 B 缩到 15,407 B，
   删掉 8 条 `PEER2NET / layer=1 / CLOS / protocols=["UB_CTP","UB_MEM"]` 边（ports `0/1–0/8`），
   备份 `.bak.20261121195329` 仍在。同日 `/etc/hccl_rootinfo.json` 也被改。
2. **2026-11-26 10:44**：`/etc/hccl_rootinfo.json` 被重新生成（19,321 B，`e9b2c1a7…`），
   新增 `net_layer=1 / net_type=CLOS / plane_0` 层与 64 个 EID；但驱动 topo 仍是 44 条边。

---

## 3. 定位过程

| 时间 | 动作 | 结果 |
|---|---|---|
| 10:23–10:41 | 重新拉镜像 | `7022f3935bd7`，30.2 GB，digest 与昨日一致 |
| 10:41 | 建容器 `pool_validate_20261126` | 宿主 rootinfo 已丢失，只能把 `.bak`（`80b6a2de…`）拷入容器 |
| 10:44 | 宿主 rootinfo 重新出现 | 19,321 B / `e9b2c1a7…`，含 plane-0 EID |
| 10:51 | 改为**挂载** rootinfo（`-v`），重建容器 | 容器与宿主 md5、inode 一致 |
| 10:56 | 容器内回放原始 topo（52 条边）+ 挂新 rootinfo，起池化 | HCCL 通过；HYBM `Prepare success`、导入对端 10 GB、分配 66.9 GB DEVICE；随后 `WaitForChannelsReady` 永久 pending |
| 11:22 | `hccn_tool -t -ub_ping` 四组 | plane_1 双向 0% 丢包；plane_0 双向 **100% 丢包** |
| 11:39 | `mfcli` 8 卡 `device_urma` 打流（1.3.0） | 设备能打开，4 GB DRAM 段分配失败（`nr_hugepages=0`、`ulimit -l=64 MB`）；`trans` 该版本不支持 |
| 11:42 | 装 `memfabric-hybrid==1.5.0.dev20261124` | 成功；新 `mfcli` 支持 `--direction/--block-size`；与 `memcache_hybrid 1.3.0` 版本冲突（pip 警告） |
| 11:43–11:49 | 新版打流 | 被残留进程占用 12050（`result:-17`）；清理后仍 store 初始化失败 |
| 11:49 | 新建干净容器 `pool_mesh_20261126` + `TEST_MF_TRANSPORT_FULL_MESH=1` | 干净 1.3.0 环境 |
| 11:51 / 11:56 | 两次拉起失败 | 均为旧 worker 未清干净，`Free memory ... < 0.9`（差 0.3 GiB） |
| 12:00 | `docker restart` + 重挂 topo | 无残留进程 |
| 12:06 | 池化服务启动 | `Application startup complete`，`0.0.0.0:18001` |
| 12:1x | 16K 命中测试 | 冷 2.07 s → 热 0.16 s；本地命中 16,128；external=0 |

---

## 4. 逐层证据

### 4.1 第一层：topo 缺 CLOS 边

```
[HYBM urma_topo_manager.cpp:557] GetPeer2NetEid no peer2net edge, protocol=UB_CTP
[HYBM device_urma_transport_manager.cpp:546] get peer2net EID failed ret=-100
```
现场 topo 只有 28×PEER2PEER + 8×UBOE + 8×ROCE = 44 条边，没有 layer-1 CLOS。

### 4.2 第二层：rootinfo 缺 plane-0 EID

回放原始 topo（52 条边）后：

```
[HYBM urma_topo_manager.cpp:573] GetPeer2NetEid no EID with overlapping ports,
    protocol=UB_CTP ... netLayers=1
```
运行时 EID 只有 plane_1 的 `1/1–1/7`，CLOS 边要 `0/1–0/8`，无交集。

### 4.3 第三层：两文件补齐后，通道仍建不起来

新 rootinfo（含 plane-0）+ 原始 topo：

```
[HYBM ...] local endpoint address protocol=UBC_CTP phyDeviceId=0 rankId=1 eid=...df01:0b00
[HYBM ...] local endpoint address protocol=UBC_CTP phyDeviceId=1 rankId=0 eid=...df01:2b01
[HYBM ...] Prepare success, peer: 1
[HYBM ...] ImportRemoteMemKeysLocked imported mem ... size: 10737418240 (10 GB)
[HYBM ...] WaitForChannelsReady pendingPeerCount: 1, In Progress PeerRanks: [0]   ← 循环 5 分钟
```
副作用：两个 worker 进度不对称，一个已分配 66.9 GB DEVICE 段，另一个停在 22 GB（只有权重）。

### 4.4 `ub_ping` 判决（决定性）

| 方向 | src → dst | 结果 |
|---|---|---|
| dev0→dev1 | `df01:0b00` → `df01:2b01`（plane_0） | 3 发 0 收，**100% 丢包** |
| dev1→dev0 | `df01:2b01` → `df01:0b00`（plane_0） | 3 发 0 收，**100% 丢包** |
| dev0→dev1 | `df01:1200` → `df01:3201`（plane_1） | 3/3，avg 1.688 ms |
| dev1→dev0 | `df01:3201` → `df01:1200`（plane_1） | 3/3，avg 0.318 ms |

结论：**板内 mesh 正常（HCCL TP 能跑），CLOS 上行物理不可达**，所以通道永远建不起来。

### 4.5 EID 命名空间对照

- rootinfo / HYBM 使用 `df01:*`（如 `df01:0b00`、`df01:2b01`）
- `urma_admin show` 只列出 `df08:*` 与 `df0a:*`（各 13 个），`df01` 出现 0 次
- 说明 rootinfo 的 plane-0 EID 是"理论上"的地址，设备侧不可达

### 4.6 `mfcli` 打流

- 1.3.0：`--device` 只接受单个起始 id，无 `--direction/--block-size`；8 卡跑到 4 GB DRAM 段
  分配失败（hugepage 不可用 + `ulimit -l 64 MB`），真实 rc=1
- 1.5.0：CLI 对齐；但本机 8 卡场景仍受 12050 端口残留、store 初始化影响
- `device_sdma` 可初始化（本地 DMA），但不能作为 A5 证据

### 4.7 运维坑（排查中被踩到）

- `pgrep -f 'vllm serve'` 会匹配到自身 `bash -c` 命令行 → "已在运行"假阳性
- `docker exec` 看到的 PID 与宿主 PID 不同（容器 PID 命名空间），按宿主 PID 清理会漏
- `timeout docker exec ... | tail` 的 `rc` 是 `tail` 的，不是被测程序；打流退出码必须单独取
- `kill` 父进程后 `mfcli`/`vllm` 的子进程可能存活，需要按端口/进程树清理，或直接
  `docker restart` 容器
- 16K 前的 warmup/旧 worker 会占 15–20 GiB HBM，导致新服务 `Free memory < 0.9 * total`

---

## 5. 突破：`TEST_MF_TRANSPORT_FULL_MESH=1`

现象对比（同一容器、同一 topo/rootinfo 组合）：

| | 默认 | `FULL_MESH=1` |
|---|---|---|
| 端点构建 | `GetPeer2NetEid` → 依赖 plane-0 CLOS | 跳过 peer2net |
| 内存注册 | 2 个 rank | **8 个 localId（0–7）全部注册**：`registerMem len=66999812096` |
| 通道 | `WaitForChannelsReady` 永久 pending | 正常完成 |
| 启动 | 失败 | `Application startup complete`（18001） |

推断：full-mesh 模式用板内 mesh 直接把 8 个 die 组成全连接，不再要求 CLOS 上行，因此绕开了
物理缺口。适用于"单机、只用板内 UB"的场景，但**不等于**原生 `device_urma` 跨节点能力可用。

---

## 6. 16K 命中实测（单引擎）

Prompt 16,388 tokens（block=128，lcm=896，理论 16,128）。

| 请求 | 耗时 | 说明 |
|---|---|---|
| 第 1 次（冷） | 2.07 s | 池查询 16,705 tokens，miss，prefill 后写入 |
| 第 2 次（热） | 0.16 s | 本地前缀命中 16,128 tokens（98.4%） |

计数器：

| 指标 | 值 |
|---|---|
| `prefix_cache_queries_total` | 32,833 |
| `prefix_cache_hits_total` | **16,128** |
| `external_prefix_cache_queries_total` | 16,705 |
| `external_prefix_cache_hits_total` | **0** |
| `ascend_store_load_get_keys_total` | **0** |

解释：同引擎内第二次请求已被本地前缀缓存覆盖，池子没有被读。该镜像 HTTP 不暴露
`/reset_prefix_cache`（404），所以单引擎无法制造"本地为空、池中有"的场景；
真正的池命中需要第二个引擎（本地缓存为空）共享同一个 MetaService/ConfigStore。

---

## 7. 结论

1. **三层根因依次收敛**：topo 缺 CLOS 边（人工改动）→ rootinfo 缺 plane-0 EID → CLOS 物理不可达。
2. **决定性证据是 `ub_ping`**：plane_0 100% 丢包、plane_1 0% 丢包；`urma_admin show` 全 ACTIVE
   只是端点列表，不代表 fabric 可用。
3. **`FULL_MESH=1` 可以绕过 CLOS 把单机池化拉起来**，16K 请求本地前缀命中 16,128（98.4%）。
4. **对 PR 的意义**：`ensure_memcache_transfer("device_urma", …)` + `ensure_hixl_topology()` 两个
   gate 保留（机器真不可用时快速带签名 skip，而不是让 DP worker 挂到 job 超时）；同时 P9 通过
   `TEST_MF_TRANSPORT_FULL_MESH=1` 可在 A5 上真正跑通（gate rc=0），`device_sdma` 不能当 A5 兜底。
5. **对 CI 的影响**：P2/P4/P7/P8（a5-8）与 P9（a5-2）都会遇到同一物理缺口；P9 已用环境变量绕过
   并验证闭环，原生 `device_urma`（跨节点 CLOS）仍需机器侧补齐后才能恢复。

## 7.1 三台机器复现（`.6` / `.7` / `.5`）

同一套失败模式在三台 CI 机器上完全一致：

| 机器 | 硬件 | 宿主现状 | 结果（均带 `FULL_MESH=1`） |
|---|---|---|---|
| `.6` `lab-worker-a5-02` | 8×Ascend950DT，96 GiB/die | `hccn.conf` 0 B；`/etc/hixlep`、`/lib/route.conf` 空；rootinfo 无 plane_0；topo 44 边 | 单引擎 16K：冷 2.07 s / 热 0.16 s，命中 16,128 |
| `.7` `lab-worker-a5-03` | 8×Ascend950DT，96 GiB/die | 同构 | 单引擎冷 19.36 s / 热 0.16 s；**两引擎池命中 16,128 / 0.44 s** |
| `.5` `lab-worker-a5-01` | 8×Ascend950**PR**，128 GiB/die | 同构（rootinfo `635da2ed…`、topo `0764e9ff…`，均只有 plane_1 / 44 边） | gate rc=0（device 0：4.76/5.03 GB/s）；单引擎冷 19.03 s（重启后 2.08 s）/ 热 0.19 s；**两引擎池命中 16,128 / 0.48 s** |
| `6.3` `lab-worker-a5-04` | 8×Ascend950**PR**，128 GiB/die | 同构（rootinfo `18e6e276…` 仅 plane_1、topo `eed1e8c3…` 44 边，且**无 topo 备份**） | **零回放**（只用宿主现状文件 + env var）：单引擎冷 18.44 s / 热 0.19 s，命中 16,128；**两引擎池命中 16,128 / 0.48 s** |

## 7.2 绕行方案到底做了什么（重要）

“验证闭环”不等于“机器修好”。`.5` 上服务能起来、两引擎池命中成立，靠的是三件事：

1. `TEST_MF_TRANSPORT_FULL_MESH=1`：HYBM 跳过 `PEER2NET/CLOS`，改为板内 8 个 die 做 full mesh
2. **容器内** `mount --bind` 回放原始 52 边 topo（如 `.5` 的 `atlas_850_1.json.bak.20261121194649`）
3. **容器内**只读挂载含 plane_0 的 rootinfo 备份（如 `.5` 的 `hccl_rootinfo.json.bak.20261121194618`）

宿主机改动：**没有**。

- `.5` 全程 md5 未变：`/etc/hccl_rootinfo.json` `635da2ed…`、驱动 topo `0764e9ff…`
- `.6` / `.7` 同样未改（各自 md5 见 `ci_machine_operation_log.md`）
- `/etc/hccn.conf`、`/etc/hixlep`、`/lib/route.conf` 均未触碰
- 第 2、3 条只存在于容器命名空间，容器删除即消失；宿主上只新增了容器、镜像和
  `/mnt/share/tmp_validation/*` 临时目录

**边界已实测（2026-11-26，`6.3`）**：只用 `TEST_MF_TRANSPORT_FULL_MESH=1`、完全使用宿主当前的
rootinfo（仅 plane_1）和 44 边 topo、不做任何回放，引擎与池命中均正常（单引擎 16,128；两引擎
16,128 / 0.48 s）。因此 CI 上 P9 只依赖该环境变量，不需要任何宿主文件前置改动。

PR 侧已把 `TEST_MF_TRANSPORT_FULL_MESH=1` 写进 P9 的 `@patch.dict`（commit `62c198191`），
因此 CI 上 P9 只依赖该环境变量，不再依赖任何宿主文件回放。

## 8. 机器侧待办（需负责人确认）

- 恢复/复核 `/usr/local/Ascend/driver/topo/950/atlas_850_1.json`（备份在 `.bak.20261121195329`）
- 确认 `/etc/hccl_rootinfo.json` 的 plane-0 EID 是否对应真实设备；`urma_admin show` 里没有 `df01:*`
- 补齐 UB CLOS 组网（`/etc/hixlep`、`/lib/route.conf`、`hccn.conf` IP、交换侧配置）
- 若只需单机验证，可在用例/CI 中显式声明 `TEST_MF_TRANSPORT_FULL_MESH=1`

## 9. 附录

关键路径：

```
/mnt/share/tmp_validation/pool_validation_20261126/   # .6 首个容器脚本与日志
/mnt/share/tmp_validation/pool_mesh_20261126/         # .6 FULL_MESH 容器脚本、serve.log、hit_test.py
/mnt/share/tmp_validation/pool_validation_a5_03/      # .7 两引擎池命中脚本与日志（已删除）
本地归档：pool_ci/a5_watch/a5_03_pool_validation_20261126/   # 上述 .7 目录（16 文件，md5 已核对）
/mnt/share/tmp_validation/pool_validation_a5_01/      # .5 单/两引擎验证脚本与日志、cache
/mnt/share/tmp_validation/pool_validation_a5_04/      # 6.3 零回放验证脚本与日志（已删除）
本地归档：pool_ci/a5_watch/a5_04_pool_validation_20261126/ # 上述 6.3 目录（20 文件，md5 已核对）
/usr/local/Ascend/driver/topo/950/atlas_850_1.json    # 驱动拓扑（被外部改过）
/etc/hccl_rootinfo.json                               # rank EID 表（被外部重生成）
```

参考：

- `vllm-ascend/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md`
- `vllm-ascend/docs/source/getting_started/installation.md`（UB stack / `urma_ping` 判定）
- `vllm-ascend/docs/source/tutorials/features/pd_disaggregation_mooncake_multi_node.md`（HIXL 端点文件）
- 操作与回滚记录：`pool_machine_validation/ci_machine_operation_log.md`（OP-010～OP-013、OP-101～OP-108、OP-201～OP-210）
