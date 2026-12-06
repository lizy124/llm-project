# 2026-12-06 A5 4/2 rank HCCL Concur 建链缺陷复现与定位（26/27/28）

环境：A5 / Atlas 850，8×Ascend950DT，CANN 9.3.0，驱动 `npu-smi 25.6.rc3.1`，
镜像 `vllm-ascend:nightly-ci-main-a5-cann9.3.0_20261125184600-20261126-r190`。
目标：确认 12-02 在 28 上发现的「4 rank 子组 `AicpuAllGatherSoleMeshConcur` 第二路建链失败」
是否同样存在于 26/27，并在 27 上做绕过矩阵与更细的定位。

## 一句话结论

**26/27/28 三台全部复现，现象与 plog 签名完全一致**：8 rank 整组正常，4 rank 子组卡
`link_ready[3] connecting[3] total[6]`，2 rank 子组卡 `link_ready[1] connecting[1] total[2]`。
这是 A5 + CANN 9.3.0 +「仅板内 FullMesh、无 CLOS」拓扑下的平台级 HCCL 缺陷，不是 28 独有，
也与 rootinfo 版本无关（26 旧版 19328 B、27/28 新版 22440 B 均复现）。
**第二路走的是 `plane_clos_0`（出框 CLOS 平面）已由 HCCL plog 直接证实**（见下文「第二路定位」），
本机 CLOS 拓扑未配置（`found 0 peer2net edges`，`/etc/hixlep`、`/lib/route.conf` 为空）。
所有可尝试的 HCCL 环境开关（`HCCL_ALGO`、`HCCL_DETERMINISTIC`、`HCCL_INTER_HCCS_DISABLE`、
`HCCL_ALG_MULTIPLE_DIMENSION_SPLIT_RATIO`、`HCCL_OP_EXPANSION_MODE` 六个合法值、端口范围）均无效。
唯一可用路径是**避免 4/2 rank 子组**（DP8×TP1/EP8），或等 CANN/HCCL 修复。

## 机器状态（验证时）

| 机器 | 角色/占用 | 说明 |
|---|---|---|
| 26 | 我们的 **D 腿** | 容器 `pd26-norootinfo`；停服实测后已恢复 D，8/8 health=200；proxy 未启动 |
| 27 | **本次实验机** | 容器 `pd27-norootinfo`；P 腿已停，8 卡空闲；探针与脚本留在 `/tmp/` |
| 28 | 外部训练占用 | `ws28-large-factorial`（4 rank，占 NPU 4–7）；`pd28-norootinfo` 被其控制器停掉（NPU 0–3 保留） |
| 29 | 外部训练占用 | 容器 `vllm29` 内 `v7_four_tuning.scratch_rank`（8 rank，12:24 起）；按要求未扰动 |

拓扑条件（26/27 一致）：`/etc/hixlep` 为空目录、`/lib/route.conf` 为空 → 仅板内 FullMesh，无 CLOS 选路。

## 复现方法

探针与 12-02 在 28 上使用的完全一致（8 进程 torchrun）：

- `/tmp/hccl_probe_layout2.py`（扩展版：增加 2 rank 与 `all_gather_into_tensor` 模式）
- `/tmp/run_hccl_probe_algo4.sh`（环境变量基线 + 可选开关）

环境基线：

```text
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
HCCL_OP_EXPANSION_MODE=CCU_SCHED
HCCL_BUFFSIZE=1600
TASK_QUEUE_ENABLE=1
ASCEND_LOCAL_COMM_RES={"version":"1.3"}
OMP_PROC_BIND=false
```

运行方式：

```bash
docker exec -e PROBE_MODE=single4 -e PROBE_TIMEOUT=45 pd27-norootinfo \
  sh /tmp/run_hccl_probe_algo4.sh
```

## 结果矩阵

### 26 / 27 复现（列表版 `all_gather`，4096×7168 fp16）

| 场景 | 26 | 27 | 签名 |
|---|---|---|---|
| 8 rank 整组 | **PASS**（21 s） | **PASS**（17 s） | `AicpuAllGatherSoleMesh`，`channelNum[7]` |
| 4 rank 单组（single4） | **HANG** | **HANG** | `link_ready[3] socket_ok[0] connecting[3] total[6]` |
| 4 rank 两组并发（two4） | **HANG** | **HANG** | 同上 |
| 2 rank 单组（single2） | 未测 | **HANG** | `link_ready[1] socket_ok[0] connecting[1] total[2]` |

plog 计数（`algName[AicpuAllGatherSoleMeshConcur]` / `link_ready[...] total[6]`）：

| 机器 | `SoleMeshConcur` | `link_ready[3] ... total[6]` |
|---|---|---|
| 26 | 48 条（48 次出现） | **628 次** |
| 27 | 48 条 | **768 次** |
| 27（single2） | +12 条 | `link_ready[1] ... total[2]` **68 次** |

### 27 上的引擎/张量形态对照

| 场景 | 结果 | 说明 |
|---|---|---|
| 4 rank `all_gather_into_tensor`，4096 fp16（1-D 小张量） | **PASS** | 走 CCU 引擎，不产生 Concur 日志 |
| 4 rank `all_gather_into_tensor`，4096×7168 fp16（大张量） | **HANG** | 回落到 AICPU Concur 路径 |

### 绕过矩阵（27 实测；28 历史结果一并列出）

| 开关 | 取值 | 结果 |
|---|---|---|
| `HCCL_ALGO` | `allgather=level0:MESH` | 仍 Concur |
| | `allgather=level0:NA;level1:MESH` | 仍 Concur |
| | `allgather=level0:ring` | 仍 Concur |
| | `allgather=level0:NA;level1:ring` | 仍 Concur |
| | 无 op 前缀（`level0:MESH`） | 仍 Concur |
| `HCCL_DETERMINISTIC` | `true` / `strict` | 仍 Concur |
| `HCCL_INTER_HCCS_DISABLE` | `true` | 仍 Concur |
| `HCCL_ALG_MULTIPLE_DIMENSION_SPLIT_RATIO` | `0` / `1` | 仍 Concur（`1:1` 报 EI0001，要求单个非负整数） |
| `HCCL_OP_EXPANSION_MODE` | `AI_CPU` / `AICPU_TS` / `AICPU_CacheDisable` / `AIV` / `CCU_MS` / `CCU_SCHED` | 六值全部仍 Concur |
| `HCCL_NPU_SOCKET_PORT_RANGE`（28） | `16666-16690` | 仍挂 |

`CCU_MS_ONLY` / `CCU_SCHED_ONLY` 不是合法值；合法集合为
`[AI_CPU, AICPU_TS, AICPU_CacheDisable, AIV, CCU_MS, CCU_SCHED]`。

## 第二路定位：`plane_clos_0`（已验证）

### Entry log 建链细节（修正 12-02 的一个假设）

开启 `HCCL_ENTRY_LOG_ENABLE=1` 后抓到的建链细节：

1. 第二路的 jetty **创建和 import 都成功**：
   `RsUbCtxJettyCreate ... jettyCnt:2`、`RsUbCtxJettyImport ... import success`；
2. 第二路监听的本地地址与第一路**不同**：
   第一路 `::42:500:10:0:df32:1300` / `::44:...:1500` / `::46:...:1700`，
   第二路 `::3f:300:10:0:df32:cb02` / `::3f:300:10:0:df32:b02`；
   因此**不是**「同一本地地址 + 16666 端口二次绑定冲突」；
3. 真正卡住的是 operator 执行的 `HcclChannelAcquire`：3 条 channel ready，另 3 条永久
   `connecting`，第二路始终等不到对端握手。

### 直接证据：第二路 = `plane_clos_0`

27 的 plog 中，`RankGraphBuilder::AddPeer2NetLink` 把两路地址分别标注了 plane：

```text
level[1] netInstId[sp_0] rankId[3] planeId[plane_clos_0]
AddrStr[IpAddress[0000:0000:003f:0300:0010:0000:df32:cb02, AF=IPv6,
        addr=::3f:300:10:0:df32:cb02, scopeId=0x0]]

level[2] netInstId[cluster] rankId[3] planeId[plane_uboe]
AddrStr[IpAddress[0000:0000:0000:0000:0000:0000:1400:ec72, AF=IPv4,
        addr=20.0.236.114]]
```

第二路建链时的监听地址与 `plane_clos_0` 的地址完全一致：

```text
RsSocketListenBindListen: socket bind: family 10,
  addr ::3f:300:10:0:df32:cb02, port 16666
```

即 **Concur 的第二条链路走的是 `plane_clos_0`，即出框 CLOS 平面**。

### 配套证据

1. **驱动拓扑** `/usr/local/Ascend/driver/topo/950/atlas_950_1.json`：
   - net_layer 0：`PEER2PEER / 1DMESH`（板内全连接）；
   - net_layer 1–3：`PEER2NET / CLOS`（出框）。
   - die 0 的板内 FM 端口：`0/0, 0/3, 0/4, 0/5, 0/6, 0/7, 0/8`；
     CLOS 端口：`0/1, 0/2`（UDIE0）+ `1/0, 1/1, 1/2, 1/3, 1/5, 1/6`（UDIE1）。
2. **HCCL 拓扑描述里 CLOS 边为 0**：

   ```text
   [RankGraphBuilder][AddTopoDescFabricInfo]
     Processing rank 0 (localId: 0), found 0 peer2net edges
   ```

3. **本机没有 CLOS 配置**：`/etc/hixlep` 为空目录、`/lib/route.conf` 为空文件/空目录。
4. 第一路地址 `::42/44/46:500:...` 不在 `plane_clos_0` 列表中，属于板内 FM 路径，因此第一路可通。

### 结论边界

- **已验证**：第二路 = `plane_clos_0`（出框 CLOS 平面）；本机该平面没有拓扑描述
  （0 peer2net edges）、也没有 hixlep/route 配置，第二路握手无法完成。
- **仍属上游/外部**：CLOS 交换机侧物理是否可用，无法只从节点侧证明；需要网络侧或
  已完成 CLOS 配置的官方 a5-8 CI runner 佐证。但「本机这条平面不可用」已不是猜测。

## 影响

| 受影响对象 | 说明 |
|---|---|
| P4（DP4×PP2×TP1） | 4 rank DP 组列表版 AllGather 卡死，无法启动 |
| P9（TP2） | 2 rank 子组 1/2，实测 `EI0006` |
| N10/N11（4 rank 拓扑） | 同理会中招 |
| mooncake TP2/TP4 | 池服务能起，引擎卡在 `HcclAllGather` → `EI0006` |

## 结论与规避

1. **平台级缺陷，非机器个例**：26/27/28 全部复现，与 rootinfo 版本、机器编号无关；
   第二路已证实走 `plane_clos_0`，本机 CLOS 拓扑未配置。
2. **无环境变量可绕过**：HCCL 算法选择对 950 的 AICPU/CCU 路径不响应 `HCCL_ALGO`；
   强制引擎模式、确定性、端口范围、平面开关均无效。
3. **唯一可用路径**：避免 4/2 rank 子组，使用 DP8×TP1/EP8（8 rank 整组走单链路 SoleMesh）。
4. `all_gather_into_tensor` 仅在小张量（走 CCU）时可用；vLLM 的大激活/KV 张量仍会落到
   AICPU Concur 路径，不能作为通用规避。
5. 建议向 CANN/HCCL 反馈：为 4/2 rank 子组提供单链路算法开关，或修复 Concur 第二路建链。
   最小复现材料即本页探针 + plog + entry log。

## 复现物料与日志

远端（27 容器内）：

```text
/tmp/hccl_probe_layout2.py        # 扩展探针（world8/single4/two4/single2/two2/tensor4/tensor4_small）
/tmp/run_hccl_probe_algo4.sh      # 环境基线 + 可选 HCCL 开关
/root/ascend/log/run/plog/        # plog；AlgName/link_ready 证据
/root/ascend/log/run/device-*/    # entry log（device 侧）
```

关键 grep：

```bash
# 算法选择
grep -ho 'algName\[AicpuAllGather[A-Za-z]*\]' /root/ascend/log/run/plog/*.log | sort | uniq -c
# 建链状态
grep -ho 'link_ready\[[0-9]*\] socket_ok\[[0-9]*\] connecting\[[0-9]*\] abnormal\[[0-9]*\] total\[[0-9]*\]' \
  /root/ascend/log/run/plog/*.log | sort | uniq -c
# 第二路 plane 归属（应看到 plane_clos_0）
grep -h 'Add Peer2NetLink' /root/ascend/log/run/plog/*.log \
  | grep -o 'level\[[0-9]*\].*planeId\[[a-z0-9_]*\]' | sort | uniq -c
# 第二路监听地址（::3f:300 段）
grep -h 'RsSocketListenBindListen' /root/ascend/log/run/plog/*.log | grep '::3f:300'
# CLOS 边数量（本机为 0）
grep -h 'found 0 peer2net edges' /root/ascend/log/run/plog/*.log | head
```

关联文档：

- [20261202_p4_dp4_pp2_hccl_4rank_allgather_hang.md](../diagnostics/20261202_p4_dp4_pp2_hccl_4rank_allgather_hang.md)（12-02 28 上的首次定位与完整证据链）
- [20261204_pool_blockers_resolved_vs_open.md](../diagnostics/20261204_pool_blockers_resolved_vs_open.md)（阻塞清单）
- [20261206_HANDOVER_pool_validation.md](../20261206_HANDOVER_pool_validation.md)（现场交接）
