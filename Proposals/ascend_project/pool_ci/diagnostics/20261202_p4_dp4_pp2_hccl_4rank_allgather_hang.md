# 2026-12-02 P4（DP4×PP2×TP1）启动卡死定位：4 rank DP 组 AllGather 建链缺陷

环境：宿主 `195.121.12.28`，容器 `pr22953-dsv41`，8×Ascend950DT（`npu-smi 25.6.rc3.1`，
CANN 9.3.0）。

目标：把 P4 池化看护用例从 `DP4×TP2` 调整为 `DP4×PP2×TP1`（不启用 DSpark，保留池化/非池化
A/B 对照），验证 PR #24033 的池化能力。

## 一句话结论

P4 卡死与池化、DSpark、PP 收发无关，根因是 **HCCL 对 4 rank DP 组执行列表版 `all_gather`
时选择了 `AicpuAllGatherSoleMeshConcur`（每个对端 2 条链路），第二路链路永远建不起来
（`link_ready[3] connecting[3] total[6]`）**，导致所有 worker 停在 `profile_run` 末尾的
`torch.accelerator.synchronize()`。8 rank 整组 `all_gather` 实测正常，4 rank 组必现；
在“单机 8 die、只有板内 full-mesh、无 UB CLOS”的环境下这条多链路路径不可用。

补充（2026-12-03，池化侧全量验证）：本机参数面 236 数据面健康（URMA 跨节点 88–89 GB/s），
但池化两条后端都未在默认参数面路径上打通 —— memcache 仅 `TEST_MF_TRANSPORT_FULL_MESH=1`
可跑通（同环境 642.48 s 验证过）；P2 按 mooncake 后端能起服务、能推理，但写池 `PutEnd=0`、
`TRANSFER_FAIL (-800)`，写读未打通。故障在软件选路/传输层，不在物理网络。

补充（2026-12-04，双机 1P1D 实测）：27=P、28=D 的双机 mooncake 池化 1P1D，**管理网控制面
已全部打通**（proxy→P、P/D 的池客户端注册、P prefill 返回 200），但 **KV 数据面仍被
ub_ctp/EID 阻塞**：D 从 P 拉 KV 时 `Channel Create failed`——HIXL 使用 rootinfo 中的
`df33/df32` EID，硬件实际端点是 `df38/df3a`，33 s 超时后 proxy 返回 500。跨机池化因此仍不可
验证，**让 rootinfo/topo 的 EID 与实际端点对齐是跨节点池化的关键前置**（详见“双机 1P1D 实测”）。

> **⚠️ 2026-12-04 晚重要更正（覆盖上面这段 12-04 双机结论）**
>
> 1. 跨机 KV 失败的根因**不是** rootinfo EID 代差。真因是容器内 HIXL 调用宿主驱动
>    `hccn_tool` 时 glibc 不兼容、执行失败 → `GenDefaultUboeEndpointConfig` 生成 UBoE 端点
>    失败 → Mooncake TE 初始化返回 -1。`df33` 由 HIXL/驱动运行时动态生成，与 `df38/df3a`
>    对不上只是表象；去掉容器 rootinfo 映射后现象完全不变。
> 2. 修复：容器内用**只读 `hccn_tool` shim** 覆盖（数据源为挂载的 `/etc/hccn.conf`，
>    精确模拟 `hccn_tool -g -ip -i <dev> -d bond<dev>`），容器仍不映射
>    rootinfo / hixlep / route.conf。修复后 27/28 qwen3.8 1P1D + mooncake UBoE 池化
>    读写已跑通（master Keys 增长、`external_prefix_cache_hits_total=2560`、
>    3k prompt 2.85 s → 1.24 s）。
> 3. 2026-12-04 晚用 26(D)/27(P) + DSV4.1-Flash 复测通过：16/16 端点、池写 keys 0→23、
>    冷 rank 池读 2944/3045 token（`ascend_store_load_get_keys_total=23`）。
> 4. 新增红线：DP8/EP8 下**禁止直连单个 DP rank**（7100–7107），会触发 EP all-to-all
>    失步死锁；请求只能经 proxy。
>
> 详细步骤、数据与脚本见 `20261204_pool_watch_key_operations_runbook.md` 第 4.1、8 节；
> 本文末「双机 1P1D 更正与 26/27 DSV4.1 复测」有摘要。

> **⚠️ 2026-12-06 重要补充（第二路已定性）**
>
> 1. 26/27 用同一份探针复现，签名完全一致（4 rank `total[6]`，2 rank `total[2]`）。
> 2. 第二路走的是 **`plane_clos_0`（出框 CLOS 平面）**：HCCL `RankGraphBuilder::AddPeer2NetLink`
>    明确把 `::3f:300:10:0:df32:xxxx` 标为 `planeId[plane_clos_0]`，第二路
>    `RsSocketListenBindListen` 用的正是这组地址。
> 3. 旧假设「同一地址 + 16666 端口二次绑定冲突」已被推翻：第二路使用另一组本地地址
>    （`::3f:300:...` vs `::42/44/46:500:...`），且 jetty 创建/import 均成功，
>    卡点在 `HcclChannelAcquire` 的第二路握手。
> 4. 26/27/28/29 的 8 个出框口**物理未连线**，配置 `/etc/hixlep` + `/lib/route.conf`
>    也无法解决；可行路径是避免 4/2 rank 子组（DP8×TP1/EP8）、换 CLOS 已连线机器，
>    或等 HCCL 在 CLOS 不可用时回退单链路/快速报错（算法选择与容错缺陷，不涉及物理修复）。
> 5. 正向对照：PR #24033 中另一台 8×Ascend950PR（CLOS 端点/路由已配置）用同一份探针，
>    4 rank / 2 rank 均 PASS（`socket_ok[6] connecting[0] total[6]`）。
>
> 完整实验矩阵与 plog 证据见
> `../pool_machine_validation/20261206_a5_hccl_4rank_concur_validation.md`。

## 时间线（容器时间 2026-12-02）

| 时间 | 动作 | 结果 |
|---|---|---|
| 20:01 | 启动 P4 PP2 最小配置（`p4_pp2_run3.log`） | 8 worker 正常拉起 |
| 20:04:44 | PP1 编译 + warmup 完成 | 日志 `Initial profiling/warmup run took 0.51 s` |
| 20:04:45 | PP1 的 4 rank DP 组 AllGather 开始建链（`group_name_61`） | `HcclChannelAcquire channelNum[6] engine[AICPU_TS]`，此后无 success |
| 20:04:55 | PP0 编译 + warmup 完成 | `Initial profiling/warmup run took 0.76 s` |
| 20:04:55 | PP0 的 4 rank DP 组 AllGather 开始建链（`group_name_59`） | 6 条 LinkInfo 登记完毕，仅 3 个 jetty |
| 20:04:56 起 | 建链状态 | `link_ready[3] socket_ok[0] connecting[3] abnormal[0] total[6]`，每秒重试直到被人工终止 |
| 20:09 | `py-spy dump` 8 个 worker | 全部停在 `GPUModelRunner.profile_run` → `torch.accelerator.synchronize()`，native 为 `eventfd_read` |
| 20:15 左右 | 人工终止 run3，清理 worker/MetaService | NPU 释放 |
| 20:16–20:42 | 独立 HCCL 探针复现与规避实验 | 见下文矩阵 |

## 证据链

### 1. vLLM 侧：8 个 worker 停在同一位置

8 个 worker（`DP0..3_PP0/PP1`）主线程栈完全一致：

```text
synchronize (torch/accelerator/__init__.py:262)
GPUModelRunner.profile_run (vllm/v1/worker/gpu/model_runner.py:1101)
NPUModelRunner.profile_run (vllm_ascend/worker/v2/model_runner.py:901)
NPUWorker.determine_available_memory (vllm_ascend/worker/worker.py:813)
```

说明卡点在 `_dummy_run` 之后、设备同步处，不是在 PP 收发、采样或 KV 分配阶段。

### 2. HCCL plog：卡在 4 rank DP 组的双链路 AllGather

PP0 侧（`/root/ascend/log/run/plog/plog-57701_20261202200301065.log`）：

```text
HcclAllocAlgResourceAICPU ... algName[AicpuAllGatherSoleMeshConcur], channelNum[6]
Entry-HcclChannelAcquire channelNum[6], engine[AICPU_TS] group[group_name_59]
[LinkInfo]userRank[0] remoteRank[1] ... channel[1/6]
[LinkInfo]userRank[0] remoteRank[2] ... channel[2/6]
[LinkInfo]userRank[0] remoteRank[3] ... channel[3/6]
[LinkInfo]userRank[0] remoteRank[1] ... channel[4/6]
[LinkInfo]userRank[0] remoteRank[2] ... channel[5/6]
[LinkInfo]userRank[0] remoteRank[3] ... channel[6/6]
DevUbConnection][SetJettyInfo] jettyId[11000], dieId[1], funcId[5]
DevUbConnection][SetJettyInfo] jettyId[11001], dieId[1], funcId[5]
DevUbConnection][SetJettyInfo] jettyId[11002], dieId[1], funcId[5]
PrintChannelStatusDistribution ... link_ready[3] socket_ok[0] connecting[3] abnormal[0] total[6]
```

- `channel[1..3]` 是对 3 个对端的第一路，`channel[4..6]` 是第二路；
- 只有第一路拿到 3 个 jetty，第二路没有 jetty、没有握手、没有报错；
- 状态永久停在 `3/6`。

PP1 侧（`plog-57702_20261202200301071.log`）同样在 `group_name_61` 卡住，说明两个 PP stage
的 4 rank DP 组同时中招：

```text
Entry-HcclChannelAcquire channelNum[6], engine[AICPU_TS] group[group_name_61]
（此后无 acquire success）
```

### 3. 独立探针复现（不涉及 vLLM / PP / 池化）

探针：`/home/pr22953-dsv41/logs/hccl_probe_layout.py`，8 进程，模拟 PP0/PP1 的两个 DP 组：

- `even = [0,2,4,6]`，`odd = [1,3,5,7]`；
- 列表版 `dist.all_gather`（hidden_states 形状 `[4096, 7168]`，fp16）。

| 场景 | 结果 |
|---|---|
| 8 rank 整组列表版 `all_gather` | **PASS** |
| 只让 `[0,2,4,6]` 一组做列表版 `all_gather`（另一组等待） | **HANG** |
| 两个 4 rank 组同时做列表版 `all_gather` | **HANG** |
| 4 rank 组做 `all_gather_into_tensor`（4096 fp16） | **PASS**（HCCL 选 CCU 引擎，3 channel） |

结论：触发条件是 **4 rank 组本身**，与两组并发无关；同一 4 rank 组换 `all_gather_into_tensor`
可以通信，说明不是“4 卡不能通信”，而是列表版 `all_gather` 选到的 Concur 双链路算法建链失败。

### 为什么 8 rank 不受影响

8 rank 整组实测通过，plog（`plog-67648_20261202211827345.log`）显示它根本没有走 Concur：

```text
# 协商阶段
algName[AicpuAllGatherSoleMesh], channelNum[7]        # 7 个对端 × 1 条
SetJettyInfo ... jettyId[11065] .. [11071]            # 7 个 jetty 全部创建
HcclChannelAcquire ... channelNum[7] ... acquire channel success

# 正式 AllGather
HcclChannelAcquire channelNum[7], engine[CCU] group[group_name_0]
HcclChannelAcquire ... acquire channel success, channelNum[7]
```

对比 4 rank 组：`AicpuAllGatherSoleMeshConcur`、`channelNum[6]`（3 个对端 × 2 条），只拿到 3 个
jetty。即：

| 组规模 | 算法 | 链路 | 结果 |
|---|---|---|---|
| 8 rank（全 die 组） | `AicpuAllGatherSoleMesh` / CCU | 7 对端 × 1 条 | 通过 |
| 4 rank（子组） | `AicpuAllGatherSoleMeshConcur` | 3 对端 × 2 条 | 第二路失败（3/6） |
| 2 rank（子组） | `AicpuAllGatherSoleMeshConcur` | 1 对端 × 2 条 | 第二路失败（1/2） |

触发的是 HCCL 对**小组**的多链路（Concur）算法选择，不是通信规模本身；8 rank 走的是单链路
路径，因此不会遇到第二路建链问题。

### 4. 第二路链路失败的细节

单组探针（`plog-65582_20261202203223351.log`）：

1. 协商阶段先建 3 条监听（不同本地 UB 地址，均 `port 16666`）全部成功，拿到 jetty
   11039–11041；
2. 正式 AllGather 申请 6 条 channel，只拿到 jetty 11042–11044（3 个）；
3. 第二路对 `::46:...1700`、`::42:...1300` 等**已监听的同一地址**再次
   `RaSocketListenStart`，之后没有 `listen the port ... success`；
4. 约 120 s 后才开始向对端重试 `RaSocketBatchConnectAsync`（tag `*_detect_0`），始终无法建立；
5. 最终状态一直为 `link_ready[3] connecting[3]`；探针 75 s 超时后被强制终止。

对照：两个进程误用同一 device 时，HCCL 会直接报：

```text
Communication_Error_Bind_IP_Port(EI0020): ... IP ... and port 16666 have already been bound.
Solution: ... configure the port range using HCCL_NPU_SOCKET_PORT_RANGE
```

说明“同一地址 + 端口 16666 被二次绑定”在这套 HCCL 中确实是已知约束。

> 2026-12-06 复测更正：26/27 的 entry log 显示第二路使用的是另一组本地地址
> （`::3f:300:...`），并非上面 12-02 观察到的「同一地址二次 listen」；
> 因此该条不再作为第二路失败的原因。

## 根因判断

### 已确定

1. P4（DP4×PP2×TP1）当前无法启动，卡点唯一且稳定：4 rank DP 组的列表版 `all_gather` 建链。
2. 该问题与池化（Memcache）、DSpark、PP 的 send/recv、KV 分配均无关；探针完全不启动 vLLM
   即可复现。
3. 8 rank 整组正常、4 rank 组必现；`all_gather_into_tensor` 仅在小张量（走 CCU）时正常，
   4096×7168 大张量仍会回落 AICPU Concur 并挂起（2026-12-06 在 27 复测）。
4. 失败发生在 HCCL 内部（Concur 算法的第二路 channel），不是 vLLM 调用错误。

### 已定性（2026-12-06 更新）

- **第二路 = `plane_clos_0`（出框 CLOS 平面）**：HCCL `RankGraphBuilder::AddPeer2NetLink`
  明确把 `::3f:300:10:0:df32:xxxx` 标为 `planeId[plane_clos_0]`，第二路
  `RsSocketListenBindListen` 用的正是这组地址。
- **旧的「同一地址 + 16666 端口冲突」假设被推翻**：26/27 的 entry log 显示第二路使用
  与第一路不同的本地地址（`::3f:300:...` vs `::42/44/46:500:...`），且第二路 jetty
  创建/import 均成功，卡点在 `HcclChannelAcquire` 的第二路握手。
- **26/27/28/29 的出框 CLOS 口物理未连线**，因此即使配置 `/etc/hixlep` + `/lib/route.conf`
  也无法建立第二路；「配置 CLOS」不是这四台机器的可行绕过。
- **正向对照**：PR #24033 中另一台 8×Ascend950PR（CLOS 端点/路由已配置）用同一份探针，
  4 rank / 2 rank 均 PASS（`socket_ok[6] connecting[0] total[6]`）。

详见 `../pool_machine_validation/20261206_a5_hccl_4rank_concur_validation.md`。

## 已尝试的规避（均无效）

| 配置 | 结果 |
|---|---|
| `HCCL_OP_EXPANSION_MODE=CCU_SCHED`（默认） | HANG |
| `HCCL_OP_EXPANSION_MODE=AIV` | HANG |
| 不设置 `HCCL_OP_EXPANSION_MODE` | HANG |
| `HCCL_NPU_SOCKET_PORT_RANGE=16666-16690` | HANG（监听地址变多，但第二路仍不 ready） |
| `HCCL_DETERMINISTIC=1` | 启动报错：取值应为 `false/true/strict`（未继续测 `true`） |

### UBoE 路径实测与参数面数据面复核（2026-12-03）

**UBoE 池化用例**

- 配置：去掉 `TEST_MF_TRANSPORT_FULL_MESH`，改为
  `ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["uboe:device"]}'`；
- P2（DP8×TP1）的传输门禁 `mfcli benchmark --protocol device_urma` 3 次全部失败：
  1 次 120 s 超时，2 次 config store/`bm.initialize` 失败；pytest 最终 `1 skipped`（345.7 s）；
- 对照：同一临时用例改回 full mesh 后完整通过（`1 passed, 642.48 s`，门禁第 3 次通过），
  说明环境与用例本身正常。**UBoE 失败的直接原因是 mfcli 门禁的 config store（127.0.0.1:12050）
  初始化/残留问题，而非参数面物理不通**（见下）。

**手动复跑 mfcli（2026-12-03 19:48，无 full_mesh，决定性）**

清理 `mfcli` 残留后在容器 `pr22953-dsv41` 内原样复跑门禁命令：

```text
MF_HYBM_ENABLE_4K_PAGE=1 timeout 150 mfcli benchmark --protocol device_urma \
  --device 0 --local-rank-size 8 --copysize 2097152 --copy-count 10 read
```

结果（rc=124，150 s 超时）：

- 不再出现 config store/`bm.initialize` 报错，说明 12050 失败是首次 120 s 超时后的
  **残留次生故障**，不是永久问题；
- 卡在 **SMEM group manager 建链**：8 个 rank 的全部对端组合（56 条）反复打印
  `[GM][Server][Event] link degrade to IDLE after 10 retries, src=X tgt=Y`，
  最后 `LinkBrokenHandler link broken ... remove rankId`，直到超时。

结论：**参数面物理数据面通（perftest 88–89 GB/s），但 memfabric/HYBM 默认的
`device_urma` 选路（peer2net/CLOS）在本机不成立** —— 默认模式下 8 个 die 之间的
SMEM 链路全部建不起来；`TEST_MF_TRANSPORT_FULL_MESH=1` 跳过 peer2net 选路后才能通过。
这与 rootinfo 的 plane_0 EID（`df33`）与实际端点（`df38/df3a`）不一致、
运行时端点与 CLOS 边端口无交集的历史证据一致。
【2026-12-04 晚更正：对 HIXL/mooncake 路径，“EID 不一致”已被证伪为真因（见文首更正块）；
memcache 的 SMEM/`device_urma` 建链问题另属 memfabric 选路，不受该更正影响。】

**mooncake 池化后端可行性（2026-12-03）**

- 代码路径：`AscendStoreConnector(backend="mooncake")` → `mooncake_backend.py` →
  `mooncake.engine.TransferEngine.initialize(host, "P2PHANDSHAKE", "ascend", device)`；
  `MooncakeBackend` 强制 `protocol == "ascend"`，其它协议直接 `NotImplementedError`。
- 即 mooncake 在 Ascend 上**不走自己的 RDMA/RoCE**，底层仍是 HIXL/UB，与 memcache 的
  `device_urma` 共享同一套 UB 拓扑依赖；区别只是故障点从 SMEM GM 建链换成 HIXL 端点/topo。
- 环境现状（2026-12-03 实测更新）：
  1. 初始镜像未预装 mooncake；已从本机缓存 wheel 安装 `0.3.13`（Ascend 版）到测试容器
     `pr22953-dsv41`，`engine + store` 导入正常；
  2. `urma_admin show topo` 在宿主机和容器内均失败
     （`Failed to recv netlink msg` / `Failed to get topo info`），HIXL 门禁会 skip；
     但实测 mooncake `TransferEngine` **不依赖**该 topo 查询（见下）。
- P2 的目标后端是 **mooncake**；当前代码 `POOL_KV_TRANSFER_CONFIG.backend` 暂为 `memcache`，
  属于待对齐实现，不作为阻塞表的分类依据。
- `ASCEND_GLOBAL_RESOURCE_CONFIG` 存在时走 store 独立 TE（dual-protocol/RoCE store）路径，
  当前未验证，不能作为现成方案。

**mooncake 池化后端实测（2026-12-03，P2 改为 backend=mooncake）**

- 依赖：`mooncake-transfer-engine 0.3.13`（manylinux_2_35，374 MB，含 `AscendDirectTransport`）；
  0.3.14 / 0.3.13.post1 是 CUDA 版（`libcudart.so.12` 缺失），A5 不可用。
  注意：0.3.14 残留的 `mooncake/_store*.so` 会与新包 lib 产生
  `undefined symbol ... setup_internal(...bib)` ABI 冲突，重装 0.3.13 清除后正常。
- `TransferEngine.initialize(host, "P2PHANDSHAKE", "ascend", "")` 单进程实测 **ret=0**，
  `adxl engine` 初始化成功，**不依赖 `urma_admin show topo`**（该命令在 A5 仍失败）。
- P2 临时用例 `test_deepseek_v4_1_pool_mooncake_tmp.py`（backend=mooncake，
  master `mooncake_master` + `P2PHANDSHAKE` + protocol=ascend）实测：
  池服务、8 卡模型加载、推理均可启动，跑到 P2 R2；但写入池时 96/96 keys 全部失败：
  `TRANSFER_FAIL (Transfer 0 failed)`，`error_codes=[-800]`，
  最终 `external hit=0`、H1 断言失败、`label=POOL_DEFECT`（465 s）。
- 结论：**mooncake 后端比 memcache 走得远（服务能起、能推理），但池写数据面传输失败，
  当前仍不可用**；故障点在 TransferEngine 的 PUT 传输，而非 SMEM GM 建链。
- mooncake master 日志分段证据（`/tmp/vllm_ascend_single_node_kv_pool/dsv4_1_dp8_dspark_mooncake_a/mooncake.log`）：
  - `Keys: 128`、`Mem Storage: 16.22 MB / 32.00 GB`：PutStart 已成功分配 key 与内存；
  - `Batch PutStart: Req=0.10/0.10/0.80, Item=9.60/35.20`（部分成功）；
  - `Batch PutEnd: Req=0.00/0.00/0.00, Item=0.00/0.00`（**从未成功**）；
  - `PutRevoke: Item=6.40/6.40`，Keys 由 128 降回 32；
  - 大量 `info=object_already_exists`（R2 重写 R1 的 key）。
  → 元数据/分配链路通，卡在「客户端 TE 把 KV 数据从 NPU 传到 segment」的 transfer 阶段。
- 下一步定位：`GLOG_v=1` + `MC_TE_METRIC=1` 复跑抓 transfer 细节，重点查 8 个客户端
  `register_buffer` 与 store replica segment 的寻址/端口。

**机器现状（2026-12-03 验证结束时）**

| 机器 | 状态 |
|---|---|
| 195.121.12.28 | 8×950DT 空闲（8/8 `No running processes`）；容器 `pr22953-dsv41` 已临时安装 mooncake 0.3.13；**2026-12-04 已用 `mindcluster-tools rootinfo` 重新生成 `/etc/hccl_rootinfo.json`（新增 `plane_uboe` 层），原文件备份在 `/root/hccl_rootinfo.json.bak.20261204043228`** |
| 195.121.11.27 | 8 卡空闲；镜像/容器已就绪（`vllm27`，vLLM 0.34.0）；**2026-12-04 已用 `mindcluster-tools rootinfo` 重新生成 rootinfo（含 `plane_uboe`，rank0 `20.0.236.111`），备份 `/root/hccl_rootinfo.json.bak.20261203205744`**；**与 28 的管理网 TCP 已通（目的端口白名单，27→28 仅 30000–32000+ 段），双机 1P1D 控制面已打通；数据面当时卡 HIXL ub_ctp（2026-12-04 晚更正：真因是容器 `hccn_tool`，shim 修复后 27/28 qwen 池化已通）** |
| 195.121.10.26 | 【2026-12-04 晚已释放】曾被他人占用（`VLLMWorker_DP` ~48.6 GB/卡 + 8×`spawn_main`）；现已用于 DSV4.1 验证（容器 `pd26-norootinfo`） |

**机器问题 → 阻塞用例（2026-12-03 建立，2026-12-04 更新，机器 28）**

| 机器问题 | 阻塞的用例 | 有无绕过 |
|---|---|---|
| memcache 默认参数面选路：rootinfo 缺少 UBoE 地址层时 SMEM 建链失败（56 条 link degrade→IDLE）；2026-12-04 重新生成 rootinfo 后 **SMEM 控制面建链已通过**，但 `register_buffer`（KV cache 的 URMA 注册）挂起 >9 min，当时判断为数据面不通（2026-12-04 晚重新定位：MetaService rank 域污染 / `device_urma` 单机选路不成立，见 runbook 8.8） | P7、P8 的默认路径；N4/N5（memcache 类） | 有：`TEST_MF_TRANSPORT_FULL_MESH=1`（框内 full mesh），P7/P8 642.48 s PASS、N14 layerwise=0/1 通过 |
| HCCL 4 rank / 2 rank 双链路缺陷（`AicpuAllGatherSoleMeshConcur`：4 rank 3/6、2 rank 1/2；P9 实测 `EI0006`） | P4（DP4×PP2×TP1）；**P9（TP2；28 上权重加载成功、`mfcli` 2 rank 门禁通过 19.9 s，随后卡在 TP2 `HcclAllGather`）**；N10/N11 若采用 4 rank 拓扑同样中招；**mooncake TP2/TP4（池服务可起，引擎卡在 `HcclAllGather` → `EI0006`）** | 无：只能换 DP8×TP1/DP 拓扑或等 HCCL 修复 |
| mooncake 写池传输失败：HIXL/ub_ctp 客户端建链超时（`Channel Create failed`，devPhyId 7↔0 EID 交换 10 s 超时；`HixlCSClientConnect` 超时；`TRANSFER_FAIL (-800)`；`PutEnd=0`）；2026-12-04 重新生成 rootinfo（含 `plane_uboe`）后**默认配置仍失败**，HIXL 默认选出框口（CLOS），单机场景出框口不通 | P2；N10/N11（mooncake 后端）；TP8 池化（Qwen3.8 TP8 与 N14 GLM TP8，**默认配置** layerwise=0/1 均失败） | **有**：设置 `ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.link_priority":"PEER2PEER"}'`（改走框内 FM 口）；N14 GLM TP8 layerwise=0/1 实测写读通过 |
| 238 面无法打流验证 + `urma_admin show topo` 失败 + rootinfo 与实际端点不一致 | 暂不阻塞现有单机用例；~~**阻塞跨节点池化/双机 1P1D 数据面**：实测 HIXL 用 rootinfo 的 `df32/df33` 建 ub_ctp 通道失败，硬件实际端点是 `df38/df3a`~~ | 【2026-12-04 晚已解决】真因是容器内 `hccn_tool` glibc 不兼容导致 UBoE 端点生成失败；部署只读 shim 后跨机池化已通（见文首更正块与 runbook 4.1） |

注：**参数面打流通 ≠ 池化通**。URMA perftest 成功只证明数据面链路健康（且仅覆盖 236 面部分端口）；
池化走的是 rootinfo 选路 + HIXL/ub_ctp 建链，默认会选**出框口（CLOS）**，而单机 PD 分离/池化场景出框口不通，
因此“数据面健康”不能推出“池化可用”。2026-12-04 用 `mindcluster-tools rootinfo` 重新生成 rootinfo
（补上 `plane_uboe` 的 IPv4 层）后，memcache 的 SMEM 控制面建链已能通过，但数据面（`register_buffer`）
和 HIXL 默认建链仍不通。当时误判为 **rootinfo 是必要条件**——2026-12-04 晚已证伪：HIXL 端点由驱动
运行时动态生成，容器不映射 rootinfo 也能建链，rootinfo 只影响默认选路。将 HIXL 的
`comm_resource_config.link_priority` 设为 `PEER2PEER`（走框内 FM 口）后即可绕过，
memcache 对应的开关是 `TEST_MF_TRANSPORT_FULL_MESH=1`。
【2026-12-04 晚更正：HIXL/mooncake 默认建链失败的真因是容器内 `hccn_tool` 不可用（runbook 4.1）；
部署 shim 后 27/28 双机池化已通。memcache 的 `register_buffer` 挂起随后被分别定位为
MetaService/ConfigStore rank 域污染与 `device_urma` 单机选路不成立（runbook 8.8），不是“数据面不通”。】

注：CI 镜像未预装 mooncake **不属于阻塞项**，装入 `mooncake-transfer-engine 0.3.13`（Ascend 版）即可，
已验证导入与 TE 初始化正常。

补充（其余 CI 机器）：

| 机器 | 问题 | 阻塞的用例 | 有无绕过 |
|---|---|---|---|
| 195.121.11.27 | 管理网为**目的端口白名单**：27→28 仅 `30000–32000+` 段放行（TCP 22 双向通），`8000/8100/8200/16007/20001/50051` 等被挡；28 不回任何来源 ICMP（28→27 正常）；~~rootinfo EID 与实际端点差一代~~（已证伪：真因是容器内 `hccn_tool`） | 跨机监听端口必须落在 30000 段；双机 1P1D 的 KV 数据面（HIXL ub_ctp） | 端口：有（master 挪 30050、D kv_port 挪 30100 后控制面全通）；数据面：**已解决**（容器 `hccn_tool` 只读 shim，见 runbook 4.1；27/28 qwen 池化与 26/27 DSV4.1 均已通） |
| 195.121.10.26 | 【2026-12-04 晚已释放】曾被占用（`VLLMWorker_DP` ~48.6 GB/卡 + 8×`spawn_main`） | 所有在此机执行的用例 | 已释放：现用于 DSV4.1 验证（容器 `pd26-norootinfo`） |

未出现在上表的用例（非机器阻塞）：

| 用例 | 状态 | 原因 |
|---|---|---|
| N14 | 已复测 | 纯推理 TP8 跑通；池化：memcache layerwise=0/1 通过；mooncake 默认配置失败，**HIXL `link_priority=PEER2PEER` 后 layerwise=0/1 通过**（见“N14 池化矩阵”） |
| N15 | 未开始 | 依赖 #22953 的 Qwen 模型登记（memcache 可用；mooncake 需加 HIXL `link_priority=PEER2PEER`） |

**URMA 跨节点打流（12.28 ↔ 11.27，实际端点 + 实际 IP）**

| 项目 | 结果 |
|---|---|
| `write_bw` 正向（12.28 sock → 11.27） | 89013.97 MB/s，5.696894 Mpps，PASS |
| `write_bw` 反向（11.27 → 12.28） | 88096.11 MB/s，5.638151 Mpps，PASS |
| `read_bw`（11.27 ← 12.28） | 88261.77 MB/s，5.648753 Mpps，PASS |
| `send_bw` | 功能成功但吞吐异常低（client 4.60 MB/s / server 2.89 MB/s，1473/926 iterations），待查 |
| `20.0.238.x` 平面 | client `Failed to connect 20.0.238.121:21115` |

**双平面与设备映射（本轮新增）**

- `/etc/hccn.conf`：每卡两个面 —— `address_0=20.0.236.x`、`address_1=20.0.238.x`；
  12.28 为 `20.0.236.121/20.0.238.121`，11.27 为 `20.0.236.111/20.0.238.111`。
- `urma_admin show`：每卡 2 个 UB 设备，`udmac0`（EID 前缀 `df38`，对应 236 面）与
  `udmac1`（EID 前缀 `df3a`，对应 238 面），各 5 个端口 `d1e2..d1e6`，全部 ACTIVE。
- `hccn_tool -t -urma_perftest` 仅识别 `udmac0d1e2/d1e3/d1e5`；`udmac1*`、`udmac0d1e4/d1e6`
  均报 `target dev_name not found`，`udmac1` 起 server 直接 `Other_Error`。
  因此**238 面“打不通”是工具覆盖不足，不能据此判定物理不通**。

**旧结论修正**

1. host 层 `ping 20.0.236.x/238.x` 100% 丢包是预期现象：这些是 NPU 内部 IP，不经主机路由，
   不能作为平面可达性判据。
2. `ub_ping` 使用的 rootinfo EID（`df31/df32/df33` 命名空间）与实际 URMA 端点
   （`df38/df3a`）不一致，且跨节点 `ub_ping` 本身不支持（双向 `Other_Error`），该判据无效。
3. 以 URMA perftest + 实际 EID/IP 为准：**236 面跨节点数据面健康且对称（~88–89 GB/s）**；
   238 面当前无可用打流工具，状态未知。
4. rootinfo 现状：64 个 EID（8×plane_0 CLOS + 56×plane_1），仍为 `df33` 命名空间；
   HCCL 8 rank 探针在 `TEST_MF_TRANSPORT_FULL_MESH=1` 下正常，说明 HCCL 侧通过 ports 映射接受。

## 影响与建议

1. **P4 不能再按 DP4×PP2×TP1 验证**：这不是用例参数能绕过的，属于平台/HCCL 限制。
2. 可选方向：
   - 保持 P4 为 **DP8×TP1**（P7/P8 已验证的路径），PP 覆盖另找拓扑；
   - 向 CANN/HCCL 提单：要求 4 rank 子组提供单链路算法开关，或修复 Concur 第二路建链；
   - 若一定保留 PP2，只能尝试使 DP 组 ≤2 rank 的拓扑（如 DP2×TP2×PP2），但该组合的 TP2
     启动问题此前也未闭环，风险高。
3. 若后续拿到 CANN 修复/开关，复跑本目录探针即可先于 vLLM 快速确认。
4. UBoE 用例（P7/P8）：清 config store 残留后，门禁仍会卡在 SMEM GM 建链（56 条 link degrade→IDLE），
   因此**默认参数面路径当前不可用**；full mesh（`TEST_MF_TRANSPORT_FULL_MESH=1`）是唯一已验证可用路径
   （memcache 临时变体 `1 passed, 642.48 s`），可作为 CI 临时方案。若要真正走参数面，需驱动/memfabric 侧修正
   peer2net 选路（rootinfo EID 与实际端点对齐）。
5. 238 面：需驱动/工具侧提供 `udmac1` 的 perftest 支持（或交换机侧确认），当前无法判定通断。
6. P2（mooncake 后端）：
   - TP2/TP4：池服务能起，但引擎卡在 `HcclAllGather` → `EI0006`，到不了写池阶段
     （2/4 rank Concur 缺陷，与池后端无关）；
   - TP8：默认配置下写池 `TRANSFER_FAIL (-800)`、`HixlCSClientConnect` 超时；
     **设置 `ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.link_priority":"PEER2PEER"}'`
     后 layerwise=0/1 均写读通过（N14 GLM TP8 实测，`Keys: 25`）**。
7. 可运行性结论：A5 上 memcache 仅 `TEST_MF_TRANSPORT_FULL_MESH=1` 可跑通（P7/P8 同路径）；
   P2 按 mooncake 后端：TP2/TP4 被 HCCL 阻塞，TP8 加 HIXL `link_priority=PEER2PEER` 后池化写读打通。
8. 双机 1P1D（27=P/28=D，mooncake）：控制面已打通，P prefill 正常；当时 D 拉 KV 卡在
   HIXL `CreateChannel`，一度归因于 rootinfo EID 代差。**2026-12-04 晚更正**：真因是容器内
   `hccn_tool` glibc 不兼容导致 UBoE 端点生成失败；部署只读 shim 后跨机池化已跑通
   （27/28 qwen：hits 2560、3k prompt 2.85 s→1.24 s；26/27 DSV4.1 见 runbook 第 8 节）。

## 复现方法

```bash
# 容器内准备
docker cp hccl_probe_layout.py pr22953-dsv41:/tmp/
docker cp run_hccl_probe.sh   pr22953-dsv41:/tmp/

# 复现（单组 4 rank）
docker exec -e PROBE_MODE=single4 pr22953-dsv41 sh /tmp/run_hccl_probe.sh
# 对照（8 rank 整组）
docker exec -e PROBE_MODE=world8 pr22953-dsv41 sh /tmp/run_hccl_probe.sh
```

关键日志：

- P4 运行：`/home/pr22953-dsv41/logs/p4_pp2_run3.log`
- HCCL worker plog：`/root/ascend/log/run/plog/plog-57701_20261202200301065.log`（PP0）、
  `plog-57702_20261202200301071.log`（PP1）
- 探针 plog：`plog-65582_20261202203223351.log`（单组卡死）、
  `plog-67206_20261202204052119.log`（端口范围实验）
- 规避实验输出：`/home/pr22953-dsv41/logs/probe_no_mode.log`、
  `/home/pr22953-dsv41/logs/probe_deterministic.log`

## 附：环境变量基线（P4 用例）

```text
VLLM_WORKER_MULTIPROC_METHOD=spawn
PYTHONHASHSEED=0
TEST_MF_TRANSPORT_FULL_MESH=1
ASCEND_LOCAL_COMM_RES={"version":"1.3"}
HCCL_OP_EXPANSION_MODE=CCU_SCHED
HCCL_BUFFSIZE=1600
HCCL_CONNECT_TIMEOUT=1200
HCCL_EXEC_TIMEOUT=2040
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
OMP_PROC_BIND=false
OMP_NUM_THREADS=10
PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
```

## mooncake 2/4/8 卡实测（2026-12-04，机器 28）

**方法**：`/tmp/mooncake_tp_probe.py <tp>` 启动 mooncake master + vLLM `AscendStoreConnector`，
模型 `Qwen3.8-27B-w8a8-mxfp8`，`VLLM_WORKER_MULTIPROC_METHOD=spawn`、
`ASCEND_RT_VISIBLE_DEVICES=0..tp-1`。TP8 用 ~800 token 长 prompt 触发满 block 写池，
并用同一 prompt 二次推理触发读命中（短请求不会写池：连接器只保存满 128 token 的 prefill
block，`save_decode_cache=False`）。

| 形态 | 池服务 | 引擎/推理 | 池写/读 | 结论 |
|---|---|---|---|---|
| TP2 | 正常（master 57709） | 失败：`HcclAllGather` → `EI0006`（16:49:51） | 未到写池阶段 | 2 rank Concur 缺陷，与池后端无关 |
| TP4 | 正常（master 36299） | 失败：`HcclAllGather` → `EI0006`（16:54:52） | 未到写池阶段 | 4 rank Concur 缺陷，与池后端无关 |
| TP8 | 正常（master 56311） | 成功：2 prompt 正常输出 | 写失败：`TRANSFER_FAIL (-800)`、`HixlCSClientConnect failed (timeout 10000 ms)`；master `Keys 12→6`、`PutEnd` 无成功；二次同 prompt 读未命中 | 8 rank 引擎可跑，但池化读写不通 |

**日志**：

- TP2/TP4/TP8 概要：`/home/pr22953-dsv41/logs/mooncake_tp_probe.log`
- TP8 长 prompt 写读验证：`/home/pr22953-dsv41/logs/tp8_verify2.log`
- master 指标：`/tmp/vllm_ascend_single_node_kv_pool/mc_probe_tp8/mooncake.log`

**补充说明**：

- 首次 TP8（2 prompt × 128 token）Keys=0 属预期：prompt 未满 128 token，连接器无块可存。
- `HixlCSClientConnect` 超时与之前 DP8×TP1 服务测试一致，指向客户端间 HIXL 建链失败；
  master 容量 32 GB 仅用 0.2%，不是容量问题。
- 结论：mooncake 后端在 A5 上 **TP2/TP4 被 HCCL 阻塞；TP8 默认配置池化写读 `TRANSFER_FAIL`，
  设置 HIXL `link_priority=PEER2PEER`（走框内 FM 口）后 layerwise=0/1 均写读通过**。

## N14 复测：GLM-5.3-Flash TP8（2026-12-04，机器 28）

- 修正点：`VLLM_WORKER_MULTIPROC_METHOD=spawn` + `if __name__ == "__main__"`。
  此前失败根因是 `Cannot re-initialize NPU in forked subprocess`，并非权重或 tokenizer 缺失；
  缺失的 00074–00079 shard 与 tokenizer 已补齐。
- 结果：**跑通**。`Model loading took 39.6 GiB memory and 154.28s`；
  `[n14] output: [" Mrs. Behan, and I'm going to be your teacher for today's lesson... multiplication"]`，
  进程正常退出。
- 说明：本次为不带池的 TP8 推理形态；若 N14 定义需接 mooncake 池，默认配置会遇到
  `TRANSFER_FAIL (-800)`，设置 HIXL `link_priority=PEER2PEER` 后写读通过（见下节矩阵补测）。
- 日志：`/home/pr22953-dsv41/logs/n14_glm_tp8.log`

## N14 池化矩阵：mooncake / memcache × layerwise（2026-12-04，机器 28）

**统一配置**：GLM-5.3-Flash TP8、`enable_prefix_caching=False`（强制走池读）、
`kv_role=kv_both`、约 800 token 长 prompt 写池、同一 prompt 二次推理读池、
`ASCEND_RT_VISIBLE_DEVICES=0..7`、`VLLM_WORKER_MULTIPROC_METHOD=spawn`；
memcache 组额外 `TEST_MF_TRANSPORT_FULL_MESH=1`（已知识别参数面 SMEM GM 建链问题的唯一可用路径）。

| 后端 | layerwise | gen1 | gen2 | 写池 | 读池 | 结论 |
|---|---|---|---|---|---|---|
| mooncake（默认） | 0 | 22.6 s | 21.7 s | `TRANSFER_FAIL (-800)`，`HixlCSClientConnect` 超时 10 s | 未命中（gen2 无加速） | **失败** |
| mooncake（默认） | 1 | 82.6 s | 82.1 s | `TRANSFER_FAIL (-800)`，`Channel Create failed`（ub_ctp EID 交换超时） | 未命中 | **失败**（且更慢） |
| **mooncake + HIXL PEER2PEER** | 0 | 3.5 s | 1.9 s | 0 条 `TRANSFER_FAIL` / 0 条 `Failed to put`；master `Keys: 25` | 命中 | **通过** |
| **mooncake + HIXL PEER2PEER** | 1 | 3.6 s | 2.3 s | 0 条 `TRANSFER_FAIL` / 0 条 `Failed to put`；master `Keys: 25` | 命中 | **通过** |
| memcache | 0 | 2.4 s | 1.4 s | 0 条 `TRANSFER_FAIL` / 0 条 `Failed to put` | 命中（gen2 明显加速） | **通过** |
| memcache | 1 | 2.5 s | 1.6 s | 0 条 `TRANSFER_FAIL` / 0 条 `Failed to put` | 命中 | **通过**（layerwise 生效：45 层/5 组） |

**关键证据**：

- mooncake 默认配置失败点不在 master 容量（32 GB 仅用 0.2%），而在客户端间 HIXL/ub_ctp 建链：
  `[Channel] Create failed, local=EID[...df33eb03] devPhyId=7, remote=EID[...df330b03] devPhyId=0`，
  `HixlCSClientConnect failed, timeout:10000 ms`；默认配置下 layerwise 开/关都不能绕过。
- **修复验证**：设置 `ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.link_priority":"PEER2PEER"}'`
  后，日志从 `GlobalResourceConfig unset` 变为
  `GlobalResourceConfig: {"comm_resource_config.link_priority":"PEER2PEER"}`（8 worker + EngineCore 全部生效），
  mooncake layerwise=0/1 均 `TRANSFER_FAIL=0`、`Failed to put=0`、`HixlCSClientConnect=0`，master `Keys: 25`。
- memcache 两组日志中 `TRANSFER_FAIL`、`Failed to put` 均为 0；layerwise=1 明确加载了
  `layerwise config: num_layers=45 num_groups=5`。
- memcache 运行尾部有 `AccLink/SMEM ... link is broken` 报错，仅出现在进程退出 teardown 阶段，
  不影响写读结果。
- 日志：`/home/pr22953-dsv41/logs/n14_pool_matrix.log`（默认四组）、
  `n14_mooncake_hixl.log`（mooncake+HIXL lw=0）、`n14_mooncake_hixl_lw1.log`（lw=1）。

**结论**：N14（GLM TP8）形态下，**memcache 池化写读通过（layerwise 开/关均可）；
mooncake 默认配置失败，设置 HIXL `link_priority=PEER2PEER`（走框内 FM 口）后 layerwise 开/关均通过**。

## rootinfo 重新生成后的参数面复测（2026-12-04，机器 28）

**操作**：

- 备份：`/root/hccl_rootinfo.json.bak.20261204043228`（原文件 19328 B）
- 生成：`mindcluster-tools rootinfo -t /usr/local/Ascend/driver/topo/950/atlas_850_1.json -r 8 --output /tmp/rootinfo_new.json`
- 安装：`/etc/hccl_rootinfo.json`（22440 B，JSON 校验通过）
- 新增内容：`net_layer=2 / CLOS / plane_uboe`，IPv4 `20.0.236.x`、`20.0.238.x`，端口 `1/8`
- 冒烟：`PROBE_MODE=world8` 8 rank HCCL，全部 `barrier ok`

**参数面复测（GLM TP8，layerwise=0，去掉所有框内绕过）**：

| 后端 | 配置 | 结果 |
|---|---|---|
| memcache | 默认 `device_urma`（无 full mesh） | **控制面通过、数据面卡死**：8/8 `smem_bm_init success`（旧 rootinfo 下是 56 条 link degrade→IDLE）；随后 rank0 卡在 `MemcacheBackend.register_buffer` → `store.register_buffer` >9 min（py-spy 栈确认），其余 rank 等待；手动终止（exit 137） |
| mooncake | 默认选路（无 `link_priority`） | **仍失败**：`HixlCSClientConnect failed`、`TRANSFER_FAIL (-800)`、`Failed to put 1 keys out of 1`；gen2 21.7 s 无加速；master Keys 10→2 |

**结论**：

- 重新生成 rootinfo 修复了 memcache 的 SMEM 控制面建链，是必要进展；
- 但参数面数据面仍不可用：memcache 卡在 KV buffer 的 URMA 注册，mooncake 卡在 HIXL ub_ctp 建链；
- ~~rootinfo 是必要条件~~（2026-12-04 晚证伪：HIXL 端点由驱动动态生成，容器不映射也能建链；rootinfo 只影响默认选路），后续仍需驱动/HIXL 侧修复；
- CI 继续使用框内绕过（`TEST_MF_TRANSPORT_FULL_MESH=1` / `link_priority=PEER2PEER`）。
- 日志：`/home/pr22953-dsv41/logs/paramplane_verify.log`、`rootinfo_sanity_world8.log`

## 双机 1P1D 实测：控制面打通、数据面卡 EID（2026-12-04，27=P + 28=D，mooncake）

> 后续更正：本节对“EID 代差”的根因判断已被推翻，正确结论见文末
> 「双机 1P1D 更正与 26/27 DSV4.1 复测」。

**环境准备（已完成）**：

- 27 rootinfo：备份 `/root/hccl_rootinfo.json.bak.20261203205744`（原 19328 B）；
  `mindcluster-tools rootinfo -t /usr/local/Ascend/driver/topo/950/atlas_850_1.json -r 8` 生成并安装
  （22440 B，含 `net_layer=2 / CLOS / plane_uboe`，rank0 为 `20.0.236.111`）。
- 27 镜像：`swr.cn-north-12.myhuaweicloud.com/base_image/ascend-ci/vllm-ascend:nightly-ci-main-a5-cann9.3.0_20261125184600-20261126-r190`
  （30.1 GB）拉取完成。
- 27 容器：`vllm27`（privileged、`--ipc=host`、`--network=host`、shm 100g），
  8 张 950DT 可见，vLLM 0.34.0 导入正常。
- 模型：27/28 均有 `Qwen3.8-27B-w8a8-mxfp8`（GLM-5.3-Flash 仅 28 有，跨机不可用）。

**网络复测（原“ACL 隔离”结论已更新）**：

| 检查项 | 结果 |
|---|---|
| 28 → 27 `ping` | 通，3/3，平均 0.07 ms |
| 27 → 28 `ping` | 100% 丢包；tcpdump 在 28 `enp161s0f0` 抓到 request → 请求到达 28，但 28 不回任何来源的 ICMP（Windows ping 28 同样超时，SSH 正常） |
| 27 ↔ 28 TCP 22 | 双向通 |
| 27 → 28 目的端口 | `30000–32000+` **放行**（30000..32000 实测路径可达）；`8000/8100/8200/16007/20001/50051` **被挡**（SYN 超时） |
| 28 → 27 目的端口 | 宽放行（8000/8100/16007/20001/20002/20101/30000 均可达） |

结论：不是整机隔离，而是**交换机/安全组按目的端口白名单**。跨机用例在 28 上监听的端口
必须落在 27→28 放行的 30000 段内（或由网络侧继续放开），否则控制面建连失败。

**实测拓扑与配置**：

- 27 = P（prefill，TP8，`:8000`）；28 = D（decode，TP8，`:8100`）；proxy 在 28 `:8200`；
  mooncake master 在 28 `:30050`（原 50051 被 ACL 挡住后迁入白名单段）。
- 连接器：`MultiConnector` = `MooncakeConnectorV2`（P `kv_producer` / D `kv_consumer`，
  kv_port P=20001、D=30100）+ `AscendStoreConnector`（`backend=mooncake`）。
- 模型 `Qwen3.8-27B-w8a8-mxfp8`，`TP8`、`max_model_len=4096`、`enforce_eager`；
  `ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'`；**未设** `link_priority=PEER2PEER`
  （跨机必须走出框口 CLOS/参数面，框内 FM 绕过不适用）。

**结果**：

| 阶段 | 结果 |
|---|---|
| P/D 服务启动 | 均 `health=200`；P 的 mooncake 池客户端初始化成功（首次用 50051 时失败 `ret=-600`，迁到 30050 后通过） |
| 池客户端注册 | master `master_active_clients 16`（8 P + 8 D） |
| P prefill | 成功，`POST /v1/chat/completions 200 OK`（来源 `195.121.12.28`） |
| D 拉取 KV | **失败**：`[Channel] Create failed ... EID[df330b03] ↔ EID[df320b02]`；`HixlCSClientConnect failed` 33 s 超时；`Failed to TransferSync ... operation:read` |
| proxy 请求 | 重试 2 次后返回 500，总耗时 108 s |
| 池写入 | `master_key_count=0`、`PutStart=0`（5 token 请求不足一个 block，未产生写池数据） |

**当时的根因判断（已被推翻）：rootinfo 中的 EID 与实际 URMA 端点差一代**

| 机器 | rootinfo 中的 EID | 实际 URMA 地址（`ip -br addr` 的 ipourma） |
|---|---|---|
| 27 | `df32xxxx`（如 `df320b02`） | `df38:4b02`（236 面）/ `df3a:4b02`（238 面） |
| 28 | `df33xxxx`（如 `df330b03`） | `df38:6b03` / `df3a:6b03` |

HIXL 用 rootinfo 的 `df32/df33` 去建 ub_ctp 通道，硬件实际端点是 `df38/df3a`，因此
`CreateChannel` 必然失败。**重新生成 rootinfo（补 `plane_uboe`）解决的是选路/控制面，
不解决 EID 代差**——当时误判 rootinfo 是必要条件；2026-12-04 晚已证伪（真因是容器内 `hccn_tool`）。

**结论**（写于 2026-12-04 下午；EID 归因当晚被推翻，见文末更正节）：

- 双机 1P1D 的**管理网控制面、proxy、池元数据面已全部打通**，P 能完成 prefill；
- ~~**KV 数据面（P→D 的 ub_ctp 读写，以及跨机池读写）仍被 EID 不匹配阻塞**~~；
- ~~跨机池化要跑通，前置是让 topo/rootinfo 的 EID 与实际 URMA 端点（`df38/df3a`）对齐~~；
  【2026-12-04 晚更正：真因是容器内 `hccn_tool` 不可用，部署只读 shim 后已跑通】。
- 复测物料：27/28 容器内 `/tmp/pd1p1d/`（`prefill.sh`、`decode.sh`、`proxy.sh`、`master.sh`、
  `mooncake.json`），日志 `prefill.log` / `decode.log` / `proxy.log` / `mooncake_master.log`；
  服务当前仍在运行，可原地复测。

---

## 双机 1P1D 更正与 26/27 DSV4.1 复测（2026-12-04 晚）

### 更正：EID 代差不是根因

- **真因**：容器内 HIXL 调用宿主驱动自带的 `hccn_tool` 时 glibc 不兼容、执行失败，
  导致 `GenDefaultUboeEndpointConfig` 无法生成 UBoE 端点、Mooncake TE 初始化返回 -1。
  HIXL 建链日志里的 `df33 ↔ df38/df3a` 只是这个失败的表象。
- **证据**：①重新生成 rootinfo（含 `plane_uboe`）后 `CreateChannel` 仍失败；②去掉容器内
  `/etc/hccl_rootinfo.json` 映射后现象完全不变；③容器内直接执行宿主版 `hccn_tool` 报 glibc 错误。
- **修复**：容器内只读 `hccn_tool` shim（读取挂载的 `/etc/hccn.conf`，支持
  `-g -ip -i <dev> -d bond<dev>`），容器仍不映射 rootinfo / hixlep / route.conf。
  完整代码与挂载方式见 runbook 4.1。
- **效果（27/28 qwen3.8 TP8 1P1D）**：TE 初始化 0、16 个 store client 注册、写池 Keys 正常增长；
  3k prompt 2.85 s → 1.24 s，`external_prefix_cache_hits_total=2560`。

### 26/27 DSV4.1-Flash 复测（DP8/TP1/EP8）

拓扑：27=P、26=D，容器 `pd27-norootinfo` / `pd26-norootinfo`（均无 rootinfo 映射），
mooncake master 26:30050，proxy 26:8200。

| 项目 | 结果 |
|---|---|
| 端点 | 16/16 health=200（P=8/8，D=8/8） |
| 推理 | 首次 59.0 s（编译），热请求 0.45–0.93 s |
| 3k prompt | 冷 29.60 s；同 prompt 第二次 2.90 s（≈10×） |
| 池写 | `master_key_count` 0→23（每个 3k prompt 23 个 block） |
| 池读（冷 rank） | P7101：queries 3045、hits 2944、`load_get_keys=23` |
| key 生命周期 | producer 存活时 >16 min 不消失；P 重启后归零（绑定实例，不是 TTL） |
| UBoE | `ipourma0` 两次 NETDEV WATCHDOG，服务仍正常 |

### 新增红线与边界

1. **禁止直连单个 DP rank**：DP8/EP8 下直连 7100–7107 会触发 EP all-to-all 失步死锁
   （worker 卡 MoE dispatch、`shm_broadcast` 60 s 警告、proxy 全部超时），恢复只能重启该腿。
2. `ipourma0` NETDEV WATCHDOG 不等于服务不可用；28 的死锁真因是上面的直连单 rank。
3. D 侧 `ascend_store_load_get_keys_total=0` 是 PD 设计使然（KV 由 P2P 直传满足），不表示池坏。
4. 池命中不能只看“第二次变快”（本地 prefix cache 会掩盖），要用
   `master_key_count + external_prefix_cache_* + ascend_store_load_get_keys_total` 判定；
   proxy 默认粘滞在第一个端点，可用 filler 占位把 probe 挤到冷 rank。
5. metrics 用管理 IP（D 的 `--host` 绑定 `195.121.10.26`），`127.0.0.1` 会 connection refused。

详细数据、脚本与复现步骤见 `20261204_pool_watch_key_operations_runbook.md` 第 8 节。
