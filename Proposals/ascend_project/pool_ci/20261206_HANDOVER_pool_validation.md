# A5 池化验证交接文档（2026-12-06）

> **用途**：新会话零上下文接手用。先读「0. 五分钟速读」，再按需查后面的章节。
> **现场基准时间**：2026-12-06 14:40 CST（此时间点双机服务在线、4 台公钥登录正常）。
> **文档位置**：`llm-project/Proposals/ascend_project/pool_ci/20261206_HANDOVER_pool_validation.md`

---

## 0. 五分钟速读（TL;DR）

**你在做什么**
- 在 A5（8×Ascend950DT）上验证 vLLM-Ascend 的 **KV 池化**（memcache / mooncake 后端）和 **PD 分离**，目标是让 DSV4.1-Flash、Qwen3.8 等模型在 26/27 两台机器上稳定跑通 1P1D + 池化，并把阻塞项定位清楚。

**当前现场（2026-12-06 14:40）**
- 26 = D（decode），27 = P（prefill），各 8 个 `vllm serve`（7100–7107），DP8/TP1/EP8，模型 DSV4.1-Flash。
- 双机 **16/16 health 200**；proxy `26:8200` 200；MetaService `26:5000/6000/18000`；mooncake master `26:30050`。
- 池后端 = memcache（`device_uboe`，MetaService 方案）；PD 直传 = MooncakeHybridConnector。
- 4 台机器（26/27/28/29）**公钥登录全部正常**。

**最重要的 5 个结论**
1. 跨机 KV 失败的旧归因「rootinfo EID 代差」是**错的**。真因是容器内宿主版 `hccn_tool` glibc 不兼容 → `GenDefaultUboeEndpointConfig` 失败 → Mooncake TE init -1。修复 = 容器内只读 `hccn_tool` shim（读 `/etc/hccn.conf`）。
2. HCCL 对 **4 rank / 2 rank 子组**列表版 `all_gather` 会选 `AicpuAllGatherSoleMeshConcur`（每对端 2 条链路），第二路永远建不起来（3/6、1/2）。8 rank 整组正常。与池化无关，P4/P9/N10/N11 的硬阻塞。
3. 单机 memcache `store.init` 挂死的根因是 **MetaService/ConfigStore 全局 rank 域被别的作业污染**：旧作业占 0–7 时新作业被排到 8–15，卡在 `smem_bm_join` 永不返回。**每个池化作业必须独占 MetaService**。
4. 单机 `device_urma` 默认路径仍不通（8 rank 过了 OpenDevice，但 7 个卡在 `smem_bm_join`，仅 1 个 `InitBm`）。这是 memfabric 默认 peer2net/CLOS 选路在单机不成立，**与 rank 污染无关**；用 `device_uboe` 或 `TEST_MF_TRANSPORT_FULL_MESH=1`。
5. 已打通：26/27 DSV4.1 + mooncake 双机池化；26/27 DSV4.1 + memcache 双机默认参数面；27/28 qwen + mooncake UBoE 双机池化。

**最重要的 3 条红线**
- **禁止直连单个 DP rank（7100–7107）**，会触发 EP all-to-all 失步死锁；请求只能经 proxy 8200。
- 容器**不映射** `/etc/hccl_rootinfo.json`、`/etc/hixlep`、`/lib/route.conf`；`hccn_tool` shim 必须只读挂载。
- MetaService 单容器单例（`/tmp/mmc_meta_service.lock`）；**一个作业一套 MetaService**，切换作业要停旧起新并确认日志里新作业启动前没有 `HandleBmRegister`。

**下一步候选**
- 继续 HCCL 4 rank Concur 缺陷的规避/反馈；
- 长稳验证（`ipourma0` watchdog、proxy LB 粘滞、池 key 绑定生产者）；
- P7/P8/N15 等 CI 用例适配（memcache 从 full mesh 改 MetaService 方案）。

---

## 1. 任务背景与目标

- 平台：A5 / Atlas 850，8×Ascend950DT，CANN 9.3.0，镜像
  `nightly-ci-main-a5-cann9.3.0_20261125184600-20261126-r190`（2026-11-26 nightly）。
- 目标：
  1. 验证 vllm-ascend 池化能力（`AscendStoreConnector`，memcache / mooncake 两种后端）；
  2. 验证双机 PD 分离 + 池化（DSV4.1-Flash DP8/EP8）；
  3. 把「机器问题 → 阻塞用例」映射清楚，能绕的给出绕过，不能绕的给出证据。
- 相关 PR/用例：vllm-ascend #22953（P7/P8/P9/N14/N15 等池化看护用例）、P4（DP4×PP2×TP1）。

---

## 2. 机器、登录与容器

| 机器 | IP | 角色/用途 | 容器 | 登录 |
|---|---|---|---|---|
| 26 | 195.121.10.26 | 当前 **D（decode）**；MetaService / mooncake master / proxy | `pd26-norootinfo`（无 rootinfo 映射）；另有 `cjw-a5-1126` | 公钥 ✅（2026-12-06 已补装） |
| 27 | 195.121.11.27 | 当前 **P（prefill）** | `pd27-norootinfo`（无 rootinfo 映射）；另有 `vllm27` | 公钥 ✅ |
| 28 | 195.121.12.28 | 早期单机/双机验证（qwen、GLM） | `pr22953-dsv41`、`cjw-a5-1126` | 公钥 ✅ |
| 29 | 195.121.13.29 | 备机 | — | 公钥 ✅（密码仅 29 有效） |

- 本机私钥：`C:\Users\l30064810\.ssh\id_ed25519_trae_ascend`（公钥注释 `trae-ascend`）。
- 管理网卡：`enp161s0f0`（四台一致）。
- **注意（2026-12-06 事件）**：26 的 `/root/.ssh/authorized_keys` 在 14:01 被替换成 66 条别人的公钥，我们的 key 丢失，导致公钥登录被拒。已备份为 `authorized_keys.bak.20261206143643` 并追加我们的 key（现有 67 条）。若再次登录失败，先看该文件时间戳和是否包含 `trae-ascend`。
- **不要把 root 密码写进仓库或文档**；公钥已够用，密码只作带外应急。

---

## 3. 当前现场（2026-12-06 14:40）

### 3.1 服务拓扑

```text
                  请求
                   |
            proxy 26:8200
          /              \
   P 27:7100-7107    D 26:7100-7107
   (DP8/TP1/EP8)     (DP8/TP1/EP8)
        \                 /
         MooncakeHybridConnector（PD 直传，P kv_port 26010 / D 27010）
                 |
         AscendStoreConnector（memcache 池）
                 |
   MetaService 26:5000 / ConfigStore 26:6000 / metrics 26:18000
                 |
   mooncake master 26:30050（metrics 30052）
```

- DP 通信：`--data-parallel-address` 本机 IP，`--data-parallel-rpc-port 12321`。
- 启动方式：`launch_online_dp.py --dp-size 8 --tp-size 1 --dp-size-local 8 --dp-rank-start 0 --vllm-start-port 7100`。
- 当前进程计数：26 `vllm=8 / meta=1 / master=1 / proxy=1`；27 `vllm=8`。
- 健康：`healthy=16/16 (P=8/8 D=8/8)`；`proxy: 200`。

### 3.2 端口表

| 端口 | 所在 | 用途 |
|---|---|---|
| 7100–7107 | 26/27 | 8 个 DP rank 的 OpenAI API（**禁止直连**，只能经 proxy） |
| 8200 | 26 | PD proxy |
| 12321 | 26/27 | DP RPC |
| 5000 / 6000 / 18000 | 26 | memcache MetaService / ConfigStore / metrics |
| 30050 / 30052 | 26 | mooncake master / metrics |
| 26010 / 27010 | 27 / 26 | MooncakeHybridConnector P/D kv_port（以模板为准） |

### 3.3 远端目录与脚本

26/27 均为 `/home/dsv41-pd/`：

| 文件/目录 | 说明 |
|---|---|
| `start_d.sh`（26）/ `start_p.sh`（27） | 拉起本机 8 个 DP 实例（调 `launch_online_dp.py`） |
| `launch_online_dp.py` | DP 启动器 |
| `run_dp_template.sh` | **当前 memcache 版**每 rank 启动模板（D/P 各一份，内容不同）；mooncake 旧版备份为 `run_dp_template.mooncake.sh` |
| `memcache-conf/meta.conf` | MetaService 配置（5000/6000/18000） |
| `memcache-conf/mmc-local.conf` | 客户端配置：`protocol=device_uboe`、`dram.size=25GB`、`world_size=256`、storage disabled |
| `memcache-conf/mmc-local-urma.conf` | 同前但 `protocol=device_urma`（当前单机默认路径不通，见 §6.5） |
| `memcache-conf/start_meta.sh` | 起 MetaService（`MMC_META_CONFIG_PATH` + `LD_LIBRARY_PATH`） |
| `health.sh` | 检查 8 P + 8 D + proxy |
| `proxy.sh` | 起 26:8200 proxy（8 P + 8 D 端点） |
| `stop_all.sh` | 强杀 vllm / VLLM:: / proxy / launcher |
| `test_req.sh` | 经 proxy 发一次 chat 请求 |
| `mooncake.json` | mooncake 客户端配置（master 26:30050） |
| `launcher_d.log` / `launcher_p.log` / `proxy.log` / `master.log` | 运行日志 |
| `memcache-iso/`、`meta-log-archive*/` | 调查期隔离配置与历史 MetaService 日志（证据，勿删） |

容器内日志：`/var/log/memcache_hybrid/logs/mmc-meta*.log`（MetaService 注册/挂载记录，排障关键）。

---

## 4. 架构与关键配置

### 4.1 vLLM 启动形态（DSV4.1-Flash）

- 模型：`/home/weight/DeepSeek-V4.1-Flash-1017`（476 GB / 48 shards，26/27/28 都有）。
- 每机 8 个独立 `vllm serve`（非一个 TP8 大实例），`--data-parallel-size 8 --data-parallel-size-local 1 --data-parallel-rank <0-7> --tensor-parallel-size 1 --enable-expert-parallel`。
- 关键参数：`--max-model-len 1048576 --max-num-batched-tokens 5120 --max-num-seqs 16 --gpu-memory-utilization 0.90 --block-size 128 --quantization deepseek_v4_fp8 --enforce-eager --no-enable-prefix-caching`（P 侧关闭 prefix caching）。
- DSpark：`--speculative-config {"method":"dspark","num_speculative_tokens":5,"enforce_eager":true}`。
- KV 连接器：

```json
{"kv_connector":"MultiConnector","kv_role":"kv_producer|kv_consumer","kv_load_failure_policy":"fail",
 "kv_connector_extra_config":{"connectors":[
   {"kv_connector":"MooncakeHybridConnector","kv_role":"kv_producer|kv_consumer","kv_port":26010,
    "kv_connector_extra_config":{"prefill":{"dp_size":8,"tp_size":1},"decode":{"dp_size":8,"tp_size":1}}},
   {"kv_connector":"AscendStoreConnector","kv_role":"kv_producer|kv_consumer",
    "kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":false}}
 ]}}
```

- 模板中环境变量：`ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["uboe:device"]}'`、`ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'`、HCCL/GLOO 网卡绑定 `enp161s0f0`。
- 注意：单机 Qwen 测试已证明该 `ASCEND_GLOBAL_RESOURCE_CONFIG` **不是** memcache 初始化的必要条件，但双机模板保留。

### 4.2 memcache 池（官方多机方案）

- 服务端（26 容器内）：`MMC_META_CONFIG_PATH=/home/dsv41-pd/memcache-conf/meta.conf`，
  `python3 -c 'from memcache_hybrid import MetaService; MetaService.main()'`。
- 客户端：`MMC_LOCAL_CONFIG_PATH=.../mmc-local.conf` + `LD_LIBRARY_PATH=<memfabric_hybrid/lib>:<memcache_hybrid/lib>`。
- `mmc-local.conf` 关键项：`world_size=256`、`protocol=device_uboe`、`dram.size=25GB`、`hbm.size=0GB`、`storage.enabled=false`、`log_level=error`。
- `AscendStoreConnector` 配置：`backend=memcache`、`lookup_rpc_port="0"`、`use_layerwise=false`。
- `store.init(device_id, init_bm=True)` 内部：`smem_bm_init` → `OpenDevice(rankId)` → `BmRegister/Mount` → `InitBm`（`init bm success`）。
- **MetaService 是全局单例 rank 域**：客户端 rank 自动排号；所有连同一 `meta_service_url/config_store_url` 的客户端属于同一集群。详见 §6.4/§6.5。

### 4.3 mooncake（PD 直传 + 可选池）

- master：`mooncake_master --port 30050 --metrics_port 30052 --eviction_high_watermark_ratio 0.8 --eviction_ratio 0.05 --default_kv_lease_ttl 900000`（26 容器内）。
- 客户端：`MOONCAKE_MASTER=195.121.10.26:30050`、`MOONCAKE_CONFIG_PATH=/home/dsv41-pd/mooncake.json`。
- `MooncakeBackend` 强制 `protocol="ascend"`（走 HIXL），不走 mooncake 自己的 RDMA。
- 单机绕过：`ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.link_priority":"PEER2PEER"}'`（框内 FM）；跨机不可用。

### 4.4 容器约束与 hccn_tool shim（关键修复）

- 容器**不映射** `rootinfo / hixlep / route.conf`；只挂载 `/etc/hccn.conf` 和只读 shim：
  `-v /etc/hccn.conf:/etc/hccn.conf -v /root/pd1p1d/hccn_tool_shim:/usr/local/Ascend/driver/tools/hccn_tool:ro`。
- shim 必须支持 `hccn_tool -g -ip -i <dev> -d bond<dev>`，输出 `ipaddr:` / `netmask:`。
- 验证：`docker exec pd26-norootinfo /usr/local/Ascend/driver/tools/hccn_tool -g -ip -i 0 -d bond0`。

---

## 5. 已验证打通（可复现）

| 场景 | 结果 |
|---|---|
| 27/28 qwen3.8 TP8 1P1D + mooncake UBoE | 16 个 store 客户端、写池 keys 正常、同 prompt 2.85 s → 1.24 s、`external_prefix_cache_hits_total=2560` |
| 26/27 DSV4.1 DP8/EP8 1P1D + mooncake UBoE | 16/16 端点、3k prompt 29.6 s → 2.90 s、master keys 0→23、冷 rank 池读 2944/3045（`ascend_store_load_get_keys_total=23`） |
| 26/27 DSV4.1 DP8/EP8 1P1D + memcache 默认参数面 | 16 个 LocalService 全部注册、`load_keys` 23→46、external hits 2944→5888、请求 0.41–0.51 s |
| 单机 Qwen TP8 + memcache `device_uboe`（独占 MetaService） | rank 0–7、8/8 `init bm success`、`Registering KV_Caches`、health 200，30–40 s |
| 单机 memcache `store.init` 挂死根因 | 已定位为 MetaService rank 域污染；独占后原脚本（无 `ASCEND_GLOBAL_RESOURCE_CONFIG`）同样通过 |

历史（28，供参考）：GLM-5.3 TP8 单机 memcache 可跑通；mooncake 后端写池 `PutEnd=0`/`TRANSFER_FAIL(-800)`，后由 shim 修复跨机路径。

---

## 6. 根因结论（按重要性）

### 6.1 `hccn_tool` glibc 不兼容（已解决，最关键）

- 现象：跨机 `HixlCSClientConnect failed`、`Channel Create failed`、Mooncake TE 初始化 -1、`EID[df33] ↔ EID[df38/df3a]` 不匹配。
- 真因：容器内 HIXL 调用宿主驱动自带 `hccn_tool` 时 glibc 版本不兼容 → `GenDefaultUboeEndpointConfig` 失败。
- 证伪：重生成 rootinfo 只修控制面；去掉容器 rootinfo 映射后现象不变；`df33` 是运行时动态生成的，不是 rootinfo 里的。
- 修复：只读 `hccn_tool` shim（见 §4.4）。修复后 27/28、26/27 跨机池化均打通。

### 6.2 HCCL 4/2 rank 子组 Concur 建链失败（未解决）

- 4 rank 子组列表版 `all_gather` → `AicpuAllGatherSoleMeshConcur`，每对端 2 条链路，`link_ready[3] connecting[3] total[6]`。
- 第二路 jetty 创建和 import 都成功（`RsUbCtxJettyCreate jettyCnt:2`、`RsUbCtxJettyImport import success`）；真正卡住的是 `HcclChannelAcquire`：3 条 channel ready、另 3 条永久 connecting，等不到对端握手（不是端口二次绑定冲突）。
- 第二路已由 plog 的 `AddPeer2NetLink` 证实走 `plane_clos_0`（出框 CLOS 平面）；本机该平面无拓扑描述且出框口物理未连线（`found 0 peer2net edges`，`/etc/hixlep`、`/lib/route.conf` 为空）。
- 2 rank 子组同理（1/2）。8 rank 整组走单链路算法，正常。
- `all_gather_into_tensor` 仅小张量（4096 fp16，走 CCU）在 4 rank 组可通；4096×7168 大张量会回落 AICPU Concur 并 HANG，不能作为通用规避。
- 26/27/28 三机全部复现，与 rootinfo 版本无关，属平台级缺陷；影响 P4（DP4×PP2×TP1）、P9（TP2）、N10/N11（若 4 rank）；绕过只能改 DP8×TP1 拓扑或换 CLOS 已连线的机器。详见 [20261206_a5_hccl_4rank_concur_validation.md](pool_machine_validation/20261206_a5_hccl_4rank_concur_validation.md)。

### 6.3 rootinfo 只影响默认选路（已澄清）

- `mindcluster-tools rootinfo -t /usr/local/Ascend/driver/topo/950/atlas_850_1.json -r 8` 可补 `plane_uboe` 层，影响默认 CLOS/参数面选路；但它不是 HIXL 建链的必要条件（端点由驱动运行时动态生成，容器不映射 rootinfo 也能建链），也不是数据面充分条件。

### 6.4 单机 memcache `store.init` 挂死 = MetaService rank 域污染（已定位）

- 现象：`smem_bm_init`s 成功 ×8 → `OpenDevice` rankId **8–15** → 无 `HandleBmRegister`、无 `init bm success`，worker 永久停在 `MemcacheBackend._setup_store`（`memcache_backend.py:275`）。
- 机制：rank 由 ConfigStore 自动排号；27 的 8 个 P 腿已占 0–7，新作业顺延到 8–15；`store.init` 内部的 `smem_bm_join → SmemBmEntry::Join` 需要与集群 rank 集合对齐，旧作业已初始化完不会重新 join → 永久等待。
- 证据：py-spy 栈 `SmemBmEntry::Join ← smem_bm_join ← MmcBmProxy::InitBm ← … ← _setup_store`；MetaService 同一时段无 rank 8–15 的 `HandleBmRegister`。
- 「清空 MetaService 无效」的原因：旧作业客户端 1 s 内自动重连并重新占号（08:53:45 一秒内 12 条 `BmRegister`，rank 0/1/3/4 重复、`rebuild blob size` 1/3/4）。
- 对照：停旧作业 + 全新 MetaService → rank 0–7、8/8 `init bm success`、health 200（30–40 s）。

### 6.5 单机 `device_urma` 默认路径仍不通（未解决，独立问题）

- 独占 MetaService 下：8 rank 全部 `OpenDevice` 成功（0–7），7 个 worker 卡在 `smem_bm_join`，仅 1 个完成 `InitBm`；无 peer/白名单报错。
- 根因：memfabric 默认 `device_urma` 选路走 peer2net/CLOS，单机无可用出框口不成立；与 rank 污染无关。
- 绕过：`device_uboe`（已验证）或 `TEST_MF_TRANSPORT_FULL_MESH=1`（历史验证）。

---

## 7. 仍阻塞与绕过

| 阻塞 | 影响 | 绕过 |
|---|---|---|
| HCCL 4/2 rank 子组 Concur 第二路建链失败 | P4、P9、N10/N11（4 rank 拓扑） | 无；改 DP8×TP1 或等 HCCL 修复 |
| 单机 mooncake 默认 CLOS 选路 | P2、N10/N11 单机默认配置 | `link_priority=PEER2PEER`（仅框内） |
| 单机 memcache `device_urma` 默认路径 | 单机 memcache 默认配置用例 | `device_uboe` 或 `TEST_MF_TRANSPORT_FULL_MESH=1` |
| 238 面（`udmac1`/`df3a`）无打流工具 | 238 面通断未知 | 等驱动/工具支持 |
| 27→28 目的端口白名单（仅 30000–32000+） | 跨机 master / kv_port / HTTP 监听 | 端口挪到 30000 段 |
| 直连单个 DP rank（7100–7107）触发 EP all-to-all 死锁 | 调试/单端点测试，会拖死整腿 | 只能经 proxy；恢复需重启该腿 |
| `ipourma0` NETDEV WATCHDOG（TX 队列卡 11–80 s） | 长稳风险 | 未闭环；抓 `ethtool -S ipourma0`、dmesg |
| 池 key 绑定生产者实例（mooncake 已验证） | 跨重启池复用验证 | 不能靠重启 producer 验证池读 |
| proxy LB 粘滞第一个端点 | 7/8 P、7/8 D 空闲 | 未改策略；可 filler 占位分流 |
| N15 用例未开始（依赖 #22953 Qwen 模型登记） | N15 | 等模型登记 |
| 26 的 authorized_keys 曾被他方覆盖（2026-12-06 14:01） | 公钥登录 | 已补装并备份；复发时检查该文件 |

---

## 8. 红线与操作纪律

### 8.1 硬约束

1. **禁止直连单个 DP rank**（7100–7107），只能经 proxy 8200。直连会触发 EP all-to-all 失步，恢复需重启该腿 8 个实例。
2. 容器**不映射** rootinfo / hixlep / route.conf；`hccn_tool` shim 只读。
3. MetaService 单容器单例；**每作业独占一套 MetaService**；切换作业：停旧作业 → 停 MetaService → 清锁 → 起新 MetaService → 确认 `HandleBmRegister` 为 0 → 再起新作业。
4. 26 的 `authorized_keys` 有外部管理痕迹，不要覆盖整个文件，只追加。
5. 不要提交凭据/密码到仓库。

### 8.2 远端命令纪律（PowerShell 踩坑）

- 多层引号（PowerShell → ssh → bash → docker exec）会被反复解析，内联 `\"`、`$( )`、awk 单引号极易失败。
  **统一做法**：本地写 `.sh` → `Get-Content -Raw x.sh | ssh host "tr -d '\r' | docker exec -i <ct> bash -s"`。
- 注意 PowerShell 会展开双引号里的 `$()`（例如 `$(hostname)` 会变成本机名），远端命令用单引号或不含 `$()`。
- `pkill -f` 会匹配到执行它的 shell 自身；用括号技巧：`pkill -f 'Meta[S]ervice.main'`、`pkill -f 'bin/vll[m] serve'`。
- 杀进程要杀完整进程树（`VLLM::`、`bin/vllm serve`、EngineCore），否则残留 worker 会占 NPU 并重新注册 MetaService。

### 8.3 汇报节奏（用户明确要求）

- 长任务默认 **每 5 分钟**主动汇报；用户要求时按 **3 分钟 / 2 分钟**。
- 长任务不要结束回合；工具被中断要立即重发轮询；不要静默。

---

## 9. 常用命令速查

```bash
# 健康（26 容器内）
docker exec pd26-norootinfo bash -lc 'bash /home/dsv41-pd/health.sh'

# 启动 MetaService（26）
docker exec pd26-norootinfo bash -lc 'pkill -9 -f "Meta[S]ervice.main"; rm -f /tmp/mmc_meta_service.lock; nohup /home/dsv41-pd/memcache-conf/start_meta.sh > /home/dsv41-pd/meta.log 2>&1 &'

# 启动 26 D
docker exec -d pd26-norootinfo bash -lc 'cd /home/dsv41-pd && bash start_d.sh > launcher_d.log 2>&1'
# 启动 27 P
docker exec -d pd27-norootinfo bash -lc 'cd /home/dsv41-pd && bash start_p.sh > launcher_p.log 2>&1'

# 启动 proxy（26）
docker exec pd26-norootinfo bash -lc 'nohup /home/dsv41-pd/proxy.sh > /home/dsv41-pd/proxy.log 2>&1 &'

# 发一次请求
docker exec pd26-norootinfo bash -lc 'bash /home/dsv41-pd/test_req.sh'

# 停全部（26/27 各自执行）
docker exec pd26-norootinfo bash -lc 'bash /home/dsv41-pd/stop_all.sh'

# MetaService 注册检查（判断 rank 是否被占）
docker exec pd26-norootinfo bash -lc 'grep -h HandleBmRegister /var/log/memcache_hybrid/logs/mmc-meta.log | tail -20'
```

判定池命中（核心）：
- P 侧 `external_prefix_cache_hits_total` 与 `ascend_store_load_get_keys_total` 同步增长；
- 冷 rank 读：用 filler 占住热 rank，probe 落到冷 rank（`coldrank.py`）；
- D 侧 `load_get_keys=0` 是 PD 设计使然（KV 由 P→D 直传满足），不能据此判池坏；
- 池 key 绑定生产者实例，重启 P 后 key 归零不代表 TTL 删除。

---

## 10. 关键文档与文件索引

| 文档 | 内容 |
|---|---|
| [20261204_pool_watch_key_operations_runbook.md](diagnostics/20261204_pool_watch_key_operations_runbook.md) | **首要操作手册**：rootinfo、框内绕过、参数面、hccn_tool shim（4.1）、26/27 DSV4.1 双机（8）、单机 memcache 根因（8.8） |
| [20261204_pool_blockers_resolved_vs_open.md](diagnostics/20261204_pool_blockers_resolved_vs_open.md) | 「已解决 / 仍阻塞」双表（阻塞、影响、绕过） |
| [20261202_p4_dp4_pp2_hccl_4rank_allgather_hang.md](diagnostics/20261202_p4_dp4_pp2_hccl_4rank_allgather_hang.md) | HCCL 4 rank Concur 缺陷完整证据链；文首有 12-04 更正块 |
| [20261206_a5_hccl_4rank_concur_validation.md](pool_machine_validation/20261206_a5_hccl_4rank_concur_validation.md) | **HCCL 结论最新版**：26/27/28 三机复现、第二路 `plane_clos_0` 直接证据、绕过矩阵、PR #24033 正向对照 |
| `pool_ci/a5_watch/` | 早期 A5 池化看护记录（device_urma/full mesh 分析等） |
| `pool_ci/pool_machine_validation/` | 机器访问/操作手册 |
| 本文档 | 新会话交接总入口 |

远端证据：`/home/dsv41-pd/meta-log-archive*/`（历次 MetaService 日志）、`memcache-iso/`（隔离配置）、`launcher_*.log`、`qwen_*.log`。

---

## 11. 下一步建议（按优先级）

1. **保持现场可用**：26/27 双机 memcache 服务当前在线，改动前先 `health.sh` 记录基线；不要直连单 rank。
2. **HCCL 4 rank Concur**：整理最小复现（探针 + plog）反馈 CANN/HCCL；在此之前 P4/P9/N10/N11 用 DP8 拓扑。
3. **memcache CI 用例改造**：把单机/多机用例从 `TEST_MF_TRANSPORT_FULL_MESH=1` 迁移到「独占 MetaService + device_uboe」方案，并加 rank 污染检测（OpenDevice rankId 非 0–7 或 meta 无 BmRegister 即判失败）。
4. **长稳**：抓 `ipourma0` watchdog、proxy LB 粘滞、池 key 生命周期。
5. **N15**：等 Qwen 模型登记后启动。

---

## 12. 变更历史

| 日期 | 事项 |
|---|---|
| 2026-12-02 | P4 4 rank AllGather 卡死定位 |
| 2026-12-03 | 单机参数面/后端排查，rootinfo 重生成 |
| 2026-12-04 | hccn_tool shim 修复；EID 误判证伪；26/27 DSV4.1 mooncake + memcache 双机打通；runbook/阻塞表建立 |
| 2026-12-04 晚 | 单机 memcache 挂死根因（MetaService rank 污染）闭环；device_urma 独立结论 |
| 2026-12-06 | 服务恢复；4 台公钥登录修复；本交接文档 |
