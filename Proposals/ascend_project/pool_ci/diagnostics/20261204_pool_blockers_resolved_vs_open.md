# A5 池化阻塞清单：已解决 vs 仍阻塞（2026-12-04）

适用环境：A5（8×Ascend950DT，CANN 9.3.0），节点 `195.121.10.26` / `195.121.11.27` / `195.121.12.28`。
口径：只列影响“池化 / 双机 PD 验证”的阻塞；已解决项保留原影响面，便于对照。
详细证据：`20261202_p4_dp4_pp2_hccl_4rank_allgather_hang.md`、
`20261204_pool_watch_key_operations_runbook.md`（4.1、8 节）。

## 1. 已解决

| 阻塞 | 影响 | 绕过 / 解决方式 |
|---|---|---|
| 容器内 `hccn_tool` 与宿主 glibc 不兼容，`GenDefaultUboeEndpointConfig` 生成 UBoE 端点失败，Mooncake TE 初始化返回 -1 | 双机 1P1D 的 KV 数据面、跨机池化；表现为 `Channel Create failed`、EID `df33 ↔ df38/df3a` | 容器内只读 `hccn_tool` shim（读取挂载的 `/etc/hccn.conf`，精确模拟 `-g -ip -i <dev> -d bond<dev>`）；容器仍不映射 rootinfo / hixlep / route.conf。见 runbook 4.1 |
| “rootinfo EID 代差”误判 | 曾被当作跨节点池化的关键前置，导致排查方向错误 | 已证伪：重生成 rootinfo 只修控制面选路；去掉容器 rootinfo 映射后现象不变；真因是 `hccn_tool`。见诊断文档文首更正块 |
| mooncake 双机 1P1D 池化不通（27/28 qwen3.8） | 跨机池化读写 | shim 修复后：TE 初始化 0、16 个 store client、3k prompt 2.85 s → 1.24 s、`external_prefix_cache_hits_total=2560` |
| DSV4.1-Flash 双机 PD + mooncake UBoE 池化 | 26/27 上的 DSV4.1 验证 | 16/16 端点、3k prompt 29.6 s → 2.9 s、master keys 0→23、冷 rank 池读 2944/3045（`load_get_keys=23`）。见 runbook 第 8 节 |
| memcache 默认参数面数据面不通：`register_buffer` 挂起 >9 min；单机默认路径不可用 | P7/P8 默认路径、N4/N5，以及所有“memcache 默认配置”用例 | 按官方多机方案：MetaService（5000/6000/18000）+ 每节点 `MMC_LOCAL_CONFIG_PATH` + `protocol=device_uboe` + `lookup_rpc_port="0"`；26/27 双机 16 个 LocalService 全部注册，`load_get_keys` 23→46、external hits 2944→5888、3k prompt 二次 0.47 s；单机也可用 `TEST_MF_TRANSPORT_FULL_MESH=1` |
| `195.121.10.26` 被他人占用、不可用 | 所有在 26 上执行的用例 | 已释放；现用容器 `pd26-norootinfo` 完成 DSV4.1 与 memcache 双机验证 |
| 27→28 跨机数据面被 EID 阻塞（诊断文档旧结论） | 27/28 双机 1P1D 的 KV 数据面 | 同 shim 修复；端口侧由 30000 段白名单解决 |
| 单机 memcache `store.init` 挂死（`device_uboe`，rank 8–15） | 单机 TP8 池化默认路径 | 根因是**跨作业共用 MetaService/ConfigStore**：客户端 rank 由 ConfigStore 自动排号，27 的 P 腿已占 0–7 时新作业被编到 8–15，`store.init` 卡在 `SmemBmEntry::Join`/注册前，永不返回。**每个作业必须独占 MetaService（独立端口/独立实例）**；清空重启无效，因为旧作业客户端会立即重连并重新占号。独占后原脚本 30–40 s 就绪、health 200（2026-12-04 实测） |

## 2. 仍阻塞

| 阻塞 | 影响 | 绕过 |
|---|---|---|
| HCCL 4/2 rank 子组 `AicpuAllGatherSoleMeshConcur` 第二路建链失败（4 rank 3/6、2 rank 1/2；2026-12-06 在 26/27 复现） | P4（DP4×PP2×TP1）、P9（TP2）、N10/N11（若用 4 rank）、mooncake/memcache 的 TP2/TP4 | 无；第二路已证实走 `plane_clos_0`，26/27/28/29 出框 CLOS 物理未连线，配置 hixlep/route.conf 也无效；只能改 DP8×TP1/EP8，或换 CLOS 已连线机器（PR #24033 的 8×950PR 已验证 4/2 rank PASS），或等 HCCL 在 CLOS 不可用时回退单链路/快速报错（算法选择与容错缺陷，不涉及物理修复） |
| 单机 mooncake 默认 CLOS 选路（出框口不可用） | P2、N10/N11 单机默认配置、单机 TP8 池化默认 | 有：`ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.link_priority":"PEER2PEER"}'` |
| memcache 单机 `device_urma` 默认路径仍不通（独占 MetaService 下复测：8 rank 全部 OpenDevice 成功、rank 0–7，但 7 个 worker 卡在 `smem_bm_join → SmemBmEntry::Join`，仅 1 个完成 `InitBm`，无 peer/白名单报错） | 单机 memcache `device_urma` 默认配置用例 | 用 `device_uboe`（单机已验证）或 `TEST_MF_TRANSPORT_FULL_MESH=1`（历史验证）；根因同 12-03 结论：memfabric 默认 `device_urma` 选路走 peer2net/CLOS，单机无可用出框口 |

## 2.1 非阻塞 / 待复核项（不按阻塞跟踪）

以下项不属于「环境/平台阻塞」，保留记录但不进入阻塞表：

| 项 | 说明 |
|---|---|
| N15 未开始 | 排期依赖（等待 #22953 Qwen 模型登记），不是环境阻塞 |
| 238 面（`udmac1`/`df3a`）无可用打流工具 | 工具缺失、通断未知；不影响现有用例 |
| DP8/EP8 下直连单个 DP rank（7100–7107） | 操作红线：会触发 EP all-to-all 失步、拖死整腿；不是用例阻塞，只能经 proxy |
| `ipourma0` NETDEV WATCHDOG（TX 队列卡 11–80 s） | 长稳风险观察项；当前服务可继续用，需持续抓 `ethtool -S ipourma0`、dmesg |
| 池 key 绑定生产者实例（实例退出即失效） | 池的行为约束：影响「重启后读池」验证方法，不阻塞正常运行（memcache 下待验证） |
| proxy LB 粘滞在第一个端点 | 负载/吞吐不均衡，不是功能阻塞；可 filler 占位分流 |
| 27→28 目的端口白名单 | **待复核**：2026-12-06 复测 30123 与 27010 从 27→28 均可连，原「仅 30000–32000」已不成立或已放宽；默认 8000/8200 未复测 |

## 3. 备注

- “已解决”只代表平台/环境层可跑通；CI 用例是否迁移（例如 memcache 从 full mesh 改 MetaService 方案）属于用例改造，不是环境阻塞。
- memcache 双机验证中池读发生在 P 侧；数据块落在哪台节点的 DRAM、是否发生远端读，当前没有直接指标可区分。
- **MetaService/ConfigStore 的 rank 域是全局的**：所有连到同一 `meta_service_url` / `config_store_url` 的客户端被当作同一集群，LocalService rank 由 ConfigStore 自动排号（空闲时 0–7，被占用时顺延 8–15）。单机或独立作业测试必须使用独占 MetaService；同一容器内 MetaService 是单例（`/tmp/mmc_meta_service.lock`），两个作业不能各起一个，需停旧起新或换容器。判断方法：失败作业的 `OpenDevice` rankId 不是 0–7、且 MetaService 日志在该时段没有对应 rank 的 `HandleBmRegister`。
- **memcache 已不依赖 rootinfo**：当前走 MetaService + `device_uboe` 方案，容器不映射 rootinfo 也能跑通；rootinfo 只影响默认 CLOS/参数面选路，HIXL 端点由驱动运行时动态生成。Concur 问题与 rootinfo 版本无关（26 旧版 19328 B、27 新版 22440 B 均复现）。
- 本清单以 2026-12-04 晚的实测为准，已在 2026-12-06 补充 26/27 的 Concur 复现与 CLOS 物理约束；后续如有新结论，优先更新本文件。
