# 2026-11-26 A5 池化定位过程

环境：CI 宿主 `lab-worker-a5-02`（Atlas 850，8×Ascend950DT，驱动 25.6.rc3.1），容器来自
`vllm-ascend:nightly-ci-main-a5-openeuler-cann9.3.0_...r120`（memfabric/memcache 1.3.0）。
目标：把 `AscendStoreConnector` + memcache `device_urma` 的池化 A 腿拉起来并验证 16K 命中。

## 一句话结论

池化卡死的根因是**宿主 UB CLOS（plane-0）不可达**；`TEST_MF_TRANSPORT_FULL_MESH=1` 让 HYBM 改用
板内 mesh 后服务可正常拉起，16K 请求本地前缀命中 16,128 tokens（98.4%）。真正的跨引擎池命中仍需两引擎验证。

## 时间线

| 时间 | 动作 | 结果 |
|---|---|---|
| 10:21 | 环境恢复复查 | 容器/镜像/进程全清，基线一致 |
| 10:23–10:41 | 重新拉 nightly 镜像 | `7022f3935bd7`，30.2 GB，digest 与昨日一致 |
| 10:41 | 建容器 `pool_validate_20261126` | 宿主 `/etc/hccl_rootinfo.json` 已被外部改名，只能用 `.bak`（`80b6a2de…`）拷入 |
| 10:44 | 发现宿主 rootinfo 被**外部重新生成** | 19321 B，`e9b2c1a7…`，新增 `net_layer=1/CLOS/plane_0` 与 64 个 EID |
| 10:51 | 按用户要求改为**挂载**而非拷贝 | 容器内与宿主 md5、inode 一致 |
| 10:56 | 容器内回放原始 topo（52 条边）+ 挂新 rootinfo，重启池化 | HCCL 通过；HYBM `Prepare success`、导入对端 10 GB、分配 66.9 GB DEVICE 段；随后卡在 `WaitForChannelsReady` |
| 11:22 | `hccn_tool -t -ub_ping` | plane_1 mesh `df01:1200↔3201` 双向 0% 丢包；plane_0 CLOS `df01:0b00↔2b01` 双向 **100% 丢包** |
| 11:39 | `mfcli` 8 卡 `device_urma` 打流（1.3.0） | 设备可打开，但 4 GB DRAM 段分配失败（`nr_hugepages=0`、`ulimit -l=64 MB`）；`trans` 子命令该版本不支持 |
| 11:42 | 安装 `memfabric-hybrid==1.5.0.dev20261124` | 成功；新 `mfcli` 支持 `--direction/--block-size`；`memcache_hybrid` 仍 1.3.0（版本冲突警告） |
| 11:43–11:49 | 新版 mfcli 打流 | 先被残留进程占用 12050 端口（`result:-17`），清理后仍因 store 连接/初始化失败 |
| 11:49 | 新建干净容器 `pool_mesh_20261126` + `TEST_MF_TRANSPORT_FULL_MESH=1` | 干净 1.3.0 环境；原始 topo 容器内回放 |
| 11:51 / 11:56 | 两次拉起失败 | 均为旧 worker 未清干净导致 `Free memory ... < 0.9`（差 0.3 GiB） |
| 12:00 | `docker restart` 容器后重挂 topo、重启 | 无残留进程 |
| 12:06 | 池化服务启动 | `Application startup complete`，`0.0.0.0:18001` 监听 |
| 12:1x | 16K 请求命中测试 | 冷 2.07 s → 热 0.16 s；本地 prefix 命中 16,128；external 命中 0 |

## 根因链

1. 驱动 topo `atlas_850_1.json` 在 **11-21 19:53** 被删掉 8 条 `PEER2NET/layer=1/CLOS` 的
   `UB_CTP/UB_MEM` 边（18687→15407 B），HYBM 因此报 `no peer2net edge`（ret=-100）。
2. 用备份回放（52 条边）后错误前移到 `no EID with overlapping ports`：rootinfo 只有 plane_1 的
   `1/1–1/7` EID，没有 CLOS 需要的 plane_0 `0/1–0/8`。
3. 外部在 10:44 重新生成的 rootinfo 补上了 plane_0 EID，与原始 topo 组合后：
   - HCCL TP2 正常（不再 error 4）
   - HYBM `OpenDevice` / `Prepare` / 导入内存均成功
   - 但 `WaitForChannelsReady` 永久 pending
4. `ub_ping` 证明 plane_0 两个方向 100% 丢包、plane_1 0% 丢包 → CLOS 上行物理不可达，
   所以通道永远建不起来，这也是 1 号卡迟迟不分配 KV 的原因（两 worker 进度不对称）。
5. `device_uboe` 同样失败（`hccn.conf` 为 0 字节，无 NPU IP）；`device_rdma` 同源。
6. 打开 `TEST_MF_TRANSPORT_FULL_MESH=1` 后，HYBM 不再走 peer2net，而是对 **8 个 localId**
   做板内 full mesh 注册（`registerMem len=66999812096`），服务成功拉起。

## 16K 命中实测（单引擎）

Prompt 16,388 tokens（block=128，lcm=896，理论命中 18×896 = 16,128）。

| 请求 | 耗时 | 说明 |
|---|---|---|
| 第 1 次（冷） | 2.07 s | 池查询 16,705 tokens，miss，prefill 后写入 |
| 第 2 次（热） | 0.16 s | 本地前缀命中 16,128 tokens（98.4%） |

计数器：`prefix_cache_hits_total=16128`；`external_prefix_cache_hits_total=0`；
`ascend_store_load_get_keys_total=0` → 同引擎内命中走本地前缀缓存，池子未被读取。
该镜像 HTTP 未暴露 `/reset_prefix_cache`（404），单引擎无法制造“本地为空、池中有”的场景。

## 下一步

- 在 NPU2/3 起第二引擎（18002，共用 47001/47002、同一 world_size），用同一 16K prompt 打，
  期望 `external_prefix_cache_hits_total=16128`、`load_get_keys>0`，才算池化命中闭环。
- 若要让 `full_mesh` 之外的原生 `device_urma` 路径可用，仍需宿主补齐 UB CLOS（plane-0 布线/EID）。
- 驱动 topo 与 rootinfo 的外部改动建议由机器负责人确认后统一回退/重建。

详细操作与回滚信息见 [ci_machine_operation_log.md](./ci_machine_operation_log.md)（OP-010～OP-013）。
