# CI 机器操作记录（可完整恢复）

## 目的

记录对 CI 宿主机 `199.228.1.6`（`lab-worker-a5-02`）的每一次操作，确保任务结束时可以**完全恢复到操作前的环境**，不影响任何线上 CI 任务、配置或数据。

配套约束见 [ci_machine_access_rules.md](./ci_machine_access_rules.md)。

## 记录规则

- **只记录关键操作**：会改变环境、需要恢复/清理的操作，以及影响到 CI 的操作。
- 纯只读查询（登录、`ls`/`cat`、`urma_admin show/topo`、`docker info`、版本查询等）**不记录**。
- 关键记录必须包含：ID、时间（Asia/Shanghai，精确到分钟）、操作、影响、恢复方式、状态。
- 命令原样记录（不记录密码等凭据）。
- 任何 `CHANGE` 执行前必须先获得负责人明确同意，并在本文件登记计划、影响和回滚步骤。

## 基线（操作前环境快照）

采集时间：2026-11-25，首次登录，全部只读。

| 项 | 基线值 |
|---|---|
| 主机名 | `lab-worker-a5-02` |
| 内核 | `6.6.0-145.3.38.169.oe2403sp3.aarch64` |
| 驱动 | `25.6.rc3.1`，ascendhal `7.35.23`，`V100R001C12SPC105B200` |
| `/etc/hixlep` | 存在，空目录（`total 0`） |
| `/lib/route.conf` | 存在，空目录 |
| `/etc/hccl_rootinfo.json` | 存在，14768 bytes，mtime `2025-11-21 19:53` |
| `urma_admin show` | rc=0，UB 端点全部 `ACTIVE` |
| `urma_admin show topo` | rc=1：`Failed to recv netlink msg, ret:-1` / `Failed to get topo info, ret=-1` |
| HAL 符号 `drvNotifyIdAddrOffset` | 不存在 |
| HugePages | `HugePages_Total: 0`，`Hugepagesize: 2048 kB` |
| `/mnt/share/tmp_validation` | `drwxrwxr-x+ root root`，可写 |
| Docker | `18.09.0`（`/usr/local/bin/docker`，daemon 可连，driver `overlay2`，containers=0 / running=0） |
| 其他运行时 | `containerd.sock` 存在；`ctr`、`nerdctl`、`kubectl` 已安装；无 crio、无 podman、root 无 kubeconfig |
| 远端临时文件 | 无 |

## 操作记录

| ID | 时间 | 类型 | 命令/操作 | 结果 | 恢复方式 | 状态 |
|---|---|---|---|---|---|---|
| OP-001 | 2026-11-25 18:46 → 18:52 | CHANGE（已确认） | `docker pull swr.cn-north-12.myhuaweicloud.com/atlas_inference/vllm-ascend:nightly-ci-main-a5-openeuler-cann9.3.0_20261113161300-20261118-r120`（后台 pid 1714079，日志 `/mnt/share/tmp_validation/pool_validation_20261125/docker_pull_openeuler.log`） | **DONE**：`linux/arm64`，镜像 ID `7022f3935bd7`，30.2 GB（30157651196 bytes），digest `sha256:12b3024aac25b932f48c40a9cf7db07938a7621ff469c0f0b619f94ec345b3bf`，镜像内 Created `2026-11-18T17:10:58Z` | `docker rmi swr.cn-north-12.myhuaweicloud.com/atlas_inference/vllm-ascend:nightly-ci-main-a5-openeuler-cann9.3.0_20261113161300-20261118-r120` | DONE |
| OP-002 | 2026-11-25 18:55 | CHANGE（已确认） | `docker run -dit -u root --name pool_validate_20261125 --ipc=host -e ASCEND_RUNTIME_OPTIONS=NODRV --privileged=true -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware -v /usr/local/Ascend/driver:/usr/local/Ascend/driver -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi -v /etc/ascend_install.info:/etc/ascend_install.info -v /etc/hccn.conf:/etc/hccn.conf -v /mnt/share:/mnt/share --shm-size=100g --net=host --cap-add=SYS_PTRACE --security-opt seccomp=unconfined -w /workspace <OP-001 image> /bin/bash` | **DONE**：容器 `fb42e72ec02e` 运行中；`npu-smi` 可见 8 卡且 health OK；`torch_npu 2.10.0.post7`、`npu_count=8`；CANN 9.3.0；`/dev/uburma`、`/dev/ummu` 可见；容器内 `urma_admin show topo` 仍报 `Failed to recv netlink msg` | `docker rm -f pool_validate_20261125` | DONE |
| OP-003 | 2026-11-25 19:11 | CHANGE（已确认，仅容器内） | `docker cp /etc/hccl_rootinfo.json pool_validate_20261125:/etc/hccl_rootinfo.json` | **DONE**：修复容器内 HCCL `error code 4`（缺 `hccl_rootinfo.json` → `UBEntityGetId: empty UBEntity`）。宿主文件 14768 bytes | `docker exec pool_validate_20261125 rm -f /etc/hccl_rootinfo.json` 或删除容器 | DONE |
| OP-004 | 2026-11-25 19:15 → 19:19 | CHANGE（已确认） | 容器内后台启动非池化服务：`vllm serve /mnt/share/weight/Qwen3.8-27B-w8a8 --tensor-parallel-size 2 --max-model-len 18048 --quantization ascend --enable-prefix-caching --port 18000`（脚本 `/mnt/share/tmp_validation/pool_validation_20261125/serve_qwen38_tp2.sh`，pid 5717，日志 `serve_qwen38_tp2.log`） | **DONE**：`Application startup complete`；`/v1/models` 返回 `qwen38-27b-w8a8`；16-token 补全成功；NPU0/1 各用 87 GB；HCCL 正常。清理了上一轮残留 worker 2617/2618（各占 19 GB） | `docker exec pool_validate_20261125 kill 5717`（并清理 Worker_TP 进程）；或 `docker rm -f pool_validate_20261125` | DONE |
| OP-005 | 2026-11-25 19:26 → 19:31 | CHANGE（诊断） | 池化 A 腿第一次尝试：`AscendStoreConnector` + memcache，`device_urma`，NPU2/3，端口 18001 | **失败（预期内）**：`initialize store ... OK` 后，HYBM `InitTransManager: Failed to open device, ret:-1, protocol:256` → `smem_bm_create2 failed` → `mmc local service init failed` → `AssertionError memcache_backend.py:216` | 停止服务 | DONE |
| OP-006 | 2026-11-25 19:32 → 19:34 | CHANGE（诊断） | 同上，仅把 `local_service.protocol` 改为 `device_sdma` | **部分通过**：LocalService 初始化成功、KV cache 分配到 87 GB、无 traceback；但 `device_sdma` 是 A3 路径，绕过 UB，不能代表 A5 | 已停止；19:52 清理 13447/13448 后 8 卡 HBM 全部回基线 | DONE |
| OP-007 | 2026-11-25 19:34 → 19:38 | CHANGE（确认后） | 池化 A 腿第二次尝试：`device_urma`，改用**空闲的 NPU0/1**（先停非池化服务） | **失败（确定性结论）**：仍报 `HYBM InitTransManager: Failed to open device, protocol:256`，说明与设备号映射/占用无关，是宿主 UB 设备面不可用（与 `urma_admin show topo` 的 netlink/ubagg 失败同源） | 停止服务；HBM 已回基线 | DONE |
| OP-008 | 2026-11-25 19:46 → 19:49 | CHANGE（确认后，仅容器内 mount） | 容器内 `mount --bind /mnt/share/tmp_validation/pool_validation_20261125/atlas_850_1.orig.json /usr/local/Ascend/driver/topo/950/atlas_850_1.json`（`atlas_850_1.orig.json` 来自宿主 `atlas_850_1.json.bak.20261121195329`，md5 `c701a4fa…`），再以 `device_urma` + NPU0/1 重启池化服务 | **失败（错误前移一层）**：`GetPeer2NetEid: no EID with overlapping ports, protocol=UB_CTP ... netLayers=1` → ret=-1。运行时 EID 只有 plane-1 的 1/1～1/7，而 CLOS 上行需要 plane-0 的 0/1～0/8，本机无 plane-0 EID。宿主文件 md5 保持 `0764e9ff…` 未变；容器内 mount 传播为 `private` | `docker exec pool_validate_20261125 umount /usr/local/Ascend/driver/topo/950/atlas_850_1.json`；或删除容器。**已于 19:57 执行 umount，容器内/宿主 md5 均为 `0764e9ff…`** | DONE |
| OP-009 | 2026-11-25 19:51 → 19:54 | CHANGE（确认后） | 同一容器，`local_service.protocol` 改为 `device_uboe`，NPU0/1 重启池化服务 | **失败（确定性结论）**：`hccn_tool no valid ipaddr` → `/etc/hccn.conf` 中 `address_0`/`address_1` 不存在 → `get UBoE IP addr failed, protocol=UBOE` → `InitTransManager` 失败。宿主 `/etc/hccn.conf` 为 **0 字节**（`2026-11-12 09:24`），说明本机未配置任何 NPU 数据面 IP/EID。`device_rdma` 用同一 IP 来源，结论相同 | 停止服务；19:57 残留进程已清理，8 卡 HBM 全 0 | DONE |
| OP-010 | 2026-11-26 10:23 → 10:41 | CHANGE（确认后） | 重新 `docker pull swr.cn-north-12.myhuaweicloud.com/atlas_inference/vllm-ascend:nightly-ci-main-a5-openeuler-cann9.3.0_20261113161300-20261118-r120`，日志 `/mnt/share/tmp_validation/pool_validation_20261126/docker_pull_openeuler.log`，pid 573555 | **DONE**：镜像 ID `7022f3935bd7`，30.2 GB，digest `sha256:12b3024aac25b932f48c40a9cf7db07938a7621ff469c0f0b619f94ec345b3bf`（与 11-25 拉取的一致） | `docker rmi <image>`；清理 `/mnt/share/tmp_validation/pool_validation_20261126` | DONE |
| OP-011 | 2026-11-26 10:41 → 10:43 | CHANGE（确认后） | 用与 OP-002 相同的参数创建容器 `pool_validate_20261126`（ID `76fa79255508`）；因宿主 `/etc/hccl_rootinfo.json` 已被外部改名，改用 `/etc/hccl_rootinfo.json.bak`（14768 bytes，md5 `80b6a2de…`，与 11-25 容器内用的一致）`docker cp` 进容器 | **DONE**：容器运行中；8 卡可见、`torch_npu 2.10.0.post7`、`memcache_hybrid 1.3.0`、`mfcli`/`vllm` 存在；容器内 `/etc/hccl_rootinfo.json` md5 `80b6a2de…`；`urma_admin show` 26 ACTIVE、`show topo` 仍 rc=1（宿主未变） | `docker rm -f pool_validate_20261126`；`docker rmi <image>`；清理 `/mnt/share/tmp_validation/pool_validation_20261126` | DONE（已被 OP-012 取代） |
| OP-012 | 2026-11-26 10:51 | CHANGE（确认后） | 宿主 `/etc/hccl_rootinfo.json` 于 10:44 被外部重新生成（19321 bytes，md5 `e9b2c1a7…`）。按用户要求**改为挂载而非拷贝**：删除并重建容器 `pool_validate_20261126`（新 ID `7ecbbb712490`），参数与 OP-011 相同并新增 `-v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json` | **DONE**：容器内 `findmnt` 显示 ext4 绑定挂载；容器内与宿主 md5 均为 `e9b2c1a7…`；inode 均为 `3408652`（确认同一文件，非拷贝）。8 卡、`torch_npu 2.10.0.post7`、26 ACTIVE、10 个 `/dev/uburma` 设备正常 | `docker rm -f pool_validate_20261126`；`docker rmi <image>`；清理 `/mnt/share/tmp_validation/pool_validation_20261126`。注意：绑定按 inode 生效，若外部用 rename 方式替换该文件，容器内仍会看到旧 inode，需要重建容器 | DONE |
| OP-013 | 2026-11-26 10:56 → 11:22 | CHANGE（确认后） | ① 容器内 `mount --bind` 原始 topo（`atlas_850_1.json.bak.20261121195329`，52 条边）覆盖 `/usr/local/Ascend/driver/topo/950/atlas_850_1.json`（宿主 md5 保持 `0764e9ff…`）；② 以 `device_urma` + NPU0/1 重启池化服务；③ 服务卡住后停止，并用 `hccn_tool -t -ub_ping` 对两卡 EID 做连通性测试 | **部分突破**：HCCL 通过；HYBM `device_urma Prepare success`、导入对端 10GB、分配 66.9GB DEVICE 段；但卡在 `WaitForChannelsReady pendingPeerCount 1` 约 5 分钟，端口未起。`ub_ping` 结果：plane_0（CLOS）`df01:0b00`↔`df01:2b01` **两个方向 100% 丢包**；plane_1（mesh）`df01:1200`↔`df01:3201` **两个方向 0% 丢包**（0.3～4.3 ms）。服务已停，8 卡 HBM 回 4,888 MB 基线 | 已停服务；`umount` 容器内 topo 绑定（或删除容器）；MetaService 仍在跑 | DONE |
| OP-014 | 2026-11-26 14:08 | CHANGE（确认后） | 按用户要求只清理 Docker 资源、不做基线级恢复：`docker rm -f pool_validate_20261126 pool_mesh_20261126` + `docker rmi <openeuler nightly 镜像>` | **DONE**：容器 0、镜像 0；无残留 vllm/memcache/mfcli 进程；8 卡 HBM 全部回 4,861～4,895 MB。保留 `/mnt/share/tmp_validation/pool_validation_20261126`、`pool_mesh_20261126` 两个临时目录；宿主 `atlas_850_1.json`（`0764e9ff…`）与 `/etc/hccl_rootinfo.json`（`e9b2c1a7…`）未改动 | 无需回滚（仅删除本项目 Docker 资源） | DONE |

## 基线异常（非本次操作产生，需告知机器负责人）

| 项 | 观察 |
|---|---|
| `/usr/local/Ascend/driver/topo/950/atlas_850_1.json` | mtime `2026-11-21 11:57`，15407 bytes，md5 `0764e9ff…`；同日留有 `atlas_850_1.json.bak.20261121195329`（原始，18687 bytes，md5 `c701a4fa…`）与 `atlas_850_1.json.bak.edgecount.20261121195805`（15407 bytes，`edge_count` 仍为 52 但实际 44 条）。**原始文件比当前多 8 条 `PEER2NET/net_layer=1/CLOS/protocols=["UB_CTP","UB_MEM"]` 边**（`local_a` 0..7，ports `0/1`～`0/8`），当前生效文件已无 UB_CTP 的 peer2net 边 |
| `/etc/hccl_rootinfo.json` | mtime `2026-11-21 19:53`，与上述 topo 改动同一时间窗，疑似同一次手工调试 |
| `/etc/hccl_rootinfo.json` 被外部改名（2026-11-26 10:21 → 10:41 之间） | 10:21 复查时仍为 14768 bytes / md5 `80b6a2de…`；10:41 建容器时已不存在。宿主 `/etc` 下现为 `hccl_rootinfo.json.bak`（14768 bytes，Nov 21 19:53）、`hccl_rootinfo.json.bak.20261116175211`（19320 bytes）、`hccl_rootinfo.json.bak.20261121195329`（19336 bytes）。**不是本次操作**（本次全程未写 `/etc`），说明有其他人/流程在同时操作该机器。我们只用 `.bak` 副本拷进容器，宿主未动 |

## 临时文件清单（远端）

| 路径 | 用途 | 创建时间 | 清理状态 |
|---|---|---|---|
| `/mnt/share/tmp_validation/pool_validation_20261125/docker_pull_openeuler.log` | OP-001 的 `docker pull` 日志 | 2026-11-25 18:46 | 已于 2026-11-25 20:30 清理（恢复记录） |
| `/mnt/share/tmp_validation/pool_validation_20261125/checks.sh` | OP-002 的基础自检脚本（npu-smi / torch_npu / 设备 / urma_admin / 挂载） | 2026-11-25 18:56 | 已于 2026-11-25 20:30 清理（恢复记录） |
| `/mnt/share/tmp_validation/pool_validation_20261125/serve_qwen38_tp2.sh` | OP-004 非池化 TP2 服务启动脚本 | 2026-11-25 19:15 | 已于 2026-11-25 20:30 清理（恢复记录） |
| `/mnt/share/tmp_validation/pool_validation_20261125/serve_qwen38_tp2.log` | OP-004 服务日志 | 2026-11-25 19:15 | 已于 2026-11-25 20:30 清理（恢复记录） |
| `/mnt/share/tmp_validation/pool_validation_20261125/serve_qwen38_tp2.pid` | OP-004 服务 PID 文件（5717） | 2026-11-25 19:15 | 已于 2026-11-25 20:30 清理（恢复记录） |
| `/mnt/share/tmp_validation/pool_validation_20261125/mmc-meta.conf`、`mmc-local.conf`、`mmc-meta.log`、`mmc-meta.pid` | memcache MetaService / LocalService 配置与日志（OP-005～OP-009） | 2026-11-25 19:22 | 已于 2026-11-25 20:30 清理（恢复记录） |
| `/mnt/share/tmp_validation/pool_validation_20261125/start_memcache_meta.sh` | MetaService 启动脚本（当前仍在运行） | 2026-11-25 19:22 | 已于 2026-11-25 20:30 清理（恢复记录） |
| `/mnt/share/tmp_validation/pool_validation_20261125/serve_qwen38_pool_tp2.sh`、`serve_qwen38_pool_tp2.log`、`serve_qwen38_pool_tp2.pid` | 池化 A 腿启动脚本与日志（OP-005～OP-009） | 2026-11-25 19:23 | 已于 2026-11-25 20:30 清理（恢复记录） |
| `/mnt/share/tmp_validation/pool_validation_20261125/atlas_850_1.orig.json` | OP-008 容器内 bind-mount 用的原始 topo 副本（来自宿主 `*.bak.20261121195329`，md5 `c701a4fa…`） | 2026-11-25 19:45 | 已于 2026-11-25 20:30 清理（恢复记录）（容器内 mount 已撤销） |
| `/mnt/share/tmp_validation/pool_validation_20261125/probe_ub*.sh`、`poll_pool*.sh`、`poll_uboe2.sh`、`pool_orig_topo.sh`、`run_uboe.sh`、`cleanup_after_orig.sh`、`cleanup_uboe.sh` | 只读探针、日志轮询、OP-008/009 执行与清理脚本 | 2026-11-25 19:42～19:57 | 已于 2026-11-25 20:30 清理（恢复记录） |

## 环境恢复记录（2026-11-25 20:30，已全部恢复）

按用户指令“确保机器和之前是一模一样的”执行完整回滚，撤销 OP-001～OP-009 的全部影响：

| 动作 | 命令 | 结果 |
|---|---|---|
| 停容器内进程 | `docker exec pool_validate_20261125 ... kill -9` | 无存活进程 |
| 删容器 | `docker rm -f pool_validate_20261125` | rc=0 |
| 删镜像 | `docker rmi swr.cn-north-12.myhuaweicloud.com/atlas_inference/vllm-ascend:nightly-ci-main-a5-openeuler-cann9.3.0_20261113161300-20261118-r120` | rc=0，untagged + 21 层全部 Deleted |
| 删临时目录 | `rm -rf /mnt/share/tmp_validation/pool_validation_20261125` | rc=0，父目录 `tmp_validation` 保留且为空 |
| 删恢复脚本 | `rm -f /mnt/share/tmp_validation/full_restore.sh` | 完成 |

恢复后与基线逐项比对：

| 项 | 基线 | 恢复后 | 结论 |
|---|---|---|---|
| Docker 容器 | 0 | `docker ps -a` 无输出 | 一致 |
| Docker 镜像 | 无本镜像 | `docker images` 无输出 | 一致 |
| 存活 vllm/memcache 进程 | 无 | 0（`ps` 非 Z 状态计数 0） | 一致 |
| 端口 18000/18001/47001/47002 | 未监听 | 未监听 | 一致 |
| 8 卡 HBM | ~4,888 MB/die 空闲开销 | 4,884～4,890 MB/die | 一致 |
| 驱动 | `25.6.rc3.1` / ascendhal `7.35.23` | `25.6.rc3.1` / `7.35.23` | 一致 |
| `/etc/hixlep` | 存在，空目录 | 存在，空目录 | 一致 |
| `/lib/route.conf` | 存在，空目录 | 存在，空目录 | 一致 |
| `/etc/hccl_rootinfo.json` | 14768 bytes，mtime 11-21 19:53 | 14768 bytes，md5 `80b6a2de…`，mtime 11-21 19:53 | 一致 |
| 驱动 topo `atlas_850_1.json` | md5 `0764e9ff…` | md5 `0764e9ff…` | 一致（OP-008 的挂载仅在容器内，已撤销） |
| `urma_admin show` | rc=0，端点全 ACTIVE | rc=0，26 个 ACTIVE | 一致 |
| `urma_admin show topo` | rc=1 netlink | rc=1 netlink | 一致 |
| HugePages | Total 0 / 2048 kB | Total 0 / 2048 kB | 一致 |
| `/mnt/share/tmp_validation` | 存在、无本任务文件 | 存在、空 | 一致 |

补充说明：宿主机存在 70 个 `Z` 状态僵尸进程，全部启动于 **2026-11-16 22:25～23:57**，父进程为 pid 42573（一个挂住的 `sleep`）。本次会话在 11-25 无新增僵尸（`zombie_today=0`），这些属于操作前既有状态，未做处理。

## 回滚检查清单（2026-11-25 20:30 复核完成）

- [x] `/mnt/share/tmp_validation` 下本项目创建的文件/子目录已清理
- [x] 无新增或修改的服务、配置、环境变量（MetaService 已随容器删除）
- [x] 无残留进程（仅操作前既有的 Nov-16 僵尸进程，非本次产生）
- [x] 驱动、CANN、内核模块状态与基线一致
- [x] `/etc/hixlep`、`/lib/route.conf`、`/etc/hccl_rootinfo.json` 状态与基线一致
- [x] CI runner 正常（本次仅在宿主上跑容器，未改动 k8s/containerd/runner 配置）

## 第二台机器 199.228.1.7（lab-worker-a5-03，同日借用后已归还）

### 基线（14:24 只读采集）

| 项 | 值 |
|---|---|
| 主机名 / 硬件 | `lab-worker-a5-03`，8×Ascend950DT，96 GiB/die，全空闲 |
| 驱动 / Docker | `25.6.rc3.1` / `7.35.23`；Docker 25.0.3，0 容器 0 镜像，data-root `/home/l00563084/docker` |
| `/etc/hccn.conf` | 0 字节 |
| `/etc/hixlep`、`/lib/route.conf` | **不存在** |
| `/etc/hccl_rootinfo.json` | 14768 B，md5 `229683b7…`（无 plane-0）；备份 `*.bak.20261116175228`（19320，含 CLOS）、`*.bak.20261121195754`（19336，含 CLOS） |
| 驱动 topo | `atlas_850_1.json` 15407 B，md5 `0764e9ff…`（44 条边，与 .6 相同）；备份 `*.bak.20261121195754`（18687，52 条边） |
| UB | `urma_admin show` 26 ACTIVE；`show topo` rc=1 netlink 失败 |

### 操作记录

| ID | 时间 | 操作 | 结果 |
|---|---|---|---|
| OP-101 | 14:24 | `mkdir -p /mnt/share/tmp_validation/pool_validation_a5_03` | 临时目录 |
| OP-102 | 14:25 → 14:31 | `docker pull` 同一 openeuler nightly 镜像 | `7022f3935bd7`，30.2 GB |
| OP-103 | 14:31 | 创建容器 `pool_a5_03_20261126`（`65ce228fece3`），参数同 `.6`；rootinfo 用 `-v …bak.20261121195754:/etc/hccl_rootinfo.json:ro` | 容器内 rootinfo `12a28725…`，宿主未变 |
| OP-104 | 14:31 | 容器内 `mount --bind` 原始 topo（`…bak.20261121195754`） | 容器内 `c701a4fa…`，宿主仍 `0764e9ff…` |
| OP-105 | 14:31 → 14:37 | 起 MetaService + 引擎 1（NPU0/1，18001，`TEST_MF_TRANSPORT_FULL_MESH=1`） | `Application startup complete`；16K 冷 19.36 s / 热 0.16 s，本地命中 16,128（98.4%） |
| OP-106 | 14:50 → 14:57 | 起引擎 2（NPU2/3，18002，同一 MetaService，本地缓存为空） | `Application startup complete` |
| OP-107 | 15:10 | 引擎 2 打同一 16K prompt | **池命中闭环**：`external_prefix_cache_hits +16128`、`load_get_keys +42`、0.44 s |
| OP-108 | 15:24 | `docker rm -f pool_a5_03_20261126` + `docker rmi <image>`；清理 `/tmp` 下本项目脚本 | 0 容器 0 镜像；8 卡 HBM 回 4,856～4,903 MB；端口全释放；宿主两个文件 md5 未变 |

归档（2026-11-26 16:15）：`.7` 的 `/mnt/share/tmp_validation/pool_validation_a5_03`（16 个文件、732 KB）
已完整回档到本地 `pool_ci/a5_watch/a5_03_pool_validation_20261126/`（scp 后核对 `serve.log`、
`serve2.log`、`hit2.py`、`serve.sh` 的 md5 一致），随后删除服务器上的该目录；`.7` 上无容器、无镜像、
无进程、无端口占用，宿主两个文件 md5 未变（`229683b7…` / `0764e9ff…`）。

### 结论

与 `.6` 同构：原生 `device_urma`（CLOS）不可用，`TEST_MF_TRANSPORT_FULL_MESH=1` 可让单机池化跑通；
两引擎共享 MetaService 时池命中成立（16,128 tokens，0.44 s）。

## 第三台机器 199.228.1.5（lab-worker-a5-01，本次使用中）

### 基线（15:29 只读采集）

| 项 | 值 |
|---|---|
| 主机名 / 硬件 | `lab-worker-a5-01`，8×**Ascend950PR**，**128 GiB/die**，空闲 5,393～5,429 MB |
| 驱动 / Docker | `25.6.rc3.1` / `7.35.23`；Docker 25.0.3，0 容器 0 镜像 |
| `/etc/hccn.conf` | 0 字节 |
| `/etc/hixlep`、`/lib/route.conf` | **不存在** |
| `/etc/hccl_rootinfo.json` | 14768 B，md5 `635da2ed…`（仅 plane_1）；备份 `*.bak.20261116170458`（19320，含 CLOS plane_0）、`*.bak.20261121194618`（19336，含 CLOS plane_0） |
| 驱动 topo | `atlas_850_1.json` 15407 B，md5 `0764e9ff…`（44 条边：28 PEER2PEER + 16 PEER2NET）；备份 `*.bak.20261121194649`（18687，52 条边：28 + 24） |
| UB | `/usr/bin/urma_admin` 26 ACTIVE（EID 前缀 `df08:0b08`）；`show topo` netlink 失败 |
| 根盘 | 69 G，起始 32 G 可用 |

### 操作记录

| ID | 时间 | 操作 | 结果 |
|---|---|---|---|
| OP-201 | 15:29 | `mkdir -p /mnt/share/tmp_validation/pool_validation_a5_01`，后台 `docker pull` 同一 openeuler nightly 镜像 | 15:34 完成，`7022f3935bd7`，30.2 GB；根盘降至 3.3 G |
| OP-202 | 15:29～15:40 | 发现**本机有外部 CI 任务**（`pytest tests/e2e/common/single_node/test_single_node.py`，host 直跑 vllm serve，占 NPU0/1），按用户要求每 2 分钟盯守 | 15:34 该任务结束，8 卡回基线；约 10 分钟无用例后开始 |
| OP-203 | 15:39 | 创建容器 `pool_a5_01_20261126`（`0bdeaec98067`），参数同 `.6`；rootinfo 用 `-v …bak.20261121194618:/etc/hccl_rootinfo.json:ro`；另把 `/root/.cache` 挂到 `$D/cache`（根盘仅 3.3 G） | 容器内 rootinfo `6bdc475e…`，宿主未变 |
| OP-204 | 15:39 | 容器内 `mount --bind` 原始 topo（`…bak.20261121194649`） | 容器内 `c701a4fa…`，宿主仍 `0764e9ff…` |
| OP-205 | 15:40 → 15:46 | 起 MetaService + 引擎 1（NPU0/1，18001，`TEST_MF_TRANSPORT_FULL_MESH=1`） | `Application startup complete`；`registerMem len=97,446,264,832` |
| OP-206 | 15:45 / 16:04 | 按 gate 原样命令验证（先 `--device 2 --local-rank-size 2`，后补测试同形态 `--device 0 --local-rank-size 2`） | **两次均 rc=0**；device2 4.93/4.89 GB/s，device0 4.76/5.03 GB/s，WrongBytes=0 |
| OP-207 | 15:46 / 16:06 | 引擎 1 打 16K prompt（16,388 tokens） | 冷 19.03 s（重启后 2.08 s）/ 热 0.19 s；本地 `prefix_cache_hits_total` **+16,128**（98.4%），external=0 |
| OP-208 | 16:05 → 16:09 | 起引擎 2（NPU2/3，18002，同一 MetaService），与引擎 1 并行启动 | 16:09 双引擎 `Application startup complete` |
| OP-209 | 16:09 | 引擎 2 打同一 16K prompt（本地缓存为空） | **池命中闭环**：`external_prefix_cache_hits_total +16,128`、`external_queries +16,388`（98.4%）、`load_get_keys +42`、**0.48 s**；本地 prefix hits=0 |
| OP-210 | 16:10 | 按用户要求停止全部服务（引擎 1/2 + MetaService） | 进程 0、端口 0、8 卡 HBM 5,421～5,580 MB |

当前已清理（2026-11-26 17:31 复核）：容器与镜像均已不存在（0/0），根盘 46 G 空闲。
宿主两个文件的 md5 全程未变（`635da2ed…` / `0764e9ff…`）。

### 结论

- `.5` 与 `.6`/`.7` 同构：原生 `device_urma` 的 CLOS 平面不可用，`TEST_MF_TRANSPORT_FULL_MESH=1` 下板内 8 die full mesh 可跑通单机池化。
- gate 命令在该机型上可通过（rc=0，device 0 与 device 2 都验证过），因此 P9 不会因 gate 被跳过。
- **两引擎池命中在 `.5` 也闭环**：引擎 1 写池后，引擎 2（本地空缓存）`external_prefix_cache_hits_total +16,128`、耗时 0.48 s，与 `.7`（16,128 / 0.44 s）一致。
- PR 侧已把 `TEST_MF_TRANSPORT_FULL_MESH=1` 加进 P9 的 `@patch.dict`（commit `62c198191`），并推送；5 条用例已分别用 `/e2e` 触发。

## 第四台机器 199.223.6.3（lab-worker-a5-04）

### 基线（08:39 只读采集）

| 项 | 值 |
|---|---|
| 主机名 / 硬件 | `lab-worker-a5-04`，8×Ascend950**PR**，128 GiB/die |
| 驱动 / Docker | `25.6.rc3.1` / `7.35.23`；Docker 25.0.3，data-root **`/home/l00563084/docker`**（`/home` 5.8 T） |
| `/etc/hccn.conf` | 0 字节 |
| `/etc/hixlep`、`/lib/route.conf` | `hixlep` 存在（11-19）；`/lib/route.conf` **不存在** |
| `/etc/hccl_rootinfo.json` | 14,833 B，`18e6e276…`（仅 plane_1）；备份 `*.bak.20261116094126`（19,416 B，含 CLOS） |
| 驱动 topo | 15,408 B，`eed1e8c3…`（44 边：28 PEER2PEER + 16 PEER2NET），**无备份** |
| UB | `urma_admin` 26 ACTIVE（`df08:0b00`）；`show topo` netlink 失败 |
| 占用 | 当时有 Nightly-A5 的 DP8 DeepSeek-V4-Flash 用例在跑（09:31 结束） |
| 磁盘 | 根盘 25 G 可用；`/home` 4.9 T 可用 |

### 操作记录

| ID | 时间 | 操作 | 结果 |
|---|---|---|---|
| OP-301 | 09:41 → 09:48 | `mkdir` + 后台 `docker pull` 同一 nightly 镜像 | `7022f3935bd7`，30.2 GB，全部落在 `/home`（根盘不变） |
| OP-302 | 09:49 | 创建容器 `pool_a5_04_20261126`（`f43abf06ba31`）——**不挂备份、不回放 topo**，只把宿主当前的 rootinfo 以只读方式挂入，driver/topo 用宿主现状 | 容器内 md5 与宿主一致（`18e6e276…` / `eed1e8c3…`），宿主未变 |
| OP-303 | 09:49 | 起 MetaService + 引擎 1（NPU0/1，18001，仅 `TEST_MF_TRANSPORT_FULL_MESH=1`） | `Application startup complete` |
| OP-304 | 09:55 | 引擎 1 打 16K prompt | 冷 18.44 s / 热 0.19 s，本地命中 **16,128**（98.4%） |
| OP-305 | 09:56 | 起引擎 2（NPU2/3，18002） | 模型加载完成（NPU2/3 ~116 GB），capture CUDA graphs 中 |
| OP-306 | **10:06:30** | **机器被外部重启**（`uptime -s` 证实，非本次操作）；容器 `Exited (255)` | 进程全部终止；宿主文件 md5 未变 |
| OP-307 | 10:08 | `docker start` 容器，重起 MetaService + 两引擎 | 10:14 双引擎 ready |
| OP-308 | 10:14 | 发现 docker 视图里容器/镜像消失（0/0），但进程仍在占卡、18001/18002 仍监听 | 改从宿主 `python3` 直接跑命中脚本 |
| OP-309 | 10:15 | engine1 与 engine2 打同一 16K prompt | engine1 冷 2.01 s / 热 0.19 s、命中 16,128；engine2 `external_hits +16,128`、`external_queries +16,388`、`load_get_keys +42`、**0.48 s** |
| OP-310 | 10:16 | `kill -9` 全部残留进程 | 进程 0、端口 0、HBM 5,024～5,285 MB、docker 0/0 |

### 结论

- **只加 `TEST_MF_TRANSPORT_FULL_MESH=1`、完全用宿主现状文件、不做任何回放即可跑通**——补上了 `.5` 报告里“未实测”的边界。
- 两引擎池命中 16,128 / 0.48 s，与 `.5`（0.48 s）、`.7`（0.44 s）一致。
- 该机出现过一次**外部重启**（10:06:30）和一次 **docker 状态被清空**（容器/镜像从 docker 视图消失但进程存活）；已清理残留进程，未改宿主文件（`18e6e276…` / `eed1e8c3…`）。

### 清理与恢复（10:20，按用户要求“保持现状”）

- 重启后 `/etc/docker/daemon.json` 被**外部**改为 `data-root=/home/docker`（重启前是 `/home/l00563084/docker`）；活跃 docker 因此是空的，CI 不受影响。
- 我们的 30.2 GB 镜像 + 容器元数据留在**已废弃的旧 data-root** `/home/l00563084/docker`（该目录共 57 G，约 27 G 为原已有内容）；经用户确认**保持现状**，未做任何宿主配置改动。
- `/mnt/share/tmp_validation/pool_validation_a5_04` 已回档到本地 `pool_ci/a5_watch/a5_04_pool_validation_20261126/`（20 文件 / 20.6 MB，关键日志 md5 已核对），随后删除远端目录。
- 最终状态：进程 0、端口 0、活跃 docker 0/0、HBM 5,241～5,290 MB、宿主 md5 未变。

### 追加：memlock=64MB 复现（12:1x，用户批准登录）

| ID | 时间 | 操作 | 结果 |
|---|---|---|---|
| OP-311 | 12:12 | 只读检查：宿主 `ulimit -l`、HugePages、芯片型号、宿主 md5、docker 资源 | 宿主 `ulimit -l` soft/hard 均 **65536 KB（=64MB）**；`HugePages_Total=0`；`8x Ascend950PR`；`rootinfo=18e6e276…`、`topo=eed1e8c3…`；0 容器 0 镜像 |
| OP-312 | 12:14 | 后台 `docker pull` 同一 nightly 镜像（日志 `pool_ulimit_20261126/docker_pull.log`） | 完成；`Docker Root Dir=/home/docker`，`/home` 余量 4.9T |
| OP-313 | 12:19 | 创建容器 `pool_ulimit_20261126`：参数同 OP-302，新增 `--ulimit memlock=67108864:67108864` | 容器内 `ulimit_l=65536 hard=65536`；`memfabric 1.3.0`；`npu-smi` 8 卡 |
| OP-314 | 12:20 | 容器内跑 CI 同款 gate：`TEST_MF_TRANSPORT_FULL_MESH=1 MF_HYBM_ENABLE_4K_PAGE=1 mfcli benchmark --protocol device_urma --device 0 --local-rank-size 8 --copysize 2097152 --copy-count 10 read` | **失败**：`rc=1`，22s；多 rank `process exited with code -11`（SIGSEGV），日志见 `hybm_remove_imported Assert e != nullptr`、`HalHostUnregisterEx ret:11`、`AclrtStreamAbort ... peer fault` |
| OP-315 | 12:20 | 创建容器 `pool_ulimit_unlim_20261126`（仅把 ulimit 改为 `-1:-1`），同跑 `rank_size=8` | **仍失败**：`rc=1`，24s，rank `-11` → 排除 memlock |
| OP-316 | 12:21 | 在 64MB 容器内跑 `rank_size=2` 对照 | **通过**：`rc=0`，19s（与 `.5`/`.7`/6.3 之前的 2 卡 gate 一致） |
| OP-317 | 12:21 | 在 64MB 容器内复跑 `rank_size=8` 确认 | **复现失败**：`rc=1`，25s，rank `-11` |

结论（本轮）：

- `TEST_MF_TRANSPORT_FULL_MESH=1` 下，**2 rank 可用、8 rank 在 6.3 上稳定崩溃**；与 memlock（64MB vs unlimited）无关，也与 HugePages=0 无关。
- 这是首次实测 8-rank gate：之前宿主只验证过 2-rank；CI 的 perf/ssd_hit gate 用的是 `local_rank_size=8`，因此在 A5 上必然失败（a5-8 表现是 120s 挂住，6.3 是 SIGSEGV，二者同属 8-rank full mesh 不可用）。
- 宿主 `rootinfo=18e6e276…`、`topo=eed1e8c3…` 前后未变；未做任何回放。

### 清理（21:2x，按用户“删除我们下载的任何东西”）

| 机器 | 操作 | 结果 |
|---|---|---|
| 6.3 | 归档 `pool_ulimit_20261126` 到本地 `a5_watch/a5_04_pool_ulimit_20261126`；准备 `docker rm -f` + `rmi r120` + 删目录 | 执行前发现我们的 2 个容器和 r120 镜像**已被外部清理**（21:16 仍在，21:2x 消失）；临时目录已删除；仅剩外部 `dsv4flash_dspark_r181` + r181 镜像 |
| 1.5 | 归档 `pool_validation_a5_01` 到本地 `a5_watch/a5_01_pool_validation_20261126`，删除远端目录 | Docker 0/0；共享目录仅剩 `docker-pool-rescue`（非我们） |
| 1.6 | 归档 `pool_validation_20261126`、`pool_mesh_20261126` 到本地 `a5_watch/a5_02_*`，删除远端目录 | Docker 0/0；共享目录仅剩 `docker-pool-rescue` |
| 1.7 | 无登录凭据，未现场复核 | 按 OP-108 已清理（0/0，目录已归档删除） |

宿主文件 md5 复核：1.5 `635da2ed/0764e9ff`、1.6 `80b6a2de/0764e9ff`、6.3 `18e6e276/eed1e8c3`，均未变。

遗留待定：6.3 旧 data-root `/home/l00563084/docker`（57G，重启前使用）可能仍含我们 11-25 拉取的 r120 镜像；该目录混有他人原有数据，未动，等待用户决定。

### 追加：r181 镜像 full mesh 与池化验证（13:42–14:1x UTC / 21:42–22:1x CST）

| ID | 操作 | 结果 |
|---|---|---|
| OP-318 | 用 r181 镜像创建容器 `pool_r181_20261126`（`--privileged --net=host --ipc=host --shm-size=100g --ulimit memlock=64MB`，宿主文件只读挂载，无任何宿主配置写入） | 容器内 `ulimit=65536`、`memfabric 1.3.0`、8x NPU；宿主 md5 前后未变 |
| OP-319 | full-mesh 卡数梯度（`mfcli benchmark --protocol device_urma --device 0`，`rank_size=4/8`，各 120s 上限） | **非确定性边界**：4-rank 9 次 5 过 4 崩；8-rank 7 次 5 过 2 崩（`-11`/`-6`）；r120 上 8-rank 2/2 崩，r181 明显改善但仍间歇失败 |
| OP-320 | 2 卡池化服务（TP2，NPU0/1，端口 18001，`TEST_MF_TRANSPORT_FULL_MESH=1`，Qwen3.8-27B-w8a8） | 冷 16K **18.32s**、热 **0.19s**、本地 `prefix_cache_hits` **+16,128**（98.4%），external=0 |
| OP-321 | 8 卡池化服务（`--data-parallel-size 8 --tensor-parallel-size 1`，端口 18002，同一 MetaService） | 启动约 6 分钟；req1 **2.67s**、req2 **0.47s**、`external_prefix_cache_hits` **+16,128**、`external_queries` +16,388、`load_get_keys` +21、`load_get_duration_seconds_count` +1 → 跨 DP rank 池命中成立 |
| OP-322 | 停止两套引擎与 MetaService，清理残留 APIServer 进程 | 端口 18001/18002/47001/47002/8000 全部关闭；8 卡 HBM 回 5.30–5.31 GB 基线；容器 `pool_r181_20261126` 保留空闲；宿主 md5 未变 |

结论更新：full mesh 不是“只有 2 卡可用”，r181 上 4/8 卡均可用但不稳定；池化服务在 2 卡和 8 卡（DP8）形态下都能拉起并完成 16K 命中。

| ID | 操作 | 结果 |
|---|---|---|
| OP-323 | 按用户明确确认执行恢复：归档 `pool_r181_20261126` 到本地 `a5_watch/a5_04_pool_r181_20261126`；`docker rm -f pool_r181_20261126 dsv4flash_dspark_r181`（**含外部容器，用户明确同意**）；`docker rmi` r181 镜像；删除远端临时目录 | **最终：0 容器 0 镜像**；8 卡 HBM 5.300–5.310 GB 基线；无 NPU 进程；18001/18002/47001/47002/8000 全部关闭；宿主 md5 `18e6e276…`/`eed1e8c3…` 未变；共享存储仅剩非我们的 `docker-pool-rescue` |




```
- 计划操作：
- 原因：
- 影响范围：
- 回滚步骤：
- 负责人确认（时间/方式）：
- 执行结果：
- 复核结果：
```
