# A5 Qwen3.8-27B KV Pool 用例：Nightly 调试与 memcache 挂死定位

> 记录时间：2026-12-18（首轮）～ 2026-12-21（整理）。
> 验证 PR：[vllm-project/vllm-ascend#26789](https://github.com/vllm-project/vllm-ascend/pull/26789)（draft，分支 `test/a5-kv-pool-qwen38-nightly`，作者 lizy124）。
> 来源用例：#24858 的 `test_qwen38_27b_w8a8_mxfp8_a5.py` 单卡 TP1 版本。
> 目的：把该用例单独放进 nightly 反复跑，定位阻塞点。本文件记录全部验证过程、日志证据和目前能下的结论，供下一步讨论。

---

## 1. 结论先行

1. **mooncake 后端稳定通过**：5 轮 nightly 中 `test_qwen38_w8a8_mxfp8_pool_ab[mooncake]` 每轮均 `PASSED`，accuracy（secret=8）、pool 命中校验、0.95 吞吐门禁都过。
2. **memcache 后端确定性挂死**：5 轮中 memcache pool leg 全部挂在**同一个位置**——HYBM 初始化早期（`store.init()` 内），与测试侧任何开关无关。
3. **根因在驱动/库兼容性，不是测试配置问题**：
   - runner 驱动为 HDK **25.6.rc3.1**（`Innerversion=V100R001C12SPC105B200`，CANN 9.3.0.P253）；
   - 镜像内 memcache_hybrid / HYBM 均为 **1.5.0（2026-12-13 build）**；
   - HYBM `HalGvaPrecheck` 把该驱动判为 **V5 → `HYBM_GVA_V4`**（现代 GVA/HAL 路径），但该驱动 `libascend_hal.so` **缺 `drvNotifyIdAddrOffset`** 等 V4 符号；
   - 挂死早于协议/传输层：`device_urma`/`device_uboe`、`use_layerwise`、`TRANSPORT_MANAGER` 都还没走到。
4. **测试侧 5 个开关全部无效**（挂点完全不变）：`TEST_MF_TRANSPORT_FULL_MESH=1`、`MF_HYBM_ENABLE_4K_PAGE=1`、`ASCEND_LOCAL_COMM_RES`、`use_layerwise=False`、`TRANSPORT_MANAGER=INDIRECT`。
5. **绕过路线全部封死**：`device_uboe` 不可用（runner 上 `/etc/hccn.conf` 不存在）；`device_sdma` 是 A3 路径（A5 不适用）；full-mesh 在单机 TP1 下本就无跨 rank 建链需求，无法改变 HYBM 早期初始化。
6. **回归疑点**：12.11-15 期间 P7/P8 曾在这套 CI 的 a5-8 上跑通 memcache；当时镜像的 memcache/hybm 还是 1.3.x 时代。当前 nightly 镜像 1.5.0 的 GVA 初始化路径变化是最大嫌疑，需核实 1.5.0 与 HDK 25.6 的组合是否被官方支持。

---

## 2. 用例与验证 PR

### 2.1 用例形态（与多 rank 历史用例的区别）

| 项 | 值 |
|---|---|
| 模型 | `Eco-Tech/Qwen3.8-27B-w8a8-mxfp8` |
| 拓扑 | **TP1 单卡（单 rank）**，27B mxfp8 权重约 33 GiB |
| 后端 | 参数化 `mooncake` / `memcache`（memcache 原 `use_layerwise=True`，第 4 轮改 False） |
| memcache 配置 | `device_urma`、`world_size=256`、DRAM 16 GB |
| 判据 | accuracy secret=8、pool 命中 ≥ 期望值、A/B 吞吐 ≥ 0.95 |

注意：历史可参考资料（P7/P8、runbook）大多基于 **TP8/DP8×TP1 多 rank**。本用例只有 rank 0，**不存在跨 die 建链**，因此 full-mesh 类开关本就不太可能是病根（第 2 轮实测证实）。

### 2.2 PR 内容与提交序列

PR 基于上游 main（`2f5bb0e8`），只含该用例 + nightly 注册 + 必需的 `run_pool_ab(throughput_ratio=...)` 参数支持。

| commit | 内容 |
|---|---|
| `b2ae3e136` | 初始：用例文件、`nightly_config.yaml` 注册（`kv-pool-qwen38-27b-w8a8-mxfp8-a5`，runner `linux-aarch64-a5-wlcb002-8`）、`kv_pool_watch.py` 增加 `throughput_ratio` 参数 |
| `a99fe0453` | 第 2 轮：`TEST_MF_TRANSPORT_FULL_MESH=1` |
| `af9b43f7a` | 第 3 轮：+`MF_HYBM_ENABLE_4K_PAGE=1`、条件注入 `ASCEND_LOCAL_COMM_RES={"version":"1.3"}` |
| `d1bc4f2af` | 诊断增强：MMC 日志级别 debug、打印注入环境变量（`[kv_pool_env]`） |
| `17ae2b050` | 第 4 轮：`use_layerwise=False`（走非 layerwise BM 路径） |
| `28435e51d` | 第 5 轮：`TRANSPORT_MANAGER=INDIRECT`；新增 `[kv_pool_diag]` 打印 `/etc/hccn.conf`、`/usr/local/Ascend/driver/version.info` |

触发方式：PR 评论 `/ci nightly kv-pool-qwen38-27b-w8a8-mxfp8-a5 [--log-path /tmp/vllm_ascend_single_node_kv_pool]`。注：nightly 命令有维护窗口（北京时间 23:00–09:00），窗口内触发会被 bot 拒绝。

---

## 3. 五轮 Nightly 结果

| 轮次 | run | commit | mooncake | memcache pool leg | 挂死点 |
|---|---|---|---|---|---|
| 1 | [50044810129](https://github.com/vllm-project/vllm-ascend/actions/runs/50044810129) | `b2ae3e136` | PASSED（12:19） | control leg accuracy 通过；pool leg 挂死 | HYBM GVA precheck 后 |
| 2 | [50071409662](https://github.com/vllm-project/vllm-ascend/actions/runs/50071409662) | `a99fe0453` | PASSED（14:40） | 同上，同点 | 完全不变 |
| 3 | [50197716268](https://github.com/vllm-project/vllm-ascend/actions/runs/50197716268) | `af9b43f7a` | PASSED（01:33 次日） | 同上，同点 | 完全不变 |
| 4 | [50230175334](https://github.com/vllm-project/vllm-ascend/actions/runs/50230175334) | `17ae2b050` | PASSED | 同上，同点（非 layerwise 也挂） | 完全不变 |
| 5 | [50267973204](https://github.com/vllm-project/vllm-ascend/actions/runs/50267973204) | `28435e51d` | PASSED（10:08Z） | 同上，同点 | 完全不变 |

每轮失败的最终形态一致：pool leg 日志中断后只剩 AccLink worker 每 0.5 秒 `Got 0` 空转，直到 job 240 分钟超时被杀，runner 报 `custom container implementation failed`。

---

## 4. 关键日志证据

### 4.1 挂死点原文（各轮逐字一致，以第 4/5 轮 debug 级为准）

```text
# SMEM 控制面已起来（rank 0，TP1 只有 1 个 rank）
INFO [SMEM smem.cpp:45 smem_init] smem init successfully, library version: 1.5.0, build time: Dec 13 2026 ...
INFO [SMEM smem_bm_entry_manager.cpp:152 AutoRanking] Success to auto ranking rankId: 0 deviceId: 0
INFO [SMEM smem_bm_entry_manager.cpp:92 Initialize] initialize store(tcp://127.0.0.1:...) world size(256) device(0) OK.

# HYBM 版本判定：先依次排除 V4/V3/V2/V1（这些 DEBUG 是正常过程，不是失败原因）
WARN  [HYBM hybm_gva_version.cpp:44] driver version path is not a valid real path:/etc/ascend_install.info
INFO  [HYBM hybm_gva_version.cpp:83] cannot found version file in /etc/ascend_install.info, use path:/usr/local/Ascend
INFO  [HYBM hybm_gva_version.cpp:89] get driver verison:V100R001C12SPC105B200
DEBUG [HYBM hybm_gva_version.cpp:146] Driver version mismatch, Customer is too low, read:V100R001C12SPC105B200 base:V100R001C23SPC005B219   # 排除 V4
DEBUG [HYBM hybm_gva_version.cpp:146] Driver version mismatch, Customer is too low, read:V100R001C12SPC105B200 base:V100R001C14B999          # V5_ED 排除
INFO  [HYBM hybm_gva_version.cpp:181 HalGvaPrecheck] Driver version V5 found

# 缺 V4 HAL 符号（该机基线记录里本就不存在此符号）
WARN  [HYBM dl_hal_api.cpp:208 LoadLibrary] Unable to call dlsym to load drvNotifyIdAddrOffset,
      reason: /usr/local/Ascend/driver/lib64/driver/libascend_hal.so: undefined symbol: drvNotifyIdAddrOffset

# —— 之后主线程永久阻塞，无任何 HYBM 后续日志 ——
# （`Success get deviceId...`、`hybm init successfully` 均未出现）
# 仅剩 AccLink 心跳空转：
DEBUG [AccLink acc_tcp_worker.cpp:210 RunInThread] Got 0 in worker AccWrk:0   # 每 0.5 秒直到超时
```

### 4.2 环境事实（第 5 轮 `[kv_pool_diag]` / `[kv_pool_env]` 实测）

```text
[kv_pool_diag] /etc/hccn.conf: unreadable (No such file or directory)
[kv_pool_diag] /usr/local/Ascend/driver/version.info:
  Version=25.6.rc3.1
  ascendhal_version=7.35.23
  Innerversion=V100R001C12SPC105B200
  compatible_version=[V100R001C21],[V100R001C22],[V100R001C23],[V100R001C25],[V100R001C10]

[kv_pool_env] backend=memcache FULL_MESH=1 HYBM_4K_PAGE=1 LOCAL_COMM_RES={"version":"1.3"}
```

job 前置 step 交叉验证：`npu-smi info` 显示 `npu-smi 25.6.rc3.1`；CANN 路径 `/usr/local/Ascend/cann-9.3.0.P253`。

第 5 轮另观察到：`TRANSPORT_MANAGER is deprecated, please use 'MF_TRANSPORT_MANAGER' instead`（说明 1.5.0 识别了变量并读取，但**没有出现** `TRANSPORT_MANAGER==INDIRECT, using indirect...` 日志 → 挂死在 transport manager 创建之前）。

### 4.3 memcache 侧 artifact（第 4 轮 `--log-path` 收集）

- `memcache.log` 只有 MetaService 启动记录（正常，无异常）；
- `mmc-local.conf` 与预期一致（`device_urma`、`world_size=256`、DRAM 16 GB）；
- LocalService（卡住的一侧）日志只在 job log 里，即 4.1 的内容。

---

## 5. 代码级定位：挂在 HYBM 初始化哪一步

对照开源 `Ascend/memfabric_hybrid` 源码（注意：镜像内是内部 build，commit `297b47b0` 在公开仓库不存在，以下为公开主干源码，行号与 1.5.0 日志吻合）：

`hybm_init()` 的执行序列（`src/hybm/csrc/hybm_entry.cpp`）：

```text
HalGvaPrecheck()          # 已看到 "Driver version V5 found" → checkVer = HYBM_GVA_V4
hybm_load_library()       # 已看到 dl_hal_api dlsym WARN（DL_LOAD_SYM 只告警不中止）
  ├─ DlHybridApi::LoadLibrary   # libascend acl 等
  ├─ DlHalApi::LoadLibrary      # ← 最后一条日志在这里（drvNotifyIdAddrOffset）
  ├─ DlHccpApi::LoadLibrary     # dlopen libra.so / libtsdclient.so
  ├─ DlHcclApi::LoadLibrary
  └─ DlHcomApi::LoadLibrary
ptracer_init()            # 无日志证据
hybm_init_hbm_gva()       # 入口 INFO（"Success get deviceId..."）从未出现 → 没走到这里
```

**结论：阻塞发生在 `hybm_load_library()` 内部（`DlHalApi::LoadLibrary` 之后某处）或 `ptracer_init()`，尚未进入 GVA meta 内存分配（`hybm_init_hbm_gva`）。**

`HalGvaPrecheck` 的版本映射（`hybm_gva_version.cpp`）：

```cpp
DRIVER_VER_V5_ST = "V100R001C10B001"; // hdk26.0.0
DRIVER_VER_V5_ED = "V100R001C14B999";
...
if (!DriverVersionCheck(DRIVER_VER_V5_ED) && DriverVersionCheck(DRIVER_VER_V5_ST)) {
    checkVer = HYBM_GVA_V4;   // V5 段 → 按 V4 处理
}
```

本机 `C12SPC105B200` 落在 `[C10B001, C14B999)` → 判 V5 → `HYBM_GVA_V4` → 后续走现代 HAL API（`halMemAddressReserve`/`halMemCreate`/`halMemMap`）。**版本判定把 25.6 驱动当成了 26.x 能力的驱动，但库里的 V4 HAL 符号并不存在**，这与挂死现象一致。

`drvNotifyIdAddrOffset` 本身用于 `HybmStreamNotify::Init`（stream notify 路径），dlsym 失败只打 WARN；真正阻塞点更靠后，需现场堆栈才能精确定位到具体调用。

---

## 6. 与历史可参考资料的对照

| 参考 | 内容 | 与本次的关系 |
|---|---|---|
| `pool_ci/diagnostics/20261204_pool_watch_key_operations_runbook.md` §2 | 单机 full-mesh 三件套：`TEST_MF_TRANSPORT_FULL_MESH=1` + `MF_HYBM_ENABLE_4K_PAGE=1` + `ASCEND_LOCAL_COMM_RES` | 第 3 轮全加了，挂点不变；该方案针对多 rank 选路，本用例 TP1 不适用 |
| 同文档 §8.8 | 单机 memcache 挂死历史：rank 域污染 / `device_urma` 选路不成立 | 本次挂点更早（HYBM init），不是同一问题 |
| `pool_ci/current_report.md` P7/P8 | 12.11-15 在 a5-8 用 full-mesh 跑通 memcache（642s PASS） | 当时 memcache/hybm 为 1.3.x 时代，与当前 1.5.0 不同 → 回归疑点 |
| 社区 issue #20396 | 800I_A2 老驱动缺 libhcom.so → HYBM 挂死 | 同族问题（驱动/库不兼容 → 静默挂死），但硬件/驱动不同 |
| 社区 issue #26920 | GLM-5.3 + memcache 1.5.0 启动挂死（多机 QP 建链） | 同库版本，但挂在建链阶段，与本次不同阶段 |
| 社区 docs（kv_cache_pool_ascend_store） | memcache 需 memfabric-hybrid ≥ 1.3.0；950 需 UBOE/UB 挂载 | 无针对本组合（1.5.0 + 25.6）的明确支持说明 |

---

## 7. 已排除 / 已封死的路线

| 路线 | 状态 | 依据 |
|---|---|---|
| 调测试环境变量（5 个开关） | 全部无效 | 5 轮挂点逐字一致 |
| 换 `device_uboe` | 不可用 | runner 无 `/etc/hccn.conf`，`hccn_tool` 无 IP |
| 换 `device_sdma` | 不适用 | A3 本地 DMA 路径，A5 不用（未测，仅作排除记录） |
| full-mesh 绕选路 | 不适用 | TP1 无跨 rank 建链；且挂点在 HYBM init，早于选路 |
| `TRANSPORT_MANAGER=INDIRECT` 降级 | 无效 | 没走到 transport manager 创建 |
| 关 layerwise | 无效 | 第 4 轮证明与 GVA layerwise 数据面无关 |

---

## 8. 待讨论 / 下一步建议

1. **向 memcache/HYBM 团队确认兼容性**：memcache_hybrid 1.5.0（2026-12-13 build）在 HDK 25.6.rc3.1（`C12SPC105B200`）上是否是受支持组合？V5→V4 的版本映射在该驱动上是否成立？（疑似 1.5.0 对 25.6 的兼容性回归）
2. **拿现场堆栈**：下次复现时（或本地可复现环境）对卡住的 EngineCore 进程做 py-spy dump / gdb，定位到 `hybm_load_library` 内具体哪个 `dlopen`/调用在阻塞，把结论从"初始化早期"推进到具体函数。
3. **确认 nightly 镜像 pinning**：12.11-15 通过时的镜像 vs 当前镜像的 memcache_hybrid 版本差（1.3.x → 1.5.0）是否即变量；能否用旧版 memcache 在现镜像/现驱动上验证（验证回归假设的最直接实验）。
4. **CI 侧改进（独立于本次修复）**：memcache pool 场景应有初始化超时保护（store.init 超时快速失败/skip），避免每次挂死都烧掉 240 分钟 CI 机时；`kv_pool_watch.py` 的 `_preflight_probe()` 目前是空实现，是合适的挂载点。
5. **环境修复后的回归验证**：驱动升级或库修复后，重新触发 `/ci nightly kv-pool-qwen38-27b-w8a8-mxfp8-a5`，mooncake 已稳定，预期 memcache 可随即验证。

---

## 附：过程记录索引

- PR #26789 的 `[nightly-debug]` 系列评论：每轮触发链接、进展、结论均已留痕（含 run URL）。
- 原始 job 日志（本地缓存）：第 1–5 轮分别对应 run 50044810129 / 50071409662 / 50197716268 / 50230175334 / 50267973204 的 `single-node (main, kv-pool-qwen38-27b-w8a8-mxfp8-a5, ...)` job。
- 本文件只记录与本用例直接相关的证据；机器特定信息（IP、容器名等）不在此展开。
