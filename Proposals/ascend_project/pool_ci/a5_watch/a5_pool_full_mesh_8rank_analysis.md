# A5 池化 FULL_MESH 卡数边界与镜像差异分析（2026-11-26/27）

## 1. 目的

回答三个问题：

1. 为什么“登录服务器验证”能跑通，而 PR CI 跑不了？
2. `TEST_MF_TRANSPORT_FULL_MESH=1` 是否存在“只有 2 卡可用”的硬边界？
3. 换用 r181 镜像后，结论有什么变化？

数据范围：2026-11-26 的 CI 日志（P9 / perf / ssd_hit）、6.3 宿主 r120 实验、6.3 宿主 r181 实验（4/8-rank 梯度 + 2 卡/8 卡池化服务）。

## 2. 结论摘要

1. **不存在“只有 2 卡可用”的硬边界。** r120 上 8-rank 2/2 崩溃；r181 上 4-rank 9 次 5 过 4 崩、8-rank 7 次 5 过 2 崩。full mesh 在 4/8 卡是**间歇性失败**（约 30–45%），与 memlock、HugePages 无关。
2. **P9 的 2 卡 pod 问题是另一回事，且是确定性的**：full mesh 按宿主 8 个 localId 建 7 个 endpoint，2 卡 pod 只有 2 个设备句柄 → `endpointCount=7 ret=-5`。换镜像不解决。
3. **CI 8 卡用例在 r120 上必然 skip**：perf 两个 variant 都 120s 超时，ssd_hit 两个 variant 都 rc=1（约 18.8s）；根因与宿主的 8-rank 失败一致。
4. **r181 上端到端可用**：
   - 2 卡 TP2 服务：冷 16K 18.32s、热 0.19s、本地命中 16,128；
   - 8 卡 DP8×TP1 服务：跨 DP rank 外部命中 16,128、0.47s、`load_get_keys +21`。
5. **CI 的 skip 展示仍有缺陷**：`pytest.skip → rc=0 → PASSED:`，job 显示绿色，掩盖“没有执行”。

## 3. 数据来源

### 3.1 CI（r120 构建）

| 用例 | run / job | runner | 关键结果 |
|---|---|---|---|
| P9 `test_qwen38_mamba_pool.py` | run `45809021692` | a5-2，`num_npus=2` | gate rc=1，18s；用例 43.6s skip |
| perf `test_pool_perf.py` | run `45813652555`，job `139889371241`（950DT）/ `139889371282`（950PR） | a5-8，`num_npus=8` | gate 均 120s 超时；用例 146s / 160s skip |
| ssd_hit `test_pool_ssd_hit.py` | run `45813651824`，job `139889385162` / `139889385267` | a5-8，`num_npus=8` | gate 均 rc=1，约 18.8s；用例 44.8s skip |

PR head：`2617f0df0`（perf / ssd_hit 已加 `TEST_MF_TRANSPORT_FULL_MESH=1`；gate 仍为 8 rank）。

### 3.2 宿主 6.3（`199.223.6.3`，lab-worker-a5-04）

- 机型：8x `Ascend950PR`；宿主 `ulimit -l` = 64MB；`HugePages_Total=0`。
- 宿主文件：`rootinfo=18e6e276…`、`topo=eed1e8c3…`，全程未变，未做任何回放。
- r120 实验容器：`pool_ulimit_20261126`（64MB）、`pool_ulimit_unlim_20261126`（unlimited）。
- r181 实验容器：`pool_r181_20261126`（64MB，镜像 `...-20261125-r181`）。
- 操作记录见 [ci_machine_operation_log.md](../pool_machine_validation/ci_machine_operation_log.md) OP-311～OP-323。

## 4. 证据

### 4.1 CI a5-2（P9）：2 卡 pod 建不出 8-localId full mesh

```text
[memcache_transfer_gate] host: serial=To Be Filled By O.E.M. npu=2xAscend950PR uburma=10
rootinfo=635da2ed topo=0764e9ff /etc/hixlep=n,/lib/route.conf=n
[memcache_transfer_gate] probe: cmd=mfcli benchmark --protocol device_urma --device 0
--local-rank-size 2 --copysize 2097152 --copy-count 10 read
full_mesh=1 4k_page=1 memfabric=1.3.0 ulimit_l=64MB hugepages=0
[memcache_transfer_gate] memcache transfer gate failed rc=1 after 18.2s ...
device_urma create endpoints and init resources failed, protocol=UBC_CTP
rankId=1 endpointCount=7 ret=-5
```

- env 已生效；`endpointCount=7` = 8 个 localId 中除自己外的 7 个对端。
- pod 只映射 2 张卡，其余 6 个 localId 的设备句柄不在容器内 → `ret=-5`。
- 结论：只要 `num_npus=2`，`device_urma + FULL_MESH` 不可能成功，与用例代码、镜像版本无关。

### 4.2 CI a5-8（perf / ssd_hit）：r120 上 8-rank 必失败

```text
[memcache_transfer_gate] host: ... npu=8xAscend950DT ... 
[memcache_transfer_gate] probe: ... --local-rank-size 8 ... full_mesh=1 ...
[memcache_transfer_gate] memcache transfer gate: device_urma did not finish in 120s
```

- perf 两个 variant：950DT（rootinfo `229683b7`）与 950PR（rootinfo `635da2ed`）均 120s 超时。
- ssd_hit 两个 variant：950DT（rootinfo `229683b7` / `e9b2c1a7`）均 rc=1、约 18.8s。
- 与 6.3 r120 宿主的 8-rank 失败时间窗/形态一致。

### 4.3 6.3 宿主 r120：2 rank 通过，8 rank 崩溃

| 组 | 容器 ulimit | rank 数 | 结果 |
|---|---|---|---|
| A | unlimited | 8 | **失败** rc=1，24s，多 rank `-11` |
| B | 64MB | 2 | **通过** rc=0，19s |
| C | 64MB | 8 | **失败** rc=1，25s，rank `-11` |

- unlimited 与 64MB 结果一致 → 排除 memlock；`HugePages=0` 与 CI 相同 → 排除 HugePages。
- r120 上 8-rank 2/2 失败，当时看起来像“8-rank 不可用”。

### 4.4 6.3 宿主 r181：4/8 rank 都是间歇性失败

容器 `pool_r181_20261126`，`ulimit=64MB`，`memfabric 1.3.0`，8x 950PR：

| rank 数 | 运行次数 | 通过 | 失败 | 失败形态 |
|---|---|---|---|---|
| 4 | 9 | 5 | 4 | `rank N: process exited with code -11`，`table=0` |
| 8 | 7 | 5 | 2 | `-11` / `-6`（SIGABRT），`table=0` |

- 失败都发生在初始化/拷贝阶段（没有打印带宽结果表），不是单纯 teardown。
- 成功样例：4-rank `TotalSize 81920KB / 57249us / 1.465 GB/s`。
- 结论：r181 比 r120 明显改善（8-rank 从 0/2 到 5/7），但 full mesh 仍有竞态。

### 4.5 r181 上的池化服务（端到端）

**2 卡 TP2（NPU0/1，端口 18001）**

| 指标 | 结果 |
|---|---|
| 冷请求（16,388 tokens） | 18.32s |
| 热请求 | 0.19s |
| 本地命中 | `prefix_cache_hits +16,128`（98.4%） |
| 外部命中 | 0（单引擎，符合预期） |

**8 卡 DP8×TP1（端口 18002，同一 MetaService）**

| 指标 | 结果 |
|---|---|
| 启动到健康 | 约 6 分钟 |
| req1 | 2.67s |
| req2 | 0.47s |
| 外部命中 | `external_prefix_cache_hits +16,128` |
| 外部查询 | `external_queries +16,388` |
| 池加载 | `load_get_keys +21`、`load_get_duration_seconds_count +1` |

- req1 与 req2 被调度到不同 DP rank，req2 从池中命中 req1 写入的 16,128 tokens → **跨 DP rank 池化成立**。
- 说明 8 卡池化本身可用；CI 8 卡用例失败的主因是 r120 的 8-rank full mesh，而不是 DP8 池化路径。

### 4.6 追加观测（2026-11-27）：8 卡 pod 上 2-rank 也会挂

把 P9 的 `runner_mapping` 从 `a5-2` 改到 `a5-8` 后，重跑 P9（run `45925624425`）：

| variant | 机器指纹 | gate（`local_rank_size=2`） | 结果 |
|---|---|---|---|
| c410543d | 8x950PR，rootinfo `635da2ed` | **120s 超时** | skip，job 仍 success |
| v0.34.0 | 8x950DT，rootinfo `229683b7` | **120s 超时** | skip，job 仍 success |

- 8 卡已经可见，但 2-rank gate 仍挂住，说明**卡数不是唯一变量**。
- CI 作业容器（`_selected_tests.yaml`）只配置了 `image`/`env`，没有 `options`：默认 bridge 网络、默认 IPC、`/dev/shm` 64MB；而宿主验证用的是 `--net=host --ipc=host --shm-size=100g`。
- 已提交下一轮实验（run `45933809788`）：给 e2e 容器加 `--ipc=host --shm-size=100g --net=host`，probe 打印 `/dev/shm` 大小，gate 失败重试 3 次；同时全 skip 的 target 现在会标记 `SKIPPED` 并让 job 失败。

**第二轮结果（run `45933809788`，仍用 11-13 的 CANN base）**

- 容器 options 生效：`probe: ... shm=524288MB`（512GB），说明 host IPC 已生效。
- gate 仍失败（8x950DT，rootinfo `80b6a2de`）：
  - attempt 1/3：120.1s 超时；
  - attempt 2/3：120.1s 超时；
  - attempt 3/3：17.6s，`rc=1`，`InitTransManager Failed to open device, ret: -1, protocol: 256`。
- 说明 `/dev/shm`/host IPC 不是唯一原因，CI base 镜像的运行时版本成为首要嫌疑。
- skip 展示修复在本轮未生效：`all_tests_skipped` 用全日志反查，被 gate 自己输出的 `attempt 3/3 failed` 命中；已改为只解析 pytest 最后一行 summary。
- 已查到 SWR 上有更新的 CANN base：
  - `9.3.0_20261120160600-950-ubuntu22.04-py3.12`
  - `9.3.0_20261124154731-950-ubuntu22.04-py3.12`
  - `9.3.0_20261125184600-950-ubuntu22.04-py3.12`（最新，对应 r181 时期）
- 已把 a5 的 `image_tag` 升到 `9.3.0_20261125184600-950-ubuntu22.04-py3.12`，触发 run `45951291962`（排队中）。

## 5. 已证实结论

1. **full mesh 不是“只有 2 卡可用”**：r181 上 4/8 rank 都能成功，但存在约 30–45% 的间歇性崩溃；r120 上 8-rank 2/2 失败，说明镜像版本显著影响稳定性。
2. **P9 在 a5-2 上确定失败**：2 卡 pod 无法实例化宿主级 8-localId full mesh（`endpointCount=7 ret=-5`），与镜像无关。
3. **CI 8 卡用例在 r120 上必然 skip**：perf 120s 超时、ssd_hit rc=1，与宿主 r120 8-rank 失败一致。
4. **r181 上 2 卡与 8 卡池化都能跑通并命中 16,128**：2 卡本地命中 0.19s；8 卡 DP8 跨 rank 外部命中 0.47s。
5. **CI 的 skip 展示有缺陷**：`pytest.skip` 返回 rc=0，脚本打印 `PASSED:`，job 变绿但用例未执行。

## 6. 还不能下结论的部分

1. **间歇性失败的根因**：4/8 rank 的 SIGSEGV/SIGABRT 发生在 init/copy，具体是 HYBM 还是 memfabric benchmark 自身路径未定；`link EXCHANGED` 曾成功，不能排除 benchmark 模式缺陷。
2. **3-rank 未测**：按用户要求只跑 4/8，失败阈值仍未知。
3. **r181 在 950DT 上的表现**：本次 r181 实验只在 950PR 的 6.3 上做；CI 的 950DT 机器未验证。
4. **DP8 服务的稳定性**：8 卡 DP8 启动并命中一次成功；未做多次重启统计，无法量化启动失败率。
5. **CI 镜像对应的 r181 tag**：6.3 上的镜像是 `...-20261125-r181`，CI `runner_label` 里的 tag 对应更早构建；registry 中是否有对应的新 tag 需要确认。
6. **mooncake（P2/P4）**：当时只确认 `urma_admin show topo` rc=1；FULL_MESH 不解决 HIXL/CLOS 依赖。后续 P2（TP8）已用 HIXL `link_priority=PEER2PEER` 跑通，P4 受 HCCL 4 rank 缺陷阻塞（与 mooncake 无关）。
7. **CI 快速失败的首条错误未捕获**：打点只保留关键字行 + 末尾 20 行，teardown 日志会淹没第一现场。

## 7. 影响与可选方案

| 对象 | 方案 | 说明 |
|---|---|---|
| CI 镜像 | 升级到 r181 或更新 | 8-rank 成功率从 0/2 提升到 5/7，DP8 池化实测可用；需确认 registry 对应 tag |
| perf / ssd_hit gate | 保留 8 rank + 失败重试（2–3 次） | 覆盖 8 卡拓扑，同时吸收间歇性崩溃；避免一次 rc=1 就 skip |
| perf / ssd_hit gate | 降到 2 rank | 探针稳定，但不再覆盖 8 卡拓扑；只作为快速 smoke |
| P9 | 改 `num_npus: 8` | **已实测：仅改 8 卡不够**，2-rank gate 仍 120s 超时；需同时对齐容器命名空间 |
| P9 | 8 卡 + `--ipc=host --shm-size=100g --net=host` | 正在验证（run `45933809788`）；若通过，说明 CI 容器隔离是主因 |
| P9 | 接受 a5-2 skip | 等产品提供“仅对 pod 内 localId 组 mesh”的能力 |
| mooncake（P2/P4） | 后续已解 | P2（TP8）已用 HIXL `link_priority=PEER2PEER` 跑通；P4 受 HCCL 4 rank 缺陷阻塞，与 mooncake 无关（本表为 11-26/27 快照） |
| CI 报告 | 区分 skipped / passed | 避免“没跑却显示成功” |

## 8. 附：耗时构成

以 perf 的 `v0.34.0` job（`139889371241`）为例：

- 总时长约 18 分 45 秒；
- `Install vllm-project/vllm-ascend with device`：**14 分 13 秒**（源码编译，占 77%）；
- `Run selected tests with device`：90 秒；
- `Initialize containers`：13 秒（镜像已在 runner 本地，无 30GB 拉取）。

结论：慢在编译步骤，不是 gate、不是模型加载、也不是打点引入。
