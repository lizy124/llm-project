# 05 过程与结果

## 1. 测试计划（执行前建立）

### 1.1 正确性 / 池读探针

| 场景 | 目的 | 配置 | 轮数 | 判据 |
|---|---|---|---|---|
| S1 开池探针 | 复验冷写、冷 rank 池读、key 生命周期 | pool，本地缓存开 | 3 次（2 次无效） | 16/16 + 冷 rank load_keys/hits > 0 |
| S2 关池探针 | 对照：冷 rank 全量 prefill | nopool，本地缓存开 | 1 次 | 无池指标、冷 rank 重算 |

### 1.2 性能 A/B（N5 口径）

| 项 | A 腿 | B 腿 |
|---|---|---|
| 池 | 开（MooncakeHybrid + AscendStore） | 关（仅 MooncakeHybrid） |
| 本地 prefix cache | **关**（`--no-enable-prefix-caching`） | **开** |
| 负载 | 36,408 token/请求（共享 32,768 + tail 3,640），32 条、并发 16 | 同左 |
| 采样 | seed 16 → warmup 2×2 → 等池 key ≥256 → settle 1 s → 2 波 × 16 | seed 16 → warmup 2×2 → settle 1 s → 2 波 × 16 |
| 指标 | input throughput = 32 × 36,408 / 两波总耗时 | 同左 |
| 门禁 | A ≥ 0.85 × B | — |
| 控制有效性 | 池读 load_keys/hits 显著 > 0 | 本地 `prefix_cache_hits` Δ > 0 |

64K（65,536/59,008/6,528）同口径先试，A 腿导致 P 引擎崩溃，见 1.3。

### 1.3 64K 尝试

- 65,536 token/请求、32 条、并发 16，A 腿（pool）在计时阶段触发 P 侧 `EE1002` / transfer timeout / Gloo reset，4 个 P rank 崩溃 → ENV_BLOCKED。

## 2. 运行索引

| 运行 | 场景 | 时间 | 结果 | 说明 |
|---|---|---|---|---|
| [20261208_dsv41_pool_01](runs/20261208_dsv41_pool_01/README.md) | S1 探针 | 11:31 | 部分有效 | 冷启动 30.5 s → 3.03 s；probe 落热 rank |
| [20261208_dsv41_pool_02](runs/20261208_dsv41_pool_02/README.md) | S1 探针 | 11:36 | 无效 | filler 太短，probe 落热 rank |
| [20261208_dsv41_pool_03](runs/20261208_dsv41_pool_03/README.md) | S1 探针 | 11:37 | 有效 | 冷 rank 读 22 keys / 2816 token |
| [20261208_dsv41_nopool_01](runs/20261208_dsv41_nopool_01/README.md) | S2 探针 | 11:51 | 有效 | 无池指标，冷 rank 重算 |
| [20261208_dsv41_pool_perf_64k_failed_01](runs/20261208_dsv41_pool_perf_64k_failed_01/README.md) | 64K A 腿 | 15:0x | **ENV_BLOCKED** | P 引擎崩溃（EE1002） |
| [20261208_dsv41_pool_perf_32k_01](runs/20261208_dsv41_pool_perf_32k_01/README.md) | 32K A 腿（本地开） | 14:46 | 无效 | 池读 0，wave2 为本地缓存 |
| [20261208_dsv41_nopool_perf_32k_01](runs/20261208_dsv41_nopool_perf_32k_01/README.md) | 32K B 腿 | 14:56 | 有效 | 332,764 tok/s，控制命中有效 |
| [20261208_dsv41_pool_nolocal_perf_32k_01](runs/20261208_dsv41_pool_nolocal_perf_32k_01/README.md) | 32K A 腿（本地关） | 15:19 | 有效 | 329,475 tok/s，池读真实发生 |
| [20261209_dsv41_pool_nolocal_perf_32k_01](runs/20261209_dsv41_pool_nolocal_perf_32k_01/README.md) | 32K A 腿（本地关） | 13:24 | 有效 | 397,260 tok/s，热池；master Get≈1.4k items/s |
| [20261209_dsv41_nopool_perf_32k_01](runs/20261209_dsv41_nopool_perf_32k_01/README.md) | 32K B 腿 | 13:38 | 有效 | 309,201 tok/s，本地命中有效 |
| [20261209_dsv41_pool_nolocal_perf_32k_02](runs/20261209_dsv41_pool_nolocal_perf_32k_02/README.md) | 32K A 腿（seed 8） | 17:31 | 有效 | **415,081 tok/s，16 并发 PASS** |
| [20261209_dsv41_nopool_perf_32k_02](runs/20261209_dsv41_nopool_perf_32k_02/README.md) | 32K B 腿 | 17:46 | 有效 | 329,153 tok/s，16 并发 PASS |
| 20261209 A 腿冷池轮（远端 `..._06`） | 32K A 腿 | 13:0x | 无效 | master 刚重建，wave1 106.8 s，仅作冷启动记录 |
| 20261209 A 腿 seed16 崩溃轮（远端 `..._08`） | 32K A 腿 | 17:0x | 无效 | P DP4 worker segfault(-11)、DP5 EngineDead；seed 降 8 后通过 |

## 3. 结果汇总

### 3.1 32K 性能 A/B（主结果）

| 项 | A（开池，本地关） | B（关池，本地开） |
|---|---|---|
| wave1 | 1.828 s | 1.730 s |
| wave2 | 1.708 s | 1.771 s |
| 总计 | 3.536 s | 3.501 s |
| **throughput** | **329,475.409 tok/s** | **332,764.224 tok/s** |
| 比值 | **0.990** | 1.0 |
| 门禁（0.85） | ✅ PASS | — |

### 3.2 A 腿池命中证据

| P 端口 | `ascend_store_load_get_keys_total` | `external_prefix_cache_hits_total` | load_get 调用/累计耗时 |
|---|---|---|---|
| 7100 | +1860 | +238,080 | 7 / 0.035 s |
| 7101 | +1872 | +239,616 | 7 / 2.128 s |
| 7102 | +1304 | +166,912 | 5 / 2.045 s |
| 7103 | +1304 | +166,912 | 5 / 40.556 s |
| 7104 | +1304 | +166,912 | 5 / 2.073 s |
| 7105 | +1304 | +166,912 | 5 / 2.092 s |
| 7106 | +1304 | +166,912 | 5 / 40.329 s |
| 7107 | +1304 | +166,912 | 5 / 40.551 s |

- 冷池首次读取个别批次约 40 s，发生在 seed/warmup；计时波次读取约 2 s，两波 1.7–1.8 s。
- `master_key_count` 704，`batch_put_end 1840 items`，失败 0。

### 3.3 B 腿控制有效性

P 侧本地 `prefix_cache_hits_total`：7100 +243,712、7101 +240,128、7102–7107 各 +167,424；无 `ascend_store_*` 读数。

### 3.4 正确性 / 生命周期（前期探针）

- 真冷启动 3k prompt：30.537 s → 同 prompt 第二次 3.030 s。
- 冷 rank P7101 池读：`load_keys +22`、`external hits +2816`（22×128）。
- `master_key_count` 69 稳定 ≥10 min，evicted=0；停 P 后归零。

### 3.5 64K 失败

- P 日志：`EE1002 Stream synchronization timeout`、`Transfer timeout`、Gloo reset、`EngineDeadError`。
- 28 上只剩 4 个 `vllm serve`，HBM 88–91 GB；master `failed_items 8`、`partial_successes 3`。
- 64K A 腿无有效吞吐数据。

### 3.6 2026-12-09 复验（32K/N5 同口径）

| 项 | A（开池，本地关） | B（关池，本地开） |
|---|---|---|
| wave1 | 1.564 s | 1.844 s |
| wave2 | 1.369 s | 1.924 s |
| 总计 | 2.933 s | 3.768 s |
| **throughput** | **397,259.541 tok/s** | **309,200.944 tok/s** |
| 比值 | **1.285** | 1.0 |
| 门禁（0.85） | ✅ PASS | — |

- A 腿池读证据（master 日志，13:23–13:24）：Batch Get 435→1,418 items/s、ExistKey 767→1,505 items/s、Keys 284→592；累计 `put_end 592`、`get_replica_list 25,736 items`，失败 0。
- B 腿控制证据：8 个 P 端口无 `ascend_store_*`；本地 `prefix_cache_hits` 每 rank +167,424～+243,712；同时段 master Keys=0、Put/Get/Exist 全 0。
- 同日 13:0x 的 A 腿（远端 `..._06`）无效：master 刚重启、池全冷，wave1 106.8 s、吞吐 10,739 tok/s；热池重跑（`..._07`）后恢复正常，两轮数据不混用。
- 缺口：本轮 `metrics_pre/post.txt` 因 `collect_metrics.sh` 未传输出参数而为空，池读改用 master 侧证据；后续轮次按 `collect_metrics.sh <out>` 调用。

### 3.7 2026-12-09 17:31 复现（seed 8，计时 16 并发）

| 项 | A（开池，本地关） | B（关池，本地开） |
|---|---|---|
| wave1 | 1.266 s | 1.826 s |
| wave2 | 1.541 s | 1.714 s |
| 总计 | 2.807 s | 3.540 s |
| **throughput** | **415,081.129 tok/s** | **329,153.345 tok/s** |
| 比值 | **1.261** | 1.0 |
| 并发 | 16 ✅ | 16 ✅ |

- 口径说明：A 腿 seed 并发由 16 降为 8（seed 只灌池），计时仍为 32 条 × 并发 16，与标准口径一致；B 腿 seed 16。
- A 池读证据：8 个 rank `load_keys +1336~1932`、`external hits +171k~247k`；master `get_replica +12,020`、`put_end +28`、keys 676→704。
- B 控制证据：无 `ascend_store_*`；本地 `prefix_cache_hits +167,424~243,712`。
- 同环境 seed 16 首跑失败：P DP4 `VllmWorker-0` 段错误（exit -11）、DP5 `EngineDead`；全量清理重启后 seed 8 通过（详见 6.2 与 run README）。

## 4. 验收标准对照

| ID | 结论 | 证据 |
|---|---|---|
| AC1 | ✅ | 各轮 16/16 + proxy 8P8D |
| AC2 | ✅ | key_count 0→22→69→1136→704；写入失败 0（32K） |
| AC3 | ✅ | 冷 rank 探针 22 keys/2816 hits；32K A 腿 load_keys 1304–1872 |
| AC4 | ✅ | 30.537 s → 3.030 s |
| AC5 | ✅ | 69 keys 稳定 ≥10 min；停 P 后 0 |
| AC6 | ✅ **PASS** | 32K A/B 三次复验：0.990（12-08）、1.285（12-09 13:24）、1.261（12-09 17:31）均 ≥ 0.85；末次计时 16 并发 0 error |
| AC7 | ✅ | 全程经 proxy 发推理请求；D 侧 PD 直传与禁止直连单 rank 已记录 |
| AC8 | ✅ | 每轮身份/命令/raw/判定/复算方法齐全 |

## 5. 结论

1. **32K/N5 口径下池化性能可用**：12-08 A 329,475 vs B 332,764（0.990）、12-09 13:24 A 397,260 vs B 309,201（1.285）、12-09 17:31 A 415,081 vs B 329,153（1.261），三次均通过 0.85 门禁；A 侧 `load_keys` / master Get/Exist 证明池读真实发生。
2. **64K 口径不可用**：同一负载放大到 64K（512 block/请求）会触发 P 侧 transfer/stream 同步超时并导致引擎崩溃，属新的阻塞项，需要单独定位（layerwise 或 transfer 超时参数）。
3. **本地 prefix cache 开启时测不到池读**：A 腿 wave2 的加速来自本地缓存，池读为 0；要测池读必须按 N5 口径关闭本地缓存（或用 dev mode 在计时前清缓存）。
4. 探针阶段结论仍成立：池写入、冷 rank 池读、key 生命周期与实例绑定行为均可复现。
5. **16 并发稳定性有前提**：大块（284 block/请求）并发写/读池时，P worker 有段错误风险；seed 降到 8 后同一环境可稳定通过，计时 16 并发 0 error。复现时先 seed 8 再跑 16。

## 6. 偏差与意外

| 事项 | 处理 |
|---|---|
| 64K A 腿 P 崩溃 | 记录 ENV_BLOCKED；转 32K 标准口径 |
| P 重启出现前端握手 5 分钟超时 | 清理残留进程后重启成功 |
| 本地缓存开启时 A 腿池读为 0 | 新增 nolocal 模板，A 关本地、B 开本地 |
| 早期用单条 3k 探针替代 perf | 已补 32K/32×16 标准采样，探针结果仅作正确性证据 |
| 12-09 A 腿首轮 P DP7 segfault | 余 7 个 EngineCore 卡死并占满 HBM；按 `VLLM::Worker` / `VLLM::EngineCore` 进程名清理后重启 |
| 12-09 master 残留 284 个孤儿 key | P 被 -9 硬杀未注销，读走失效副本 ~60 s/次；master+D+P 全量重启后恢复 |
| 12-09 冷池首轮 wave1 106.8 s | 不计入 A/B，热池重跑为 1.56 s |
| 12-09 17:0x seed 16 首跑 P 段错误 | DP4 `VllmWorker-0` exit -11、DP5 EngineDead；三类进程名全清 + master 重启后，seed 改 8 重跑通过 |

## 7. 现场状态

**2026-12-08 15:45（首轮结束）**

- 26/28 上的 proxy、P、D、master 已全部停止；HBM 回落到约 5.0–5.2 GB/卡，7100/8200/12321/30050/30052 无监听。
- 容器 `pd26-norootinfo` / `pd28-norootinfo` 与 `/home/dsv41-pd/pd_26_28` 保留；当时生效模板为 `run_dp_template.{p,d}.pool.nolocal.sh`。

**2026-12-09 13:55（复验结束，已停机）**

- 复验时依次经历：master、D（26）、P（28）、proxy（26）全启；B 腿结束后按 04 §6 全部停止。
- 停机后 26/28 的 HBM 均回落至约 4.8 GB/卡，7100–7107、8200、12321、30050、30052 无监听；容器与 `/home/dsv41-pd/pd_26_28` 保留。
- 生效模板停留在 `run_dp_template.{p,d}.nopool.sh`（B 腿口径）；恢复 A 腿需按 04 §3.1 切回 `pool.nolocal` 后重启。
- 残留的 `Z` 僵尸进程不占 HBM、不监听端口，属已知限制（无法 kill，需父进程回收）。

**2026-12-09 17:50（第二次复现完成，B 口径运行中）**

- master、D（26）、P（28）、proxy（26）均在运行；生效模板为 `run_dp_template.{p,d}.nopool.sh`（B 腿口径）。
- A/B 两腿已完成并归档（A 415,081 / B 329,153 = 1.261）。
- master `key_count` 仍为 704（A 腿遗留；B 不写池，P 硬重启不会自动清）。恢复 A 腿前需重启 master，确保 key 从 0 开始。
- 恢复 A 腿：按 04 §3.1 切回 `pool.nolocal`，并重启 master→D→P→proxy。

## 8. 未覆盖项

- 64K 池化（被 P 崩溃阻塞）。
- memcache 后端、layerwise、SSD tier、MTP/offload。
- CI harness / nightly 接入（PR #24804 N5）。
- 多轮稳定性与更长并发压测。
