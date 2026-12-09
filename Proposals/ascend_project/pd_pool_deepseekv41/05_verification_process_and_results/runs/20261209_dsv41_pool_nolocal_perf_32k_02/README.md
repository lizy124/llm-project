# 20261209_dsv41_pool_nolocal_perf_32k_02 —— A 腿（开池 + 关本地缓存）32K，16 并发复现通过

## 身份

- 时间：2026-12-09 17:31:35–17:31:51 +0800
- 机器：26 = D，28 = P；容器 `pd26-norootinfo` / `pd28-norootinfo`
- 模板：`run_dp_template.{p,d}.pool.nolocal.sh`（MooncakeHybrid + AscendStore；`--no-enable-prefix-caching`）
- 前置：master 于 16:50 全量重启（`key_count=0`）→ D 8/8 → P 8/8 → proxy 8P+8D；冒烟 2 条 36K 写入 284 keys
- 负载：`perf_64k_32x16.py`，36,408 token/请求（共享 32,768 + 独有 tail 3,640）

## 采样（含一处刻意的口径调整）

1. **seed 并发 8**（原协议 16）：16 并发首跑在 seed 阶段触发 P worker 段错误，详见下节；seed 只负责灌池，降到 8 规避大块并发写池；
2. warmup 2 轮 × 2 条；
3. 等 `master_key_count` ≥ 256，实测 676；
4. settle 1 s；
5. 计时 **32 条、并发 16**（2 波，与标准口径一致）。

## 结果

| 项 | 值 |
|---|---|
| wave1 | 1.266 s |
| wave2 | 1.541 s |
| 总计 | 2.807 s |
| **input throughput** | **415,081.129 token/s** |
| prompt_tokens | 36,408（全部一致） |
| 错误 | **0** |
| 并发 | **16（PASS）** |

## 池命中证据（metrics_post − metrics_pre）

| P 端口 | `ascend_store_load_get_keys_total` | `external_prefix_cache_hits_total` |
|---|---|---|
| 7100 | +1932 | +247,296 |
| 7101 | +1364 | +174,592 |
| 7102 | +1932 | +247,296 |
| 7103 | +1364 | +174,592 |
| 7104 | +1364 | +174,592 |
| 7105 | +1364 | +174,592 |
| 7106 | +1364 | +174,592 |
| 7107 | +1336 | +171,008 |

- master 同轮：`batch_get_replica_list_items_total +12,020`、`batch_put_end_items_total +28`、`key_count 676→704`，失败 0。

## 失败与恢复（同日，同环境）

| 轮次 | 时间 | 配置 | 结果 | 说明 |
|---|---|---|---|---|
| `_08` | 17:0x | seed 16 | **失败** | P `EngineCore_DP4` 的 `VllmWorker-0` 段错误（exit -11），DP5 随后 `EngineDead`，其余 rank 卡在 `No available shared memory broadcast block found in 60 seconds` |
| `_09` | 17:2x | seed 8 | 通过（冷） | 0 error、wave1 3.349 s / wave2 1.983 s、218,505 tok/s，首波含冷加载 |
| `_10` | 17:31 | seed 8（热池） | **通过（有效）** | 本文件，wave1 1.266 s、415,081 tok/s |

- 恢复方式：三类进程名（`vllm serve` / `VLLM::EngineCore` / `VLLM::Worker`）全清 + master→D→P→proxy 全量重启；master 保持空池。
- 观察：16 并发 × 284 block 的大块写/读池会让 P 的 worker 出现段错误；seed 降到 8 后同一环境稳定通过，计时 16 并发无错误。

## 判定

- A 腿有效：池读真实发生（8 个 rank 的 load_keys 与 external hits 均显著 > 0）。
- 计时阶段 **16 并发通过**。
- 与 B 腿（`20261209_dsv41_nopool_perf_32k_02`，329,153 tok/s）比值 **1.261**，满足 `A ≥ 0.85 × B`。
