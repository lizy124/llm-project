# 20261208_dsv41_nopool_perf_01 —— B 腿（关池）64K / 32 条 / 并发 16

## 身份

| 项 | 值 |
|---|---|
| 运行时间 | 2026-12-08 12:5x（`raw/timestamps.txt`） |
| 机器 | 26 = D，28 = P |
| 容器 | `pd26-norootinfo` / `pd28-norootinfo` |
| 镜像 | `vllm-ascend:nightly-ci-main-a5-cann9.3.0_20261125184600-20261126-r190` |
| 模板 | `run_dp_template.{d,p}.nopool.sh`（仅 MooncakeHybridConnector，无 AscendStore） |
| 负载脚本 | `tests/perf_64k_32x16.py` |

## 负载与采样

- 每请求 65,536 token：共享前缀 59,008（461×128，90.04%）+ 独有 tail 6,528（51×128）。
- seed：并发 16 条同一 shared+seed tail；
- warmup：2 轮 × 2 条；settle 1 s；
- 计时：32 条、并发 16（2 波 × 16）；`max_tokens=1`，只算 input throughput。

## 结果

| 项 | 值 |
|---|---|
| prompt_tokens 实测 | 65,536（全部请求一致） |
| 波 1 | 2.283 s |
| 波 2 | 2.235 s |
| 计时总耗时 | 4.518 s |
| **input throughput** | **464,146.611 token/s** |
| 错误数 | 0 |

## 控制有效性

P 侧 `vllm:prefix_cache_hits_total` 增量（metrics_post − metrics_pre）：

| P 端口 | 本地命中增量 |
|---|---|
| 7100 | +438,656 |
| 7101 | +432,256 |
| 7102–7107 | 各 +301,440 |

全部 >0，说明 seed/warmup 已覆盖 8 个 P rank，B 腿是有效的“本地命中”控制组。
D 侧 `external_prefix_cache_hits_total` 增量为 PD 直传（7100 +720,885 至 7107 +196,605），符合设计。

## 判定

- B 腿有效，可作为 A 腿吞吐门禁的分母：`A ≥ 0.85 × 464,146.611 = 394,524.6 token/s`。
