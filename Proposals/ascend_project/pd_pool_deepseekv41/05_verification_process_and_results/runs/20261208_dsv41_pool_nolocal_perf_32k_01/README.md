# 20261208_dsv41_pool_nolocal_perf_32k_01 —— A 腿（开池 + 关本地缓存）32K/32×16

## 身份

- 时间：2026-12-08 15:19:06 +0800
- 机器：26 = D，28 = P；容器 `pd26-norootinfo` / `pd28-norootinfo`
- 模板：`run_dp_template.{p,d}.pool.nolocal.sh`（MultiConnector = MooncakeHybrid + AscendStore；`--no-enable-prefix-caching`）
- 负载：`tests/perf_64k_32x16.py`，36,408 token/请求（共享 32,768 + 独有 tail 3,640），32 条、并发 16

## 采样

1. seed 16 条并发（同一 shared+seed tail）；
2. warmup 2 轮 × 2 条；
3. 等 `master_key_count` 达到 256（共享前缀 256 个 block）后再计时，实测等待到 284；
4. settle 1 s；
5. 正式 32 条、并发 16（2 波）。

## 结果

| 项 | 值 |
|---|---|
| wave1 | 1.828 s |
| wave2 | 1.708 s |
| 总计 | 3.536 s |
| **input throughput** | **329,475.409 token/s** |
| prompt_tokens | 36,408（全部一致） |
| 错误 | 0 |

## 池命中证据（metrics_post − metrics_pre）

| P 端口 | `ascend_store_load_get_keys_total` | `external_prefix_cache_hits_total` | load_get 调用数 / 累计耗时 |
|---|---|---|---|
| 7100 | +1860 | +238,080 | 7 / 0.035 s |
| 7101 | +1872 | +239,616 | 7 / 2.128 s |
| 7102 | +1304 | +166,912 | 5 / 2.045 s |
| 7103 | +1304 | +166,912 | 5 / 40.556 s |
| 7104 | +1304 | +166,912 | 5 / 2.073 s |
| 7105 | +1304 | +166,912 | 5 / 2.092 s |
| 7106 | +1304 | +166,912 | 5 / 40.329 s |
| 7107 | +1304 | +166,912 | 5 / 40.551 s |

- 冷池首次读取（seed/warmup 阶段）个别批次 40 s；计时波次的读取都在 2 s 量级，所以两波仍为 1.7–1.8 s。
- `master_key_count` 结束时 704（本实例）；`batch_put_end 1840 items`，失败 0。

## 判定

- A 腿有效：池读真实发生（load_keys 与 external hits 均显著 >0）。
- 与 B 腿（332,764.224 tok/s）的比值 **0.990**，满足 `A ≥ 0.85 × B`。
