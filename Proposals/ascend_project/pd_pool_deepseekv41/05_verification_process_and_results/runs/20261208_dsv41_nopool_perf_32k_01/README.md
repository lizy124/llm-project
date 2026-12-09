# 20261208_dsv41_nopool_perf_32k_01 —— B 腿（关池 + 开本地缓存）32K/32×16

## 身份

- 时间：2026-12-08 14:56:07 +0800
- 模板：`run_dp_template.{p,d}.nopool.sh`（仅 MooncakeHybrid；`--enable-prefix-caching`）
- 负载：36,408 token/请求（共享 32,768 + tail 3,640），32 条、并发 16

## 采样

seed 16 → warmup 2×2 → settle 1 s → 正式 32 条 / 并发 16（2 波）。

## 结果

| 项 | 值 |
|---|---|
| wave1 | 1.730 s |
| wave2 | 1.771 s |
| 总计 | 3.501 s |
| **input throughput** | **332,764.224 token/s** |
| prompt_tokens | 36,408 |
| 错误 | 0 |

## 控制有效性

P 侧 `vllm:prefix_cache_hits_total` 增量：

| P 端口 | 本地命中 |
|---|---|
| 7100 | +243,712 |
| 7101 | +240,128 |
| 7102–7107 | 各 +167,424 |

全部 >0，且无 `ascend_store_*` 读数，B 腿是有效的“本地命中”控制组。

## 判定

- B 腿有效，作为 A 腿门禁分母：`A ≥ 0.85 × 332,764.224 = 282,849.6 token/s`。
