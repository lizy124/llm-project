# 20261209_dsv41_nopool_perf_32k_02 —— B 腿（关池 + 开本地缓存）32K，16 并发复现通过

## 身份

- 时间：2026-12-09 17:46:15–17:48:07 +0800
- 机器：26 = D，28 = P；容器 `pd26-norootinfo` / `pd28-norootinfo`
- 模板：`run_dp_template.{p,d}.nopool.sh`（仅 MooncakeHybrid；`--enable-prefix-caching`，无 AscendStoreConnector）
- 前置：A 腿结束后切 nopool 并重启 D、P（各 8/8）；proxy 保持运行
- 负载：36,408 token/请求，32 条、并发 16

## 采样

seed 16 → warmup 2×2 → settle 1 s → 计时 32 条、并发 16（2 波）。

## 结果

| 项 | 值 |
|---|---|
| wave1 | 1.826 s |
| wave2 | 1.714 s |
| 总计 | 3.540 s |
| **input throughput** | **329,153.345 token/s** |
| prompt_tokens | 36,408（全部一致） |
| 错误 | **0** |
| 并发 | **16（PASS）** |

## 控制有效性

| P 端口 | 本地 `prefix_cache_hits_total` | `prefix_cache_queries_total` |
|---|---|---|
| 7100 / 7101 / 7102 / 7103 / 7106 / 7107 | +167,424 | +218,442 |
| 7104 | +243,712 | +291,256 |
| 7105 | +240,128 | +291,256 |

- 8 个端口均无 `vllm:ascend_store_*` 指标，池关闭。
- 本腿不向 master 写 key，池相关流量为 0。

## 判定

- B 腿有效：本地前缀命中显著 > 0，无池读写。
- 与 A 腿（415,081 tok/s）比值 A/B = **1.261**，满足 `A ≥ 0.85 × B`。
