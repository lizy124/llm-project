# 20261209_dsv41_nopool_perf_32k_01 —— B 腿（关池 + 开本地缓存）32K/32×16 复验

## 身份

- 时间：2026-12-09 13:38:03–13:39:54 +0800
- 机器：26 = D，28 = P；容器 `pd26-norootinfo` / `pd28-norootinfo`
- 模板：`run_dp_template.{p,d}.nopool.sh`（仅 MooncakeHybrid；`--enable-prefix-caching`，无 AscendStoreConnector）
- 前置：A 腿结束后切 nopool 模板并重启 D、P（各 8/8）；proxy 未重启
- 负载：`tests/perf_64k_32x16.py`，36,408 token/请求（共享 32,768 + 独有 tail 3,640），32 条、并发 16

## 采样

1. seed 16 条并发（同一 shared+seed tail）；
2. warmup 2 轮 × 2 条；
3. settle 1 s；
4. 正式 32 条、并发 16（2 波）。

## 结果

| 项 | 值 |
|---|---|
| wave1 | 1.844 s |
| wave2 | 1.924 s |
| 总计 | 3.768 s |
| **input throughput** | **309,200.944 token/s** |
| prompt_tokens | 36,408（全部一致） |
| 错误 | 0 |

## 控制有效性

- P 侧 8 个端口均无 `vllm:ascend_store_*` 指标（池关闭）。
- P 侧本地 `prefix_cache_hits_total`（全程累计）：7100 +243,712、7102 +240,128，其余 6 个 rank 各 +167,424；`prefix_cache_queries_total` 218,442–291,256。
- master 同时段（13:38–13:39）：`Keys 0`，PutStart / Get / ExistKey 全为 0，确认本腿无池流量。

## 已知缺口

- `raw/metrics_pre.txt` / `raw/metrics_post.txt` 为空：调用 `collect_metrics.sh` 时未传输出文件参数；上表命中数为 13:40 现场直读的累计值。

## 判定

- B 腿有效：本地前缀命中显著 > 0，且无池读写。
- 与 A 腿（397,259.541 tok/s）的比值 A/B = **1.285**，满足 `A ≥ 0.85 × B`。
