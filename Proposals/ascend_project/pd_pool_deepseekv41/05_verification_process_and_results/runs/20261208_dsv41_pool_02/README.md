# 20261208_dsv41_pool_02 —— S1 开池第二轮（异步 filler，未触发冷 rank）

## 身份

- 运行时间：2026-12-08 11:36 起（`raw/timestamps.txt`）。
- 服务实例与 run_01 相同（未重启 P/D/master）；proxy 因误杀在 11:36 重启。
- 探针版本：`probe.py` 异步 filler 版。
- 模板：开池（D/P 均为 pool）。

## 输入

- probe 2875 tokens，filler 2235 tokens；`filler_wait=0.8 s`，`filler_max_tokens=256`。

## 结果

| 阶段 | 时延 (s) | 说明 |
|---|---|---|
| warmup | 0.3 级 | 本地缓存 |
| cold_first | 0.4 级 | 本地缓存（run_01 已写入） |
| warm_second | 0.4 级 | — |
| filler | 2.100 | TTFT 1.943 |
| pool_probe | 未落冷 rank | — |

指标增量：

- P 7100：queries +5108、hits +4992、external queries +116（filler + probe 都在热 rank）。
- D 7100：external hits +58。
- D 7101：`prefix_cache_queries +2875`、`external queries +2875`、`external hits +2874` —— 冷 **D** rank 由 PD 直传补齐，**不是池读**。

## 判定

- AC3 ❌ 无效：probe 仍落到 P 7100。
- 原因：filler（2235 tokens）在 P 侧的 prefill 在 0.8 s 内完成并释放 KV 负载，proxy 的最小堆重新选中 7100。
- 该轮不能用于 AC3/AC6，保留原始数据。
