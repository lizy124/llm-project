# 20261208_dsv41_pool_perf_32k_01 —— A 腿（开池 + 开本地缓存，无效口径）

## 身份

- 时间：2026-12-08 14:46:18 +0800
- 模板：pool（`--enable-prefix-caching` 保持开启）
- 负载：36,408 token/请求，32 条、并发 16

## 结果

| 项 | 值 |
|---|---|
| wave1 | 117.013 s |
| wave2 | 1.816 s |
| 总计 | 118.829 s |
| 吞吐 | 9,804.486 token/s |

## 判定：无效（不作为 A 腿结论）

- 池写入：`master_key_count 1136`，`batch_put_end 1136`，失败 0。
- **池读为 0**：P 侧 `external_prefix_cache_hits_total` 与 `ascend_store_load_get_keys_total` 增量均为 0。
- wave2 的 1.816 s 来自本地 prefix cache，不是池命中。
- wave1 的 117 s 是计时请求自己在承担池写成本（seed/warmup 的异步写入尚未提交）。
- 结论：本地缓存开启时无法测到池读；保留原始数据作为对照，正式 A 腿见 `20261208_dsv41_pool_nolocal_perf_32k_01`。
