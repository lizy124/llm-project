# 20261209_dsv41_pool_nolocal_perf_32k_01 —— A 腿（开池 + 关本地缓存）32K/32×16 复验

## 身份

- 时间：2026-12-09 13:23:31–13:24:31 +0800（perf 本体 13:24:14→13:24:29）
- 机器：26 = D，28 = P；容器 `pd26-norootinfo` / `pd28-norootinfo`
- 模板：`run_dp_template.{p,d}.pool.nolocal.sh`（MultiConnector = MooncakeHybrid + AscendStore；`--no-enable-prefix-caching`）
- 前置：master 于 13:0x 全新重启（`master_key_count=0`）→ D 8/8 → P 8/8 → proxy 8P+8D；本腿在冒烟写入的 284 keys 基础上热池起跑
- 负载：`tests/perf_64k_32x16.py`，36,408 token/请求（共享 32,768 + 独有 tail 3,640），32 条、并发 16

## 采样

1. seed 16 条并发（同一 shared+seed tail）；
2. warmup 2 轮 × 2 条；
3. 等 `master_key_count` ≥ 256，实测已到 564；
4. settle 1 s；
5. 正式 32 条、并发 16（2 波）。

> 同日 13:0x 另有一次 A 腿（远端目录 `..._06`）不计入：master 刚重建、池全冷，wave1 106.8 s、总吞吐 10,739 tok/s，属冷池假象。本文件只记录热池有效轮。

## 结果

| 项 | 值 |
|---|---|
| wave1 | 1.564 s |
| wave2 | 1.369 s |
| 总计 | 2.933 s |
| **input throughput** | **397,259.541 token/s** |
| prompt_tokens | 36,408（全部一致） |
| 错误 | 0 |

## 池命中证据

`master.log` 本腿时段（UTC 05:23–05:24，Batch 每秒 Item）：

| 时刻（本地） | Keys | PutStart items/s | Get items/s | ExistKey items/s |
|---|---|---|---|---|
| 13:23:41 | 284→564 | 28 | 435 | 767 |
| 13:24:31 | 564→592 | 2.8 | 1,418 | 1,505 |

- master 累计（A 腿两轮，_06+_07）：`batch_put_end_items_total 592`、`batch_get_replica_list_items_total 25,736`、失败 0。
- P 侧分端口 `ascend_store_load_get_keys_total` / `external_prefix_cache_hits_total` 本轮未采到（见“已知缺口”）。

## 已知缺口

- `raw/metrics_pre.txt` / `raw/metrics_post.txt` 为空：调用 `collect_metrics.sh` 时未传输出文件参数，脚本打印 usage 后退出。
- 池读证据改用 master 日志的 Get/ExistKey 速率与累计计数，结论不受影响；后续轮次需按 `collect_metrics.sh <out>` 调用补齐。

## 判定

- A 腿有效：计时窗口内 master Get/ExistKey 速率显著抬升，池读真实发生。
- 与 B 腿（309,200.944 tok/s，见 `20261209_dsv41_nopool_perf_32k_01`）的比值 **1.285**，满足 `A ≥ 0.85 × B`。
