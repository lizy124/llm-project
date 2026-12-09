# 20261208_dsv41_nopool_01 —— S2 关池基线

## 身份

- 运行时间：2026-12-08 12:00 前（`raw/timestamps.txt`）。
- P/D 服务在 11:51 前后按 `run_dp_template.{p,d}.nopool.sh` 重启（新实例，本地缓存为空），master 保持运行。
- 模板差异：仅 `--kv-transfer-config` 去掉 `AscendStoreConnector`，只保留 `MooncakeHybridConnector`；其余参数与 S1 完全一致。
- 探针：`probe.py` 异步 filler 版，`--filler-words 6000 --filler-max-tokens 8`。

## 输入

- probe 2875 tokens，filler 6035 tokens；`filler_wait=0.8 s`。

## 结果

| 阶段 | 时延 (s) | prompt tokens | 说明 |
|---|---|---|---|
| warmup | 40.218 | 31 | 新实例首次编译 |
| cold_first | 24.253 | 2875 | 真冷启动 |
| warm_second | 0.502 | 2875 | 本地 prefix cache |
| pool_probe | **24.406** | 2875 | 落冷 rank P 7101，全量重算 |
| filler | 25.678 | 6035 | 冷 rank，全量重算 |

指标增量：

- P 7101（冷 rank）：`prefix_cache_queries +2874`、`external_prefix_cache_queries +2874`、**external hits 0**；无 `ascend_store_*` 读数。
- P 7100：queries +6034、hits 0（新实例无本地缓存）。
- D 7100：external queries +6094、external hits +6092（PD 直传）。
- `master_key_count = 0`（12:00:53 采样），`master_evicted_key_count = 0`。

## 与 S1（run_03）对照

| 指标 | S1 开池 | S2 关池 |
|---|---|---|
| probe 落点 | P 7101（冷） | P 7101（冷） |
| P `ascend_store_load_get_keys_total` | **22** | 无（connector 不存在） |
| P `external_prefix_cache_hits_total` | **2816** | **0** |
| P `external_prefix_cache_queries_total` | 2874 | 2874 |
| 冷 rank probe 端到端 | 26.987 s | 24.406 s |
| `master_key_count` | 69（运行中） | 0 |

## 判定

- AC1 ✅：16/16 健康，proxy 8P+8D。
- AC3（对照）✅：关池后冷 rank 不再出现 AscendStore 读取与 external hits，说明 S1 的 22 keys / 2816 hits 确实来自池。
- AC6 ✅（附限制）：池读成立，但本次 A/B 中开池端到端 **26.987 s** 反而略慢于关池 **24.406 s**（约 +2.6 s，+10.6%）。
  - 两轮为不同服务实例，filler 的本地缓存状态不同（S1 filler 命中 2176、S2 为 0），因此 **filler 时延不可直接对比**；
  - 冷 rank probe 是可对比项：两者都是 P 7101 冷 rank、同一 prompt，差异为“池读 22 keys” vs “全量重算”。
  - 结论：池读功能正常，但在该配置下端到端没有收益，甚至略慢，与 12-04 的 25.81 s 现象一致。
