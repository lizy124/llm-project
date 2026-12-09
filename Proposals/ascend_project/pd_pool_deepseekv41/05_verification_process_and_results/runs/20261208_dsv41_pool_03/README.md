# 20261208_dsv41_pool_03 —— S1 开池第三轮（加长 filler，冷 rank 池读成立）

## 身份

- 运行时间：2026-12-08 11:37 起（`raw/timestamps.txt`）。
- 服务实例与 run_01 相同（P/D/master 未重启，proxy 于 11:36 重启）。
- 探针：`probe.py` 异步 filler 版，`--filler-words 6000 --filler-max-tokens 8`。
- 模板：开池（D/P 均为 pool）。

## 输入

- probe 2875 tokens；filler 6035 tokens（P 侧 prefill 足够长，0.8 s 时仍占用热 rank）。
- `probe_max_tokens=8`，`filler_wait=0.8 s`。

## 结果

| 阶段 | 时延 (s) | prompt tokens | 说明 |
|---|---|---|---|
| warmup | 0.383 | 31 | 本地缓存 |
| cold_first | 0.499 | 2875 | **已是热 rank**，不用于 AC4 |
| warm_second | 0.474 | 2875 | — |
| filler | 2.235 | 6035 | 占住 P 7100 |
| pool_probe | **26.987** | 2875 | 落到冷 rank P 7101，发生池读 |

指标增量（after − before）：

- **P 7101（冷 rank）**：`ascend_store_load_get_keys_total +22`、`external_prefix_cache_queries_total +2874`、`external_prefix_cache_hits_total +2816`。
  - 2816 = 22 × 128 完整 block；尾部 59 token 不在池覆盖内，与 12-04 的 2944 = 23 × 128 同构。
- P 7100：queries +6034、hits +2176、external queries +3858（filler 写入前的查询未命中属预期）。
- D 7100：external queries +3918、external hits +3916（filler + probe 的 PD 直传）。
- `master_key_count`：运行后 69（11:39:11 采样，见 05 W3）。

## 判定

- AC3 ✅：冷 rank P 7101 出现 pool load_keys 与 external hits，池读成立。
- AC6（S1 侧）：待与 S2 对比后填写。
- 观察：池命中后端到端仍 26.987 s（12-04 为 25.81 s），说明池命中不等于端到端加速，D 侧接收/调度仍是主要开销；结论需结合 P 侧 TTFT，不能只看总时延。
