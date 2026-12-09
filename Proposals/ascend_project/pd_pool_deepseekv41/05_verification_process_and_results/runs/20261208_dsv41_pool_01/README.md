# 20261208_dsv41_pool_01 —— S1 开池首轮

## 身份

| 项 | 值 |
|---|---|
| 运行时间 | 2026-12-08 11:31:16 +0800 |
| 机器 | 26 = D（`195.121.10.26`），28 = P（`195.121.12.28`） |
| 容器 | `pd26-norootinfo` / `pd28-norootinfo` |
| 镜像 | `vllm-ascend:nightly-ci-main-a5-cann9.3.0_20261125184600-20261126-r190` |
| 代码 | vLLM `62d4bc3c`，vLLM-Ascend `ca2ba6904` |
| 模板 | `run_dp_template.d.pool.sh`（26）/ `run_dp_template.p.pool.sh`（28） |
| 探针版本 | `probe.py` 首版（filler 同步等待，**已废弃**） |

## 输入

- probe prompt 实际 2875 tokens，filler 实际 2235 tokens；`probe_max_tokens=8`，`filler_max_tokens=256`。
- 启动后首次请求 warmup（“你好”，31 tokens）用于触发编译。

## 操作

```bash
bash health.sh > raw/health.txt
bash collect_metrics.sh raw/metrics_pre.txt
python3 probe.py --out raw/probe.json
```

## 结果

| 阶段 | 时延 (s) | prompt tokens | 说明 |
|---|---|---|---|
| warmup | 80.999 | 31 | 首次编译 |
| cold_first | 30.537 | 2875 | 真冷启动 |
| warm_second | 3.030 | 2875 | 本地 prefix cache 生效 |
| filler | 2.845 | 2235 | 同步执行，结束时热 rank 已空闲 |
| pool_probe | 0.408 | 2875 | **落回热 rank 7100，用本地缓存** |

指标增量只出现在 P 7100（`prefix_cache_queries +5108`、`hits +2816`、`external queries +2292`、`external hits 0`）；
D 7100 `external hits +2292`（PD 直传）。`master_key_count` 从 22 增长到 39（运行后采样）。

## 判定

- AC1 ✅：16/16 健康，proxy 8P+8D。
- AC2 ✅：冷写产生 key（22 → 39）；28 侧 segment 有分配，26 侧为 0（符合 D 不写池）。
- AC4 ✅：同 prompt 30.537 s → 3.030 s（≈10×）。
- AC3 ❌ 无效：probe 未落到冷 rank，不能证明池读。原因是探针脚本同步等待 filler，0.8 s 时热 rank 已空闲。

本轮数据仍保留：它是 S1 唯一的“真冷启动”样本，AC4 以本轮为准。
