# 20261208_dsv41_pool_perf_64k_failed_01 —— 64K A 腿失败（P 引擎崩溃）

## 身份

- 时间：2026-12-08 15:0x
- 模板：pool（`--enable-prefix-caching` 开启）
- 负载：65,536 token/请求（共享 59,008 + tail 6,528），32 条、并发 16

## 现象

- 计时阶段长时间无输出；28 上只剩 4 个 `vllm serve`（应有 8 个），HBM 仍占用 88–91 GB。
- P 日志（`raw/p_errors.txt`、`raw/p_tail.txt`）：
  - `EE1002 Execution_Error_Stream_Synchronize_Timeout`（device 2/3/5/7）
  - `Transfer timeout to 195.121.12.28:xxxxx`
  - `Gloo Connection reset/closed by peer`
  - `EngineDeadError: EngineCore encountered an issue`
- proxy 日志：`httpx.ConnectError: All connection attempts failed`，多个 `POST /v1/completions 500`。
- master：`key_count` 434–584 波动，`batch_put_end 1173 items`，`failed_items 8`，`partial_successes 3`。

## 判定：ENV_BLOCKED / 无效

64K 单请求 512 个 block 的池保存在该环境下触发 transfer/stream 同步超时，P 引擎崩溃，A 腿无有效数据。
后续 32K 标准口径可稳定跑通（见 `20261208_dsv41_pool_nolocal_perf_32k_01`）。
