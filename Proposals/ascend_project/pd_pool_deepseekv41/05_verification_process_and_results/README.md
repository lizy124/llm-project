# 05 过程与结果

## 1. 测试计划（执行前建立）

### 1.1 正确性 / 池读探针

| 场景 | 目的 | 配置 | 轮数 | 判据 |
|---|---|---|---|---|
| S1 开池探针 | 复验冷写、冷 rank 池读、key 生命周期 | pool，本地缓存开 | 3 次（2 次无效） | 16/16 + 冷 rank load_keys/hits > 0 |
| S2 关池探针 | 对照：冷 rank 全量 prefill | nopool，本地缓存开 | 1 次 | 无池指标、冷 rank 重算 |

### 1.2 性能 A/B（N5 口径）

| 项 | A 腿 | B 腿 |
|---|---|---|
| 池 | 开（MooncakeHybrid + AscendStore） | 关（仅 MooncakeHybrid） |
| 本地 prefix cache | **关**（`--no-enable-prefix-caching`） | **开** |
| 负载 | 36,408 token/请求（共享 32,768 + tail 3,640），32 条、并发 16 | 同左 |
| 采样 | seed 16 → warmup 2×2 → 等池 key ≥256 → settle 1 s → 2 波 × 16 | seed 16 → warmup 2×2 → settle 1 s → 2 波 × 16 |
| 指标 | input throughput = 32 × 36,408 / 两波总耗时 | 同左 |
| 门禁 | A ≥ 0.85 × B | — |
| 控制有效性 | 池读 load_keys/hits 显著 > 0 | 本地 `prefix_cache_hits` Δ > 0 |

64K（65,536/59,008/6,528）同口径先试，A 腿导致 P 引擎崩溃，见 1.3。

### 1.3 64K 尝试

- 65,536 token/请求、32 条、并发 16，A 腿（pool）在计时阶段触发 P 侧 `EE1002` / transfer timeout / Gloo reset，4 个 P rank 崩溃 → ENV_BLOCKED。

## 2. 运行索引

| 运行 | 场景 | 时间 | 结果 | 说明 |
|---|---|---|---|---|
| [20261208_dsv41_pool_01](runs/20261208_dsv41_pool_01/README.md) | S1 探针 | 11:31 | 部分有效 | 冷启动 30.5 s → 3.03 s；probe 落热 rank |
| [20261208_dsv41_pool_02](runs/20261208_dsv41_pool_02/README.md) | S1 探针 | 11:36 | 无效 | filler 太短，probe 落热 rank |
| [20261208_dsv41_pool_03](runs/20261208_dsv41_pool_03/README.md) | S1 探针 | 11:37 | 有效 | 冷 rank 读 22 keys / 2816 token |
| [20261208_dsv41_nopool_01](runs/20261208_dsv41_nopool_01/README.md) | S2 探针 | 11:51 | 有效 | 无池指标，冷 rank 重算 |
| [20261208_dsv41_pool_perf_64k_failed_01](runs/20261208_dsv41_pool_perf_64k_failed_01/README.md) | 64K A 腿 | 15:0x | **ENV_BLOCKED** | P 引擎崩溃（EE1002） |
| [20261208_dsv41_pool_perf_32k_01](runs/20261208_dsv41_pool_perf_32k_01/README.md) | 32K A 腿（本地开） | 14:46 | 无效 | 池读 0，wave2 为本地缓存 |
| [20261208_dsv41_nopool_perf_32k_01](runs/20261208_dsv41_nopool_perf_32k_01/README.md) | 32K B 腿 | 14:56 | 有效 | 332,764 tok/s，控制命中有效 |
| [20261208_dsv41_pool_nolocal_perf_32k_01](runs/20261208_dsv41_pool_nolocal_perf_32k_01/README.md) | 32K A 腿（本地关） | 15:19 | 有效 | 329,475 tok/s，池读真实发生 |

## 3. 结果汇总

### 3.1 32K 性能 A/B（主结果）

| 项 | A（开池，本地关） | B（关池，本地开） |
|---|---|---|
| wave1 | 1.828 s | 1.730 s |
| wave2 | 1.708 s | 1.771 s |
| 总计 | 3.536 s | 3.501 s |
| **throughput** | **329,475.409 tok/s** | **332,764.224 tok/s** |
| 比值 | **0.990** | 1.0 |
| 门禁（0.85） | ✅ PASS | — |

### 3.2 A 腿池命中证据

| P 端口 | `ascend_store_load_get_keys_total` | `external_prefix_cache_hits_total` | load_get 调用/累计耗时 |
|---|---|---|---|
| 7100 | +1860 | +238,080 | 7 / 0.035 s |
| 7101 | +1872 | +239,616 | 7 / 2.128 s |
| 7102 | +1304 | +166,912 | 5 / 2.045 s |
| 7103 | +1304 | +166,912 | 5 / 40.556 s |
| 7104 | +1304 | +166,912 | 5 / 2.073 s |
| 7105 | +1304 | +166,912 | 5 / 2.092 s |
| 7106 | +1304 | +166,912 | 5 / 40.329 s |
| 7107 | +1304 | +166,912 | 5 / 40.551 s |

- 冷池首次读取个别批次约 40 s，发生在 seed/warmup；计时波次读取约 2 s，两波 1.7–1.8 s。
- `master_key_count` 704，`batch_put_end 1840 items`，失败 0。

### 3.3 B 腿控制有效性

P 侧本地 `prefix_cache_hits_total`：7100 +243,712、7101 +240,128、7102–7107 各 +167,424；无 `ascend_store_*` 读数。

### 3.4 正确性 / 生命周期（前期探针）

- 真冷启动 3k prompt：30.537 s → 同 prompt 第二次 3.030 s。
- 冷 rank P7101 池读：`load_keys +22`、`external hits +2816`（22×128）。
- `master_key_count` 69 稳定 ≥10 min，evicted=0；停 P 后归零。

### 3.5 64K 失败

- P 日志：`EE1002 Stream synchronization timeout`、`Transfer timeout`、Gloo reset、`EngineDeadError`。
- 28 上只剩 4 个 `vllm serve`，HBM 88–91 GB；master `failed_items 8`、`partial_successes 3`。
- 64K A 腿无有效吞吐数据。

## 4. 验收标准对照

| ID | 结论 | 证据 |
|---|---|---|
| AC1 | ✅ | 各轮 16/16 + proxy 8P8D |
| AC2 | ✅ | key_count 0→22→69→1136→704；写入失败 0（32K） |
| AC3 | ✅ | 冷 rank 探针 22 keys/2816 hits；32K A 腿 load_keys 1304–1872 |
| AC4 | ✅ | 30.537 s → 3.030 s |
| AC5 | ✅ | 69 keys 稳定 ≥10 min；停 P 后 0 |
| AC6 | ✅ **PASS** | 32K A/B = 0.990 ≥ 0.85；A 池读真实发生 |
| AC7 | ✅ | 全程经 proxy 发推理请求；D 侧 PD 直传与禁止直连单 rank 已记录 |
| AC8 | ✅ | 每轮身份/命令/raw/判定/复算方法齐全 |

## 5. 结论

1. **32K/N5 口径下池化性能可用**：A（池读）329,475 tok/s vs B（本地命中）332,764 tok/s，比值 0.990，通过 0.85 门禁；A 侧 `load_keys` 与 `external hits` 证明池读真实发生。
2. **64K 口径不可用**：同一负载放大到 64K（512 block/请求）会触发 P 侧 transfer/stream 同步超时并导致引擎崩溃，属新的阻塞项，需要单独定位（layerwise 或 transfer 超时参数）。
3. **本地 prefix cache 开启时测不到池读**：A 腿 wave2 的加速来自本地缓存，池读为 0；要测池读必须按 N5 口径关闭本地缓存（或用 dev mode 在计时前清缓存）。
4. 探针阶段结论仍成立：池写入、冷 rank 池读、key 生命周期与实例绑定行为均可复现。

## 6. 偏差与意外

| 事项 | 处理 |
|---|---|
| 64K A 腿 P 崩溃 | 记录 ENV_BLOCKED；转 32K 标准口径 |
| P 重启出现前端握手 5 分钟超时 | 清理残留进程后重启成功 |
| 本地缓存开启时 A 腿池读为 0 | 新增 nolocal 模板，A 关本地、B 开本地 |
| 早期用单条 3k 探针替代 perf | 已补 32K/32×16 标准采样，探针结果仅作正确性证据 |

## 7. 现场状态（2026-12-08 15:45）

- 26/28 上的 proxy、P、D、master 已全部停止；HBM 回落到约 5.0–5.2 GB/卡，7100/8200/12321/30050/30052 无监听。
- 容器 `pd26-norootinfo` / `pd28-norootinfo` 与 `/home/dsv41-pd/pd_26_28` 保留；当前生效模板为 `run_dp_template.{p,d}.pool.nolocal.sh`（开池 + 关本地缓存）。
- 恢复方式：按 04 第 3 节选择模板后重新启动；如需 B 腿口径，改用 `run_dp_template.{p,d}.nopool.sh`。

## 8. 未覆盖项

- 64K 池化（被 P 崩溃阻塞）。
- memcache 后端、layerwise、SSD tier、MTP/offload。
- CI harness / nightly 接入（PR #24804 N5）。
- 多轮稳定性与更长并发压测。
