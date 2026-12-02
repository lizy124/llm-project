# PR-A3 A3 PR 级用例现状说明

> 更新时间：2026-11-22
> PR：https://github.com/vllm-project/vllm-ascend/pull/20757
> 分支：`feat/pool-watch-pr-full`
> 当前 head：`23384a8fd`（rebase 到 upstream/main `7844c213d` 后的单测 PR，另含 2 个临时产品侧修复 commit）
> 最新 6 用例 run：`44976770959`（5/6 PASS；P10 仅吞吐门禁失败，P11 未执行）
> 范围：A3 四卡 PR 级 6 条用例（P1、P3、P5、6 号、P10、P11；P2/P4/P7/P8/P9 属于 A5，不在本 PR）
> 验证方式：`/e2e` 一次触发 6 条用例，main `c410543d9` 与 v0.33.0 两个 vLLM pin 各跑一遍；只改 `tests/e2e/**` 与 `estimated_times.yaml`（临时产品修复除外，见 §5）。

---

## 1. 统一验证口径

### 1.1 命中序列（A 腿）

每条池化用例的 A 腿（开池、关本地 prefix cache）都跑：

1. **R1 冷启动**：写入池；答案/输出必须正确；
2. **R2 首次命中**：外部命中 token 数必须精确等于期望值；
3. **R3 二次命中**：与 R2 一致；
4. **R4 异 key**：必须 0 命中（负向）；
5. 精度段答案/输出按用例口径断言（普通用例比逐 token 或答案；DSpark/dummy 用例比答案或结构）。

指标只读**快照差值**（`vllm:external_prefix_cache_hits/queries`、`vllm:ascend_store_load_get_keys` 等），禁止累计值。

### 1.2 性能段（A/B 两腿都跑）

- 单前缀、90% 部分命中；32K 级 prompt（DSV4 命中 32,768 / prompt 36,408；P10 28,672 / 31,857；P11 28,800 / 32,000）；
- 预热 2 轮 × 2 条 → sleep 1s → 正式 32 条、并发 16（2 波 × 16）；
- 只比 input throughput：A ≥ 0.85 × B；低于 0.85 判 POOL_DEFECT。

### 1.3 A/B 控制组

- B 腿：关池、开本地 prefix cache；其余 env、prompt、采样参数、`max_model_len` 与 A 完全一致；
- B 先跑、A 后跑（串行，避免 HCCL 进程组冲突）；
- B 失败则 A 跳过（控制组不成立）。

### 1.4 标签

| 标签 | 含义 |
|---|---|
| PASS | A/B 全部断言通过 |
| ENV_BLOCKED | 引擎/Store/端口/HCCL 等环境问题，非池化缺陷 |
| CONTROL_DEFECT | B 腿失败 |
| POOL_DEFECT | A 腿命中/答案/性能断言失败 |
| TEST_DEFECT | 测试自身口径或代码问题 |

---

## 2. 6 条用例总表

| # | 用例文件 | 模型 / 拓扑 | 后端 / 模式 | 精度判据 | 最新状态（main / v0.33） |
|---|---|---|---|---|---|
| P1 | `four_card/test_deepseek_v4.py` | DSV4-Flash W4A8，TP4+EP，MTP1 | mooncake / block-key layerwise | 精确命中 16,384；答案 8；H3 关闭 | PASS / PASS |
| P3 | `four_card/model_runner_v2/test_spec_decode_data_parallel.py` | DSV4 DSpark，DP2×TP2 | memcache / 非 layerwise | 命中 16,384×2 副本；答案 8；H3 关闭 | PASS / PASS（main 修复已验证） |
| P5 | `four_card/model_runner_v2/test_spec_pp_accuracy.py` | DSV4 DSpark，PP2×TP2 | mooncake / 非 layerwise | 命中 16,384；答案 8；eager | PASS / PASS |
| 6 号 | `four_card/context_parallel/pool/test_deepseek_v4_pool.py` | DSV4-Flash-w4a8-mtp，TP2×PCP2+EP，MTP3 | memcache / 非 layerwise | 命中 16,384；答案 8；acceptance 下限 `[0.52,0.26,0.12]` + A ≥ 0.9×B | PASS / PASS |
| P10 | `four_card/model_runner_v2/test_qwen38_pp_mtp_prefix_cache.py` | Qwen3.8-27B W8A8，PP2×TP2，MTP3 | memcache / 非 layerwise（当前） | 命中 15,232（mamba checkpoint 尾块语义）；答案 8；5959 MTP 检查 | 命中/精度 PASS；吞吐 FAIL（−52.76%）/ 同 |
| P11 | `four_card/test_glm5_3_flash.py` | GLM-5.3-Flash dummy，TP4+EP | memcache / hybrid align | 结构见证 + 命中；不比 acceptance | 未执行 / 未执行 |

> P10 的 layerwise 版本已回退：layerwise 下测试段超过 20 分钟且不收敛；非 layerwise 才能稳定复现/验证 mamba 命中问题。
> P11 与 P10 在选测时落在同一分片（part 5），P10 失败后脚本不再执行 P11。

---

## 3. 逐用例说明

### 3.1 P1：DSV4-Flash TP4 + MTP1（mooncake block-key layerwise）

- 文件：`tests/e2e/pull_request/four_card/test_deepseek_v4.py`
- 拓扑：TP4 + EP，`FULL_DECODE_ONLY`
- 池配置：mooncake，`use_layerwise=True`（block-key），RoCE 路径（`ASCEND_ENABLE_USE_FABRIC_MEM=0`、`HCCL_INTRA_ROCE_ENABLE=1`）
- 精度：prompt 16,388 → 精确命中 16,384；答案 8；冷/热逐 token 不做断言（MTP 命中路径不可 bitwise 比较）；A/B 两腿 token 对照关闭
- 性能：prompt 36,408（命中 32,768，90%），32 条 @16 并发
- 最新：**双 pin PASS**；最近 run `44973015816` part 4 两侧成功
- 备注：H3 关闭是 2026-11-20 的口径决策，诊断见 `pr_a3_ci_report.md §3.1`

### 3.2 P3：DSV4 DSpark DP2×TP2（memcache 非 layerwise）

- 文件：`tests/e2e/pull_request/four_card/model_runner_v2/test_spec_decode_data_parallel.py`
- 拓扑：DP2×TP2（`replicas=2`），`FULL_DECODE_ONLY` + capture `[6,12]`，`async_scheduling=True`
- 池配置：memcache，`use_layerwise=False`，`dram.size=10GB`/rank
- 精度：命中 16,384×2 = 32,768；答案 8；DSpark 冷/热逐 token 不做断言
- 性能：prompt 36,408，32 条 @16
- 最新：
  - **双 pin PASS**（run `44976770959` part 3；单用例 run `44976541913` 也双 pin 成功）
  - main：A ≈ 96,074 / B 78,282（+22.72%），11m41s
  - v0.33：PASS（staged-write patch 生效）
- 根因：staged 请求元数据（`num_computed_tokens` / `all_token_ids` / block table）的 H2D 拷贝与 `_apply_write_kernel` 在 Ascend 上不保序，kernel 可能写入上一轮的旧行；池命中请求第一步从错误位置开始，下一步恢复
- 修复：
  - v0.33：`async_tensor_h2d(list)` 改同步（`patch_staged_write_h2d.py`）
  - main：`UvaBufferWrapper._sync_dirty_rows` 增加 `blocking` 参数，并只给 staged-write pool 打 `blocking_upload=True`（`patch_uva.py` + `patch_staged_write_h2d.py`）
- 状态：**main 修复已验证通过**；后续产品修复迁到独立 PR

### 3.3 P5：DSV4 DSpark PP2×TP2（mooncake 非 layerwise）

- 文件：`tests/e2e/pull_request/four_card/model_runner_v2/test_spec_pp_accuracy.py`
- 拓扑：PP2×TP2，`enforce_eager=True`、`graph_mode="eager"`（layerwise 已回退）
- 池配置：mooncake，`use_layerwise=False`
- 精度：prompt 16,388 → 命中 16,384；答案 8
- 性能：prompt 36,408，32 条 @16
- 最新：**双 pin PASS**
  - main：A 93,849 / B 83,808（+11.98%），9m33s
  - v0.33：A 93,014 / B 87,797（+5.94%），7m50s
- 备注：layerwise 下曾出现 `H1 hits Δ0`，已回退；P5 的旧 ENV_BLOCKED（吞吐双峰）口径已废弃

### 3.4 6 号：DSV4-Flash-w4a8-mtp TP2×PCP2+EP（memcache 非 layerwise）

- 文件：`tests/e2e/pull_request/four_card/context_parallel/pool/test_deepseek_v4_pool.py`（新增）
- 线上 `four_card/context_parallel/test_deepseek_v4.py` 一行不改，也不作为 B 腿；A/B 都由新文件自己构造
- 拓扑：TP2×PCP2+EP（4 卡），MTP=3，`max_num_seqs=32`，`FULL_DECODE_ONLY` + capture `[16,32]`
- 池配置：memcache，`use_layerwise=False`，`dram.size=5GB`/die（4 die → 20GB）
- 精度：
  - `PROMPTS_SHORT` + acceptance 绝对下限 `[0.52,0.26,0.12]`（两腿都查）
  - 池化相对判据：A 每个 draft position ≥ 0.90 × B
  - 命中序列：prompt 16,388 → 精确命中 16,384；答案 8
- 性能：prompt 36,408，32 条 @16
- 最新：**双 pin PASS**
  - main：A 48,931 / B 53,617（−8.74%，仍在 0.85 门禁内），13m10s；acceptance A `[0.6099,0.3450,0.1484]` / B `[0.5992,0.3079,0.1507]`，bad=0
  - v0.33：A 61,734 / B 55,411（+11.41%），11m32s
- 备注：曾做过 8 卡 DP2×TP4 版本，layerwise 下在 `Capturing CUDA graphs (PIECEWISE): 0/44` HCCL 失步，已删除

### 3.5 P10：Qwen3.8-27B PP2×TP2 + MTP3（memcache，当前非 layerwise）

- 文件：`tests/e2e/pull_request/four_card/model_runner_v2/test_qwen38_pp_mtp_prefix_cache.py`
- 拓扑：PP2×TP2，MTP3，`mamba_cache_mode="align"`，`async_scheduling=True`，`FULL_DECODE_ONLY`
- 池配置：memcache，`use_layerwise=False`（当前），`dram.size=10GB`/rank
- 精度：
  - align 探针（PP 边界 state 拷贝）
  - `5959` MTP 精度检查
  - 命中序列：prompt 16,388 → 期望命中 **15,232**（16,128 − 896，mamba checkpoint 尾块语义）；答案 8
- 性能：prompt 31,857（命中 28,672，90%），32 条 @16
- 最新：
  - **命中/精度 PASS**：R2/R3 = 15,232，A/B 两腿 `acc=1`
  - **吞吐 FAIL**：run `44976770959` main A 179,190 / B 379,328（**−52.76%**，8m59s）；v0.33 同（此前 −51.34%）
- 根因（命中为 0 的问题，已确认）：`MambaManager.reachable_block_mask` 用 `aligned // block_size - 1`，而 checkpoint 写入用 `cdiv(seq_len, block_size) - 2`；align 模式下前者指向 null 后状态块，保存时被 `skip_null_blocks`/`block_id <= 0` 过滤，groups 1–3 一条不写，R2 需要 4 个 group 同时命中 → 外部命中恒 0
- 修复（临时）：`AscendMambaManager` 覆盖 `reachable_block_mask`，改用 `- 2`；测试期望改为 15,232
- 待办：吞吐 −51% 是独立的性能问题（池加载开销 + 少一个 896 块），需单独排查；layerwise 版本已放弃

### 3.6 P11：GLM-5.3-Flash dummy TP4+EP（memcache hybrid align）

- 文件：`tests/e2e/pull_request/four_card/test_glm5_3_flash.py`
- 拓扑：TP4 + EP，dummy 权重（只保留 9 层），MTP1
- 池配置：memcache，`use_layerwise=True`（hybrid align，mamba state 按层拷贝），`use_replayssm=False`
- 精度：结构见证（层数/注意力类型/量化 scheme/SP）+ 命中序列；不比 acceptance（dummy 权重无意义）
- 最新：**未执行**（与 P10 同分片，P10 失败后脚本中止）
- 历史：main layerwise 曾 `ENV_BLOCKED: Engine core initialization failed`，其余 8 个非池化参数化 PASS；尚无独立结论

---

## 4. 当前问题清单

| 优先级 | 问题 | 影响用例 | 状态 |
|---|---|---|---|
| P0 | staged 请求元数据 H2D 与 apply-write kernel 不保序 | P3 | **已修复并双 pin 验证通过**（v0.33 + main） |
| P1 | `reachable_block_mask` 与 mamba checkpoint 索引差 1 | P10 | 临时修复已验证：命中 15,232、acc=1 |
| P1 | P10 池化命中后吞吐只有本地命中的约一半 | P10 | 待排查（池加载开销 + 少 896 token），当前 −52.76% |
| P2 | P11 与 P10 同分片，P10 失败后不执行 | P11 | 需要拆 selected tests 或让 P10 先通过 |
| P2 | P3 的 R2/R3 坏轮漂移（间歇） | P3 | 已随 P0 修复消失，继续观察稳定性 |

---

## 5. 本 PR 中的临时产品侧改动（验证用，后续迁出）

> 目的：借本测试 PR 的 CI 验证修复是否有效；验证完成后，产品修复拆到独立 PR，本 PR 最终只保留测试与 `estimated_times`。

| 文件 | 改动 | 说明 |
|---|---|---|
| `vllm_ascend/patch/platform/patch_staged_write_h2d.py` | 新增 | v0.33 `async_tensor_h2d(list)` 改同步；`NonUvaBuffer.uva` 改阻塞；给 `StagedWriteTensor` / `FusedStagedWriter` 的 pool 打 `blocking_upload=True` |
| `vllm_ascend/patch/platform/__init__.py` | 新增 import | 注册上面的 patch |
| `vllm_ascend/patch/platform/patch_mamba_manager.py` | 新增 `reachable_block_mask` 覆盖 | `boundary_block = aligned // block_size - 2` |
| `vllm_ascend/patch/worker/patch_uva.py` | `_sync_dirty_rows(blocking)`、`uva()` 读取标志、`_next_buf` 传递标志 | 只让 staged-write pool 阻塞上传 |
| `tests/.../test_qwen38_pp_mtp_prefix_cache.py` | `expected_hit_tokens=15,232`；`install_pool_probe` 分组探针 | 期望值是按 mamba checkpoint 语义修正的正式值；探针为临时诊断 |

---

## 6. CI 触发与路由

- 触发：PR 评论 `/e2e <6 个测试文件路径>`（一次 6 条，两个 vLLM pin 各跑一遍）
- 路由：全部落在 `four_card` → `a3-4`；6 号沿用 `a3-4`，`estimated_times=1500s`
- 分片顺序（6 条时）：part 1 = 6 号，part 2 = P5，part 3 = P3，part 4 = P1，part 5 = P10 + P11
- 日志：`gh api --allow-escape-sequences .../jobs/<id>/logs`
- 已知环境坑：HCCL 端口 60000 被占用会 ENV_BLOCKED；mooncake TE 初始化失败会 hang 到 120 分钟

---

## 7. 待办

1. `23384a8fd` 的 6 用例 run 已完成：P1/P3/P5/6 号双 pin PASS；P10 命中/精度 PASS、吞吐 FAIL；P11 未执行；
2. P10 吞吐 −52.76% 单独定位；
3. P11 拆分或等 P10 通过后取得独立结论；
4. 验证完成后移除本 PR 中的产品侧 patch 与分组探针，产品修复走独立 PR（vllm-ascend patch + vLLM upstream `reachable_block_mask`）。
