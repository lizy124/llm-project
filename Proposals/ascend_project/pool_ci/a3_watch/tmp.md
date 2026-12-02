# PR #23589 修改指南：hit 基线 + perf 探针 + 性能计时防稀释（2026-11-30 追加）

> 本指南基于 `f3be138d`；head `613a95cf` 已按 §0 的 3 个待完成动作全部落地（2026-11-29 11:45）
> 下文行号对应改动前的 `f3be138d`；代码已改完，保留本文作为核对依据
> **追加（2026-11-30，未落地）**：性能计时窗口被本地命中稀释，需按 §8 修复并重跑 P10/P11；§7 第 6 条已被 §8 取代。

## 给作者：执行摘要（先看这节）

**背景（30 秒）**

- PR #23589 承载 A3 PR 层池化：**P3** = DSV4 DP2×TP2、**P10** = Qwen3.8-27B PP2×TP2 MTP、**P11** = GLM-5.3-Flash dummy TP4。
- 上一轮的 hit 基线、perf 探针、GLM 两腿 `NONE` 已落地（§0）；本轮**只做一件事**：修 `_collect_perf()` 的性能计时稀释——32 个计时请求里第 2 波命中了本地缓存，A 腿吞吐不是纯池，0.85 门禁等效放宽到约 0.74；同时补每波外部命中日志（§8）。

**你要改什么**

- 只改 `tests/e2e/pull_request/kv_pool_watch.py` 的 `_collect_perf()`，按 §8.2 的“改前/改后”整段替换；两个测试文件不动。

**怎么提交**

```bash
git fetch origin
git switch feat/pool-watch-remaining-cases
git pull --rebase origin feat/pool-watch-remaining-cases
# 按 §8.2 修改 tests/e2e/pull_request/kv_pool_watch.py
pre-commit run --all-files          # 必须通过；当前 613a95cf 就是卡在 ruff format
git add tests/e2e/pull_request/kv_pool_watch.py
git commit -m "[Test] Fix pool perf timing dilution and log per-wave external hits"
git push origin feat/pool-watch-remaining-cases
```

- 分支在 `lizy124/vllm-ascend` fork，PR base 是 `vllm-project/vllm-ascend`。
- 如有冲突，先 rebase 到最新 main 再改；不要 force push 到 main。

**怎么验证**

- 在 PR 评论触发 §8.4 的 `/e2e ...`（两条用例）。
- 通过标准：P10/P11 PASS、A/B ≥ 0.85、日志出现每波 `[kv_pool_perf] timed_wave=... external_hits=...`、无 `PERF_LOCAL_LEAK` / `PERF_NO_EXTERNAL_HIT`。
- 旧 P10 `0.976`、P11 `+2.401` 作废，以重跑结果为准。

## 0. 当前状态

### 已完成（在 head `f3be138d` 上核对）

| 项 | 位置 | 状态 |
| --- | --- | --- |
| Qwen perf 常量 `10 × 896` | `test_qwen38_pp_mtp_prefix_cache.py:39` | 已完成 |
| GLM perf 常量 `10 × 1,152` | `test_glm5_3_flash.py:54` | 已完成 |
| `expected_pool_hit_tokens()` | `kv_pool_watch.py:93` | 已完成 |
| Qwen `_hit` 用 `expected_hit_tokens=expected_pool_hit_tokens(...)` | Qwen `:224` | 已完成（本轮要改成 `min_hit_tokens`） |
| GLM `_hit` 用 `expected_hit_tokens=expected_pool_hit_tokens(...)` | GLM `:338` | 已完成（本轮要改成 `min_hit_tokens`） |
| `[kv_pool_gap]` 打印 | Qwen `:231`、GLM `:348` | 已完成 |
| 删除 `POOL_EXPECTED_HIT_TOKENS` | 两个测试文件 | 已完成 |

已完成的 helper（`kv_pool_watch.py:93`，不要改）：

```python
def expected_pool_hit_tokens(prompt_tokens: int, lcm_block_size: int) -> int:
    """Pool-side reusable tokens: whole lcm blocks minus the checkpoint block
    the EAGLE drop gives up; the unaligned tail is never reusable."""
    return max((prompt_tokens // lcm_block_size - 1) * lcm_block_size, 0)
```

### 待完成动作（head `613a95cf` 已全部落地）

| # | 文件 | 动作 |
| --- | --- | --- |
| 1 | `kv_pool_watch.py` | 新增 `assert_hit_tokens_at_least()`；`run_pool_hit_sequence()` 加 `min_hit_tokens`；Qwen/GLM 的 `expected_hit_tokens=` 改成 `min_hit_tokens=` |
| 2 | `kv_pool_watch.py` | `_collect_perf()` 加探针；`run_pool_ab()` 加 `perf_assert_equal_hits`；`_classify()` 加 `perf_invalid`；Qwen/GLM 打开该开关 |
| 3 | `test_glm5_3_flash.py:297` | `compilation_config={"cudagraph_mode": "NONE"}`（两腿 NONE，避开 pool + graph 的 `PythonMod`） |

### 新增待完成（2026-11-30，见 §8，尚未落地）

| # | 文件 | 动作 |
| --- | --- | --- |
| 1 | `kv_pool_watch.py` | `_collect_perf()` 改为**每波前 reset**，并新增每波外部命中守卫 `PERF_LOCAL_LEAK` / `PERF_NO_EXTERNAL_HIT`；删除旧的“计时前单次 reset” |
| 2 | Qwen / GLM 测试文件 | 不改（已传 `perf_reset_local=True`、`perf_assert_equal_hits=True`） |
| 3 | 提交前 | `pre-commit run --all-files`（当前 head `613a95cf` 卡在 `ruff format`） |
| 4 | 验证 | 重跑 P10/P11 两条 e2e；修复前的 perf 数字作废 |

---

## 1. `kv_pool_watch.py` 待完成改动

### 1.1 新增 `assert_hit_tokens_at_least()`（放在 `assert_hit_tokens` 之后）

```python
def assert_hit_tokens_at_least(
    before: PoolSnapshot,
    after: PoolSnapshot,
    *,
    minimum: int,
    tag: str = "",
) -> float:
    """H1 + lower-bound assertion: the pool must not regress below the baseline."""
    delta = before.delta_hits(after)
    assert delta > 0, (
        f"[{tag}] H1 failed: no external hit "
        f"(hits Δ{delta:.0f}, queries Δ{before.delta_queries(after):.0f}); "
        f"baseline {minimum}"
    )
    assert delta >= minimum, (
        f"[{tag}] H2 failed: hit tokens Δ{delta:.0f} < baseline {minimum} "
        f"(queries Δ{before.delta_queries(after):.0f})"
    )
    return delta
```

### 1.2 `run_pool_hit_sequence()` 加 `min_hit_tokens`

签名加一行（在 `expected_hit_tokens` 之后）：

```python
    expected_hit_tokens: int | None = None,
    min_hit_tokens: int | None = None,      # 新增
    reset_local_cache: bool = False,
```

`expected_hits` 计算的原代码是：

```python
    if expected_hit_tokens is None:
        expected_hits = expected_hit_token_count(effective_tokens, block_size, lcm_block_size)
    else:
        # Measured override for models whose hash granularity equals lcm.
        expected_hits = expected_hit_tokens
```

替换为：

```python
    assert not (min_hit_tokens is not None and expected_hit_tokens is not None), (
        "pass min_hit_tokens or expected_hit_tokens, not both"
    )
    assert min_hit_tokens is None or lcm_block_size is not None, (
        "min_hit_tokens requires lcm_block_size"
    )
    if min_hit_tokens is not None:
        expected_hits = min_hit_tokens
    elif expected_hit_tokens is None:
        expected_hits = expected_hit_token_count(effective_tokens, block_size, lcm_block_size)
    else:
        expected_hits = expected_hit_tokens
```

`_assert_hit` 的 lcm 分支改为：

```python
        if lcm_block_size:
            if min_hit_tokens is not None:
                return assert_hit_tokens_at_least(
                    before, after, minimum=min_hit_tokens * replicas, tag=round_full_tag
                )
            return assert_hit_tokens(before, after, expected=expected_hits * replicas, tag=round_full_tag)
```

**兼容性**：其他调用方不传 `min_hit_tokens`（默认 None），仍走原来的精确断言。

### 1.3 `_collect_perf()` 加探针

> **状态说明**：本节是 head `613a95cf` 的已落地实现（计时前单次 reset）。§8 会替换本节末尾的“计时前单次 reset”；最终代码以 §8.2 为准，**不要同时保留两处**。

签名改为：

```python
def _collect_perf(
    runner: Any,
    prompt_tokens: int,
    *,
    reset_local_cache: bool = False,
    seed_concurrency: bool = False,
    probe_hits: dict[str, int] | None = None,   # 新增
    pool_leg: bool = False,                     # 新增
) -> float:
```

插入位置：`time.sleep(AB_PERF_SETTLE_SECONDS)` 之后、`if reset_local_cache:` **之前**。插入后的顺序必须是：

```python
    time.sleep(AB_PERF_SETTLE_SECONDS)

    if probe_hits is not None:
        if pool_leg:
            if reset_local_cache:
                with contextlib.suppress(RuntimeError):
                    runner.model.reset_prefix_cache(reset_connector=False)
            before = snapshot_metrics(runner)
            runner.generate_greedy([prompt], 1)
            probe_hits["hits"] = int(before.delta_hits(snapshot_metrics(runner)))
        else:
            before_local = _prefix_cache_hits(runner)
            runner.generate_greedy([prompt], 1)
            probe_hits["hits"] = int(_prefix_cache_hits(runner) - before_local)

    if reset_local_cache:
        with contextlib.suppress(RuntimeError):
            runner.model.reset_prefix_cache(reset_connector=False)
    begin = time.perf_counter()
```

**不要**把探针插到 `if reset_local_cache:` 之后、`begin` 之前——那样探针写入的本地块不会被清掉，A 腿计时请求会命中本地而不是池。

### 1.4 `run_pool_ab()` 加 `perf_assert_equal_hits`

签名加一行（在 `perf_seed_concurrency` 之后）：

```python
    perf_seed_concurrency: bool = False,
    perf_assert_equal_hits: bool = False,   # 新增
    gate: bool = True,
```

在 `perf_tokens = perf_prompt_tokens or prompt_tokens` 之后加：

```python
    perf_probe: dict[str, dict[str, int]] = {}
```

`_run` 的 perf 段改为：

```python
                phase = "perf"
                probe: dict[str, int] = {}
                throughput = _collect_perf(
                    runner,
                    perf_tokens,
                    reset_local_cache=perf_reset_local and use_pool,
                    seed_concurrency=perf_seed_concurrency,
                    probe_hits=probe if perf_assert_equal_hits else None,
                    pool_leg=use_pool,
                )
                perf_probe[leg] = probe
                if perf_assert_equal_hits:
                    print(f"[kv_pool_perf] leg={leg} hit={probe.get('hits', -1)}", flush=True)
```

两个腿跑完后，在 `perf_bad` 之前插入：

```python
    perf_invalid = (
        perf_assert_equal_hits
        and "hits" in perf_probe.get("a", {})
        and "hits" in perf_probe.get("b", {})
        and perf_probe["a"]["hits"] != perf_probe["b"]["hits"]
    )
    if perf_invalid:
        print(
            f"[kv_pool_perf] hit mismatch A={perf_probe['a']['hits']} "
            f"B={perf_probe['b']['hits']}; the A/B throughput is not comparable",
            flush=True,
        )
    perf_bad = (not perf_invalid) and (
        a.result is not None
        and b.result is not None
        and a_result.throughput < b_result.throughput * AB_THROUGHPUT_LIMIT
    )
```

`_classify` 调用改为：

```python
    label = _classify(a, b, token_diff, perf_bad, acc_bad, perf_invalid)
```

gate 失败信息加分支（条件必须是 `perf_invalid and label == "TEST_DEFECT"`）：

```python
    if gate and label != "PASS":
        if perf_invalid and label == "TEST_DEFECT":
            raise AssertionError(
                f"[{case_name}] TEST_DEFECT: perf hit mismatch "
                f"A={perf_probe['a']['hits']} B={perf_probe['b']['hits']}; "
                "the A/B throughput is not comparable"
            )
        a_text = "skipped" if a.phase == "skipped" else (a.error or "ok")
        raise AssertionError(f"[{case_name}] {label}: A={a_text}; B={b.error or 'ok'}")
```

### 1.5 `_classify()` 加 `perf_invalid`

```python
def _classify(
    a: LegOutcome,
    b: LegOutcome,
    token_diff: bool,
    perf_bad: bool,
    acc_bad: bool = False,
    perf_invalid: bool = False,   # 新增
) -> str:
    if a.env or b.env:
        return "ENV_BLOCKED"
    if b.phase == "skipped" and a.error is not None:
        return "POOL_DEFECT"
    if b.error is not None:
        return "TEST_DEFECT" if b.phase == "accuracy" else "CONTROL_DEFECT"
    if a.error is not None or token_diff or perf_bad or acc_bad:
        return "POOL_DEFECT"
    if perf_invalid:
        return "TEST_DEFECT"
    return "PASS"
```

**优先级**：`perf_invalid` 必须排在 `a.error / token_diff / perf_bad / acc_bad` 之后；如果同时存在输出不一致（池数据错误）或吞吐越界，必须先报 `POOL_DEFECT`。

---

## 2. Qwen 文件

`tests/e2e/pull_request/four_card/model_runner_v2/test_qwen38_pp_mtp_prefix_cache.py`

### 2.1 第 224 行：精确断言改成下界断言

```diff
-            expected_hit_tokens=expected_pool_hit_tokens(POOL_PROMPT_TOKENS, POOL_LCM_BLOCK_SIZE),
+            min_hit_tokens=expected_pool_hit_tokens(POOL_PROMPT_TOKENS, POOL_LCM_BLOCK_SIZE),
```

`[kv_pool_gap]` 打印（第 231 行）和 `answer_secret` 保持原样。

### 2.2 第 234–242 行的 `run_pool_ab` 调用：打开开关

```python
    run_pool_ab(
        case_name=CASE_NAME,
        build_leg=_leg,
        accuracy=_accuracy,
        hit=_hit,
        prompt_ids=prompt_ids,
        perf_prompt_tokens=POOL_PERF_PROMPT_TOKENS,
        perf_reset_local=True,
        perf_seed_concurrency=True,
        perf_assert_equal_hits=True,   # 新增
    )
```

---

## 3. GLM 文件

`tests/e2e/pull_request/four_card/test_glm5_3_flash.py`

### 3.1 第 338 行：精确断言改成下界断言

```diff
-            expected_hit_tokens=expected_pool_hit_tokens(POOL_PROMPT_TOKENS, POOL_LCM_BLOCK_SIZE),
+            min_hit_tokens=expected_pool_hit_tokens(POOL_PROMPT_TOKENS, POOL_LCM_BLOCK_SIZE),
```

`[kv_pool_gap]` 打印（第 348 行）保持原样。

### 3.2 第 351–360 行的 `run_pool_ab` 调用：打开开关

```python
    run_pool_ab(
        case_name=CASE_NAME,
        build_leg=partial(_pool_leg, model=model),
        accuracy=_accuracy,
        hit=_hit,
        perf_prompt_tokens=POOL_PERF_PROMPT_TOKENS,
        token_identity=False,
        perf_reset_local=True,
        perf_assert_equal_hits=True,   # 新增
        gate=True,
    )
```

### 3.3 第 297 行：cudagraph 两腿统一为 `NONE`

```diff
-            compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"},
+            # Pool + graph capture currently trips torch_npu npugraph_ex
+            # `PythonMod` (engine init fails), so both legs run without graph
+            # capture. Graph mode stays covered by test_glm53flash_tp4[graph].
+            compilation_config={"cudagraph_mode": "NONE"},
```

- `_pool_leg` 是两条腿共用的 contextmanager，改这一行即两腿一致；
- 非池用例 `test_glm53flash_tp4` 第 236 行的 `"cudagraph_mode": "FULL_DECODE_ONLY"` 不要动，它由 `graph` 参数覆盖图模式；
- run `46255766671` 的 part 3-5 失败是 `NameError: PythonMod` → `Engine core initialization failed` → `ENV_BLOCKED`，不是 hit/perf。

---

## 4. 三层断言语义

| 层 | 断言 | 失败时 |
| --- | --- | --- |
| 精度（H3） | pool-hit 输出 == cold 输出 | 复用数据错误 |
| hit 能力（H2） | `pool_hit >= expected_pool_hit_tokens()` | 低于基线（回退） |
| perf 有效性 | A 腿 perf 命中 == B 腿 perf 命中 | `TEST_DEFECT`；若同时有 `token_diff`，优先 `POOL_DEFECT` |

- hit 用 `>=`：命中提升不红，细节由 `[kv_pool_gap] pool=... local=...` 记录；
- `>=` 的盲区：从提升后的值回退到旧基线不会被发现；需要更严的看护时放 Nightly，不进 PR 门禁；
- perf 命中相等断言与 prompt 构造解耦：以后池命中多一块/少一块，perf 明确报 `TEST_DEFECT`，不会静默给出错误比值。

---

## 5. 影响面（已核对）

### 5.1 #22849（已合入 2026-11-23，引入 `kv_pool_watch.py`）

- 它的用例不传 `min_hit_tokens` / `perf_assert_equal_hits`；
- 新增参数默认 None / False，`run_pool_hit_sequence` 的精确断言路径不变；
- 本轮不修改它 import 的 `assert_hit_tokens` / `expected_hit_token_count` / `snapshot_metrics` 的语义；
- **结论：行为不变，无 merge 冲突**；
- **回归要求**：PR 的 e2e-command 加跑 `test_deepseek_v4.py`、`test_spec_pp_accuracy.py`、`context_parallel/pool/test_deepseek_v4_pool.py`。

### 5.2 #21844（已合入 2026-11-28，A2 单卡 Qwen3.8 W8A8）

- 它有自己的 `one_card/kv_pool/kv_pool_helpers.py` 和 `_phase_perf`；
- 它只从 `kv_pool_watch.py` import：

```python
POOL_SECRET, PREFIX_HITS_METRIC, assert_hit_tokens, assert_no_hit,
assert_output_identical, build_pool_accuracy_prompt, build_pool_prompts,
expected_hit_token_count, extract_pool_answer, snapshot_metrics
```

- 它不 import `run_pool_ab` / `run_pool_hit_sequence` / `_collect_perf`，也不修改 `kv_pool_watch.py`；
- 本轮不修改上面任何一个被 import 的符号的语义；
- **结论：功能零影响，无 merge 冲突**；
- **回归要求**：PR 的 e2e-command 加跑 `tests/e2e/pull_request/one_card/kv_pool/test_qwen38_mooncake_pool_ab_a2.py`。

### 5.3 其他 A3 用例

- 不打开 `perf_assert_equal_hits` → 不执行探针，行为不变；
- 不传 `min_hit_tokens` → hit 仍走精确断言。

---

## 6. 验证与预期

### 6.1 已有结果

- run `46247150899`：Qwen part 1-5 **PASS**（A 86,933.8 / B 89,038.4 = 0.9763，hit 15,232）；
- run `46244986593`：GLM part 2-5 红，`H2 14,976 != 16,128`（旧精确期望）；
- run `46255766671`：part 1-5、part 2-5 **success**；part 3-5 GLM `ENV_BLOCKED: PythonMod`（cudagraph FULL 导致池腿引擎初始化失败）。
- **口径提醒**：上面 Qwen 的 `0.9763` 是 §8 修复前的混合口径（两波中一波池、一波本地），不能当作纯池性能；修复后必须重跑并替换该数字。

### 6.2 本轮改动后的预期日志

```
[kv_pool] qwen38-pp2-mtp-memcache hit_tokens R2=15232.0000 R3=15232.0000
          expected_hits=15232 ... prompt_tokens=16393
[kv_pool_gap] qwen38-pp2-mtp-memcache pool=15232 local=16128
[kv_pool_perf] leg=b hit=8064
[kv_pool_perf] leg=a hit=8064
[kv_pool_ab] leg=A ... verdict=PASS
[kv_pool_ab] leg=B ... verdict=PASS
```

```
[kv_pool] glm53flash-tp4-memcache hit_tokens R2=14976.0000 R3=14976.0000
          expected_hits=14976 ... prompt_tokens=16388
[kv_pool_gap] glm53flash-tp4-memcache pool=14976 local=16128
[kv_pool_perf] leg=b hit=10368
[kv_pool_perf] leg=a hit=10368
[kv_pool_ab] leg=A ... verdict=PASS      ← 前提是 A/B ≥ 0.85
[kv_pool_ab] leg=B ... verdict=PASS
```

修复后 A 腿还会出现 `[kv_pool_perf] timed_wave=1/2 external_hits=...`（约 `16 ×` 单探针 hit），用于证明计时两波都来自池；数值以实测为准。

### 6.3 CI 预期

| 项 | 预期 |
| --- | --- |
| Qwen | PASS；perf 两腿命中 8,064 / 8,064 |
| GLM 引擎初始化 | 两腿 `NONE`，不再触发 `PythonMod`，构建成功 |
| GLM hit | 14,976 ≥ 基线 14,976，通过；perf 开始执行 |
| GLM perf | 两腿命中 10,368 / 10,368；A/B ≥ 0.85 则 PASS，否则 `POOL_DEFECT`（真实 perf 问题） |
| perf 命中不等 | `TEST_DEFECT`，错误信息包含 `A=... B=...` |

### 6.4 提交前自检

```bash
# 1) 不应再有精确的 expected_hit_tokens=expected_pool_hit_tokens
grep -n "expected_hit_tokens=expected_pool_hit_tokens" \
  tests/e2e/pull_request/four_card/model_runner_v2/test_qwen38_pp_mtp_prefix_cache.py \
  tests/e2e/pull_request/four_card/test_glm5_3_flash.py
# 应无输出

# 2) 新参数/函数应存在
grep -n "min_hit_tokens\|assert_hit_tokens_at_least\|perf_assert_equal_hits\|perf_invalid\|probe_hits\|pool_leg" \
  tests/e2e/pull_request/kv_pool_watch.py \
  tests/e2e/pull_request/four_card/model_runner_v2/test_qwen38_pp_mtp_prefix_cache.py \
  tests/e2e/pull_request/four_card/test_glm5_3_flash.py

# 3) GLM 池腿必须是 NONE；第 236 行非池用例的 FULL 保留
grep -n "cudagraph_mode" tests/e2e/pull_request/four_card/test_glm5_3_flash.py
# 应有两处：第 236 行 FULL_DECODE_ONLY（非池）、第 297 行 NONE（池腿）

# 4) §8 的每波 reset、每波日志与守卫应存在
grep -n "PERF_LOCAL_LEAK\|PERF_NO_EXTERNAL_HIT\|timed_wave\|wave_hits\|wave_begin" tests/e2e/pull_request/kv_pool_watch.py
# 应命中两个 PERF_* 字符串（各 1 处断言）、timed_wave 打印、wave_hits、wave_begin

# 5) 不应再有“reset 后紧跟一次 begin = time.perf_counter()”的旧计时块
grep -nE "^( *)begin = time\.perf_counter\(\)" tests/e2e/pull_request/kv_pool_watch.py
# _collect_perf 内不应再出现；wave_begin 不会被该正则匹配；其他函数如有计时保留即可
```

---

## 7. 边界与不要做

1. **不要重做** §0 已完成的部分（perf 常量、`expected_pool_hit_tokens`、gap 打印、删除 `POOL_EXPECTED_HIT_TOKENS`）。
2. **不要改** `assert_hit_tokens` / `expected_hit_token_count` / `snapshot_metrics` 的语义——#22849 和 #21844 都在用。
3. `perf_assert_equal_hits` 只对“A 腿 reset local（Qwen/GLM）或 A 腿关闭 local prefix caching（DSV4）”的用例开启；其他用例不要打开。
4. 池命中提升后：`expected_pool_hit_tokens` 的基线可以上调（例如改为整块数 × lcm），`>=` 不会因此变红；`[kv_pool_gap]` 出现 `pool == local` 就是提示。
5. `>=` 的盲区（从提升后的值回退到旧基线）在 PR 不强制拦截；需要更严的看护时放 Nightly。
6. perf 探针每个腿多发 1 条请求，开销可忽略；A 腿探针后依赖 reset 清本地块。**2026-11-30 更新：计时前单次 reset 已被 §8 的“每波前 reset”取代，不要再保留旧实现。**
7. GLM 的 pool + graph `PythonMod` 是独立问题；本用例两腿 `NONE` 后不再覆盖它，不要恢复 A=NONE/B=FULL 的不对称配置。

---

## 8. 新增修改（2026-11-30，未落地）：性能计时窗口防本地命中稀释

### 8.1 问题定性（先看懂再改）

`_collect_perf()` 当前只在计时前 reset 一次本地缓存，然后跑 32 个计时请求（16 并发 × 2 波）：

- 第 1 波 16 个请求在同一步被调度、查 prefix cache 时本地还没有该 prompt 的块 → 全部走外池；
- 第 1 波结束后，本地 prefix cache 已被同一 prompt 填满；
- 第 2 波 16 个请求 → 命中本地，不再走外池（若调度分批，本地占比只会更高，不会更低）。

因此 A 腿的计时吞吐不是池吞吐，而是“1 波池 + 1 波本地”的混合值；`perf_assert_equal_hits` 只比较计时前**单个探针**的 hits，发现不了计时窗口内的稀释。这不是“门禁偏松一点”，是测试缺陷。

量化（Tl=本地单波耗时，Tp=池单波耗时）：

| 口径 | A/B 吞吐比 | 名义 0.85 等效的纯池门禁 |
| --- | --- | --- |
| 纯池（两波都走池） | Tl / Tp | 池最多慢 17.6% |
| 现状（1 池 + 1 本地） | 2Tl / (Tp + Tl) | 池最多慢 35.3%（等效门禁 ≈ 0.74） |

结论：现有 P10 `A/B 0.976`、P11 `+2.401` **不能作为纯池性能证据**；修复前不得写进汇报。

**证据口径**：`[kv_pool_ab] leg=A local_hit_tokens=0` 是代码里 hardcode 的（A 腿不测本地），不能当作“本地命中为 0”的证据；外池命中的直接证据是 `[kv_pool] hit_tokens R2/R3`（`external_prefix_cache_hits` 差值）和 §8.2 新增的每波 `timed_wave external_hits`。`load_keys_total` 只有部分后端/路径会打，不能单独作判据。

### 8.2 修改点（唯一文件：`tests/e2e/pull_request/kv_pool_watch.py`）

只改 `_collect_perf()`。删除 head `613a95cf` 的这段（约 L514–L521；按 `begin = time.perf_counter()` 定位，行号可能漂移）：

```python
    if reset_local_cache:
        # Drop the warmup-filled local blocks so the timed requests hit the pool.
        with contextlib.suppress(RuntimeError):
            runner.model.reset_prefix_cache(reset_connector=False)
    begin = time.perf_counter()
    for _ in range(AB_REQUESTS // AB_CONCURRENCY):
        runner.generate_greedy([prompt] * AB_CONCURRENCY, 1)
    elapsed = time.perf_counter() - begin
    return AB_REQUESTS * prompt_tokens / elapsed
```

替换为：

```python
    waves = AB_REQUESTS // AB_CONCURRENCY
    wave_hits: list[float] = []
    elapsed = 0.0
    for _ in range(waves):
        if reset_local_cache:
            # Reset before every wave: the previous wave fills the scheduler-
            # local cache with this prompt, so a single pre-loop reset would
            # let later waves hit local blocks instead of the pool.
            with contextlib.suppress(RuntimeError):
                runner.model.reset_prefix_cache(reset_connector=False)
        before_wave = snapshot_metrics(runner) if reset_local_cache else None
        wave_begin = time.perf_counter()
        runner.generate_greedy([prompt] * AB_CONCURRENCY, 1)
        elapsed += time.perf_counter() - wave_begin
        if before_wave is not None:
            wave_hit = before_wave.delta_hits(snapshot_metrics(runner))
            wave_hits.append(wave_hit)
            print(
                f"[kv_pool_perf] timed_wave={len(wave_hits)} external_hits={int(wave_hit)}",
                flush=True,
            )

    if wave_hits:
        # Every timed wave must be served by the pool. A collapsed later wave
        # means the local prefix cache is serving timed requests again.
        assert all(hits > 0 for hits in wave_hits), (
            f"PERF_NO_EXTERNAL_HIT: a timed wave got no external hit (per-wave={wave_hits})"
        )
        assert min(wave_hits) >= 0.8 * max(wave_hits), (
            f"PERF_LOCAL_LEAK: external hits collapsed in a later wave "
            f"(per-wave={wave_hits}); throughput is not pool-only"
        )

    return AB_REQUESTS * prompt_tokens / elapsed
```

实现要点（必须遵守）：

1. reset 在**每一波**开始前执行，不能在循环外只清一次；
2. reset 和 metrics 快照都在计时之外，计时只包 `generate_greedy`；
3. `before_wave` 必须在 reset 之后、计时之前取；`delta_hits` 取该波外部命中；
4. 守卫用“波间对比”，不依赖绝对命中数：同一 prompt、同一并发下两波外部命中应几乎相等；任一波 0 命中判 `PERF_NO_EXTERNAL_HIT`（池没serve），后一波掉到首波 80% 以下判 `PERF_LOCAL_LEAK`（本地命中回潮）；0.8 留调度噪声余量，但任何一波回退本地都会被抓住；
5. 探针前的 reset 保留不动；`seed_concurrency`、warmup、settle 均不改；
6. 每波打印 `[kv_pool_perf] timed_wave=... external_hits=...`，保证通过场景也能从 CI 日志直接看到计时窗口每一波的命中来源（数值应约等于 `AB_CONCURRENCY ×` 单探针 hit）。

### 8.3 两个测试文件不需要改

P10/Qwen、P11/GLM 已经传 `perf_reset_local=True`、`perf_assert_equal_hits=True`，改动后自动生效；P3/DSV4 的 A 腿 `enable_prefix_caching=False`，`reset_local_cache` 为 False，守卫不触发，行为不变。

建议顺手把两个测试文件里 `perf_reset_local=True` 的行内注释从 `reset local before each sample` 改为 `reset local before every timed wave`；不改不影响功能，但避免下一轮又按注释误读实现。

### 8.4 重跑与验收（必须）

触发：

```
/e2e tests/e2e/pull_request/four_card/model_runner_v2/test_qwen38_pp_mtp_prefix_cache.py tests/e2e/pull_request/four_card/test_glm5_3_flash.py
```

通过判据：

- P10/P11 PASS，且 `throughput_A ≥ throughput_B × 0.85`；
- 不出现 `PERF_LOCAL_LEAK` 或 `PERF_NO_EXTERNAL_HIT`；
- `[kv_pool_perf] leg=a hit=` 与 B 腿相等（探针对齐仍生效）；
- 每波都有 `[kv_pool_perf] timed_wave=... external_hits=...`，两波均 >0 且数值相近（约 `16 ×` 单探针 hit）；只有单探针 `leg=a hit=` 不足以证明计时窗口；
- A 腿吞吐会比修复前下降，这是预期（不再有本地命中垫高）。**若因此低于 0.85，说明纯池确实不达标，按性能问题处理；不得调阈值、去掉守卫或改回单次 reset**；
- 旧 P10 0.976、P11 +2.401 作废，以重跑结果为准，并同步周报/报告。

### 8.5 同时修 lint（否则门禁过不了）

当前 head `613a95cf` 的 pre-commit 因 `ruff format` 失败（`kv_pool_watch.py` 3 处格式）。提交前执行：

```bash
pre-commit run --all-files
```

或至少：

```bash
ruff format tests/e2e/pull_request/kv_pool_watch.py
```

不要用 `--no-verify` 绕过。

### 8.6 不要做

1. 不要把 reset 改回“计时前只清一次”；
2. 不要把 reset 的时间算进吞吐；
3. 不要改 `AB_THROUGHPUT_LIMIT=0.85`，也不要删除 `PERF_LOCAL_LEAK` / `PERF_NO_EXTERNAL_HIT` 守卫来让结果变绿；
4. 不要在 B 腿 reset 本地缓存（B 腿就是要本地命中）；
5. 不要把 `AB_REQUESTS` 改成 16 或把两波改成一波来规避稀释（样本量与门禁定义不动）。

### 8.7 附件：现有 CI 日志（run `46258855662`）能证明什么、不能证明什么

**能证明命中轮/探针来自外池**（原始日志行）：

```text
# Qwen P10 — job 141334203999
[kv_pool] qwen38-pp2-mtp-memcache hit_tokens R2=15232.0000 R3=15232.0000
          expected_hits=15232 ... prompt_tokens=16393 load_keys_total=160
[kv_pool_gap] qwen38-pp2-mtp-memcache pool=15232 local=16128
[kv_pool_perf] leg=b hit=8064
[kv_pool_perf] leg=a hit=8064
[kv_pool_ab] leg=A hit_tokens=15232 local_hit_tokens=0
[kv_pool_ab] leg=B hit_tokens=0 local_hit_tokens=16128

# GLM P11 — job 141334203971
[kv_pool] glm53flash-tp4-memcache hit_tokens R2=14976.0000 R3=14976.0000
          expected_hits=14976 ... prompt_tokens=16388 load_keys_total=0
[kv_pool_gap] glm53flash-tp4-memcache pool=14976 local=16128
[kv_pool_perf] leg=b hit=10368
[kv_pool_perf] leg=a hit=10368
[kv_pool_ab] leg=A hit_tokens=14976 local_hit_tokens=0
[kv_pool_ab] leg=B hit_tokens=0 local_hit_tokens=16128
```

**不能证明的**：

- `leg=A local_hit_tokens=0` 是 hardcode，不是实测；
- 计时窗口没有逐波命中日志：`leg=a hit=8064` 只是单探针，第二波是否命中本地看不出来——这正是 §8.2 要补 `timed_wave external_hits` 的原因；
- `load_keys_total` 不是所有后端都有（Qwen 160、GLM 0），不能单独作判据。

**链接**：[Qwen job](https://github.com/vllm-project/vllm-ascend/actions/runs/46258855662/job/141334203999)、[GLM job](https://github.com/vllm-project/vllm-ascend/actions/runs/46258855662/job/141334203971)、[DSV4 job](https://github.com/vllm-project/vllm-ascend/actions/runs/46258855662/job/141334203961)。