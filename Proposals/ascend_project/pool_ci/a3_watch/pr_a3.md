# PR-A3 池化看护：代码改动与提交说明（base）

> 更新时间：2026-11-15
> 方案：**A/B 两腿对照**（A 开池化关本地缓存、B 关池化开本地缓存），判定与标签见总纲 §2.8。
> 范围：**只覆盖 PR-A3**（base，先合，即 PR #20757）。PR-A5 与 Nightly 的文档见 [pr_level_pool_watch.md](../01_pr/pr_level_pool_watch.md)、[analysis.md](../analysis.md)、[nightly_level_pool_watch.md §0.1](../02_nightly/nightly_level_pool_watch.md)。
> 目标：作者按本文改代码、自检、提交 PR；E2E 触发与判定由我们负责，作者不需要先跑通 NPU E2E。
> 作者阅读路径：§0.0.1 → §3–§11 → §13 → §14；§12、§15 为内部判据与排障，可跳过。

**PR-A3 = 公共 helper（含 A/B 两腿运行器）+ A3 5 条池化用例（P1/P3/P5/P10/P11，每条都跑 A/B 两腿）+ 1 条独立的 4 卡 DSA-PCP MTP 用例（6 号，取代原 P6 MTP acceptance 用例）+ A3 `estimated_times`**。原 P6 文件（`four_card/context_parallel/test_deepseek_v4.py`）保持基线，不改。

> 最终范围（2026-11-21）：原方案要改的 P6 MTP acceptance 用例在 `max_num_seqs=32` 下门槛失效；**不改原文件**，新增 `tests/e2e/pull_request/four_card/context_parallel/pool/test_deepseek_v4_pool.py`（DSV4-Flash-w4a8-mtp，TP2×PCP2+EP 4 卡，memcache 非 layerwise，`dram.size=5GB`/die）。A/B 两腿都由该文件自己构造，不拿线上用例当 B 腿；acceptance 设绝对下限 `[0.52,0.26,0.12]` 且 A ≥ 0.9×B，命中/答案/性能照常门禁。不要再用 DSV4.1（8 die 必然 OOM；16 die 单腿约 60 分钟且 A 腿 memcache config store 会挂）。

---

## 0. 五分钟版

### 0.0 落地路径（先读）

本文档的代码按 **base commit `d5554d855`** 写完整改动；但实际交付分支是 #20757 的 `feat/pool-watch-pr-full`，该分支已有单腿版 `kv_pool_watch.py`、`conftest.get_metrics()` 和六条用例的池化段落。两条路径不要混用：

| 场景 | 做法 |
|---|---|
| 从 `upstream/main` 新建分支 | §3 新建 helper 全文、§4 打 conftest patch、§6–§11 全量替换 |
| 在 #20757 分支增量改（本次交付路径） | 跳过 §3 全文与 §4（已存在）；按 **§0.0.1** 的 7 类改动逐项完成，再按 §13.2 清理中文注释 |

无论哪条路径，最终都以 §0.1 的 9 个文件为准。

### 0.0.1 作者落地清单

在 #20757 分支按以下 7 项修改；规格细节见对应章节，自检命令见 §13。

| # | 改动 | 章节 |
|---|---|---|
| 1 | `kwargs: dict[str, Any]`（6 处）+ 4 个文件补 `from typing import Any` | §6.1/§7.1/§8.1/§9.1/§10.1/§11.1、§13.3 |
| 2 | 性能段 90% 部分命中：新增 `POOL_PERF_PROMPT_TOKENS`，传 `perf_prompt_tokens=` | §5.1、§6–§11 |
| 3 | `max_model_len` 覆盖性能 prompt：P1/P3/P5/6 号 → 36,536；P10 → 31,985；P11 → 32,128 | §6.1/§7.1/§8.2/§9.1 |
| 4 | 吞吐门禁 + 32 条正式测试：`AB_CONCURRENCY=16`、`AB_REQUESTS=32`；预热 2 轮 × 2 条 + sleep 1s + 正式 32 条（2 波 × 16） | §3.1 |
| 5 | record 也阻断：任何非 `PASS` 标签直接 raise | §3.1 |
| 6 | P11 `gate=True` | §11.2 |
| 7 | 相对门禁：吞吐 0.85 | §3.1、§5.1 |

不变：精度段仍是 100% 精确命中；H1/H2/R4 与答案 8 判据不变。OOM、P3/P5 并发语义见 §15.3。

### 0.1 文件清单（最终 12 个文件）

| # | 文件 | 动作 | 作用 |
|---|---|---|---|
| 1 | `tests/e2e/pull_request/kv_pool_watch.py` | 新增 | R1–R4 命中序列、H1/H2/H3、R4 负向、spec/hybrid 精确命中断言；A/B 两腿运行器（`run_pool_ab` / `PoolABReport`） |
| 2 | `tests/e2e/conftest.py` | 修改 | `VllmRunner.get_metrics()` + `DPVllmRunner.get_metrics()`（跨 rank 求和）；`DPVllmRunner.get_acceptance()`（逐 draft position 聚合） |
| 3 | `tests/e2e/pull_request/four_card/test_deepseek_v4.py` | 修改（P1） | DSV4-Flash TP4 + mooncake block-key layerwise |
| 4 | `tests/e2e/pull_request/four_card/model_runner_v2/test_spec_decode_data_parallel.py` | 修改（P3） | DSV4-Flash DP2×TP2 + memcache |
| 5 | `tests/e2e/pull_request/four_card/model_runner_v2/test_spec_pp_accuracy.py` | 修改（P5） | DSV4-Flash PP2×TP2 + DSpark + mooncake |
| 6 | `tests/e2e/pull_request/four_card/context_parallel/test_deepseek_v4.py` | **不改**（P6） | 原 MTP acceptance 用例保持基线；由 #7 取代 |
| 7 | `tests/e2e/pull_request/four_card/context_parallel/pool/test_deepseek_v4_pool.py` | 新增 | DSV4-Flash-w4a8-mtp TP2×PCP2+EP（4 卡）+ memcache 非 layerwise + MTP=3；自带 A/B 两腿、命中判据、acceptance 下限与 A≥0.9×B、32@16 吞吐门禁 |
| 8 | `tests/e2e/pull_request/four_card/model_runner_v2/test_qwen38_pp_mtp_prefix_cache.py` | 修改（P10） | Qwen3.8-27B PP2×TP2 + MTP + memcache（hybrid） |
| 9 | `tests/e2e/pull_request/four_card/test_glm5_3_flash.py` | 修改（P11） | GLM-5.3-Flash dummy TP4+EP + memcache（hybrid，结构见证） |
| 10 | `.github/workflows/scripts/estimated_times.yaml` | 修改 | 更新 A3 五个池化文件与 6 号 DSA-PCP 用例的耗时 |
| 11 | `.github/workflows/scripts/test_config.yaml` | 不改 | 6 号落在 `four_card`，沿用 `a3-4` 路由 |
| 12 | `tests/e2e/pull_request/four_card/context_parallel/pool/__init__.py` | 新增 | 包结构 |

**不在 PR-A3**：

- P2/P4/P7/P8/P9 五条 A5 用例、`four_card_a5/pool/`、`two_card/pool/`；
- `test_config.yaml` 的 A5 路由（`a5-2`/`a5-4`、`curated_tests.a5`）——本 PR 不新增任何 runner 路由；
- `model_dataset_list.json` 的 `models.a5`；
- Nightly 的 `nightly_config.yaml` 与 YAML/数据集。

**A/B 落地**：运行器放在 helper，6 条用例各自用 `run_pool_ab` 串行起两腿；规格见 §5.1。

### 0.2 后端与拓扑分配

| # | 用例 | 平台 | 后端 / 模式 | 关键开关 |
|---|---|---|---|---|
| 1 | DSV4-Flash TP4 + MTP | A3 4 卡 | mooncake / block-key layerwise | RoCE 路径：`ASCEND_ENABLE_USE_FABRIC_MEM=0`、`HCCL_INTRA_ROCE_ENABLE=1`、`enable_prefix_caching=False`、长自然语言 + 答案 8 |
| 3 | DSV4-Flash DP2×TP2 + DSpark | A3 4 卡 | memcache / 非 layerwise | `replicas=2`、DP metrics 通道；`check_output=False`（DSpark cold/hit 逐 token 不一致，比答案 8） |
| 5 | DSV4-Flash PP2×TP2 + DSpark | A3 4 卡 | mooncake / 非 layerwise | RoCE 路径：`ASCEND_ENABLE_USE_FABRIC_MEM=0`、`HCCL_INTRA_ROCE_ENABLE=1`、`prompt=lcm+4`、精确命中 token 数、答案 8；`enforce_eager=True`（layerwise 实测 H1 命中恒 0，已回退） |
| 6 | DSV4-Flash-w4a8-mtp TP2×PCP2+EP | A3 4 卡 | memcache / 非 layerwise | `dram.size=5GB`/die（4 die → 20GB）、MTP=3、`FULL_DECODE_ONLY` + capture `[16, 32]`、acceptance 下限 `[0.52,0.26,0.12]` 且 A ≥ 0.9×B、命中/答案/性能照常判定 |
| 10 | Qwen3.8-27B TP2×PP2 + MTP | A3 4 卡 | memcache / layerwise（GVA） | `mamba_cache_mode="align"`、mamba state 按层加载后拷贝、`reset_prefix_cache(reset_connector=False)`、长自然语言 + 答案 8 |
| 11 | GLM-5.3-Flash dummy TP4+EP | A3 4 卡 | memcache / layerwise（GVA） | `align`、mamba state 按层加载后拷贝、`use_replayssm=False`（仅结构见证） |

**A/B 范围与门禁**：1/3/5/10/11 五条池化用例 + 6 号 DSA-PCP MTP 用例全部跑 A/B 两腿并承担性能门禁（A/B 相对门禁：吞吐 0.85，性能段 90% 部分命中，正式 32 条、并发 16，预热 2 轮 × 2 条 + sleep 1s）；P11 虽是 dummy 权重，A/B 相对开销仍按同一门禁判定。B 腿不跑 SSD/offload 专项；P3/P5 的 B 腿只比答案 8，P11 只比结构与命中量。原 DSA-PCP MTP 用例文件保持基线，6 号由本 PR 自己写的 A/B 新文件顶替，B 腿是我们自建的裸引擎，不跑线上用例。

### 0.3 硬规则（命中 + A/B）

1. 普通命中用例必须显式 `enable_prefix_caching=False`——vLLM 默认 `True`，不写等于开启，external hit 恒为 0；
2. 必须 `disable_log_stats=False`——`LLM.get_metrics()` 内部有 `assert self.log_stats`；
3. 只读**快照差值**，禁止累计值——首轮冷启动全 miss 会永久抬高分母。

hybrid 用例（P10/P11）是唯一例外：`mamba_cache_mode="align"` 依赖本地 prefix cache，必须开启；每轮之间调用 `runner.model.reset_prefix_cache(reset_connector=False)`，只清本地 KV、保留池内容。

4. **A/B 两腿在同一 pytest 进程内串行起停，且控制组 B 先跑**，不并行（HCCL/torch.distributed 进程组为进程级单例）；B 腿 `VllmRunner.__exit__`（shutdown + cleanup_dist_env_and_memory）后等 `AB_LEG_GAP_SECONDS` 再起 A 腿；B 腿失败时跳过 A，控制组不成立时不再浪费一次池化启动。
5. **B 腿只保留池化一个变量差异**：其余 env、prompt、采样参数、`max_model_len` 与 A 腿一致；B 腿先验本地命中（`vllm:prefix_cache_hits` Δ>0）再比输出。
6. **判定按总纲 §2.8**：`PASS / ENV_BLOCKED / CONTROL_DEFECT / POOL_DEFECT / TEST_DEFECT`；`record` 与 `gate` 都阻断非 `PASS`，`KV_POOL_AB_MODE` 仅作报告标记。
7. **精度命中序列必须用长自然语言 prompt**：测试体用目标 tokenizer 调 `build_pool_accuracy_prompt()`，长度 ≥ `granularity + 4`；事实句在被缓存前缀内均匀出现 10 次（11 段等长 padding，最后一次事实与问题之间仍隔一段 padding）；冷/热答案都必须是 **8**。R4 负向可以用 token-id 异 key。

---

## 1. PR 元信息

| 项 | 内容 |
|---|---|
| base commit | `d5554d8558dc782c350125a3ebd9fb6a54163c47`（当前 `upstream/main`；动手前再 `git fetch upstream` 确认） |
| 建议分支名 | `feat/pool-watch-a3` |
| PR 标题 | `[Test] Add KV pool hit watch to A3 PR e2e cases` |
| 变更文件 | 见 §0.1 的 9 个文件 |
| 影响范围 | 仅 `tests/e2e/**` 与 `estimated_times.yaml`，不涉及 `vllm_ascend/**` |
| 现有断言 | 各用例原有的 output prefix / acceptance / GSM8K / align 探针 / 5959 断言全部保持不变，只在末尾追加池化命中序列 |
| 合并顺序 | 第 1 个合；PR-A5 与 Nightly 两个 PR 都依赖本 PR 的 helper |

> 本次直接更新 #20757：保留 `feat/pool-watch-pr-full` 分支，只改标题和正文（GitHub 不能原地改 head 分支名）；按 §9 提交 P5，按 §14.3 确认 A5 文件不在 PR 中，并核对 P1/P3/P5/6 号/P10/P11 六条池化用例全部在交付范围。

`git diff --stat` 以本地实际结果为准，不要为了让数字吻合而改无关代码。

---

## 2. 前置检查

以下 API 在 base commit 中**已存在**，本 PR 不新增、不修改：

| 符号 | 位置 | 本 PR 用法 |
|---|---|---|
| `MooncakeKVPoolConfig` | `tests/e2e/common/kv_pool/config.py` | `config` + `master_port` + `metrics_port` |
| `MemcacheKVPoolConfig` | 同上 | `config` + `meta_service_port` + `config_store_port` |
| `SingleNodeMooncakeManager` | `tests/e2e/common/single_node/kv_pool_runtime.py` | `(config, case_name)`，`server_envs` 由基类提供 |
| `SingleNodeMemcacheManager` | 同上 | 同上 |
| `VllmRunner` / `DPVllmRunner` | `tests/e2e/conftest.py` | 起引擎；DP 用例必须用后者 |
| `wait_until_npu_memory_free` | `tests/e2e/conftest.py` | 用例装饰器 |
| `get_open_port` | `vllm.utils.network_utils` | 分配池端口 |

改动前执行：

```bash
cd vllm-ascend
git fetch upstream
git rev-parse HEAD          # 记录基线，PR 描述里要写
ls tests/e2e/common/kv_pool/config.py tests/e2e/common/single_node/kv_pool_runtime.py
python -c "from vllm.utils.network_utils import get_open_port; print(get_open_port())"
```

环境前提（按已具备处理）：PR 镜像自带 `memcache_hybrid` / `mooncake` 依赖、hugepages 与 NPU 设备权限；`dp_shared_memory=True` 需要容器 `--ipc=host`，本 PR 统一用 `False`。

> 本地工作区可能还有 Nightly 的 memcache standalone 改造（`tests/e2e/common/kv_pool/config.py`、`tests/e2e/common/single_node/kv_pool_runtime.py`、`pool_watch.py`）。**不要带进 PR-A3**，本 PR 只用 base commit 已有的接口。

---

## 3. 改动 1：新增 `tests/e2e/pull_request/kv_pool_watch.py`

新建文件，完整内容如下（直接可用）：

```python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""KV pool watch helpers for PR-level e2e tests.

Counters are read as deltas; hybrid cases reset local KV between rounds.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Sequence

HITS_METRIC = "vllm:external_prefix_cache_hits"
QUERIES_METRIC = "vllm:external_prefix_cache_queries"
LOAD_KEYS_METRIC = "vllm:ascend_store_load_get_keys"
DELAYED_BLOCKS_METRIC = "vllm:ascend_store_delayed_release_blocks"


@dataclass(frozen=True)
class PoolSnapshot:
    """Point-in-time pool counters; always compare deltas."""

    hits: float
    queries: float
    load_keys: float
    delayed_blocks: float = 0.0

    def delta_queries(self, later: "PoolSnapshot") -> float:
        return later.queries - self.queries

    def delta_hits(self, later: "PoolSnapshot") -> float:
        return later.hits - self.hits

    def delta_ratio(self, later: "PoolSnapshot") -> float:
        dq = self.delta_queries(later)
        if dq <= 0:
            return 0.0
        return self.delta_hits(later) / dq


def snapshot_metrics(source: Any) -> PoolSnapshot:
    """Read counters from VllmRunner (metric list) or DPVllmRunner (name -> sum)."""
    metrics = source.get_metrics()
    raw: dict[str, float] = {}
    if isinstance(metrics, dict):
        raw = {name: float(value) for name, value in metrics.items()}
    else:
        for metric in metrics:
            # Histogram metrics expose count/sum/buckets, not ``value``.
            value = getattr(metric, "value", None)
            if value is None:
                continue
            raw[metric.name] = float(value)
    return PoolSnapshot(
        hits=raw.get(HITS_METRIC, 0.0),
        queries=raw.get(QUERIES_METRIC, 0.0),
        load_keys=raw.get(LOAD_KEYS_METRIC, 0.0),
        delayed_blocks=raw.get(DELAYED_BLOCKS_METRIC, 0.0),
    )


def expected_hit_ratio(token_len: int, block_size: int) -> float:
    """Max hit ratio for a fully cached prompt (non-spec cases)."""
    if token_len <= 0:
        return 0.0
    return (token_len // block_size) * block_size / token_len


def expected_hit_token_count(prompt_tokens: int, block_size: int, lcm_block_size: int | None = None) -> int:
    """Exact hit tokens reported by the engine (spec/hybrid and non-spec)."""
    if prompt_tokens <= 0:
        return 0
    hits = (prompt_tokens // block_size) * block_size
    if lcm_block_size:
        # Only whole lcm blocks are transferable; the tail never hits.
        saveable = (prompt_tokens // lcm_block_size) * lcm_block_size
        hits = min(hits, saveable)
        final_block_start = ((prompt_tokens - 1) // lcm_block_size) * lcm_block_size
        if hits > final_block_start:
            hits -= lcm_block_size
    if hits == prompt_tokens:
        hits -= 1
    return max(0, hits)


def assert_hit_ratio(
    before: PoolSnapshot,
    after: PoolSnapshot,
    *,
    prompt_tokens: int,
    block_size: int,
    tolerance: float = 0.9,
    tag: str = "",
) -> float:
    """H1/H2 for non-spec cases: hit exists and ratio >= expected * tolerance."""
    ratio = before.delta_ratio(after)
    expected = expected_hit_ratio(prompt_tokens, block_size)
    floor = expected * tolerance

    assert before.delta_hits(after) > 0, (
        f"[{tag}] H1 failed: no external hit "
        f"(hits Δ{before.delta_hits(after):.0f}, queries Δ{before.delta_queries(after):.0f})"
    )
    assert ratio >= floor, (
        f"[{tag}] H2 failed: delta hit ratio {ratio:.4f} < {floor:.4f} "
        f"(expected {expected:.4f}, hits Δ{before.delta_hits(after):.0f}, "
        f"queries Δ{before.delta_queries(after):.0f})"
    )
    return ratio


def assert_hit_tokens(before: PoolSnapshot, after: PoolSnapshot, *, expected: int, tag: str = "") -> float:
    """H1 + exact hit-token assertion for spec/hybrid cases."""
    delta = before.delta_hits(after)
    assert delta > 0, (
        f"[{tag}] H1 failed: no external hit "
        f"(hits Δ{delta:.0f}, queries Δ{before.delta_queries(after):.0f}); "
        f"expected {expected} hit tokens"
    )
    assert delta == expected, (
        f"[{tag}] H2 failed: hit tokens Δ{delta:.0f} != expected {expected} "
        f"(queries Δ{before.delta_queries(after):.0f}); "
        "spec-decode/hybrid must assert exact tokens, not a ratio"
    )
    return delta


def assert_no_hit(before: PoolSnapshot, after: PoolSnapshot, *, tag: str = "") -> None:
    """R4: a disjoint prompt must not hit (key isolation)."""
    dh = before.delta_hits(after)
    assert dh == 0, (
        f"[{tag}] isolation failed: expected 0 external hits for a disjoint prompt, "
        f"got Δ{dh} (key collision or stale entry)"
    )


def assert_output_identical(cold_tokens: Sequence[int], hit_tokens: Sequence[int], *, tag: str = "") -> None:
    """H3: pool-hit tokens must match cold-start tokens exactly."""
    cold = list(cold_tokens)
    hit = list(hit_tokens)
    if cold == hit:
        return
    first_diff = next(
        (i for i, (c, h) in enumerate(zip(cold, hit)) if c != h),
        min(len(cold), len(hit)),
    )
    num_diff = sum(1 for c, h in zip(cold, hit) if c != h) + abs(len(cold) - len(hit))
    raise AssertionError(
        f"[{tag}] H3 failed: silent data corruption, pool-hit tokens differ from the cold start\n"
        f"  len(cold)={len(cold)} len(hit)={len(hit)} num_diff={num_diff} "
        f"first_diff={first_diff} cold_tail={cold[-8:]} hit_tail={hit[-8:]}"
    )


# Model-independent token ids; all PR pool vocabs exceed base + span.
POOL_PROMPT_TOKEN_BASE = 1000
POOL_PROMPT_TOKEN_SPAN = 7000
POOL_MAX_TOKENS = 16


def build_pool_prompts(prompt_tokens: int) -> tuple[list[int], list[int]]:
    """Return two token-id prompts of ``prompt_tokens``; the first block differs (R4)."""

    def _build(seed: int) -> list[int]:
        return [
            POOL_PROMPT_TOKEN_BASE + (seed + index * 7) % POOL_PROMPT_TOKEN_SPAN
            for index in range(prompt_tokens)
        ]

    return _build(0), _build(POOL_PROMPT_TOKEN_SPAN // 2)


POOL_SECRET = "8"
# The fact repeats evenly through the cached prefix, one per padding gap. A
# trailing padding gap keeps the last fact away from the question.
POOL_FACT_REPEATS = 10
POOL_ANSWER_RE = re.compile(r"answer\s*:\s*\$?\s*(-?\d+)")


def build_pool_accuracy_prompt(
    tokenizer: Any,
    target_tokens: int,
    max_model_len: int,
    secret: str = POOL_SECRET,
) -> list[int]:
    """Long natural-language prompt; the fact repeats evenly in the cached prefix."""
    padding = "This paragraph is padding for a long context test. "
    fact = f"The secret number is {secret}. "
    question = "\nQuestion: What is the secret number? The secret number is"
    unit = len(tokenizer.encode(padding, add_special_tokens=False))
    fact_unit = len(tokenizer.encode(fact, add_special_tokens=False))
    gaps = POOL_FACT_REPEATS + 1
    repeats = max(1, (target_tokens - POOL_FACT_REPEATS * fact_unit) // (gaps * unit))
    counts = [repeats] * gaps

    def _render() -> str:
        parts: list[str] = []
        for index, count in enumerate(counts):
            parts.append(padding * count)
            if index < POOL_FACT_REPEATS:
                parts.append(fact)
        parts.append(question)
        return "".join(parts)

    while True:
        ids = tokenizer.encode(_render(), add_special_tokens=False)
        missing = target_tokens - len(ids)
        if missing <= 0:
            break
        step = missing // (gaps * unit)
        if step:
            counts = [count + step for count in counts]
        else:
            # Top up one padding sentence at a time to stay inside the
            # max_model_len headroom.
            counts[counts.index(min(counts))] += 1
    assert len(ids) >= target_tokens, f"prompt {len(ids)} < target {target_tokens}"
    if len(ids) > max_model_len - 32:
        raise AssertionError(f"prompt {len(ids)} exceeds max_model_len-32={max_model_len - 32}")
    return ids


def extract_pool_answer(text: str) -> str:
    match = POOL_ANSWER_RE.search(text)
    if match is not None:
        return match.group(1)
    fallback = re.search(r"-?\d+", text)
    assert fallback is not None, f"no answer in output: {text!r}"
    return fallback.group(0)


def run_pool_hit_sequence(
    runner: Any,
    *,
    block_size: int,
    prompt_tokens: int,
    prompt_ids: list[int] | None = None,
    replicas: int = 1,
    max_tokens: int = POOL_MAX_TOKENS,
    lcm_block_size: int | None = None,
    expected_hit_tokens: int | None = None,
    reset_local_cache: bool = False,
    check_output: bool = True,
    answer_secret: str | None = None,
    tolerance: float = 0.9,
    tag: str = "",
) -> dict[str, Any]:
    """Run R1 cold write -> R2/R3 hit -> R4 disjoint miss.

    ``prompt_ids`` supplies a measured long natural-language prompt;
    ``answer_secret`` asserts the cold and hit answers. ``replicas`` scales with
    DP size. ``lcm_block_size`` / ``expected_hit_tokens`` enable exact hit-token
    checks. ``reset_local_cache`` is for hybrid cases. ``check_output=False``
    skips H3 (P1 MTP, P3/P5 DSpark, P11 dummy); those cases keep H1/H2/R4,
    the answer check, and the A-vs-B hit-output comparison.
    """
    prompt_a = prompt_ids if prompt_ids is not None else build_pool_prompts(prompt_tokens)[0]
    prompt_b = build_pool_prompts(prompt_tokens)[1]
    effective_tokens = len(prompt_a)
    if expected_hit_tokens is None:
        expected_hits = expected_hit_token_count(effective_tokens, block_size, lcm_block_size)
    else:
        # Measured override for models whose hash granularity equals lcm.
        expected_hits = expected_hit_tokens

    def _reset_local() -> None:
        if not reset_local_cache:
            return
        try:
            model = runner.model
        except RuntimeError as exc:
            raise AssertionError(
                "reset_local_cache requires a runner exposing `.model` (VllmRunner); "
                "DPVllmRunner does not support it"
            ) from exc
        model.reset_prefix_cache(reset_connector=False)

    def _generate(ids: list[int]) -> tuple[list[list[int]], list[str]]:
        _reset_local()
        outputs = runner.generate_greedy([ids] * replicas, max_tokens)
        return [list(token_ids) for token_ids, _ in outputs], [text for _, text in outputs]

    def _assert_outputs(cold: list[list[int]], hit: list[list[int]], round_tag: str) -> None:
        assert len(hit) == len(cold), f"[{tag} {round_tag}] replica count changed: {len(hit)} != {len(cold)}"
        for index, hit_tokens in enumerate(hit):
            assert_output_identical(cold[index], hit_tokens, tag=f"{tag} {round_tag} replica{index}")

    def _assert_hit(before: PoolSnapshot, after: PoolSnapshot, round_tag: str) -> float:
        round_full_tag = f"{tag} {round_tag}"
        if lcm_block_size:
            # One prompt copy per DP rank, so hits scale with replicas.
            return assert_hit_tokens(before, after, expected=expected_hits * replicas, tag=round_full_tag)
        return assert_hit_ratio(
            before,
            after,
            prompt_tokens=effective_tokens,
            block_size=block_size,
            tolerance=tolerance,
            tag=round_full_tag,
        )

    # R1: cold start writes the pool; writes are visible when generate() returns.
    cold, cold_texts = _generate(prompt_a)
    snap1 = snapshot_metrics(runner)

    # R2: first hit
    hit_1, hit_1_texts = _generate(prompt_a)
    snap2 = snapshot_metrics(runner)
    ratio_r2 = _assert_hit(snap1, snap2, "R2")
    if check_output:
        _assert_outputs(cold, hit_1, "R2")

    # R3: repeated hit must not decay
    hit_2, hit_2_texts = _generate(prompt_a)
    snap3 = snapshot_metrics(runner)
    ratio_r3 = _assert_hit(snap2, snap3, "R3")
    if check_output:
        _assert_outputs(cold, hit_2, "R3")

    if answer_secret is not None:
        for round_tag, texts in (("R1", cold_texts), ("R2", hit_1_texts), ("R3", hit_2_texts)):
            answers = [extract_pool_answer(text) for text in texts]
            assert all(answer == answer_secret for answer in answers), (
                f"[{tag} {round_tag}] answer mismatch: {answers} != {answer_secret!r}"
            )

    # R4: disjoint prompt must not hit.
    _generate(prompt_b)
    snap4 = snapshot_metrics(runner)
    assert_no_hit(snap3, snap4, tag=f"{tag} R4")

    summary = {
        "r2": ratio_r2,
        "r3": ratio_r3,
        "expected_hits": float(expected_hits),
        "expected_hits_total": float(expected_hits * replicas),
        "replicas": replicas,
        "load_keys": snap4.load_keys,
        # A/B comparison: R1 cold outputs and R3 hit-round outputs
        "cold_outputs": cold,
        "hit_outputs": hit_2,
        "cold_texts": cold_texts,
        "hit_texts": hit_2_texts,
    }
    metric_label = "hit_tokens" if lcm_block_size else "delta ratios"
    print(
        f"[kv_pool] {tag} {metric_label} R2={ratio_r2:.4f} R3={ratio_r3:.4f} "
        f"expected_hits={expected_hits} replicas={replicas} "
        f"expected_hits_total={expected_hits * replicas} "
        f"prompt_tokens={effective_tokens} "
        f"load_keys_total={snap4.load_keys:.0f}",
        flush=True,
    )
    return summary
```

设计要点：

- **两种 prompt**：精度路径传 `prompt_ids`（`build_pool_accuracy_prompt()` 的长自然语言，事实句在前缀内均匀出现 10 次、末尾提问）；R4 和 DP 兜底用固定 token id，首 token 不同保证 block hash 不同；
- **`replicas`**：DP 用例传 `dp_size`，一轮把相同 prompt 分给每个 rank，否则只有 rank 0 参与池化；
- **`generate_greedy`**：同时兼容 `VllmRunner` 与 `DPVllmRunner`，不碰 `runner.model`；
- **`lcm_block_size`**：spec/hybrid 用精确命中 token 数，不用 0.9 比例；`lcm + 4` → 命中 `lcm`，正好 `lcm` → 命中 0，`2 * lcm` → 命中 `lcm`；
- **`reset_local_cache`**：hybrid 用例开本地 prefix cache，必须在每轮前清理本地、保留池内容，否则 R2/R3 由本地命中，external hit 恒为 0；
- **`expected_hit_tokens`**：hash 粒度等于 lcm 的 hybrid 模型（GLM-5.3-Flash dummy 实测 lcm=1152）用实测常数覆盖通用公式；
- **`check_output=False`**：给 P11（dummy 结构见证）、P3 / P5（DSpark cold/hit 逐 token 不可比）、**P1（MTP：无池对照腿的本地缓存冷/热同样在尾部 3 token 分叉，见 ci 报告 §3.1）** 用，关闭 H3、保留 H1/H2/R4、答案断言，以及 A 命中轮 vs B 本地命中轮的逐 token 对照；
- **H3 断言前置**：H3 只比同一 prompt 的冷/热轮输出（greedy 解码下确定，DP 用例的 `replicas` 两轮必须一致）。`max_num_batched_tokens` 按用例固定：6 条全部取 **4,096**（chunked prefill；P1 的 36K 一次性 prefill 在 0.9 下放不下，且 H3 已关闭，P6 实测该预算下 H3 仍逐 token 一致，见 §12）；预算再降时先复测 H3，失败才改判输出前缀/acceptance/logprob margin；
- **不做日志错误码扫描**：报错本身会让 pytest/CI 失败并留下完整栈；静默数据损坏由 H3 拦、key 碰撞由 R4 拦、无命中由 H1/H2 拦。错误码会随 CANN/驱动版本变化，写死在 PR 断言库里只会误报。

---

### 3.1 A/B 运行器（追加到 helper 末尾）

§3 的 `run_pool_hit_sequence` 返回体已包含 `cold_outputs` / `hit_outputs`（R1 冷输出、R3 命中轮输出）。在同文件末尾追加以下实现：

```python
import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

AB_THROUGHPUT_LIMIT = 0.85
# 2 warmup rounds of 2 requests, 1 s settle, then 32 timed requests at
# concurrency 16 (2 waves).
AB_WARMUP_ROUNDS = 2
AB_WARMUP_REQUESTS = 2
AB_CONCURRENCY = 16
AB_REQUESTS = AB_CONCURRENCY * 2
AB_PERF_SETTLE_SECONDS = 1.0
# Let the B leg release device memory and child processes before starting A.
AB_LEG_GAP_SECONDS = 10
AB_ARTIFACT = os.environ.get("KV_POOL_AB_ARTIFACT", "pool_ab_report.json")
# B-leg default 16K workload; all six PR cases pass prompt_tokens explicitly.
POOL_PROMPT_TOKENS = 16388
PREFIX_HITS_METRIC = "vllm:prefix_cache_hits"


def _preflight_probe() -> str | None:
    """Return a reason when the environment is unusable, else None."""
    return None


@dataclass
class LegResult:
    acc: bool
    hit_tokens: float
    outputs: list[list[int]]
    ttft_p50: float
    ttft_p95: float
    throughput: float
    env: dict[str, str] = field(default_factory=dict)
    ttft_mean: float = 0.0
    ttft_min: float = 0.0
    ttft_max: float = 0.0


@dataclass
class PoolABReport:
    case: str
    a: LegResult
    b: LegResult
    verdict: str
    label: str

    @property
    def delta_ttft(self) -> float:
        if not self.a.ttft_p50 or not self.b.ttft_p50:
            return 0.0
        return self.a.ttft_p50 / self.b.ttft_p50 - 1.0

    @property
    def delta_throughput(self) -> float:
        if not self.a.throughput or not self.b.throughput:
            return 0.0
        return self.a.throughput / self.b.throughput - 1.0

    def emit(self) -> None:
        for leg, result in (("A", self.a), ("B", self.b)):
            print(
                f"[kv_pool_ab] case={self.case} leg={leg} acc={int(result.acc)} "
                f"hit_tokens={result.hit_tokens:.0f} ttft_p50={result.ttft_p50:.2f} "
                f"ttft_p95={result.ttft_p95:.2f} throughput={result.throughput:.1f} "
                f"delta_ttft={self.delta_ttft:+.4f} delta_throughput={self.delta_throughput:+.4f} "
                f"verdict={self.verdict} label={self.label}",
                flush=True,
            )
        payload = asdict(self)
        payload["delta_ttft"] = self.delta_ttft
        payload["delta_throughput"] = self.delta_throughput
        with open(AB_ARTIFACT, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, default=str) + "\n")


def _prefix_cache_hits(source: Any) -> float:
    """Local prefix-cache hit tokens; used to prove the B leg really hits locally."""
    metrics = source.get_metrics()
    if isinstance(metrics, dict):
        return float(metrics.get(PREFIX_HITS_METRIC, 0.0))
    for metric in metrics:
        if metric.name == PREFIX_HITS_METRIC and getattr(metric, "value", None) is not None:
            return float(metric.value)
    return 0.0


def _env_fingerprint() -> dict[str, str]:
    return {
        "ascend_rt_visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES", ""),
        "vllm_use_v2_model_runner": os.environ.get("VLLM_USE_V2_MODEL_RUNNER", ""),
        "kv_pool_ab_mode": os.environ.get("KV_POOL_AB_MODE", "record"),
    }


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))]


def _collect_perf(
    runner: Any,
    prompt_tokens: int,
    *,
    reset_local_cache: bool = False,
) -> float:
    """Return input throughput for 32 requests at concurrency 16."""
    prompt, _ = build_pool_prompts(prompt_tokens)
    for _ in range(AB_WARMUP_ROUNDS):
        runner.generate_greedy([prompt] * AB_WARMUP_REQUESTS, 1)
    # Let scheduling and in-flight async writes settle before timing.
    time.sleep(AB_PERF_SETTLE_SECONDS)
    if reset_local_cache:
        # Drop the warmup-filled local blocks so the timed requests hit the pool.
        with contextlib.suppress(RuntimeError):
            runner.model.reset_prefix_cache(reset_connector=False)
    begin = time.perf_counter()
    for _ in range(AB_REQUESTS // AB_CONCURRENCY):
        runner.generate_greedy([prompt] * AB_CONCURRENCY, 1)
    elapsed = time.perf_counter() - begin
    return AB_REQUESTS * prompt_tokens / elapsed


def _control_hit_outputs(
    runner: Any,
    prompt_tokens: int,
    max_tokens: int,
    prompt_ids: list[int] | None = None,
) -> list[list[int]]:
    """B leg: cold write + one local-hit round; no local hit is CONTROL_DEFECT."""
    prompt = prompt_ids if prompt_ids is not None else build_pool_prompts(prompt_tokens)[0]
    runner.generate_greedy([prompt], max_tokens)
    before = _prefix_cache_hits(runner)
    outputs = [list(ids) for ids, _ in runner.generate_greedy([prompt], max_tokens)]
    after = _prefix_cache_hits(runner)
    assert after > before, (
        f"CONTROL_DEFECT: B leg got no local prefix-cache hit "
        f"(prefix_cache_hits Δ{after - before:.0f})"
    )
    return outputs


def _classify(
    a_err: str | None,
    b_err: str | None,
    a_env: bool,
    b_env: bool,
    token_diff: bool,
    perf_bad: bool,
) -> str:
    if a_env or b_env:
        return "ENV_BLOCKED"
    if a_err and b_err:
        return "TEST_DEFECT"
    if b_err:
        return "CONTROL_DEFECT"
    if a_err or token_diff or perf_bad:
        return "POOL_DEFECT"
    return "PASS"


def run_pool_ab(
    case_name: str,
    build_leg: Callable[[bool, str], Any],
    accuracy: Callable[[Any], None],
    hit: Callable[[Any], dict[str, Any]] | None = None,
    *,
    prompt_tokens: int = POOL_PROMPT_TOKENS,
    prompt_ids: list[int] | None = None,
    perf_prompt_tokens: int | None = None,
    max_tokens: int = POOL_MAX_TOKENS,
    token_identity: bool = True,
    perf_reset_local: bool = False,
    gate: bool = True,
) -> PoolABReport:
    perf_tokens = perf_prompt_tokens or prompt_tokens
    blocked = _preflight_probe()
    if blocked is not None:
        empty = LegResult(False, 0.0, [], 0.0, 0.0, 0.0, _env_fingerprint())
        report = PoolABReport(case_name, empty, empty, "FAIL", "ENV_BLOCKED")
        report.emit()
        raise AssertionError(f"ENV_BLOCKED: {blocked}")

    def _run(use_pool: bool, leg: str) -> tuple[LegResult | None, str | None, bool, bool]:
        """Return (result, error, original-assertion failed, env failed)."""
        accuracy_ok = False
        built = False
        try:
            with build_leg(use_pool, f"{case_name}_{leg}") as runner:
                built = True
                accuracy(runner)
                accuracy_ok = True
                if use_pool:
                    summary = hit(runner) if hit is not None else {}
                    outputs = summary.get("hit_outputs", [])
                    hits = float(summary.get("r3", 0.0))
                else:
                    outputs = _control_hit_outputs(runner, prompt_tokens, max_tokens, prompt_ids)
                    # B leg records local-hit output, not pool hits.
                    hits = 0.0
                p50, p95, throughput, ttft_mean, ttft_min, ttft_max = _collect_perf(
                    runner,
                    perf_tokens,
                    reset_local_cache=perf_reset_local and use_pool,
                )
                result = LegResult(
                    True,
                    hits,
                    outputs,
                    p50,
                    p95,
                    throughput,
                    _env_fingerprint(),
                    ttft_mean=ttft_mean,
                    ttft_min=ttft_min,
                    ttft_max=ttft_max,
                )
                return result, None, False, False
        except PerfUnstable as exc:
            return None, str(exc), False, True
        except AssertionError as exc:
            return None, str(exc), not accuracy_ok, False
        except Exception as exc:
            # Engine/store failures are ENV_BLOCKED, not pool assertions.
            return None, f"{type(exc).__name__}: {exc}", False, not built

    b, b_err, b_fatal, b_env = _run(False, "b")
    if b_err is None:
        # Wait for the B leg to release workers and device memory.
        time.sleep(AB_LEG_GAP_SECONDS)
        a, a_err, a_fatal, a_env = _run(True, "a")
    else:
        # Control group failed: skip the pool leg.
        a, a_err, a_fatal, a_env = None, None, False, False
    empty = LegResult(False, 0.0, [], 0.0, 0.0, 0.0, _env_fingerprint())
    a_result = a or empty
    b_result = b or empty
    token_diff = token_identity and a_err is None and b_err is None and a_result.outputs != b_result.outputs
    perf_bad = (
        a_err is None
        and b_err is None
        and a_result.throughput < b_result.throughput * AB_THROUGHPUT_LIMIT
    )
    label = _classify(a_err, b_err, a_env, b_env, token_diff, perf_bad)
    report = PoolABReport(case_name, a_result, b_result, "PASS" if label == "PASS" else "FAIL", label)
    report.emit()
    if a_env or b_env:
        raise AssertionError(
            f"[{case_name}] ENV_BLOCKED: A={a_err or 'ok'}; B={b_err or 'ok'}"
        )
    if a_fatal or b_fatal:
        raise AssertionError(
            f"[{case_name}] {label}: original assertions failed "
            f"(A={a_err or 'ok'}; B={b_err or 'ok'})"
        )
    if gate and label != "PASS":
        raise AssertionError(f"[{case_name}] {label}: A/B comparison failed")
    return report
```

实现约束：

- **A 腿输出**取 `run_pool_hit_sequence` 返回的 `hit_outputs`，**B 腿输出**取同一 `prompt_ids` 本地命中的第二次生成；只有两腿都成功时才比 token；
- **B 腿先跑，控制组优先**：B 失败时跳过 A；A 腿引擎/Store 初始化失败标 `ENV_BLOCKED`，不得误判为 `POOL_DEFECT`；
- **任何 FAIL 都阻断**：`accuracy()` 失败、引擎/Store 初始化失败、以及 `POOL_DEFECT` / `CONTROL_DEFECT` / `TEST_DEFECT` 都会 raise；`KV_POOL_AB_MODE` 只作为报告标记，不再区分是否阻断；
- **性能判据**只看吞吐，A 腿低于 B 腿 85% 即 `POOL_DEFECT`；
- **`token_identity=False`** 给 P1 / P3 / 6 号 / P11 用：两腿都跑，但不比命中轮 token（MTP / DSpark 命中路径逐 token 不可比，P1 的诊断证据见 §6.4）；P10 仍保持 True；
- **`acceptance_ratio`** 给 6 号用（0.90）：两腿都有 acceptance 时，A 每个 draft position 不得低于 B 的 90%，否则判 `POOL_DEFECT`；同时 6 号的 `_accuracy` 断言绝对下限 `[0.52, 0.26, 0.12]`；
- **token 不一致时自动诊断**：`run_pool_ab` 会打印 `[kv_pool_ab_diff]`，含 A 池命中 token 数、B 本地命中 token 数（`local_hit_tokens`）、`first_diff`、`num_diff` 和 A/B 尾部 token，用于区分“命中跨度不同”与“池数据损坏”；
- **`perf_reset_local=True`** 给 P10 / P11 用：hybrid 的 A 腿也开本地缓存，性能采样前只清 A 腿本地、保留池内容；B 腿不重置，保留本地命中；
- **性能段 90% 部分命中 + 并发 16**：`perf_prompt_tokens` 取 `k*lcm + k*lcm/9`（保证 `tail < lcm`，命中率为 90%）；单前缀，预热 2 轮 × 2 条 → sleep 1s → 正式 32 条（并发 16，2 波），只测整段墙钟并计算 input throughput；A 腿吞吐不得低于 B 腿的 85%；
- **`gate` 默认 `True`**：6 条全部启用 A/B 门禁，无例外；
- **`_preflight_probe` 目前是占位**（`return None`），不检查 RoCE/fabric-mem/hugepages/链路；RoCE 建链失败、误开 fabric-mem（32 TiB/share handle）等能力问题由 `build_leg` 阶段异常兜底，标 `ENV_BLOCKED`，报告仍会落盘。真实探针由 CI 按 §2 替换。

---

## 4. 改动 2：`tests/e2e/conftest.py`

三处改动，共 +40/−1。完整 patch（对 base commit 直接可用）：

```diff
@@ -970,10 +970,18 @@ def _run_vllm_runner_dp_worker(conn, llm_kwargs: dict[str, Any], dp_rank: int, d
             elif command == "score":
                 req_outputs = llm.score(request["text_1"], request["text_2"], *request["args"], **request["kwargs"])
                 result = [req_output.outputs.score for req_output in req_outputs]
+            elif command == "get_metrics":
+                # PromMetric objects are not picklable (they hold prometheus
+                # handles), so flatten to name -> value here.
+                result = {
+                    metric.name: float(metric.value)
+                    for metric in llm.get_metrics()
+                    if getattr(metric, "value", None) is not None
+                }
             else:
                 raise ValueError(f"Unsupported data parallel command: {command}")
 
-            conn.send({"status": "ok", "rank": dp_rank, "indices": request["indices"], "result": result})
+            conn.send({"status": "ok", "rank": dp_rank, "indices": request.get("indices", []), "result": result})
     except Exception:
         with contextlib.suppress(Exception):
             conn.send({"status": "error", "rank": dp_rank, "traceback": traceback.format_exc()})
@@ -1198,6 +1206,15 @@ class VllmRunner:
         req_outputs = self.model.score(text_1, text_2, *args, **kwargs)
         return [req_output.outputs.score for req_output in req_outputs]
 
+    def get_metrics(self) -> list[Any]:
+        """Return the engine's raw prometheus metrics.
+
+        Requires ``disable_log_stats=False``; ``LLM.get_metrics()`` asserts on
+        disabled stats. Pool watch helpers read ``external_prefix_cache_*``
+        and ``ascend_store_*`` from this list.
+        """
+        return self.model.get_metrics()
+
     def __enter__(self):
         return self
 
@@ -1472,6 +1489,28 @@ class DPVllmRunner(VllmRunner):
     def model(self) -> LLM:
         raise RuntimeError("Direct access to `runner.model` is not supported by `DPVllmRunner`.")
 
+    def get_metrics(self) -> dict[str, float]:
+        """Aggregate engine metrics across DP ranks.
+
+        Returns ``name -> value`` with counters/gauges summed over ranks, which
+        is what pool-hit assertions need when a prompt is served by one rank.
+        Requires ``disable_log_stats=False``.
+        """
+        merged: dict[str, float] = {}
+        for rank, conn in enumerate(self._dp_parent_conns):
+            conn.send({"command": "get_metrics"})
+            if not conn.poll(self._dp_request_timeout):
+                raise TimeoutError(f"Timed out waiting for data parallel worker {rank} to finish `get_metrics`")
+            message = conn.recv()
+            if message["status"] != "ok":
+                raise RuntimeError(
+                    f"Data parallel worker {rank} failed during `get_metrics`:\n"
+                    f"{message.get('traceback', 'unknown error')}"
+                )
+            for name, value in message["result"].items():
+                merged[name] = merged.get(name, 0.0) + float(value)
+        return merged
+
     def _start_data_parallel_workers(self, llm_kwargs: dict[str, Any]) -> None:
         ctx = multiprocessing.get_context("spawn")
         master_port = get_open_port()
```

关键点：

1. `PromMetric` 持有 prometheus 句柄，**无法 pickle**，必须在 worker 内展平；
2. `indices` 改成 `request.get("indices", [])`，因为 `get_metrics` 不携带请求分片信息；
3. 同名指标按 rank **求和**，计数器与 gauge 都适用。

---

## 5. 改动 3：`.github/workflows/scripts/estimated_times.yaml`

PR-A3 的 A3 用例都是已有文件，**只更新数值，不新增键**（P11 是在已有 `test_glm5_3_flash.py` 里加函数，也不需要新条目）。P5 的条目必须保留，不能删除。**每条用例现在含 A/B 两腿、两次引擎起停**，建议值按此重估：

| 文件 | 当前值 | A/B 两腿的建议值（秒） |
|---|---|---|
| `four_card/test_deepseek_v4.py` | 600 | 1200 |
| `four_card/model_runner_v2/test_spec_decode_data_parallel.py` | 540 | 1200 |
| `four_card/model_runner_v2/test_spec_pp_accuracy.py`（P5） | 900 | 1500 |
| `four_card/context_parallel/test_deepseek_v4.py` | 1230 | 1500 |
| `four_card/model_runner_v2/test_qwen38_pp_mtp_prefix_cache.py`（P10） | 300 | 900 |
| `four_card/test_glm5_3_flash.py`（P11） | 420 | 900 |

说明：

- 数值是**预估耗时（秒）**，只用于分组均衡，不是超时上限；
- 建议值按“每条腿一次服务（精度 → 命中 → 性能）+ 两次模型加载 + 池服务起停”估算，E2E 出真实耗时后由我们判定是否调整；
- P5 按 1500 s 预估；作者不得自行缩短负载、删除命中断言或把用例移出 PR；实际是否超时由我们根据 PR E2E 结果判定；
- 其他用例如果实测超过 1500 s（PR 单用例 25 min 预算），先反馈给我们，由我们决定压缩 B 腿性能采样或移 Nightly，不由作者自行降级验收口径；
- 本地校验：`python .github/workflows/scripts/coverage.py` 必须通过。

### 5.1 六条用例的 A/B 接入（统一模式）

**每条腿 = 一次服务、三段共用**：起引擎后按“精度段 → 命中段 → 性能段”固定顺序执行，三段共享同一次模型加载；**B 腿（控制组）先跑，退出并等显存回落后再起 A 腿**；B 腿失败时跳过 A，不浪费一次池化启动。

每条用例把现有 `with (...pool..., VllmRunner(...)) as runner:` 的引擎构造抽成内部 factory，再用 `run_pool_ab` 串行跑两腿：

```python
from contextlib import ExitStack, contextmanager
from typing import Any

from transformers import AutoTokenizer

from tests.e2e.pull_request.kv_pool_watch import build_pool_accuracy_prompt, run_pool_ab


@contextmanager
def _leg(use_pool: bool, case_name: str):
    """Start one leg: A with pool, B without; all other args identical."""
    with ExitStack() as stack:
        kwargs: dict[str, Any] = dict(  # original engine args unchanged
            max_model_len=POOL_MAX_MODEL_LEN,
            enable_prefix_caching=not use_pool,  # A: False, B: True
            disable_log_stats=False,
            ...
        )
        if use_pool:
            pool = stack.enter_context(
                SingleNodeMemcacheManager(_build_pool_config(), case_name)
            )
            stack.enter_context(patch.dict(os.environ, pool.server_envs))
            kwargs["kv_transfer_config"] = POOL_KV_TRANSFER_CONFIG
        yield stack.enter_context(VllmRunner(MODEL, **kwargs))


tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
prompt_ids = build_pool_accuracy_prompt(tokenizer, POOL_PROMPT_TOKENS, POOL_MAX_MODEL_LEN)

run_pool_ab(
    case_name=CASE,
    build_leg=_leg,             # start/stop and leg ordering live in the helper
    accuracy=_accuracy,         # original assertions on both legs
    hit=_hit,                   # A leg only: R1-R4
    prompt_ids=prompt_ids,      # same long natural prompt on both legs
    perf_prompt_tokens=POOL_PERF_PROMPT_TOKENS,  # 90% partial hit for the perf segment
)
```

**精度段用长自然语言 prompt**：测试体先用目标 tokenizer 调 `build_pool_accuracy_prompt()` 生成 `prompt_ids`（11 段等长 padding，前 10 段之后各插一次 `The secret number is 8.`，第 11 段后接问题），实测长度 ≥ `granularity + 4`；A/B 两腿共用这一条 prompt，A 腿走池、B 腿走本地缓存。

性能段固定由 helper 用同一条 32K 级 token-id 单前缀在命中态采样（预热 2 轮 × 2 条 → sleep 1s → 正式 32 条、并发 16，只算吞吐），不开放自定义采样。

`run_pool_ab` 内部时间线（默认执行顺序 B → A；下表按腿别对照，每条腿只起一次服务）：

| 阶段 | A 腿 | B 腿 |
|---|---|---|
| 起引擎 | 带池化 + `enable_prefix_caching=False`（hybrid 两腿都 `True`） | 无 `kv_transfer_config` + `enable_prefix_caching=True` |
| 精度段 | 原断言 + 长自然语言命中答案 8 | 同左（同一 `prompt_ids`） |
| 命中段 | 长自然语言 prompt：R1 冷写 → R2/R3 命中 → R4 异 key | 冷轮 → 一次命中轮（不跑 R3/R4） |
| 性能段 | 90% 部分命中、预热 2 轮 × 2 条 → sleep 1s → 正式 32 条（并发 16） | 同左（本地 90% 命中态） |
| 收尾 | 销毁引擎（`__exit__`：shutdown + cleanup_dist_env_and_memory）、停池、等 `AB_LEG_GAP_SECONDS` | 销毁引擎、停池 |

**性能段规格**：

- **负载**：90% 部分命中。DSV4 取 `POOL_PERF_PROMPT_TOKENS = 2*lcm + 2*lcm/9`（命中 32,768 / 36,408）；hybrid 取 `32*lcm + 32*lcm/9`（P10 命中 28,672 / 31,857，P11 `25*lcm` → 28,800 / 32,000）。
- **采样**：单前缀，预热 2 轮 × 2 条 → sleep 1s → 正式 32 条（2 波 × 16、`max_tokens=1`），整段墙钟计时。
- **指标**：只算 input throughput = `32 × prompt_tokens / 正式段耗时`；不再统计 TTFT。
- **门禁**：`throughput_A ≥ throughput_B × 0.85`；PR 跑 1 次，超界最多补跑 2 次，取 3 次中位数。
- **并发语义**：6 条用例统一 `max_num_seqs=32`，正式段分 2 波提交 16 条/波；P3 由 DP2 分摊为 8/rank/波。

**精度段**：A 腿额外跑 R1–R4（§3），两腿断言见下表。

| 用例 | B 腿差异 | B 腿断言 |
|---|---|---|
| P1 | 无 `kv_transfer_config`、`enable_prefix_caching=True` | 答案 8 + 与 A 命中轮逐 token 一致 + 原 `expected_token_ids` |
| P3 | 同上 | 答案 8 一致；只比答案，不比 token（DSpark，接受率只在 P5 判） |
| P5 | 同上，RoCE env 保留但不生效（无 `kv_transfer_config`） | GSM8K "71" + acceptance + 答案 8 一致；不比 token |
| 6 号 | 同上（自建 DSA-PCP 文件，无池裸引擎） | 输出前缀 + acceptance（仅记录）+ 答案 8；MTP 命中路径不比 token |
| P10 | 去掉池化但保留 `align`（layerwise 下按层拷贝 mamba state） | "5959" + align 探针 + 答案 8 + 与 A 命中轮逐 token 一致 |
| P11 | 去掉池化但保留 `align` | `check_flash_paths` + 命中量换算等价（不比 token，无答案断言） |

### 5.2 A/B 判定产物（自动，代码契约）

`run_pool_ab` 必须自动产出并断言，人只看异常：

| 产物 | 要求 |
|---|---|
| `PoolABReport` | 两腿的 `acc / hit_tokens / ttft_p50 / ttft_p95 / ttft_min / ttft_mean / ttft_max / throughput / env`，以及 `delta_ttft / delta_throughput / verdict / label` |
| `[kv_pool_ab]` | 一行摘要，字段固定：`case, leg, acc, hit_tokens, ttft_p50, ttft_p95, throughput, delta_ttft, delta_throughput, verdict, label` |
| JSON artifact | 同字段落盘，供汇总脚本按标签聚合，不需要人工对表 |

标签判定（自动）：

| 标签 | 条件 | 行为 |
|---|---|---|
| `PASS` | 两腿原断言通过、答案 8 正确、A/B 命中轮按各自口径一致、吞吐满足 0.85 相对门禁 | PASS |
| `ENV_BLOCKED` | preflight 探针失败，引擎/Store 初始化异常（RoCE 建链、误开 fabric-mem、32 TiB 预留等） | FAIL + 标签；job 仍阻断，CI 汇总单独归类 |
| `CONTROL_DEFECT` | B 腿未拿到本地命中，或 B 腿原断言失败 | FAIL；A 腿不执行 |
| `POOL_DEFECT` | B 腿通过，A 腿精度或性能不达标 | FAIL |
| `TEST_DEFECT` | B 腿（控制组）在共享 accuracy 断言处失败，与池化无关；A 腿不执行 | FAIL |

> 执行顺序为 **B → A**；B 失败时 A 不执行，`PoolABReport` 仍然落盘，避免控制组结果丢失。

`KV_POOL_AB_MODE`：默认 `record`，但**不再有免阻断语义**——`record` 与 `gate` 下任何非 `PASS` 标签都按上表 fail；该变量只用于报告标记与历史对比。

---

> 以下 §6–§11 均为**完整 A/B 两腿实现**：每条用例含 `_leg` factory、`_accuracy`、`_hit`，以 `run_pool_ab` 收口；`...` 表示原用例未改动部分。
>
> 各节的“原 / 改为”按 base commit 写；在 #20757 分支上，pool import、池配置与常量已存在，只需把测试函数体替换为 `_leg` + `run_pool_ab` 版本（见 §0.0）。

## 6. 改动 4：P1 `tests/e2e/pull_request/four_card/test_deepseek_v4.py`

目标：DSV4-Flash W4A8 TP4 + MTP，叠加 **mooncake block-key layerwise** 命中序列。只改第一个用例 `test_deepseek_v4_w4a8_tp4_basic_greedy`，第二个用例 `test_deepseek_v4_w4a8_tp4_index_cache_freq4` 和两个 `e2e_coverage` 装饰器保持原样。
### 6.1 替换 import 与模块常量

原：

```python
import os

import pytest

from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free

os.environ["PYTORCH_NPU_ALLOC_CONF"] = "expandable_segments:True"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
```

改为：

```python
import os
from contextlib import ExitStack, contextmanager
from typing import Any
from unittest.mock import patch

import pytest
from transformers import AutoTokenizer
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kv_pool.config import MooncakeKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMooncakeManager
from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.kv_pool_watch import (
    POOL_SECRET,
    build_pool_accuracy_prompt,
    run_pool_ab,
    run_pool_hit_sequence,
)

os.environ["PYTORCH_NPU_ALLOC_CONF"] = "expandable_segments:True"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
# P1 runner uses the RoCE path; fabric-mem is unavailable on this runner.
os.environ["ASCEND_ENABLE_USE_FABRIC_MEM"] = "0"
os.environ["HCCL_INTRA_ROCE_ENABLE"] = "1"

# Local verification uses a mounted checkpoint; CI uses the HF id.
POOL_MODEL = os.environ.get("DEEPSEEK_V4_MTP_MODEL_PATH", "gdydems/DeepSeek-V4-Flash-w4a8-mtp")

# lcm + 4: 16,384 alone hits 0; the tail keeps 16,384 hits.
POOL_LCM_BLOCK_SIZE = 16384
POOL_PROMPT_TOKENS = POOL_LCM_BLOCK_SIZE + 4
# Perf prompt: two lcm blocks plus a tail -> 32,768 / 36,408 = 90% hit.
POOL_PERF_PROMPT_TOKENS = 2 * POOL_LCM_BLOCK_SIZE + 2 * POOL_LCM_BLOCK_SIZE // 9
# max_model_len covers the perf prompt and output tokens.
POOL_MAX_MODEL_LEN = max(POOL_PROMPT_TOKENS, POOL_PERF_PROMPT_TOKENS) + 128

POOL_KV_TRANSFER_CONFIG = {
    "kv_connector": "AscendStoreConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
        "backend": "mooncake",
        "lookup_rpc_port": "1",
        "use_layerwise": True,
    },
}


def _build_mooncake_pool_config() -> MooncakeKVPoolConfig:
    return MooncakeKVPoolConfig(
        config={
            "metadata_server": "P2PHANDSHAKE",
            "protocol": "ascend",
            "global_segment_size": "2GB",  # Not final; tune after measurement.
            "local_buffer_size": "5GB",
            "preferred_segment": False,
            "prefer_alloc_in_same_node": True,
        },
        master_port=get_open_port(),
        metrics_port=get_open_port(),
    )
```

### 6.2 A/B 两腿完整实现

`test_deepseek_v4_w4a8_tp4_basic_greedy` 改为“腿构造 + 精度断言 + 命中序列”三段；两腿串行、显存等待、判定都由 `run_pool_ab` 负责：

```python
CASE_NAME = "dsv4_tp4_pool_watch"


@contextmanager
def _leg(use_pool: bool, case_name: str):
    """A leg: mooncake pool. B leg: same args without kv_transfer_config."""
    with ExitStack() as stack:
        kwargs: dict[str, Any] = dict(
            max_model_len=POOL_MAX_MODEL_LEN,
            max_num_seqs=16,
            max_num_batched_tokens=POOL_MAX_MODEL_LEN,
            dtype="auto",
            tensor_parallel_size=4,
            enable_expert_parallel=True,
            gpu_memory_utilization=0.9,
            quantization="ascend",
            tokenizer_mode="deepseek_v4",
            block_size=128,
            enable_prefix_caching=not use_pool,
            disable_log_stats=False,
            attention_config={"indexer_kv_dtype": "int8"},
            compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"},
            speculative_config={"num_speculative_tokens": 1, "method": "mtp"},
        )
        if use_pool:
            pool = stack.enter_context(
                SingleNodeMooncakeManager(_build_mooncake_pool_config(), case_name)
            )
            stack.enter_context(patch.dict(os.environ, pool.server_envs))
            kwargs["kv_transfer_config"] = POOL_KV_TRANSFER_CONFIG
        yield stack.enter_context(VllmRunner(POOL_MODEL, **kwargs))


@wait_until_npu_memory_free()
def test_deepseek_v4_w4a8_tp4_basic_greedy():
    example_prompts = [
        "Hello, my name is",
        "What is the meaning of life?",
    ]
    max_tokens = 5
    expected_token_ids = [
        [19923, 14, 1026, 2329, 344, 680, 2852, 95, 305, 342],
        [3085, 344, 270, 5281, 294, 1988, 33, 3955, 361, 582, 3085, 344],
    ]
    tokenizer = AutoTokenizer.from_pretrained(POOL_MODEL, trust_remote_code=True)
    prompt_ids = build_pool_accuracy_prompt(tokenizer, POOL_PROMPT_TOKENS, POOL_MAX_MODEL_LEN)

    def _accuracy(runner) -> None:
        # Both legs: original assertions on the natural prompts.
        outputs = runner.generate_greedy(example_prompts, max_tokens)
        assert len(outputs) == len(example_prompts)
        for i, (output_ids, output_str) in enumerate(outputs):
            assert len(output_str) > 0
            assert len(output_ids) > 0
            assert output_ids == expected_token_ids[i]

    def _hit(runner) -> dict:
        # A leg only: R1 cold write -> R2/R3 exact 16,384 -> R4 disjoint.
        return run_pool_hit_sequence(
            runner,
            block_size=128,
            prompt_tokens=POOL_PROMPT_TOKENS,
            prompt_ids=prompt_ids,
            lcm_block_size=POOL_LCM_BLOCK_SIZE,
            answer_secret=POOL_SECRET,
            # MTP：无池对照腿的本地缓存冷/热同样在尾部 3 token 分叉，
            # 冷/热逐 token 相等不是本用例的池化 oracle。
            check_output=False,
            tag="dsv4-tp4-layerwise",
        )

    run_pool_ab(
        case_name=CASE_NAME,
        build_leg=_leg,
        accuracy=_accuracy,
        hit=_hit,
        prompt_ids=prompt_ids,
        perf_prompt_tokens=POOL_PERF_PROMPT_TOKENS,
    )
```

保持不变：`@wait_until_npu_memory_free()`、`e2e_coverage` 的 `feature="mtp"`。

> P1 的 H3 关闭依据（2026-11-20 实测）：无池 B 腿（仅本地 prefix cache）冷启动 vs 本地命中的输出在 `first_diff=16414`、尾部 3 个 token 完全相同地分叉，与 A 腿池命中一致。因此“冷/热逐 token 相等”不是池的 oracle。关闭 H3 后保留 H1/H2 精确命中 16384、R4 异 key、答案 8。
>
> **A/B 逐 token 对照也已关闭（2026-11-21 诊断）**：`[kv_pool_ab_diff]` 显示两腿命中跨度相同（A 16,384 / B 16,384），但输出在 `first_diff=16396`（prompt 16,393 之后第 4 个生成 token）开始分叉、16 个生成 token 中 13 个不同，main 与 v0.33 两个 pin 逐位一致。prompt 段完全一致、命中数相同，说明差异来自 MTP 命中路径的数值路径而非前缀 KV 缺失；因此 P1 设 `token_identity=False`，与 P3/P5/6 号/P11 一致。

> 本节是 MTP 用例：`prompt=16388`、`lcm=16384`，理论命中 **16384**。不要改成 16384，否则命中恒为 0。

> 精度 prompt 是长自然语言（事实句在前缀内均匀出现 10 次、末尾提问），由 `AutoTokenizer` 实测长度；冷/热答案都必须是 8。

> 如果 16K 一次性 prefill 的 activation 峰值导致 OOM，把 `max_num_batched_tokens` 降到 `4096`（chunked prefill，与 P3 一致），不要降 `max_model_len`。**注意**：预算降到 4,096 后冷/热切分点不同，H3 不能再做 bitwise 断言，必须改判输出前缀/`expected_token_ids`/acceptance；若必须保留 H3，则改小 prompt 并保持预算 = 可复用整块 token 数。

---

## 7. 改动 5：P3 `tests/e2e/pull_request/four_card/model_runner_v2/test_spec_decode_data_parallel.py`

目标：DSV4-Flash DSpark DP2×TP2，叠加 **memcache 非 layerwise**（P3 暂不开启 layerwise：DP2 组合在 PIECEWISE 捕获时存在已知失步风险）。保留原有“输出非空”断言。

### 7.1 import 与常量

在 `from tests.e2e.conftest import DPVllmRunner, wait_until_npu_memory_free` 前后补成：

```python
import os
from contextlib import ExitStack, contextmanager
from typing import Any
from unittest.mock import patch

import pytest
from transformers import AutoTokenizer
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kv_pool.config import MemcacheKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMemcacheManager
from tests.e2e.conftest import DPVllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.kv_pool_watch import (
    POOL_SECRET,
    build_pool_accuracy_prompt,
    run_pool_ab,
    run_pool_hit_sequence,
)

DEEPSEEK_V4_DSPARK_MODEL = os.environ.get(
    "DEEPSEEK_V4_DSPARK_MODEL_PATH",
    "UploadWeight/DeepSeek-V4-Flash-DSpark-w4a8-test",
)

DATA_PARALLEL_SIZE = 2
# lcm + 4: 16,384 alone hits 0.
POOL_LCM_BLOCK_SIZE = 16384
POOL_PROMPT_TOKENS = POOL_LCM_BLOCK_SIZE + 4
# Perf prompt: two lcm blocks plus a tail -> 32,768 / 36,408 = 90% hit.
POOL_PERF_PROMPT_TOKENS = 2 * POOL_LCM_BLOCK_SIZE + 2 * POOL_LCM_BLOCK_SIZE // 9
POOL_MAX_MODEL_LEN = max(POOL_PROMPT_TOKENS, POOL_PERF_PROMPT_TOKENS) + 128
# 4096 = 32 x 128 blocks; keeps activation low.
POOL_BATCHED_TOKENS = 4096

POOL_KV_TRANSFER_CONFIG = {
    "kv_connector": "AscendStoreConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
        "backend": "memcache",
        "lookup_rpc_port": "1",
        "use_layerwise": False,
    },
}


def _build_memcache_pool_config() -> MemcacheKVPoolConfig:
    return MemcacheKVPoolConfig(
        meta_service_port=get_open_port(),
        config_store_port=get_open_port(),
        config={
            "meta": {"ock.mmc.log_level": "error"},
            "local": {
                "ock.mmc.log_level": "error",
                "ock.mmc.local_service.world_size": 256,
                "ock.mmc.local_service.protocol": "device_sdma",
                "ock.mmc.local_service.dram.size": "10GB",
            },
        },
    )
```

### 7.2 A/B 两腿完整实现

```python
CASE_NAME = "dsv4_dp2_pool_watch"


@contextmanager
def _leg(use_pool: bool, case_name: str):
    with ExitStack() as stack:
        kwargs: dict[str, Any] = dict(
            data_parallel_size=DATA_PARALLEL_SIZE,
            tensor_parallel_size=2,
            max_model_len=POOL_MAX_MODEL_LEN,
            max_num_seqs=2,
            max_num_batched_tokens=POOL_BATCHED_TOKENS,
            enable_expert_parallel=True,
            tokenizer_mode="deepseek_v4",
            block_size=128,
            distributed_executor_backend="mp",
            gpu_memory_utilization=0.93,
            quantization="ascend",
            enforce_eager=False,
            async_scheduling=True,
            enable_prefix_caching=not use_pool,
            disable_log_stats=False,
            speculative_config={
                "method": "dspark",
                "num_speculative_tokens": 5,
                "enforce_eager": True,
            },
            attention_config={"indexer_kv_dtype": "int8"},
            compilation_config={
                "cudagraph_mode": "FULL_DECODE_ONLY",
                "cudagraph_capture_sizes": [6, 12],
            },
            additional_config={"enable_dsa_cp": False, "enable_fused_mc2": 0},
        )
        if use_pool:
            pool = stack.enter_context(
                SingleNodeMemcacheManager(_build_memcache_pool_config(), case_name)
            )
            stack.enter_context(patch.dict(os.environ, pool.server_envs))
            kwargs["kv_transfer_config"] = POOL_KV_TRANSFER_CONFIG
        yield stack.enter_context(DPVllmRunner(DEEPSEEK_V4_DSPARK_MODEL, **kwargs))


@wait_until_npu_memory_free()
def test_deepseek_v4_dspark_spec_decoding_dp4_full_graph() -> None:
    tokenizer = AutoTokenizer.from_pretrained(DEEPSEEK_V4_DSPARK_MODEL, trust_remote_code=True)
    prompt_ids = build_pool_accuracy_prompt(tokenizer, POOL_PROMPT_TOKENS, POOL_MAX_MODEL_LEN)

    def _accuracy(runner) -> None:
        # Both legs: DSpark asserts non-empty output only.
        outputs = runner.generate_greedy(PROMPTS, max_tokens=32)
        assert len(outputs) == len(PROMPTS)
        assert all(output_ids and output_text.strip() for output_ids, output_text in outputs)

    def _hit(runner) -> dict:
        # A leg only; the helper runs the B leg.
        return run_pool_hit_sequence(
            runner,
            block_size=128,
            prompt_tokens=POOL_PROMPT_TOKENS,
            prompt_ids=prompt_ids,
            replicas=DATA_PARALLEL_SIZE,
            lcm_block_size=POOL_LCM_BLOCK_SIZE,
            # DSpark cold/hit tokens differ; H1/H2/R4 + answer only.
            check_output=False,  # DSpark: cold/hit tokens differ
            answer_secret=POOL_SECRET,
            tag="dsv4-dp2-memcache",
        )

    run_pool_ab(
        case_name=CASE_NAME,
        build_leg=_leg,
        accuracy=_accuracy,
        hit=_hit,
        prompt_ids=prompt_ids,
        perf_prompt_tokens=POOL_PERF_PROMPT_TOKENS,
        token_identity=False,  # DSpark: no token comparison
    )
```

注意：

- 函数名 `test_deepseek_v4_dspark_spec_decoding_dp4_full_graph` 沿用现有命名，实际拓扑是 DP2×TP2，`replicas` 必须跟 `DATA_PARALLEL_SIZE=2` 一致；
- DSpark 属于 spec decode，必须用 `lcm_block_size` 做精确命中（`16388 -> 16384`），不能套 0.9 比例；
- **B 腿不比 token**：只比答案 8；A/B 的 token 差异只记录（见 §5.2 的 `label`）。

---

## 8. 改动 6：新增 `four_card/context_parallel/pool/test_deepseek_v4_pool.py`（原 P6 文件不改）

目标：DSV4-Flash TP2×PCP2 + MTP，叠加 **memcache 非 layerwise** 命中序列；6 号的 A/B 两腿都由新文件自己构造，**线上 `four_card/context_parallel/test_deepseek_v4.py` 一行不改**，也不拿它当 B 腿。

> 本节 8.1–8.x 的代码是池化接入模板；落地时把它作为**新文件**的内容，而不是修改 P6 文件。相对模板的最终差异：`max_num_seqs=32`、`use_layerwise=False`（layerwise 实测两 job 测试段 >20 分钟且无收敛，已回退）、`cudagraph_capture_sizes=[16, 32]`、acceptance 下限 `[0.52, 0.26, 0.12]` + A ≥ 0.9×B、`token_identity=False`（MTP 命中路径逐 token 不可比）、`dram.size=5GB`/die。

> 如果沿用已经手工实现过的 mooncake 版本也可以跑通；两者只差 3 行（import、Manager、`backend`）。PR-A3 的评审口径以 `analysis.md` 的 memcache 为准：mooncake 槽位留给 P1 的 block-key layerwise，CP 路径用 memcache 正向覆盖。

### 8.1 import

```python
import os
from contextlib import ExitStack, contextmanager
from typing import Any
from unittest.mock import patch

import pytest
from transformers import AutoTokenizer
from vllm import SamplingParams
from vllm.v1.metrics.reader import Counter, Vector

from tests.e2e.common.kv_pool.config import MemcacheKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMemcacheManager
from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.kv_pool_watch import (
    POOL_SECRET,
    build_pool_accuracy_prompt,
    run_pool_ab,
    run_pool_hit_sequence,
)
from tests.e2e.pull_request.one_card.model_runner_v2.utils import calculate_acceptance_per_pos
from tests.e2e.pull_request.utils import PROMPTS_SHORT
```

### 8.2 常量与池配置

在 `ACCEPTANCE_RATE_TOLERANCE = 0.03` 之后追加：

```python
# lcm + 4: 16,384 alone hits 0; the tail keeps 16,384 hits.
POOL_LCM_BLOCK_SIZE = 16384
POOL_PROMPT_TOKENS = POOL_LCM_BLOCK_SIZE + 4
# Perf prompt: two lcm blocks plus a tail -> 32,768 / 36,408 = 90% hit.
POOL_PERF_PROMPT_TOKENS = 2 * POOL_LCM_BLOCK_SIZE + 2 * POOL_LCM_BLOCK_SIZE // 9
POOL_MAX_MODEL_LEN = max(POOL_PROMPT_TOKENS, POOL_PERF_PROMPT_TOKENS) + 128
# 16K does not fit TP2xPCP2 at 0.9; H3 still holds at 4,096 chunked prefill.
POOL_BATCHED_TOKENS = 4096

POOL_KV_TRANSFER_CONFIG = {
    "kv_connector": "AscendStoreConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
        "backend": "memcache",
        "lookup_rpc_port": "1",
        "use_layerwise": False,
    },
}


def _build_memcache_pool_config() -> MemcacheKVPoolConfig:
    from vllm.utils.network_utils import get_open_port

    return MemcacheKVPoolConfig(
        meta_service_port=get_open_port(),
        config_store_port=get_open_port(),
        config={
            "meta": {"ock.mmc.log_level": "error"},
            "local": {
                "ock.mmc.log_level": "error",
                "ock.mmc.local_service.world_size": 256,
                "ock.mmc.local_service.protocol": "device_sdma",
                "ock.mmc.local_service.dram.size": "10GB",
            },
        },
    )
```

### 8.3 `_run_test` 完整替换（A/B 两腿）

```python
def _run_test(
    model: str,
    minimum_rates: list[float] | None,
    speculative_config: dict,
    compilation_config: dict,
    expected_output_prefixes: dict[str, str],
) -> None:
    sampling_params = SamplingParams(max_tokens=MAX_TOKENS, temperature=0.0, seed=0)
    case_name = f"dsv4_cp_{model.split('/')[-1]}"
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    prompt_ids = build_pool_accuracy_prompt(tokenizer, POOL_PROMPT_TOKENS, POOL_MAX_MODEL_LEN)

    @contextmanager
    def _leg(use_pool: bool, leg_case_name: str):
        with ExitStack() as stack:
            kwargs: dict[str, Any] = dict(
                max_model_len=POOL_MAX_MODEL_LEN,
                max_num_seqs=MAX_NUM_SEQS,
                max_num_batched_tokens=POOL_BATCHED_TOKENS,
                dtype="auto",
                tensor_parallel_size=2,
                prefill_context_parallel_size=2,
                enable_expert_parallel=True,
                gpu_memory_utilization=0.9,
                quantization="ascend",
                tokenizer_mode="deepseek_v4",
                block_size=128,
                enforce_eager=False,
                compilation_config=compilation_config,
                # A: local cache off; B: local cache on
                enable_prefix_caching=not use_pool,
                disable_log_stats=False,  # required by LLM.get_metrics()
                speculative_config=speculative_config,
                attention_config={"indexer_kv_dtype": "int8"},
                additional_config={
                    "enable_dsa_cp": False,
                    "enable_prefill_mc2": True,
                    # TODO: Re-enable after PCP decode sharding lands; DSV4 results are unstable.
                    "enable_pcp_o_proj_weight_sharding": False,
                },
            )
            if use_pool:
                pool = stack.enter_context(
                    SingleNodeMemcacheManager(_build_memcache_pool_config(), leg_case_name)
                )
                stack.enter_context(patch.dict(os.environ, pool.server_envs))
                kwargs["kv_transfer_config"] = POOL_KV_TRANSFER_CONFIG
            yield stack.enter_context(VllmRunner(model, **kwargs))

    def _accuracy(runner) -> None:
        # Both legs: output-prefix and acceptance assertions
        outputs = runner.generate(PROMPTS_SHORT, sampling_params)
        metrics = runner.model.get_metrics()
        for prompt, (_, texts) in zip(PROMPTS_SHORT, outputs, strict=True):
            print(f"Model: {model}, Prompt: {prompt!r}, Outputs: {texts!r}", flush=True)

        assert len(outputs) == len(PROMPTS_SHORT), (
            f"Expected {len(PROMPTS_SHORT)} outputs, got {len(outputs)}"
        )
        for prompt, (_, texts) in zip(PROMPTS_SHORT, outputs, strict=True):
            assert len(texts) == 1, f"Expected one completion for prompt {prompt!r}, got {len(texts)}"
            expected_prefix = expected_output_prefixes.get(prompt)
            if expected_prefix is not None:
                assert texts[0].startswith(expected_prefix), (
                    f"Unexpected output prefix for prompt {prompt!r}: "
                    f"got {texts[0][: len(expected_prefix)]!r}, expected {expected_prefix!r}"
                )

        acceptance_rates = calculate_acceptance_per_pos(
            metrics,
            speculative_config["num_speculative_tokens"],
            Counter,
            Vector,
        )
        print(f"Model: {model}, Acceptance rates per draft position: {acceptance_rates}", flush=True)
        if minimum_rates is None:
            return
        assert len(acceptance_rates) == len(minimum_rates), (
            f"Expected {len(minimum_rates)} acceptance rates, got {len(acceptance_rates)}"
        )
        for position, (actual, minimum) in enumerate(zip(acceptance_rates, minimum_rates, strict=True)):
            assert actual >= minimum or minimum - actual < ACCEPTANCE_RATE_TOLERANCE, (
                f"Acceptance rate at draft position {position} is {actual}, below minimum {minimum}"
            )

    def _hit(runner) -> dict:
        # A leg only: R1 write -> R2/R3 hit -> R4 disjoint.
        return run_pool_hit_sequence(
            runner,
            block_size=128,
            prompt_tokens=POOL_PROMPT_TOKENS,
            prompt_ids=prompt_ids,
            lcm_block_size=POOL_LCM_BLOCK_SIZE,
            answer_secret=POOL_SECRET,
            tag=f"dsv4-cp-{model.split('/')[-1]}",
        )

    run_pool_ab(
        case_name=case_name,
        build_leg=_leg,
        accuracy=_accuracy,
        hit=_hit,
        prompt_ids=prompt_ids,
        perf_prompt_tokens=POOL_PERF_PROMPT_TOKENS,
    )
```

**未改动的部分**（必须保持原样）：

- `MTP_MODEL` / `DSPARK_MODEL` / `MAX_NUM_SEQS` / `MAX_TOKENS`；两个模型常量改成 env 覆盖，便于本地用挂载权重验证：
  ```python
  # Local verification uses mounted checkpoints; CI uses the HF ids.
  MTP_MODEL = os.environ.get("DEEPSEEK_V4_MTP_MODEL_PATH", "gdydems/DeepSeek-V4-Flash-w4a8-mtp")
  DSPARK_MODEL = os.environ.get("DEEPSEEK_V4_DSPARK_MODEL_PATH", "UploadWeight/DeepSeek-V4-Flash-DSpark-w4a8-test")
  ```
- `COMMON_ENV`（含 `VLLM_USE_V2_MODEL_RUNNER=1`，PCP>1 的硬前置，删掉会启动失败）；
- `EXPECTED_OUTPUT_PREFIXES`、acceptance 阈值；
- 两个 `test_deepseek_v4_dsa_pcp_*` 函数体与 `e2e_coverage` 装饰器；
- `_run_test` 之后的 output prefix / acceptance 断言。
- **DSpark 变体的 acceptance 断言是既有失败，与本 PR 无关**：改动前后两腿都只有约 0.053（阈值 0.73）。不要通过放宽阈值、删除断言或加 `skip` 处理；是否保留该变体由我们决定。

---

## 9. 改动 7：P5 `tests/e2e/pull_request/four_card/model_runner_v2/test_spec_pp_accuracy.py`

目标：在现有 DSV4-Flash DSpark PP2×TP2 精度用例上叠加 **mooncake 非 layerwise** 的命中序列。原 GSM8K 答案、spec decode draft/acceptance 计数与 `_assert_speculative_accuracy(outputs, metrics)` 全部保留；P5 是 PR-A3 的正式交付，不设 `skip`/`xfail`，不改放其他 PR。

### 9.1 import、环境开关与常量

在现有 import 基础上补齐：

```python
from contextlib import ExitStack, contextmanager
from typing import Any

from transformers import AutoTokenizer
from vllm.utils.network_utils import get_open_port
from vllm.v1.metrics.reader import Counter, Vector

from tests.e2e.common.kv_pool.config import MooncakeKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMooncakeManager
from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.kv_pool_watch import (
    POOL_SECRET,
    build_pool_accuracy_prompt,
    run_pool_ab,
    run_pool_hit_sequence,
)

# P5 runner uses the RoCE path; fabric-mem is unavailable on this runner.
os.environ["ASCEND_ENABLE_USE_FABRIC_MEM"] = "0"
os.environ["HCCL_INTRA_ROCE_ENABLE"] = "1"
```

在 `DEEPSEEK_V4_MODEL` 后追加：

```python
# lcm + 4: 16,384 alone hits 0; the tail keeps 16,384 hits.
POOL_LCM_BLOCK_SIZE = 16384
POOL_PROMPT_TOKENS = POOL_LCM_BLOCK_SIZE + 4
# Perf prompt: two lcm blocks plus a tail -> 32,768 / 36,408 = 90% hit.
POOL_PERF_PROMPT_TOKENS = 2 * POOL_LCM_BLOCK_SIZE + 2 * POOL_LCM_BLOCK_SIZE // 9
POOL_BATCHED_TOKENS = 4096  # 16K does not fit PP2xTP2 at 0.9.
POOL_MAX_MODEL_LEN = max(POOL_PROMPT_TOKENS, POOL_PERF_PROMPT_TOKENS) + 128

POOL_KV_TRANSFER_CONFIG = {
    "kv_connector": "AscendStoreConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
        "backend": "mooncake",
        "lookup_rpc_port": "1",
        "use_layerwise": False,
    },
}


def _build_mooncake_pool_config() -> MooncakeKVPoolConfig:
    return MooncakeKVPoolConfig(
        config={
            "metadata_server": "P2PHANDSHAKE",
            "protocol": "ascend",
            "global_segment_size": "2GB",  # Not final; tune after measurement.
            "local_buffer_size": "5GB",
            "preferred_segment": False,
            "prefer_alloc_in_same_node": True,
        },
        master_port=get_open_port(),
        metrics_port=get_open_port(),
    )
```

### 9.2 A/B 两腿完整实现

保留测试函数名、装饰器与拓扑，把引擎部分改为：

```python
CASE_NAME = "dsv4_pp2_pool_watch"


@contextmanager
def _leg(use_pool: bool, case_name: str):
    with ExitStack() as stack:
        kwargs: dict[str, Any] = dict(
            max_model_len=POOL_MAX_MODEL_LEN,
            max_num_seqs=2,
            max_num_batched_tokens=POOL_BATCHED_TOKENS,
            tensor_parallel_size=2,
            pipeline_parallel_size=2,
            enable_expert_parallel=True,
            distributed_executor_backend="mp",
            gpu_memory_utilization=0.9,
            quantization="ascend",
            tokenizer_mode="deepseek_v4",
            block_size=128,
            enforce_eager=True,
            enable_prefix_caching=not use_pool,
            disable_log_stats=False,
            attention_config={"indexer_kv_dtype": "int8"},
            speculative_config={
                "method": "dspark",
                "num_speculative_tokens": 5,
                "enforce_eager": True,
            },
            additional_config={"enable_dsa_cp": False, "enable_fused_mc2": 0},
        )
        if use_pool:
            pool = stack.enter_context(
                SingleNodeMooncakeManager(_build_mooncake_pool_config(), case_name)
            )
            stack.enter_context(patch.dict(os.environ, pool.server_envs))
            kwargs["kv_transfer_config"] = POOL_KV_TRANSFER_CONFIG
        yield stack.enter_context(VllmRunner(DEEPSEEK_V4_MODEL, **kwargs))


@wait_until_npu_memory_free()
def test_deepseek_v4_dspark_pp_accuracy() -> None:
    tokenizer = AutoTokenizer.from_pretrained(DEEPSEEK_V4_MODEL, trust_remote_code=True)
    prompt_ids = build_pool_accuracy_prompt(tokenizer, POOL_PROMPT_TOKENS, POOL_MAX_MODEL_LEN)

    def _accuracy(runner) -> None:
        # Both legs: GSM8K answer + draft/acceptance.
        outputs = runner.generate_greedy([GSM8K_PROMPT], max_tokens=512)
        metrics = runner.model.get_metrics()
        _assert_speculative_accuracy(outputs, metrics)

    def _hit(runner) -> dict:
        # A leg only: exact 16,384 hits; DSpark skips H3.
        return run_pool_hit_sequence(
            runner,
            block_size=128,
            prompt_tokens=POOL_PROMPT_TOKENS,
            prompt_ids=prompt_ids,
            lcm_block_size=POOL_LCM_BLOCK_SIZE,
            check_output=False,
            answer_secret=POOL_SECRET,
            tag="dsv4-pp2-mooncake",
        )

    run_pool_ab(
        case_name=CASE_NAME,
        build_leg=_leg,
        accuracy=_accuracy,
        hit=_hit,
        prompt_ids=prompt_ids,
        perf_prompt_tokens=POOL_PERF_PROMPT_TOKENS,
        token_identity=False,  # DSpark cold/hit tokens are not comparable
    )
```

实现约束：

- `prompt=16388`、`lcm=16384` 时，R2/R3 的 `Δhits` 必须精确等于 **16384**，R4 必须为 0；不要用 `prompt=16384`，也不要省略 `lcm_block_size`；
- `enable_prefix_caching=False`、`disable_log_stats=False`、`max_num_batched_tokens=4096`（16K 预算放不下，见 §12）和 `gpu_memory_utilization=0.9` 都是必要参数，不得沿用原来的 512 / 0.8；
- P5 关闭 H3（DSpark cold/hit 不可比，`check_output=False` + `token_identity=False`），但**冷/热答案都必须是 8**；H3 由线上 P6 承担；GSM8K 与 acceptance 检查仍在两腿执行，不能用池化命中断言替代；
- P1/P5 都走 RoCE：`ASCEND_ENABLE_USE_FABRIC_MEM=0` + `HCCL_INTRA_ROCE_ENABLE=1`；当前只有 RoCE 路径能通过，不要改成 `setdefault(1)`。命中判定只看 `external_prefix_cache_hits` 快照差值；
- `max_num_batched_tokens` 固定 4,096，不要改回 16K，也不要降 `max_model_len`；
- **P5 属于本 PR 正式交付，不设 `skip`/`xfail`、不改后端、不删断言**；若 P5 RoCE 建链失败（`EL0003` / `-800`），由我们按 `ENV_BLOCKED` 定界并迁移 runner，不由作者在代码里绕过；作者不需要先跑通 P5 E2E。

---

## 10. 改动 8：P10 `tests/e2e/pull_request/four_card/model_runner_v2/test_qwen38_pp_mtp_prefix_cache.py`

目标：在现有 PP2×TP2 + MTP + `mamba_cache_mode="align"` 回归之后，追加 **memcache layerwise（GVA）** 的池化命中序列。现有 align 探针、两轮生成、5959 断言全部保留。

### 10.1 import 与常量

```python
import os
from contextlib import ExitStack, contextmanager
from typing import Any
from unittest.mock import patch

import pytest
import torch
from transformers import AutoTokenizer
from vllm import SamplingParams

from tests.e2e.common.kv_pool.config import MemcacheKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMemcacheManager
from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.kv_pool_watch import (
    POOL_SECRET,
    build_pool_accuracy_prompt,
    run_pool_ab,
    run_pool_hit_sequence,
)

MODEL = os.environ.get("QWEN38_DENSE_MODEL", "Qwen/Qwen3.8-27B")
NUM_REQUESTS = 8

# Measured: lcm=896; 16,388 -> 16,128 hits (18 blocks, 260-token tail).
POOL_LCM_BLOCK_SIZE = 896
POOL_PROMPT_TOKENS = 16388
# Perf prompt: 32 lcm blocks plus a tail -> 28,672 / 31,857 = 90% hit.
POOL_PERF_PROMPT_TOKENS = 32 * POOL_LCM_BLOCK_SIZE + 32 * POOL_LCM_BLOCK_SIZE // 9
POOL_MAX_MODEL_LEN = max(POOL_PROMPT_TOKENS, POOL_PERF_PROMPT_TOKENS) + 128

POOL_KV_TRANSFER_CONFIG = {
    "kv_connector": "AscendStoreConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
        "backend": "memcache",
        "lookup_rpc_port": "1",
        "use_layerwise": True,
        # Layerwise copies the Mamba align state after each layer load.
    },
}


def _build_memcache_pool_config() -> MemcacheKVPoolConfig:
    from vllm.utils.network_utils import get_open_port

    return MemcacheKVPoolConfig(
        meta_service_port=get_open_port(),
        config_store_port=get_open_port(),
        config={
            "meta": {"ock.mmc.log_level": "error"},
            "local": {
                "ock.mmc.log_level": "error",
                "ock.mmc.local_service.world_size": 256,
                "ock.mmc.local_service.protocol": "device_sdma",
                "ock.mmc.local_service.dram.size": "10GB",
            },
        },
    )
```

原来的 `MAX_MODEL_LEN = 4096` 改成别名，保证文件里已有的循环断言（`prompt_len + output_len < MAX_MODEL_LEN`）无需改动：

```python
MAX_MODEL_LEN = POOL_MAX_MODEL_LEN
```

### 10.2 A/B 两腿完整实现

`test_qwen38_pp_mtp_prefix_cache` 改为：

```python
CASE_NAME = "qwen38_pp2_mtp_pool_watch"


@contextmanager
def _leg(use_pool: bool, case_name: str):
    with ExitStack() as stack:
        kwargs: dict[str, Any] = dict(
            dtype="bfloat16",
            tensor_parallel_size=2,
            pipeline_parallel_size=2,
            distributed_executor_backend="mp",
            worker_extension_cls=f"{__name__}.MambaAlignWorker",
            max_model_len=POOL_MAX_MODEL_LEN,
            max_num_seqs=4,
            max_num_batched_tokens=4096,
            gpu_memory_utilization=0.9,
            # align requires local prefix caching; only kv_transfer_config differs.
            enable_prefix_caching=True,
            mamba_cache_mode="align",
            disable_log_stats=False,
            enable_chunked_prefill=True,
            async_scheduling=True,
            seed=1024,
            speculative_config={"method": "mtp", "num_speculative_tokens": 3, "enforce_eager": True},
            compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"},
        )
        if use_pool:
            pool = stack.enter_context(
                SingleNodeMemcacheManager(_build_memcache_pool_config(), case_name)
            )
            stack.enter_context(patch.dict(os.environ, pool.server_envs))
            kwargs["kv_transfer_config"] = POOL_KV_TRANSFER_CONFIG
        yield stack.enter_context(VllmRunner(MODEL, **kwargs))


@patch.dict(os.environ, {"VLLM_USE_V2_MODEL_RUNNER": "1", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
@wait_until_npu_memory_free()
def test_qwen38_pp_mtp_prefix_cache():
    state: dict[str, int] = {}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    prompt_ids = build_pool_accuracy_prompt(tokenizer, POOL_PROMPT_TOKENS, POOL_MAX_MODEL_LEN)

    def _accuracy(runner) -> None:
        # Original align probe + two rounds + 5959 assertion.
        block_sizes = runner.model.collective_rpc("install_align_probe")
        block_size = next(size for size in block_sizes if size is not None)
        state["block_size"] = block_size
        tokenizer = runner.model.get_tokenizer()
        prompts, params = [], []
        for index in range(NUM_REQUESTS):
            tokens = tokenizer.encode(f"Request {index}: continue counting 1, 2, 3, 4. ", add_special_tokens=False)
            prompt_len = block_size - 16 - index
            output_len = 64 + 8 * index
            assert prompt_len > 0 and prompt_len + output_len < MAX_MODEL_LEN
            prompts.append({"prompt_token_ids": (tokens * (prompt_len // len(tokens) + 1))[:prompt_len]})
            params.append(SamplingParams(temperature=0, max_tokens=output_len, ignore_eos=True, detokenize=False))

        for _ in range(2):
            outputs = runner.model.generate(prompts, params, use_tqdm=False)
            assert len(outputs) == NUM_REQUESTS
            for output, sampling in zip(outputs, params):
                assert output.finished
                assert len(output.outputs[0].token_ids) == sampling.max_tokens
            probes = [probe for probe in runner.model.collective_rpc("read_align_probe") if probe is not None]
            assert len(probes) == 2, "Both TP workers on the first PP stage must check the deferred copies"
            for probe in probes:
                copied, mismatched = probe
                assert copied, "No deferred Mamba boundary copy was exercised"
                assert not mismatched, "Deferred PP state copy used another batch's block-table rows"

        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": "What is 4242 + 1717? Reply with only the integer."}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        answer = runner.model.generate([prompt], SamplingParams(temperature=0, max_tokens=32), use_tqdm=False)
        assert answer[0].outputs[0].text.strip() == "5959", answer

    def _hit(runner) -> dict:
        # A leg only; reset local KV each round, keep pool contents.
        return run_pool_hit_sequence(
            runner,
            block_size=state["block_size"],
            prompt_tokens=POOL_PROMPT_TOKENS,
            prompt_ids=prompt_ids,
            lcm_block_size=POOL_LCM_BLOCK_SIZE,
            reset_local_cache=True,
            answer_secret=POOL_SECRET,
            tag="qwen38-pp2-mtp-memcache",
        )

    run_pool_ab(
        case_name=CASE_NAME,
        build_leg=_leg,
        accuracy=_accuracy,
        hit=_hit,
        prompt_ids=prompt_ids,
        perf_prompt_tokens=POOL_PERF_PROMPT_TOKENS,
        perf_reset_local=True,  # A leg only: reset local before each sample.
    )
```

注意：

- `block_size` 用现有 `block_size = next(size for size in block_sizes if size is not None)` 得到的值，不要写死；
- A/B 两腿的**唯一差异**是 `kv_transfer_config`；`align` + `enable_prefix_caching=True` 两腿都保留，B 腿走本地缓存命中；
- prompt 必须取 `lcm + 4`：正好 `lcm` 时最后一个 lcm block 被裁剪，命中为 0；有非零尾巴时前面完整 lcm block 全部复用；
- 精度 prompt 是长自然语言，由 `AutoTokenizer` 实测；冷/热答案都必须是 8；
- layerwise 下由 `requires_mamba_state_copy_after_layer_load` 按层拷贝 mamba state，不能再依赖 `load_async=false`（该开关只对非 layerwise 生效）；
- `reset_prefix_cache(reset_connector=False)` 是 `runner.model` 的方法，本用例是 `VllmRunner`，可以调用；`DPVllmRunner` 不支持。

---

## 11. 改动 9：P11 `tests/e2e/pull_request/four_card/test_glm5_3_flash.py`

目标：在现有 dummy functional weights 用例文件里**新增一个 pool 测试函数**，覆盖 GLM linear-attention + MLA 混合 cache 布局、`align` 模式、Mamba state copy-after-load 和 pool connector。原有 `test_glm53flash_tp4` 四个参数化用例完全不动。

### 11.1 import 与常量

```python
import os
from contextlib import ExitStack, contextmanager
from functools import partial
from unittest.mock import patch

from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kv_pool.config import MemcacheKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMemcacheManager
from tests.e2e.pull_request.kv_pool_watch import run_pool_ab, run_pool_hit_sequence

# Measured GLM-5.3-Flash dummy: lcm=1152, 16,388 -> 16,128 hits.
POOL_LCM_BLOCK_SIZE = 1152
POOL_PROMPT_TOKENS = 16388
# Perf prompt: 25 lcm blocks plus a tail -> 28,800 / 32,000 = 90% hit.
POOL_PERF_PROMPT_TOKENS = 25 * POOL_LCM_BLOCK_SIZE + 25 * POOL_LCM_BLOCK_SIZE // 9
POOL_EXPECTED_HIT_TOKENS = 16128
POOL_MAX_MODEL_LEN = max(POOL_PROMPT_TOKENS, POOL_PERF_PROMPT_TOKENS) + 128

POOL_KV_TRANSFER_CONFIG = {
    "kv_connector": "AscendStoreConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
        "backend": "memcache",
        "lookup_rpc_port": "1",
        "use_layerwise": True,
        # Layerwise copies the Mamba align state after each layer load.
    },
}


def _build_memcache_pool_config() -> MemcacheKVPoolConfig:
    return MemcacheKVPoolConfig(
        meta_service_port=get_open_port(),
        config_store_port=get_open_port(),
        config={
            "meta": {"ock.mmc.log_level": "error"},
            "local": {
                "ock.mmc.log_level": "error",
                "ock.mmc.local_service.world_size": 256,
                "ock.mmc.local_service.protocol": "device_sdma",
                "ock.mmc.local_service.dram.size": "10GB",
            },
        },
    )
```

### 11.2 新增 pool 测试函数（A/B 两腿）

追加在现有 `test_glm53flash_tp4` 之后：

```python
CASE_NAME = "glm53flash_tp4_pool_watch"


@contextmanager
def _pool_leg(use_pool: bool, case_name: str, model):
    with ExitStack() as stack:
        kwargs: dict[str, Any] = dict(
            load_format=LOADER,
            worker_extension_cls=f"{__name__}.FlashWorker",
            dtype="bfloat16",
            tensor_parallel_size=TP_SIZE,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_expert_parallel=True,
            quantization="ascend",
            distributed_executor_backend="mp",
            max_model_len=POOL_MAX_MODEL_LEN,
            max_num_seqs=4,
            max_num_batched_tokens=4096,  # H3 is off; H1/H2/R4 only.
            limit_mm_per_prompt={"image": 0, "video": 0},
            block_size=128,
            enable_chunked_prefill=True,
            # align requires prefix caching on both legs.
            enable_prefix_caching=True,
            mamba_cache_mode="align",
            use_replayssm=False,  # RecoverSSM conflicts with align + prefix caching
            disable_log_stats=False,
            gpu_memory_utilization=0.9,
            seed=1024,
            # Layerwise forces PIECEWISE capture; not eager anymore.
            compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"},
            speculative_config={
                "method": "deepseek_mtp",
                "num_speculative_tokens": NUM_SPECULATIVE_TOKENS,
                "enforce_eager": True,
            },
            additional_config={"enable_cpu_binding": False, "enable_fused_mc2": 0},
        )
        if use_pool:
            pool = stack.enter_context(
                SingleNodeMemcacheManager(_build_memcache_pool_config(), case_name)
            )
            stack.enter_context(patch.dict(os.environ, pool.server_envs))
            kwargs["kv_transfer_config"] = POOL_KV_TRANSFER_CONFIG
        yield stack.enter_context(VllmRunner(str(model), **kwargs))


def test_glm53flash_tp4_pool(tmp_path, monkeypatch):
    """Structural A/B witness for GLM-5.3-Flash dummy weights (not an accuracy test)."""
    for name, value in {
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "HCCL_OP_EXPANSION_MODE": "AIV",
        "HCCL_BUFFSIZE": "400",
    }.items():
        monkeypatch.setenv(name, value)
    model = tmp_path / "model"
    _write_model(model)

    def _accuracy(runner) -> None:
        # Both legs: structural checks only (dummy weights).
        assert runner.model.collective_rpc("check_flash_paths") == [True] * TP_SIZE

    def _hit(runner) -> dict:
        return run_pool_hit_sequence(
            runner,
            block_size=128,
            prompt_tokens=POOL_PROMPT_TOKENS,
            lcm_block_size=POOL_LCM_BLOCK_SIZE,
            expected_hit_tokens=POOL_EXPECTED_HIT_TOKENS,
            reset_local_cache=True,
            # Dummy weights: token identity is not meaningful.
            check_output=False,
            tag="glm53flash-tp4-memcache",
        )

    run_pool_ab(
        case_name=CASE_NAME,
        build_leg=partial(_pool_leg, model=model),
        accuracy=_accuracy,
        hit=_hit,
        perf_prompt_tokens=POOL_PERF_PROMPT_TOKENS,
        token_identity=False,  # dummy weights: no token comparison
        perf_reset_local=True,  # hybrid A leg also caches locally
        gate=True,             # P11 is gated too; dummy weights do not exempt A/B perf.
    )
```

注意：

- `use_replayssm=False` 是硬要求：RecoverSSM 要求 `mamba_cache_mode="none"` 且关闭 prefix caching，与池化的 `align` 互斥；
- `load_async` 在 `VllmRunner` 里不是顶层参数，**必须**放在 `kv_connector_extra_config` 内；写成顶层会直接报未知参数；
- 该用例只有 9 层 dummy 权重，MTP acceptance 没有意义；A/B 两腿都只做结构检查，但性能数据同样按 0.85 吞吐门禁判定；
- `POOL_LCM_BLOCK_SIZE=1152`（9 层 dummy）是实测值；命中也是实测值（1,156 → 0、2,308 → 1,152、16,388 → 16,128），所以固定 `prompt=16388`、`expected_hit_tokens=16128`。换模型/层数后必须重新 grep `kv lcm block sizes` 并复测。
- dummy 权重下 cold/hit 逐 token 不稳定，`check_output=False` 只关闭 H3；H1/H2（精确命中 token 数）仍然必过，真实权重的 H3 由 Nightly 承担。

---

## 12. 参数与断言依据（内部参考，作者可跳过）

| 改动 | 必须这样做的原因 |
|---|---|
| 16K 级 prompt | prompt 短于传输粒度时不存在可传输 block，`external hit` 永远为 0；16K 是让命中率有分辨率的最小负载 |
| 精度必须用长自然语言 prompt | token-id 只能证明内容一致，不能证明命中后答案语义正确；事实句在被缓存前缀内均匀出现 10 次、末尾提问，冷/热各答一次 |
| 长度用目标 tokenizer 实测 | 不同 tokenizer 对同一段文本的 token 数不同；16K 粒度至少 16,388，17K 只是内存允许时的余量 |
| 答案断言 8 | H3 可能冷/热同错；答案断言才能证明池化命中后语义正确。P3/P5 只比答案，P11 不做语义断言 |
| spec/hybrid 用 `lcm + 4` | `use_eagle` / Mamba align 会裁掉落在最后一个 lcm block 的命中：正好 16,384 → 0 命中；16,388 → 16,384 命中 |
| spec/hybrid 用精确命中 token 数 | 0.9 的比例在 16K 块上区分不出“命中 1 个块”和“整段命中”，且 lcm 对齐 prompt 合法地为 0 |
| 普通用例 `enable_prefix_caching=False` | vLLM 默认 `True`，不显式关闭时本地 prefix cache 会截断池查询，external hit 恒为 0 |
| hybrid 例外开启 + 每轮 reset | `mamba_cache_mode="align"` 依赖 prefix caching；`reset_prefix_cache(reset_connector=False)` 只清本地、保留池内容 |
| hybrid layerwise 的 mamba state | layerwise 下必须依赖 after-layer-load 拷贝（`requires_mamba_state_copy_after_layer_load`）；`load_async` 只对非 layerwise 生效，开了 layerwise 不要保留它 |
| `use_replayssm=False`（P11） | RecoverSSM 与 `align` + prefix caching 互斥 |
| hybrid 的 lcm 必须实测 | GLM-5.3-Flash dummy 为 1152、Qwen3.8-27B 为 896；通用公式会当成 16,384，导致 H2 误判 |
| `expected_hit_tokens` 显式覆盖 | hash 粒度等于 lcm 的 hybrid 模型，调度器会先丢最后一个 engine block 再按 lcm 分组，通用公式不适用 |
| `check_output=False` 仅限 P1 / P3 / P5 / 6 号 / P11 | P1/6 号是 MTP、P3/P5 是 DSpark，命中路径只重算尾部 token，cold/hit 生成 token 本就不稳定；P11 是 dummy 权重，差异无内容意义；这些用例仍比对答案/前缀、H1/H2/R4，H3 由线上 P6 与 Nightly 真实权重承担 |
| 必须 `disable_log_stats=False` | `LLM.get_metrics()` 内部有 `assert self.log_stats` |
| 用快照差值而不是累计值 | 首轮冷启动全 miss 会永久抬高累计分母，单轮真实命中会被稀释 |
| H3 逐 token 比对 | 只断言 `hit > 0` 拦不住静默数据损坏 |
| R4 异 key 负向断言 | 防止 key 碰撞或写入互相覆盖；非零命中比 miss 更危险 |
| DP 用例 `replicas=dp_size` | DP 调度按 index 分片，单条 prompt 只会落到 rank 0；复制后每个 rank 都写、都读 |
| A/B 串行、B 先 A 后 | HCCL/torch.distributed 进程组是进程级单例，同进程两个引擎无法隔离；4 卡 runner 也放不下两腿同时占卡；B 先跑保证控制组证据不丢，B 失败跳过 A |
| B 腿关池化 + 开 prefix cache | 只留一个变量差异，用来证明“池化命中 ≈ 本进程 prefix cache 命中”，而不是只和冷启动比 |
| P1/P5/6 号固定 `max_num_batched_tokens=4096` | 16K 在 PP2×TP2 / TP2×PCP2 / TP4 + `gpu_memory_utilization=0.9` 下 KV 预算不足（P5 需 4.76 GiB / 剩 2.85 GiB），EngineCore 直接 `ValueError`；4,096 下 P6 的 H3 仍逐 token 一致，P5 能进入 DSpark draft 加载 |
| P1/P5 走 RoCE（`ASCEND_ENABLE_USE_FABRIC_MEM=0` + `HCCL_INTRA_ROCE_ENABLE=1`） | P1/P5 所在 runner 上目前只有 RoCE 路径能通过；显式关闭 fabric-mem、打开 ROCE，store 走 RoCE。不要写成 `setdefault(1)`（fabric-mem），否则与显式 `"0"` 冲突且当前 runner 不通过。 |
| 引擎/Store 初始化异常标 `ENV_BLOCKED` | RoCE 建链失败、误开 fabric-mem（32 TiB/share handle）等属于 runner 能力问题，不能误判为池化缺陷；报告仍要落盘 |
| P11 也过 A/B 门禁 | dummy 权重只影响绝对性能的解释，不影响 A/B 相对开销判定；P11 与其余 5 条一样按 0.85 吞吐门禁阻断 |
| 性能段 90% 部分命中 | 全命中只测单请求最大池加载量上界；`prompt = k*lcm + k*lcm/9` 让命中率贴近真实，同时保持命中粒度为 lcm |
| 性能段并发 16 | 6 条用例统一 `max_num_seqs=32`，分 2 波 × 16 条提交；预热 2 轮 × 2 条 → sleep 1s → 正式 32 条，只算吞吐 |
| 不做离散度过滤 | 正式段只有一次 32 条测量，测量噪声通过 A/B 相对门禁和补跑 2 次取中位数消化，不再单列离散度判据 |

---

## 13. 本地自检

先做静态检查，避免把语法/格式问题带进 PR：

```bash
cd vllm-ascend
python -m py_compile \
  tests/e2e/pull_request/kv_pool_watch.py \
  tests/e2e/conftest.py \
  tests/e2e/pull_request/four_card/test_deepseek_v4.py \
  tests/e2e/pull_request/four_card/model_runner_v2/test_spec_decode_data_parallel.py \
  tests/e2e/pull_request/four_card/model_runner_v2/test_spec_pp_accuracy.py \
  tests/e2e/pull_request/four_card/context_parallel/test_deepseek_v4.py \
  tests/e2e/pull_request/four_card/model_runner_v2/test_qwen38_pp_mtp_prefix_cache.py \
  tests/e2e/pull_request/four_card/test_glm5_3_flash.py
ruff check tests/e2e/pull_request/kv_pool_watch.py tests/e2e/conftest.py
bash format.sh ci
python .github/workflows/scripts/coverage.py
```

A/B 专项自检：

- [ ] helper 已导出 `run_pool_ab` / `PoolABReport`，6 条用例均接入；
- [ ] 精度命中序列用目标 tokenizer 实测的长自然语言 prompt，长度 ≥ `granularity + 4`，事实句在前缀内均匀出现 10 次、问题在末尾；
- [ ] tokenizer 用 `AutoTokenizer.from_pretrained(model, trust_remote_code=True)`，与引擎一致；`[kv_pool]` 行打印的 `prompt_tokens` 与预期一致；
- [ ] 冷/热答案均为 8；P3/P5 只比答案，P11 不做语义断言；
- [ ] 6 条用例 A/B 两腿串行，B 腿 `enable_prefix_caching=True` 且无 `kv_transfer_config`；
- [ ] B 腿先验本地命中（`vllm:prefix_cache_hits` Δ>0）再比输出；
- [ ] `[kv_pool_ab]` 字段与标签符合总纲 §2.8；`record` 下非 `PASS` 也必须阻断。
- [ ] 性能段用 `POOL_PERF_PROMPT_TOKENS` 做 90% 部分命中，预热 2 轮 × 2 条 → sleep 1s → 正式 32 条（并发 16），B 腿不重置本地缓存；

### 13.1 常量复核

- 换模型、换层数或换镜像后，必须重新确认 `kv lcm block sizes`，不要沿用 16,384 的假设：

  ```bash
  grep -E "kv cache group sizes|kv lcm block sizes" <engine log>
  ```

- P10 固定 896、P11 固定 1152，P1/P3/P5/6 号为 16,384；实际值写回对应的 `POOL_LCM_BLOCK_SIZE`，并保持 `POOL_PROMPT_TOKENS = lcm + 4`。
- P1/P5 的 `global_segment_size` 先写 **2GB**（与当前分支一致），**非最终值**；E2E 后按池容量/淘汰实测调整，不要当成验收常量。
- 若 `max_num_batched_tokens` 因 OOM 再降，先复测 H3；H3 不一致才改判输出前缀 / acceptance，不要直接放宽命中断言。

### 13.2 注释语言（提交前必查）

PR 代码里的注释、docstring、用户可见字符串必须用英文。文档正文可以是中文，但**代码块会被原样复制，不能带中文**。

提交前对 9 个文件的 diff 执行：

```bash
git diff --name-only upstream/main...HEAD | xargs grep -nP '[\x{4e00}-\x{9fff}]'
```

期望无输出。当前 #20757 分支已存在的遗留位置：

| 文件 | 行 | 处理 |
|---|---|---|
| `tests/e2e/pull_request/kv_pool_watch.py` | 5–9（模块 docstring） | 换成 §3 的英文 docstring |
| `tests/e2e/pull_request/kv_pool_watch.py` | `# A/B 对照用...` | `# A/B comparison: R1 cold outputs and R3 hit-round outputs` |
| `tests/e2e/pull_request/four_card/test_deepseek_v4.py` | `ASCEND_ENABLE_USE_FABRIC_MEM="0"` + `HCCL_INTRA_ROCE_ENABLE="1"` | P1 的最终路径；保留两行，注释改成 `# P1 runner uses the RoCE path; fabric-mem is unavailable.` |
| `tests/e2e/pull_request/four_card/model_runner_v2/test_spec_pp_accuracy.py` | `setdefault("ASCEND_ENABLE_USE_FABRIC_MEM", "1")` | P5 也走 RoCE；替换成 `ASCEND_ENABLE_USE_FABRIC_MEM="0"` + `HCCL_INTRA_ROCE_ENABLE="1"`，注释用 `# P5 runner uses the RoCE path; fabric-mem is unavailable.` |
| `.../model_runner_v2/test_spec_pp_accuracy.py` | 3 行 16K 预算注释 | `# 16K does not fit PP2xTP2 at 0.9; 4096 chunked prefill keeps H3.` |
| `.../context_parallel/test_deepseek_v4.py` | 2 行 16K 预算注释 | `# 16K does not fit TP2xPCP2 at 0.9; H3 holds at 4096 chunked prefill.` |
| `.../model_runner_v2/test_qwen38_pp_mtp_prefix_cache.py` | 2 行实测注释 | `# Measured: lcm=896; 16,388 -> 16,128 hits.` |

行号以本地分支为准，改行后重新 grep。只清理本 PR 的 9 个文件，不顺手改仓库其他中文注释。

### 13.3 mypy `**kwargs` 注解（pre-commit 门禁）

当前 #20757 的 pre-commit 只剩 mypy 失败：6 个 `_leg` 里的 `kwargs = dict(...)` 被 mypy 推导成 `dict[str, object]`，再 `VllmRunner(model, **kwargs)` / `DPVllmRunner(...)` 解包时报 36 条 `arg-type`。统一加显式注解即可，不改运行时逻辑：

```python
kwargs: dict[str, Any] = dict(
    ...
)
```

需要新增 `from typing import Any` 的文件（4 个）：

| 文件 | 注解位置 |
|---|---|
| `tests/e2e/pull_request/four_card/test_deepseek_v4.py` | `kwargs: dict[str, Any]`（当前 L106） |
| `tests/e2e/pull_request/four_card/model_runner_v2/test_spec_decode_data_parallel.py` | 当前 L124 |
| `tests/e2e/pull_request/four_card/context_parallel/test_deepseek_v4.py` | 当前 L155 |
| `tests/e2e/pull_request/four_card/model_runner_v2/test_spec_pp_accuracy.py` | 当前 L170 |

`test_qwen38_pp_mtp_prefix_cache.py`（L154）和 `test_glm5_3_flash.py`（L303）已存在 `Any`，只改注解。行号以 head `32754b6` 为准。

本地复跑 mypy 的最小命令：

```bash
python .github/workflows/scripts/run_mypy_parallel.py
```

判定：`ruff check` / `ruff format` / `codespell` / forbidden imports 已通过，mypy 全绿即 pre-commit 通过。

---

## 14. 提交 PR

### 14.1 在 #20757 分支提交（作者路径）

作者直接复用现有 PR 分支，不另开 PR，也不等待本地 NPU E2E：

```bash
cd vllm-ascend
git checkout feat/pool-watch-pr-full

git add tests/e2e/pull_request/kv_pool_watch.py \
        tests/e2e/conftest.py \
        tests/e2e/pull_request/four_card/test_deepseek_v4.py \
        tests/e2e/pull_request/four_card/model_runner_v2/test_spec_decode_data_parallel.py \
        tests/e2e/pull_request/four_card/model_runner_v2/test_spec_pp_accuracy.py \
        tests/e2e/pull_request/four_card/context_parallel/test_deepseek_v4.py \
        tests/e2e/pull_request/four_card/model_runner_v2/test_qwen38_pp_mtp_prefix_cache.py \
        tests/e2e/pull_request/four_card/test_glm5_3_flash.py \
        .github/workflows/scripts/estimated_times.yaml

git diff --cached --stat
git commit -s -m "test: add KV pool hit watch to A3 PR e2e cases" -m "\
Add the shared R1-R4 pool hit sequence (H1/H2/H3 + R4 isolation, exact
spec/hybrid hit-token assertion) and the A/B leg runner (run_pool_ab /
PoolABReport / KV_POOL_AB_MODE), then wire both into six A3 PR-level pool
cases (P1/P3/P5/P10/P11 plus a new four-card DSA-PCP MTP case), including
PP2xTP2 DSpark with mooncake. Update the A3 estimated_times entries."
git push
```

### 14.2 PR 正文

按 `.github/PULL_REQUEST_TEMPLATE.md` 填三项：

| 问题 | 填写内容 |
|---|---|
| What this PR does / why we need it? | 新增 PR 级 KV pool 看护 helper（**A/B 两腿**：A 开池化关本地缓存、B 关池化开本地缓存；R1 冷写 → R2/R3 命中 → R4 异 key 零命中，H1/H2/H3 + 精确命中 token 数 + A/B 精度/性能等价），接入 6 条 A3 池化用例：P1 mooncake block-key layerwise、P3 DP2×TP2 memcache、P5 PP2×TP2 DSpark mooncake、P6 TP2×PCP2 memcache、P10 Qwen3.8-27B PP2×TP2+MTP hybrid、P11 GLM-5.3-Flash dummy hybrid；同步 A3 `estimated_times` |
| Does this PR introduce _any_ user-facing change? | No. 只改 `tests/e2e/**` 与 `estimated_times.yaml` |
| How was this patch tested? | 作者完成 `py_compile` + `ruff` + `format.sh ci` + `coverage.py` 静态检查并提交 PR；具体 E2E 由验证方根据本 PR 触发和判定（见 §15） |

PR 描述里明确写：**P5 属于本 PR 的正式交付，不暂缓、不跳过；P10/P11 是后续 E2E 的重点定界项，不是作者提交 PR 的前置条件。A5 五条与 `test_config.yaml` 路由在 PR-A5；Nightly 在另外两个 PR**。

### 14.3 #20757 范围核对

推送后、回传 PR 前执行：

```bash
git diff --name-only upstream/main...HEAD
```

核对结果必须符合 §0.1 的 12 个文件，尤其确认：

- `tests/e2e/pull_request/four_card/model_runner_v2/test_spec_pp_accuracy.py` **在 diff 中**，且包含 §9 的 pool manager、`16388` 负载和 `lcm_block_size=16384`；
- diff 不含 `four_card_a5/pool/`、`two_card/pool/`、`test_config.yaml` 的 A5 路由或 `models.a5`；
- `estimated_times.yaml` 保留 P5 条目，并覆盖 P1/P3/P5/6 号/P10/P11 六个 A3 池化文件。

然后更新 PR 标题（`[Test] Add KV pool hit watch to A3 PR e2e cases`）和正文，提交 PR 链接即可。GitHub 不能原地改 head 分支名，保留 `feat/pool-watch-pr-full` 不影响合入。

---

## 15. 提交后验证与排障（内部使用，作者可跳过）

### 15.1 作者需要提供的

PR 链接、最新 commit、§13 静态检查结果。作者不需要提供 E2E job，也不需要分析失败日志。

### 15.2 CI 自动产出与人工复核边界

**判定由 §5.2 自动完成**：`run_pool_ab` 输出 `[kv_pool_ab]` 与 JSON artifact 并直接给 PASS/FAIL；人只在标签为 `ENV_BLOCKED`、或标签与实际证据明显不符时介入。下表是 CI 必须产出的证据：

| 项 | 必验内容 |
|---|---|
| 路由 | `a3-4` 覆盖六条池化用例（6 号为新增 `four_card/context_parallel/pool/`）；A5 文件不在本 PR；非池化 CP 精度文件保持原样、不计入池化验收 |
| 命中 | 每条都有 `[kv_pool]` 汇总行，按用例打印 `hit_tokens` 或 `delta ratios`，以及 R2/R3、`expected_hits`、`prompt_tokens` |
| 数值 | 非 spec：R2/R3 接近 1.0（16K 整除）或 16,383/16,384；spec/hybrid：Δhits 必须精确等于 `expected_hits_total`（`replicas=1` 时等于 `expected_hits`）；P5 在 `16388/lcm=16384` 下必须为 16,384 |
| 负向 | R4 必须为 0 |
| 内容 | H3 仅 P10 启用逐 token；P1/P3/P5/6 号/P11 关闭 H3，仍比对答案/前缀；原有用例断言（output prefix / acceptance / GSM8K / align 探针 / 5959）不回归 |
| A/B | 6 条都输出 `[kv_pool_ab]`（含 `local_hit_tokens`）；B 腿本地 prefix cache 命中 Δ>0；A/B 精度等价（P10 逐 token + 答案；P1/P3/P5/6 号只比答案/前缀；P11 比结构）；6 条性能均按吞吐 0.85 判据（90% 部分命中、预热 2 轮 × 2 条 + sleep 1s + 正式 32 条并发 16） |
| P5 阻塞定界 | 分别核对 mooncake put、`TransferEngine`、master `Keys:`、`kvpool hit tokens` 与指标快照差值，区分写池失败和 lcm 裁剪，不得只看最终 H1 |
| 资源 | 无 NPU 内存泄漏、池进程正常退出、单条 ≤25 min；超时与降级处理由我们判定，不由作者自行删用例或减断言 |

### 15.3 失败定位

| 失败现象 | 优先怀疑 | 修复动作 |
|---|---|---|
| 用例未被调度 | `estimated_times.yaml` 缺条目或 JSON/YAML 格式错 | 按 §5 更新；本地跑 `coverage.py` |
| 启动即失败，日志有 `-3004` / `107020` / `107023` | 池后端或设备链路 | 由我们重跑排除偶发并保留完整现场；稳定复现时登记阻塞，不由作者自行去掉池化或降低断言 |
| `Initialize mooncake failed` / `feature not support` / `aclrtReserveMemAddress` / 32 TiB（P1/P5） | 误开了 fabric-mem；P1/P5 当前只有 RoCE 路径能通过 | 确认 `ASCEND_ENABLE_USE_FABRIC_MEM="0"` + `HCCL_INTRA_ROCE_ENABLE="1"`，不要用 `setdefault(1)` |
| P1/P5 RoCE 建链失败 / `-800` | `HCCL_INTRA_ROCE_ENABLE` 未开，或 `ASCEND_ENABLE_USE_FABRIC_MEM` 被外部置 1 | 确认模块顶部是 `FABRIC_MEM=0` + `ROCE=1`；不要切回 fabric-mem |
| `H1 failed: no external hit` | 本地 prefix cache 未关；prompt 未达 block 粒度；hybrid 未 reset | 普通用例核对 §0.3 三条硬规则；hybrid 核对 `reset_local_cache=True` |
| `H2 failed: hit tokens Δ... != expected ...` | `lcm_block_size` 填错；prompt 正好落在 lcm 边界 | grep `kv lcm block sizes`（见 §12），把 prompt 改成 `lcm + 4` |
| `H2 failed: delta hit ratio ...`（非 spec） | prompt 非块对齐或池容量/淘汰 | 检查 prompt 长度、`block_size`、池 `dram.size` |
| `H3 failed: output differs` | 池加载数据损坏（高优）；hybrid 少了 state copy | 保留现场；确认是 layerwise（after-layer-load 拷贝）还是非 layerwise（`load_async=false`），再按需去 spec/降并发做二分 |
| `PerfUnstable: perf samples unstable` | 采样噪声、预热不足或 KV 紧张导致 partial hit；消息里现在带 `samples_ms` | 先看样本序列：前几轮慢→加预热；周期性 1.5×→查 partial hit/KV；连续两次 `(max-min)/mean > 10%` 按 `ENV_BLOCKED` 阻断 |
| 4×18K 性能段 OOM（P5/P6） | 90% 部分命中使 `max_model_len` 增加约 11%，并发放大 KV | 并发已降到 2；仍 OOM 时由我们决定该用例是否回退 100% 命中，不降 `max_model_len` |
| `Engine core initialization failed`，`KV cache ... larger than available` | 16K 下 `gpu_memory_utilization` 太低或 `max_num_batched_tokens` 过大 | 提到 0.9；P5/P6 在 4 卡 PP/PCP 下固定 `max_num_batched_tokens=4096`（§12），不要降 `max_model_len`；其他用例预算 = lcm 可复用整块数 |
| `AssertionError: Stat logging disabled` | 漏传 `disable_log_stats=False` | 补参数 |
| `reset_local_cache requires ...` | 对 `DPVllmRunner` 用了 `reset_local_cache=True` | hybrid 用例都用 `VllmRunner`；DP 用例不要开 |
| P11 `use_replayssm` 相关报错 | RecoverSSM 与 align 冲突 | 确认 `use_replayssm=False` |
| P10 align 探针失败 | PP + Mamba 组合回归 | 由我们先确认原探针在不加池化时是否通过，再定位池化侧；任何替代见证或降级都需另行确认，不能删除 P10 验收 |
| P5 `put failed` / `TransferEngine connect EL0003` | 写池失败：PP2×TP2 mooncake 写池或 RoCE 链路失败 | 核对 `HCCL_INTRA_ROCE_ENABLE=1` 是否生效、master `Keys:` 和 put/get 错误链；写池未成功时不能把 H1=0 归因于 lcm |
| P5 put 成功但 `Δhits=0` | lcm 裁剪：实际 lcm 与常量不符或读池路径失败 | 核对 `kv lcm block sizes`、`kvpool hit tokens` 和 R2 快照差值；保持精确断言，由我们决定下一步修复 |

### 15.4 验收口径

- 六条用例全部通过；P5 不允许 `skip`/`xfail`/只保留原精度/改放其他 PR。
- 每条都跑 A/B（B → A），精度按 §2.4 等价判定；性能按 §2.5 的相对门禁（90% 部分命中、预热 2 轮 × 2 条 + sleep 1s + 正式 32 条、并发 16，只比吞吐 0.85）；B 腿缺数据不得用 A 腿或历史值代替。
- `[kv_pool_ab]` 只能是 §2.8 的五种标签；任何非 `PASS`（含 `ENV_BLOCKED`）都阻断 job，汇总单独归类。
- 每条命中用例都有 `[kv_pool]` 行且 R4 = 0；P5 的 R2/R3 精确命中 16,384 tokens。
- H3：仅 P10 必过；P1/P3/P5/6 号/P11 用 `check_output=False`，由线上 P6 / Nightly 承担。
- 答案：P1/P3/P5/6 号/P10 必须为 8；P11 dummy 不做语义断言。
- 原有断言零回归，P5 的 GSM8K 与 acceptance 必须通过。
- PR-A3 合入后，PR-A5 与 Nightly-A3 才能基于 helper 开发。

---

## 16. 交付分工：作者提交 PR，我们触发并判定 E2E

### 16.1 作者

按 §3–§11 改 9 个文件，按 §13 自检，按 §14 提交。不承担 E2E 前置验证、CI 触发或失败定界；未经确认不得删用例、改后端、加 `skip`/`xfail`、缩负载或放宽断言。

### 16.2 我们

按最新 commit 触发 E2E，收集 job、pytest、引擎与池后端日志，复核 §5.2 的自动判定；只在 `ENV_BLOCKED` 或标签与证据不符时介入。需要修正时给出明确修改项，作者更新后基于新 commit 重验。