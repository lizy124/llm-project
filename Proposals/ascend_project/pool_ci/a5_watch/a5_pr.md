# PR-A5 池化看护：代码改动与提交说明

> 更新时间：2026-11-23（可直接照抄修改现有 PR #22953；精度/性能口径对齐 #22849 合入版）
> 范围：**只覆盖 PR-A5**。`kv_pool_watch.py` 已随 #22849 合入，本 PR **不新增、不修改**该文件，直接 import。
> 总纲：[pool_pr_nightly_weekly.md](./pool_pr_nightly_weekly.md) §0.4、§3.2；PR 分析：[pr_level_pool_watch.md](../01_pr/pr_level_pool_watch.md) §5。
> 编号：本文统一用 **Px**（P1–P11，与总纲 §3.2 一致）。
> 目标：作者按本文新增 4 个测试文件 + 3 个 `__init__.py` + 改 4 个 CI 配置即可完成 PR；E2E 由我们触发和判定。
> 2026-11-23 实测修正：4 卡 a5-4 上权重占满 119.8/123.25 GiB，P4 暂缓；权重统一改为 **`deepseek-ai/DeepSeek-V4.1-Flash-1017`（FP8）**。**P2 = DP8×TP1**（对齐 #22258），**P7/P8 = TP8**，均走 a5-8；`quantization=deepseek_v4_fp8`、`tokenizer_mode=deepseek_v41`、`engram_config` 同步调整。证据见 §10.4。
> A5 数据面约束：不能用 `device_sdma`（A3 本地 DMA，绕过 UB）；A5 走 `device_urma`（配 `TEST_MF_TRANSPORT_FULL_MESH=1`）或 `device_uboe` + 独占 MetaService。

**PR-A5 = A5 4 条池化用例（P2、P7、P8、P9）+ A5 路由/分区 + `curated_tests.a5` + A5 `estimated_times` + `models.a5`（V4.1/Qwen）；P4 暂缓。**

**本 PR 不包含**：`tests/e2e/pull_request/four_card_a5/pool/test_deepseek_v4_1_pool_mooncake.py`（P4 暂缓）、`tests/e2e/pull_request/kv_pool_watch.py`、`tests/e2e/conftest.py`、`tests/e2e/common/single_node/pool_watch.py`、`tests/e2e/common/single_node/kv_pool_runtime.py`、Nightly YAML、A3 用例文件、任何 `vllm_ascend/**` 产品代码。

---

## 作者修改现有 PR #22953 的步骤

> 当前 PR 是 4 卡版本且包含 P4；按下面 7 步改完再重跑，不要直接沿用旧代码。

1. **权重与拓扑**：三个用例的 `MODEL` 改为 `deepseek-ai/DeepSeek-V4.1-Flash-1017`，`quantization="deepseek_v4_fp8"`、`tokenizer_mode="deepseek_v41"`、`engram_config={"cpu_offload": True, "dp_shared_memory": True}`；**P2 改 DP8×TP1**（`DPVllmRunner`、`data_parallel_size=8`、`tensor_parallel_size=1`、`replicas=8`、`CASE_NAME=dsv4_1_dp8_dspark_mooncake`），**P7/P8 保持 TP8**（`VllmRunner`、`tensor_parallel_size=8`）。
2. **删除 P4 文件**：从 PR 移除 `tests/e2e/pull_request/four_card_a5/pool/test_deepseek_v4_1_pool_mooncake.py`（暂缓，不进入本 PR）。
3. **runner_label.json 只补 a5-8**：当前 PR 已有 a5-4/a5-2，**不要重复添加 a5-2**；只新增 `linux-aarch64-a5-8`（`npu_num: 8`）。
4. **test_config.yaml**：`four_card_a5 → a5-8`；新增 `a5-8` 分区；`curated_tests.a5` **删除 P4**，保留 P2/P7/P8 三条。
5. **estimated_times.yaml**：删除 P4 那条，保留 P2/P7/P8/P9 四条。
6. **P9 权重（runner 侧，不是 PR 代码）**：在 a5-2 runner 上补齐 Qwen3.8-27B w8a8 的 safetensors；当前离线路径是 `/root/.cache/modelscope/hub/models/Eco-Tech/Qwen3___8-27B-w8a8`。
7. **重新触发 4 条**：P2/P7/P8 走 a5-8，P9 走 a5-2；P4 不再触发。

---

## 0. 五分钟版

### 0.1 文件清单（11 个文件）

| # | 文件 | 动作 | 作用 |
|---|---|---|---|
| 1 | `tests/e2e/pull_request/four_card_a5/__init__.py` | 新增/保留 | 父包标记（当前 PR 已存在则保留） |
| 2 | `tests/e2e/pull_request/four_card_a5/pool/__init__.py` | 新增 | 包标记 |
| 3 | `tests/e2e/pull_request/four_card_a5/pool/test_deepseek_v4_1_pool.py` | 新增 | **P2** DSV4.1-Flash DP8×TP1 + DSpark5 × mooncake 非 layerwise（`deepseek-ai/DeepSeek-V4.1-Flash-1017`） |
| 4 | `tests/e2e/pull_request/four_card_a5/pool/test_pool_ssd_hit.py` | 新增 | **P7** DSV4.1-Flash memcache GVA layerwise + SSD 命中（`KV_POOL_SSD_ENABLE` 默认关） |
| 5 | `tests/e2e/pull_request/four_card_a5/pool/test_pool_perf.py` | 新增 | **P8** DSV4.1-Flash memcache GVA layerwise 性能 smoke |
| 6 | `tests/e2e/pull_request/two_card/pool/__init__.py` | 新增 | 包标记 |
| 7 | `tests/e2e/pull_request/two_card/pool/test_qwen38_mamba_pool.py` | 新增 | **P9** Qwen3.8-27B TP2 × memcache，hybrid Mamba |
| 8 | `.github/workflows/scripts/test_config.yaml` | 修改 | `a5-8`/`a5-2` 分区、`four_card_a5 → a5-8`、`two_card/pool → a5-2` 路由、`curated_tests.a5` |
| 9 | `.github/workflows/scripts/estimated_times.yaml` | 修改 | A5 四条用例耗时 |
| 10 | `.github/workflows/scripts/runner_label.json` | 修改 | 补 `linux-aarch64-a5-8`（`a5-2` 已有，勿重复） |
| 11 | `.github/workflows/misc/model_dataset_list.json` | 修改 | `models.a5` 增加 `deepseek-ai/DeepSeek-V4.1-Flash-1017`、Qwen3.8-27B |

### 0.2 后端、拓扑与关键开关

| # | 用例 | 平台 | 后端 / 模式 | 关键开关 |
|---|---|---|---|---|
| P2 | DSV4.1-Flash **DP8×TP1** + DSpark5（`deepseek-ai/DeepSeek-V4.1-Flash-1017`） | A5 8 卡 | mooncake / 非 layerwise | `DPVllmRunner`、`replicas=8`、`quantization=deepseek_v4_fp8`、`tokenizer_mode=deepseek_v41`、`engram_config`、`check_output=False` |
| P4 | DSV4.1-Flash DP4×TP1 + DSpark5 | **暂缓** | mooncake / 非 layerwise | 4 卡 OOM；DP 覆盖由 P2 的 DP8×TP1 承担 |
| P7 | DSV4.1-Flash 单机 TP8（`deepseek-ai/DeepSeek-V4.1-Flash-1017`） | A5 8 卡 | memcache / **GVA layerwise** + SSD（开关默认关） | `quantization=deepseek_v4_fp8`、`tokenizer_mode=deepseek_v41`、`engram_config`；默认 co-located DRAM；`KV_POOL_SSD_ENABLE=1` 才走 standalone + UBSIO、`use_layerwise=true` |
| P8 | DSV4.1-Flash TP8（`deepseek-ai/DeepSeek-V4.1-Flash-1017`） | A5 8 卡 | memcache / **GVA layerwise** | `quantization=deepseek_v4_fp8`、`tokenizer_mode=deepseek_v41`、`engram_config`、`use_layerwise=true`、`enable_prefix_caching=False` |
| P9 | Qwen3.8-27B TP2 非 spec | A5 2 卡 | memcache / 非 layerwise | `mamba_cache_mode="align"`、`load_async=false`、`reset_prefix_cache(reset_connector=False)`、runner 需缓存完整权重 |

### 0.3 硬规则

1. 普通命中用例显式 `enable_prefix_caching=False`；P9 hybrid 例外，必须开启并每轮 `reset_prefix_cache(reset_connector=False)`。
2. `disable_log_stats=False`，否则 `LLM.get_metrics()` 断言失败。
3. 只读**快照差值**，禁止累计值。
4. **H3 只在串行（`replicas=1`）下断言**：冷轮和命中轮都串行；并发/DP 多副本轮只断言 H1/H2/R4。DSpark（P2；P4 暂缓）`check_output=False` 不做 H3，可用 4,096 chunked prefill；H3 用例的 `max_num_batched_tokens` 按显存实测设置，16,388 的 prompt 可复用 16,384 token。
5. **SSD 判据不读 `memcache_get_hits_ssd_total`**。GVA layerwise 走 Query + `batch_get_into` 直接 G2L，MetaService 的 `Get/BatchGet` 计数为 0，该指标结构性恒 0。SSD 开关打开时按 §5 的 `evict/rewarm/ubs_io` 指标组合判定；默认关闭时只跑 layerwise DRAM 命中。
6. **Engram 共享内存**：P2 是 DP8，`engram_config` 用 `{"cpu_offload": True, "dp_shared_memory": True}`，需要容器 `--ipc=host`；P7/P8 是 TP8（DP=1），用 `dp_shared_memory=False`，不依赖 ipc host。

### 0.4 统一精度与性能规则（与 #22849 合入版一致）

**精度**：

- 精度段一律用 `build_pool_accuracy_prompt()` 生成长自然语言 prompt（事实在被缓存前缀内重复 10 次、末尾提问），R1/R2/R3 的答案都必须等于 **`POOL_SECRET`（合入版为 `8`）**。
- H3 由 `run_pool_hit_sequence(check_output=True)` 断言 R1 与 R2/R3 逐 token 一致；串行轮断言，DP 多副本轮只断言 H1/H2/R4。
- DSpark（P2；P4 暂缓）`check_output=False` 关 H3，只比 `POOL_SECRET` 答案；P7/P8 要求 H3；P9 要求 H3 + `POOL_SECRET` 答案。

**性能（A/B 相对门禁）**：

- B 腿（本地命中）先跑，A 腿（池命中）后跑，两腿间隔 10s；只看 **input token throughput**（合入 harness 不采 TTFT/TPOT）；`throughput_A < throughput_B × 0.85` 判失败（`AB_THROUGHPUT_LIMIT=0.85`）。
- 性能段用 90% 部分命中：16K lcm 用例用 `POOL_PERF_PROMPT_TOKENS = 2*lcm + 2*lcm//9`（32,768/36,408）；P9 的 lcm=896，按 18 个 lcm 块放大到 16K 级：`18*lcm + 18*lcm//9`（16,128/17,920）。
- 每个引擎 warmup 2 轮 × 2 请求 → settle 1s → 计时 32 请求、并发 16（`AB_CONCURRENCY=16`，两波）。
- B 腿必须先验到本地命中（`vllm:prefix_cache_hits` Δ>0），否则 `CONTROL_DEFECT`；A/B 输出逐 token 一致由 `token_identity` 控制，DSpark 设 `False`。
- `gate` 默认 `True`，4 条全部门禁，无例外；`KV_POOL_AB_MODE=record` 不再免阻断，任何非 `PASS` 标签都 raise。

---

## 1. PR 元信息

| 项 | 内容 |
|---|---|
| base | #22849 合入后的 `upstream/main`（merge commit `eede5ad9`） |
| 建议分支名 | `feat/pool-watch-a5` |
| PR 标题 | `[Test] Add KV pool A/B hit watch to A5 PR e2e cases` |
| 变更文件 | §0.1 的 11 个文件 |
| 影响范围 | 仅 `tests/e2e/**` 与 `.github/workflows/**`，不涉及 `vllm_ascend/**` |
| 合并顺序 | 第 2 个合；依赖 #22849 的 helper；与 Nightly-A3 可并行 |

---

## 2. 前置检查（helper 已合入，直接 import）

```bash
cd vllm-ascend
git fetch upstream
git log -1 --oneline
git merge-base --is-ancestor eede5ad9 HEAD && echo "helper present"
grep -n "def run_pool_ab\|def run_pool_hit_sequence\|def build_pool_accuracy_prompt\|^POOL_SECRET" \
  tests/e2e/pull_request/kv_pool_watch.py
```

本 PR 只消费以下符号，**不要复制或修改**：

| 符号 | 签名 / 值 | 用途 |
|---|---|---|
| `run_pool_ab` | `(case_name, build_leg, accuracy, hit=None, *, prompt_tokens, prompt_ids=None, perf_prompt_tokens=None, max_tokens=POOL_MAX_TOKENS(16), token_identity=True, perf_reset_local=False, gate=True, pool_first=False)` | A/B 两腿运行器 |
| `run_pool_hit_sequence` | `(runner, *, block_size, prompt_tokens, prompt_ids=None, replicas=1, max_tokens=16, lcm_block_size=None, expected_hit_tokens=None, reset_local_cache=False, check_output=True, answer_secret=None, tolerance=0.9, tag="")` | R1–R4 主序列 |
| `build_pool_accuracy_prompt` | `(tokenizer, target_tokens, max_model_len, secret=POOL_SECRET)` | 长自然语言精度 prompt |
| `POOL_SECRET` | `"8"` | 冷/热答案 |
| `PoolABReport` | `case / a / b / verdict / label` | 报告与标签 |
| `VllmRunner.get_metrics` / `DPVllmRunner.get_metrics` | `list[Any]` / `dict[str, float]` | 池化指标（DP 跨 rank 求和；统一走 helper 的 `snapshot_metrics`） |

> **不要**把 `kv_pool_watch.py` 带进本 PR；不要在用例内另写 H1/H2/H3 断言。

---

## 3. P2：DSV4.1-Flash DP8×TP1 + DSpark5 × mooncake

文件：`tests/e2e/pull_request/four_card_a5/pool/test_deepseek_v4_1_pool.py`（新建，整文件可直接使用）

```python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Pool A/B watch for DeepSeek-V4.1-Flash DP8 x TP1 + DSpark5 on eight A5 dies."""

import os
from contextlib import ExitStack, contextmanager
from typing import Any
from unittest.mock import patch

import pytest
from transformers import AutoTokenizer
from vllm import SamplingParams
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kv_pool.config import MooncakeKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMooncakeManager
from tests.e2e.conftest import DPVllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.kv_pool_watch import (
    POOL_SECRET,
    build_pool_accuracy_prompt,
    run_pool_ab,
    run_pool_hit_sequence,
)

MODEL = os.environ.get(
    "DEEPSEEK_V4_1_FLASH_MODEL_PATH",
    "deepseek-ai/DeepSeek-V4.1-Flash-1017",
)

DATA_PARALLEL_SIZE = 8
TENSOR_PARALLEL_SIZE = 1
NUM_SPECULATIVE_TOKENS = 5
POOL_LCM_BLOCK_SIZE = 16384
POOL_PROMPT_TOKENS = POOL_LCM_BLOCK_SIZE + 4
# Two lcm blocks plus a tail -> 32,768 / 36,408 = 90% partial hit.
POOL_PERF_PROMPT_TOKENS = 2 * POOL_LCM_BLOCK_SIZE + 2 * POOL_LCM_BLOCK_SIZE // 9
POOL_MAX_MODEL_LEN = max(POOL_PROMPT_TOKENS, POOL_PERF_PROMPT_TOKENS) + 128
# Keep 4,096 chunked prefill on a5-8; DSpark still yields 16,384 reusable tokens.
POOL_BATCHED_TOKENS = 4096
CASE_NAME = "dsv4_1_dp8_dspark_mooncake"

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
            "global_segment_size": "5GB",
            "local_buffer_size": "5GB",
            "preferred_segment": False,
            "prefer_alloc_in_same_node": True,
        },
        master_port=get_open_port(),
        metrics_port=get_open_port(),
    )


@contextmanager
def _leg(use_pool: bool, case_name: str):
    """Leg A enables the mooncake pool; leg B keeps everything else identical."""
    with ExitStack() as stack:
        kwargs: dict[str, Any] = dict(
            data_parallel_size=DATA_PARALLEL_SIZE,
            tensor_parallel_size=TENSOR_PARALLEL_SIZE,
            enable_expert_parallel=True,
            max_model_len=POOL_MAX_MODEL_LEN,
            max_num_batched_tokens=POOL_BATCHED_TOKENS,
            max_num_seqs=64,
            tokenizer_mode="deepseek_v41",
            block_size=128,
            gpu_memory_utilization=0.9,
            quantization="deepseek_v4_fp8",
            engram_config={"cpu_offload": True, "dp_shared_memory": True},
            additional_config={"multistream_overlap_shared_expert": True, "combine_quant_mode": 4},
            compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"},
            enable_prefix_caching=not use_pool,
            disable_log_stats=False,
            speculative_config={
                "method": "dspark",
                "num_speculative_tokens": NUM_SPECULATIVE_TOKENS,
            },
        )
        if use_pool:
            pool = stack.enter_context(SingleNodeMooncakeManager(_build_mooncake_pool_config(), case_name))
            stack.enter_context(patch.dict(os.environ, pool.server_envs))
            kwargs["kv_transfer_config"] = POOL_KV_TRANSFER_CONFIG
        print(f"[kv_pool_leg] {case_name} pool={use_pool}", flush=True)
        yield stack.enter_context(DPVllmRunner(MODEL, **kwargs))


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="prefix_caching,dspark",
    parallel="DP,TP,EP",
    deploy="pd_mix",
    hardware="A5",
    quantization="FP8",
    graph_mode="full_decode_only",
)
@patch.dict(
    os.environ,
    {
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "PYTHONHASHSEED": "0",
        # DP8 settings mirrored from PR #22258's known-good A5 config.
        "HCCL_OP_EXPANSION_MODE": "CCU_SCHED",
        "HCCL_BUFFSIZE": "1600",
        "HCCL_CONNECT_TIMEOUT": "1200",
        "HCCL_EXEC_TIMEOUT": "2040",
        "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3000",
        "OMP_PROC_BIND": "false",
        "OMP_NUM_THREADS": "10",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    },
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_deepseek_v4_1_flash_dp8_tp1_dspark_pool_watch() -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    prompt_ids = build_pool_accuracy_prompt(tokenizer, POOL_PROMPT_TOKENS, POOL_MAX_MODEL_LEN)

    def _accuracy(runner) -> None:
        sampling = SamplingParams(temperature=0.0, max_tokens=16)
        outputs = runner.generate(["Hello, my name is"], sampling)
        assert outputs and outputs[0][1] and outputs[0][1][0].strip()

    def _hit(runner) -> dict:
        return run_pool_hit_sequence(
            runner,
            block_size=128,
            prompt_tokens=POOL_PROMPT_TOKENS,
            prompt_ids=prompt_ids,
            replicas=DATA_PARALLEL_SIZE,
            lcm_block_size=POOL_LCM_BLOCK_SIZE,
            check_output=False,
            answer_secret=POOL_SECRET,
            tag="P2",
        )

    run_pool_ab(
        case_name=CASE_NAME,
        build_leg=_leg,
        accuracy=_accuracy,
        hit=_hit,
        prompt_tokens=POOL_PROMPT_TOKENS,
        prompt_ids=prompt_ids,
        perf_prompt_tokens=POOL_PERF_PROMPT_TOKENS,
        token_identity=False,
    )
```

**自检**：`check_output=False`（DSpark 冷/热 token 不逐位可比）；`replicas=8` 覆盖 8 个 DP rank；`answer_secret=POOL_SECRET` 覆盖 R1/R2/R3 答案；`token_identity=False` 关闭 A/B token 对比；`dp_shared_memory=True` 需要容器 `--ipc=host`，CI 不具备时改为 `false` 或申请 ipc host。

---

## 4. P4：DSV4.1-Flash DP4×TP1 × mooncake（暂缓，不进入本 PR）

文件：`tests/e2e/pull_request/four_card_a5/pool/test_deepseek_v4_1_pool_mooncake.py`（暂缓，不进入本 PR；以下代码仅存档）

> **暂缓原因（2026-11-23 E2E）**：a5-4 上 4 个 DP rank 全部 OOM（`119.86/123.25 GiB`，剩余 <2 GiB）；TP1 每个 rank 放全量权重。即使换 8 卡，DP4×TP8 需要 32 die，不可行。后续 DP 方案需另设计（例如换更小模型或独立 DP 资源池）。
>
> **本节代码使用旧 `Eco-Tech/DeepSeek-V4.1-Flash-w8a8` + DP4×TP1，仅存档，不要提交**；DP8 覆盖见 P2。

```python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Pool A/B watch for DeepSeek-V4.1-Flash DP4 x TP1 + DSpark5 on four A5 dies."""

import os
from contextlib import ExitStack, contextmanager
from typing import Any
from unittest.mock import patch

import pytest
from transformers import AutoTokenizer
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kv_pool.config import MooncakeKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMooncakeManager
from tests.e2e.conftest import DPVllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.kv_pool_watch import (
    POOL_SECRET,
    build_pool_accuracy_prompt,
    run_pool_ab,
    run_pool_hit_sequence,
)

MODEL = os.environ.get(
    "DEEPSEEK_V4_1_FLASH_MODEL_PATH",
    "Eco-Tech/DeepSeek-V4.1-Flash-w8a8",
)

DATA_PARALLEL_SIZE = 4
TENSOR_PARALLEL_SIZE = 1
NUM_SPECULATIVE_TOKENS = 5
POOL_LCM_BLOCK_SIZE = 16384
POOL_PROMPT_TOKENS = POOL_LCM_BLOCK_SIZE + 4
POOL_PERF_PROMPT_TOKENS = 2 * POOL_LCM_BLOCK_SIZE + 2 * POOL_LCM_BLOCK_SIZE // 9
POOL_MAX_MODEL_LEN = max(POOL_PROMPT_TOKENS, POOL_PERF_PROMPT_TOKENS) + 128
POOL_BATCHED_TOKENS = 4096
CASE_NAME = "dsv4_1_dp4_tp1_dspark_mooncake"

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
            "global_segment_size": "5GB",
            "local_buffer_size": "5GB",
            "preferred_segment": False,
            "prefer_alloc_in_same_node": True,
        },
        master_port=get_open_port(),
        metrics_port=get_open_port(),
    )


@contextmanager
def _leg(use_pool: bool, case_name: str):
    with ExitStack() as stack:
        kwargs: dict[str, Any] = dict(
            data_parallel_size=DATA_PARALLEL_SIZE,
            tensor_parallel_size=TENSOR_PARALLEL_SIZE,
            enable_expert_parallel=True,
            max_model_len=POOL_MAX_MODEL_LEN,
            max_num_batched_tokens=POOL_BATCHED_TOKENS,
            tokenizer_mode="deepseek_v4",
            block_size=128,
            gpu_memory_utilization=0.9,
            quantization="ascend",
            enable_prefix_caching=not use_pool,
            disable_log_stats=False,
            speculative_config={
                "method": "dspark",
                "num_speculative_tokens": NUM_SPECULATIVE_TOKENS,
                "enforce_eager": True,
            },
            attention_config={"indexer_kv_dtype": "int8"},
        )
        if use_pool:
            pool = stack.enter_context(SingleNodeMooncakeManager(_build_mooncake_pool_config(), case_name))
            stack.enter_context(patch.dict(os.environ, pool.server_envs))
            kwargs["kv_transfer_config"] = POOL_KV_TRANSFER_CONFIG
        print(f"[kv_pool_leg] {case_name} pool={use_pool}", flush=True)
        yield stack.enter_context(DPVllmRunner(MODEL, **kwargs))


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="prefix_caching,dspark",
    parallel="DP,TP,EP",
    deploy="pd_mix",
    hardware="A5",
    quantization="W8A8",
    graph_mode="full_decode_only",
)
@patch.dict(
    os.environ,
    {
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "PYTHONHASHSEED": "0",
    },
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_deepseek_v4_1_flash_dp4_tp1_dspark_pool_watch() -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    prompt_ids = build_pool_accuracy_prompt(tokenizer, POOL_PROMPT_TOKENS, POOL_MAX_MODEL_LEN)

    def _accuracy(runner) -> None:
        outputs = runner.generate_greedy(["Hello, my name is"], 16)
        assert outputs and outputs[0][0] and outputs[0][1].strip()

    def _hit(runner) -> dict:
        return run_pool_hit_sequence(
            runner,
            block_size=128,
            prompt_tokens=POOL_PROMPT_TOKENS,
            prompt_ids=prompt_ids,
            replicas=DATA_PARALLEL_SIZE,
            lcm_block_size=POOL_LCM_BLOCK_SIZE,
            check_output=False,
            answer_secret=POOL_SECRET,
            tag="P4",
        )

    run_pool_ab(
        case_name=CASE_NAME,
        build_leg=_leg,
        accuracy=_accuracy,
        hit=_hit,
        prompt_tokens=POOL_PROMPT_TOKENS,
        prompt_ids=prompt_ids,
        perf_prompt_tokens=POOL_PERF_PROMPT_TOKENS,
        token_identity=False,
    )
```

**自检**：`replicas=4` 让同一 prompt 覆盖 4 个 DP rank，命中数按 `4 × 16,384` 断言；DP 指标必须走 `DPVllmRunner.get_metrics()`；不要在 P4 里用 `reset_local_cache`（DP runner 不暴露 `.model`）。

---

## 5. P7：DSV4.1-Flash memcache GVA layerwise + SSD 命中

文件：`tests/e2e/pull_request/four_card_a5/pool/test_pool_ssd_hit.py`（新建，整文件可直接使用）

> 默认关闭 SSD 时，本用例与 P8 一样覆盖 layerwise DRAM 命中 + A/B 性能门禁；只有 `KV_POOL_SSD_ENABLE=1` 才转为 SSD 专项。

```python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Pool A/B watch for DeepSeek-V4.1-Flash memcache GVA layerwise + optional SSD.

The SSD tier is behind ``KV_POOL_SSD_ENABLE`` (default off): the standalone
memcache runtime it needs is not in the #22849 base yet. With the switch off
the case still runs the layerwise DRAM hit sequence and the A/B perf gate.
"""

import os
from contextlib import ExitStack, contextmanager
from typing import Any
from unittest.mock import patch

import pytest
import requests
from transformers import AutoTokenizer
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kv_pool.config import MemcacheKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMemcacheManager
from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.kv_pool_watch import (
    POOL_SECRET,
    build_pool_accuracy_prompt,
    build_pool_prompts,
    run_pool_ab,
    run_pool_hit_sequence,
)

MODEL = os.environ.get(
    "DEEPSEEK_V4_1_FLASH_MODEL_PATH",
    "deepseek-ai/DeepSeek-V4.1-Flash-1017",
)
SSD_DEV = os.environ.get("KV_POOL_SSD_DEV", "/dev/loop0")
SSD_ENABLED = os.environ.get("KV_POOL_SSD_ENABLE", "0").lower() in ("1", "true", "yes", "on")
METRICS_PORT = get_open_port()

TENSOR_PARALLEL_SIZE = 8
POOL_PROMPT_TOKENS = 16388
POOL_PERF_PROMPT_TOKENS = 2 * 16384 + 2 * 16384 // 9
POOL_MAX_MODEL_LEN = max(POOL_PROMPT_TOKENS, POOL_PERF_PROMPT_TOKENS) + 128
POOL_BATCHED_TOKENS = 16384
SSD_PREFIX_COUNT = 8
SSD_MAIN_REQUESTS = 32
CASE_NAME = "dsv4_1_memcache_layerwise_ssd"

POOL_KV_TRANSFER_CONFIG = {
    "kv_connector": "AscendStoreConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
        "backend": "memcache",
        "lookup_rpc_port": "1",
        "use_layerwise": True,
    },
}


def _build_memcache_pool_config() -> MemcacheKVPoolConfig:
    if not SSD_ENABLED:
        # Default path: co-located DRAM, valid on the #22849 base.
        return MemcacheKVPoolConfig(
            meta_service_port=get_open_port(),
            config_store_port=get_open_port(),
            config={
                "meta": {"ock.mmc.log_level": "error"},
                "local": {
                    "ock.mmc.log_level": "error",
                    "ock.mmc.local_service.world_size": 256,
                    "ock.mmc.local_service.protocol": "device_urma",
                    "ock.mmc.local_service.dram.size": "10GB",
                },
            },
        )
    # SSD path: requires the Nightly-A3 standalone runtime (mode/metrics_port).
    return MemcacheKVPoolConfig(
        meta_service_port=get_open_port(),
        config_store_port=get_open_port(),
        metrics_port=METRICS_PORT,
        mode="standalone",
        config={
            "meta": {"ock.mmc.log_level": "error"},
            "local": {
                "ock.mmc.log_level": "error",
                "ock.mmc.local_service.world_size": 256,
                "ock.mmc.local_service.protocol": "device_urma",
                "ock.mmc.local_service.dram.size": "0GB",
            },
            "standalone": {
                "ock.mmc.log_level": "error",
                "ock.mmc.local_service.world_size": 256,
                "ock.mmc.local_service.protocol": "device_urma",
                "ock.mmc.local_service.dram.size": "10GB",
                "ock.mmc.local_service.storage.enabled": "true",
                "ubsio.disk.path": SSD_DEV,
                "ubsio.mem.size_in_gb": 10,
                "ubsio.standalone.device_count": 1,
            },
        },
    )


@contextmanager
def _leg(use_pool: bool, case_name: str):
    with ExitStack() as stack:
        kwargs: dict[str, Any] = dict(
            tensor_parallel_size=TENSOR_PARALLEL_SIZE,
            enable_expert_parallel=True,
            max_model_len=POOL_MAX_MODEL_LEN,
            max_num_batched_tokens=POOL_BATCHED_TOKENS,
            max_num_seqs=64,
            tokenizer_mode="deepseek_v41",
            block_size=128,
            distributed_executor_backend="mp",
            gpu_memory_utilization=0.9,
            quantization="deepseek_v4_fp8",
            engram_config={"cpu_offload": True, "dp_shared_memory": False},
            additional_config={"multistream_overlap_shared_expert": True, "combine_quant_mode": 4},
            compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"},
            enable_prefix_caching=not use_pool,
            disable_log_stats=False,
        )
        if use_pool:
            pool = stack.enter_context(SingleNodeMemcacheManager(_build_memcache_pool_config(), case_name))
            stack.enter_context(patch.dict(os.environ, pool.server_envs))
            kwargs["kv_transfer_config"] = POOL_KV_TRANSFER_CONFIG
        print(f"[kv_pool_leg] {case_name} pool={use_pool}", flush=True)
        yield stack.enter_context(VllmRunner(MODEL, **kwargs))


def _read_pool_metrics() -> dict[str, float]:
    text = requests.get(f"http://127.0.0.1:{METRICS_PORT}/metrics", timeout=30).text
    values: dict[str, float] = {}
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        name, _, value = line.rpartition(" ")
        values[name.strip()] = float(value)
    return values


def _ssd_prompts(count: int, tokens: int) -> list[list[int]]:
    base, _ = build_pool_prompts(tokens)
    return [[1000 + 7 * index] + base[1:] for index in range(count)]


def _metric(metrics: dict[str, float], *names: str) -> float:
    for name in names:
        if name in metrics:
            return metrics[name]
    return 0.0


def _assert_ssd_evidence(before: dict[str, float], after: dict[str, float]) -> None:
    def delta(*names: str) -> float:
        return _metric(after, *names) - _metric(before, *names)

    assert after.get("memcache_ubs_io_disk_capacity_bytes", 0.0) > 0
    assert after.get("memcache_ubs_io_disk_status", 0.0) == 0
    assert after.get("memcache_ubs_io_fault_disk_num", 0.0) == 0
    # Working set must exceed DRAM: eviction + rewarm is the SSD proof.
    assert delta("memcache_evict_operations_total", "memcache_evict_operations") > 0, (
        "SSD: no eviction; the working set may be smaller than DRAM"
    )
    assert delta("memcache_rewarm_total", "memcache_rewarm") > 0 or delta(
        "memcache_rewarm_bytes_total"
    ) > 0, "SSD: no rewarm"
    assert delta("memcache_ubs_io_disk_used_bytes") > 0, "SSD: disk usage did not grow"
    assert (
        delta("memcache_ubs_io_disk_write_bandwidth") > 0 or delta("memcache_ubs_io_disk_read_bandwidth") > 0
    ), "SSD: no disk bandwidth"
    print(
        f"[kv_pool_ssd] evict+{delta('memcache_evict_operations_total', 'memcache_evict_operations'):.0f} "
        f"rewarm+{delta('memcache_rewarm_total', 'memcache_rewarm'):.0f} "
        f"disk_used+{delta('memcache_ubs_io_disk_used_bytes'):.0f}",
        flush=True,
    )


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="prefix_caching,ssd_tier,prefix_caching_layerwise",
    parallel="TP,EP",
    deploy="pd_mix",
    hardware="A5",
    quantization="FP8",
    graph_mode="full_decode_only",
)
@patch.dict(
    os.environ,
    {
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "PYTHONHASHSEED": "0",
    },
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_deepseek_v4_1_flash_memcache_layerwise_ssd_hit() -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    prompt_ids = build_pool_accuracy_prompt(tokenizer, POOL_PROMPT_TOKENS, POOL_MAX_MODEL_LEN)

    def _accuracy(runner) -> None:
        outputs = runner.generate_greedy(["Hello, my name is"], 16)
        assert outputs and outputs[0][0] and outputs[0][1].strip()

    def _hit(runner) -> dict:
        summary = run_pool_hit_sequence(
            runner,
            block_size=128,
            prompt_tokens=POOL_PROMPT_TOKENS,
            prompt_ids=prompt_ids,
            check_output=True,
            answer_secret=POOL_SECRET,
            tag="P7",
        )
        if not SSD_ENABLED:
            print("[kv_pool_ssd] disabled; set KV_POOL_SSD_ENABLE=1 to exercise the SSD tier", flush=True)
            return summary

        pool_before = _read_pool_metrics()
        prompts = _ssd_prompts(SSD_PREFIX_COUNT, POOL_PROMPT_TOKENS)
        runner.generate_greedy(prompts, 1)  # warmup: one request per prefix
        runner.generate_greedy(prompts * (SSD_MAIN_REQUESTS // SSD_PREFIX_COUNT), 1)
        pool_after = _read_pool_metrics()
        _assert_ssd_evidence(pool_before, pool_after)
        return summary

    run_pool_ab(
        case_name=CASE_NAME,
        build_leg=_leg,
        accuracy=_accuracy,
        hit=_hit,
        prompt_tokens=POOL_PROMPT_TOKENS,
        prompt_ids=prompt_ids,
        perf_prompt_tokens=POOL_PERF_PROMPT_TOKENS,
        token_identity=True,
    )
```

**自检**：
- `KV_POOL_SSD_ENABLE` 默认关闭。默认路径是 co-located DRAM + layerwise 命中 + A/B 性能门禁，不依赖 Nightly-A3。
- 只有 `KV_POOL_SSD_ENABLE=1` 才走 standalone + UBSIO，并需要 `KV_POOL_SSD_DEV`；此时必须基于 Nightly-A3 的 standalone 运行时，缺失直接 abort。
- 工作集必须大于 DRAM tier；否则把 `SSD_PREFIX_COUNT` 提到 48（本地实测 48 前缀 ≈30GB、DRAM 4GB）。
- **不要**把 `memcache_get_hits_ssd_total == 0` 判失败（GVA layerwise 不走 Get 通道）。
- 本 PR 不改 `kv_pool_runtime.py`；开关默认关闭即不需要运行时改动。

---

## 6. P8：DSV4.1-Flash memcache GVA layerwise 性能 smoke

文件：`tests/e2e/pull_request/four_card_a5/pool/test_pool_perf.py`（新建，整文件可直接使用）

```python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Pool A/B performance watch for DeepSeek-V4.1-Flash memcache GVA layerwise."""

import os
from contextlib import ExitStack, contextmanager
from typing import Any
from unittest.mock import patch

import pytest
from transformers import AutoTokenizer
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kv_pool.config import MemcacheKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMemcacheManager
from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.kv_pool_watch import (
    POOL_SECRET,
    build_pool_accuracy_prompt,
    run_pool_ab,
    run_pool_hit_sequence,
)

MODEL = os.environ.get(
    "DEEPSEEK_V4_1_FLASH_MODEL_PATH",
    "deepseek-ai/DeepSeek-V4.1-Flash-1017",
)

TENSOR_PARALLEL_SIZE = 8
POOL_LCM_BLOCK_SIZE = 16384
POOL_PROMPT_TOKENS = POOL_LCM_BLOCK_SIZE + 4
POOL_PERF_PROMPT_TOKENS = 2 * POOL_LCM_BLOCK_SIZE + 2 * POOL_LCM_BLOCK_SIZE // 9
POOL_MAX_MODEL_LEN = max(POOL_PROMPT_TOKENS, POOL_PERF_PROMPT_TOKENS) + 128
# H3 is asserted serially with a 16,384-token prefill chunk (A5-129: 12/12).
POOL_BATCHED_TOKENS = 16384
CASE_NAME = "dsv4_1_memcache_layerwise_perf"

POOL_KV_TRANSFER_CONFIG = {
    "kv_connector": "AscendStoreConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
        "backend": "memcache",
        "lookup_rpc_port": "1",
        "use_layerwise": True,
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
                "ock.mmc.local_service.protocol": "device_urma",
                "ock.mmc.local_service.dram.size": "10GB",
            },
        },
    )


@contextmanager
def _leg(use_pool: bool, case_name: str):
    with ExitStack() as stack:
        kwargs: dict[str, Any] = dict(
            tensor_parallel_size=TENSOR_PARALLEL_SIZE,
            enable_expert_parallel=True,
            max_model_len=POOL_MAX_MODEL_LEN,
            max_num_batched_tokens=POOL_BATCHED_TOKENS,
            max_num_seqs=64,
            tokenizer_mode="deepseek_v41",
            block_size=128,
            distributed_executor_backend="mp",
            gpu_memory_utilization=0.9,
            quantization="deepseek_v4_fp8",
            engram_config={"cpu_offload": True, "dp_shared_memory": False},
            additional_config={"multistream_overlap_shared_expert": True, "combine_quant_mode": 4},
            compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"},
            enable_prefix_caching=not use_pool,
            disable_log_stats=False,
        )
        if use_pool:
            pool = stack.enter_context(SingleNodeMemcacheManager(_build_memcache_pool_config(), case_name))
            stack.enter_context(patch.dict(os.environ, pool.server_envs))
            kwargs["kv_transfer_config"] = POOL_KV_TRANSFER_CONFIG
        print(f"[kv_pool_leg] {case_name} pool={use_pool}", flush=True)
        yield stack.enter_context(VllmRunner(MODEL, **kwargs))


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="prefix_caching,prefix_caching_layerwise",
    parallel="TP,EP",
    deploy="pd_mix",
    hardware="A5",
    quantization="FP8",
    graph_mode="full_decode_only",
)
@patch.dict(
    os.environ,
    {
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "PYTHONHASHSEED": "0",
    },
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_deepseek_v4_1_flash_memcache_layerwise_perf() -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    prompt_ids = build_pool_accuracy_prompt(tokenizer, POOL_PROMPT_TOKENS, POOL_MAX_MODEL_LEN)

    def _accuracy(runner) -> None:
        outputs = runner.generate_greedy(["Hello, my name is"], 16)
        assert outputs and outputs[0][0] and outputs[0][1].strip()

    def _hit(runner) -> dict:
        return run_pool_hit_sequence(
            runner,
            block_size=128,
            prompt_tokens=POOL_PROMPT_TOKENS,
            prompt_ids=prompt_ids,
            check_output=True,
            answer_secret=POOL_SECRET,
            tag="P8",
        )

    run_pool_ab(
        case_name=CASE_NAME,
        build_leg=_leg,
        accuracy=_accuracy,
        hit=_hit,
        prompt_tokens=POOL_PROMPT_TOKENS,
        prompt_ids=prompt_ids,
        perf_prompt_tokens=POOL_PERF_PROMPT_TOKENS,
    )
```

**自检**：A 腿 `use_layerwise=True` + `enable_prefix_caching=False`；B 腿同引擎、无 `kv_transfer_config`、`enable_prefix_caching=True`；显存不足时把 `POOL_PERF_PROMPT_TOKENS` 退回 `lcm + lcm//9`（同样 90%）。

---

## 7. P9：Qwen3.8-27B TP2 × memcache（hybrid Mamba）

文件：`tests/e2e/pull_request/two_card/pool/test_qwen38_mamba_pool.py`（新建，整文件可直接使用）

> **前置（2026-11-23 实测）**：a5-2 runner 必须已缓存完整 Qwen3.8-27B w8a8 权重；缺权重会报 `Cannot find any model weights with .../Qwen3___8-27B-w8a8`，这不是卡数问题。

```python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Pool A/B watch for Qwen3.8-27B TP2 hybrid Mamba on two A5 dies."""

import os
from contextlib import ExitStack, contextmanager
from typing import Any
from unittest.mock import patch

import pytest
from transformers import AutoTokenizer
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kv_pool.config import MemcacheKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMemcacheManager
from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.kv_pool_watch import (
    POOL_SECRET,
    build_pool_accuracy_prompt,
    run_pool_ab,
    run_pool_hit_sequence,
)

MODEL = os.environ.get(
    "QWEN38_27B_MODEL_PATH",
    "Eco-Tech/Qwen3.8-27B-w8a8",
)

TENSOR_PARALLEL_SIZE = 2
# Measured on A3: lcm=896, 16,388 tokens -> 16,128 hits (18 lcm blocks).
POOL_LCM_BLOCK_SIZE = 896
POOL_PROMPT_TOKENS = 16388
POOL_EXPECTED_HIT_TOKENS = 16128
# Perf prompt: 18 lcm blocks plus a tail -> 16,128 / 17,920 = 90% hit.
POOL_PERF_PROMPT_TOKENS = 18 * POOL_LCM_BLOCK_SIZE + 18 * POOL_LCM_BLOCK_SIZE // 9
POOL_MAX_MODEL_LEN = max(POOL_PROMPT_TOKENS, POOL_PERF_PROMPT_TOKENS) + 128
POOL_BATCHED_TOKENS = 4096
CASE_NAME = "qwen38_27b_tp2_mamba_memcache"

POOL_KV_TRANSFER_CONFIG = {
    "kv_connector": "AscendStoreConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
        "backend": "memcache",
        "lookup_rpc_port": "1",
        "use_layerwise": False,
        # Hybrid non-layerwise MUST set this false, otherwise the Mamba state
        # copy-after-load is skipped and the hit output is silently wrong.
        "load_async": False,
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
                "ock.mmc.local_service.protocol": "device_urma",
                "ock.mmc.local_service.dram.size": "10GB",
            },
        },
    )


@contextmanager
def _leg(use_pool: bool, case_name: str):
    with ExitStack() as stack:
        kwargs: dict[str, Any] = dict(
            tensor_parallel_size=TENSOR_PARALLEL_SIZE,
            max_model_len=POOL_MAX_MODEL_LEN,
            max_num_batched_tokens=POOL_BATCHED_TOKENS,
            block_size=128,
            distributed_executor_backend="mp",
            gpu_memory_utilization=0.9,
            quantization="ascend",
            # align depends on the local prefix cache; both legs keep it on.
            enable_prefix_caching=True,
            mamba_cache_mode="align",
            disable_log_stats=False,
        )
        if use_pool:
            pool = stack.enter_context(SingleNodeMemcacheManager(_build_memcache_pool_config(), case_name))
            stack.enter_context(patch.dict(os.environ, pool.server_envs))
            kwargs["kv_transfer_config"] = POOL_KV_TRANSFER_CONFIG
        print(f"[kv_pool_leg] {case_name} pool={use_pool}", flush=True)
        yield stack.enter_context(VllmRunner(MODEL, **kwargs))


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="dense",
    feature="prefix_caching,mtp,hybrid_mamba",
    parallel="TP",
    deploy="pd_mix",
    hardware="A5",
    quantization="W8A8",
    graph_mode="full_decode_only",
)
@patch.dict(
    os.environ,
    {
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "PYTHONHASHSEED": "0",
    },
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_qwen38_27b_tp2_mamba_pool_watch() -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    prompt_ids = build_pool_accuracy_prompt(tokenizer, POOL_PROMPT_TOKENS, POOL_MAX_MODEL_LEN)

    def _accuracy(runner) -> None:
        outputs = runner.generate_greedy(["Hello, my name is"], 16)
        assert outputs and outputs[0][0] and outputs[0][1].strip()

    def _hit(runner) -> dict:
        return run_pool_hit_sequence(
            runner,
            block_size=128,
            prompt_tokens=POOL_PROMPT_TOKENS,
            prompt_ids=prompt_ids,
            lcm_block_size=POOL_LCM_BLOCK_SIZE,
            expected_hit_tokens=POOL_EXPECTED_HIT_TOKENS,
            reset_local_cache=True,
            check_output=True,
            answer_secret=POOL_SECRET,
            tag="P9",
        )

    run_pool_ab(
        case_name=CASE_NAME,
        build_leg=_leg,
        accuracy=_accuracy,
        hit=_hit,
        prompt_tokens=POOL_PROMPT_TOKENS,
        prompt_ids=prompt_ids,
        perf_prompt_tokens=POOL_PERF_PROMPT_TOKENS,
        perf_reset_local=True,
    )
```

**自检**：两腿都 `mamba_cache_mode="align"` + `enable_prefix_caching=True`；A 腿每轮 `reset_prefix_cache(reset_connector=False)`；`load_async=False`；命中数用实测 16,128，不用通用公式。

---

## 8. CI 注册与模型缓存（精确改法）

### 8.1 `.github/workflows/scripts/runner_label.json`

在 `linux-aarch64-a5-4` 后新增；`npu_num` 必须等于实际卡数。当前 PR 已有 a5-4/a5-2，**只需补 a5-8**（a5-2 不要重复加）：

```json
    "linux-aarch64-a5-8": {
        "chip": "a5",
        "npu_num": 8,
        "image_tag": "9.2.1-950-ubuntu22.04-py3.12",
        "csrc_cache_target": "a5-arm64-ubuntu"
    }
```

同时确认 `.github/actionlint.yaml` 的 label 白名单已含 `linux-aarch64-a5-8` 与 `linux-aarch64-a5-2`；缺则一并补。

### 8.2 `.github/workflows/scripts/test_config.yaml`

```yaml
# curated_tests.a5 追加 3 条（P4 暂缓、P9 不放；该 job 强制 override 到 a5-8）
curated_tests:
  a5:
    # ... existing entries ...
    - tests/e2e/pull_request/four_card_a5/pool/test_deepseek_v4_1_pool.py
    - tests/e2e/pull_request/four_card_a5/pool/test_pool_ssd_hit.py
    - tests/e2e/pull_request/four_card_a5/pool/test_pool_perf.py

# runner_mapping：four_card_a5 走 8 卡 A5，two_card/pool 走 2 卡 A5
runner_mapping:
  tests/e2e/pull_request/four_card_a5:
    default: a5-8
  tests/e2e/pull_request/two_card/pool:
    default: a5-2

# partition 追加（a5-2 已在 PR 中，保持不动）
partition:
  a5-8:
    runner_label: linux-aarch64-a5-8
    count: 1
```

`four_card_a5 → a5-8`、`two_card/pool → a5-2`；更具体的 `two_card/pool` 规则优先。

> 目录名沿用 `four_card_a5`（历史命名），实际按 8 卡 `a5-8` 调度；不要按目录名误判卡数。

### 8.3 `.github/workflows/misc/model_dataset_list.json` → `models.a5`

按字母序插入：

```json
"deepseek-ai/DeepSeek-V4.1-Flash-1017"
```

插在 `deepseek-ai/DeepSeek-V4-Flash-0731` 之后（`deepseek-ai/` 段内）。

```json
"Eco-Tech/Qwen3.8-27B-w8a8"
```

插在 `Eco-Tech/Qwen3.6-35B-A3B-w8a8-mxfp8` 之后、`LLM-Research/original` 之前。

### 8.4 `.github/workflows/scripts/estimated_times.yaml`

```yaml
  tests/e2e/pull_request/four_card_a5/pool/test_deepseek_v4_1_pool.py: 1500
  tests/e2e/pull_request/four_card_a5/pool/test_pool_ssd_hit.py: 1800
  tests/e2e/pull_request/four_card_a5/pool/test_pool_perf.py: 1500
  tests/e2e/pull_request/two_card/pool/test_qwen38_mamba_pool.py: 1200
```

P4 暂缓，不登记。首版按 A/B 两腿 + 8 卡权重加载预留；实测后回写。缺条目会导致 coverage 校验失败。

---

## 9. 本地自检

```bash
# 1. 语法与收集
python -m pytest tests/e2e/pull_request/four_card_a5/pool --collect-only -q
python -m pytest tests/e2e/pull_request/two_card/pool --collect-only -q

# 2. 确认没有把 helper 带进来
git diff --stat
git diff --name-only | grep -E 'kv_pool_watch|conftest|pool_watch|kv_pool_runtime' && exit 1 || true

# 3. 确认 import 的是已合入 helper
python -c "from tests.e2e.pull_request.kv_pool_watch import POOL_SECRET, run_pool_ab; print(POOL_SECRET)"
```

检查项：

- [ ] `git diff --stat` 只包含 §0.1 的 11 个文件
- [ ] 未修改 `kv_pool_watch.py` / `conftest.py` / `pool_watch.py` / `kv_pool_runtime.py`
- [ ] 未加入 A3 用例文件
- [ ] P4 的 `test_deepseek_v4_1_pool_mooncake.py` 不在本 PR
- [ ] `curated_tests.a5` 恰好新增 3 条（P2/P7/P8；不含 P4/P9）
- [ ] 四条都在 `estimated_times.yaml`
- [ ] `models.a5` 登记 `deepseek-ai/DeepSeek-V4.1-Flash-1017` 与 `Eco-Tech/Qwen3.8-27B-w8a8`
- [ ] `runner_label.json` 已注册 `linux-aarch64-a5-8`（`npu_num: 8`）与 `linux-aarch64-a5-2`（`npu_num: 2`）
- [ ] P2 使用 DP8×TP1（`data_parallel_size=8`、`tensor_parallel_size=1`、`replicas=8`）；P7/P8 使用 TP8；均路由 a5-8
- [ ] 三个 DSV4.1 用例已设置 `quantization=deepseek_v4_fp8`、`tokenizer_mode=deepseek_v41`、`engram_config`
- [ ] P9 保持 a5-2/TP2，且 runner 已缓存完整 Qwen3.8-27B w8a8 权重
- [ ] P2 `check_output=False` + `token_identity=False`（P4 暂缓）
- [ ] CI 未设置旧的 `DEEPSEEK_V4_1_FLASH_MODEL_PATH`（或已指向 `deepseek-ai/DeepSeek-V4.1-Flash-1017`）
- [ ] P7 的 `KV_POOL_SSD_ENABLE` 默认关闭；只有显式打开才依赖 standalone 运行时
- [ ] P7 不依赖 `get_hits_ssd`
- [ ] P8/P9 的 A 腿没有打开本地 prefix cache 截断外池（P9 按 align 例外）
- [ ] `bash format.sh ci` 通过

---

## 10. 预验证实测记录（2026-11-08，A5-129）

> 环境：镜像 `54e4aeac6917`（nightly-ci-main-a5-openeuler-cann9.2.1-20261107-r83），
> vLLM 0.32.0，vllm-ascend `28e9e97b`，memcache 1.3.0，DSV4-Flash 4 die。
> 129 上**没有** DSV4.1-Flash / Qwen3.8-27B / GLM-5.3-Flash 权重，P2/P4/P9 只能在有缓存的 runner 上跑。
> 2026-11-23 PR #22953 实测：P2/P4 在 a5-4（4 卡）加载权重即 OOM；P9 在 a5-2 上因权重缺失失败。详见 §10.4。

### 10.1 memcache GVA layerwise（对应 Nightly N4，方法同样适用于 P7/P8）

| 项 | 结果 |
|---|---|
| H1/H2 | PASS：串行 16,384/16,388；48 前缀 786,432/786,624；12 前缀 196,608/196,656 |
| R4 | PASS：异 key 0 命中 |
| H3（自然语言，单前缀） | PASS：R1=R2=R3 逐 token 一致 |
| H3（随机 token id） | FAIL：R1≠R2==R3，属近似并列 argmax 翻转 |
| H3（12 唯一自然前缀，`max_num_batched_tokens=16384`） | **PASS：12/12 逐 token 一致** |
| H3（同一组，`max_num_batched_tokens=4095`） | FAIL：4 个不同文档中 3 个首轮翻转 |

### 10.2 SSD 证据（对应 P7）

| 指标 | 实测 | 判定 |
|---|---|---|
| MetaService `flush_blobs` / `flush_bytes` | 17,248 / **21.38 GB** | 真实写盘 |
| `memcache_rewarm_total` / `rewarm_bytes_total` | 41,192 / **54.52 GB** | SSD→DRAM 回温真实发生 |
| `memcache_ubs_io_disk_used_bytes` | ≈20–22 GB，`disk_status=0`，`fault_disk_num=0` | 盘正常且被占用 |
| `memcache_ubs_io_disk_read/write_bandwidth` | 读 ≈1.3 MB/s，写 ≈1.26 GB/s | 真实 I/O |
| `memcache_stored_keys` | 命中轮为 0 | 命中只能来自 SSD |
| `memcache_get_hits_ssd_total` | 0 | **判据无效**：`get_req=batch_get_req=0` |
| `memcache_rewarm_failed_total` | 2,096 | 4GB DRAM 段耗尽（`PrepareRewarmTask rewarm alloc failed`），不阻塞 G2L 直读 |

> 上表是 2026-11-08 手工取证记录；用例默认路径不读 `flush_bytes` 日志，SSD 开关打开时按 `evict/rewarm/ubs_io` 指标断言。

### 10.3 Mooncake

A5-129 上跨 rank 传输仍未打通：non-fabric 路径 `WaitChannelConnected` 超时，fabric 路径 `HixlFabricMemBatchWrite` 报错。P2 的 E2E 在 transport 修复前记 BLOCKED，不用 DRAM/memcache 数据替代；P4 另因 4 卡 OOM 暂缓。

### 10.4 PR E2E 实测（2026-11-23，PR #22953）

| 用例 | 环境 | 结果 |
|---|---|---|
| P2 | a5-4，旧 Eco-Tech W8A8 / TP4 | 4 die 均 `119.83/123.25 GiB`，剩 1.5–1.8 GiB；`torch.OutOfMemoryError` 分配 2.11 GiB 失败 |
| P4 | a5-4，DP4×TP1 | 4 个 DP rank 均 `119.86/123.25 GiB`，引擎初始化 OOM |
| P9 | a5-2，TP2 | `RuntimeError: Cannot find any model weights with .../Qwen3___8-27B-w8a8` |
| P2/P7/P8 权重 | a5-8，Eco-Tech W8A8 缓存 | 缺 `engram_embed_weight_l1.safetensors`；远端有 4 个 engram 文件 + 272 个分片 |

结论：

- Eco-Tech W8A8 在 4 die 上占满 HBM，a5-8 缓存又缺 Engram 文件；**改用 `deepseek-ai/DeepSeek-V4.1-Flash-1017`（FP8，48 shards，按 #22258 的 DP8×TP1 配置）**，避开这两个问题。
- **P2 改 DP8×TP1**（`replicas=8`，DP 覆盖由 P2 承担）；**P7/P8 保持 TP8**；P4 暂缓。
- P9 不是卡数问题；a5-2 runner 的 Qwen3.8-27B 权重缓存不完整，需补齐 safetensors 后重跑。

---

## 11. 提交后

1. 我们按最新 commit 触发 `a5-8` 的 3 条（P2/P7/P8）与 `a5-2` 的 1 条（P9）；P4 暂缓。
2. 失败先定界：引擎启动 / 池后端 / 命中 / 内容 / 性能，禁止通过放宽断言或删用例制造通过。
3. 若 A5 `a5-2` runner 未挂机，P9 回退 A3 2 卡（`a3-2`），不占用 `a5-8`。
4. PR 合并顺序：**#22849 已合 → PR-A5 / Nightly-A3 并行 → Nightly-A5**。