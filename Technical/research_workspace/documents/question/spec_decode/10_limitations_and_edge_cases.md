# 10. Spec decode 有哪些限制和边界场景？

源码位置：

- `vllm/config/speculative.py`
- `vllm/config/vllm.py`
- `vllm/config/compilation.py`
- `vllm/sampling_params.py`
- `vllm/v1/core/sched/scheduler.py`
- `vllm/v1/core/sched/async_scheduler.py`
- `vllm/v1/core/sched/output.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/input_batch.py`
- `vllm/v1/worker/gpu/states.py`
- `vllm/v1/worker/gpu/spec_decode/__init__.py`
- `vllm/v1/worker/gpu/spec_decode/speculator_config.py`
- `vllm/v1/worker/gpu/spec_decode/utils.py`
- `vllm/v1/worker/gpu/spec_decode/rejection_sampler.py`
- `vllm/v1/worker/gpu/sample/logits_processor/`
- `vllm/v1/worker/gpu/structured_outputs.py`
- `vllm/v1/structured_output/__init__.py`
- `vllm/v1/outputs.py`
- `vllm/v1/worker/cp_utils.py`

本问题关注：spec decode 与配置校验、采样参数、logits processor、structured output、KV cache、chunked prefill、prefix cache、async scheduling、Pipeline Parallel、CUDA graph、adaptive verification 等能力之间的限制和边界场景。

---

## 0. 梳理规划

参考 `executor_worker_model_runner` 目录文档风格，本篇按“先讲硬限制，再讲运行时边界，最后讲容易混淆点”的方式梳理。

要回答的问题分成 15 组：

```text
1. spec decode 最核心的限制来自哪里？
2. SpeculativeConfig 有哪些硬校验？
3. 哪些 speculative method 实际可用？
4. sampling 参数中哪些能力支持，哪些能力受限？
5. top-k / top-p / min_p / logit_bias 在 spec decode 下如何处理？
6. allowed_token_ids / bad_words / penalties 如何按 draft tokens 展开？
7. logprobs / prompt_logprobs 的边界是什么？
8. structured output 会如何裁剪 draft tokens？
9. KV cache / prefix cache / external KV connector 有哪些一致性边界？
10. chunked prefill、max_model_len、draft model max_model_len 如何影响 speculation？
11. accepted / rejected / recovered / bonus token 输出有哪些边界？
12. async scheduling、PP、routed experts、CUDA graph 有哪些特殊处理？
13. 哪些模型 / backend / 并行配置会禁用或限制 spec decode？
14. 什么时候 spec decode 不会提速，甚至会变慢？
15. 遇到异常时应该如何定位？
```

本篇不重复展开 RejectionSampler 的概率算法，也不重复展开 Scheduler 回收细节；重点是“哪些场景不能用、不能按普通 decode 理解，或者需要额外对齐状态”。

阅读顺序建议：

```text
01_spec_decode_role.md
  → 03_scheduler_spec_decode_flow.md
  → 06_rejection_sampler_flow.md
  → 07_kv_cache_and_num_computed_tokens.md
  → 08_structured_output_interaction.md
  → 09_output_recovery_and_scheduler_update.md
  → 10_limitations_and_edge_cases.md
```

---

## 1. 一句话回答

Spec decode 的限制本质上来自一句话：

```text
它一次让 target model 验证多个 draft token，但只有 accepted / recovered / bonus tokens 才能成为真实输出。
```

所以任何会影响下面三类状态的能力，都必须和 spec decode 对齐：

```text
1. token 合法性：structured output、allowed_token_ids、bad_words、min_tokens、stop / EOS；
2. 采样分布：temperature、top-k、top-p、min_p、logit_bias、penalties、custom logits processors；
3. 进度状态：KV cache、num_computed_tokens、num_output_placeholders、prefix cache、async scheduling。
```

如果某个功能只适用于“每步只生成 1 个 token”的普通 decode，spec decode 就不能直接套用；它必须知道：

```text
本轮验证了哪些 draft；
哪些 draft 被接受；
哪些 draft 被拒绝；
最终输出了几个 token；
KV / grammar / logprobs / request 进度如何回滚或推进。
```

---

## 2. 总体限制地图

可以把限制分成五层：

```text
配置层：
  method / num_speculative_tokens / draft model / vocab / TP / max_model_len。

调度层：
  token budget / input budget / max_model_len / chunked prefill / prefix cache / KV connector。

模型执行层：
  attention metadata / CUDA graph / PP / CP / draft model fits / speculator 实现。

采样层：
  rejection sampler / sampling constraints / logits processors / logprobs。

输出回收层：
  accepted/rejected 统计 / num_computed_tokens 回滚 / grammar accept / stop 裁剪。
```

主线可以记为：

```text
SpeculativeConfig 决定能不能启用；
Scheduler 决定本轮能验证几个 draft；
ModelRunner 决定能不能生成下一轮 draft；
RejectionSampler 决定哪些 token 输出；
Scheduler.update_from_output() 决定最终状态是否一致。
```

---

## 3. 配置层硬限制：num_speculative_tokens 必须有效

`SpeculativeConfig` 中最基础的限制是：

```python
num_speculative_tokens: int = Field(default=None, gt=0)
"""The number of speculative tokens, if provided. It will default to the
number in the draft model config if present, otherwise, it is required."""
```

后续 `_verify_args()` 还会检查：

```python
if self.num_speculative_tokens is None:
    raise ValueError(
        "num_speculative_tokens must be provided with "
        "speculative model unless the draft model config contains an "
        "n_predict parameter."
    )

if self.num_speculative_tokens <= 0:
    raise ValueError(
        "Expected num_speculative_tokens to be greater "
        f"than zero ({self.num_speculative_tokens})."
    )
```

另外，草稿模型的 `n_predict` 还会参与校验：

```python
if n_predict is None:
    return
if spec.num_speculative_tokens is None:
    # Default to max value defined in draft model config.
    spec.num_speculative_tokens = n_predict
elif (
    spec.num_speculative_tokens > n_predict
    and spec.num_speculative_tokens % n_predict != 0
):
    # Ensure divisibility for MTP module reuse.
    raise ValueError(
        f"num_speculative_tokens:{spec.num_speculative_tokens}"
        f" must be divisible by {n_predict=}"
    )
```

含义：

```text
除非 draft model config 自己能推导 n_predict，否则必须显式提供 num_speculative_tokens。
它必须大于 0；与 n_predict 同时存在时要满足整除关系。
```

这不是性能参数这么简单，它会影响：

```text
- 每个请求最多带多少 spec_token_ids；
- RejectionSampler 输出 shape = num_speculative_steps + 1；
- CUDA graph 的 decode query length 与 capture size；
- async placeholders / num_computed_tokens 的回滚上限；
- structured output 的 mask_stride；
- draft model 是否超出自己的 max_model_len。
```

---

## 4. draft model 和 target model 的限制

### 4.1 draft model 词表必须和 target 一致

如果 draft model 有自己的词表，vLLM 会校验 target / draft 词表大小一致：

```python
def verify_equal_vocab_size_if_draft_model(self):
    if (
        self.speculator_config.draft_has_own_vocab
        and self.target_model_config is not None
        and self.draft_model_config is not None
    ):
        target_vocab_size = self.target_model_config.get_vocab_size()
        draft_vocab_size = self.draft_model_config.get_vocab_size()
        if target_vocab_size != draft_vocab_size:
            raise ValueError(
                f"Target and draft model should have the same vocabulary size. "
                f"Target model vocab_size={target_vocab_size}. "
                f"Draft model vocab_size={draft_vocab_size}. "
                f"Using models with different tokenizers can cause out-of-bounds "
                f"errors during speculative decoding."
            )
```

原因：

```text
draft token id 会直接进入 target model 验证；
如果 tokenizer / vocab 不一致，同一个 token id 表示的语义可能不同；
更严重时会出现 out-of-bounds 或 logits / probs shape 不匹配。
```

所以 draft-model spec decode 不能随便拿一个“小模型”当 drafter。

最低要求是：

```text
1. tokenizer / vocab 对齐；
2. draft tokens 能被 target model 同语义解释；
3. draft probabilities 能和 target probabilities 做 ratio test。
```

### 4.2 draft tensor parallel size 只能是 1 或等于 target TP

校验逻辑：

```python
if speculative_draft_tensor_parallel_size is None:
    speculative_draft_tensor_parallel_size = (
        target_parallel_config.tensor_parallel_size
    )
elif speculative_draft_tensor_parallel_size not in (
    1,
    target_parallel_config.tensor_parallel_size,
):
    raise ValueError(
        f"{speculative_draft_tensor_parallel_size=} cannot be "
        f"other value than 1 or target model tensor_parallel_size"
    )
```

含义：

```text
Draft TP 不能任意设置。
它要么单卡 / 单 TP 运行，
要么和 target TP 对齐。
```

draft 的 decode context parallel 也有同样的约束：

```python
if draft_dcp is None:
    return target_dcp
if draft_dcp not in (1, target_dcp):
    raise ValueError(f"{draft_dcp=} must be 1 or {target_dcp}.")
```

这些限制来自共享的 batch 状态、KV / attention metadata、token ids 和分布式拓扑约束。

另外，`tensor_parallel_size` 这个旧参数名已被明确拒绝：

```python
if self.tensor_parallel_size is not None:
    raise ValueError(
        "'tensor_parallel_size' is not a valid argument in the "
        "speculative_config. Please pass 'draft_tensor_parallel_size' instead."
    )
```

### 4.3 draft max_model_len 会被 target max_model_len 截断

逻辑：

```python
result = min(
    draft_max_model_len,
    target_max_model_len,
)
```

如果用户显式设置 `speculative.max_model_len`，还会检查不能超过 draft / target：

```python
if speculative_max_model_len > draft_max_model_len:
    raise ValueError(
        f"{speculative_max_model_len=} cannot be "
        f"larger than {draft_max_model_len=}"
    )

if speculative_max_model_len > target_max_model_len:
    raise ValueError(
        f"{speculative_max_model_len=} cannot be "
        f"larger than {target_max_model_len=}"
    )
```

最终的 draft 上限会写回模型配置：

```python
self.model_config.max_model_len = draft_max_model_len
```

这会影响运行时边界：

```text
当请求接近 draft model 或 target model 的上下文上限时，drafter 不能继续生成可靠 draft：
speculator 会把 draft seq lens 截到自己的 max_model_len；
Scheduler 也可能通过 num_spec_tokens_to_schedule / skip_drafts 少发或跳过 draft。
```

对 EAGLE 这类与 target 共享位置空间的 draft，代码还会把 draft 的 `max_position_embeddings` 抬到 target 的 `max_model_len`（前提是所有 RoPE 类型只用它来定 cos_sin_cache 大小），避免 draft 的 RoPE cache gather 越界。

---

## 5. speculative method 的支持范围

### 5.1 配置中声明的 method

`SpeculativeMethod` 现在包括：

```python
NgramGPUTypes = Literal["ngram_gpu"]
DFlashModelTypes = Literal["dflash"]
DSparkModelTypes = Literal["dspark"]
EagleModelTypes = Literal[
    "eagle", "eagle3", "extract_hidden_states", MTPModelTypes, DFlashModelTypes
]
SpeculativeMethod = Literal[
    "ngram",
    "draft_model",
    "dfly",
    "suffix",
    EagleModelTypes,
    NgramGPUTypes,
    DSparkModelTypes,
]
```

其中 `MTPModelTypes` 是一长串模型专属 MTP 名称（`mtp`、`qwen3_next_mtp`、`deepseek` 系 MTP、`glm4_moe_mtp` 等），具体清单以 `vllm/config/speculative.py` 中的 `MTPModelTypes` 为准。

### 5.2 运行时由 speculator_config 决定实现

每个 method 通过 `_CONFIG_BY_METHOD` 映射到一个 `SpeculatorConfig` 子类，再由它给出 `speculator_class`：

```python
_CONFIG_BY_METHOD: dict[str, str] = {
    "extract_hidden_states": _builtin(
        "extract_hidden_states_config", "ExtractHiddenStatesSpeculatorConfig"
    ),
    "draft_model": _builtin("standalone_ar.config", "StandaloneARSpeculatorConfig"),
    "ngram": _builtin("ngram.config", "NgramSpeculatorConfig"),
    "ngram_gpu": _builtin("ngram.config", "NgramGPUSpeculatorConfig"),
    "suffix": _builtin("suffix.config", "SuffixSpeculatorConfig"),
    "eagle": _builtin("eagle.config", "EagleSpeculatorConfig"),
    "eagle3": _builtin("eagle.config", "Eagle3SpeculatorConfig"),
    "mtp": _builtin("mtp.config", "MTPSpeculatorConfig"),
    "dflash": _builtin("dflash.config", "DFlashSpeculatorConfig"),
    "dspark": _builtin("dspark.config", "DSparkSpeculatorConfig"),
    "dfly": _builtin("dfly.config", "DFlySpeculatorConfig"),
}
```

GPU worker 的 `init_speculator()` 只按 `speculator_class` 实例化：

```python
qualname = speculator_config.speculator_class
if qualname is None:
    raise NotImplementedError(f"{speculative_config.method} is not supported yet.")
speculator_cls = resolve_obj_by_qualname(qualname)
if not (
    isinstance(speculator_cls, type) and issubclass(speculator_cls, BaseSpeculator)
):
    raise TypeError(...)
```

这说明要区分两件事：

```text
SpeculativeConfig 能解析某个 method；
当前 worker / runner / 环境是否真的能实例化对应 speculator。
```

不支持的方法会在 worker 初始化时直接 `NotImplementedError`，而不是静默退化。

### 5.3 独立 CPU runner 不支持 spec decode

standalone CPU model runner 的 unsupported features 里明确包含：

```python
if self.speculative_config is not None:
    unsupported.append("speculative decoding")
```

所以 spec decode 的能力取决于 runner 类型，而不只是配置是否合法。

---

## 6. async scheduling 的限制

### 6.1 显式开启 async scheduling 时的硬校验

当 `scheduler_config.async_scheduling` 显式为 true，`VllmConfig` 只检查与执行器 / 后端相关的兼容性：

```python
if self.scheduler_config.async_scheduling:
    # Async scheduling explicitly enabled, hard fail any incompatibilities.
    if uses_rocm_deepep_ht_dbo:
        raise ValueError(
            "Async scheduling is not compatible with ROCm DeepEP "
            "high-throughput DBO. ..."
        )
    if not executor_supports_async_sched:
        raise ValueError(
            f"`{executor_backend}` does not support async scheduling yet."
        )
```

也就是说 async scheduling 不与 speculative method 绑定；限制落在执行器支持与特定后端组合上。

### 6.2 async scheduling 自动模式下会禁用不兼容组合

`async_scheduling is None` 时，遇到不支持的执行器或 ROCm DeepEP HT DBO 会 warning 并关闭：

```python
elif not executor_supports_async_sched:
    logger.warning_once(
        "Async scheduling will be disabled because it is not supported "
        "with the `%s` distributed executor backend. ",
        executor_backend,
    )
    self.scheduler_config.async_scheduling = False
```

pooling 模型默认也关闭 async scheduling（会影响性能）。

### 6.3 async spec decode 需要 placeholders 与 stale 输出处理

async scheduling 下，Scheduler 会提前放置输出占位：

```python
request.num_output_placeholders += (
    self.num_sampled_tokens_per_step + cur_num_spec_tokens
)
request.num_output_placeholder_steps += 1
```

如果 draft 被拒绝，回收时必须同步回滚：

```python
if request.num_output_placeholders > 0:
    request.num_output_placeholders -= num_rejected
```

否则会出现：

```text
- 下一轮 request.num_tokens_with_spec 过大；
- token positions 偏移；
- KV / encoder cache 释放过早；
- structured output grammar 看到错误 token 边界。
```

抢占时还要把在途输出标记成 stale：

```python
request.drop_stale_output = drop_stale_output or (
    request.drop_stale_output and request.num_stale_output_tokens > 0
)
request.num_stale_output_tokens = request.num_in_flight_tokens
request.num_output_placeholders = 0
request.num_output_placeholder_steps = 0
```

stale 输出回来时仍然交付 token，但不再修改已重置的计数器。

---

## 7. custom logits processors 的边界

custom logits processors 支持 spec decode，但按“logits 行”而非“请求”作用。`LogitsContext` 的注释直接点明：

```text
A row is a logits row, not a request: rows are reordered every step, and
under speculative decoding a request owns one row per draft token.
Committed tokens live in `req_states.all_token_ids` (valid up to
`total_len`); this step's draft tokens are only in `input_ids`.
```

处理器拿到的关键上下文包括：

```text
expanded_idx_mapping：行 → 持久请求 slot
idx_mapping：batch 位置 → 持久请求 slot
expanded_local_pos：行在所属请求内的偏移
input_ids / pos：每行的输入 token 与位置
seq_lens_upper_bound_np：token 可见长度的上界
```

执行顺序也有硬约束（`LogitsProcessor` docstring）：

```text
`apply()` runs after the built-in bias, penalty, bad-words and grammar
stages and before temperature, min_p and top-k/top-p, so it sees unscaled
logits and must not re-inflate grammar-masked tokens.
```

因此：

```text
1. custom processor 看到的是已经过 grammar bitmask 的 logits；
2. 它绝不能把被 grammar mask 掉的 token 重新抬起来；
3. 它要按 draft token 行数正确处理同一请求的多个位置。
```

唯一的硬拒绝来自 pooling 模型：

```python
if is_pooling_model:
    if custom_logitsprocs:
        raise ValueError(STR_POOLING_REJECTS_LOGITSPROCS)
```

---

## 8. top-k / top-p / min_p / logit_bias 的边界

### 8.1 bonus token 可以走普通 sampler 约束

RejectionSampler 内部持有一个 `Sampler`，bonus token 走采样参数路径：

```python
def _verify(
    self,
    logits,
    draft_logits,
    draft_sampled,
    pos,
    cu_num_logits,
    idx_mapping,
    idx_mapping_np,
    expanded_idx_mapping,
    expanded_local_pos,
    seq_lens_upper_bound_np,
):
    processed_logits = self.sampler.apply_sampling_params(
        logits,
        expanded_idx_mapping,
        idx_mapping,
        idx_mapping_np,
        pos,
        draft_sampled,
        expanded_local_pos,
        seq_lens_upper_bound_np,
    )
    sampled, num_sampled = rejection_sample(...)
```

所以：

```text
all accepted 后额外输出的 bonus token，可以更接近普通 sampling 行为。
```

### 8.2 draft 验证 / recovered token 不等同于普通 top-k / top-p sampling

target 侧分布与 draft 侧分布都经过同样的采样参数处理后，进入 `rejection_sample()`：

```text
top-k / top-p 对 target 分布与 bonus token 适用；
但 accepted / recovered 的主体逻辑是 rejection sampling，
不能简单理解成每个 draft 位置都完整执行了一次普通 sampler。
```

### 8.3 min_p / logit_bias 已按行生效

`Sampler` 中内建的处理流水线顺序是：

```python
# List order is pipeline order: bias adds, penalties scale, so the
# two do not commute.
self.logits_processors: list[LogitsProcessor] = [
    logit_bias_state,
    self.penalties_state,
    bad_words_state,
    *custom_logits_processors,
]
```

`apply_sampling_params()` 的完整顺序是：

```text
内置 + custom logits processors
  → thinking budget forcing
  → temperature
  → min_p
  → top-k / top-p
```

对应代码：

```python
# Apply logits processors (native + any custom).
for processor in self.logits_processors:
    logits = processor.apply(logits, ctx)

# Forcing runs last so no stage can overwrite the forced end marker
# or weaken it by scaling.
self.thinking_budget_state.apply(logits, ctx)

# Apply temperature in place.
self.sampling_states.apply_temperature(...)

# Apply min_p in place.
self.sampling_states.apply_min_p(logits, expanded_idx_mapping, idx_mapping_np)

# Apply top_k and/or top_p.
return self.sampling_states.apply_top_k_top_p(...)
```

也就是说：

```text
logit_bias / penalties / bad_words / min_p 都是按 expanded 行（每个 draft 位置一行）生效的内建阶段。
```

---

## 9. allowed_token_ids / bad_words / penalties 的边界

### 9.1 内建 logits processor 按 logits 行展开

`LogitsContext` 的三个映射字段就是为此设计的：

```text
expanded_idx_mapping：每个 logits 行对应哪个请求；
expanded_local_pos：该行在请求内的第几个位置；
seq_lens_upper_bound_np：该请求当前可见 token 数的上界。
```

含义：

```text
allowed_token_ids / bad_words / penalties 不是只作用于 batch 中每个请求的一行 logits；
它们必须扩展到该请求的每个 draft token 位置。
```

### 9.2 bad_words 需要正确的“假设历史”

bad_words 处理器在 `BadWordsState` 中实现，它需要知道“第 i 个 draft token 之前已经假设接受了哪些 token”。

代码把这一点显式建模进上下文：

```text
Committed tokens live in `req_states.all_token_ids` (valid up to
`total_len`); this step's draft tokens are only in `input_ids`.
```

含义：

```text
第 i 个 draft token 的合法性，依赖它之前的 accepted draft prefix；
不能只看已提交的 all_token_ids，否则 bad_words / penalties 会少看本轮假设接受的 draft 前缀。
```

### 9.3 penalties 同样按行展开

`PenaltiesState` 也是内建 `LogitsProcessor`，同样拿到 `expanded_idx_mapping` / `expanded_local_pos`。它支持 spec decode，但代价是：

```text
每个 draft 位置都要拥有正确的“假设历史”；
否则 repetition / presence / frequency 的语义会错位。
```

---

## 10. logprobs 的边界

### 10.1 spec decode 下每个请求本轮输出 token 数可能不同

`LogprobsLists` 专门有：

```python
cu_num_generated_tokens: list[int] | None = None
```

`ModelRunnerOutput.logprobs` 与 Scheduler 的 `packed_logprobs` 都依赖它来按请求切片：

```python
def slice_request(self, req_idx: int, num_positions: int | None = None):
    cu = self.cu_num_generated_tokens
    ...
```

Scheduler 侧按“本请求实际有效 token 数”记录切片长度：

```python
num_logprob_positions = len(new_token_ids)
```

这解决的是：

```text
请求 A 本轮可能输出 4 个 token；
请求 B 第一个 draft 就 rejected，只输出 1 个 token；
请求 C 没有 draft，只输出普通 1 个 token。
```

logprobs 不能再按固定 `[batch_size, 1]` 理解。

### 10.2 rejected token 的 logprobs 会被过滤

`RejectionSampler._get_logprobs_tensors()` 会为整批 logits 行准备 logprobs，而 `AsyncOutput.get_output()` 按 `num_sampled` 截断 sampled token 行；logprobs 张量自带 `cu_num_generated_tokens`，下游按实际有效行切片。

```text
内部可以临时为 rejected 行准备 logprobs；
但输出给 Scheduler / OutputProcessor 的 logprobs 只对齐最终有效 tokens。
```

OutputProcessor 侧还有一层兜底：

```python
sample_logprobs = packed_logprobs.slice_request(output_idx)
num_tokens = len(output.new_token_ids)
if len(sample_logprobs.logprobs) > num_tokens:
    # Drop the rows of tokens trimmed at a stop string.
    sample_logprobs = sample_logprobs.slice_request(0, num_tokens)
```

### 10.3 prompt_logprobs 和 prefix cache 有额外关系

`SamplingParams` 中：

```python
if self.skip_reading_prefix_cache is None:
    # If prefix caching is enabled,
    # the output of prompt logprobs may less than n_prompt_tokens,
    # we need to skip reading cache at this request.
    self.skip_reading_prefix_cache = (
        self.prompt_logprobs is not None
        or self.prompt_logprob_token_ids is not None
    )
```

这不是 spec decode 专属限制，但和 spec decode 同时出现时容易混淆：

```text
prompt_logprobs 属于 prompt / prefill 位置；
spec decode 主要影响 generated token 的多 token logprobs；
如果 prompt_logprobs 要求读取 prompt 每个位置的概率，prefix cache 读取可能被跳过以保证 logprobs 完整性。
```

---

## 11. structured output 的边界

### 11.1 grammar bitmask 必须按 spec logits rows 对齐

`StructuredOutputsWorker.apply_grammar_bitmask()` 用固定块宽建立映射：

```python
req_id_to_idx = {req_id: i for i, req_id in enumerate(input_batch.req_ids)}
mapping = [
    req_id_to_idx[req_id] * self.mask_stride + position
    for req_id in grammar_req_ids
    for position in range(self.mask_stride)
]
```

其中 `mask_stride` 是：

```python
mask_stride = max_num_spec_tokens + (0 if is_diffusion else 1)
```

所以 structured output 下，bitmask 不是简单按 batch index 对齐。

它要对齐：

```text
请求的 bonus / normal sample row；
请求的每个 draft token target logits row；
每个请求固定 mask_stride 行带来的块偏移。
```

### 11.2 draft tokens 会先被 trim_spec_tokens 裁剪

同步路径更新 draft tokens 时：

```python
request.spec_token_ids = self.structured_output_manager.trim_spec_tokens(
    request, spec_token_ids
)
```

`trim_spec_tokens()` 会先 `strip_speculative_padding()` 去掉 -1，再用 `grammar.validate_tokens()` 截断非法后缀。

batch queue / deferred sampling 路径则把无效槽位重新填成 -1：

```python
del spec_token_ids[orig_num_spec_tokens:]
# Preserve draft slots; rejection sampling handles grammar violations.
spec_token_ids.extend([-1] * (orig_num_spec_tokens - len(spec_token_ids)))
```

含义：

```text
structured output 可以提前让某些 draft tokens 失效；
这些无效槽位不会成为 accepted token，会计入 rejected；
acceptance 统计使用 Worker 上报的 num_drafted / num_verified，而不是 scheduled 列表长度。
```

### 11.3 最终 accept_tokens 只接受 confirmed grammar content

输出回收阶段：

```python
if new_token_ids and not self.structured_output_manager.accept_tokens(
    request, new_token_ids
):
    request.status = RequestStatus.FINISHED_ERROR
```

`accept_tokens()` 内部只把 reasoning 结束位置之后的 token 交给 grammar：

```python
grammar_start, _ = self._get_constraint_bounds(
    request, new_token_ids, spec_tokens_committed=True
)
if grammar_start > len(new_token_ids):
    return True
structured_req.reasoning_ended = True
return grammar.accept_tokens(request.request_id, new_token_ids[grammar_start:])
```

注意这里传的是：

```text
new_token_ids = accepted draft tokens + recovered token 或 bonus token；
不包含 rejected draft tokens；
如果包含 reasoning 结束 marker 前后的混合内容，会先跳过 reasoning 前缀，只把 grammar content 交给 grammar。
```

如果 grammar 在这里拒绝，说明前面的 draft validation / grammar bitmask / logits row 对齐出现不一致，vLLM 会把请求置为 `FINISHED_ERROR`。

---

## 12. chunked prefill 的边界

### 12.1 Scheduler 没有硬编码 prefill / decode 两套逻辑

Scheduler 注释说明：

```text
There's no "decoding phase" nor "prefill phase" in the scheduler.
Each request just has the num_computed_tokens and
num_tokens_with_spec.
```

这使得：

```text
chunked prefill、prefix caching、speculative decoding 都能统一成
num_computed_tokens 追赶 num_tokens_with_spec。
```

### 12.2 prefill chunk 会忽略 draft tokens

当 drafter 返回 draft tokens 时，如果 request 还在 prefill chunk：

```python
if request.is_prefill_chunk:
    # Ignore draft tokens for prefill chunks.
    if request.spec_token_ids:
        request.spec_token_ids = []
    continue
```

含义：

```text
spec decode 是 decode 加速；
prefill chunk 还没完成时，不应该把 draft tokens 当成可验证输出。
```

### 12.3 deferred output 中 draft tokens 会被裁到 scheduled 长度

batch queue / async sampling 场景中：

```python
orig_num_spec_tokens = len(placeholder_spec_tokens)
# Trim drafts to scheduled number of spec tokens
# (needed for chunked prefill case for example).
del spec_token_ids[orig_num_spec_tokens:]
```

原因：

```text
Drafter 可能生成了更多 draft；
但 SchedulerOutput 本轮只预留 / 调度了其中一部分；
输出回收必须以本轮 scheduled_spec_decode_tokens 为准。
```

### 12.4 multi-module MTP 的 prefill lookahead

多模块 MTP 会在 prefill chunk 边界留出 run way：

```python
def _reserve_prefill_lookahead(
    self, request, num_computed_tokens, num_new_tokens
) -> int:
    """... No-op for eagle-family drafters (lookahead 1)."""
    remaining = request.num_tokens - num_computed_tokens - num_new_tokens
    if 0 < remaining < self.num_prefill_lookahead:
        num_new_tokens -= self.num_prefill_lookahead - remaining
    return max(num_new_tokens, 0)
```

如果预算不足，`num_new_tokens` 会被截到 0，本轮就不调度该请求（`schedule()` 的注释把这条列为一个明确的 skip 原因）。

---

## 13. max_model_len 边界

Scheduler 在调度 running request 时会限制：

```python
# Make sure the input position does not exceed the max model len.
# This is necessary when using spec decoding.
num_new_tokens = min(
    num_new_tokens,
    self.max_model_len
    - request.num_computed_tokens
    - self.num_sampled_tokens_per_step,
)
```

含义：

```text
spec decode 不只要容纳 draft tokens；
还要保留普通 sampled / bonus token 的空间。
```

如果接近 max_model_len，就可能出现：

```text
- 本轮可调度 draft 数减少；
- uniform decode padding 不再补齐（缺少空间时直接 break）；
- drafter 不再生成 draft（skip_drafts / num_spec_tokens_to_schedule=0）；
- draft 槽位被填成 -1；
- request 退化成普通单 token decode 或直接触发长度停止。
```

async scheduling 下还有一条更早的止损规则：如果确定在途 step 会达到 `max_tokens`，就不再为它调度额外一步。

```python
if self._needs_no_more_steps(request):
    # Async scheduling: Avoid scheduling an extra step when we are sure that
    # the in-flight steps reach request.max_tokens. We don't schedule
    # partial draft tokens since this prevents uniform decode optimizations.
    req_index += 1
    continue
```

---

## 14. KV cache / prefix cache 的边界

### 14.1 rejected draft 不能推进真实 num_computed_tokens

回收逻辑：

```python
num_accepted = max(len(generated_token_ids) - num_sampled, 0)
num_rejected = len(scheduled_spec_token_ids) - num_accepted
request.num_computed_tokens -= num_rejected
```

核心原则：

```text
target forward 可以计算 rejected draft 位置；
但 rejected draft 不是正式上下文；
下一轮调度不能从 rejected token 后继续。
```

所以 spec decode 的 KV cache 边界是：

```text
计算过 ≠ 被接受；
写过 KV ≠ 能推进 request 进度；
Scheduler 必须按 rejected 数回滚 num_computed_tokens。
```

### 14.2 external KV connector 可能让请求跳过本轮回收

如果 KV connector 报告 invalid blocks / failed_recving：

```python
if kv_connector_output and kv_connector_output.invalid_block_ids:
    failed_kv_load_req_ids.update(
        self._handle_invalid_blocks(
            kv_connector_output.invalid_block_ids,
            num_scheduled_tokens,
        )
    )
```

随后：

```python
if failed_kv_load_req_ids and req_id in failed_kv_load_req_ids:
    # skip failed or rescheduled requests from KV load failure
    continue
```

含义：

```text
如果外部 KV load 失败，请求可能需要 recompute 或 error；
这类请求不会照常提交本轮 generated_token_ids。
```

另外，块级 invalid 只支持单 KV cache group 布局；多 group 会直接报错，要求 connector 改用 `KVConnectorTransferResults.failed_recving`。

### 14.3 spec decode 会延后 KV connector finalize

`sample_tokens()` 中：

```python
# Collect KV transfer results now; finalize saves after the drafter runs.
defer_kv_finalize = self.speculator is not None
model_runner_output.kv_connector_output = self.kv_connector.post_forward(
    finished_req_ids, defer_finalize=defer_kv_finalize
)
...
if defer_kv_finalize:
    self.kv_connector.finalize_step()
```

原因：

```text
代码注释要求 KV connector 的 save 在 drafter 运行之后再 finalize，
避免 drafter 相关 KV 写入落在 finalize 之后。
```

---

## 15. prefix cache 的边界

Spec decode 和 prefix cache 在 Scheduler 里是同一个进度模型：

```text
num_computed_tokens 表示已经可复用 / 已计算的 token 数；
num_tokens_with_spec 包含 prompt + output + spec tokens；
Scheduler 让 num_computed_tokens 追赶 num_tokens_with_spec。
```

但边界在于：

```text
prefix cache 命中的是已确认上下文；
spec tokens 是临时候选；
rejected spec tokens 不能进入 prefix cache 的真实进度语义。
```

因此以下场景要特别注意：

```text
1. prompt_logprobs 可能设置 skip_reading_prefix_cache；
2. rejected draft 会回滚 num_computed_tokens；
3. external KV invalid blocks 会触发 recompute / skip output；
4. encoder cache 释放要避开 pending placeholders；
5. prefix cache 的 hash 需要覆盖 drafter 的前瞻 token（num_hash_lookahead_tokens）。
```

encoder cache 释放中也能看到 placeholder 边界：

```python
start_pos + num_tokens
<= request.num_computed_tokens - request.num_output_placeholders
```

这说明：

```text
只要 async placeholders 还可能因为 draft rejection 回滚，
就不能过早释放相关 encoder input。
```

prefix cache 的 hash 前瞻则由配置统一给出：

```python
@property
def num_hash_lookahead_tokens(self) -> int:
    """Next tokens the drafter's own KV at a position depends on, which
    prefix-cache block hashes must cover."""
    if self.draft_kv_depends_on_lookahead:
        return self.num_prefill_lookahead_tokens
    return 0
```

---

## 16. 输出边界：accepted 可以为 0

如果第一个 draft 就被拒绝：

```text
scheduled_spec_token_ids = [A, B, C]
RejectionSampler output = [X, -1, -1, -1]
generated_token_ids = [X]
```

Scheduler 计算：

```text
num_accepted = len([X]) - 1 = 0
num_rejected = 3
```

对应代码：

```python
num_accepted = max(len(generated_token_ids) - num_sampled, 0)
num_rejected = len(scheduled_spec_token_ids) - num_accepted
```

这说明：

```text
spec decode 不保证每轮都接受 draft；
最差情况下只输出 recovered token；
甚至如果请求被 discard / abort，本轮可能不提交 token。
```

---

## 17. 输出边界：全部接受时会有 bonus token

RejectionSampler 的术语定义：

```text
If all proposed tokens are accepted, the bonus token is added to the end of the sequence.
```

因此：

```text
scheduled draft = [A, B, C]
all accepted
bonus = D
最终 output = [A, B, C, D]
```

Scheduler 没有显式 bonus 标签。

它通过长度推断：

```text
num_accepted = len(output) - num_sampled_tokens_per_step
```

所以当 `num_sampled_tokens_per_step = 1`：

```text
len([A,B,C,D]) - 1 = 3 accepted draft tokens。
```

diffusion / pooling 的 `num_sampled_tokens_per_step = 0`，此时不会额外产生 bonus token。

---

## 18. 输出边界：stop / EOS 可能裁掉多 token 输出后缀

spec decode 一轮可能输出多个 token。

Scheduler 提交时逐个 append 并检查 stop：

```python
for num_new, output_token_id in enumerate(new_token_ids, 1):
    request.append_output_token_ids(output_token_id)
    stopped = check_stop(request, self.max_model_len)
    if stopped:
        # num_computed_tokens covers all new tokens but the last one.
        if not is_stale:
            request.num_computed_tokens -= len(new_token_ids) - num_new
        del new_token_ids[num_new:]
        break
```

边界：

```text
RejectionSampler 可能给出 [A, B, C, D]；
如果 B 触发 stop，Scheduler 最终只提交 [A, B]；
C/D 不会出现在 EngineCoreOutput.new_token_ids。
```

这也意味着：

```text
accepted/rejected 统计可能在裁剪前完成；
用户可见输出以 stop 裁剪后的 new_token_ids 为准；
num_computed_tokens 也会扣掉被裁掉的 token。
```

---

## 19. draft 被跳过的边界

当本轮不需要新 draft 时，Scheduler 通过两个字段表达：

```python
# Whether no scheduled request can use the drafts proposed after this step
# (non-final prefill chunks, or requests sure to reach max_tokens), so the
# drafter can skip proposing them.
skip_drafts: bool = False

# Dynamic speculative decoding: optimal K chosen by scheduler.
num_spec_tokens_to_schedule: int = 0
```

Worker 侧据此决定本轮 draft 宽度：

```python
# Propose no drafts (K=0) when no DP rank's scheduled requests can use them.
skip_drafts = (
    dp_sync_state.skip_drafts
    if dp_sync_state is not None
    else scheduler_output.skip_drafts
)
self.execute_model_state = ExecuteModelState(
    ...
    num_spec_tokens_to_schedule=(
        0 if skip_drafts else scheduler_output.num_spec_tokens_to_schedule
    ),
)
```

`sample_tokens()` 里再清空多余槽位：

```python
if num_spec_tokens < self.num_speculative_steps:
    draft_tokens[:, num_spec_tokens:] = -1
```

原因：

```text
宁可本轮不提出 draft，也不能保留上一轮的 stale draft；
否则 Scheduler 可能在下一轮误消费旧 draft，
对含 Mamba recurrent state 的模型还会污染状态和 logprobs。
```

另外，`can_skip_drafts` 只在有 lookahead 预留时启用：

```python
self.can_skip_drafts = self.num_lookahead_tokens > 0
```

因为只有自带前向的 drafter 才需要预留 lookahead slots。

---

## 20. Pipeline Parallel 的边界

PP 下 sampled tokens 需要在 rank 之间广播。`sample_tokens()` 中最后 rank 广播、非最后 rank 接收：

```python
if self.pp_handler is not None:
    # Broadcast to non-last PP ranks (handles spec decode multi-token).
    self.pp_handler.broadcast(
        sampler_output.sampled_token_ids,
        num_sampled,
        num_rejected,
        input_batch,
    )
```

非最后 rank：

```python
all_decode_next = self.pp_handler.receive(
    input_batch, recv_drafts=num_spec_tokens > 0
)
# Optimistically update num_computed_tokens for entire batch here.
# Will be adjusted for rejections if necessary in update_requests.
self.postprocess_num_computed_tokens(input_batch)
```

原因：

```text
PP first rank 负责后续 input token / embedding；
PP last rank 才产生 logits / sampled tokens；
两者之间不能假设有直接本地共享 sampled token 状态。
```

Scheduler 侧还有 PP + async 的节流：

```python
if self.current_step < request.next_decode_eligible_step:
    # PP+async: enforce `pp_size` steps between same-req decodes
    # to match worker-side sampled-tokens broadcast slot ring cadence.
    req_index += 1
    continue
```

`decode_stagger` 由 `AsyncScheduler` 设置成 `pipeline_parallel_size`（XPU 且未开启 `VLLM_XPU_PP_MICROBATCH` 时为 1）。

---

## 21. Context Parallel / interleave 的边界

`check_attention_cp_compatibility()` 中：

```python
if vllm_config.speculative_config is not None and interleave_size > 1:
    assert layer_impl.supports_mtp_with_cp_non_trivial_interleave_size, (
        "MTP with cp_kv_cache_interleave_size > 1 is not "
        f"supported in {layer_impl.__class__.__name__}."
    )
```

含义：

```text
Spec decode + CP KV cache interleave size > 1 需要 attention backend 显式支持；
否则断言失败。
```

原因是：

```text
spec decode 会让 decode query len 变成 num_speculative_tokens + 1；
CP / DCP / interleave 会改变 KV / attention 分片布局；
attention backend 必须能同时理解这两套布局。
```

同一函数还要求 PCP 有 backend 支持，且 DCP 下 attention 实现必须返回 decode 的 softmax LSE。

---

## 22. CUDA graph / compilation 的边界

spec decode 下 decode query length 大于 1，FULL decode CUDA graph 需要 attention backend 支持 uniform batch。`resolve_cudagraph_mode_and_sizes()` 中：

```python
# check that if we are doing spec-decode + decode full-cudagraphs it is
# supported
if (
    cudagraph_mode.decode_mode() == CUDAGraphMode.FULL
    and uniform_decode_query_len > 1
    and min_cg_support.value < AttentionCGSupport.UNIFORM_BATCH.value
):
    msg = (
        f"CUDAGraphMode.{cudagraph_mode.name} is not supported"
        f" with spec-decode for attention backend "
        f"{min_cg_attn_backend} (support: {min_cg_support})"
    )
    if self.splitting_ops_contain_attention():
        msg += "; setting cudagraph_mode=PIECEWISE"
        cudagraph_mode = CUDAGraphMode.PIECEWISE
    else:
        msg += "; setting cudagraph_mode=NONE"
        cudagraph_mode = CUDAGraphMode.NONE
    logger.warning(msg)
```

`uniform_decode_query_len` 的语义由 `VllmConfig.uniform_decode_query_len` 定义：decode step 为“新采样 token + 每个 draft token”各提交一行 query，因此最宽的 uniform decode batch 是 `max_num_seqs * uniform_decode_query_len` token。

FULL decode graph 的 request 数网格由配置控制：

```text
decode_cudagraph_capture_request_sizes: 每个请求的 query length 为 q，
  runner 按 n 个请求 = n * q 个 token 捕获，直到 n * q 不超过预算；
  一 token 的 draft decode（EAGLE / EAGLE3 / MTP）则按 max_num_seqs 取网格。
```

adaptive verification 下目标模型的 decode batch 会混有不同 query length，此时改用按 token 数键控的 FULL graph，上限是 `max_decode_cudagraph_capture_requests * (1 + num_speculative_tokens)`。

所以：

```text
num_speculative_tokens 不只影响算法；
还会影响 CUDA graph capture size、query length 网格和编译形态。
```

---

## 23. routed experts 的边界

routed experts 由 auxiliary output connector 交付，Scheduler 不按 scheduled range 切片：

```python
if self.aux_output_connector is not None and should_emit_output:
    routed_experts = self.aux_output_connector.take_output(
        request, model_runner_output.aux_output_connector_output
    )
```

connector 用 finalized token 边界截取：

```python
token_end = request.num_tokens - 1
local_end = token_end - request_output.token_start
...
return request_output.rows[:local_end]
```

边界：

```text
普通 decode 与 spec decode 都只返回 finalized token 对应的行；
rejected draft 位于 finalized 边界之后，不能作为输出 routed experts 返回。
```

另外，aux 输出 worker 侧会显式丢弃被拒绝的后缀：

```python
for request_id, token_start, start, end, sampled, rejected in zip(
    self.request_ids,
    self.token_starts.tolist(),
    query_start_loc[:-1],
    query_start_loc[1:],
    num_sampled.tolist(),
    num_rejected.tolist(),
    strict=True,
):
    ...
    # Capture precedes speculative acceptance, so discard the rejected
    # suffix. Batch boundaries still span the full executed range.
```

standalone CPU runner 则把 routed-expert auxiliary outputs 列为不支持。

---

## 24. structured output + async draft token 回传边界

`DraftTokensHandler.begin_step()` 记录本轮哪些请求需要真实 draft ids：

```python
self._spec_decode_req_ids = (
    scheduler_output.scheduled_spec_decode_tokens.keys()
    if scheduler_output.has_structured_output_spec_decode
    else None
)
```

`set_draft_tokens()`：

```python
if not input_batch.has_structured_output_reqs:
    # No draft token validation needs to be performed by
    # the scheduler for this batch. Record draft token widths only.
    num_draft_tokens = draft_tokens.shape[1]
    for req_id in input_batch.req_ids:
        self._draft_tokens_by_req[req_id] = num_draft_tokens
    return

# For spec decoding + structured outputs, we must transfer the
# draft tokens back to the scheduler for grammar validation.
copy_event = torch.Event(blocking=True)
...
draft_tokens_np = async_copy_to_np(draft_tokens)
```

`get_draft_tokens()` 在没有真实 ids 时用宽度构造占位：

```python
if isinstance(drafts, int):
    # Construct placeholders from draft token width.
    draft_token_ids.append([-1] * drafts)
```

含义：

```text
没有 structured output 时，Scheduler 不一定需要知道真实 draft token ids；
有 structured output 时，Scheduler 必须拿到真实 draft token ids 做 grammar.validate_tokens()。
```

这也是 spec decode + structured output 性能边界：

```text
为了 grammar 校验，draft tokens 需要 GPU→CPU 回传和一次同步点。
```

---

## 25. 不同 proposer 的边界

proposer 由 `SpeculatorConfig` 声明的行为驱动，而不是由 ModelRunner 按 method 硬编码分支：

```text
uses_target_hidden_states：是否需要 target 的 hidden states（EAGLE / EAGLE3 风格）
draft_kv_depends_on_lookahead：drafter 自身 KV 是否依赖前瞻 token
uses_separate_workspace_lane：是否在独立 workspace lane 里 draft
prefer_dense_token_history：是否偏好把完整 token 历史放 GPU（如 ngram）
proposes_draft_tokens：是否真的提出 draft（extract_hidden_states 为 False）
parallel_drafting：是否一次前向生成所有 draft（DFlash / DSpark）
```

`req_states.all_token_ids` 的存放位置也由它决定：

```python
# ngram_gpu and suffix decoding benefit from dense device residency because
# they scan active rows repeatedly during proposal.
use_dense_all_token_ids = ...
```

proposer 的运行时机在 `sample_tokens()` 中：先做输出拷贝与 state 后处理，再运行 drafter：

```python
# Postprocess results and update request states.
self.postprocess_sampled(...)

if self.speculator is not None:
    ...
    with self.draft_context():
        draft_tokens = self.speculator.propose(...)
```

所以不同 proposer 的边界不同：

```text
hidden-state drafter：需要 target hidden states，prefill lookahead 为 1；
GPU 侧 drafter：输出拷贝可与 proposal 重叠；
ngram / suffix：可能偏好 dense token history，proposal 更偏 CPU/扫描型；
disable 某轮 proposal：由 skip_drafts / num_spec_tokens_to_schedule 控制。
```

---

## 26. rejection sample method 的边界

`SpeculativeConfig` 支持四种拒绝采样方式：

```python
RejectionSampleMethod = Literal["standard", "synthetic", "block", "fly"]
```

`RejectionSampler` 按方式设置行为：

```python
if rejection_sample_method == "synthetic":
    ...
    self.synthetic_conditional_rates = torch.tensor(
        unconditional_to_conditional_rates(
            spec_config.synthetic_acceptance_rates
        ),
        ...
    )
elif rejection_sample_method == "block":
    self.use_block_verification = True
elif rejection_sample_method == "fly":
    assert spec_config.fly_window_size is not None
    self.fly_window_size = spec_config.fly_window_size
```

synthetic 模式要求二选一，并要求：

```text
rates 长度等于 num_speculative_tokens；
rates 每项在 [0, 1]；
rates 单调不增；
acceptance_length 在 [1, num_speculative_tokens + 1]。
```

校验通过后会把 acceptance_length 归一成 per-position rates：

```python
self.synthetic_acceptance_rates = self._resolve_synthetic_acceptance_rates(
    self.num_speculative_tokens,
    self.synthetic_acceptance_rates,
    self.synthetic_acceptance_length,
)
self.synthetic_acceptance_length = None
```

FLy 模式还有额外约束：

```python
if not self.speculator_config.proposes_draft_tokens:
    raise ValueError(
        "FLy is not compatible with method='extract_hidden_states', ..."
    )
if self.num_speculative_tokens < 2:
    raise ValueError(
        "FLy requires num_speculative_tokens to be at least 2."
    )
```

含义：

```text
synthetic 不是普通 target/draft 概率 ratio test；
它主要用于模拟 acceptance 行为或 benchmark；
不能把 synthetic acceptance rate 当成真实 draft model 质量。
```

---

## 27. 性能边界：spec decode 不保证一定更快

Spec decode 提速依赖：

```text
1. draft tokens 接受率足够高；
2. drafter 成本明显低于 target decode；
3. 一次 target forward 验证多个 token 的收益超过额外 bookkeeping；
4. batch / CUDA graph / attention backend 能处理更长 decode query；
5. structured output / logprobs / bad_words 等额外同步开销不大。
```

可能变慢的场景：

```text
- acceptance rate 很低，第一个 draft 经常 rejected；
- draft model 太大或 TP / communication 成本高；
- structured output 频繁裁剪 draft，且需要回传 draft tokens；
- 采样参数复杂，penalties / bad_words / logprobs 需要按行展开处理；
- batch 很小，drafter overhead 占比高；
- batch 很大，target logits / logprobs / 输出回收成本变高；
- max_model_len 附近频繁跳过或截断 draft；
- adaptive verification / dynamic spec decoding 选出的 K 过小，收益不足；
- CUDA graph 因 attention backend 不支持 uniform batch 被降级。
```

所以 spec decode 的正确心智不是：

```text
启用后一定更快。
```

而是：

```text
当 draft 便宜且接受率高时，用额外状态复杂度换 decode 吞吐。
```

---

## 28. 常见边界场景示例

### 28.1 mixed batch：有些请求没有 draft

一个 batch 中可以同时有：

```text
请求 A：scheduled_spec_decode_tokens = [a1, a2, a3]
请求 B：scheduled_spec_decode_tokens = []
请求 C：没有 spec tokens
```

ModelRunnerOutput 最终仍按每个 request 给出 `sampled_token_ids`。

Scheduler 只有在：

```python
if scheduled_spec_token_ids and (...)
```

成立时才计算 accepted / rejected。

所以没有 draft 的请求会退化成普通输出回收。

### 28.2 structured output 把所有 draft 都裁掉

如果 `trim_spec_tokens()` 返回空：

```text
request.spec_token_ids = []
```

后续 Scheduler 可能不再把该请求视为本轮有 scheduled spec tokens。

结果：

```text
本轮只走普通 sampled token；
不会把 grammar 裁掉的 draft 当成 target accepted；
统计中 num_drafted / num_verified 由 Worker 上报，不会把 padding 当成真实 draft。
```

### 28.3 request 执行期间被 abort

Scheduler 回收时会检查：

```python
if request is None or request.is_finished():
    continue
```

即使 ModelRunner 已经产生 tokens，请求如果执行期间被 abort / finish，也不会继续落账。

### 28.4 stale 输出

抢占后回来的输出会先被识别为 stale：

```python
if request.num_stale_output_tokens > 0:
    output_is_stale = True
    request.num_stale_output_tokens -= num_tokens_scheduled
...
if output_is_stale and request.drop_stale_output:
    continue
```

如果 `drop_stale_output` 为 False，token 仍会交付，但 `num_computed_tokens` / placeholders 不再被这次输出修改。

### 28.5 uniform decode padding

为了保住 FULL CUDA graph，新建 decode 请求会被补齐到 `1 + num_spec_tokens`：

```python
padded_num_tokens = 1 + self.num_spec_tokens
# Pad only when there is room for the sampled token(s).
if (
    num_computed_tokens
    + padded_num_tokens
    + self.num_sampled_tokens_per_step
    <= self.max_model_len
):
    if padded_num_tokens > request_token_budget:
        # Prefer to not schedule than schedule un-padded.
        break
    num_new_tokens = padded_num_tokens
    pad_spec_decode = True
```

`pad_spec_decode` 为 True 时，本轮 scheduled spec tokens 是 `[-1] * num_spec_tokens`。这些位置不会成为 accepted token，但会占用 query 行与 KV slot。

---

## 29. 容易混淆的点

### 29.1 `scheduled_spec_decode_tokens` 是最终输出吗？

不是。

它表示：

```text
本轮交给 target model 验证的 draft tokens。
```

最终输出是：

```text
ModelRunnerOutput.sampled_token_ids
```

其中只包含 accepted draft tokens，以及 recovered / bonus token。

### 29.2 rejected draft 是否进入 Request.output_token_ids？

不会。

`AsyncOutput.get_output()` 会按 `num_sampled` 截断每行，`-1` 占位和 rejected 位置都不会留下。

Scheduler 只 append `generated_token_ids`。

### 29.3 accepted draft 是否还需要 target model 计算？

需要。

Spec decode 不是“不跑 target model”，而是：

```text
一次 target forward 验证多个 draft 位置。
```

accepted 只是说明 draft token 通过 target 分布检验，不能省略 target verification。

### 29.4 bonus token 是 draft model 给的吗？

不是。

bonus token 来自 target model 的 bonus logits，并通过普通 sampler 路径采样。

### 29.5 min_p / logit_bias 能和 spec decode 一起用吗？

能。它们作为内建 logits processor / 采样阶段按 expanded 行生效。

需要担心的不是“不支持”，而是：

```text
custom logits processor 必须按 draft 行正确处理，并且不能把 grammar mask 掉的 token 重新抬起来。
```

### 29.6 custom logits processor 能否自己保证兼容？

可以，只要有 V2 `LogitsProcessor` 接口，并遵守：

```text
按 logits 行处理、不重新放开 grammar mask、正确处理假设的 draft 历史。
```

不满足 V2 接口的类会在加载时报错。

### 29.7 structured output 下 draft token 被 grammar 裁掉，算 target rejected 吗？

不应该按“target 拒绝”理解。

这类 token 是 grammar 提前判定无效的 draft；它们不会成为 accepted token，因此计入 `num_rejected` 的差值口径，但 acceptance 统计要用 Worker 上报的 `num_drafted` / `num_verified` 解释。

### 29.8 spec decode 下 logprobs 为什么外层 list 长度会大于 1？

因为一轮可能输出多个 confirmed tokens。

OutputProcessor 的 logprobs processor 也承认这个场景：

```text
Outer lists are only of len > 1 if EngineCore made >1 tokens in prior step (e.g. in spec decoding).
```

---

## 30. 排查问题时看哪些对象

如果 spec decode 输出不符合预期，优先看这几个对象：

```text
SpeculativeConfig：
  method / num_speculative_tokens / draft model / draft TP / max_model_len / rejection_sample_method。

VllmConfig：
  num_scheduled_spec_tokens / num_lookahead_tokens / num_prefill_lookahead_tokens /
  num_hash_lookahead_tokens / uniform_decode_query_len。

Request：
  output_token_ids / spec_token_ids / num_computed_tokens / num_in_flight_tokens /
  num_output_placeholders / num_output_placeholder_steps。

SchedulerOutput：
  num_scheduled_tokens / scheduled_spec_decode_tokens / num_spec_tokens_to_schedule /
  skip_drafts / has_structured_output_requests / has_structured_output_spec_decode /
  pending_structured_output_tokens。

RequestState：
  num_computed_tokens / num_computed_tokens_np / draft_tokens / total_len。

ModelRunnerOutput：
  sampled_token_ids / num_drafted_tokens_per_req / num_verified_tokens_per_req。

EngineCoreOutput：
  new_token_ids / finish_reason / stop_reason / spec_decode_metrics。
```

最小定位链路：

```text
Request.spec_token_ids
  → SchedulerOutput.scheduled_spec_decode_tokens
  → RequestState.draft_tokens
  → RejectionSampler.sampled_token_ids
  → ModelRunnerOutput.sampled_token_ids
  → Scheduler.update_from_output()
  → Request.output_token_ids / EngineCoreOutput.new_token_ids
```

---

## 31. 从“回答问题”的角度总结

如果要问：

```text
Spec decode 有哪些限制和边界场景？
```

可以回答：

```text
Spec decode 的主要限制来自状态一致性。它把一次 decode 扩展成“多个 draft token + 一个 bonus/recovered token”的验证过程，因此任何会影响 token 合法性、采样分布或 KV 进度的功能，都必须按 draft-token 级别对齐。

配置上，num_speculative_tokens 必须有效且与 draft 的 n_predict 兼容；draft model 若自带词表，必须和 target vocab 一致；draft TP / DCP 只能是 1 或与 target 对齐；draft max_model_len 会被截到 draft 与 target 的较小值。不同 method 由各自的 SpeculatorConfig 决定实现，缺失 speculator_class 时 worker 直接 NotImplementedError；standalone CPU runner 不支持 spec decode。

采样上，custom logits processor 已支持但必须按 logits 行处理，并遵守“不重新放开 grammar mask”的约束；pooling 模型会拒绝 custom processor。min_p / logit_bias / penalties / bad_words 都是内建阶段，按每个 draft 位置一行生效。allowed_token_ids、bad_words、penalties 依赖 expanded_idx_mapping / expanded_local_pos 与假设的 draft 历史。

structured output 下，draft tokens 先经 trim_spec_tokens() 去掉 padding 与 grammar-invalid 后缀，grammar bitmask 按固定 mask_stride（1 + num_spec_tokens，diffusion 无 bonus row）对齐。最终 accept_tokens() 只接受 reasoning 结束之后的 confirmed new_token_ids；如果 grammar 拒绝，就说明状态错位。

KV / 调度上，Scheduler 会乐观推进 num_computed_tokens / num_in_flight_tokens，但 rejected draft 必须回滚；async scheduling 还要回滚 num_output_placeholders，并处理 stale 输出。prefill chunk 会忽略 draft tokens；接近 max_model_len 或不需要 draft 时通过 num_spec_tokens_to_schedule / skip_drafts 跳过 proposal。external KV connector、prefix cache、encoder cache 释放都要避开 pending draft rejection 带来的进度回滚。

输出上，一轮 spec decode 可能 accepted=0，也可能全部 accepted 并额外产生 bonus token；stop/EOS 可能出现在多 token 输出中间，Scheduler 会裁掉后缀并修正 num_computed_tokens。OutputProcessor 最终只消费 EngineCoreOutput.new_token_ids 与 packed_logprobs，不再区分 accepted、recovered、bonus。
```

职责边界可以概括为：

```text
配置层决定能不能启用；
Scheduler 决定能验证哪些 draft；
ModelRunner / speculator 决定能不能生成下一轮 draft；
RejectionSampler 决定 accepted / recovered / bonus；
Scheduler.update_from_output() 负责回滚 rejected 并提交 confirmed tokens。
```

---

## 32. 最关键流程图

```text
配置阶段

SpeculativeConfig
  → method / num_speculative_tokens / n_predict 校验
  → draft model / vocab / TP / DCP / max_model_len 校验
  → speculator_config 选择实现
  → async / runner / backend 兼容性判断
```

```text
调度阶段

Request.spec_token_ids
  → Scheduler.schedule()
      → scheduled_spec_decode_tokens
      → num_scheduled_tokens
      → num_spec_tokens_to_schedule / skip_drafts
      → max_model_len / token_budget / input_budget / chunked prefill 限制
```

```text
执行阶段

GPUModelRunner.execute_model()
  → prepare_inputs()
  → combine_sampled_and_draft_tokens()
  → prepare_pos_seq_lens(num_computed_tokens)
  → compute_slot_mappings(positions)
  → target model forward
  → logits
  → grammar bitmask 按 mask_stride 对齐
  → RejectionSampler
```

```text
采样阶段

RejectionSampler
  → sampler.apply_sampling_params：
      logit_bias / penalties / bad_words / custom processors
      → thinking budget forcing
      → temperature
      → min_p
      → top-k / top-p
  → bonus token：普通 sampler 路径
  → rejection_sample()
  → [accepted..., recovered/bonus, -1 padding]
  → AsyncOutput.get_output() 按 num_sampled 截断
  → valid_sampled_token_ids
```

```text
回收阶段

Scheduler.update_from_output()
  → generated_token_ids = ModelRunnerOutput.sampled_token_ids[req_index]
  → scheduled_spec_token_ids = SchedulerOutput.scheduled_spec_decode_tokens[req_id]
  → num_accepted = len(generated_token_ids) - num_sampled
  → num_rejected = len(scheduled_spec_token_ids) - num_accepted
  → rollback num_computed_tokens / num_output_placeholders
  → append confirmed new_token_ids
  → structured_output_manager.accept_tokens(request, new_token_ids)
  → collect logprobs / routed experts
  → EngineCoreOutput.new_token_ids
```

---

## 33. 最小心智模型

如果只记一条：

```text
Spec decode 的边界不是“多采几个 token”，而是“多验证几个候选 token 后，只提交 confirmed tokens，并回滚所有没有成为真实上下文的状态”。
```

再压缩成一句话：

```text
只要某个功能会改变 token 合法性、采样分布或 KV 进度，就必须和 accepted / rejected / recovered / bonus 的语义对齐；对不具备这种对齐能力的功能，vLLM 要么禁用，要么降级，要么在回收阶段显式修正。
```
