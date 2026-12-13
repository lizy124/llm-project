# 08. logits 与 sampling 相关算子如何工作？

源码位置：

- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/sample/sampler.py`
- `vllm/v1/worker/gpu/sample/states.py`
- `vllm/v1/worker/gpu/sample/output.py`
- `vllm/v1/worker/gpu/sample/gumbel.py`
- `vllm/v1/worker/gpu/sample/logprob.py`
- `vllm/v1/worker/gpu/sample/prompt_logprob.py`
- `vllm/v1/worker/gpu/sample/penalties.py`
- `vllm/v1/worker/gpu/sample/bad_words.py`
- `vllm/v1/worker/gpu/sample/logit_bias.py`
- `vllm/v1/worker/gpu/sample/min_p.py`
- `vllm/v1/worker/gpu/sample/thinking_budget.py`
- `vllm/v1/worker/gpu/sample/logits_processor/interface.py`
- `vllm/v1/worker/gpu/structured_outputs.py`
- `vllm/v1/worker/gpu/spec_decode/rejection_sampler.py`
- `vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py`
- `vllm/v1/sample/ops/topk_topp_sampler.py`
- `vllm/v1/sample/ops/topk_topp_triton.py`
- `vllm/v1/outputs.py`
- `vllm/_custom_ops.py`

这个问题关注：logits processor、logprobs、top-k / top-p、temperature、min-p、repetition penalty、rejection sampling、structured output bitmask 等输出侧计算如何通过算子或张量操作完成。

---

## 1. 一句话回答

sampling / logits 算子负责把模型 forward 产出的 hidden states 或 logits，变成当前 step 的 sampled token ids，并在同一条链路上完成结构化输出约束、bad words、penalty、temperature、min-p、top-k / top-p、logprobs 和 speculative decoding 的接受 / 拒绝计算。

最小链路是：

```text
hidden states
  → compute_sample_logits / lm_head
  → grammar bitmask
  → logits processors：allowed ids & logit bias / penalties / bad words
  → thinking budget forcing
  → temperature / min_p
  → top-k / top-p + gumbel 或 fused sampler
  → sampled token ids / logprobs tensors
  → ModelRunnerOutput
```

在 V1 GPU worker 中，这条链路主要分成两段：

```text
execute_model()
  → forward
  → 暂存 ExecuteModelState（input_batch、hidden_states、attn_metadata 等）
  → 暂不产出 token

sample_tokens(grammar_output)
  → 取 ExecuteModelState
  → compute_sample_logits
  → apply_grammar_bitmask
  → Sampler 或 RejectionSampler
  → bookkeeping
  → ModelRunnerOutput / AsyncModelRunnerOutput
```

---

## 2. logits 从哪里来

采样阶段的输入不是直接从模型 forward 返回给用户，而是由 `GPUModelRunner` 在 `execute_model()` 阶段保存 `ExecuteModelState`，在 `sample_tokens()` 阶段再据此计算 logits。

`ExecuteModelState` 的字段：

```text
input_batch
attn_metadata
slot_mappings_by_layer
hidden_states
aux_hidden_states
dp_sync_state
finished_req_ids
ec_connector_output
cudagraph_stats
num_spec_tokens_to_schedule
```

位置：`vllm/v1/worker/gpu/model_runner.py` 的 `ExecuteModelState`

注意 logits 本身不存进 `ExecuteModelState`：`sample_tokens()` 里先取 `hidden_states`，再对 `hidden_states[input_batch.logits_indices]` 调用：

```python
logits = self.model_state.compute_sample_logits(sample_hidden_states)
```

位置：`vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.sample()`

这样做的原因是：

```text
forward 只负责得到 hidden states；
sampling 需要 grammar、spec decode、logprobs、bookkeeping 等额外输入，
而且只对需要出 token 的 logits_indices 行做 lm_head。
```

所以 generation 模型中经常看到：

```text
execute_model() 返回 None 或暂不返回最终 token；
sample_tokens() 才构造 ModelRunnerOutput。
```

---

## 3. sample_tokens 的输出侧主链路

`sample_tokens()` 的关键路径在 `GPUModelRunner` 中：

```python
def sample_tokens(self, grammar_output: "GrammarOutput | None")
```

位置：`vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.sample_tokens()`

主要步骤是：

```text
1. 非最后一个 PP rank：接收 last rank 广播的 sampled token，更新本地状态；
2. 最后一个 PP rank：从 execute_model_state 取 hidden_states 和 input_batch；
3. 调 self.sample(hidden_states, input_batch, grammar_output) 得到 SamplerOutput；
4. PP 场景把 sampled tokens 广播给其他 rank；
5. 计算 prompt logprobs；
6. postprocess_sampled 更新 num_computed_tokens / last_sampled_tokens / all_token_ids；
7. 有 speculator 时生成下一步 draft tokens；
8. 构造 ModelRunnerOutput；
9. async scheduling 下包装成 AsyncModelRunnerOutput（`vllm/v1/worker/gpu/async_utils.py` 的 `AsyncOutput`）。
```

`GPUModelRunner.sample()` 内部才是真正的分流点：

```python
if input_batch.num_reqs == 0:
    sampler_output = None
elif input_batch.num_draft_tokens == 0 or self.rejection_sampler is None:
    sampler_output = self.sampler(logits, input_batch)
else:
    sampler_output = self.rejection_sampler(logits, input_batch, self.speculator.draft_logits)
```

位置：`vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.sample()`

---

## 4. Sampler 的职责边界

`Sampler` 定义在：`vllm/v1/worker/gpu/sample/sampler.py`

它的 `__call__()` 是普通 generation step 的核心采样入口：

```python
def __call__(
    self,
    logits: torch.Tensor,
    input_batch: InputBatch,
) -> SamplerOutput
```

位置：`vllm/v1/worker/gpu/sample/sampler.py` 的 `Sampler.__call__()`

从实现可以把它理解成 6 步：

```text
1. 可选统计 logits 中的 NaN（VLLM_COMPUTE_NANS_IN_LOGITS）；
2. 判断本 step 是否需要 logprobs（get_logprobs_dims）；
3. 调 self.sample(...)：
     apply_sampling_params（logits processors / thinking budget / temperature / min_p）
     → top_k / top_p
     → gumbel_sample 或 FlashInfer/XPU 融合采样；
4. 可选 trace replay 覆盖 sampled token；
5. 需要 logprobs 时 compute_topk_scores；
6. 组装 SamplerOutput。
```

这里的 `SamplerOutput` 是 GPU 张量结构（`vllm/v1/worker/gpu/sample/output.py` 的 `SamplerOutput`）：

```text
sampled_token_ids: torch.Tensor  # [num_requests, 1]；spec decode 下不同
logprobs_tensors: LogprobsTensors | None
num_nans: torch.Tensor | None
num_sampled: torch.Tensor
num_rejected: torch.Tensor
sampling_mask_tensors: SamplingMaskTensors | None
```

`vllm/v1/outputs.py` 里另有一个只有 `sampled_token_ids` / `logprobs_tensors` 两个字段的 `SamplerOutput`，是更早的结构定义；当前 GPU 采样路径使用的是 `sample/output.py` 那份。

---

## 5. 控制信息放在哪里

Sampler 不直接读取用户请求对象。每个 request 的采样参数被拆成几组状态，在 `add_request()` 时写入、`apply_staged_writes()` 时批量上 GPU。

`vllm/v1/worker/gpu/sample/states.py` 的 `SamplingStates` 持有：

```text
temperature
draft_temperature（draft_temperature_scale 生效时单独一份）
top_k
top_p
min_p
seeds / seeds_set
num_logprobs
```

各 processor 自己持有：

```text
LogitBiasState：allowed_token_ids、logit bias
PenaltiesState：repetition / frequency / presence penalty、prompt_bin_mask、output_bin_counts
BadWordsState：bad_word_token_ids、bad_word_offsets、num_bad_words
ThinkingBudgetState：thinking budget 状态
LogprobTokenIdsState：logprob_token_ids
TraceReplayState：forced trace
```

每 step 按 `InputBatch` 的 `expanded_idx_mapping` / `idx_mapping` / `expanded_local_pos` / `positions` 取对应行，所以 sampling 算子不是只看 logits，还要看每个 request 的 sampling params 和历史输出 token。

spec decode 需要的 draft token 信息来自 `InputBatch`（`num_draft_tokens`、`draft_tokens` 由 `req_states.draft_tokens` 提供），不再有独立的 `spec_token_ids` 字段。

---

## 6. grammar / structured output 如何影响 logits

结构化输出约束在采样前执行，而不是采样后修正。

在 `GPUModelRunner.sample()` 中：

```python
if grammar_output is not None and logits.shape[0] > 0:
    self.structured_outputs_worker.apply_grammar_bitmask(
        logits,
        input_batch,
        grammar_output.structured_output_request_ids,
        grammar_output.grammar_bitmask,
    )
```

位置：`vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.sample()`

实现在：`vllm/v1/worker/gpu/structured_outputs.py` 的 `StructuredOutputsWorker.apply_grammar_bitmask()`

这一步的作用是：

```text
grammar bitmask
  → 标记当前 request 允许 / 禁止的 token
  → 对 logits 中非法 token 写入 -inf
  → 后续 Sampler 只能从合法 token 空间采样
```

bitmask 通过 UVA buffer 传入，Triton kernel 是 `_apply_grammar_bitmask_kernel`；每行按 bit 读取，`bitmask & (block_offset < vocab_size)` 的位置写 `-inf`。`mask_stride` 允许多个 draft 位置各占一行，kernel 会跳过超过 `cu_num_logits` 的无效位置。

因此 structured output 是采样空间约束，不是输出文本后处理。

---

## 7. allowed ids、bad words、logit bias 和 logits processors

`Sampler.__init__()` 里按流水线顺序注册 processors：

```python
self.logits_processors = [
    logit_bias_state,      # bias 相加
    self.penalties_state,  # penalty 缩放
    bad_words_state,
    *custom_logits_processors,
]
```

注释明确说明顺序是 pipeline order：bias 先加、penalties 后缩放，两者不可交换。

位置：`vllm/v1/worker/gpu/sample/sampler.py` 的 `Sampler.__init__()`

`apply_sampling_params()` 的执行顺序是：

```text
1. 若没有任何 request 需要处理，直接返回 logits；
2. 复制一份 FP32 contiguous logits（Triton kernel 对 row stride 有 specialization）；
3. 依次跑 self.logits_processors：
     LogitBiasState.apply()  → logit bias + allowed_token_ids
     PenaltiesState.apply()  → repetition / frequency / presence
     BadWordsState.apply()   → bad words continuation 置 -inf
     自定义 LogitsProcessor.apply()
4. ThinkingBudgetState.apply() → 必要时强制结束标记；
5. SamplingStates.apply_temperature()；
6. SamplingStates.apply_min_p()；
7. 可选 SamplingStates.apply_top_k_top_p()。
```

位置：`vllm/v1/worker/gpu/sample/sampler.py` 的 `Sampler.apply_sampling_params()`

每个 processor 都实现 `vllm/v1/worker/gpu/sample/logits_processor/interface.py` 的 `LogitsProcessor` 协议：`add_request()`、`apply_staged_writes()`、`apply(logits, ctx)`。

`allowed_token_ids` 由 `LogitBiasState`（`logit_bias.py`）处理，不是单独的 `allowed_token_ids_mask`。

这里大多数操作是 in-place 的，目的是减少额外 tensor 分配。

---

## 8. penalties 如何应用

penalty 逻辑在 `PenaltiesState`：

```text
add_request()     记录 repetition / frequency / presence penalty
apply_staged_writes() 用 bincount() 初始化 prompt_bin_mask 与 output_bin_counts
apply()           调 apply_penalties(...)
```

位置：`vllm/v1/worker/gpu/sample/penalties.py` 的 `PenaltiesState` / `apply_penalties()` / `bincount()`

`apply_penalties()` 启动 Triton `_penalties_kernel`，它同时看：

```text
prompt_bin_mask        prompt 中出现过哪些 token（按 32-bit 打包）
output_bin_counts      已生成 token 的计数
repetition / frequency / presence penalty
expanded_local_pos     当前 token 在本 request 内的位置，用于累计 draft token
```

所以 penalty 本质是“基于历史 token 的 logits 重写”。`use_penalty()` 全为 False 时会跳过 kernel launch。

这也是为什么 async scheduling 下需要先把上一轮 sampled token 更新进 `req_states`，否则 penalty 看到的历史会落后一轮：`output_bin_counts` 由 `GPUModelRunner.postprocess_sampled()` 传出的 `sampler.penalties_state.output_bin_counts` 参与更新。

---

## 9. greedy sampling

现在没有单独的 greedy 分支和 `all_greedy` 提前返回。greedy 由 `gumbel_sample` 在 `temperature == 0.0` 时退化完成：

```text
temperature == 0 → 不叠加 Gumbel 噪声，直接 argmax
temperature > 0  → 加 Gumbel 噪声后 argmax
```

位置：`vllm/v1/worker/gpu/sample/gumbel.py` 的 `gumbel_noised_argmax()`

`SamplingStates.any_greedy()` 只用于判断本 step 能否使用融合 sampler：

```python
fused_sampler_eligible = not (
    (top_k is None and top_p is None)
    or (return_logprobs and self.logprobs_mode in PROCESSED_LOGPROBS_MODES)
    or self.sampling_states.any_greedy(idx_mapping_np)
    or self.sampling_states.any_explicit_seed(idx_mapping_np)
)
```

位置：`vllm/v1/worker/gpu/sample/sampler.py` 的 `Sampler.sample()`

也就是说，只要 batch 里有 greedy 请求或显式 seed 请求，就退回 `apply_top_k_top_p + gumbel_sample` 路径。

---

## 10. random sampling：temperature、min-p、top-k、top-p

随机采样入口是：

```python
processed_logits = apply_top_k_top_p(processed_logits, top_k, top_p)
sampled = gumbel_sample(
    processed_logits,
    expanded_idx_mapping,
    self.sampling_states.temperature.gpu,
    self.sampling_states.seeds.gpu,
    pos,
    apply_temperature=False,
    is_drafting=False,
    use_fp64=self.use_fp64_gumbel,
)
```

位置：`vllm/v1/worker/gpu/sample/sampler.py` 的 `Sampler._sample_random()`

temperature 在 `apply_sampling_params()` 阶段已经由 `apply_temperature()` 原地完成：

```text
_temperature_kernel：temperature 为 0 或 1 的 row 直接跳过，
其余 logits /= temperature
```

位置：`vllm/v1/worker/gpu/sample/gumbel.py` 的 `apply_temperature()` / `_temperature_kernel`

min-p 由 `vllm/v1/worker/gpu/sample/min_p.py` 的 `apply_min_p()` 完成；只有 batch 里真的有 `min_p != 0` 的请求才启动 kernel。

`gumbel_sample()` 用 murmur3 哈希从 `(seed, pos, token_id)` 生成确定性噪声，再取加噪 logits 的 argmax：

```text
Gumbel-max sampling：
logits + (-log(-log(u))) → argmax
```

`use_fp64=True` 时用 64-bit 版本 `murmur3_uniform64`，否则用 `murmur3_uniform32`。噪声由 token 自身索引，因此同一个 draft token 在 draft 与 target 两侧抽到同一份噪声，这是 spec decode 校验可对齐的前提。

`_gumbel_sample_kernel` 先分块算 local argmax，`_gumbel_combine_kernel` 再跨块汇总（NaN 优先，其次取第一个最大值，与 `torch.argmax` 一致）。

如果走融合 sampler，则直接把 `processed_logits` 交给 FlashInfer 或 XPU kernel，见下一节。

---

## 11. top-k / top-p 的 backend 选择

采样后端不再由独立的 `TopKTopPSampler` 类在 `__init__` 里绑定 `forward`，而是由 `Sampler` 在构造时决定可用后端，每个 step 再决定是否用融合路径。

`Sampler.__init__()`：

```python
self.use_flashinfer = (
    not return_sampling_mask and flashinfer_sampler_supported()
)
self.use_xpu_sampler = (
    not return_sampling_mask and not use_fp64_gumbel and xpu_sampler_supported()
)
```

位置：`vllm/v1/worker/gpu/sample/sampler.py` 的 `Sampler.__init__()`

所以可选路径是：

```text
CUDA + FlashInfer 可用 → flashinfer_sample
XPU + VLLM_XPU_USE_SAMPLER_KERNEL → xpu_sample
其他 → apply_top_k_top_p + gumbel_sample
       其中 apply_top_k_top_p 内部再分 Triton / CPU / PyTorch
```

没有 ROCm aiter sampling 分支。

### 11.1 FlashInfer 路径

`flashinfer_sampler_supported()` 会检查：

```text
必须是 CUDA；
VLLM_USE_FLASHINFER_SAMPLER 不能关闭；
has_flashinfer() 为真；
FlashInferBackend.supports_compute_capability 支持当前 compute capability；
SM 数必须大于 16（多 CTA top-k masking 需要）；
FlashInfer 能为当前 GPU / CUDA 工具链 JIT 编译。
```

位置：`vllm/v1/sample/ops/topk_topp_sampler.py` 的 `flashinfer_sampler_supported()`

默认不支持时 `warning_once` 后 fallback；用户显式设置了 `VLLM_USE_FLASHINFER_SAMPLER` 但仍不支持时抛 `RuntimeError`。

`flashinfer_sample()` 按 k / p 是否为空分别调用：

```text
flashinfer.sampling.top_p_sampling_from_probs
flashinfer.sampling.top_k_sampling_from_probs
flashinfer.sampling.top_k_top_p_sampling_from_logits
```

三条都传 `deterministic=True`。FlashInfer 的优势是避免对 logits 做完整排序。

位置：`vllm/v1/sample/ops/topk_topp_sampler.py` 的 `flashinfer_sample()`

### 11.2 XPU 融合 kernel

`xpu_sampler_supported()` 要求平台是 XPU 且 `VLLM_XPU_USE_SAMPLER_KERNEL` 打开。`xpu_sample()` 调 `torch.ops.vllm.xpu_topk_topp_sampler`，并从 `torch.xpu.default_generators` 取 seed/offset、调用后手工推进 offset。

因为它只从设备默认 generator 取噪声，所以 `use_xpu_sampler` 在 `use_fp64_gumbel` 打开时被禁用；batch 里有显式 seed 请求时也因 `fused_sampler_eligible` 为假而降级。

位置：`vllm/v1/sample/ops/topk_topp_sampler.py` 的 `xpu_sampler_supported()` / `xpu_sample()`

### 11.3 native 路径

native 路径是：

```text
apply_top_k_top_p()
  → gumbel_sample（Gumbel-max，而不是 multinomial）
```

随机采样没有直接用 `torch.multinomial`，而是用 Gumbel 噪声 + argmax，避免 `torch.multinomial` 带来的 CPU-GPU synchronization。

位置：`vllm/v1/worker/gpu/sample/gumbel.py` 的 `gumbel_sample()`

---

## 12. top-k / top-p mask 怎么算

入口是：

```python
def apply_top_k_top_p(logits, k, p)
```

位置：`vllm/v1/sample/ops/topk_topp_sampler.py` 的 `apply_top_k_top_p()`

选择逻辑：

```text
p 和 k 都为空：直接返回 logits；
HAS_TRITON 且 topk_topp_triton.is_supported(vocab_size)：Triton；
CPU 且架构属于 X86 / ARM / POWERPC / S390X：apply_top_k_top_p_cpu；
其他：apply_top_k_top_p_pytorch。
```

`is_supported()` 的条件是 `1 < vocab_size < 1<<20` 且设备在支持列表（覆盖 SM80/SM90/SM100/SM120、gfx942、gfx950 等）。注意这里没有 batch size 阈值——支持就直接走 Triton。

位置：`vllm/v1/sample/ops/topk_topp_triton.py` 的 `is_supported()` / `apply_top_k_top_p_triton()`

Triton 实现分两段：`_levels_kernel` 规划每行的阈值层级，`_filter_kernel` 按层级过滤；行数超过 `MAX_ROWS` 时按块切分处理。

PyTorch fallback（`apply_top_k_top_p_pytorch`）：

```text
1. 对 vocab 维度升序排序；
2. top-k：低于第 k 大阈值的 logits 设为 -inf；
3. top-p：softmax + cumsum，累计概率 <= 1 - p 的尾部设为 -inf（至少保留一个）；
4. scatter 回原 vocab 顺序。
```

top-k only 且允许 CPU sync 时走 `apply_top_k_only()`：用 `torch.topk` 避免完整排序。注释提醒这个路径涉及 GPU→CPU sync，可能影响 async scheduling 性能。

CPU 的 `apply_top_k_top_p_cpu()` 在 x86 上用 `vllm._cpu_ops.cpu_topk_topp_exact`，其他架构按 k/p 组合选 `cpu_topk_sampling` / `cpu_topp_sampling` / `cpu_topk_topp_sampling`。

---

## 13. logprobs 如何计算和收集

logprobs 模式（`vllm/config/model.py` 的 `LogprobsMode`）：

```text
raw_logprobs：对原始 logits 做 log_softmax；
raw_logits：直接保留原始 logits；
processed_logprobs：对处理后的 logits 做 log_softmax；
processed_logits：保留处理后的 logits。
```

普通路径中，`Sampler.__call__()` 若判定本 step 需要 logprobs（`get_logprobs_dims()` 非空），会先完成采样，再调 `compute_topk_scores()`。

位置：`vllm/v1/worker/gpu/sample/logprob.py` 的 `compute_topk_scores()`

### 13.1 top logprobs

`compute_topk_scores()` 做：

```text
1. 第 0 列固定为 sampled token；
2. num_logprobs > 0 时 torch.topk 取 top token id；
3. logits_mode 为真时直接 gather logits，否则 compute_token_logprobs()；
4. _ranks_kernel 计算 sampled token rank；
5. 拼成 LogprobsTensors。
```

`compute_token_logprobs()` 启动 `_topk_log_softmax_kernel`：该 kernel 逐行求 max 和 logsumexp，只输出 `token_ids` 指定位置的值，不 materialize 整个 `[batch, vocab]` 的 logprobs 张量。每轮 gather 宽度被 `_MAX_TOPK_BLOCK = 1024` 限制。

### 13.2 指定 token logprobs

`LogprobTokenIdsState` 保存每个 request 的 `logprob_token_ids`（最多 `MAX_LOGPROB_TOKEN_IDS` 个）。有 request 指定时，`compute_topk_scores()` 走另一条路径，用 `_fill_logprob_token_ids_kernel` 在 GPU 上构造：

```text
[token sampled, token A, token B, ...]
  → 有效位置 mask
  → gather / log_softmax
  → mask padding 为 -inf
  → 计算 sampled token rank
```

这样不会为了少数指定 token 而排序整行 vocab。

---

## 14. prompt logprobs 与 sampled logprobs 的区别

sampled logprobs 对应本 step 生成出来的 token。

prompt logprobs 对应 prompt token 本身的概率，由 `PromptLogprobsWorker` 计算：

```text
vllm/v1/worker/gpu/sample/prompt_logprob.py
  PromptLogprobsWorker.compute_prompt_logprobs()
  PromptLogprobsWorker.compute_prompt_token_id_logprobs()
```

最终按 request 组织成：

```text
prompt_logprobs_dict: dict[str, LogprobsTensors | None]
```

位置：`vllm/v1/outputs.py` 的 `ModelRunnerOutput.prompt_logprobs_dict`

也就是说：

```text
Sampler 负责生成底层 LogprobsTensors；
PromptLogprobsWorker 负责 prompt 侧的 logprobs；
GPUModelRunner bookkeeping 负责把它们按 request id、prompt / output 语义重新组织。
```

---

## 15. speculative decoding 的 rejection sampler

如果 `input_batch.num_draft_tokens > 0` 且存在 `rejection_sampler`，`GPUModelRunner.sample()` 不走普通 `Sampler`，而是走：

```python
self.rejection_sampler(logits, input_batch, self.speculator.draft_logits)
```

`RejectionSampler` 定义在：`vllm/v1/worker/gpu/spec_decode/rejection_sampler.py`

它实现的是 speculative sampling 的接受 / 拒绝算法。代码把 token 分成三类：

```text
accepted tokens：draft token 被 target distribution 接受；
recovered tokens：拒绝后从调整后的分布重新采样；
bonus tokens：所有 draft 都接受时，额外追加一个 target token。
```

最终输出：

```text
output tokens = accepted tokens + recovered tokens + bonus token
```

位置：`vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py` 的 `rejection_sample()`

`RejectionSampler.__init__()` 还会按 `spec_config.rejection_sample_method` 选择 `synthetic`（用预设接受率）、`block`（block verification）或 `fly`（FLy 动态窗口）模式。

---

## 16. RejectionSampler 的执行顺序

`RejectionSampler.__call__()` 的关键步骤：

```text
1. 可选统计 NaN；
2. gather_draft_sampled() 取每行 logits 对应的 input token 和 position，
   尚未采样过 prefill 的 draft 行置 -1；
3. 取 logprobs_dims；
4. _verify_in_chunks() 按 MAX_CHUNK_BYTES（1GB）切分请求，逐块：
     apply_sampling_params()  → logits processors / temperature / min_p / top_k / top_p
     rejection_sample()       → 接受 / 拒绝 / 重采样
     可选 _get_logprobs_tensors()
     可选 SamplingMaskTensors.from_logits()
5. get_num_sampled_and_rejected() 计算 num_sampled / num_rejected；
6. 组装 SamplerOutput。
```

位置：`vllm/v1/worker/gpu/spec_decode/rejection_sampler.py` 的 `RejectionSampler.__call__()`

注意：spec decode 下 bonus token 也由 `rejection_sample()` 的 resample 阶段一并产生，而不是再单独调一次普通 Sampler。

---

## 17. rejection_sample 的 kernel 路径

`rejection_sample()` 返回 `sampled [num_reqs, num_speculative_steps + 1]`（int64）和 `num_sampled [num_reqs]`（int32）。

输出 buffer：

```python
sampled = draft_sampled.new_empty(
    num_reqs, num_speculative_steps + 1, dtype=torch.int64
)
```

位置：`vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py` 的 `rejection_sample()`

主要 kernel：

```text
_rejection_kernel     按 request 接受 / 拒绝 draft token，写 num_sampled
_resample_kernel      对拒绝位置与 bonus 位置做加权重采样
_insert_resampled_kernel  把 resample 结果写回 sampled
```

辅助 kernel：

```text
_compute_local_logits_stats_kernel / _compute_cumulative_log_p_kernel
_compute_local_residual_mass_kernel / _compute_global_*
_seeded_resample_argmax
```

位置：`vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py`

greedy 与 random 的差异体现在 `temperature` 传入后 kernel 内部的分支：temperature 为 0 时退化为 argmax 接受，否则做基于概率比值的接受 / 拒绝。

---

## 18. grammar、penalty 和 spec decode 的组合

spec decode 下 target logits 是按 draft token 展平的：

```text
[num_logits, vocab_size]
```

`RejectionSampler._verify()` 先把暖好的 logits 交给 `self.sampler.apply_sampling_params()`，并传入：

```text
expanded_idx_mapping     每一行属于哪个 request state
idx_mapping / idx_mapping_np
draft_sampled            用于 bad words / penalty 计算 draft 历史
expanded_local_pos       行在 request 内的位置
seq_lens_upper_bound_np
```

位置：`vllm/v1/worker/gpu/spec_decode/rejection_sampler.py` 的 `RejectionSampler._verify()`

`apply_sampling_params()` 自身就是按 `expanded_idx_mapping` 展开的，`PenaltiesState` 的 `_penalties_kernel` 也用 `expanded_local_pos` 把 draft token 累加进 `output_bin_counts`，所以 request 级参数天然作用到 token 级，不需要再手工 `repeat_interleave`。

`rejection_sample()` 还接收 `skip_masked_vocab_blocks`（batch 中是否有请求可能被 mask 成 -inf），用于跳过多余的 vocab block，节省带宽。

这解释了为什么 spec decode 的 sampling 代码比普通 sampling 多一层 `cu_num_logits`、`num_draft_tokens` 和 `expanded_local_pos` 映射。

---

## 19. CPU / GPU 边界

sampling 链路中需要特别注意几类同步：

```text
- sampled_token_ids 最终要转成 Python list / numpy；
- logprobs tensors 最终要转成 LogprobsLists；
- penalty 的 bincount 与 num_logprobs 判断用 numpy 侧状态；
- top-k only 的 PyTorch fallback 可能触发 CPU sync；
- async scheduling 下把 D2H copy 放到独立 stream。
```

`LogprobsTensors.to_cpu_nonblocking()`、`SamplingMaskTensors.to_cpu_nonblocking()` 提供 non-blocking 的 D2H；异步输出包装在 `vllm/v1/worker/gpu/async_utils.py` 的 `AsyncOutput` 里，由 `AsyncModelRunnerOutput.get_output()` 统一等待。

位置：`vllm/v1/outputs.py` 的 `LogprobsTensors` / `AsyncModelRunnerOutput`

---

## 20. 与 CUDA Graph / torch compile 的关系

sampling 里有几处明显为 compile / cudagraph 做的处理：

```text
- 多数 logits 修改尽量 in-place，减少动态分配；
- Sampler 在 __init__ 里固定 use_flashinfer / use_xpu_sampler，避免运行中反复探测能力；
- 每 step 用 numpy 侧标志（needs_logits_processing / may_mask_logits / any_greedy / any_explicit_seed）快速决定跳过哪些 kernel；
- rejection sampler 的 kernel 对 max_spec_len 使用 do_not_specialize；
- Triton top-k/top-p kernel 对行数和层级参数使用 do_not_specialize；
- FlashInfer / Triton / PyTorch fallback 的分支会影响可捕获性和性能。
```

但严格来说，采样不一定都进入 full CUDA graph。模型 forward、attention、MLP 等算子更典型地处在 cudagraph replay 路径；sampling 更常见的问题是 D2H 同步和动态 request metadata 的开销。

---

## 21. 常见性能判断

### 21.1 为什么 top-p 慢

top-p 需要排序或专用采样 backend：

```text
sort vocab
  → softmax
  → cumsum
  → mask
  → scatter
```

大 vocab、大 batch 下 PyTorch fallback 会比较重，所以支持时会优先 Triton 或 FlashInfer。

### 21.2 为什么显式 seed 会变慢

batch 里有 `seeds_set` 为真的请求时，`fused_sampler_eligible` 为假，FlashInfer / XPU 融合路径都被禁用，只能回退 `apply_top_k_top_p + gumbel_sample`。

位置：`vllm/v1/worker/gpu/sample/sampler.py` 的 `Sampler.sample()`

### 21.3 为什么 logprobs 会增加成本

请求 logprobs 会额外做：

```text
逐行 max + logsumexp
torch.topk 或 GPU 侧 token id 填充
rank 计算
D2H copy / Python list 转换
```

因此 `max_num_logprobs`、`prompt_logprobs`、`logprob_token_ids` 都会增加输出侧开销。

---

## 22. 容易疑惑的点

### 22.1 logits processor 和 sampler 是一回事吗？

不是。

```text
logits processor：修改 logits 分布；
sampler / gumbel_sample / rejection_sample：从分布中选择 token。
```

但在 V1 里二者都封装在 `Sampler` 的 `apply_sampling_params()` + `sample()` 主流程中。

### 22.2 structured output 为什么要改 logits？

因为只有在采样前把非法 token 设为 `-inf`，才能保证采样结果天然满足 grammar 约束。

### 22.3 top-k / top-p 是 CUDA custom op 吗？

不固定。可能是 FlashInfer、XPU 融合 kernel、Triton，也可能是 PyTorch fallback 或 CPU C++ kernel。

### 22.4 sampled_token_ids 是什么 dtype？

普通采样里 `sampled.view(-1, 1)`，来源是 `gumbel_sample()` / `flashinfer_sample()` 返回的 `torch.int64`；spec decode 下 `rejection_sample()` 直接构造 `torch.int64` 的 `[num_reqs, num_speculative_steps + 1]`。所以 output 侧是 int64，不做 int32 压缩。

### 22.5 spec decode 为什么输出二维 token 矩阵？

因为一个 request 在一个 step 内可能接受多个 draft token，并额外追加 bonus token，所以输出 shape 是：

```text
[num_reqs, num_speculative_steps + 1]
```

有效 token 数由 `num_sampled` 给出，后续 parse / bookkeeping 按它截取。

---

## 23. 总结

logits / sampling 链路可以压缩成：

```text
logits
  → grammar bitmask
  → logits processors（bias / allowed ids / penalties / bad words）
  → thinking budget
  → temperature / min-p
  → top-k / top-p backend（Triton / PyTorch / CPU / FlashInfer / XPU）
  → gumbel argmax 或融合 sampler
  → logprobs gather
  → spec decode rejection（可选）
  → bookkeeping / async output copy
```

如果只记住一句话：

```text
vLLM 的 sampling 不是单个 multinomial 调用，而是一条围绕 request state、输出约束、logprobs、spec decode 和 backend fallback 组织起来的输出侧算子流水线。
```
