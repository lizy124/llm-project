# 04. Sampler 如何采样下一个 token？

源码位置：

- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/input_batch.py`
- `vllm/v1/worker/gpu/sample/sampler.py`
- `vllm/v1/worker/gpu/sample/states.py`
- `vllm/v1/worker/gpu/sample/logit_bias.py`
- `vllm/v1/worker/gpu/sample/penalties.py`
- `vllm/v1/worker/gpu/sample/bad_words.py`
- `vllm/v1/worker/gpu/sample/min_p.py`
- `vllm/v1/worker/gpu/sample/gumbel.py`
- `vllm/v1/worker/gpu/sample/logprob.py`
- `vllm/v1/worker/gpu/sample/output.py`
- `vllm/v1/worker/gpu/sample/thinking_budget.py`
- `vllm/v1/worker/gpu/sample/logits_processor/interface.py`
- `vllm/v1/sample/ops/topk_topp_sampler.py`
- `vllm/sampling_params.py`

本问题关注：Sampler 如何把 logits 变成 sampled token ids，以及 `temperature`、`top_k`、`top_p`、`min_p`、penalty、seed、grammar、logprobs 等参数如何在采样链路中发挥作用。

---

## 1. 一句话回答

Sampler 的职责是：

```text
每个 request 的 logits
  → 结构化输出 bitmask（在 ModelRunner 中先做）
  → allowed tokens / logit_bias / min_tokens stop token mask
  → penalties
  → bad words
  → thinking budget forcing
  → temperature / min_p
  → top_k / top_p
  → gumbel 或 FlashInfer / XPU 采样
  → sampled_token_ids + logprobs_tensors
```

在 GPU ModelRunner 路径中，采样入口是 `ModelRunner.sample()` 中的：

```python
sampler_output = self.sampler(logits, input_batch)
```

所以可以记成：

```text
ModelRunner 负责算 logits；
Sampler 负责把 logits 按每个请求的 SamplingParams 变成 token。
```

---

## 2. Sampler 在整条执行链路中的位置

generation 模型的一步输出大致是：

```text
SchedulerOutput
  → ModelRunner.execute_model() 准备输入并 forward
  → hidden_states[input_batch.logits_indices]
  → model_state.compute_sample_logits()
  → StructuredOutputsWorker.apply_grammar_bitmask()（可选）
  → self.sampler(logits, input_batch)
    或 self.rejection_sampler(logits, input_batch, speculator.draft_logits)（spec decode）
  → AsyncOutput / ModelRunnerOutput
  → Scheduler.update_from_output()
```

`ModelRunner.sample()` 中取 logits 的核心代码是：

```python
sample_hidden_states = hidden_states[input_batch.logits_indices]
logits = self.model_state.compute_sample_logits(sample_hidden_states)
```

如果有 structured output，则先修改 logits，再采样：

```python
self.structured_outputs_worker.apply_grammar_bitmask(
    logits,
    input_batch,
    grammar_output.structured_output_request_ids,
    grammar_output.grammar_bitmask,
)
```

然后才进入采样分流：

```python
if input_batch.num_reqs == 0:
    sampler_output = None
elif input_batch.num_draft_tokens == 0 or self.rejection_sampler is None:
    sampler_output = self.sampler(logits, input_batch)
else:
    sampler_output = self.rejection_sampler(
        logits,
        input_batch,
        self.speculator.draft_logits,
    )
```

也就是说：grammar bitmask 永远发生在 sampler / rejection sampler 之前。

---

## 3. Sampler 的两种用法：普通采样与投机解码验证

当前代码里真正的采样实现只有一套：

```text
vllm/v1/worker/gpu/sample/sampler.py
  GPU ModelRunner 使用的 stateful GPU sampler。
  每个 request 的 sampling 参数维护在 GPU/CPU backing state 中。

vllm/v1/sample/
  只保留 ops（topk_topp_sampler.py）等通用 kernel，不再有独立的 Sampler 类。
```

### 3.1 GPU sampler

`Sampler` 定义在 `vllm/v1/worker/gpu/sample/sampler.py`。

它在初始化时持有这些状态：

```text
SamplingStates：temperature / draft_temperature / top_k / top_p / min_p / seed / logprobs 数量；
PenaltiesState：repetition / frequency / presence penalty；
LogitBiasState：allowed_token_ids / logit_bias / min_tokens stop token mask；
BadWordsState：bad words 的 token 序列状态；
ThinkingBudgetState：thinking token budget forcing；
LogprobTokenIdsState：指定 token ids 的 logprobs 请求；
TraceReplayState：可选的回放采样状态。
```

`Sampler.__init__()` 还会维护一个按流水线顺序排列的 logits processor 列表：

```python
self.logits_processors = [
    logit_bias_state,
    self.penalties_state,
    bad_words_state,
    *custom_logits_processors,
]
```

注释解释了顺序原因：bias 是加法、penalties 是缩放，两者不可交换。

自定义 processor 由 `vllm/v1/worker/gpu/sample/logits_processor/loader.py` 中的 `build_custom_logits_processors()` 加载，必须实现该目录 `interface.py` 里的 `LogitsProcessor` 接口（`add_request` / `apply_staged_writes` / `apply`）。

### 3.2 投机解码下的验证

spec decode 下由 `RejectionSampler` 接管：

```text
vllm/v1/worker/gpu/spec_decode/rejection_sampler.py
  RejectionSampler.__call__(logits, input_batch, draft_logits)
  内部复用 Sampler.apply_sampling_params() 处理 sampling 参数，
  再调用 rejection_sampler_utils.rejection_sample() 做接受 / 拒绝。
```

因此两套入口共享同一套 sampling 参数状态，只是最终选 token 的算法不同。

---

## 4. Sampler 的输入是什么

新 GPU sampler 的入口是：

```python
def __call__(
    self,
    logits: torch.Tensor,
    input_batch: InputBatch,
) -> SamplerOutput:
```

它从 `InputBatch` 里取出：

```text
expanded_idx_mapping：logits row 到 request state idx 的映射；
idx_mapping：当前 batch 的 request state idx；
idx_mapping_np：idx_mapping 的 numpy 版本；
cu_num_logits_np：expanded logits 的累积边界；
expanded_local_pos：expanded logits 内每个 token 的本地位置；
positions[input_batch.logits_indices]：当前 logits 对应的位置；
input_ids[input_batch.logits_indices]：当前 logits 对应的输入 token；
seq_lens_cpu_upper_bound：seq_len 的 CPU 上界。
```

对应代码：

```python
expanded_idx_mapping = input_batch.expanded_idx_mapping
idx_mapping = input_batch.idx_mapping
idx_mapping_np = input_batch.idx_mapping_np
cu_num_logits_np = input_batch.cu_num_logits_np
expanded_local_pos = input_batch.expanded_local_pos
pos = input_batch.positions[input_batch.logits_indices]
input_ids = input_batch.input_ids[input_batch.logits_indices]
seq_lens_upper_bound_np = input_batch.seq_lens_cpu_upper_bound.numpy()
```

这些信息的作用是：

```text
logits 可能是 [num_logits, vocab_size]，
但每一行 logits 属于哪个 request、处在该 request 的哪个位置，
需要通过 input_batch 的 mapping 才能找到对应 sampling 参数和历史 token 状态。
```

普通采样下每个 request 只有一行 logits；spec decode 下每个 request 有 `num_draft_tokens + bonus` 行，因此需要 `expanded_local_pos` 区分位置。

---

## 5. SamplingParams 如何进入 GPU sampler

用户传入的采样配置定义在 `SamplingParams`：

```text
temperature
top_p
top_k
min_p
seed
presence_penalty
frequency_penalty
repetition_penalty
stop_token_ids
min_tokens
logprobs
prompt_logprobs
logprob_token_ids
allowed_token_ids
logit_bias
bad_words
structured_outputs
thinking_token_budget
```

在 GPU sampler 中，这些参数被拆到多个 state：

```text
SamplingStates.add_request()
  → temperature / draft_temperature / top_p / top_k / min_p / seed / num_logprobs

PenaltiesState.add_request()
  → repetition_penalty / frequency_penalty / presence_penalty

LogitBiasState.add_request()
  → allowed_token_ids / logit_bias / min_tokens + all_stop_token_ids

BadWordsState.add_request()
  → bad_words_token_ids

ThinkingBudgetState.add_request()
  → thinking_token_budget

LogprobTokenIdsState.add_request()
  → logprob_token_ids
```

ModelRunner 加入新请求时调用：

```python
self.sampler.add_request(req_index, new_req_data.sampling_params)
```

随后统一执行 staged writes：

```python
self.sampler.apply_staged_writes()
```

注意当前 `add_request()` 只接收 `req_idx` 和 `sampling_params`；请求的 prompt 长度等信息由共享的 `RequestState` 提供，不再作为单独参数传入。

### 5.1 SamplingParams 的基础校验

`SamplingParams.__post_init__()` 会先规范化参数：

```text
0 < temperature < _MAX_TEMP 时抬高到 _MAX_TEMP；
seed == -1 → None；
stop / stop_token_ids / bad_words 的 None 归一化为空列表；
logprobs=True → 1；
prompt_logprobs=True → 1；
temperature 接近 0 时转为 greedy，并重置 top_p/top_k/min_p。
```

基础范围校验包括：

```text
presence_penalty / frequency_penalty ∈ [-2, 2]
repetition_penalty > 0
temperature / top_p / top_k / min_p 等参数的范围校验在 _verify_args() 中完成
```

### 5.2 greedy 的特殊规则

当 `temperature < _SAMPLING_EPS` 时：

```python
self.top_p = 1.0
self.top_k = 0
self.min_p = 0.0
self._verify_greedy_sampling()
```

含义是：

```text
greedy 不需要 top_p / top_k / min_p；
并且 greedy sampling 下 n 必须为 1。
```

进入 `SamplingStates` 后，`top_k <= 0` 会被归一化为 `vocab_size`，`top_p` 初始值为 1.0，表示不限制。

---

## 6. GPU sampler 的主流程

`Sampler.__call__()` 的核心流程是：

```text
1. 从 InputBatch 取 request 映射和 logits 位置；
2. 可选统计 logits 中 NaN 数量（受 VLLM_COMPUTE_NANS_IN_LOGITS 控制）；
3. 判断是否需要返回 logprobs；
4. 调用 sample() 生成 token；
5. 可选用 trace replay 覆盖 sampled token；
6. 如果需要 logprobs，计算 top-k / 指定 token logprobs；
7. 计算每个 request 本轮有效 sampled token 数和 rejected 数；
8. 可选生成 sampling mask；
9. 组装 worker/gpu/sample/output.py::SamplerOutput。
```

对应代码：

```python
sampled, processed_logits = self.sample(...)
...
logprobs_tensors = compute_topk_scores(...)
...
num_sampled, num_rejected = get_num_sampled_and_rejected(...)
...
sampler_output = SamplerOutput(
    sampled_token_ids=sampled.view(-1, 1),
    logprobs_tensors=logprobs_tensors,
    num_nans=num_nans,
    num_sampled=num_sampled,
    num_rejected=num_rejected,
    sampling_mask_tensors=sampling_mask_tensors,
)
```

---

## 7. apply_sampling_params() 的处理顺序

真正修改 logits 的主函数是：

```python
def apply_sampling_params(...):
```

处理顺序是：

```text
raw logits
  → 如果没有 request 需要处理，直接返回（或按 batch-invariant logprobs 需要转 FP32）
  → copy 成连续 FP32 processed logits
  → LogitsContext 打包 batch / position 信息
  → logits_processors 依次执行：
       logit bias / allowed token ids / min_tokens
       repetition / frequency / presence penalties
       bad words mask
       自定义 logits processor
  → thinking budget forcing
  → temperature
  → min_p
  → top_k / top_p（可选跳过）
```

对应代码：

```python
for processor in self.logits_processors:
    logits = processor.apply(logits, ctx)
self.thinking_budget_state.apply(logits, ctx)
self.sampling_states.apply_temperature(logits, expanded_idx_mapping, idx_mapping_np)
self.sampling_states.apply_min_p(logits, expanded_idx_mapping, idx_mapping_np)
if skip_top_k_top_p:
    return logits
return self.sampling_states.apply_top_k_top_p(logits, expanded_idx_mapping, idx_mapping_np)
```

这个顺序很关键：

```text
约束类 mask / bias 先改可选空间；
penalty 再根据历史 token 调整分数；
thinking budget 最后强制结束标记，避免被其他阶段缩放；
temperature / min_p / top_k / top_p 最后塑造随机采样分布。
```

`needs_logits_processing` 和 `may_mask_logits` 两个 CPU 布尔数组用于跳过整批都不需要处理的 kernel 启动。

---

## 8. grammar / structured output 如何影响采样

structured output 不是采样后修正，而是采样前修改 logits。

GPU ModelRunner 中：

```python
if grammar_output is not None and logits.shape[0] > 0:
    self.structured_outputs_worker.apply_grammar_bitmask(
        logits,
        input_batch,
        grammar_output.structured_output_request_ids,
        grammar_output.grammar_bitmask,
    )
```

因此顺序是：

```text
compute_sample_logits()
  → grammar bitmask 把不合法 token logits 置为 -inf
  → sampler 内部再做 allowed_token_ids / bad_words / penalties / top-k / top-p
```

这保证最终 sampled token 从概率空间上就是合法 token，而不是采样后再“纠错”。

另外，`LogitBiasState` 的 `restore_when_all_masked` 会在 structured output 请求上做兜底：如果 min_tokens 屏蔽 stop token 后整行都变成 -inf，就恢复 stop token 的 logits，避免无 token 可选。

---

## 9. allowed_token_ids / logit_bias / min_tokens

这三类逻辑集中在 `vllm/v1/worker/gpu/sample/logit_bias.py` 的 `LogitBiasState`。

`LogitBiasState.add_request()` 会记录：

```text
allowed_token_ids：只允许这些 token（上限 MAX_NUM_ALLOWED_TOKEN_IDS）；
logit_bias：给指定 token 加 bias（上限 MAX_NUM_LOGIT_BIAS_TOKENS）；
min_tokens：没达到最小生成长度前，屏蔽 all_stop_token_ids。
```

真正 kernel 中的顺序是：

```text
1. 如果有 allowed_token_ids：
   先把整行 logits 写成 -inf，
   再恢复 allowed token 的原 logits。

2. 如果有 logit_bias：
   对指定 token 的 logits 加 bias。

3. 如果有 min_tokens 且 pos + 1 < min_len：
   把 all_stop_token_ids 写成 -inf；
   若 restore_when_all_masked 为真且整行都被 mask，
   则恢复这些 stop token 的有限 logits。
```

可以理解为：

```text
allowed_token_ids 决定“候选集合”；
logit_bias 调整“候选分数”；
min_tokens 临时禁止“过早停止”。
```

---

## 10. bad_words 如何屏蔽

bad words 的逻辑在 `vllm/v1/worker/gpu/sample/bad_words.py` 的 `BadWordsState`。

每个 bad word 被编码成 token 序列。采样时不是永远屏蔽整个序列，而是：

```text
如果当前已经生成的尾部 token 匹配某个 bad word 的前缀，
就把该 bad word 的最后一个 token logits 置为 -inf，
从而阻止完整 bad word 被生成出来。
```

对应 kernel 中的关键逻辑：

```python
prefix_len = bad_word_len - 1
...
if match:
    tl.store(logits_ptr + token_idx * logits_stride + last_token, -float("inf"))
```

它会同时考虑：

```text
历史输出 token（all_token_ids + prompt_len）；
当前 step / speculative 输入中的 token（input_ids 的 draft 部分）；
当前 token 在 expanded logits 中的位置（expanded_local_pos）。
```

所以 bad words 是一个依赖“上下文尾部匹配”的动态 mask。

---

## 11. penalties 如何生效

penalty 逻辑在 `vllm/v1/worker/gpu/sample/penalties.py` 的 `PenaltiesState`。

`PenaltiesState` 保存：

```text
repetition_penalty
frequency_penalty
presence_penalty
prompt_bin_mask
output_bin_counts
```

### 11.1 prompt_bin_mask 和 output_bin_counts

新请求加入时，如果启用了 penalty，会在 `apply_staged_writes()` 中调用 `bincount()` 统计：

```text
prompt_bin_mask：prompt 中出现过哪些 token（按 32 位打包）；
output_bin_counts：已经生成的输出 token 出现次数。
```

### 11.2 repetition penalty

kernel 中：

```text
如果 token 出现在 prompt 或 output 中：
  logits > 0：logits /= repetition_penalty
  logits <= 0：logits *= repetition_penalty
```

对应代码：

```python
scale = tl.where(prompt_bin_mask | output_bin_mask, rep_penalty, 1.0)
logits *= tl.where(logits > 0, 1.0 / scale, scale)
```

### 11.3 frequency / presence penalty

kernel 中：

```python
logits -= freq_penalty * output_bin_counts
logits -= pres_penalty * output_bin_mask
```

含义是：

```text
frequency_penalty：出现次数越多，扣分越多；
presence_penalty：只要出现过，就扣一次分。
```

注意 kernel 还会把当前 speculative step 中前面位置的 draft token 临时累加进 `output_bin_counts`，保证同一轮内多个位置看到一致的 penalty 上下文。

---

## 12. temperature 如何生效

`temperature` 存在 `SamplingStates.temperature` 中：

```python
self.temperature = UvaBackedTensor(max_num_reqs, dtype=torch.float32)
```

加入请求时写入：

```python
self.temperature.np[req_idx] = sampling_params.temperature
```

采样时：

```python
self.sampling_states.apply_temperature(logits, expanded_idx_mapping, idx_mapping_np)
```

`SamplingStates.apply_temperature()` 会先检查整批是否都是 `0.0` 或 `1.0`，是则跳过 kernel。

kernel 的逻辑是：

```text
如果 temperature == 0 或 1：跳过；
否则 logits = logits / temperature。
```

效果是：

```text
temperature 越小，分布越尖锐；
temperature 越大，分布越平；
temperature == 0，后续 gumbel 采样退化为 argmax。
```

当配置了 `speculative_config.draft_temperature_scale` 时，`SamplingStates` 还会维护独立的 `draft_temperature`，供 drafter 采样使用。

---

## 13. min_p 如何生效

`min_p` 表示：

```text
只保留概率至少达到 max_prob * min_p 的 token。
```

在 logits 空间中等价于：

```text
logit >= max_logit + log(min_p)
```

kernel 里先找每行最大 logits：

```python
max_val = tl.max(...)
```

再计算阈值：

```python
threshold = max_val + tl.log(min_p)
logits = tl.where(logits < threshold, float("-inf"), logits)
```

采样主链路中，`min_p` 在 temperature 之后、top-k/top-p 之前：

```python
self.sampling_states.apply_temperature(...)
self.sampling_states.apply_min_p(...)
...
self.sampling_states.apply_top_k_top_p(...)
```

`SamplingStates.apply_min_p()` 在整批 `min_p == 0.0` 时跳过 kernel。

---

## 14. top_k / top_p 如何过滤

top-k/top-p 的通用实现位于：

```text
vllm/v1/sample/ops/topk_topp_sampler.py
```

入口：

```python
def apply_top_k_top_p(logits, k, p)
```

### 14.1 实现选择

`apply_top_k_top_p()` 会按平台和 batch 选择实现：

```text
可用 Triton：topk_topp_triton.apply_top_k_top_p_triton()；
CPU 平台：apply_top_k_top_p_cpu()（C++ kernel）；
其他情况：apply_top_k_top_p_pytorch()。
```

### 14.2 top_k

PyTorch 实现中，top-k 的做法是：

```text
1. 对 logits 升序排序；
2. 找到每行第 k 大的阈值；
3. 小于该阈值的 logits 写成 -inf。
```

对应代码：

```python
top_k_mask = logits_sort.size(1) - k.to(torch.long)
top_k_mask = logits_sort.gather(1, top_k_mask.unsqueeze(dim=1))
top_k_mask = logits_sort < top_k_mask
logits_sort.masked_fill_(top_k_mask, -float("inf"))
```

### 14.3 top_p

top-p 的做法是：

```text
1. 按 logits 从低到高排序；
2. softmax 得到排序后的概率；
3. 从低概率端累计；
4. 累计概率 <= 1 - top_p 的低概率 token 被屏蔽；
5. 最高概率 token 至少保留一个。
```

对应代码：

```python
probs_sort = logits_sort.softmax(dim=-1)
probs_sum = torch.cumsum(probs_sort, dim=-1, out=probs_sort)
top_p_mask = probs_sum <= 1 - p.unsqueeze(dim=1)
top_p_mask[:, -1] = False
logits_sort.masked_fill_(top_p_mask, -float("inf"))
```

最后再 scatter 回原 vocab 顺序：

```python
return logits.scatter_(dim=-1, index=logits_idx, src=logits_sort)
```

---

## 15. 随机采样如何实现

GPU sampler 的最终采样有三条路径，都在 `Sampler._sample_random()` 中：

```text
FlashInfer：flashinfer_sample(processed_logits, top_k, top_p)
XPU：xpu_sample(processed_logits, top_k, top_p)
原生：apply_top_k_top_p() → gumbel_sample()
```

FlashInfer 内部直接做 top-k/top-p 加权随机采样，语义等价于“先过滤再按概率采样”，但避免了对 vocab 排序。当前实现使用 `deterministic=True`。

原生路径使用 Gumbel-max：

```python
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

数学形式可以理解为：

```text
sample token = argmax(logits + gumbel_noise)
```

因为 `apply_sampling_params()` 已经除过 temperature，这里传 `apply_temperature=False`，避免重复缩放。

---

## 16. gumbel_sample 如何同时支持 greedy 和 random

GPU sampler 的最终采样函数是：

```python
def gumbel_sample(...):
```

`gumbel_noised_argmax()` 中：

```text
如果 temp != 0：
  根据 request seed、pos 和 token 偏移生成 gumbel noise；
  logits += gumbel_noise；

然后对 logits 做 argmax。
```

对应代码：

```python
if temp != 0.0:
    u = murmur3_uniform32(seed, pos, keys)
    gumbel_noise = -tl.log(-_log1p_neg_stable(u))
    logits = tl.where(mask, logits + gumbel_noise, float("-inf"))
return tl.max(logits, axis=0, return_indices=True)
```

`keys` 是 token 在该 block 内的偏移，保证同一个 token 在不同位置也能得到彼此独立的噪声；`pos` 和 `seed` 把这次抽样定位到 request 的随机流中。

所以：

```text
temperature == 0：不加随机噪声，argmax 就是 greedy；
temperature > 0：加 gumbel noise，再 argmax，相当于按概率分布采样。
```

这也是为什么 GPU sampler 不需要像旧实现那样显式分出 greedy_sample 和 random_sample 两条完整路径。

另外 `is_drafting=True` 时会给 `pos` 加 `_DRAFT_NOISE_SALT`，让 draft 的噪声流与 target 的验证噪声流错开，避免概率比检验被相关性污染。

---

## 17. seed 如何保证请求级随机性

`SamplingStates` 为每个 request 保存一个 seed：

```python
self.seeds = UvaBackedTensor(max_num_reqs, dtype=torch.int64)
self.seeds_set = np.zeros(max_num_reqs, dtype=bool)
```

加入请求时：

```python
seed = sampling_params.seed
self.seeds_set[req_idx] = seed is not None
if seed is None:
    seed = np.random.randint(_NP_INT64_MIN, _NP_INT64_MAX)
self.seeds.np[req_idx] = seed
```

采样 kernel 中再结合位置生成当前 token 的随机种子：

```python
seed = tl.load(seeds_ptr + req_state_idx)
pos = tl.load(pos_ptr + token_idx)
u = murmur3_uniform32(seed, pos, keys)
```

含义是：

```text
同一个 request 的随机序列由 request seed 控制；
不同生成位置通过 pos 派生不同随机数；
未显式设置 seed 的请求会分配随机 seed。
```

FlashInfer / XPU 路径不支持 per-request seed，因此只要 batch 中有显式 seed，fused sampler 就会被禁用，回退到原生 gumbel 路径。

---

## 18. sample() 如何选择 fused / 原生路径

GPU sampler 的 `sample()` 会先处理除 top-k/top-p 以外的采样参数：

```python
processed_logits = self.apply_sampling_params(..., skip_top_k_top_p=True)
```

然后取出当前 batch 是否真的需要 top-k/top-p：

```python
top_k, top_p = self.sampling_states.get_top_k_top_p(...)
```

fused sampler（FlashInfer 或 XPU）只有在这些条件都满足时才使用：

```text
有 top_k 或 top_p；
不需要返回 processed_logprobs / processed_logits；
没有 greedy 请求；
没有显式 per-request seed。
```

对应代码：

```python
fused_sampler_eligible = not (
    (top_k is None and top_p is None)
    or (return_logprobs and self.logprobs_mode in PROCESSED_LOGPROBS_MODES)
    or self.sampling_states.any_greedy(idx_mapping_np)
    or self.sampling_states.any_explicit_seed(idx_mapping_np)
)
use_fused_sampler = (self.use_flashinfer or self.use_xpu_sampler) and fused_sampler_eligible
```

之后二选一：

```text
fused：flashinfer_sample() 或 xpu_sample()
原生：apply_top_k_top_p() → gumbel_sample()
```

---

## 19. logprobs 如何计算

Sampler 输出的 logprobs 不是直接把整张 `[batch, vocab]` 概率表全部返回，而是按请求需要计算。

### 19.1 判断是否需要 logprobs

GPU sampler 中：

```python
max_num_logprobs = self.sampling_states.max_num_logprobs(idx_mapping_np)
max_token_ids = self.logprob_token_ids_state.max_num_token_ids(idx_mapping_np)
if max_num_logprobs == NO_LOGPROBS and max_token_ids == 0:
    ...
```

`logprobs == -1` 会在加入请求时展开成 `vocab_size`；`NO_LOGPROBS` 表示没有请求要 logprobs。

### 19.2 计算哪些 logprobs

如果需要 logprobs，会调用：

```python
logprobs_tensors = compute_topk_scores(...)
```

`compute_topk_scores()` 支持两类需求：

```text
logprobs=N：返回 sampled token + top-N token 的 logprobs；
logprob_token_ids=[...]：返回 sampled token + 指定 token ids 的 logprobs。
```

当 `logprobs_mode` 是 `raw_logits` / `processed_logits` 时，直接 gather logits；否则用 `compute_token_logprobs()` 计算 log-softmax。

### 19.3 不物化完整 logprobs 的优化

`compute_token_logprobs()` 的注释说明：

```text
为了节省 GPU 内存，不 materialize 完整 [batch_size, vocab_size] logprobs；
kernel 只计算每行的 max + logsumexp，
并只输出指定 token ids 的 logprobs。
```

这意味着：

```text
采样用 logits；
返回 logprobs 时，只为 sampled/top-k/指定 token 计算需要的概率。
```

---

## 20. SamplerOutput 包含什么

GPU sampler 的输出结构是：

```python
@dataclass(slots=True)
class SamplerOutput:
    sampled_token_ids: torch.Tensor
    logprobs_tensors: LogprobsTensors | None
    num_nans: torch.Tensor | None
    num_sampled: torch.Tensor
    num_rejected: torch.Tensor
    sampling_mask_tensors: SamplingMaskTensors | None = None
```

字段含义：

```text
sampled_token_ids：GPU 上的 token ids，普通采样 shape 为 [num_reqs, 1]；
logprobs_tensors：生成 token 的 logprobs 张量；
num_nans：可选的 logits NaN 统计；
num_sampled：每个 request 本轮有效 sampled token 数；
num_rejected：spec decode 中每个 request 被拒绝的 token 数；
sampling_mask_tensors：可选，返回每行的合法 token 支撑集。
```

普通一步 decode 通常是：

```text
每个 request 采 1 个 token；
num_rejected = 0（普通采样路径每个 request 只有一行 logit）。
```

chunked prefill / speculative decoding 下，某些请求可能没有输出 token，或者一轮产生多个 token。

---

## 21. speculative decoding 下 Sampler 如何变化

在 GPU ModelRunner 中，如果当前 batch 没有 draft tokens，或者没有 rejection sampler，就走普通 sampler：

```python
if input_batch.num_draft_tokens == 0 or self.rejection_sampler is None:
    sampler_output = self.sampler(logits, input_batch)
```

如果有 draft tokens，则走 rejection sampling：

```python
sampler_output = self.rejection_sampler(
    logits,
    input_batch,
    self.speculator.draft_logits,
)
```

区别是：

```text
普通采样：target logits 直接选下一个 token；
spec decode：target logits 用于验证 draft tokens，并可能补采 bonus token。
```

但是最终仍然回到同一种输出抽象：

```text
SamplerOutput.sampled_token_ids
SamplerOutput.num_sampled
SamplerOutput.num_rejected
```

---

## 22. 采样后如何进入 ModelRunnerOutput

`sample_tokens()` 中，最后 PP rank 会：

```text
1. 调用 self.sample(hidden_states, input_batch, grammar_output)；
2. 必要时通过 pp_handler.broadcast() 把 sampled tokens 广播给非最后 PP rank；
3. 计算 prompt_logprobs；
4. 构造 ModelRunnerOutput；
5. 创建 AsyncOutput，把 GPU sampled/logprobs 异步拷到 CPU；
6. postprocess_sampled() 更新 request states；
7. speculator 生成下一轮 draft tokens；
8. kv_connector.post_forward()；
9. 返回 AsyncOutput。
```

关键对象：

```python
async_output = AsyncOutput(
    model_runner_output=model_runner_output,
    sampler_output=sampler_output,
    num_sampled_tokens=num_sampled,
    main_stream=self.main_stream,
    copy_stream=self.output_copy_stream,
    # 以及 fault / aux output / draft 计数等可选参数
)
```

`AsyncOutput.get_output()` 会把 `sampled_token_ids` 转成 Python list，并用 `num_sampled` 截断每行：

```python
sampled_token_ids = self.sampled_token_ids.tolist()
for token_ids, num_tokens in zip(sampled_token_ids, num_sampled_tokens):
    del token_ids[num_tokens:]
```

也就是说：

```text
SamplerOutput 是 GPU 侧采样结果；
AsyncOutput / ModelRunnerOutput 是交给 Engine/Scheduler 后续消费的结构化输出。
```

---

## 23. prompt_logprobs 和 sampled logprobs 的区别

sampled logprobs：

```text
针对本轮新采样出来的 token；
由 Sampler 根据当前 logits 计算；
存在 sampler_output.logprobs_tensors。
```

prompt logprobs：

```text
针对 prompt token；
在 ModelRunner.sample_tokens() 中由 PromptLogprobsWorker 计算；
最后放入 ModelRunnerOutput.prompt_logprobs_dict。
```

GPU ModelRunner 中：

```python
prompt_logprobs_dict = self.prompt_logprobs_worker.compute_prompt_logprobs(
    self.model.compute_logits,
    hidden_states,
    input_batch,
    self.req_states.all_token_ids.gpu,
    self.req_states.num_computed_tokens.gpu,
    self.req_states.prompt_len.np,
)
```

因此要区分：

```text
Sampler 负责 sampled token logprobs；
PromptLogprobsWorker 负责 prompt token logprobs。
```

---

## 24. batch 内 greedy / random 如何混合

GPU sampler 不再为 greedy 和 random 维护两条独立代码路径，而是把 `temperature` 当作 per-request 张量传进 gumbel kernel：

```text
temp == 0 的行：不加噪声，argmax 等价 greedy；
temp > 0  的行：加 gumbel noise 后 argmax。
```

`gumbel_block_argmax()` 按 `expanded_idx_mapping` 读取每个 logits row 所属 request 的 temperature，因此同一 batch 中可以逐行不同。

但 fused sampler 不支持逐行 greedy，所以 `any_greedy()` 为真时整批回退到原生 gumbel 路径：

```python
or self.sampling_states.any_greedy(idx_mapping_np)
```

这与旧实现的 `torch.where(temperature < eps, greedy_sampled, random_sampled)` 在语义上等价，只是改成 kernel 内按行分支。

---

## 25. 常见参数的最终效果

### 25.1 temperature

```text
0：greedy；
(0, 1)：降低随机性；
1：不缩放 logits；
>1：提高随机性。
```

源码点：`vllm/v1/worker/gpu/sample/gumbel.py` 中的 `apply_temperature()`。

### 25.2 top_k

```text
只保留 logits 最高的 k 个 token；
0 或 -1 表示不限制，进入 SamplingStates 时会归一化为 vocab_size。
```

源码点：`vllm/v1/worker/gpu/sample/states.py` 中的 `SamplingStates.add_request()`。

### 25.3 top_p

```text
保留累计概率质量达到 top_p 的高概率 token 集合；
1.0 表示不限制。
```

源码点：`vllm/v1/sample/ops/topk_topp_sampler.py` 中的 `apply_top_k_top_p_pytorch()`。

### 25.4 min_p

```text
只保留相对最高概率足够大的 token；
0 表示不限制。
```

源码点：`vllm/v1/worker/gpu/sample/min_p.py` 中的 `apply_min_p()`。

### 25.5 repetition_penalty

```text
对 prompt 或 output 中出现过的 token 改 logits；
>1 通常抑制重复；
<1 可能鼓励重复。
```

源码点：`vllm/v1/worker/gpu/sample/penalties.py` 中的 `_penalties_kernel`。

### 25.6 frequency_penalty / presence_penalty

```text
frequency_penalty：按出现次数扣分；
presence_penalty：只要出现过就扣分。
```

源码点：`vllm/v1/worker/gpu/sample/penalties.py` 中的 `_penalties_kernel`。

### 25.7 seed

```text
显式 seed 控制单个 request 的随机序列；
未设置 seed 时，系统为 request 随机分配 seed。
```

源码点：`vllm/v1/worker/gpu/sample/states.py` 中的 `SamplingStates.add_request()`。

---

## 26. 一条完整采样时间线

可以把一次普通 decode 采样理解成：

```text
1. Scheduler 把 SamplingParams 随请求交给 ModelRunner；
2. ModelRunner.add_requests() 调用 sampler.add_request()；
3. sampler 把参数写入 SamplingStates / PenaltiesState / LogitBiasState 等；
4. execute_model() 完成 forward，得到 hidden_states；
5. sample() 取 hidden_states[input_batch.logits_indices]；
6. model_state.compute_sample_logits() 得到 logits；
7. structured output grammar bitmask 修改 logits；
8. sampler.__call__(logits, input_batch)；
9. apply_sampling_params() 处理 bias / mask / penalties / bad words / thinking budget / temperature / min_p；
10. top_k/top_p 过滤；
11. gumbel_sample 或 FlashInfer / XPU 采样；
12. 可选 compute_topk_scores()；
13. 返回 SamplerOutput；
14. ModelRunner 创建 AsyncOutput / ModelRunnerOutput；
15. postprocess_sampled() 更新 request state；
16. Scheduler 后续消费输出并推进请求状态。
```

---

## 27. 容易疑惑的点

### 27.1 grammar bitmask 和 top-k/top-p 谁先执行？

grammar bitmask 先执行。

```text
compute_sample_logits()
  → grammar bitmask
  → sampler 内部 top_k/top_p
```

这样 top-k/top-p 看到的候选空间已经排除了 grammar 不允许的 token。

### 27.2 allowed_token_ids 和 grammar 是一回事吗？

不是。

```text
grammar：来自 structured output，每一步根据语法状态动态约束；
allowed_token_ids：来自 SamplingParams，是请求级固定白名单。
```

它们都会通过 logits mask 影响采样空间。

### 27.3 temperature=0 是否还会走 top-k/top-p？

参数规范化时，temperature 接近 0 会把：

```text
top_p = 1.0
top_k = 0
min_p = 0.0
```

因此 greedy 请求不需要 top-k/top-p/min-p。

### 27.4 penalties 使用 prompt tokens 还是 output tokens？

两者都可能使用：

```text
repetition_penalty：prompt 或 output 中出现过的 token 都会影响；
frequency / presence penalty：基于 output 出现次数 / 是否出现，
并且会把当前 speculative step 中前面位置的 draft token 计入。
```

### 27.5 为什么 sampled_token_ids 是二维的？

`SamplerOutput.sampled_token_ids` 普通采样时是 `[num_reqs, 1]`，spec decode 时是 `[num_reqs, num_speculative_steps + 1]`。

原因是输出层需要兼容：

```text
普通 decode：每个 request 1 个 token；
chunked prefill：某些 request 本轮没有 token；
spec decode：一轮可能接受多个 token。
```

转成 `ModelRunnerOutput.sampled_token_ids` 时，按 `num_sampled` 截断成可变长度 `list[list[int]]`。

### 27.6 为什么有时返回 AsyncOutput？

采样结果还在 GPU 上，`AsyncOutput` 会让 GPU→CPU 拷贝和后续工作（例如 drafter 生成下一轮 draft）重叠。

---

## 28. 总结

Sampler 的完整心智模型是：

```text
SamplingParams
  → per-request sampler states
  → logits processors / masks / penalties
  → thinking budget / temperature / min_p / top_k / top_p
  → greedy or gumbel / FlashInfer / XPU sampling
  → sampled_token_ids
  → optional logprobs_tensors
  → ModelRunnerOutput / AsyncOutput
```

如果只记住一句话：

```text
Sampler 不是简单 argmax；它是把每个 request 的 SamplingParams、结构化约束、历史 token 状态和随机数状态一起应用到 logits 上，最终在合法且过滤后的概率空间中选出下一个 token。
```
