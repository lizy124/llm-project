# 06. RejectionSampler 如何接受 / 拒绝 draft tokens？

源码位置：

- `vllm/v1/worker/gpu/spec_decode/rejection_sampler.py`
- `vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py`
- `vllm/v1/worker/gpu/spec_decode/draft_logits.py`
- `vllm/v1/worker/gpu/sample/sampler.py`
- `vllm/v1/worker/gpu/sample/output.py`
- `vllm/v1/worker/gpu/input_batch.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/async_utils.py`
- `vllm/v1/outputs.py`
- `vllm/v1/core/sched/scheduler.py`

本问题关注：target model 已经算出 spec decode 所需 logits 后，`GPUModelRunner.sample()` 如何进入 `RejectionSampler`；`RejectionSampler` 如何在一次 kernel 里完成 draft 验证、拒绝后重采样、全接受后补 bonus，以及 `[num_reqs, num_speculative_steps + 1]` 的 padded 输出如何变成 Scheduler 能回收的 token 列表。

---

## 1. 一句话回答

`RejectionSampler` 是 spec decode 的判决器。

它做的事情是：

```text
给定：
  input_batch 的行布局（logits_indices / cu_num_logits / expanded_*）
  target logits（已按采样参数处理）
  draft logits（可选，probabilistic draft 才有）
  draft token ids（从 input_ids 按行布局取）

输出：
  每个请求最终真正生成的 token 序列：
    accepted draft tokens
    + 拒绝位置的 recovered token
    + 全部接受时的 bonus token
```

核心规则：

```text
从左到右验证 draft tokens：
  - 接受：继续看下一个 draft token；
  - 拒绝：停止后续 draft，改采一个 recovered token；
  - 全部接受：追加一个 bonus token。
```

---

## 2. RejectionSampler 在整条链路中的位置

完整链路是：

```text
GPUModelRunner.execute_model()
  → gather_batch_req_state()
  → prepare_inputs()
      → logits_indices / cu_num_logits / expanded_*
      → InputBatch
  → hidden_states[input_batch.logits_indices]
  → model_state.compute_sample_logits(sample_hidden_states)
  → ExecuteModelState(input_batch, hidden_states, ...)

GPUModelRunner.sample_tokens()
  → sample(hidden_states, input_batch, grammar_output)
      → RejectionSampler(logits, input_batch, draft_logits)
      → SamplerOutput(sampled_token_ids, num_sampled, num_rejected, logprobs_tensors)
  → AsyncOutput(...)
  → postprocess_sampled()
  → speculator.propose()
  → ModelRunnerOutput

Scheduler.update_from_output()
  → 统计 accepted / rejected
  → 修正 num_computed_tokens
  → append output tokens
```

入口在：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.sample`。

```python
        sampler_output: SamplerOutput | None
        if input_batch.num_reqs == 0:
            sampler_output = None
        elif input_batch.num_draft_tokens == 0 or self.rejection_sampler is None:
            assert self.sampler is not None
            sampler_output = self.sampler(logits, input_batch)
        else:
            # Rejection sampling for spec decoding.
            assert self.rejection_sampler is not None
            assert self.speculator is not None
            sampler_output = self.rejection_sampler(
                logits,
                input_batch,
                # Draft logits are needed for probabilistic rejection sampling.
                self.speculator.draft_logits,
            )
```

---

## 3. 普通 Sampler 和 RejectionSampler 的分流

`sample()` 先算 logits：

```python
        sample_hidden_states = hidden_states[input_batch.logits_indices]
        logits = self.model_state.compute_sample_logits(sample_hidden_states)
```

然后按“batch 级 draft 数”分流：

```text
input_batch.num_draft_tokens == 0
  → Sampler

input_batch.num_draft_tokens > 0
  → RejectionSampler
```

注意分流看的是 `input_batch.num_draft_tokens`，即整个 batch 的 draft 总数。
因此 mixed batch 中只要有一个请求带 draft，整批都走 `RejectionSampler`，
无 draft 的请求按“只有 bonus 行”处理。

---

## 4. RejectionSampler 初始化在哪里

`GPUModelRunner.load_model()` 中，在 last PP rank 且非 pooling 模型时创建：

```python
            if custom:
                assert draft_logits is None or draft_logits.row_mapping is None, (
                    "A custom rejection sampler cannot read batch-sharded draft logits"
                )
                self.vllm_config._check_supports_watermarking(custom_sampler=True)
                self.sampler, self.rejection_sampler = custom
            elif self.speculative_config is not None:
                self.rejection_sampler = RejectionSampler(
                    self.sampler,
                    self.speculative_config,
                    self.device,
                    watermark_key=speculative_target_watermark_key(
                        self.vllm_config.watermark_config
                    ),
                )
```

`RejectionSampler` 持有普通 `Sampler`：

```python
class RejectionSampler:
    def __init__(
        self,
        sampler: Sampler,
        spec_config: SpeculativeConfig,
        device: torch.device,
        *,
        watermark_key: int | None = None,
    ):
        self.sampler = sampler
```

它复用普通 sampler 来做：

```text
logits processors / penalties / bad words / thinking budget
temperature / min_p / top-k / top-p
logprobs 收集
Gumbel 采样
```

---

## 5. RejectionSampler 的术语定义

`rejection_sampler_utils.py` 的 kernel 注释把术语写得很清楚：

```text
accepted tokens：
  被接受的 draft tokens。

recovered tokens：
  draft 被拒绝后，从 residual distribution 采样出来的替代 token。

bonus tokens：
  如果所有 draft tokens 都接受，在末尾额外追加的 target token。

output tokens：
  最终输出 token = accepted tokens + recovered token 或 bonus token。
```

一句话区分：

```text
recovered：拒绝时用，位置是被拒绝的那一步；
bonus：全接受时用，位置是 draft 之后的一步。
```

---

## 6. RejectionSampler.__call__() 的输入

入口：`vllm/v1/worker/gpu/spec_decode/rejection_sampler.py` 中的 `RejectionSampler.__call__`。

```python
    def __call__(
        self,
        logits: torch.Tensor,
        input_batch: InputBatch,
        draft_logits: DraftLogitsCache | None = None,
    ) -> SamplerOutput:
```

输入含义：

| 参数 | 含义 |
|---|---|
| `logits` | target model 的 logits，形状 `[total_num_logits, vocab_size]` |
| `input_batch` | 行布局：`logits_indices` / `cu_num_logits` / `expanded_*` / `input_ids` / `positions` |
| `draft_logits` | drafter 缓存的 pre-temperature draft logits，可为 `None` |

其中：

```text
total_num_logits = sum(draft_len) + num_reqs * num_bonus_tokens
num_bonus_tokens  = model_state.num_new_sampled_tokens_per_step（通常 1）
```

---

## 7. RejectionSampler.__call__() 的主流程

源码主流程：

```text
1. 统计 logits 里的 NaN（可选）；
2. 按行布局从 input_ids 取出每个 logits 行对应的 token 和 position；
3. 计算 logprobs 需求（num_logprobs / max_per_req_token_ids）；
4. 按 1GB 上限切 chunk；
5. 每个 chunk：应用采样参数 → rejection_sample()；
6. 合并 chunk 的 sampled / num_sampled / logprobs / sampling mask；
7. 由 num_sampled 推出 num_rejected；
8. 返回 SamplerOutput。
```

源码：

```python
    def __call__(
        self,
        logits: torch.Tensor,
        input_batch: InputBatch,
        draft_logits: DraftLogitsCache | None = None,
    ) -> SamplerOutput:
        num_nans = get_num_nans(logits) if self.sampler.compute_nans else None

        draft_sampled, pos = gather_draft_sampled(...)

        logprobs_dims = self.sampler.get_logprobs_dims(input_batch.idx_mapping_np)
        chunk_logit_limit = get_max_chunk_logits(logits.shape[1])
        (sampled, num_sampled, logprobs_tensors, sampling_mask_tensors) = (
            self._verify_in_chunks(...)
        )

        num_sampled, num_rejected = get_num_sampled_and_rejected(...)

        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=logprobs_tensors,
            num_nans=num_nans,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
            sampling_mask_tensors=sampling_mask_tensors,
        )
```

---

## 8. 第一步：按行布局取每个 logits 行的 token 和 position

```python
        draft_sampled, pos = gather_draft_sampled(
            input_batch.input_ids,
            input_batch.positions,
            input_batch.logits_indices,
            input_batch.expanded_idx_mapping,
            input_batch.expanded_local_pos,
            self.sampler.req_states.prefill_len.gpu,
        )
```

`gather_draft_sampled()` 的注释说明了返回值：

```python
    """Gather the input token and position of each logits row.

    Draft rows of requests that have not yet sampled past their prefill are
    set to -1 so that the rejection kernels reject them.
    """
```

kernel 里：

```python
    token_idx = tl.load(logits_indices_ptr + block, mask=mask)
    token_id = tl.load(input_ids_ptr + token_idx, mask=mask)
    pos = tl.load(positions_ptr + token_idx, mask=mask)
    ...
    is_placeholder = (local_pos > 0) & (pos - local_pos < prefill_len)
    token_id = tl.where(is_placeholder, -1, token_id)
```

所以：

```text
draft_sampled[row] = 该 logits 行位置上的 token id（-1 表示占位 draft）
pos[row]           = 该 token 在请求序列中的位置，作为采样随机数种子的一部分
```

注意 `-1` 是“没有 draft token”的哨兵，不是独立的常量枚举。

---

## 9. 第二步：切 chunk

chunk 的目的只有一个：限制 FP32 target logits buffer 的大小。

```python
# Cap on the FP32 target-logits buffer materialized by apply_sampling_params.
MAX_CHUNK_BYTES = 2**30  # 1GB
_FP32_BYTES = 4


def get_max_chunk_logits(vocab_size: int) -> int:
    """Largest number of logits rows one verification chunk may hold."""
    if vocab_size == 0:
        return 1
    return max(1, MAX_CHUNK_BYTES // (vocab_size * _FP32_BYTES))
```

切分按请求整体进行，不会把一个请求的 logits 行拆开：

```python
def _iter_request_chunks(
    cu_num_logits: np.ndarray, max_chunk_logits: int
) -> Iterator[tuple[int, int]]:
    """Yield maximally packed request ranges without splitting requests."""
```

如果整批都能装进一个 chunk：

```python
        if logits.shape[0] <= max_chunk_logits:
            # One chunk covers the batch.
            request_chunks: Iterable[tuple[int, int]] = ((0, num_reqs),)
        else:
            assert not self.enable_adaptive_verification
            request_chunks = _iter_request_chunks(cu_num_logits_np, max_chunk_logits)
```

---

## 10. 第三步：应用采样参数

每个 chunk 先调用 `_verify()`：

```python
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
```

`Sampler.apply_sampling_params()` 按顺序做：

```text
1. logits processors（logit bias / penalties / bad words / 自定义）
2. thinking budget（强制结束标记，最后做，避免被缩放削弱）
3. temperature
4. min_p
5. top_k / top_p
```

源码：

```python
        for processor in self.logits_processors:
            logits = processor.apply(logits, ctx)

        # Forcing runs last so no stage can overwrite the forced end marker
        # or weaken it by scaling.
        self.thinking_budget_state.apply(logits, ctx)

        self.sampling_states.apply_temperature(
            logits, expanded_idx_mapping, idx_mapping_np
        )
        self.sampling_states.apply_min_p(logits, expanded_idx_mapping, idx_mapping_np)

        if skip_top_k_top_p:
            return logits

        return self.sampling_states.apply_top_k_top_p(
            logits, expanded_idx_mapping, idx_mapping_np
        )
```

关键点：**bonus 行和 draft 行用同一套处理**，不存在“bonus 先单独采样”这一步。

---

## 11. 为什么采样参数要按行展开

在普通 decode 中，采样参数是 request 级的。

但 spec decode 中，logits 是行级 flatten 的：

```text
req0 行0（验证 draft0）
req0 行1（验证 draft1）
req0 行2（bonus）
req2 行0（验证 draft0）
...
```

所以 `apply_sampling_params()` 依赖 `expanded_idx_mapping` 把参数映射到行：

```python
        ctx = LogitsContext(
            expanded_idx_mapping=expanded_idx_mapping,
            idx_mapping=idx_mapping,
            idx_mapping_np=idx_mapping_np,
            expanded_local_pos=expanded_local_pos,
            input_ids=input_ids,
            pos=pos,
            seq_lens_upper_bound_np=seq_lens_upper_bound_np,
        )
```

`expanded_idx_mapping[row]` 得到的是 request state 槽位，
`idx_mapping_np` 是 batch 行 → request state 槽位的 CPU 数组，
两者配合完成“请求级参数 → 行级 logits”。

---

## 12. 为什么 penalties / bad words 的上下文会随 draft 行递进

penalties / bad words 需要“已经生成的 token 序列”。在 spec decode 中它直接取行级 token：

```python
        pos = input_batch.positions[input_batch.logits_indices]
        input_ids = input_batch.input_ids[input_batch.logits_indices]
```

因为 `combine_sampled_and_draft_tokens()` 已经把本轮 draft tokens 写进了 `input_ids`：

```text
row 0 的上下文：原 output
row 1 的上下文：原 output + draft[0]
row 2 的上下文：原 output + draft[0] + draft[1]
```

因此 penalties / bad words 的上下文不是固定的，而是随 draft 位置逐步增加。

---

## 13. 第四步：调用 rejection_sample()

```python
        sampled, num_sampled = rejection_sample(
            processed_logits,
            draft_logits,
            draft_sampled,
            cu_num_logits,
            pos,
            idx_mapping,
            expanded_idx_mapping,
            expanded_local_pos,
            self.sampler.sampling_states.temperature.gpu,
            self.sampler.sampling_states.seeds.gpu,
            self.num_speculative_steps,
            self.synthetic_conditional_rates,
            draft_temperature=self.sampler.sampling_states.draft_temperature.gpu,
            use_fp64=self.sampler.use_fp64_gumbel,
            use_block_verification=self.use_block_verification,
            fly_window_size=self.fly_window_size,
            fly_entropy_threshold=self.fly_entropy_threshold,
            fly_entropy_top_k=self.fly_entropy_top_k,
            skip_masked_vocab_blocks=bool(
                np.any(self.sampler.may_mask_logits[idx_mapping_np])
            ),
            **self._watermarking_kwargs(
                draft_sampled, expanded_idx_mapping, expanded_local_pos
            ),
        )
```

`rejection_sample()` 是 `vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py` 的入口函数，
内部依次启动四组 kernel：

```text
_compute_local_logits_stats_kernel   每 vocab block 的 target argmax / max / sumexp
_（可选）_compute_cumulative_log_p_kernel / _compute_local_residual_mass_kernel  block verification 预计算
_rejection_kernel                    从左到右逐个 draft 判定
_resample_kernel                     为“第一个未接受位置”重采样
_insert_resampled_kernel             把重采样结果写回输出行
```

---

## 14. rejection_sample() 的输入形状

```python
    # [num_logits, V]
    target_logits: torch.Tensor,
    draft_logits_cache: DraftLogitsCache | None,
    # [num_logits]
    draft_sampled: torch.Tensor,
    # [num_reqs + 1]
    cu_num_logits: torch.Tensor,
    # [num_logits]
    pos: torch.Tensor,
    # [num_reqs]
    idx_mapping: torch.Tensor,
    # [num_logits]
    expanded_idx_mapping: torch.Tensor,
    # [num_logits]
    expanded_local_pos: torch.Tensor,
    # [max_num_reqs]
    temperature: torch.Tensor,
    # [max_num_reqs]
    seed: torch.Tensor,
    num_speculative_steps: int,
```

断言：

```python
    assert target_logits.ndim == 2 and target_logits.stride(-1) == 1
    if draft_temperature is None:
        draft_temperature = temperature
    assert draft_temperature.shape == temperature.shape
    num_reqs = cu_num_logits.shape[0] - 1
    num_logits, vocab_size = target_logits.shape
```

其中：

```text
num_logits = sum(num_draft_tokens_per_req) + num_reqs * num_bonus_tokens
```

---

## 15. 输出 buffer 的形状

```python
    # Sample up until the first rejected/bonus token, and store
    # the step.
    sampled = draft_sampled.new_empty(
        num_reqs, num_speculative_steps + 1, dtype=torch.int64
    )
    num_sampled = sampled.new_empty(num_reqs, dtype=torch.int32)
```

含义：

```text
每个请求最多输出 num_speculative_steps + 1 个 token。

sampled[req, 0 : num_sampled[req]]：
  accepted prefix + recovered 或 bonus token。

sampled[req, num_sampled[req] :]：
  不参与输出，后续裁剪掉。
```

注意这里没有 “-1 padding + 过滤” 的设计：**有效长度由 `num_sampled` 直接给出**。

---

## 16. greedy 和 random 请求如何分开处理

判定发生在 kernel 内部，用 temperature 是否为 0 区分：

```python
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    draft_temp = tl.load(draft_temp_ptr + req_state_idx).to(tl.float32)
    is_greedy = temp == 0.0
```

然后：

```text
is_greedy：
  draft token == target argmax 才接受；
  拒绝时直接把 target argmax 放进输出行，不需要重采样。

非 greedy：
  按 p(x) / q(x) 概率比接受；
  拒绝时从 residual distribution 重采样。
```

同一个 kernel 用 `if is_greedy: ... elif USE_BLOCK_VERIFICATION: ... else: ...` 分支处理三类请求，
所以 mixed batch 可以同时包含 greedy 和 random 请求。

---

## 17. greedy acceptance 规则

```python
            if is_greedy:
                # Greedy sampling. Accept IFF draft matches target argmax.
                # NOTE: Target argmax is stored directly so that resampling
                # can be skipped upon rejection.
                target_argmax = _compute_global_target_argmax(
                    target_local_max_ptr,
                    target_local_max_stride,
                    target_local_argmax_ptr,
                    target_local_argmax_stride,
                    logit_idx,
                    vocab_num_blocks,
                    PADDED_VOCAB_NUM_BLOCKS,
                )
                if SYNTHETIC_MODE:
                    rate = tl.load(synthetic_conditional_rates_ptr + i)
                    accepted = u < rate
                else:
                    accepted = target_argmax == draft_sampled
                accepted &= is_valid_draft
```

以及写回：

```python
                    tl.store(
                        sampled_ptr + req_idx * sampled_stride + i,
                        target_argmax if is_greedy and not accepted else draft_sampled,
                    )
```

含义：

```text
如果 draft token == target argmax：接受，写回 draft token。
如果 draft token != target argmax：拒绝，写回 target argmax 作为 recovered token。
```

greedy 场景不需要概率比，也不需要从 residual distribution 随机采样：
重采样 kernel 对 greedy 非 bonus 行直接 return：

```python
    if temp == 0.0 and not is_bonus:
        # Greedy + non-bonus token. No resampling needed because
        # the target argmax is already in the sampled tensor.
        return
```

---

## 18. random acceptance 规则

非 greedy 请求先算 target / draft 的 log 概率：

```python
                target_logprob, draft_logprob, step_target_lse, step_draft_lse = (
                    _compute_global_logprobs_and_logsumexp(...)
                )
```

再做概率比检验：

```python
                if SYNTHETIC_MODE:
                    rate = tl.load(synthetic_conditional_rates_ptr + i)
                    accepted = u < rate
                else:
                    # Probability ratio test: p(x) > u * q(x)
                    # Equivalent log form: log_p(x) > log(u) + log_q(x)
                    accepted = target_logprob > tl.log(u) + draft_logprob
```

数学上就是：

```text
accept with probability min(1, p(x) / q(x))
```

其中：

```text
p(x)：target model 对 draft token x 的概率
q(x)：draft model 对 draft token x 的概率
```

---

## 19. draft logits 为 None 时是什么意思

`draft_logits_cache` 可以为 `None`。此时：

```python
    else:
        # One-hot draft: q(token) = 1, log_q = 0.
        draft_log_prob = 0.0
        draft_lse = 0.0
```

这等价于 one-hot draft proposal：

```text
draft proposer 只给 token、不给完整概率分布；
接受率按 p(x) / 1 判断；
拒绝后的 residual 分布会把 rejected draft token 排除。
```

对应场景：贪心 draft（例如 `draft_sample_method="greedy"` 的 speculator），
以及不提供分布的一类 proposer。

---

## 20. random 拒绝后输出 recovered token

rejection kernel 先把接受前缀和“目标 argmax / draft token”写进输出行，
接受长度记录在 `accepted_length`：

```python
    tl.store(rejected_steps_ptr + req_idx, accepted_length)
```

之后 `_resample_kernel` 用 `resample_idx = accepted_length` 决定重采样哪一行：

```python
    req_idx = tl.program_id(0)
    resample_idx = tl.load(rejected_step_ptr + req_idx)
    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)
    resample_token_idx = start_idx + resample_idx
```

最后 `_insert_resampled_kernel` 把它写到 `num_sampled` 位置：

```python
    # Increment the number of sampled tokens.
    tl.store(num_sampled_ptr + req_idx, num_sampled + 1)
    ...
    tl.store(
        sampled_ptr + req_idx * sampled_stride + num_sampled,
        resampled,
    )
```

含义：

```text
第一个未接受位置输出 recovered token；
后续位置不再使用；
bonus token 不追加。
```

---

## 21. recovered token 从哪里来

`rejection_sample()` 先为每行算出 target 的 vocab 统计量：

```python
    target_local_argmax = target_logits.new_empty(
        num_logits, vocab_num_blocks, dtype=torch.int64
    )
    target_local_max = target_logits.new_empty(
        num_logits, vocab_num_blocks, dtype=torch.float32
    )
    target_local_sumexp = target_logits.new_empty(
        num_logits, vocab_num_blocks, dtype=torch.float32
    )
```

然后 `_resample_kernel` 按 vocab block 并行计算 residual 并对每个 block 采样一个候选：

```python
    resampled_local_argmax = target_logits.new_empty(
        num_reqs, resample_num_blocks, dtype=torch.int64
    )
    resampled_local_max = target_logits.new_empty(
        num_reqs,
        resample_num_blocks,
        dtype=torch.float64 if use_fp64 else torch.float32,
    )
```

这是“两阶段 argmax”：每个 block 采一个候选，再在 block 之间取最大值，
等价于在整个词表上做一次 Gumbel-max 采样。

---

## 22. recovered distribution 是什么

`_resample_kernel` 按三类情况取 residual logits。

### 22.1 有 draft logits：residual sampling

```python
        # Compute the residual:
        #   r(x) = max(p(x) - q(x), 0)
        # Gumbel sampling needs logits, so we compute it in log space:
        #   log(r(x)) = log(max(exp(log_p(x)) - exp(log_q(x)), 0))
        ratio = tl.exp(draft_log_probs - target_log_probs)
        residual_logits = tl.where(
            ratio < 1.0,
            target_log_probs + tldevice.log1p(-ratio),
            float("-inf"),
        ).to(tl.float32)
```

也就是：

```text
max(p(x) - q(x), 0)
```

这是 speculative decoding 论文中的修正分布，用来保证最终分布仍等价于 target model。

### 22.2 没有 draft logits：one-hot 修正

```python
    else:
        # One-hot draft. The residual is just the target distribution with
        # the rejected draft token probability zeroed out.
        residual_logits = tl.where(
            block != rejected_draft_token,
            target_logits,
            float("-inf"),
        ).to(tl.float32)
```

也就是：

```text
从 target distribution 中采样，但把 rejected draft token 的概率置零。
```

### 22.3 bonus / 占位行：直接用 target

```python
    if is_bonus or not is_valid_rejected_draft:
        # Bonus token (no rejections) or -1 placeholder token. In either case,
        # directly use the target logits.
        residual_logits = target_logits
```

---

## 23. recovered sampling 如何实现

`_resample_kernel` 每个 block 用带种子的 Gumbel-max 采样：

```python
        value, idx = _seeded_resample_argmax(
            residual_logits,
            block,
            target_mask,
            resample_token_idx,
            expanded_idx_mapping_ptr,
            temp_ptr,
            seed_ptr,
            pos_ptr,
            vocab_size,
            USE_FP64=USE_FP64,
        )
```

`_seeded_resample_argmax` 用请求 seed 和 token position 生成随机数，
因此同一请求的同一个位置可以复现。

`_insert_resampled_kernel` 在 block 之间取最大：

```python
    resampled_max_block_idx = tl.argmax(resampled_local_max, axis=0)
    resampled = tl.load(
        resampled_local_argmax_ptr
        + req_idx * resampled_local_argmax_stride
        + resampled_max_block_idx,
    )
```

直观理解：

```text
对 residual distribution 做一次随机采样，
为“第一个未接受位置”准备 recovered token。
```

真正是否使用 recovered token，由 `_rejection_kernel` 的 accepted 判断决定。

---

## 24. 全接受时如何追加 bonus

全接受时 `accepted_length == num_draft_tokens`，`resample_idx` 正好指向 bonus 行：

```python
    is_bonus = resample_token_idx == end_idx - 1
```

对 bonus 行：

```python
    if is_bonus or not is_valid_rejected_draft:
        residual_logits = target_logits
```

也就是从 target logits 采一个 token，再写回：

```python
    tl.store(num_sampled_ptr + req_idx, num_sampled + 1)
    ...
    tl.store(sampled_ptr + req_idx * sampled_stride + num_sampled, resampled)
```

所以：

```text
全部 draft accepted
  → 输出 draft tokens + bonus token。

任一 draft rejected
  → 输出 accepted prefix + recovered token。
```

---

## 25. synthetic mode 是什么

`RejectionSampler.__init__()` 中：

```python
        self.synthetic_conditional_rates: torch.Tensor | None = None
        if rejection_sample_method == "synthetic":
            assert spec_config.synthetic_acceptance_rates is not None
            self.synthetic_conditional_rates = torch.tensor(
                unconditional_to_conditional_rates(
                    spec_config.synthetic_acceptance_rates
                ),
                dtype=torch.float32,
                device=device,
            )
```

`unconditional_to_conditional_rates()` 把“每步无条件接受率”转成“条件接受率”：

```python
def unconditional_to_conditional_rates(rates: list[float]) -> list[float]:
    """Convert per-position unconditional rates to per-position conditional
    rates for the early-terminating rejection loop (c_i = p_i / p_{i-1})."""
    return [p / q if q > 0.0 else 0.0 for p, q in zip(rates, [1.0, *rates[:-1]])]
```

kernel 里用配置的接受率替代真实概率比：

```python
                if SYNTHETIC_MODE:
                    rate = tl.load(synthetic_conditional_rates_ptr + i)
                    accepted = u < rate
```

用途：

```text
模拟指定 acceptance rate，用于实验 / profile / synthetic benchmarking。
```

---

## 26. 其他三种验证模式

`RejectionSampler.__init__()` 还支持：

```python
        elif rejection_sample_method == "block":
            self.use_block_verification = True
        elif rejection_sample_method == "fly":
            assert spec_config.fly_window_size is not None
            self.fly_window_size = spec_config.fly_window_size
```

```text
block：block verification（一次窗口内联合比，
        kernel 注释给出论文 https://arxiv.org/abs/2403.10444）；
fly：  基于熵的延迟确认窗口，用 fly_entropy_threshold / fly_entropy_top_k 决定是否推迟判定。
```

主路径（默认 `rejection_sample_method`）走的是逐 token 概率比：

```python
                # Speculative decoding (Leviathan et al., 2023): https://arxiv.org/abs/2211.17192
```

---

## 27. 占位 draft 如何被拒绝

`gather_draft_sampled()` 会把 prefill 区间的 draft 行标成 `-1`，
`_rejection_kernel` 里：

```python
        # -1 is used for placeholder draft token ids that should be rejected.
        is_valid_draft = draft_sampled >= 0
        # Avoid possible OOB ptr access.
        draft_sampled = tl.maximum(0, draft_sampled)
        if not is_greedy and FLY_WINDOW_SIZE == 0:
            verifying &= is_valid_draft
```

greedy 分支则通过 `accepted &= is_valid_draft` 拒绝。
这样即使某个请求本轮只是“prefill 顺带占位 draft”，也不会接受无效 draft。

---

## 28. num_sampled 和 num_rejected 如何计算

`rejection_sample()` 只返回 `sampled` 和 `num_sampled`。
`num_rejected` 由 `input_batch.py` 中的 `get_num_sampled_and_rejected()` 补上：

```python
    seq_len = tl.load(seq_lens_ptr + batch_idx)
    prefill_len = tl.load(prefill_len_ptr + req_state_idx)
    is_chunked_prefilling = seq_len < prefill_len

    num_sampled = tl.load(num_sampled_ptr + batch_idx)
    num_sampled = tl.where(is_chunked_prefilling, 0, num_sampled)

    logits_start = tl.load(cu_num_logits_ptr + batch_idx)
    logits_end = tl.load(cu_num_logits_ptr + batch_idx + 1)
    num_logits = logits_end - logits_start

    num_rejected = num_logits - num_sampled
    num_rejected = tl.where(is_chunked_prefilling, 0, num_rejected)
```

含义：

```text
num_rejected = draft_len + num_bonus_tokens - num_sampled
chunked prefill 行：num_sampled = num_rejected = 0
```

后者对应“还没 prefill 完、本轮不产出 token”的请求。

---

## 29. RejectionSampler 输出 SamplerOutput

`__call__()` 最终返回 `vllm/v1/worker/gpu/sample/output.py` 中的 `SamplerOutput`：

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

其中：

```text
sampled_token_ids shape:
  [num_reqs, num_speculative_steps + 1]

num_sampled / num_rejected:
  [num_reqs]，GPU 张量
```

普通 `Sampler` 返回同一个结构，只是 `sampled_token_ids` 被 view 成 `[-1, 1]`：

```python
            sampled_token_ids=sampled.view(-1, 1),
```

---

## 30. logprobs 如何处理

如果 batch 里有请求要 logprobs，`_get_logprobs_tensors()` 会被调用：

```python
    def _get_logprobs_tensors(
        self,
        sampled: torch.Tensor,
        num_sampled: torch.Tensor,
        logits: torch.Tensor,
        cu_num_logits: torch.Tensor,
        cu_num_logits_np: np.ndarray,
        expanded_idx_mapping: torch.Tensor,
        logprobs_dims: tuple[int, int] | None,
    ) -> LogprobsTensors | None:
```

它先把行级 sampled 压平成 `[num_logits]`：

```python
        flat_sampled = torch.zeros(
            num_logits, dtype=sampled.dtype, device=sampled.device
        )
        _flatten_sampled_kernel[(num_reqs,)](
            flat_sampled,
            sampled,
            sampled.stride(0),
            num_sampled,
            cu_num_logits,
            num_warps=1,
        )
```

再交给 `compute_topk_scores()`：

```python
        return compute_topk_scores(
            logits,
            num_logprobs,
            flat_sampled,
            cu_num_generated_tokens,
            logprob_token_ids_state=self.sampler.logprob_token_ids_state,
            expanded_idx_mapping=expanded_idx_mapping,
            max_per_req_token_ids=max_token_ids,
            logits_mode=self.sampler.logprobs_mode
            in ("raw_logits", "processed_logits"),
        )
```

注意：

```text
logprobs 用的 logits 取决于 logprobs_mode：
  raw_* → 原始 logits
  processed_* → 应用采样参数后的 processed_logits
```

---

## 31. 输出如何裁掉未使用的位置

`sample_tokens()` 里构造 `AsyncOutput`：

```python
        async_output = AsyncOutput(
            model_runner_output=model_runner_output,
            sampler_output=sampler_output,
            num_sampled_tokens=num_sampled,
            main_stream=self.main_stream,
            copy_stream=self.output_copy_stream,
            check_ep_fault=self.check_ep_fault,
            pending_aux_output=pending_aux_output,
            num_drafted_tokens_per_req=num_drafted_tokens_per_req,
            num_verified_tokens_per_req=num_verified_tokens_per_req,
            take_kv_transfer_results=self.kv_connector.transfer_results_taker(),
        )
```

`AsyncOutput.get_output()` 用 `num_sampled` 裁剪：

```python
        sampled_token_ids: list[list[int]] = self.sampled_token_ids.tolist()
        num_sampled_tokens: list[int] = self.num_sampled_tokens_np.tolist()
        for token_ids, num_tokens in zip(sampled_token_ids, num_sampled_tokens):
            del token_ids[num_tokens:]
        self.model_runner_output.sampled_token_ids = sampled_token_ids
```

所以：

```text
GPU 上保留 fixed-width 行（方便 cudagraph / 向量化）；
到 CPU 时按 num_sampled 直接截断成变长 list。
```

---

## 32. Worker 侧状态如何回写

`sample_tokens()` 在 AsyncOutput 之后调用 `postprocess_sampled()`：

```python
        self.postprocess_sampled(
            input_batch.idx_mapping,
            sampler_output.sampled_token_ids,
            num_sampled,
            num_rejected,
            input_batch.query_start_loc,
        )
```

它进 `input_batch.py` 的 `post_update()` kernel：

```python
    total_len = tl.load(total_len_ptr + req_state_idx)
    num_sampled = tl.load(num_sampled_ptr + req_id)
    if num_sampled > 0:
        token_id = tl.load(
            sampled_tokens_ptr + req_id * sampled_tokens_stride + num_sampled - 1
        )
        tl.store(last_sampled_tokens_ptr + req_state_idx, token_id)
        tl.store(total_len_ptr + req_state_idx, total_len + num_sampled)

    for i in range(num_sampled):
        token_id = tl.load(sampled_tokens_ptr + req_id * sampled_tokens_stride + i)
        tl.store(
            all_token_ids_ptr + req_state_idx * all_token_ids_stride + total_len + i,
            token_id,
        )
```

以及拒绝回退：

```python
    num_rejected = tl.load(num_rejected_ptr + req_id)

    computed_delta = query_len - num_rejected
    if computed_delta != 0:
        num_computed = tl.load(num_computed_tokens_ptr + req_state_idx)
        tl.store(num_computed_tokens_ptr + req_state_idx, num_computed + computed_delta)
```

注意：

```text
这是 Worker / ModelRunner 侧的 cached state；
Scheduler 侧真正的 Request.output_token_ids 仍在 Scheduler.update_from_output() 中更新。
```

---

## 33. Scheduler 如何统计 accepted / rejected

`Scheduler.update_from_output()` 中：

```python
            scheduled_spec_token_ids = (
                scheduler_output.scheduled_spec_decode_tokens.get(req_id)
            )
            ...
            if scheduled_spec_token_ids and (
                generated_token_ids or self.num_sampled_tokens_per_step == 0
            ):
                if num_drafted_tokens_per_req is not None:
                    assert num_verified_tokens_per_req is not None
                    num_draft_tokens = num_drafted_tokens_per_req[req_index]
                    num_verified = num_verified_tokens_per_req[req_index]
                else:
                    # The (out-of-tree) model runner does not report the counts.
                    num_draft_tokens = num_verified = len(scheduled_spec_token_ids)
                num_sampled = self.num_sampled_tokens_per_step
                num_accepted = max(len(generated_token_ids) - num_sampled, 0)
                num_rejected = len(scheduled_spec_token_ids) - num_accepted
```

其中：

```text
len(generated_token_ids)：该请求本轮真实输出的 token 数（= num_sampled）
num_drafted_tokens_per_req：本轮真正被 draft 的 token 数
num_verified_tokens_per_req：本轮真正进 forward 验证的 draft 数
```

`num_drafted_tokens_per_req` / `num_verified_tokens_per_req` 来自 ModelRunner：

```python
    def _get_num_drafted_and_verified(
        self, input_batch: InputBatch
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Drafted and verified draft tokens per request.

        Must run before the drafter overwrites the draft tokens being verified.
        """
        if self.speculator is None or input_batch.num_draft_tokens_per_req is None:
            return None, None
        draft_tokens = self.req_states.draft_tokens[input_batch.idx_mapping]
        # -1 marks a draft slot without a draft token.
        num_drafted = (draft_tokens != -1).sum(dim=-1)
        num_bonus_tokens = self.model_state.num_new_sampled_tokens_per_step
        num_in_forward = input_batch.cu_num_logits.diff() - num_bonus_tokens
        num_verified = torch.minimum(num_in_forward, num_drafted)
        return num_drafted, num_verified
```

通常 `num_sampled_tokens_per_step = 1`，所以：

```text
len(generated_token_ids) = accepted_draft_count + 1
```

这里的 `+1` 可能是：

```text
recovered token
或 bonus token
或普通 sampled token
```

因此：

```text
accepted draft 数 = max(输出 token 数 - 1, 0)
rejected draft 数 = scheduled draft 数 - accepted draft 数
```

---

## 34. Scheduler 如何修正 num_computed_tokens

如果有 rejected tokens：

```python
                if not output_is_stale:
                    if request.num_computed_tokens > 0:
                        request.num_computed_tokens -= num_rejected
                    if request.num_output_placeholders > 0:
                        request.num_output_placeholders -= num_rejected
```

原因：

```text
Scheduler 在 schedule 后已经乐观推进了 num_computed_tokens，
认为 scheduled draft tokens 都会被计算并可能接受。

RejectionSampler 输出后，
rejected draft tokens 不能成为真实上下文，
所以要把 rejected 数量回退。
```

---

## 35. Scheduler 如何把输出 token 写入 request

在 `Scheduler.update_from_output()` 后续：

```python
            new_token_ids = generated_token_ids
            ...
            if new_token_ids:
                has_output_placeholders = request.num_output_placeholders > 0
                new_token_ids, stopped = self._update_request_with_output(
                    request, new_token_ids, is_stale=output_is_stale
                )
```

也就是说：

```text
RejectionSampler 的有效输出 token
  → AsyncOutput.get_output()（按 num_sampled 截断）
  → Scheduler.update_from_output()
  → Request.output_token_ids
```

只有这一步之后，accepted draft / recovered / bonus token 才变成 Scheduler 侧正式输出。

---

## 36. 示例：全部接受

假设：

```text
draft tokens = [A, B, C]
target 对 A/B/C 都接受
bonus token = D
```

RejectionSampler 输出行：

```text
[A, B, C, D]
num_sampled = 4
```

`AsyncOutput.get_output()` 截断后：

```text
generated_token_ids = [A, B, C, D]
```

Scheduler 计算：

```text
num_draft_tokens = 3
num_sampled = 1
num_accepted = len([A,B,C,D]) - 1 = 3
num_rejected = 0
```

结果：

```text
A/B/C 作为 accepted draft 进入 output；
D 作为 bonus token 进入 output；
num_computed_tokens 不回退。
```

---

## 37. 示例：部分接受后拒绝

假设：

```text
draft tokens = [A, B, C]
A/B accepted
C rejected
recovered token = X
```

RejectionSampler 输出行：

```text
[A, B, X, ...]
num_sampled = 3
```

截断后：

```text
generated_token_ids = [A, B, X]
```

Scheduler 计算：

```text
num_draft_tokens = 3
num_sampled = 1
num_accepted = len([A,B,X]) - 1 = 2
num_rejected = 1
```

结果：

```text
A/B 作为 accepted draft 进入 output；
X 作为 recovered token 进入 output；
C 被拒绝，不进入 output；
num_computed_tokens 回退 1。
```

---

## 38. 示例：第一个 token 就拒绝

假设：

```text
draft tokens = [A, B, C]
A rejected
recovered token = X
```

RejectionSampler 输出行：

```text
[X, ...]
num_sampled = 1
```

截断后：

```text
generated_token_ids = [X]
```

Scheduler 计算：

```text
num_accepted = len([X]) - 1 = 0
num_rejected = 3
```

结果：

```text
没有 draft token 被接受；
只输出 recovered token X；
num_computed_tokens 回退 3。
```

---

## 39. 无 draft 请求在 mixed batch 中如何处理

如果 batch 中有 spec decode，但某个请求 `num_draft_tokens_per_req = 0`：

```text
它没有 target verification 行；
但有一个 bonus 行。
```

rejection kernel 里 `num_draft_tokens = end_idx - start_idx - 1 = 0`，不进入验证循环，
`accepted_length = 0`，`resample_idx = 0` 正好落在它唯一那一行：

```python
    is_bonus = resample_token_idx == end_idx - 1
```

于是它按“从 target logits 采 1 个 token”处理，输出：

```text
[normal_token]
```

这让 mixed batch 可以统一使用：

```text
[num_reqs, num_speculative_steps + 1]
```

的输出格式。

---

## 40. batch-sharded sampling 下的行为

如果启用了 batch-sharded sampling，`sample()` 会先把 batch 按 TP rank 切开：

```python
        if self.batch_sharder is not None:
            input_batch, sorted_logits_indices, grammar_output, shard_metadata = (
                self.batch_sharder.shard_sampler_inputs(input_batch, grammar_output)
            )
            sample_hidden_states = hidden_states[sorted_logits_indices]
            local_logits = self.model.compute_logits_local(sample_hidden_states)
            logits = all_to_all_vocab_shards(
                local_logits,
                shard_metadata.num_logits_per_rank,
                shard_metadata.num_local_logits,
            )
            logits = logits[:, : self.vocab_size]
```

采样完成后，结果再合并回全局 batch：

```python
            sampler_output = gather_sampler_output(
                sampler_output,
                shard_metadata,
                device=self.device,
                global_batch=global_input_batch,
                local_batch=input_batch,
                gather_num_nans=self.sampler.compute_nans,
                logprobs_dims=self.sampler.get_logprobs_dims(
                    global_input_batch.idx_mapping_np
                ),
            )
```

对 rejection sampler 的影响是：

```text
每个 rank 只验证自己拥有的请求；
draft logits 也按 rank 分片缓存（DraftLogitsCache 的 row_mapping）。
```

所以自定义 rejection sampler 不允许读 batch-sharded 的 draft logits：

```python
                assert draft_logits is None or draft_logits.row_mapping is None, (
                    "A custom rejection sampler cannot read batch-sharded draft logits"
                )
```

---

## 41. async output 与 cudagraph 的关系

spec decode 的 sampled 行宽固定为 `num_speculative_steps + 1`，
这是为了让 FULL cudagraph replay 里 kernel 形状稳定。

因此：

```text
GPU 侧：固定宽度 [num_reqs, num_speculative_steps + 1]
CPU 侧：只在 get_output() 时按 num_sampled 截断
```

`AsyncOutput.__init__` 里的注释也说明了这一点：

```python
        # NOTE(woosuk): We must retain references to the GPU tensors,
        # as the copy operations are performed on a different CUDA stream than
        # the one where the tensors were created.
```

---

## 42. 与 attention backend 的边界

`RejectionSampler` 不产生 attention metadata。
它只消费 `input_batch` 的行布局，并把 `num_sampled` / `num_rejected` 交给后续流程。

hybrid / Mamba backend 需要的信息由 `ModelState.prepare_attn()` 从
`input_batch.num_draft_tokens_per_req` 推出：

```python
            num_decode_draft_tokens_np[: input_batch.num_reqs] = np.where(
                is_decode, num_draft_tokens_per_req, -1
            )
```

也就是说：

```text
sampler 侧：cu_num_logits / expanded_* / num_sampled
backend 侧：num_decode_draft_tokens_cpu / num_accepted_tokens_gpu
```

两者相关，但不是同一份数据。

---

## 43. 与 speculator 的边界

`RejectionSampler` 不产生 draft token。
它只把 `num_sampled` / `num_rejected` 暴露出来，供 speculator 判断“上一轮哪些 draft 被拒”：

```python
        if self.speculator is not None:
            assert self.sampler is not None
            if isinstance(self.speculator, DraftModelSpeculator):
                self.speculator.prepare_propose(
                    input_batch, num_sampled, num_rejected, self.sampler
                )
```

`DraftModelSpeculator.prepare_propose()` 会：

```python
        self.observe_verification(input_batch.idx_mapping, num_sampled, num_rejected)
        ...
        if self.draft_logits is not None:
            # Verification read the previous step's draft logits.
            self.draft_logits.assign(
                input_batch.idx_mapping, input_batch.idx_mapping_np
            )
```

也就是把验证结果折进 acceptance estimator，并复用 draft logits 的 cache 行。

---

## 44. adaptive verification 与 rejection sampler 的交互

开启 adaptive verification 时，batch 会在采样前被压缩：

```python
        adaptive_verification = self.adaptive_verification if draft_tokens else None
        ...
        if adaptive_verification is not None:
            num_scheduled_tokens_np, cu_num_logits_np = (
                adaptive_verification.compact_batch(
                    num_draft_tokens_per_req,
                    num_scheduled_tokens_np,
                    cu_num_logits_np,
                )
            )
        ...
            (
                cu_num_logits,
                query_start_loc,
                total_num_draft_tokens,
                num_admitted_draft_tokens,
            ) = adaptive_verification.reallocate_drafts(req_ids, idx_mapping)
```

对 rejection sampler 的影响：

```text
1. 实际验证的行数由 reallocate_drafts() 重写后的 cu_num_logits 决定；
2. 预算被截断时，cu_num_logits_np 只是上界，所以 logprobs 分段要改用 device 上的 cu_num_logits；
3. 压缩后的 batch 必须能装进一个 logits chunk，所以不会走多 chunk 路径。
```

对应源码：

```python
            if self.enable_adaptive_verification:
                # Adaptive verification keeps the true per-request boundaries
                # on device only; cu_num_logits_np holds the pre-compacted layout.
                cu_num_generated_tokens = cu_num_logits.clone()
```

```python
        else:
            assert not self.enable_adaptive_verification
            request_chunks = _iter_request_chunks(cu_num_logits_np, max_chunk_logits)
```

---

## 45. 容易混淆的点

### 45.1 accepted token 和 generated token 是一回事吗？

不是。

```text
accepted token：
  被接受的 draft token。

generated_token_ids：
  Scheduler 看到的最终输出 token，包含 accepted draft + recovered 或 bonus。
```

### 45.2 rejected token 会出现在输出里吗？

不会。

`num_sampled` 只覆盖到第一个未接受位置，后面的元素在 `get_output()` 被裁掉。

### 45.3 recovered token 是 draft token 吗？

不是。

它是拒绝 draft 后，从 target / residual distribution 采样出来的替代 token。

### 45.4 bonus token 什么时候出现？

只有所有 draft tokens 都被接受时才出现。
实现上就是 `resample_idx == end_idx - 1`，即重采样位置落在该请求最后一行。

### 45.5 draft logits 为 None 是错误吗？

不是。

贪心 draft 或不提供分布的 proposer 都会传 `None`，此时按 one-hot draft 处理。

### 45.6 RejectionSampler 会直接修改 Scheduler Request 吗？

不会。

它只返回 `SamplerOutput`。Scheduler Request 的更新发生在 `Scheduler.update_from_output()`。

---

## 46. 只有一套 RejectionSampler 实现

当前代码里 rejection sampling 只有一处实现：

```text
vllm/v1/worker/gpu/spec_decode/rejection_sampler.py       RejectionSampler 类
vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py rejection_sample() 与全部 kernel
```

`GPUModelRunner.sample()` 直接调用它；模型可以通过 `ModelState.custom_sampler()` 换成自定义实现：

```python
            custom = self.model_state.custom_sampler(self.sampler)

            if custom:
                self.vllm_config._check_supports_watermarking(custom_sampler=True)
                self.sampler, self.rejection_sampler = custom
```

---

## 47. 总结

`RejectionSampler` 的核心流程是：

```text
InputBatch（行布局）
  → gather_draft_sampled()：每行取 token / position，占位 draft 标 -1
  → apply_sampling_params()：processors / penalties / temperature / min_p / top-k / top-p
  → _compute_local_logits_stats_kernel：每 vocab block 的 argmax / max / sumexp
  → _rejection_kernel：
      greedy → draft == target argmax 才接受
      random → 按 min(1, p(x) / q(x)) 接受
      synthetic / block / fly → 走各自判定
  → _resample_kernel：从 residual（max(p - q, 0) 或 target 去掉 rejected token）采样
  → _insert_resampled_kernel：写到 num_sampled 位置并自增
  → get_num_sampled_and_rejected()：num_rejected = num_logits - num_sampled
  → SamplerOutput[sampled, num_sampled, num_rejected, logprobs]
  → AsyncOutput：按 num_sampled 截断成 list
  → Scheduler：统计 accepted / rejected，回退 num_computed_tokens，写回 request
```

如果只记一句话：

```text
RejectionSampler 不负责产生 draft，而负责把 draft 转换成“accepted prefix + recovered 或 bonus”的真实 target-equivalent 输出，并用 num_sampled / num_rejected 把这个结果告诉 Worker 和 Scheduler。
```
