# 05. Spec decode 如何影响采样和输出？

源码位置：

- `vllm/v1/core/sched/scheduler.py`
- `vllm/v1/core/sched/output.py`
- `vllm/v1/core/sched/async_scheduler.py`
- `vllm/v1/engine/core.py`
- `vllm/v1/outputs.py`
- `vllm/v1/request.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/input_batch.py`
- `vllm/v1/worker/gpu/async_utils.py`
- `vllm/v1/worker/gpu/sample/sampler.py`
- `vllm/v1/worker/gpu/spec_decode/speculator.py`
- `vllm/v1/worker/gpu/spec_decode/rejection_sampler.py`
- `vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py`
- `vllm/v1/worker/gpu/spec_decode/draft_logits.py`
- `vllm/v1/worker/gpu/spec_decode/acceptance_estimator.py`
- `vllm/v1/worker/gpu/spec_decode/adaptive_verification.py`
- `vllm/v1/worker/gpu/spec_decode/utils.py`
- `vllm/v1/spec_decode/metrics.py`

本问题关注：speculative decoding 下，draft token、target logits、bonus token、rejection sampler、grammar / logits processors、logprobs、ModelRunnerOutput、Scheduler 状态回收之间的关系。

---

## 1. 一句话回答

Spec decode 让一轮采样从“每个 request 采一个 token”变成：

```text
先用 speculator 预测一串 draft tokens；
再让 target model 一次性验证这些 draft tokens；
rejection sampler 决定接受多少 draft tokens；
如果中途拒绝，就从修正分布采 recovered token；
如果全部接受，就额外输出 target model 采样的 bonus token；
最后 Scheduler 根据实际输出 token 数回滚 rejected token 的计算状态。
```

最核心的区别是：

```text
普通 decode：logits → sampler → 1 个 token
spec decode：target logits + draft logits + draft token ids → rejection sampler → 0 到 num_draft+1 个 token
```

一句话记忆：

```text
Spec decode 的采样不是“直接相信 draft”，而是“target model 批量验证 draft，并把 accepted / recovered / bonus tokens 作为本轮真实输出”。
```

---

## 2. 本文要回答的问题

```text
Scheduler 如何把 draft tokens 调度进本轮执行？
每个 request 的 logits 行如何组织？最后一行为什么是 bonus？
target model 为什么要为 num_draft + 1 个位置算 logits？
rejection sampler 如何接受 / 拒绝 draft token？
recovered token 和 bonus token 分别来自哪里？
grammar / structured output 如何约束 spec decode？
logprobs 如何对应 accepted / recovered / bonus token？
ModelRunnerOutput.sampled_token_ids 在 spec decode 下为什么是 list[list[int]]？
Scheduler.update_from_output() 如何根据 rejected tokens 回滚 num_computed_tokens？
下一轮 draft tokens 如何从 worker 回到 Scheduler？
```

---

## 3. 最小主链路

Spec decode 与采样 / 输出的主链路可以压缩为：

```text
上一轮 sample_tokens()
  → speculator.propose() 生成 draft tokens
  → DraftTokensHandler 缓存 draft tokens
  → EngineCore.post_step()（非 async）
  → Scheduler.update_draft_token_ids()
  → request.spec_token_ids = draft_token_ids

本轮 Scheduler.schedule()
  → request.num_tokens_with_spec 包含 spec_token_ids
  → scheduled_spec_decode_tokens[req_id] = 本轮要验证的 draft tokens
  → SchedulerOutput.scheduled_spec_decode_tokens

ModelRunner.execute_model()
  → 把 draft tokens 放进 input_ids / positions
  → 构造 InputBatch：num_draft_tokens / num_draft_tokens_per_req / cu_num_logits / logits_indices

Target model forward
  → logits[logits_indices]

sample_tokens()
  → apply_grammar_bitmask()
  → self.sample() 分流
  → RejectionSampler.__call__()
      → accepted tokens
      → recovered token（如果发生拒绝）
      → bonus token（如果全部接受）
  → SamplerOutput.num_sampled / num_rejected
  → AsyncOutput.get_output() 截断成 list[list[int]]

Scheduler.update_from_output()
  → 计算 accepted / rejected 数
  → 回滚 rejected draft 对 num_computed_tokens / num_output_placeholders 的影响
  → append 真实输出 tokens
  → 生成 EngineCoreOutput
```

---

## 4. Scheduler 侧：draft tokens 如何进入调度

### 4.1 Request 中保存 spec_token_ids

每个 `Request` 有：

```python
self.spec_token_ids: list[int] = []
```

同时 `num_tokens_with_spec` 定义为：

```python
return len(self._all_token_ids) + len(self.spec_token_ids)
```

这表示：

```text
对 Scheduler 来说，draft tokens 会临时被看成 request 需要追赶计算的 token。
```

### 4.2 Scheduler 用 num_computed_tokens / num_tokens_with_spec 描述进度

`Scheduler` 不维护独立的 decode / prefill 阶段机，而是用：

```text
num_computed_tokens：已经调度计算过的 token 数；
num_tokens_with_spec：真实 token + spec tokens；
is_prefill_chunk：num_computed_tokens < num_tokens + num_output_placeholders。
```

调度目标是让 `num_computed_tokens` 追上 `num_tokens_with_spec`。这套抽象能同时覆盖：

```text
chunked prefill
prefix caching
speculative decoding
```

### 4.3 schedule() 计算本轮要验证哪些 spec tokens

当 request 有 `spec_token_ids` 时：

```python
num_scheduled_spec_tokens = (
    num_new_tokens
    + request.num_computed_tokens
    - request.num_tokens
    - request.num_output_placeholders
)
```

如果这个值大于 0，就截断到本轮可调度数量后放入：

```python
scheduled_spec_decode_tokens[request.request_id] = spec_token_ids
```

随后清空 request 上旧的 spec tokens：

```python
request.spec_token_ids = []
```

含义是：

```text
本轮已经决定要验证这些 draft tokens；
新的 draft tokens 会在下一轮 sample 后重新写回 request。
```

### 4.4 SchedulerOutput 显式携带 scheduled_spec_decode_tokens

`SchedulerOutput` 里有字段：

```python
scheduled_spec_decode_tokens: dict[str, list[int]]
```

注释说明：

```text
如果某个 request 没有 spec decode tokens，它不会出现在这个 dict 里。
```

这就是 Worker / ModelRunner 识别本轮是否走 spec decode 的入口。

---

## 5. ModelRunner 输入准备阶段的变化

### 5.1 是否启用 spec decode 看 num_draft_tokens

`ModelRunner` 直接从 `SchedulerOutput` 取 draft tokens：

```python
draft_tokens = scheduler_output.scheduled_spec_decode_tokens
```

`InputBatch` 上记录：

```text
num_draft_tokens：整个 batch 的 draft token 总数；
num_draft_tokens_per_req：每个 request 本轮有多少 draft tokens；
cu_num_logits / cu_num_logits_np：每个 request 的 logits 行区间边界。
```

`ModelRunner.sample()` 的分流条件是：

```python
if input_batch.num_draft_tokens == 0 or self.rejection_sampler is None:
    sampler_output = self.sampler(logits, input_batch)
else:
    sampler_output = self.rejection_sampler(
        logits,
        input_batch,
        self.speculator.draft_logits,
    )
```

### 5.2 为什么每个 request 需要 num_draft_tokens + 1 行 logits

对每个 spec decode request，本轮 target model 的输入 token 序列是：

```text
[上一个已提交 token, d1, d2, ..., dN]
```

因果 LM 中第 t 行的 logits 预测第 t+1 个 token，所以：

```text
row 0 的 logits 预测 d1，用于验证 d1；
row 1 的 logits 预测 d2，用于验证 d2；
...
row N-1 的 logits 预测 dN，用于验证 dN；
row N（最后一个 draft 行）的 logits 用于采 bonus token。
```

因此每个 request 的 logits 行数是：

```text
num_logits_per_req = num_draft_tokens + num_bonus_tokens
```

其中 `num_bonus_tokens` 来自 `model_state.num_new_sampled_tokens_per_step`，普通自回归模型为 1，diffusion 模型为 0。

### 5.3 draft tokens 会被放进 input_ids

ModelRunner 在准备输入时使用 `scheduled_spec_decode_tokens` 计算每个 request 的调度 token 数，并把 draft tokens 放进本轮 input_ids / positions。`combine_sampled_and_draft_tokens()` 负责把上一轮 sampled token 与 draft tokens 写入输入缓冲，并把每个 request 的 logits 行放在该 request query 的尾部：

```text
[query_end - num_logits, query_end)
```

代码中还有断言 `num_scheduled_tokens >= num_logits`，避免 query 行数不足时静默取到前一个 request 的 hidden states。

---

## 6. logits 行如何组织

spec decode 所需的行布局信息都在 `InputBatch` 上：

```text
idx_mapping / idx_mapping_np：batch row -> request state idx
expanded_idx_mapping：logits row -> request state idx
expanded_local_pos：logits row 在 request 内的本地位置
cu_num_logits / cu_num_logits_np：每个 request 的 logits 行区间
logits_indices：target model 取 logits 的 token 位置
num_draft_tokens_per_req：每个 request 的 draft token 数
```

### 6.1 行布局：最后一个已提交 token 在前，draft 行在后

每个 request 的 logits block 对应输入 token：

```text
row 0      : 上一个已提交 token（本地位置 0）
row 1..N   : 第 1..N 个 draft token
```

这些行的 logits 依次预测“下一个 token”：

```text
row 0 的 logits → 预测 d1
row 1 的 logits → 预测 d2
...
row N-1 的 logits → 预测 dN
row N 的 logits → 全部接受后用于采 bonus token
```

rejection kernel 中：

```python
num_draft_tokens = end_idx - start_idx - 1
draft_sampled = tl.load(draft_sampled_ptr + logit_idx + 1)
```

也就是说，判断第 i 个 draft 时，用的是 `logit_idx + 1` 处的 draft token 和 `logit_idx` 处的 target logits。最后一行（`end_idx - 1`）的 logits 是 bonus logits。

### 6.2 cu_num_logits

`cu_num_logits` 是每个 request logits 行数的累积和，例如：

```text
num_draft_tokens:    [3, 0, 2, 0, 1]
num_bonus_tokens:     1（普通模型）
每 req logits 行数:   [4, 1, 3, 1, 2]
cu_num_logits:        [0, 4, 5, 8, 11, ...]
```

普通 request 没有 draft 时，仍然占 1 行（最后一个已提交 token 的行），其 logits 直接用于普通采样。

### 6.3 expanded_local_pos

`expanded_local_pos` 在每个 request 内从 0 开始编号：

```text
0    : 上一个已提交 token
1..N : draft token
```

rejection sampler 用它区分“普通采样行”和 draft 行，logits processors 用它把同一 request 内前面 draft token 的 penalty 计入当前行。`_is_bonus_logit()` 通过“下一行 local_pos 是否为 0”识别一个 request 的最后一行，也就是 bonus logits 所在行。

### 6.4 logits_indices

`logits_indices` 是 target model 需要真正取 logits 的 token 位置，由 `combine_sampled_and_draft_tokens()` 写入。它最终传给 logits 计算 / sampling。

---

## 7. 用例子理解行布局与接受过程

假设某个 request 有 3 个 draft tokens：

```text
当前真实序列：A
Draft proposes：d1 d2 d3
```

target model 本轮会看：

```text
A d1 d2 d3
```

并取出 4 行 logits：

```text
logits_row_0：预测 d1，判断 d1 是否可接受
logits_row_1：预测 d2，判断 d2 是否可接受
logits_row_2：预测 d3，判断 d3 是否可接受
logits_row_3：bonus logits，全部接受后采 bonus token
```

对应行上：

```text
row 0 的 input token 是 A；
row 1 的 input token 是 d1；
row 2 的 input token 是 d2；
row 3 的 input token 是 d3。
```

如果 d2 被拒绝：

```text
输出 = [d1, recovered_token]
后面的 d2/d3 不会成为真实输出。
```

如果全部接受：

```text
输出 = [d1, d2, d3, bonus_token]
```

---

## 8. self.sample() 如何分流普通采样和 spec decode

`ModelRunner.sample()` 的签名是：

```python
def sample(
    self,
    hidden_states: torch.Tensor,
    input_batch: InputBatch,
    grammar_output: GrammarOutput | None,
) -> tuple[SamplerOutput, torch.Tensor, torch.Tensor]:
```

如果没有 draft tokens 或没有 rejection sampler：

```python
sampler_output = self.sampler(logits, input_batch)
```

否则：

```python
sampler_output = self.rejection_sampler(
    logits,
    input_batch,
    self.speculator.draft_logits,
)
```

因此：

```text
普通采样走 Sampler；
spec decode 走 RejectionSampler；
```

RejectionSampler 复用普通 Sampler 的 `apply_sampling_params()`，因此 temperature / top-k / top-p / penalties / allowed token ids 等约束对验证和 recovered / bonus token 同样生效。

---

## 9. RejectionSampler 的核心职责

`RejectionSampler` 定义在 `vllm/v1/worker/gpu/spec_decode/rejection_sampler.py`。

术语含义：

```text
accepted tokens：
  根据 target probability 与 draft probability 的比例检验接受的 draft tokens。

recovered tokens：
  某个 draft token 被拒绝后，从修正分布重新采样的 token。

bonus tokens：
  如果所有 draft tokens 都被接受，则追加一个只来自 target probabilities 的 token。

output tokens：
  accepted tokens + recovered token 或 bonus token。
```

### 9.1 RejectionSampler.__call__ 的输入

```text
logits：
  target model 的 logits，shape 是 [num_logits, vocab_size]，
  num_logits = sum(num_draft_tokens_per_req + num_bonus_tokens)。

input_batch：
  提供 positions / input_ids / logits_indices / cu_num_logits /
  expanded_idx_mapping / expanded_local_pos / num_draft_tokens_per_req 等。

draft_logits：
  DraftLogitsCache，保存 draft 模型采样前的 logits。
  如果 speculator 只做 greedy draft 或没有 draft model，可以为 None。
```

### 9.2 先对 target logits 应用 sampling constraints

`_verify()` 先调用：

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

这里会处理：

```text
logit bias / allowed token ids / min_tokens
penalties
bad words
custom logits processors
thinking budget
temperature
min_p
top-k / top-p
```

注意第 6 个参数是 `input_ids`，在 rejection 路径中传入的是 `draft_sampled`，这样 penalties / bad words 能看到本轮所有 draft token。

### 9.3 调用 rejection_sample 得到输出矩阵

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
    temperature,
    seeds,
    num_speculative_steps,
    synthetic_conditional_rates,
    draft_temperature=...,
    use_fp64=...,
    use_block_verification=...,
    fly_window_size=...,
    ...
)
```

输出矩阵形状是：

```text
[num_reqs, num_speculative_steps + 1]
```

`num_sampled[req]` 给出该 request 实际有效的 token 数；矩阵中超出 `num_sampled` 的列没有意义，不会被输出。

### 9.4 自适应验证下的分块

如果 logits 行数超过 `get_max_chunk_logits()` 给出的上限，`_verify_in_chunks()` 会按 request 边界切块验证，避免一次性物化过大的 FP32 target logits 缓冲。启用 adaptive verification 时，预算上限保证压缩后的 batch 落在单块内。

---

## 10. 接受 / 拒绝算法怎么理解

### 10.1 Greedy 情况

如果请求是 greedy sampling（`temperature == 0`）：

```text
draft token 被接受，当且仅当 draft_token_id == target_argmax_id。
```

对应 kernel 中：

```python
accepted = target_argmax == draft_sampled
accepted &= is_valid_draft
```

如果发生拒绝：

```text
输出 target_argmax_id，后续 draft tokens 失效。
```

如果全部接受：

```text
追加 bonus token。
```

### 10.2 Random sampling 情况

random sampling 下，标准 speculative decoding 接受概率是：

```text
accept draft token x with probability min(1, p_target(x) / p_draft(x))
```

源码中对应概率比检验：

```text
accepted = target_logprob > log(u) + draft_logprob
```

其中 `u` 由 request seed 和 pos 生成。等价于 `p_target(x) > u * p_draft(x)`。

如果被拒绝，就从 residual distribution 采一个 token。

### 10.3 recovered token 从哪里来

`_resample_kernel` 会用 target logits 和 draft logits 构造修正分布，并采样 recovered token。当没有 draft logits（例如 greedy draft 或某些 proposer）时，修正分布退化为 target 分布。

直观理解：

```text
如果 draft 分布某个 token 过度乐观导致拒绝，
recovered token 需要从 target - draft 修正后的剩余概率中采样，
从而保持整体分布与 target model 一致。
```

### 10.4 其他验证模式

`SpeculativeConfig.rejection_sample_method` 还支持：

```text
"synthetic"：按配置的 synthetic_acceptance_rates 做接受判定；
"block"：块级验证（Sun et al., 2024）；
"fly"：在拒绝点附近延迟确认，按 entropy 决定是否继续验证。
```

这些模式都在 `_rejection_kernel` 内按编译期常量分支，最终仍产出 `sampled` / `num_sampled`。

### 10.5 draft logits 不可用或过期怎么办

`DraftLogitsCache` 保存的是 draft 采样前的 logits。分片缓存的 row 会被复用，`stale_drafts()` 会标记那些 draft logits 已被其他 request 覆盖的 draft；rejection kernel 会把它们当作无效 draft，直接拒绝并从 target 分布重采。

---

## 11. 输出为什么是固定宽度矩阵

rejection sampler 输出矩阵形状固定：

```text
[num_reqs, num_speculative_steps + 1]
```

但每个 request 实际输出长度不同：

```text
拒绝第 0 个 draft：输出 1 个 recovered token；
接受 2 个后拒绝第 3 个：输出 3 个 token；
全部接受：输出 num_draft + 1 个 token；
没有 draft：输出 1 个普通 / bonus token。
```

为了保持 GPU tensor 形状固定，未被使用的列保持未定义值，并通过 `num_sampled` 记录有效长度。

传到 CPU 时，`AsyncOutput.get_output()` 用 `num_sampled` 截断：

```python
sampled_token_ids = self.sampled_token_ids.tolist()
for token_ids, num_tokens in zip(sampled_token_ids, num_sampled_tokens):
    del token_ids[num_tokens:]
```

注意：spec decode 的 `-1` 不是输出 placeholder。它只出现在 **draft token 槽位** 中，表示“这个位置没有 draft token 或 draft 已被 grammar 判定无效”，rejection kernel 会直接把这种 draft 判为拒绝。

---

## 12. logprobs 如何处理

### 12.1 spec decode 下 logprobs 需要重新对齐

普通采样中，一个 request 一般只有一个 sampled token。

spec decode 中，一个 request 可能输出：

```text
多个 accepted draft tokens
一个 recovered token
一个 bonus token
```

因此 logprobs 不能简单按 logits 原始行顺序返回。

### 12.2 先 flatten sampled tokens

`_get_logprobs_tensors()` 先用 `_flatten_sampled_kernel` 把每个 request 的有效 sampled tokens 按 `cu_num_logits` 展开成 `[num_logits]` 的 `flat_sampled`，再调用 `compute_topk_scores()`。

`cu_num_generated_tokens` 有两种形态：

```text
普通路径：cpu list；
adaptive verification：device tensor（因为真实边界只在 device 上）。
```

### 12.3 rejected token 的 logprobs

`flat_sampled` 只写 `num_sampled` 个有效 token，因此被拒绝位置不会产生对外 logprobs；resample kernel 已经用 recovered token 覆盖了第一个被拒绝位置。

### 12.4 结果转换

`compute_topk_scores()` 返回 `LogprobsTensors`，随 `SamplerOutput` 一起异步拷回 CPU。最终 `ModelRunnerOutput.sampled_token_ids` 是可变长度的 `list[list[int]]`，长度由 `num_sampled` 决定。

---

## 13. grammar / structured output 如何影响 spec decode

### 13.1 grammar bitmask 仍在采样前应用

`ModelRunner.sample()` 中先执行：

```python
self.structured_outputs_worker.apply_grammar_bitmask(
    logits,
    input_batch,
    grammar_output.structured_output_request_ids,
    grammar_output.grammar_bitmask,
)
```

这意味着：

```text
结构化输出约束会先限制 target logits，
再进入普通 sampler 或 rejection sampler。
```

### 13.2 draft tokens 在写入 request 前会被 trim

worker 生成下一轮 draft tokens 后，Scheduler 在 `update_draft_token_ids()` 中调用：

```python
request.spec_token_ids = self.structured_output_manager.trim_spec_tokens(
    request, spec_token_ids
)
```

`trim_spec_tokens()` 会：

```text
1. 去掉 -1 padding；
2. 根据 reasoning / grammar 状态确定 grammar_start；
3. 用 grammar.validate_tokens() 截断 grammar-invalid 后缀；
4. grammar 已 terminated 时只保留 reasoning 前缀。
```

也就是说：

```text
grammar 不仅约束 target sampling，
也会提前剪掉明显非法的 spec tokens。
```

### 13.3 已进入 SchedulerOutput 的 spec tokens 不再做 grammar 校验

batch queue / async 场景下，`update_draft_token_ids_in_output()` 只做：

```text
1. 把 draft tokens 截断到本轮 scheduled 数量；
2. 用 -1 padding 回原槽位数；
3. 写回 scheduler_output.scheduled_spec_decode_tokens。
```

注释明确说明：

```text
Preserve draft slots; rejection sampling handles grammar violations.
```

因此 grammar-invalid 的 draft 不会在这里被删除，而是保留槽位、交给 rejection kernel 拒绝。这里不维护单独的 invalid 计数。

### 13.4 bitmask 生成时模拟 draft token 推进

`StructuredOutputManager.grammar_bitmask()` 会为 spec tokens 逐行临时 accept，再统一 rollback，从而为每个 draft 位置生成合法 token mask。细节见 06 篇。

---

## 14. sample_tokens() 中 spec decode 的完整位置

`sample_tokens()` 的 spec decode 相关步骤可以按顺序看：

```text
1. 解包 execute_model_state
   包括 input_batch、attn_metadata、hidden_states 等。

2. 非最后 PP rank 走 receive / postprocess 分支。

3. 最后 PP rank：
   self.sample(hidden_states, input_batch, grammar_output)
   内部先 apply_grammar_bitmask，再 Sampler 或 RejectionSampler。

4. pp_handler.broadcast(sampled_token_ids, num_sampled, num_rejected, input_batch)
   把本轮结果广播给非最后 PP rank。

5. PromptLogprobsWorker 计算 prompt logprobs。

6. _get_num_drafted_and_verified() 读取本轮 draft / verified 数量。

7. 构造 AsyncOutput，并立即开始 D2H 拷贝。

8. postprocess_sampled() 用 num_sampled / num_rejected 更新 Worker 侧状态。

9. speculator.propose() 生成下一轮 draft tokens。

10. draft_tokens_handler.set_draft_tokens() 缓存 draft，必要时异步拷回 CPU。

11. kv_connector.post_forward() 并返回 AsyncOutput。
```

---

## 15. draft proposer 在 sample 阶段的位置

### 15.1 为什么 sample 后还要生成 draft tokens

本轮 rejection sampler 得到真实输出后，系统希望下一轮继续 spec decode。

所以 sample 阶段末尾会调用 speculator：

```text
当前真实输出 tokens
  → speculator.propose()
  → draft tokens
  → DraftTokensHandler.set_draft_tokens()
  → EngineCore / Scheduler 取走
  → 下一轮 scheduled_spec_decode_tokens
```

### 15.2 speculator.propose 的调用

`sample_tokens()` 中：

```python
draft_tokens = self.speculator.propose(
    input_batch,
    attn_metadata,
    slot_mappings_by_layer,
    spec_hidden_states,
    aux_hidden_states,
    num_sampled,
    num_rejected,
    self.req_states.last_sampled_tokens,
    self.req_states.next_prefill_tokens,
    self.sampler.sampling_states.draft_temperature.gpu,
    self.sampler.sampling_states.seeds.gpu,
    num_speculative_tokens=num_spec_tokens,
    dp_sync_state=dp_sync_state,
    mm_inputs=mm_inputs,
)
```

`speculator` 是 `BaseSpeculator` 的实例。普通 draft model 走 `DraftModelSpeculator`，它负责：

```text
draft forward
draft logits cache
draft 采样（gumbel_sample 或 greedy_argmax）
acceptance estimator 的 confidence 预测
```

### 15.3 draft 数量可以先截断

如果本轮只调度了 `num_spec_tokens` 个 draft 槽位：

```python
if num_spec_tokens < self.num_speculative_steps:
    draft_tokens[:, num_spec_tokens:] = -1
```

多余位置用 `-1` 标记，下一轮不会把它们当成真 draft。

### 15.4 adaptive verification 会记录 confidence

如果启用了 adaptive verification：

```python
self.adaptive_verification.record_confidences(
    self.speculator.draft_token_confidence_probs, input_batch
)
```

`OnlineAcceptanceEstimator` 根据 draft logits 预测每个位置的接受概率，`AdaptiveVerificationManager` 据此在后续 step 选择要验证多少 draft，从而控制 target forward 的 batch 大小。

### 15.5 draft 缓存与异步回传

`draft_tokens_handler.set_draft_tokens(input_batch, draft_tokens)`：

```text
batch 中没有 structured output request：
  只记录 draft 宽度，不拷贝 token ids。
batch 中有 structured output request：
  异步把 draft token ids 拷回 CPU，供 Scheduler 做 grammar trim。
```

`get_draft_tokens()` 会按 `has_structured_output_spec_decode` 过滤请求；没有保留 token ids 的请求用 `-1` 占位。

---

## 16. DraftTokenIds 如何回到 Scheduler

### 16.1 DraftTokenIds 结构

`DraftTokenIds` 定义在 `vllm/v1/outputs.py`：

```text
req_ids: list[str]
draft_token_ids: list[list[int]]
```

### 16.2 EngineCore.post_step 回收 draft tokens

非 async scheduling 下：

```python
if self.check_for_draft_tokens and not self.async_scheduling and model_executed:
    draft_token_ids = self.model_executor.take_draft_token_ids()
    if draft_token_ids is not None:
        self.scheduler.update_draft_token_ids(draft_token_ids)
```

async scheduling 下，scheduler 的 placeholder 已经就位，draft token ids 由 worker 在进程内写回，不需要 EngineCore 在这里同步。

### 16.3 Scheduler 写回 request.spec_token_ids

`Scheduler.update_draft_token_ids()` 会遍历 `DraftTokenIds` 并写入：

```python
request.spec_token_ids = self.structured_output_manager.trim_spec_tokens(
    request, spec_token_ids
)
```

这就是下一轮 spec decode 的来源。

### 16.4 prefill chunk 不使用 draft tokens

如果 request 仍是 prefill chunk：

```python
if request.is_prefill_chunk:
    request.spec_token_ids = []
    continue
```

原因是：

```text
chunked prefill 不是稳定的 decode 推进点，不能直接把 draft tokens 当下一轮输出后缀。
```

---

## 17. Scheduler.update_from_output 如何回收 spec decode 结果

### 17.1 ModelRunnerOutput 中 sampled_token_ids 已经截断

`sample_tokens()` 构造的 `ModelRunnerOutput` 中，`sampled_token_ids` 由 `AsyncOutput.get_output()` 用 `num_sampled` 截断，因此每个 request 的长度就是本轮真实输出 token 数。

spec decode 下它包含：

```text
accepted draft tokens + recovered token
或
accepted draft tokens + bonus token
```

### 17.2 update_from_output 取出本 request 的生成 tokens

Scheduler 中：

```python
generated_token_ids = (
    sampled_token_ids[req_index] if sampled_token_ids else []
)
```

### 17.3 计算 accepted / rejected 数

如果本轮有 scheduled spec tokens，且（有生成 token 或本轮不采样）：

```python
num_sampled = self.num_sampled_tokens_per_step
num_accepted = max(len(generated_token_ids) - num_sampled, 0)
num_rejected = len(scheduled_spec_token_ids) - num_accepted
```

`num_sampled_tokens_per_step` 对普通自回归模型是 1，对 pooling / diffusion 是 0。

draft / verified 数量优先取 worker 上报：

```python
if num_drafted_tokens_per_req is not None:
    num_draft_tokens = num_drafted_tokens_per_req[req_index]
    num_verified = num_verified_tokens_per_req[req_index]
else:
    num_draft_tokens = num_verified = len(scheduled_spec_token_ids)
```

worker 端 `_get_num_drafted_and_verified()` 的定义是：

```text
num_drafted = (req_states.draft_tokens != -1).sum(-1)
num_in_forward = cu_num_logits.diff() - num_bonus_tokens
num_verified = min(num_in_forward, num_drafted)
```

所以：

```text
len(generated_token_ids) = accepted_draft_count + 1
num_accepted = len(generated_token_ids) - 1
num_rejected = scheduled_spec_count - num_accepted
```

如果全部 draft 接受：

```text
generated_token_ids = draft_1 ... draft_N bonus
num_accepted = N
num_rejected = 0
```

如果第 k 个 draft 被拒绝：

```text
generated_token_ids = draft_1 ... draft_{k-1} recovered
num_accepted = k - 1
num_rejected = N - (k - 1)
```

### 17.4 回滚 num_computed_tokens

如果有 rejected tokens：

```python
request.num_computed_tokens -= num_rejected
```

原因是：

```text
target model forward 已经计算了所有 scheduled draft tokens 的 KV / hidden 状态；
但被拒绝的 draft tokens 不应该成为 request 的真实历史；
因此 Scheduler 需要把 computed token count 回退。
```

这一步是 spec decode 状态正确性的关键。

### 17.5 async placeholders 也要回滚

async scheduling 下还有：

```python
request.num_output_placeholders -= num_rejected
```

原因是：

```text
async scheduling 中 output placeholders 也包含 scheduled spec tokens，
rejected tokens 不能继续 placeholder。
```

两个回滚都做了下界保护，并且 stale output 不会触发回滚。

### 17.6 append 真实输出 tokens

随后 Scheduler 调用：

```python
new_token_ids, stopped = self._update_request_with_output(
    request, new_token_ids, is_stale=output_is_stale
)
```

只有 `new_token_ids` 中的 tokens 会真正进入 request 输出状态。

这就是为什么：

```text
draft token 只有被 RejectionSampler 输出后，才真正成为 request.output_token_ids。
```

随后 `structured_output_manager.accept_tokens(request, new_token_ids)` 推进 grammar；如果 grammar 拒绝，请求以 `FINISHED_ERROR` 结束且不可恢复。

---

## 18. spec decode stats 如何计算

Scheduler 在回收输出时会调用：

```python
self.make_spec_decoding_stats(
    spec_decoding_stats,
    num_draft_tokens=num_draft_tokens,
    num_accepted_tokens=num_accepted,
    num_verified_tokens=num_verified,
)
```

`SpecDecodingStats` 记录：

```text
num_spec_tokens
num_drafts
num_draft_tokens
num_verified_tokens
num_accepted_tokens
num_accepted_tokens_per_pos
num_draft_tokens_per_pos
num_verified_tokens_per_pos
```

其中：

```text
num_drafts：有 draft 的请求次数；
num_draft_tokens：总 draft token 数；
num_verified_tokens：真正被 target 验证的 draft token 数；
num_accepted_tokens：被接受的 draft token 数；
num_accepted_tokens_per_pos：每个 draft 位置的接受次数。
```

日志里常见的 mean acceptance length 计算为：

```text
1 + num_accepted_tokens / num_drafts
```

这里的 `+1` 是约定包含 bonus token。

---

## 19. structured output / grammar 与 rejected tokens 的关系

### 19.1 draft 在进入 SchedulerOutput 时可能被 trim

`update_draft_token_ids()` 使用 `trim_spec_tokens()` 过滤 grammar-invalid 后缀，所以合法 draft 才会成为 `request.spec_token_ids`。

### 19.2 已调度的 spec slot 不再单独统计 invalid

`update_draft_token_ids_in_output()` 对无效 draft 只补 `-1`，不维护单独的 invalid 计数。这些槽位会被 rejection kernel 拒绝，并在统计里体现为被拒绝的 draft。

### 19.3 target sampling 仍由 grammar bitmask 约束

即便 draft tokens 已经被 trim，target logits 采样仍会应用 grammar bitmask。

所以结构化输出对 spec decode 有双重约束：

```text
1. 提前 trim 下一轮 draft tokens；
2. 本轮 target sampling 前 mask logits。
```

---

## 20. 和普通 sampler 的关系

### 20.1 RejectionSampler 复用 Sampler.apply_sampling_params

RejectionSampler 不自己实现一套采样参数逻辑，而是直接调用：

```text
Sampler.apply_sampling_params()
```

因此：

```text
temperature / min_p / top-k / top-p / allowed token ids / logit_bias
penalties / bad words / thinking budget / logits processors
```

对 target logits 的验证和 recovered / bonus token 全部生效。

### 20.2 bonus token 不是单独再走一遍 Sampler

bonus token 由 `_resample_kernel` 在 `num_sampled` 的最后一个位置直接采样，和 recovered token 共用同一套 residual 采样逻辑。它不是“另外调用一次 `Sampler.__call__`”。

### 20.3 为什么 spec decode 不直接复用 Sampler.__call__

普通 Sampler 的输入输出模型是：

```text
每个 request 一个 logits row → 一个 sampled token
```

而 spec decode 需要：

```text
多个 target logits rows；
draft token ids；
draft logits / probabilities；
accept / reject 过程；
residual distribution；
bonus token；
可变长度输出。
```

所以必须有 RejectionSampler 这一层。

---

## 21. PP / async scheduling 下的特殊点

### 21.1 PP 下 sample 通常在 last rank

Pipeline parallel 下非 last rank 只传递 intermediate tensors。

最后 rank 采样后，通过：

```python
self.pp_handler.broadcast(
    sampler_output.sampled_token_ids,
    num_sampled,
    num_rejected,
    input_batch,
)
```

把 sampled tokens、num_sampled、num_rejected 广播给其他 PP rank，能处理 spec decode 的多 token 情况。

非 last rank 在 `sample_tokens()` 中调用：

```python
all_decode_next = self.pp_handler.receive(
    input_batch, recv_drafts=num_spec_tokens > 0
)
```

并乐观地推进 `num_computed_tokens`，后续由 `update_requests` 按 rejection 修正。

### 21.2 async scheduling 下 token 可以先留在 GPU

`AsyncOutput` 用独立 copy stream 做 D2H，`get_output()` 时才同步 copy event。采样和下一轮 drafter 可以在拷贝完成前继续执行。

### 21.3 spec decode 下 draft token 也要同步状态

draft tokens 通过 `req_states.draft_tokens` 和 `DraftTokensHandler` 管理。structured output 场景下，`has_structured_output_spec_decode` 会让 worker 把 draft token ids 异步拷回 CPU，供 `update_draft_token_ids_in_output()` 使用。

### 21.4 adaptive verification 会改变 batch 布局

启用 adaptive verification 时，`AdaptiveVerificationManager` 会在 device 上压缩验证请求数量，并重新计算 `cu_num_logits` / `query_start_loc`。因此 `num_sampled` / `num_rejected` 对应的是压缩后的 batch，而不是 scheduler 最初调度的全部 draft。

---

## 22. 当前 GPU ModelRunner 路径的结构

当前源码里采样相关的实现集中在：

```text
vllm/v1/worker/gpu/model_runner.py
vllm/v1/worker/gpu/input_batch.py
vllm/v1/worker/gpu/sample/
vllm/v1/worker/gpu/spec_decode/
```

采样、验证、draft 提出都在同一个 GPU package 内完成：

```text
ModelRunner.sample() 负责分流；
Sampler 负责普通采样；
RejectionSampler 负责 draft 验证与 recovered / bonus 采样；
speculator 负责下一轮 draft 提出。
```

核心语义一致：

```text
draft tokens + target logits
  → rejection sampling
  → sampled / num_sampled / num_rejected
  → output / scheduler state update
```

差异主要在：

```text
- 新路径把 input batch / sampler / rejection sampler 拆成更细的 GPU package；
- 新路径的 rejection sampler 返回 num_sampled / num_rejected 等 GPU 侧辅助信息；
- 新路径不再用 -1 作为输出 placeholder，而是用 num_sampled 描述有效长度。
```

---

## 23. 一个完整例子

假设某个 request 当前输出为：

```text
真实历史：A
```

上一轮 speculator 生成：

```text
spec_token_ids = [d1, d2, d3]
```

### 23.1 Scheduler 本轮调度

```text
num_tokens_with_spec = len(A) + 3
num_new_tokens = 4  # d1 d2 d3 + bonus 位置
scheduled_spec_decode_tokens[req] = [d1, d2, d3]
```

### 23.2 ModelRunner 准备 batch

```text
num_draft_tokens = 3
num_bonus_tokens = 1
每 req logits 行数 = 4
输入 token 行 = [A, d1, d2, d3]
logits 行依次预测 = [d1, d2, d3, bonus]
cu_num_logits = [0, 4, ...]
```

### 23.3 RejectionSampler 情况 A：全部接受

```text
d1 accepted
d2 accepted
d3 accepted
bonus = b

output = [d1, d2, d3, b]
num_sampled = 4
num_accepted = 4 - 1 = 3
num_rejected = 3 - 3 = 0
```

Scheduler 不回滚 computed tokens。

### 23.4 RejectionSampler 情况 B：d2 被拒绝

```text
d1 accepted
d2 rejected
recovered = r

output = [d1, r]
num_sampled = 2
num_accepted = 2 - 1 = 1
num_rejected = 3 - 1 = 2
```

Scheduler 会：

```text
request.num_computed_tokens -= 2
request.num_output_placeholders -= 2（async 下）
append [d1, r]
```

也就是说：

```text
d2 / d3 对应的 speculative 计算不会成为真实历史。
```

---

## 24. 容易混淆的点

### 24.1 draft token 是不是最终一定输出？

不是。

```text
draft token 只有被 rejection sampler 接受后，才会进入 ModelRunnerOutput.sampled_token_ids。
```

### 24.2 target model 是否只算一个 logits？

不是。

spec decode 下每个 request 通常要取：

```text
num_draft_tokens + num_bonus_tokens
```

行 logits：第一行是上一个已提交 token，最后一行是 bonus logits。

### 24.3 bonus token 是 draft model 产生的吗？

不是。

```text
bonus token 来自 target model 最后一个 draft 行的 logits，由 residual 采样 kernel 采样。
```

### 24.4 recovered token 和 bonus token 是一回事吗？

不是。

```text
recovered token：某个 draft 被拒绝后，从修正分布采样，用来替代被拒绝位置。
bonus token：所有 draft 都接受时，从 target logits 多采一个 token。
```

### 24.5 rejected token 的 KV 状态会保留吗？

逻辑上不会。

target forward 可能已经计算过这些 draft token，但 Scheduler 会通过：

```text
num_computed_tokens -= num_rejected
```

让后续调度从真实接受的位置继续。

### 24.6 sampled_token_ids 为什么是 list[list[int]]？

因为 spec decode 下每个 request 一轮可能输出不同数量的 tokens。

```text
普通 decode：通常每行 1 个 token。
spec decode：每行 1 到 num_draft+1 个 token。
```

具体长度由 `num_sampled` 决定。

### 24.7 grammar 是否只影响 bonus token？

不是。

```text
grammar 会 trim draft tokens，也会在 target sampling 前 mask logits。
```

### 24.8 没有 draft logits 是否还能走 rejection sampler？

可以。

`draft_logits` 可以为 None；这时无法做 draft 概率修正，接受判定会退化为只基于 target 概率的检验（或 synthetic 模式的配置接受率）。

### 24.9 spec decode 是否一定比普通 decode 多输出 token？

不一定。

如果第一个 draft 就被拒绝，本轮只输出一个 recovered token，和普通 decode 输出数量相同，但多做了 draft 验证计算。

### 24.10 accepted token 数是不是等于输出 token 数？

不是。

常规情况下：

```text
输出 token 数 = accepted draft 数 + 1
```

最后的 `+1` 是 recovered token 或 bonus token。

---

## 25. 最终可以记成一张表

| 阶段 | 关键函数 / 类 | 核心产物 | 作用 |
|---|---|---|---|
| 保存 draft | `Request.spec_token_ids` | draft token ids | 暂存下一轮要验证的 tokens |
| 调度 draft | `Scheduler.schedule()` | `scheduled_spec_decode_tokens` | 把 request 上的 draft tokens 放进本轮 SchedulerOutput |
| 准备 batch | `ModelRunner` + `InputBatch` | `num_draft_tokens_per_req`、`cu_num_logits` | 计算每个 request 的 draft / bonus logits 行 |
| target forward | `ModelRunner.execute_model()` | target logits | 为 draft 验证和 bonus 采样提供 logits |
| 采样分流 | `ModelRunner.sample()` | `SamplerOutput` | 普通采样走 Sampler，spec decode 走 RejectionSampler |
| 接受 / 拒绝 | `rejection_sample()` | `[num_reqs, num_speculative_steps + 1]` token matrix | 输出 accepted / recovered / bonus tokens |
| 有效长度 | `SamplerOutput.num_sampled` / `num_rejected` | 每 request 有效 token 数 | 指导状态更新和输出截断 |
| 输出转换 | `AsyncOutput.get_output()` | `list[list[int]]`、`LogprobsTensors` | 按 `num_sampled` 截断，转成 ModelRunnerOutput 可用结构 |
| 状态回收 | `Scheduler.update_from_output()` | accepted / rejected count | 回滚 rejected tokens，append 真实输出 |
| 新 draft 回写 | `take_draft_token_ids()` + `update_draft_token_ids()` | 下一轮 `request.spec_token_ids` | 让下一轮继续 spec decode |
| 指标 | `SpecDecodingStats` | acceptance stats | 统计 draft / verified / accepted / per-position acceptance |

---

## 26. 总结

Spec decode 影响采样和输出的完整链路是：

```text
上一轮真实输出
  → speculator 生成 draft tokens
  → Scheduler 保存到 request.spec_token_ids
  → 下一轮 schedule 把 draft tokens 放进 scheduled_spec_decode_tokens
  → ModelRunner 构造 InputBatch（draft / bonus logits 行）
  → target model 一次 forward 产生 draft 验证 logits + bonus logits
  → RejectionSampler 接受 / 拒绝 draft
  → 产出 accepted + recovered 或 accepted + bonus
  → num_sampled 截断输出并整理 logprobs
  → ModelRunnerOutput 返回可变长度 sampled_token_ids
  → Scheduler 回滚 rejected tokens 的 computed state
  → append 真实输出并统计 acceptance
```

如果只记住三句话：

```text
1. draft token 只是候选，只有被 target model 的 rejection sampler 接受后才是输出。
2. spec decode 下每个 request 的 logits 行是 [bonus, draft_1, ..., draft_N]，共 num_draft+1 行。
3. Scheduler 必须根据 rejected token 数回滚 num_computed_tokens，否则被拒绝的 draft KV / 状态会污染后续解码。
```

最终一句话：

```text
Spec decode 把采样从“直接从 target logits 选 token”变成“用 target logits 批量验证 draft，并把 accepted / recovered / bonus 结果回收到 Scheduler 状态机”的过程。
```
