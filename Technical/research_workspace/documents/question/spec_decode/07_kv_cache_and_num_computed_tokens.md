# 07. Spec decode 如何影响 KV cache 和 num_computed_tokens？

源码位置：

- `vllm/v1/core/sched/scheduler.py`
- `vllm/v1/core/sched/async_scheduler.py`
- `vllm/v1/core/kv_cache_manager.py`
- `vllm/v1/request.py`
- `vllm/config/vllm.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/input_batch.py`
- `vllm/v1/worker/gpu/block_table.py`
- `vllm/v1/worker/gpu/states.py`
- `vllm/v1/worker/gpu/model_states/mamba_hybrid.py`

本问题关注：speculative decoding 中，draft tokens 被 target model 验证前后，`Request.num_computed_tokens`、`Request.output_token_ids`、KV cache block 分配、slot mapping、prefix cache、external KV connector、Mamba / hybrid state 如何保持一致；为什么 vLLM 会先“乐观推进”计算进度，再在 rejected tokens 出现时回滚；以及为什么 KV cache 只缓存 finalized tokens，而不是缓存所有被猜过的 draft tokens。

---

## 0. 梳理规划

参考 `executor_worker_model_runner` 目录文档风格，本篇按“先定状态一致性问题，再走 Scheduler / KVCacheManager / ModelRunner 三层链路，最后总结边界和例子”的方式梳理。

要回答的问题分成 12 组：

```text
1. Spec decode 为什么会让 KV cache 和 num_computed_tokens 变复杂？
2. Scheduler 侧的 num_tokens / num_tokens_with_spec / num_computed_tokens 分别表示什么？
3. num_lookahead_tokens 如何影响 KV block 分配？
4. KVCacheManager.allocate_slots() 如何处理 new + lookahead？
5. 为什么只 cache finalized tokens，而不 cache unverified draft tokens？
6. Scheduler 为什么在 _update_after_schedule() 先乐观推进 num_computed_tokens？
7. update_from_output() 如何根据 accepted / rejected 回滚 num_computed_tokens？
8. Worker / ModelRunner 如何用 num_computed_tokens 构造 positions / seq_lens / slot_mapping？
9. async spec decode 如何在 GPU 侧修正 num_computed_tokens？
10. Mamba / hybrid 模型为什么还要维护 num_accepted_tokens？
11. preemption、deferred free、external KV invalid blocks 和 spec decode 如何交互？
12. 哪些状态是真实输出，哪些只是验证过程中的临时状态？
```

阅读顺序建议：

```text
03_scheduler_spec_decode_flow.md
  → 05_model_runner_spec_forward.md
  → 06_rejection_sampler_flow.md
  → 07_kv_cache_and_num_computed_tokens.md
  → 09_output_recovery_and_scheduler_update.md
```

本篇重点讲 KV cache 和计算进度的一致性，不重复展开 draft 的 logits 行布局和 `RejectionSampler` 的内部算法。

---

## 1. 一句话回答

Spec decode 对 KV cache 和 `num_computed_tokens` 的核心影响是：

```text
Scheduler 会把 draft tokens 当成本轮要计算的 token 调度出去，
KVCacheManager 会为它们分配可写 slot，
ModelRunner 会让 target model forward 写入对应 KV，
但只有被 target model 接受的 tokens 才能推进 request 的真实输出和可缓存前缀。
```

因此 vLLM 采用两阶段状态管理：

```text
1. schedule 阶段：乐观推进
   request.num_computed_tokens += num_scheduled_tokens

2. update 阶段：拒绝回滚
   request.num_computed_tokens -= num_rejected
```

同时，KV cache manager 在缓存 blocks 时会明确避免缓存未验证的 draft tokens：

```text
new tokens 可以包含 unverified draft tokens；
但 cache_blocks() 只提交 request.num_tokens 范围内的 finalized tokens。
```

最小心智模型：

```text
spec decode 可以临时“计算”draft tokens，
但只有 accepted tokens 才能成为真实上下文进度。
```

---

## 2. 状态一致性到底要保证什么

spec decode 下至少有 6 个状态必须一致：

```text
Request.output_token_ids
  已被 target model / rejection sampler 正式接受的输出 token。

Request.spec_token_ids
  drafter 猜出的、等待下一轮验证的候选 token。

Request.num_computed_tokens
  Scheduler 认为请求已经计算到的位置，可能经过乐观推进和回滚。

Request.num_in_flight_tokens
  已调度但输出尚未回收的 token 数，用来判断哪些进度还“在途”。

KV cache blocks / slots
  target forward 实际写入过的 KV 物理空间。

InputBatch / RequestState 的 num_computed_tokens
  Worker 侧本轮 forward 使用的 token 位置和 KV slot 映射来源。
```

如果这几个状态不一致，会出现：

```text
1. rejected draft token 被当成正式上下文；
2. 下一轮 positions 偏移，导致 logits 对不上；
3. KV cache 中无效 token 被 prefix cache 复用；
4. Mamba / hybrid recurrent state 用了错误的 accepted token 数；
5. external KV / encoder cache 过早释放或错误 recompute。
```

所以 spec decode 的难点不是“一次输出多个 token”，而是：

```text
猜过、算过、接受过、缓存过，这四个概念必须分清。
```

---

## 3. Request 侧三个长度概念

`Request` 中的关键字段在 `vllm/v1/request.py` 的 `Request.__init__` 中：

```python
self.num_output_placeholders = 0
self.num_output_placeholder_steps = 0
self.num_in_flight_tokens = 0
self.spec_token_ids: list[int] = []
self.num_computed_tokens = 0
```

三个属性：

```python
@property
def num_tokens(self) -> int:
    return len(self._all_token_ids)

@property
def num_tokens_with_spec(self) -> int:
    return len(self._all_token_ids) + len(self.spec_token_ids)

@property
def num_output_tokens(self) -> int:
    return len(self._output_token_ids)
```

含义：

| 字段 | 含义 | 是否包含 draft tokens |
|---|---|---|
| `num_tokens` | prompt + accepted output | 不包含 |
| `num_tokens_with_spec` | prompt + accepted output + pending draft | 包含 |
| `num_computed_tokens` | Scheduler/Worker 认为已经计算到的位置 | schedule 后可能临时包含 |
| `num_in_flight_tokens` | 已调度、输出尚未回收的 token 数 | 可包含 |
| `num_output_placeholders` | async scheduling 下为在途输出预留的位置 | 可包含 |

重要边界：

```text
num_tokens 是真实 token 边界；
num_tokens_with_spec 是调度候选边界；
num_computed_tokens 是计算进度边界；
num_in_flight_tokens 是“已派出但还没对账”的进度差。
```

spec decode 的核心就是让这几个边界在不同阶段有不同含义，但最终收敛到一致状态。

---

## 4. Scheduler 的统一 token 模型

`Scheduler.schedule()` 的注释明确说明：

```text
There's no "decoding phase" nor "prefill phase" in the scheduler.
Each request just has the num_computed_tokens and
num_tokens_with_spec. num_tokens_with_spec =
len(prompt_token_ids) + len(output_token_ids) + len(spec_token_ids).
At each step, the scheduler tries to assign tokens to the requests
so that each request's num_computed_tokens can catch up its
num_tokens_with_spec.
```

这意味着 Scheduler 不单独建一个“spec decode 阶段”。

它只计算：

```python
num_new_tokens = (
    request.num_tokens_with_spec
    + request.num_output_placeholders
    - request.num_computed_tokens
)
```

普通 decode 下：

```text
num_tokens_with_spec == num_tokens
num_new_tokens 通常是 1
```

spec decode 下：

```text
num_tokens_with_spec = num_tokens + len(spec_token_ids)
num_new_tokens 可能覆盖多个 draft verification tokens
```

注意 `schedule()` 里还有一个 spec 专属的预算项：

```python
spec = self.vllm_config.speculative_config
draft_slots = spec.max_num_new_slots_for_drafting if spec is not None else 0
...
input_budget -= num_new_tokens + draft_slots
```

它保证 autogressive draft model 这类需要额外一行输入的 drafter 也有输入预算，而不是只被 token budget 约束。

---

## 5. max_model_len 为什么要特别限制 spec decode

计算 `num_new_tokens` 后，会限制最大长度：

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

原因：

```text
spec decode 一轮会验证 K 个 draft tokens，
如果 K 个都接受，还可能额外采样 bonus token；
因此必须提前给 num_sampled_tokens_per_step 留空间，
避免 positions 超过 max_model_len。
```

`num_sampled_tokens_per_step` 在 `Scheduler.__init__` 中确定：

```python
self.num_sampled_tokens_per_step = (
    0
    if (
        vllm_config.model_config.runner_type == "pooling"
        or vllm_config.model_config.is_diffusion
    )
    else 1
)
```

也就是说，只有真正会额外采样一个 token 的模型才预留 1 个位置；diffusion / pooling 不预留。

接近最大长度时，Scheduler 还会通过 `SchedulerOutput.num_spec_tokens_to_schedule` / `skip_drafts` 减少或跳过本轮 draft，而不是继续消费旧 draft。

---

## 6. num_lookahead_tokens：为 spec decode 预留 KV slot

Scheduler 初始化时直接读 `VllmConfig` 的派生属性，不按 method 手写分支：

```python
self.num_spec_tokens = vllm_config.num_scheduled_spec_tokens
self.num_lookahead_tokens = vllm_config.num_lookahead_tokens
...
self.can_skip_drafts = self.num_lookahead_tokens > 0
```

`vllm/config/vllm.py` 中：

```python
@property
def num_scheduled_spec_tokens(self) -> int:
    """Draft tokens the speculator requests and the target can verify."""
    speculative_config = self.speculative_config
    if speculative_config is None:
        return self.num_speculative_tokens
    return min(
        self.num_spec_tokens_for_verification,
        speculative_config.speculator_config.num_scheduled_spec_tokens,
    )

@property
def num_lookahead_tokens(self) -> int:
    speculative_config = self.speculative_config
    if speculative_config is None:
        return 0
    return speculative_config.speculator_config.num_lookahead_tokens
```

各 speculator 的 `num_lookahead_tokens` 由自己的 `SpeculatorConfig` 决定（基类返回 0）：

| speculator | num_lookahead_tokens |
|---|---|
| EAGLE / EAGLE3 / MTP | `num_speculative_tokens` |
| draft_model（standalone AR） | `num_speculative_tokens` |
| DFlash | `num_query_tokens`，且 `num_scheduled_spec_tokens == 0` 时返回 0 |
| DFly | `num_speculative_tokens + 1` |
| ngram / suffix / extract_hidden_states 等 | 0 |

调度时传给 KVCacheManager：

```python
new_blocks = self.kv_cache_manager.allocate_slots(
    request,
    num_new_tokens,
    num_new_computed_tokens=num_new_local_computed_tokens,
    new_computed_blocks=new_computed_blocks,
    num_lookahead_tokens=effective_lookahead_tokens,
    num_external_computed_tokens=num_external_computed_tokens,
    ...
)
```

含义：

```text
num_new_tokens：本轮 target model 真正要计算的 token 数；
num_lookahead_tokens：为了 spec proposer / draft verification 额外预留的未来 slots。
```

注意 `effective_lookahead_tokens`：async KV load 时会被压成 0，避免为一个尚未落地 KV 的请求同时预留 lookahead。

这说明 spec decode 不只影响 sampler，也会影响 KV cache admission。

---

## 7. KVCacheManager.allocate_slots 的 block layout

`allocate_slots()` 的参数中：

```python
num_lookahead_tokens: int = 0
```

注释说明：

```text
The number of speculative tokens to allocate.
This is used by spec decode proposers with kv-cache
such as eagle.
```

函数里的 block layout 注释非常关键：

```text
----------------------------------------------------------------------
| < comp > | < new_comp > | < ext_comp >  | < new >  | < lookahead > |
----------------------------------------------------------------------
                                          |   < to be computed >     |
----------------------------------------------------------------------
                          |            < to be allocated >           |
```

其中：

```text
comp：request.num_computed_tokens
new_comp：prefix cache 新命中的 token
ext_comp：external KV connector 命中的 token
new：本轮要计算的 token，包含未验证 draft tokens
lookahead：spec decode 额外预留 token
```

注释明确说：

```text
new = num_new_tokens, including unverified draft tokens
```

这句话是本篇核心之一。

---

## 8. KV allocation 中 “要分配” 和 “可缓存” 是两回事

`allocate_slots()` 先计算要有多少 token 需要 slot：

```python
num_tokens_main_model = total_computed_tokens + num_new_tokens
num_tokens_need_slot = min(
    num_tokens_main_model + num_lookahead_tokens, self.max_model_len
)
```

然后基于 `num_tokens_need_slot` 计算要分配多少 blocks：

```python
num_blocks_to_allocate = self.coordinator.get_num_blocks_to_allocate(
    request_id=request.request_id,
    num_tokens=num_tokens_need_slot,
    new_computed_blocks=new_computed_block_list,
    num_encoder_tokens=num_encoder_tokens,
    total_computed_tokens=num_local_computed_tokens
    + num_external_computed_tokens,
    num_local_computed_tokens=num_local_computed_tokens,
    num_tokens_main_model=num_tokens_main_model,
    ...
)
```

最后真正分配：

```python
new_blocks = self.coordinator.allocate_new_blocks(
    request.request_id,
    num_tokens_need_slot,
    num_tokens_main_model,
    num_encoder_tokens,
)
```

这里的区别：

```text
num_tokens_need_slot：需要物理 slot 的范围，包含 lookahead；
num_tokens_main_model：target model 本轮实际会计算到的范围，不含 lookahead；
num_tokens_to_cache：可以提交到 prefix cache 的 finalized 范围。
```

还有一个 spec decode 相关的细节：`remove_skipped_blocks()` 用的不是乐观的 `num_computed_tokens`，而是：

```python
self.coordinator.remove_skipped_blocks(
    request.request_id,
    max(0, total_computed_tokens - request.num_in_flight_tokens),
    num_prompt_tokens=request.num_prompt_tokens,
)
```

原因写在注释里：in-flight steps 的 attention window 仍要读乐观边界下方的 blocks，而 rejected spec tokens 会让边界回退。

---

## 9. 为什么只 cache finalized tokens

`allocate_slots()` 的注释明确指出：

```text
NOTE: for new tokens which include both verified and unverified draft
tokens, we only cache the verified tokens (by capping the number at
request.num_tokens).
```

真正 cache 时：

```python
# NOTE(woosuk): We want to commit (cache) up to num_local_computed_tokens
# + num_external_computed_tokens + num_new_tokens, but must exclude
# "non-committable" tokens (e.g., draft tokens that could be rejected).
# Therefore, we cap the number at `request.num_tokens`, ensuring only
# "finalized" tokens are cached.
num_tokens_to_cache = min(
    total_computed_tokens + num_new_tokens,
    request.num_tokens,
)
self.coordinator.cache_blocks(request, num_tokens_to_cache)
```

这表示：

```text
即使 target model 已经 forward 过 draft token 的位置，
只要这些 draft tokens 还没有成为 request.num_tokens 的一部分，
就不会被当成 finalized prefix 缓存。
```

为什么？

```text
1. draft tokens 可能被 rejected；
2. rejected token 后面的 KV 不能作为未来请求的 prefix cache；
3. prefix cache 只能保存真实上下文前缀；
4. request.num_tokens 是 finalized token 边界。
```

一句话：

```text
KV slot 可以为 draft token 分配，KV cache 可以被 forward 写入，但 prefix cache 不能提交 unverified draft token。
```

---

## 10. schedule 后为什么先乐观推进 num_computed_tokens

Scheduler 构造 `SchedulerOutput` 后调用：

```python
self._update_after_schedule(scheduler_output)
```

核心逻辑：

```python
for req_id, num_scheduled_token in num_scheduled_tokens.items():
    request = self.requests[req_id]
    request.num_computed_tokens += num_scheduled_token
    request.num_in_flight_tokens += num_scheduled_token
    if self.defer_block_free:
        request.last_sched_seq = self.sched_step_seq
    request.is_prefill_chunk = request.num_computed_tokens < (
        request.num_tokens + request.num_output_placeholders
    )
    scheduler_output.has_structured_output_requests |= (
        request.use_structured_output and not request.is_prefill_chunk
    )
```

注释说明：

```text
1. The scheduler_output of the current step has to include the
   original number of scheduled tokens to determine input IDs.
2. Advance the number of computed tokens here allowing us to
   schedule the prefill request again immediately in the next
   scheduling step.
3. If some tokens (e.g. spec tokens) are rejected later, the number of
   computed tokens will be adjusted in update_from_output.
```

这叫“乐观推进”：

```text
schedule 阶段先假设本轮 scheduled tokens 都完成了；
update 阶段再根据 rejection sampler 结果修正。
```

为什么要这样做？

```text
1. SchedulerOutput 必须保留原始 num_scheduled_tokens，供 Worker 准备 input ids；
2. Scheduler 可能继续调度后续 batch，需要先推进进度；
3. async / PP / batch queue 下，schedule 和 update 可能交错；
4. rejected token 数只有 ModelRunner 采样后才知道。
```

async scheduling 下，`AsyncScheduler._update_after_schedule()` 还会追加输出占位：

```python
cur_num_spec_tokens = len(spec_decode_tokens.get(req_id, ()))
request.num_output_placeholders += (
    self.num_sampled_tokens_per_step + cur_num_spec_tokens
)
request.num_output_placeholder_steps += 1
# Add placeholders for the new draft/spec tokens.
# We will update the actual spec token ids in the worker process.
request.spec_token_ids = spec_token_placeholders
```

也就是说，乐观推进分两层：

```text
num_computed_tokens / num_in_flight_tokens：Scheduler 侧进度账本；
num_output_placeholders：async 下为“还没回来的输出”预留的长度。
```

---

## 11. update_from_output 如何回滚 rejected tokens

模型返回后，Scheduler 在 `update_from_output()` 中处理 spec decode。

先建 batch 顺序映射（Worker 的输出顺序跟随它的 batch，而不是 `num_scheduled_tokens` 的顺序）：

```python
req_indices = {
    req_id: i for i, req_id in enumerate(model_runner_output.req_ids)
}
```

先扣在途计数，并判断这条输出是否已经过期（抢占后回来的旧输出）：

```python
request.num_in_flight_tokens -= num_tokens_scheduled
if request.num_stale_output_tokens > 0:
    output_is_stale = True
    request.num_stale_output_tokens -= num_tokens_scheduled
```

然后取本轮输出与调度 draft：

```python
req_index = req_indices[req_id]
generated_token_ids = (
    sampled_token_ids[req_index] if sampled_token_ids else []
)

scheduled_spec_token_ids = (
    scheduler_output.scheduled_spec_decode_tokens.get(req_id)
)
```

如果本轮有 spec tokens：

```python
num_draft_tokens = num_drafted_tokens_per_req[req_index]
num_verified = num_verified_tokens_per_req[req_index]
num_sampled = self.num_sampled_tokens_per_step
num_accepted = max(len(generated_token_ids) - num_sampled, 0)
num_rejected = len(scheduled_spec_token_ids) - num_accepted
```

其中 `num_drafted_tokens_per_req` / `num_verified_tokens_per_req` 来自 `ModelRunnerOutput`；如果 runner 不上报（out-of-tree runner），Scheduler 退化成：

```python
num_draft_tokens = num_verified = len(scheduled_spec_token_ids)
```

然后回滚：

```python
if not output_is_stale:
    if request.num_computed_tokens > 0:
        request.num_computed_tokens -= num_rejected
    if request.num_output_placeholders > 0:
        request.num_output_placeholders -= num_rejected
```

注释说明了两点：

```text
Rejections roll back num_computed_tokens (and, under async
scheduling, num_output_placeholders, which covers the spec tokens).
A stale rejection count predates the preemption rollback and must not apply.
```

这就把乐观推进的计算进度修正为真实 accepted 进度。

---

## 12. accepted / rejected 数量为什么这样算

公式：

```text
num_accepted = max(len(generated_token_ids) - num_sampled, 0)
num_rejected = len(scheduled_spec_token_ids) - num_accepted
```

其中：

```text
num_sampled：正常采样 token 数，通常是 1（diffusion / pooling 为 0）；
generated_token_ids：RejectionSampler 最终返回的真实 tokens；
scheduled_spec_token_ids：本轮实际送去验证的 draft tokens。
```

为什么 `len(generated_token_ids)` 要减 `num_sampled`？

因为 spec decode 输出通常是：

```text
accepted draft token prefix + replacement/bonus token
```

最后那个 replacement / bonus token 是 target model 采样出来的，不属于“accepted draft token”。

例子：

```text
scheduled draft = [d1, d2, d3, d4]
generated = [d1, d2, x]
num_sampled = 1
num_accepted = 3 - 1 = 2
num_rejected = 4 - 2 = 2
```

这表示 d1/d2 接受，d3/d4 拒绝，x 是 target 采出的真实 token。

---

## 13. output_token_ids 如何落账

回滚 `num_computed_tokens` 后，Scheduler 继续把真实输出写入 request：

```python
new_token_ids = generated_token_ids
...
if new_token_ids:
    new_token_ids, stopped = self._update_request_with_output(
        request, new_token_ids, is_stale=output_is_stale
    )
```

`_update_request_with_output()` 中：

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

if not is_stale and request.num_output_placeholders > 0:
    # Resolve all returned tokens, including those trimmed at a stop.
    request.num_output_placeholders -= num_new_tokens
```

这说明：

```text
只有 generated_token_ids 才会进入 output_token_ids；
scheduled_spec_decode_tokens 本身不会直接进入 output_token_ids。
```

另外，`update_from_output()` 在输出落账后还会把已 finalized 的进度提交给 prefix cache：

```python
self.kv_cache_manager.cache_blocks(
    request,
    request.num_computed_tokens - request.num_in_flight_tokens,
)
```

减掉 `num_in_flight_tokens` 是为了不把尚未对账的进度提前当成可缓存前缀。

---

## 14. Worker 侧 RequestState 如何表达进度

Worker 侧的请求状态是 `RequestState`（`vllm/v1/worker/gpu/states.py`）：

```python
# Number of computed tokens.
self.num_computed_prefill_tokens = np.zeros(self.max_num_reqs, dtype=np.int32)
self.num_computed_tokens = StagedWriteTensor(
    self.max_num_reqs, dtype=torch.int32, device=device
)
# Optimistic CPU mirror of num_computed_tokens (upper bound on GPU value).
self.num_computed_tokens_np = np.zeros(self.max_num_reqs, dtype=np.int32)
...
self.total_len = StagedWriteTensor(...)
self.draft_tokens = torch.zeros(
    self.max_num_reqs,
    self.num_speculative_steps,
    dtype=torch.int64,
    device=device,
)
```

Worker 侧同样区分：

```text
all_token_ids / total_len：正式 token 与长度；
draft_tokens：本轮待验证的 draft tokens（-1 表示空槽）；
num_computed_tokens：GPU 上的进度基准；
num_computed_tokens_np：CPU 上的乐观上界；
num_computed_prefill_tokens：prefill 已算到的位置。
```

`total_len` 的注释直接给出了语义：

```text
total_len = prompt_len + output_len. It grows as the request progresses.
```

---

## 15. InputBatch 如何保存 spec tokens

V2 runner 不把 draft tokens 拷进 `InputBatch` 的 token 表，而是由 `combine_sampled_and_draft_tokens()` 在 GPU 上按 request 拼装本轮输入和 logits 行：

```python
logits_indices = combine_sampled_and_draft_tokens(
    self.input_buffers.input_ids,
    idx_mapping,
    self.req_states.last_sampled_tokens,
    query_start_loc,
    seq_lens,
    self.req_states.prefill_len.gpu,
    self.req_states.draft_tokens,
    cu_num_logits,
    total_num_logits,
    self.model_state.num_new_sampled_tokens_per_step,
)
```

每个请求的 logits 行数是：

```text
num_logits = num_draft_tokens_per_req + num_bonus_tokens
```

并且代码里有断言守住布局：

```python
# combine_sampled_and_draft_tokens places a request's logits rows
# at [query_end - num_logits, query_end). Fewer query rows than
# that would silently select the preceding request's hidden states.
assert (num_scheduled_tokens_np >= num_logits).all()
```

也就是说：

```text
spec tokens 只参与本轮 target forward 与 logits 行布局，
它们没有进入 all_token_ids 的真实边界。
```

---

## 16. ModelRunner 如何用 num_computed_tokens 生成 positions

`prepare_inputs()` 中先算 positions / seq_lens：

```python
prepare_pos_seq_lens(
    idx_mapping,
    query_start_loc,
    self.req_states.num_computed_tokens.gpu,
    self.input_buffers.positions,
    self.input_buffers.seq_lens,
)
```

它对应 `input_batch.py` 里的 `_prepare_pos_seq_lens_kernel`：以每个请求 slot 的 `num_computed_tokens` 为起点，按 query 内偏移写 positions，同时写 seq_lens。

这说明：

```text
num_computed_tokens 决定本轮 scheduled tokens 的起始 position。
```

如果 rejected tokens 没有回滚，下轮 positions 会从错误位置开始。

---

## 17. seq_lens 上界：forward 先按乐观长度构造 metadata

`prepare_inputs()` 中还用 CPU 乐观值构造 seq_lens 上界：

```python
# CPU upper bound on seq_lens; padded entries left at zero.
num_computed_tokens_np = self.req_states.num_computed_tokens_np[idx_mapping_np]
seq_lens_cpu_upper_bound_np = np.zeros(num_reqs_padded, dtype=np.int32)
np.add(
    num_computed_tokens_np,
    num_scheduled_tokens_upper_bound,
    out=seq_lens_cpu_upper_bound_np[:num_reqs],
)
seq_lens_cpu_upper_bound = torch.from_numpy(seq_lens_cpu_upper_bound_np)
```

它用于：

```text
1. attention metadata 的 seq_lens 上界；
2. padded / CUDA graph 场景下的 metadata 尺寸；
3. logits processor 看到的 seq_lens_upper_bound_np；
4. adaptive verification 裁剪 draft 后的行数校验。
```

这也是乐观推进在 Worker 侧的体现。

---

## 18. slot mapping：draft tokens 也会映射到 KV slots

`prepare_attn()` 中计算 slot mapping：

```python
slot_mappings = self.block_tables.compute_slot_mappings(
    input_batch.idx_mapping,
    ...,
    input_batch.positions,
)
```

随后 `execute_model()` 生成按层拆分的映射：

```python
slot_mappings_by_layer = build_slot_mappings_by_layer(
    slot_mappings, self.kv_cache_config
)
```

含义：

```text
本轮 target forward 会计算 draft verification tokens，
所以这些 draft tokens 也需要物理 KV slot。
```

但这不等于它们会被永久视为有效前缀：

```text
slot 可写 ≠ token finalized ≠ prefix cache committed。
```

---

## 19. GPU 侧 num_computed_tokens 修正

V2 runner 在 GPU 上完成进度修正。采样后 `postprocess_sampled()` 调用 `post_update()`，其 kernel 的核心是：

```python
computed_delta = query_len - num_rejected
if computed_delta != 0:
    num_computed = tl.load(num_computed_tokens_ptr + req_state_idx)
    tl.store(num_computed_tokens_ptr + req_state_idx, num_computed + computed_delta)
```

而 `num_rejected` 来自：

```python
num_rejected = num_logits - num_sampled
num_rejected = tl.where(is_chunked_prefilling, 0, num_rejected)
```

目的：

```text
不依赖 CPU 侧对账，直接在 GPU 上把“本轮 query 行数 - 被拒绝的 draft 数”
加到 num_computed_tokens，保证 positions / slot mapping 下一轮从正确位置开始。
```

只有非最后 PP rank 会在拿到广播结果后调用简化版：

```python
# Optimistically update num_computed_tokens for entire batch here.
# Will be adjusted for rejections if necessary in update_requests.
self.postprocess_num_computed_tokens(input_batch)
```

它对应 `post_update_num_computed_tokens()`，只按 `query_start_loc` 推进，不做 rejection 修正。

---

## 20. Worker 侧输出 token 落账与 stale 输出

`post_update()` 同时负责把本轮真实 token 写进 `all_token_ids`、推进 `total_len`、更新 `last_sampled_tokens`：

```python
total_len = tl.load(total_len_ptr + req_state_idx)
num_sampled = tl.load(num_sampled_ptr + req_id)
if num_sampled > 0:
    token_id = tl.load(
        sampled_tokens_ptr + req_id * sampled_tokens_stride + num_sampled - 1
    )
    tl.store(last_sampled_tokens_ptr + req_state_idx, token_id)
    tl.store(total_len_ptr + req_state_idx, total_len + num_sampled)
```

也就是说 Worker 侧写入的是：

```text
accepted draft prefix + recovered / bonus token
```

被拒绝的 draft 不会写入 token 历史。

抢占场景下，Scheduler 需要处理“已经派出去、但请求已被重置”的输出。`_preempt_request()` 中的做法是：

```python
request.drop_stale_output = drop_stale_output or (
    request.drop_stale_output and request.num_stale_output_tokens > 0
)
request.num_stale_output_tokens = request.num_in_flight_tokens
request.num_output_placeholders = 0
request.num_output_placeholder_steps = 0
```

注释解释了原因：

```text
Its tokens are still delivered on return (dropping them would perturb
spec-decode acceptance) but must not mutate the reset counters.
```

---

## 21. Mamba / hybrid 模型为什么需要 num_accepted_tokens

`MambaHybridModelState` 维护每个请求的 accepted token 数：

```python
self.num_accepted_tokens_gpu = torch.ones(
    self.max_num_reqs, dtype=torch.int32, device=self.device
)
```

`postprocess_state()` 用本轮真实采样数更新它：

```python
# Chunked prefill does not sample a token, so num_sampled can be 0.
# Mamba treats num_accepted_tokens=1 as the neutral non-spec value.
_scatter_num_accepted_kernel[(num_reqs,)](
    idx_mapping,
    num_sampled,
    self.num_accepted_tokens_gpu,
)
```

含义：

```text
对于某些 hybrid / linear attention / Mamba 模型，
不是所有 draft token 的 recurrent state 都能简单保留；
必须知道每个请求接受了几个 token，
下一轮才能把 state 移到正确位置。
```

`add_request()` 里还会显式重置这个计数：

```python
# Must reset the speculative acceptance count in this idx which could be stale.
self.num_accepted_tokens_gpu[req_index].fill_(1)
```

---

## 22. Mamba align 模式的 preprocess / postprocess

forward 前：

```python
preprocess_mamba_align_fused_kernel[grid](
    input_batch.idx_mapping,
    self._mamba_state_idx_gpu,
    num_computed_tokens,
    input_batch.query_start_loc,
    self.num_accepted_tokens_gpu,
    self._mamba_src_col_gpu,
    self._mamba_src_off_gpu,
    num_reqs,
    BLOCK_SIZE=block,
    MAMBA_BLOCK_SIZE=ctx.block_size,
)
```

注释说明这一步做什么：

```text
Copy from the worker's previous live column to its actual new column.
```

采样后：

```python
self._mamba_ctx.run_fused_postprocess_align(
    num_reqs,
    self.num_accepted_tokens_gpu,
    self._mamba_state_idx_gpu,
    num_computed_tokens,
    idx_mapping,
)
```

条件注释：

```text
Save the running state at a crossed block boundary when spec-decode
acceptance leaves the sequence non-block-aligned.
num_computed_tokens already holds the post-step advanced count.
```

这条链路说明：

```text
spec decode 的 accepted token 数会直接影响 Mamba state copy / align。
```

---

## 23. preemption 时为什么清空 spec tokens

如果 KV allocation 失败，Scheduler 可能 preempt 请求。

`_preempt_request()` 中：

```python
self._free_request_blocks(request)
self.encoder_cache_manager.free(request)
self._pending_encoder_input_ids.pop(request.request_id, None)
self._inflight_prefills.discard(request)
request.status = RequestStatus.PREEMPTED
request.num_computed_tokens = 0
if request.spec_token_ids:
    request.spec_token_ids = []
```

如果被抢占请求已经在本轮 scheduled_running_reqs 中，还要移除本轮 spec 输出：

```python
scheduled_spec_decode_tokens.pop(preempted_req_id, None)
```

原因：

```text
preempt 后 block / computed state 都要重新建立；
旧 spec tokens 基于旧上下文，不能继续验证；
否则可能把过期 draft token 写入新 KV 轨迹。
```

---

## 24. deferred block free：避免释放仍在写的 KV blocks

KV connector + overlapping batches 下可能启用 `defer_block_free`：

```python
multiple_inflight_batches = self.vllm_config.max_concurrent_batches > 1
if multiple_inflight_batches and (
    kv_transfer_config.is_kv_consumer or self.connector.has_unordered_loads
):
    self.defer_block_free = True
```

每个非空 step 会推进 fence：

```python
if self.defer_block_free and total_num_scheduled_tokens > 0:
    self.sched_step_seq += 1
```

schedule 后记录 request 的 in-flight step：

```python
if self.defer_block_free:
    request.last_sched_seq = self.sched_step_seq
```

update 时 drain：

```python
if self.defer_block_free and scheduler_output.total_num_scheduled_tokens > 0:
    self.processed_step_seq += 1
    self._drain_deferred_frees()
    self._drain_deferred_loads()
```

释放逻辑：

```python
def _request_blocks_can_be_freed(self, request: Request) -> bool:
    return not self.defer_block_free or (
        request.last_sched_seq <= self.processed_step_seq
    )

def _free_request_blocks(self, request: Request):
    if self._request_blocks_can_be_freed(request):
        self.kv_cache_manager.free(request)
        return
    blocks = self.kv_cache_manager.pop_blocks_for_free(request)
    if blocks:
        self.deferred_frees.append((self.sched_step_seq, blocks))
```

这和 spec decode 的关系：

```text
spec decode 一轮可能写入多个 token 的 KV，
async / overlapping batches 下，释放 blocks 前必须确认相关 GPU writes 已完成。
```

---

## 25. encoder cache free 为什么要考虑 placeholders

`_free_encoder_inputs()` 中有 spec decode 相关分支：

```python
elif (
    start_pos + num_tokens
    <= request.num_computed_tokens - request.num_output_placeholders
):
    # Processed, stored in the decoder KV cache, and past the
    # placeholder range with no pending rejection that could roll
    # back into it. The drafter only reads ahead of
    # num_computed_tokens, so it cannot reference this input either.
    self._free_encoder_input(request, input_id)
```

含义：

```text
因为 rejected draft tokens 会回滚 num_computed_tokens，
释放 encoder cache 时不能只看当前乐观 num_computed_tokens；
必须扣掉 output placeholders，确保即使回滚也不会回到 encoder input 范围。
```

这说明 spec decode 的拒绝回滚会影响 encoder cache 生命周期。

---

## 26. external KV invalid blocks：另一类 num_computed_tokens 回退

如果 KV connector 返回 invalid blocks：

```python
if kv_connector_output and kv_connector_output.invalid_block_ids:
    failed_kv_load_req_ids.update(
        self._handle_invalid_blocks(
            kv_connector_output.invalid_block_ids,
            num_scheduled_tokens,
        )
    )
```

`_update_requests_with_invalid_blocks()` 会把请求的 `num_computed_tokens` 截断到最长有效前缀：

```python
# Truncate the computed tokens at the first failed block
request.num_computed_tokens = idx * self.block_size
```

它还会统计需要 recompute 的 tokens，并收集要 evict 的 blocks。

另外，`_handle_failed_recving()` 对声明式失败（`failed_recving`）的做法更直接：

```python
if self.recompute_kv_load_failures:
    request.num_computed_tokens = 0
```

这不是 spec decode 专属逻辑，但和本篇主题一致：

```text
num_computed_tokens 是可回退的进度账本；
它可能因为 rejected draft tokens 回退，
也可能因为 external KV load failure 回退。
```

---

## 27. WAITING_FOR_REMOTE_KVS 恢复时的 computed tokens

异步 KV 接收完成后：

```python
load_failed = request.request_id in self.failed_recving_kv_req_ids
if load_failed:
    if request.num_computed_tokens:
        self.kv_cache_manager.cache_blocks(request, request.num_computed_tokens)
        ...
    else:
        self.kv_cache_manager.free(request)
else:
    self.kv_cache_manager.cache_blocks(request, request.num_computed_tokens)
```

之后还有 replay / 回退最后一个 token 的处理：

```python
num_replay_tokens = self._mark_prefix_replay(...)
if num_replay_tokens > 0:
    request.num_computed_tokens -= num_replay_tokens
elif request.num_computed_tokens == request.num_tokens:
    request.num_computed_tokens = request.num_tokens - 1
```

这里体现同一个原则：

```text
cache_blocks() 只能缓存当前确认可用的 computed prefix；
如果 full hit，为了采下一个 token，还要回退最后一个 token 重新计算 logits。
```

---

## 28. routed experts：由 auxiliary output connector 切分

routed experts 现在通过 auxiliary output connector 交付。`update_from_output()` 中：

```python
should_emit_output = bool(
    new_token_ids or pooler_output is not None or stopped
)
if self.aux_output_connector is not None and should_emit_output:
    routed_experts = self.aux_output_connector.take_output(
        request, model_runner_output.aux_output_connector_output
    )
```

`AuxOutputConnector.take_output()` 用 finalized token 边界定位本轮可返回的行：

```python
token_end = request.num_tokens - 1
local_end = token_end - request_output.token_start
...
return request_output.rows[:local_end]
```

因为 `request.num_tokens` 只包含 accepted tokens，rejected draft 天然不在返回范围内。这与 KV/进度语义一致：

```text
spec decode scheduled range 中，accepted tokens 在前，rejected tokens 在后；
aux 输出用 finalized token 边界截取，因此只返回真实输出的行。
```

---

## 29. 一个完整例子：4 个 draft tokens，接受 2 个

假设请求状态：

```text
num_tokens = 100
num_computed_tokens = 100
num_in_flight_tokens = 0
spec_token_ids = [d1, d2, d3, d4]
num_output_placeholders = 0
num_lookahead_tokens = 4（EAGLE 类 drafter）
```

### 29.1 schedule 阶段

```text
num_tokens_with_spec = 104
num_new_tokens = 104 - 100 = 4
```

KV allocation：

```text
num_tokens_main_model = 100 + 4 = 104
num_tokens_need_slot = 104 + lookahead
```

Scheduler 输出：

```text
num_scheduled_tokens[req] = 4
scheduled_spec_decode_tokens[req] = [d1,d2,d3,d4]
```

然后乐观推进：

```text
request.num_computed_tokens = 104
request.num_in_flight_tokens = 4
```

### 29.2 target forward 阶段

ModelRunner 使用 positions：

```text
positions = [100, 101, 102, 103]
```

slot mapping 为这 4 个 token 找到 KV slots。

target model forward 可能写入这 4 个位置的 KV。

### 29.3 rejection sampling 阶段

假设输出：

```text
generated_token_ids = [d1, d2, x]
```

表示：

```text
d1/d2 accepted；
d3/d4 rejected；
x 是 replacement / bonus token。
```

Scheduler 计算：

```text
num_draft_tokens = 4
num_sampled = 1
num_accepted = len([d1,d2,x]) - 1 = 2
num_rejected = 4 - 2 = 2
```

回滚：

```text
request.num_computed_tokens = 104 - 2 = 102
```

正式输出：

```text
output_token_ids append [d1, d2, x]
num_tokens 变为 103
```

注意这里 `num_computed_tokens = 102` 和 `num_tokens = 103` 看起来可能短暂不同，后续调度会继续让计算进度追上真实 token 边界。

---

## 30. 为什么 rejected token 的 KV 不直接删除

spec decode 下，target forward 可能已经把 rejected draft tokens 的 KV 写入了物理 slot。

但 vLLM 的关键不在于“立即擦掉每个 rejected slot”，而在于：

```text
1. request.num_computed_tokens 回滚到 accepted 前缀；
2. 未来 schedule / positions / slot mapping 从回滚后的边界继续；
3. cache_blocks() 不提交 unverified draft tokens；
4. 后续有效 token 会覆盖或重新使用对应位置；
5. 新分配 blocks 如有需要会 zero，避免脏数据影响。
```

因此 rejected KV 的处理更像：

```text
逻辑上从请求进度中剔除，
物理上由后续 slot reuse / block lifecycle 管理。
```

这避免了每次 rejection 都做昂贵的精细 KV 删除。

---

## 31. new_block_ids_to_zero：新 block 防脏数据

Scheduler 会把新分配且需要清零的 block ids 放入：

```text
SchedulerOutput.new_block_ids_to_zero
```

Worker 侧 `update_requests()` 中：

```python
# Zero GPU memory for freshly allocated cache blocks to prevent
# stale NaN/data from corrupting attention or SSM computation.
if scheduler_output.new_block_ids_to_zero:
    assert self.kv_block_zeroer is not None
    self.kv_block_zeroer.zero_block_ids(scheduler_output.new_block_ids_to_zero)
```

这和 spec decode 的关系：

```text
spec decode 可能使一次调度覆盖更多 KV slots；
新 block 在用于 attention / SSM 前必须避免旧 NaN 或脏数据污染。
```

---

## 32. 与 prefix cache 的边界

prefix cache 查找使用真实请求 token 序列，而不是 pending spec tokens。

`KVCacheManager.get_computed_blocks()` 的最大命中长度来自 `Request`：

```python
def get_max_cache_hit_length(self, bound: int | None = None) -> int:
    """Longest prefix cache hit allowed, optionally tightened by bound."""
    # The last token is always recomputed to produce logits.
    limits = (self.num_tokens - 1, self.prefix_cache_hit_limit, bound)
    return min(limit for limit in limits if limit is not None)
```

`prefix_cache_hit_limit` 由采样参数决定（例如 prompt logprobs 或 `skip_reading_prefix_cache`）。

这表示：

```text
prefix cache 的 key 只基于 finalized request tokens；
pending draft tokens 不会作为 prefix cache hit 的正式前缀。
```

再结合 `cache_blocks()` 被 cap 到 `request.num_tokens`，可以得到原则：

```text
prefix cache 只服务真实前缀，不服务猜测前缀。
```

---

## 33. 与 ModelRunner attention metadata 的边界

ModelRunner 构造 attention metadata 时，spec decode 下使用的 `seq_lens` / `positions` / `slot_mapping` 是为了本轮 target verification forward。

这些 metadata 的语义是：

```text
让本轮 forward 正确运行。
```

而 Scheduler / KVCacheManager 的缓存语义是：

```text
让未来复用的 prefix 只包含 finalized tokens。
```

所以不要混淆：

```text
attention metadata 可以覆盖 draft tokens；
prefix cache commit 不能覆盖 unverified draft tokens。
```

---

## 34. 各组件职责边界

### 34.1 Scheduler 负责

```text
用 num_tokens_with_spec 计算本轮 token 需求；
把 num_lookahead_tokens / max_num_new_slots_for_drafting 传给 KV 分配与预算；
在 _update_after_schedule() 乐观推进 num_computed_tokens / num_in_flight_tokens；
在 update_from_output() 根据 num_rejected 回滚；
管理 preemption / deferred free / encoder cache free；
在 external KV invalid blocks 时截断 num_computed_tokens。
```

### 34.2 KVCacheManager 负责

```text
根据 comp / new_comp / ext_comp / new / lookahead 计算需要的 blocks；
为 new + lookahead 分配 slot；
只 cache request.num_tokens 范围内的 finalized tokens；
free / pop blocks；
处理 prefix cache blocks。
```

### 34.3 ModelRunner 负责

```text
用 draft_tokens 拼装本轮输入与 logits 行；
用 num_computed_tokens 生成 positions / seq_lens；
用 block table 生成 slot mapping；
用 seq_lens_cpu_upper_bound 构造 attention metadata 上界；
在 GPU 上按 num_rejected 修正 num_computed_tokens；
在 hybrid/Mamba 下维护 num_accepted_tokens。
```

### 34.4 RejectionSampler 负责

```text
输出 sampled_token_ids 与 num_sampled / num_rejected；
其中 accepted draft tokens 和 replacement/bonus token 决定 Scheduler 如何计算 num_rejected。
```

一句话边界：

```text
Scheduler/KVCacheManager 管“进度和物理空间”，ModelRunner 管“本轮如何写入这些空间”，RejectionSampler 决定“哪些写入成为真实进度”。
```

---

## 35. 容易混淆的点

### 35.1 draft token forward 后是不是就算 computed？

临时算，最终不一定算。

```text
schedule 后 num_computed_tokens 会乐观加上 scheduled draft tokens；
update_from_output 后 rejected tokens 会被减掉。
```

### 35.2 draft token 的 KV 会不会被写入？

会参与本轮 target forward，因此可能写入物理 KV slot。

但：

```text
写入 slot ≠ token accepted；
写入 slot ≠ prefix cache committed。
```

### 35.3 rejected KV 是否立即逐 token 清理？

不是这个层面的主要机制。

vLLM 通过：

```text
num_computed_tokens 回滚；
prefix cache 不提交 unverified tokens；
后续 slot reuse / block lifecycle；
必要时 zero 新 block；
```

保持逻辑正确。

### 35.4 num_lookahead_tokens 是本轮验证的 draft 数吗？

不是。

```text
scheduled_spec_decode_tokens：本轮实际验证的 draft tokens；
num_lookahead_tokens：KV allocation 额外预留的 slot 数。
```

### 35.5 request.num_tokens 和 request.num_computed_tokens 谁更真实？

它们表达不同维度：

```text
num_tokens：真实 token 序列长度；
num_computed_tokens：KV/计算进度账本，可能短暂乐观或回滚。
```

最终调度目标是让 `num_computed_tokens` 追上真实需要计算的 token 边界。

### 35.6 为什么要 num_in_flight_tokens？

因为 async scheduling / PP 下 schedule 与 update 会交错。

```text
num_computed_tokens 是乐观边界；
num_in_flight_tokens 记录其中“还没对账”的那部分；
cache_blocks / remove_skipped_blocks 只用扣掉在途后的 finalized 进度。
```

---

## 36. 从“回答问题”的角度总结

如果要问：

```text
Spec decode 如何影响 KV cache 和 num_computed_tokens？
```

可以回答：

```text
Spec decode 会让 Scheduler 把 pending draft tokens 纳入 num_tokens_with_spec，从而在 schedule() 中把它们作为本轮 num_new_tokens 的一部分调度出去。KVCacheManager.allocate_slots() 会把这些 new tokens 视为需要 target model 计算的 tokens，并结合 num_lookahead_tokens 为 speculative proposer 预留额外 KV slots。但 KVCacheManager 在 cache_blocks() 时会把可缓存范围 cap 到 request.num_tokens，确保未验证 draft tokens 不会进入 prefix cache。

调度完成后，Scheduler._update_after_schedule() 会先把 num_scheduled_tokens 乐观加到 request.num_computed_tokens / num_in_flight_tokens 上；ModelRunner 使用这个进度生成 positions、seq_lens、slot_mapping，让 target model forward 能验证 draft tokens。RejectionSampler 返回后，Scheduler.update_from_output() 根据 generated_token_ids 和 scheduled_spec_decode_tokens 计算 accepted / rejected 数量，并把 rejected tokens 从 num_computed_tokens 和 async output placeholders 中减掉；Worker 侧 post_update kernel 同样用 num_rejected 修正 GPU 上的 num_computed_tokens。只有 generated_token_ids 中真正接受或采样出来的 tokens 会进入 Request.output_token_ids。

因此 spec decode 的 KV/进度一致性原则是：可以为 draft tokens 分配和写入临时 KV slots，但只有 accepted/finalized tokens 才能推进真实请求状态和 prefix cache。
```

---

## 37. 最关键流程图

```text
上一轮 drafter
  → Request.spec_token_ids

Scheduler.schedule()
  ├─ num_new_tokens =
  │    request.num_tokens_with_spec
  │    + request.num_output_placeholders
  │    - request.num_computed_tokens
  │
  ├─ KVCacheManager.allocate_slots(
  │    num_new_tokens,
  │    num_lookahead_tokens,
  │  )
  │    ├─ new 包含 unverified draft tokens
  │    ├─ lookahead 额外预留 slots
  │    └─ cache_blocks cap 到 request.num_tokens
  │
  ├─ scheduled_spec_decode_tokens[req_id]
  └─ _update_after_schedule()
       ├─ request.num_computed_tokens += num_scheduled_tokens
       └─ request.num_in_flight_tokens += num_scheduled_tokens

ModelRunner.execute_model()
  ├─ combine_sampled_and_draft_tokens() 拼装输入与 logits 行
  ├─ prepare_pos_seq_lens(num_computed_tokens)
  ├─ compute_slot_mappings(positions)
  ├─ target model forward writes KV
  └─ RejectionSampler outputs sampled_token_ids

Scheduler.update_from_output()
  ├─ num_accepted = len(generated_token_ids) - num_sampled
  ├─ num_rejected = len(scheduled_spec_token_ids) - num_accepted
  ├─ request.num_computed_tokens -= num_rejected
  ├─ request.num_output_placeholders -= num_rejected
  └─ request.output_token_ids append generated_token_ids
```

---

## 38. 最关键对象关系

```text
Request.spec_token_ids
  待验证 draft tokens，只参与下一轮调度。

Request.num_tokens_with_spec
  调度边界：真实 tokens + pending draft tokens。

Request.num_tokens
  finalized 边界：prompt + accepted output tokens。

Request.num_computed_tokens
  计算进度账本：schedule 后乐观推进，rejection 后回滚。

Request.num_in_flight_tokens
  在途进度：已调度但输出尚未回收的 token 数。

KVCacheManager.allocate_slots(new, lookahead)
  为 target forward 和 speculative lookahead 分配物理 blocks。

num_tokens_to_cache
  prefix cache 提交边界，被 cap 到 request.num_tokens。

RequestState.num_computed_tokens / num_computed_tokens_np
  Worker 侧 GPU 进度与 CPU 乐观上界。

RequestState.draft_tokens
  每个请求的待验证 draft 槽位，-1 表示空槽。

MambaHybridModelState.num_accepted_tokens_gpu
  hybrid / Mamba spec decode 中记录每个请求接受了几个 token。

slot_mapping
  本轮每个 scheduled token，包括 draft verification tokens，对应的 KV slot。
```

---

## 39. 最小心智模型

如果只记一条主线，可以记：

```text
Spec decode 会让 draft tokens 临时进入计算和 KV slot，
但不会让它们直接进入真实输出或 prefix cache；
Scheduler 先乐观推进 num_computed_tokens，
再按 rejected tokens 回滚，
保证最终只有 accepted tokens 决定真实进度。
```

再压缩成一句话：

```text
Spec decode 的 KV/进度规则是：可计算、可占 slot、不可未验证提交。
```
