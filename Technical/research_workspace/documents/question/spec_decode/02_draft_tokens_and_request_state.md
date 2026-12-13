# 02. Draft tokens 从哪里来，如何挂在 request 状态上？

源码位置：

- `vllm/v1/request.py`
- `vllm/v1/outputs.py`
- `vllm/v1/engine/core.py`
- `vllm/v1/core/sched/scheduler.py`
- `vllm/v1/core/sched/output.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/input_batch.py`
- `vllm/v1/worker/gpu/states.py`
- `vllm/v1/worker/gpu/spec_decode/`

本问题关注：draft tokens 的来源、在 Scheduler 侧 `Request` 上的暂存方式、如何进入 `SchedulerOutput.scheduled_spec_decode_tokens`、Worker / ModelRunner 如何把它们变成 `InputBatch` 的 draft 计数并拼进 input_ids，以及 target model 验证后如何把 accepted tokens 写回真正的 request output 状态。

---

## 1. 一句话回答

Draft tokens 是 **speculator 对下一段输出的预测**，真实 token ids 保存在 Worker 侧 `RequestState.draft_tokens` 中；Scheduler 侧 `Request.spec_token_ids` 只记录“下一轮有几个待验证槽位”（structured output 场景才携带真实 ids）。

```text
Worker / ModelRunner 产生 draft tokens
  → 写进 RequestState.draft_tokens
  → （需要时）EngineCore 取回 DraftTokenIds
  → Scheduler.update_draft_token_ids()
  → 写入 Request.spec_token_ids
  → 下一轮 Scheduler.schedule() 把它们调度为 scheduled_spec_decode_tokens
  → Worker 用它的长度算出 num_draft_tokens_per_req
  → target model 验证
  → RejectionSampler 输出 accepted / replacement / bonus tokens
  → Scheduler.update_from_output() 把 accepted tokens append 到 Request.output_token_ids
```

关键边界：

```text
Request.spec_token_ids：
  只是“待验证候选 token”。

Request.output_token_ids：
  是“target model 验证后正式接受的输出 token”。
```

所以 draft token 可以挂在 request 状态上，但它还不是最终输出。

---

## 2. 总体对象关系

```text
GPUModelRunner.speculator.propose()
  → RequestState.draft_tokens
  → （需要时）take_draft_token_ids() → DraftTokenIds(req_ids, draft_token_ids)
  → EngineCore.post_step()
  → Scheduler.update_draft_token_ids()
  → Request.spec_token_ids
  → Scheduler.schedule()
  → SchedulerOutput.scheduled_spec_decode_tokens
  → GPUModelRunner.add_requests() / update_requests()
  → InputBatch.num_draft_tokens_per_req / cu_num_logits
  → RejectionSampler
  → ModelRunnerOutput.sampled_token_ids
  → Scheduler.update_from_output()
  → Request.append_output_token_ids()
```

可以按两段理解：

```text
第一段：产生 draft
  target 本轮采样结束后，speculator 预测下一轮 draft tokens。

第二段：消费 draft
  下一轮调度时，把上一轮预测的 draft tokens 带给 target model 验证。
```

---

## 3. Request 里哪些字段和 draft 有关

`Request` 定义在：`vllm/v1/request.py`。

和 spec decode 直接相关的字段：

```python
self.spec_token_ids: list[int] = []
self.num_computed_tokens = 0
```

另外，async scheduling 还会用到：

```python
self.num_output_placeholders = 0
self.num_output_placeholder_steps = 0
self.num_in_flight_tokens = 0
self.num_stale_output_tokens = 0
self.drop_stale_output = False
```

位置：`vllm/v1/request.py` 的 `Request.__init__()`。

这些字段表达的是 Scheduler 侧的请求进度：

| 字段 | 含义 |
|---|---|
| `spec_token_ids` | 当前 request 上暂存的 draft 槽位，等待下一轮 target 验证 |
| `num_computed_tokens` | Scheduler 认为已经被模型计算过的 token 数，可能临时包含待修正的 spec token |
| `num_output_placeholders` | async scheduling 下为未来输出预留的位置 |
| `num_output_placeholder_steps` | async 下还有几步的占位未回收 |
| `num_in_flight_tokens` | 已经调度但输出尚未回收的 token 数 |
| `num_stale_output_tokens` | preempt 后仍会返回、但不该改计数器的输出 |
| `drop_stale_output` | 同一步 preempt + resume 时直接丢弃 stale 输出 |

---

## 4. `num_tokens` 和 `num_tokens_with_spec` 的区别

`Request.num_tokens`：

```python
@property
def num_tokens(self) -> int:
    return len(self._all_token_ids)
```

位置：`vllm/v1/request.py` 的 `Request.num_tokens`。

`Request.num_tokens_with_spec`：

```python
@property
def num_tokens_with_spec(self) -> int:
    return len(self._all_token_ids) + len(self.spec_token_ids)
```

位置：`vllm/v1/request.py` 的 `Request.num_tokens_with_spec`。

区别是：

```text
num_tokens：
  prompt tokens + 已正式接受的 output tokens。

num_tokens_with_spec：
  prompt tokens + 已正式接受的 output tokens + 待验证 draft tokens。
```

这正是 Scheduler 能把 draft tokens 纳入调度的关键。

Scheduler 的注释也明确说明：

```text
num_tokens_with_spec =
  len(prompt_token_ids) + len(output_token_ids) + len(spec_token_ids)
```

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler.schedule()` 开头注释。

---

## 5. draft tokens 从哪里来

Draft tokens 不是在 Scheduler 中凭空产生的，而是在 Worker / ModelRunner 侧由 speculator 产生。

入口在 `GPUModelRunner.sample_tokens()` 中：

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
    temperature,
    seeds,
    num_speculative_tokens=num_spec_tokens,
    dp_sync_state=dp_sync_state,
    mm_inputs=mm_inputs,
)
self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens
```

位置：`vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.sample_tokens()`。

也就是说：

```text
target model 本轮 forward + sample 完成
  → 得到 sampled tokens / hidden states
  → speculator 基于本轮采样结果、hidden states、token 历史等信息
  → 预测下一批 draft tokens
  → 写进 RequestState.draft_tokens
```

这里的 `num_spec_tokens` 就是本轮 Scheduler 给出的 K；`skip_drafts` 时它是 0，多出来的槽位被填 `-1`。

---

## 6. 不同 speculator 的提案来源

统一入口是 `BaseSpeculator.propose()`（`vllm/v1/worker/gpu/spec_decode/speculator.py`），由各 speculator 家族实现。

### 6.1 ngram

`NgramGPUSpeculator.propose()`（`vllm/v1/worker/gpu/spec_decode/ngram/speculator.py`）在 GPU token buffer 上做 ngram 匹配，返回 `[num_reqs, num_speculative_steps]` 的 draft tensor，未命中的位置是 `-1`。

### 6.2 suffix

`SuffixSpeculator.propose()`（`vllm/v1/worker/gpu/spec_decode/suffix/speculator.py`）基于 suffix tree 匹配历史片段。

### 6.3 draft model / autoregressive / EAGLE / MTP / DFlash 家族

这些 speculator 都继承 `DraftModelSpeculator`，通常需要：

```text
input_batch：本轮 token、positions、logits 行布局
attn_metadata / slot_mappings
last_hidden_states / aux_hidden_states
num_sampled / num_rejected
last_sampled / next_prefill_tokens
temperature / seeds
```

各自实现位置：

```text
StandaloneARSpeculator.propose()       vllm/v1/worker/gpu/spec_decode/standalone_ar/speculator.py
TargetDependentARSpeculator.propose()  vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py
DFlashSpeculator.propose()             vllm/v1/worker/gpu/spec_decode/dflash/speculator.py
MultiModuleMTPSpeculator.propose()     vllm/v1/worker/gpu/spec_decode/multi_module_mtp/speculator.py
```

这类 speculator 更接近“轻量模型或辅助 head 预测下一段 token”，而 ngram / suffix 更像“从已有上下文中查找可复用片段”。`ExtractHiddenStatesSpeculator` 不产出 draft token，只抽取 hidden states。

---

## 7. DraftTokenIds 是什么

Worker 交给 Scheduler 的 draft 载体是 `DraftTokenIds`。

定义在：`vllm/v1/outputs.py` 的 `DraftTokenIds`。

```python
@dataclass(slots=True)
class DraftTokenIds:
    # [num_reqs]
    req_ids: list[str]
    # num_reqs x num_draft_tokens
    draft_token_ids: list[list[int]]
```

它的含义是：

```text
req_ids[i]
  对应
 draft_token_ids[i]
```

例如：

```text
DraftTokenIds(
  req_ids=["r1", "r2"],
  draft_token_ids=[
    [101, 102, 103],
    [201, 202],
  ],
)
```

表示：

```text
r1 的 draft tokens 是 [101, 102, 103]
r2 的 draft tokens 是 [201, 202]
```

需要注意：`DraftTokensHandler` 在 unstructured 场景只回传宽度（内容为 `-1` 占位），因为真实 ids 已经留在 `RequestState.draft_tokens` 里；只有 structured output 需要 grammar 校验时才回传真实 ids。

---

## 8. Worker 如何把 draft tokens 暴露给 EngineCore

`GPUModelRunner` 把 draft ids 写进 `RequestState.draft_tokens`，另外由一个专门的 handler 负责“要不要回传”：

```python
self.draft_tokens_handler = DraftTokensHandler(self.device)
```

对外入口是：

```python
def take_draft_token_ids(self) -> DraftTokenIds | None:
    return self.draft_tokens_handler.get_draft_tokens()
```

位置：`vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.take_draft_token_ids()`；实现是 `vllm/v1/worker/gpu/spec_decode/utils.py` 的 `DraftTokensHandler`。

`get_draft_tokens()` 的逻辑是：

```text
若本轮没有 structured output 请求：返回 [-1] * draft_width 的占位列表；
若是 structured output 请求：等待 D2H 拷贝完成，返回真实 draft ids；
不属于本轮 spec decode 的请求会被过滤掉。
```

这说明：

```text
ModelRunner 不直接修改 Scheduler Request。
它只提供 DraftTokenIds，由 EngineCore 转交给 Scheduler。
```

---

## 9. draft tokens 什么时候从 GPU 拷到 CPU

是否 D2H 由 `DraftTokensHandler.set_draft_tokens()` 决定。

入口：`vllm/v1/worker/gpu/spec_decode/utils.py` 的 `DraftTokensHandler.set_draft_tokens()`。

关键逻辑：

```python
if not input_batch.has_structured_output_reqs:
    # No draft token validation needs to be performed by
    # the scheduler for this batch. Record draft token widths only.
    num_draft_tokens = draft_tokens.shape[1]
    for req_id in input_batch.req_ids:
        self._draft_tokens_by_req[req_id] = num_draft_tokens
    return
```

含义：

```text
没有 structured output：
  只记录 draft 宽度，Scheduler 拿到的就是宽度占位，不需要真实 ids。

有 structured output：
  grammar bitmask 需要逐个 draft token 校验，
  所以在专用 copy stream 上异步 D2H，并记录 copy event。
```

`begin_step()` 会记下本轮 `scheduled_spec_decode_tokens` 的 key，`get_draft_tokens()` 只回传这些请求。

---

## 10. 同步路径：EngineCore.post_step() 写回 Scheduler Request

普通同步调度路径中，EngineCore 在每一步结束后调用 `post_step()`。

入口：`vllm/v1/engine/core.py` 的 `EngineCore.post_step()`。

```python
if self.check_for_draft_tokens and not self.async_scheduling and model_executed:
    draft_token_ids = self.model_executor.take_draft_token_ids()
    if draft_token_ids is not None:
        self.scheduler.update_draft_token_ids(draft_token_ids)
```

这一步完成：

```text
Worker draft output
  → EngineCore.take_draft_token_ids()
  → Scheduler.update_draft_token_ids()
  → Request.spec_token_ids
```

注意这里是 `post_step()`，也就是：

```text
本轮 target model 已经执行完；
产生的 draft tokens 是给下一轮 schedule 使用的。
```

---

## 11. Scheduler.update_draft_token_ids() 如何写入 Request

入口：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler.update_draft_token_ids()`。

```python
def update_draft_token_ids(self, draft_token_ids: DraftTokenIds) -> None:
```

核心流程：

```python
for req_id, spec_token_ids in zip(
    draft_token_ids.req_ids,
    draft_token_ids.draft_token_ids,
):
    request = self.requests.get(req_id)
    if request is None or request.is_finished():
        continue

    if request.is_prefill_chunk:
        if request.spec_token_ids:
            request.spec_token_ids = []
        continue

    request.spec_token_ids = self.structured_output_manager.trim_spec_tokens(
        request, spec_token_ids
    )
```

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler.update_draft_token_ids()`。

这里有几个重要规则。

### 11.1 请求已经结束就跳过

```text
draft tokens 是异步产生或 step 后产生的。
在它们回到 Scheduler 时，请求可能已经 finished / aborted。
这种情况下直接跳过。
```

### 11.2 prefill chunk 不使用 draft tokens

```text
如果 request.is_prefill_chunk 为 True，说明请求还在 prefill/chunked prefill 阶段。
这时 draft tokens 不应该参与 decode 验证。
```

所以 Scheduler 会清空旧的 `request.spec_token_ids`。

### 11.3 structured output 会提前校验 draft tokens

如果请求有 grammar 约束，`trim_spec_tokens()` 会先去掉 structured padding，再按 grammar 校验后的长度裁剪：

```python
len_validated = len(grammar.validate_tokens(spec_tokens[grammar_start:]))
return prefix + spec_tokens[grammar_start : grammar_start + len_validated + 1]
```

位置：`vllm/v1/structured_output/__init__.py` 的 `StructuredOutputManager.trim_spec_tokens()`。

这意味着：

```text
不符合 grammar 的 draft tokens 可能会被提前裁掉，
避免下一轮把非法候选 token 送去 target 验证。
```

---

## 12. Scheduler.schedule() 如何消费 Request.spec_token_ids

Scheduler 的主循环入口：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler.schedule()`。

它计算每个 running request 本轮需要调度的 token 数：

```python
num_new_tokens = (
    request.num_tokens_with_spec
    + request.num_output_placeholders
    - request.num_computed_tokens
)
```

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler.schedule()` 中 RUNNING 请求调度分支。

这里 `num_tokens_with_spec` 已经包含：

```text
prompt + accepted output + pending draft tokens
```

因此，如果 request 上有 `spec_token_ids`，Scheduler 会把它们纳入本轮待计算范围。

---

## 13. scheduled_spec_decode_tokens 是如何生成的

在 Scheduler 成功调度一个 running request 后，会处理 spec decode token：

```python
if request.spec_token_ids:
    num_scheduled_spec_tokens = (
        num_new_tokens
        + request.num_computed_tokens
        - request.num_tokens
        - request.num_output_placeholders
    )
    if num_scheduled_spec_tokens > 0:
        spec_token_ids = request.spec_token_ids
        if len(spec_token_ids) > num_scheduled_spec_tokens:
            spec_token_ids = spec_token_ids[:num_scheduled_spec_tokens]
        scheduled_spec_decode_tokens[request.request_id] = spec_token_ids

    request.spec_token_ids = []
```

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler.schedule()` 中 RUNNING 请求调度后的 spec decode 分支。

这个公式可以理解为：

```text
num_scheduled_spec_tokens
  = 本轮调度范围里落在 draft token 区间的 token 数
```

为什么要裁剪？

```text
Scheduler 可能因为 token budget、max_model_len、encoder budget、KV block 等限制，
本轮不能调度所有 draft tokens。
所以只能把本轮实际调度到的 draft 前缀放入 scheduled_spec_decode_tokens。
```

为什么调度后清空 `request.spec_token_ids`？

```text
因为这些 draft tokens 已经被转移到本轮 SchedulerOutput。
如果下一轮还需要新的 draft tokens，会由 update_draft_token_ids() 再写入。
避免重复调度旧 draft。
```

---

## 14. SchedulerOutput 中的 scheduled_spec_decode_tokens

`SchedulerOutput` 定义在：`vllm/v1/core/sched/output.py`。

字段：

```python
# req_id -> spec_token_ids
# If a request does not have any spec decode tokens, it will not be
# included in the dictionary.
scheduled_spec_decode_tokens: dict[str, list[int]]
```

它的含义是：

```text
本轮真正要交给 Worker / target model 验证的 draft tokens。
```

注意：

```text
Request.spec_token_ids：
  Scheduler 侧跨 step 暂存。

SchedulerOutput.scheduled_spec_decode_tokens：
  本轮已经确定要执行的 draft tokens。
```

这两个不是同一个生命周期。

---

## 15. SchedulerOutput 何时被构造

在 `schedule()` 末尾：

```python
scheduler_output = SchedulerOutput(
    scheduled_new_reqs=new_reqs_data,
    scheduled_cached_reqs=cached_reqs_data,
    num_scheduled_tokens=num_scheduled_tokens,
    total_num_scheduled_tokens=total_num_scheduled_tokens,
    scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
    ...
    num_spec_tokens_to_schedule=num_spec_tokens_to_schedule,
    skip_drafts=not drafts_needed,
)
```

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler.schedule()` 末尾。

`num_spec_tokens_to_schedule` 用于告诉下一次 proposal：

```text
下一轮每个请求最多应该 draft 几个 token。
```

如果开启 dynamic speculative decoding，它来自 `dynamic_sd_lookup`，按当前 scheduled batch size 查表。

`skip_drafts` 由 `_drafts_unused()` 逐请求判断得到：如果本轮之后没有任何请求能用上新 draft（例如非最终 prefill chunk，或本轮就采到 `max_tokens`），就置真，worker 侧按 K=0 跳过 proposal。

---

## 16. schedule 后 num_computed_tokens 会先前进

Scheduler 在 `_update_after_schedule()` 中推进请求进度。

入口：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler._update_after_schedule()`。

```python
for req_id, num_scheduled_token in num_scheduled_tokens.items():
    request = self.requests[req_id]
    request.num_computed_tokens += num_scheduled_token
    request.num_in_flight_tokens += num_scheduled_token
```

注释说明：

```text
如果某些 token，比如 spec tokens，后续被 rejected，
num_computed_tokens 会在 update_from_output 中再修正。
```

这点非常关键：

```text
调度时先乐观认为本轮 scheduled tokens 都会被计算；
输出回收时再根据 rejected draft tokens 回退 num_computed_tokens。
```

`num_in_flight_tokens` 记录“已调度但输出还没回来”的数量，用于 preemption 时区分真实进度。

---

## 17. Worker 如何接收 scheduled_spec_decode_tokens

Worker / ModelRunner 在 `gather_batch_req_state()` 中只取长度：

```python
draft_tokens = scheduler_output.scheduled_spec_decode_tokens
if draft_tokens:
    num_drafts_iter = (len(draft_tokens.get(req_id, ())) for req_id in req_ids)
    num_draft_tokens_np = np.fromiter(
        num_drafts_iter, dtype=np.int32, count=num_reqs
    )
```

位置：`vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.gather_batch_req_state()`。

所以 Worker 侧的状态同步顺序是：

```text
SchedulerOutput
  → RequestState（add_requests / update_requests）
  → BatchReqState.num_draft_tokens_np
  → InputBatch.num_draft_tokens_per_req / cu_num_logits
```

请求状态本身（token 历史、num_computed_tokens）由 `add_requests()` / `update_requests()` 同步，其中 `RequestState.draft_tokens` 在 `add_request()` 时清零。

---

## 18. InputBatch 中 draft 计数存在哪里

`InputBatch` 中和 spec decode 相关的字段：

```python
# Sum of draft tokens scheduled across requests.
num_draft_tokens: int
# [num_reqs] number of draft tokens scheduled for each request, if any.
num_draft_tokens_per_req: np.ndarray | None
# [num_reqs] admitted draft counts in flight to the host.
num_admitted_draft_tokens: "AdmittedDraftCounts | None" = None
```

位置：`vllm/v1/worker/gpu/input_batch.py` 的 `InputBatch`。

它们分别用于：

```text
num_draft_tokens：
  本轮 batch 的 draft token 总数，决定 logits 行总量。

num_draft_tokens_per_req：
  每个请求本轮验证几个 draft，决定 cu_num_logits 的步长。

num_admitted_draft_tokens：
  adaptive verification 在 GPU 侧重新分配 draft 预算时的在途计数。
```

真实 draft ids 不在 InputBatch 里，而在 `RequestState.draft_tokens`（`vllm/v1/worker/gpu/states.py`），形状是 `[max_num_reqs, num_speculative_steps]`。

---

## 19. combine_sampled_and_draft_tokens() 做什么

入口：`vllm/v1/worker/gpu/input_batch.py` 的 `combine_sampled_and_draft_tokens()`。

调用点在 `GPUModelRunner.prepare_inputs()`：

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

它做了三件事：

```text
1. 把上一条已采样 token 与 draft tokens 依次写进 input_ids 的 query 尾部；
2. 对 prefill 位置保持原 prompt token，不写 draft；
3. 返回 logits_indices，标出哪些行要做 target logits / bonus logits。
```

因此 Worker 侧 token 布局变成：

```text
input_ids row:
  [prompt tokens][accepted output tokens][draft tokens]
```

---

## 20. async 下 draft 的乐观记账：placeholders / in-flight

同步调度里 `request.spec_token_ids` 由 `update_draft_token_ids()` 填；async 调度里 EngineCore 不提前取 draft，改由 `AsyncScheduler._update_after_schedule()` 补占位：

```python
spec_token_placeholders = [-1] * scheduler_output.num_spec_tokens_to_schedule
...
request.num_output_placeholders += (
    self.num_sampled_tokens_per_step + cur_num_spec_tokens
)
request.num_output_placeholder_steps += 1
request.spec_token_ids = spec_token_placeholders
```

位置：`vllm/v1/core/sched/async_scheduler.py` 的 `AsyncScheduler._update_after_schedule()`。

含义：

```text
本轮结束后，请求下一轮会产生 num_sampled_tokens_per_step + cur_num_spec_tokens 个输出；
先用 placeholders 记账，真实 token 回来后在 update_from_output 中逐步回收；
真实 draft ids 由 worker 自己保存，Scheduler 只保留槽位数量。
```

对应地，worker 侧用 `RequestState.draft_tokens` 保存真实 ids，`post_update()` 在采样后按 `num_rejected` 修正 `num_computed_tokens` 并清掉被消费的 draft 槽位。

---

## 21. draft tokens 如何参与 target model 输入

`gather_batch_req_state()` 只拿到 draft 计数。

后续 `prepare_inputs()` 会基于：

```text
RequestState.draft_tokens
InputBatch.num_draft_tokens_per_req
SchedulerOutput.num_scheduled_tokens
```

构造：

```text
input_ids
positions
logits_indices
cu_num_logits / expanded_idx_mapping
attention metadata
```

此时 target model 看到的是：

```text
已接受上下文 + draft tokens 对应的验证位置
```

它不是“直接采纳 draft”，而是为每个 draft 位置计算 target logits，让 `RejectionSampler` 决定接受多少。

---

## 22. target 验证后，draft 如何变成 output tokens

target model 验证和采样后，`ModelRunnerOutput.sampled_token_ids` 会返回每个请求本轮真正生成 / 接受的 token。

Scheduler 在 `update_from_output()` 中处理输出。

相关逻辑在 `vllm/v1/core/sched/scheduler.py` 的 `Scheduler.update_from_output()`。

它先取出：

```python
req_index = req_indices[req_id]
generated_token_ids = (
    sampled_token_ids[req_index] if sampled_token_ids else []
)
scheduled_spec_token_ids = (
    scheduler_output.scheduled_spec_decode_tokens.get(req_id)
)
```

如果本轮有 scheduled draft tokens：

```python
if num_drafted_tokens_per_req is not None:
    num_draft_tokens = num_drafted_tokens_per_req[req_index]
    num_verified = num_verified_tokens_per_req[req_index]
else:
    num_draft_tokens = num_verified = len(scheduled_spec_token_ids)
num_sampled = self.num_sampled_tokens_per_step
num_accepted = max(len(generated_token_ids) - num_sampled, 0)
num_rejected = len(scheduled_spec_token_ids) - num_accepted
```

这里的含义是：

```text
generated_token_ids：
  RejectionSampler 返回的本轮有效输出 token（AsyncOutput 已按 num_sampled 截断）。

num_sampled：
  target 本轮常规采样 token 数，通常是 1。

num_accepted：
  generated_token_ids 中超过常规采样 token 的部分，视为 accepted draft tokens。

num_rejected：
  本轮 scheduled draft 槽位中没有被接受的部分。

num_draft_tokens / num_verified：
  worker 报告的“实际产出的 draft 数 / 真正进了 target forward 的 draft 数”，只用于统计。
```

---

## 23. rejected draft 如何修正 num_computed_tokens

如果有 rejected draft tokens：

```python
if request.num_computed_tokens > 0:
    request.num_computed_tokens -= num_rejected
if request.num_output_placeholders > 0:
    request.num_output_placeholders -= num_rejected
```

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler.update_from_output()`（stale 输出不会回滚计数）。

为什么要回退？

```text
Scheduler 在 _update_after_schedule() 中已经乐观推进了 num_computed_tokens。
但 rejected draft tokens 不应该算作真正前进的上下文。
所以 update_from_output() 必须把 rejected 的数量减回来。
```

这保证：

```text
Request.num_computed_tokens
KV cache 进度
Request.output_token_ids
下一轮调度范围
```

保持一致。

---

## 24. accepted tokens 如何写入 Request.output_token_ids

真正写入 output 的入口是：

```python
def _update_request_with_output(
    self, request: Request, new_token_ids: list[int], is_stale: bool = False
) -> tuple[list[int], bool]:
```

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler._update_request_with_output()`。

核心逻辑：

```python
for num_new, output_token_id in enumerate(new_token_ids, 1):
    request.append_output_token_ids(output_token_id)
    stopped = check_stop(request, self.max_model_len)
    if stopped:
        if not is_stale:
            request.num_computed_tokens -= len(new_token_ids) - num_new
        del new_token_ids[num_new:]
        break
```

而 `Request.append_output_token_ids()` 会同时更新：

```text
_request._output_token_ids
_request._all_token_ids
block hashes
```

位置：`vllm/v1/request.py` 的 `Request.append_output_token_ids()`。

所以 accepted draft tokens 的最终归宿是：

```text
Request.output_token_ids
Request.all_token_ids
```

不是 `Request.spec_token_ids`。

---

## 25. 为什么 scheduled draft 不等于 accepted draft

`scheduled_spec_decode_tokens` 只表示：

```text
这些 draft tokens 被送去 target model 验证。
```

它不表示：

```text
这些 draft tokens 已经被接受。
```

验证后可能出现三种情况：

```text
1. 全部接受：
   accepted draft tokens 全部进入 output；可能还有 bonus token。

2. 部分接受：
   前缀 accepted，遇到第一个 rejected 后停止；可能采样 replacement token。

3. 全部拒绝：
   draft tokens 都不进入 output；只保留 target 采样出的 replacement token。
```

因此生命周期必须区分：

```text
proposed draft
  → scheduled draft
  → accepted output
```

---

## 26. async scheduling 下有什么不同

同步路径中：

```text
本轮执行完成
  → take_draft_token_ids()
  → update_draft_token_ids()
  → 下一轮 schedule 使用 Request.spec_token_ids
```

async batch queue 路径中，EngineCore 注释明确说明：

```text
When using async scheduling we can't get draft token ids in advance,
so we update draft token ids in the worker process and don't
need to update draft token ids here.
```

位置：`vllm/v1/engine/core.py` 的 `EngineCore.post_step()`。

也就是说，async scheduling 不走普通 `post_step()` 写回 request 的节奏。

在 batch queue 中，如果 deferred scheduler output 需要等 draft tokens 才能做 grammar bitmask，会走：

```python
draft_token_ids = self.model_executor.take_draft_token_ids()
if draft_token_ids is not None:
    self.scheduler.update_draft_token_ids_in_output(
        draft_token_ids, deferred_scheduler_output
    )
```

位置：`vllm/v1/engine/core.py` 的 `EngineCore.step_with_batch_queue()`。

这不是写 `Request.spec_token_ids`，而是直接修正已经生成的：

```text
SchedulerOutput.scheduled_spec_decode_tokens
```

---

## 27. update_draft_token_ids_in_output() 做什么

入口：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler.update_draft_token_ids_in_output()`。

它用于 async / deferred 场景：

```python
def update_draft_token_ids_in_output(
    self, draft_token_ids: DraftTokenIds, scheduler_output: SchedulerOutput
) -> None:
```

核心逻辑：

```python
placeholder_spec_tokens = sched_spec_tokens.get(req_id)
if not placeholder_spec_tokens:
    continue

orig_num_spec_tokens = len(placeholder_spec_tokens)
# Trim drafts to scheduled number of spec tokens
del spec_token_ids[orig_num_spec_tokens:]
# Preserve draft slots; rejection sampling handles grammar violations.
# Pad to original number of spec tokens.
spec_token_ids.extend([-1] * (orig_num_spec_tokens - len(spec_token_ids)))

sched_spec_tokens[req_id] = spec_token_ids
```

它解决的问题是：

```text
async scheduling 已经先创建了 SchedulerOutput；
但真实 draft tokens 可能稍后才从 Worker 拿到；
所以需要在 sample_tokens / grammar bitmask 前，把 SchedulerOutput 里的占位 draft tokens 修正成真实值。
```

如果 draft 比占位短（例如 chunked prefill 场景），会用 `-1` padding 回原长度。

原因：

```text
SchedulerOutput 已经决定了本轮 scheduled spec 槽位数；
后续 tensor shape / logits layout 需要保持一致；
无效 draft 用 -1 表示，grammar violations 交给 rejection sampling 处理。
```

注意这里不再维护 `num_invalid_spec_tokens` 字段，无效 draft 只体现为 `-1` 槽位。

---

## 28. structured output 对 draft state 的影响

structured output 会在两个地方影响 draft tokens。

### 28.1 写入 Request.spec_token_ids 前校验

在 `update_draft_token_ids()` 中：

```python
request.spec_token_ids = self.structured_output_manager.trim_spec_tokens(
    request, spec_token_ids
)
```

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler.update_draft_token_ids()`。

这会直接减少挂在 request 上的 draft token 数。

### 28.2 async output 修正时保留槽位

在 `update_draft_token_ids_in_output()` 中不做 grammar 过滤，只把长度对齐到已调度槽位：

```python
del spec_token_ids[orig_num_spec_tokens:]
spec_token_ids.extend([-1] * (orig_num_spec_tokens - len(spec_token_ids)))
```

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler.update_draft_token_ids_in_output()`。

这些 `-1` 槽位会影响 grammar bitmask 计算，acceptance rate 统计则由 worker 报告的 `num_drafted_tokens_per_req / num_verified_tokens_per_req` 承担。

---

## 29. prefill chunk 为什么不能使用 draft tokens

在 `update_draft_token_ids()` 中：

```python
if request.is_prefill_chunk:
    if request.spec_token_ids:
        request.spec_token_ids = []
    continue
```

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler.update_draft_token_ids()`。

原因是：

```text
spec decode 针对 decode 阶段“预测未来输出 token”；
prefill/chunked prefill 阶段还在处理 prompt 上下文；
这时 draft output token 没有稳定的验证语义。
```

所以 draft tokens 只应该在请求不再是 prefill chunk 后参与调度。

---

## 30. preemption 时 draft state 如何处理

请求被 preempt 时：

```python
request.status = RequestStatus.PREEMPTED
request.num_computed_tokens = 0
if request.spec_token_ids:
    request.spec_token_ids = []
```

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler._preempt_request()`。

含义：

```text
被抢占后，Scheduler 会重置 computed 进度；
旧的 draft tokens 依赖抢占前的上下文和 KV 状态；
继续使用可能不安全，所以直接清空。
```

同时 `num_output_placeholders / num_output_placeholder_steps` 归零，`num_in_flight_tokens` 转入 `num_stale_output_tokens`，后续返回的输出只交付、不改计数器。

---

## 31. draft token 生命周期例子

假设一个请求当前状态：

```text
prompt = [P1, P2]
output = [A, B]
spec_token_ids = []
num_computed_tokens = 4
```

### 31.1 本轮 target 正常采样

target 采样出：

```text
C
```

speculator 预测：

```text
[D, E, F]
```

EngineCore.post_step() 后：

```text
output = [A, B, C]
spec_token_ids = [D, E, F]（或 3 个占位槽位）
num_computed_tokens = 5
RequestState.draft_tokens = [D, E, F]
```

注意：

```text
D/E/F 还没有进入 output。
```

### 31.2 下一轮 schedule

Scheduler 看到：

```text
num_tokens = prompt + output = 2 + 3 = 5
num_tokens_with_spec = 5 + 3 = 8
num_computed_tokens = 5
```

所以本轮需要追到 8：

```text
num_new_tokens = 3
scheduled_spec_decode_tokens = [D, E, F]
request.spec_token_ids = []
```

### 31.3 target 验证后接受两个

假设 RejectionSampler 返回：

```text
[D, E, X]
```

其中：

```text
D/E 是 accepted draft prefix
F 被 rejected
X 是 replacement token
```

Scheduler.update_from_output() 后：

```text
output = [A, B, C, D, E, X]
num_computed_tokens 回退 rejected 数后保持一致
spec_token_ids = []
```

---

## 32. 和 KV cache / num_computed_tokens 的关系

draft tokens 会临时影响：

```text
num_tokens_with_spec
num_scheduled_tokens
num_computed_tokens
KV block allocation
```

但 rejected draft tokens 不能永久推进请求状态。

所以 vLLM 的策略是：

```text
调度时：
  先把 scheduled draft tokens 算进 num_scheduled_tokens，
  并推进 num_computed_tokens。

输出回收时：
  根据 RejectionSampler 的 accepted 数量，
  把 rejected token 数从 num_computed_tokens 中减掉。
```

这就是为什么 `Scheduler._update_after_schedule()` 的注释强调：

```text
spec tokens rejected later 时，num_computed_tokens 会在 update_from_output 中调整。
```

---

## 33. 容易混淆的点

### 33.1 `spec_token_ids` 是不是输出 token？

不是。

```text
Request.spec_token_ids：待验证候选。
Request.output_token_ids：已接受输出。
```

只有 `Scheduler.update_from_output()` 调用 `_update_request_with_output()` 后，token 才会进入 `output_token_ids`。

### 33.2 `scheduled_spec_decode_tokens` 是不是一定会被接受？

不是。

它只是本轮被送去 target model 验证的 draft tokens。

### 33.3 为什么 schedule 后要清空 `request.spec_token_ids`？

因为它们已经转移到本轮 `SchedulerOutput`。

如果不清空，下一轮可能重复调度旧 draft。

### 33.4 为什么 rejected 后要回退 `num_computed_tokens`？

因为 schedule 阶段已经乐观推进了 computed 进度。

Rejected draft 不应该作为后续上下文的一部分，所以必须回退。

### 33.5 为什么 async scheduling 用 placeholders / in-flight 记账？

因为 async 场景下下一轮状态准备可能早于上一轮输出完全回收。

Scheduler 先用 `num_output_placeholders` 和 `[-1] * K` 的 `spec_token_ids` 做乐观占位，Worker 再根据真实采样结果修正；真实 draft ids 只在 worker 侧保存。

### 33.6 为什么 structured output 会裁剪 draft tokens？

因为 draft token 也必须满足 grammar。

不合法的 draft 如果送去验证，会浪费计算，甚至影响 grammar bitmask。

---

## 34. 从字段角度记忆

```text
Request.spec_token_ids
  Scheduler 侧 pending draft 槽位（structured output 时是真实 ids）。

SchedulerOutput.scheduled_spec_decode_tokens
  本轮已经调度给 Worker 验证的 draft tokens（worker 取长度）。

RequestState.draft_tokens
  Worker 侧真实 draft token ids。

InputBatch.num_draft_tokens_per_req / cu_num_logits
  Worker 当前 batch 每个请求的 draft 数与 logits 行布局。

InputBatch.input_ids
  prompt + accepted output + draft tokens 的数组化 token buffer。

Request.num_output_placeholders / num_in_flight_tokens
  async 下的乐观占位与在途 token 计数。

ModelRunnerOutput.sampled_token_ids
  target 验证 / RejectionSampler 后真正返回给 Scheduler 的 tokens。

Request.output_token_ids
  最终被接受并对外输出的 tokens。
```

---

## 35. 总结

Draft tokens 在 vLLM V1 中的核心生命周期是：

```text
propose：
  Worker / speculator 产生 draft tokens，写进 RequestState.draft_tokens。

store：
  Scheduler 把 draft 槽位暂存在 Request.spec_token_ids。

schedule：
  Scheduler 把本轮可验证的 draft tokens 放入 SchedulerOutput.scheduled_spec_decode_tokens。

batch：
  Worker 用它的长度算出 num_draft_tokens_per_req，并把 RequestState.draft_tokens 拼进 input_ids。

verify：
  target model + RejectionSampler 决定 accepted / rejected。

commit：
  Scheduler.update_from_output() 只把 accepted / replacement / bonus tokens 写入 Request.output_token_ids。

repair：
  rejected draft tokens 会触发 num_computed_tokens / placeholders 修正。
```

如果只记一句话：

```text
Request.spec_token_ids 是“下一轮待验证的预测”，SchedulerOutput.scheduled_spec_decode_tokens 是“本轮实际验证的预测”，Request.output_token_ids 才是“验证后正式提交的输出”。
```
