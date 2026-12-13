# 09. Scheduler 如何回收 spec decode 输出？

源码位置：

- `vllm/v1/core/sched/scheduler.py`
- `vllm/v1/core/sched/async_scheduler.py`
- `vllm/v1/core/sched/output.py`
- `vllm/v1/outputs.py`
- `vllm/v1/engine/core.py`
- `vllm/v1/engine/__init__.py`
- `vllm/v1/engine/output_processor.py`
- `vllm/v1/engine/logprobs.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/async_utils.py`
- `vllm/v1/worker/gpu/spec_decode/rejection_sampler.py`
- `vllm/v1/worker/gpu/input_batch.py`

本问题关注：`RejectionSampler` 产出的 accepted / recovered / bonus tokens 如何经过 `ModelRunnerOutput` 回到 `Scheduler.update_from_output()`，Scheduler 如何据此修正 `num_computed_tokens` / `num_output_placeholders`、更新 `Request.output_token_ids`、推进 structured output grammar、切分 logprobs，并最终构造 `EngineCoreOutput` 给前端 `OutputProcessor`。

---

## 0. 梳理规划

参考 `executor_worker_model_runner` 目录文档风格，本篇按“先讲输出形态，再走 Scheduler 回收主链路，最后落到 OutputProcessor 和例子”的方式梳理。

要回答的问题分成 13 组：

```text
1. RejectionSampler 输出到 Scheduler 前经历了什么？
2. ModelRunnerOutput 中哪些字段是 Scheduler 回收 spec decode 的依据？
3. EngineCore 何时调用 Scheduler.update_from_output()？
4. Scheduler.update_from_output() 如何找到 request 对应的 batch index？
5. generated_token_ids 和 scheduled_spec_decode_tokens 如何计算 accepted / rejected？
6. 为什么 rejected tokens 要回滚 num_computed_tokens / num_output_placeholders？
7. accepted / recovered / bonus tokens 如何写入 Request.output_token_ids？
8. stop / finish_reason / stop_reason 如何在多 token 输出中处理？
9. structured output grammar 如何推进状态？
10. logprobs / prompt_logprobs 如何随 spec decode 多 token 输出对齐？
11. routed experts 在 spec decode 下如何截取？
12. OutputProcessor 为什么基本不关心 token 来自普通 decode 还是 spec decode？
13. async scheduling / batch queue / KV connector 对输出回收有什么影响？
```

阅读顺序建议：

```text
06_rejection_sampler_flow.md
  → 07_kv_cache_and_num_computed_tokens.md
  → 08_structured_output_interaction.md
  → 09_output_recovery_and_scheduler_update.md
```

本篇不重复展开 `RejectionSampler` 的概率算法，也不重复展开 draft 的 logits row 布局；重点是输出回收和状态落账。

---

## 1. 一句话回答

Spec decode 的输出回收不是“把 sampler token append 到 request”这么简单。

Scheduler 收到的是 `ModelRunnerOutput.sampled_token_ids` 中已经过滤后的真实输出 token list：

```text
accepted draft prefix
  + recovered token（某个 draft 被拒绝时）

或

all accepted draft tokens
  + bonus token（所有 draft 都接受时）
```

Scheduler 做的核心事情是：

```text
1. 用 ModelRunnerOutput.req_ids 的顺序找到每个请求的输出行；
2. 取 generated_token_ids；
3. 结合 SchedulerOutput.scheduled_spec_decode_tokens 计算 accepted / rejected；
4. 用 rejected 数回滚 num_computed_tokens / async placeholders；
5. 把 generated_token_ids 写入 Request.output_token_ids；
6. 做 stop / grammar / logprobs / routed experts / cleanup；
7. 构造 EngineCoreOutput 交给 OutputProcessor。
```

一句话压缩：

```text
Scheduler.update_from_output() 是 spec decode 从“target 验证结果”变成“正式请求状态和用户输出”的落账点。
```

---

## 2. 整体链路

完整链路可以看成：

```text
GPUModelRunner.sample_tokens()
  → sample(hidden_states, input_batch, grammar_output)
      → RejectionSampler.__call__()
          → SamplerOutput.sampled_token_ids
             shape = [num_reqs, num_speculative_steps + 1]
             padding = -1
  → AsyncOutput(...)
      → async D2H copy
      → get_output()
          → 按 num_sampled 截断每行
      → ModelRunnerOutput.sampled_token_ids

EngineCore.step() / step_with_batch_queue()
  → Scheduler.update_from_output(scheduler_output, model_output)
      → accepted / rejected 统计
      → Request.num_computed_tokens 回滚
      → Request.output_token_ids append
      → EngineCoreOutput

OutputProcessor.process_outputs()
  → detokenizer.update(new_token_ids)
  → logprobs_processor.update_from_output()
  → RequestOutput / CompletionOutput
```

关键边界：

```text
RejectionSampler：决定哪些 token 是真实输出。
ModelRunnerOutput：把真实输出 token list 交给 Scheduler。
Scheduler：把真实输出落到 Request 状态。
OutputProcessor：把已经落账的 token 转成用户可见输出。
```

---

## 3. RejectionSampler 输出在进入 Scheduler 前已经被过滤

`RejectionSampler.__call__()` 返回的是 `SamplerOutput`：

```python
@dataclass(slots=True)
class SamplerOutput:
    sampled_token_ids: torch.Tensor
    logprobs_tensors: LogprobsTensors | None
```

spec decode 下，`sampled_token_ids` 的形状是：

```text
[num_reqs, num_speculative_steps + 1]
```

其中：

```text
真实 token id：accepted / recovered / bonus
-1：padding，或者 rejected 后不再使用的位置
```

在 Scheduler 看到之前，Worker 侧会先做一次截断。`AsyncOutput.get_output()` 中：

```python
sampled_token_ids: list[list[int]] = self.sampled_token_ids.tolist()
num_sampled_tokens: list[int] = self.num_sampled_tokens_np.tolist()
for token_ids, num_tokens in zip(sampled_token_ids, num_sampled_tokens):
    del token_ids[num_tokens:]
self.model_runner_output.sampled_token_ids = sampled_token_ids
```

`num_sampled` 由 Worker 侧 `get_num_sampled_and_rejected()` 从 logits 行数与采样数推出：

```python
num_rejected = num_logits - num_sampled
num_rejected = tl.where(is_chunked_prefilling, 0, num_rejected)
```

也就是说：

```text
Scheduler.update_from_output() 看不到 -1 padding。
它看到的是每个请求本轮真实有效的 generated_token_ids。
```

---

## 4. ModelRunnerOutput 是 Scheduler 的回收凭证

`ModelRunnerOutput` 定义在 `vllm/v1/outputs.py`，核心字段：

```python
@dataclass(slots=True)
class ModelRunnerOutput:
    req_ids: list[str]
    sampled_token_ids: list[list[int]] = field(default_factory=list)
    logprobs: LogprobsLists | None = None
    prompt_logprobs_dict: dict[str, LogprobsTensors | None] = ...
    prompt_token_id_logprobs_dict: dict[str, torch.Tensor] = ...
    pooler_output: list[torch.Tensor | None] | None = None
    kv_connector_output: KVConnectorOutput | None = None
    ec_connector_output: ECConnectorOutput | None = None
    num_nans_in_logits: dict[str, int] | None = None
    cudagraph_stats: CUDAGraphStat | None = None
    num_drafted_tokens_per_req: list[int] | None = None
    num_verified_tokens_per_req: list[int] | None = None
    aux_output_connector_output: dict[str, AuxRequestOutput] | None = None
    aux_dropped_objects: list[str] | None = None
    sampling_masks: SamplingMaskLists | None = None
    iteration_records: list[SchedulerIterationDetails] = field(default_factory=list)
```

和 spec decode 输出回收最相关的是：

| 字段 | 用途 |
|---|---|
| `req_ids` | ModelRunner 输出时的 batch 请求顺序，Scheduler 据此建立 req_id → 行号映射 |
| `sampled_token_ids` | 每个请求本轮真实生成 token list，spec decode 下长度可大于 1 |
| `logprobs` | 与生成 token 对齐的 sample logprobs |
| `prompt_logprobs_dict` | 每个请求的 prompt logprobs |
| `prompt_token_id_logprobs_dict` | 指定 token 的 prompt logprobs |
| `num_drafted_tokens_per_req` | 每请求本轮提出的 draft 数（-1 槽位不算） |
| `num_verified_tokens_per_req` | 每请求本轮真正送去验证的 draft 数 |
| `kv_connector_output` | KV connector 回传，包括 invalid blocks / transfer stats |
| `aux_output_connector_output` | auxiliary 输出（如 routed experts） |

构造位置在 `sample_tokens()` 中：

```python
model_runner_output = ModelRunnerOutput(
    req_ids=input_batch.req_ids,
    sampled_token_ids=None,
    prompt_logprobs_dict=prompt_logprobs_dict,
    prompt_token_id_logprobs_dict=prompt_token_id_logprobs_dict,
    cudagraph_stats=cudagraph_stats,
)
...
async_output = AsyncOutput(
    model_runner_output=model_runner_output,
    sampler_output=sampler_output,
    num_sampled_tokens=num_sampled,
    ...
    num_drafted_tokens_per_req=num_drafted_tokens_per_req,
    num_verified_tokens_per_req=num_verified_tokens_per_req,
    ...
)
```

这里有两个重要点：

```text
1. sampled_token_ids 最终是 Python list[list[int]]，不是 GPU tensor。
2. req_ids 是输出 snapshot，避免 async scheduling 下 input_batch 后续变化影响回收。
```

---

## 5. async scheduling 下 ModelRunnerOutput 何时填 sampled_token_ids

V2 runner 的采样输出统一走 `AsyncOutput`：构造时在独立 stream 上异步 D2H 拷贝，`get_output()` 时才使用真实值。

```python
with stream(copy_stream, main_stream):
    copy_stream.wait_stream(main_stream)

    self.sampled_token_ids = async_copy_to_np(sampler_output.sampled_token_ids)
    ...
    self.num_sampled_tokens_np = async_copy_to_np(num_sampled_tokens)
    self.num_drafted_tokens_per_req_np = (
        async_copy_to_np(num_drafted_tokens_per_req)
        if num_drafted_tokens_per_req is not None
        else None
    )
    ...
    self.copy_event.record(copy_stream)
```

`get_output()` 中：

```python
self.copy_event.synchronize()
...
sampled_token_ids: list[list[int]] = self.sampled_token_ids.tolist()
num_sampled_tokens: list[int] = self.num_sampled_tokens_np.tolist()
for token_ids, num_tokens in zip(sampled_token_ids, num_sampled_tokens):
    del token_ids[num_tokens:]
self.model_runner_output.sampled_token_ids = sampled_token_ids
if self.num_drafted_tokens_per_req_np is not None:
    num_drafted = self.num_drafted_tokens_per_req_np.tolist()
    num_verified = self.num_verified_tokens_per_req_np.tolist()
    self.model_runner_output.num_drafted_tokens_per_req = num_drafted
    self.model_runner_output.num_verified_tokens_per_req = num_verified
```

所以：

```text
无论哪种调度模式，Scheduler.update_from_output() 最终拿到的 ModelRunnerOutput 都已经是可消费的 CPU 结构，且 draft 计数已就位。
```

---

## 6. EngineCore 何时调用 update_from_output

同步 `EngineCore.step()` 中：

```python
scheduler_output = self.scheduler.schedule(self._should_throttle_prefills())
future = self.model_executor.execute_model(scheduler_output, non_block=True)
grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)
with self.log_error_detail(scheduler_output):
    model_output = self._wait_for_output(future)
    if model_output is None:
        model_output = self.model_executor.sample_tokens(grammar_output)

self._process_aborts_queue()
engine_core_outputs = self.scheduler.update_from_output(
    scheduler_output, model_output
)
```

这说明：

```text
1. SchedulerOutput 是本轮调度计划；
2. ModelRunnerOutput 是本轮执行结果；
3. update_from_output() 用这两个对象做对账。
```

batch queue 路径也一样，模型输出回来后调用：

```python
engine_core_outputs = self.scheduler.update_from_output(
    scheduler_output, model_output
)
```

---

## 7. update_from_output 的入口和输入拆包

入口签名：

```python
def update_from_output(
    self,
    scheduler_output: SchedulerOutput,
    model_runner_output: ModelRunnerOutput,
) -> dict[int, EngineCoreOutputs]:
```

开头拆出：

```python
sampled_token_ids = model_runner_output.sampled_token_ids
logprobs = model_runner_output.logprobs
prompt_logprobs_dict = model_runner_output.prompt_logprobs_dict
prompt_token_id_logprobs_dict = (
    model_runner_output.prompt_token_id_logprobs_dict
)
num_scheduled_tokens = scheduler_output.num_scheduled_tokens
num_drafted_tokens_per_req = model_runner_output.num_drafted_tokens_per_req
num_verified_tokens_per_req = model_runner_output.num_verified_tokens_per_req
pooler_outputs = model_runner_output.pooler_output
num_nans_in_logits = model_runner_output.num_nans_in_logits
kv_connector_output = model_runner_output.kv_connector_output
ec_connector_output = model_runner_output.ec_connector_output
cudagraph_stats = model_runner_output.cudagraph_stats
```

这些字段后面分别用于：

```text
sampled_token_ids：输出 token 回收。
num_drafted_tokens_per_req / num_verified_tokens_per_req：spec decode 统计。
logprobs：生成 token logprobs 切片。
prompt_logprobs_dict / prompt_token_id_logprobs_dict：prompt logprobs 回传。
num_scheduled_tokens：遍历本轮调度请求。
pooler_outputs：pooling 请求输出。
kv_connector_output：KV transfer / invalid block 处理。
cudagraph_stats / perf_stats：统计输出。
```

---

## 8. update_from_output 先处理 deferred frees 和 KV invalid blocks

### 8.1 deferred block free

如果启用了延迟释放 KV blocks：

```python
if self.defer_block_free and scheduler_output.total_num_scheduled_tokens > 0:
    self.processed_step_seq += 1
    self._drain_deferred_frees()
    self._drain_deferred_loads()
```

含义：

```text
到 update_from_output 时，本轮及更早 GPU writes 已完成，
可以安全把之前 deferred 的 blocks 还回池子，并启动被 fence 的 async loads。
```

spec decode 一轮可能写多个 KV slots，因此 async / KV connector 下尤其需要这个 fence。

### 8.2 invalid KV blocks

如果 KV connector 报告外部 KV 加载失败：

```python
if kv_connector_output and kv_connector_output.failed_recving:
    failed_kv_load_req_ids.update(
        self._handle_failed_recving(kv_connector_output.failed_recving)
    )
if kv_connector_output and kv_connector_output.invalid_block_ids:
    failed_kv_load_req_ids.update(
        self._handle_invalid_blocks(
            kv_connector_output.invalid_block_ids,
            num_scheduled_tokens,
        )
    )
```

这不是 spec decode 专属，但和输出回收顺序有关：

```text
如果请求的 KV load 失败，它可能被跳过本轮 token 回收，
转而触发 recompute 或 finish error。
```

---

## 9. Scheduler 如何定位每个请求的 generated_token_ids

`update_from_output()` 先建立输出行映射：

```python
# The worker's output order follows its batch, not num_scheduled_tokens.
req_indices = {
    req_id: i for i, req_id in enumerate(model_runner_output.req_ids)
}
```

遍历本轮调度请求：

```python
for req_id, num_tokens_scheduled in num_scheduled_tokens.items():
    ...
    req_index = req_indices[req_id]
    generated_token_ids = (
        sampled_token_ids[req_index] if sampled_token_ids else []
    )
```

这里不要直接假设 Scheduler 的 dict 顺序等于 Worker batch 顺序。

正确对齐依赖：

```text
req_id → model_runner_output.req_ids 的位置 → sampled_token_ids[index]
```

这就是 `ModelRunnerOutput.req_ids` 必须存在且保持 batch 顺序的原因。

如果 request 已经在执行过程中被 abort / finish：

```python
if request is None or request.is_finished():
    # The request is already finished. This can happen if the
    # request is aborted while the model is executing it (e.g.,
    # in pipeline parallelism or in async scheduling).
    continue
```

也就是说：

```text
模型可能已经返回了某个请求的 token，
但如果请求执行期间被 abort，Scheduler 不再把这些 token 落账。
```

---

## 10. scheduled_spec_decode_tokens 是 accepted / rejected 统计的另一半

取完 `generated_token_ids` 后，Scheduler 取本轮调度的 draft tokens：

```python
scheduled_spec_token_ids = (
    scheduler_output.scheduled_spec_decode_tokens.get(req_id)
)
```

两个对象的语义不同：

| 对象 | 来源 | 含义 |
|---|---|---|
| `scheduled_spec_token_ids` | SchedulerOutput | 本轮交给 target model 验证的 draft tokens |
| `generated_token_ids` | ModelRunnerOutput | RejectionSampler 后真正输出的 tokens |

可以理解为：

```text
scheduled_spec_token_ids：本轮候选。
generated_token_ids：候选验证后的结果。
```

Scheduler 的回收逻辑就是用这两个 list 做对账。

注意 `scheduled_spec_token_ids` 里也可能出现 -1：`schedule()` 为了保住 uniform decode 的 CUDA graph，会把新建 decode 请求补齐成 `1 + num_spec_tokens` 行：

```python
if pad_spec_decode:
    assert num_new_tokens == 1 + self.num_spec_tokens
    scheduled_spec_decode_tokens[request_id] = [
        -1
    ] * self.num_spec_tokens
```

这些占位不会成为 accepted token，因此会被算进 rejected 数。

---

## 11. accepted / rejected 数如何计算

如果本轮有 scheduled spec tokens，并且有输出：

```python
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

通常 `num_sampled_tokens_per_step = 1`，所以：

```text
len(generated_token_ids)
  = accepted draft token 数
    + 1 个 recovered / bonus / normal sampled token
```

因此：

```text
num_accepted = max(len(generated_token_ids) - 1, 0)
num_rejected = len(scheduled_spec_token_ids) - num_accepted
```

为什么要减 `num_sampled`？

```text
因为 generated_token_ids 的最后一个 token 通常不是“被接受的 draft token”：

- draft 被拒绝时，它是 recovered / replacement token；
- draft 全接受时，它是 bonus token；
- 无 draft 或特殊场景下，它是普通 sampled token。
```

---

## 12. 为什么 Scheduler 不需要知道每个 token 的标签

`generated_token_ids` 里没有显式标记：

```text
这个 token 是 accepted draft；
这个 token 是 recovered；
这个 token 是 bonus。
```

Scheduler 只根据长度推断 accepted / rejected 数。

原因是 RejectionSampler 的输出形态有固定规则：

```text
部分接受：
  [accepted draft prefix..., recovered token]

全部接受：
  [all accepted draft tokens..., bonus token]
```

所以只要知道：

```text
本轮验证了几个 draft tokens；
最终输出了几个 tokens；
每步正常 sample 几个 tokens；
```

就能得到：

```text
accepted draft 数；
rejected draft 数。
```

这是一种紧凑协议：

```text
RejectionSampler 不传 accepted bitmap；
Scheduler 用输出长度和 scheduled draft 长度恢复统计。
```

---

## 13. rejected tokens 如何回滚 num_computed_tokens

Scheduler 在 `_update_after_schedule()` 中已经乐观推进过：

```text
request.num_computed_tokens += num_scheduled_tokens[req_id]
request.num_in_flight_tokens += num_scheduled_tokens[req_id]
```

所以如果 draft 被拒绝，必须回滚。

`update_from_output()` 中：

```python
# Rejections roll back num_computed_tokens (and, under async
# scheduling, num_output_placeholders, which covers the spec
# tokens). A stale rejection count predates the preemption
# rollback and must not apply.
if not output_is_stale:
    if request.num_computed_tokens > 0:
        request.num_computed_tokens -= num_rejected
    if request.num_output_placeholders > 0:
        request.num_output_placeholders -= num_rejected
```

含义：

```text
被拒绝的 draft tokens 虽然本轮 target forward 可能计算过，
但它们不能成为真实上下文进度，
所以下一轮 Scheduler 不能从这些 rejected token 后面继续。
```

这和 `07_kv_cache_and_num_computed_tokens.md` 的核心原则一致：

```text
draft token 可以被计算，
但只有 accepted / finalized token 才能推进真实进度。
```

---

## 14. async placeholders 也要按 rejected 数回滚

async scheduling 下，`num_output_placeholders` 也会包含 spec tokens 的占位。`AsyncScheduler._update_after_schedule()` 中：

```python
request.num_output_placeholders += (
    self.num_sampled_tokens_per_step + cur_num_spec_tokens
)
request.num_output_placeholder_steps += 1
```

因此回收时：

```python
if request.num_output_placeholders > 0:
    request.num_output_placeholders -= num_rejected
```

原因：

```text
Scheduler 可能提前为下一步输出占住位置，
但 rejected draft tokens 不会成为真实输出，
因此对应 placeholder 也必须释放 / 回退。
```

否则会导致：

```text
1. request.num_tokens_with_spec / num_computed_tokens 计算偏大；
2. 后续 positions 偏移；
3. structured output / encoder cache free 判断错误；
4. async spec decode 下一轮继续基于错误 token 边界调度。
```

与 placeholder 配套的还有一个 step 计数：

```python
if (not output_is_stale and request.num_output_placeholder_steps > 0) and (
    generated_token_ids or scheduled_spec_token_ids
):
    # Not a prefill chunk, so this step added placeholders.
    request.num_output_placeholder_steps -= 1
```

它记录“还有几个在途 step 的 placeholder 没有对账”，用于判断请求是否还能继续被调度。

---

## 15. spec decode stats 如何更新

Scheduler 会在回滚后更新 speculative decoding 统计：

```python
spec_decoding_stats = self.make_spec_decoding_stats(
    spec_decoding_stats,
    num_draft_tokens=num_draft_tokens,
    num_accepted_tokens=num_accepted,
    num_verified_tokens=num_verified,
)
if request.spec_decode_metrics is not None:
    request.spec_decode_metrics.observe(
        num_draft_tokens=num_draft_tokens,
        num_accepted=num_accepted,
        detailed=self.spec_decode_metrics_level == "detailed",
        num_verified_tokens=num_verified,
    )
```

统计输入包括：

```text
num_draft_tokens：本轮提出的 draft 总数；
num_accepted_tokens：target 接受的 draft 数；
num_verified_tokens：本轮真正送去验证的 draft 数。
```

`num_verified_tokens` 的意义：

```text
adaptive verification / prefill 跳过验证时，
“提出”和“真正验证”的 draft 数会不同；
分开统计才能正确解释 acceptance rate。
```

---

## 16. generated_token_ids 如何正式写入 Request

统计和回滚之后：

```python
new_token_ids = generated_token_ids
...
if new_token_ids:
    new_token_ids, stopped = self._update_request_with_output(
        request, new_token_ids, is_stale=output_is_stale
    )
```

`_update_request_with_output()` 定义在 `Scheduler` 中：

```python
def _update_request_with_output(
    self, request: Request, new_token_ids: list[int], is_stale: bool = False
) -> tuple[list[int], bool]:
    num_new_tokens = len(new_token_ids)
    # Append generated tokens and check for stop. Note that if
    # a request is still being prefilled, we expect the model runner
    # to return empty token ids for the request.
    stopped = False
    for num_new, output_token_id in enumerate(new_token_ids, 1):
        request.append_output_token_ids(output_token_id)

        # Check for stop and update request state.
        # This must be called before we make the EngineCoreOutput.
        stopped = check_stop(request, self.max_model_len)
        if stopped:
            # num_computed_tokens covers all new tokens but the last one.
            # Keep that true after trimming: resumable requests resume from it.
            if not is_stale:
                request.num_computed_tokens -= len(new_token_ids) - num_new
            del new_token_ids[num_new:]  # Trim new tokens if needed.
            break

    if not is_stale and request.num_output_placeholders > 0:
        # Resolve all returned tokens, including those trimmed at a stop.
        request.num_output_placeholders -= num_new_tokens
        assert request.num_output_placeholders >= 0
    return new_token_ids, stopped
```

这一步非常关键：

```text
scheduled_spec_decode_tokens 本身不会直接 append。
只有 generated_token_ids 会进入 Request.output_token_ids。
```

所以：

```text
accepted draft tokens：会进入 output，因为它们在 generated_token_ids 中。
recovered token：会进入 output，因为它替代 rejected draft。
bonus token：会进入 output，因为它是 all accepted 后的额外 target token。
rejected draft tokens：不会进入 output，因为它们不在 generated_token_ids 中。
```

在输出落账后，Scheduler 还会把 finalized 进度提交给 prefix cache：

```python
if (
    not output_is_stale
    and status_before_stop == RequestStatus.RUNNING
    and (
        has_output_placeholders
        or self.num_spec_tokens > 0
        or (
            self.has_mamba_layers
            and not self.scheduler_config.async_scheduling
            and self.cache_config.enable_prefix_caching
        )
    )
):
    # Publish finalized states before retirement or completion.
    self.kv_cache_manager.cache_blocks(
        request,
        request.num_computed_tokens - request.num_in_flight_tokens,
    )
```

---

## 17. 多 token 输出下 stop 如何处理

spec decode 一轮可能返回多个 tokens。

`_update_request_with_output()` 会逐个 append 并逐个检查 stop：

```text
for token in new_token_ids:
  append token
  check_stop()
  if stopped:
    trim 后续 token
    break
```

这意味着：

```text
如果 generated_token_ids = [A, B, C, D]，
但 B 后触发 stop，
Scheduler 会把 C/D 从本轮 new_token_ids 中裁掉。
```

裁剪发生在：

```python
del new_token_ids[num_new:]
```

同时还会同步修正 `num_computed_tokens`：

```python
request.num_computed_tokens -= len(new_token_ids) - num_new
```

这样可以保证：

```text
1. Request.output_token_ids 不包含 stop 之后多余 token；
2. EngineCoreOutput.new_token_ids 和真正提交的 token 一致；
3. num_computed_tokens 与“最后一个 token 不计入”的约定保持一致；
4. OutputProcessor 不需要再理解 spec decode 多 token 裁剪。
```

---

## 18. finish_reason 和 stop_reason 在哪里确定

如果 `_update_request_with_output()` 返回 `stopped=True`：

```python
finish_reason = None
if stopped:
    # Capture finish_reason BEFORE _handle_stopped_request, which may
    # reset the status to WAITING for streaming requests that continue.
    finish_reason = request.get_finished_reason()
    finished = self._handle_stopped_request(request)
    if finished:
        kv_transfer_params, ec_transfer_params = self._free_request(request)
```

`EngineCoreOutput` 里会带：

```python
finish_reason=finish_reason,
stop_reason=request.stop_reason,
```

也就是说：

```text
stop / length / repetition 等结束原因在 Scheduler 侧确定；
OutputProcessor 只把这些字段转换成最终 RequestOutput / CompletionOutput。
```

注意 stop string 的 detokenization 检查还会在 OutputProcessor 侧补充处理，见后文。

---

## 19. structured output grammar 在输出回收后真正推进

如果请求使用 structured output，Scheduler 会在 token 已经写入 request 后推进 grammar：

```python
if new_token_ids and not self.structured_output_manager.accept_tokens(
    request, new_token_ids
):
    logger.error(
        "Unexpected: grammar rejected tokens %s for request %s. "
        "Terminating request.",
        new_token_ids,
        req_id,
    )
    request.status = RequestStatus.FINISHED_ERROR
    request.resumable = False
    stopped = True
```

`StructuredOutputManager.accept_tokens()` 内部只把 reasoning 结束位置之后的 token 交给 grammar：

```python
grammar_start, _ = self._get_constraint_bounds(
    request, new_token_ids, spec_tokens_committed=True
)
# Early return only when no reasoning-end token is present.
# Otherwise, latch structured_req.reasoning_ended.
if grammar_start > len(new_token_ids):
    return True
structured_req.reasoning_ended = True
return grammar.accept_tokens(request.request_id, new_token_ids[grammar_start:])
```

这里推进的是最终 `new_token_ids`，包括：

```text
accepted draft tokens；
recovered token；
bonus token。
```

不包括：

```text
rejected draft tokens。
```

这和 grammar 的状态语义一致：

```text
只有真正成为输出的 token 才能改变 grammar 状态。
```

如果 grammar 拒绝这些已经采样出来的 tokens，说明前面的 `trim_spec_tokens()` / `grammar_bitmask()` / logits row 对齐出现不一致，vLLM 会把请求置为 `FINISHED_ERROR`。

---

## 20. sample logprobs 如何与 spec decode 多 token 输出对齐

如果请求需要 sample logprobs：

```python
if (
    request.sampling_params is not None
    and request.sampling_params.num_logprobs is not None
    and logprobs
):
    num_logprob_positions = len(new_token_ids)
```

之后按 client 汇总：

```python
if num_logprob_positions is not None:
    logprob_rows[request.client_index].append(
        (len(client_outputs), req_index, num_logprob_positions)
    )
```

最后统一 gather：

```python
for client_index, rows in logprob_rows.items():
    assert logprobs is not None
    client_eco = engine_core_outputs[client_index]
    client_eco.packed_logprobs = logprobs.gather_requests(
        rows, len(client_eco.outputs)
    )
```

`LogprobsLists` 支持 spec decode 的不同请求不同输出长度：

```python
class LogprobsLists(NamedTuple):
    logprob_token_ids: np.ndarray
    logprobs: np.ndarray
    sampled_token_ranks: np.ndarray
    cu_num_generated_tokens: list[int] | None = None
```

在 spec decode 下，重点是：

```text
len(new_token_ids) 可能大于 1；
logprobs 必须按实际有效 tokens 数切片；
如果 stop 裁掉了后续 token，logprobs 也只取裁剪后的长度。
```

---

## 21. prompt logprobs 如何回传

Scheduler 从 `ModelRunnerOutput.prompt_logprobs_dict` 取当前请求的 prompt logprobs：

```python
prompt_logprobs_tensors = prompt_logprobs_dict.get(req_id)
prompt_token_id_logprobs = prompt_token_id_logprobs_dict.get(req_id)
```

然后放进 `EngineCoreOutput`：

```python
new_prompt_logprobs_tensors=prompt_logprobs_tensors,
prompt_token_id_logprobs=prompt_token_id_logprobs,
```

prompt logprobs 和 spec decode 输出 token 的关系较弱：

```text
prompt logprobs 属于 prefill / prompt 位置；
spec decode 主要影响 generated token logprobs 的多 token 对齐。
```

---

## 22. routed experts 在 spec decode 下如何截取

routed experts 由 auxiliary output connector 交付，Scheduler 侧不做切片。`update_from_output()` 中：

```python
should_emit_output = bool(
    new_token_ids or pooler_output is not None or stopped
)
if self.aux_output_connector is not None and should_emit_output:
    routed_experts = self.aux_output_connector.take_output(
        request, model_runner_output.aux_output_connector_output
    )
```

`take_output()` 用 finalized token 边界定位本轮可返回的行：

```python
request_output = output[request_id]
token_end = request.num_tokens - 1
local_end = token_end - request_output.token_start
...
return request_output.rows[:local_end]
```

原因：

```text
request.num_tokens 只包含 accepted tokens；
rejected draft 不会进入 finalized 边界；
因此 aux 输出天然只取到真实输出的前缀行。
```

这是 spec decode 影响输出回收的一个细节：

```text
不只是 token 数变了，输出所对应的行范围也不再由“scheduled range 末尾”决定。
```

---

## 23. EngineCoreOutput 是 Scheduler 给前端的正式输出单位

`EngineCoreOutput` 定义在 `vllm/v1/engine/__init__.py`，关键字段：

```python
class EngineCoreOutput(msgspec.Struct, array_like=True, omit_defaults=True, gc=False):
    request_id: str
    new_token_ids: list[int]

    new_prompt_logprobs_tensors: LogprobsTensors | None = None
    pooling_output: torch.Tensor | None = None
    finish_reason: FinishReason | None = None
    stop_reason: int | str | None = None
    events: list[EngineCoreEvent] | None = None
    kv_transfer_params: dict[str, Any] | None = None
    ec_transfer_params: dict[str, Any] | None = None
    trace_headers: Mapping[str, str] | None = None
    prefill_stats: PrefillStats | None = None
    routed_experts: np.ndarray | None = None
    num_nans_in_logits: int = 0
    new_sampling_mask: SamplingMaskLists | None = None
    spec_decode_metrics: RequestSpecDecodeMetrics | None = None
    prompt_token_id_logprobs: torch.Tensor | None = None
    error: RequestError | None = None
    watermarking: bool | None = None
    aux_objects: list[tuple[str, int, int]] | None = None
```

Scheduler 构造位置：

```python
client_outputs.append(
    EngineCoreOutput(
        request_id=req_id,
        new_token_ids=new_token_ids,
        finish_reason=finish_reason,
        new_sampling_mask=new_sampling_mask,
        new_prompt_logprobs_tensors=prompt_logprobs_tensors,
        prompt_token_id_logprobs=prompt_token_id_logprobs,
        pooling_output=pooler_output,
        stop_reason=request.stop_reason,
        events=request.take_events(),
        prefill_stats=prefill_stats,
        spec_decode_metrics=(
            request.spec_decode_metrics
            if finish_reason is not None
            else None
        ),
        kv_transfer_params=kv_transfer_params,
        ec_transfer_params=ec_transfer_params,
        trace_headers=request.trace_headers,
        routed_experts=routed_experts,
        num_nans_in_logits=request.num_nans_in_logits,
        watermarking=watermarking,
        aux_objects=aux_objects,
    )
)
```

注意：

```text
EngineCoreOutput.new_token_ids 已经是 Scheduler 确认后的 token。

它不再携带 scheduled_spec_decode_tokens，
也不再携带 accepted / rejected 的中间信息。
```

另外，sample logprobs 按 client 打包进 `EngineCoreOutputs.packed_logprobs`，不挂在单条 `EngineCoreOutput` 上。

---

## 24. 什么时候不会产生 EngineCoreOutput

Scheduler 只有在请求有实际输出或状态变化时才 append：

```python
should_emit_output = bool(
    new_token_ids or pooler_output is not None or stopped
)
...
if should_emit_output:
    client_outputs.append(EngineCoreOutput(...))
else:
    # Invariant: EngineCore returns no partial prefill outputs.
    assert not prompt_logprobs_tensors
    assert prompt_token_id_logprobs is None
```

因此：

```text
partial prefill 没有生成 token 时，不会给用户发 partial output；
spec decode 如果生成了 token，一次可能在一个 EngineCoreOutput 中携带多个 new_token_ids。
```

---

## 25. EngineCoreOutputs 按 client_index 分组返回

`update_from_output()` 最后把每个 client 的 outputs 包装成：

```python
engine_core_outputs = {
    client_index: EngineCoreOutputs(outputs=outs)
    for client_index, outs in outputs.items()
}
for client_index, rows in logprob_rows.items():
    client_eco = engine_core_outputs[client_index]
    client_eco.packed_logprobs = logprobs.gather_requests(
        rows, len(client_eco.outputs)
    )
```

`EngineCoreOutputs` 定义：

```python
class EngineCoreOutputs(msgspec.Struct, array_like=True, omit_defaults=True, gc=False):
    engine_index: int = 0
    outputs: list[EngineCoreOutput] = []
    scheduler_stats: SchedulerStats | None = None
    timestamp: float = 0.0
    utility_output: UtilityOutput | None = None
    finished_requests: set[str] | None = None
    wave_complete: int | None = None
    start_wave: int | None = None
    weight_version: str | None = None
    packed_logprobs: LogprobsLists | None = None
```

所以回收后输出层级是：

```text
client_index
  → EngineCoreOutputs
      → list[EngineCoreOutput]
          → request_id + new_token_ids + finish/logprobs/metadata
```

---

## 26. OutputProcessor 不需要理解 spec decode 细节

前端 `OutputProcessor.process_outputs()` 入口：

```python
def process_outputs(
    self,
    engine_core_outputs: list[EngineCoreOutput],
    engine_core_timestamp: float | None = None,
    iteration_stats: IterationStats | None = None,
    weight_version: str | None = None,
    packed_logprobs: LogprobsLists | None = None,
    first_output_idx: int = 0,
) -> OutputProcessorOutput:
```

它在循环里取：

```python
new_token_ids = engine_core_output.new_token_ids
pooling_output = engine_core_output.pooling_output
finish_reason = engine_core_output.finish_reason
stop_reason = engine_core_output.stop_reason
```

然后对 generation 请求：

```python
stop_string = req_state.detokenizer.update(
    new_token_ids, finish_reason == FinishReason.STOP
)
...
req_state.logprobs_processor.update_from_output(
    engine_core_output, packed_logprobs, output_idx
)
```

这说明：

```text
OutputProcessor 只看到 Scheduler 已经确认过的 new_token_ids。
它不关心这些 token 是普通 sampler 生成的，还是 spec decode 接受 / recover / bonus 得到的。
```

---

## 27. OutputProcessor 如何处理多 token new_token_ids

`detokenizer.update(new_token_ids, ...)` 可以一次接收多个 token ids。

之后构造输出：

```python
request_output := req_state.make_request_output(
    new_token_ids,
    pooling_output,
    finish_reason,
    stop_reason,
    kv_transfer_params,
    ec_transfer_params,
)
```

`make_request_output()` 中会根据 output kind 决定返回 delta 还是全量。

对于 completion：

```python
output = self._new_completion_output(new_token_ids, finish_reason, stop_reason)
```

`_new_completion_output()` 中：

```python
text = self.detokenizer.get_next_output_text(finished, delta)
if not delta:
    token_ids = self.detokenizer.output_token_ids
```

所以 spec decode 对前端表现为：

```text
一次 EngineCoreOutput 可能带多个 new_token_ids；
DELTA 模式返回这一批新增 token 对应文本；
非 DELTA 模式返回累计 token / 文本。
```

---

## 28. OutputProcessor 侧 logprobs 如何更新

`OutputProcessor` 调用：

```python
req_state.logprobs_processor.update_from_output(
    engine_core_output, packed_logprobs, output_idx
)
```

`LogprobsProcessor.update_from_output()` 会按 output 序号切出本请求的行，并在 stop string 裁剪后丢掉多余行：

```python
if packed_logprobs is not None and self.num_logprobs is not None:
    sample_logprobs = packed_logprobs.slice_request(output_idx)
    num_tokens = len(output.new_token_ids)
    if len(sample_logprobs.logprobs) > num_tokens:
        # Drop the rows of tokens trimmed at a stop string.
        sample_logprobs = sample_logprobs.slice_request(0, num_tokens)
    self._update_sample_logprobs(sample_logprobs)
```

`_update_sample_logprobs()` 的 docstring 特别提到：

```text
Outer lists are only of len > 1 if EngineCore made
>1 tokens in prior step (e.g. in spec decoding).
```

这说明 OutputProcessor 的 logprobs 处理已经支持 spec decode 多 token 输出。

---

## 29. stop string 仍在 OutputProcessor 侧做文本级检查

Scheduler 的 `check_stop()` 处理 token 级 / 长度等停止逻辑。

OutputProcessor 还会在 detokenize 后检查 stop string：

```python
num_prev_tokens = req_state.detokenizer.num_output_tokens()
stop_string = req_state.detokenizer.update(
    new_token_ids, finish_reason == FinishReason.STOP
)
if stop_string:
    finish_reason = FinishReason.STOP
    stop_reason = stop_string
    self._trim_surplus_tokens(
        req_state, engine_core_output, num_prev_tokens
    )
```

这说明：

```text
Scheduler 确认 token 序列；
OutputProcessor 可以基于 detokenized text 进一步确认 stop string，
并把文本层面多出来的 token 从请求输出中裁掉。
```

即使 spec decode 一次返回多个 tokens，也会作为一个连续 token 序列交给 detokenizer。

---

## 30. 下一轮 draft tokens 的写回发生在 post_step

同步 scheduling 下，输出回收之后，EngineCore 的 `post_step()` 会拿下一轮 draft tokens：

```python
# When using async scheduling we can't get draft token ids in advance,
# so we update draft token ids in the worker process and don't
# need to update draft token ids here.
if self.check_for_draft_tokens and not self.async_scheduling and model_executed:
    draft_token_ids = self.model_executor.take_draft_token_ids()
    if draft_token_ids is not None:
        self.scheduler.update_draft_token_ids(draft_token_ids)
```

这和 `update_from_output()` 是两个方向：

```text
update_from_output():
  ModelRunnerOutput.sampled_token_ids
    → Request.output_token_ids

update_draft_token_ids():
  DraftTokenIds
    → Request.spec_token_ids
```

所以完整闭环是：

```text
本轮输出落账
  → request.output_token_ids 更新
  → drafter 基于新上下文生成下一轮 draft
  → request.spec_token_ids 更新
  → 下一轮 schedule 消费 draft
```

---

## 31. batch queue / structured output 下的 deferred draft 修正

batch queue 路径中，如果采样被 deferred，EngineCore 会在计算 grammar bitmask 前先修正 scheduled spec tokens：

```python
if deferred_scheduler_output.has_structured_output_spec_decode:
    draft_token_ids = self.model_executor.take_draft_token_ids()
    if draft_token_ids is not None:
        # Update the draft token ids in the scheduler output while
        # preserving the worker-provided draft slots.
        self.scheduler.update_draft_token_ids_in_output(
            draft_token_ids, deferred_scheduler_output
        )
# We now have the tokens needed to compute the bitmask for the
# deferred request. Get the bitmask and call sample tokens.
grammar_output = self.scheduler.get_grammar_bitmask(
    deferred_scheduler_output
)
future = self.model_executor.sample_tokens(grammar_output, non_block=True)
```

`update_draft_token_ids_in_output()` 不是写 `Request.spec_token_ids`，而是直接修正已经生成的 `SchedulerOutput.scheduled_spec_decode_tokens`。

关键逻辑：

```python
orig_num_spec_tokens = len(placeholder_spec_tokens)
# Trim drafts to scheduled number of spec tokens
# (needed for chunked prefill case for example).
del spec_token_ids[orig_num_spec_tokens:]
# Preserve draft slots; rejection sampling handles grammar violations.
# Pad to original number of spec tokens.
spec_token_ids.extend([-1] * (orig_num_spec_tokens - len(spec_token_ids)))

sched_spec_tokens[req_id] = spec_token_ids
```

这对输出回收的影响是：

```text
被裁掉/补齐为 -1 的 draft slot 不会产生 accepted token，
因此会计入 num_rejected；
而 acceptance 统计使用 Worker 上报的 num_drafted / num_verified。
```

---

## 32. 示例：全部 draft 被接受

假设本轮：

```text
scheduled_spec_token_ids = [A, B, C]
bonus token = D
RejectionSampler raw output = [A, B, C, D]
```

截断后：

```text
generated_token_ids = [A, B, C, D]
```

Scheduler 计算：

```text
num_draft_tokens = 3
num_sampled = 1
num_accepted = len([A,B,C,D]) - 1 = 3
num_rejected = 3 - 3 = 0
```

落账：

```text
num_computed_tokens 不回滚；
Request.output_token_ids append [A, B, C, D]；
grammar 推进 [A, B, C, D] 中 reasoning 之后的部分；
EngineCoreOutput.new_token_ids = [A, B, C, D]。
```

语义：

```text
A/B/C 是 accepted draft；
D 是 bonus token；
四个 token 都成为正式输出。
```

---

## 33. 示例：部分接受后拒绝

假设本轮：

```text
scheduled_spec_token_ids = [A, B, C]
A/B accepted
C rejected
recovered token = X
RejectionSampler raw output = [A, B, X, -1]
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
num_rejected = 3 - 2 = 1
```

落账：

```text
request.num_computed_tokens -= 1；
request.num_output_placeholders -= 1（如果 async placeholder 存在）；
Request.output_token_ids append [A, B, X]；
EngineCoreOutput.new_token_ids = [A, B, X]。
```

语义：

```text
A/B 是 accepted draft；
C 不进入输出；
X 是 target / residual distribution 采出的替代 token。
```

---

## 34. 示例：第一个 draft 就拒绝

假设本轮：

```text
scheduled_spec_token_ids = [A, B, C]
A rejected
recovered token = X
RejectionSampler raw output = [X, -1, -1, -1]
```

截断后：

```text
generated_token_ids = [X]
```

Scheduler 计算：

```text
num_accepted = len([X]) - 1 = 0
num_rejected = 3 - 0 = 3
```

落账：

```text
request.num_computed_tokens -= 3；
Request.output_token_ids append [X]；
rejected draft A/B/C 都不会进入 output。
```

这说明：

```text
即使 target model 本轮验证了多个 draft 位置，
只要第一个 draft 被拒绝，真实输出也只包含 recovered token。
```

---

## 35. 示例：spec decode 输出中途触发 stop

假设：

```text
generated_token_ids = [A, B, C, D]
B 触发 stop
```

`_update_request_with_output()` 行为：

```text
append A，未 stop；
append B，触发 stop；
num_computed_tokens -= 2；
裁掉 C/D。
```

最终：

```text
new_token_ids = [A, B]
EngineCoreOutput.new_token_ids = [A, B]
finish_reason = request.get_finished_reason()
```

注意：

```text
accepted / rejected 数的统计发生在裁剪前，
输出给用户的 new_token_ids 是裁剪后的正式 token，
num_computed_tokens 也会相应扣掉被裁掉的 token。
```

这通常没问题，因为 stop 后请求结束，后续 token 不再对用户可见；请求清理和 KV 释放由 finish 逻辑处理。

---

## 36. 示例：mixed batch 中无 draft 请求

如果整个 batch 有 spec decode metadata，但某个请求本轮没有 draft tokens：

```text
scheduled_spec_token_ids = None 或 []
generated_token_ids = [T]
```

Scheduler 不进入 accepted / rejected 统计分支：

```text
不计算 num_accepted / num_rejected；
不回滚 num_computed_tokens；
直接 append [T]。
```

这让 mixed batch 可以统一走 `ModelRunnerOutput.sampled_token_ids`，但只有有 `scheduled_spec_decode_tokens[req_id]` 的请求才执行 spec decode 回滚逻辑。

---

## 37. KV connector 输出回收和 spec decode 的关系

`ModelRunnerOutput.kv_connector_output` 在 `update_from_output()` 中有几类作用：

```text
1. invalid_block_ids：触发 computed token 回退 / recompute / error；
2. failed_recving：声明式失败，可能直接回退到 num_computed_tokens = 0；
3. transfer finished：更新 scheduler-side connector 状态；
4. kv_connector_stats：合并到 Scheduler stats；
5. kv_transfer_params：请求结束时随 EngineCoreOutput 回前端；
6. mrope_position_deltas：记录到 request 供后续使用。
```

和 spec decode 的共同点：

```text
它们都会影响 num_computed_tokens / KV block 生命周期。
```

不同点：

```text
spec decode 回滚来自 target 对 draft 的接受 / 拒绝；
KV invalid 回退来自外部 KV load failure。
```

---

## 38. Scheduler 与 OutputProcessor 的职责边界

### 38.1 Scheduler 负责

```text
读取 ModelRunnerOutput；
按 req_ids 顺序对齐 batch 行；
计算 accepted / rejected；
回滚 num_computed_tokens / placeholders；
append Request.output_token_ids；
检查 stop / finish；
推进 structured output grammar；
切分 prompt logprobs / 打包 sample logprobs；
清理 finished request / KV blocks；
构造 EngineCoreOutput。
```

### 38.2 OutputProcessor 负责

```text
接收 EngineCoreOutput；
detokenize new_token_ids；
处理 stop string 并裁剪多余 token；
累积 sample / prompt logprobs；
组装 RequestOutput / CompletionOutput；
处理 streaming / queue / final-only 输出策略。
```

边界一句话：

```text
Scheduler 消化 spec decode 语义，OutputProcessor 消费普通的 confirmed token stream。
```

---

## 39. 容易混淆的点

### 39.1 `sampled_token_ids` 是 draft tokens 吗？

不是。

`ModelRunnerOutput.sampled_token_ids` 是 RejectionSampler 后的真实输出：

```text
accepted draft tokens + recovered / bonus token。
```

原始待验证 draft tokens 在：

```text
SchedulerOutput.scheduled_spec_decode_tokens。
```

### 39.2 rejected draft 会出现在 Scheduler 的 generated_token_ids 里吗？

不会。

rejected 后的位置在 `SamplerOutput.sampled_token_ids` 中是 `-1` padding，`AsyncOutput.get_output()` 会按 `num_sampled` 截断整行。

### 39.3 Scheduler 是否知道哪个 token 是 bonus？

没有显式标签。

Scheduler 通过：

```text
len(generated_token_ids) - num_sampled_tokens_per_step
```

推断 accepted draft 数。

### 39.4 为什么不直接让 RejectionSampler 更新 Request？

因为 RejectionSampler 在 Worker / ModelRunner 侧，只负责采样和验证。

Request 的权威状态在 Scheduler 侧，包括：

```text
output_token_ids；
num_computed_tokens；
finish status；
KV block lifecycle；
grammar 状态。
```

所以必须由 Scheduler 统一落账。

### 39.5 OutputProcessor 会区分 accepted / recovered / bonus 吗？

不会。

到 OutputProcessor 时，这些差异已经被 Scheduler 消化成：

```text
EngineCoreOutput.new_token_ids
finish_reason
stop_reason
packed_logprobs 中的对应行
```

### 39.6 logprobs 为什么要按 output 序号切片？

因为 spec decode 下每个请求本轮输出 token 数可能不同，且 logprobs 现在按 client 打包成 `packed_logprobs`。

`packed_logprobs.slice_request(output_idx)` 用 `EngineCoreOutput` 在 client 输出列表中的序号定位行；`len(new_token_ids)` 决定保留多少个位置。

---

## 40. 从“回答问题”的角度总结

如果要问：

```text
Scheduler 如何回收 spec decode 输出？
```

可以回答：

```text
Worker 侧 RejectionSampler 会把 target model 验证后的结果整理成每个请求的 sampled_token_ids：它只包含 accepted draft tokens，以及拒绝时的 recovered token 或全接受时的 bonus token。-1 padding 和 rejected draft tokens 在 AsyncOutput.get_output() 按 num_sampled 截断每行时被丢弃，最终进入 ModelRunnerOutput.sampled_token_ids；同时 ModelRunnerOutput 还带着每请求的 num_drafted_tokens_per_req / num_verified_tokens_per_req。

EngineCore 拿到 ModelRunnerOutput 后调用 Scheduler.update_from_output(scheduler_output, model_output)。Scheduler 先按 model_runner_output.req_ids 建 req_id → 行号映射，取 generated_token_ids，再读取 scheduler_output.scheduled_spec_decode_tokens 中本轮验证的 draft tokens。若存在 spec tokens，则用 len(generated_token_ids) - num_sampled_tokens_per_step 推出 accepted draft 数，用 scheduled draft 总数减 accepted 数得到 rejected 数，并把 rejected 数从 request.num_computed_tokens 和 async num_output_placeholders 中减掉；stale 输出不参与这次回滚。

随后 Scheduler 把 generated_token_ids 逐个 append 到 Request.output_token_ids，并在每个 token 后检查 stop。如果中途 stop，会裁掉后续 token，并同步修正 num_computed_tokens / placeholders。对 structured output 请求，Scheduler 用最终 new_token_ids 调用 structured_output_manager.accept_tokens() 推进 grammar。最后 Scheduler 打包 logprobs、通过 auxiliary connector 取 routed experts，构造 EngineCoreOutput。OutputProcessor 只消费 EngineCoreOutput.new_token_ids 与 EngineCoreOutputs.packed_logprobs，做 detokenize、stop string 检查、logprobs 累积和 RequestOutput 组装，不再关心 token 来自普通 decode 还是 spec decode。
```

职责关系可以概括为：

```text
SchedulerOutput.scheduled_spec_decode_tokens：本轮验证了哪些 draft。
ModelRunnerOutput.sampled_token_ids：验证后真正输出哪些 token。
Scheduler.update_from_output()：根据两者计算 accepted/rejected 并落账。
EngineCoreOutput.new_token_ids：已经确认、可交给前端的 token stream。
OutputProcessor：把 confirmed token stream 转成用户输出。
```

---

## 41. 最关键流程图

```text
Worker / ModelRunner

GPUModelRunner.sample() / RejectionSampler.__call__()
  → SamplerOutput.sampled_token_ids
      [accepted..., recovered/bonus, -1 padding]
  → AsyncOutput(...)
      ├─ async D2H copy of sampled_token_ids / num_sampled /
      │  num_drafted_tokens_per_req / num_verified_tokens_per_req
      └─ get_output()
           → 按 num_sampled 截断每行
           → ModelRunnerOutput(
                req_ids,
                sampled_token_ids=valid_sampled_token_ids,
                logprobs,
                prompt_logprobs_dict,
                num_drafted_tokens_per_req,
                num_verified_tokens_per_req,
                ...
             )
```

```text
EngineCore

scheduler_output = Scheduler.schedule()
model_output = model_executor.execute_model/sample_tokens(...)
Scheduler.update_from_output(scheduler_output, model_output)
```

```text
Scheduler.update_from_output()

req_indices = {req_id: i for i, req_id in enumerate(model_runner_output.req_ids)}
for req_id in scheduler_output.num_scheduled_tokens:
  req_index = req_indices[req_id]
  generated_token_ids = sampled_token_ids[req_index]
  scheduled_spec_token_ids = scheduler_output.scheduled_spec_decode_tokens.get(req_id)

  if scheduled_spec_token_ids:
    num_draft_tokens = num_drafted_tokens_per_req[req_index]
    num_verified = num_verified_tokens_per_req[req_index]
    num_accepted = max(len(generated_token_ids) - num_sampled, 0)
    num_rejected = len(scheduled_spec_token_ids) - num_accepted
    request.num_computed_tokens -= num_rejected
    request.num_output_placeholders -= num_rejected

  new_token_ids = generated_token_ids
  new_token_ids, stopped = _update_request_with_output(request, new_token_ids)

  if structured output:
    structured_output_manager.accept_tokens(request, new_token_ids)

  num_logprob_positions = len(new_token_ids)
  routed_experts = aux_output_connector.take_output(...)
  EngineCoreOutput(new_token_ids, finish_reason, ...)

# 按 client 打包
client_eco.packed_logprobs = logprobs.gather_requests(rows, len(client_eco.outputs))
```

```text
OutputProcessor

EngineCoreOutput.new_token_ids
  → detokenizer.update()
  → LogprobsProcessor.update_from_output(engine_core_output, packed_logprobs, output_idx)
  → RequestOutput / CompletionOutput
```

---

## 42. 最关键对象关系

```text
SchedulerOutput.scheduled_spec_decode_tokens
  本轮从 Request.spec_token_ids 消费出来、交给 target model 验证的 draft tokens。

ModelRunnerOutput.sampled_token_ids
  RejectionSampler 验证后的真实输出 tokens，已按 num_sampled 截断。

ModelRunnerOutput.req_ids
  Scheduler 从 req_id 找回 sampled_token_ids 行号的唯一可靠映射。

ModelRunnerOutput.num_drafted_tokens_per_req / num_verified_tokens_per_req
  spec decode 统计口径：提出多少 draft、真正验证多少 draft。

Request.num_computed_tokens
  schedule 后乐观推进；update_from_output 后按 rejected draft tokens 回滚。

Request.num_in_flight_tokens
  已调度但输出尚未回收的进度，用来计算 finalized 进度。

Request.num_output_placeholders
  async scheduling 下的输出占位；rejected draft tokens 也要从这里回滚。

Request.output_token_ids
  只 append generated_token_ids，不 append rejected draft。

EngineCoreOutput.new_token_ids
  Scheduler 确认后的本轮新增 tokens，是 OutputProcessor 的输入。

EngineCoreOutputs.packed_logprobs
  按 client 打包的 sample logprobs，spec decode 下对齐不同请求不同生成长度。

StructuredOutputManager.accept_tokens
  bitmask 阶段临时推进并 rollback；update_from_output 阶段对最终 new_token_ids 永久 accept。
```

---

## 43. 最小心智模型

如果只记一条主线，可以记：

```text
scheduled_spec_decode_tokens 是“本轮猜了什么”，
sampled_token_ids 是“target 验证后真正输出什么”，
Scheduler.update_from_output() 用二者的长度差算 rejected，
先回滚计算进度，再提交真实输出。
```

再压缩成一句话：

```text
Spec decode 输出回收的核心是：过滤 rejected，统计 accepted，回滚进度，提交 confirmed tokens。
```
