# 08. Scheduler 如何消费 ModelRunnerOutput？

源码位置：

- `vllm/v1/core/sched/scheduler.py`
- `vllm/v1/core/sched/output.py`
- `vllm/v1/core/sched/utils.py`
- `vllm/v1/outputs.py`
- `vllm/v1/engine/core.py`
- `vllm/v1/engine/__init__.py`
- `vllm/v1/engine/logprobs.py`
- `vllm/v1/request.py`
- `vllm/v1/structured_output/__init__.py`

本问题关注：`Scheduler.update_from_output()` 如何把 `ModelRunnerOutput` 中的 sampled token、logprobs、pooling output、KV connector output、aux output、cudagraph stats 等执行层结果，连同 request finish 时产生的 KV / EC transfer params，消化回 Scheduler 的 request 状态机，并构造 `EngineCoreOutputs` 返回给 Engine / OutputProcessor。

---

## 1. 一句话回答

`Scheduler.update_from_output()` 不是简单把 worker 结果转发出去，而是 Scheduler 侧的一次“执行结果结算”。

主链路是：

```text
ModelRunnerOutput
  → 处理 failed_recving / invalid blocks
  → 扣减 in-flight token、跳过 stale output
  → 修正 spec decode accepted / rejected token
  → 释放已消费的 encoder inputs
  → append sampled tokens / 检查 stop / pooling / encoder-only
  → 推进 structured output grammar
  → 取 aux output / sampling mask / prompt logprobs / NaN
  → 构造 EngineCoreOutput
  → 聚合为 EngineCoreOutputs，并打包 packed_logprobs
```

所以可以记成：

```text
ModelRunnerOutput 是 Worker 的执行回执；
update_from_output() 是 Scheduler 把回执写回请求状态机的结算点。
```

---

## 2. 它在整条 EngineCore 链路中的位置

`EngineCore.step()` 的主流程是：

```text
Scheduler.schedule()
  → model_executor.execute_model(scheduler_output, non_block=True)
  → scheduler.get_grammar_bitmask(scheduler_output)
  → 等待 model_output
  → 如果 model_output 为 None：
      model_executor.sample_tokens(grammar_output)
  → 处理 abort queue
  → scheduler.update_from_output(scheduler_output, model_output)
  → attach iteration details / weight version
```

如果开启 batch queue / async scheduling，`step_with_batch_queue()` 也会在拿到 worker future 后调用同一个入口：

```text
future, scheduler_output, exec_model_fut = batch_queue.pop()
  → 等待 model_output
  → _process_aborts_queue()
  → scheduler.update_from_output(scheduler_output, model_output)
```

关键点：

```text
SchedulerOutput：Scheduler → Worker，告诉 Worker 本轮跑什么；
ModelRunnerOutput：Worker → Scheduler，告诉 Scheduler 本轮实际产出了什么；
EngineCoreOutputs：Scheduler → Engine / frontend，告诉上层本轮可以发送什么。
```

---

## 3. update_from_output 的输入输出

入口定义：

```python
def update_from_output(
    self,
    scheduler_output: SchedulerOutput,
    model_runner_output: ModelRunnerOutput,
) -> dict[int, EngineCoreOutputs]:
```

### 3.1 输入一：SchedulerOutput

`SchedulerOutput` 是本轮调度计划，定义在 `vllm/v1/core/sched/output.py`。

关键字段：

```text
scheduled_new_reqs
scheduled_cached_reqs
num_scheduled_tokens
total_num_scheduled_tokens
scheduled_spec_decode_tokens
scheduled_encoder_inputs
finished_req_ids
free_encoder_mm_hashes
encoder_input_updates
iteration_details
preempted_req_ids
has_structured_output_requests
has_structured_output_spec_decode
pending_structured_output_tokens
kv_connector_metadata
has_sync_kv_loads
has_pending_kv_transfers
kv_checksum_scheduled
aux_output_connector_metadata
ec_connector_metadata
new_block_ids_to_zero
kv_cache_block_copies
mamba_prefill_checkpoints
num_spec_tokens_to_schedule
skip_drafts
encoder_cache_events
encoder_cache_epoch
```

在 `update_from_output()` 中最重要的是：

```text
num_scheduled_tokens：本轮每个 request 实际 schedule 了多少 token；
total_num_scheduled_tokens：是否有真实 GPU 写入，影响 deferred free；
scheduled_spec_decode_tokens：本轮给每个 request 带了哪些 draft / spec token；
skip_drafts / num_spec_tokens_to_schedule：本轮实际可用的 draft 计划。
```

### 3.2 输入二：ModelRunnerOutput

`ModelRunnerOutput` 定义在 `vllm/v1/outputs.py`。

核心字段：

```text
req_ids
sampled_token_ids
logprobs
prompt_logprobs_dict
prompt_token_id_logprobs_dict
pooler_output
kv_connector_output
ec_connector_output
num_nans_in_logits
cudagraph_stats
num_drafted_tokens_per_req
num_verified_tokens_per_req
aux_output_connector_output
aux_dropped_objects
sampling_masks
iteration_records
```

其中 `update_from_output()` 会直接取用：

```python
sampled_token_ids = model_runner_output.sampled_token_ids
logprobs = model_runner_output.logprobs
prompt_logprobs_dict = model_runner_output.prompt_logprobs_dict
prompt_token_id_logprobs_dict = model_runner_output.prompt_token_id_logprobs_dict
num_scheduled_tokens = scheduler_output.num_scheduled_tokens
num_drafted_tokens_per_req = model_runner_output.num_drafted_tokens_per_req
num_verified_tokens_per_req = model_runner_output.num_verified_tokens_per_req
pooler_outputs = model_runner_output.pooler_output
num_nans_in_logits = model_runner_output.num_nans_in_logits
kv_connector_output = model_runner_output.kv_connector_output
ec_connector_output = model_runner_output.ec_connector_output
cudagraph_stats = model_runner_output.cudagraph_stats
```

注意：`ModelRunnerOutput` 没有 `req_id_to_index` 字段，Scheduler 会用 `model_runner_output.req_ids` 现建映射。

### 3.3 输出：EngineCoreOutputs

`EngineCoreOutput` 定义在 `vllm/v1/engine/__init__.py`。

它是单个 request 的本轮输出：

```text
request_id
new_token_ids
new_prompt_logprobs_tensors
pooling_output
finish_reason
stop_reason
events
kv_transfer_params
ec_transfer_params
trace_headers
prefill_stats
routed_experts
num_nans_in_logits
mm_cache_miss_hashes
new_sampling_mask
spec_decode_metrics
prompt_token_id_logprobs
error
watermarking
aux_objects
```

`EngineCoreOutputs` 定义在 `vllm/v1/engine/__init__.py`。

它按 client 聚合：

```text
engine_index
outputs: list[EngineCoreOutput]
scheduler_stats
timestamp
utility_output
finished_requests
wave_complete / start_wave
weight_version
packed_logprobs
```

`update_from_output()` 最终返回：

```text
dict[client_index, EngineCoreOutputs]
```

---

## 4. update_from_output 的主流程

可以把源码流程压缩成下面这些步骤：

```text
1. 如果本 step 有 token 或本身是 idle step，清掉 _idle_step；
2. 拆出 ModelRunnerOutput 字段；
3. 处理 aux_output_connector.objects_dropped() / prefill_hold；
4. 如果开启 deferred block free，推进 processed_step_seq 并 drain 可释放 blocks / deferred loads；
5. 收集 perf stats；
6. 先输出已丢弃的 streaming updates；
7. 校验 KV checksums，处理 failed_recving / invalid_block_ids / mrope_position_deltas；
8. 遍历 scheduler_output.num_scheduled_tokens；
9. 扣减 request.num_in_flight_tokens，处理 stale output；
10. 跳过 failed KV load / 已结束请求；
11. 用 req_ids 映射到 model output index，取出 generated_token_ids；
12. 修正 speculative decoding 的 accepted / rejected tokens；
13. 释放已消费的 encoder inputs；
14. append sampled tokens、检查 stop、pooling / encoder-only 结束、推进 grammar；
15. 取 aux output / sampling mask / prompt logprobs / NaN；
16. 构造 EngineCoreOutput；
17. 批量移除 stopped requests，把 resumable / streaming 请求重新入队；
18. 处理 grammar / encoder cache / KV load 等错误请求；
19. 更新 KV / EC connector 状态，收集 stats、KV / EC events；
20. 按 client 聚合 EngineCoreOutputs，打包 packed_logprobs，附加 finished_requests 和 scheduler_stats。
```

对应核心实现：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.update_from_output()`。

---

## 5. 为什么 num_computed_tokens 不是在这里才增加

容易误解的一点是：`update_from_output()` 并不是才开始增加 `request.num_computed_tokens`。

在本轮 `schedule()` 完成后，Scheduler 已经调用 `_update_after_schedule()` 提前推进了 computed token 数：

```python
request.num_computed_tokens += num_scheduled_token
request.num_in_flight_tokens += num_scheduled_token
```

这样做有三个原因：

```text
1. SchedulerOutput 需要保留“本轮原始 schedule 了多少 token”，供 Worker 准备 input ids；
2. Scheduler 可以立刻再次 schedule 仍在 prefill 的请求；
3. 如果后续 spec decode 有 rejected token，再在 update_from_output() 中回退。
```

所以 `update_from_output()` 里的 token 进度更新重点不是“增加 computed tokens”，而是：

```text
- 扣减本轮 in-flight token；
- 根据 rejected spec tokens 回退 num_computed_tokens / num_output_placeholders；
- append 真正接受的 sampled tokens 到 output_token_ids；
- 根据 stop condition 决定 request 是否结束。
```

---

## 6. 第一段：deferred free 和 perf stats

开头先处理 deferred block free：

```python
if self.defer_block_free and scheduler_output.total_num_scheduled_tokens > 0:
    self.processed_step_seq += 1
    self._drain_deferred_frees()
    self._drain_deferred_loads()
```

含义：

```text
只要本轮确实有 GPU step 完成，说明这个 step 以及之前 enqueue 的 GPU 写入都已经完成；
此时可以把之前因 async scheduling / in-flight GPU write 而延迟释放的 KV blocks 真正还给 block pool，
也可以启动被 fence 住的 deferred async loads。
```

释放函数：

```text
_free_request_blocks()
  → 如果 request.last_sched_seq 还大于 processed_step_seq，先 pop blocks 并放入 deferred_frees；
_drain_deferred_frees()
  → 等 fence step 完成后按逆序 free blocks。
```

注意：`defer_block_free` 只在配置了 KV connector、且存在多个 in-flight batch（async scheduling 或 PP）并且是 KV consumer 或 connector 支持 unordered loads 时才会打开。

如果开启 perf metrics，也会在这里收集本 step 的 GPU perf stats：

```text
perf_metrics.get_step_perf_stats_per_gpu(scheduler_output)
```

---

## 7. 第二段：处理 KV load failure / invalid blocks

`update_from_output()` 在进入主循环前处理三类 KV 问题：

```text
kv_connector_output.failed_recving
kv_connector_output.invalid_block_ids
kv_connector_output.mrope_position_deltas
```

### 7.1 failed_recving

```python
if kv_connector_output and kv_connector_output.failed_recving:
    failed_kv_load_req_ids.update(
        self._handle_failed_recving(kv_connector_output.failed_recving)
    )
```

`_handle_failed_recving()` 只处理仍在 `WAITING_FOR_REMOTE_KVS` 的请求：

```text
- recompute 策略下：把 request.num_computed_tokens 清零，加入 failed_recving_kv_req_ids，返回空集合；
- fail 策略下：返回受影响 req ids，后续标记为 FINISHED_ERROR。
```

`failed_recving` 使用 request identity，适用于 block id 在多个 cache group 之间可能重叠的布局。

### 7.2 invalid_block_ids

```python
if kv_connector_output and kv_connector_output.invalid_block_ids:
    failed_kv_load_req_ids.update(
        self._handle_invalid_blocks(
            kv_connector_output.invalid_block_ids,
            num_scheduled_tokens,
        )
    )
```

`KVConnectorOutput.invalid_block_ids` 表示：

```text
某些外部计算或远端加载的 KV blocks 加载失败；
依赖这些 blocks 的 request 不能直接消费本轮 output，必须回退 / 重算 / 失败。
```

`_handle_invalid_blocks()` 会分别扫描：

```text
- async load requests：还在 WAITING_FOR_REMOTE_KVS 的请求（evict_blocks=False）；
- sync running requests：已经在 running 中、可能使用了 invalid block 的请求（evict_blocks=True）。
```

如果模型有多个 KV cache group，block id 不再全局唯一，`_handle_invalid_blocks()` 会直接抛错，要求 connector 改用 `failed_recving` 上报。

核心动作在 `_update_requests_with_invalid_blocks()`：

```text
1. 找到 request block table 中命中 invalid_block_ids 的第一个 block；
2. 把 request.num_computed_tokens 截断到该 block 之前；
3. 统计需要重算的 token 数；
4. 如果不是 recompute 策略，则收集需要 evict 的 blocks（invalid block 及其下游 block）；
5. 返回受影响 request ids。
```

### 7.3 主循环跳过失败请求

主循环开始时有：

```python
if failed_kv_load_req_ids and req_id in failed_kv_load_req_ids:
    continue
```

因为这些请求的 KV 状态已经被判定不可信：

```text
不能 append 本轮 sampled tokens；
不能正常检查 stop；
需要等待后续 recompute，或者直接失败。
```

如果配置不是 recompute policy，循环结束后它们会进入 `error_req_ids`，被 `finish_requests(..., RequestStatus.FINISHED_ERROR)` 标记为错误请求。

### 7.4 mrope_position_deltas

如果 worker 上报了 M-RoPE 位置偏移，Scheduler 会在主循环之前写回 request：

```text
request.mrope_position_delta = delta
```

这样本 step 即使结束并释放该请求，也能把偏移带进 `kv_transfer_params`。

---

## 8. 第三段：aux output / routed experts

`ModelRunnerOutput` 不再直接携带 `routed_experts`。Scheduler 通过 aux output connector 取：

```python
routed_experts = None
if self.aux_output_connector is not None and should_emit_output:
    routed_experts = self.aux_output_connector.take_output(
        request, model_runner_output.aux_output_connector_output
    )
```

同时：

```text
update_from_output() 开头：
  aux_output_connector.objects_dropped(model_runner_output.aux_dropped_objects)

failed KV load 请求：
  aux_output_connector.loads_failed(failed_kv_load_req_ids)
```

`take_output()` 返回本请求对应的 aux 输出，对 routed experts 场景来说就是 `EngineCoreOutput.routed_experts`。

为什么必须在 per-request 输出构造时取：

```text
有些 request 可能就在本轮生成的 token 上停止；
一旦 _free_request() 释放了请求状态，再想回读该请求的 aux / routing 信息就晚了。
```

OutputProcessor 收到 `EngineCoreOutput.routed_experts` 后会追加到 `req_state.routed_experts_chunks`。

---

## 9. 第四段：逐 request 消化输出

主循环遍历：

```python
for req_id, num_tokens_scheduled in num_scheduled_tokens.items():
```

这里遍历的是 `scheduler_output.num_scheduled_tokens`，也就是 Scheduler 本轮确实安排执行的请求；循环内先断言 `num_tokens_scheduled > 0`。

### 9.1 扣减 in-flight token

如果请求还在 `self.requests` 中：

```python
request.num_in_flight_tokens -= num_tokens_scheduled
```

如果 `request.num_stale_output_tokens > 0`，说明这是被抢占后回流的旧输出：

```text
output_is_stale = True
request.num_stale_output_tokens -= num_tokens_scheduled
```

如果 `request.drop_stale_output` 为真，这类 stale output 会被整段丢弃。

### 9.2 已结束或被 abort 的请求会跳过

```python
request = self.requests.get(req_id)
if request is None or request.is_finished():
    continue
```

这可能发生在：

```text
- worker 执行期间用户 abort；
- pipeline parallelism 中请求已经被其他路径结束；
- async scheduling 下 Scheduler 状态已经先变化；
- KV connector delay_free_blocks 下 request 已经 finished 但还没彻底删除。
```

### 9.3 用 req_ids 找到本 request 的输出

```python
req_indices = {
    req_id: i for i, req_id in enumerate(model_runner_output.req_ids)
}
...
req_index = req_indices[req_id]
generated_token_ids = (
    sampled_token_ids[req_index] if sampled_token_ids else []
)
```

这里不能假设 Scheduler 的 request 顺序和 Worker batch 顺序一致，所以必须使用 `model_runner_output.req_ids` 建立映射。

### 9.4 output placeholder 计数

如果本轮不是 stale、request 还有 `num_output_placeholder_steps`，并且确实产生了 token 或 spec token，就扣减：

```text
request.num_output_placeholder_steps -= 1
```

这用于 async scheduling 下占位 token 的结算。

---

## 10. 第五段：speculative decoding 的接受 / 拒绝修正

如果本轮调度了 spec tokens：

```python
scheduled_spec_token_ids = scheduler_output.scheduled_spec_decode_tokens.get(req_id)
```

并且 Worker 返回了 sampled tokens，或本 step 本来就不采样（`num_sampled_tokens_per_step == 0`），就计算：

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

理解方式：

```text
generated_token_ids 里包含：
  accepted draft tokens + 当前 step 正常 sampled token

所以：
  accepted draft tokens = len(generated_token_ids) - num_sampled_tokens_per_step
  rejected draft tokens = 原本 scheduled draft 数 - accepted draft 数
```

如果有 rejected token，并且不是 stale output，就回退：

```text
request.num_computed_tokens -= num_rejected
request.num_output_placeholders -= num_rejected
```

### 10.1 为什么要回退 num_computed_tokens

因为 `_update_after_schedule()` 已经提前把本轮 scheduled tokens 全部算进 `num_computed_tokens` 了。

但 spec decode 中：

```text
scheduled draft token 不代表最终 accepted；
被拒绝的 draft token 不能算作已计算进度；
因此 update_from_output() 必须在看到真实 sampled result 后回退。
```

### 10.2 spec decoding stats

如果开启 stats，会记录：

```text
num_draft_tokens
num_accepted_tokens
num_verified_tokens
```

统计构造入口是 `make_spec_decoding_stats()`。

如果 request 自己开了 `spec_decode_metrics`，还会调用：

```text
request.spec_decode_metrics.observe(
    num_draft_tokens=...,
    num_accepted=...,
    detailed=...,
    num_verified_tokens=...,
)
```

最终只在请求结束的那个输出上带 `EngineCoreOutput.spec_decode_metrics`。

---

## 11. 第六段：释放已消费的 encoder inputs

如果 request 有 encoder / multimodal 输入：

```python
if request.has_encoder_inputs:
    self._free_encoder_inputs(request)
```

`_free_encoder_inputs()` 会判断哪些 encoder input 已经不再需要：

```text
- encoder-decoder：num_computed_tokens > 0 后，cross attention KV 已经缓存，可以释放；
- 普通多模态占位：当 mm_position.offset + length <= num_computed_tokens - num_output_placeholders 时，可以释放。
```

这一步释放的是 Scheduler 侧 encoder cache manager 管理的输入缓存，不是 Worker 侧 tensor 本身。

---

## 12. 第七段：append output token 并检查 stop

核心逻辑：

```python
if new_token_ids:
    new_token_ids, stopped = self._update_request_with_output(
        request, new_token_ids, is_stale=output_is_stale
    )
elif request.pooling_params and pooler_output is not None:
    request.status = RequestStatus.FINISHED_STOPPED
    stopped = True
elif (
    self.is_mm_encoder_only
    and request.num_computed_tokens >= request.num_prompt_tokens
):
    request.status = RequestStatus.FINISHED_STOPPED
    stopped = True
```

### 12.1 generation 请求

generation 请求会走 `_update_request_with_output()`：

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

它做几件事：

```text
1. 把 token 追加到 request._output_token_ids 和 request._all_token_ids；
2. 每追加一个 token 就立刻检查 stop condition；
3. stop 时 trim 未对外输出的 token，并修正 num_computed_tokens；
4. 非 stale 时扣减 num_output_placeholders。
```

`Request.append_output_token_ids()` 定义在 `vllm/v1/request.py`，它会同时维护：

```text
_output_token_ids：生成 token；
_all_token_ids：prompt + output 全序列；
block_hashes：必要时更新 prefix cache hash。
```

### 12.2 pooling 请求

pooling 请求没有 sampled token。

只要本轮有 `pooler_output`：

```text
request.status = FINISHED_STOPPED
stopped = True
```

所以 pooling 模型的结束条件更简单：

```text
pooling output 出来即结束。
```

### 12.3 encoder-only 请求

如果是 MM encoder-only 实例，并且 prompt 已经全部算完：

```text
request.status = FINISHED_STOPPED
stopped = True
```

因为 encoder 实例只编码、不采样；prompt 被完整消费就代表所有 encoder input 都已编码。

---

## 13. stop condition 具体检查什么

`check_stop()` 定义在：`vllm/v1/core/sched/utils.py`。

检查顺序是：

```text
1. 如果最后一个 token 是 eos_token_id，FINISHED_STOPPED；
2. 如果最后一个 token 在 stop_token_ids 中，FINISHED_STOPPED，并设置 stop_reason；
3. 如果总 token 数达到 max_model_len，或 output token 数达到 max_tokens，FINISHED_LENGTH_CAPPED；
4. 如果 output token 数还没到 min_tokens，不允许停止；
5. 如果 repetition_detection 命中，FINISHED_REPETITION，并设置 stop_reason = "repetition_detected"；
6. 否则继续生成。
```

注意：

```text
check_stop() 只处理 generation 请求，函数开头断言 request.pooling_params 为空；
stop string 的最终处理通常不在 Scheduler 这里做文本级匹配；
Scheduler 这里主要看 token 级 EOS / stop_token_ids / length / repetition。
```

`RequestStatus` 到外部 `finish_reason` 的映射在：`vllm/v1/request.py` 的 `_FINISHED_REASON_MAP`。

映射关系：

| RequestStatus | FinishReason |
|---|---|
| `FINISHED_STOPPED` | `stop` |
| `FINISHED_LENGTH_CAPPED` | `length` |
| `FINISHED_ABORTED` | `abort` |
| `FINISHED_IGNORED` | `length` |
| `FINISHED_ERROR` | `error` |
| `WAITING_FOR_STREAMING_REQ` | `stop` |
| `FINISHED_REPETITION` | `repetition` |

---

## 14. 第八段：structured output / grammar 状态推进

如果本轮产生了 new tokens，Scheduler 会推进 structured output：

```python
if new_token_ids and not self.structured_output_manager.accept_tokens(
    request, new_token_ids
):
    request.status = RequestStatus.FINISHED_ERROR
    request.resumable = False
    stopped = True
```

这一步和采样前的 grammar bitmask 是一前一后：

```text
采样前：
  Scheduler.get_grammar_bitmask()
    → structured_output_manager.grammar_bitmask()
    → Worker 应用 bitmask
    → Sampler.sample()

采样后：
  Scheduler.update_from_output()
    → structured_output_manager.accept_tokens(request, new_token_ids)
    → 推进 grammar 状态机
```

`get_grammar_bitmask()` 只给：

```text
use_structured_output 且不是 prefill chunk 的 request
```

生成 bitmask。

如果 `accept_tokens()` 返回 false，说明出现了理论上不该出现的 grammar mismatch：

```text
Scheduler 会把 request 标记为 FINISHED_ERROR，且 resumable = False。
```

---

## 15. 第九段：aux output / sampling mask / prompt logprobs / NaN

### 15.1 aux output

见第 8 节：Scheduler 调用 `aux_output_connector.take_output()`，把本请求的 aux 结果放进 `EngineCoreOutput`。

### 15.2 sampling mask

如果开启 `return_sampling_mask`：

```python
sampling_masks = model_runner_output.sampling_masks
if new_token_ids and sampling_masks is not None:
    new_sampling_mask = sampling_masks.slice_request(
        req_index, len(new_token_ids)
    )
```

`SamplingMaskLists.slice_request()` 会按 request offset 和生成 token 数切出该请求的 mask。

### 15.3 prompt logprobs

```python
prompt_logprobs_tensors = prompt_logprobs_dict.get(req_id)
prompt_token_id_logprobs = prompt_token_id_logprobs_dict.get(req_id)
```

前者是 `LogprobsTensors | None`，后者是 `torch.Tensor | None`。

### 15.4 num_nans_in_logits

如果 Worker 发现 logits 里有 NaN：

```python
if num_nans_in_logits is not None and req_id in num_nans_in_logits:
    request.num_nans_in_logits = num_nans_in_logits[req_id]
```

随后会写入 `EngineCoreOutput.num_nans_in_logits`。

---

## 16. 第十段：停止请求与资源释放

如果本 request stopped：

```python
finish_reason = request.get_finished_reason()
finished = self._handle_stopped_request(request)
if finished:
    kv_transfer_params, ec_transfer_params = self._free_request(request)
```

### 16.1 为什么先保存 finish_reason

源码注释说明：

```text
_handle_stopped_request() 可能把 resumable / streaming request 的状态重置为 WAITING；
所以必须在调用它之前捕获 finish_reason。
```

### 16.2 _handle_stopped_request 做什么

入口：`Scheduler._handle_stopped_request()`。

逻辑：

```text
如果 request 不可 resumable：
  返回 True，表示彻底 finished；

如果 request 可 resumable：
  把 num_computed_tokens 回退到 num_computed_tokens - num_output_placeholders；
  清空 spec_token_ids；
  设置 drop_stale_output = True，num_stale_output_tokens = num_in_flight_tokens；
  清零 num_output_placeholders / num_output_placeholder_steps；
  取下一段 StreamingUpdate：
    如果取到 None，表示 streaming session 结束，返回 True；
    否则更新 session，返回 False，表示重新入队；
  如果暂时没有下一段输入：
    status = WAITING_FOR_STREAMING_REQ；
    num_waiting_for_streaming_input += 1；
    返回 False。
```

所以：

```text
stopped 不一定代表请求对象立即删除；
对 streaming / resumable 请求，stopped 可能只是当前输入 chunk 结束。
```

### 16.3 _free_request 释放什么

入口：`Scheduler._free_request()`。

它会：

```text
1. 通知 aux_output_connector.request_finished(request)；
2. 从 _inflight_prefills 删除，unreserve parked 状态；
3. 调用 _connector_finished()，通知 KV connector request finished；
4. 如果配置了 EC connector，调用 ec_connector.request_finished(request)；
5. 释放 encoder cache manager 中该 request 相关状态；
6. 把 request_id 加入 finished_req_ids；
7. 如果 include_finished_set，记录到 finished_req_ids_dict[client_index]；
8. 如果不需要 delay_free_blocks，则释放 KV blocks 并从 self.requests 删除；
9. 返回 kv_transfer_params 和 ec_transfer_params，随 EngineCoreOutput 带给上层。
```

`_free_blocks()` 会真正释放 request blocks，并删除 `self.requests[request_id]`。

### 16.4 connector 为什么会影响释放

`_connector_finished()` 会调用 KV connector：

```text
connector.request_finished(...)
```

它可能返回：

```text
- 是否 delay free blocks；
- kv_transfer_params，随输出返回给上层。
```

EC connector 也会在 `_free_request()` 中通过 `ec_connector.request_finished(request)` 返回 `ec_transfer_params`，并可参与 delay free 决策。

这就是为什么 request finished 后不一定立刻释放 blocks：

```text
某些 P/D 分离或 KV transfer 场景，需要等待远端发送 / 接收完成。
```

---

## 17. 第十一段：logprobs / prompt logprobs / sampling mask

### 17.1 generation logprobs

如果请求了 generation logprobs：

```python
if (
    request.sampling_params is not None
    and request.sampling_params.num_logprobs is not None
    and logprobs
):
    num_logprob_positions = len(new_token_ids)
```

Scheduler 不在每个请求上直接切 logprobs，而是记录：

```python
logprob_rows[request.client_index].append(
    (len(client_outputs), req_index, num_logprob_positions)
)
```

循环结束后，一次性为每个 client 打包：

```python
client_eco.packed_logprobs = logprobs.gather_requests(
    rows, len(client_eco.outputs)
)
```

注意 `len(new_token_ids)` 很重要：

```text
如果 stop condition 在本轮中途触发，new_token_ids 会被 trim；
logprobs 也必须只打包真正对外输出的 token 对应部分。
```

OutputProcessor 侧再调用：

```text
LogprobsProcessor.update_from_output(output, packed_logprobs, output_idx)
  → packed_logprobs.slice_request(output_idx)
```

`LogprobsLists.slice_request()` 支持 speculative decoding 下每个 request 生成 token 数不同的情况。

### 17.2 prompt logprobs

```python
prompt_logprobs_tensors = prompt_logprobs_dict.get(req_id)
prompt_token_id_logprobs = prompt_token_id_logprobs_dict.get(req_id)
```

`prompt_logprobs_dict` 来自 `ModelRunnerOutput`，定义在 `vllm/v1/outputs.py`。

它是：

```text
req_id -> LogprobsTensors | None
```

`prompt_token_id_logprobs_dict` 是：

```text
req_id -> torch.Tensor
```

### 17.3 num_nans_in_logits

见 15.4。

### 17.4 sampling mask

见 15.2；最终写入 `EngineCoreOutput.new_sampling_mask`，OutputProcessor 再追加到 `req_state.sampling_mask_chunks`。

---

## 18. 第十二段：什么时候会生成 EngineCoreOutput

条件是：

```python
should_emit_output = bool(
    new_token_ids or pooler_output is not None or stopped
)
```

也就是说，只有下面几类情况会向上层返回输出：

```text
- 本轮有新生成 token；
- pooling 模型返回了 pooling output；
- request stopped，即使没有 new token，也需要告诉上层 finish；
- encoder-only 请求 prompt 消费完成，也会 stopped。
```

反过来：

```text
纯 partial prefill、没有可见 token、没有 pooling output、没有 stop 的步骤，不会生成 EngineCoreOutput。
```

源码里也有不变量：

```text
EngineCore returns no partial prefill outputs.
```

不满足输出条件时，会断言：

```text
assert not prompt_logprobs_tensors
assert prompt_token_id_logprobs is None
```

---

## 19. EngineCoreOutput 里具体填什么

构造位置：`Scheduler.update_from_output()` 中的 `EngineCoreOutput(...)`。

字段含义：

| 字段 | 来源 |
|---|---|
| `request_id` | 当前 req_id |
| `new_token_ids` | append 且 stop trim 后的新 token |
| `finish_reason` | `request.get_finished_reason()` |
| `new_prompt_logprobs_tensors` | `prompt_logprobs_dict[req_id]` |
| `prompt_token_id_logprobs` | `prompt_token_id_logprobs_dict[req_id]` |
| `pooling_output` | `pooler_outputs[req_index]` |
| `stop_reason` | `request.stop_reason` |
| `events` | `request.take_events()` |
| `prefill_stats` | `request.take_prefill_stats()`，并 finalize cached token 数 |
| `kv_transfer_params` | `_free_request()` / KV connector 返回 |
| `ec_transfer_params` | `_free_request()` / EC connector 返回 |
| `trace_headers` | request trace headers |
| `routed_experts` | aux output connector 返回 |
| `num_nans_in_logits` | request 级 NaN 统计 |
| `new_sampling_mask` | `sampling_masks.slice_request(...)` |
| `spec_decode_metrics` | 仅在请求结束的输出上带 |
| `watermarking` | 根据 request sampling params 和 watermark 配置计算 |
| `aux_objects` | request.aux_objects |

这一步完成后，Scheduler 已经把 Worker 的 output 变成了 EngineCore 可以交给上层的内部输出。

---

## 20. 第十三段：从 running / waiting 队列移除 stopped requests

### 20.1 批量移除

主循环里只是记录：

```text
stopped_running_reqs
stopped_preempted_reqs
continuing_reqs
```

真正批量移除在循环后：

```python
if stopped_running_reqs:
    self.running = remove_all(self.running, stopped_running_reqs)
if stopped_preempted_reqs:
    self.waiting.remove_requests(stopped_preempted_reqs)
    self.kv_holding_waiting.remove_requests(stopped_preempted_reqs)
    self.async_kv_waiting.remove_requests(stopped_preempted_reqs)
    self.deferred_waiting.difference_update(stopped_preempted_reqs)
for request in continuing_reqs:
    self._enqueue_waiting_request(request)
```

为什么不在主循环里直接移除？

```text
running / waiting 是 Scheduler 的核心队列；
主循环可能遍历大量请求，边遍历边修改队列容易增加复杂度；
先收集 set，循环后批量移除更清晰，也更高效。
```

`continuing_reqs` 是 resumable / streaming 请求中当前 turn 结束、但仍可继续的请求；它们会在循环后重新入队。

### 20.2 错误请求处理

循环结束后，Scheduler 会把几类无法继续的请求统一标记为 `FINISHED_ERROR`：

```text
grammar_compile_error_reqs
encoder_cache_mismatch_reqs
failed_kv_load_req_ids（当策略不是 recompute）
ec_connector.take_unavailable_requests()
```

处理方式是：

```python
error_reqs = self.finish_requests(error_req_ids, RequestStatus.FINISHED_ERROR)
for request in error_reqs:
    outputs[request.client_index].append(
        EngineCoreOutput(
            request_id=request.request_id,
            new_token_ids=[],
            finish_reason=request.get_finished_reason(),
            events=request.take_events(),
            trace_headers=request.trace_headers,
            error=request_errors.get(request.request_id),
        )
    )
```

所以错误请求即使没有 token 输出，也会给前端一个明确的 `finish_reason=error`。

---

## 21. 第十四段：KV connector finished_sending / finished_recving

主循环完成后，如果有 connector output：

```python
if kv_connector_output:
    self._update_from_kv_xfer_finished(kv_connector_output)
```

它处理 Worker 侧 connector 的两个信号：

```text
finished_recving：远端 KV 接收完成；
finished_sending：本 request 的 KV 发送完成。
```

### 21.1 finished_recving

```text
如果 request 还在 WAITING_FOR_REMOTE_KVS：
  把 req_id 加入 finished_recving_kv_req_ids；
  设置 KV fetch stage；
  后续调度时 _handle_blocked_waiting_request() 会调用 _update_waiting_for_remote_kv() 把 request 提升为 WAITING / PREEMPTED；

如果 request 已经 finished：
  说明之前为了 connector 延迟释放，现在可以真正 _free_blocks()。
```

### 21.2 finished_sending

```text
finished_sending 表示 connector 侧已经完成发送；
Scheduler 可以释放 request blocks 并删除 request。
```

### 21.3 blocked waiting request 如何恢复

恢复逻辑在 `_handle_blocked_waiting_request()` + `_update_waiting_for_remote_kv()`：

```text
WAITING_FOR_REMOTE_KVS
  → 等 req_id 出现在 finished_recving_kv_req_ids
  → _update_waiting_for_remote_kv()
  → 缓存已接收的 blocks（或处理 failed recving）
  → WAITING 或 PREEMPTED
```

---

## 22. 第十五段：KV cache events / connector stats / scheduler stats

### 22.1 connector stats

Worker 侧的 connector stats 来自：

```text
kv_connector_output.kv_connector_stats
```

如果 Scheduler 自己也有 connector，会再合并 scheduler-side stats：

```text
connector.get_kv_connector_stats()
```

EC connector stats 同理：

```text
ec_connector_output.ec_connector_stats
ec_connector.get_ec_connector_stats()
```

### 22.2 KV cache events

Scheduler 会收集：

```text
kv_cache_manager.take_events()
connector.take_events()
```

然后发布为 `KVEventBatch`。

EC 侧还会通过 `_publish_ec_events()` 发布：

```text
encoder_cache_events
ec_connector.take_events()
```

### 22.3 scheduler stats

最后调用：

```python
self.make_stats(
    spec_decoding_stats,
    kv_connector_stats,
    cudagraph_stats,
    perf_stats,
    ec_connector_stats=ec_connector_stats,
)
```

`make_stats()` 会聚合：

```text
num_running_reqs
num_waiting_reqs
num_skipped_waiting_reqs
num_preempted_reqs
num_kv_fetch_reqs_by_stage
kv_cache_usage
prefix_cache_stats
connector_prefix_cache_stats
kv_cache_eviction_events
spec_decoding_stats
kv_connector_stats
ec_connector_stats
cudagraph_stats
perf_stats
queued_workload
```

如果本 step 没有任何 request output，但有 stats，Scheduler 也会创建一个 `EngineCoreOutputs()` 放到 client 0：

```text
必须返回 stats even if there are no request outputs this step。
```

此外：

```text
stats.iteration_records = model_runner_output.iteration_records
```

---

## 23. 第十六段：finished_requests 集合

如果 Scheduler 初始化时开启了 `include_finished_set`，会维护：

```text
finished_req_ids_dict: dict[int, set[str]]
```

当 `_free_request()` 执行时，会记录：

```text
self.finished_req_ids.add(request_id)
self.finished_req_ids_dict[client_index].add(request_id)
```

`update_from_output()` 最后会把这些 ids 放进对应 client 的 `EngineCoreOutputs.finished_requests`，然后清空：

```text
eco.finished_requests = finished_set
```

用途：

```text
多 engine / 多前端场景下，可以高效追踪 request lifetime；
即使某个 finished request 没有普通 token output，也能通知上层它已经结束。
```

---

## 24. 状态变化总览

一次正常 decode 的状态变化：

```text
schedule()
  → request.status = RUNNING
  → request.num_computed_tokens += 1

Worker / ModelRunner
  → sampled_token_ids = [[token]]

update_from_output()
  → request.num_in_flight_tokens -= 1
  → request.append_output_token_ids(token)
  → check_stop()
  → 如果未停止：保留 RUNNING，等待下一轮 schedule
  → 如果停止：FINISHED_*，释放资源，构造 EngineCoreOutput
```

一次 spec decode 的状态变化：

```text
schedule()
  → schedule normal token + draft tokens
  → num_computed_tokens 先按全部 scheduled tokens 增加

Worker / ModelRunner
  → 返回 accepted draft tokens + sampled token
  → 上报 num_drafted_tokens_per_req / num_verified_tokens_per_req

update_from_output()
  → num_accepted = len(generated_token_ids) - num_sampled
  → num_rejected = len(scheduled_spec_token_ids) - num_accepted
  → num_computed_tokens -= num_rejected
  → 只 append accepted + sampled token
```

一次 partial prefill 的状态变化：

```text
schedule()
  → 调度 prompt chunk

Worker / ModelRunner
  → 通常没有 sampled token

update_from_output()
  → 不生成 EngineCoreOutput
  → 只完成进度 / encoder cache / stats 等内部状态维护
```

一次 pooling 的状态变化：

```text
schedule()
  → 调度 pooling request

Worker / ModelRunner
  → 返回 pooler_output

update_from_output()
  → request.status = FINISHED_STOPPED
  → EngineCoreOutput.pooling_output = pooler_output
  → 释放资源
```

---

## 25. 和 Worker / ModelRunner 的边界

### 25.1 ModelRunner 负责什么

`ModelRunnerOutput` 在 Worker 侧已经准备好：

```text
- sampled_token_ids；
- logprobs / prompt logprobs / prompt token id logprobs；
- pooler_output；
- kv_connector_output / ec_connector_output；
- aux output；
- num_nans_in_logits；
- cudagraph_stats；
- draft / verified token 计数；
- sampling_masks；
- iteration_records。
```

但 Worker 不负责：

```text
- request 是否 finished；
- stop reason / finish reason；
- Scheduler running / waiting 队列更新；
- KV block 生命周期最终释放；
- EngineCoreOutput 构造；
- sample logprobs 的 client 级打包。
```

### 25.2 Scheduler 负责什么

Scheduler 在 `update_from_output()` 中负责：

```text
- 维护 Request.status；
- 维护 request output_token_ids / all_token_ids；
- 修正 num_computed_tokens / num_output_placeholders / num_in_flight_tokens；
- 维护 waiting / kv_holding_waiting / async_kv_waiting 队列与 deferred_waiting 集合；
- 和 KV cache manager / connector 对账；
- 决定对上层输出什么，并打包 packed_logprobs。
```

所以边界可以记成：

```text
ModelRunner 产出“模型执行事实”；
Scheduler 决定“这些事实如何改变请求状态”。
```

---

## 26. 容易疑惑的点

### 26.1 update_from_output 会不会处理所有 requests？

不会。

它主循环只遍历：

```text
scheduler_output.num_scheduled_tokens
```

也就是本轮被 schedule 的请求。

没有被本轮调度的 waiting / deferred 请求不会在主循环里处理，但 KV connector finished / finished_requests / stats 等全局事件仍可能在循环后处理。

### 26.2 为什么 generated_token_ids 可能为空？

常见原因：

```text
- partial prefill，只计算 prompt chunk，不采样；
- pooling 模型没有 sampled token；
- KV connector only output；
- 请求在 worker 执行期间被 abort，Scheduler 跳过；
- ModelRunnerOutput.EMPTY_MODEL_RUNNER_OUTPUT。
```

### 26.3 sampled_token_ids 为什么是 list[list[int]]？

因为一轮里每个 request 生成的 token 数可能不同：

```text
普通 decode：通常 1 个；
spec decode：accepted draft tokens + sampled token，可能多个；
jump decoding / 特殊 runner：也可能不固定。
```

### 26.4 为什么 stop 后要 trim new_token_ids？

`check_stop()` 是逐 token 检查的。

如果本轮一次返回多个 token，其中第 2 个 token 已经触发 stop，那么第 3 个及之后的 token 不应对外输出，也不应保留在本 request 的可见 output 中。

所以 `_update_request_with_output()` 会：

```python
del new_token_ids[num_new:]
```

### 26.5 stopped 是否一定会删除 request？

不一定。

对普通不可 resumable 请求，stopped 后会释放资源并删除。

对 resumable / streaming request：

```text
stopped 可能表示当前 input chunk 结束；
Scheduler 会把它更新成 WAITING_FOR_STREAMING_REQ 或加载下一段 StreamingUpdate；
只有 streaming_queue 返回 None 时才彻底 finished。
```

### 26.6 为什么 prompt_logprobs 不一定返回？

只有当本轮真的有可见输出条件时才会构造 `EngineCoreOutput`：

```text
new_token_ids / pooler_output / stopped
```

否则 Scheduler 断言：

```text
EngineCore returns no partial prefill outputs.
```

### 26.7 KV connector finished_sending 为什么可能删除已经 finished 的请求？

有些 connector 会要求 request finished 后延迟释放 blocks，直到远端发送完成。

此时 request 已经从调度意义上 finished，但仍留在 `self.requests` 中等待 connector completion。

当 `finished_sending` 到达时，Scheduler 才调用 `_free_blocks()` 真正释放并删除 request。

### 26.8 logprobs 为什么不放在 EngineCoreOutput 上？

因为 sample logprobs 的分布是“每个输出位置若干行”，Scheduler 已经知道所有输出顺序和行范围，可以一次性 `gather_requests()` 成 `EngineCoreOutputs.packed_logprobs`。

这样：

```text
- 不需要逐请求切片；
- 不需要把 LogprobsLists 复制到每个 EngineCoreOutput；
- OutputProcessor 用 output_idx 就能切出对应行。
```

---

## 27. 一个完整 decode step 时间线

```text
1. EngineCore.step()
2. Scheduler.schedule()
3. _update_after_schedule()
   - num_computed_tokens += scheduled tokens
   - num_in_flight_tokens += scheduled tokens
   - 标记 is_prefill_chunk
   - 必要时更新 structured output 标记
4. Executor / Worker / ModelRunner execute_model()
5. sample_tokens()
   - sampler 产出 sampled_token_ids / logprobs / counts
   - 产出 ModelRunnerOutput（异步路径为 AsyncOutput）
6. Executor get_output()
7. EngineCore 处理 abort queue
8. Scheduler.update_from_output()
   - failed recving / invalid KV blocks
   - deferred free / perf stats
   - in-flight / stale output 结算
   - spec decode rejection rollback
   - append output token
   - check_stop / pooling / encoder-only
   - grammar.accept_tokens
   - aux output / sampling mask / prompt logprobs / NaN
   - free request / connector update
   - packed_logprobs / stats / events
9. 返回 EngineCoreOutputs
10. OutputProcessor / frontend 继续处理文本 detokenization 和用户可见输出
```

---

## 28. 总结

`Scheduler.update_from_output()` 的核心可以压缩为：

```text
ModelRunnerOutput
  → 对齐 req_ids / req_index
  → 扣减 in-flight、跳过 stale
  → 修正 spec decode
  → append token
  → stop / grammar / pooling / encoder-only 判断
  → sampling mask / prompt logprobs / NaN / aux output 回填
  → KV / encoder / connector 资源释放
  → EngineCoreOutputs + packed_logprobs
```

如果只记住一句话：

```text
update_from_output() 是 vLLM V1 每轮执行后的状态结算器：它把 Worker 产出的模型结果，变成 Scheduler 可继续调度的请求状态，以及 EngineCore 可向上游发送的输出。
```
