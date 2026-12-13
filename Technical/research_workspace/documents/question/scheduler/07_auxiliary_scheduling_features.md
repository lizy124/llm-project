# 07. 多模态 encoder 输入、结构化输出、投机解码等附加能力如何同步调度？

源码文件：`vllm/v1/core/sched/scheduler.py`

本问题关注：除了最基本的 running / waiting 调度、token budget、prefix cache、KV block 分配之外，Scheduler 还要同时处理多模态 encoder input、结构化输出 grammar、投机解码、LoRA、Mamba、DP prefill balancing、pause state、KV / EC Connector metadata 等附加能力。这些能力不是独立的一套调度器，而是嵌入在 `schedule()` 主流程的不同检查点。

一句话概括：

```text
Scheduler 的主线仍然是：
先调度 running，再调度 waiting，最后构造 SchedulerOutput。

附加能力的作用是：
在这条主线上裁剪 num_new_tokens、阻塞或跳过请求、消耗额外预算、
预留 KV blocks、生成 bitmask / connector metadata，
并在 Worker 返回后修正状态。
```

本轮预算不只有 `token_budget`。`schedule()` 还维护：

```python
spec = self.vllm_config.speculative_config
draft_slots = spec.max_num_new_slots_for_drafting if spec is not None else 0
input_budget = self.scheduler_config.max_num_batched_tokens
```

因此每个请求实际可调度的 decoder token 还要受
`min(token_budget, input_budget - draft_slots)` 限制；成功调度后，
`input_budget` 会扣除 `num_new_tokens + draft_slots`。`draft_slots` 为投机
解码器预留输入位置，不等同于已经采样出的 token。

---

## 1. 一句话回答

这些附加能力的插入点可以概括为：

| 能力 | 插入位置 | 对调度的影响 |
|---|---|---|
| Encoder / 多模态输入 | running / waiting 计算 `num_new_tokens` 后 | 可能缩短 `num_new_tokens`，消耗 `encoder_compute_budget` |
| ECConnector | encoder input 调度时、SchedulerOutput 构造时 | 允许从外部 encoder cache load，生成 EC metadata |
| Structured output | waiting blocked 恢复、SchedulerOutput 后 bitmask、output 回收 | grammar 未就绪会阻塞；decode 阶段生成 bitmask；输出后推进 grammar |
| Speculative decoding | running token 计算、KV block 分配、SchedulerOutput、output 回收 | 增加 `num_tokens_with_spec` 和 lookahead blocks；被拒绝 token 需要回退 |
| LoRA | waiting 请求进入 running 前 | 限制一轮内最多同时调度多少种 LoRA |
| Mamba block alignment | running / waiting token 裁剪后 | 要求 prefill chunk 停在可缓存边界，可能让 `num_new_tokens` 变成 0 |
| DP prefill balancing | schedule 开头、running / waiting 阶段 | 在某些 step 延后 prefill，把资源让给 decode |
| Pause state | schedule 开头、waiting 阶段入口 | `PAUSED_ALL` 停止所有调度；`PAUSED_NEW` 只放行持有 KV blocks 的等待请求 |
| KV Connector metadata | SchedulerOutput 构造后 | 把 KV load / save 计划传给 Worker |

所以：

```text
这些附加能力不是 schedule() 之外的后处理，
而是在调度过程中直接影响哪些请求能跑、能跑多少 token、需要哪些额外元数据。
```

---

## 2. 附加能力不是独立调度器，而是插入主调度链路

Scheduler 的主链路仍然是：

```text
schedule()
  → 初始化 token_budget / input_budget / draft_slots / encoder_compute_budget
  → 调度 running 请求
  → 调度 waiting 请求
  → 分配 KV blocks
  → 构造 SchedulerOutput
  → 构造 KV / EC / aux output connector metadata
  → _update_after_schedule()
```

附加能力不是把这个流程拆成多个独立 scheduler，而是在流程中插入约束。例如：

```text
running 请求已经算出 num_new_tokens
  → 如果是 Mamba，先做 block-aligned split
  → 如果有 encoder input，用 _plan_encoder_inputs() 检查 encoder budget/cache
  → 多模块 MTP：用 _reserve_prefill_lookahead() 避免 chunk 停在 prefill 尾部窗口内
  → 如果是 spec decode，要记录 scheduled_spec_decode_tokens
  → 如果 KV block 不够，可能触发抢占
```

waiting 请求也是类似：

```text
waiting 请求被选中
  → 先尝试恢复 blocked grammar / remote KV / streaming
  → 检查是否还有可交付的 stale output
  → 检查 LoRA max_loras
  → 查 prefix / external KV cache
  → 判断是否走 async KV load
  → 检查 Mamba alignment
  → 检查 encoder input / ECConnector
  → 分配 KV blocks
  → 进入 running 或被 skip_request() 跳过
```

因此理解 `07` 的关键是：

```text
不要把这些能力看成独立阶段，
而要看它们分别插入 schedule() 主流程的哪个位置，
以及它们改变了哪个变量或哪个输出字段。
```

---

## 3. Encoder / 多模态 input 的调度入口

多模态或 encoder-decoder 请求可能带有 encoder input，例如 image/audio/video embedding。

Scheduler 使用同一个函数处理 running 和 waiting 请求中的 encoder input：

```python
def _try_schedule_encoder_inputs(
    self,
    request: Request,
    num_computed_tokens: int,
    num_new_tokens: int,
    encoder_compute_budget: int,
    shift_computed_tokens: int = 0,
    *,
    pending_evictions: list[tuple[str, int]] | None = None,
    publication_inputs: list[int] | None = None,
) -> tuple[list[int], int, int, list[int], list[int]]:
```

源码文件：`vllm/v1/core/sched/scheduler.py`

函数注释说明它的职责：

```python
# Determine which encoder inputs need to be scheduled in the current step,
# and update `num_new_tokens` and encoder token budget accordingly.
```


也就是说，它不只是返回“要不要跑 encoder”，还可能修改：

```text
num_new_tokens
encoder_compute_budget
external_load_encoder_input
```

实际的调用方是 `_plan_encoder_inputs()`：它把 `_try_schedule_encoder_inputs()`
包在 `encoder_cache_manager.plan_evictions()` 中，并把 eviction 计划一起返回。
running 阶段在 `Scheduler.schedule()` 中这样调用：

```python
if request.has_encoder_inputs:
    (
        encoder_inputs_to_schedule,
        num_new_tokens,
        new_encoder_compute_budget,
        external_load_encoder_input,
        duplicate_encoder_inputs,
        evictions,
    ) = self._plan_encoder_inputs(
        request,
        request.num_computed_tokens,
        num_new_tokens,
        encoder_compute_budget,
        shift_computed_tokens=self.num_prefill_lookahead,
        publication_inputs=publication_inputs,
    )
```


waiting 阶段也有同样调用，只是传入 waiting 分支算出的 `num_computed_tokens`：

```python
if request.has_encoder_inputs:
    (...)= self._plan_encoder_inputs(
        request, num_computed_tokens, num_new_tokens, encoder_compute_budget, ...
    )
```

如果 encoder 计划让 `num_new_tokens` 变成 0，waiting 分支会调用
`skip_request()` 把请求放回等待队列，而不是直接 break，避免阻塞后面的请求。


---

## 4. Encoder 调度看的是本轮 decoder token 窗口

`_try_schedule_encoder_inputs()` 会先算出本轮 decoder token 窗口的结束位置，
再找出这个窗口覆盖了哪些多模态 feature：

```python
encoder_window_end = (
    num_computed_tokens + num_new_tokens + shift_computed_tokens
)
lo, hi = get_mm_features_in_window(
    mm_features,
    start=num_computed_tokens,
    end=encoder_window_end,
)
```


含义是：

```text
如果本轮 decoder 要计算的 token 范围覆盖到了某个 image/audio/video placeholder，
Scheduler 就必须确保对应 encoder input 已经计算、缓存，或可以从外部加载。
```

对于 encoder-decoder 模型，源码强制：

```python
if self.is_encoder_decoder:
    lo = 0
```


因为 encoder-decoder 模型的 encoder input 通常必须在 decoder 开始前处理。

---

## 5. encoder cache 命中时不重复计算

对于非 encoder-decoder 模型，Scheduler 会先查 encoder cache：

```python
if self.encoder_cache_manager.check_and_update_cache(request, i):
    # The encoder input is already computed and cached from a
    # previous step.
    continue
```


这表示：

```text
如果某个多模态 input 的 encoder output 已经在本地 encoder cache 中，
本轮不需要重新安排 encoder 计算。
```

同一个 step 内也会避免重复安排相同 encoder input：

```python
if item_identifier in mm_hashes_to_schedule:
    ...
    duplicate_encoder_inputs.append(i)
    continue
```


重复 input 不会重新分配 cache，而是在调度成功后由
`_allocate_encoder_inputs()` 对 `duplicate_encoder_inputs` 调用
`check_and_update_cache()` 更新引用计数。

所以 encoder input 的调度粒度不是简单按 request，而是按 request 中的每个 multimodal item。

---

## 6. 不允许切分多模态输入时，会回退 `num_new_tokens`

如果配置不允许 chunked multimodal input：

```python
self.scheduler_config.disable_chunked_mm_input
```

并且本轮 token 范围只覆盖了某个 mm input 的一部分，Scheduler 会把 `num_new_tokens` 回退到该 mm input 之前：

```python
if num_computed_tokens < start_pos:
    num_new_tokens = max(
        0, start_pos - (num_computed_tokens + shift_computed_tokens)
    )
else:
    num_new_tokens = 0
break
```


含义是：

```text
不能只处理半个 image/audio/video placeholder；
如果本轮预算只够覆盖它的一部分，
那就宁可先停在它之前，等后续预算足够时再整体处理。
```

这会导致：

```text
request 明明还有 token_budget，
但 num_new_tokens 被缩短，甚至变成 0。
```

---

## 7. encoder budget / encoder cache 不足时也会裁剪 token

如果 encoder cache 没空间，或者本轮 encoder budget 不够：

```python
if needs_readmission or not self.encoder_cache_manager.can_allocate(
    request,
    i,
    num_encoder_embeds if load_from_connector else encoder_compute_budget,
    num_embeds_to_schedule,
    pending_evictions=pending_evictions,
):
```

Scheduler 会把本轮 decoder token 范围缩短到该 encoder input 之前：

```python
if num_computed_tokens < start_pos:
    num_new_tokens = min(
        num_new_tokens, start_pos - num_computed_tokens
    )
else:
    num_new_tokens = 0
break
```


这说明 encoder 侧资源会反向影响 decoder 侧调度：

```text
即使 token_budget 够，
只要前方必须处理的 encoder input 没法安排，
本轮 decoder token 也只能调度到该 input 之前。
```

注意 `can_allocate()` 的第三个参数：本地计算传 `encoder_compute_budget`，
从 ECConnector 外部加载传 `num_encoder_embeds`，即外部加载只要求 cache 有空间、
不消耗本轮 encoder 计算预算。

---

## 8. encoder_compute_budget 与 token_budget 是两个预算

`schedule()` 开始时有两个预算：

```python
token_budget = self.max_num_scheduled_tokens
encoder_compute_budget = self.max_num_encoder_input_tokens
```


区别是：

| 预算 | 限制对象 | 典型场景 |
|---|---|---|
| `token_budget` | decoder / language model token 数 | 文本 prefill、decode、spec decode |
| `encoder_compute_budget` | encoder input 的 embed / token 数 | image/audio/video encoder |

`_try_schedule_encoder_inputs()` 中，如果本轮要本地计算 encoder input，会扣 encoder budget：

```python
num_embeds_to_schedule += num_encoder_embeds
encoder_compute_budget -= num_encoder_embeds
mm_hashes_to_schedule[item_identifier] = num_encoder_embeds
encoder_inputs_to_schedule.append(i)
```


所以：

```text
encoder input 不直接扣 token_budget，
但它会通过缩短 num_new_tokens 间接影响 decoder token 调度。
```

---

## 9. ECConnector：外部 encoder cache

如果配置了 ECConnector，并且外部有该 encoder item：

```python
load_from_connector = (
    not needs_readmission
    and self.ec_connector is not None
    and self.ec_connector.has_cache_item(item_identifier)
)
```


这表示：

```text
该 encoder input 不需要本地 encoder compute，
而是可以从外部 encoder cache 加载。
```

注意这里仍会累加 `num_embeds_to_schedule`，用于同一轮 encoder cache 容量 / 已安排 embedding 数量核算；区别是它不加入 `encoder_inputs_to_schedule`，也不扣 `encoder_compute_budget`。如果 `requires_encoder_cache_readmission()` 返回真，说明前面的分配可能已经把这个 runner 侧命中挤出 cache，本轮先不加载，等下一轮重新准入。

调度成功后，`_allocate_encoder_inputs()` 为本地计算和外部加载的 input 都分配
encoder cache 槽位，并通知 ECConnector：

```python
for input_ids, external_load in (
    (external_load_ids, True),
    (local_input_ids, False),
):
    for input_id in input_ids:
        self.encoder_cache_manager.allocate(request, input_id)
        if self.ec_connector is not None:
            self.ec_connector.on_encoder_cache_allocated(
                request, input_id, external_load=external_load
            )
```

running / waiting 阶段都走 `_plan_encoder_inputs()` → `_allocate_encoder_inputs()`。

最后构造 SchedulerOutput 时会先提交本地 encode，再生成 EC metadata：

```python
for req_id, input_ids in scheduled_encoder_inputs.items():
    request = self.requests[req_id]
    for input_id in input_ids:
        self.ec_connector.commit_local_encode(request, input_id)
ec_meta: ECConnectorMetadata = self.ec_connector.build_connector_meta(
    scheduler_output
)
scheduler_output.ec_connector_metadata = ec_meta
```


---

## 10. scheduled_encoder_inputs 如何进入 SchedulerOutput

如果本轮要本地计算 encoder input，会记录：

```python
scheduled_encoder_inputs[request_id] = encoder_inputs_to_schedule
```

最终写入：

```python
scheduler_output = SchedulerOutput(
    ...
    scheduled_encoder_inputs=scheduled_encoder_inputs,
    encoder_input_updates=self._get_encoder_input_updates(
        num_scheduled_tokens, new_reqs_data, scheduled_encoder_inputs
    ),
    ...
)
```


所以 Worker 能从 `SchedulerOutput.scheduled_encoder_inputs` 知道：

```text
本轮哪些请求需要同时执行 encoder input。
```

`encoder_input_updates` 是同一组能力的补充：它携带每个请求的 CPU 侧多模态
payload 更新，`None` 表示释放已经消费的 input，非 `None` 表示 KV load 回滚后
需要重新编码时恢复 payload；GPU embedding 和 placeholder 元数据不受影响。

---

## 11. Structured output：grammar 未就绪时会阻塞请求

结构化输出请求可能在 grammar 构造完成前进入 Scheduler。

这时请求状态可能是：

```python
RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
```

这个状态属于 blocked waiting status：

```python
return status in (
    RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR,
    RequestStatus.WAITING_FOR_REMOTE_KVS,
    RequestStatus.WAITING_FOR_STREAMING_REQ,
)
```


如果新请求进入 Scheduler 时已经是这个状态，`_enqueue_waiting_request()` 会把它加入 `deferred_waiting`，并按是否持有 KV blocks 放进对应等待队列。

waiting 调度时会尝试恢复：

```python
elif request.status == RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR:
    struct_output_req = request.structured_output_request
    if not struct_output_req or struct_output_req.grammar is None:
        return False
    if isinstance(struct_output_req.grammar, Exception):
        self.grammar_compile_error_reqs[request.request_id] = RequestError(
            code="validation_error",
            message=f"Invalid structured outputs: {struct_output_req.grammar}",
        )
        return False
    request.status = RequestStatus.WAITING
```


状态迁移是：

```text
WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
  → grammar not ready: 本轮 skip，留在 deferred_waiting / 等待队列
  → grammar compile error: 记录到 grammar_compile_error_reqs，后续在
    update_from_output() 里以 FINISHED_ERROR 结束并返回 RequestError
  → grammar ready: WAITING
  → 后续可进入 RUNNING
```

---

## 12. Structured output：decode 阶段生成 grammar bitmask

结构化输出在真正 decode 时，需要限制下一 token 的可选集合。

Scheduler 提供：

```python
def get_grammar_bitmask(
    self, scheduler_output: SchedulerOutput
) -> GrammarOutput | None:
```


如果本轮没有结构化输出请求，直接返回：

```python
if not scheduler_output.has_structured_output_requests:
    return None
```


只收集满足以下条件的请求：

```python
req.use_structured_output and not req.is_prefill_chunk
```


这说明：

```text
grammar bitmask 主要用于 decode 阶段；
prefill chunk 阶段不生成 bitmask。
```

最终调用：

```python
bitmask = self.structured_output_manager.grammar_bitmask(
    self.requests,
    structured_output_request_ids,
    scheduler_output.scheduled_spec_decode_tokens,
)
```


注意这里还传入了 `scheduled_spec_decode_tokens`，因为结构化输出也需要和 speculative decoding 协同：bitmask 会为每个 speculative 位置以及 bonus token 各生成一行。

---

## 13. Structured output：输出后推进 grammar 状态

Worker 返回 token 后，在 `update_from_output()` 中：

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


含义：

```text
生成 token 后，grammar 状态要向前推进；
accept_tokens() 内部会裁掉 reasoning 部分，只把 grammar 约束覆盖的 token 交给 grammar；
如果 grammar 拒绝这些 token，说明出现不符合约束的输出，
请求会被标记为 FINISHED_ERROR。
```

这一部分属于 Worker 输出回收，`08_update_after_worker_output.md` 会进一步展开。

另外两个相关入口是 `update_draft_token_ids()` 与
`update_draft_token_ids_in_output()`：前者用 `structured_output_manager.trim_spec_tokens()`
裁掉 grammar 非法后缀，后者把 worker 回传的 draft 按本轮已调度的 spec 槽位数
裁剪/补齐，避免 draft 槽位数量与 `scheduled_spec_decode_tokens` 不一致。

---

## 14. Streaming request：等待后续输入时会停在等待队列

blocked waiting status 还包括：

```python
RequestStatus.WAITING_FOR_STREAMING_REQ
```


它通常来自可续写的 streaming/session 请求：当前输出停止但请求仍 `resumable`，且暂时没有下一段输入时，`_handle_stopped_request()` 会把状态设为 `WAITING_FOR_STREAMING_REQ`，并递增计数：

```python
request.status = RequestStatus.WAITING_FOR_STREAMING_REQ
self.num_waiting_for_streaming_input += 1
return False
```


`update_from_output()` 随后把这类请求加入 `continuing_reqs`，循环结束后统一调用 `_enqueue_waiting_request()` 放回等待队列（同时进入 `deferred_waiting`）。

waiting 调度遇到它时不会自行恢复：

```python
elif request.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
    assert not request.streaming_queue
    return False
```


只有后续 `add_request()` 收到同 request id 的新输入，并通过 `_update_request_as_session()` 把状态改回 `WAITING` 后，它才会重新参与调度。

---

## 15. Speculative decoding 初始化：lookahead tokens

Scheduler 初始化时会根据 speculative config 设置：

```python
self.num_spec_tokens = vllm_config.num_scheduled_spec_tokens
self.num_lookahead_tokens = vllm_config.num_lookahead_tokens
self.num_prefill_lookahead = vllm_config.num_prefill_lookahead_tokens
self.can_skip_drafts = self.num_lookahead_tokens > 0
self.dynamic_sd_lookup: list[int] | None = None
```


`num_lookahead_tokens` 由 `vllm_config.num_lookahead_tokens` 提供，表示
`allocate_slots()` 为 speculative decoding 预留的 KV lookahead 数量。
只有自带 forward 的 drafter 才预留 lookahead，因此它同时决定 `can_skip_drafts`：
当本轮所有请求都用不上新 draft 时，`SchedulerOutput.skip_drafts` 可以置真，
让 model runner 跳过 drafting。

`num_prefill_lookahead` 由 `vllm_config.num_prefill_lookahead_tokens` 提供，
参与 encoder scheduling 的位置偏移、encoder cache 释放、KV cache 可重新填充窗口，
以及 `_reserve_prefill_lookahead()` 对 prefill chunk 结束位置的约束：chunk 不能停在
离 prefill 结尾不足 `num_prefill_lookahead` 的位置。它和 `num_lookahead_tokens`
都会影响资源需求，但作用位置不同。

如果配置了按 batch size 的动态 spec 数量：

```python
if (
    speculative_config is not None
    and speculative_config.num_speculative_tokens_per_batch_size
):
    self.dynamic_sd_lookup = build_dynamic_sd_schedule_lookup(
        speculative_config.num_speculative_tokens_per_batch_size,
        vllm_max_batch_size=self.scheduler_config.max_num_seqs,
        vllm_num_speculative_tokens=self.num_spec_tokens,
    )
```

另外 Scheduler 还会为每个 spec decode step 预留状态 blocks：

```python
num_spec_decode_tokens = (
    1 + self.num_spec_tokens + self.num_lookahead_tokens
    if self.num_spec_tokens
    else 0
)
self._spec_decode_step_blocks = sum(
    cdiv(num_spec_decode_tokens, manager.block_size)
    for manager in self.kv_cache_manager.coordinator.single_type_managers
    if not isinstance(manager, MambaManager)
)
```


所以 spec decode 不只影响采样，还会影响 KV block 预留：

```text
num_lookahead_tokens 越大，allocate_slots() 需要预留的 KV slots 越多。
```

---

## 16. Spec decode 如何影响 running 请求 token 数

running 请求计算本轮 token 数时使用：

```python
num_new_tokens = (
    request.num_tokens_with_spec
    + request.num_output_placeholders
    - request.num_computed_tokens
)
```


其中：

```text
request.num_tokens_with_spec = prompt tokens + output tokens + spec token ids
```

所以 speculative decoding 会让请求本轮一次调度多个 token：

```text
普通 decode：通常 num_new_tokens = 1
spec decode：可能 num_new_tokens = draft tokens + 1
```

例如：

```text
当前 prompt + output = 105 tokens
spec_token_ids = 4
num_tokens_with_spec = 109
num_computed_tokens = 104
num_new_tokens = 109 - 104 = 5
```

这表示本轮可能验证 4 个 draft tokens，并额外采样 1 个 token。

此外 running 循环还有两个与 spec / async 相关的跳过条件：

```text
_needs_no_more_steps(request)：
  async scheduling 下，确认在途 step 一定能到达 max_tokens，就不再排额外 step。

self.current_step < request.next_decode_eligible_step：
  PP+async 下，同一请求两次 decode 之间至少间隔 decode_stagger 个 step
  （默认等于 PP size），与 worker 侧 sampled token 广播槽位节奏对齐。
```

---

## 17. Spec decode 如何影响 KV block 分配

running 阶段分配 block 时：

```python
new_blocks = self.kv_cache_manager.allocate_slots(
    request,
    num_new_tokens,
    num_lookahead_tokens=self.num_lookahead_tokens,
)
```


waiting 阶段也会传：

```python
num_lookahead_tokens=effective_lookahead_tokens
```


`allocate_slots()` 会把 `lookahead` 算入需要 slot 的范围：

```text
| < comp > | < new_comp > | < ext_comp > | < new > | < lookahead > |
```


因此：

```text
即使 draft tokens 后续可能被拒绝，
Scheduler 也需要提前给它们预留 KV slots。
```

async KV load + spec lookahead 有特殊处理：

```python
limit_lookahead_tokens = load_kv_async and self.num_lookahead_tokens > 0
effective_lookahead_tokens = (
    0 if limit_lookahead_tokens else self.num_lookahead_tokens
)
```


原因是 async KV load 本轮不运行 forward，要等 KV transfer 完成后再分配 speculative lookahead slots，避免本地和远端 block 数不匹配。

---

## 18. Spec decode 如何进入 SchedulerOutput

running 阶段中，如果请求有 `spec_token_ids`：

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


含义：

```text
Scheduler 记录本轮实际要验证的 draft tokens，
写入 scheduled_spec_decode_tokens，
然后清空 request 上旧的 spec tokens。
```

最终 `SchedulerOutput` 中包含：

```python
scheduled_spec_decode_tokens=scheduled_spec_decode_tokens
```


同时还有：

```python
num_spec_tokens_to_schedule=num_spec_tokens_to_schedule
skip_drafts=not drafts_needed
```


如果启用了 dynamic speculative decoding，会根据本轮 batch size 查表：

```python
num_spec_tokens_to_schedule = self.num_spec_tokens
if self.dynamic_sd_lookup is not None and len(num_scheduled_tokens) > 0:
    num_spec_tokens_to_schedule = self.dynamic_sd_lookup[
        len(num_scheduled_tokens)
    ]
```

waiting 阶段还有一个特殊分支：为了保持 full cudagraph，新 decode 请求可能被 pad 到
`1 + num_spec_tokens` 个 token，并用 `[-1] * num_spec_tokens` 填进
`scheduled_spec_decode_tokens` 作为占位，等 worker 回传真实 draft 后再由
`update_draft_token_ids_in_output()` 替换。

---

## 19. Spec token 被拒绝后如何回退

Worker 返回后，在 `update_from_output()` 中会根据实际接受的 draft token 数修正状态：

```python
num_sampled = self.num_sampled_tokens_per_step
num_accepted = max(len(generated_token_ids) - num_sampled, 0)
num_rejected = len(scheduled_spec_token_ids) - num_accepted
```


draft / verified 的统计数来自 `ModelRunnerOutput.num_drafted_tokens_per_req` 和
`num_verified_tokens_per_req`；如果外部 model runner 不提供，则退化为
`len(scheduled_spec_token_ids)`。

如果有 token 被拒绝：

```python
if request.num_computed_tokens > 0:
    request.num_computed_tokens -= num_rejected
```


如果 async scheduling 下 placeholder 也包含这些 spec token，还要同步回退：

```python
if request.num_output_placeholders > 0:
    request.num_output_placeholders -= num_rejected
```


这说明 spec decode 是乐观调度：

```text
schedule 阶段先把 draft tokens 当作可执行 token 调度出去；
Worker 返回后再根据接受 / 拒绝情况修正 num_computed_tokens。
```

如果这一帧是 preemption 之后仍在途的 stale output，则只更新统计，不回退计数：

```python
if not output_is_stale:
    ...
```

---

## 20. LoRA max_loras 如何限制 waiting 请求

LoRA 限制主要发生在 waiting 阶段。

running 阶段结束后，Scheduler 记录本轮所有 running 请求涉及的 LoRA（包括本轮未被调度的 running 请求，它们可以加入后续 batch）：

```python
scheduled_loras = set(
    req.lora_request.lora_int_id
    for req in self.running
    if req.lora_request and req.lora_request.lora_int_id > 0
)
assert len(scheduled_loras) <= self.lora_config.max_loras
```


waiting 阶段，如果当前请求会引入新的 LoRA，并且本轮 LoRA 种类已经达到上限：

```python
if (
    self.lora_config
    and request.lora_request
    and (
        len(scheduled_loras) == self.lora_config.max_loras
        and request.lora_request.lora_int_id not in scheduled_loras
    )
):
    # Scheduling would exceed max_loras, skip.
    skip_request(request_queue)
    continue
```


含义是：

```text
一轮调度中最多同时使用 max_loras 种 LoRA；
如果 waiting 请求需要新的 LoRA 类型，而本轮已经满了，
它会被临时跳过。
```

`skip_request()` 会把它从当前队列取出、加入 `deferred_waiting`，并放入本轮对应的 `step_skipped_*` 队列，step 结束时再 prepend 回原队列。这类请求不是 blocked status，通常仍然是 `WAITING`，只是本轮被跳过。

---

## 21. Mamba block alignment 如何裁剪 token 数

如果模型含 Mamba 层，并且开启了 prefix caching：

```python
self.need_mamba_block_aligned_split = (
    self.has_mamba_layers and self.cache_config.enable_prefix_caching
)
```


Scheduler 会在 running / waiting 阶段调用：

```python
num_new_tokens = self._mamba_block_aligned_split(
    request,
    num_new_tokens,
    num_new_local_computed_tokens,
    num_external_computed_tokens,
)
```

running / waiting 阶段都调用 `Scheduler.schedule()` 中的 Mamba 对齐分支；running 阶段传入的 local / external computed token 为 0。

核心目的：

```text
Mamba state cache 对 chunk 边界敏感；
为了让 Mamba state 可以被缓存，prefill chunk 要尽量停在 block 边界。
```

`_mamba_block_aligned_split()` 会按 block 边界裁剪 chunk 结束位置：

```python
aligned_end = end // block_size * block_size
if aligned_end > start or block_size <= max_prefill_tokens:
    end = aligned_end
```


如果对齐后 `num_new_tokens == 0`：

```text
running 阶段：跳过当前 request，继续看后面的 running；
waiting 阶段：break，停止 waiting 调度。
```

此外，它还包含 shared-prefix junction 处理：如果存在共享前缀边界
（`request.shared_prefix_boundary`），可以把 chunk 切到该边界，优先缓存公共前缀；
如果后端支持 prefill checkpoint，还会按 checkpoint 对齐位置提前停止。

---

## 22. DP prefill balancing 如何延后 prefill

`schedule()` 支持参数：

```python
def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
```


如果启用了跨 DP 的 `PrefillHold`，由它决定是否 hold；否则使用传入的 `throttle_prefills`：

```python
hold = self.prefill_hold
defer_prefills = (
    hold.hold
    if hold is not None
    else throttle_prefills and not self.prefill_capacity_bound
) and any(not r.is_prefill_chunk for r in self.running)
```


running 阶段，如果请求是 prefill chunk：

```python
if defer_prefills and request.is_prefill_chunk:
    req_index += 1
    continue
```


waiting 阶段，如果要提交新的本地 prefill：

```python
elif (
    defer_prefills
    and effective_computed_tokens < request.num_tokens - 1
):
    break
```


这里的 `effective_computed_tokens` 是 waiting 分支在 prefix / external KV 命中处理
之后得到的局部变量（可能还要减去 SWA replay window），不是简单地检查请求是否完全未计算。这样已经计算到 prompt 尾部、只需处理最后一个 token 的请求仍可继续，而真正的新 prefill 会被延后。

但 async KV load 是例外：

```text
async KV load 可以启动，因为它不提交本地 prefill compute；
真正的新 prefill 计算会被延后。
```

所以 DP prefill balancing 的效果是：

```text
在某些非 cadence-aligned step 上优先保证 decode，
把 prefill chunk 或新 prefill 延后到更合适的 step。
```

当本 step 放行了 prefill 时，Scheduler 会更新 `prefill_capacity_bound`，记录 waiting 队列是否已被排空，供下一次 hold 决策使用。

---

## 23. Pause state 如何影响 running / waiting

Scheduler 有三种 pause 状态：

| 状态 | 调度行为 |
|---|---|
| `UNPAUSED` | 正常调度 running 和 waiting |
| `PAUSED_NEW` | running 可以继续推进；waiting 只放行持有 KV blocks 的请求（如 async KV load），普通 waiting 不进入 running |
| `PAUSED_ALL` | 所有请求都暂停，本轮 `token_budget = 0` |

`PAUSED_ALL` 在 `schedule()` 开头处理：

```python
if self._pause_state == PauseState.PAUSED_ALL:
    # Do not schedule any requests when paused.
    token_budget = 0
```


waiting 阶段的入口条件：

```python
if not preempted_reqs and self._pause_state != PauseState.PAUSED_ALL:
```


进入 waiting 循环后，队列选择也受 pause state 影响：

```python
request_queue = self.kv_holding_waiting
if not request_queue and self._pause_state == PauseState.UNPAUSED:
    request_queue = self._next_waiting_queue(take_async_kv)
```


因此：

```text
PAUSED_NEW：不会把 token_budget 清零，running 仍可继续；waiting 只排空 kv_holding_waiting。
PAUSED_ALL：token_budget 清零，waiting 阶段整体跳过。
```

---

## 24. KV Connector metadata 如何同步给 Worker

KV Connector 的调度插入点主要有三个：

```text
1. waiting 阶段查询外部 KV 命中：
   connector.get_num_new_matched_tokens()

2. block 分配成功后通知 connector：
   connector.update_state_after_alloc()

3. SchedulerOutput 构造后生成 metadata：
   connector.build_connector_meta()
```

构造 metadata 的代码是：

```python
if self.connector is not None:
    if self.kv_checksum is not None:
        self.kv_checksum.on_scheduled(scheduler_output, self.requests)
    meta = self._build_kv_connector_meta(self.connector, scheduler_output)
    scheduler_output.kv_connector_metadata = meta
```


`_build_kv_connector_meta()` 直接调用 `connector.build_connector_meta()`。源码注释说明这个函数有多个目的：

```python
# 1. Plan the KV cache store
# 2. Wrap up all the KV cache load / save ops into an opaque object
# 3. Clear the internal states of the connector
```


所以 SchedulerOutput 不只是告诉 Worker 哪些 token 要 forward，还会携带：

```text
外部 KV load / save 所需的元数据。
```

Worker 执行后，会通过 `KVConnectorOutput.finished_recving` / `finished_sending` 等字段反馈给 Scheduler，后续再更新请求状态或释放 blocks。

---

## 25. ECConnector metadata 如何同步给 Worker

ECConnector 类似，但处理的是 encoder cache。

SchedulerOutput 构造后：

```python
if self.ec_connector is not None:
    for req_id, input_ids in scheduled_encoder_inputs.items():
        request = self.requests[req_id]
        for input_id in input_ids:
            self.ec_connector.commit_local_encode(request, input_id)
    ec_meta: ECConnectorMetadata = self.ec_connector.build_connector_meta(
        scheduler_output
    )
    scheduler_output.ec_connector_metadata = ec_meta
```


这说明：

```text
如果本轮需要从外部 encoder cache 加载，
或者需要保存 encoder cache，
相关元数据会进入 scheduler_output.ec_connector_metadata。
```

它和 `scheduled_encoder_inputs` 的区别是：

```text
scheduled_encoder_inputs：
  表示本轮要本地计算哪些 encoder inputs。

ec_connector_metadata：
  表示本轮有哪些 encoder cache load / save 需要由 connector 处理。
```

---

## 26. SchedulerOutput 中和附加能力相关的字段

构造 `SchedulerOutput` 时，附加能力相关字段包括：

```python
scheduler_output = SchedulerOutput(
    scheduled_new_reqs=new_reqs_data,
    scheduled_cached_reqs=cached_reqs_data,
    num_scheduled_tokens=num_scheduled_tokens,
    total_num_scheduled_tokens=total_num_scheduled_tokens,
    scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
    scheduled_encoder_inputs=scheduled_encoder_inputs,
    iteration_details=iteration_details,
    preempted_req_ids=self.reset_preempted_req_ids,
    finished_req_ids=self.finished_req_ids,
    free_encoder_mm_hashes=self.encoder_cache_manager.get_freed_mm_hashes(),
    encoder_cache_events=self.encoder_cache_manager.take_events() or None,
    encoder_cache_epoch=self._encoder_cache_epoch,
    encoder_input_updates=self._get_encoder_input_updates(...),
    new_block_ids_to_zero=self._get_new_block_ids_to_zero(),
    has_sync_kv_loads=has_sync_kv_loads,
    has_pending_kv_transfers=bool(self._kv_transfer_req_ids),
    kv_cache_block_copies=pending_kv_cache_block_copies,
    mamba_prefill_checkpoints=pending_mamba_prefill_checkpoints,
    kv_connector_block_state=kv_connector_block_state,
    num_spec_tokens_to_schedule=num_spec_tokens_to_schedule,
    skip_drafts=not drafts_needed,
)
```


含义：

| 字段 | 作用 |
|---|---|
| `scheduled_spec_decode_tokens` | 本轮要验证的 draft/spec tokens |
| `scheduled_encoder_inputs` | 本轮要本地处理的 encoder inputs |
| `num_scheduled_tokens` / `total_num_scheduled_tokens` | 每个请求及全 batch 的实际计算 token 数 |
| `encoder_input_updates` | 请求级多模态 CPU payload 更新，`None` 表示释放 |
| `preempted_req_ids` | 本轮需要重置的被抢占请求 id |
| `finished_req_ids` | 上一轮到本轮之间完成的请求 id |
| `free_encoder_mm_hashes` | 本轮释放的 encoder cache item |
| `encoder_cache_events` / `encoder_cache_epoch` | encoder cache 事件及其 epoch，用于在 output 回收后发布 |
| `new_block_ids_to_zero` | 需要清零的新 KV blocks |
| `kv_cache_block_copies` | 本轮需要随执行完成的 KV block copy 计划 |
| `mamba_prefill_checkpoints` | 本轮导出的 Mamba prefill checkpoint |
| `has_sync_kv_loads` | 本轮是否有同步外部 KV load |
| `has_pending_kv_transfers` | 是否仍有 async KV load / send 在途，Worker 需要轮询 |
| `num_spec_tokens_to_schedule` | 后续 draft/spec token 调度数量 |
| `skip_drafts` | 本轮是否可以让 drafter 跳过 proposing |
| `kv_connector_metadata` | KV Connector load/save metadata |
| `ec_connector_metadata` | Encoder Cache Connector metadata |
| `aux_output_connector_metadata` | 执行期辅助输出 connector metadata |
| `has_structured_output_requests` / `has_structured_output_spec_decode` / `pending_structured_output_tokens` | async grammar bitmask 是否需要生成、是否含 spec decode、token 是否仍在途 |

其中 `kv_connector_metadata`、`ec_connector_metadata`、`aux_output_connector_metadata` 不在构造参数里，而是在 `SchedulerOutput` 构造完成后依次由对应 connector 的 `build_connector_meta()` 填入。

这些字段共同保证：

```text
Worker 拿到的不只是“请求和 token 数”，
还包括执行这一轮 forward / load / save 所需的全部辅助信息。
```

---

## 27. 一个完整例子：多模态 waiting 请求进入 running

假设：

```text
waiting req-a:
  prompt 中包含 image placeholder
  本轮 num_new_tokens 覆盖到这个 image placeholder
  encoder_compute_budget 足够
  encoder cache 有空间
```

流程：

```text
1. waiting 阶段计算 num_new_tokens；
2. request.has_encoder_inputs 为 True；
3. 调用 _plan_encoder_inputs() → _try_schedule_encoder_inputs()；
4. get_mm_features_in_window() 找到本轮覆盖的 image feature；
5. encoder cache 未命中；
6. encoder budget 足够，加入 encoder_inputs_to_schedule；
7. scheduled_encoder_inputs[req-a] = [image_index]；
8. _allocate_encoder_inputs() 调 encoder_cache_manager.allocate(req-a, image_index)；
9. req-a 正常进入 running。
```

最终 SchedulerOutput 会同时包含：

```text
num_scheduled_tokens[req-a]
scheduled_encoder_inputs[req-a]
```

Worker 因此知道：

```text
本轮不仅要处理 decoder tokens，还要先处理该 image encoder input。
```

---

## 28. 一个完整例子：结构化输出 grammar 未就绪

假设：

```text
req-b 使用 structured output；
grammar 还没有构造完成；
request.status = WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR。
```

进入 Scheduler 时：

```text
_enqueue_waiting_request(req-b)
  → 因为是 blocked waiting status，加入 deferred_waiting
  → 按是否持有 KV blocks 放入等待队列
```

某轮 waiting 调度时：

```text
1. 从等待队列 peek 到 req-b；
2. _handle_blocked_waiting_request(req-b)；
3. structured_output_request.grammar 仍为 None；
4. return False；
5. skip_request() 把 req-b 放回本轮 skipped 队列；
6. 本轮不进入 running。
```

等 grammar ready 后：

```text
WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
  → WAITING
  → 后续可正常进入 running
```

---

## 29. 一个完整例子：spec decode running 请求

假设：

```text
running req-c:
  prompt + output = 105 tokens
  spec_token_ids = [a, b, c, d]
  num_computed_tokens = 104
```

则：

```text
num_tokens_with_spec = 109
num_new_tokens = 109 - 104 = 5
```

调度时：

```text
1. allocate_slots(req-c, num_new_tokens=5, num_lookahead_tokens=...)；
2. scheduled_spec_decode_tokens[req-c] = [a, b, c, d]；
3. request.spec_token_ids = []；
4. SchedulerOutput 带上 scheduled_spec_decode_tokens。
```

Worker 返回后，如果只接受了 2 个 draft token：

```text
num_rejected = 4 - 2 = 2
request.num_computed_tokens -= 2
```

这样 Scheduler 的进度会从乐观调度状态回退到真实接受状态。

---

## 30. 一个完整例子：LoRA 限制导致 waiting 跳过

假设：

```text
max_loras = 2
本轮 scheduled_loras = {lora-1, lora-2}
waiting 队头 req-d 使用 lora-3
```

waiting 阶段检查：

```text
len(scheduled_loras) == max_loras
and lora-3 not in scheduled_loras
```

成立，于是：

```text
1. req-d 从原 waiting 队列 pop；
2. 加入 deferred_waiting 与本轮 skipped 队列；
3. 本轮不进入 running；
4. step 结束后 prepend 回原队列，下一轮再尝试。
```

注意：

```text
req-d 不是 blocked status；
它只是因为本轮 LoRA 种类限制被临时跳过。
```

---

## 31. 容易疑惑的点

### 31.1 encoder input 会消耗 token_budget 吗？

不直接消耗 decoder `token_budget`。

encoder input 有自己的：

```python
encoder_compute_budget
```

但 encoder 资源不足会裁剪 `num_new_tokens`，因此会间接影响 decoder token 调度。

### 31.2 structured output 会影响 prefill 吗？

grammar bitmask 主要影响 decode 阶段。

但 grammar 未就绪时，请求会停在：

```python
WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
```

这会影响它能否进入 running。

### 31.3 spec decode 为什么会影响 KV block 分配？

因为 spec / lookahead tokens 也需要 KV slots。

即使 draft tokens 后续可能被拒绝，Scheduler 也要先为它们预留可写位置。

### 31.4 LoRA 限制为什么只跳过 waiting？

running 请求已经在执行流中，本轮先统计所有 running 请求里的 LoRA。

waiting 请求如果会引入新的 LoRA 且超过 `max_loras`，就被本轮跳过，避免同一批次中 LoRA 种类过多。

### 31.5 Mamba 对齐为什么会让请求本轮不能调度？

如果当前 token budget 或剩余 token 不能形成合法 block-aligned chunk，`_mamba_block_aligned_split()` 可能把 `num_new_tokens` 裁成 0。

running 阶段会跳过该请求；waiting 阶段会停止 waiting 调度。

### 31.6 async KV load 算不算 prefill？

它属于 prefill 相关的资源准备，但本轮不做本地 forward。

因此在 `defer_prefills` 时，async KV load 可以启动，而新的本地 prefill compute 会被延后。

---

## 32. 从“回答问题”的角度总结

如果要问：

```text
多模态 encoder 输入、结构化输出、投机解码等附加能力如何同步调度？
```

Scheduler 的回答是：

```text
它们都嵌入在同一轮 schedule() 的 running / waiting 调度流程中。

encoder input 通过 _plan_encoder_inputs() / _try_schedule_encoder_inputs()
影响 num_new_tokens 和 encoder budget；
structured output 通过 blocked status、grammar bitmask 和 accept_tokens
影响请求状态和输出合法性；
spec decode 通过 num_tokens_with_spec、lookahead blocks、
scheduled_spec_decode_tokens 和回退逻辑影响调度；
LoRA、Mamba、DP prefill balancing、pause state 则分别在 waiting 接纳、
token 裁剪和调度入口处限制请求是否能跑。

最后，SchedulerOutput 会把这些能力需要的 metadata 一起交给 Worker。
```

---

## 33. 最关键的插入点总图

```text
schedule()
  │
  ├─ pause state
  │    └─ PAUSED_ALL: token_budget = 0
  │
  ├─ running 阶段
  │    ├─ PP+async cadence / _needs_no_more_steps
  │    ├─ DP prefill balancing: defer prefill chunk
  │    ├─ spec decode: num_tokens_with_spec / placeholders
  │    ├─ Mamba: _mamba_block_aligned_split()
  │    ├─ encoder input: _plan_encoder_inputs()
  │    ├─ prefill lookahead: _reserve_prefill_lookahead()
  │    ├─ KV block allocation / preemption
  │    ├─ scheduled_spec_decode_tokens
  │    └─ scheduled_encoder_inputs
  │
  ├─ waiting 阶段
  │    ├─ blocked status promotion（_handle_blocked_waiting_request）
  │    │    ├─ WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
  │    │    ├─ WAITING_FOR_REMOTE_KVS
  │    │    └─ WAITING_FOR_STREAMING_REQ
  │    ├─ deliverable stale output guard
  │    ├─ LoRA max_loras limit
  │    ├─ prefix / external KV cache
  │    ├─ async KV load
  │    ├─ Mamba: _mamba_block_aligned_split()
  │    ├─ encoder input: _plan_encoder_inputs()
  │    └─ KV block allocation
  │
  ├─ SchedulerOutput
  │    ├─ scheduled_encoder_inputs
  │    ├─ scheduled_spec_decode_tokens
  │    ├─ num_spec_tokens_to_schedule / skip_drafts
  │    ├─ kv_connector_metadata
  │    ├─ ec_connector_metadata
  │    └─ aux_output_connector_metadata
  │
  └─ update_from_output()
       ├─ spec token accepted / rejected
       ├─ structured_output_manager.accept_tokens()
       ├─ KV connector finished_recving / finished_sending
       └─ encoder cache release / free
```

---

## 34. 最关键的判断公式

```text
encoder input：
  if request.has_encoder_inputs:
      encoder_inputs_to_schedule,
      num_new_tokens,
      encoder_compute_budget,
      external_load_encoder_input,
      duplicate_encoder_inputs,
      evictions = _plan_encoder_inputs(...)

structured output blocked：
  WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
    → grammar ready ? WAITING : 本轮 skip
    → grammar 是 Exception ? 记录 grammar_compile_error_reqs

structured output bitmask：
  req.use_structured_output and not req.is_prefill_chunk

spec decode running token 数：
  num_new_tokens = (
      request.num_tokens_with_spec
      + request.num_output_placeholders
      - request.num_computed_tokens
  )

spec decode lookahead：
  allocate_slots(..., num_lookahead_tokens=self.num_lookahead_tokens)

LoRA waiting 限制：
  if len(scheduled_loras) == max_loras
     and request.lora_request.lora_int_id not in scheduled_loras:
      skip_request(request_queue)

Mamba 对齐：
  if need_mamba_block_aligned_split:
      num_new_tokens = _mamba_block_aligned_split(...)

DP prefill balancing：
  defer_prefills = (
      hold.hold if hold is not None
      else throttle_prefills and not prefill_capacity_bound
  ) and any(not r.is_prefill_chunk for r in running)

pause state：
  PAUSED_ALL → token_budget = 0，waiting 阶段跳过
  PAUSED_NEW → waiting 只排空 kv_holding_waiting

connector metadata：
  scheduler_output.kv_connector_metadata = connector.build_connector_meta(...)
  scheduler_output.ec_connector_metadata = ec_connector.build_connector_meta(...)
```

---

## 35. 和前后问题的关系

前几篇已经拆开了 Scheduler 的主流程：

```text
01_request_states.md：请求在哪些队列和状态中
02_token_budget.md：本轮最多能调度多少 token
03_running_decode_prefill.md：running 请求如何继续推进
04_waiting_to_running.md：waiting 请求如何进入 running
05_prefix_and_external_kv_hits.md：cache 命中如何减少计算
06_kv_block_allocation_and_preemption.md：KV block 如何分配与抢占
```

本篇解释的是：

```text
多模态、结构化输出、spec decode、LoRA、Mamba、pause、connector metadata 等横切能力，
如何嵌入上述主流程。
```

下一篇 `08_update_after_worker_output.md` 应该继续讲：

```text
Worker 执行完 SchedulerOutput 后，Scheduler 如何处理 sampled tokens、spec 接受/拒绝、grammar 状态、KV connector output、请求停止和资源释放。
```
