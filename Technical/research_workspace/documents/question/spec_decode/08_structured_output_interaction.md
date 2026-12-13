# 08. Spec decode 如何和 structured output / grammar 交互？

源码位置：

- `vllm/v1/engine/core.py`
- `vllm/v1/request.py`
- `vllm/v1/core/sched/scheduler.py`
- `vllm/v1/core/sched/async_scheduler.py`
- `vllm/v1/core/sched/output.py`
- `vllm/v1/structured_output/__init__.py`
- `vllm/v1/structured_output/request.py`
- `vllm/v1/structured_output/utils.py`
- `vllm/v1/structured_output/backend_types.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/structured_outputs.py`
- `vllm/v1/worker/gpu/spec_decode/rejection_sampler.py`

本问题关注：structured output / grammar 约束如何影响 spec decode 的 draft tokens、target logits、bonus logits、accepted tokens，以及 async scheduling 下为什么需要先拿到真实 draft tokens 再计算 grammar bitmask。

---

## 1. 一句话回答

Structured output 让 spec decode 不能只按概率接受 draft tokens，还必须让每个可能输出的位置都符合 grammar 状态。

它主要介入四个位置：

```text
1. 请求进入系统时：
   编译 grammar，并让请求在 grammar ready 前不可调度。

2. draft tokens 写回 Scheduler 侧 request 时：
   用 grammar.validate_tokens() 去掉 grammar 不接受的 draft 后缀。

3. target logits 采样前：
   生成并应用 grammar bitmask，约束 target / bonus logits。

4. 输出回收后：
   用 StructuredOutputManager.accept_tokens() 推进 grammar 状态。
```

所以可以记成：

```text
structured output 约束 draft 进入、logits 采样、输出提交三个边界。
```

---

## 2. 整体链路

```text
EngineCore.preprocess_add_request()
  → StructuredOutputManager.grammar_init()
  → Request.status = WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
  → Scheduler 等 grammar ready 后调度

spec decode draft 产生后：
  → Scheduler.update_draft_token_ids()
      → StructuredOutputManager.trim_spec_tokens()
      → Request.spec_token_ids

Scheduler.schedule()
  → SchedulerOutput.scheduled_spec_decode_tokens
  → Scheduler.get_grammar_bitmask()
      → StructuredOutputManager.grammar_bitmask(..., scheduled_spec_decode_tokens)
      → GrammarOutput

GPUModelRunner.sample()
  → StructuredOutputsWorker.apply_grammar_bitmask(...)
  → Sampler / RejectionSampler

Scheduler.update_from_output()
  → Request.append_output_token_ids(...)
  → StructuredOutputManager.accept_tokens(request, new_token_ids)
```

---

## 3. 请求为什么会等待 grammar ready

`Request` 初始化时会从 sampling params 中提取 structured output 配置：

```python
self.structured_output_request = StructuredOutputRequest.from_sampling_params(
    sampling_params
)
if self.structured_output_request is not None:
    self.structured_output_request.reasoning_ended = reasoning_ended
    self.structured_output_request.reasoning_parser_kwargs = (
        reasoning_parser_kwargs
    )
```

如果是 generation 请求，并且存在 structured output：

```python
self.status = RequestStatus.WAITING
...
if sampling_params is not None:
    ...
    if self.structured_output_request is not None:
        self.status = RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
```

这表示：

```text
请求不能立即进入正常 WAITING / RUNNING；
必须等 grammar 编译完成。
```

`Request.use_structured_output` 是：

```python
@property
def use_structured_output(self) -> bool:
    return self.structured_output_request is not None
```

---

## 4. grammar 在哪里初始化

`EngineCore.preprocess_add_request()` 会在输入处理线程里初始化 grammar：

```python
req = Request.from_engine_core_request(
    request, self.request_block_hasher, frontend_hashes
)
if req.use_structured_output:
    # Note on thread safety: no race condition.
    # `grammar_init` is only invoked in input processing thread. For
    # `structured_output_manager`, each request is independent and
    # grammar compilation is async. Scheduler always checks grammar
    # compilation status before scheduling request.
    self.structured_output_manager.grammar_init(req)
return req, request.current_wave
```

注释说明：

```text
grammar_init 只在 input processing thread 调用；
grammar compilation 可以异步；
Scheduler 调度前会检查 grammar compilation 状态。
```

---

## 5. StructuredOutputManager.grammar_init() 做什么

如果 request 没有 structured output，直接返回：

```python
def grammar_init(self, request: "Request") -> None:
    if request.structured_output_request is None:
        return
```

第一次需要某个 backend 时，会按 `structured_outputs._backend` 初始化：

```python
def _get_backend(self, backend_name: str) -> StructuredOutputBackend:
    if backend_name == "xgrammar":
        backend = XgrammarBackend(...)
    elif backend_name == "guidance":
        backend = GuidanceBackend(...)
    elif backend_name == "outlines":
        backend = OutlinesBackend(...)
    else:
        raise ValueError(f"Unsupported structured output backend: {backend_name}")
```

然后编译 grammar：

```python
grammar: Future[StructuredOutputGrammar] | StructuredOutputGrammar
if self._use_async_grammar_compilation:
    grammar = self.executor.submit(self._create_grammar, request, backend)
else:
    try:
        grammar = self._create_grammar(request, backend)
    except Exception as e:
        grammar = Future()
        grammar.set_exception(e)
request.structured_output_request.grammar = grammar
```

因此 `grammar` 可能是：

```text
Future[StructuredOutputGrammar]
或已经编译好的 StructuredOutputGrammar
或携带异常的 Future
```

`_use_async_grammar_compilation` 在 `external_launcher` 后端下为 False，注释给出的原因是各 TP rank 的 `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR → WAITING` 状态切换必须同步。

---

## 6. Scheduler 如何等待 grammar ready

`StructuredOutputRequest` 用一个统一的完成检查把 Future 落地：

```python
def _check_grammar_completion(self) -> bool:
    if isinstance(self._grammar, Future):
        if not self._grammar.done():
            return False
        try:
            self._grammar = self._grammar.result()
        except Exception as e:
            self._grammar = e
    return True

@property
def is_grammar_ready(self) -> bool:
    return self._check_grammar_completion()

@property
def grammar(self) -> StructuredOutputGrammar | Exception | None:
    if not self._check_grammar_completion():
        return None
    return cast(StructuredOutputGrammar | Exception | None, self._grammar)
```

Scheduler 判断 blocked waiting request 能否推进时：

```python
if request.status == RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR:
    struct_output_req = request.structured_output_request
    if not struct_output_req or struct_output_req.grammar is None:
        return False
```

`_can_start_waiting()` 里同样检查：

```python
if request.status == RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR:
    struct_output_req = request.structured_output_request
    grammar = struct_output_req.grammar if struct_output_req else None
    return grammar is not None and not isinstance(grammar, Exception)
```

也就是说：

```text
grammar 未 ready：请求继续 blocked；
grammar ready：请求回到 WAITING，后续才能被 Scheduler 调度；
grammar 编译抛异常：请求不会被当成 ready。
```

---

## 7. structured output 对 draft token 的第一层约束

Spec decode 的 draft tokens 是提前猜出来的。

如果请求有 grammar 约束，vLLM 会在 draft tokens 写回 Scheduler 侧 request 时先校验它们。

入口是 `Scheduler.update_draft_token_ids()`：

```python
def update_draft_token_ids(self, draft_token_ids: DraftTokenIds) -> None:
    for req_id, spec_token_ids in zip(
        draft_token_ids.req_ids,
        draft_token_ids.draft_token_ids,
    ):
        request = self.requests.get(req_id)
        if request is None or request.is_finished():
            continue

        if request.is_prefill_chunk:
            # Ignore draft tokens for prefill chunks.
            if request.spec_token_ids:
                request.spec_token_ids = []
            continue

        # Add newly generated spec token ids to the request.
        request.spec_token_ids = self.structured_output_manager.trim_spec_tokens(
            request, spec_token_ids
        )
```

`StructuredOutputManager.trim_spec_tokens()` 的判断顺序：

```python
def trim_spec_tokens(self, request: "Request", spec_tokens: list[int]) -> list[int]:
    """Trim structured-output padding and grammar-invalid suffixes."""
    if not request.use_structured_output:
        # Synchronous unstructured decoding uses -1 values as scheduler-side
        # markers for speculative slots, so preserve their length.
        return spec_tokens

    spec_tokens = strip_speculative_padding(spec_tokens)

    grammar_start, _ = self._get_constraint_bounds(request, spec_tokens)
    if grammar_start >= len(spec_tokens):
        return spec_tokens
    ...
    if grammar.is_terminated():
        return spec_tokens[:grammar_start]
    prefix = spec_tokens[:grammar_start]
    len_validated = len(grammar.validate_tokens(spec_tokens[grammar_start:]))
    return prefix + spec_tokens[grammar_start : grammar_start + len_validated + 1]
```

含义：

```text
1. 无 structured output 时原样返回（保留 -1 占位长度）；
2. 有 structured output 时先用 strip_speculative_padding() 去掉 -1 padding；
3. grammar 已终止则只保留 grammar 约束范围之前的前缀；
4. 否则把 grammar 校验通过的长度 +1 个 token 作为本轮 draft。
```

这一步发生在：

```text
Worker / drafter 产生 draft tokens
  → EngineCore.post_step()
  → Scheduler.update_draft_token_ids()
  → Request.spec_token_ids
```

---

## 8. prefill chunk 为什么忽略 draft grammar 校验

`update_draft_token_ids()` 里先检查：

```python
if request.is_prefill_chunk:
    # Ignore draft tokens for prefill chunks.
    if request.spec_token_ids:
        request.spec_token_ids = []
    continue
```

原因是：

```text
prefill / chunked prefill 阶段还在处理 prompt；
spec decode draft token 是 decode 阶段的候选输出；
此时不应该把 draft tokens 当成 grammar output 去推进或验证。
```

所以 structured output 对 draft 的校验只在请求进入 decode 语义后有效。

---

## 9. reasoning 边界：grammar 从哪个 token 开始生效

新代码用 `_get_constraint_bounds()` 统一描述“从哪个位置开始喂 grammar、从哪个位置开始加 mask”：

```python
class ConstraintBounds(NamedTuple):
    """Where tokens start being fed to the grammar and being masked."""

    grammar_start: int
    constraint_start: int
```

判定顺序（简化）：

```python
if self.enable_in_reasoning:
    return _CONSTRAINED_FROM_START

structured_req = request.structured_output_request
if structured_req.reasoning_ended:
    return _CONSTRAINED_FROM_START

reasoner = self._get_reasoner(request)
if reasoner is None:
    return _CONSTRAINED_FROM_START

num_spec_tokens = len(spec_tokens)
if num_spec_tokens <= 0:
    return _NO_SPEC_TOKENS

end = reasoner.find_reasoning_end(spec_tokens)
if end is not None:
    constraint_start = end.offset + 1
    if end.implicit:
        return ConstraintBounds(end.offset, constraint_start)
    return ConstraintBounds(constraint_start, constraint_start)
```

其中：

```text
grammar_start：从这里开始把 token 喂给 grammar FSM；
constraint_start：从这里开始填真正的 grammar bitmask；
两者相差 1 表示“reasoning 结束 token 本身是内容 token”，
它要被 grammar 消费，但它的采样位置不受 grammar 约束。
```

如果 reasoning 结束位置落在跨 step 的边界上，代码会逐个 token 回看：

```python
input_ids = TokenIdsView(
    request._all_token_ids, () if spec_tokens_committed else spec_tokens
)
constraint_start = num_spec_tokens + 1
for i in range(num_spec_tokens, 0, -1):
    if reasoner.is_reasoning_end_streaming(input_ids, (spec_tokens[i - 1],)):
        constraint_start = i
    input_ids.pop()
return ConstraintBounds(constraint_start, constraint_start)
```

所以：

```text
grammar 约束不是“整段输出都约束”或“整段都不约束”，
而是从 reasoning 结束位置开始约束；
structural tag 这类分阶段输出依赖这个边界。
```

`_masked_reasoning_ends()` 还处理一类特殊情况：某些 token（例如 tool-call 起始）既会结束 reasoning，又是第一个内容 token，但 grammar 不允许它作为开头；这些 token 在 reasoning 阶段就保持被 mask。

---

## 10. SchedulerOutput 中的 structured output 标记

`SchedulerOutput` 有三个相关字段：

```python
# Whether any of the scheduled requests use structured output.
# Set only in async scheduling case.
has_structured_output_requests: bool = False

# Whether any scheduled request uses structured output with speculative
# decoding. Set only in async scheduling case.
has_structured_output_spec_decode: bool = False

# Whether the scheduled requests have all the output tokens they
# need to perform grammar bitmask computation.
pending_structured_output_tokens: bool = False
```

含义：

```text
has_structured_output_requests：
  本轮 scheduled requests 中是否有需要 structured output 的请求。

has_structured_output_spec_decode：
  本轮是否有“structured output + spec decode”的请求，
  EngineCore 据此决定是否需要在算 bitmask 前取真实 draft token ids。

pending_structured_output_tokens：
  本轮 scheduled requests 是否还缺少计算 grammar bitmask 所需的 output tokens。
```

spec decode 的 acceptance 统计使用 `ModelRunnerOutput.num_drafted_tokens_per_req` / `num_verified_tokens_per_req`；`SchedulerOutput` 上没有单独的 invalid spec token 计数字段。

---

## 11. Scheduler 何时设置 has_structured_output_requests

在 `_update_after_schedule()` 中，每个 scheduled request 调度后会更新：

```python
request.is_prefill_chunk = request.num_computed_tokens < (
    request.num_tokens + request.num_output_placeholders
)
scheduler_output.has_structured_output_requests |= (
    request.use_structured_output and not request.is_prefill_chunk
)
```

含义：

```text
只有 structured output 请求，并且不是 prefill chunk，
才需要本轮 grammar bitmask。
```

这和 draft 校验逻辑一致：grammar 约束主要作用于 decode 输出阶段。

另外，async scheduling 下 `AsyncScheduler._update_after_schedule()` 会继续补两个标记：

```python
if (
    scheduler_output.has_structured_output_requests
    and request.use_structured_output
):
    pending_structured_output_tokens |= request.num_output_placeholders > 0
    structured_output_spec_decode |= cur_num_spec_tokens > 0
```

前者说明“本请求还有在途输出 token，bitmask 需要的 token 未齐”；后者说明“本轮确实带 draft tokens”。

---

## 12. Scheduler 如何生成 GrammarOutput

入口是 `Scheduler.get_grammar_bitmask()`：

```python
def get_grammar_bitmask(
    self, scheduler_output: SchedulerOutput
) -> GrammarOutput | None:
    # Collect list of scheduled request ids that use structured output.
    # The corresponding rows of the bitmask will be in this order.
    if not scheduler_output.has_structured_output_requests:
        return None

    structured_output_request_ids = [
        req_id
        for req_id in scheduler_output.num_scheduled_tokens
        if (req := self.requests.get(req_id))
        and (req.use_structured_output and not req.is_prefill_chunk)
    ]
    if not structured_output_request_ids:
        return None

    bitmask = self.structured_output_manager.grammar_bitmask(
        self.requests,
        structured_output_request_ids,
        scheduler_output.scheduled_spec_decode_tokens,
    )
    return GrammarOutput(structured_output_request_ids, bitmask)
```

---

## 13. GrammarOutput 是什么

定义在 `vllm/v1/core/sched/output.py`：

```python
@dataclass(slots=True)
class GrammarOutput:
    # ids of structured output requests.
    structured_output_request_ids: list[str]
    # Bitmask ordered as structured_output_request_ids.
    grammar_bitmask: "npt.NDArray[np.int32]"
```

它是 Scheduler 传给 Worker / ModelRunner 的 grammar 约束结果。

注意：

```text
grammar_bitmask 按 structured_output_request_ids 的顺序，每行是某个请求的某个位置；
它不直接等于完整 batch 的 logits 行顺序。
```

所以 Worker 侧还要按 `input_batch.req_ids` 和每个请求的 `mask_stride` 重新映射。

---

## 14. StructuredOutputManager.grammar_bitmask() 的核心逻辑

入口签名：

```python
def grammar_bitmask(
    self,
    requests: dict[str, "Request"],
    structured_output_request_ids: list[str],
    scheduled_spec_decode_tokens: dict[str, list[int]],
) -> "npt.NDArray[np.int32] | None":
    # Prepare the structured output bitmask for this batch.
    if not structured_output_request_ids:
        return None
```

它会先确定每个请求独占多少行：

```python
# Covers both speculative decoding and diffusion LLMs (canvas_length).
max_num_spec_tokens = self.vllm_config.num_speculative_tokens
is_diffusion = self.vllm_config.model_config.is_diffusion
mask_stride = max_num_spec_tokens + (0 if is_diffusion else 1)
```

并一次性预分配 bitmask：

```python
if self._grammar_bitmask is None:
    max_batch_size = self.vllm_config.scheduler_config.max_num_seqs
    vocab_size = self.vllm_config.model_config.get_vocab_size()

    # Allocate a bitmask for each token needing to be checked:
    # one for each speculative position, and one more for the
    # bonus token / non-speculative token.
    self._grammar_bitmask = allocate_token_bitmask(
        max_batch_size * (1 + max_num_spec_tokens), vocab_size
    )
```

为什么是 `1 + max_num_spec_tokens`？

```text
每个请求最多需要：
  num_spec_tokens 个 draft verification 位置
  + 1 个 bonus / normal sampling 位置（diffusion 不需要 bonus row）
```

注意 `mask_stride` 是固定宽度：每个请求拥有整整 `mask_stride` 行，即使本轮它只有少量 draft tokens。这样 Worker 不需要按“累计 offset”计算位置。

---

## 15. spec decode 下为什么需要多个 bitmask row

普通 decode 中，一个请求本轮只采样一个 token，所以只需要一个 grammar bitmask row。

spec decode 中，一个请求可能有多个可能输出位置：

```text
验证 draft_0 的 target logits row
验证 draft_1 的 target logits row
...
验证 draft_k 的 target logits row
bonus token logits row
```

每个位置对应的 grammar 状态不同。

例如 grammar 当前只允许 JSON：

```text
位置 0：可能允许 '{'
位置 1：如果 draft_0 是 '{'，可能允许 '"'
位置 2：如果 draft_1 是 '"'，可能允许 key token
bonus 位置：如果所有 draft 都接受后的下一个 grammar 状态
```

所以 `grammar_bitmask()` 需要针对每个 speculative position 逐步填 mask。

---

## 16. grammar_bitmask() 如何临时推进 grammar

串行分支的核心循环：

```python
base_index = grammar_idx * mask_stride
...
req_tokens = scheduled_spec_decode_tokens.get(req_id, list())
unpadded_tokens = strip_speculative_padding(req_tokens)
grammar_start, constraint_start = self._get_constraint_bounds(
    request, unpadded_tokens
)
masked_ids = self._masked_reasoning_ends(request) if constraint_start else ()
tokens_to_mask = (
    chain(req_tokens, (-1,))
    if not (is_diffusion and req_tokens)
    else req_tokens
)

state_advancements = 0
padding_or_grammar_invalid = False
for i, token in enumerate(tokens_to_mask):
    if padding_or_grammar_invalid:
        self._fill_bitmasks(((grammar, base_index + i, False, ()),))
        continue

    apply_bitmask = i >= constraint_start
    row_masked = masked_ids if i < constraint_start else ()
    self._fill_bitmasks(
        ((grammar, base_index + i, apply_bitmask, row_masked),)
    )
    if token == -1:
        padding_or_grammar_invalid = True
    elif i >= grammar_start:
        if not grammar.is_terminated() and grammar.accept_tokens(req_id, [token]):
            state_advancements += 1
        else:
            padding_or_grammar_invalid = True

if state_advancements > 0:
    grammar.rollback(state_advancements)
```

它的含义是：

```text
1. 先为当前位置填 bitmask（grammar 约束范围之前填 full mask / 屏蔽 reasoning-end token）；
2. 遇到 -1（padding 或 grammar 判定无效）后，后续行一律填 full mask，不再推进；
3. 对 grammar 约束范围内的 token，临时 accept 以推进到下一个 grammar 状态；
4. 非 diffusion 情况下额外填 bonus / normal sampling 位置；
5. 最后 rollback，恢复 grammar 的真实状态。
```

这很关键：

```text
生成 bitmask 时会临时推进 grammar，
但不会永久改变 request 的 grammar 状态。
```

真正永久推进发生在 Scheduler 回收输出时。

---

## 17. bonus row 为什么单独追加

通过 `chain(req_tokens, (-1,))`（diffusion 且本轮有 draft 时除外）把 bonus row 混在 token 迭代里，随后：

```text
- draft rows：按 scheduled spec tokens 逐个填 mask，并按需要临时推进 grammar；
- 末尾的 -1 row：表示 bonus / normal sampling 位置，
  只为它填 mask，不让它作为真实 token 推进 grammar。
```

如果 reasoning 在 spec window 中结束，bonus 位置会自然落在 `i >= constraint_start` 之后，从结束后的状态开始约束。

所以非 diffusion structured request 的 bitmask rows 数仍是：

```text
len(scheduled_spec_decode_tokens[req_id]) + 1
```

而整个请求在 bitmask 中占用固定 `mask_stride` 行，未用到的尾部行不会参与 Worker 侧的映射。

---

## 18. _fill_bitmasks 如何决定是否真的填 grammar mask

```python
def _fill_bitmasks(
    self,
    batch: Iterable[tuple[StructuredOutputGrammar, int, bool, tuple[int, ...]]],
) -> None:
    """Fill one bitmask row per entry.

    A row the grammar does not constrain allows every token except
    `masked_ids`, the implicit reasoning ends masked while reasoning.
    """
    for grammar, index, apply_bitmask, masked_ids in batch:
        if apply_bitmask and not grammar.is_terminated():
            grammar.fill_bitmask(self._grammar_bitmask, index)
        else:
            self._grammar_bitmask[index].fill_(self._full_mask)
            if masked_ids:
                row = self._grammar_bitmask[index].numpy().view(np.uint32)
                for token_id in masked_ids:
                    row[token_id >> 5] &= ~np.uint32(1 << (token_id & 31))
```

即：

```text
apply_bitmask=True 且 grammar 未终止：填真实 grammar mask；
否则：填 full mask（不限制），再单独屏蔽 masked_ids。
```

`_full_mask` 是 `torch.tensor(-1, dtype=torch.int32)`，等价于“允许所有 token”。

---

## 19. GrammarOutput 如何传到 sample

同步 `EngineCore.step()` 中：

```python
scheduler_output = self.scheduler.schedule(self._should_throttle_prefills())
future = self.model_executor.execute_model(scheduler_output, non_block=True)
grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)
with self.log_error_detail(scheduler_output):
    model_output = self._wait_for_output(future)
    if model_output is None:
        model_output = self.model_executor.sample_tokens(grammar_output)
```

也就是说：

```text
execute_model() 负责 forward / logits；
get_grammar_bitmask() 生成 grammar mask；
sample_tokens(grammar_output) 在采样前应用 mask。
```

---

## 20. ModelRunner 如何应用 grammar bitmask

`GPUModelRunner.sample()` 中，logits 算完后立刻应用：

```python
if grammar_output is not None and logits.shape[0] > 0:
    # Apply grammar bitmask to the logits in-place.
    assert self.structured_outputs_worker is not None
    self.structured_outputs_worker.apply_grammar_bitmask(
        logits,
        input_batch,
        grammar_output.structured_output_request_ids,
        grammar_output.grammar_bitmask,
    )
```

注意：

```text
grammar bitmask 在采样前应用，并且是原地修改 logits。
```

因此它会影响：

```text
普通 Sampler 的采样；
RejectionSampler 中 bonus token 采样；
RejectionSampler 中 target logits 对 draft tokens 的验证与 recovered token 采样。
```

---

## 21. apply_grammar_bitmask() 为什么要重新映射

`GrammarOutput.grammar_bitmask` 的顺序是：

```text
structured_output_request_ids 顺序 × mask_stride
```

但 Worker 的 logits 行顺序是：

```text
input_batch.cu_num_logits 决定的每请求行数
```

两者不保证一致，而且 spec decode 下每个请求的行数还可能被 adaptive verification 裁剪。`StructuredOutputsWorker.apply_grammar_bitmask()` 因此先建立映射：

```python
req_id_to_idx = {req_id: i for i, req_id in enumerate(input_batch.req_ids)}
mapping = [
    req_id_to_idx[req_id] * self.mask_stride + position
    for req_id in grammar_req_ids
    for position in range(self.mask_stride)
]
num_masks = grammar_bitmask.shape[0]
assert num_masks == len(mapping)
logits_indices = self.logits_indices.copy_to_uva(mapping)
bitmask = self.grammar_bitmask.copy_to_uva(grammar_bitmask)
```

为什么用 `req_id_idx * mask_stride + position`？

```text
bitmask 按“请求块”组织，每块固定 mask_stride 行；
logits 顶点使用 cu_num_logits 定位每个请求的起始行；
kernel 内部再用 position_idx < num_req_logits 过滤超出行数的位置。
```

---

## 22. apply_grammar_bitmask() 如何展开每个请求

kernel 中：

```python
mapping_idx = tl.load(logits_indices_ptr + bitmask_idx)
req_idx = mapping_idx // MASK_STRIDE
position_idx = mapping_idx % MASK_STRIDE
logits_idx = tl.load(cu_num_logits_ptr + req_idx)
num_req_logits = tl.load(cu_num_logits_ptr + req_idx + 1) - logits_idx
logits_idx += position_idx
position_is_active = position_idx < num_req_logits
```

含义：

```text
对每个 structured request：
  把它的 draft verification rows + bonus row 的 bitmask
  放到 logits tensor 对应 rows 上。
```

例如：

```text
batch reqs = [r0, r1, r2]
r0 有 2 个 spec tokens
r1 有 0 个 spec tokens
r2 有 1 个 spec token

cu_num_logits = [0, 3, 4, 6]
r0 的 bitmask 块占 row 0..(mask_stride-1)，实际只用前 3 行
r1 的 bitmask 块只用第 1 行
r2 的 bitmask 块只用前 2 行
```

所以这里不需要“累计 offset”式的动态行数计算。

---

## 23. apply_grammar_bitmask() 如何真正写 logits

```python
vocab_size = logits.shape[-1]
grid = lambda meta: (num_masks, triton.cdiv(vocab_size, meta["BLOCK_SIZE"]))
_apply_grammar_bitmask_kernel[grid](
    logits,
    logits.stride(0),
    logits_indices,
    input_batch.cu_num_logits,
    bitmask,
    bitmask.stride(0),
    vocab_size,
    MASK_STRIDE=self.mask_stride,
)
```

kernel 里把 bitmask 解包后原地写 `-inf`：

```python
bitmask = ((packed_bitmask[:, None] >> (tl.arange(0, 32)[None, :])) & 1) == 0
...
tl.store(
    logits_ptr + logits_idx * logits_stride + block_offset,
    -float("inf"),
    mask=position_is_active & bitmask & (block_offset < vocab_size),
)
```

这一步会原地修改 logits：

```text
不允许的 token logits 被 mask 掉。
```

`position_is_active` 保证 adaptive verification 裁掉的位置不会被写。

---

## 24. grammar bitmask 会约束哪些 logits row

在 spec decode 下，`logits` 来自：

```text
hidden_states[input_batch.logits_indices]
  → compute_sample_logits()
```

它包含：

```text
target verification rows
bonus rows
```

`apply_grammar_bitmask()` 对 structured output 请求的：

```text
1 + len(scheduled_spec_decode_tokens[req_id])
```

行都应用 bitmask。

因此：

```text
- draft verification 的 target logits 会被 grammar 约束；
- all-accepted 后的 bonus logits 也会被 grammar 约束；
- 无 draft 请求的普通采样 logits 也会被 grammar 约束。
```

---

## 25. RejectionSampler 中 grammar mask 的作用

`apply_grammar_bitmask()` 在 `_sample()` / rejection sampling 前执行。

所以进入 `RejectionSampler.__call__()` 的 `logits` 已经被 mask。

`RejectionSampler` 会：

```text
1. 用 Sampler 对同一批 logits 应用采样参数（temperature / penalties / bias 等）；
2. 从 masked logits 中得到 draft 验证分布与 bonus logits；
3. 用普通 Sampler 从 bonus logits 采样 bonus token；
4. 用 target 分布验证 draft tokens；
5. 拒绝后从 target / residual distribution 采样 recovered token。
```

这意味着 structured output 会影响：

```text
accepted 判断：
  target_prob 会受 grammar mask 影响。

recovered token：
  residual / target distribution 已经排除非法 token。

bonus token：
  bonus logits 已经排除非法 token。
```

---

## 26. 为什么 draft token 既要 validate，又要 bitmask

这两个步骤解决的问题不同。

### 26.1 trim_spec_tokens / validate_tokens

发生在 draft token 写回 Scheduler 时：

```text
Worker 预测 draft tokens
  → Scheduler.update_draft_token_ids()
  → StructuredOutputManager.trim_spec_tokens()
```

作用：

```text
提前去掉 grammar 不可能接受的 draft 后缀，避免下一轮调度无效 draft。
```

### 26.2 grammar bitmask

发生在采样前：

```text
Scheduler.get_grammar_bitmask()
  → StructuredOutputsWorker.apply_grammar_bitmask()
  → Sampler / RejectionSampler
```

作用：

```text
保证 target verification、recovered token、bonus token 的采样空间合法。
```

所以：

```text
validate_tokens 管 draft token 是否值得调度；
bitmask 管 target logits 最终能采什么。
```

---

## 27. async scheduling 下为什么有 pending_structured_output_tokens

在 async batch queue 路径中，Scheduler 可能先调度下一步，但 grammar bitmask 需要上一轮真实输出 / draft 信息才能正确计算。

EngineCore 逻辑：

```python
if not scheduler_output.pending_structured_output_tokens:
    if scheduler_output.has_structured_output_spec_decode:
        draft_token_ids = self.model_executor.take_draft_token_ids()
        if draft_token_ids is not None:
            self.scheduler.update_draft_token_ids_in_output(
                draft_token_ids, scheduler_output
            )
    # We aren't waiting for any tokens, get any grammar output
    # and sample immediately.
    grammar_output = self.scheduler.get_grammar_bitmask(
        scheduler_output
    )
    future = self.model_executor.sample_tokens(
        grammar_output, non_block=True
    )
else:
    # We need to defer sampling until we have processed the model
    # outputs from the prior steps.
    self.deferred_step = (scheduler_output, exec_future)
```

含义：

```text
如果 grammar bitmask 所需 tokens 都已齐备，立即 sample；
否则先 defer sampling，等前一个 output 回收后再处理。
```

---

## 28. async deferred sampling 中如何修正 draft tokens

当存在 deferred scheduler output 且它带 structured output + spec decode：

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

也就是说：

```text
async 场景下，不能直接用占位 draft tokens 生成 grammar bitmask；
必须先拿到真实 draft tokens。
```

---

## 29. update_draft_token_ids_in_output() 做什么

它不是写 `Request.spec_token_ids`，而是直接修正已经生成的：

```text
SchedulerOutput.scheduled_spec_decode_tokens
```

核心逻辑：

```python
placeholder_spec_tokens = sched_spec_tokens.get(req_id)
if not placeholder_spec_tokens:
    continue

orig_num_spec_tokens = len(placeholder_spec_tokens)
# Trim drafts to scheduled number of spec tokens
# (needed for chunked prefill case for example).
del spec_token_ids[orig_num_spec_tokens:]
# Preserve draft slots; rejection sampling handles grammar violations.
# Pad to original number of spec tokens.
spec_token_ids.extend([-1] * (orig_num_spec_tokens - len(spec_token_ids)))

sched_spec_tokens[req_id] = spec_token_ids
```

它做了三件事：

```text
1. 把真实 draft tokens 裁到本轮 scheduled spec token 数；
2. 用 -1 padding 回原长度，保持本轮 logits / tensor layout 不变；
3. 把结果写回 SchedulerOutput，供 grammar_bitmask 使用。
```

注意这里不调用 grammar.validate_tokens：注释明确写着

```text
Preserve draft slots; rejection sampling handles grammar violations.
```

也就是说 async 路径把 grammar 违规交给 rejection sampling 与 bitmask 处理，而不是缩短 slot 数。

---

## 30. 为什么无效 draft 要 padding 为 -1

在 async deferred 场景中，`SchedulerOutput` 已经决定了本轮：

```text
num_scheduled_tokens
scheduled_spec_decode_tokens 的原始长度
input / logits layout
```

如果直接缩短 list，会破坏后续 layout 对齐。

所以代码用 -1 占位：

```python
spec_token_ids.extend([-1] * (orig_num_spec_tokens - len(spec_token_ids)))
```

含义：

```text
无效 draft token 不再作为合法 token 使用，
但占位长度保留，
让 grammar bitmask / logits row / 采样行数都能对齐。
```

`grammar_bitmask()` 里遇到 -1 会停止推进 grammar，并把后续行填 full mask；`trim_spec_tokens()` 会先用 `strip_speculative_padding()` 把 -1 及其之后全部去掉再校验。

---

## 31. grammar 状态何时真正推进

生成 bitmask 时会临时 `accept_tokens()` 然后 `rollback()`。

真正推进发生在 Scheduler 回收输出之后。`update_from_output()` 中：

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

`StructuredOutputManager.accept_tokens()` 内部先算约束起点，再只把内容 token 交给 grammar：

```python
def accept_tokens(self, request: "Request", new_token_ids: list[int]) -> bool:
    """Advance grammar with accepted tokens. Returns False on rejection."""
    if not request.use_structured_output or not new_token_ids:
        return True
    ...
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

这一步才是：

```text
accepted / recovered / bonus tokens 被正式提交后，先跳过仍属于 reasoning 内容的前缀，再用剩余 grammar content 推进 grammar FSM。
```

---

## 32. grammar.accept_tokens() 拒绝输出时会怎样

如果内容 token 仍被 grammar 拒绝：

```python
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

这属于异常情况。

理论上：

```text
validate_tokens + grammar_bitmask 应该保证 sampled tokens 合法。
```

如果最终 `accept_tokens()` 仍拒绝，说明 grammar 状态、bitmask 对齐或输出回收存在不一致，vLLM 会终止请求。

---

## 33. structured output 与 accepted / rejected draft 的关系

RejectionSampler 输出的是：

```text
accepted draft prefix + recovered token
或
all accepted draft + bonus token
```

Scheduler 回收时：

```text
new_token_ids = generated_token_ids
```

然后 grammar 用 `new_token_ids` 中跳过 reasoning 前缀后的内容推进：

```text
accepted draft tokens：
  推进 grammar。

recovered token：
  推进 grammar。

bonus token：
  推进 grammar。

rejected draft token：
  不在 new_token_ids 中，不推进 grammar。
```

这正好符合 spec decode 的语义：

```text
只有真正成为输出的 token 才改变 grammar 状态。
```

---

## 34. grammar bitmask 和 RejectionSampler 的顺序

顺序是：

```text
apply_grammar_bitmask(logits)
  → RejectionSampler.__call__(logits, ...)
```

因此 `RejectionSampler` 看到的是已经被 grammar 约束的 logits。

这会影响：

```text
bonus_logits：
  普通 Sampler 只能从合法 token 中采 bonus。

target_logits：
  target probability / argmax 已经排除了非法 token。

recovered token：
  residual distribution 基于 masked target logits 计算。
```

---

## 35. 一个完整例子

假设当前 grammar 状态下允许输出 JSON：

```text
当前 output: ""
允许 token: "{"
```

drafter 预测：

```text
["{", "\"", "bad"]
```

### 35.1 draft 写回 Scheduler

`update_draft_token_ids()` 调用：

```text
trim_spec_tokens(["{", "\"", "bad"])
```

假设 grammar 只接受前两个，得到：

```text
["{", "\""]
```

然后：

```text
Request.spec_token_ids = ["{", "\""]
```

### 35.2 生成 bitmask

Scheduler 调度这两个 draft 后：

```text
scheduled_spec_decode_tokens = ["{", "\""]
```

`grammar_bitmask()` 会生成三行有效 mask（请求块宽度仍是 mask_stride）：

```text
row 0：当前状态允许什么，用来验证 "{"
临时 accept "{"
row 1：accept "{" 后允许什么，用来验证 "\""
临时 accept "\""
row 2：accept 两个 draft 后允许什么，用来采 bonus
rollback 2 步
```

### 35.3 采样和回收

如果 target 接受两个 draft 并采样 bonus：

```text
new_token_ids = ["{", "\"", bonus]
```

Scheduler 最终：

```text
request.append_output_token_ids(...)
structured_output_manager.accept_tokens(request, new_token_ids)
```

grammar 真实状态推进三步。

---

## 36. 为什么 grammar_bitmask 要 rollback

`grammar_bitmask()` 需要知道：

```text
如果 draft token 被接受，下一个位置允许什么？
```

所以它必须临时推进 grammar。

但此时 target model 还没有验证 draft，draft 可能被拒绝。

如果不 rollback，会把“尚未确认的 draft tokens”提前提交到 grammar 状态，导致：

```text
后续请求状态错误；
recovered token / bonus token 对不上 grammar；
Scheduler.update_from_output() 再 accept 时重复推进。
```

所以源码在填完一个请求的所有行之后：

```python
if state_advancements > 0:
    grammar.rollback(state_advancements)
```

---

## 37. 为什么 apply_grammar_bitmask 只写部分行

如果 batch 中不是所有请求都有 structured output，或者部分 logits row 不需要 mask（例如 adaptive verification 裁掉了某些 draft 位置），就不应该对所有 rows 应用 grammar bitmask。

代码用两层过滤：

```text
1. StructuredOutputsWorker.apply_grammar_bitmask() 只为 grammar_req_ids 建映射，
   其它请求的 logits 行完全不进 kernel；
2. kernel 内 position_is_active = position_idx < num_req_logits，
   跳过超出该请求实际 logits 行数的位置。
```

这避免非 structured output 请求被错误约束，也避免被裁掉的 draft 行被写入。

---

## 38. invalid spec tokens 如何影响统计

spec decode 的统计来自 Worker 上报的计数，而不是 `SchedulerOutput` 上的 invalid 计数：

```python
num_draft_tokens = num_drafted_tokens_per_req[req_index]
num_verified = num_verified_tokens_per_req[req_index]
...
spec_decoding_stats = self.make_spec_decoding_stats(
    spec_decoding_stats,
    num_draft_tokens=num_draft_tokens,
    num_accepted_tokens=num_accepted,
    num_verified_tokens=num_verified,
)
```

而 Worker 侧的 `num_drafted` 是按“真实存在的 draft 槽”统计的：

```python
# -1 marks a draft slot without a draft token.
num_drafted = (draft_tokens != -1).sum(dim=-1)
num_bonus_tokens = self.model_state.num_new_sampled_tokens_per_step
num_in_forward = input_batch.cu_num_logits.diff() - num_bonus_tokens
num_verified = torch.minimum(num_in_forward, num_drafted)
```

这样 acceptance rate 统计可以区分：

```text
本轮真正提出的 draft 数（num_drafted）；
本轮真正送去验证的 draft 数（num_verified）；
target 接受的 draft 数（num_accepted）。
```

---

## 39. structured output 和 ordinary decode 的区别

普通 decode：

```text
每个 structured request 只有一个 logits row；
grammar_bitmask 只需一行；
Sampler 采样一个 token；
accept_tokens 推进一个 token。
```

spec decode：

```text
每个 structured request 有 len(draft_tokens) + 1 个 logits rows；
grammar_bitmask 需要模拟 draft 接受路径生成多行；
RejectionSampler 可能输出多个 token；
Scheduler 一次推进多个 token 的 grammar 状态。
```

这就是 spec decode 与 structured output 交互的核心复杂度。

---

## 40. 容易混淆的点

### 40.1 validate_tokens 会永久推进 grammar 吗？

不会。

它只校验 / 裁剪 draft token 序列，避免不合法 draft 进入调度。

### 40.2 grammar_bitmask() 里的 accept_tokens 会永久推进 grammar 吗？

不会。

`grammar_bitmask()` 会临时推进，然后 `rollback(state_advancements)`。

### 40.3 真正推进 grammar 的地方在哪里？

在 `Scheduler.update_from_output()` 中，对最终 `new_token_ids` 调用：

```text
StructuredOutputManager.accept_tokens(request, new_token_ids)
```

它内部只把 reasoning 结束位置之后的 token 交给 `grammar.accept_tokens()`。

### 40.4 rejected draft 会推进 grammar 吗？

不会。

Rejected draft 不在 `new_token_ids` 中。

### 40.5 bonus token 会被 grammar 约束吗？

会。

`grammar_bitmask()` 在 draft rows 之后为 bonus position 生成 bitmask，`apply_grammar_bitmask()` 会应用到 bonus logits row。

### 40.6 为什么 async 下要 update_draft_token_ids_in_output()？

因为 deferred scheduler output 可能已经包含占位 draft tokens（-1），但 grammar bitmask 必须基于真实 draft token ids 生成。

---

## 41. 总结

Spec decode 与 structured output 的完整交互可以概括为：

```text
grammar ready gate：
  请求必须等 grammar 编译完成后才能调度。

draft validation：
  draft tokens 写回 Scheduler 时先被 trim_spec_tokens() 去掉 padding 与 grammar-invalid 后缀。

multi-position bitmask：
  每个 structured request 按固定 mask_stride 生成 len(draft_tokens) + 1 行有效 grammar bitmask。

logits masking：
  apply_grammar_bitmask() 按 (request, position) 映射把 bitmask 对齐到 target / bonus logits rows。

sampling：
  RejectionSampler 在 masked logits 上接受 / 拒绝 draft，并采 recovered / bonus。

state commit：
  Scheduler 只用最终 new_token_ids 中的 grammar content 推进 accept_tokens()。

async repair：
  deferred sampling 前先用真实 draft tokens 修正 SchedulerOutput，并用 -1 占位无效 draft。
```

如果只记一句话：

```text
structured output 在 spec decode 中不是只 mask 最后一个 logits，而是要沿着“draft 可能被连续接受”的路径，为每个 draft 验证位置和 bonus 位置生成并对齐 grammar mask。
```
