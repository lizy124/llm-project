# 06. Structured output / grammar 如何限制采样？

源码位置：

- `vllm/sampling_params.py`
- `vllm/config/structured_outputs.py`
- `vllm/v1/request.py`
- `vllm/v1/engine/input_processor.py`
- `vllm/v1/engine/core.py`
- `vllm/v1/structured_output/__init__.py`
- `vllm/v1/structured_output/request.py`
- `vllm/v1/structured_output/backend_types.py`
- `vllm/v1/structured_output/backend_xgrammar.py`
- `vllm/v1/structured_output/backend_guidance.py`
- `vllm/v1/structured_output/backend_outlines.py`
- `vllm/v1/structured_output/utils.py`
- `vllm/v1/worker/gpu/structured_outputs.py`
- `vllm/v1/core/sched/scheduler.py`
- `vllm/v1/core/sched/output.py`
- `vllm/v1/core/sched/async_scheduler.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/sample/sampler.py`

本问题关注：guided decoding / structured output / grammar 如何从请求参数变成 grammar FSM，Scheduler 如何在每轮采样前生成合法 token bitmask，Worker 如何用 bitmask 屏蔽 logits，采样后 Scheduler 又如何推进 grammar 状态；同时说明它和 stop condition、spec decode、reasoning、prefill chunk 的关系。

---

## 1. 一句话回答

Structured output 的核心不是“采样后检查格式”，而是“采样前约束候选 token 集合”。

主链路是：

```text
请求携带 structured_outputs 参数
  → SamplingParams 校验并选择 backend
  → Request 创建 StructuredOutputRequest
  → EngineCore.preprocess_add_request() 启动 grammar 编译
  → Scheduler 等 grammar ready 后调度请求
  → Scheduler.get_grammar_bitmask() 为本轮 scheduled requests 生成 token bitmask
  → EngineCore 把 grammar_output 传给 sample_tokens()
  → ModelRunner 在 sampler 前把非法 token logits 置为 -inf
  → sampler 在被 mask 后的 logits 上执行 temperature / top-k / top-p / sampling
  → Scheduler.update_from_output() 用实际输出 token 推进 grammar FSM
```

一句话记忆：

```text
Structured output 负责“下一步哪些 token 能选”；
Sampler 负责“在能选的 token 里怎么选”；
Stop condition 负责“选完后要不要结束”。
```

---

## 2. 本文要回答的问题

```text
1. structured_outputs 参数支持哪些约束类型？
2. backend 是什么时候选择和校验的？
3. Request 为什么会进入 WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR？
4. StructuredOutputManager 负责什么？
5. grammar FSM 是如何编译、缓存和绑定到 request 的？
6. grammar bitmask 在 Scheduler 中何时生成？
7. bitmask 的维度如何和 batch / logits / spec decode 对齐？
8. Worker / ModelRunner 如何把 bitmask 应用到 logits？
9. sampler 中结构化约束和 temperature / top-k / top-p 的顺序是什么？
10. 采样后 grammar 状态在哪里推进？
11. structured output 和 stop token / EOS / stop string 的区别是什么？
12. structured output 和 speculative decoding / reasoning 有什么特殊处理？
```

---

## 3. 先给完整主链路

从一次请求进入引擎到输出 token，structured output 相关路径可以压缩成：

```text
SamplingParams( structured_outputs=... )
  → SamplingParams.verify()
  → _validate_structured_outputs()
      → 选择 backend：xgrammar / guidance / outlines
      → 校验 json / regex / choice / grammar / structural_tag

Request.__init__()
  → StructuredOutputRequest.from_sampling_params()
  → request.status = WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR

EngineCore.preprocess_add_request()
  → structured_output_manager.grammar_init(req)
      → 按 request 的 _backend 取/建 engine-level backend
      → 异步或同步 compile_grammar()
      → request.structured_output_request.grammar = Future 或 Grammar

Scheduler
  → grammar ready 后把 request 从 blocked waiting 状态提升为 WAITING
  → schedule()
  → _update_after_schedule() 标记 has_structured_output_requests
  → get_grammar_bitmask(scheduler_output)
      → structured_output_manager.grammar_bitmask(...)
      → GrammarOutput(request_ids, bitmask)

EngineCore.step()
  → execute_model(scheduler_output, non_block=True)
  → grammar_output = scheduler.get_grammar_bitmask(scheduler_output)
  → sample_tokens(grammar_output)

ModelRunner.sample()
  → structured_outputs_worker.apply_grammar_bitmask(...)
  → sampler(logits) 或 rejection_sampler(logits)

Scheduler.update_from_output()
  → _update_request_with_output()
  → structured_output_manager.accept_tokens(request, new_token_ids)
  → stop / finish / output 回传
```

对应入口：

- 参数校验：`vllm/sampling_params.py` 中的 `SamplingParams.verify()` / `_validate_structured_outputs()`
- Request 创建 structured request：`vllm/v1/request.py` 中的 `Request.__init__()`
- grammar 初始化：`vllm/v1/engine/core.py` 中的 `EngineCore.preprocess_add_request()`
- grammar bitmask 生成：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.get_grammar_bitmask()`
- Worker 侧应用 bitmask：`vllm/v1/worker/gpu/structured_outputs.py` 中的 `StructuredOutputsWorker.apply_grammar_bitmask()`
- 采样后推进 FSM：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.update_from_output()` 调用 `StructuredOutputManager.accept_tokens()`

---

## 4. structured_outputs 参数表示什么

`StructuredOutputsParams` 定义在 `vllm/sampling_params.py`。

它支持的主要约束类型是：

```text
json              # JSON schema
regex             # 正则表达式
choice            # 只能输出某几个字符串之一
grammar           # 用户提供 grammar
json_object       # 任意 JSON object
structural_tag    # 结构化 tag 输出
```

此外还有非约束类的选项：

```text
disable_any_whitespace
disable_additional_properties
whitespace_pattern
_backend（由校验阶段写入）
_backend_was_auto（记录 backend 是否由 auto 选出）
```

这些约束字段互斥。

`__post_init__()` 会校验：

```text
只能指定一种 structured output constraint；
至少要指定一种 constraint。
```

所以 structured output 请求不是“多个约束叠加”，而是：

```text
每个请求选择一个结构化约束，编译成一个 grammar FSM。
```

---

## 5. structured output backend 配置

全局配置定义在 `vllm/config/structured_outputs.py`。

`StructuredOutputsConfig.backend` 支持：

```text
auto
xgrammar
guidance
outlines
```

重要配置包括：

```text
backend
  选择结构化输出后端。

disable_any_whitespace
  JSON 输出是否禁止任意 whitespace；只支持 xgrammar / guidance。

disable_additional_properties
  guidance backend 下是否禁用 additionalProperties。

reasoning_parser / reasoning_parser_plugin / enable_in_reasoning
  和 reasoning 模型结合时，决定结构化约束是否在 reasoning 阶段生效。
```

配置校验在 `StructuredOutputsConfig._validate_structured_output_config()` 中：

```text
disable_any_whitespace 只能配 xgrammar / guidance；
disable_additional_properties 只能配 guidance。
```

---

## 6. backend 是什么时候选择和校验的

请求参数校验入口在 `InputProcessor._validate_params()`：

```text
sampling_params.verify(
  model_config,
  speculative_config,
  structured_outputs_config,
  tokenizer,
)
```

其中 structured output 的校验在：

```text
SamplingParams._validate_structured_outputs()
```

### 6.1 基础限制

校验会先处理几类基础限制：

```text
1. diffusion LLM 暂不支持 structured outputs。
2. structured outputs 需要 tokenizer，不能 skip_tokenizer_init。
3. V1 不支持 request-level backend 混用（只能跟随 engine 配置）。
4. choice 不能为空列表。
5. grammar / json / structural_tag 不能为空字符串。
6. json_object 如果显式设置，只能是 True。
7. regex 不能包含 NUL 字符。
8. json / structural_tag 会做嵌套深度检查。
```

### 6.2 backend=auto 的选择策略

如果 backend 是 `auto`，校验逻辑会尝试：

```text
1. 优先 validate_xgrammar_grammar()
   成功则 backend = xgrammar

2. 如果 xgrammar 不支持：
   - Mistral Tekken tokenizer + Lark grammar 走 guidance；
   - 非 Tekken Mistral tokenizer 或 guidance 不支持的 schema，fallback 到 outlines；
   - 否则 fallback 到 guidance。
```

这说明 backend 不是每步动态选择，而是在请求校验阶段就写入：

```text
sampling_params.structured_outputs._backend
```

---

## 7. Request 如何挂上 structured output 状态

`Request.__init__()` 中会执行：

```text
self.structured_output_request = StructuredOutputRequest.from_sampling_params(
    sampling_params
)
```

如果请求有 structured output：

```text
request.status = WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
```

`use_structured_output` 只是判断：

```text
self.structured_output_request is not None
```

### 7.1 StructuredOutputRequest 保存什么

`StructuredOutputRequest` 定义在 `vllm/v1/structured_output/request.py`。

核心字段是：

```text
params
_grammar                 # Future[StructuredOutputGrammar] / Grammar / Exception
reasoning_ended
reasoning_parser_kwargs
reasoner
masked_reasoning_end_ids
```

其中 `_grammar` 可以是 Future，因为 grammar 编译可能是异步的。`grammar` property 会在 Future 完成时把它转成 Grammar 或 Exception。

### 7.2 structured_output_key

`structured_output_key` 会把请求参数标准化成：

```text
(StructuredOutputOptions, grammar_spec)
```

例如：

```text
json          → (JSON, json_str)
json_object   → (JSON_OBJECT, "")
regex         → (REGEX, regex)
choice        → (CHOICE, json.dumps(choice))
grammar       → (GRAMMAR, grammar)
structural_tag→ (STRUCTURAL_TAG, structural_tag)
```

实现位于 `get_structured_output_key()`。

---

## 8. grammar 是如何编译的

grammar 编译由 `StructuredOutputManager` 负责。

### 8.1 grammar_init 的触发点

`EngineCore.preprocess_add_request()` 创建 `Request` 后，如果发现请求使用 structured output：

```text
if req.use_structured_output:
    self.structured_output_manager.grammar_init(req)
```

注释强调：

```text
grammar_init 只在 input processing thread 调用；
每个 request 的 structured_output_request 相互独立；
grammar 编译可以异步；
Scheduler 会在调度前检查 grammar 是否 ready。
```

### 8.2 backend 按名字缓存

`StructuredOutputManager` 维护：

```python
self.backends: dict[str, StructuredOutputBackend] = {}
```

`_get_backend(backend_name)` 在第一次使用时创建：

```text
xgrammar  → XgrammarBackend
guidance  → GuidanceBackend
outlines  → OutlinesBackend
```

注意当前实现是 **按 backend 名字缓存多个 backend**，不再是“只能有一个 engine-level backend”。但请求级 backend 选择仍受 `SamplingParams._validate_structured_outputs()` 约束：请求里的 `_backend` 必须和 engine 配置一致，否则报错。

### 8.3 异步还是同步编译

默认情况下会异步编译：

```python
grammar = self.executor.submit(self._create_grammar, request, backend)
```

但 `external_launcher` 模式下会同步编译，以避免 TP ranks 因 grammar ready 时间不同而死锁：

```python
self._use_async_grammar_compilation = (
    vllm_config.parallel_config.distributed_executor_backend
    != "external_launcher"
)
```

`_create_grammar()` 会取出 `(request_type, grammar_spec)` 和 `sampling_params.all_stop_token_ids`，然后调用：

```python
backend.compile_grammar(
    request_type, grammar_spec, stop_token_ids=stop_token_ids
)
```

把 stop token ids 传给 backend，是为了让 grammar 在终止前屏蔽 EOS / stop token。

### 8.4 Scheduler 如何等待 grammar ready

请求初始状态是：

```text
WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
```

`Scheduler._handle_blocked_waiting_request()` 会检查：

```text
if request.status == WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR:
    grammar = request.structured_output_request.grammar
    如果 grammar 仍为 None → 本步跳过
    如果 grammar 是 Exception → 记录 RequestError，本步跳过
    否则 request.status = WAITING
```

`StructuredOutputRequest.grammar` 属性内部会检查 Future 是否完成。所以请求不会在 grammar 未编译完成时进入正常调度。

---

## 9. StructuredOutputBackend 和 Grammar 的抽象

抽象定义在 `vllm/v1/structured_output/backend_types.py`。

### 9.1 Engine-level backend

`StructuredOutputBackend` 是 engine-level 的后端 dataclass，核心接口：

```text
compile_grammar(request_type, grammar_spec, stop_token_ids=None)
    -> StructuredOutputGrammar
destroy()
```

注意 bitmask 分配不再由 backend 提供，而是统一使用：

```text
vllm/v1/structured_output/utils.py::allocate_token_bitmask(num_rows, vocab_size)
```

### 9.2 Request-level grammar

`StructuredOutputGrammar` 是 request-level 的状态机，核心接口：

```text
accept_tokens(request_id, tokens) -> bool
validate_tokens(tokens) -> list[int]
rollback(num_tokens)
fill_bitmask(bitmask, batch_index)
is_terminated()
reset()
```

`accept_tokens()` 的约定是：

```text
接受失败时必须保持 grammar 状态不变。
```

可以这样理解：

```text
Backend 负责编译 grammar；
Grammar 负责维护某个请求当前生成到哪一步，以及下一步哪些 token 合法。
```

---

## 10. XGrammar backend 做了什么

`XgrammarBackend` 定义在 `vllm/v1/structured_output/backend_xgrammar.py`。

### 10.1 初始化 tokenizer info 和 compiler

初始化时会构造：

```text
xgr.TokenizerInfo
xgr.GrammarCompiler
```

xgrammar 对特殊 token 的处理依赖请求类型（JSON 不允许特殊 token，structural tag 可能允许），因此 backend 维护两个 compiler：

```text
compiler             # JSON / regex / 普通 grammar，过滤特殊 token
full_vocab_compiler  # structural tag / Lark grammar，可能允许特殊 token
```

`GrammarCompiler` 开启缓存：

```text
max_threads=8
cache_enabled=True
cache_limit_bytes=VLLM_XGRAMMAR_CACHE_MB * 1024 * 1024
```

### 10.2 compile_grammar

`compile_grammar()` 根据请求类型调用不同编译入口：

```text
JSON           → compile_json_schema(grammar_spec)
JSON_OBJECT    → compile_json_schema('{"type": "object"}')
GRAMMAR        → Lark 语法走 compile_lark()，否则 compile_grammar()
REGEX          → compile_regex_with_timeout(...)
CHOICE         → choice_as_grammar(...) 后 compile_grammar()
STRUCTURAL_TAG → compile_structural_tag(...)
```

最后返回：

```text
XgrammarGrammar(
  matcher=xgr.GrammarMatcher(
      ctx,
      override_stop_tokens=list(stop_token_ids) if stop_token_ids else None,
      max_rollback_tokens=num_speculative_tokens,
  ),
  vocab_size=...,
  ctx=compiled_context,
)
```

`max_rollback_tokens` 由 `speculative_config.num_speculative_tokens` 决定，保证 bitmask 预演 draft 后可以回滚。

### 10.3 XgrammarGrammar 如何推进状态

`XgrammarGrammar.accept_tokens()` 会逐个调用：

```text
matcher.accept_token(token)
```

成功后增加 `num_processed_tokens`，并更新：

```text
_is_terminated = matcher.is_terminated()
```

如果中途失败，会回滚已经接受的部分，并返回 False。grammar 已 terminated 时，后续 token 直接忽略。

### 10.4 validate_tokens 和 rollback

`validate_tokens()` 会临时尝试接受一串 tokens，但最后 rollback 回原状态，只返回能被接受的前缀。

这对 spec decode 很重要：

```text
先验证 draft tokens 哪些符合 grammar，
但不能真的推进 FSM，
因为最终是否接受这些 draft token 还要等 target model 验证。
```

`GuidanceGrammar` 和 `OutlinesGrammar` 也实现同一组接口。

---

## 11. Scheduler 何时标记本轮有 structured output

Scheduler 每轮 schedule 后会调用 `_update_after_schedule()`。

它会更新每个请求的 `num_computed_tokens`，并判断当前请求是否还处于 prefill chunk：

```text
request.is_prefill_chunk = request.num_computed_tokens < (
  request.num_tokens + request.num_output_placeholders
)
```

然后设置：

```text
scheduler_output.has_structured_output_requests |= (
  request.use_structured_output and not request.is_prefill_chunk
)
```

这说明：

```text
prefill chunk 阶段不生成 structured output bitmask；
只有真正要采样输出 token 的阶段才需要 grammar bitmask。
```

`AsyncScheduler._update_after_schedule()` 还会维护两个额外标记：

```text
pending_structured_output_tokens：
  本步是否还有 structured output 请求的 token 未就绪（有 output placeholder）。
has_structured_output_spec_decode：
  本步是否有 structured output 请求带 spec tokens。
```

EngineCore 的 batch queue 路径会据此决定是否先取 draft token ids 再算 bitmask。

---

## 12. Scheduler.get_grammar_bitmask() 做什么

入口：

```text
Scheduler.get_grammar_bitmask(scheduler_output)
```

主逻辑：

```text
1. 如果 scheduler_output.has_structured_output_requests 为 False，直接返回 None。
2. 从 scheduler_output.num_scheduled_tokens 中收集 structured output 请求 id，
   跳过 prefill chunk。
3. 调 structured_output_manager.grammar_bitmask(
       self.requests,
       structured_output_request_ids,
       scheduler_output.scheduled_spec_decode_tokens,
   )
4. 返回 GrammarOutput(structured_output_request_ids, bitmask)
```

`GrammarOutput` 里保存两样东西：

```text
structured_output_request_ids
grammar_bitmask
```

它跟 `SchedulerOutput` 分开，是因为：

```text
SchedulerOutput 先给 Worker 启动 forward；
grammar bitmask 可以在 forward 期间并行计算；
最后 sample_tokens() 再消费 grammar_output。
```

`EngineCore.step()` 的顺序也体现了这个并行意图：

```text
future = model_executor.execute_model(scheduler_output, non_block=True)
grammar_output = scheduler.get_grammar_bitmask(scheduler_output)
model_output = future.result()
if model_output is None:
    model_output = model_executor.sample_tokens(grammar_output)
```

---

## 13. grammar_bitmask 的 shape 和含义

`StructuredOutputManager.grammar_bitmask()` 定义在 `vllm/v1/structured_output/__init__.py`。

### 13.1 bitmask 分配

第一次使用时，它会分配：

```text
max_batch_size * (1 + max_num_spec_tokens)
```

行 bitmask，每行 `ceil(vocab_size / 32)` 个 int32。分配函数是 `utils.allocate_token_bitmask()`，初始值全为 -1（允许所有 token）。

含义是：

```text
非 spec decode：每个 request 需要 1 行 bitmask。

spec decode：每个 request 需要：
  num_spec_tokens 行 draft token 的 bitmask
  + 1 行 bonus / normal sampled token 的 bitmask
```

因此每个 request 的固定块宽度是：

```text
mask_stride = max_num_spec_tokens + (1 if not diffusion else 0)
```

diffusion 模型没有 AR bonus token，所以不预留 bonus 行。

### 13.2 每一行 bitmask 表示什么

每一行是 packed int32 bitmask：

```text
shape roughly = [num_masks, ceil(vocab_size / 32)]
```

每个 bit 表示一个 token 是否允许。

在 worker 侧应用时，非法 token logits 会被写成：

```text
-inf
```

### 13.3 spec decode 下如何临时推进 FSM

对于每个 structured output request，manager 会遍历：

```text
chain(scheduled_spec_decode_tokens[req_id], (-1,))
```

每一步：

```text
1. 先 fill 当前 grammar 状态下的 bitmask。
2. 根据 _get_constraint_bounds() 决定该行是否应用 grammar
   （reasoning 未结束时前几行可能不约束）。
3. 如果 token 是 -1，后续位置不再应用 grammar bitmask。
4. 如果 token 不是 -1 且到达 grammar_start，则临时 accept_tokens(token) 推进 FSM。
5. 如果 grammar 拒绝，后续位置标记为 invalid，不再推进。
6. 处理完所有行后 rollback(state_advancements)。
```

对应代码结构：

```python
if token == -1:
    padding_or_grammar_invalid = True
elif i >= grammar_start:
    if not grammar.is_terminated() and grammar.accept_tokens(req_id, [token]):
        state_advancements += 1
    else:
        padding_or_grammar_invalid = True
...
if state_advancements > 0:
    grammar.rollback(state_advancements)
```

这个设计解决了 spec decode 的问题：

```text
要为 draft token 的每个位置生成合法 token mask，
就必须模拟 FSM 前进；
但这些 draft token 尚未被最终接受，
所以 bitmask 生成完必须 rollback。
```

### 13.4 大 batch 的并行填充

当 batch 很大且没有 spec tokens 时，`grammar_bitmask()` 会把请求分批提交给 `executor_for_fillmask` 线程池并行填 bitmask。阈值由 `fill_bitmask_parallel_threshold` 控制，默认按 `max_num_seqs` 判断。

---

## 14. reasoning 场景下什么时候启用 bitmask

Structured output 可以和 reasoning parser 结合。

当前实现由 `_get_constraint_bounds()` 返回约束起点，不再维护单独的布尔开关：

```text
_CONSTRAINED_FROM_START = ConstraintBounds(0, 0)
_NO_SPEC_TOKENS = ConstraintBounds(1, 1)
```

规则是：

```text
如果 enable_in_reasoning=True：
  从第一个 token 开始就应用 grammar。

如果 request.reasoning_ended 已为 True：
  从第一个 token 开始应用 grammar。

如果没有 reasoner：
  从第一个 token 开始应用 grammar。

否则：
  - 没有 spec tokens 时，返回 _NO_SPEC_TOKENS，bonus 行不约束；
  - 有 spec tokens 时，用 reasoner.find_reasoning_end() /
    is_reasoning_end_streaming() 找到 reasoning 结束位置，
    只约束结束位置之后的内容。
```

这解决的是“思考内容”和“最终结构化答案”之间的边界问题：

```text
有些模型先输出 reasoning，再输出 JSON；
如果过早施加 JSON grammar，会把 reasoning 阶段也限制成 JSON。
```

另外 `_masked_reasoning_ends()` 会计算那些“既是 reasoning 结束标记、又是 grammar 不允许的首个内容 token”的 token id，并在 reasoning 阶段把它们从 bitmask 中屏蔽，避免模型采样到必然非法的结束标记。

---

## 15. Worker 如何把 grammar bitmask 应用到 logits

Worker 侧由：

```text
vllm/v1/worker/gpu/structured_outputs.py::StructuredOutputsWorker
```

完成。它不再使用 Scheduler 的 request 顺序，而是按 `input_batch.req_ids` 重新映射。

`StructuredOutputsWorker` 初始化时持有：

```text
logits_indices: UvaBufferPool(1, torch.int32)
grammar_bitmask: UvaBufferPool((1, ceil(vocab_size / 32)), torch.int32)
mask_stride: 每个 request 的 bitmask 行数
```

`ModelRunner.sample()` 中调用：

```python
self.structured_outputs_worker.apply_grammar_bitmask(
    logits,
    input_batch,
    grammar_output.structured_output_request_ids,
    grammar_output.grammar_bitmask,
)
```

---

## 16. apply_grammar_bitmask 如何对齐 batch 与 logits

### 16.1 为什么需要重新映射

Scheduler 生成的 bitmask 顺序是：

```text
grammar_output.structured_output_request_ids
```

但 GPU worker 的 batch 顺序是：

```text
input_batch.req_ids
```

两者不一定一致。

`apply_grammar_bitmask()` 先构造 `req_id -> batch_idx` 映射，再为每个 structured request 生成：

```text
mapping = [
    req_id_to_idx[req_id] * self.mask_stride + position
    for req_id in grammar_req_ids
    for position in range(self.mask_stride)
]
```

这个 mapping 同时编码了 request 在 batch 中的行号和该 request 内的 bitmask 位置。

### 16.2 spec decode 下如何对齐 logits 行

kernel 用 `input_batch.cu_num_logits` 找到每个 request 的 logits 起始行：

```python
logits_idx = tl.load(cu_num_logits_ptr + req_idx)
num_req_logits = tl.load(cu_num_logits_ptr + req_idx + 1) - logits_idx
logits_idx += position_idx
position_is_active = position_idx < num_req_logits
```

因此：

```text
position 0 对应 bonus / 普通采样行；
position 1..N 对应 draft 行；
超出 num_req_logits 的位置自动跳过。
```

这条“超出则跳过”的规则也兼容 adaptive verification 压缩后的 batch。

### 16.3 Triton kernel 如何 mask

`_apply_grammar_bitmask_kernel` 会：

```text
1. 读取 packed int32 bitmask。
2. unpack 成 BLOCK_SIZE 个 bool。
3. 对非法 token 位置写入 -inf。
```

核心逻辑：

```python
bitmask = ((packed_bitmask[:, None] >> (tl.arange(0, 32)[None, :])) & 1) == 0
...
tl.store(
    logits_ptr + logits_idx * logits_stride + block_offset,
    -float("inf"),
    mask=position_is_active & bitmask & (block_offset < vocab_size),
)
```

---

## 17. sampler 中 structured output 的位置

structured output mask 发生在 sampler 之前。

之后 `Sampler.__call__()` 会进入正常采样流程：

```text
Sampler.__call__()
  → sample()
  → apply_sampling_params()
      → logit_bias
      → penalties
      → bad_words
      → thinking budget
      → temperature
      → min_p
  → top_k / top_p
  → gumbel_sample 或 flashinfer_sample / xpu_sample
```

对应入口：

- worker GPU sampler 入口：`vllm/v1/worker/gpu/sample/sampler.py` 中的 `Sampler.__call__()`
- worker GPU sampling params 应用：同文件的 `Sampler.apply_sampling_params()`
- worker GPU sample 主流程：同文件的 `Sampler.sample()`

因此结构化约束和其他采样参数的关系是：

```text
先由 grammar bitmask 删除非法 token；
再在剩余 token 上应用普通采样策略。
```

如果某个 token 被 grammar 禁止，即使它原始 logits 很高，也会变成 `-inf`，不会进入后续 top-k / top-p / sampling。

---

## 18. 采样后 grammar 状态在哪里推进

采样完成后，`Scheduler.update_from_output()` 会更新 request。

核心顺序是：

```text
1. 从 ModelRunnerOutput 取 generated_token_ids。
2. 调 _update_request_with_output() 写入 request 输出，并检查 stop。
3. 如果请求有输出 token：
   structured_output_manager.accept_tokens(request, new_token_ids)
4. 如果 grammar 拒绝，则 request FINISHED_ERROR，且 resumable=False。
```

对应代码：

```python
if new_token_ids and not self.structured_output_manager.accept_tokens(
    request, new_token_ids
):
    request.status = RequestStatus.FINISHED_ERROR
    request.resumable = False
```

`StructuredOutputManager.accept_tokens()` 内部会：

```text
1. 用 _get_constraint_bounds(..., spec_tokens_committed=True)
   计算 grammar 起点；
2. 如果起点超过 token 数，直接返回 True；
3. 置 structured_req.reasoning_ended = True；
4. grammar.accept_tokens(request.request_id, new_token_ids[grammar_start:])
```

这说明：

```text
grammar 状态推进发生在 Scheduler 回收真实输出后，
不是 Worker sampler 内部。
```

这样做的好处是：

```text
Scheduler 持有 request 的权威状态；
spec decode 的接受 / 拒绝、stop、preemption 等都能统一对账。
```

---

## 19. speculative decoding 下的特殊处理

Structured output 和 spec decode 有三个关键交互。

### 19.1 draft token 在写入 request 前被 trim

当 worker 生成 draft tokens 后，Scheduler 在 `update_draft_token_ids()` 中调用：

```text
request.spec_token_ids = structured_output_manager.trim_spec_tokens(
    request, spec_token_ids
)
```

`trim_spec_tokens()` 会：

```text
1. 去掉 -1 padding；
2. 计算 grammar_start；
3. grammar 已 terminated 时只保留 grammar_start 之前的前缀；
4. 否则用 grammar.validate_tokens() 截断非法后缀，并保留最多一个额外位置。
```

这会过滤掉不符合 grammar 的 draft 后缀。

### 19.2 已进入 SchedulerOutput 的 spec tokens 只做截断和 padding

batch queue / async 场景下，`update_draft_token_ids_in_output()` 会：

```text
1. 截断 draft tokens 到本轮 scheduled 数量。
2. 用 -1 补齐回原槽位数。
3. 写回 scheduler_output.scheduled_spec_decode_tokens。
```

注意它 **不在这里做 grammar validate，也不维护单独的 invalid 计数**。代码注释明确说明：

```text
Preserve draft slots; rejection sampling handles grammar violations.
```

这些 `-1` 会让 rejection kernel 直接把对应 draft 判为无效并拒绝，从而在采样阶段保证结果合法。

### 19.3 bitmask 生成时模拟 draft token 推进

如前文所述，`grammar_bitmask()` 会为 spec tokens 临时 accept，再 rollback。

所以 spec decode 下的原则是：

```text
trim_spec_tokens 用于提前剪掉明显非法的 draft 后缀；
grammar_bitmask 用于约束 target / bonus 位置；
accept_tokens 只在最终输出回收时真正推进 FSM；
已调度的非法 draft 由 rejection sampler 拒绝。
```

---

## 20. structured output 和 stop condition 的区别

Structured output 和 stop condition 经常容易混淆。

### 20.1 structured output

它回答的是：

```text
当前 grammar 状态下，下一步哪些 token 可以被采样？
```

作用点：

```text
采样前 logits mask。
```

### 20.2 stop condition

它回答的是：

```text
已经生成了这些 token，请求是否应该结束？
```

作用点：

```text
采样后 Scheduler.update_from_output()。
```

### 20.3 二者可以同时存在

例如 JSON schema 约束会限制每一步 token 必须形成合法 JSON；但请求仍然可能因为：

```text
EOS
stop token
stop string
max_tokens
length cap
```

结束。

编译 grammar 时，`all_stop_token_ids` 会传给 backend，让 grammar 在终止前屏蔽这些 stop token，避免结构化输出被提前截断。

所以：

```text
structured output 不替代 stop；
stop 也不替代 structured output。
```

---

## 21. 为什么 prefill chunk 不生成 grammar bitmask

Scheduler 标记 structured output 请求时有条件：

```text
request.use_structured_output and not request.is_prefill_chunk
```

原因是：

```text
prefill 阶段是在处理 prompt，不是在采样新的输出 token；
grammar bitmask 只用于限制“下一步采样候选 token”。
```

如果 chunked prefill 还没到最后一段，不会产生需要返回给用户的新 token，也不需要 grammar mask。

---

## 22. bitmask 为空、终止和 full mask

`StructuredOutputManager._fill_bitmasks()` 中有一个分支：

```text
if apply_bitmask and not grammar.is_terminated():
    grammar.fill_bitmask(...)
else:
    bitmask[index].fill_(self._full_mask)
```

`_full_mask` 是：

```text
torch.tensor(-1, dtype=torch.int32)
```

这表示：

```text
当不需要应用 grammar 或 grammar 已 terminated 时，
该行 bitmask 允许所有 token，
不再额外限制 logits。
```

如果该行还有 `masked_ids`（reasoning 阶段需要屏蔽的隐式 reasoning-end token），会在 full mask 基础上把这些 bit 清掉。

如果最终真实输出 token 被 grammar 拒绝，Scheduler 会把请求置为：

```text
FINISHED_ERROR
```

并标记 `resumable=False`。

---

## 23. 几个容易混淆的点

### 23.1 grammar bitmask 不负责 detokenize

bitmask 工作在 token id 维度：

```text
[vocab token id] -> allowed / disallowed
```

它不负责把 token 还原成字符串，也不负责做 stop string 匹配。

### 23.2 grammar 编译不在每一步重复做

grammar 编译在请求进入时由 `grammar_init()` 启动。

每一步只是：

```text
根据当前 FSM 状态 fill_bitmask。
```

### 23.3 Scheduler 持有 grammar 权威状态

Worker 只是使用 bitmask mask logits。

真正的 FSM 推进发生在 Scheduler 回收输出后。

### 23.4 request id 顺序和 GPU batch 顺序可能不同

所以 worker 侧必须把 Scheduler 生成的 bitmask 重新对齐到 `input_batch.req_ids` / `cu_num_logits` 行。

### 23.5 spec decode 下不能直接 advance grammar

draft token 还不一定被接受，因此只能：

```text
trim_spec_tokens 或临时 accept + rollback。
```

最终 accepted tokens 才会在 `update_from_output()` 中推进 grammar。

### 23.6 structured output 不等于 allowed_token_ids

`allowed_token_ids` 更像静态 logit bias / token 白名单。

structured output 是动态 FSM：

```text
合法 token 集合会随着已生成 token 不断变化。
```

---

## 24. 最终可以记成一张表

| 阶段 | 关键代码 | 核心产物 | 作用 |
|---|---|---|---|
| 请求参数 | `StructuredOutputsParams` | json / regex / choice / grammar 等 | 表达用户想要的结构化约束 |
| 参数校验 | `_validate_structured_outputs()` | `_backend` | 校验约束合法性并选择 backend |
| 请求创建 | `Request.__init__()` | `StructuredOutputRequest` | 把 structured output 状态挂到 request 上 |
| grammar 初始化 | `StructuredOutputManager.grammar_init()` | Future 或 Grammar | 异步 / 同步编译 request-level grammar |
| 等待 ready | `_handle_blocked_waiting_request()` | WAITING 状态 | grammar ready 后请求才可调度 |
| 调度标记 | `_update_after_schedule()` | `has_structured_output_requests` | 标记本轮是否需要 grammar bitmask |
| bitmask 生成 | `get_grammar_bitmask()` / `grammar_bitmask()` | `GrammarOutput` | 为本轮采样位置生成合法 token mask |
| Worker 对齐 | `StructuredOutputsWorker.apply_grammar_bitmask()` | mapping / logits indices | 将 request 顺序对齐到 GPU batch / logits 行 |
| logits mask | `_apply_grammar_bitmask_kernel` | masked logits | 非法 token logits 变成 `-inf` |
| 采样 | `Sampler.__call__()` | sampled token | 在被约束后的 logits 上执行采样 |
| 状态推进 | `StructuredOutputManager.accept_tokens()` | 更新 FSM | 用真实输出 token 推进 grammar 状态 |
| spec 过滤 | `trim_spec_tokens()` | 合法 draft 前缀 | 过滤不符合 grammar 的 draft tokens |

---

## 25. 一句话总结

Structured output 在 vLLM V1 中是一条“请求级 grammar FSM + 每步 bitmask + 采样前 logits mask + 采样后 FSM 推进”的链路：

```text
请求参数决定 grammar；
EngineCore 负责启动 grammar 编译；
Scheduler 负责等待 grammar ready、生成 bitmask、推进 FSM；
Worker / ModelRunner 负责把 bitmask 应用到 logits；
Sampler 只在被允许的 token 集合中采样。
```

如果只记住一句话，就是：

```text
structured output 是采样前的动态 token 合法性约束；它约束候选集合，不负责停止判断，也不在 Worker 中维护最终 grammar 状态。
```
