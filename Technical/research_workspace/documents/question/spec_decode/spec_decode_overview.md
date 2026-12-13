# vLLM V1 Spec Decode 逻辑梳理

源码位置：

- `vllm/config/speculative.py`
- `vllm/config/vllm.py`
- `vllm/v1/engine/core.py`
- `vllm/v1/request.py`
- `vllm/v1/core/sched/scheduler.py`
- `vllm/v1/core/sched/async_scheduler.py`
- `vllm/v1/core/sched/output.py`
- `vllm/v1/core/kv_cache_manager.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/input_batch.py`
- `vllm/v1/worker/gpu/states.py`
- `vllm/v1/worker/gpu/spec_decode/`
- `vllm/v1/worker/gpu/sample/sampler.py`
- `vllm/v1/outputs.py`
- `vllm/v1/structured_output/__init__.py`
- `vllm/v1/structured_output/utils.py`

本文按“先定边界，再走主链路，再拆关键阶段，最后总结接口和状态修正”的方式，梳理 vLLM V1 speculative decoding 的完整机制。

它和 `scheduler`、`executor_worker_model_runner`、`sampling_and_output` 都有关，但本目录专门把分散在 Scheduler、ModelRunner、Sampler、KV cache、structured output 和 output recovery 里的逻辑串成一个闭环。

---

## 0. 梳理规划

参考 `executor_worker_model_runner` 目录的文档风格，本文不是逐个 helper 函数的字典式说明，而是先回答几个最关键的问题：

```text
1. Spec decode 在 vLLM V1 中解决什么问题？
2. 它为什么不是单纯 sampler 分支，而是一条跨层协议？
3. draft tokens 从哪里来，如何挂在 Request 状态上？
4. Scheduler 如何把 draft tokens 调度给 target model 验证？
5. ModelRunner 如何构造 spec decode forward 的输入和 logits 布局？
6. RejectionSampler 如何接受 / 拒绝 draft tokens？
7. accepted / recovered / bonus tokens 如何回到 Scheduler 并落账？
8. KV cache、num_computed_tokens、grammar、logprobs、OutputProcessor 如何保持一致？
9. async scheduling、PP、chunked prefill、KV connector 等边界如何影响 spec decode？
10. 相关专题文档之间如何阅读？
```

本目录要回答的问题分成 10 组：

```text
1. Spec decode 在 vLLM 中的角色和边界；
2. draft tokens 和 Request 状态；
3. Scheduler spec decode 调度流程；
4. 本轮 spec decode 的 logits 行号布局；
5. ModelRunner spec forward；
6. RejectionSampler 接受 / 拒绝流程；
7. KV cache 和 num_computed_tokens 一致性；
8. structured output / grammar 交互；
9. output recovery 和 Scheduler.update_from_output；
10. 限制、边界和容易踩坑场景。
```

阅读顺序建议：

```text
spec_decode_overview.md
  → 01_spec_decode_role.md
  → 02_draft_tokens_and_request_state.md
  → 03_scheduler_spec_decode_flow.md
  → 04_spec_decode_metadata.md
  → 05_model_runner_spec_forward.md
  → 06_rejection_sampler_flow.md
  → 07_kv_cache_and_num_computed_tokens.md
  → 08_structured_output_interaction.md
  → 09_output_recovery_and_scheduler_update.md
  → 10_limitations_and_edge_cases.md
```

如果只想先抓主线，可以先读：

```text
spec_decode_overview.md
  → 03_scheduler_spec_decode_flow.md
  → 04_spec_decode_metadata.md
  → 06_rejection_sampler_flow.md
  → 09_output_recovery_and_scheduler_update.md
```

---

## 1. 一句话回答

Spec decode 的本质是：

```text
用便宜路径先猜多个 draft tokens，
再用 target model 一次 forward 验证这些 token，
通过 rejection sampling 接受一段前缀，
拒绝时采一个 recovered token，
全部接受时补一个 bonus token，
最后把 request、KV cache、grammar、logprobs 和输出状态修正到一致。
```

它不是一个独立组件，而是一条贯穿多层的协议：

```text
SpeculativeConfig / SpeculatorConfig
  → Scheduler.num_spec_tokens / num_lookahead_tokens
  → Request.spec_token_ids
  → SchedulerOutput.scheduled_spec_decode_tokens
  → InputBatch.num_draft_tokens_per_req / RequestState.draft_tokens
  → target model forward / logits
  → RejectionSampler
  → ModelRunnerOutput.sampled_token_ids
  → Scheduler.update_from_output()
  → Request.output_token_ids / num_computed_tokens 修正
  → speculator.propose() 产生下一轮 draft
  → Scheduler.update_draft_token_ids()
```

最小心智模型：

```text
Spec decode = speculator 猜 token + Scheduler 调度候选 + target model 验 token + RejectionSampler 选 token + Scheduler 回写账本。
```

---

## 2. 它解决什么问题

普通 generation 每轮通常只让 target model 产生一个 token：

```text
当前上下文
  → target model forward
  → logits
  → Sampler
  → 1 个 token
```

spec decode 希望把一次 target model forward 变成“验证多个候选 token”：

```text
当前上下文
  → drafter 先猜 [d1, d2, d3, ...]
  → target model 一次 forward 验证这些 draft tokens
  → 接受尽可能长的 draft prefix
  → 如果全接受，再额外采 bonus token
```

如果 drafter 足够快、acceptance rate 足够高，target model 的一次 forward 就能推进多个 token，从而提高吞吐。

但难点也在这里：

```text
draft tokens 被猜过、调度过、forward 过，
不代表它们一定是最终输出。
```

所以系统必须区分：

```text
candidate tokens：drafter 猜出来的候选；
verified tokens：target model 验证过的位置；
accepted tokens：真正被接受的 draft prefix；
recovered token：draft 被拒绝后 target / residual 分布采出来的替代 token；
bonus token：所有 draft 都接受后额外采样的 token；
finalized tokens：写入 Request.output_token_ids 的真实输出。
```

一句话：

```text
spec decode 的收益来自“多 token 验证”，复杂度来自“只提交 accepted/finalized token”。
```

---

## 3. 和普通 decode 的关键差异

| 阶段 | 普通 decode | spec decode |
|---|---|---|
| 请求状态 | 只看 prompt + output tokens | 还要暂存 `Request.spec_token_ids` |
| Scheduler token 模型 | `num_tokens` / `num_computed_tokens` | `num_tokens_with_spec = num_tokens + len(spec_token_ids)` |
| KV allocation | 为本轮 token 分配 slot | 还要传 `num_lookahead_tokens` |
| Worker batch | 每个请求通常追加 1 个 decode token | 在真实 token 后追加 draft tokens |
| logits 布局 | 每个请求通常 1 行 logits | target verification rows + bonus rows |
| sampler | `Sampler` | `RejectionSampler`，内部仍复用普通 `Sampler` |
| 输出 token 数 | 每请求通常 1 个 | 每请求可能是 `accepted + 1` 个 |
| 状态回收 | append sampled token | 统计 accepted/rejected，回滚 rejected，append generated tokens |
| structured output | mask 当前 token logits | 还要 validate draft、为每个 spec position 生成 bitmask |
| logprobs | 每请求 1 个位置为主 | 每请求本轮输出长度可能不同 |

最关键的变化是：

```text
普通 decode：sampled token 几乎就是 output token。
spec decode：sampled_token_ids 是 accepted / recovered / bonus 后的真实输出，原始 draft 不一定输出。
```

---

## 4. 总体流程图

```text
初始化阶段

VllmConfig.speculative_config
  → SpeculativeConfig.speculator_config（SpeculatorConfig 子类）
  → Scheduler.num_spec_tokens
  → Scheduler.num_lookahead_tokens
  → GPUModelRunner.speculator（init_speculator）
  → GPUModelRunner.rejection_sampler（load_model）
```

```text
第 N 轮结束后：产生下一轮 draft

GPUModelRunner.sample_tokens()
  → target model 本轮 sampled tokens
  → speculator.propose(...)
  → RequestState.draft_tokens
  → take_draft_token_ids()
  → DraftTokenIds(req_ids, draft_token_ids)
  → EngineCore.post_step()
  → Scheduler.update_draft_token_ids()
  → Request.spec_token_ids
```

```text
第 N+1 轮：消费上一轮 draft

Scheduler.schedule()
  → num_new_tokens = request.num_tokens_with_spec
                     + request.num_output_placeholders
                     - request.num_computed_tokens
  → apply token budget / input_budget - draft_slots / max_model_len / encoder / KV limits
  → KVCacheManager.allocate_slots(..., num_lookahead_tokens)
  → SchedulerOutput.scheduled_spec_decode_tokens
  → request.spec_token_ids = []
  → _update_after_schedule()
      → request.num_computed_tokens += num_scheduled_tokens
```

```text
ModelRunner target verification forward

GPUModelRunner.execute_model(scheduler_output)
  → add_requests() / update_requests()
  → gather_batch_req_state()
      → num_draft_tokens_per_req
  → prepare_inputs()
      → combine_sampled_and_draft_tokens
      → cu_num_logits
      → logits_indices
  → prepare_attn()
  → execute_model() 内的 model(**model_inputs)
  → ExecuteModelState(..., num_spec_tokens_to_schedule)
  → return None
```

```text
sampling / rejection / next proposal

GPUModelRunner.sample_tokens(grammar_output)
  → sample()
      → apply_grammar_bitmask(logits)
      → Sampler 或 RejectionSampler(...)
      → SamplerOutput.sampled_token_ids
  → AsyncOutput.get_output()
      → 按 num_sampled 截断 → sampled_token_ids
  → speculator.propose(...)
  → ModelRunnerOutput(sampled_token_ids=...)
```

```text
Scheduler 输出回收

Scheduler.update_from_output(scheduler_output, model_runner_output)
  → generated_token_ids = sampled_token_ids[req_index]
  → scheduled_spec_token_ids = scheduler_output.scheduled_spec_decode_tokens[req_id]
  → num_accepted = max(len(generated_token_ids) - num_sampled, 0)
  → num_rejected = len(scheduled_spec_token_ids) - num_accepted
  → request.num_computed_tokens -= num_rejected
  → request.num_output_placeholders -= num_rejected
  → request.append_output_token_ids(generated_token_ids)
  → structured_output_manager.accept_tokens(request, new_token_ids)
  → EngineCoreOutput(new_token_ids)
  → OutputProcessor
```

---

## 5. 核心对象关系

```text
SpeculativeConfig / SpeculatorConfig
  配置入口，决定 method、draft model、num_speculative_tokens、rejection strategy。

Request.spec_token_ids
  Scheduler 侧暂存的下一轮 draft 槽位。

Request.num_tokens_with_spec
  prompt + accepted output + pending spec 槽位，是 Scheduler 统一 token 模型的关键。

SchedulerOutput.scheduled_spec_decode_tokens
  本轮真正交给 Worker / target model 验证的 draft tokens。

SchedulerOutput.num_spec_tokens_to_schedule
  dynamic speculative decoding 给下一轮 speculator 的 draft token 数 K。

SchedulerOutput.skip_drafts
  本轮之后没有请求能用到新 draft，worker 按 K=0 跳过 proposal。

RequestState.draft_tokens
  Worker 侧真实 draft token ids。

InputBatch.num_draft_tokens_per_req / cu_num_logits
  Worker 侧每个请求的 draft 数与 logits 行布局。

RejectionSampler
  根据 draft ids、draft logits、target logits 和 sampling params 决定 accepted / recovered / bonus。

ModelRunnerOutput.sampled_token_ids
  RejectionSampler 后真正要交给 Scheduler 落账的 token lists。

DraftTokenIds
  按需回传给 Scheduler 的 draft tokens（structured output 时是真实 ids）。

EngineCoreOutput.new_token_ids
  Scheduler 确认后的本轮新增 tokens，是 OutputProcessor 的输入。
```

---

## 6. SpeculativeConfig：控制面入口

`SpeculativeConfig` 定义在：`vllm/config/speculative.py`。

它描述：

```text
- 是否开启 speculative decoding；
- 使用哪种 method；
- 每轮最多 draft 多少 token；
- 是否使用 draft model；
- draft model 的并行、量化、attention backend；
- rejection sampling 方法；
- dynamic speculative decoding 策略。
```

关键字段包括：

```text
num_speculative_tokens
model
method
draft_tensor_parallel_size
quantization
moe_backend
attention_backend
max_model_len
prompt_lookup_max / prompt_lookup_min
parallel_drafting
num_speculative_tokens_per_batch_size
rejection_sample_method
draft_sample_method
```

### 6.1 method 决定 speculator 类型

`GPUModelRunner.__init__()` 调用 `init_speculator()`，由 `method`（经 `SpeculativeConfig.speculator_config`）决定实例化哪个 `BaseSpeculator` 子类。

位置：`vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.__init__()`；`init_speculator()` 在 `vllm/v1/worker/gpu/spec_decode/__init__.py`。

内建映射（`_CONFIG_BY_METHOD`）包括：

```text
extract_hidden_states
draft_model
ngram
ngram_gpu
suffix
eagle
eagle3
mtp
dflash
dspark
dfly
```

再加上 `SpeculativeMethod` 里大量模型特化 MTP 名字（如 `deepseek_mtp`、`gemma4_mtp`、`step3p5_mtp`），以及通过 `register_speculative_method()` 注册的自定义方法。

也就是说：

```text
SpeculativeConfig 是“启用什么 speculative 方法”的控制面；
SpeculatorConfig + init_speculator() 是“把方法落成运行时 speculator”的执行面。
```

### 6.2 num_speculative_tokens 不只是性能参数

`num_speculative_tokens` 会影响：

```text
1. Scheduler 默认让 speculator 下一轮生成几个 draft tokens；
2. VllmConfig.num_lookahead_tokens / num_prefill_lookahead_tokens；
3. RejectionSampler 的 logits 行宽度；
4. RequestState.draft_tokens 的第二个维度；
5. async spec decode 的 placeholders 数量；
6. CUDA graph / padding / attention metadata 的最大 shape。
```

所以它既是性能参数，也是 shape / 状态边界参数。

### 6.3 dynamic speculative decoding

如果配置了：

```python
num_speculative_tokens_per_batch_size
```

Scheduler 会构造 `dynamic_sd_lookup`，并在每轮根据当前 scheduled batch size 设置：

```text
SchedulerOutput.num_spec_tokens_to_schedule
```

这个字段不是“本轮验证了几个 draft tokens”，而是：

```text
本轮执行后，speculator 下一轮应该最多生成几个 draft tokens。
```

---

## 7. Scheduler：spec decode 的请求账本和调度边界

Scheduler 不生成 draft tokens。

它负责：

```text
1. 保存 Request.spec_token_ids；
2. 把 spec 槽位纳入 num_tokens_with_spec；
3. 按 token budget / input budget / max_model_len / KV capacity 决定本轮能验证多少；
4. 构造 SchedulerOutput.scheduled_spec_decode_tokens；
5. 为 KV allocation 传 num_lookahead_tokens；
6. schedule 后乐观推进 num_computed_tokens；
7. update_from_output 后按 rejected tokens 回滚；
8. 把下一轮 DraftTokenIds 写回 Request.spec_token_ids。
```

### 7.1 Request 上的 spec 状态

`Request` 中的关键字段：

```python
self.num_output_placeholders = 0
self.num_output_placeholder_steps = 0
self.num_in_flight_tokens = 0
self.spec_token_ids: list[int] = []
self.num_computed_tokens = 0
```

位置：`vllm/v1/request.py` 的 `Request.__init__()`。

两个关键属性：

```python
@property
def num_tokens(self) -> int:
    return len(self._all_token_ids)

@property
def num_tokens_with_spec(self) -> int:
    return len(self._all_token_ids) + len(self.spec_token_ids)
```

位置：`vllm/v1/request.py` 的 `Request.num_tokens` / `Request.num_tokens_with_spec`。

含义：

```text
num_tokens：prompt + accepted output，真实 token 边界。
num_tokens_with_spec：真实 token + pending spec 槽位，调度候选边界。
num_computed_tokens：计算进度账本，schedule 后可能乐观包含 draft。
```

### 7.2 Scheduler 的统一 token 模型

`schedule()` 注释说明，Scheduler 没有单独的 prefill / decode / spec phase。

它只让：

```text
request.num_computed_tokens 追上 request.num_tokens_with_spec。
```

RUNNING 请求中会计算：

```python
num_new_tokens = (
    request.num_tokens_with_spec
    + request.num_output_placeholders
    - request.num_computed_tokens
)
```

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler.schedule()`。

因此：

```text
如果 request.spec_token_ids 非空，num_new_tokens 可能覆盖多个 draft verification tokens。
```

### 7.3 scheduled_spec_decode_tokens 的构造

当请求带 draft tokens 时，Scheduler 计算本轮调度区间中落在 spec 区域的 token 数：

```python
num_scheduled_spec_tokens = (
    num_new_tokens
    + request.num_computed_tokens
    - request.num_tokens
    - request.num_output_placeholders
)
```

然后截断并写入：

```python
scheduled_spec_decode_tokens[request.request_id] = spec_token_ids
request.spec_token_ids = []
```

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler.schedule()`。

这说明：

```text
Request.spec_token_ids：跨 step 暂存的 draft 槽位；
SchedulerOutput.scheduled_spec_decode_tokens：本轮真实要验证的 draft tokens；
调度后 request.spec_token_ids 清空，避免重复验证旧 draft。
```

### 7.4 num_lookahead_tokens 和 KV allocation

Scheduler 初始化时直接读 `VllmConfig` 的 property：

```python
self.num_spec_tokens = vllm_config.num_scheduled_spec_tokens
self.num_lookahead_tokens = vllm_config.num_lookahead_tokens
```

两者都来自 `speculative_config.speculator_config`，不同方法的差异（例如 DFlash 的 lookahead 比 K 多 1）在各自的 `SpeculatorConfig` 里给出。

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler.__init__()`；property 定义在 `vllm/config/vllm.py`。

分配 KV slots 时传入：

```python
new_blocks = self.kv_cache_manager.allocate_slots(
    request,
    num_new_tokens,
    num_lookahead_tokens=self.num_lookahead_tokens,
)
```

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler.schedule()`；`allocate_slots()` 在 `vllm/v1/core/kv_cache_manager.py`。

这说明 spec decode 不是采样层小优化，而会影响 KV block admission。

---

## 8. SchedulerOutput：Scheduler 到 Worker 的 spec 载体

`SchedulerOutput` 定义在：`vllm/v1/core/sched/output.py`。

和 spec decode 直接相关的字段：

```python
scheduled_spec_decode_tokens: dict[str, list[int]]
num_spec_tokens_to_schedule: int = 0
skip_drafts: bool = False
```

含义：

| 字段 | 含义 |
|---|---|
| `scheduled_spec_decode_tokens` | 本轮要交给 target model 验证的 draft tokens |
| `num_spec_tokens_to_schedule` | 下一轮 speculator 应生成的 draft token 数 K |
| `skip_drafts` | 本轮之后没有请求能用到新 draft，worker 按 K=0 跳过 proposal |

还有一些字段会被 spec decode 间接影响：

| 字段 | 影响 |
|---|---|
| `num_scheduled_tokens` | 可能包含 draft verification tokens |
| `total_num_scheduled_tokens` | spec tokens 占用 token budget |
| `scheduled_cached_reqs` | Worker 侧缓存请求 diff 需要和 spec tokens 对齐 |
| `new_block_ids_to_zero` | spec decode 分配的新 KV blocks 也可能需要 zero |
| `has_structured_output_requests` | grammar bitmask 需要知道 scheduled spec tokens |
| `has_structured_output_spec_decode` | async 下需要真实 draft ids 才能算 bitmask |
| `pending_structured_output_tokens` | async 下还在等输出 token 才能算 bitmask |

一句话：

```text
SchedulerOutput 是 spec decode 从 Scheduler 进入 Worker / ModelRunner 的出站协议。
```

---

## 9. EngineCore：把两个闭环串起来

EngineCore 的基础执行链路仍然是：

```text
schedule → execute_model → sample_tokens → update_from_output
```

`EngineCore.step()` 中：

```python
scheduler_output = self.scheduler.schedule(self._should_throttle_prefills())
future = self.model_executor.execute_model(scheduler_output, non_block=True)
grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)
model_output = self._wait_for_output(future)
if model_output is None:
    model_output = self.model_executor.sample_tokens(grammar_output)
engine_core_outputs = self.scheduler.update_from_output(
    scheduler_output, model_output
)
```

位置：`vllm/v1/engine/core.py` 的 `EngineCore.step()`。

spec decode 增加的是 post-step draft 回写：

```python
if self.check_for_draft_tokens and not self.async_scheduling and model_executed:
    draft_token_ids = self.model_executor.take_draft_token_ids()
    if draft_token_ids is not None:
        self.scheduler.update_draft_token_ids(draft_token_ids)
```

位置：`vllm/v1/engine/core.py` 的 `EngineCore.post_step()`。

因此 spec decode 有两个闭环。

### 9.1 验证闭环

```text
Request.spec_token_ids
  → Scheduler.schedule()
  → SchedulerOutput.scheduled_spec_decode_tokens
  → ModelRunner target verification forward
  → RejectionSampler
  → ModelRunnerOutput.sampled_token_ids
  → Scheduler.update_from_output()
  → Request.output_token_ids / num_computed_tokens
```

它回答：

```text
上一轮猜的 tokens，这一轮接受几个？
```

### 9.2 生成闭环

```text
本轮 sampled tokens / hidden_states / attn_metadata
  → speculator.propose(...)
  → RequestState.draft_tokens
  → take_draft_token_ids()
  → DraftTokenIds
  → Scheduler.update_draft_token_ids()
  → Request.spec_token_ids
```

它回答：

```text
下一轮要让 target model 验哪些 tokens？
```

这两个闭环首尾相接，形成持续 speculative decoding。

---

## 10. ModelRunner：把 scheduled draft 变成 target forward

`GPUModelRunner` 是 spec decode 执行层核心。

它负责：

```text
1. 用 init_speculator() 创建 speculator；
2. 在 load_model() 里创建 RejectionSampler；
3. 接收 SchedulerOutput.scheduled_spec_decode_tokens；
4. 把它的长度变成 InputBatch 的 draft 计数；
5. 准备 input_ids / positions / slot mapping；
6. 算出 cu_num_logits / logits_indices；
7. 执行 target model forward；
8. 计算 target / bonus logits；
9. 在 sample_tokens() 中调用 RejectionSampler；
10. 调 speculator.propose() 生成下一轮 draft。
```

### 10.1 初始化 speculator 和 rejection sampler

当开启 spec decode 且当前 rank 是 PP last rank：

```python
if self.speculative_config is not None:
    if self.is_last_pp_rank:
        self.speculator = init_speculator(
            self.vllm_config, self.device, self.req_states
        )
```

RejectionSampler 在 `load_model()` 里创建：

```python
elif self.speculative_config is not None:
    self.rejection_sampler = RejectionSampler(
        self.sampler,
        self.speculative_config,
        self.device,
        watermark_key=speculative_target_watermark_key(...),
    )
```

位置：`vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.__init__()` 与 `GPUModelRunner.load_model()`。

为什么是 last PP rank？

```text
只有 last rank 拿到最终 hidden states / logits，
才能执行 sampling、rejection sampling 和 draft proposal。
```

### 10.2 gather_batch_req_state：scheduled spec tokens 只提供长度

`execute_model()` 开头会做状态同步：

```python
self.draft_tokens_handler.begin_step(scheduler_output)
self.finish_requests(scheduler_output)
self.free_states(scheduler_output)
self.add_requests(scheduler_output)
self.update_requests(scheduler_output)
```

位置：`vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.execute_model()`。

draft 数量在 `gather_batch_req_state()` 里只按长度统计：

```python
draft_tokens = scheduler_output.scheduled_spec_decode_tokens
if draft_tokens:
    num_drafts_iter = (len(draft_tokens.get(req_id, ())) for req_id in req_ids)
    num_draft_tokens_np = np.fromiter(
        num_drafts_iter, dtype=np.int32, count=num_reqs
    )
```

位置：`vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.gather_batch_req_state()`。

这说明：

```text
spec tokens 在 Worker 侧不是另起一个 batch，
真实 ids 来自 RequestState.draft_tokens，
由 combine_sampled_and_draft_tokens() 拼到同一个 request row 的真实 token 后面。
```

### 10.3 prepare_inputs：构造 logits_indices 和 cu_num_logits

`prepare_inputs()` 会按每个请求的 draft 数算出 logits 行数，再调用 `combine_sampled_and_draft_tokens()`。

结果包括：

```text
logits_indices：从 hidden_states 中取哪些行去 compute_logits；
cu_num_logits：每个请求占用的 logits 行前缀和（draft 数 + bonus 数）；
expanded_idx_mapping / expanded_local_pos：把 logits 行映射回请求和请求内位置。
```

也就是说：

```text
ModelRunner spec forward 的核心，是把“req_id -> draft token list”转换成“target model logits row layout”。
```

---

## 11. logits 行号布局：cu_num_logits

`SpecDecodeMetadata` 已经移除。现在描述 logits 行布局的是 `InputBatch` 上的几个字段：

```text
num_draft_tokens_per_req：每个请求本轮验证几个 draft；
cu_num_logits / cu_num_logits_np：每个请求 logits 行的前缀和；
expanded_idx_mapping / expanded_local_pos：把每行映射回请求与请求内位置；
logits_indices：从 hidden_states 中取哪些行计算 logits。
```

字段含义：

| 字段 | 含义 |
|---|---|
| `num_draft_tokens_per_req` | 每个请求本轮有几个 draft tokens |
| `cu_num_logits` | 每个请求 logits 行的前缀和（draft 数 + bonus 数） |
| `expanded_idx_mapping` | logits 行到请求的映射 |
| `expanded_local_pos` | logits 行到请求内位置的映射 |
| `logits_indices` | 从 full hidden states 中取哪些 rows 计算 logits |

它解决的问题是：

```text
普通 decode：每个请求通常只需要 1 个 logits row。

spec decode：每个请求需要 K 个 target verification logits
             + num_new_sampled_tokens_per_step 个 bonus logits（AR 为 1）。
```

一句话：

```text
这些字段不是保存请求状态，而是保存本轮 spec decode 的 logits 行号布局。
```

---

## 12. execute_model：target model 验证 draft tokens

spec decode 的 target verification forward 仍在 `GPUModelRunner.execute_model()` 中完成。

主线是：

```text
add_requests() / update_requests()
  → gather_batch_req_state()
  → prepare_inputs()
  → prepare_attn()
  → execute_model() 内的 model(**model_inputs)
  → ExecuteModelState(...)
  → return None
```

`ExecuteModelState` 会保存：

```text
input_batch
attn_metadata
slot_mappings_by_layer
hidden_states
aux_hidden_states
dp_sync_state
finished_req_ids
ec_connector_output
cudagraph_stats
num_spec_tokens_to_schedule
```

位置：`vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.execute_model()`。

为什么 `execute_model()` 返回 `None`？

```text
generation 模型的 forward 和 sampling 被拆成两步：
execute_model() 负责 forward / logits，
sample_tokens() 负责 grammar bitmask、Sampler / RejectionSampler、状态回收、draft proposal 和 ModelRunnerOutput。
```

---

## 13. sample_tokens：从 logits 到 accepted / recovered / bonus

`GPUModelRunner.sample_tokens()` 会取出 `ExecuteModelState`，grammar bitmask 在 `sample()` 里应用：

```python
if grammar_output is not None and logits.shape[0] > 0:
    self.structured_outputs_worker.apply_grammar_bitmask(
        logits,
        input_batch,
        grammar_output.structured_output_request_ids,
        grammar_output.grammar_bitmask,
    )
```

位置：`vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.sample()`。

然后调用：

```python
sampler_output, num_sampled, num_rejected = self.sample(
    hidden_states, input_batch, grammar_output
)
```

如果本轮没有 draft：

```text
走普通 Sampler。
```

如果有 draft：

```python
sampler_output = self.rejection_sampler(
    logits,
    input_batch,
    self.speculator.draft_logits,
)
```

位置：`vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.sample()`。

所以分流规则很简单：

```text
input_batch.num_draft_tokens == 0：Sampler。
否则：RejectionSampler。
```

---

## 14. RejectionSampler：接受 / 拒绝的判决器

`RejectionSampler` 定义在：`vllm/v1/worker/gpu/spec_decode/rejection_sampler.py`。

它的输入是：

```text
logits：target model logits（每个请求 num_draft + bonus 行）；
input_batch：draft / logits 行布局、seq_lens、sampling 状态；
draft_logits：draft model 给出的 logits 缓存，可为 None。
```

主流程：

```text
1. 用 gather_draft_sampled() 取出被验证的 draft tokens；
2. 用 apply_sampling_params() 应用 logits processors / penalties / allowed tokens / bad words 与 temperature / top-k / top-p；
3. 调用 rejection_sample() 接受 / 拒绝 draft tokens；
4. 没有 draft 概率时退化为 greedy-draft 验证；
5. 如需 logprobs，收集 logprobs_tensors；
6. 返回 SamplerOutput。
```

输出规则：

```text
从左到右验证 draft tokens：
  - 接受：输出该 draft token，继续验证下一个；
  - 拒绝：输出 recovered token，后续 draft 不再输出；
  - 全部接受：输出所有 draft tokens，再追加 bonus token。
```

所以 `SamplerOutput.sampled_token_ids` 在 spec decode 下是：

```text
[num_reqs, max_num_generated_tokens]
```

其中：

```text
真实 token id：accepted / recovered / bonus；
-1：padding 或 rejected 后不再使用的位置。
```

---

## 15. AsyncOutput：把 SamplerOutput 变成 ModelRunnerOutput

`RejectionSampler` 返回的是 GPU tensor，Scheduler 需要 Python / CPU 结构。

`AsyncOutput`（`vllm/v1/worker/gpu/async_utils.py`）会在专用的 copy stream 上做 D2H，并处理：

```text
- 按 num_sampled 截断 sampled_token_ids，去掉 -1 padding；
- 拷贝 logprobs / prompt_logprobs；
- 拷贝 num_drafted_tokens_per_req / num_verified_tokens_per_req；
- 拷贝 num_nans、sampling masks。
```

核心逻辑：

```python
sampled_token_ids: list[list[int]] = self.sampled_token_ids.tolist()
num_sampled_tokens: list[int] = self.num_sampled_tokens_np.tolist()
for token_ids, num_tokens in zip(sampled_token_ids, num_sampled_tokens):
    del token_ids[num_tokens:]
self.model_runner_output.sampled_token_ids = sampled_token_ids
```

位置：`vllm/v1/worker/gpu/async_utils.py` 的 `AsyncOutput.get_output()`。

随后构造：

```python
ModelRunnerOutput(
    req_ids=input_batch.req_ids,
    sampled_token_ids=valid_sampled_token_ids,
    logprobs=logprobs_lists,
    prompt_logprobs_dict=prompt_logprobs_dict,
    num_drafted_tokens_per_req=...,
    num_verified_tokens_per_req=...,
    ...
)
```

这意味着：

```text
Scheduler.update_from_output() 看到的 sampled_token_ids 已经是有效输出 token list，通常不再包含 -1 padding。
```

---

## 16. speculator.propose()：生成下一轮候选

采样和状态回收后，ModelRunner 会让 speculator 生成下一轮 draft tokens。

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
    temperature,
    seeds,
    num_speculative_tokens=num_spec_tokens,
    dp_sync_state=dp_sync_state,
    mm_inputs=mm_inputs,
)
self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens
```

位置：`vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.sample_tokens()`；接口在 `vllm/v1/worker/gpu/spec_decode/speculator.py` 的 `BaseSpeculator.propose()`。

`num_spec_tokens` 来自 `execute_model_state.num_spec_tokens_to_schedule`（`skip_drafts` 时为 0）。

也就是说：

```text
下一轮 draft K 由 Scheduler 决定，生成动作由 speculator 执行。
```

不同 speculator 使用的信息不同：

```text
ngram / ngram_gpu：在 GPU token 历史上匹配 ngram；
suffix：基于 suffix tree 匹配；
draft model / standalone_ar：运行小模型生成 draft；
EAGLE / EAGLE3 / MTP / Gemma4：使用 target hidden states 预测；
DFlash / DSpark / DFly：一次 forward 并行产出所有 draft；
extract_hidden_states：只抽取 hidden states。
```

如果 speculator 提供 draft logits，会写进：

```text
Speculator.draft_logits（DraftLogitsCache）
```

下一轮 `RejectionSampler` 会把它作为 `draft_logits` 入参。

---

## 17. DraftTokenIds：从 Worker 回传给 Scheduler

ModelRunner 把 draft ids 写进 `RequestState.draft_tokens`，需要交给 Scheduler 时走 `DraftTokensHandler`：

```text
EngineCore.post_step()
  → Executor.take_draft_token_ids()
  → Worker.take_draft_token_ids()
  → GPUModelRunner.take_draft_token_ids()
  → DraftTokensHandler.get_draft_tokens()
```

ModelRunner 侧：

```python
def take_draft_token_ids(self) -> DraftTokenIds | None:
    return self.draft_tokens_handler.get_draft_tokens()
```

位置：`vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.take_draft_token_ids()`；实现是 `vllm/v1/worker/gpu/spec_decode/utils.py` 的 `DraftTokensHandler`。

Scheduler 写回：

```python
def update_draft_token_ids(self, draft_token_ids: DraftTokenIds) -> None:
    ...
    if request.is_prefill_chunk:
        ...
        continue
    request.spec_token_ids = self.structured_output_manager.trim_spec_tokens(
        request, spec_token_ids
    )
```

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler.update_draft_token_ids()`。

这里有几个关键边界：

```text
1. finished request 的 draft tokens 忽略；
2. prefill chunk 不使用 draft tokens；
3. structured output 先 trim/validate draft tokens；
4. 写入 Request.spec_token_ids 后，下一轮 schedule 才能消费。
```

---

## 18. Scheduler.update_from_output：输出回收和状态落账

`ModelRunnerOutput.sampled_token_ids` 回到 Scheduler 后，核心入口是：

```python
def update_from_output(
    self,
    scheduler_output: SchedulerOutput,
    model_runner_output: ModelRunnerOutput,
) -> dict[int, EngineCoreOutputs]:
```

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler.update_from_output()`。

对每个本轮调度请求：

```python
req_index = req_indices[req_id]
generated_token_ids = sampled_token_ids[req_index] if sampled_token_ids else []
scheduled_spec_token_ids = scheduler_output.scheduled_spec_decode_tokens.get(req_id)
```

如果有 scheduled spec tokens：

```python
num_draft_tokens = num_drafted_tokens_per_req[req_index]
num_sampled = self.num_sampled_tokens_per_step
num_accepted = max(len(generated_token_ids) - num_sampled, 0)
num_rejected = len(scheduled_spec_token_ids) - num_accepted
request.num_computed_tokens -= num_rejected
request.num_output_placeholders -= num_rejected
```

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler.update_from_output()`。

然后写入真实输出：

```python
new_token_ids = generated_token_ids
if new_token_ids:
    new_token_ids, stopped = self._update_request_with_output(
        request, new_token_ids
    )
```

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler.update_from_output()`。

`_update_request_with_output()` 会逐个 append 并检查 stop：

```text
append token
  → check_stop
  → 如果 stop，裁掉后续 token
```

输出回收的核心原则：

```text
scheduled_spec_decode_tokens 不直接进入 output；
只有 RejectionSampler 产出的 generated_token_ids 才进入 Request.output_token_ids。
```

---

## 19. KV cache 和 num_computed_tokens 一致性

spec decode 会让 target model 计算 draft token 位置，但 rejected draft 不能成为真实上下文。

所以 vLLM 采用两阶段策略：

```text
schedule 阶段：乐观推进
  request.num_computed_tokens += num_scheduled_tokens

update 阶段：拒绝回滚
  request.num_computed_tokens -= num_rejected
```

KVCacheManager 中也明确区分：

```text
new tokens 可以包含 unverified draft tokens；
cache_blocks() 只提交已确认进度（num_computed_tokens - num_in_flight_tokens）范围内的 finalized tokens。
```

核心原则：

```text
draft tokens 可以被分配 slot、可以被 target forward 写入 KV，
但不能在未 accepted 前进入 prefix cache 或真实输出边界。
```

这避免：

```text
1. rejected draft 被后续请求复用成 prefix cache；
2. 下一轮 positions 从错误位置开始；
3. encoder cache / external KV connector 过早释放；
4. Mamba / hybrid state 使用错误 accepted token 数。
```

---

## 20. Structured output / grammar 交互

structured output 会在四个边界介入 spec decode：

```text
1. 请求进入系统时：等待 grammar ready；
2. draft tokens 写回 Scheduler 时：StructuredOutputManager.trim_spec_tokens()；
3. target logits 采样前：grammar bitmask；
4. 输出回收后：StructuredOutputManager.accept_tokens(request, new_token_ids)。
```

### 20.1 draft validation

`Scheduler.update_draft_token_ids()` 中：

```python
request.spec_token_ids = self.structured_output_manager.trim_spec_tokens(
    request, spec_token_ids
)
```

这会提前裁剪不合法 draft prefix（同时去掉 structured padding）。

### 20.2 multi-position grammar bitmask

spec decode 下，一个 structured request 可能需要：

```text
len(scheduled_spec_decode_tokens[req_id]) + 1
```

行 bitmask：

```text
draft_0 verification row
draft_1 verification row
...
bonus row
```

`StructuredOutputManager.grammar_bitmask()` 会临时 accept draft tokens 生成后续位置 mask，最后 rollback。

### 20.3 final accept_tokens

`Scheduler.update_from_output()` 中最终用 `new_token_ids` 推进 grammar：

```text
accepted draft tokens：推进；
recovered token：推进；
bonus token：推进；
rejected draft tokens：不推进。
```

一句话：

```text
structured output 在 spec decode 中不是只 mask 最后一个 logits，而是沿着“draft 可能连续接受”的路径生成多行 mask。
```

---

## 21. logprobs / routed experts / OutputProcessor

### 21.1 logprobs

spec decode 下，每个请求本轮输出 token 数可能不同。

`LogprobsLists` 支持：

```text
cu_num_generated_tokens
```

用于按请求切片。

Scheduler 回收时：

```python
new_logprobs = logprobs.slice_request(req_index, len(new_token_ids))
```

这保证：

```text
logprobs 和最终 new_token_ids 对齐，
如果 stop 裁掉了 token，logprobs 也只取裁剪后的长度。
```

### 21.2 routed experts

spec decode 下 routed experts 切片和普通 decode 不同：

```text
普通 decode：输出 token 通常在 scheduled range 末尾；
spec decode：accepted tokens 位于 scheduled range 开头，rejected 在后面。
```

现在这个对齐由 aux output connector 承担：

```python
routed_experts = self.aux_output_connector.take_output(
    request, model_runner_output.aux_output_connector_output
)
```

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler.update_from_output()`。

### 21.3 OutputProcessor

到 `OutputProcessor` 时，spec decode 复杂性已经被 Scheduler 消化。

它只看到：

```text
EngineCoreOutput.new_token_ids
finish_reason
stop_reason
new_logprobs
new_prompt_logprobs_tensors
```

因此：

```text
OutputProcessor 不区分 token 是普通 sample、accepted draft、recovered 还是 bonus。
它只把 confirmed token stream detokenize 成用户输出。
```

---

## 22. async scheduling / batch queue / PP 边界

### 22.1 async scheduling

同步 scheduling 下，EngineCore 在 `post_step()` 取 draft tokens。

async scheduling 下，EngineCore 注释说明：

```text
不能提前从 worker 取 draft token ids，
因此 draft token 更新更靠近 worker 侧处理。
```

ModelRunner / Scheduler 会维护：

```text
RequestState.draft_tokens
num_output_placeholders
num_output_placeholder_steps
num_in_flight_tokens
num_stale_output_tokens
DraftTokensHandler（只在 structured output 时做 D2H）
```

目的：

```text
在不阻塞 CPU D2H 输出拷贝的情况下，
让下一轮输入准备和 GPU num_computed_tokens 修正保持一致。
```

### 22.2 batch queue / deferred sampling

如果存在 deferred scheduler output，且它带 `has_structured_output_spec_decode`，必须先修正 draft tokens 再生成 grammar bitmask：

```text
take_draft_token_ids()
  → update_draft_token_ids_in_output()
  → 保持原槽位数（不足补 -1）
  → get_grammar_bitmask()
  → sample_tokens()
```

这样保证：

```text
SchedulerOutput 的 shape / logits layout 不变，
同时 grammar bitmask 基于真实 draft ids。
```

### 22.3 Pipeline Parallel

只有 last PP rank 创建 speculator / rejection sampler。

```text
非 last rank：负责中间层 forward / IntermediateTensors；
last rank：负责 logits、sampling、rejection sampling、draft proposal；
last rank：用 pp_handler.broadcast() 把 sampled tokens 与 drafts 广播回前面的 rank。
```

---

## 23. 常见方法和信息流差异

不同 speculative method 的共同点是：

```text
都要产出 draft_token_ids（除 extract_hidden_states），
都要让 target model 验证，
都要通过 SchedulerOutput / cu_num_logits / RejectionSampler 闭环。
```

差异在于 speculator 如何提出候选：

| 方法 | draft 来源 | 是否通常有 draft logits | 关键依赖 |
|---|---|---|---|
| ngram / ngram_gpu | 历史 token 序列匹配 | 通常无 | token 历史 buffer / sampled tokens |
| draft_model | 独立小模型生成 | 取决于 draft_sample_method | draft model / draft logits |
| EAGLE / EAGLE3 | hidden states 预测 | 取决于 draft_sample_method | target hidden states / attention metadata |
| mtp | 目标模型的 MTP head | 取决于 draft_sample_method | target hidden states |
| dflash / dspark / dfly | 并行 drafting | 取决于 draft_sample_method | aux hidden states / 特化 speculator |
| suffix | suffix tree 匹配 | 通常无 | token 历史 |
| extract_hidden_states | 不产出 draft | 无 | hidden states |

这也是为什么 `BaseSpeculator.propose()` 需要接收很多上下文：

```text
input_batch
attn_metadata
slot_mappings
last_hidden_states
aux_hidden_states
num_sampled / num_rejected
last_sampled / next_prefill_tokens
temperature / seeds
dp_sync_state / mm_inputs
```

不同 speculator 从中取自己需要的部分。

---

## 24. 一个完整例子：4 个 draft tokens，接受 2 个

假设第 N 轮结束后，speculator 为某请求生成：

```text
RequestState.draft_tokens = [d1, d2, d3, d4]
Request.spec_token_ids = 4 个待验证槽位
```

### 24.1 第 N+1 轮 schedule

当前：

```text
num_tokens = 100
num_computed_tokens = 100
num_output_placeholders = 0
```

Scheduler 看到：

```text
num_tokens_with_spec = 104
num_new_tokens = 104 - 100 = 4
```

如果 token budget / KV allocation 允许：

```text
SchedulerOutput.scheduled_spec_decode_tokens[req] = [d1, d2, d3, d4]
request.spec_token_ids = []
request.num_computed_tokens 乐观推进到 104
```

### 24.2 ModelRunner forward

Worker 侧：

```text
gather_batch_req_state() 得到该请求有 4 个 draft；
prepare_inputs() 用 RequestState.draft_tokens 拼 input_ids、算 cu_num_logits；
target model 计算验证 d1/d2/d3/d4 的 logits 和 bonus logits。
```

### 24.3 RejectionSampler

假设：

```text
d1 accepted
d2 accepted
d3 rejected
recovered token = x
```

RejectionSampler 输出矩阵可能是：

```text
[d1, d2, x, -1, -1]
```

`AsyncOutput.get_output()` 按 `num_sampled` 截断后：

```text
generated_token_ids = [d1, d2, x]
```

### 24.4 Scheduler update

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
Request.output_token_ids append [d1, d2, x]
```

语义：

```text
d1/d2 成为 accepted draft 输出；
d3/d4 被拒绝，不进入输出；
x 是 target distribution 采出的真实 token；
下一轮从新上下文继续。
```

---

## 25. 各组件职责边界

### 25.1 SpeculativeConfig 负责

```text
定义是否开启 spec decode；
定义 method / model / num_speculative_tokens；
定义 draft model 配置和并行配置；
定义 rejection sampling 策略；
定义 dynamic speculative decoding 策略。
```

### 25.2 Scheduler 负责

```text
维护 Request.spec_token_ids；
用 num_tokens_with_spec 统一调度 draft tokens；
为 spec decode 传 num_lookahead_tokens；
构造 SchedulerOutput.scheduled_spec_decode_tokens；
处理 structured output 对 draft 的 validate；
根据 ModelRunnerOutput 统计 accepted / rejected；
回滚 num_computed_tokens / placeholders；
提交 Request.output_token_ids。
```

### 25.3 Executor / Worker 负责

```text
Executor：转发 execute_model / sample_tokens / take_draft_token_ids；
Worker：持有 ModelRunner，把执行和控制命令委托给 ModelRunner。
```

它们通常不理解 rejection sampling 的细节。

### 25.4 ModelRunner 负责

```text
创建 speculator 和 RejectionSampler；
把 scheduled spec tokens 的长度变成 InputBatch 的 draft 计数；
准备 target verification forward；
用 RequestState.draft_tokens 算 logits 行布局；
执行 target model forward；
调用 RejectionSampler；
做 Worker 侧状态回收；
调用 speculator.propose() 生成下一轮 draft；
按需回传 DraftTokenIds。
```

### 25.5 RejectionSampler 负责

```text
根据 draft ids、draft logits、target logits 和 sampling params，
决定 accepted prefix、recovered token 和 bonus token。
```

### 25.6 OutputProcessor 负责

```text
接收 Scheduler 已确认的 EngineCoreOutput.new_token_ids；
detokenize；
处理 stop string；
更新 logprobs；
构造 RequestOutput / CompletionOutput。
```

一句话边界：

```text
Scheduler 决定“验证哪些 draft 并如何落账”，ModelRunner 决定“如何验证并继续猜”，RejectionSampler 决定“接受几个”，OutputProcessor 只处理 confirmed output stream。
```

---

## 26. 容易混淆的点

### 26.1 `spec_token_ids` 是最终输出吗？

不是。

```text
spec_token_ids 是候选槽位；
只有出现在 RejectionSampler 后的 generated_token_ids 中，才会进入 output_token_ids。
```

### 26.2 `scheduled_spec_decode_tokens` 和 `RequestState.draft_tokens` 是同一个吗？

不是。

```text
scheduled_spec_decode_tokens：本轮要验证的 draft tokens，来自 Scheduler；
RequestState.draft_tokens：本轮执行后 speculator 生成的下一轮 draft ids，保存在 worker。
```

### 26.3 RejectionSampler 是否完全替代普通 Sampler？

在 spec verification 阶段，是主要采样入口。

但它内部仍会调用普通 `Sampler` 来采 bonus token，并复用普通 sampling constraints / logprobs 能力。

### 26.4 draft token 被 target model forward 过，是否就算 accepted？

不是。

```text
forward 过只表示 target model 计算了验证 logits；
是否 accepted 由 RejectionSampler 决定。
```

### 26.5 rejected token 的 KV 会不会进入 prefix cache？

不会作为 finalized prefix 提交。

KV slot 可以被写入，但 `cache_blocks()` 只会收到已确认进度（`num_computed_tokens - num_in_flight_tokens`），避免 unverified draft 进入 prefix cache。

### 26.6 为什么 generated_token_ids 长度要减 1 才是 accepted 数？

因为 spec decode 输出通常是：

```text
accepted draft prefix + recovered/bonus token
```

最后那个 token 是 target 采出来的 sampled token，不属于 accepted draft 数。

### 26.7 structured output 下 rejected draft 会推进 grammar 吗？

不会。

grammar 最终只对 `new_token_ids` 调用 `StructuredOutputManager.accept_tokens()`，而 rejected draft 不在 `new_token_ids` 中。

### 26.8 spec decode 是否只影响 ModelRunner？

不是。

它至少影响：

```text
Config；
Scheduler；
SchedulerOutput；
Request；
KVCacheManager；
InputBatch；
Attention metadata；
Sampler / RejectionSampler；
StructuredOutputManager；
Output recovery；
OutputProcessor 的多 token logprobs 消费。
```

---

## 27. 限制和边界地图

spec decode 的限制大致来自五层。

### 27.1 配置层

```text
num_speculative_tokens 必须有效；
draft model vocab / tokenizer 要和 target 对齐；
draft TP 只能是 1 或等于 target TP；
speculative_max_model_len 不能超过 draft / target 上限；
某些 method 只在特定 backend / ModelRunner 下支持。
```

### 27.2 调度层

```text
token budget / input budget 不足时只能验证部分 draft；
max_model_len 会限制 spec 槽位，必须给 bonus token 留空间；
chunked prefill 阶段忽略 draft tokens；
preemption 会清空 stale spec_token_ids。
```

### 27.3 执行层

```text
PP 非 last rank 不做 sampling / proposal；
async scheduling 需要 GPU/CPU 状态延迟修正；
Mamba / hybrid 模型需要 num_rejected 修正 state；
CUDA graph / padding shape 要考虑 num_speculative_steps。
```

### 27.4 采样层

```text
allowed_token_ids / bad_words / penalties 要展开到 draft-token 级；
draft_logits 可为 None（greedy draft / 无 draft 模型），但语义不同；
logprobs 要过滤 -1 padding 并按实际 output length 对齐；
某些 custom logits processor 可能不适合 spec decode 多位置验证。
```

### 27.5 输出回收层

```text
accepted / rejected 只通过长度推断；
stop 可能裁掉本轮多 token 输出；
grammar accept_tokens 只推进最终 new_token_ids；
KV connector invalid blocks 可能额外回退 num_computed_tokens。
```

---

## 28. 推荐阅读路线

### 28.1 快速建立全局印象

```text
spec_decode_overview.md
  → 01_spec_decode_role.md
  → 02_draft_tokens_and_request_state.md
```

### 28.2 按 Scheduler 调度链路阅读

```text
02_draft_tokens_and_request_state.md
  → 03_scheduler_spec_decode_flow.md
  → 07_kv_cache_and_num_computed_tokens.md
  → 09_output_recovery_and_scheduler_update.md
```

### 28.3 按 ModelRunner / sampling 链路阅读

```text
04_spec_decode_metadata.md
  → 05_model_runner_spec_forward.md
  → 06_rejection_sampler_flow.md
  → 09_output_recovery_and_scheduler_update.md
```

### 28.4 按 grammar / structured output 阅读

```text
03_scheduler_spec_decode_flow.md
  → 08_structured_output_interaction.md
  → 09_output_recovery_and_scheduler_update.md
```

### 28.5 排查边界问题

```text
07_kv_cache_and_num_computed_tokens.md
  → 08_structured_output_interaction.md
  → 10_limitations_and_edge_cases.md
```

---

## 29. 文档定位

```text
spec_decode_overview.md：
  总览主文档，用一条端到端链路串起所有组件。

01_spec_decode_role.md：
  定义 spec decode 在 vLLM 中的职责、收益、边界，以及和普通 decode 的区别。

02_draft_tokens_and_request_state.md：
  梳理 draft tokens 从哪里来，如何保存在 Request / Scheduler / Worker 状态中。

03_scheduler_spec_decode_flow.md：
  梳理 Scheduler 如何调度 draft tokens、处理 token budget、KV allocation 和 update_from_output。

04_spec_decode_metadata.md：
  梳理本轮 spec decode 的 logits 行布局：draft 计数、cu_num_logits、logits_indices。

05_model_runner_spec_forward.md：
  梳理 ModelRunner 如何准备 spec decode 输入、positions、logits_indices、attention metadata 和 target logits。

06_rejection_sampler_flow.md：
  梳理 RejectionSampler 如何接受 / 拒绝 draft tokens，以及如何采 recovered / bonus token。

07_kv_cache_and_num_computed_tokens.md：
  梳理 accepted / rejected token 如何影响 KV cache、slot mapping、num_computed_tokens 和 recompute。

08_structured_output_interaction.md：
  梳理 grammar bitmask、draft token validate、invalid spec tokens 和 structured output 状态推进。

09_output_recovery_and_scheduler_update.md：
  梳理 ModelRunnerOutput 到 Scheduler.update_from_output() 再到 OutputProcessor 的回收逻辑。

10_limitations_and_edge_cases.md：
  梳理 spec decode 与 sampling 参数、backend、chunked prefill、logprobs、grammar、KV connector 等限制。
```

---

## 30. 最关键流程图

```text
上一轮输出
  → speculator.propose() → RequestState.draft_tokens
  → take_draft_token_ids()
  → DraftTokenIds
  → Scheduler.update_draft_token_ids()
  → Request.spec_token_ids
```

```text
本轮调度
  → Scheduler.schedule()
      ├─ num_tokens_with_spec
      ├─ token budget / input_budget - draft_slots / max_model_len
      ├─ KV allocate_slots(num_lookahead_tokens)
      ├─ scheduled_spec_decode_tokens
      ├─ num_spec_tokens_to_schedule / skip_drafts
      └─ request.spec_token_ids = []
  → SchedulerOutput
```

```text
本轮执行
  → GPUModelRunner.add_requests() / update_requests()
  → gather_batch_req_state()
      └─ num_draft_tokens_per_req
  → prepare_inputs()
      └─ combine_sampled_and_draft_tokens / cu_num_logits / logits_indices
  → prepare_attn()
  → target model forward
  → sample_tokens()
      ├─ sample()
      │    ├─ apply_grammar_bitmask()
      │    └─ RejectionSampler(...)
      ├─ postprocess_sampled()
      ├─ speculator.propose()
      └─ ModelRunnerOutput
```

```text
本轮回收
  → Scheduler.update_from_output()
      ├─ generated_token_ids
      ├─ scheduled_spec_token_ids
      ├─ accepted / rejected
      ├─ num_computed_tokens 回滚
      ├─ output_token_ids append
      ├─ structured_output_manager.accept_tokens()
      └─ EngineCoreOutput
  → OutputProcessor
```

---

## 31. 最小心智模型

如果只记一条主线，可以记：

```text
Scheduler 保存 speculator 猜出来的 token 槽位，
ModelRunner 让 target model 一次性验证这些 token，
RejectionSampler 决定接受几个，
Scheduler 只提交验证后的真实 token，
speculator 再猜下一批 token，
形成“猜测 → 验证 → 落账 → 再猜”的循环。
```

再压缩成一句话：

```text
Spec decode 用“候选先行、target 验证、拒绝回滚、真实提交”的协议，把多 token 生成压进尽量少的 target model forward 里。
```
