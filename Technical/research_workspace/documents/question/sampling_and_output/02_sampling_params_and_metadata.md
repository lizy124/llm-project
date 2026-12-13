# 02. SamplingParams 如何进入 sampler？

源码位置：

- `vllm/sampling_params.py`
- `vllm/v1/engine/llm_engine.py`
- `vllm/v1/engine/input_processor.py`
- `vllm/v1/engine/parallel_sampling.py`
- `vllm/v1/engine/core.py`
- `vllm/v1/request.py`
- `vllm/v1/core/sched/output.py`
- `vllm/v1/core/sched/scheduler.py`
- `vllm/v1/core/sched/utils.py`
- `vllm/v1/worker/gpu/input_batch.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/states.py`
- `vllm/v1/worker/gpu/sample/sampler.py`
- `vllm/v1/worker/gpu/sample/states.py`
- `vllm/v1/worker/gpu/sample/logprob.py`
- `vllm/v1/worker/gpu/sample/prompt_logprob.py`
- `vllm/v1/worker/gpu/sample/penalties.py`
- `vllm/v1/worker/gpu/sample/logit_bias.py`
- `vllm/v1/worker/gpu/sample/bad_words.py`
- `vllm/v1/worker/gpu/sample/min_p.py`
- `vllm/v1/worker/gpu/sample/logits_processor/`
- `vllm/v1/worker/gpu/spec_decode/rejection_sampler.py`
- `vllm/v1/sample/ops/topk_topp_sampler.py`
- `vllm/v1/outputs.py`
- `vllm/v1/structured_output/__init__.py`
- `vllm/v1/structured_output/request.py`
- `vllm/v1/engine/output_processor.py`

本问题关注：用户传入的 sampling 参数如何从请求层进入 worker 侧采样状态，并最终被 sampler 消费；同时区分哪些字段在 sampler 前生效，哪些字段在 Scheduler / OutputProcessor 阶段生效。

---

## 1. 一句话回答

`SamplingParams` 是用户级采样配置，描述“这个请求想怎么生成”；worker 侧则把同类信息拆进 `Sampler` 持有的多个 stateful 状态对象，描述“当前 batch 里每个请求这一轮应该怎么采”。

核心链路是：

```text
用户传入 SamplingParams
  → InputProcessor 校验、clone、补齐 generation config / tokenizer 信息
  → EngineCoreRequest.sampling_params
  → Request.sampling_params
  → Scheduler 首次调度时放入 NewRequestData
  → GPUModelRunner.add_requests()
  → RequestState（worker 侧请求状态）
  → Sampler.add_request()
      → SamplingStates / PenaltiesState / LogitBiasState / BadWordsState / ...
      → LogprobTokenIdsState / PromptLogprobsWorker
  → Sampler.apply_staged_writes()
  → GPUModelRunner.sample_tokens()
      → grammar bitmask 先 mask logits
      → GPUModelRunner.sample()
  → Sampler / RejectionSampler
      → SamplerOutput
```

如果压缩成一句话：

```text
SamplingParams 是 request 级配置，worker 侧用按请求槽位索引的 stateful 采样状态把它变成可执行的 batch/GPU 形态。
```

---

## 2. 为什么不能直接把 SamplingParams 丢给 sampler

`SamplingParams` 是“单个请求”的配置，但 sampler 面对的是“本轮 batch 的 logits”。

同一个 batch 里可能同时存在：

```text
- greedy 请求和 random 请求；
- 不同 temperature / top_p / top_k / min_p 的请求；
- 有 seed 和没有 seed 的请求；
- 需要 logprobs 和不需要 logprobs 的请求；
- 有 repetition / presence / frequency penalty 的请求；
- 有 allowed_token_ids / bad_words / logit_bias 的请求；
- structured output 请求和普通请求；
- spec decode 请求和普通 decode 请求；
- prefill chunk、decode、bonus token 等不同采样位置。
```

所以 worker 侧需要把 request 级配置整理成 batch 级张量和索引结构：

```text
SamplingParams：
  面向请求，字段丰富，适合校验和表达用户意图。

worker 采样状态：
  面向当前活跃 batch，按 request state 槽位保存，可随请求增删重复写入。

GPU tensor / numpy 视图：
  面向 sampler，尽量只传本轮实际需要的 tensor / mask。
```

这也是为什么 sampler 不直接读 `SamplingParams`。

---

## 3. SamplingParams 包含什么

`SamplingParams` 定义在 `vllm/sampling_params.py`。

它是用户级生成配置，大致可以分成几组。

### 3.1 采样数量和并行采样

```text
n：
  每个 prompt 要生成几个 output。
```

注意：V1 中 `n > 1` 不会直接让一个 request 在 worker 内部一次性带 `n` 个分支采样，而是在 engine 层被 fan out 成多个 child request，每个 child 的 `n` 改成 1。

相关符号：

- `LLMEngine.add_request()`（`vllm/v1/engine/llm_engine.py`）
- `ParentRequest`（`vllm/v1/engine/parallel_sampling.py`）

### 3.2 随机采样参数

```text
temperature：
  控制分布平滑程度；接近 0 时走 greedy。

top_p：
  nucleus sampling。

top_k：
  只在 top-k token 中采样；0 / -1 可表示禁用。

min_p：
  根据最大概率相对阈值过滤低概率 token。

seed：
  请求级随机种子。
```

### 3.3 penalty 参数

```text
presence_penalty：
  出现过的 token 统一惩罚。

frequency_penalty：
  按出现频次惩罚。

repetition_penalty：
  对重复 token 进行缩放式惩罚。
```

这几类参数最终需要 prompt token ids 和 output token ids 参与计算，所以 worker 侧不是只保存 penalty 数值，还要在请求状态中维护 token ids。

### 3.4 停止条件

```text
stop：
  stop strings。

stop_token_ids：
  stop token ids。

ignore_eos：
  是否忽略 EOS。

max_tokens：
  最大生成 token 数。

min_tokens：
  最小生成 token 数。
```

这里要区分：

```text
stop strings：
  主要在 detokenize / OutputProcessor 阶段检查。

stop_token_ids / EOS：
  主要在 Scheduler 的 stop 检查中根据最后生成 token 判断。

min_tokens：
  需要在 sampler 前通过 logits processor 屏蔽 EOS / stop token。
```

### 3.5 logprobs 相关

```text
logprobs：
  返回生成 token 位置的 top logprobs。

prompt_logprobs：
  返回 prompt token 位置的 logprobs。

prompt_logprob_token_ids：
  只返回指定 token ids 在 prompt 位置的 logprobs。

prompt_logprob_start：
  跳过前若干个 prompt 位置的打分。

logprob_token_ids：
  指定额外要返回 logprob 的 token ids。

flat_logprobs：
  控制 logprobs 返回形态。
```

`SamplingParams.num_logprobs` 是派生的只读属性：当 `logprobs` 未设置但 `logprob_token_ids` 存在时，返回 `len(logprob_token_ids)`。

### 3.6 logits processors / structured output 相关

```text
structured_outputs：
  guided decoding / grammar / schema 等约束。

logit_bias：
  对指定 token 加 bias。

allowed_token_ids：
  限制候选 token 集合。

bad_words：
  禁止生成某些 token 序列。

extra_args：
  扩展参数。

routed_experts_prompt_start：
  enable_return_routed_experts 时跳过已经返回过的 prompt routed experts 前缀。

thinking_token_budget / repetition_detection：
  reasoning thinking token 预算和重复 n-gram 早停配置。

trace_decode_token_ids：
  trace replay 路径强制采样 token。
```

---

## 4. SamplingParams 的归一化和校验

### 4.1 `__post_init__` 做基础归一化

`SamplingParams.__post_init__()` 会把用户输入规范成内部更容易处理的形式。

典型逻辑：

```text
- 极小但非零 temperature 会被抬高到 _MAX_TEMP；
- seed == -1 会转成 None；
- thinking_token_budget 会经过 validate_thinking_token_budget()；
- stop=None 转成 []，字符串转成单元素 list，并去重；
- stop_token_ids=None 转成 []，并去重；
- bad_words=None 转成 []，并去重；
- logprobs=True 转成 1；
- prompt_logprobs=True 转成 1；
- 有 stop string 且不 include_stop_str_in_output 时，设置 output_text_buffer_length；
- 调用 _verify_args()；
- temperature < _SAMPLING_EPS 时强制 top_p=1、top_k=0、min_p=0，并调用 _verify_greedy_sampling()；
- stop_token_ids 汇总进 _all_stop_token_ids，并生成 _stop_token_ids_set；
- prompt_logprobs / prompt_logprob_token_ids 非空时，skip_reading_prefix_cache 默认置 True。
```

源码符号：

- `SamplingParams.__post_init__()`
- `SamplingParams._verify_greedy_sampling()`

这里有两个关键点：

```text
prompt_logprobs 会影响 prefix cache 行为。

原因是如果直接复用 prefix cache，prompt 前缀部分可能不重新 forward，
那么就无法返回完整 prompt_logprobs。

greedy 采样下 n>1 不被允许，由 _verify_greedy_sampling() 拦截。
```

### 4.2 `_verify_args` 做字段范围校验

`_verify_args()` 主要检查参数自身是否合法。

典型校验：

```text
- n 合法，且不超过环境变量限制（_verify_num_sequences）；
- extra_args 中的整数在 64 位可传范围内；
- presence/frequency penalty 在 [-2, 2]；
- repetition penalty 有限且 > 0；
- temperature 有限、非负、<= 2；
- top_p 在 (0, 1]；
- top_k 为整数，允许 0 或 -1 表示禁用；
- min_p 在 [0, 1]；
- max_tokens >= 1，min_tokens >= 0 且不超过 max_tokens；
- stream_interval >= 1；
- logprobs / prompt_logprobs 非负或 -1；
- stop_token_ids 全为整数、stop strings 非空、bad_words 非空；
- stop strings 要求 detokenize=True。
```

源码符号：`SamplingParams._verify_args()`、`SamplingParams._verify_extra_args()`。

### 4.3 `verify()` 做模型相关校验

`SamplingParams.verify()` 是进入 engine 前的模型级校验入口。

它会调用：

```text
_validate_logprobs
_validate_logit_bias
_validate_trace_replay
_validate_stop_token_ids
_validate_allowed_token_ids
_validate_structured_outputs
```

其中：

```text
logprobs=-1 / prompt_logprobs=-1：
  展开成 vocab size，再和 model_config.max_logprobs 比较。

logprob_token_ids：
  校验长度上限（MAX_LOGPROB_TOKEN_IDS）、token id 范围。

stop：
  没有 tokenizer 且不是 trace replay 时报错。

trace replay：
  校验 trace_decode_token_ids 与 speculative config 的组合。

structured outputs：
  校验 tokenizer、backend、grammar / schema，并在 auto backend 下选择实现。
```

---

## 5. SamplingParams 如何进入 Request

### 5.1 LLMEngine.add_request 接收 SamplingParams

V1 前端入口 `LLMEngine.add_request()` 接收：

```text
params: SamplingParams | PoolingParams
```

如果是原始 prompt 输入，会先进入 `InputProcessor.process_inputs()`。

源码符号：

- `LLMEngine.add_request()`（`vllm/v1/engine/llm_engine.py`）
- `InputProcessor.process_inputs()`（`vllm/v1/engine/input_processor.py`）

### 5.2 InputProcessor 校验和补齐 SamplingParams

`InputProcessor._validate_params()` 会对 `SamplingParams` 调用 `params.verify(...)`，并做模型能力相关检查。

`process_inputs()` 还会：

```text
1. clone SamplingParams，避免直接修改用户原对象；
2. 补齐 max_tokens=None 的情况；
3. 应用 generation config，例如 EOS / stop token；
4. 应用 tokenizer 信息，例如 bad words tokenization；
5. 构造 EngineCoreRequest。
```

源码符号：

- `InputProcessor._validate_params()`
- `InputProcessor.process_inputs()`
- `SamplingParams.update_from_generation_config()`
- `SamplingParams.update_from_tokenizer()`
- `EngineCoreRequest`（`vllm/v1/engine/__init__.py`）

`EngineCoreRequest` 中直接包含 `sampling_params`。

### 5.3 EngineCoreRequest 转成 scheduler 内部 Request

`EngineCore.preprocess_add_request()` 将 `EngineCoreRequest` 转成 scheduler 内部 `Request`。

源码符号：

- `EngineCore.preprocess_add_request()`（`vllm/v1/engine/core.py`）
- `Request.from_engine_core_request()`（`vllm/v1/request.py`）

`Request.__init__()` 中保存为：

```text
self.sampling_params
```

并基于它构造 structured output request、设置 `max_tokens` 和初始状态。

源码符号：

- `Request.__init__()`
- `Request.structured_output_request`
- `StructuredOutputRequest.from_sampling_params()`（`vllm/v1/structured_output/request.py`）

---

## 6. n > 1 和 seed 如何处理

### 6.1 n == 1：普通请求

如果 `params.n == 1`，`LLMEngine.add_request()` 直接把请求加入 EngineCore。

### 6.2 n > 1：fan out 成多个 child request

如果 `n > 1`，V1 会通过 `ParentRequest` 把一个用户请求拆成多个 child request。

关键点：

```text
- 每个 child request 的 sampling_params.n 改为 1；
- 如果原始 seed 非空，每个 child 的 seed = seed + index；
- 后续 worker / sampler 看到的是多个普通 request，而不是一个 n>1 request。
```

源码符号：

- `ParentRequest.get_child_info()`
- `ParentRequest._get_child_sampling_params()`

这说明：

```text
parallel sampling 的“多路输出”在 engine 层拆请求，
不是在 sampler 里让单个 request 一次返回 n 个 token 分支。
```

---

## 7. Scheduler 如何把 SamplingParams 下发给 Worker

Scheduler 内部保存 `Request` 对象，字段 `self.requests` 以 req_id 索引。

每轮 `Scheduler.schedule()` 会生成 `SchedulerOutput`。

首次调度的新请求通过 `NewRequestData` 下发完整数据，其中包含：

```text
sampling_params=request.sampling_params
```

源码符号：

- `Scheduler.schedule()`
- `NewRequestData`（`vllm/v1/core/sched/output.py`）
- `SchedulerOutput`

已缓存请求后续走 `scheduled_cached_reqs`，不会每轮重复发送完整 `SamplingParams`。

这条边界很重要：

```text
Scheduler 是 SamplingParams 的长期持有者；
Worker 只在新请求首次进入执行层时接收并缓存它。
```

---

## 8. Worker 侧如何保存 per-request sampling 参数

### 8.1 RequestState 保存 worker 侧请求状态

worker 侧 `RequestState` 保存每个请求的 token 与位置状态（`vllm/v1/worker/gpu/states.py`）：

```text
req_id → req_idx 映射
all_token_ids
num_computed_tokens / num_computed_prefill_tokens
prefill_len / prompt_len
last_sampled_tokens
draft_tokens
```

`SamplingParams` 本身不再单独保存在 `RequestState` 里，而是被拆进 `Sampler` 的各状态对象。

### 8.2 GPUModelRunner.add_requests 处理新请求

`GPUModelRunner.add_requests()` 处理 `scheduler_output.scheduled_new_reqs` 时，会取出：

```text
new_req_data.sampling_params
```

然后：

```text
self.req_states.add_request(...)
self.sampler.add_request(req_index, sampling_params)
self.prompt_logprobs_worker.add_request(req_id, req_index, sampling_params)
```

源码符号：

- `GPUModelRunner.add_requests()`（`vllm/v1/worker/gpu/model_runner.py`）
- `RequestState.add_request()`（`vllm/v1/worker/gpu/states.py`）
- `Sampler.add_request()`（`vllm/v1/worker/gpu/sample/sampler.py`）
- `PromptLogprobsWorker.add_request()`（`vllm/v1/worker/gpu/sample/prompt_logprob.py`）

新请求写入后，runner 会调用 `apply_staged_writes()`，把 CPU 侧暂存的参数提交到 GPU / UVA buffer。

### 8.3 Sampler.add_request 拆成多个状态对象

`Sampler.add_request()` 会把一个 `SamplingParams` 拆到多个状态对象：

```text
SamplingStates：
  temperature / top_p / top_k / min_p / seed / num_logprobs / draft_temperature

PenaltiesState：
  repetition_penalty / frequency_penalty / presence_penalty

LogitBiasState：
  allowed_token_ids / logit_bias / min_tokens + stop_token_ids

BadWordsState：
  bad_words token 序列状态

ThinkingBudgetState：
  thinking token 预算与强制结束

LogprobTokenIdsState：
  用户指定 token ids 的 logprobs 请求

TraceReplayState：
  trace replay 强制 token（启用时）
```

源码符号：

- `Sampler.add_request()`
- `SamplingStates.add_request()`（`vllm/v1/worker/gpu/sample/states.py`）
- `LogprobTokenIdsState.add_request()`（`vllm/v1/worker/gpu/sample/logprob.py`）

`Sampler` 还维护 `needs_logits_processing` 与 `may_mask_logits` 两个布尔数组，用来跳过本轮没有任何 logits 处理需求的 batch。

### 8.4 请求移除与槽位复用

worker 侧不是靠“删除一行再 condense”维护 batch，而是靠 `idx_mapping` / `expanded_idx_mapping` 把 batch 行映射到 request state 槽位。

```text
请求结束：
  RequestState.remove_request() 释放槽位；
  各采样状态无需逐字段清理，下次 add_request() 会覆盖该槽位。
batch 行变化：
  InputBatch 用 idx_mapping 重新映射，避免搬运整个采样状态表。
```

源码符号：

- `RequestState.remove_request()`
- `InputBatch.idx_mapping` / `InputBatch.expanded_idx_mapping`（`vllm/v1/worker/gpu/input_batch.py`）

这和 `Sampler` 的职责一致：

```text
采样状态是按 request state 槽位索引的持久表，
batch 行只是它的一层视图。
```

---

## 9. worker 侧采样状态是怎么组织的

### 9.1 SamplingStates

`SamplingStates` 定义在 `vllm/v1/worker/gpu/sample/states.py`，核心字段包括：

```text
temperature / draft_temperature
top_k
top_p
min_p
seeds / seeds_set
num_logprobs
```

其中：

```text
temperature / top_k / top_p / min_p / seeds
  用 UvaBackedTensor 保存，CPU 侧 numpy 视图与 GPU 侧 tensor 共享存储。

num_logprobs
  numpy 数组，NO_LOGPROBS（-1）表示该请求不返回 logprobs。
```

### 9.2 按需跳过 kernel

`SamplingStates` 提供几组判定，让 sampler 在 batch 无相关需求时不启动 kernel：

```text
apply_temperature()：
  全部 temperature 为 0 或 1 时直接返回。

apply_min_p()：
  全部 min_p 为 0 时直接返回。

get_top_k_top_p()：
  没有非默认 top_k / top_p 时返回 None, None。

any_greedy() / any_explicit_seed()：
  用于判断能否使用融合采样器。
```

可以把它理解成：

```text
采样状态是按需生效的。

如果 batch 里没有某类功能，就不启动对应 kernel，
避免每轮无意义的 GPU 运算。
```

### 9.3 状态提交时机

`Sampler.apply_staged_writes()` 会在新请求写入后调用，把各状态对象暂存的 CPU 值提交到 GPU：

```text
SamplingStates.apply_staged_writes()
各 LogitsProcessor.apply_staged_writes()
ThinkingBudgetState.apply_staged_writes()
LogprobTokenIdsState.apply_staged_writes()
```

源码符号：

- `Sampler.apply_staged_writes()`

---

## 10. GPUModelRunner 如何使用采样状态

### 10.1 execute_model 阶段只跑 forward

`GPUModelRunner.execute_model()` 是模型前向入口。

主流程包括：

```text
1. add_requests() / update_requests()
   → 更新请求状态与采样状态。

2. prepare_inputs()
   → 计算 logits_indices、input_ids、positions 等 batch 输入。

3. prepare_attn()
   → 构造 attention metadata。

4. model forward
   → 得到 hidden states。

5. 保存 ExecuteModelState。
```

源码符号：

- `GPUModelRunner.execute_model()`
- `GPUModelRunner.prepare_inputs()`
- `GPUModelRunner.prepare_attn()`
- `ExecuteModelState`

### 10.2 EngineCore 再调用 sample_tokens

`EngineCore.step()` 中，如果 `execute_model()` 返回 `None`，会取 grammar bitmask 并调用 `sample_tokens()`。

源码符号：

- `EngineCore.step()`（`vllm/v1/engine/core.py`）
- `Scheduler.get_grammar_bitmask()`

这说明 V1 中执行可以分成两段：

```text
execute_model：
  负责 forward。

sample_tokens：
  负责 logits、grammar mask、sampler、bookkeeping、ModelRunnerOutput。
```

### 10.3 sample_tokens 中先算 logits，再处理 grammar，再采样

`GPUModelRunner.sample_tokens()` 会：

```text
1. 取出 ExecuteModelState；
2. 调用 sample()；
3. 计算 prompt logprobs；
4. 组装 ModelRunnerOutput 并包装 AsyncOutput；
5. postprocess_sampled()；
6. 生成下一轮 draft tokens。
```

### 10.4 sample 中真正把采样状态交给 sampler

`GPUModelRunner.sample()` 内部：

```text
sample_hidden_states = hidden_states[input_batch.logits_indices]
logits = model_state.compute_sample_logits(sample_hidden_states)
可选：apply_grammar_bitmask(logits, ...)
普通采样：self.sampler(logits, input_batch)
spec decode：self.rejection_sampler(logits, input_batch, draft_logits)
```

源码符号：

- `GPUModelRunner.sample()`
- `StructuredOutputsWorker.apply_grammar_bitmask()`
- `Sampler.__call__()`
- `RejectionSampler.__call__()`

---

## 11. Sampler 输入输出结构

### 11.1 Sampler.__call__ 输入

`Sampler` 定义在 `vllm/v1/worker/gpu/sample/sampler.py`。

`Sampler.__call__()` 输入包括：

```text
logits：
  当前需要采样的位置的 logits。

input_batch：
  当前 batch 的索引与张量视图。
```

它从 `InputBatch` 取出：

```text
expanded_idx_mapping：logits row 到 request state idx 的映射；
idx_mapping_np：当前 batch 的 request state idx；
cu_num_logits_np：expanded logits 的累积边界；
expanded_local_pos：expanded logits 内每个 token 的局部位置；
positions[input_batch.logits_indices]：当前 logits 对应位置；
input_ids[input_batch.logits_indices]：当前 logits 对应输入 token。
```

### 11.2 SamplerOutput

`SamplerOutput` 定义在 `vllm/v1/worker/gpu/sample/output.py`。

主要包含：

```text
sampled_token_ids：
  通常 view 成 [num_requests, 1]。

logprobs_tensors：
  如果请求需要 logprobs，则携带 token ids、logprobs、rank 等。

num_nans / num_sampled / num_rejected
sampling_mask_tensors
```

---

## 12. Sampler 内部处理顺序

`Sampler.__call__()` 的核心顺序可以概括成：

```text
logits
  → 可选统计 NaN
  → 判断本批是否需要 logprobs（get_logprobs_dims）
  → sample()
      → apply_sampling_params(skip_top_k_top_p=True)
          → logits processors：logit_bias → penalties → bad_words → 自定义
          → thinking budget
          → temperature
          → min_p
      → get_top_k_top_p()
      → 融合采样器（FlashInfer / XPU）或 apply_top_k_top_p + gumbel_sample
  → 需要时 compute_topk_scores()
  → SamplerOutput
```

源码符号：

- `Sampler.__call__()`
- `Sampler.apply_sampling_params()`
- `Sampler.sample()`
- `Sampler._sample_random()`
- `SamplingStates.apply_temperature()`
- `SamplingStates.apply_min_p()`
- `SamplingStates.get_top_k_top_p()`
- `gumbel_sample()`（`vllm/v1/worker/gpu/sample/gumbel.py`）
- `apply_top_k_top_p()`、`flashinfer_sample()`、`xpu_sample()`（`vllm/v1/sample/ops/topk_topp_sampler.py`）

logprobs 相关收集：

```text
不需要 logprobs：
  logprobs_tensors = None。

普通 logprobs 或 logprob_token_ids：
  compute_topk_scores() 收集 sampled token / top-k token / 指定 token 的分数。
```

源码符号：

- `Sampler.get_logprobs_dims()`
- `compute_topk_scores()`（`vllm/v1/worker/gpu/sample/logprob.py`）

---

## 13. 各类 SamplingParams 字段在哪里生效

### 13.1 temperature

处理层次：

```text
SamplingParams：
  定义、校验、greedy 归一化。

SamplingStates：
  写入 temperature，并区分 greedy / random。

Sampler：
  random 分支中按 temperature 缩放 logits。
```

源码符号：

- `SamplingParams.temperature`
- `SamplingStates.add_request()`
- `SamplingStates.apply_temperature()`

### 13.2 top_p / top_k

处理层次：

```text
SamplingParams：
  定义和范围校验。

SamplingStates：
  保存 top_p / top_k；top_k 未启用时可设为 vocab size。

Sampler：
  get_top_k_top_p() → apply_top_k_top_p() 或融合采样器。
```

源码符号：

- `SamplingParams.top_p` / `SamplingParams.top_k`
- `SamplingStates.get_top_k_top_p()`
- `SamplingStates.apply_top_k_top_p()`
- `apply_top_k_top_p()`（`vllm/v1/sample/ops/topk_topp_sampler.py`）

### 13.3 min_p

`min_p` 不是 logits processor，而是 `SamplingStates` 直接持有的字段。

处理层次：

```text
SamplingParams：
  定义和校验。

SamplingStates：
  保存 min_p。

Sampler：
  在 temperature 后、top-k/top-p 前应用。
```

源码符号：

- `SamplingParams.min_p`
- `SamplingStates.apply_min_p()`
- `apply_min_p()`（`vllm/v1/worker/gpu/sample/min_p.py`）

### 13.4 penalties

处理层次：

```text
SamplingParams：
  定义和范围校验。

PenaltiesState：
  保存 penalty 数值与 output token 统计。

Sampler：
  作为 logits processor 调用。
```

源码符号：

- `SamplingParams.presence_penalty` / `frequency_penalty` / `repetition_penalty`
- `PenaltiesState`（`vllm/v1/worker/gpu/sample/penalties.py`）
- `Sampler.logits_processors`

### 13.5 seed

处理层次：

```text
SamplingParams：
  seed 字段；seed == -1 转 None；带 seed 时 sampling_type 为 RANDOM_SEED。

SamplingStates：
  写入 seeds；未显式给 seed 时生成随机种子，并用 seeds_set 记录是否显式。

Sampler / gumbel_sample：
  随机采样时使用 seeds 与 position 生成噪声。
```

源码符号：

- `SamplingParams.seed`
- `SamplingParams.sampling_type`
- `SamplingStates.seeds` / `SamplingStates.seeds_set`
- `gumbel_sample()`

### 13.6 logprobs

处理层次：

```text
SamplingParams：
  定义、校验；num_logprobs 属性会考虑 logprob_token_ids。

SamplingStates：
  保存每个请求需要的 num_logprobs（-1 表示不需要）。

LogprobTokenIdsState：
  保存请求指定的 token ids。

Sampler：
  在 raw 或 processed logits 上 gather sampled token / top-k / 指定 token。
```

源码符号：

- `SamplingParams.logprobs` / `SamplingParams.num_logprobs`
- `SamplingStates.num_logprobs`
- `LogprobTokenIdsState`
- `Sampler.get_logprobs_dims()`
- `compute_topk_scores()`

### 13.7 prompt_logprobs

`prompt_logprobs` 不等于普通 generation logprobs。

处理层次：

```text
SamplingParams：
  定义和校验；默认影响 prefix cache 读取。

PromptLogprobsWorker：
  新请求时记录 uses_prompt_logprobs / num_prompt_logprobs / prompt_logprob_start。

sample_tokens 阶段：
  用 prompt hidden states 计算 logits，并算出 prompt token 的 logprobs。

ModelRunnerOutput：
  通过 prompt_logprobs_dict 返回。
```

源码符号：

- `SamplingParams.prompt_logprobs` / `prompt_logprob_token_ids` / `prompt_logprob_start`
- `PromptLogprobsWorker.add_request()`
- `PromptLogprobsWorker.compute_prompt_logprobs()`
- `PromptLogprobsWorker.compute_prompt_token_id_logprobs()`
- `ModelRunnerOutput.prompt_logprobs_dict`

### 13.8 stop / stop_token_ids / eos / min_tokens

这组参数不是全部在 sampler 中处理。

```text
stop strings：
  SamplingParams 归一化，并设置 output_text_buffer_length；
  OutputProcessor / detokenizer 检测字符串命中。

stop_token_ids / EOS：
  Scheduler check_stop() 根据最后生成 token 判断结束。

min_tokens：
  LogitBiasState 记录 min_lens 与 stop_token_ids，在达到最小长度前屏蔽 stop token。
```

源码符号：

- `SamplingParams.__post_init__()`
- `OutputProcessor.process_outputs()`
- `check_stop()`（`vllm/v1/core/sched/utils.py`）
- `LogitBiasState`（`vllm/v1/worker/gpu/sample/logit_bias.py`）

---

## 14. structured output 和 worker 采样状态的关系

structured output 不是普通采样字段。

它的链路是：

```text
SamplingParams.structured_outputs
  → Request.structured_output_request
  → Scheduler / StructuredOutputManager 编译和维护 grammar 状态
  → Scheduler.get_grammar_bitmask()
  → EngineCore 把 grammar output 交给 sample_tokens()
  → GPUModelRunner.sample()
      → StructuredOutputsWorker.apply_grammar_bitmask(logits)
  → Sampler 在被 mask 后的 logits 上采样
  → Scheduler.update_from_output()
      → structured_output_manager.accept_tokens() 推进 grammar 状态
```

源码符号：

- `SamplingParams.structured_outputs`
- `Request.structured_output_request`
- `StructuredOutputRequest`（`vllm/v1/structured_output/request.py`）
- `StructuredOutputManager.grammar_bitmask()`
- `StructuredOutputManager.accept_tokens()`
- `StructuredOutputsWorker.apply_grammar_bitmask()`

关键理解：

```text
structured output 是 sampler 前的 logits mask，
而不是 sampler 内部的一组普通 top-k/top-p 参数。
```

---

## 15. spec decode 和采样状态的关系

Spec decode 会改变 logits 的行含义和采样位置，但仍复用同一份 `Sampler` 状态。

### 15.1 spec decode 的 batch 视图

spec decode 相关信息不放在独立 metadata 对象里，而是体现在 `InputBatch` 与 `SchedulerOutput`：

```text
SchedulerOutput.scheduled_spec_decode_tokens
InputBatch.num_draft_tokens
InputBatch.num_draft_tokens_per_req
InputBatch.expanded_idx_mapping
InputBatch.cu_num_logits
InputBatch.expanded_local_pos
```

`prepare_inputs()` 调用 `combine_sampled_and_draft_tokens()` 生成 `logits_indices`：

```text
普通 decode：
  每个 request 取最后 query 位置。

spec decode：
  logits 行按 draft token / bonus token 位置展开。
```

源码符号：

- `combine_sampled_and_draft_tokens()`（`vllm/v1/worker/gpu/input_batch.py`）
- `GPUModelRunner.prepare_inputs()`

### 15.2 普通 sampler 和 rejection sampler 共用采样状态

普通采样走：

```text
Sampler(logits, input_batch)
```

spec decode 走：

```text
RejectionSampler(logits, input_batch, draft_logits)
```

源码符号：

- `GPUModelRunner.sample()`
- `RejectionSampler.__call__()`（`vllm/v1/worker/gpu/spec_decode/rejection_sampler.py`）

Spec decode 中：

```text
- bonus token 仍通过普通采样逻辑得到；
- target logits 会应用 allowed token ids、penalties、bad words、min_tokens 等处理；
- temperature/top-k/top-p 会按 draft token 展开到 token 级别；
- structured output 还要验证 draft token 是否满足 grammar。
```

源码符号：

- `RejectionSampler._verify()`
- `RejectionSampler._verify_in_chunks()`
- `StructuredOutputManager.trim_spec_tokens()`

---

## 16. 整体数据流图

把全部链路串起来：

```text
用户 SamplingParams
  → SamplingParams.__post_init__()
      → 基础归一化
  → InputProcessor._validate_params()
      → SamplingParams.verify()
  → InputProcessor.process_inputs()
      → clone
      → max_tokens 兜底
      → generation config / tokenizer 更新
  → EngineCoreRequest.sampling_params
  → Request.from_engine_core_request()
  → Request.sampling_params
  → Scheduler.schedule()
  → NewRequestData.sampling_params
  → SchedulerOutput.scheduled_new_reqs
  → GPUModelRunner.add_requests()
      → RequestState.add_request()
      → Sampler.add_request()
          → SamplingStates
          → PenaltiesState
          → LogitBiasState
          → BadWordsState
          → ThinkingBudgetState
          → LogprobTokenIdsState
      → PromptLogprobsWorker.add_request()
  → Sampler.apply_staged_writes()
  → GPUModelRunner.execute_model()
      → hidden states
      → logits_indices
      → ExecuteModelState
  → GPUModelRunner.sample_tokens(grammar_bitmask)
      → compute_sample_logits()
      → apply_grammar_bitmask()
      → sample()
  → Sampler / RejectionSampler
  → SamplerOutput
  → AsyncOutput / ModelRunnerOutput
  → Scheduler.update_from_output()
  → OutputProcessor
```

---

## 17. 最终可以记成一张表

| 阶段 | 主要对象 / 函数 | 核心产物 | 作用 |
|---|---|---|---|
| 用户配置 | `SamplingParams` | request 级采样参数 | 表达用户想怎么生成 |
| 参数归一化 | `SamplingParams.__post_init__()` | 规范化字段 | 处理默认值、greedy、stop、logprobs 等 |
| 模型级校验 | `SamplingParams.verify()` | 校验后的 params | 校验 logprobs、stop、structured output 等 |
| 输入处理 | `InputProcessor.process_inputs()` | `EngineCoreRequest` | clone params，补 generation config / tokenizer 信息 |
| 请求状态 | `Request` | `Request.sampling_params` | Scheduler 长期持有请求级参数 |
| 首次下发 | `NewRequestData` | `sampling_params` | 新请求进入 worker 时携带完整参数 |
| worker 请求状态 | `RequestState` | token / 位置 / slot 映射 | worker 侧按槽位索引请求 |
| 采样状态 | `Sampler.add_request()` | 多个 stateful 状态对象 | 把 request 参数拆成按槽位维护的采样状态 |
| 状态提交 | `Sampler.apply_staged_writes()` | GPU / UVA buffer | 把 CPU 侧参数提交到设备 |
| 前向 | `execute_model()` | hidden states | 只跑 forward，保存 `ExecuteModelState` |
| 采样 | `sample_tokens()` / `sample()` | `SamplerOutput` | 计算 logits 并用采样状态采 token |
| 回收 | `AsyncOutput` / `ModelRunnerOutput` | worker 输出 | 传回 Scheduler 更新 request 状态 |

---

## 18. 容易混淆的点

### 18.1 SamplingParams 和 worker 采样状态是一回事吗？

不是。

```text
SamplingParams：
  单请求、用户级、字段完整、适合校验。

worker 采样状态：
  当前 batch、执行级、按 request 槽位维护、适合 sampler。
```

### 18.2 stop string 会进入 sampler 吗？

通常不会。

```text
stop string 主要在 detokenizer / OutputProcessor 阶段基于文本检测；
stop_token_ids / EOS 则由 Scheduler 根据 token id 检查；
min_tokens 才会通过 LogitBiasState 在 sampler 前屏蔽 stop/eos token。
```

### 18.3 structured output 是采样状态字段吗？

不是普通字段。

```text
structured output 先由 Scheduler 生成 grammar bitmask，
再由 GPUModelRunner.sample() 在 sampler 前 mask logits。
```

### 18.4 prompt_logprobs 和 logprobs 是同一条路径吗？

不是。

```text
logprobs：
  generation token 位置，sampler 输出相关。

prompt_logprobs：
  prompt token 位置，需要 prompt hidden states 额外计算。
```

### 18.5 n > 1 是 sampler 一次采多个吗？

V1 里通常不是。

```text
n > 1 会在 engine 层 fan out 成多个 child request，
每个 child 的 sampling_params.n 变成 1。
```

### 18.6 spec decode 会绕过采样状态吗？

不会。

```text
spec decode 使用 RejectionSampler，
但仍复用当前 batch 的 Sampler 采样状态，
只是额外用 InputBatch 中的 draft token / logits 边界描述验证位置。
```

---

## 19. 一句话总结

`SamplingParams` 到 worker 采样状态的转换，本质是一次从“用户请求级配置”到“worker batch 级执行态”的翻译：

```text
SamplingParams 负责描述“这个请求想怎么采”，
worker 采样状态负责把多个请求的采样配置按槽位维护成 batch 状态，
Sampler 负责把本轮真正需要的规则交到 kernel 上。
```

如果只记住一句话，就是：

```text
sampler 不直接理解用户请求，它只理解 logits + input_batch + 自身采样状态；SamplingParams 必须先经过 Engine、Scheduler、Worker、Sampler 四层翻译。
```
