# 01. Speculative Decoding 在 vLLM V1 里负责什么？

源码位置：

- `vllm/config/speculative.py`
- `vllm/config/vllm.py`
- `vllm/v1/engine/core.py`
- `vllm/v1/core/sched/scheduler.py`
- `vllm/v1/core/sched/output.py`
- `vllm/v1/core/kv_cache_manager.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/input_batch.py`
- `vllm/v1/worker/gpu/states.py`
- `vllm/v1/worker/gpu/spec_decode/`
- `vllm/v1/outputs.py`

本问题关注：`Speculative Decoding` 在 vLLM V1 中到底是一条怎样的跨层链路；它如何从配置开启，如何影响 Scheduler 的 token / KV block 调度，如何把 draft tokens 放进 `SchedulerOutput`，如何在 `GPUModelRunner` 中构造 speculator 和 rejection sampler，如何准备 spec decode 的 logits 布局，如何执行 target model 验证和 rejection sampling，以及最终如何把下一轮 draft tokens 回传给 Scheduler。

---

## 0. 梳理规划

参考 `executor_worker_model_runner` 目录的文档风格，本篇按“先定角色，再走主链路，再拆关键状态，最后总结边界”的方式梳理 speculative decoding。

要回答的问题分成 12 组：

```text
1. Speculative Decoding 是哪一层能力？
2. 它和 EngineCore / Scheduler / Executor / Worker / ModelRunner 的关系是什么？
3. SpeculativeConfig 如何决定方法、draft model、draft token 数？
4. Scheduler 如何调度带 spec token 的请求？
5. SchedulerOutput 里哪些字段承载 spec decode 状态？
6. ModelRunner 初始化时如何创建 speculator 和 RejectionSampler？
7. scheduled_spec_decode_tokens 如何变成 InputBatch 的 draft 计数？
8. cu_num_logits / logits_indices 如何决定 target / bonus logits 行？
9. RejectionSampler 如何接受 / 拒绝 draft tokens？
10. ModelRunner 如何提出下一轮 draft tokens？
11. EngineCore 如何通过 take_draft_token_ids() 把 draft tokens 交回 Scheduler？
12. Spec decode 和 structured output、KV cache、PP、async scheduling 有哪些交互？
```

阅读顺序建议：

```text
scheduler/spec_decode_token_states.md
  → executor_worker_model_runner/03_model_runner_role.md
  → executor_worker_model_runner/08_sampling_and_model_runner_output.md
  → spec_decode/01_spec_decode_role.md
```

本篇重点讲 speculative decoding 的总定位和跨层主链路，不把每一种 speculator 的内部算法全部展开。后续专题可以继续拆 EAGLE、MTP、ngram、draft model、DFlash、DSpark、suffix decoding 等具体方法。

---

## 1. 一句话回答

`Speculative Decoding` 是 vLLM V1 中跨 Scheduler 和 ModelRunner 的加速机制：

```text
先用 speculator 为请求提前猜一批 draft tokens，
下一轮由 target model 一次性验证这些 draft tokens，
RejectionSampler 决定接受多少个，
再把新 draft tokens 回传给 Scheduler，形成循环。
```

它不是一个单独组件，而是一条贯穿多层的协议：

```text
SpeculativeConfig / SpeculatorConfig
  → Scheduler.num_spec_tokens / num_lookahead_tokens / scheduled_spec_decode_tokens
  → GPUModelRunner.speculator / InputBatch
  → target model forward / logits
  → RejectionSampler
  → speculator.propose() 生成下一轮 draft tokens
  → EngineCore.take_draft_token_ids()
  → Scheduler.update_draft_token_ids()
```

它负责：

```text
1. 用 draft model / ngram / EAGLE / MTP 等方法提出候选 token；
2. 让 Scheduler 为候选 token 预留计算和 KV 空间；
3. 让 target model 一次 forward 验证多个候选 token；
4. 用 rejection sampling 决定哪些 draft tokens 被接受；
5. 把接受后的真实输出和下一轮 draft tokens 纳入请求状态。
```

它不负责：

```text
1. 替代 Scheduler 的 waiting / running 队列管理；
2. 替代 KVCacheManager 的 block 分配；
3. 替代 target model 的最终正确性；
4. 直接构造用户侧 RequestOutput；
5. 绕过采样参数、grammar、logprobs 等约束。
```

最小心智模型：

```text
Spec decode = speculator 猜 token + target model 验 token + rejection sampler 选 token + scheduler 账本回写。
```

---

## 2. 一句话总览链路

普通 generation 每轮通常只采一个 token：

```text
Scheduler.schedule()
  → target model forward
  → sample 1 token
  → Scheduler.update_from_output()
```

speculative decoding 试图把每轮变成：

```text
上一轮 proposer 产生 draft tokens
  → Scheduler.schedule() 把 draft tokens 一起排进本轮
  → target model forward 同时验证 sampled token + draft tokens
  → RejectionSampler 接受若干 draft tokens，必要时采 bonus token
  → ModelRunnerOutput.sampled_token_ids 可能包含多个 token
  → speculator.propose() 基于新状态产生下一轮 draft tokens
  → Scheduler.update_draft_token_ids()
```

展开成 vLLM V1 组件链路：

```text
EngineCore.step()
  → Scheduler.schedule()
      ├─ 使用 request.spec_token_ids
      ├─ 分配 num_lookahead_tokens
      └─ 生成 SchedulerOutput.scheduled_spec_decode_tokens
  → Executor.execute_model(scheduler_output)
  → Worker.execute_model()
  → GPUModelRunner.execute_model()
      ├─ add_requests() / update_requests()
      ├─ prepare_inputs()
      ├─ prepare_attn()
      ├─ execute_model() 内的 model(**model_inputs)
      └─ 保存 execute_model_state
  → GPUModelRunner.sample_tokens()
      ├─ sample()
      ├─ RejectionSampler(...)
      ├─ postprocess_sampled()
      ├─ speculator.propose()
      └─ AsyncOutput / ModelRunnerOutput
  → Scheduler.update_from_output()
  → EngineCore.post_step()
  → Executor.take_draft_token_ids()
  → Scheduler.update_draft_token_ids()
```

注意这里有两个 token 流：

```text
1. 本轮被验证的 draft tokens：SchedulerOutput.scheduled_spec_decode_tokens；
2. 下一轮要验证的 draft tokens：GPUModelRunner.take_draft_token_ids() 回传给 Scheduler。
```

其中 `scheduled_spec_decode_tokens` 的 value 在 worker 侧只被用来取长度：真实 draft token ids 存在 worker 的 `RequestState.draft_tokens` 里，由 `combine_sampled_and_draft_tokens()` 拼进 input_ids。只有 structured output 需要 grammar 校验时，draft ids 才会真正被拷回 Scheduler 使用。

---

## 3. SpeculativeConfig：配置入口

配置定义在：`vllm/config/speculative.py` 的 `SpeculativeConfig`。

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

其中最关键的是：

```text
num_speculative_tokens：每轮最多 draft 多少 token；
model：draft model / eagle head / 附加权重；
method：使用哪种 speculative 方法；
draft_model_config / draft_parallel_config：setup 阶段生成的 draft 配置；
speculator_config：按 method 解析出的 SpeculatorConfig。
```

### 3.1 method 只决定 speculator 家族，不在 ModelRunner 里分支

`SpeculativeConfig.speculator_config` 是一个 property：每次访问都用 `get_speculator_config_class()` 把 `method`（或注册过的 `custom_method`）映射为 `SpeculatorConfig` 子类，再实例化成 `SpeculatorConfig(spec_config)`。

映射表在 `vllm/v1/worker/gpu/spec_decode/speculator_config.py` 的 `_CONFIG_BY_METHOD` 中：

```text
extract_hidden_states → ExtractHiddenStatesSpeculatorConfig
draft_model           → StandaloneARSpeculatorConfig
ngram                 → NgramSpeculatorConfig
ngram_gpu             → NgramGPUSpeculatorConfig
suffix                → SuffixSpeculatorConfig
eagle                 → EagleSpeculatorConfig
eagle3                → Eagle3SpeculatorConfig
mtp                   → MTPSpeculatorConfig
dflash                → DFlashSpeculatorConfig
dspark                → DSparkSpeculatorConfig
dfly                  → DFlySpeculatorConfig
```

`SpeculativeMethod` 这个 Literal 还包含大量模型特化名字（`deepseek_mtp`、`gemma4_mtp`、`step3p5_mtp` 等），它们经 checkpoint 声明解析成上面的 config 子类（例如 `Gemma4MTPSpeculatorConfig`、`MultiModuleMTPSpeculatorConfig`）。自定义方法通过 `register_speculative_method(name, config_cls)` 注册，再用 `method=name` 启用。

每个 `SpeculatorConfig` 用类属性 `speculator_class` 指向一个 `BaseSpeculator` 子类，`init_speculator()`（`vllm/v1/worker/gpu/spec_decode/__init__.py`）按这个限定名反射构造并校验类型：

```text
BaseSpeculator
  ├─ DraftModelSpeculator（自带 draft 模型与 draft KV）
  │    ├─ AutoRegressiveSpeculator → StandaloneARSpeculator / TargetDependentARSpeculator
  │    │    └─ EagleSpeculator / MTPSpeculator / Gemma4Speculator
  │    ├─ DFlashSpeculator → DSparkSpeculator / DFlash2Speculator / XPressSpeculator
  │    │    └─ LiLiCorrSpeculator / DSpineSpeculator
  │    └─ MultiModuleMTPSpeculator
  ├─ NgramGPUSpeculator
  ├─ SuffixSpeculator
  └─ ExtractHiddenStatesSpeculator
```

也就是说，`SpeculativeConfig` 是控制面，`SpeculatorConfig + init_speculator()` 是“把 method 落成运行时对象”的地方；`GPUModelRunner` 只持有 `self.speculator`，不再有 per-method 的 if/elif。

### 3.2 dynamic speculative decoding

`SpeculativeConfig` 还支持：

```python
num_speculative_tokens_per_batch_size
```

它表示：

```text
根据当前 batch size 动态选择本轮应 draft 的 token 数。
```

Scheduler 初始化时用 `build_dynamic_sd_schedule_lookup()`（`vllm/v1/spec_decode/dynamic/utils.py`）基于这个字段构造 `dynamic_sd_lookup`。

---

## 4. EngineCore：打开 spec decode 循环

EngineCore 初始化时会记录是否使用 spec decode：

```python
self.use_spec_decode = vllm_config.speculative_config is not None
self.check_for_draft_tokens = (
    self.use_spec_decode or vllm_config.model_config.is_diffusion
)
```

位置：`vllm/v1/engine/core.py` 的 `EngineCore.__init__()`。

这说明 EngineCore 并不直接生成 draft tokens，但它知道：

```text
如果开启 spec decode，每轮模型执行后需要检查 worker 是否产生了下一轮 draft tokens。
```

### 4.1 step() 中的主执行

`EngineCore.step()` 主链路仍然是：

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

spec decode 没有改变 EngineCore 的基本闭环：

```text
schedule → execute → update
```

它改变的是 `SchedulerOutput` 和 `ModelRunnerOutput` 里的 token 语义：

```text
SchedulerOutput 可能带 draft tokens；
ModelRunnerOutput 每个请求可能返回多个 sampled tokens。
```

### 4.2 post_step() 中取回 draft tokens

同步 scheduling 路径下，EngineCore 在 `post_step()` 中取回下一轮 draft tokens：

```python
if self.check_for_draft_tokens and not self.async_scheduling and model_executed:
    draft_token_ids = self.model_executor.take_draft_token_ids()
    if draft_token_ids is not None:
        self.scheduler.update_draft_token_ids(draft_token_ids)
```

位置：`vllm/v1/engine/core.py` 的 `EngineCore.post_step()`。

这一步非常关键：

```text
ModelRunner 产生 draft tokens，
EngineCore 通过 Executor 拉回来，
Scheduler 写入 request.spec_token_ids，
下一轮 schedule() 才能把它们放进 scheduled_spec_decode_tokens。
```

注意 Scheduler 拿到的 draft 列表主要用于计数（以及 structured output 的 grammar 校验）：draft token ids 本身始终保留在 worker 的 `RequestState.draft_tokens` 中。

---

## 5. Scheduler：spec decode 的调度账本

Scheduler 初始化时会读取 speculative 配置：

```python
speculative_config = vllm_config.speculative_config
self.num_spec_tokens = vllm_config.num_scheduled_spec_tokens
self.num_lookahead_tokens = vllm_config.num_lookahead_tokens
self.can_skip_drafts = self.num_lookahead_tokens > 0
```

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler.__init__()`。

这几个值都来自 `vllm/config/vllm.py` 里 `VllmConfig` 的 property：

```text
num_speculative_tokens：配置的 K；
num_spec_tokens_for_verification：target 侧为 draft 位置预留的行数（prefill_skip_draft_verification 时为 0）；
num_scheduled_spec_tokens：min(num_spec_tokens_for_verification, speculator_config.num_scheduled_spec_tokens)；
num_lookahead_tokens：speculator_config.num_lookahead_tokens，即 KV 需要多预留的槽位；
num_prefill_lookahead_tokens：drafter 在 prefill 中会预读的 token 数。
```

也就是说，不同方法对 lookahead 的差异已经收敛到各自的 `SpeculatorConfig` 属性里（例如 `DFlashSpeculatorConfig` 会返回比 K 多 1 的 lookahead），Scheduler 不再手写 per-method 分支。

### 5.1 为什么需要 num_lookahead_tokens

spec decode 会让某个请求在当前真实 token 之后额外验证 draft tokens。

这要求 KV cache 提前留出空间：

```text
普通 decode：通常只需要为当前新 token 分配 slot；
spec decode：还要为可能被验证的 draft tokens 预留 lookahead slots。
```

Scheduler 分配 KV slots 时会把它传给 KVCacheManager：

```python
new_blocks = self.kv_cache_manager.allocate_slots(
    request,
    num_new_tokens,
    num_lookahead_tokens=self.num_lookahead_tokens,
)
```

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler.schedule()`；被调用的 `allocate_slots()` 定义在 `vllm/v1/core/kv_cache_manager.py`。

```text
Spec decode 不只是采样优化，也会影响 KV block allocation。
```

### 5.2 Scheduler 的统一 token 模型

Scheduler 的注释给了一个重要心智模型：

```text
num_tokens_with_spec = len(prompt_token_ids) + len(output_token_ids) + len(spec_token_ids)
```

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler.schedule()` 开头注释。

这意味着 Scheduler 不单独维护“decode phase / prefill phase / spec phase”。

它统一看：

```text
request.num_computed_tokens 要追上 request.num_tokens_with_spec。
```

其中：

```text
prompt_token_ids：已经给定的输入；
output_token_ids：已经确认生成的输出；
spec_token_ids：speculator 猜的、等待 target model 验证的 token 槽位。
```

---

## 6. SchedulerOutput：spec tokens 的出站载体

`SchedulerOutput` 定义在：`vllm/v1/core/sched/output.py`。

和 spec decode 直接相关的字段有：

```python
scheduled_spec_decode_tokens: dict[str, list[int]]
num_spec_tokens_to_schedule: int = 0
skip_drafts: bool = False
```

另外还有两个只在 async scheduling 下设置的辅助标志：

```python
has_structured_output_spec_decode: bool = False
pending_structured_output_tokens: bool = False
```

字段含义：

| 字段 | 含义 |
|---|---|
| `scheduled_spec_decode_tokens` | 本轮要交给 target model 验证的 draft tokens（worker 侧主要用它的长度） |
| `num_spec_tokens_to_schedule` | 本轮执行后 proposer 为下一轮应该生成多少个 draft token |
| `skip_drafts` | 本轮之后没有任何请求能用到新 draft，worker 可以按 K=0 跳过 proposal |
| `has_structured_output_spec_decode` | async 下表示有 structured request 带 spec tokens，需要真实 draft ids 才能算 bitmask |
| `pending_structured_output_tokens` | async 下表示还在等输出 token 才能算 bitmask |

### 6.1 Scheduler 如何填 scheduled_spec_decode_tokens

当 running request 上存在 `request.spec_token_ids` 时，Scheduler 会计算本轮能调度多少 spec tokens：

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

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler.schedule()` 中 RUNNING 请求调度分支。

这说明：

```text
request.spec_token_ids 是 request 侧暂存的下一批 draft tokens；
scheduled_spec_decode_tokens 是本轮真正被调度出去验证的 draft tokens；
调度后 request.spec_token_ids 会清空，等待下一轮 update_draft_token_ids() 写入。
```

---

## 7. Scheduler.update_draft_token_ids()：把下一轮 draft tokens 写回请求

`EngineCore.post_step()` 取回 draft tokens 后，会调用：

```python
self.scheduler.update_draft_token_ids(draft_token_ids)
```

Scheduler 侧入口：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler.update_draft_token_ids()`。

核心逻辑：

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
            if request.spec_token_ids:
                request.spec_token_ids = []
            continue

        request.spec_token_ids = self.structured_output_manager.trim_spec_tokens(
            request, spec_token_ids
        )
```

`trim_spec_tokens()` 在 unstructured 请求上保留原长度（用 `-1` 作 scheduler 侧的占位标记），在 structured 请求上裁掉 structured padding 和 grammar 不接受的尾部。

这里有几个重点：

```text
1. finished request 的 draft tokens 会被忽略；
2. prefill chunk 不使用 draft tokens；
3. structured output 会先用 grammar 校验 draft tokens；
4. 合法 draft tokens 写入 request.spec_token_ids，供下一轮 schedule() 使用。
```

所以 Scheduler 是 spec decode 的“请求账本层”：

```text
它不生成 draft tokens，
但它决定哪些 draft tokens 能进入下一轮执行计划。
```

---

## 8. GPUModelRunner 初始化：创建 speculator 和 rejection sampler

`GPUModelRunner.__init__()` 保存 speculative 配置：

```python
self.speculative_config = vllm_config.speculative_config
self.is_last_pp_rank = get_pp_group().is_last_rank
```

位置：`vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.__init__()`。

如果开启 spec decode，并且当前是 last PP rank，就用 `init_speculator()` 构造 speculator：

```python
self.speculator = None
if self.speculative_config is not None:
    if self.is_last_pp_rank:
        self.speculator = init_speculator(
            self.vllm_config, self.device, self.req_states
        )
```

RejectionSampler 不在这里创建：它依赖 `self.sampler` 和 `model_state`，所以在 `load_model()` 里初始化：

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

### 8.1 为什么只在 last PP rank 创建

spec decode 的核心动作包括：

```text
1. 使用最终 hidden states / logits 验证 draft tokens；
2. 采样最终输出 token；
3. 基于最终采样结果提出下一轮 draft tokens。
```

这些动作只发生在 pipeline parallel 的 last rank，因此代码里有条件：

```python
if self.is_last_pp_rank:
    self.speculator = init_speculator(...)
```

非 last PP rank 只负责自己那段模型层的 forward，并在 `sample_tokens()` 里接收 last rank 广播的 sampled tokens / drafts。

### 8.2 draft 状态放在哪里

ModelRunner 不再自建 draft 缓存字段，而是分成三处：

```text
RequestState.draft_tokens：GPU 上的 [max_num_reqs, num_speculative_steps] draft ids，每轮被 proposer 覆盖；
SpeculatorConfig / DraftModelSpeculator.draft_logits：draft logits 缓存，仅 draft_sample_method="probabilistic" 时存在；
DraftTokensHandler：需要把 draft ids 递给 Scheduler（structured output 的 grammar 校验）时做 D2H 拷贝。
```

对于 greedy draft 或没有 draft 模型的 proposer，`draft_logits` 为 `None`，`RejectionSampler` 会走不需要 draft 概率的验证路径。

---

## 9. 状态同步：scheduled spec tokens 如何被计数

SchedulerOutput 到达 ModelRunner 后，`execute_model()` 先做状态同步：

```python
self.draft_tokens_handler.begin_step(scheduler_output)
self.finish_requests(scheduler_output)
self.free_states(scheduler_output)
self.add_requests(scheduler_output)
self.update_requests(scheduler_output)
```

位置：`vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.execute_model()`。

spec decode 在这里不做“把 draft ids 写进 InputBatch”的动作，只统计每个请求本轮有几个 draft：

```python
draft_tokens = scheduler_output.scheduled_spec_decode_tokens
if draft_tokens:
    num_drafts_iter = (len(draft_tokens.get(req_id, ())) for req_id in req_ids)
    num_draft_tokens_np = np.fromiter(
        num_drafts_iter, dtype=np.int32, count=num_reqs
    )
```

位置：`vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.gather_batch_req_state()`。

这一步的意义是：

```text
把 Scheduler 侧的 draft 长度写入本轮 BatchReqState，
供 prepare_inputs() 计算 logits 行数、query 长度和 attention metadata。
```

draft token ids 本身已经在上一步由 `speculator.propose()` 写进 `RequestState.draft_tokens`，worker 不需要再接收。

---

## 10. prepare_inputs：draft tokens 的最终落点

入口：`vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.prepare_inputs()`。

核心步骤是先算 logits 行数，再把 draft ids 拼进 input_ids：

```python
num_bonus_tokens = self.model_state.num_new_sampled_tokens_per_step
num_logits = num_draft_tokens_per_req + num_bonus_tokens
total_num_logits = num_reqs * num_bonus_tokens + total_num_draft_tokens
cu_num_logits_np[0] = 0
np.cumsum(num_logits, out=cu_num_logits_np[1:])
```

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

`combine_sampled_and_draft_tokens()` 定义在 `vllm/v1/worker/gpu/input_batch.py`。

字段含义：

| 字段 | 含义 |
|---|---|
| `InputBatch.num_draft_tokens` | 本轮 batch 内 draft token 总数 |
| `InputBatch.num_draft_tokens_per_req` | 每个请求本轮有几个 draft token |
| `InputBatch.cu_num_logits` | 每个请求 logits 行的前缀和（draft 数 + bonus 数） |
| `RequestState.draft_tokens` | worker 侧真实 draft token ids（`-1` 表示空槽） |
| `logits_indices` | 从 hidden_states 中取哪些行做 logits |

这说明：

```text
Spec tokens 在 worker 侧不是单独 batch，
而是拼在同一个 request row 的真实 token 后面；
每个请求占用 num_draft_tokens + 1 个 logits 行。
```

---

## 11. logits 布局：每个请求 num_draft_tokens + 1 行

`SpecDecodeMetadata` 已经不存在。当前只用三组量描述本轮 spec decode 的 logits 布局：

```text
InputBatch.num_draft_tokens_per_req：每个请求本轮验证几个 draft；
InputBatch.cu_num_logits / cu_num_logits_np：每个请求占用的 logits 行前缀和；
InputBatch.expanded_idx_mapping / expanded_local_pos：把 logits 行映射回请求和请求内位置。
```

spec decode 下，target model forward 需要两类 logits：

```text
1. target logits：用于验证每个 draft token；
2. bonus logits：当 draft tokens 都被接受时，再采一个额外 token。
```

代码上两类 logits 是同一个 tensor 的连续行：

```text
每个请求的行数 = num_draft_tokens + num_new_sampled_tokens_per_step
行内顺序 = [draft_0, draft_1, ..., draft_k, bonus]
```

`num_new_sampled_tokens_per_step` 由 `ModelState` 给出：普通自回归模型是 1；diffusion 模型是 0（只有 canvas token，没有 bonus）。

一句话：

```text
RejectionSampler 读 cu_num_logits / expanded_idx_mapping / expanded_local_pos，
就知道哪些行验证 draft、哪一行采 bonus，不再需要单独的 metadata 对象。
```

---

## 12. attention metadata：spec decode 如何影响 attention

ModelRunner 构造 attention metadata 的入口是 `prepare_attn()`：

```python
attn_metadata = self.prepare_attn(input_batch)
```

位置：`vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.prepare_attn()`；底层走 `vllm/v1/worker/gpu/attn_utils.py` 的 `build_attn_metadata()`。

当本轮带 draft tokens 时，attention metadata 需要知道：

```text
每个请求本轮 query 有多长（num_draft_tokens + num_new_sampled_tokens_per_step）；
seq_lens 的上界（num_computed_tokens + num_scheduled_tokens）；
drafter 自己需要的 attention metadata。
```

`DraftModelSpeculator` 在 `set_attn()` 里拿到 attention 层与 backend，之后 `propose()` 可以按 `can_reuse_target_attn_metadata` 复用 target forward 的 metadata，也可以自己重建：

```text
DraftModelSpeculator.set_attn()
DraftModelSpeculator._build_attn_metadata()
DraftModelSpeculator._build_drafter_attn_metadata()
```

这说明 spec decode 不只影响 sampler，也会影响模型 forward 所需的 metadata。

---

## 13. execute_model：target model 验证 draft tokens

`GPUModelRunner.execute_model()` 的 generation 路径仍然是：

```text
同步请求状态（add_requests / update_requests）
  → gather_batch_req_state()
  → prepare_inputs()
  → prepare_attn()
  → execute_model() 内的 model(**model_inputs)
  → 保存 execute_model_state
  → return None
```

关键点是：

```text
如果 SchedulerOutput 里有 scheduled_spec_decode_tokens，
prepare_inputs() 会把 RequestState.draft_tokens 拼进 input_ids / positions，
并让 logits_indices 覆盖 target / bonus 所需位置。
```

forward 后会保存：

```python
self.execute_model_state = ExecuteModelState(
    input_batch=input_batch,
    attn_metadata=attn_metadata,
    slot_mappings_by_layer=slot_mappings_by_layer,
    hidden_states=hidden_states,
    aux_hidden_states=aux_hidden_states,
    dp_sync_state=dp_sync_state,
    finished_req_ids=finished_req_ids,
    ec_connector_output=ec_connector_output,
    cudagraph_stats=cudagraph_stats,
    num_spec_tokens_to_schedule=(
        0 if skip_drafts else scheduler_output.num_spec_tokens_to_schedule
    ),
)
```

位置：`vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.execute_model()`。

注意 `num_spec_tokens_to_schedule` 在 `skip_drafts=True` 时被改写成 0，这样下一步的 proposal 直接产出 K=0。保存后返回 `None`，采样在 `sample_tokens()` 中完成。

---

## 14. sample_tokens：从 logits 到接受/拒绝结果

`GPUModelRunner.sample_tokens()` 会取出 `execute_model_state`：

```python
input_batch = self.execute_model_state.input_batch
attn_metadata = self.execute_model_state.attn_metadata
slot_mappings_by_layer = self.execute_model_state.slot_mappings_by_layer
hidden_states = self.execute_model_state.hidden_states
aux_hidden_states = self.execute_model_state.aux_hidden_states
dp_sync_state = self.execute_model_state.dp_sync_state
finished_req_ids = self.execute_model_state.finished_req_ids
ec_connector_output = self.execute_model_state.ec_connector_output
cudagraph_stats = self.execute_model_state.cudagraph_stats
num_spec_tokens = self.execute_model_state.num_spec_tokens_to_schedule
self.execute_model_state = None
```

位置：`vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.sample_tokens()`。

grammar bitmask 在 `sample()` 里应用：

```python
if grammar_output is not None and logits.shape[0] > 0:
    self.structured_outputs_worker.apply_grammar_bitmask(
        logits,
        input_batch,
        grammar_output.structured_output_request_ids,
        grammar_output.grammar_bitmask,
    )
```

然后采样：

```python
sampler_output, num_sampled, num_rejected = self.sample(
    hidden_states, input_batch, grammar_output
)
```

位置：`vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.sample()`。

### 14.1 sample() 如何切到 RejectionSampler

`sample()` 按“本轮有没有 draft”分流：

```python
elif input_batch.num_draft_tokens == 0 or self.rejection_sampler is None:
    sampler_output = self.sampler(logits, input_batch)
else:
    sampler_output = self.rejection_sampler(
        logits,
        input_batch,
        self.speculator.draft_logits,
    )
```

如果没有 draft token（或没有 rejection sampler），则走普通 sampler。

所以：

```text
RejectionSampler 不是单独从 EngineCore 调用，
而是 ModelRunner.sample() 在 spec decode 场景下替代普通 Sampler 的路径。
```

---

## 15. RejectionSampler：接受 / 拒绝的核心

`RejectionSampler` 定义在：`vllm/v1/worker/gpu/spec_decode/rejection_sampler.py`。

入口是 `__call__`：

```python
def __call__(
    self,
    logits: torch.Tensor,
    input_batch: InputBatch,
    draft_logits: DraftLogitsCache | None = None,
) -> SamplerOutput:
```

位置：`vllm/v1/worker/gpu/spec_decode/rejection_sampler.py` 的 `RejectionSampler.__call__()`。

它的核心步骤：

```text
1. 用 gather_draft_sampled() 取出被验证的 draft tokens；
2. 用 apply_sampling_params() 应用采样参数与约束；
3. 调 rejection_sample() 接受 / 拒绝 draft tokens；
4. 没有 draft 概率时退化为 greedy-draft 验证；
5. 可选计算 logprobs；
6. 返回 SamplerOutput。
```

源码对应：

```python
draft_sampled, pos = gather_draft_sampled(...)
processed_logits = self.sampler.apply_sampling_params(...)
sampled, num_sampled = rejection_sample(
    processed_logits, draft_logits, draft_sampled, cu_num_logits, pos, ...
)
num_sampled, num_rejected = get_num_sampled_and_rejected(...)
return SamplerOutput(
    sampled_token_ids=sampled,
    logprobs_tensors=logprobs_tensors,
    num_nans=num_nans,
    num_sampled=num_sampled,
    num_rejected=num_rejected,
    sampling_mask_tensors=sampling_mask_tensors,
)
```

位置：`vllm/v1/worker/gpu/spec_decode/rejection_sampler.py` 的 `RejectionSampler.__call__()` / `_verify_in_chunks()`；`rejection_sample()` 在 `vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py`，`get_num_sampled_and_rejected()` 在 `vllm/v1/worker/gpu/input_batch.py`。

### 15.1 draft_logits 可以为空吗

可以。

`DraftModelSpeculator` 只在 `draft_sample_method == "probabilistic"` 时为 draft logits 分配缓存：

```python
self.use_draft_logits = (
    self.speculative_config.draft_sample_method == "probabilistic"
)
```

greedy draft，以及 ngram / suffix 这类没有 draft 模型分布的 speculator，`draft_logits` 都是 `None`。

这说明：

```text
不同 speculator 提供的信息不一样，
RejectionSampler 需要兼容有概率和无概率两类场景。
```

### 15.2 rejection_sample_method 的四种模式

`SpeculativeConfig.rejection_sample_method` 的取值是 `Literal["standard", "synthetic", "block", "fly"]`，在 `RejectionSampler.__init__()` 里落成不同策略：

```text
standard：标准 rejection sampling；
synthetic：用 synthetic_acceptance_rates 折算成条件接受率；
block：use_block_verification=True 的整块验证；
fly：FLy 窗口（fly_window_size / fly_entropy_threshold / fly_entropy_top_k）控制延迟验证。
```

### 15.3 输出为什么是二维 token 矩阵

`SamplerOutput.sampled_token_ids` 形状是：

```text
[num_reqs, max_num_generated_tokens]
```

其中：

```text
前面若干位置是接受的 draft tokens；
如果全部接受，最后可能是 bonus token；
被拒绝或未使用的位置用 PLACEHOLDER_TOKEN_ID 填充。
```

`AsyncOutput.get_output()` 会按每个请求的 `num_sampled` 截断，只把真实生成 token 交给 Scheduler。

---

## 16. sample 后状态更新：接受 token 如何回写

采样后，ModelRunner 会更新 worker 侧状态：

```python
self.postprocess_sampled(
    input_batch.idx_mapping,
    sampler_output.sampled_token_ids,
    num_sampled,
    num_rejected,
    input_batch.query_start_loc,
)
```

位置：`vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.postprocess_sampled()`；实际状态更新在 `vllm/v1/worker/gpu/input_batch.py` 的 `post_update()`。

这一步负责：

```text
把接受的 sampled tokens 写回 RequestState；
按 num_rejected 修正 num_computed_tokens；
清掉已经被用掉的 draft_tokens 槽位；
调用 model_state.postprocess_state() 更新模型侧状态。
```

同时，`_get_num_drafted_and_verified()` 会在 drafter 覆盖 draft 之前先记下两个计数：

```python
num_drafted = (draft_tokens != -1).sum(dim=-1)
num_in_forward = input_batch.cu_num_logits.diff() - num_bonus_tokens
num_verified = torch.minimum(num_in_forward, num_drafted)
```

它们经 `AsyncOutput` 进入 `ModelRunnerOutput.num_drafted_tokens_per_req / num_verified_tokens_per_req`。

Scheduler 侧在 `update_from_output()` 中处理接受 / 拒绝：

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

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler.update_from_output()`。

它会据此：

```text
统计 num_draft_tokens / num_accepted / num_rejected（可选按请求记录 spec_decode_metrics）；
修正 request.num_computed_tokens / num_output_placeholders；
更新 request.output_token_ids。
```

---

## 17. speculator.propose()：生成下一轮 draft tokens

在 `sample_tokens()` 中，采样和状态更新之后，会进入 draft proposal：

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
...
self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens
```

位置：`vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.sample_tokens()`；接口定义在 `vllm/v1/worker/gpu/spec_decode/speculator.py` 的 `BaseSpeculator.propose()`。

这里的 `num_spec_tokens` 就是 `execute_model_state.num_spec_tokens_to_schedule`，所以 dynamic speculative decoding 的 K 是：

```text
Scheduler 决定，ModelRunner 交给 speculator 执行。
```

`skip_drafts=True` 时它被置 0，proposer 不再产出可验证的 draft；`num_spec_tokens < num_speculative_steps` 时，多出来的槽位被填 `-1`。

### 17.1 不同 speculator 的提案方式

`propose()` 由各 speculator 家族实现：

```text
NgramGPUSpeculator：在 GPU token buffer 上查 ngram 候选；
SuffixSpeculator：基于 suffix tree 匹配；
StandaloneARSpeculator：跑独立的 draft 小模型；
TargetDependentARSpeculator / EagleSpeculator / MTPSpeculator / Gemma4Speculator：消费 target hidden states；
DFlashSpeculator / DSparkSpeculator / DFlash2Speculator 等：一次 forward 并行产出所有 draft；
ExtractHiddenStatesSpeculator：只抽取 hidden states，不产生 draft token。
```

`DraftModelSpeculator` 提供公共能力（`prepare_propose()`、`sample_draft()`、`compute_draft_logits()`、`get_draft_top_tokens()`），是否缓存 draft logits 由 `draft_sample_method` 决定。

如果 speculator 提供 draft logits，会写进 `self.speculator.draft_logits`（`DraftLogitsCache`），下一轮由 `RejectionSampler` 读取；否则 rejection sampling 走 greedy-draft 验证。

---

## 18. take_draft_token_ids：从 worker 回传给 Scheduler

ModelRunner 把 draft ids 写进 `RequestState.draft_tokens`，需要交给 Scheduler 时走 `DraftTokensHandler`：

```python
def take_draft_token_ids(self) -> DraftTokenIds | None:
    return self.draft_tokens_handler.get_draft_tokens()
```

位置：`vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.take_draft_token_ids()`；实现是 `vllm/v1/worker/gpu/spec_decode/utils.py` 的 `DraftTokensHandler`。

`DraftTokensHandler.set_draft_tokens()` 的行为取决于本轮是否有 structured output 请求：

```text
没有 structured output：只记录每个请求的 draft 宽度，取回时用 [-1] * width 占位；
有 structured output：把 draft ids 异步 D2H 到 pinned buffer，供 grammar 校验使用。
```

EngineCore 不直接访问 ModelRunner，而是通过 Executor → Worker → ModelRunner，最终完成：

```text
worker-local draft cache
  → DraftTokenIds(req_ids, draft_token_ids)
  → Executor.take_draft_token_ids()
  → EngineCore.post_step()
  → Scheduler.update_draft_token_ids()
```

---

## 19. spec decode 的两个闭环

### 19.1 验证闭环

这一闭环验证上一轮 draft tokens：

```text
Scheduler.request.spec_token_ids
  → SchedulerOutput.scheduled_spec_decode_tokens
  → InputBatch.num_draft_tokens_per_req / cu_num_logits
  → RequestState.draft_tokens 拼进 input_ids
  → target model logits
  → RejectionSampler
  → ModelRunnerOutput.sampled_token_ids
  → Scheduler.update_from_output()
```

它回答的问题是：

```text
上一轮猜的 tokens，这一轮接受几个？
```

### 19.2 生成闭环

这一闭环生成下一轮 draft tokens：

```text
sampled_token_ids / hidden_states / attn_metadata
  → speculator.propose(...)
  → RequestState.draft_tokens
  → take_draft_token_ids()（需要时）
  → Scheduler.update_draft_token_ids()
  → request.spec_token_ids（占位/计数的 K）
```

它回答的问题是：

```text
下一轮要让 target model 验哪些 tokens？
```

两个闭环首尾相接，形成 spec decode 的持续加速。

---

## 20. 和普通 decode 的差异

### 普通 decode

```text
每个请求本轮通常只需要一个新 token；
ModelRunner 只需要对最后位置算 logits；
Sampler 直接采样；
Scheduler update 一个 token。
```

### Spec decode

```text
每个请求本轮可能验证多个 draft tokens；
ModelRunner 需要对 target / bonus 多个位置算 logits；
RejectionSampler 先验 draft，再决定 bonus；
Scheduler update 可能一次接受多个 token；
下一轮还要回传新的 draft tokens。
```

核心变化不是“多采几个 token”这么简单，而是：

```text
token 状态、KV slot 预留、logits indices、sampling、request 账本都要一起适配。
```

---

## 21. 和 KV cache 的关系

spec decode 会影响 KV cache，主要体现在两处。

### 21.1 Scheduler 侧预留 lookahead slots

Scheduler 调用 KVCacheManager 分配 slots 时会传入：

```python
num_lookahead_tokens=self.num_lookahead_tokens
```

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler.schedule()`，`allocate_slots()` 定义在 `vllm/v1/core/kv_cache_manager.py`。

这用于为可能验证的 draft tokens 预留 KV 空间。

### 21.2 Rejected tokens 的状态修正

如果 draft tokens 被拒绝，不能把这些 token 当成真实已生成 token。

因此 Scheduler / ModelRunner 都要修正：

```text
num_computed_tokens
output_token_ids
block table / KV cache 使用边界
RequestState.draft_tokens（下一轮被 proposer 覆盖）
num_output_placeholders
```

这也是为什么 spec decode 不是纯 sampler 层功能，它必须深入 Scheduler 的请求状态账本。

---

## 22. 和 Structured Output 的关系

structured output 会影响 spec decode 的两个阶段。

### 22.1 回写 draft tokens 前 grammar validate

在 `Scheduler.update_draft_token_ids()` 中：

```python
request.spec_token_ids = self.structured_output_manager.trim_spec_tokens(
    request, spec_token_ids
)
```

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler.update_draft_token_ids()`；裁剪逻辑在 `vllm/v1/structured_output/__init__.py` 的 `StructuredOutputManager.trim_spec_tokens()`。

这表示：

```text
不符合 grammar 的 draft tokens 不会进入下一轮 schedule。
```

### 22.2 采样前应用 grammar bitmask

在 `GPUModelRunner.sample()` 中：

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

这表示：

```text
即使 draft tokens 通过了回写校验，最终 target logits 采样仍然会受 grammar 约束。
```

---

## 23. 和 Pipeline Parallel 的关系

`GPUModelRunner` 只在 last PP rank 创建 speculator：

```python
self.is_last_pp_rank = get_pp_group().is_last_rank
self.speculator = None
if self.speculative_config is not None:
    if self.is_last_pp_rank:
        self.speculator = init_speculator(...)
```

位置：`vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.__init__()`。

原因是：

```text
非 last PP rank 没有最终 logits，
也不负责 token sampling，
因此不能完成 rejection sampling 或 draft proposal。
```

在 PP 场景中：

```text
前面 rank：执行部分模型层，返回 IntermediateTensors；
last rank：计算 logits，执行 sampler / rejection sampler / proposer；
last rank：通过 pp_handler.broadcast() 把 sampled tokens 与 drafts 广播回前面的 rank。
```

---

## 24. 和 async scheduling 的关系

在同步 scheduling 中：

```text
EngineCore.post_step()
  → take_draft_token_ids()
  → Scheduler.update_draft_token_ids()
```

在 async scheduling 中，EngineCore 注释说明：

```python
# When using async scheduling we can't get draft token ids in advance,
# so we update draft token ids in the worker process and don't
# need to update draft token ids here.
```

位置：`vllm/v1/engine/core.py` 的 `EngineCore.post_step()`。

这表示 async scheduling 下 draft token 更新路径更靠近 worker 侧，避免 EngineCore 在错误时机提前取 draft tokens。

Scheduler 侧的对应机制在 `AsyncScheduler._update_after_schedule()` 中：本轮结束后直接给请求补上占位数量，draft ids 留给 worker 填：

```python
spec_token_placeholders = [-1] * scheduler_output.num_spec_tokens_to_schedule
...
request.num_output_placeholders += (
    self.num_sampled_tokens_per_step + cur_num_spec_tokens
)
request.spec_token_ids = spec_token_placeholders
```

位置：`vllm/v1/core/sched/async_scheduler.py` 的 `AsyncScheduler._update_after_schedule()`。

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
维护 request.spec_token_ids；
根据 num_tokens_with_spec 调度 token；
为 spec decode 预留 lookahead KV slots；
构造 SchedulerOutput.scheduled_spec_decode_tokens；
处理 structured output 对 draft tokens 的校验；
根据 ModelRunnerOutput 修正 accepted / rejected token 状态。
```

### 25.3 Executor / Worker 负责

```text
Executor：转发 execute_model / sample_tokens / take_draft_token_ids；
Worker：把这些调用委托给 ModelRunner。
```

它们不理解 rejection sampling 的细节。

### 25.4 ModelRunner 负责

```text
用 init_speculator() 创建 speculator；
在 load_model() 里创建 RejectionSampler；
把 scheduled spec tokens 的长度变成 num_draft_tokens_per_req / cu_num_logits；
用 RequestState.draft_tokens 拼出 target forward 的 input_ids 与 logits 行；
执行 target model forward；
调用 RejectionSampler；
更新 worker 侧 RequestState；
调用 speculator.propose() 生成下一轮 draft tokens；
按需通过 DraftTokensHandler 回传 DraftTokenIds。
```

### 25.5 RejectionSampler 负责

```text
根据 target logits、draft token ids、draft logits 和 sampling params，
决定每个请求接受多少 draft tokens，
以及是否采 bonus token。
```

一句话边界：

```text
Scheduler 负责“哪些 draft tokens 进入本轮”，ModelRunner 负责“如何验证并生成下一轮”，RejectionSampler 负责“接受几个”。
```

---

## 26. 一个完整例子：draft model spec decode

假设请求已经完成 prefill，上一轮 speculator 给请求生成了 4 个 draft tokens。

### 第 N 轮结束后

ModelRunner：

```text
1. sample_tokens() 得到真实 sampled_token_ids；
2. speculator.propose() 调用 draft model；
3. 得到 [t1, t2, t3, t4]；
4. 写进 RequestState.draft_tokens；
5. 需要时 take_draft_token_ids() 返回 DraftTokenIds（非 structured output 场景只有宽度）。
```

EngineCore / Scheduler：

```text
1. EngineCore.post_step() 调 Executor.take_draft_token_ids()；
2. Scheduler.update_draft_token_ids()；
3. request.spec_token_ids 记下 4 个待验证槽位。
```

### 第 N+1 轮 schedule

Scheduler：

```text
1. 发现 request.spec_token_ids 非空；
2. 根据 token budget / input budget / max_model_len / KV slots 决定能调度几个；
3. 写入 SchedulerOutput.scheduled_spec_decode_tokens；
4. 清空 request.spec_token_ids。
```

### 第 N+1 轮 execute

ModelRunner：

```text
1. gather_batch_req_state() 统计出该请求有 4 个 draft；
2. prepare_inputs() 用 RequestState.draft_tokens 拼 input_ids 并算出 logits 行；
3. execute_model() 内的 model(**model_inputs) 用 target model 计算 target / bonus logits；
4. sample() 调 RejectionSampler；
5. 假设接受 t1、t2，拒绝 t3；
6. ModelRunnerOutput.sampled_token_ids 返回 [t1, t2, new_token] 或对应采样结果；
7. speculator 再生成下一批 draft tokens。
```

Scheduler update：

```text
1. update_from_output() 写入接受的 tokens；
2. 修正 rejected draft tokens 对 num_computed_tokens / KV 状态的影响；
3. 请求继续进入下一轮。
```

---

## 27. 容易混淆的点

### 27.1 spec_token_ids 是最终输出吗？

不是。

```text
spec_token_ids 只是候选 token；
只有被 target model + rejection sampler 接受后，才会成为 output_token_ids。
```

### 27.2 scheduled_spec_decode_tokens 和 RequestState.draft_tokens 是同一个东西吗？

不是。

```text
scheduled_spec_decode_tokens：本轮要验证的 draft 槽位，来自 Scheduler；
RequestState.draft_tokens：本轮执行后 speculator 生成的下一轮真实 draft ids，保存在 worker。
```

### 27.3 RejectionSampler 是否替代普通 Sampler？

在 spec decode 验证阶段，是。

```text
普通 decode：Sampler(logits, input_batch)；
spec decode：RejectionSampler(logits, input_batch, draft_logits)。
```

但 RejectionSampler 内部仍会调用普通 `Sampler` 来采 bonus token。

### 27.4 draft model 生成的 token 一定会被接受吗？

不会。

```text
draft tokens 必须经过 target logits 验证；
不符合 target 分布、sampling 约束或 grammar 的 token 会被拒绝。
```

### 27.5 spec decode 为什么需要 bonus token？

如果所有 draft tokens 都被接受，系统还可以从最后一个位置的 target logits 再采一个 token。

这让一次 target model forward 最多产出：

```text
num_draft_tokens + 1
```

个 token。

### 27.6 spec decode 是否只影响 ModelRunner？

不是。

它至少影响：

```text
Config：SpeculativeConfig / SpeculatorConfig；
Scheduler：token 调度、KV lookahead、request.spec_token_ids；
SchedulerOutput：scheduled_spec_decode_tokens / num_spec_tokens_to_schedule / skip_drafts；
InputBatch：num_draft_tokens / num_draft_tokens_per_req / cu_num_logits；
Attention metadata：query 长度与 seq_lens 上界；
Sampler：RejectionSampler；
EngineCore：take_draft_token_ids 回传闭环。
```

---

## 28. 从“回答问题”的角度总结

如果要问：

```text
Speculative Decoding 在 vLLM V1 里负责什么？
```

可以回答：

```text
Speculative Decoding 是 vLLM V1 的跨层生成加速协议。

它通过 SpeculativeConfig 选择 speculator 方法和每轮 draft token 数，再用 speculator_config.speculator_class 决定运行时对象；
Scheduler 为 draft tokens 维护 request.spec_token_ids，调度时把它们放进 SchedulerOutput.scheduled_spec_decode_tokens，并为它们预留 KV lookahead slots；
GPUModelRunner 用 scheduled_spec_decode_tokens 的长度算出每个请求的 draft 数，把 RequestState.draft_tokens 拼进 input_ids，让 target model 一次 forward 计算 target logits 和 bonus logits；
RejectionSampler 根据 target logits、draft logits、采样参数和 grammar 约束决定接受多少 draft tokens；
随后 speculator 再生成下一轮 draft tokens，通过 take_draft_token_ids() 回传给 Scheduler，形成下一轮循环。
```

职责关系可以概括为：

```text
SpeculativeConfig：决定启用什么 speculative 方法；
Scheduler：管理 draft token 的请求账本和调度；
ModelRunner：执行 target 验证和下一轮 proposal；
RejectionSampler：决定接受 / 拒绝；
EngineCore / Executor / Worker：串起跨层调用和结果回传。
```

---

## 29. 最关键流程图

```text
初始化阶段

VllmConfig.speculative_config
  → SpeculativeConfig.speculator_config（SpeculatorConfig 子类）
  → Scheduler.num_spec_tokens / num_lookahead_tokens
  → GPUModelRunner.speculator（init_speculator）
  → GPUModelRunner.rejection_sampler（load_model）
```

```text
每轮执行阶段

EngineCore.step()
  → Scheduler.schedule()
      ├─ request.spec_token_ids
      ├─ allocate_slots(num_lookahead_tokens)
      ├─ scheduled_spec_decode_tokens
      ├─ num_spec_tokens_to_schedule
      └─ skip_drafts
  → Executor.execute_model()
  → Worker.execute_model()
  → GPUModelRunner.execute_model()
      ├─ add_requests() / update_requests()
      ├─ gather_batch_req_state()
      ├─ prepare_inputs()
      │    └─ combine_sampled_and_draft_tokens / cu_num_logits
      ├─ prepare_attn()
      ├─ execute_model() 内的 model(**model_inputs)
      └─ save execute_model_state
  → GPUModelRunner.sample_tokens()
      ├─ sample()
      │    ├─ apply_grammar_bitmask()
      │    └─ RejectionSampler(...)
      ├─ postprocess_sampled()
      ├─ speculator.propose()
      └─ AsyncOutput / ModelRunnerOutput
  → Scheduler.update_from_output()
  → EngineCore.post_step()
      └─ take_draft_token_ids()
          └─ Scheduler.update_draft_token_ids()
              └─ request.spec_token_ids for next step
```

---

## 30. 最关键对象关系

```text
SpeculativeConfig / SpeculatorConfig
  spec decode 的配置入口，决定方法、draft model、K、rejection sampling 策略。

Request.spec_token_ids
  Scheduler 请求状态里暂存的下一轮 draft 槽位。

SchedulerOutput.scheduled_spec_decode_tokens
  本轮真正被调度给 worker 验证的 draft tokens（worker 只取其长度）。

RequestState.draft_tokens
  worker 侧真实的 draft token ids，proposer 每轮覆盖。

InputBatch.num_draft_tokens_per_req / cu_num_logits
  worker 侧每个请求的 draft 数与 logits 行布局。

RejectionSampler
  用 target logits 和 draft logits 决定接受 / 拒绝。

DraftTokenIds
  ModelRunner 按需回传给 Scheduler 的 draft tokens（structured output 时是真实 ids）。

ModelRunnerOutput.sampled_token_ids
  本轮最终被接受并输出给 Scheduler 的 token ids。
```

---

## 31. 最小心智模型

如果只记一条主线，可以记：

```text
Scheduler 保存 speculator 猜出来的 token 槽位，
ModelRunner 让 target model 一次性验证这些 token，
RejectionSampler 决定接受几个，
ModelRunner 再猜下一批 token，
EngineCore 把下一批 token 交回 Scheduler。
```

再压缩成一句话：

```text
Spec decode 用“猜测 + 验证 + 回写”的循环，把多 token 生成压进尽量少的 target model forward 里。
```
