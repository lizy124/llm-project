# 05. ModelRunner 如何执行 spec decode forward？

源码位置：

- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/input_batch.py`
- `vllm/v1/worker/gpu/states.py`
- `vllm/v1/worker/gpu/attn_utils.py`
- `vllm/v1/worker/gpu/model_states/`（`interface.py`、`mamba_hybrid.py`）
- `vllm/v1/worker/gpu/spec_decode/speculator.py`
- `vllm/v1/worker/gpu/spec_decode/rejection_sampler.py`
- `vllm/v1/worker/gpu/spec_decode/draft_logits.py`
- `vllm/v1/worker/gpu/spec_decode/adaptive_verification.py`
- `vllm/v1/worker/gpu/sample/sampler.py`
- `vllm/v1/core/sched/output.py`
- `vllm/forward_context.py`

本问题关注：`SchedulerOutput.scheduled_spec_decode_tokens` 到达 `GPUModelRunner` 后，ModelRunner 如何准备 input ids / positions / logits 行布局、构造 attention metadata、执行 target model forward、计算采样 logits，并把 `InputBatch`、hidden states、attention metadata 暂存在 `ExecuteModelState` 中，交给后续 `sample_tokens()` 做 rejection sampling 和下一轮 draft proposal。

---

## 0. 梳理规划

参考 `executor_worker_model_runner` 目录的文档风格，本篇按“先定角色，再走 execute_model 主链路，再拆 spec forward 的关键阶段，最后总结边界”的方式梳理 ModelRunner 侧 spec decode forward。

要回答的问题分成 12 组：

```text
1. ModelRunner 在 spec decode forward 里负责什么？
2. spec decode 在 GPUModelRunner 初始化时准备了哪些运行态？
3. ExecuteModelState 为什么是 execute_model() 和 sample_tokens() 的桥？
4. 请求状态如何把 scheduled_spec_decode_tokens 落到 worker 侧？
5. prepare_inputs() 如何把 draft tokens 变成 input_ids / positions / logits 行布局？
6. cu_num_logits / logits_indices / expanded_* 如何描述 target 和 bonus 位置？
7. decode_query_len 如何影响 cudagraph / padding 决策？
8. prepare_attn() 与 model_state.prepare_attn() 如何为 spec decode 准备 attention metadata？
9. execute_model() 如何完成 target model forward？
10. 为什么 execute_model() 返回 None，并把状态留给 sample_tokens()？
11. sample_tokens() 如何消费 forward 状态并切入 RejectionSampler？
12. PP、Mamba、KV connector、structured output、adaptive verification 在 spec forward 中有哪些交互？
```

阅读顺序建议：

```text
03_scheduler_spec_decode_flow.md
  → 04_spec_decode_metadata.md
  → 05_model_runner_spec_forward.md
  → 06_rejection_sampler_flow.md
  → 09_output_recovery_and_scheduler_update.md
```

本篇重点是 `GPUModelRunner.execute_model()` 中的 target model verification forward，不展开每一种 speculator / proposer 的内部算法；那些属于 draft proposal 专题。

---

## 1. 一句话回答

`ModelRunner` 在 spec decode forward 中负责把 Scheduler 侧的 draft 信息转换成 target model 可以一次性验证的 forward 输入和 logits 行布局。

主线是：

```text
SchedulerOutput.scheduled_spec_decode_tokens
  → GPUModelRunner.gather_batch_req_state()
  → BatchReqState.num_draft_tokens_np
  → GPUModelRunner.prepare_inputs()
  → InputBatch（cu_num_logits / logits_indices / expanded_*）
  → GPUModelRunner.prepare_attn()
  → model_state.prepare_attn()
  → set_forward_context(...)
  → model(...) / cudagraph replay
  → hidden_states
  → ExecuteModelState(input_batch, hidden_states, ...)
  → sample_tokens()
```

它负责：

```text
1. 接收 SchedulerOutput 中本轮要验证的 draft 数；
2. 更新 worker-local RequestState（num_computed_tokens、block table、token 历史）；
3. 生成本轮 target forward 的 input_ids、positions、slot mappings；
4. 计算 spec decode 需要的 logits 行布局；
5. 构造 attention metadata，支持普通 attention、Mamba/GDN、drafter 复用；
6. 执行 target model forward；
7. 只对 logits_indices 指向的 hidden states 计算采样 logits；
8. 把 input_batch、hidden states、attention metadata 暂存在 ExecuteModelState；
9. 等 sample_tokens() 使用 RejectionSampler 做接受 / 拒绝；
10. 把验证结果交给 speculator 生成下一轮 draft。
```

它不负责：

```text
1. 决定本轮验证哪些 draft tokens，这是 Scheduler 的事；
2. 直接更新 Scheduler 侧 Request.output_token_ids，这是 Scheduler.update_from_output() 的事；
3. 在 execute_model() 里完成 rejection sampling；
4. 把最终 token detokenize 成用户输出。
```

一句话压缩：

```text
ModelRunner spec forward 的核心，是把“待验证的 draft tokens”变成“一次 forward + 一组 logits 行 + 一份 InputBatch 状态”。
```

---

## 2. 整体流程图

```text
EngineCore.step()
  → Executor.execute_model(scheduler_output)
  → Worker.execute_model(scheduler_output)
  → GPUModelRunner.execute_model(scheduler_output)
      │
      ├─ draft_tokens_handler.begin_step()
      ├─ update_pp_decode_requests()
      ├─ finish_requests()
      ├─ free_states()
      ├─ add_requests()
      ├─ update_requests()
      ├─ block_tables.apply_staged_writes()
      ├─ aux_output_connector.begin_step()
      │
      ├─ gather_batch_req_state()
      │    ├─ sort_batch_req_ids()
      │    ├─ num_draft_tokens_np
      │    └─ idx_mapping_np / prefill_len_np / is_prefilling_np
      │
      ├─ dispatch_cg_and_sync_dp()
      ├─ adaptive_verification.refill_draft_budget()
      ├─ prepare_inputs()
      │    ├─ num_logits = drafts + num_bonus_tokens
      │    ├─ cu_num_logits
      │    ├─ prepare_prefill_inputs()
      │    ├─ prepare_pos_seq_lens()
      │    ├─ combine_sampled_and_draft_tokens()
      │    ├─ expand_idx_mapping()
      │    └─ InputBatch
      │
      ├─ prepare_attn()
      │    ├─ gather_block_tables()
      │    └─ compute_slot_mappings()
      ├─ model_state.preprocess_state()
      ├─ model_state.prepare_attn()
      │    ├─ CommonAttentionMetadata
      │    ├─ per-layer AttentionMetadata
      │    └─ num_accepted_tokens / num_decode_draft_tokens_cpu
      │
      ├─ model_inputs（input_ids / positions / inputs_embeds）
      ├─ set_forward_context(...)
      ├─ cudagraph_manager.run_fullgraph() / run_pw_graph() / model(...)
      ├─ hidden_states = model_output
      ├─ ExecuteModelState(...)
      └─ return None
           ↓
      GPUModelRunner.sample_tokens(grammar_output)
        ├─ sample(hidden_states, input_batch, grammar_output)
        │    ├─ hidden_states[logits_indices]
        │    ├─ model_state.compute_sample_logits()
        │    ├─ apply_grammar_bitmask()
        │    └─ RejectionSampler(...) 或 Sampler(...)
        ├─ AsyncOutput(...)
        ├─ postprocess_sampled()
        ├─ speculator.propose()
        ├─ draft_tokens_handler.set_draft_tokens()
        └─ ModelRunnerOutput
```

---

## 3. 初始化阶段：spec forward 需要哪些运行态

`GPUModelRunner.__init__()` 先取 spec 相关配置：

```python
        self.num_speculative_steps = vllm_config.num_speculative_tokens
```

`num_speculative_tokens` 来自 `VllmConfig.num_speculative_tokens` 属性：

```python
    @property
    def num_speculative_tokens(self) -> int:
        if (
            self.speculative_config is not None
            and self.speculative_config.num_speculative_tokens is not None
        ):
            return self.speculative_config.num_speculative_tokens
        if (
            self.diffusion_config is not None
            and self.diffusion_config.canvas_length is not None
        ):
            return self.diffusion_config.canvas_length
        return 0
```

`RequestState` 按这个步数分配 draft 槽位：

```python
        self.req_states = RequestState(
            max_num_reqs=self.max_num_reqs,
            max_model_len=self.max_model_len,
            max_num_batched_tokens=self.max_num_tokens,
            num_speculative_steps=self.num_speculative_steps,
            vocab_size=self.vocab_size,
            device=self.device,
            num_prefill_lookahead=num_prefill_lookahead,
            use_dense_all_token_ids=use_dense_all_token_ids,
        )
```

如果开启 spec decode 且当前是 last PP rank，会创建 speculator：

```python
        self.speculator = None
        self.use_aux_hidden_state_outputs = False
        if self.speculative_config is not None:
            if self.is_last_pp_rank:
                self.speculator = init_speculator(
                    self.vllm_config, self.device, self.req_states
                )

            self.use_aux_hidden_state_outputs = (
                self.speculative_config.uses_aux_hidden_states
            )
```

draft token 传播器（structured output 用）总是存在：

```python
        # Draft tokens propagation - for spec-dec + struct outputs.
        self.draft_tokens_handler = DraftTokensHandler(self.device)
```

`load_model()` 之后才有 `decode_query_len`，因为需要知道模型每步最多采几个 token：

```python
        self.decode_query_len = (
            self.vllm_config.num_spec_tokens_for_verification
            + self.model_state.num_new_sampled_tokens_per_step
        )
```

```python
    @property
    def num_spec_tokens_for_verification(self) -> int:
        """Draft positions reserved in the target model's state and CUDA graphs."""
        speculative_config = self.speculative_config
        if (
            speculative_config is not None
            and speculative_config.prefill_skip_draft_verification
        ):
            return 0
        return self.num_speculative_tokens
```

sampler / rejection sampler 也在 `load_model()` 中创建：

```python
            elif self.speculative_config is not None:
                self.rejection_sampler = RejectionSampler(
                    self.sampler,
                    self.speculative_config,
                    self.device,
                    watermark_key=speculative_target_watermark_key(
                        self.vllm_config.watermark_config
                    ),
                )
```

这里和 forward 直接相关的是：

```text
1. rejection_sampler：sample_tokens() 中验证 draft tokens；
2. speculator：sample_tokens() 后基于 target hidden states 生成下一轮 draft；
3. use_aux_hidden_state_outputs：EAGLE3 / DFlash / extract_hidden_states 等需要额外 hidden states；
4. num_speculative_steps：draft 槽位宽度（RequestState.draft_tokens 的列数）；
5. decode_query_len：每个请求本轮最多占用的 query 行数。
```

---

## 4. ExecuteModelState：execute_model 和 sample_tokens 的桥

`ExecuteModelState` 定义在 `vllm/v1/worker/gpu/model_runner.py`：

```python
class ExecuteModelState(NamedTuple):
    input_batch: InputBatch
    attn_metadata: dict[str, Any] | None
    slot_mappings_by_layer: dict[str, torch.Tensor] | None
    hidden_states: torch.Tensor | None
    aux_hidden_states: list[torch.Tensor] | None
    dp_sync_state: DPSyncState | None
    finished_req_ids: set[str]
    ec_connector_output: ECConnectorOutput | None
    cudagraph_stats: CUDAGraphStat | None
    num_spec_tokens_to_schedule: int
```

它的作用是：

```text
execute_model() 负责 forward；
sample_tokens() 负责 grammar bitmask / sampling / rejection sampling / drafter；
ExecuteModelState 把这两步之间必须共享的临时状态保存下来。
```

spec decode 下尤其需要保存：

```text
input_batch：logits 行布局 + positions + seq_lens + idx_mapping；
attn_metadata / slot_mappings_by_layer：drafter 复用同一轮 attention 信息；
hidden_states / aux_hidden_states：speculator 用来生成下一轮 draft；
num_spec_tokens_to_schedule：本轮实际要 propose 的 draft 数（可为 0）。
```

配对关系体现在两处。

`sample_tokens()` 开头：

```python
        if self.execute_model_state is None:
            # The prior execute_model call must have failed.
            return None
```

`GPUModelRunner._dummy_run()` 里复用同一份状态：

```python
        assert self.execute_model_state is not None
        input_batch = self.execute_model_state.input_batch
        ...
        self.execute_model_state = None
```

```text
对于 generation 路径，execute_model() 和 sample_tokens() 仍然是强配对调用：
execute_model() 写 state，sample_tokens() 读 state 后立即置 None。
```

---

## 5. 请求状态：scheduled spec tokens 如何落进 worker 状态

`execute_model()` 开头依次更新 worker 侧状态：

```python
        if not dummy_run:
            self.draft_tokens_handler.begin_step(scheduler_output)
            # Update the request states.
            has_forward = scheduler_output.total_num_scheduled_tokens > 0
            self.update_pp_decode_requests(has_forward)
            self.finish_requests(scheduler_output)
            self.free_states(scheduler_output)
            self.add_requests(scheduler_output)
            self.update_requests(scheduler_output)
            if self.encoder_cache is not None:
                for req_id, updates in scheduler_output.encoder_input_updates.items():
                    self.encoder_cache.update_encoder_inputs(req_id, updates)
            self.block_tables.apply_staged_writes()
```

含义：

```text
add_requests()：新建请求，分配 request state 槽位、block table、sampling 参数；
update_requests()：更新已有请求的 num_computed_tokens 和新 block；
block_tables.apply_staged_writes()：让本轮 slot mapping / attention metadata 看到最新 block 映射。
```

### 5.1 scheduled_spec_decode_tokens 在 worker 侧只用于“数长度”

`gather_batch_req_state()` 中：

```python
        draft_tokens = scheduler_output.scheduled_spec_decode_tokens
        ...
        num_draft_tokens_np = None
        if draft_tokens:
            num_drafts_iter = (len(draft_tokens.get(req_id, ())) for req_id in req_ids)
            num_draft_tokens_np = np.fromiter(
                num_drafts_iter, dtype=np.int32, count=num_reqs
            )
            if self.adaptive_verification is not None:
                num_toks = self.adaptive_verification.get_num_tokens(
                    num_tokens_per_req, draft_tokens
                )
```

也就是说：

```text
Scheduler 决定“本轮这个请求验证几个 draft”；
draft token id 本体来自 worker 自己的 RequestState.draft_tokens。
```

这样做的好处是 draft token 不需要每步从 Scheduler 搬到 Worker。

### 5.2 draft token id 来自 RequestState

`vllm/v1/worker/gpu/states.py` 中：

```python
        # Draft tokens.
        self.draft_tokens = torch.zeros(
            self.max_num_reqs,
            self.num_speculative_steps,
            dtype=torch.int64,
            device=device,
        )
```

新请求进来时清零：

```python
        if self.num_speculative_steps > 0:
            self.draft_tokens[req_idx].zero_()
```

### 5.3 structured output 需要 draft token 回传

只有 structured output + spec decode 时才需要把 draft token 传回 Scheduler：

```python
    def begin_step(self, scheduler_output: SchedulerOutput) -> None:
        self._spec_decode_req_ids = (
            scheduler_output.scheduled_spec_decode_tokens.keys()
            if scheduler_output.has_structured_output_spec_decode
            else None
        )
```

这就是 `DraftTokensHandler` 存在的理由，细节见第 36 节。

---

## 6. execute_model 主入口：spec forward 从这里开始

`GPUModelRunner.execute_model()` 签名：

```python
    @torch.inference_mode()
    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        intermediate_tensors: IntermediateTensors | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        is_profile: bool = False,
        context_len: int = 0,
        valid_dummy_state_slots: bool = False,
        randomize_inputs: bool = False,
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | IntermediateTensors | None:
```

### 6.1 没有 scheduled token 时直接返回

```python
            if scheduler_output.total_num_scheduled_tokens == 0:
                # No need to run the model.
                empty_output = self.kv_connector.no_forward(scheduler_output)
                output = self._merge_ec_connector_no_forward(
                    scheduler_output, empty_output
                )
                return self.kv_connector.add_kv_checksums(output)
```

### 6.2 batch 执行决策

```python
        num_reqs = len(scheduler_output.num_scheduled_tokens)
        num_toks = scheduler_output.total_num_scheduled_tokens
        max_query_len: int | None = max(scheduler_output.num_scheduled_tokens.values())
        batch_req_state, uniform_tok_count = self.gather_batch_req_state(
            scheduler_output, dummy_run
        )
        ...
        batch_desc, dp_sync_state = dispatch_cg_and_sync_dp(
            self.cudagraph_manager,
            num_reqs,
            num_toks,
            uniform_tok_count,
            self.dp_size,
            self.dp_rank,
            max_query_len=max_query_len,
            need_eager=is_profile or skip_compiled,
            num_active_loras=num_active_loras,
            parallel_config=self.parallel_config,
            allow_ubatching=(
                self.ubatch_runner is not None and not skip_attn_for_dummy_run
            ),
            uniform_decode=uniform_tok_count == self.decode_query_len,
            allow_skip_drafts=scheduler_output.skip_drafts,
        )
```

spec decode 对这里的影响：

```text
1. uniform_decode 判定用的是 decode_query_len（draft + bonus），不是 1；
2. 有 draft 的请求被排到 batch 最前面（sort_batch_req_ids），便于 uniform decode 命中；
3. skip_drafts 会传给 cudagraph 决策和后面的 num_spec_tokens_to_schedule。
```

### 6.3 adaptive verification 先重填预算

```python
            if self.adaptive_verification is not None and self.pcp_manager is None:
                num_toks = self.adaptive_verification.refill_draft_budget(
                    batch_desc,
                    dp_sync_state,
                    num_toks,
                    decode_graph_eligible=batch_req_state.decode_graph_eligible,
                )
                batch_req_state = batch_req_state._replace(num_tokens=num_toks)
```

### 6.4 真实 batch 的输入准备

```python
            input_batch = self.prepare_inputs(
                scheduler_output, batch_req_state, batch_desc, num_active_loras
            )
            block_tables, slot_mappings = self.prepare_attn(input_batch)
            # Mamba prefix-cache pre-copy: migrate recurrent state across block
            # boundaries before the forward.
            self.model_state.preprocess_state(
                input_batch,
                block_tables,
                self.kv_cache_config,
                self.req_states.num_computed_tokens.gpu,
            )

            if self.lora_config:
                # Activate LoRA adapters.
                lora_inputs = self.lora_state.make_lora_inputs(
                    input_batch.req_ids,
                    input_batch.idx_mapping_np,
                    input_batch.num_scheduled_tokens,
                    np.diff(input_batch.cu_num_logits_np),
                )
                self._set_active_loras(*lora_inputs)
```

其余分支（`dummy_run`）用 `InputBatch.make_dummy()` 构造无 draft 的假 batch，
用途是 DP 同步 / cudagraph capture / 显存 profile。

---

## 7. prepare_inputs：把 batch 状态压成本轮 target forward 输入

入口：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.prepare_inputs`。

```python
    def prepare_inputs(
        self,
        scheduler_output: SchedulerOutput,
        batch_req_state: "BatchReqState",
        batch_desc: BatchExecutionDescriptor,
        num_active_loras: int,
    ) -> InputBatch:
```

它产出一个完整的 `InputBatch`，spec decode 关心的字段：

```text
num_draft_tokens / num_draft_tokens_per_req
cu_num_logits / cu_num_logits_np
logits_indices
expanded_idx_mapping / expanded_local_pos
```

同时它还会准备：

```text
input_ids / positions
query_start_loc / seq_lens
seq_lens_cpu_upper_bound
num_computed_tokens_np
is_padding
```

这些 buffer 后续会被：

```text
target model forward
attention metadata builders
RejectionSampler / Sampler
speculator
Mamba / GDN backend
```

共同使用。

---

## 8. prepare_inputs 第一段：核对 batch 状态

`BatchReqState` 是 `gather_batch_req_state()` 的产物，按排序后的 batch 顺序保存 CPU 状态：

```python
class BatchReqState(NamedTuple):
    """CPU request state for a scheduled batch, in batch (sorted) order."""

    req_ids: list[str]
    num_scheduled_tokens: np.ndarray  # [num_reqs]
    # May be less than scheduler_output.total_num_scheduled_tokens:
    # adaptive verification trims the draft budget before running.
    num_tokens: int
    num_draft_tokens_np: np.ndarray | None  # [num_reqs], None if no drafts
    idx_mapping_np: np.ndarray  # [num_reqs]
    prefill_len_np: np.ndarray  # [num_reqs]
    num_computed_prefill_tokens_np: np.ndarray  # [num_reqs]
    is_prefilling_np: np.ndarray  # [num_reqs]
    max_seq_len_np: np.ndarray | None  # [num_reqs], None in non-pp case
    has_prefill: bool
    prefill_runs_as_decode_np: np.ndarray | None  # [num_reqs]
    decode_graph_eligible: bool
```

`prepare_inputs()` 一开始先把 `idx_mapping` 变成 GPU 张量：

```python
        req_ids = batch_req_state.req_ids
        num_scheduled_tokens_np = batch_req_state.num_scheduled_tokens
        idx_mapping_np = batch_req_state.idx_mapping_np
        idx_mapping = async_tensor_h2d(
            idx_mapping_np, device=self.device, dtype=torch.int64
        )
        num_reqs = len(req_ids)
```

spec decode 下 `idx_mapping` 就是“batch 行 → request state 槽位”，
后面 `expanded_idx_mapping` 是从它扩出来的行级版本。

---

## 9. prepare_inputs 第二段：draft 数与 logits 行布局

这一段是 spec forward 的核心。

### 9.1 没有 draft 且每步只采 1 个 token

```python
        # Get the number of draft tokens for each request.
        draft_tokens = scheduler_output.scheduled_spec_decode_tokens
        num_draft_tokens_per_req = None
        if not draft_tokens and self.model_state.num_new_sampled_tokens_per_step == 1:
            # No draft token scheduled (common case).
            total_num_draft_tokens = 0
            total_num_logits = num_reqs
            cu_num_logits_np = np.arange(num_reqs + 1, dtype=np.int32)
            cu_num_logits = torch.arange(
                num_reqs + 1, device=self.device, dtype=torch.int32
            )
            expanded_idx_mapping = idx_mapping
            expanded_local_pos = torch.zeros(
                num_reqs, dtype=torch.int32, device=self.device
            )
```

### 9.2 有 draft（或 bonus 数不为 1）

```python
        else:
            num_draft_tokens_per_req = batch_req_state.num_draft_tokens_np
            if num_draft_tokens_per_req is None:
                num_draft_tokens_per_req = np.zeros(num_reqs, dtype=np.int32)
            num_bonus_tokens = self.model_state.num_new_sampled_tokens_per_step
            total_num_draft_tokens = int(num_draft_tokens_per_req.sum())
            total_num_logits = num_reqs * num_bonus_tokens + total_num_draft_tokens
            num_logits = num_draft_tokens_per_req + num_bonus_tokens
            # combine_sampled_and_draft_tokens places a request's logits rows
            # at [query_end - num_logits, query_end). Fewer query rows than
            # that would silently select the preceding request's hidden states.
            assert (num_scheduled_tokens_np >= num_logits).all()
            cu_num_logits_np = np.empty(num_reqs + 1, dtype=np.int32)
            cu_num_logits_np[0] = 0
            np.cumsum(num_logits, out=cu_num_logits_np[1:])
            cu_num_logits = async_tensor_h2d(cu_num_logits_np, device=self.device)
```

注意断言的含义：

```text
一个带 draft 的请求，本轮至少要被调度 draft_len + num_bonus_tokens 个 token，
否则它的 logits 行会覆盖到前一个请求的 hidden states。
```

### 9.3 adaptive verification 修改 CPU 侧预算

```python
        adaptive_verification = self.adaptive_verification if draft_tokens else None
        num_scheduled_tokens_upper_bound = num_scheduled_tokens_np
        num_admitted_draft_tokens = None
        if adaptive_verification is not None:
            # num_scheduled_tokens represents the draft budget evenly distributed across
            # all verification requests, `reallocate_drafts` will unevenly assign the
            # draft budget to requests on the GPU side only.
            num_scheduled_tokens_np, cu_num_logits_np = (
                adaptive_verification.compact_batch(
                    num_draft_tokens_per_req,
                    num_scheduled_tokens_np,
                    cu_num_logits_np,
                )
            )
```

---

## 10. prepare_inputs 第三段：prefill inputs / positions / seq_lens

### 10.1 query_start_loc

```python
        num_reqs_padded = batch_desc.num_reqs or num_reqs
        query_start_loc_np = np.empty(self.max_num_reqs + 1, dtype=np.int32)
        query_start_loc_np[0] = 0
        np.cumsum(num_scheduled_tokens_np, out=query_start_loc_np[1 : num_reqs + 1])
        # Pad for full CUDA graph mode.
        query_start_loc_np[num_reqs + 1 :] = num_tokens
        query_start_loc = self.input_buffers.query_start_loc
        async_tensor_h2d(query_start_loc_np, out=query_start_loc)
```

adaptive verification 之后，GPU 上的 `cu_num_logits` / `query_start_loc` 会被重新写：

```python
        if adaptive_verification is not None:
            (
                cu_num_logits,
                query_start_loc,
                total_num_draft_tokens,
                num_admitted_draft_tokens,
            ) = adaptive_verification.reallocate_drafts(req_ids, idx_mapping)
            total_num_logits = num_reqs * num_bonus_tokens + total_num_draft_tokens
```

### 10.2 prefill 的 input ids

只有存在 prefill 行时才跑这个 kernel：

```python
        if batch_req_state.has_prefill:
            prepare_prefill_inputs(
                self.input_buffers.input_ids,
                self.req_states.next_prefill_tokens,
                idx_mapping,
                query_start_loc,
                self.req_states.all_token_ids.gpu,
                self.req_states.prefill_len.gpu,
                self.req_states.num_computed_tokens.gpu,
            )
```

### 10.3 positions 和 seq_lens

```python
        prepare_pos_seq_lens(
            idx_mapping,
            query_start_loc,
            self.req_states.num_computed_tokens.gpu,
            self.input_buffers.positions,
            self.input_buffers.seq_lens,
        )
        seq_lens = self.input_buffers.seq_lens[:num_reqs_padded]
```

kernel 中：

```python
    seq_len = num_computed_tokens + query_len
    tl.store(seq_lens_ptr + req_id, seq_len)
    ...
        pos = num_computed_tokens + block
        tl.store(pos_ptr + start + block, pos, mask=mask)
```

spec decode 下这仍然是“乐观 seq_lens”：
`num_computed_tokens` 已经把本轮 scheduled draft tokens 计入，
如果 draft 被拒绝，后面 `post_update()` 会回退。

### 10.4 CPU 侧 seq_lens 上界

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

`num_scheduled_tokens_upper_bound` 是 adaptive verification 压缩前的值，
所以这个上界对压缩后的 batch 仍然成立。

---

## 11. prepare_inputs 第四段：写 input_ids 与 logits_indices

```python
        # Some input token ids are directly read from the last sampled tokens
        # and draft tokens. Also, get the logits indices to sample tokens from.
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

kernel 里每个请求做三件事：

```python
    query_end = tl.load(query_start_loc_ptr + batch_idx + 1)
    logits_start = query_end - num_logits
    tl.store(
        logits_indices_ptr + cu_num_logits_start + block,
        logits_start + block,
        mask=block < num_logits,
    )
```

```python
    # Write the last sampled token ID to input_ids.
    last_token_id = tl.load(last_sampled_tokens_ptr + req_state_idx)
    tl.store(input_ids_ptr + logits_start, last_token_id)
```

```python
    # Write the draft tokens (if any) to input_ids.
    draft_tokens = tl.load(
        draft_tokens_ptr + req_state_idx * draft_tokens_stride + block,
        mask=mask,
    )
    tl.store(
        input_ids_ptr + query_end - num_draft_tokens + block,
        draft_tokens,
        mask=mask,
    )
```

所以本轮 `input_ids` 由三部分构成：

```text
1. prefill 区间：从 all_token_ids 拷贝；
2. 上下文行：上一轮最后采样的 token；
3. draft 行：RequestState.draft_tokens。
```

如果请求仍在 prefill（`seq_len <= prefill_len`），kernel 直接返回，不改写任何 token：

```python
    if seq_len <= prefill_len:
        # Handling prefill tokens. No sampled or draft tokens.
        return
```

---

## 12. prepare_inputs 第五段：expanded_idx_mapping / expanded_local_pos

```python
        if num_draft_tokens_per_req is not None:
            expanded_idx_mapping, expanded_local_pos = expand_idx_mapping(
                idx_mapping, total_num_logits, cu_num_logits, self.decode_query_len
            )
```

`expand_idx_mapping()` 生成两个行级张量：

```python
    req_state_idx = tl.load(idx_mapping_ptr + req_idx)
    tl.store(expanded_idx_mapping_ptr + start_idx + block, req_state_idx, mask=mask)
    tl.store(expanded_local_pos_ptr + start_idx + block, block, mask=mask)
```

含义：

```text
expanded_idx_mapping[row] = 该 logits 行所属请求的 request state 槽位
expanded_local_pos[row]  = 该行在所属请求 block 内的编号（0 起）
```

编号语义：

```text
0        ：上下文行，验证第 1 个 draft
1..K-1   ：验证第 2..K 个 draft
K        ：bonus 行
```

`decode_query_len` 作为 `BLOCK_SIZE` 的幂次上界传入，
保证一次 kernel 覆盖一个请求的所有行。

---

## 13. prepare_inputs 收尾：构造 InputBatch

```python
        input_batch = InputBatch(
            req_ids=req_ids,
            num_reqs=num_reqs,
            num_reqs_after_padding=num_reqs_padded,
            idx_mapping=idx_mapping,
            idx_mapping_np=idx_mapping_np,
            expanded_idx_mapping=expanded_idx_mapping,
            expanded_local_pos=expanded_local_pos,
            num_scheduled_tokens=num_scheduled_tokens_upper_bound,
            num_tokens=num_tokens,
            num_tokens_after_padding=num_tokens_after_padding,
            num_draft_tokens=total_num_draft_tokens,
            num_draft_tokens_per_req=num_draft_tokens_per_req,
            num_admitted_draft_tokens=num_admitted_draft_tokens,
            query_start_loc=query_start_loc,
            query_start_loc_np=query_start_loc_np,
            seq_lens=seq_lens,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            dcp_local_seq_lens=None,
            num_computed_tokens_np=num_computed_tokens_np,
            ...
            input_ids=self.input_buffers.input_ids[:num_tokens_after_padding],
            positions=self.input_buffers.positions[:num_tokens_after_padding],
            is_padding=is_padding,
            logits_indices=logits_indices,
            cu_num_logits=cu_num_logits,
            cu_num_logits_np=cu_num_logits_np,
            ...
        )
```

两个细节：

```text
num_scheduled_tokens 存的是压缩前的上界（adaptive verification 用）；
num_draft_tokens 存的是实际要验证的 draft 总数。
```

---

## 14. decode_query_len 与 batch execution 决策

`decode_query_len` 出现在多个地方，是 spec forward 的形状基准：

```python
        self.decode_query_len = (
            self.vllm_config.num_spec_tokens_for_verification
            + self.model_state.num_new_sampled_tokens_per_step
        )
```

用途：

```text
1. dispatch_cg_and_sync_dp(uniform_decode=uniform_tok_count == self.decode_query_len)；
2. expand_idx_mapping 的 BLOCK_SIZE；
3. warmup / cudagraph capture 的 query 长度集合；
4. BatchSharder 的 max_num_logits_per_req；
5. StructuredOutputsWorker 的 mask_stride。
```

cudagraph 侧：

```python
            decode_query_lens=self.vllm_config.get_decode_cudagraph_query_lens(
                self.decode_query_len
            ),
```

dummy batch 构造时也按它切分：

```python
            num_reqs = num_tokens // self.decode_query_len
            assert num_tokens % self.decode_query_len == 0
```

所以 spec decode 下 CUDA graph 里“decode 形状”是
“每请求 `num_spec_tokens_for_verification + num_bonus_tokens` 行”，
不是“每请求 1 行”。

---

## 15. logits_indices 为什么是 spec forward 的核心

普通 decode：

```text
logits_indices = 每个请求最后一个 scheduled token 的位置
```

spec decode：

```text
logits_indices = 每个请求 target verification positions + bonus position
```

举例：

```text
某请求本轮 scheduled tokens = [x, d1, d2, d3]
其中 d1/d2/d3 是 draft tokens。

需要的 logits 行：
  row(x)  → 验 d1
  row(d1) → 验 d2
  row(d2) → 验 d3
  row(d3) → 采 bonus token
```

所以一次 target model forward 后，不是对所有 hidden states 都算 logits，而是：

```python
        sample_hidden_states = hidden_states[input_batch.logits_indices]
        logits = self.model_state.compute_sample_logits(sample_hidden_states)
```

这就是 spec forward 的核心收益点之一：

```text
target model 一次 forward 覆盖多个 draft verification 位置，
但只对真正需要采样 / 验证的位置计算 logits。
```

---

## 16. LoRA：num_sampled_tokens 也要考虑 spec decode

`execute_model()` 里给 LoRA 传的是每请求的 logits 行数：

```python
            if self.lora_config:
                # Activate LoRA adapters.
                lora_inputs = self.lora_state.make_lora_inputs(
                    input_batch.req_ids,
                    input_batch.idx_mapping_np,
                    input_batch.num_scheduled_tokens,
                    np.diff(input_batch.cu_num_logits_np),
                )
                self._set_active_loras(*lora_inputs)
```

`np.diff(cu_num_logits_np)` 就是每请求的 `draft_len + num_bonus_tokens`。

spec decode 下 LoRA 的采样相关映射必须知道每个请求最多会产生多少 sampled token，
原因和普通 decode 不同：

```text
普通 decode：每请求 1 行 logits；
spec decode：每请求 draft_len + num_bonus_tokens 行 logits。
```

---

## 17. prepare_attn：block tables 与 slot mappings

`execute_model()` 中：

```python
            block_tables, slot_mappings = self.prepare_attn(input_batch)
```

```python
    def prepare_attn(
        self, input_batch: InputBatch
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        if self.pcp_manager is not None:
            return self.pcp_manager.prepare_attn(input_batch)

        # Block tables: num_kv_cache_groups x [num_reqs_padded, max_num_blocks].
        block_tables = self.block_tables.gather_block_tables(
            input_batch.idx_mapping,
            num_reqs_padded=input_batch.num_reqs_after_padding,
            num_computed_tokens=self.req_states.num_computed_tokens.gpu,
        )
        # Slot mappings: [num_kv_cache_groups, num_tokens_padded].
        # Kernel pads beyond num_tokens with PAD_SLOT_ID.
        slot_mappings = self.block_tables.compute_slot_mappings(
            input_batch.idx_mapping,
            input_batch.query_start_loc,
            input_batch.positions,
            num_tokens_padded=input_batch.num_tokens_after_padding,
        )
        return block_tables, slot_mappings
```

spec decode 下：

```text
scheduled draft tokens 和普通 tokens 一样参与 target forward，
因此也必须拥有正确的 slot mapping。
```

由于 slot mapping 是按 `positions` 算的，而 `positions` 已经包含 draft tokens，
这里不需要额外分支。

---

## 18. Mamba / hybrid：spec forward 前的 preprocess_state

在 attention metadata 构造之前：

```python
            self.model_state.preprocess_state(
                input_batch,
                block_tables,
                self.kv_cache_config,
                self.req_states.num_computed_tokens.gpu,
            )
```

注释说明了顺序要求：

```text
Mamba prefix-cache pre-copy: migrate recurrent state across block
boundaries before the forward. Runs only on real batches, and
before model_state.prepare_attn gathers num_accepted_tokens so the
boundary reset is visible to the attention metadata.
```

这和 spec decode 的关系是：

```text
spec decode 可能因为 rejected draft tokens 需要修正 num_computed_tokens；
Mamba recurrent state 对位置和 accepted token 数敏感；
所以 state 迁移和 accepted 数收集必须先于 attention metadata 构造。
```

反过来，`sample_tokens()` 结束后还有一步 `model_state.postprocess_state()`：

```python
    def postprocess_sampled(
        self,
        idx_mapping: torch.Tensor,
        sampled_tokens: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        query_start_loc: torch.Tensor | None = None,
        draft_tokens: torch.Tensor | None = None,
    ) -> None:
        ...
        self.model_state.postprocess_state(
            idx_mapping, num_sampled, self.req_states.num_computed_tokens.gpu
        )
```

---

## 19. model_state.prepare_attn：spec decode 如何注入 attention metadata

```python
            attn_metadata = self.model_state.prepare_attn(
                input_batch,
                batch_desc.cg_mode,
                block_tables,
                slot_mappings,
                attn_groups,
                self.kv_cache_config,
                for_capture=dummy_run and batch_desc.cg_mode == CUDAGraphMode.FULL,
            )
```

spec decode 下 `prepare_attn()` 需要多传两类信息给 hybrid backend：

```text
num_accepted_tokens：上一轮每个请求接受了几个 draft token；
num_decode_draft_tokens_cpu：本轮每个 decode 请求有几个 draft token。
```

普通 attention backend 只用 `CommonAttentionMetadata`，不需要这两个字段。

---

## 20. CommonAttentionMetadata 的基础字段

`prepare_attn()` 最终走 `vllm/v1/worker/gpu/attn_utils.py` 的 `build_attn_metadata()`：

```python
        attn_metadata = build_attn_metadata(
            attn_groups=self.attn_groups,
            num_reqs=num_reqs_padded,
            num_tokens=num_tokens,
            query_start_loc_gpu=...,
            query_start_loc_cpu=query_start_loc_cpu,
            max_query_len=max_query_len,
            seq_lens=...,
            dcp_local_seq_lens=...,
            max_seq_len=...,
            block_tables=block_tables,
            slot_mappings=slot_mappings,
            kv_cache_config=self.kv_cache_config,
            causal=causal,
            seq_lens_cpu_upper_bound=...,
            positions=...,
            is_prefilling=...,
        )
```

spec decode 对这些字段的影响：

| 字段 | spec decode 影响 |
|---|---|
| `query_start_loc` | 每个请求 query 区间可能包含多个 draft verification tokens |
| `seq_lens` | 使用包含 scheduled draft tokens 的乐观 seq lens |
| `max_query_len` | 可能大于普通 decode 的 1，等于 `decode_query_len` |
| `max_seq_len` | 由 `num_computed_tokens + num_scheduled_tokens` 决定 |
| `block_tables` | draft tokens 也要能定位 KV block |
| `slot_mappings` | draft tokens 也有 KV cache slot |
| `positions` | draft verification positions 也要参与 attention |
| `is_prefilling` | 区分 prefill / decode，影响 Mamba 等 backend |

---

## 21. Mamba / GDN attention metadata 的 spec 参数

`MambaHybridModelState.prepare_attn()` 中：

```python
        # During CUDAGraph capture, num_decode_draft_tokens_cpu and num_accepted_tokens
        # are created by attn_metadata_builder.build_for_cudagraph_capture, so we only
        # compute them during actual (non-capture) forward execution.
        num_accepted_tokens = None
        num_decode_draft_tokens_cpu = None
        if not for_capture and self.num_speculative_tokens > 0:
            accepted_batch = self._mamba_num_accepted_tokens_batch
            if accepted_batch is None:
                num_accepted_tokens = self.num_accepted_tokens_gpu.new_ones(num_reqs)
            else:
                num_accepted_tokens = accepted_batch[:num_reqs]
                num_accepted_tokens[input_batch.num_reqs :].fill_(1)
            num_accepted_tokens[: input_batch.num_reqs] = self.num_accepted_tokens_gpu[
                input_batch.idx_mapping
            ]
```

draft 数的判断依据是“请求状态”，不是 `num_scheduled_tokens == draft_len + 1`：

```python
            # GDN uses >= 0 to select spec-decode rows, so non-decode rows
            # need the -1 sentinel. Decode rows without drafts stay spec rows:
            # only that path applies the previous step's accepted offset.
            num_decode_draft_tokens_np = np.full(num_reqs, -1, dtype=np.int32)
            num_draft_tokens_per_req = input_batch.num_draft_tokens_per_req
            if num_draft_tokens_per_req is None:
                num_draft_tokens_per_req = np.zeros(input_batch.num_reqs, np.int32)
            # Test request state, not num_scheduled_tokens == draft_count+1:
            # adaptive rewrites num_scheduled_tokens to an even split, so that
            # equality rarely holds and would demote every verify row to decode.
            is_decode = (
                ~is_prefilling_np
                & (input_batch.num_scheduled_tokens > 0)
                & (input_batch.num_scheduled_tokens <= self.num_speculative_tokens + 1)
            )
            num_decode_draft_tokens_np[: input_batch.num_reqs] = np.where(
                is_decode, num_draft_tokens_per_req, -1
            )
            num_decode_draft_tokens_cpu = torch.from_numpy(num_decode_draft_tokens_np)
```

然后打包成 `MambaHybridAttnMetadata`：

```python
        mamba_attn_metadata = MambaHybridAttnMetadata(
            is_prefilling=is_prefilling,
            num_accepted_tokens=num_accepted_tokens,
            num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
            mamba_prefill_checkpoints=input_batch.mamba_prefill_checkpoints,
        )
```

这说明：

```text
某些 state-space / hybrid backend 不能只知道 token positions，
还需要知道上一轮接受了几个 draft tokens，
以及本轮该行有几个 draft token，才能正确更新 recurrent state。
```

---

## 22. drafter 的 attention metadata 如何复用

speculator 有两种拿 attention metadata 的方式。

### 22.1 复用 target forward 的 metadata

```python
class DraftModelSpeculator(BaseSpeculator):
    # Draft prefill runs on the target's batch, so it can reuse the target
    # forward's attention metadata. Otherwise the drafter rebuilds it.
    can_reuse_target_attn_metadata: bool = True
```

`sample_tokens()` 把 `attn_metadata` 与 `slot_mappings_by_layer` 一起传给 `propose()`：

```python
                draft_tokens = self.speculator.propose(
                    input_batch,
                    attn_metadata,
                    slot_mappings_by_layer,
                    spec_hidden_states,
                    aux_hidden_states,
                    num_sampled,
                    num_rejected,
                    ...
                )
```

### 22.2 自己重建

```python
    def _build_drafter_attn_metadata(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        cg_mode: CUDAGraphMode = CUDAGraphMode.NONE,
        for_capture: bool = False,
    ) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
        """Attention metadata and slot mappings for draft prefill on the target
        batch: the target forward's when reusable, else rebuilt on the draft
        builders from the block tables and slot mappings the target prepared.
        Must run before draft decode steps overwrite the slot mappings.
        """
        if self.can_reuse_target_attn_metadata:
            return attn_metadata, slot_mappings
```

不能复用的场景：

```python
        if vllm_config.parallel_config.use_ubatching:
            # A microbatch target forward builds only per-microbatch metadata.
            self.can_reuse_target_attn_metadata = False
```

---

## 23. 模型输入准备：input_ids / inputs_embeds / positions / intermediate_tensors

```python
        input_ids = input_batch.input_ids
        inputs_embeds = None
        ec_connector_output = None
        if self.uses_inputs_embeds and self.is_first_pp_rank:
            ...
                    inputs_embeds = self.model_state.prepare_inputs_embeds(
                        scheduled_encoder_inputs, input_batch, self.req_states
                    )
            if inputs_embeds is not None and not requires_raw_input_tokens(self.model):
                input_ids = None

        model_inputs = {
            "input_ids": input_ids,
            "positions": input_batch.positions,
            "inputs_embeds": inputs_embeds,
            "intermediate_tensors": None,
            # NOTE: Values returned by `prepare_inputs` will override the default
            # values above.
            **self.model_state.prepare_inputs(input_batch, self.req_states),
        }
```

spec decode 对这一段的唯一影响：

```text
input_ids / positions 的长度包含 draft tokens；
模型一次 forward 就覆盖了所有待验证位置。
```

非 first PP rank 还要处理 `intermediate_tensors`：

```python
        if not self.is_first_pp_rank:
            if not requires_raw_input_tokens(self.model):
                model_inputs["input_ids"] = None
            model_inputs["inputs_embeds"] = None

            assert intermediate_tensors is not None
            ...
            model_inputs["intermediate_tensors"] = (
                self.pp_handler.prepare_intermediate_tensors(...)
            )
```

---

## 24. set_forward_context：forward 时 attention metadata 如何生效

三种执行方式：

```python
        if batch_desc.cg_mode == CUDAGraphMode.FULL:
            # Use explicit cudagraph replay for FULL mode.
            self.kv_connector.pre_forward(
                scheduler_output, input_batch, attn_metadata=attn_metadata
            )
            model_output = self.cudagraph_manager.run_fullgraph(batch_desc)
        else:
            batch_descriptor = BatchDescriptor(
                num_tokens=input_batch.num_tokens_after_padding,
                num_active_loras=batch_desc.num_active_loras,
            )

            with set_forward_context(
                attn_metadata,
                self.vllm_config,
                num_tokens=input_batch.num_tokens_after_padding,
                cudagraph_runtime_mode=batch_desc.cg_mode,
                num_tokens_across_dp=dp_sync_state
                and dp_sync_state.num_tokens_across_dp,
                batch_descriptor=batch_descriptor,
                ubatch_slices=ubatch_slices,
                slot_mapping=slot_mappings_by_layer,
                skip_compiled=skip_compiled,
                is_padding=input_batch.is_padding,
            ):
                self.kv_connector.pre_forward(
                    scheduler_output, input_batch, attn_metadata=attn_metadata
                )
                if ubatch_state is not None:
                    model_output = self.ubatch_runner.run(
                        self.model, model_inputs, ubatch_state
                    )
                elif batch_desc.cg_mode == CUDAGraphMode.PIECEWISE:
                    model_output = self.cudagraph_manager.run_pw_graph(
                        self.model, model_inputs
                    )
                else:
                    # Eager (NONE): call the raw model directly.
                    model_output = self.model(**model_inputs)
```

spec decode 下 FULL graph 的形状就是 `decode_query_len` 行/请求，
所以 replay 能一次性跑完整批 draft verification。

---

## 25. KV connector：spec decode 下为什么 defer finalize

```python
        # Collect KV transfer results now; finalize saves after the drafter runs.
        defer_kv_finalize = self.speculator is not None
        model_runner_output.kv_connector_output = self.kv_connector.post_forward(
            finished_req_ids, defer_finalize=defer_kv_finalize
        )
```

```python
        if defer_kv_finalize:
            self.kv_connector.finalize_step()
```

原因：

```text
drafter 在 sample_tokens() 里还会写 KV（draft forward），
所以 KV connector 必须等 drafter 结束后才能 finalize 本步。
```

如果 speculator 之后还有需要等待的流：

```python
        if self.speculator is not None and self.kv_connector.requires_step_completion:
            # The output copy was enqueued before the drafter's KV writes.
            async_output.wait_for_stream(self.main_stream)
```

---

## 26. model forward：target model 一次验证多个位置

forward 本身和普通 decode 没有区别，区别只在输入形状：

```text
num_tokens = sum(num_scheduled_tokens)
  包含普通 token + draft tokens。

num_tokens_after_padding = max(num_tokens, batch_desc.num_tokens)
  由 cudagraph / DP 决策给出。
```

注意力侧看到的是：

```text
query_start_loc[i+1] - query_start_loc[i] = draft_len + num_bonus_tokens  （decode 行）
seq_lens[i] = num_computed_tokens + num_scheduled_tokens
```

因此 target model 一次 forward 就验证了所有 draft tokens。

---

## 27. forward 后：last PP rank 才拿到 hidden states

```python
        if self.is_last_pp_rank:
            if self.use_aux_hidden_state_outputs:
                if self.pp_handler is not None:
                    model_output = self.pp_handler.add_upstream_aux_hidden_states(
                        model_inputs["intermediate_tensors"], model_output
                    )
                assert isinstance(model_output, tuple)
                hidden_states, aux_hidden_states = model_output
            else:
                assert isinstance(model_output, torch.Tensor)
                hidden_states = model_output
                aux_hidden_states = None
            output_intermediate_tensors = None
        else:
            assert isinstance(model_output, IntermediateTensors)
            hidden_states = None
            aux_hidden_states = None
            output_intermediate_tensors = model_output
```

注意 spec decode 下 `aux_hidden_states` 尤其重要：

```text
EAGLE3 / DFlash / extract_hidden_states 需要 target 的中间层 hidden states。
```

---

## 28. compute_sample_logits 的语义

`sample_tokens()` 里：

```python
        sampler_output, num_sampled, num_rejected = self.sample(
            hidden_states, input_batch, grammar_output
        )
```

`sample()` 中：

```python
        else:
            sample_hidden_states = hidden_states[input_batch.logits_indices]
            logits = self.model_state.compute_sample_logits(sample_hidden_states)
```

`logits` 的形状：

```text
[total_num_logits, vocab_size]
total_num_logits = sum(draft_len) + num_reqs * num_bonus_tokens
```

也就是说：

```text
hidden_states：本轮所有 scheduled tokens 的 hidden states；
sample_hidden_states：只保留需要验证 / 采样的行；
logits：每行对应“用该位置预测下一个 token”。
```

---

## 29. ExecuteModelState 保存并返回 None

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

`num_spec_tokens_to_schedule` 的来源：

```python
        # Dynamic speculative decoding: optimal K chosen by scheduler.
        # Number of spec tokens to schedule for the next step.
        num_spec_tokens_to_schedule: int = 0
```

```python
    # Whether no scheduled request can use the drafts proposed after this step
    # (non-final prefill chunks, or requests sure to reach max_tokens), so the
    # drafter can skip proposing them.
    skip_drafts: bool = False
```

所以 `skip_drafts=True` 时，这一轮直接记 0，drafter 不做无用功。

last PP rank 返回 `None`：

```python
        if not self.is_last_pp_rank:
            ...
            return self.pp_handler.send_positions(
                output_intermediate_tensors, model_inputs["positions"]
            )[: input_batch.num_tokens]
        return None
```

---

## 30. sample_tokens：消费 spec forward 状态

```python
    @torch.inference_mode()
    @step_eplb_after()
    def sample_tokens(
        self, grammar_output: GrammarOutput | None
    ) -> AsyncModelRunnerOutput | ModelRunnerOutput | None:
        if self.execute_model_state is None:
            # The prior execute_model call must have failed.
            return None

        input_batch = self.execute_model_state.input_batch
        ...
        num_spec_tokens = self.execute_model_state.num_spec_tokens_to_schedule
        self.execute_model_state = None
```

非 last PP rank 走广播路径：

```python
        if not self.is_last_pp_rank:
            all_decode_next = self.pp_handler.receive(
                input_batch, recv_drafts=num_spec_tokens > 0
            )
            # Optimistically update num_computed_tokens for entire batch here.
            # Will be adjusted for rejections if necessary in update_requests.
            self.postprocess_num_computed_tokens(input_batch)
            ...
```

last PP rank 才真正采样：

```python
        assert hidden_states is not None
        draft_hidden_states = hidden_states
        if self.pcp_manager is not None:
            hidden_states, aux_hidden_states, input_batch = (
                self.pcp_manager.restore_for_sampling(hidden_states, aux_hidden_states)
            )

        sampler_output, num_sampled, num_rejected = self.sample(
            hidden_states, input_batch, grammar_output
        )
```

PP 广播采样结果：

```python
        if self.pp_handler is not None:
            # Broadcast to non-last PP ranks (handles spec decode multi-token).
            self.pp_handler.broadcast(
                sampler_output.sampled_token_ids,
                num_sampled,
                num_rejected,
                input_batch,
            )
```

---

## 31. grammar bitmask 在 sampling 前应用

`sample()` 中：

```python
        # A diffusion prefill has no logit rows even when a bitmask row
        # arrived for it.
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

spec decode 下 bitmask 的 stride 就是 `decode_query_len`：

```python
                self.structured_outputs_worker = StructuredOutputsWorker(
                    vocab_size=self.vocab_size, mask_stride=self.decode_query_len
                )
```

也就是说，grammar mask 会按行布局逐行应用，
这样每个 draft verification 行都在自己的语法约束下判定。

---

## 32. sample：从普通 sampler 切到 RejectionSampler

```python
        sampler_output: SamplerOutput | None
        if input_batch.num_reqs == 0:
            sampler_output = None
        elif input_batch.num_draft_tokens == 0 or self.rejection_sampler is None:
            assert self.sampler is not None
            sampler_output = self.sampler(logits, input_batch)
        else:
            # Rejection sampling for spec decoding.
            assert self.rejection_sampler is not None
            assert self.speculator is not None
            sampler_output = self.rejection_sampler(
                logits,
                input_batch,
                # Draft logits are needed for probabilistic rejection sampling.
                self.speculator.draft_logits,
            )
```

分支条件：

```text
input_batch.num_draft_tokens == 0
  → 普通 Sampler（每请求 1 行）

input_batch.num_draft_tokens > 0
  → RejectionSampler（每请求 draft_len + num_bonus_tokens 行）
```

---

## 33. draft logits 如何和行布局对齐

`DraftLogitsCache` 的语义：

```python
class DraftLogitsCache:
    """Pre-temperature draft logits, cached by a draft step for the next
    verification.
    ...
        # [num_rows, num_steps, vocab_size]
        self.values = torch.full(
            (num_rows, num_steps, vocab_size), fill, dtype=dtype, device=device
        )
```

三个维度分别对应：

```text
row  ：request state（或 batch-sharded 下的本 rank 行）
step ：第几个 draft
vocab：draft 词表（可能小于 target 词表）
```

rejection sampler 里读它时用的是 `expanded_local_pos` 推出来的 step：

```python
                    + draft_step * draft_logits_stride_1
```

并且注释强调它存的是 pre-temperature 值：

```python
        # draft_logits is stored pre-temperature, so apply scale first.
        draft_logit = (tl.load(...).to(tl.float32) / draft_temp)
```

贪心 draft 的 speculator 不分配这个 cache：

```python
        self.draft_logits: DraftLogitsCache | None = None
        self.use_draft_logits = (
            self.speculative_config.draft_sample_method == "probabilistic"
        )
```

---

## 34. sample 之后：postprocess 与状态更新

`sample_tokens()` 里在构造 AsyncOutput 之后：

```python
        # Postprocess results and update request states.
        # NOTE: This is intentionally done after creating the AsyncOutput,
        # ensuring that `copy_event` is recorded before calling postprocess.
        self.postprocess_sampled(
            input_batch.idx_mapping,
            sampler_output.sampled_token_ids,
            num_sampled,
            num_rejected,
            input_batch.query_start_loc,
        )
```

`post_update()` 会做四件事：

```text
1. 把 sampled tokens 追加到 all_token_ids；
2. 更新 last_sampled_tokens；
3. 更新 total_len；
4. num_computed_tokens += query_len - num_rejected。
```

spec decode 下第 4 步是关键：

```python
    computed_delta = query_len - num_rejected
```

被拒绝的 draft token 会从 `num_computed_tokens` 中扣掉，
保证下一轮 prefill / attention 的位置编号正确。

---

## 35. speculator.propose：下一轮 draft

```python
        if self.speculator is not None:
            assert self.sampler is not None
            if isinstance(self.speculator, DraftModelSpeculator):
                self.speculator.prepare_propose(
                    input_batch, num_sampled, num_rejected, self.sampler
                )
            spec_hidden_states = get_drafter_hidden_states(
                self.model, draft_hidden_states
            )
            with self.draft_context():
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
```

几个关键点：

```text
1. draft_hidden_states 用的是 target forward 的 hidden states（pcp 之前）；
2. get_drafter_hidden_states() 允许模型把 hidden states 换成 MTP 特供残差；
3. num_spec_tokens 是 Scheduler 给的动态 K，可能小于 num_speculative_steps；
4. 返回的 draft_tokens 形状是 [num_reqs, num_speculative_steps]。
```

裁剪与写入：

```python
            if num_spec_tokens < self.num_speculative_steps:
                draft_tokens[:, num_spec_tokens:] = -1
            self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens
```

`-1` 表示“这个 draft 槽位没有 token”，下一轮会被当作无效 draft 拒绝。

---

## 36. draft tokens 如何回传 Scheduler

只有 structured output + spec decode 才需要：

```python
        if self.num_speculative_steps > 0:
            # Spec-decode and diffusion LLMs both use draft tokens but the latter does
            # not have a speculator (i.e. self.speculator is None)
            draft_tokens = self.req_states.draft_tokens[input_batch.idx_mapping]
            self.draft_tokens_handler.set_draft_tokens(
                input_batch, draft_tokens[:, :num_spec_tokens]
            )
            # Drafts aren't used when none were proposed this step (e.g. skip_drafts).
            if self.pp_handler is not None and num_spec_tokens > 0:
                self.pp_handler.broadcast_drafts(draft_tokens)
```

`DraftTokensHandler.set_draft_tokens()` 有两条路径：

```python
        if not input_batch.has_structured_output_reqs:
            # No draft token validation needs to be performed by
            # the scheduler for this batch. Record draft token widths only.
            num_draft_tokens = draft_tokens.shape[1]
            for req_id in input_batch.req_ids:
                self._draft_tokens_by_req[req_id] = num_draft_tokens
            return
```

```python
        # For spec decoding + structured outputs, we must transfer the
        # draft tokens back to the scheduler for grammar validation.
        copy_event = torch.Event(blocking=True)
        ...
            draft_tokens_np = async_copy_to_np(draft_tokens)
```

Scheduler 侧通过 `take_draft_token_ids()` 取：

```python
    def take_draft_token_ids(self) -> DraftTokenIds | None:
        return self.draft_tokens_handler.get_draft_tokens()
```

所以：

```text
绝大多数情况：只传 draft 宽度，不传 token id；
structured output：异步 D2H 传 token id，供 grammar bitmask 校验。
```

---

## 37. num_spec_tokens_to_schedule / skip_drafts

这两个字段决定了“下一轮是否要 draft、draft 几个”：

```python
        skip_drafts = (
            dp_sync_state.skip_drafts
            if dp_sync_state is not None
            else scheduler_output.skip_drafts
        )
```

```python
            num_spec_tokens_to_schedule=(
                0 if skip_drafts else scheduler_output.num_spec_tokens_to_schedule
            ),
```

`sample_tokens()` 里：

```python
        num_spec_tokens = self.execute_model_state.num_spec_tokens_to_schedule
```

然后：

```python
                    num_speculative_tokens=num_spec_tokens,
```

```python
            if num_spec_tokens < self.num_speculative_steps:
                draft_tokens[:, num_spec_tokens:] = -1
```

所以：

```text
skip_drafts=True → 本轮不 propose；
num_spec_tokens=0 → propose 出 0 个 draft，全部槽位写 -1；
num_spec_tokens<K → 只保留前 num_spec_tokens 个 draft。
```

---

## 38. adaptive verification 与 acceptance estimator

adaptive verification 的职责是“按预期收益分配 draft 预算”：

```python
            num_scheduled_tokens_np, cu_num_logits_np = (
                adaptive_verification.compact_batch(
                    num_draft_tokens_per_req,
                    num_scheduled_tokens_np,
                    cu_num_logits_np,
                )
            )
```

```python
            (
                cu_num_logits,
                query_start_loc,
                total_num_draft_tokens,
                num_admitted_draft_tokens,
            ) = adaptive_verification.reallocate_drafts(req_ids, idx_mapping)
```

`reallocate_drafts()` 会用每个请求每个 draft 位置的存活概率排序，只保留收益最高的一段：

```python
            # Rank draft slots by survival probability and admit the best prefix.
            # capacities enters holding each request's valid draft count (the kernel
            # uses it to bound eligible slots) and leaves holding the admitted count.
            ...
            if draft_budget < int(scheduled_drafts.sum()):
                assign_draft_token_budget(
                    self._confidence_probs,
                    idx_mapping,
                    capacities,
                    draft_budget,
                    self._draft_survival,
                )
                # Equal totals alone do not ensure identical request boundaries.
                get_tp_group().broadcast(capacities, src=0)
```

存活概率由 drafter 侧预测、采样后回填：

```python
            if self.adaptive_verification is not None:
                self.adaptive_verification.record_confidences(
                    self.speculator.draft_token_confidence_probs, input_batch
                )
```

```python
        self.draft_token_confidence_probs = torch.empty_like(
            self.draft_tokens, dtype=torch.float32
        )
```

```python
    def _maybe_predict_acceptance(
        self, logits: torch.Tensor, idx_mapping: torch.Tensor, draft_step: torch.Tensor
    ) -> None:
        if self.acceptance_estimator is not None:
            self.acceptance_estimator.predict(
                logits,
                idx_mapping,
                draft_step,
                self.draft_token_confidence_probs,
                self.temperature,
            )
```

验证结果回灌给 estimator：

```python
    def observe_verification(
        self,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
    ) -> None:
        """Fold the target's verdict on the last drafts into the estimator.

        Must run before the next `propose`, which overwrites the per-slot
        features the verdict grades.
        """
        if self.acceptance_estimator is not None:
            self.acceptance_estimator.step(idx_mapping, num_sampled, num_rejected)
```

---

## 39. ModelRunnerOutput：spec forward 最终返回什么

```python
        model_runner_output = ModelRunnerOutput(
            req_ids=input_batch.req_ids,
            sampled_token_ids=None,
            prompt_logprobs_dict=prompt_logprobs_dict,  # type: ignore[arg-type]
            prompt_token_id_logprobs_dict=prompt_token_id_logprobs_dict,
            cudagraph_stats=cudagraph_stats,
        )
```

`sampled_token_ids` 在 `AsyncOutput.get_output()` 里按 `num_sampled` 填：

```python
        sampled_token_ids: list[list[int]] = self.sampled_token_ids.tolist()
        num_sampled_tokens: list[int] = self.num_sampled_tokens_np.tolist()
        for token_ids, num_tokens in zip(sampled_token_ids, num_sampled_tokens):
            del token_ids[num_tokens:]
        self.model_runner_output.sampled_token_ids = sampled_token_ids
```

spec 统计信息：

```python
        if self.num_drafted_tokens_per_req_np is not None:
            assert self.num_verified_tokens_per_req_np is not None
            num_drafted = self.num_drafted_tokens_per_req_np.tolist()
            num_verified = self.num_verified_tokens_per_req_np.tolist()
            self.model_runner_output.num_drafted_tokens_per_req = num_drafted
            self.model_runner_output.num_verified_tokens_per_req = num_verified
```

`ModelRunnerOutput` 定义在 `vllm/v1/outputs.py`：

```python
    sampled_token_ids: list[list[int]] = field(default_factory=list)
    ...
    num_drafted_tokens_per_req: list[int] | None = None
    ...
    num_verified_tokens_per_req: list[int] | None = None
```

其中数值来源：

```python
        num_drafted_tokens_per_req, num_verified_tokens_per_req = (
            self._get_num_drafted_and_verified(input_batch)
        )
```

```python
        num_drafted = (draft_tokens != -1).sum(dim=-1)
        num_bonus_tokens = self.model_state.num_new_sampled_tokens_per_step
        num_in_forward = input_batch.cu_num_logits.diff() - num_bonus_tokens
        num_verified = torch.minimum(num_in_forward, num_drafted)
```

---

## 40. 和 Scheduler 的边界

ModelRunner 只负责：

```text
1. 按 Scheduler 给的 draft 数布置 logits 行；
2. forward、采样、拒绝、回写 worker 侧状态；
3. 上报 num_drafted / num_verified / sampled_token_ids。
```

Scheduler 负责：

```text
1. 决定本轮每个请求验证几个 draft（scheduled_spec_decode_tokens）；
2. 统计 accepted / rejected；
3. 回退 num_computed_tokens；
4. 把最终 token 写入 Request.output_token_ids。
```

```python
                num_accepted = max(len(generated_token_ids) - num_sampled, 0)
                num_rejected = len(scheduled_spec_token_ids) - num_accepted
```

---

## 41. 和 RejectionSampler 的边界

ModelRunner 提供：

```text
logits（[total_num_logits, vocab]）
input_batch（行布局 + input_ids + positions）
speculator.draft_logits（可选）
```

RejectionSampler 返回：

```text
sampled_token_ids：[num_reqs, num_speculative_steps + 1]
num_sampled / num_rejected：[num_reqs]
logprobs_tensors
```

ModelRunner 不再参与“接受 / 拒绝”的具体判断，只消费这三个结果。

---

## 42. 和 attention backend 的边界

ModelRunner 只提供：

```text
CommonAttentionMetadata 所需的基础张量
+ MambaHybridAttnMetadata 里的 num_accepted_tokens / num_decode_draft_tokens_cpu
```

backend 自己决定如何使用：

```text
GDN：用 num_decode_draft_tokens_cpu >= 0 选 spec decode 行；
Mamba2：用 num_accepted_tokens 决定 recurrent state 的回退偏移。
```

spec decode 的 logits 行布局不会直接传给 attention backend。

---

## 43. 一个完整例子：单请求 3 个 draft tokens

假设：

```text
num_scheduled_tokens = 4        # [x, d1, d2, d3]
num_draft_tokens_per_req = [3]
num_bonus_tokens = 1
num_computed_tokens = 100
```

### 43.1 布局

```text
num_logits = 3 + 1 = 4
cu_num_logits = [0, 4]
query_start_loc = [0, 4]
logits_indices = [0, 1, 2, 3]
expanded_local_pos = [0, 1, 2, 3]
```

### 43.2 input_ids

```text
input_ids[0] = last_sampled_token
input_ids[1] = d1
input_ids[2] = d2
input_ids[3] = d3
positions = [100, 101, 102, 103]
```

### 43.3 验证语义

```text
row 0（pos 100）→ 验证 d1
row 1（pos 101）→ 验证 d2
row 2（pos 102）→ 验证 d3
row 3（pos 103）→ bonus
```

### 43.4 三种结果

```text
全接受：   sampled = [d1, d2, d3, bonus]，num_sampled = 4，num_rejected = 0
第二个拒： sampled = [d1, recovered, ...]，num_sampled = 2，num_rejected = 2
第一个拒： sampled = [recovered, ...]，num_sampled = 1，num_rejected = 3
```

### 43.5 后续状态

```text
num_computed_tokens += query_len - num_rejected
                    = 4 - num_rejected
```

被拒绝的 draft 位置不会被推进，所以下一轮 prefill / attention 的 position 是连续的。

---

## 44. 容易混淆的点

### 44.1 `_update_states()` 还存在吗？

不存在。

请求状态更新被拆成 `finish_requests()` / `add_requests()` / `update_requests()`，
batch 侧状态由 `gather_batch_req_state()` 汇总成 `BatchReqState`。

### 44.2 `scheduled_spec_decode_tokens` 的 token id 会被写进 input_ids 吗？

不会。

`input_ids` 里的 draft token 来自 `RequestState.draft_tokens`，
Scheduler 的 list 只用来确定“本轮验证几个”。

### 44.3 spec forward 会单独跑一个 draft model 吗？

不会。

target model 一次 forward 覆盖所有 draft 位置；
draft model（若有）在 `sample_tokens()` 之后的 `speculator.propose()` 里跑。

### 44.4 `sample_hidden_states` 和 `draft_hidden_states` 是一回事吗？

不是。

```text
sample_hidden_states = hidden_states[logits_indices]   只含采样行；
draft_hidden_states  = hidden_states                   全量，给 speculator 用。
```

代码里在 PCP 还原之前就先存了一份：

```python
        draft_hidden_states = hidden_states
```

### 44.5 execute_model 会返回采样结果吗？

不会。

generation 路径下 `execute_model()` 返回 `None`，
采样结果在 `sample_tokens()` 返回的 `AsyncModelRunnerOutput` 里。

### 44.6 num_accepted_tokens 和 num_sampled 是一回事吗？

不是。

```text
num_sampled：本轮输出的 token 数（accepted + 1）；
num_accepted_tokens：hybrid backend 用的“上一轮接受了几个”，
                     由 ModelState 自己维护。
```

---

## 45. 从“回答问题”的角度总结

```text
Q: Scheduler 给了 draft 数之后，ModelRunner 做了什么？
A: 把 draft 数变成 logits 行布局，把 draft token 写进 input_ids，
   一次 forward 得到所有验证行的 hidden states，再交给 sample_tokens() 采样。

Q: 为什么一次 forward 就能验证多个 draft？
A: query 里就包含了 draft tokens，attention 的 query_start_loc / seq_lens
   把它们当作连续的 decode 行处理。

Q: 为什么还要单独算 logits？
A: 只有最后 draft_len + num_bonus_tokens 行的 hidden states 需要出 logits，
   用 logits_indices 选中这些行，省掉不必要的 vocab 投影。

Q: 采样阶段怎么知道哪一行是 bonus？
A: 靠 expanded_local_pos：一个请求 block 的最后一行就是 bonus 行。
```

---

## 46. 最关键流程图

```text
scheduled_spec_decode_tokens（长度）
  → gather_batch_req_state()
      sort_batch_req_ids
      num_draft_tokens_np
  → prepare_inputs()
      num_logits = drafts + bonus
      cu_num_logits
      prepare_prefill_inputs
      prepare_pos_seq_lens
      combine_sampled_and_draft_tokens
          input_ids: [last_sampled, d1..dK]
          logits_indices: [query_end - num_logits, query_end)
      expand_idx_mapping
          expanded_idx_mapping / expanded_local_pos
  → prepare_attn()
      block_tables / slot_mappings
  → model_state.preprocess_state()
  → model_state.prepare_attn()
      CommonAttentionMetadata
      num_accepted_tokens / num_decode_draft_tokens_cpu
  → model(...)
  → hidden_states
  → ExecuteModelState
  → sample_tokens()
      hidden_states[logits_indices]
      compute_sample_logits
      RejectionSampler / Sampler
      post_update
      speculator.propose
```

---

## 47. 最关键对象关系

```text
BatchReqState
  ├─ req_ids / num_scheduled_tokens        ← scheduler_output
  ├─ num_draft_tokens_np                   ← len(scheduled_spec_decode_tokens)
  └─ idx_mapping_np / prefill_len_np       ← RequestState

InputBatch
  ├─ idx_mapping / expanded_idx_mapping
  ├─ expanded_local_pos
  ├─ cu_num_logits / cu_num_logits_np
  ├─ logits_indices
  ├─ input_ids / positions / seq_lens
  ├─ num_draft_tokens / num_draft_tokens_per_req
  └─ query_start_loc / cu_num_logits

ExecuteModelState
  ├─ input_batch
  ├─ attn_metadata / slot_mappings_by_layer
  ├─ hidden_states / aux_hidden_states
  └─ num_spec_tokens_to_schedule

RequestState
  ├─ num_computed_tokens / prefill_len
  ├─ last_sampled_tokens
  ├─ all_token_ids
  └─ draft_tokens
```

---

## 48. 最小心智模型

如果只记三句话：

```text
1. Scheduler 只告诉 ModelRunner“每个请求验证几个 draft”，
   draft token id 是 ModelRunner 自己上一轮存下来的。

2. 一次 target forward 就能验证所有 draft，
   因为 draft tokens 已经写进本轮 input_ids，
   query_start_loc / seq_lens 把它们当连续 decode 行。

3. execute_model() 只负责 forward 和暂存状态，
   采样、拒绝、bonus、下一轮 draft 都在 sample_tokens() 里完成。
```
