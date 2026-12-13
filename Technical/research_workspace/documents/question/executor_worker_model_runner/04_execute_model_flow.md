# 04. execute_model() 如何从 EngineCore 走到模型执行？

源码位置：

- `vllm/v1/engine/core.py`
- `vllm/v1/executor/abstract.py`
- `vllm/v1/executor/uniproc_executor.py`
- `vllm/v1/executor/multiproc_executor.py`
- `vllm/v1/executor/ray_executor_v2.py`
- `vllm/v1/worker/worker_base.py`
- `vllm/v1/worker/gpu_worker.py`
- `vllm/v1/worker/gpu/model_runner.py`

本问题关注：`Scheduler.schedule()` 生成 `SchedulerOutput` 后，`EngineCore` 如何把它交给执行层；`Executor` 如何按单进程 / 多进程 / Ray 后端分发；`Worker` 如何接住请求；`GPUModelRunner.execute_model()` 如何真正完成请求状态同步、输入准备、attention metadata、forward，并在必要时把采样拆到 `sample_tokens()` 阶段。

---

## 1. 一句话回答

`execute_model()` 是 vLLM V1 中把“调度计划”变成“模型执行”的主桥梁。

主链路是：

```text
EngineCore.step()
  → Scheduler.schedule()
  → SchedulerOutput
  → Executor.execute_model(scheduler_output, non_block=True)
  → Executor.collective_rpc("execute_model")
  → WorkerWrapperBase.execute_model()
  → Worker.execute_model()          # GPUWorker
  → GPUModelRunner.execute_model()
  → kv_connector.handle_preemptions()
  → finish_requests() / free_states()
  → add_requests() / update_requests()
  → gather_batch_req_state()
  → dispatch_cg_and_sync_dp()       # batch descriptor / DP 对齐
  → prepare_inputs()                # InputBatch
  → prepare_attn()                  # block tables / slot mappings
  → model_state.preprocess_state()
  → model_state.prepare_attn()      # attention metadata
  → model_state.prepare_inputs_embeds() / model_state.prepare_inputs()
  → 模型 forward（FULL replay / PIECEWISE / eager）
  → 保存 ExecuteModelState
  → 返回 None 或 IntermediateTensors
  → sample_tokens()                 # 生成类模型在这里采样
  → ModelRunnerOutput
```

所以：

```text
SchedulerOutput 是执行计划；
Executor 是分发器；
Worker 是设备侧运行时；
ModelRunner 是真正把计划变成 forward / sampling 的地方。
```

---

## 2. 最小主链路

从 `EngineCore.step()` 看，执行阶段夹在 schedule 和 update 之间。

```text
scheduler.schedule()
  → model_executor.execute_model(scheduler_output, non_block=True)
  → scheduler.get_grammar_bitmask(scheduler_output)
  → _wait_for_output(future)        # 等待期间可继续处理输入
  → 如果 model_output is None，则 model_executor.sample_tokens(grammar_output)
  → _process_aborts_queue()
  → scheduler.update_from_output(scheduler_output, model_output)
```

对应源码：`vllm/v1/engine/core.py` 中的 `EngineCore.step()`。

关键点：

```text
1. Scheduler 先生成 SchedulerOutput；
2. Executor 先启动 execute_model（non_block=True）；
3. Scheduler 同时准备 grammar bitmask；
4. _wait_for_output 在等 Future 的同时还能处理新输入（_handle_inputs_while_waiting）；
5. 如果 execute_model 没直接返回 ModelRunnerOutput，就用 sample_tokens 补齐；
6. 在回收 Worker 输出前处理执行期间到达的 abort 请求；
7. 最后 Scheduler.update_from_output() 对账并生成 EngineCoreOutputs。
```

这个设计把一轮执行拆成三段：

```text
计划：SchedulerOutput
执行：execute_model / sample_tokens
回收：update_from_output
```

---

## 3. EngineCore 中 execute_model 的位置

入口：

```python
def step(self) -> tuple[dict[int, EngineCoreOutputs], bool]:
```

对应源码：`vllm/v1/engine/core.py` 中的 `EngineCore.step()`。

核心代码：

```python
scheduler_output = self.scheduler.schedule(self._should_throttle_prefills())
future = self.model_executor.execute_model(scheduler_output, non_block=True)
grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)
model_output = self._wait_for_output(future)
if model_output is None:
    model_output = self.model_executor.sample_tokens(grammar_output)
```

这里有几个重要细节。

### 3.1 `model_executor` 实际上就是 Executor

在 EngineCore 初始化时：

```python
self.model_executor = executor_class(vllm_config)
```

所以 `model_executor.execute_model()` 不是直接调用模型，而是调用某个具体 Executor 后端。

### 3.2 execute_model 使用 non_block=True

`EngineCore.step()` 调用：

```python
self.model_executor.execute_model(scheduler_output, non_block=True)
```

这说明 EngineCore 希望执行层可以异步启动模型执行，然后自己继续准备 grammar bitmask 等内容。

等待阶段由 `_wait_for_output(future)` 负责：它先调用 `_handle_inputs_while_waiting(future)` 在 Future 未完成时处理新输入，最后再 `future.result()`。

在 `step_with_batch_queue()` 路径中，EngineCore 用 `batch_queue` 和 `deferred_step` 串联多个 in-flight batch：如果 `scheduler_output.pending_structured_output_tokens` 为真，就把 `(scheduler_output, exec_future)` 存进 `deferred_step`，等上一批模型输出处理完再调用 `sample_tokens()`；否则立即用 `get_grammar_bitmask()` 的结果调用 `sample_tokens(non_block=True)`。

时间线可以理解为：

```text
T0: Scheduler 生成 SchedulerOutput
T1: Executor 启动 Worker 执行，返回 Future
T2: Scheduler 准备 grammar bitmask
T3: EngineCore 等 Future，同时可能处理新输入
T4: 如果需要，再调用 sample_tokens(grammar_output)
```

### 3.3 update_from_output 仍然需要原始 SchedulerOutput

执行完成后：

```python
engine_core_outputs = self.scheduler.update_from_output(
    scheduler_output, model_output
)
```

说明 `SchedulerOutput` 不只是发给 Worker 的执行计划，也是回收阶段的对账凭证。

---

## 4. Executor 抽象层如何转发 execute_model

抽象定义在 `vllm/v1/executor/abstract.py` 的 `Executor` 基类：

```python
def execute_model(
    self, scheduler_output: SchedulerOutput, non_block: bool = False
) -> ModelRunnerOutput | None | Future[ModelRunnerOutput | None]:
    output = self.collective_rpc(
        "execute_model", args=(scheduler_output,), non_block=non_block
    )
    return output[0]
```

同样的转发也适用于 `sample_tokens()`：抽象层把 `grammar_output` 作为参数广播给 worker，并取 `output[0]`。

这说明抽象层做的事非常明确：

```text
把 SchedulerOutput 作为参数，广播调用 worker.execute_model()；
把 GrammarOutput 作为参数，广播调用 worker.sample_tokens()。
```

### 4.1 输入是什么

输入是：

```text
SchedulerOutput
```

它来自 Scheduler，包含本轮 Worker 需要知道的执行计划，例如：

```text
scheduled_new_reqs
scheduled_cached_reqs
num_scheduled_tokens
total_num_scheduled_tokens
scheduled_spec_decode_tokens
scheduled_encoder_inputs
encoder_input_updates
finished_req_ids
preempted_req_ids
kv_connector_metadata
ec_connector_metadata
aux_output_connector_metadata
free_encoder_mm_hashes
new_block_ids_to_zero
kv_cache_block_copies
mamba_prefill_checkpoints
num_spec_tokens_to_schedule
skip_drafts
```

### 4.2 输出是什么

输出可能是：

```text
ModelRunnerOutput
AsyncModelRunnerOutput
Future[ModelRunnerOutput]
None
```

其中 `None` 表示：

```text
forward 已经执行或中间状态已保存，但最终 ModelRunnerOutput 还要通过 sample_tokens() 取得。
```

---

## 5. UniProcExecutor 路径

源码：`vllm/v1/executor/uniproc_executor.py`

单进程路径最直接。

### 5.1 初始化

`UniProcExecutor._init_executor()` 会：

```text
1. 创建 WorkerWrapperBase；
2. 准备 distributed_init_method / rank / local_rank；
3. init_worker；
4. init_device；
5. load_model。
```

### 5.2 execute_model

```python
def execute_model(self, scheduler_output, non_block=False):
    output = self.collective_rpc(
        "execute_model",
        args=(scheduler_output,),
        non_block=non_block,
        single_value=True,
    )
    if non_block and output.done():
        output.result()
    return output
```

与抽象层相比，多了一个 `single_value=True`，并且在非阻塞模式下如果任务已经完成就立即把异常抛出来。

### 5.3 collective_rpc

单进程里 `collective_rpc()` 本质是本地方法调用：

```python
result = run_method(self.driver_worker, method, args, kwargs)
```

如果返回 `AsyncModelRunnerOutput`，会包装成 `AsyncOutputFuture`，由 `single_value` 决定解包方式。

因此单进程链路是：

```text
EngineCore
  → UniProcExecutor.execute_model()
  → run_method(driver_worker, "execute_model")
  → WorkerWrapperBase.execute_model()
  → Worker.execute_model()
```

---

## 6. MultiprocExecutor 路径

源码：`vllm/v1/executor/multiproc_executor.py`

多进程路径的核心是：

```text
主进程 Executor 通过 MessageQueue 把命令广播给 WorkerProc，
WorkerProc 在子进程里调用 Worker，
再通过 response queue 把结果返回。
```

### 6.1 execute_model

```python
def execute_model(self, scheduler_output, non_block=False):
    return self.collective_rpc(
        "execute_model",
        args=(scheduler_output,),
        unique_reply_rank=self.output_rank,
        non_block=non_block,
        timeout=envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS,
        kv_output_aggregator=self.kv_output_aggregator,
        ec_output_aggregator=self.ec_output_aggregator,
    )
```

和抽象层相比，多进程路径多了几个关键参数。

### 6.2 `unique_reply_rank`

```text
只从某个 rank 收 ModelRunnerOutput。
```

因为在 TP / PP 场景下，通常不是所有 worker 都产生用户侧需要的输出。

`output_rank` 在初始化末尾由 `self.output_rank = self._get_output_rank()` 计算：

```text
只从最后一个 PP stage 的第一个 TP rank 返回 ModelRunnerOutput。
```

对应源码：`vllm/v1/executor/multiproc_executor.py` 中的 `MultiprocExecutor._get_output_rank()`。

### 6.3 kv / ec output aggregator

如果启用了 KV connector 或 EC connector，可能需要收集多个 worker 的 transfer 输出并聚合。

所以这时不能简单只看一个 rank，需要由 `KVOutputAggregator` / `ECOutputAggregator` 在 `unique_reply_rank` 的输出上就地聚合。

### 6.4 collective_rpc 的核心流程

```text
1. 把 call_id / method / args / kwargs / output_rank 放入 rpc_broadcast_mq；
2. 选择 response_mqs（有 output_rank 时只保留该 rank）；
3. 从 response_mq 读取 (resp_call_id, status, result)；
4. 如果失败，抛出 worker error；
5. 用 Future 支持 non_block。
```

核心发送：

```python
self.rpc_broadcast_mq.enqueue((call_id, send_method, args, kwargs, output_rank))
```

核心接收：

```python
resp_call_id, status, result = mq.dequeue(timeout=dequeue_timeout)
```

`call_id` 用于丢弃迟到的旧响应，避免超时重试后读到上一轮结果。

---

## 7. RayExecutorV2 路径

源码：`vllm/v1/executor/ray_executor_v2.py`

当前 Ray 后端是 `RayExecutorV2(MultiprocExecutor)`。

它不再单独实现 `execute_model()` / `sample_tokens()`，也不再保存 scheduler_output 或构建 Ray DAG。它复用 `MultiprocExecutor` 的 MessageQueue 广播路径：

```text
RayExecutorV2._init_executor()
  → 在 Ray placement group 的 bundle 中创建 RayWorkerProc
  → 建立 rpc_broadcast_mq / response mqs
  → 之后 execute_model / sample_tokens 走 MultiprocExecutor.collective_rpc()
```

`RayWorkerProc` 继承自 `WorkerProc`，因此在 worker 侧仍然执行同一套 `Worker.execute_model()` / `Worker.sample_tokens()`。

所以 Ray 路径的语义与多进程路径一致：

```text
execute_model() 在本轮 forward 完成后返回 None（生成模型）；
EngineCore 再用 sample_tokens() 取最终 ModelRunnerOutput。
```

---

## 8. WorkerWrapperBase 如何接住 execute_model

源码：`vllm/v1/worker/worker_base.py`

`WorkerWrapperBase` 是 Executor 和真实 Worker 之间的一层包装。

### 8.1 初始化真实 Worker

`init_worker()` 会根据 `parallel_config.worker_cls` 动态解析 Worker 类：

```python
worker_class = resolve_obj_by_qualname(parallel_config.worker_cls)
```

然后创建真实 Worker：

```python
self.worker = worker_class(**kwargs)
```

### 8.2 execute_model 包装

```python
def execute_model(self, scheduler_output):
    self._apply_mm_cache(scheduler_output)
    return self.worker.execute_model(scheduler_output)
```

这里有一个细节：

```text
多模态 receiver cache 会在进入真实 Worker 前应用到 scheduler_output.scheduled_new_reqs。
```

也就是说，WorkerWrapperBase 不只是简单转发，还会补一层多模态 cache 适配。

---

## 9. GPU Worker 如何执行 execute_model

源码：`vllm/v1/worker/gpu_worker.py`

入口：

```python
def execute_model(self, scheduler_output):
```

### 9.1 前置：等待上一次 PP send 完成

```python
if self._pp_transport is not None:
    self._pp_transport.wait_sends()
```

说明 pipeline parallel 下，上一轮异步发送的 intermediate tensors 需要先完成，避免本轮 forward 覆盖对方仍在读取的缓冲区。

### 9.2 判断本轮是否真的 forward

```python
forward_pass = scheduler_output.total_num_scheduled_tokens > 0
```

如果没有 scheduled tokens，就不会去接收上一 stage 的中间张量。

### 9.3 非 first PP rank 接收中间张量

如果是 pipeline parallel 且当前 rank 不是 first stage：

```python
intermediate_tensors = self._pp_transport.recv(get_pp_group())
```

这说明：

```text
非首个 PP stage 的输入不是 token ids，而是前一个 PP stage 发来的 IntermediateTensors。
```

### 9.4 调用 ModelRunner

```python
output = self.model_runner.execute_model(
    scheduler_output, intermediate_tensors
)
if self.model_runner.is_pooling_model and output is None:
    output = self.model_runner.pool()
```

如果返回的是：

```text
ModelRunnerOutput / AsyncModelRunnerOutput / None
```

则直接返回给 Executor。

### 9.5 如果返回 IntermediateTensors

如果 ModelRunner 返回 `IntermediateTensors`，说明当前 rank 不是最后一个 PP stage，需要发给下一个 stage：

```python
self._pp_transport.send(output.tensors, get_pp_group())
```

随后：

```text
pooling 模型 → 调用 model_runner.pool() 返回 pooling 输出；
否则 → 返回 None。
```

状态可以理解为：

```text
当前 PP stage 已完成自己的 forward，
但还不是最终输出 rank，
所以只发送中间结果并返回 None。
```

---

## 10. GPUModelRunner.execute_model 做了什么

源码：`vllm/v1/worker/gpu/model_runner.py`

入口：

```python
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

它是执行链路最核心的函数：同一个函数既服务正常调度步，也服务 CUDA graph capture / DP 空跑 / profiling 的 dummy run。

---

## 11. GPUModelRunner 第一阶段：KV 预清理与请求状态同步

### 11.1 KV transfer preemption 处理

进入函数后第一件事：

```python
self.kv_connector.handle_preemptions(scheduler_output)
```

这说明执行层也要消费 SchedulerOutput 中携带的 KV connector metadata，先把仍会读取本轮要复用页面的传输排空。

### 11.2 非 dummy run 的状态更新序列

```python
if not dummy_run:
    self.draft_tokens_handler.begin_step(scheduler_output)
    has_forward = scheduler_output.total_num_scheduled_tokens > 0
    self.update_pp_decode_requests(has_forward)
    self.finish_requests(scheduler_output)
    self.free_states(scheduler_output)
    self.add_requests(scheduler_output)
    self.update_requests(scheduler_output)
    ...
    self.block_tables.apply_staged_writes()
```

这一步的关键是：

```text
SchedulerOutput 进入 Worker 后，先更新 Worker 侧持久请求状态和 block table。
```

它会让 Worker / ModelRunner 知道：

```text
哪些请求结束了；
哪些请求重新进入（含 streaming 输入的新 chunk、被抢占后恢复的请求）；
每个请求本轮调度多少 token；
哪些 KV block 新分配 / 需要 CoW copy；
哪些 encoder / spec 状态要更新。
```

这一部分会在后续 `05_input_batch_and_state_update.md` 里展开。

### 11.3 encoder 输入更新与 aux output connector

```python
for req_id, updates in scheduler_output.encoder_input_updates.items():
    self.encoder_cache.update_encoder_inputs(req_id, updates)
```

如果启用了 aux output connector，还会在 GPU forward 之前 `begin_step(scheduler_output.aux_output_connector_metadata)`，注册本轮 step。

### 11.4 0-token / connector-only 路径

如果本轮没有调度 token：

```python
if scheduler_output.total_num_scheduled_tokens == 0:
    empty_output = self.kv_connector.no_forward(scheduler_output)
    output = self._merge_ec_connector_no_forward(scheduler_output, empty_output)
    return self.kv_connector.add_kv_checksums(output)
```

这表示：

```text
SchedulerOutput 可能存在，但本轮没有真正 forward。
```

常见原因：

```text
- 只有 finished_req_ids / connector metadata 需要处理；
- 远端 KV load / save 相关状态推进；
- DP / external launcher 的空步协调；
- 没有可执行 token。
```

所以 `execute_model()` 不等于“一定跑模型 forward”。

---

## 12. GPUModelRunner 第二阶段：把 batch 整理成执行描述

### 12.1 gather_batch_req_state

```python
batch_req_state, uniform_tok_count = self.gather_batch_req_state(
    scheduler_output, dummy_run
)
```

`gather_batch_req_state()` 把 SchedulerOutput 中按 req_id 组织的信息，转成按 **batch 行顺序**组织的 NumPy 数组：

```text
req_ids                 # sort_batch_req_ids() 决定的 batch 顺序
num_scheduled_tokens
idx_mapping_np          # batch_idx -> RequestState 槽位
prefill_len_np
num_computed_prefill_tokens_np
is_prefilling_np
has_prefill
num_draft_tokens_np
prefill_runs_as_decode_np
decode_graph_eligible
max_seq_len_np          # 仅 PP + prefill 时填充
```

同时返回 `uniform_tok_count`（由 `get_uniform_decode_token_count()` 计算），供后续判断能否走 uniform decode 图。

### 12.2 决定 batch 执行形态和 padding

```python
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
    allow_ubatching=...,
    uniform_decode=uniform_tok_count == self.decode_query_len,
    allow_skip_drafts=scheduler_output.skip_drafts,
)
```

这一步决定：

```text
- 使用 FULL / PIECEWISE / NONE 哪种 cudagraph 模式；
- batch 是否需要 padding（num_tokens / num_reqs）；
- 是否需要 microbatch / ubatch；
- DP 维度上的 token 数是否要对齐；
- 本轮是否跳过 draft proposal。
```

如果 DP 各方对齐后 `batch_desc.num_tokens == 0`，同样走 connector-only 路径直接返回。

---

## 13. GPUModelRunner 第三阶段：准备输入

### 13.1 prepare_inputs 生成 InputBatch

```python
input_batch = self.prepare_inputs(
    scheduler_output, batch_req_state, batch_desc, num_active_loras
)
```

它会把请求级状态整理成本轮的 `InputBatch`：`idx_mapping`、`query_start_loc`、`seq_lens`、`input_ids`、`positions`、`logits_indices`、spec decode 的 `cu_num_logits` 等。

细节见 `06_prepare_inputs_and_attention_metadata.md`。

### 13.2 prepare_attn 生成 block tables / slot mappings

```python
block_tables, slot_mappings = self.prepare_attn(input_batch)
```

`prepare_attn()` 内部：

```python
block_tables = self.block_tables.gather_block_tables(
    input_batch.idx_mapping,
    num_reqs_padded=input_batch.num_reqs_after_padding,
    num_computed_tokens=self.req_states.num_computed_tokens.gpu,
)
slot_mappings = self.block_tables.compute_slot_mappings(
    input_batch.idx_mapping,
    input_batch.query_start_loc,
    input_batch.positions,
    num_tokens_padded=input_batch.num_tokens_after_padding,
)
```

`slot_mapping` 是 KV Cache 写入位置的重要桥梁。

### 13.3 Mamba 前缀缓存预拷贝

```python
self.model_state.preprocess_state(
    input_batch,
    block_tables,
    self.kv_cache_config,
    self.req_states.num_computed_tokens.gpu,
)
```

这个 hook 只在真实 batch 上运行，且在 `model_state.prepare_attn()` 收集 `num_accepted_tokens` 之前，把 recurrent state 跨 block 边界迁移好。

### 13.4 LoRA 激活

```python
lora_inputs = self.lora_state.make_lora_inputs(
    input_batch.req_ids,
    input_batch.idx_mapping_np,
    input_batch.num_scheduled_tokens,
    np.diff(input_batch.cu_num_logits_np),
)
self._set_active_loras(*lora_inputs)
```

### 13.5 构建 attention metadata

```python
slot_mappings_by_layer = build_slot_mappings_by_layer(
    slot_mappings, self.kv_cache_config
)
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

`model_state.prepare_attn()` 最终调用 `vllm/v1/worker/gpu/attn_utils.py` 的 `build_attn_metadata()`，把：

```text
num_tokens
num_reqs
max_query_len
max_seq_len
slot_mappings
block_tables
seq_lens / seq_lens_cpu_upper_bound
is_prefilling
model-specific metadata
```

转成 attention backend 可理解的 per-layer metadata。

如果有 ubatch，则由 `ubatch_runner.prepare(...)` 负责按 ubatch 切分并生成 metadata。

### 13.6 预处理模型输入

```python
inputs_embeds = self.model_state.prepare_inputs_embeds(
    scheduled_encoder_inputs, input_batch, self.req_states
)
...
model_inputs = {
    "input_ids": input_ids,
    "positions": input_batch.positions,
    "inputs_embeds": inputs_embeds,
    "intermediate_tensors": None,
    **self.model_state.prepare_inputs(input_batch, self.req_states),
}
```

`model_state.prepare_inputs()` 负责模型特有输入：

```text
DefaultModelState       → M-RoPE / XD-RoPE 时返回 "positions"
EncoderDecoderModelState → 返回 "encoder_outputs"
MambaHybridModelState   → 继承 DefaultModelState 的输入准备
```

非首个 PP rank 不构造完整 token 输入，而是用 `pp_handler.prepare_intermediate_tensors()` 把收到的 `IntermediateTensors` 对齐到当前 rank。

---

## 14. GPUModelRunner 第四阶段：模型 forward

核心 forward 根据 cudagraph 模式分三条路径：

```python
if batch_desc.cg_mode == CUDAGraphMode.FULL:
    self.kv_connector.pre_forward(scheduler_output, input_batch, attn_metadata=attn_metadata)
    model_output = self.cudagraph_manager.run_fullgraph(batch_desc)
else:
    with set_forward_context(
        attn_metadata,
        self.vllm_config,
        num_tokens=input_batch.num_tokens_after_padding,
        cudagraph_runtime_mode=batch_desc.cg_mode,
        num_tokens_across_dp=...,
        batch_descriptor=batch_descriptor,
        ubatch_slices=ubatch_slices,
        slot_mapping=slot_mappings_by_layer,
        skip_compiled=skip_compiled,
        is_padding=input_batch.is_padding,
    ):
        self.kv_connector.pre_forward(scheduler_output, input_batch, attn_metadata=attn_metadata)
        ...
        model_output = self.model(**model_inputs)   # 或 run_pw_graph / ubatch_runner.run
```

这说明模型 forward 不是裸调用，而是在一个包含 attention metadata、CUDA graph、batch descriptor、slot mapping 的上下文中执行。

FULL 模式下这些信息在 capture 时固化进图，replay 时不再重新进入 `set_forward_context()`。

---

## 15. GPUModelRunner 第五阶段：forward 后处理

forward 后按 PP 角色与模型类型分流。

### 15.1 最后 PP rank：拿到 hidden states

```python
if self.use_aux_hidden_state_outputs:
    hidden_states, aux_hidden_states = model_output
else:
    hidden_states = model_output
```

### 15.2 非最后 PP rank：返回 IntermediateTensors

```python
assert isinstance(model_output, IntermediateTensors)
...
return self.pp_handler.send_positions(
    output_intermediate_tensors, model_inputs["positions"]
)[: input_batch.num_tokens]
```

这表示当前 rank 只完成中间层计算，输出要交给下一个 PP stage。

### 15.3 保存执行状态

无论哪种角色，都会先保存：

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
    num_spec_tokens_to_schedule=...,
)
```

然后：

```text
最后 PP rank  → return None
非最后 PP rank → 发送 IntermediateTensors 并 return None
```

这就是生成类模型中 `execute_model()` 经常返回 `None` 的根本原因：

```text
forward 已经完成；
但 grammar bitmask / sampling / bookkeeping / ModelRunnerOutput 构造在 sample_tokens() 中完成。
```

### 15.4 pooling 模型

pooling 模型不进入 `sample_tokens()` 的采样流程，而是由 GPU Worker 在 `execute_model()` 返回 `None` 后调用 `model_runner.pool()`：

```text
GPUWorker.execute_model()
  → if self.model_runner.is_pooling_model and output is None:
         output = self.model_runner.pool()
```

`pool()` 内部调用 `pooling_runner.pool(hidden_states, input_batch, self.req_states)`，再用 `AsyncPoolingOutput` 把结果拷回主机。

---

## 16. sample_tokens() 如何接住 execute_model 的 None

入口：

```python
def sample_tokens(self, grammar_output: GrammarOutput | None)
```

### 16.1 没有 execute_model_state 的情况

```python
if self.execute_model_state is None:
    # The prior execute_model call must have failed.
    return None
```

也就是说：正常情况下 `execute_model()` 一定已经把状态放好；如果为空，只能说明上一步异常。

### 16.2 有 execute_model_state 的情况

```python
input_batch = self.execute_model_state.input_batch
attn_metadata = self.execute_model_state.attn_metadata
slot_mappings_by_layer = self.execute_model_state.slot_mappings_by_layer
hidden_states = self.execute_model_state.hidden_states
...
self.execute_model_state = None
```

先解包并清空状态，避免同一状态被采样两次。

### 16.3 非最后 PP rank

```python
all_decode_next = self.pp_handler.receive(
    input_batch, recv_drafts=num_spec_tokens > 0
)
self.postprocess_num_computed_tokens(input_batch)
```

非最后 rank 从最后一个 rank 接收 sampled tokens / draft tokens，乐观推进 `num_computed_tokens`（若后续发生 rejection，会在下一步 `update_requests()` 里修正），然后构造只带 KV / EC connector output 的 `ModelRunnerOutput` 返回。

### 16.4 最后 PP rank：采样

```python
sampler_output, num_sampled, num_rejected = self.sample(
    hidden_states, input_batch, grammar_output
)
```

`sample()` 内部负责：

```text
1. 可选 batch-sharded sampling：按 rank 拆分请求，compute_logits_local + all_to_all_vocab_shards；
2. sample_hidden_states = hidden_states[input_batch.logits_indices]；
3. logits = self.model_state.compute_sample_logits(sample_hidden_states)；
4. apply_grammar_bitmask() 就地写 logits（structured output）；
5. 无 draft token → sampler(logits, input_batch)；
   有 draft token → rejection_sampler(logits, input_batch, speculator.draft_logits)。
```

这解释了为什么 EngineCore 要先执行 `get_grammar_bitmask()`，然后在 `execute_model()` 返回 None 时传给 `sample_tokens()`：bitmask 是在采样阶段直接写进 logits 的。

### 16.5 PP broadcast 与 prompt logprobs

```python
self.pp_handler.broadcast(
    sampler_output.sampled_token_ids, num_sampled, num_rejected, input_batch
)
```

只有最后 rank 真正采样，其余 rank 通过 broadcast 拿到同样的 sampled tokens。

随后由 `prompt_logprobs_worker` 计算 `prompt_logprobs_dict` / `prompt_token_id_logprobs_dict`。

### 16.6 构造 ModelRunnerOutput 与异步拷贝

```python
model_runner_output = ModelRunnerOutput(
    req_ids=input_batch.req_ids,
    sampled_token_ids=None,
    prompt_logprobs_dict=prompt_logprobs_dict,
    prompt_token_id_logprobs_dict=prompt_token_id_logprobs_dict,
    cudagraph_stats=cudagraph_stats,
)
```

`sampled_token_ids` 先留空，由 `AsyncOutput` 在拷贝流上异步填充并回传。`AsyncOutput` 还会携带：

```text
sampler_output
num_sampled_tokens
main_stream / copy_stream
num_drafted_tokens_per_req / num_verified_tokens_per_req
kv_connector.transfer_results_taker()
```

如果存在 speculator，KV finalize 会延后到 drafter 之后执行。

### 16.7 更新 Worker 侧状态

```python
self.postprocess_sampled(
    input_batch.idx_mapping,
    sampler_output.sampled_token_ids,
    num_sampled,
    num_rejected,
    input_batch.query_start_loc,
)
```

`postprocess_sampled()` 内部调用 `post_update()` kernel：

```text
- 把 sampled tokens 追加到 all_token_ids；
- 更新 last_sampled_tokens / total_len；
- 按 query_len - num_rejected 推进 num_computed_tokens；
- 如启用 spec decode，把本轮 draft tokens 写回 RequestState；
- 更新频率惩罚的 output_bin_counts。
```

然后调用 `model_state.postprocess_state(...)`，让 Mamba hybrid 等模型修正自身状态。

### 16.8 draft proposal

如果配置了 speculator：

```python
with self.draft_context():
    draft_tokens = self.speculator.propose(...)
self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens
```

proposal 复用本轮 `attn_metadata` / `slot_mappings_by_layer` 与采样结果，最后把本轮 draft tokens 交给 `draft_tokens_handler`，并在 PP 场景广播给非最后 rank。

---

## 17. execute_model 何时返回 None

这点非常重要。

### 17.1 生成模型的常见路径

在 GPUModelRunner 中，generation 模型 forward 后会：

```text
保存 ExecuteModelState
返回 None
等待 sample_tokens()
```

原因是采样阶段还需要 grammar bitmask、logprobs bookkeeping、spec decode draft proposal、异步 D2H copy 等处理。

### 17.2 非最后 PP stage

当前 PP stage 不是最终输出 stage：

```text
ModelRunner 返回 IntermediateTensors
Worker 异步发送到下一个 PP stage
Worker 返回 None
```

### 17.3 没有可执行 token

如果 `total_num_scheduled_tokens == 0`，或者 DP 对齐后 `batch_desc.num_tokens == 0`，ModelRunner 会直接返回：

```text
kv_connector.no_forward() 生成的（可能只含 connector 信息的）ModelRunnerOutput
```

不一定是 None。

---

## 18. execute_model 的输入输出对象

### 18.1 输入：SchedulerOutput

`SchedulerOutput` 是 Scheduler 给执行层的一轮计划。

它告诉 Worker：

```text
哪些请求是新请求；
哪些请求已经缓存；
每个请求本轮跑多少 token；
是否有 spec decode tokens；
是否有 encoder inputs / encoder input updates；
哪些请求 finished / preempted；
KV connector / EC connector / aux output connector metadata 是什么；
哪些 block 需要 zero / CoW copy；
哪些 Mamba prefill checkpoint 要挂上。
```

### 18.2 中间对象：IntermediateTensors

Pipeline parallel 场景中，中间 PP stage 之间传递的是：

```text
IntermediateTensors
```

它不是用户输出，而是模型层间的 hidden states / residual 等中间张量。

### 18.3 输出：ModelRunnerOutput

最终给 Scheduler.update_from_output() 的是：

```text
ModelRunnerOutput
```

它包含：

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
```

Scheduler 会用它和原始 `SchedulerOutput` 对账。

---

## 19. execute_model 和 Scheduler 的边界

### 19.1 Scheduler 负责

```text
- 决定哪些请求执行；
- 决定每个请求执行多少 token；
- 分配 KV block；
- 构造 SchedulerOutput；
- 根据 ModelRunnerOutput 更新请求状态；
- 释放资源并生成 EngineCoreOutputs。
```

### 19.2 execute_model 负责

```text
- 消费 SchedulerOutput；
- 更新 Worker 侧请求状态和 block table；
- 准备模型输入；
- 构造 attention metadata；
- 执行 forward；
- 计算 logits / pooling；
- 执行采样或保存采样状态；
- 生成 ModelRunnerOutput。
```

### 19.3 两者靠什么对接

```text
SchedulerOutput：Scheduler → Worker 的执行计划
ModelRunnerOutput：Worker → Scheduler 的真实结果
```

---

## 20. 容易疑惑的点

### 20.1 execute_model 是不是一定会跑 forward？

不是。

如果本轮 `total_num_scheduled_tokens == 0`，会返回 connector-only 输出。

### 20.2 execute_model 是不是一定返回 ModelRunnerOutput？

不是。

它可能返回：

```text
ModelRunnerOutput
AsyncModelRunnerOutput
IntermediateTensors
Future
None
```

不同层看到的返回值不完全一样。

### 20.3 为什么 EngineCore 要处理 model_output is None？

因为生成模型常把 forward 和 sampling 拆开：

```text
execute_model() 完成 forward 并保存 ExecuteModelState；
sample_tokens() 应用 grammar、采样并构造 ModelRunnerOutput。
```

### 20.4 为什么 SchedulerOutput 还要传回 update_from_output？

因为 Worker 只返回真实执行结果，而 Scheduler 还需要知道：

```text
这批结果对应原计划里的哪些请求、哪些 token、哪些 spec tokens、哪些 connector metadata。
```

所以 update 阶段必须同时拿：

```text
SchedulerOutput + ModelRunnerOutput
```

### 20.5 Executor 是不是执行模型的地方？

不是。

Executor 主要做分发和通信；真正模型执行在 Worker / ModelRunner。

---

## 21. 总结

`execute_model()` 主链路可以压缩成：

```text
EngineCore.step()
  → Scheduler.schedule()
  → Executor.execute_model(SchedulerOutput)
  → Worker.execute_model(SchedulerOutput)
  → ModelRunner.execute_model(SchedulerOutput)
  → 同步请求状态 / 准备输入 / 构造 attention metadata
  → model forward
  → logits / pooling / intermediate tensors
  → sample_tokens() 生成 ModelRunnerOutput
  → Scheduler.update_from_output(SchedulerOutput, ModelRunnerOutput)
```

如果只记住一句话：

```text
execute_model() 是 SchedulerOutput 进入真实模型执行层的入口；它本身不只是一次 forward，而是一段跨 EngineCore、Executor、Worker、ModelRunner 的执行协议。
```

再压缩成最小心智模型：

```text
SchedulerOutput 是计划；
Executor 负责派发；
Worker 负责设备侧运行；
ModelRunner 负责 forward / sampling；
ModelRunnerOutput 是回收凭证。
```
