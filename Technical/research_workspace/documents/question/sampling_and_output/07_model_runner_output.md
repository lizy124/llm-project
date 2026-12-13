# 07. ModelRunnerOutput 是什么？

源码位置：

- `vllm/v1/outputs.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/sample/output.py`
- `vllm/v1/worker/gpu/async_utils.py`
- `vllm/v1/worker/gpu_worker.py`
- `vllm/v1/executor/uniproc_executor.py`
- `vllm/v1/executor/multiproc_executor.py`
- `vllm/v1/core/sched/scheduler.py`
- `vllm/v1/engine/core.py`
- `vllm/v1/engine/__init__.py`
- `vllm/v1/engine/output_processor.py`
- `vllm/v1/engine/logprobs.py`

本问题关注：ModelRunner 执行完 forward / pooling / sampling 后，返回给 Scheduler 的 `ModelRunnerOutput` 包含哪些字段；它如何从 GPU tensor 转成跨进程可传输对象；它和 `SamplerOutput`、`AsyncModelRunnerOutput` 及最终 `RequestOutput` 分别是什么关系。

---

## 1. 一句话回答

`ModelRunnerOutput` 是 worker / ModelRunner 返回 Scheduler 的“执行层结果”，不是用户最终看到的输出。

```text
ModelRunnerOutput 解决：
  这一轮模型执行在 worker 侧产生了什么内部结果？

EngineCoreOutput 解决：
  Scheduler 更新请求状态后，每个请求本轮应该向前端报告什么？

RequestOutput 解决：
  用户最终应该看到什么文本 / token / logprobs / finished 状态？
```

最小链路是：

```text
GPUModelRunner.execute_model()
  → forward
  → 保存 ExecuteModelState
  → generation 在 last PP rank 返回 None
  → 非 last PP rank 返回 IntermediateTensors

GPUModelRunner.sample_tokens()
  → sample() 得到 SamplerOutput
  → prompt logprobs / aux output / draft、verified 计数
  → ModelRunnerOutput 初稿
  → AsyncOutput（AsyncModelRunnerOutput）

Executor
  → 调用 get_output() 得到 ModelRunnerOutput

Scheduler.update_from_output()
  → EngineCoreOutput / EngineCoreOutputs

OutputProcessor.process_outputs()
  → RequestOutput / PoolingRequestOutput
```

一句话记忆：

```text
ModelRunnerOutput 是“worker 给 Scheduler 的账单”，RequestOutput 才是“API 给用户的结果”。
```

---

## 2. ModelRunnerOutput 的定义

`ModelRunnerOutput` 定义在 `vllm/v1/outputs.py`，是一个 `dataclass(slots=True)`。

源码注释说得很直接：

```text
ModelRunnerOutput is serialized and sent to the scheduler process.
This is expensive for torch.Tensor so prefer to use list instead.
```

这说明它有两个特点：

```text
1. 它是跨 worker / scheduler 边界传输的对象；
2. 它尽量避免直接携带大 torch.Tensor。
```

字段可以分成以下几类：

```text
请求标识字段：
  req_ids

生成 token 字段：
  sampled_token_ids
  logprobs
  prompt_logprobs_dict
  prompt_token_id_logprobs_dict

spec decode 计数字段：
  num_drafted_tokens_per_req
  num_verified_tokens_per_req

pooling 字段：
  pooler_output

connector / aux 字段：
  kv_connector_output
  ec_connector_output
  aux_output_connector_output
  aux_dropped_objects

执行诊断字段：
  num_nans_in_logits
  cudagraph_stats
  iteration_records

sampling 诊断字段：
  sampling_masks
```

当前 `ModelRunnerOutput` 不再包含 `req_id_to_index`，也不包含 `routed_experts`；请求到 batch 位置的映射由 Scheduler 用 `req_ids` 现算，routed experts 改由 aux output connector 在 Scheduler 侧取出。

---

## 3. 字段逐个解释

### 3.1 req_ids

```text
req_ids: list[str]
```

表示本次 worker 输出对应的请求列表，顺序来自当前 batch 的 `input_batch.req_ids`。

`sample_tokens()` 构造初稿时直接使用：

```text
ModelRunnerOutput(
    req_ids=input_batch.req_ids,
    sampled_token_ids=None,
    ...
)
```

`Scheduler.update_from_output()` 会用它建立映射：

```text
req_indices = {
    req_id: i for i, req_id in enumerate(model_runner_output.req_ids)
}
```

因此请求顺序一致性由 `req_ids` 本身保证，不再额外传输 `req_id_to_index`。

### 3.2 sampled_token_ids

```text
sampled_token_ids: list[list[int]]
```

语义是：

```text
每个请求在当前 step 中新生成 / 接受的 token ids。
```

异步路径中，`sample_tokens()` 先把该字段置为 `None`，由 `AsyncOutput.get_output()` 回填。`update_from_output()` 读取时会容错：

```text
generated_token_ids = sampled_token_ids[req_index] if sampled_token_ids else []
```

形状为什么是二维：

```text
普通 decode：每个请求通常 1 个 token；
spec decode / jump decoding：每个请求当前 step 可能接受多个 token；
prefill chunk 或没有采样的请求可能对应空列表。
```

也就是说，每个请求的元素长度是动态的，不是固定 `[num_reqs, 1]`。

### 3.3 logprobs

```text
logprobs: LogprobsLists | None
```

这是采样 token 的 logprobs，已经是 CPU / numpy 友好的结构。

Scheduler 不再为每个请求单独切片后塞进 `EngineCoreOutput`，而是先记录每个输出的行范围，最后一次性打包：

```text
logprob_rows[client_index].append(
    (len(client_outputs), req_index, num_logprob_positions)
)
...
client_eco.packed_logprobs = logprobs.gather_requests(
    rows, len(client_eco.outputs)
)
```

`LogprobsProcessor` 再按输出位置调用 `slice_request()` 取出对应 logprobs。

注意：

```text
logprobs 是“生成 token”的 logprobs；
prompt_logprobs_dict 是“prompt token”的 logprobs。
```

### 3.4 prompt_logprobs_dict

```text
prompt_logprobs_dict: dict[str, LogprobsTensors | None]
```

它是按请求 ID 存储的 prompt logprobs。

```text
req_id -> prompt logprobs tensors
```

为什么是 dict 而不是按 batch 排列：

```text
prompt logprobs 通常只在 prefill 完成时返回；
不是每个 step、每个请求都有。
```

它由 `PromptLogprobsWorker.compute_prompt_logprobs()` 计算。异步路径下，`AsyncOutput` 会把这些 tensor 逐个 `to_cpu_nonblocking()`，再由 `get_output()` 回填。

### 3.5 prompt_token_id_logprobs_dict

```text
prompt_token_id_logprobs_dict: dict[str, torch.Tensor]
```

它保存每个请求的 prompt token id 维度 logprobs：

```text
req_id -> [num_scored_rows, num_token_ids] tensor
```

计算入口是 `PromptLogprobsWorker.compute_prompt_token_id_logprobs()`。

Scheduler 会把它放进 `EngineCoreOutput.prompt_token_id_logprobs`，再由 OutputProcessor 处理；它和 `prompt_logprobs_dict` 是两份不同用途的 prompt 侧数据。

### 3.6 pooler_output

```text
pooler_output: list[torch.Tensor | None] | None
```

这是 pooling / embedding 类模型的输出。

生成类模型通常不填它；pooling 模型在 `GPUModelRunner.pool()` 中通过 `PoolingRunner.pool()` 构造。

### 3.7 kv_connector_output

```text
kv_connector_output: KVConnectorOutput | None
```

它携带 KV transfer / offload / connector 侧的 worker 输出。

`KVConnectorOutput` 定义在 `vllm/v1/outputs.py`，字段包括：

```text
finished_sending
finished_recving
kv_connector_stats
kv_cache_events
kv_connector_worker_meta
invalid_block_ids
failed_recving
mrope_position_deltas
expected_finished_count
kv_checksums
```

其中：

```text
invalid_block_ids：外部计算的 KV block 加载失败；
failed_recving：按请求记录的接收失败，适用于 block id 可能重叠的多 cache group 布局；
mrope_position_deltas：KV producer 本 step 新增请求的 M-RoPE 位置偏移；
expected_finished_count：connector 握手需要的完成通知数量；
kv_checksums：本 step 产生的 KV checksum 记录。
```

`sample_tokens()` 会通过 `self.kv_connector.post_forward(...)` 取得它并写入 `model_runner_output.kv_connector_output`。

### 3.8 ec_connector_output

```text
ec_connector_output: ECConnectorOutput | None
```

这是 encoder-cache / encoder connector 相关输出。

`ECConnectorOutput` 定义在 `vllm/v1/outputs.py`：

```text
finished_sending
finished_recving
ec_connector_stats
ec_connector_worker_meta
```

它和 `kv_connector_output` 不是同一个东西：

```text
KV connector：关注 decoder KV cache 的 transfer / offload / load；
EC connector：关注 encoder / multimodal encoder cache 相关传输。
```

### 3.9 num_nans_in_logits

```text
num_nans_in_logits: dict[str, int] | None
```

语义是：

```text
req_id -> 当前 logits 中 NaN 数量
```

GPU sampler 在 `SamplerOutput.num_nans` 中返回 NaN 计数，是否计算由 `VLLM_COMPUTE_NANS_IN_LOGITS` 控制。`AsyncOutput.get_output()` 把它转成 `req_id -> int` 的 dict；如果设置了 `VLLM_RAISE_ON_LOGIT_NANS`，还会在此时抛出异常。

Scheduler 会写回 request：

```text
request.num_nans_in_logits = num_nans_in_logits[req_id]
```

然后随 `EngineCoreOutput.num_nans_in_logits` 返回前端。

### 3.10 cudagraph_stats

```text
cudagraph_stats: CUDAGraphStat | None
```

用于把本 step 的 CUDA graph 执行统计带回 Scheduler。

它在 `execute_model()` 中由 `make_cudagraph_stats()` 生成，条件是 `observability_config.cudagraph_metrics` 打开；随后保存到 `ExecuteModelState`，并在构造 `ModelRunnerOutput` 时写入。

Scheduler 在 `make_stats()` 时消费它。

### 3.11 num_drafted_tokens_per_req / num_verified_tokens_per_req

```text
num_drafted_tokens_per_req: list[int] | None
num_verified_tokens_per_req: list[int] | None
```

两者按 `req_ids` 顺序，记录每个请求本 step 的 draft token 数和真正进入 target forward 的 draft token 数。

它们由 `GPUModelRunner._get_num_drafted_and_verified()` 计算：

```text
num_drafted = (draft_tokens != -1).sum(dim=-1)
num_verified = min(cu_num_logits.diff() - num_bonus_tokens, num_drafted)
```

没有 speculator 或没有 draft token 时返回 `None, None`。

Scheduler 在 spec decode 统计和拒绝回退时优先使用这两个计数；只有外部 model runner 不提供时，才退化为 `len(scheduled_spec_token_ids)`。

### 3.12 aux_output_connector_output / aux_dropped_objects

```text
aux_output_connector_output: dict[str, AuxRequestOutput] | None
aux_dropped_objects: list[str] | None
```

`aux_output_connector_output` 是 aux output connector 按请求产出的辅助结果；`aux_dropped_objects` 是本 step 被丢弃的 aux 对象标识。

Worker 侧通过 `AuxOutputWorkerConnector.prepare_output()` 生成 `PendingAuxOutput`，异步拷贝完成后由 `PendingAuxOutput.process_output()` / `take_dropped_objects()` 回填到 `ModelRunnerOutput`。

Scheduler 在开头把这个字段交给 `aux_output_connector.objects_dropped()`，并在需要输出时用：

```text
routed_experts = self.aux_output_connector.take_output(
    request, model_runner_output.aux_output_connector_output
)
```

因此 routed experts 不再由 `ModelRunnerOutput.routed_experts` 直接携带。

### 3.13 sampling_masks

```text
sampling_masks: SamplingMaskLists | None
```

只有模型配置打开 `return_sampling_mask` 时才有值。

GPU sampler 产出 `SamplerOutput.sampling_mask_tensors`（`SamplingMaskTensors`），异步拷贝后由 `tolists()` 转成 `SamplingMaskLists`。Scheduler 在 `update_from_output()` 中按请求切片：

```text
new_sampling_mask = sampling_masks.slice_request(
    req_index, len(new_token_ids)
)
```

最后写入 `EngineCoreOutput.new_sampling_mask`。

### 3.14 iteration_records

```text
iteration_records: list[SchedulerIterationDetails] = field(default_factory=list)
```

它记录 GPU 侧已经完成计时的迭代信息，由 worker 的 iteration timing 机制回填。

Scheduler 在生成 stats 时把它挂到 `SchedulerStats.iteration_records`：

```text
stats.iteration_records = model_runner_output.iteration_records
```

---

## 4. LogprobsTensors、LogprobsLists 和 SamplingMaskLists

`outputs.py` 里同时定义了这三个数据结构。

### 4.1 LogprobsTensors

```text
LogprobsTensors(
  logprob_token_ids: torch.Tensor,
  logprobs: torch.Tensor,
  selected_token_ranks: torch.Tensor,
  cu_num_generated_tokens: list[int] | None,
  cu_num_generated_tokens_tensor: torch.Tensor | None,
)
```

它偏 worker / GPU 内部使用，支持：

```text
to_cpu_nonblocking()
tolists()
filter(mask)
cat(...)
empty_cpu(...)
```

`cu_num_generated_tokens_tensor` 用于边界只存在于 device 上的场景（例如 adaptive verification），会随异步 D2H 一起拷贝。

### 4.2 LogprobsLists

```text
LogprobsLists(
  logprob_token_ids: np.ndarray,
  logprobs: np.ndarray,
  sampled_token_ranks: np.ndarray,
  cu_num_generated_tokens: list[int] | None,
)
```

它偏 Scheduler / OutputProcessor 使用，适合跨进程传输：

```text
slice_request(req_idx, num_positions)
gather_requests(requests, num_outputs)
```

`gather_requests()` 用来把多个输出按输出顺序拼成一批；Scheduler 用它生成 `EngineCoreOutputs.packed_logprobs`。

### 4.3 SamplingMaskLists

```text
SamplingMaskLists(
  token_ids: np.ndarray,
  offsets: np.ndarray | None,
  cu_num_generated_tokens: list[int] | None,
)
```

它是 CSR 形式的采样 mask：

```text
token_ids：所有保留 token 的扁平数组；
offsets：每个位置的起止偏移；
cu_num_generated_tokens：多位置请求的边界。
```

支持 `slice_request()` 和 `to_nested_list()`。

### 4.4 为什么要分 tensor / list 两套

可以理解成：

```text
LogprobsTensors / SamplingMaskTensors：worker 侧计算态；
LogprobsLists / SamplingMaskLists：scheduler / frontend 侧消费态。
```

`ModelRunnerOutput.logprobs` 使用 `LogprobsLists`，而 `prompt_logprobs_dict` 仍使用 `LogprobsTensors | None`，因为 prompt logprobs 的异步拷贝和回填需要按请求保留 tensor 结构。

---

## 5. SamplerOutput 和 ModelRunnerOutput 的区别

### 5.1 当前 GPU 主链路的 SamplerOutput

`vllm/v1/worker/gpu/sample/output.py` 中的 `SamplerOutput`：

```text
sampled_token_ids: torch.Tensor
logprobs_tensors: LogprobsTensors | None
num_nans: torch.Tensor | None
num_sampled: torch.Tensor
num_rejected: torch.Tensor
sampling_mask_tensors: SamplingMaskTensors | None
```

它更接近 GPU sampler 的原始产物，所有字段都还是 device tensor。

### 5.2 ModelRunnerOutput 是 worker 对 Scheduler 的输出

`ModelRunnerOutput` 在 `SamplerOutput` 基础上补齐：

```text
req_ids
prompt_logprobs_dict
prompt_token_id_logprobs_dict
pooler_output
kv_connector_output
ec_connector_output
cudagraph_stats
num_drafted_tokens_per_req
num_verified_tokens_per_req
aux_output_connector_output
sampling_masks
iteration_records
```

所以关系是：

```text
SamplerOutput
  → AsyncOutput 异步 D2H + 后处理
  → 补齐 prompt logprobs / aux / connector / stats / 计数
  → ModelRunnerOutput
```

### 5.3 outputs.py 里也有一个 SamplerOutput

`vllm/v1/outputs.py` 也定义了一个更轻量的 `SamplerOutput`：

```text
sampled_token_ids
logprobs_tensors
```

但 GPUModelRunner 主采样链路使用的是：

```text
vllm/v1/worker/gpu/sample/output.py
```

所以读源码时不要只按类名跳转，要看 import 来源。

---

## 6. execute_model() 和 sample_tokens() 如何分工

### 6.1 execute_model() 负责 forward，并保存中间状态

`GPUModelRunner.execute_model()` 的返回类型是：

```text
ModelRunnerOutput | AsyncModelRunnerOutput | IntermediateTensors | None
```

几种情况分开：

```text
1. 没有 scheduled tokens：
   kv_connector.no_forward() 生成 connector-only 输出，
   再合并 EC connector 输出和 KV checksums 后直接返回。

2. generation 且是 last PP rank：
   完成 forward 后保存 ExecuteModelState，返回 None。

3. 非 last PP rank：
   调用 pp_handler.send_positions() 后返回 IntermediateTensors，
   再由 GPUWorker 通过 pp transport 发给下一个 rank。
```

`ExecuteModelState` 保存：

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

原因是：

```text
grammar bitmask / sampling / prompt logprobs / output assembly
需要在 sample_tokens() 阶段完成。
```

### 6.2 sample_tokens() 接住 execute_model_state

`sample_tokens()` 入口先判断：

```text
if self.execute_model_state is None:
    # The prior execute_model call must have failed.
    return None
```

如果当前不是 last PP rank，它不会 sample，而是：

```text
1. 从 last PP rank 接收广播的 sampled token / num_sampled / num_rejected；
2. 更新本地 num_computed_tokens；
3. 取 kv_connector_output；
4. 构造并返回 connector-only ModelRunnerOutput；
5. 合并 ec_connector_output 和 KV checksums。
```

如果是 last PP rank：

```text
1. 解包 ExecuteModelState；
2. 调 sample() 得到 SamplerOutput、num_sampled、num_rejected；
3. PP 场景广播采样结果；
4. 计算 prompt logprobs / prompt token id logprobs；
5. 构造 ModelRunnerOutput 初稿；
6. 创建 AsyncOutput，启动异步 D2H；
7. 取 kv_connector_output / ec_connector_output；
8. postprocess_sampled() 更新 worker 侧请求状态；
9. 可选地让 speculator 继续提议 draft token；
10. 返回异步输出（外面可能再包一层 KV checksum 输出）。
```

---

## 7. GPUModelRunner 如何构造 ModelRunnerOutput

### 7.1 构造初稿

`sample_tokens()` 构造的初稿是：

```text
ModelRunnerOutput(
    req_ids=input_batch.req_ids,
    sampled_token_ids=None,
    prompt_logprobs_dict=prompt_logprobs_dict,
    prompt_token_id_logprobs_dict=prompt_token_id_logprobs_dict,
    cudagraph_stats=cudagraph_stats,
)
```

此时 sampled token / logprobs / NaN / sampling mask 等还没有拷到 host，随后由 `AsyncOutput` 负责。

### 7.2 AsyncOutput 负责异步拷贝

`AsyncOutput` 在 copy stream 上启动：

```text
sampled_token_ids        → numpy
logprobs_tensors         → CPU LogprobsTensors
num_nans                 → numpy
num_sampled
num_drafted / num_verified
num_rejected（仅 pending aux output 需要时）
sampling_mask_tensors
prompt_logprobs_dict
prompt_token_id_logprobs_dict
pending aux output
```

拷贝完成后记录 `copy_event`。

### 7.3 get_output() 负责回填

`AsyncOutput.get_output()` 会：

```text
1. 等待 copy_event；
2. 把 sampled_token_ids 转成 list[list[int]]；
3. 按 num_sampled 截断每个请求的 token list；
4. 回填 num_drafted_tokens_per_req / num_verified_tokens_per_req；
5. 把 sampling mask 转成 SamplingMaskLists；
6. 把 num_nans 转成 req_id -> int；
7. 把 logprobs tensors 转成 LogprobsLists；
8. 替换 prompt logprobs 为 CPU 版本；
9. 处理 pending aux output。
```

如果 EP all2all 通信检测到 fault，也会在这里抛出异常。

### 7.4 kv_connector_output / ec_connector_output 的写入

`sample_tokens()` 中：

```text
model_runner_output.kv_connector_output = self.kv_connector.post_forward(
    finished_req_ids, defer_finalize=defer_kv_finalize
)
...
model_runner_output.ec_connector_output = ec_connector_output
```

`post_forward()` 可能延迟 finalize，等 drafter 也完成后再调用 `self.kv_connector.finalize_step()`。

---

## 8. AsyncModelRunnerOutput 是什么

### 8.1 抽象基类

`AsyncModelRunnerOutput` 定义在 `vllm/v1/outputs.py`，有两个抽象方法：

```text
get_output() -> ModelRunnerOutput
get_kv_connector_output() -> KVConnectorOutput | None
```

含义是：

```text
先把 GPU→CPU copy 和后处理挂起；
等 Executor / Scheduler 真要消费时，再阻塞拿到真正 ModelRunnerOutput；
即使 get_output() 失败，也还能通过 get_kv_connector_output() 抢救本 step 的 KV 输出。
```

### 8.2 当前实现

当前实现都在 `vllm/v1/worker/gpu/async_utils.py`：

| 类 | 用途 |
|---|---|
| `AsyncOutput` | generation 输出异步拷贝 |
| `AsyncPoolingOutput` | pooling 输出异步拷贝 |
| `AsyncKVChecksumOutput` | 在已有输出外再挂 KV checksum 拷贝 |

`AsyncOutput.get_output()` 的步骤见上一节。

### 8.3 Executor 会把 async wrapper 转成 ModelRunnerOutput

`UniProcExecutor.collective_rpc()` 中，如果结果是 `AsyncModelRunnerOutput`：

```text
result = result.get_output()
```

非阻塞路径会用 `AsyncOutputFuture` 包装，在 `future.result()` 时调用 `get_output()`。

`MultiprocExecutor.enqueue_output()` 在 worker 输出入队前也会做同样转换；如果 `get_output()` 失败，会尝试用 `output.get_kv_connector_output()` 保留 KV 输出。

原因是：

```text
AsyncModelRunnerOutput 持有 CUDA event / stream / device tensor，不能直接跨进程序列化。
```

---

## 9. pooling 模型的 ModelRunnerOutput

pooling 模型不走 sampled token 输出，而是走 `GPUModelRunner.pool()`。

`pool()` 会构造：

```text
ModelRunnerOutput(
    req_ids=input_batch.req_ids,
    kv_connector_output=kv_connector_output,
    ec_connector_output=ec_connector_output,
)
```

然后由 `PoolingRunner.pool()` 产出 `pooler_output` 和 `finished_mask`，再包成 `AsyncPoolingOutput`。

`AsyncPoolingOutput.get_output()` 会：

```text
1. 把 pooler_output 拆成 list[torch.Tensor | None]；
2. 同步 copy_event；
3. 写回 model_runner_output.pooler_output。
```

如果当前没有任何完成的 pooling 请求，`pooler_output` 中对应位置是 `None`。

Scheduler 收到后会在 `update_from_output()` 中根据：

```text
pooler_output = pooler_outputs[req_index] if pooler_outputs else None
```

处理 pooling request。

---

## 10. EMPTY_MODEL_RUNNER_OUTPUT 和 connector-only helper

### 10.1 EMPTY_MODEL_RUNNER_OUTPUT

定义在 `vllm/v1/outputs.py`：

```text
EMPTY_MODEL_RUNNER_OUTPUT = ModelRunnerOutput(req_ids=[])
```

它是合法的空输出对象，不是 `None`。

常见场景：

```text
- 本轮没有 scheduled tokens；
- 没有请求级输出，但接口仍需要返回 ModelRunnerOutput；
- connector-only 路径没有有效 connector output。
```

### 10.2 with_kv_conn_output_only

定义在 `ModelRunnerOutput` 上：

```text
if kv_connector_output is None or kv_connector_output.is_empty():
    return EMPTY_MODEL_RUNNER_OUTPUT
else:
    output = copy(EMPTY_MODEL_RUNNER_OUTPUT)
    output.kv_connector_output = kv_connector_output
    return output
```

它用于：

```text
没有 sampled token / pooling output，
但需要把 KV connector 状态带回 Scheduler。
```

### 10.3 with_ec_conn_output / with_ec_conn_output_only

`ModelRunnerOutput` 还提供：

```text
with_ec_conn_output_only(ec_connector_output)
with_ec_conn_output(output, ec_connector_output)
```

它们返回带 `ec_connector_output` 的输出；如果传入的 output 正好是共享的 `EMPTY_MODEL_RUNNER_OUTPUT`，会先 `copy`，避免修改共享对象。

### 10.4 make_empty_encoder_model_runner_output

`outputs.py` 还有一个 encoder 相关 helper：

```text
make_empty_encoder_model_runner_output(scheduler_output)
```

它会构造带有请求映射、占位 sampled token、空 pooling placeholder 的 stub output，用于 encoder / EC connector 相关路径。

---

## 11. Scheduler 如何消费 ModelRunnerOutput

### 11.1 update_from_output 是核心消费入口

入口是 `Scheduler.update_from_output(scheduler_output, model_runner_output)`。

它先取出：

```text
sampled_token_ids
logprobs
prompt_logprobs_dict
prompt_token_id_logprobs_dict
num_scheduled_tokens
num_drafted_tokens_per_req
num_verified_tokens_per_req
pooler_outputs
num_nans_in_logits
kv_connector_output
ec_connector_output
cudagraph_stats
```

并处理：

```text
aux_output_connector.objects_dropped(...)
prefill_hold.on_step_finished(...)
```

### 11.2 先处理 step 级信息

`update_from_output()` 开头处理：

```text
1. deferred block free / deferred async load；
2. perf stats；
3. exhausted streaming updates；
4. KV checksum 校验；
5. failed_recving；
6. invalid_block_ids；
7. mrope_position_deltas。
```

如果 KV connector 返回 failed_recving 或 invalid blocks，会先把受影响请求收集到 `failed_kv_load_req_ids`，主循环跳过它们。

### 11.3 再按请求生成 EngineCoreOutput

Scheduler 遍历：

```text
for req_id, num_tokens_scheduled in num_scheduled_tokens.items():
```

先建立：

```text
req_indices = {req_id: i for i, req_id in enumerate(model_runner_output.req_ids)}
```

再对每个 req：

```text
1. 扣减 request.num_in_flight_tokens；
2. 处理 stale output；
3. 跳过 failed KV load / 已结束请求；
4. req_index = req_indices[req_id]；
5. generated_token_ids = sampled_token_ids[req_index] if sampled_token_ids else []；
6. 修正 spec decode accepted / rejected token；
7. 释放已消费的 encoder inputs；
8. 调 _update_request_with_output() 更新 request 输出 token；
9. 检查 stop / pooling / encoder-only 结束条件；
10. 推进 structured output grammar；
11. 取 aux output / sampling mask / prompt logprobs / NaN；
12. 构造 EngineCoreOutput。
```

构造 `EngineCoreOutput` 的关键字段映射是：

```text
generated_token_ids
  → EngineCoreOutput.new_token_ids

sampling_masks.slice_request(...)
  → EngineCoreOutput.new_sampling_mask

prompt_logprobs_dict.get(req_id)
  → EngineCoreOutput.new_prompt_logprobs_tensors

prompt_token_id_logprobs_dict.get(req_id)
  → EngineCoreOutput.prompt_token_id_logprobs

pooler_outputs[req_index]
  → EngineCoreOutput.pooling_output

request 状态 stop 检查结果
  → EngineCoreOutput.finish_reason / stop_reason

request.spec_decode_metrics
  → EngineCoreOutput.spec_decode_metrics（只在 finish 时带上）

_free_request() 返回值
  → EngineCoreOutput.kv_transfer_params / ec_transfer_params
```

### 11.4 最后按 client 聚合并打包 logprobs

Scheduler 会把多个 `EngineCoreOutput` 按 `request.client_index` 聚合：

```text
client_index -> EngineCoreOutputs(outputs=[...])
```

并且：

```text
client_eco.packed_logprobs = logprobs.gather_requests(rows, len(client_eco.outputs))
```

如果本 step 有 finished request ids 或 stats，也会挂到 `EngineCoreOutputs`；stats 只发给一个前端，没有输出时会在 client 0 创建空 `EngineCoreOutputs`。

---

## 12. EngineCoreOutput / EngineCoreOutputs 是什么

### 12.1 EngineCoreOutput 是单请求输出

定义在 `vllm/v1/engine/__init__.py`。

关键字段：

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

它已经比 `ModelRunnerOutput` 更接近前端语义：

```text
- 已经是单请求维度；
- 已经包含 finish_reason / stop_reason；
- 已经带 request events / prefill stats；
- 已经经过 Scheduler request 状态更新；
- 不再直接携带 batch 级 logprobs，sample logprobs 走 EngineCoreOutputs.packed_logprobs。
```

### 12.2 EngineCoreOutputs 是按 client 聚合的输出包

定义在 `vllm/v1/engine/__init__.py`。

字段包括：

```text
engine_index
outputs: list[EngineCoreOutput]
scheduler_stats
timestamp
utility_output
finished_requests
wave_complete
start_wave
weight_version
packed_logprobs
```

DP / 多 API server 场景下，不同 client 的 outputs 会被分开返回。

### 12.3 packed_logprobs 的位置

`packed_logprobs` 在 `EngineCoreOutputs` 上，而不是每个 `EngineCoreOutput` 上：

```text
EngineCoreOutputs.packed_logprobs: LogprobsLists | None
```

这样 Scheduler 只需为每个 client 做一次 `gather_requests()`，避免逐请求切片和拷贝。

---

## 13. OutputProcessor 如何变成用户输出

`OutputProcessor.process_outputs()` 消费的是 `list[EngineCoreOutput]`，不是 `ModelRunnerOutput`。

签名核心参数：

```text
engine_core_outputs: list[EngineCoreOutput]
engine_core_timestamp: float | None
iteration_stats: IterationStats | None
weight_version: str | None
packed_logprobs: LogprobsLists | None
first_output_idx: int
```

核心步骤：

```text
1. 根据 request_id 找 RequestState；
2. 更新 stats；
3. 处理 error / mm_cache_miss_hashes；
4. 对 new_token_ids 做 detokenize；
5. 处理 stop string；
6. 用 LogprobsProcessor.update_from_output(output, packed_logprobs, output_idx) 处理 logprobs；
7. 收集 sampling mask chunks / routed experts chunks / aux objects；
8. 调 RequestState.make_request_output()；
9. 产出 RequestOutput / PoolingRequestOutput。
```

`RequestState.make_request_output()` 里才会真正处理：

```text
FINAL_ONLY / DELTA 输出模式
stream_interval
CompletionOutput
PoolingOutput
RequestOutput
PoolingRequestOutput
```

所以分层关系是：

```text
ModelRunnerOutput：worker → scheduler
EngineCoreOutput / EngineCoreOutputs：scheduler → engine frontend
RequestOutput：output processor → user/API
```

---

## 14. 为什么 ModelRunnerOutput 不是最终输出

可以从职责上拆开：

```text
1. 它只有 token ids，不负责 detokenize。
2. 它没有完整用户文本 delta。
3. 它不负责 stop string 检测。
4. 它不直接表达 API 输出模式，例如 DELTA / FINAL_ONLY。
5. 它的 logprobs 仍是内部结构，需要 Scheduler 打包、OutputProcessor 再切片。
6. 它包含执行层专用字段，例如 KV connector、cudagraph、sampling mask、aux output。
7. 它仍需要 Scheduler 根据 Request 状态决定 finish_reason / stop_reason。
8. 它可能是 pooling / connector-only / empty output，而不是 generation output。
```

最终输出还必须经过：

```text
Scheduler.update_from_output()
  → request 状态推进 / stop 检查 / EngineCoreOutput

OutputProcessor.process_outputs()
  → detokenize / logprobs processor / RequestOutput
```

---

## 15. Pipeline Parallel 和 ModelRunnerOutput

### 15.1 非 last PP rank 返回 IntermediateTensors

`GPUModelRunner.execute_model()` 在非 last PP rank 上不会产生最终 hidden states，而是返回 `IntermediateTensors`。

`GPUWorker.execute_model()` 收到后：

```text
1. 通过 pp transport 把 tensors 发给下一个 PP rank；
2. pooling 模型会继续走 self.model_runner.pool()；
3. generation 模型返回 None。
```

这时对用户侧没有 `ModelRunnerOutput`。

### 15.2 sample_tokens() 中非 last PP rank 的 connector-only 输出

非 last PP rank 的 `sample_tokens()` 会：

```text
1. 接收 last rank 广播的 sampled token 结果；
2. 更新本地 num_computed_tokens；
3. 取 kv_connector_output；
4. 构造 ModelRunnerOutput.with_kv_conn_output_only(...)；
5. 再用 with_ec_conn_output(...) 挂上 EC 输出。
```

这让非 last PP rank 仍能把 connector 状态带回 Scheduler / aggregator，而不伪造 token 输出。

### 15.3 PP 下 sampled token 通过 pp_handler 广播

last PP rank 采样后会调用：

```text
self.pp_handler.broadcast(
    sampler_output.sampled_token_ids,
    num_sampled,
    num_rejected,
    input_batch,
)
```

如果有 draft token，还会调用 `pp_handler.broadcast_drafts(...)`。

这属于 worker 内部状态同步，不表示所有 PP rank 都会产生用户输出。

---

## 16. Async scheduling 下的特殊点

### 16.1 req_ids 使用 batch 顺序

`ModelRunnerOutput.req_ids` 直接来自 `input_batch.req_ids`，Scheduler 在消费时用 `req_ids` 现建映射，因此不需要再维护一份 `req_id_to_index` 字段。

### 16.2 sampled_token_ids 先留在 GPU

generation 路径中，`sample_tokens()` 构造的初稿里 `sampled_token_ids=None`。

真正的采样结果由 `AsyncOutput` 在 copy stream 上异步拷到 numpy，等 `get_output()` 时才：

```text
sampled_token_ids = self.sampled_token_ids.tolist()
for token_ids, num_tokens in zip(sampled_token_ids, num_sampled_tokens):
    del token_ids[num_tokens:]
```

这样 worker 可以继续准备下一步输入，减少 CPU 同步。

### 16.3 prompt logprobs 也走异步拷贝

`AsyncOutput` 会对 `prompt_logprobs_dict` 中每个 tensor 调用 `to_cpu_nonblocking()`，对 `prompt_token_id_logprobs_dict` 调用 `to("cpu", non_blocking=True)`，最后在 `get_output()` 中替换原对象。

---

## 17. KV connector output 的流转

### 17.1 worker 侧写入 ModelRunnerOutput

`sample_tokens()` 最后取：

```text
model_runner_output.kv_connector_output = self.kv_connector.post_forward(...)
```

并通过 `self.kv_connector.add_kv_checksums(...)` 在返回前追加 checksum 输出。

### 17.2 scheduler 侧更新 connector 状态

Scheduler 在 `update_from_output()` 末尾处理：

```text
if kv_connector_output:
    self._update_from_kv_xfer_finished(kv_connector_output)
```

`_update_from_kv_xfer_finished()` 会：

```text
1. connector.update_connector_output(...)；
2. finished_recving：
   - 仍在 WAITING_FOR_REMOTE_KVS 的请求加入 finished_recving_kv_req_ids，并设置 KV fetch stage；
   - 已 finished 的请求直接 _free_blocks()；
3. finished_sending：直接 _free_blocks()。
```

`failed_recving` 和 `invalid_block_ids` 在 `update_from_output()` 开头处理，用于回退 / 重算或标记失败。

---

## 18. 最终可以记成一张表

| 对象 | 产生位置 | 消费位置 | 粒度 | 主要内容 |
|---|---|---|---|---|
| `SamplerOutput` | GPU sampler | AsyncOutput / ModelRunner | batch tensor | sampled ids、logprobs tensors、NaN、采样数量、sampling mask tensors |
| `ModelRunnerOutput` | GPUModelRunner | Scheduler.update_from_output | batch / req_ids 映射 | sampled ids、logprobs、prompt logprobs、pooler、connector、stats、draft/verified 计数、sampling mask、aux output |
| `AsyncModelRunnerOutput` | GPUModelRunner async 路径 | Executor / Future `get_output()` | wrapper | 延迟 GPU→CPU copy，最终产出 ModelRunnerOutput |
| `EngineCoreOutput` | Scheduler | OutputProcessor | 单请求 | new tokens、finish reason、stop reason、events、pooling、sampling mask、spec metrics |
| `EngineCoreOutputs` | Scheduler | Engine client / frontend | client 聚合 | 多个 EngineCoreOutput、packed_logprobs、stats、finished set、DP wave 信号 |
| `RequestOutput` | OutputProcessor | 用户 / API | 单请求 API 输出 | 文本、token、logprobs、finished、metrics |

---

## 19. 主链路复盘

生成模型路径：

```text
EngineCore.step()
  → Scheduler.schedule()
  → Executor.execute_model(SchedulerOutput)
  → GPUWorker.execute_model()
  → GPUModelRunner.execute_model()
      → update requests / prepare inputs / forward
      → 保存 ExecuteModelState
      → last PP rank 返回 None

EngineCore.step()
  → 如果 model_output is None
  → Executor.sample_tokens(grammar_output)
  → GPUModelRunner.sample_tokens()
      → apply grammar
      → sample()
      → prompt logprobs
      → ModelRunnerOutput 初稿
      → AsyncOutput
      → postprocess_sampled()
      → 可选：speculator propose()
      → 返回 AsyncModelRunnerOutput

Executor
  → 调用 get_output()
  → 得到真正 ModelRunnerOutput

Scheduler.update_from_output()
  → 更新 request 状态
  → 生成 EngineCoreOutput / EngineCoreOutputs

OutputProcessor.process_outputs()
  → detokenize / logprobs / stop string / streaming delta
  → RequestOutput / PoolingRequestOutput
```

Pooling 模型路径：

```text
GPUModelRunner.execute_model()
  → pool()
  → PoolingRunner.pool()
  → ModelRunnerOutput(pooler_output=...)
  → Scheduler.update_from_output()
  → EngineCoreOutput(pooling_output=...)
  → OutputProcessor
  → PoolingRequestOutput
```

Connector-only 路径：

```text
没有 token 输出 / 非 last PP rank / connector-only
  → ModelRunnerOutput.with_kv_conn_output_only(kv_connector_output)
  → 可选 with_ec_conn_output(...)
  → Scheduler 只推进 KV / EC connector 状态或返回空输出
```

---

## 20. 容易混淆的点

### 20.1 ModelRunnerOutput 不是用户输出

它不负责 detokenize、stop string、streaming delta，也不是 OpenAI API 响应结构。

### 20.2 execute_model() 返回 None 和 sample_tokens() 返回 None 含义不同

```text
execute_model() 返回 None：
  forward 已经完成，需要 sample_tokens() 继续构造输出。

sample_tokens() 返回 None：
  之前的 execute_model() 失败，没有可用的 execute_model_state。
```

`EMPTY_MODEL_RUNNER_OUTPUT` 则是合法的空结果对象，不是 `None`。

### 20.3 SamplerOutput 不是 ModelRunnerOutput

`SamplerOutput` 是 sampler 的 GPU 结果；`ModelRunnerOutput` 是 worker 返回 Scheduler 的跨进程结果。

### 20.4 AsyncModelRunnerOutput 不能直接跨进程序列化

它持有 CUDA event / stream / tensor，Executor 会在跨进程边界前调用 `get_output()`，把它变成普通 `ModelRunnerOutput`。

### 20.5 prompt logprobs 和 sample logprobs 不在同一个字段

```text
sample logprobs：ModelRunnerOutput.logprobs
prompt logprobs：ModelRunnerOutput.prompt_logprobs_dict
prompt token id logprobs：ModelRunnerOutput.prompt_token_id_logprobs_dict
```

### 20.6 routed experts 不再由 ModelRunnerOutput 直接携带

`ModelRunnerOutput` 没有 routed_experts 字段。Scheduler 使用 `model_runner_output.aux_output_connector_output`，通过 `aux_output_connector.take_output()` 得到 `routed_experts`，再写入 `EngineCoreOutput.routed_experts`。

### 20.7 connector output 可能是唯一有效内容

有些 step 没有 sampled token，也没有 pooling output，但仍需要把 `kv_connector_output` / `ec_connector_output` 带回 Scheduler。

---

## 21. 一句话总结

`ModelRunnerOutput` 是 vLLM V1 执行层闭环的输出对象：

```text
它把 worker 本轮执行产生的 sampled token、logprobs、prompt logprobs、pooling output、KV/EC connector 状态、CUDA graph 统计、draft/verified 计数、sampling mask、aux output 等内部结果交给 Scheduler；Scheduler 再结合请求状态，把它转换成单请求的 EngineCoreOutput（sample logprobs 打包在 EngineCoreOutputs.packed_logprobs）；最后 OutputProcessor 才把 token ids 变成用户可见的 RequestOutput。
```

如果只记住一句话：

```text
ModelRunnerOutput 是“模型执行结果”，EngineCoreOutput 是“调度后单请求结果”，RequestOutput 是“用户可见结果”。
```
