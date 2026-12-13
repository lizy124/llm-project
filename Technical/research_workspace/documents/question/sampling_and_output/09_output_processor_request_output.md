# 09. OutputProcessor 如何生成 RequestOutput？

源码位置：

- `vllm/v1/engine/output_processor.py`
- `vllm/v1/engine/detokenizer.py`
- `vllm/v1/engine/logprobs.py`
- `vllm/v1/engine/parallel_sampling.py`
- `vllm/v1/engine/__init__.py`
- `vllm/v1/engine/llm_engine.py`
- `vllm/v1/engine/async_llm.py`
- `vllm/v1/outputs.py`
- `vllm/outputs.py`
- `vllm/logprobs.py`
- `vllm/v1/metrics/stats.py`
- `vllm/v1/worker/gpu/async_utils.py`
- `vllm/v1/worker/gpu/sample/output.py`

本问题关注：worker / scheduler 生成的 token、logprobs、pooling output、finish reason，如何经过 `OutputProcessor`、`RequestState`、detokenizer 和 logprobs processor，最终变成 API 层可见的 `RequestOutput`、`CompletionOutput`、`PoolingRequestOutput` 以及 embedding / classification / scoring 系列输出。

---

## 1. 一句话回答

`OutputProcessor` 是 vLLM V1 中 **EngineCore 内部输出到用户可见输出对象的转换层**。

核心链路是：

```text
SamplerOutput
  → ModelRunnerOutput
  → EngineCoreOutput（+ EngineCoreOutputs 上的 packed_logprobs）
  → OutputProcessor.process_outputs()
  → RequestState
  → IncrementalDetokenizer
  → LogprobsProcessor
  → CompletionOutput / PoolingOutput
  → RequestOutput / PoolingRequestOutput
```

如果只记一句话：

```text
Sampler 决定“下一个 token 是什么”，OutputProcessor 决定“这个 token 怎么变成用户看到的 text / logprobs / finish reason”。
```

---

## 2. RequestOutput 和内部输出的区别

内部输出更关注执行和调度：

```text
req_id
sampled_token_ids
logprobs（LogprobsLists）
prompt_logprobs_dict
pooler_output
finish_reason
stop_reason
KV connector output
ec connector output
routed experts
prefill stats
scheduler stats
```

用户输出更关注 API 语义：

```text
request_id
prompt / prompt_token_ids
prompt_logprobs / prompt_token_id_logprobs
outputs[]
  → text
  → token_ids
  → cumulative_logprob
  → logprobs
  → finish_reason
  → stop_reason
finished
metrics
num_cached_tokens / num_cache_creation_tokens
kv_transfer_params
ec_transfer_params
```

所以二者不是同一个层次：

```text
EngineCoreOutput 是“本轮 engine core 对某个请求产生了什么”；
RequestOutput 是“用户这次应该看到什么”。
```

---

## 3. 总体主链路

从采样到 API 输出的完整链路：

```text
InputBatch（per-request sampling state）
  → Sampler.__call__(logits, input_batch)
      → SamplerOutput(sampled_token_ids, logprobs_tensors, num_nans,
                      num_sampled, num_rejected, sampling_mask_tensors)

GPU ModelRunner
  → execute_model() / sample_tokens()
      → AsyncOutput.get_output()
      → ModelRunnerOutput(
            sampled_token_ids,
            logprobs,
            prompt_logprobs_dict,
            pooler_output,
            ...
        )

Scheduler
  → update_from_output()
  → EngineCoreOutput
      → new_token_ids
      → pooling_output
      → finish_reason
      → stop_reason
  → EngineCoreOutputs.packed_logprobs
      → 本 step 全部 sample logprobs 的批量打包

Frontend engine
  → OutputProcessor.process_outputs()
      → detokenizer.update()
      → logprobs_processor.update_from_output()
      → RequestState.make_request_output()

最终输出
  → CompletionOutput
  → RequestOutput
  或
  → PoolingOutput
  → PoolingRequestOutput
```

这条链路里，`OutputProcessor` 位于 EngineCore 与前端 API 之间。

---

## 4. 几个输出对象的层次

### 4.1 SamplerOutput

`SamplerOutput` 是 GPU sampler 的直接输出，定义在 `vllm/v1/worker/gpu/sample/output.py`：

```text
sampled_token_ids: Tensor[num_reqs, num_generated]
logprobs_tensors: LogprobsTensors | None
num_nans: Tensor | None
num_sampled: Tensor
num_rejected: Tensor
sampling_mask_tensors: SamplingMaskTensors | None
```

它仍是 worker / GPU 侧结构，偏 tensor。

另有同名类型 `vllm/v1/outputs.py` 的 `SamplerOutput`，只保留 `sampled_token_ids` 与 `logprobs_tensors`，供更通用的序列化场景使用。

### 4.2 ModelRunnerOutput

`ModelRunnerOutput` 是 worker 发回 scheduler 的输出，定义在 `vllm/v1/outputs.py`，主要字段：

```text
req_ids
sampled_token_ids: list[list[int]]
logprobs: LogprobsLists | None
prompt_logprobs_dict: dict[req_id, LogprobsTensors | None]
prompt_token_id_logprobs_dict: dict[req_id, Tensor]
pooler_output: list[Tensor | None] | None
kv_connector_output
ec_connector_output
num_nans_in_logits: dict[req_id, int] | None
cudagraph_stats
num_drafted_tokens_per_req / num_verified_tokens_per_req
aux_output_connector_output / aux_dropped_objects
sampling_masks: SamplingMaskLists | None
iteration_records
```

它已经把 GPU tensor 输出尽量转成 CPU / list / numpy 形式，方便跨进程传输。

注意：`ModelRunnerOutput` 里没有 `req_id_to_index`，也没有 `routed_experts`；routed experts 由 scheduler 侧装箱进 `EngineCoreOutput`。

### 4.3 EngineCoreOutput

`EngineCoreOutput` 是 engine core 协议层的单请求输出，定义在 `vllm/v1/engine/__init__.py`：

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

它是 `OutputProcessor` 的输入。注意 Python 侧的 `EngineCoreOutput` 没有 `new_logprobs` 字段：sample logprobs 由 `EngineCoreOutputs.packed_logprobs` 统一携带，按 output 顺序切片后交给各请求。Rust frontend 的 `EngineCoreOutput` 保留了 `new_logprobs`，但它标了 `serde(skip)`，只是 `packed_logprobs` 解码后的本地缓存。

### 4.4 CompletionOutput

`CompletionOutput` 是一个 completion 分支的输出，定义在 `vllm/outputs.py`：

```text
index
text
token_ids
cumulative_logprob
logprobs
routed_experts
finish_reason
stop_reason
lora_request
sampling_mask
spec_decode_metrics
weight_versions
aux_objects
```

其中：

```text
sampling_mask：每个生成 token 的采样支持集（top-k / top-p 过滤后保留的 token id）
spec_decode_metrics：per-sequence 投机解码接受统计，仅 finish 时填充
weight_versions：输出 token 区间到权重版本的分段标记，仅最终输出携带
aux_objects：(key, start, end)，表示 [start, end) 是某个 aux 对象的前若干行
```

如果 `n > 1`，一个 `RequestOutput.outputs` 中可以有多个 `CompletionOutput`。

### 4.5 RequestOutput

`RequestOutput` 是普通生成请求最终返回给用户的对象，定义在 `vllm/outputs.py`：

```text
request_id
prompt
prompt_token_ids
prompt_logprobs
prompt_token_id_logprobs
outputs: list[CompletionOutput]
finished
metrics
lora_request
encoder_prompt / encoder_prompt_token_ids
num_cached_tokens
num_cache_creation_tokens
kv_transfer_params
ec_transfer_params
```

`encoder_prompt` / `encoder_prompt_token_ids` 是构造参数，`OutputProcessor` 在生成路径上不填充它们。

### 4.6 PoolingRequestOutput / EmbeddingRequestOutput

Pooling 类请求不生成 token 文本，返回的是 hidden states / embedding / score 等：

```text
PoolingRequestOutput
  → request_id
  → outputs: PoolingOutput
  → prompt_token_ids
  → num_cached_tokens
  → finished
  → error（RequestError | None）
  → late_chunking（LateChunkingMetadata | None）
```

`EmbeddingRequestOutput`、`ClassificationRequestOutput`、`ScoringRequestOutput` 都是 `PoolingRequestOutput` 的参数化子类，用 `from_base()` 把基础 pooling 张量转成类型化视图。

---

## 5. SamplerOutput 是怎么来的

GPU sampler 是 `vllm/v1/worker/gpu/sample/sampler.py` 的 `Sampler`。

它不再接收 `SamplingMetadata`；每个请求的采样参数由 `Sampler.add_request(req_idx, sampling_params)` 缓存进 sampler 自身的 per-request 状态。

调用入口是：

```text
self.sampler(logits, input_batch)
```

`Sampler.__call__` 大致做：

```text
1. 从 InputBatch 取 idx_mapping / cu_num_logits / positions / input_ids；
2. 如启用 NaN 检测，先统计 num_nans；
3. apply_sampling_params()：按请求应用 penalties、temperature、top-k / top-p 等；
4. sample() 得到 sampled token；
5. compute_topk_scores() 取 top-k logprobs 或指定 token logprobs；
6. get_num_sampled_and_rejected() 判断哪些请求本 step 真的产出 token
   （chunked prefill 未完成的请求不产出）；
7. 如启用 return_sampling_mask，用 SamplingMaskTensors.from_logits() 记录支持集；
8. 组装 SamplerOutput。
```

这里输出的 token 仍只是 token id，不包含文本。

---

## 6. GPU ModelRunner 如何把 SamplerOutput 变成 ModelRunnerOutput

`vllm/v1/worker/gpu/model_runner.py` 的 `sample_tokens()` 创建 `AsyncOutput`（定义在 `vllm/v1/worker/gpu/async_utils.py`），由 `AsyncOutput.get_output()` 把 GPU 侧 `SamplerOutput` 异步拷贝并落到 `ModelRunnerOutput`：

```text
sampled_token_ids tensor（异步 D2H）
  → 按 num_sampled 截断
  → ModelRunnerOutput.sampled_token_ids: list[list[int]]

logprobs_tensors
  → to_cpu_nonblocking()
  → logprobs_tensors.tolists()
  → ModelRunnerOutput.logprobs: LogprobsLists

prompt logprobs tensors
  → ModelRunnerOutput.prompt_logprobs_dict[req_id]

num_nans
  → ModelRunnerOutput.num_nans_in_logits

sampling_mask_tensors
  → ModelRunnerOutput.sampling_masks
```

如果有 speculative decoding，`sample_tokens()` 会走 `rejection_sampler`，把 draft token 和 target logits 结合处理，并额外填 `num_drafted_tokens_per_req` / `num_verified_tokens_per_req`。

这一步仍然不是用户输出，而是 worker → engine core 的内部结果。

---

## 7. EngineCoreOutput 是 OutputProcessor 的直接输入

`EngineCoreOutput` 是单个请求在一次 engine step 中的输出。

关键字段：

```text
request_id：内部请求 id
new_token_ids：本轮新生成 token ids
new_prompt_logprobs_tensors：prompt logprobs
prompt_token_id_logprobs：prompt token id 维 logprobs
pooling_output：pooling 模型输出 tensor
finish_reason：请求是否结束以及结束原因
stop_reason：具体 stop token id 或 stop string
kv_transfer_params：KV transfer 返回给用户的参数
ec_transfer_params：encoder-cache transfer 返回给用户的参数
prefill_stats：prefill 统计，如 num_cached_tokens
routed_experts：MoE routed experts 输出
num_nans_in_logits：logits NaN 检测
mm_cache_miss_hashes：多模态缓存未命中的 hash
new_sampling_mask：本轮新 token 的采样支持集
spec_decode_metrics：per-sequence 投机解码统计
error：请求级错误（如 paused engine 拒收）
aux_objects：aux 输出对象的位置信息
```

`OutputProcessor.process_outputs()` 只消费 `EngineCoreOutput`，不直接碰 sampler 或 model runner。

---

## 8. OutputProcessor 的核心职责

`OutputProcessor` 的职责可以分成八类：

```text
1. 为新请求创建 RequestState；
2. 根据 request id 找到对应 RequestState；
3. 更新 stats / num_cached_tokens / num_cache_creation_tokens；
4. detokenize 新 token ids；
5. 检查 stop strings，并在必要时修正 finish_reason / stop_reason；
6. 更新 sample logprobs / prompt logprobs；
7. 根据 output_kind / stream_interval 生成 RequestOutput；
8. 请求结束时清理状态，必要时通知 EngineCore abort。
```

它不负责：

```text
- 采样 token；
- 决定调度；
- 分配 KV cache；
- 执行模型 forward。
```

它负责的是：

```text
把内部 token 级输出转成 API 级输出。
```

---

## 9. RequestState 是输出处理的状态机

每个请求在前端 output processor 里都有一个 `RequestState`。

它保存：

```text
request_id：内部请求 id
external_req_id：用户提供的 request id
parent_req：parallel sampling 的父请求
request_index：n > 1 时当前 child 的 index
lora_request / lora_name
output_kind
prompt / prompt_token_ids / prompt_embeds / prompt_len
logprobs_processor
detokenizer
max_tokens_param / top_p / n / temperature
queue
stats
is_prefilling
num_cached_tokens / num_cache_creation_tokens / remote_prefill_cached_tokens
spec_decode_metrics
routed_experts_chunks
aux_objects
sampling_mask_chunks
weight_version_starts
stream_interval
sent_tokens_offset
streaming_input / input_chunk_queue
```

可以把它理解成：

```text
EngineCore 只给“这一轮新增了什么”；
RequestState 记住“到目前为止已经输出了什么、还应该怎么输出”。
```

---

## 10. 新请求如何进入 OutputProcessor

前端添加请求时会调用：

```text
OutputProcessor.add_request(...)
```

如果 request id 已存在，会走：

```text
_update_streaming_request_state()
```

否则调用：

```text
RequestState.from_new_request(...)
```

对生成请求：

```text
sampling_params 存在
  → 如果 sampling_params.detokenize=False，强制 tokenizer=None
  → stream_interval = max(sampling_params.stream_interval, engine stream_interval)
  → 创建 LogprobsProcessor
  → 创建 IncrementalDetokenizer
  → output_kind = sampling_params.output_kind
  → max_tokens / top_p / n / temperature 用于 stats / tracing
  → 从 extra_args.kv_transfer_params 里读 remote_prefill_cached_tokens
  → 记录 watermarking 相关 stats 标记
```

对 pooling 请求：

```text
pooling_params 存在
  → 不创建 detokenizer
  → 不创建 logprobs_processor
  → output_kind = pooling_params.output_kind（强制 FINAL_ONLY）
```

这决定了后续走 completion 分支还是 pooling 分支。

---

## 11. process_outputs 的主循环

`OutputProcessor.process_outputs()` 是输出转换的核心循环。

它对每个 `EngineCoreOutput` 做：

```text
1. 根据 request_id 找 RequestState，找不到直接跳过（已 abort 的请求）；
2. 如果带 error（如 paused engine 拒收）：
     queue 存在则把异常交给 generate()，清理状态；
     如果是 streaming input 请求，加入 reqs_to_abort；
3. 更新 iteration stats；
4. 读取 new_token_ids / pooling_output / finish_reason / stop_reason /
   kv_transfer_params / ec_transfer_params；
5. 记录 routed_experts 到 routed_experts_chunks，记录 aux_objects；
6. 如果还在 prefill 阶段，记录 num_cached_tokens / num_cache_creation_tokens；
7. 记录 spec_decode_metrics；
8. 如果 detokenizer 不存在且是 multimodal cache miss 错误：
     生成 retryable RequestError，并用 EMPTY_CPU_TENSOR 占位 pooling_output；
9. completion 分支（pooling_output is None）：
     detokenizer.update(new_token_ids, stop_terminated)
     如果发现 stop string，设置 finish_reason=STOP、stop_reason=stop_string，
       并调用 _trim_surplus_tokens() 丢掉 stop string 之后多余的 token
     记录 new_sampling_mask
     logprobs_processor.update_from_output(engine_core_output, packed_logprobs, output_idx)
10. streaming_chunk_boundary = streaming_input 且 finish_reason 不是 ABORT / ERROR；
11. RequestState.make_request_output(...)
      streaming_chunk_boundary 时把 request_output.finished 置回 False；
      如果 AsyncLLM，有 queue 则 put 到 queue；
      如果 LLMEngine，无 queue 则 append 到返回列表；
12. 如果请求完成：
      非 chunk 边界：清理 RequestState，
        如果 streaming_input 或 EngineCore 还没 finished，加入 reqs_to_abort；
      记录 finished stats / tracing；
      chunk 边界：取出下一个输入 chunk 调 apply_streaming_update()，
        没有更多 chunk 则把 input_chunk_queue 置 None。
```

最后返回：

```text
OutputProcessorOutput(
  request_outputs=list[RequestOutput | PoolingRequestOutput],
  reqs_to_abort=list[str],
)
```

---

## 12. detokenizer 如何生成 text

生成请求会创建 `IncrementalDetokenizer`。

如果：

```text
tokenizer is None（含 sampling_params.detokenize=False）
```

则使用基础 `IncrementalDetokenizer`，只保存 token ids，不生成文本。

否则按 `uses_fast_detokenizer()` 判断：

```text
tokenizer 是 TokenizersBackend
  → FastIncrementalDetokenizer（tokenizers.decoders.DecodeStream）

其他情况
  → SlowIncrementalDetokenizer（Python 侧 detokenize_incrementally）
```

detokenizer 每轮做：

```text
1. 接收 new_token_ids；
2. 增量 decode；
3. 追加到 output_text；
4. 检查 stop strings；
5. 必要时截断 output_text 和 token_ids；
6. 在 get_next_output_text() 中根据 delta / final 输出文本。
```

Fast 路径在 `DecodeStream` 初始化时用 `get_decode_stream_seed()` 只喂 prompt 尾部若干 token，避免 O(prompt) 的首次 decode；遇到 invalid prefix 错误会重建 decode stream。

---

## 13. include_stop_str_in_output 如何生效

`BaseIncrementalDetokenizer` 初始化时读取：

```text
sampling_params.stop
sampling_params.min_tokens
sampling_params.include_stop_str_in_output
```

如果有 stop string 且不包含 stop string：

```text
stop_buffer_length = max_len(stop_strings) - 1
```

流式输出时会暂存末尾字符，避免把可能组成 stop string 的字符提前发给用户。

当 `check_stop_strings()` 命中 stop string：

```text
include_stop_str_in_output=True：
  输出文本截断到 stop string 末尾，stop string 保留。

include_stop_str_in_output=False：
  输出文本截断到 stop string 起点，stop string 不保留。
```

此外，如果 EngineCore 因 stop token 结束：

```text
stop_terminated=True
```

且 `include_stop_str_in_output=False`，最后一个 stop token 不参与 detokenization，但仍会被加入 token id 列表。

`min_tokens` 也参与判定：只有当输出 token 数超过 `min_tokens` 后才开始检查 stop string。

---

## 14. stop string 为什么可能触发 abort

stop string 的检测发生在前端 detokenizer 中。

也就是说：

```text
EngineCore 可能还不知道请求已经应该因为 stop string 停止；
OutputProcessor 在 detokenize 后才发现 stop string。
```

因此 `process_outputs()` 中有这个逻辑：

```text
如果 finish_reason is not None：
  清理请求
  如果 req_state.streaming_input 或 engine_core_output.finished 为 False：
    reqs_to_abort.append(req_id)
```

含义：

```text
前端已经决定输出结束；
但 EngineCore 侧可能还没停止该请求（stop string 是本端发现的），
或者 streaming input 请求后续 chunk 还会再建会话；
需要再通知 EngineCore abort。
```

这就是为什么 `OutputProcessorOutput` 不只返回 `request_outputs`，还返回 `reqs_to_abort`。

---

## 15. LogprobsProcessor 做什么

`LogprobsProcessor` 负责把 EngineCore 的 logprobs tensors/lists 转成 API 侧的 logprobs 结构。

它维护：

```text
tokenizer
logprobs: SampleLogprobs | None
prompt_logprobs: PromptLogprobs | None
cumulative_logprob: float | None
num_logprobs
num_prompt_logprobs
prompt_token_id_logprobs
detokenize_sample_logprobs
```

初始化时根据 sampling params：

```text
num_logprobs = sampling_params.num_logprobs
num_prompt_logprobs = sampling_params.prompt_logprobs
prompt_logprob_start 之前的 prompt 位置先补齐 None
flat_logprobs 决定用 FlatLogprobs 还是 list 容器
```

如果用户没请求 logprobs，对应字段就是 None。

---

## 16. sample logprobs 如何更新

`process_outputs()` 每轮都会调用：

```text
logprobs_processor.update_from_output(engine_core_output, packed_logprobs, output_idx)
```

sample logprobs 来自 `EngineCoreOutputs.packed_logprobs`，按 `output_idx` 切出本 output 的行后调用 `_update_sample_logprobs(logprobs_lists)`。

它会对每个生成位置：

```text
1. 取出 token_ids / logprobs / ranks；
2. 累加 cumulative_logprob；
3. 如果有 tokenizer，非增量地把候选 token ids 转成 token 字符串；
4. 修正 byte fallback / UTF-8 replacement char；
5. append 到 API logprobs 容器。
```

注意：

```text
sampler 会把 sampled token 的 logprob 放在第一位。
```

所以 cumulative logprob 用的是 `logprobs[:, 0]`。

---

## 17. prompt logprobs 如何更新

当 `EngineCoreOutput.new_prompt_logprobs_tensors` 不为空，调用：

```text
_update_prompt_logprobs(prompt_logprobs_tensors)
```

它会：

```text
1. 从 LogprobsTensors 中取 token_ids / logprobs / ranks（转 numpy）；
2. 展平成 token ids 做非增量 detokenize；
3. 按 prompt position 重建 Logprob 容器；
4. 修正 UTF-8 / byte fallback；
5. append 到 self.prompt_logprobs。
```

另有 `prompt_token_id_logprobs`：`EngineCoreOutput.prompt_token_id_logprobs` 会在最终 prefill chunk 上一次性设置，单独进入 `RequestOutput.prompt_token_id_logprobs`。

prompt logprobs 和 sample logprobs 是两条独立链路：

```text
prompt_logprobs → RequestOutput.prompt_logprobs
sample logprobs → CompletionOutput.logprobs
```

---

## 18. DELTA 模式下 logprobs 怎么办

如果 `output_kind == RequestOutputKind.DELTA`：

```text
CompletionOutput.text 只返回新增文本；
CompletionOutput.token_ids 只返回新增 token ids；
CompletionOutput.logprobs 只返回新增 token 对应的 logprobs；
RequestOutput.prompt_logprobs 通过 pop_prompt_logprobs() 一次性返回后清空；
RequestOutput.prompt_token_id_logprobs 通过 pop_prompt_token_id_logprobs() 一次性返回后清空。
```

为什么 prompt logprobs 要 pop？

```text
prompt logprobs 可能跨多个 prefill chunk 聚合；
DELTA 语义下不能每次重复返回全部 prompt logprobs；
因此在合适时机一次性吐出并清空。
```

---

## 19. RequestState.make_request_output 的分支

`make_request_output()` 是从状态生成输出对象的入口。

主要逻辑（注意判定顺序）：

```text
finished = finish_reason is not None
final_only = output_kind == FINAL_ONLY

如果未 finished 且 FINAL_ONLY：
  return None

如果 pooling_output is not None：
  直接返回 PoolingRequestOutput（不受 stream_interval 影响）

如果 stream_interval > 1：
  未达到输出间隔则 return None
  DELTA 模式下只取 sent_tokens_offset 之后的新 token

构造 CompletionOutput
如果没有 parent_req：
  outputs = [completion]
如果有 parent_req：
  交给 ParentRequest.get_outputs() 聚合
  聚合结果为空则 return None
最后构造 RequestOutput
```

这说明：

```text
OutputProcessor 不是每个 engine step 都一定返回用户输出；
它会受 output_kind、stream_interval、parallel sampling 聚合状态影响；
pooling 分支在 stream_interval 之前判定，所以 pooling 不受 token 节流影响。
```

---

## 20. CompletionOutput 如何组装

`_new_completion_output()` 会构造：

```text
CompletionOutput(
  index=request_index,
  text=...,
  token_ids=...,
  routed_experts=...,
  aux_objects=...,
  sampling_mask=...,
  logprobs=...,
  cumulative_logprob=...,
  finish_reason=str(finish_reason) if finished else None,
  stop_reason=stop_reason if finished else None,
  spec_decode_metrics=... if finished else None,
  weight_versions=... if finished else None,
)
```

关键细节：

```text
text 来自 detokenizer.get_next_output_text(finished, delta)

非 DELTA：
  token_ids = detokenizer.output_token_ids

DELTA：
  token_ids = 当前新增 token_ids
  logprobs = logprobs[-num_new_tokens:]（num_new_tokens 为 0 时改用空切片，
             避免 [-0:] 把全部历史带出来）

sampling_mask：
  delta 或 finished 且 sampling_mask_chunks 非空时，
  把各 chunk 的 nested list 拼成 SamplingMask；
  delta 模式下拼完清空。

finished 且 routed_experts_chunks 不为空：
  routed_experts = np.concatenate(chunks, axis=0)
```

因此 `CompletionOutput` 是：

```text
单条 completion 的文本、token、logprobs、采样支持集、结束信息。
```

---

## 21. RequestOutput 如何组装

`_new_request_output()` 会处理 prompt 和 request 级字段。

对 completion 请求：

```text
RequestOutput(
  request_id=external_req_id,
  lora_request=lora_request,
  prompt=prompt,
  prompt_token_ids=prompt_token_ids,
  prompt_logprobs=prompt_logprobs,
  prompt_token_id_logprobs=prompt_token_id_logprobs,
  outputs=list[CompletionOutput],
  finished=finished,
  metrics=copy.copy(stats),
  num_cached_tokens=num_cached_tokens,
  num_cache_creation_tokens=num_cache_creation_tokens,
  kv_transfer_params=kv_transfer_params,
  ec_transfer_params=ec_transfer_params,
)
```

注意：

```text
request_id 使用 external_req_id，
也就是用户传入的 request id，
不是 EngineCore 内部 child request id。

metrics 是 RequestStateStats 的浅拷贝，collect_stats=False 时为 None。
```

如果请求使用 `prompt_embeds` 而没有 prompt token ids：

```text
prompt_token_ids = [0] * len(prompt_embeds)
```

这是为了 API 输出结构仍然有 prompt_token_ids 字段。

---

## 22. PoolingRequestOutput 如何组装

如果 `EngineCoreOutput.pooling_output is not None`，走 pooling 分支。

`make_request_output()` 第一层包装成：

```text
self._new_pooling_output(pooling_output) → PoolingOutput(data=pooling_output)
```

再由 `_new_request_output()` 识别 `PoolingOutput` 并返回：

```text
PoolingRequestOutput(
  request_id=external_req_id,
  outputs=PoolingOutput(data=pooling_output),
  num_cached_tokens=num_cached_tokens,
  prompt_token_ids=prompt_token_ids,
  finished=finished,
  error=error,
)
```

这类请求没有：

```text
detokenizer
logprobs_processor
CompletionOutput
finish text
```

上层如果需要 embedding / classification / scoring，会再从 `PoolingRequestOutput` 转：

```text
EmbeddingRequestOutput.from_base()
ClassificationRequestOutput.from_base()
ScoringRequestOutput.from_base()
```

---

## 23. FinishReason 和 stop_reason 的区别

`FinishReason` 是 `int` 枚举（更紧凑的序列化）：

```text
STOP = 0
LENGTH = 1
ABORT = 2
ERROR = 3
REPETITION = 4
```

`__str__` 映射到外部字符串：

```text
"stop"
"length"
"abort"
"error"
"repetition"
```

它表示结束类别。

`stop_reason` 表示更具体的停止原因：

```text
stop token id
stop string
None
```

典型情况：

| 场景 | finish_reason | stop_reason |
|---|---|---|
| 命中 EOS / stop token | STOP | token id 或 None |
| 命中 stop string | STOP | stop string |
| 达到 max_tokens / max_model_len | LENGTH | None |
| 用户 abort | ABORT | None |
| 内部可重试错误 | ERROR | None |
| 重复模式检测 | REPETITION | None |

`CompletionOutput.finish_reason` 最终是字符串，即 `str(finish_reason)`。

---

## 24. RequestOutputKind 对输出有什么影响

生成请求的输出模式由：

```text
sampling_params.output_kind
```

决定。

典型语义：

```text
CUMULATIVE：
  每轮返回当前为止的完整输出。

DELTA：
  流式返回增量 text / token ids / logprobs。

FINAL_ONLY：
  只在请求完成时返回最终完整输出。
```

`OutputProcessor` 中直接体现为：

```text
未 finished 且 FINAL_ONLY：return None
DELTA：只取新增 token 和新增文本
```

pooling 请求的 `output_kind` 被 `PoolingParams` 强制为 `FINAL_ONLY`。

---

## 25. stream_interval 如何节流输出

`RequestState.stream_interval` 控制每隔多少 token 才输出一次。

引擎级 interval 来自 `scheduler_config.stream_interval`；请求级 `sampling_params.stream_interval` 只能把它抬高，取 `max()`。

如果 `stream_interval > 1`，只有满足以下条件才输出：

```text
1. 请求 finished；
2. 或这是第一个 token（sent_tokens_offset == 0）；
3. 或从上次发送后新增 token 数达到 stream_interval。
```

DELTA 模式下，还会更新：

```text
sent_tokens_offset
```

保证下次只返回后续新增 token。

---

## 26. n > 1 / parallel sampling 如何聚合

如果 `sampling_params.n > 1`，vLLM 会创建 `ParentRequest`。

Parent request 会为每个 child 生成：

```text
child_request_id = f"{index}_{parent_request_id}"
child_sampling_params.n = 1
如果 seed 不为空，每个 child seed = seed + index
```

`ParentRequest.get_child_info(index)` 负责分配，并登记到 `child_requests`。

每个 child 都有自己的 `RequestState`，但共享一个 `ParentRequest`。

当 child 输出 `CompletionOutput` 时：

```text
ParentRequest.get_outputs(child_request_id, completion_output)
```

会根据输出模式决定：

```text
非 FINAL_ONLY：
  streaming 时直接返回当前 child output；
  已经完成并返回过的 child 不再重复输出。

FINAL_ONLY：
  聚合到 output_aggregator[index]；
  直到所有 child 完成（child_requests 为空）才返回完整 outputs。
```

parent 还会用 `observe_prefill()` 记录各 child 的最小 `num_cached_tokens`。

所以用户看到的仍是一个 external request id，对应多个 completion outputs。

---

## 27. RequestOutputCollector 在 AsyncLLM 中做什么

`AsyncLLM` 不能直接从 `process_outputs()` 返回列表，因为每个请求是独立异步 generator。

因此每个请求有一个：

```text
RequestOutputCollector
```

它负责：

```text
OutputProcessor 后台 put(output)
AsyncLLM.generate() 前台 await get() / get_nowait()
```

如果 output_kind 是 DELTA：

```text
collector.aggregate = True
```

当生产速度超过消费速度时，collector 会把多个 `RequestOutput` 合并：

```text
RequestOutput.add(next_output, aggregate=True)
```

这样可以减少队列堆积，并保持 delta 输出语义。

对于 streaming input 请求，使用子类：

```text
StreamingInputOutputCollector
```

它在 chunk 边界（未 finished 但某个 completion 已 finished）处不跨越合并，而是先放进 `_backlog`，逐段吐出。

---

## 28. LLMEngine.step 的同步输出路径

同步 `LLMEngine.step()` 做：

```text
1. outputs = engine_core.get_output()
2. processed_outputs = output_processor.process_outputs(
       outputs.outputs, engine_core_timestamp=outputs.timestamp, ...
   )
3. engine_core.abort_requests(processed_outputs.reqs_to_abort)
4. 记录 stats
5. return processed_outputs.request_outputs
```

这条路径中：

```text
RequestState.queue is None
```

所以 `process_outputs()` 生成的 `RequestOutput` 会直接 append 到返回列表。

---

## 29. AsyncLLM.generate 的异步输出路径

`AsyncLLM.generate()` 做：

```text
1. add_request() 创建 RequestOutputCollector；
2. 后台 output_handler 不断从 EngineCore 拉 outputs；
3. output_handler 调 output_processor.process_outputs()；
4. 因为 RequestState.queue 不为空，RequestOutput 被 put 到 queue；
5. generate() 前台循环 q.get_nowait() or await q.get()；
6. yield RequestOutput；
7. out.finished=True 时结束。
```

后台 `_run_output_handler()` 还会按 chunk 处理 output：

```text
VLLM_V1_OUTPUT_PROC_CHUNK_SIZE
```

避免一次处理太多 outputs 阻塞 event loop。

---

## 30. abort 请求如何产生最终输出

`OutputProcessor.abort_requests()` 会处理 external 或 internal request id。

如果找到对应 `RequestState`，会：

```text
1. 从 request_states 中移除；
2. 标记 LoRA request finished；
3. 生成一个 finish_reason=ABORT 的最终输出；
4. 如果是 AsyncLLM，把 abort output put 到 queue。
```

completion 请求：

```text
pooling_output = None
finish_reason = ABORT
```

pooling 请求（detokenizer is None）：

```text
pooling_output = EMPTY_CPU_TENSOR
finish_reason = ABORT
```

这样前端 generator 可以收到 finished=True 的结束信号。

如果传入的是 parent request id，会先递归 abort 其所有 child。

---

## 31. metrics / num_cached_tokens 从哪里来

`RequestState.stats` 在创建请求时初始化：

```text
RequestStateStats(arrival_time=arrival_time)
```

每轮输出时：

```text
_update_stats_from_output(...)
```

会根据 `EngineCoreOutput` 和 engine core timestamp 更新：

```text
first token latency
last token timestamp
prefill / decode timing
num_generation_tokens
queue / schedule 事件
```

`num_cached_tokens` 来自：

```text
engine_core_output.prefill_stats.num_cached_tokens
```

或 remote prefill 场景下的 `remote_prefill_cached_tokens`；`num_cache_creation_tokens` 同样来自 prefill stats。

只在 request 还处于 prefill 状态（`is_prefilling`）时记录一次，随后把 `is_prefilling` 置 False；streaming input 应用新 chunk 时会重新置 True。

最终它们进入：

```text
RequestOutput.metrics
RequestOutput.num_cached_tokens / num_cache_creation_tokens
PoolingRequestOutput.num_cached_tokens
```

---

## 32. kv_transfer_params / ec_transfer_params 如何进入用户输出

`EngineCoreOutput` 可能携带：

```text
kv_transfer_params
ec_transfer_params
```

`process_outputs()` 读取后传给：

```text
RequestState.make_request_output(..., kv_transfer_params, ec_transfer_params)
```

最终进入：

```text
RequestOutput.kv_transfer_params
RequestOutput.ec_transfer_params
```

这用于 P/D、remote KV transfer / encoder-cache transfer 等场景，让 connector 产生的参数能跟随请求输出返回给调用方。

---

## 33. routed_experts 如何进入 CompletionOutput

如果启用了 routed experts 返回，`EngineCoreOutput.routed_experts` 会在每轮被追加到：

```text
req_state.routed_experts_chunks
```

只有在请求完成时：

```text
finished and routed_experts_chunks
```

才会：

```text
np.concatenate(routed_experts_chunks, axis=0)
```

然后放进：

```text
CompletionOutput.routed_experts
```

如果 detokenizer 命中 stop string 并丢掉了末尾多余的 token，`_trim_surplus_tokens()` 会同步把最后一个 chunk 的尾部裁掉，保持 token 与 experts 对齐。

因此 routed experts 不是每个 streaming chunk 都完整返回，而是在 finish 时汇总。

---

## 34. streaming input 的特殊处理

`RequestState` 还支持 streaming input / resumable request。

如果同一个 request id 再次 `add_request()`，已有 `RequestState` 会走：

```text
_update_streaming_request_state()
```

而不是创建新状态。逻辑分两种：

```text
request.resumable = True：
  构造 StreamingUpdate(prompt, prompt_token_ids, arrival_time)；
  如果 input_chunk_queue 为 None（上一段已结束），立即 apply_streaming_update()
  并新建队列；否则 append 到队列等当前子请求结束。

request.resumable = False（最终空请求，表示输入流结束）：
  如果没有 pending 队列，说明引擎侧已结束：
    _finish_request(req_state)
    queue.put(STREAM_FINISHED) 解阻塞 generate()
  否则把队列最后一项标记 final=True。
```

`apply_streaming_update()` 会拼接 prompt / prompt_token_ids、刷新 prompt_len、重置 arrival_time 与 `is_prefilling`。

当当前 chunk 完成（finish_reason 非空且 streaming_input）：

```text
如果 input_chunk_queue 里还有 update：
  apply_streaming_update(update)
  继续下一段输入
否则：
  input_chunk_queue = None
```

---

## 35. logprobs 数据结构的层次

worker / engine 内部：

```text
LogprobsTensors
  → torch.Tensor
  → 适合 GPU / CPU tensor 传输

LogprobsLists
  → numpy.ndarray
  → 适合 ModelRunnerOutput / EngineCoreOutputs
```

API 输出：

```text
SampleLogprobs
PromptLogprobs
FlatLogprobs
Logprob objects
```

转换发生在：

```text
LogprobsProcessor._update_sample_logprobs()
LogprobsProcessor._update_prompt_logprobs()
```

这一步会把 token id、logprob、rank、decoded token 文本整合成用户能理解的 logprobs。

---

## 36. prompt_embeds 请求的输出处理

如果请求使用 `prompt_embeds`，可能没有原始 `prompt_token_ids`。

但 `RequestOutput` / `PoolingRequestOutput` 需要 prompt token ids 字段。

因此 `_new_request_output()` 中有特殊处理：

```text
if prompt_token_ids is None and prompt_embeds is not None:
  prompt_token_ids = [0] * len(prompt_embeds)
```

这不是说真实 token id 是 0，而是输出结构的占位。

---

## 37. 最容易混淆的点

### 37.1 OutputProcessor 会决定采样结果吗？

不会。

采样结果在 sampler / model runner / scheduler 阶段已经确定。OutputProcessor 只负责转换和呈现。

### 37.2 stop string 是 Scheduler 判断的吗？

不完全是。

stop token / EOS / length 等可以由 EngineCore / Scheduler 标记；但 stop string 需要 detokenized text，因此在 OutputProcessor 的 detokenizer 中检查。

### 37.3 finish_reason 和 stop_reason 是一回事吗？

不是。

```text
finish_reason：结束类别；
stop_reason：具体 stop token id 或 stop string。
```

### 37.4 RequestOutput.request_id 为什么不是内部 req_id？

因为用户应该看到自己传入的 request id。

内部为了 parallel sampling / child request / scheduling 可能改写 request id，最终 `_new_request_output()` 会使用 `external_req_id`。

### 37.5 DELTA 模式下 token_ids 是全量还是增量？

增量。

非 DELTA 模式下返回 detokenizer 当前完整 output token ids。

### 37.6 PoolingRequestOutput 有没有 CompletionOutput？

没有。

Pooling 输出直接是 `PoolingOutput(data=tensor)`，再由上层转成 embedding / classification / scoring 等具体格式。

### 37.7 EngineCoreOutput 里为什么没有 new_logprobs？

sample logprobs 现在由 `EngineCoreOutputs.packed_logprobs` 统一携带，`process_outputs()` 按 output 顺序切片后交给每个请求的 `LogprobsProcessor`。`EngineCoreOutput` 只保留 prompt logprobs 相关张量。

---

## 38. 最终可以记成一张表

| 阶段 | 主要对象 | 核心字段 | 作用 |
|---|---|---|---|
| 采样状态 | `InputBatch` + sampler per-request state | idx_mapping / seq_lens / sampling params | 控制 sampler |
| 采样输出 | `SamplerOutput` | sampled_token_ids / logprobs_tensors / num_sampled | GPU sampler 结果 |
| Worker 输出 | `ModelRunnerOutput` | sampled_token_ids / logprobs / pooler_output | worker 返回给 scheduler |
| Engine 输出 | `EngineCoreOutput` | new_token_ids / finish_reason / stop_reason | OutputProcessor 的输入 |
| 请求状态 | `RequestState` | detokenizer / logprobs_processor / stats | 前端输出状态机 |
| 文本转换 | `IncrementalDetokenizer` | output_text / token_ids / stop strings | token ids → text |
| logprobs 转换 | `LogprobsProcessor` | logprobs / prompt_logprobs / cumulative_logprob | 内部 logprobs → API logprobs |
| 单 completion | `CompletionOutput` | text / token_ids / logprobs / finish_reason | 一个候选输出 |
| 生成请求输出 | `RequestOutput` | prompt / outputs / metrics / finished | 用户可见生成输出 |
| pooling 输出 | `PoolingRequestOutput` | PoolingOutput / prompt_token_ids | embedding / pooling 系列输出 |

---

## 39. 总结

`OutputProcessor` 的主链路可以压缩成：

```text
EngineCoreOutput
  → RequestState
  → detokenizer.update(new_token_ids)
  → stop string check
  → logprobs_processor.update_from_output(packed_logprobs)
  → make_request_output()
      → CompletionOutput
      → RequestOutput
  → finished cleanup / reqs_to_abort
```

如果只记住三句话：

```text
1. OutputProcessor 不决定生成什么 token，它决定 token 如何变成用户可见输出。
2. detokenizer 负责 text / stop string，LogprobsProcessor 负责 logprobs，RequestState 负责流式状态。
3. RequestOutput 使用 external request id，内部 child request / EngineCoreOutput 只是中间执行细节。
```

因此，`RequestOutput` 是整个采样和调度链路的最终 API 表达：

```text
内部的 token ids、logprobs、finish reason、pooling tensor、stats
最终都在 OutputProcessor 这里被整理成用户能消费的输出对象。
```
