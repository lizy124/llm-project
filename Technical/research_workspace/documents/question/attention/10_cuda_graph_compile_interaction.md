# 10. Attention 与 CUDA graph / torch.compile 的关系

源码位置：

- `vllm/config/compilation.py`
- `vllm/config/vllm.py`
- `vllm/forward_context.py`
- `vllm/compilation/cuda_graph.py`
- `vllm/compilation/breakable_cudagraph.py`
- `vllm/compilation/piecewise_backend.py`
- `vllm/v1/worker/gpu/cudagraph_utils.py`
- `vllm/v1/worker/gpu/dp_utils.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/attn_utils.py`
- `vllm/v1/attention/backend.py`
- `vllm/model_executor/layers/attention/attention.py`
- `vllm/model_executor/layers/attention/kv_transfer_utils.py`
- `vllm/v1/worker/gpu/kv_connector.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/base.py`

本文用于梳理 CUDA graph、torch.compile、piecewise compilation 如何影响 attention 执行路径，以及 attention metadata、batch padding、KV cache update、KV connector layer hook、dynamic metadata 对图捕获的约束。前几篇已经分别讲了 metadata builder、attention forward、KV connector；本文把它们放到 “compile / graph capture / replay” 这一层统一看。

---

## 1. 本文要回答的问题

```text
CUDA graph 和 torch.compile 在 vLLM V1 中分别解决什么问题？
FULL / PIECEWISE / NONE cudagraph runtime mode 有什么差异？
FULL_DECODE_ONLY / FULL_AND_PIECEWISE 为什么存在？
Attention backend 的 CUDA graph 支持如何约束全局 cudagraph mode？
ModelRunner 如何决定 cudagraph_mode、padding、BatchExecutionDescriptor、ubatching？
attention metadata 的动态性如何影响 CUDA graph capture？
set_forward_context 如何把 graph 信息传给模型 forward？
CUDAGraphWrapper / BreakableCUDAGraphWrapper 如何 capture / replay？
piecewise compile 和 attention custom op 边界有什么关系？
KV connector 的 layer hook 为什么可能要求 piecewise / eager break？
cudagraph stats 如何回到 ModelRunnerOutput？
```

---

## 2. 一句话回答

CUDA graph / torch.compile 不改变 attention 的语义主链路，但会改变 “模型 forward 被如何包装、哪些 shape 可以复用、哪些 op 必须成为图边界”。

最小链路是：

```text
CompilationConfig
  → cudagraph_mode / compile mode / splitting_ops / capture sizes
  → attention backend builder 声明 AttentionCGSupport
  → GPUModelRunner.initialize_kv_cache()
      → init_attn_backend() 得到 AttentionCGSupportInfo
      → resolve_cudagraph_mode_and_sizes() 解析最终 cudagraph_mode
      → ModelCudaGraphManager(...)

每轮执行：
  SchedulerOutput
    → gather_batch_req_state()
    → dispatch_cg_and_sync_dp()
        → BatchExecutionDescriptor + DPSyncState
    → prepare_inputs() / prepare_attn()
    → model_state.prepare_attn() 构造 padded metadata
    → FULL: cudagraph_manager.run_fullgraph(batch_desc)
    → PIECEWISE: set_forward_context(...) + run_pw_graph(...)
    → NONE: set_forward_context(...) + model(...)
    → Attention.forward()
    → unified_attention_with_output()
    → backend impl.forward(...)
```

如果只记住一句话：

```text
CUDA graph 依赖稳定的 batch descriptor 和 tensor address，torch.compile 依赖稳定的 graph boundary；attention metadata、KV cache update、KV connector hook 这些动态信息必须通过 padding、custom op、piecewise split 或 eager break 被稳定表达。
```

---

## 3. 先区分 compile 和 CUDA graph

### 3.1 torch.compile 解决什么

`torch.compile` / vLLM compile 主要解决：

```text
Python 调度开销；
图级优化；
Inductor 编译；
custom op / fusion / piecewise graph split；
静态 shape specialization；
编译缓存。
```

vLLM 的编译模式定义在 `vllm/config/compilation.py`：

```text
CompilationMode.NONE
  完全 eager。

STOCK_TORCH_COMPILE
  标准 torch.compile。

DYNAMO_TRACE_ONCE
  单次 Dynamo trace。

VLLM_COMPILE
  vLLM 自定义 Inductor backend，支持 caching、piecewise compilation、shape specialization、custom passes。
```

### 3.2 CUDA graph 解决什么

CUDA graph 主要解决：

```text
重复执行同一 shape / 同一地址的 GPU kernel launch overhead。
```

它的限制也更强：

```text
输入输出 tensor 地址要稳定；
kernel launch 序列要稳定；
shape 要匹配 capture key；
不能把不适合 replay 的 host-side side effect 录进图；
动态 metadata / KV transfer 需要小心处理。
```

`CUDAGraphWrapper` 的注释把流程总结成：

```text
1. wrapper 初始化时指定 runtime mode：FULL 或 PIECEWISE；
2. runtime 从 forward context 读取 cudagraph_runtime_mode 和 batch_descriptor；
3. 如果 mode 不匹配或为 NONE，则直接 eager 调用；
4. 如果 mode 匹配，第一次遇到 batch_descriptor 时 capture，之后 replay。
```

### 3.3 两者的关系

可以理解为：

```text
torch.compile 决定“模型图怎么被切分和编译”；
CUDA graph 决定“某个已稳定的执行片段如何 capture / replay”；
piecewise compilation 决定“attention / KV update 这类动态边界是否能成为可 graph 的片段”。
```

所以它们不是二选一，而是叠加关系。

---

## 4. CUDAGraphMode 有哪些模式

定义在 `vllm/config/compilation.py`：

```text
NONE = 0
PIECEWISE = 1
FULL = 2
FULL_DECODE_ONLY = (FULL, NONE)
FULL_AND_PIECEWISE = (FULL, PIECEWISE)
```

附带方法：

```text
decode_mode()            # 分离 routine 时取 tuple[0]，否则返回自身
mixed_mode()             # 分离 routine 时取 tuple[1]，否则返回自身
separate_routine()       # value 是否为 tuple
has_full_cudagraphs()
has_piecewise_cudagraphs()
requires_piecewise_compilation()
without_piecewise()
max_cudagraph_mode()
```

### 4.1 runtime mode 只有三种

`CUDAGraphMode.valid_runtime_modes()` 明确返回：

```text
NONE
PIECEWISE
FULL
```

`ForwardContext.__post_init__()` 会断言：

```text
self.cudagraph_runtime_mode.is_valid_runtime_mode()
```

所以每轮真正执行的 runtime mode 只会是这三种。

### 4.2 FULL

`FULL` 表示把整个模型 forward 作为一个完整 CUDA graph capture / replay 单元。

特点：

```text
要求最强；
shape 和控制流最需要稳定；
attention backend 必须支持对应 batch 形态；
不适合 encoder input 这类需要 eager 更新 cross-attention cache 的 step。
```

### 4.3 PIECEWISE

`PIECEWISE` 表示把模型 forward 切成多个片段，每个片段单独 compile / capture。

特点：

```text
要求相对弱；
attention custom op 可以作为 split boundary；
KV connector layer hook 可以在 eager break 中执行；
更适合 attention backend 不支持 full graph 但可在 piecewise 边界运行的场景。
```

### 4.4 FULL_DECODE_ONLY

```text
uniform decode batch 可以走 FULL；
mixed prefill/decode batch 不走 graph。
```

它存在的原因是很多 backend 只支持 decode-only full graph，不支持 mixed batch full graph。

### 4.5 FULL_AND_PIECEWISE

```text
FULL_AND_PIECEWISE = (FULL, PIECEWISE)
uniform decode batch 走 FULL；
mixed batch 走 PIECEWISE。
```

这是一个折中模式：

```text
decode 热路径尽量 full graph；
prefill / mixed 动态路径退到 piecewise。
```

---

## 5. AttentionCGSupport：backend 如何声明 CUDA graph 能力

定义在 `vllm/v1/attention/backend.py`：

```text
ALWAYS = 3
  Cudagraph always supported; supports mixed-prefill-decode。

UNIFORM_BATCH = 2
  只支持 query length 一致的 batch，可用于 spec decode。

UNIFORM_SINGLE_TOKEN_DECODE = 1
  只支持 query_len == 1 的 uniform decode。

NEVER = 0
  不支持 CUDA graph。
```

每个 `AttentionMetadataBuilder` 有：

```text
_cudagraph_support
get_cudagraph_support(vllm_config, kv_cache_spec)
get_varlen_cudagraph_max_query_len(vllm_config, kv_cache_spec)
```

这说明：

```text
CUDA graph 支持能力不是由 Attention impl 单独决定，而是由 metadata builder 声明。
```

原因是 graph 能不能捕获，不只看 kernel，还要看 metadata build 后的执行计划是否稳定。

---

## 6. GPUModelRunner 如何收集 backend CUDA graph 能力

入口是 `GPUModelRunner.initialize_kv_cache()`：

```text
self.attn_groups, attn_cg_support, self.kernel_block_sizes = init_attn_backend(
    self.kv_cache_config,
    self.vllm_config,
    self.device,
    draft_layer_names=...,
    no_attn_metadata_layer_names=...,
)
```

### 6.1 遍历所有 attention backend

`init_attn_backend()` 先按 KV cache group 发现 attention groups，再为每个 group 创建 metadata builders，最后调用：

```text
get_attn_cg_support(attn_groups, vllm_config)
```

`get_attn_cg_support()` 对每个 group 的 builder 调用：

```text
builder.get_cudagraph_support(vllm_config, group.kv_cache_spec)
```

### 6.2 取最弱支持等级

`get_attn_cg_support()` 维护：

```text
min_cg_support = AttentionCGSupport.ALWAYS
min_cg_attn_backend = None
```

遇到更低等级时替换，最终返回：

```text
AttentionCGSupportInfo(min_cg_support, min_cg_attn_backend)
```

这意味着：

```text
一个模型有多个 attention group 时，全局 cudagraph mode 受最弱 backend 约束。
```

此外，encoder-only 等额外 attention group 会通过：

```text
attn_cg_support.narrow(additional_support, backend_name)
```

继续收紧最弱等级。

### 6.3 交给 CompilationConfig resolve

```text
cudagraph_mode = self.compilation_config.resolve_cudagraph_mode_and_sizes(
    attn_cg_support.min_cg_support,
    attn_cg_support.min_cg_attn_backend,
    self.decode_query_len,
    kv_cache_config=self.kv_cache_config,
    max_num_reqs=self.max_num_reqs,
    is_profiling=is_profiling,
    piecewise_capture_available=piecewise_capture_available,
)
```

随后构造：

```text
self.cudagraph_manager = ModelCudaGraphManager(
    self.vllm_config,
    self.device,
    cudagraph_mode,
    decode_query_lens=self.vllm_config.get_decode_cudagraph_query_lens(
        self.decode_query_len
    ),
    lora_capture_cases=self.lora_capture_cases,
    varlen_decode=self.adaptive_verification is not None,
    ubatch_runner=self.ubatch_runner,
)
```

---

## 7. resolve_cudagraph_mode_and_sizes() 如何降级

入口：`vllm/config/compilation.py`

它根据：

```text
用户配置的 cudagraph_mode；
最弱 attention backend 的 AttentionCGSupport；
spec decode 的 uniform_decode_query_len；
splitting_ops 是否包含 attention；
CompilationMode 是否 VLLM_COMPILE；
Mamba cache blocks；
piecewise capture 是否可用；
```

决定最终模式。

### 7.1 mixed batch full graph 不被支持时

如果用户希望 mixed batch 走 FULL，但最弱 backend 不是 `ALWAYS`：

```text
cudagraph_mode.mixed_mode() == FULL
and min_cg_support != ALWAYS
```

处理逻辑：

```text
如果 min_cg_support == NEVER：直接报错，建议 PIECEWISE；
如果 splitting_ops_contain_attention()：降为 FULL_AND_PIECEWISE；
否则降为 FULL_DECODE_ONLY。
```

### 7.2 decode full graph 也不支持时

如果 decode FULL 也不支持：

```text
cudagraph_mode.decode_mode() == FULL
and min_cg_support == NEVER
```

处理逻辑：

```text
如果 CompilationMode.VLLM_COMPILE 且
   splitting_ops_contain_attention() 或 use_inductor_graph_partition：
  降为 PIECEWISE；
否则降为 NONE。
```

### 7.3 spec decode 的特殊限制

spec decode 下：

```text
uniform_decode_query_len > 1
```

如果 decode FULL 开启，且最弱 backend 低于 `UNIFORM_BATCH`：

```text
有 splitting_ops：降为 PIECEWISE；
否则：降为 NONE。
```

### 7.4 piecewise capture 不可用时

如果模型既没有 compiled submodule，也没有 breakable CUDA graph：

```text
piecewise_capture_available = False
```

而解析结果需要 PIECEWISE，则：

```text
FULL_AND_PIECEWISE → FULL_DECODE_ONLY
PIECEWISE → NONE
```

日志会提示 Overriding to 降级后的模式。

### 7.5 Mamba cache blocks 限制

Mamba 模型使用 FULL decode cudagraph 时，每个 decode sequence 需要一个 Mamba cache block。

如果：

```text
max_num_reqs > kv_cache_config.num_blocks
```

会报错，要求降低 `max_num_seqs` 或增加 `gpu_memory_utilization`。

---

## 8. CudaGraphManager 如何生成 runtime mode 和 BatchExecutionDescriptor

定义在 `vllm/v1/worker/gpu/cudagraph_utils.py`。

它是运行时 graph 选择的核心。

源码注释说明：

```text
uniform decode batches of query length q 使用 n 个 request 的 graph，
n 来自 decode_request_sizes；
其他 batch（或 varlen_decode 场景）使用 token-keyed graph，
token 数来自 prefill_cudagraph_capture_token_sizes。
```

### 8.1 capture candidates 何时初始化

`CudaGraphManager.__init__()` 调用 `_init_candidates()`。

如果 cudagraph disabled：

```text
_init_candidates() 直接 return
```

否则会：

```text
1. 读取 prefill_cudagraph_capture_token_sizes；
2. 读取 decode_cudagraph_capture_request_sizes（或 decode_request_sizes）；
3. 用 decode_cudagraph_capture_shapes() 生成 (num_reqs, query_len) uniform decode shapes；
4. 生成 varlen decode 的 token-keyed descriptors；
5. 为 mixed mode 生成 token-keyed descriptors；
6. 为 DBO 生成 num_ubatches > 1 的 twin descriptors。
```

### 8.2 BatchExecutionDescriptor 包含什么

```text
cg_mode
num_tokens
num_reqs          # None 表示 PIECEWISE 不需要 request padding
uniform_token_count
max_query_len
num_active_loras
num_ubatches
```

注意它与 `ForwardContext.batch_descriptor` 使用的 `BatchDescriptor` 不是同一个类：

```text
BatchExecutionDescriptor：调度侧描述（含 cg_mode、num_ubatches）
BatchDescriptor：forward context 侧 key（num_tokens、num_reqs、uniform、num_active_loras）
```

### 8.3 PIECEWISE 会放松 num_reqs / uniform

`_init_candidates()` 中，对 token-keyed mixed mode：

```text
num_reqs = None
```

含义是：

```text
piecewise cudagraph 更关注 token shape；
不要求 request 数和 uniform decode 形态完全固定。
```

注释还说明：

```text
For breakable PW graphs, break-point kernels read the real batch from the forward context;
in-graph kernels handle token padding from the padded slot_mapping (rows with slot == -1).
```

### 8.4 dispatch() 的运行时决策

入口：`CudaGraphManager.dispatch()`

```text
effective_loras = self._resolve_effective_loras(num_active_loras)
if self._graphs_captured and num_tokens > 0:
    candidates = self._candidates.get((num_tokens, effective_loras), [])
    if uniform_token_count is not None:
        decode_descs = self._decode_descs.get(
            (uniform_token_count, effective_loras, num_ubatches), []
        )
        n = cdiv(num_tokens, uniform_token_count)
        if n < len(decode_descs):
            candidates = [decode_descs[n], *candidates]
    for desc in candidates:
        if _is_compatible(...):
            return desc
return BatchExecutionDescriptor(
    cg_mode=CUDAGraphMode.NONE,
    num_tokens=num_tokens,
    num_reqs=num_reqs,
    num_active_loras=effective_loras,
    num_ubatches=num_ubatches,
)
```

`_is_compatible()` 检查：

```text
uniform_token_count 匹配（None 表示任意）
max_query_len 是上界
num_reqs 足够覆盖
num_tokens 足够覆盖
num_active_loras 相等
num_ubatches 相等
```

都不匹配则 NONE。

---

## 9. execute_model 每轮如何决定执行形态

入口：`GPUModelRunner.execute_model()`

顺序是：

```text
kv_connector.handle_preemptions()
update requests / block tables
gather_batch_req_state()
dispatch_cg_and_sync_dp()
prepare_inputs()
prepare_attn()
model_state.prepare_attn()
kv_connector.pre_forward()
run_fullgraph / run_pw_graph / model
kv_connector.finish_forward()
```

### 9.1 计算 batch 形状

```text
num_reqs = len(scheduler_output.num_scheduled_tokens)
num_toks = scheduler_output.total_num_scheduled_tokens
max_query_len = max(scheduler_output.num_scheduled_tokens.values())
batch_req_state, uniform_tok_count = gather_batch_req_state(...)
```

如果 `batch_req_state.decode_graph_eligible` 为 False：

```text
max_query_len = None
```

避免一个短 prefill 被误选进 varlen decode graph。

### 9.2 encoder input 会强制 eager

encoder-decoder 模型本轮调度了 encoder inputs 时：

```text
skip_compiled = True
```

随后：

```text
dispatch_cg_and_sync_dp(..., need_eager=is_profile or skip_compiled, ...)
```

原因写在注释里：

```text
Encoder-decoder models such as Whisper should run eager/non-compiled
when encoder inputs are scheduled, because this step updates
cross-attention cache with dynamic encoder outputs.
```

### 9.3 DP 同步

`dispatch_cg_and_sync_dp()` 位于 `vllm/v1/worker/gpu/dp_utils.py`：

```text
dp_size == 1
  → 本地 dispatch，必要时（all-reduce-overlap）拆 ubatch 并走 NONE。

dp_size > 1
  → 通过 collective / sync_cudagraph_and_dp_padding
    让所有 rank 选中同一个 BatchExecutionDescriptor 与 padding。
```

### 9.4 cudagraph_stats

如果启用：

```text
observability_config.cudagraph_metrics
```

会构造：

```text
cudagraph_stats = make_cudagraph_stats(batch_desc, num_toks)
```

`make_cudagraph_stats()` 生成：

```text
CUDAGraphStat(
  num_unpadded_tokens=num_tokens,
  num_padded_tokens=batch_desc.num_tokens,
  num_paddings=batch_desc.num_tokens - num_tokens,
  runtime_mode=str(batch_desc.cg_mode),
)
```

---

## 10. FULL graph 下为什么需要 padding

CUDA graph replay 要求 shape / address / launch pattern 稳定。

所以运行时真实 token 数：

```text
num_tokens
```

会被 dispatcher pad 到某个 capture size：

```text
batch_desc.num_tokens
```

然后后续所有 attention 相关张量都要按 padded shape 准备。

在 `InputBatch` 中表现为：

```text
num_tokens_after_padding
num_reqs_after_padding
is_padding
```

`prepare_attn()` 使用：

```text
block_tables.gather_block_tables(..., num_reqs_padded=num_reqs_after_padding)
block_tables.compute_slot_mappings(..., num_tokens_padded=num_tokens_after_padding)
```

常见安全填充：

```text
block_table padded rows 填 NULL_BLOCK_ID；
slot_mapping padded token 填 PAD_SLOT_ID（-1）；
query_start_loc 保持非递减；
is_padding 标记 padded 行。
```

后端在 forward 中通常依赖：

```text
attn_metadata.num_actual_tokens
```

裁掉真实 token 区域，避免把 padding 当成真实 token。

注意 `NULL_BLOCK_ID` 是 0，不是 -1。

---

## 11. build_for_cudagraph_capture() 的作用

`AttentionMetadataBuilder` 提供：

```text
build_for_cudagraph_capture(common_attn_metadata)
```

默认实现只是：

```text
return self.build(
    common_prefix_len=0, common_attn_metadata=common_attn_metadata
)
```

为什么需要这个接口？

```text
普通 build 可能做动态 plan、动态 mask、CPU/GPU sync；
CUDA graph capture 希望 metadata shape 更固定；
某些 backend 可以 override 这个方法，构造更 graph-safe 的 metadata。
```

ModelRunner 侧通过：

```text
AttentionGroup.build_metadata_for_cudagraph_capture(common_attn_metadata, ubatch_idx)
```

调用 builder 的该方法；普通路径则调用：

```text
AttentionGroup.build_metadata(common_attn_metadata, ubatch_idx, **extra_kwargs)
```

`build_attn_metadata()` 在 `for_cudagraph_capture=True` 时选择前者，否则选择后者。

---

## 12. set_forward_context 如何传递 graph 信息

`ForwardContext` 定义在 `vllm/forward_context.py`。

和 CUDA graph 相关的字段：

```text
no_compile_layers
attn_metadata
slot_mapping
dp_metadata
cudagraph_runtime_mode: CUDAGraphMode
batch_descriptor: BatchDescriptor | None
ubatch_slices: UBatchSlices | None
is_padding: torch.Tensor | None
skip_compiled: bool
```

`set_forward_context()` 的参数是：

```text
attn_metadata
vllm_config
num_tokens=None
num_tokens_across_dp=None
cudagraph_runtime_mode=CUDAGraphMode.NONE
batch_descriptor=None
ubatch_slices=None
slot_mapping=None
skip_compiled=False
is_padding=None
```

当：

```text
num_tokens is not None
```

会自动补：

```text
batch_descriptor = batch_descriptor or BatchDescriptor(num_tokens=num_tokens)
```

如果调用方已经传入更完整的 descriptor，就使用调用方的。

`BatchDescriptor` 的字段是：

```text
num_tokens
num_reqs
uniform
num_active_loras
```

这就是 CUDAGraphWrapper 和 Attention.forward 能感知当前 graph 状态的通道。

---

## 13. GPUModelRunner.execute_model 中的 forward context

FULL 路径不经过 `set_forward_context()`：metadata 在 capture 时已经绑定到图内，运行时只需：

```text
self.kv_connector.pre_forward(scheduler_output, input_batch, attn_metadata=attn_metadata)
model_output = self.cudagraph_manager.run_fullgraph(batch_desc)
```

非 FULL 路径（PIECEWISE / eager）：

```text
batch_descriptor = BatchDescriptor(
    num_tokens=input_batch.num_tokens_after_padding,
    num_active_loras=batch_desc.num_active_loras,
)

with set_forward_context(
    attn_metadata,
    self.vllm_config,
    num_tokens=input_batch.num_tokens_after_padding,
    cudagraph_runtime_mode=batch_desc.cg_mode,
    num_tokens_across_dp=dp_sync_state and dp_sync_state.num_tokens_across_dp,
    batch_descriptor=batch_descriptor,
    ubatch_slices=ubatch_slices,
    slot_mapping=slot_mappings_by_layer,
    skip_compiled=skip_compiled,
    is_padding=input_batch.is_padding,
):
    self.kv_connector.pre_forward(scheduler_output, input_batch, attn_metadata=attn_metadata)
    if ubatch_state is not None:
        model_output = self.ubatch_runner.run(self.model, model_inputs, ubatch_state)
    elif batch_desc.cg_mode == CUDAGraphMode.PIECEWISE:
        model_output = self.cudagraph_manager.run_pw_graph(self.model, model_inputs)
    else:
        model_output = self.model(**model_inputs)
```

几个关键点：

```text
num_tokens 使用 padded token 数；
cudagraph_mode 是本轮 runtime mode，不一定等于用户配置；
batch_descriptor 是 dispatcher 归一化后的 capture/replay key；
slot_mapping 也已经按 padded / ubatch 情况处理；
skip_compiled 时绕过 compiled model call。
```

`pre_forward()` 在两种路径下都位于 model forward 之前，但只有非 FULL 路径处于 `set_forward_context()` 作用域内；FULL 路径走图内已捕获的 forward context。

---

## 14. CUDAGraphWrapper 如何 capture / replay

入口：`vllm/compilation/cuda_graph.py`

### 14.1 运行时 dispatch

`CUDAGraphWrapper.__call__()` 会读取：

```text
forward_context.batch_descriptor
forward_context.cudagraph_runtime_mode
```

如果：

```text
没有 forward context；
runtime mode 是 NONE；
runtime mode 和 wrapper 自己的 mode 不匹配；
```

则直接调用原始 runnable。

### 14.2 第一次遇到 key：capture

如果该 `BatchDescriptor` 没有 entry，就创建 entry。

如果 entry 还没有 cudagraph，就：

```text
记录输入 tensor addresses
创建 torch.cuda.CUDAGraph
在 capture_pool + torch.cuda.graph(...) 中运行 runnable
保存 output weak ref
保存 cudagraph
```

### 14.3 后续相同 key：replay

如果 entry 已有 cudagraph：

```text
DEBUG 下检查输入地址是否一致；
同步 offloader；
entry.cudagraph.replay();
return entry.output
```

关键限制：

```text
CUDA graph replay 不重新追踪 Python；
它假设输入地址和 capture 时一致；
BatchDescriptor 是选择 graph 的 key。
```

### 14.4 ModelRunner 侧的直接 replay

`ModelCudaGraphManager` 自己保存 `BatchExecutionDescriptor → torch.cuda.CUDAGraph` 映射：

```text
capture(create_forward_fn)  # 捕获 PIECEWISE 再 FULL
run_fullgraph(desc)         # FULL replay，返回 hidden states
```

它不依赖 `CUDAGraphWrapper` 的 forward-context 匹配逻辑，而是由 runner 在 `execute_model()` 里显式选择。

---

## 15. BreakableCUDAGraphWrapper 和 eager break

Breakable CUDA graph 是为了处理 “图中间需要 eager side effect” 的情况。

典型 side effect：

```text
KV connector.wait_for_layer_load(layer_name)
KV connector.save_kv_layer(layer_name, kv_cache, attn_metadata)
```

这些操作不能简单录入 CUDA graph replay，否则可能 replay 时 hang 或重复执行错误的 host-side 行为。

### 15.1 eager_break_during_capture

定义在 `vllm/compilation/breakable_cudagraph.py`。

装饰器语义：

```text
正常情况下直接运行函数；
如果处于 BreakableCUDAGraphCapture 中：
  结束当前 graph segment；
  eager 运行这个函数；
  记录 replay callable；
  开启新 graph segment。
```

如果当前 `cudagraph_runtime_mode == FULL`，装饰器直接运行函数，不做 break。

### 15.2 装饰器顺序为什么重要

源码注释明确要求：

```python
@eager_break_during_capture   # outermost
@maybe_transfer_kv_layer
def unified_attention_with_output(...):
    ...
```

原因是：

```text
maybe_transfer_kv_layer 引入 host-side side effect；
这些 side effect 必须在 eager segment 中运行；
不能被录进 cudagraph。
```

实际 attention custom op 也是这样写的：

```text
@eager_break_during_capture
@maybe_transfer_kv_layer
def unified_attention_with_output(...)
```

MLA 的 `unified_mla_attention_with_output` 同样使用这两个装饰器。

### 15.3 BreakableCUDAGraphCapture 的执行方式

`BreakableCUDAGraphCapture.add_eager()` 会：

```text
_end_segment()
result = fn()
segments.append(fn)
_begin_segment()
```

replay 时按 segments 顺序执行：

```text
breakable graph = graph segment + eager segment + graph segment + ...
```

`is_breakable_cudagraph_enabled()` 的判定顺序是：

```text
CompilationConfig.use_breakable_cudagraph 显式设置时用它；
否则回退到环境变量 VLLM_USE_BREAKABLE_CUDAGRAPH。
```

---

## 16. unified_attention_with_output 是 attention 的 compile / graph 边界

定义在 `vllm/model_executor/layers/attention/attention.py`。

它是一个 custom op，并注册为：

```text
op_name="unified_attention_with_output"
mutates_args=["output", "output_block_scale"]
```

它内部做：

```text
get_attention_context(layer_name)
  → attn_metadata
  → self / Attention layer
  → kv_cache
  → layer_slot_mapping

self.impl.forward(
  self, query, key, value, kv_cache, attn_metadata,
  output=output, output_scale=..., output_block_scale=...
)
```

它成为边界的原因：

```text
1. attention backend 内部高度动态；
2. attn_metadata 是 Python / dataclass / tensor 混合结构；
3. KV cache update / connector hook 可能有 side effect；
4. output 是外部传入并原地写入，方便 custom op 和 cudagraph replay。
```

---

## 17. unified_kv_cache_update 和 ordering dependency

有些 backend：

```text
forward_includes_kv_cache_update = False
```

这时 `Attention.forward()` 会先调用：

```text
unified_kv_cache_update(key, value, layer_name)
```

然后再调用：

```text
unified_attention_with_output(..., kv_cache_dummy_dep=...)
```

`kv_cache_dummy_dep` 的注释说明：

```text
它不被使用，但作为数据依赖，确保 torch.compile 保持 KV cache update 在 attention forward 之前。
```

`unified_kv_cache_update` 也是 custom op：

```text
op_name="unified_kv_cache_update"
mutates_args=[]
```

`Attention.forward()` 有两条调用路径：

```text
use_direct_call=True
  → unified_kv_cache_update(...) / unified_attention_with_output(...)

use_direct_call=False
  → torch.ops.vllm.unified_kv_cache_update(...)
    torch.ops.vllm.unified_attention_with_output(...)
```

其中：

```text
self.use_direct_call = not current_platform.opaque_attention_op()
```

编译配置里也会把 KV cache update op 纳入 splitting 判断：

```text
vllm::unified_kv_cache_update
vllm::unified_mla_kv_cache_update
```

---

## 18. piecewise compile 与 splitting_ops

`CompilationConfig` 里有：

```text
splitting_ops
```

它表示哪些 op 用作 graph split boundary。

### 18.1 attention ops 是否被 piecewise 编译

判断函数：

```text
splitting_ops_contain_attention()
is_attention_compiled_piecewise()
```

`splitting_ops_contain_attention()` 的逻辑：

```text
splitting_ops is not None
and all(op in splitting_ops for op in _attention_ops)
```

`is_attention_compiled_piecewise()` 进一步要求：

```text
如果使用 Inductor graph partition：需要 inductor backend 且 compilation mode != NONE；
否则需要 CompilationMode.VLLM_COMPILE。
```

### 18.2 空 splitting_ops 会影响 PIECEWISE

`set_splitting_ops_for_v1()` 中，如果 piecewise cudagraph 配置了但 splitting_ops 为空：

```text
cudagraph_mode == PIECEWISE          → 降为 NONE
cudagraph_mode == FULL_AND_PIECEWISE → 降为 FULL_DECODE_ONLY
```

含义是：

```text
没有 split boundary，就没有真正的 piecewise graph。
```

### 18.3 PiecewiseBackend 做什么

`PiecewiseBackend` 定义在 `vllm/compilation/piecewise_backend.py`。

它处理：

```text
1. 拿到某个 FX subgraph；
2. 根据 compile ranges / compile sizes 编译多个 shape range；
3. runtime 根据输入 shape dispatch 到对应 compiled runnable；
4. 支持从 cache / AOT artifacts 加载预编译 callable。
```

这和 CUDA graph 的关系是：

```text
piecewise compile 先把模型拆成可编译片段；
piecewise cudagraph 再对这些片段按 BatchDescriptor / BatchExecutionDescriptor capture / replay。
```

`CudaGraphManager.run_pw_graph()` 根据 `use_breakable_cg` 选择：

```text
默认：return model(**model_inputs)         # torch-compiled piecewise cudagraph
breakable：return self.breakable_cg_runner(**model_inputs)
```

---

## 19. KV connector 为什么影响 CUDA graph / compile

KV connector 有两层 hook。

### 19.1 forward 外层 connector context

`KVConnector` / `ActiveKVConnector` 在 `execute_model()` / `sample_tokens()` 中管理整个 step：

```text
handle_preemptions()
pre_forward(scheduler_output, input_batch, attn_metadata)
finish_forward()
post_forward(finished_req_ids, defer_finalize)
finalize_step()
```

这要求 forward context 中有：

```text
attn_metadata
slot_mapping
cudagraph_runtime_mode
batch_descriptor
is_padding
```

因为 connector 可能要根据当前 layer / metadata load 或 save KV。

### 19.2 attention layer 内层 hook

`maybe_transfer_kv_layer` 包住 `unified_attention_with_output()` / `unified_mla_attention_with_output()`。

它在 attention 前后执行：

```text
connector.wait_for_layer_load(layer_name)
result = attention(...)
connector.save_kv_layer(layer_name, kv_cache, attn_metadata)
```

这些是 host-side / communication side effect，不适合直接录进 monolithic CUDA graph。

### 19.3 requires_piecewise_for_cudagraph

在 `VllmConfig` 初始化中，会检查 connector class：

```text
connector_cls.requires_piecewise_for_cudagraph(
    self.kv_transfer_config.kv_connector_extra_config
)
```

为 True 时会 warning，提示需要 PIECEWISE CUDA graph。

例如 LMCache connector 实现了该方法。

直观理解：

```text
如果 connector 的 layerwise load/save 必须在 attention 边界外以 eager 方式执行，
就需要 piecewise / breakable graph，而不能简单 full graph replay。
```

---

## 20. ModelRunner 何时创建 / 使用 CUDA graph manager

`GPUModelRunner` 在 `initialize_kv_cache()` 中根据最终 `cudagraph_mode` 构造：

```text
self.cudagraph_manager = ModelCudaGraphManager(...)
```

随后在 `capture_model()` 中捕获：

```text
self.cudagraph_manager.capture(
    self.model,
    self.model_state,
    self.input_buffers,
    self.intermediate_tensors,
    self.block_tables,
    self.attn_groups,
    self.kv_cache_config,
    pcp_manager=self.pcp_manager,
    use_aux_hidden_state_outputs=self.use_aux_hidden_state_outputs,
    lora_capture_hook=...,
    pp_handler=self.pp_handler,
)
```

`ModelCudaGraphManager.capture()` 会检查：

```text
cudagraph_mode.has_piecewise_cudagraphs()
and not (use_breakable_cg or has_compiled_submodule(model))
  → raise RuntimeError，提示设置 VLLM_USE_BREAKABLE_CUDAGRAPH 或 NONE/FULL
```

这说明：

```text
是否能用 PIECEWISE，不只看用户配置；
还看模型是否被 torch.compile，或是否启用 breakable CUDA graph。
```

---

## 21. UBatch / microbatch 和 CUDA graph

如果启用 ubatching，runner 使用 `UBatchRunner`：

```text
ubatch_state = self.ubatch_runner.prepare(...)
model_output = self.ubatch_runner.run(self.model, model_inputs, ubatch_state)
```

`UBatchRunner` 位于 `vllm/v1/worker/gpu/ubatch_utils.py`，它维护：

```text
forward_contexts: list[ForwardContext]
compute_stream
comm_stream
capture_stream
```

对 attention metadata：

```text
ubatch_slices 会让 attn_metadata / slot_mapping 变成 list[dict[layer_name, ...]]；
set_forward_context 会把 ubatch_slices 放入 ForwardContext；
每个 ubatch 只看到自己的 token slice。
```

`CudaGraphManager` 的 `BatchExecutionDescriptor.num_ubatches` 表示 batch 被切成几个 microbatch：

```text
num_ubatches == 1：不切分
num_ubatches > 1：DBO，只支持 FULL CUDA graph
```

这点和前文 `06_attention_forward_flow.md` 中 UBatch 部分衔接。

---

## 22. attention metadata 动态性如何被 graph-safe 表达

attention metadata 很动态：

```text
query_start_loc
seq_lens
block_table
slot_mapping
positions
max_query_len
max_seq_len
prefill/decode split
spec decode logits indices
encoder seq lens
DCP local seq lens
multimodal prefix 范围
```

CUDA graph 不能要求这些业务值完全不变，但要求：

```text
shape 稳定；
tensor address 稳定；
control-flow / launch pattern 稳定；
padded 区域安全；
backend 能用 tensor 内容表达动态信息，而不是捕获时固定 Python 分支。
```

vLLM 的做法是：

```text
1. 用 BatchExecutionDescriptor / BatchDescriptor 选择 capture shape；
2. 用 padding 把 token / request 数补到 capture size；
3. 用 CommonAttentionMetadata 保存 padded tensor；
4. 用 num_actual_tokens 区分真实 token 和 padded token；
5. builder 可用 build_for_cudagraph_capture 构造 graph-safe metadata；
6. attention custom op 作为 compile / eager break 边界；
7. backend 自己声明能支持哪类 graph batch。
```

---

## 23. 为什么 attention 的动态路径不能简单塞进 FULL graph

当前代码没有 cascade attention，因此也不存在“cascade 禁用 FULL”的逻辑。

真正导致本轮不走 FULL 的情况是：

```text
need_eager = is_profile or skip_compiled
```

即：

```text
内存 profiling / dummy run；
encoder-decoder 本轮调度了 encoder inputs（需要 eager 更新 cross-attention cache）。
```

此外，如果最弱 attention backend 的 `AttentionCGSupport` 低于请求模式，`resolve_cudagraph_mode_and_sizes()` 会降级：

```text
mixed FULL 不支持 → FULL_AND_PIECEWISE / FULL_DECODE_ONLY
decode FULL 不支持 → PIECEWISE / NONE
spec decode 需要 UNIFORM_BATCH
```

所以：

```text
attention 仍然可以正常执行；
只是本轮可能降级为 PIECEWISE 或 NONE。
```

---

## 24. cudagraph stats 如何回到输出

`make_cudagraph_stats()` 生成 `CUDAGraphStat`。

字段定义在 `vllm/compilation/cuda_graph.py`：

```text
num_unpadded_tokens
num_padded_tokens
num_paddings
runtime_mode
```

生成类模型中，`cudagraph_stats` 会被保存进 `ExecuteModelState`，后续 `sample_tokens()` 构造 `ModelRunnerOutput` 时带回：

```text
ModelRunnerOutput(
    ...
    cudagraph_stats=cudagraph_stats,
)
```

日志聚合由 `CUDAGraphLogging` 完成：

```text
Unpadded Tokens
Padded Tokens
Num Paddings
Runtime Mode
Count
```

---

## 25. 一个完整例子：普通 decode FULL cudagraph

假设：

```text
backend 支持 UNIFORM_SINGLE_TOKEN_DECODE；
cudagraph_mode = FULL_DECODE_ONLY 或 FULL；
本轮是纯 decode；
每个 request 1 个 token；
没有 encoder input；
没有需要 eager break 的 connector。
```

链路：

```text
1. gather_batch_req_state()
   uniform_decode_query_len = 1
   num_tokens = num_reqs

2. dispatch_cg_and_sync_dp()
   uniform_tok_count == decode_query_len
   CudaGraphManager.dispatch() 找到 FULL BatchExecutionDescriptor
   num_tokens 被 pad 到 capture size

3. prepare_inputs() / prepare_attn()
   num_tokens_after_padding / num_reqs_after_padding 进入 InputBatch
   padded rows / padded slots 安全填充

4. model_state.prepare_attn()
   构造 padded attention metadata

5. kv_connector.pre_forward(...)
   FULL 路径不需要 set_forward_context

6. cudagraph_manager.run_fullgraph(batch_desc)
   第一次 capture；之后相同 descriptor replay

7. Attention.forward()
   通过 custom op 调 backend impl.forward
```

结果：

```text
decode 热路径减少 Python 和 kernel launch overhead。
```

---

## 26. 一个完整例子：mixed batch 降为 FULL_AND_PIECEWISE

假设：

```text
用户配置 FULL；
backend 支持 UNIFORM_SINGLE_TOKEN_DECODE，但不支持 mixed batch full graph；
attention splitting_ops 存在；
本轮有 prefill + decode mixed batch。
```

resolve 阶段：

```text
mixed_mode FULL 不满足 min_cg_support == ALWAYS；
因为 splitting_ops_contain_attention() 为 True；
最终 cudagraph_mode = FULL_AND_PIECEWISE。
```

运行时：

```text
pure decode batch：dispatch 到 FULL；
mixed batch：dispatch 到 PIECEWISE；
如果没有匹配 key：fallback NONE。
```

这就是 `FULL_AND_PIECEWISE` 的价值：

```text
decode 用最强 full graph；
mixed 动态 batch 用 piecewise 保留部分 graph 优化。
```

---

## 27. 一个完整例子：KV connector + breakable graph

假设启用 KV connector，并且 connector 有 layerwise load/save。

attention custom op 上有：

```text
@eager_break_during_capture
@maybe_transfer_kv_layer
```

运行时：

```text
1. BreakableCUDAGraphWrapper 开始 capture graph segment。
2. 执行到 unified_attention_with_output。
3. eager_break_during_capture 结束当前 graph segment。
4. maybe_transfer_kv_layer 在 eager 段执行 wait_for_layer_load。
5. attention impl.forward 执行。
6. maybe_transfer_kv_layer 执行 save_kv_layer。
7. 开启下一个 graph segment。
8. replay 时按 segments 顺序执行：graph → eager attention/hook → graph。
```

关键点：

```text
KV connector side effect 不会被错误录进 monolithic CUDA graph；
attention op 成为 eager break 边界；
仍然保留 attention 前后其他片段的 graph replay 能力。
```

---

## 28. 容易疑惑的点

### 28.1 cudagraph_mode 配置值等于每轮 runtime mode 吗？

不一定。

用户配置可能是：

```text
FULL_AND_PIECEWISE
FULL_DECODE_ONLY
FULL
PIECEWISE
```

每轮 runtime mode 由 dispatcher / manager 决定，只会是：

```text
FULL
PIECEWISE
NONE
```

### 28.2 FULL_DECODE_ONLY 是不是禁用 prefill？

不是。

它只是表示：

```text
prefill / mixed batch 不走 CUDA graph；
仍然正常 eager / compiled 执行。
```

### 28.3 为什么 backend 不支持 mixed full graph 时还能跑？

因为 resolve 会降级到：

```text
FULL_DECODE_ONLY
FULL_AND_PIECEWISE
PIECEWISE
NONE
```

只要不是强制非法组合，业务执行仍然可以 fallback。

### 28.4 BatchDescriptor 为什么要包含 LoRA 信息？

LoRA 是否激活、激活多少 adapter 会影响 forward 中的执行路径和 shape / specialization。

因此 cudagraph key 需要区分：

```text
has_lora（由 num_active_loras == 0 与否推导）
num_active_loras
```

### 28.5 为什么 piecewise key 可以 num_reqs=None？

因为 piecewise graph 更关注 token shape，request 数变化可以通过 metadata tensor 内容表达。

FULL graph 对某些 backend，例如 FA3 scheduler metadata，可能依赖精确 request 数，所以不能放松。

### 28.6 attention metadata 是不是被 torch.compile 编进图里？

不是简单地整体编进去。

metadata 通过 forward context 和 custom op 进入 attention backend；大量动态字段是 runtime tensor / dataclass。custom op / splitting op 边界避免 compiler 试图追踪所有 backend 内部动态逻辑。

### 28.7 build_for_cudagraph_capture 是否一定不同于 build？

不一定。

默认实现复用普通 `build()`。只有 backend 需要更稳定 metadata 或特殊 capture plan 时才 override。

### 28.8 KV connector 为什么不能直接放进 full graph？

因为它包含 host-side communication / wait / save side effects：

```text
wait_for_layer_load
save_kv_layer
wait_for_save
clear_connector_metadata
```

这些操作不应该被 CUDA graph replay 固化。

### 28.9 CUDA graph 会改变 attention 结果吗？

不应该。

它只改变执行包装和 replay 方式。正确性依赖于：

```text
padding 安全；
metadata 区分真实 token；
slot_mapping padded 区域不写 KV；
backend 声明的 CG support 真实可靠；
side effects 不被错误 capture。
```

---

## 29. 调试入口

调试 attention 与 CUDA graph / compile 的交互，建议按下面顺序看：

```text
1. CompilationConfig
   看 mode、cudagraph_mode、splitting_ops、capture sizes。

2. VllmConfig post init
   看 connector 是否要求 piecewise_for_cudagraph。

3. GPUModelRunner.initialize_kv_cache()
   看 init_attn_backend() 的 AttentionCGSupportInfo 和最终 cudagraph_mode。

4. ModelCudaGraphManager._init_candidates() / dispatch()
   看 FULL / PIECEWISE descriptors 和 BatchExecutionDescriptor。

5. GPUModelRunner.execute_model()
   看 gather_batch_req_state、dispatch_cg_and_sync_dp、need_eager、cudagraph_stats。

6. prepare_inputs() / prepare_attn() / build_attn_metadata()
   看 num_tokens_after_padding、num_reqs_after_padding、build_for_cudagraph_capture。

7. set_forward_context()
   看 cudagraph_runtime_mode、batch_descriptor、slot_mapping、is_padding 是否进入 ForwardContext。

8. CudaGraphManager.run_fullgraph() / run_pw_graph()
   看是否 FULL replay / PIECEWISE / eager。

9. unified_attention_with_output()
   看 attention custom op 是否作为 split / eager break 边界。

10. maybe_transfer_kv_layer
   看 connector layer hook 是否在 attention 前后执行。
```

常用源码位置：

```text
vllm/config/compilation.py
vllm/v1/worker/gpu/cudagraph_utils.py
vllm/v1/worker/gpu/dp_utils.py
vllm/v1/worker/gpu/model_runner.py
vllm/v1/worker/gpu/attn_utils.py
vllm/forward_context.py
vllm/compilation/cuda_graph.py
vllm/compilation/breakable_cudagraph.py
vllm/model_executor/layers/attention/attention.py
```

---

## 30. 最终可以记成一张表

| 阶段 | 主要函数 / 类 | 核心输入 | 核心输出 | 作用 |
|---|---|---|---|---|
| 配置 | `CompilationConfig` | compile mode、cudagraph mode、capture sizes | 编译 / graph 策略 | 声明用户期望 |
| backend 能力 | `AttentionCGSupport` | backend builder | CG support level | 约束 full / piecewise 能力 |
| 能力收集 | `init_attn_backend()` / `get_attn_cg_support()` | attention groups | `AttentionCGSupportInfo` | 取最弱 backend 等级 |
| 模式解析 | `resolve_cudagraph_mode_and_sizes()` | 用户模式 + backend 支持 | 最终 cudagraph_mode | 自动降级或报错 |
| key 初始化 | `CudaGraphManager._init_candidates()` | capture sizes、LoRA、uniform decode | FULL / PIECEWISE descriptors | 定义可 replay 的 batch 形状 |
| 每轮决策 | `dispatch_cg_and_sync_dp()` | num_tokens、uniform decode、DP | `BatchExecutionDescriptor`、padding | 决定本轮是否 graph |
| metadata 构造 | `prepare_attn()` / `build_attn_metadata()` | padded token / req 数 | padded metadata | 保证 graph shape 稳定 |
| context 注入 | `set_forward_context()` | runtime mode、descriptor、metadata | `ForwardContext` | 让 wrapper / attention 感知 graph 状态 |
| graph 执行 | `CudaGraphManager.run_fullgraph()` / `run_pw_graph()` | BatchExecutionDescriptor | capture / replay / eager | full / piecewise graph 执行 |
| breakable graph | `BreakableCUDAGraphWrapper` | eager break custom op | graph + eager segments | 避免 side effect 被 capture |
| attention 边界 | `unified_attention_with_output()` | Q/K/V、metadata、KV cache | backend output | custom op / split / eager break 边界 |
| connector hook | `maybe_transfer_kv_layer` | layer_name、metadata、kv_cache | wait/save KV | attention layer 前后处理 KV transfer |
| 观测 | `CUDAGraphStat` | unpadded / padded tokens | cudagraph stats | 统计 padding 和 runtime mode |

---

## 31. 总结

Attention 与 CUDA graph / torch.compile 的关系可以压缩成：

```text
配置层：
  CompilationConfig 决定想用哪种 compile / cudagraph mode。

能力层：
  Attention backend builder 声明 AttentionCGSupport。

解析层：
  resolve_cudagraph_mode_and_sizes() 根据 backend 能力自动降级或报错。

调度层：
  CudaGraphManager / dispatch_cg_and_sync_dp 用 BatchExecutionDescriptor 决定本轮 FULL / PIECEWISE / NONE。

准备层：
  ModelRunner padding inputs、slot_mapping、attention metadata。

上下文层：
  set_forward_context 把 runtime mode 和 descriptor 注入模型 forward。

执行层：
  CudaGraphManager / CUDAGraphWrapper / BreakableCUDAGraphWrapper capture 或 replay。

attention 边界：
  unified_attention_with_output 作为 custom op、split op、eager break 点。

connector 边界：
  maybe_transfer_kv_layer 把 KV load/save 放在 attention 前后。
```

如果只记住最小心智模型：

```text
CUDA graph 要稳定 shape 和地址；
torch.compile 要稳定 graph 边界；
attention 的动态 metadata 和 KV connector side effects 通过 padding、BatchDescriptor、custom op、piecewise split、eager break 被隔离和表达。
```

再压缩成一句话：

```text
vLLM V1 的 attention graph 优化不是把 attention 简单塞进一个大图，而是由 backend 能力声明、dispatch descriptor、padded metadata、forward context、custom op 边界和 KV connector eager hook 共同维持“可 capture/replay”与“动态调度正确性”的平衡。
```
