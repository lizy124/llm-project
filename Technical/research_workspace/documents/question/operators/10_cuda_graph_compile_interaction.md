# 10. 算子如何和 CUDA Graph / torch compile 协同？

源码位置：

- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/cudagraph_utils.py`
- `vllm/v1/worker/gpu/cudagraph_warmup.py`
- `vllm/v1/worker/gpu/dp_utils.py`
- `vllm/v1/worker/gpu/input_batch.py`
- `vllm/v1/worker/gpu/attn_utils.py`
- `vllm/v1/worker/encoder_cudagraph.py`
- `vllm/compilation/cuda_graph.py`
- `vllm/compilation/piecewise_backend.py`
- `vllm/compilation/backends.py`
- `vllm/compilation/breakable_cudagraph.py`
- `vllm/compilation/decorators.py`
- `vllm/compilation/wrapper.py`
- `vllm/compilation/caching.py`
- `vllm/forward_context.py`
- `vllm/config/compilation.py`
- `vllm/v1/attention/selector.py`
- `vllm/v1/attention/backend.py`
- `vllm/v1/attention/backends/`

这个问题关注：算子在 CUDA Graph capture、torch compile、warmup、padding、static buffer、shape stability 场景下有什么要求，以及 fallback 如何影响图捕获和编译路径。

---

## 1. 一句话回答

CUDA Graph / torch compile 要求执行路径、张量 shape、内存地址和控制流尽量稳定，因此 vLLM 会把动态 batch padding 到预先 capture 的 batch descriptor，并通过 `CudaGraphManager`、forward context、attention metadata builder、static buffer 和 backend capability，把算子约束到可 replay / 可 compile 的路径上。

最小链路是：

```text
CompilationConfig
  → attention backend capability（get_attn_cg_support）
  → resolve_cudagraph_mode_and_sizes
  → CudaGraphManager 生成 capture descriptors
  → runtime batch padding
  → set_forward_context(..., cudagraph_runtime_mode, batch_descriptor)
  → model forward with selected operators
  → run_fullgraph / run_pw_graph / eager
```

---

## 2. 先区分两条机制

vLLM 里经常同时提到 CUDA Graph 和 torch compile，但它们不是一回事。

```text
torch compile
  → 让 PyTorch / Dynamo / Inductor 编译 Python 模型图或子图；
  → 关注 graph break、dynamic shape、FX graph、backend compiler。

CUDA Graph
  → 录制一段 GPU kernel launch 序列并 replay；
  → 关注 shape、内存地址、kernel 顺序、capture 时是否有非法操作。
```

在 V1 GPUModelRunner 中：

```text
STOCK_TORCH_COMPILE 模式：compile_model_with_stock_torch() 直接 model.compile(fullgraph=True, backend=...)
VLLM_COMPILE 模式：由 VllmBackend / PiecewiseBackend / CUDAGraphWrapper 负责编译与分段；
runtime cudagraph：由 ModelCudaGraphManager 负责 capture / dispatch / replay。
breakable cudagraph：由 BreakableCUDAGraphWrapper 负责分段 capture。
```

相关定义：`compile_model_with_stock_torch` 在 `vllm/compilation/wrapper.py`；`VllmBackend`、`PiecewiseBackend`、`CUDAGraphWrapper` 分别在 `vllm/compilation/backends.py`、`vllm/compilation/piecewise_backend.py`、`vllm/compilation/cuda_graph.py`。

---

## 3. 模型初始化时如何接入 compile / cudagraph

模型加载完成后，`GPUModelRunner` 按编译模式进入不同路径。

STOCK torch compile 在加载结束时直接编译整个模型：

```python
if self.compilation_config.mode == CompilationMode.STOCK_TORCH_COMPILE:
    compile_model_with_stock_torch(self.model, self.vllm_config)
```

定义在 `vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner`；`compile_model_with_stock_torch` 内部执行 `model.compile(fullgraph=True, backend=backend)`。

VLLM_COMPILE 模式下，模型通过 `@support_torch_compile` 装饰器包成 `TorchCompileWithNoGuardsWrapper`，Dynamo 编译出的分段图由 `VllmBackend` 拆成 piecewise 子图，再由 `PiecewiseBackend` 编译，必要时用 `CUDAGraphWrapper` 以 `runtime_mode=PIECEWISE` 包住分段图（见 `wrap_with_cudagraph_if_needed`）。

runtime 阶段由 `ModelCudaGraphManager` 统一调度：FULL 由它直接 replay，PIECEWISE 由 `run_pw_graph` 转交给编译后的分段图（内部可能包着 `CUDAGraphWrapper`）或 breakable wrapper。管理器本身在 `initialize_kv_cache` 中构造：

```text
resolve_cudagraph_mode_and_sizes(...) 决定 cudagraph_mode
ModelCudaGraphManager(...) 创建管理器
pcp_manager / ubatch_runner / adaptive_verification 等按需接入
```

`ModelCudaGraphManager` 在 `vllm/v1/worker/gpu/cudagraph_utils.py`，由 `initialize_kv_cache` 构造并挂到 `self.cudagraph_manager`。

这说明：

```text
stock torch compile 是一种独立模式；
VLLM_COMPILE 的编译分片由 VllmBackend / PiecewiseBackend 负责；
runtime cudagraph 的 capture / replay 由 CudaGraphManager 负责；
ubatching 由 ubatch_runner 参与，作为 manager 的输入。
```

---

## 4. CUDAGraphMode 的运行时含义

`CUDAGraphMode` 定义在 `vllm/config/compilation.py`，配置态比 runtime 态更丰富：

```text
NONE：不使用 CUDA graph；
PIECEWISE：只对分段 forward 使用 CUDA graph；
FULL：对完整可捕获 forward 路径使用 CUDA graph；
FULL_DECODE_ONLY = (FULL, NONE)：decode 用 FULL，混合 batch 用 NONE；
FULL_AND_PIECEWISE = (FULL, PIECEWISE)：decode 用 FULL，混合 batch 用 PIECEWISE。
```

真正下发到 forward context 的 runtime mode 只有 `NONE`、`PIECEWISE`、`FULL`（`CUDAGraphMode.valid_runtime_modes()`）。组合态通过 `decode_mode()`、`mixed_mode()`、`separate_routine()` 拆成两种 routine。

FULL 模式要求最高：

```text
attention metadata 更稳定；
slot mapping / KV cache update 需要适配 padded shape；
部分功能会禁用或降级 full graph。
```

PIECEWISE 要求相对低，但仍然需要选中的 attention backend 和 compile splitting 支持。

---

## 5. attention backend 会决定 cudagraph 支持上限

attention backend 不是只影响 attention kernel，也会影响 cudagraph mode。

`initialize_kv_cache` 中先构建 attention groups 与 metadata builder，再汇总 cudagraph 支持：

```python
self.attn_groups, attn_cg_support, self.kernel_block_sizes = init_attn_backend(...)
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

`init_attn_backend`、`get_attn_cg_support` 在 `vllm/v1/worker/gpu/attn_utils.py`；`AttentionCGSupport`（`NEVER`、`UNIFORM_BATCH`、`ALWAYS`）和 `get_cudagraph_support` 在 `vllm/v1/attention/backend.py`；`resolve_cudagraph_mode_and_sizes` 在 `vllm/config/compilation.py`。

所以整体顺序是：

```text
select attention backend
  → 创建 metadata builder
  → 查询 builder 的 AttentionCGSupport
  → resolve cudagraph mode 和 capture sizes
  → 构造 CudaGraphManager 及其 capture descriptors
```

这也是为什么 backend fallback 会影响 cudagraph：一个 backend 支持 FULL，另一个 backend 可能只支持 PIECEWISE 或 NONE。`resolve_cudagraph_mode_and_sizes` 会在不支持时自动降级到 `FULL_DECODE_ONLY`、`FULL_AND_PIECEWISE`、`PIECEWISE` 或 `NONE`，无法满足时抛 `ValueError`。

---

## 6. CudaGraphManager 做什么

runtime cudagraph 的 capture / dispatch / replay 由 `CudaGraphManager`（以及模型相关的子类 `ModelCudaGraphManager`）负责，定义在 `vllm/v1/worker/gpu/cudagraph_utils.py`。

它保存：

```text
graphs: dict[BatchExecutionDescriptor, torch.cuda.CUDAGraph]
_capture_descs: dict[CUDAGraphMode, list[BatchExecutionDescriptor]]
_decode_descs: uniform decode 的请求级查找表
_candidates: token-keyed 候选表
```

`dispatch()` 是 runtime 唯一入口，根据真实 batch 形态返回一个 `BatchExecutionDescriptor`；没有命中已 capture 图时返回 `cg_mode=CUDAGraphMode.NONE` 的 descriptor。`run_fullgraph()` 负责 replay FULL 图，`run_pw_graph()` 负责走 PIECEWISE（torch-compiled 分段图或 breakable cudagraph）。

可以把它理解成：

```text
真实 batch shape
  → 归一成 BatchExecutionDescriptor
  → 是否命中已 capture graph
  → FULL / PIECEWISE / NONE
```

---

## 7. BatchDescriptor 与 BatchExecutionDescriptor 解决什么问题

CUDA Graph 需要固定 shape 和固定执行路径。vLLM 用它描述可 capture / replay 的 batch，但分成两个层次。

编译期 / forward context 使用 `BatchDescriptor`（`vllm/forward_context.py`）：

```text
num_tokens
num_reqs（可为 None，PIECEWISE 不需要请求填充）
uniform
num_active_loras
```

runtime 调度使用 `BatchExecutionDescriptor`（`vllm/v1/worker/gpu/cudagraph_utils.py`）：

```text
cg_mode
num_tokens
num_reqs
uniform_token_count
max_query_len
num_active_loras
num_ubatches
```

`BatchExecutionDescriptor` 是 capture 和 replay 对齐用的 key，不只是 batch size，而是“这个 graph 能 replay 的执行形态”。`dummy_num_reqs()` 会在 `num_reqs` 为 None 时给出 dummy batch 的请求数。

---

## 8. capture sizes 如何映射到 padding

capture size 定义在 `vllm/config/compilation.py`，维护两类尺寸：

```text
prefill_cudagraph_capture_token_sizes：token-keyed 的 prefill / 混合 batch 捕获尺寸
decode_cudagraph_capture_request_sizes：uniform decode 的请求数捕获尺寸
max_cudagraph_capture_size：所有捕获尺寸的上界
```

`decode_cudagraph_capture_shapes(sizes, query_lens, max_tokens)` 把请求数 sizes 和 query 长度展开成 `(num_reqs, query_len)` 形状；`decode_cudagraph_capture_max_tokens` 给出 decode 捕获的 token 上界。`CompilationConfig.post_init_cudagraph_sizes` 负责初始化 `compile_sizes`，并把 `cudagraph_capture_sizes` 排序、校验最大值等于 `max_cudagraph_capture_size`。

runtime 侧真正的 padding 发生在 `GPUModelRunner.prepare_inputs`：

```python
num_tokens_after_padding = max(num_tokens, batch_desc.num_tokens)
```

也就是说，padding 到 dispatch 返回的 descriptor 的 token 数，而不是任意 capture size。compile 侧的形状选择由 `PiecewiseBackend._find_range_for_shape` 通过 `CompilationConfig.find_compile_range` 完成，不会出现“compile size 被改写成另一个 capture size”的隐式行为。

因此需要强调的事实是：

```text
capture 尺寸由 prefill / decode 两组配置决定；
dispatch 返回的 descriptor 给出本轮实际 padding 目标；
compile 分段图的形状选择走 find_compile_range，而不是改写 compile_sizes。
```

---

## 9. dispatch 运行时如何决定 FULL / PIECEWISE / NONE

运行时入口：

```python
def dispatch(
    self,
    num_reqs: int,
    num_tokens: int,
    uniform_token_count: int | None,
    num_active_loras: int,
    max_query_len: int | None = None,
    num_ubatches: int = 1,
) -> BatchExecutionDescriptor
```

关键条件：

```text
图尚未 capture 或 num_tokens <= 0 → NONE；
uniform decode：先按 query 长度查 _decode_descs，取覆盖 num_tokens 的最小 decode 图；
其它 batch：查 _candidates 中的 token-keyed 候选；
候选需通过 _is_compatible 检查；
都不命中 → NONE。
```

`_is_compatible` 逐项比较：

```text
uniform_token_count
max_query_len（descriptor 为 None 表示不约束 query 长度）
num_reqs（descriptor 为 None 表示不要求请求填充）
num_tokens（descriptor 需 >= 实际 token 数）
num_active_loras
num_ubatches
```

这就是为什么有些 batch 不能 full graph，但还能 piecewise graph：PIECEWISE descriptor 的 `num_reqs`、`uniform_token_count`、`max_query_len` 常为 `None`，因此可以服务任意请求数和 query 长度，只要 token 数被覆盖。

---

## 10. runtime batch padding 在哪里发生

runtime 决策入口在 `GPUModelRunner.execute_model`，它先收集 batch 形态，再调用 `dispatch_cg_and_sync_dp`：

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

`dispatch_cg_and_sync_dp` 在 `vllm/v1/worker/gpu/dp_utils.py`，内部调用 `cudagraph_manager.dispatch(...)`，并在 `dp_size > 1` 时跨 DP rank 协调出同一个 descriptor。

随后 `prepare_inputs` 计算：

```text
num_tokens_after_padding = max(num_tokens, batch_desc.num_tokens)
num_reqs_after_padding
is_padding
```

`is_padding` 是 token 轴上的布尔掩码，padding 行标记为 True，供下游算子跳过无效 token。`InputBatch` 定义在 `vllm/v1/worker/gpu/input_batch.py`。

---

## 11. 哪些功能会禁用或限制 full cudagraph

在 runtime 决策和 forward 前，代码会按功能降级 cudagraph mode。

常见情况：

```text
encoder-decoder 首次带 encoder input：skip_compiled=True，本轮走 eager；
profile run：need_eager=True，强制 NONE；
num_tokens 超过 captured descriptor：NONE；
attention backend 不支持目标 mode：resolve_cudagraph_mode_and_sizes 降级；
某些 LoRA case 没有匹配 graph：降级到更大 captured case 或 NONE；
DP 中任一 rank 为 NONE：所有 rank 同步为 NONE；
部分 all2all backend（如 deepep_high_throughput）与 cudagraph 不兼容：配置层直接置 NONE。
```

encoder input 跳过 compiled：

```python
if self.is_encoder_decoder and scheduler_output.scheduled_encoder_inputs:
    skip_compiled = True
```

`skip_compiled=True` 会作为 `need_eager` 传入 `dispatch_cg_and_sync_dp`，并在 `set_forward_context` 中写入 `skip_compiled`。

配置层禁用示例（`set_splitting_ops_for_v1`，位于 `vllm/config/compilation.py`）：`deepep_high_throughput` 且 `data_parallel_size > 1` 时把 `cudagraph_mode` 置为 `NONE`；`splitting_ops` 为空且模式为 `PIECEWISE` 时降级为 `NONE`。

---

## 12. padding 后 attention metadata 怎么保持一致

padding 不只是把 input_ids 变长，还会影响 attention metadata、slot mapping、KV cache update。

`GPUModelRunner.prepare_attn` 用 padded 尺寸构造 block table 和 slot mapping：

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

attention metadata 由 `build_attn_metadata`（`vllm/v1/worker/gpu/attn_utils.py`）按 padded 的 `num_reqs` / `num_tokens` 构造。FULL 图会包含 inactive padded requests，其 prompt length、sequence length 与 slot mapping 必须为 0 或 PAD，代码中对 `rswa_prefix_lens` 等做了补零处理。

所以算子看到的 shape 可能是 padded shape，但有效 token 数由 `is_padding` 掩码和 metadata 区分。

---

## 13. forward context 如何把 cudagraph 信息传给算子

模型 forward 前会设置 forward context（FULL 模式下由 `run_fullgraph` 直接 replay，不需要再传输入张量）：

```python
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
    ...
```

`set_forward_context` 定义在 `vllm/forward_context.py`。这一步非常关键：

```text
attention layer、KV cache op、compile wrapper、cudagraph wrapper 都通过 forward context 知道当前 runtime mode、batch descriptor 和 padding 掩码。
```

没有这个 context，底层算子无法知道自己应该：

```text
使用 padded shape；
执行 graph replay；
走 eager fallback；
跳过 compiled path；
使用哪组 attention metadata；
跳过 padding token。
```

---

## 14. capture_model 做了什么

`capture_model()` 是真正 capture CUDA graph 的入口，定义在 `vllm/v1/worker/gpu/model_runner.py`。

核心流程：

```text
1. 检查 encoder / decoder 是否有待 capture 的图；
2. 创建 graph memory pool 相关上下文，freeze gc；
3. 如有 multimodal encoder cudagraph，先调用 encoder_runner.capture()；
4. 调用 cudagraph_manager.capture(...) capture decoder 图；
5. 调用 model_state.capture_inner_cudagraphs(...)；
6. 如有 speculator，在其 draft context 下 capture drafter 图；
7. 必要时 profile adaptive verification；
8. lock_workspace()，返回 capture 消耗的内存。
```

`ModelCudaGraphManager.capture` 遍历 `_capture_descs`（按 token 数从大到小排序），对每个 descriptor 先 eager warmup 再 capture。`CudaGraphManager.needs_capture()` 判断是否有剩余工作。

---

## 15. capture 时如何模拟 batch

`CudaGraphManager.capture` 接收一个 `create_forward_fn` 工厂：它在图外准备输入并返回 forward 函数。对 FULL 和 breakable PIECEWISE descriptor，会先 warmup，再重新准备一份新的 attention metadata 用于 capture。

capture 的 batch 形态来自 descriptor 本身：

```text
cg_mode
num_tokens
num_reqs
uniform_token_count
max_query_len
num_active_loras
num_ubatches
```

`cudagraph_warmup.py` 的 `descs_to_warm` 在 `VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME` 开启时，会对同一“warmup regime”只 warmup 最大的 descriptor，减少重复 warmup。

换句话说：

```text
capture 录的是“未来可能 replay 的 padded batch descriptor”，不是某个真实用户请求。
```

---

## 16. 算子进入 CUDA Graph 需要满足什么

一个算子想稳定进入 CUDA Graph replay，通常需要满足：

```text
1. 输入 tensor shape 在 capture / replay 间一致；
2. tensor 地址稳定，不能每轮重新分配不同 buffer；
3. kernel launch 序列一致；
4. 不能在 capture 中做不支持的 CPU sync / cuda malloc / random host control；
5. 不能依赖 Python 动态分支改变执行路径；
6. backend 本身声明支持对应 cudagraph mode；
7. attention metadata / slot mapping 使用 padded shape 对齐。
```

vLLM 为此做了几类工程化处理：

```text
static input buffers；
padded batch descriptor；
prebuilt attention metadata；
ForwardContext；
CudaGraphManager；
CUDAGraphWrapper；
BreakableCUDAGraphWrapper；
CUDA graph capture sizes；
async output copy 与 forward 解耦。
```

---

## 17. 为什么有些算子需要 static buffer

CUDA Graph replay 复用 capture 时的内存地址。如果每轮 forward 都创建新 tensor，地址可能变化，graph 不能安全 replay。

因此 `GPUModelRunner` 会维护 persistent buffers（`InputBuffers`），例如：

```text
input_ids
positions
slot mappings
block tables
is_padding
mamba state
LoRA mapping
```

模型 forward 前只是把本轮数据 copy / slice 到这些 buffer，再用 padded view 执行。`CUDAGraphWrapper` 在 debug 模式下还会记录 capture 时的输入地址，replay 时校验地址是否一致，不一致直接 assert。

---

## 18. attention 算子与 cudagraph 的特殊关系

attention 是最复杂的 cudagraph 参与者，因为它依赖：

```text
query length
KV cache block table
slot mapping
prefix / decode / prefill metadata
KV cache layout
backend-specific workspace
```

FULL cudagraph 下，attention metadata 也需要按 padded shape 构造。

PIECEWISE cudagraph 下，attention 往往作为可分割 op 或 graph break 边界处理，由 compile config 的 splitting ops 和 backend support 决定。`CompilationConfig.set_splitting_ops_for_v1` 会把 attention ops 和 `unified_kv_cache_update` / `unified_mla_kv_cache_update` 放进 `splitting_ops`。

所以 attention backend selection、metadata builder、cudagraph mode 三者必须一致。

---

## 19. sampling / logits 算子是否进入 CUDA Graph

sampling / logits 相关算子和 CUDA Graph 的关系更细：

```text
lm_head / logits processor 可能处于 forward 或 postprocess 边界；
Sampler、top-k/top-p、logprobs gather 常有动态 request metadata；
D2H copy / Python list 转换不适合放进 graph；
spec decode rejection sampler 有专用 kernel，但输出长度和 metadata 更动态。
```

因此 vLLM 更强调：

```text
模型 forward 侧用 cudagraph 稳定主干性能；
sampling 输出侧减少同步、减少分配、使用 optimized sampler backend。
```

`Sampler`（`vllm/v1/worker/gpu/sample/sampler.py`）负责采样与 logprobs；top-k/top-p 的 FlashInfer / XPU 实现选择在 `vllm/v1/sample/ops/topk_topp_sampler.py`，不可用时打印 “falling back”。对动态 batch 维度，`@support_torch_compile` 支持 `mark_unbacked_dims`，让 Dynamo 不因 batch 维度过度 specialization（见 `vllm/compilation/decorators.py`）。

---

## 20. torch compile 下的 graph break 风险

torch compile 关注 Python / Dynamo 图是否能稳定 trace。

风险来源包括：

```text
Python side control flow 依赖 tensor 值；
动态 shape 过多；
unsupported custom op；
CPU sync；
hooks / NVTX tracing；
动态创建 tensor / list；
不同 batch size 导致 specialization recompile。
```

VLLM_COMPILE 模式下，`TorchCompileWithNoGuardsWrapper`（`vllm/compilation/wrapper.py`）会丢弃 guard、只编译一次，并通过 `_call_with_optional_nvtx_range` 只在 `enable_layerwise_nvtx_tracing` 开启时插入 NVTX range。STOCK_TORCH_COMPILE 走 `compile_model_with_stock_torch`，不经过这个 wrapper，因此不会带上 layerwise NVTX 逻辑。

这说明一些调试工具本身也可能破坏 compile path。

---

## 21. fallback 如何影响 cudagraph / compile

backend fallback 可能有三种影响：

### 21.1 完全不影响正确性，只影响速度

例如：

```text
FlashInfer sampler fallback 到 native；
小 batch top-k/top-p fallback 到 PyTorch；
某些基础算子 fallback 到 torch op。
```

结果通常一致，但 kernel 数量和同步点可能增加。

### 21.2 降低 cudagraph mode

例如：

```text
attention backend 不支持 FULL；
KV cache layout / metadata builder 不支持 full graph；
encoder input 存在；
KV scale 动态计算；
DP 中某 rank 只能 eager。
```

这时 runtime mode 可能从 FULL 变 PIECEWISE 或 NONE。

### 21.3 触发 compile graph break 或 recompile

例如：

```text
fallback 到未被 compile 支持的 op；
shape 没有落到 compile range；
batch size 从 1 到 N 触发 specialization；
动态 per-request metadata 改变 Python 分支。
```

这类问题通常表现为首次请求慢、重复 recompile、graph break 日志或 cudagraph miss。

---

## 22. CUDA Graph 与 async output copy 的边界

CUDA Graph 主要覆盖 forward compute，而输出 CPU 化通常在 graph 外处理。

async scheduling 下，采样输出会包装成 `AsyncModelRunnerOutput`（具体实现如 `AsyncOutput`，在 `vllm/v1/worker/gpu/async_utils.py`）：

```text
sampled_token_ids / logprobs
  → 在独立 copy stream 上 D2H
  → event 标记完成
  → get_output() 等待并转 Python 结构
```

这样做是为了：

```text
让 D2H copy 和下一轮 GPU compute 重叠；
避免输出解析阻塞 cudagraph replay 主路径。
```

---

## 23. multimodal encoder cudagraph

V1 支持部分 multimodal encoder cudagraph，由 `EncoderCudaGraphManager`（`vllm/v1/worker/encoder_cudagraph.py`）管理。

它提供：

```text
supports_modality(modality)
supports_batch(modality, mm_kwargs)
capture(graph_pool)
execute(...)
clear()
```

`model_state.encoder_runner` 在 forward 时判断是否有可用的 encoder graph 并执行；`capture_model` 中会调用 `encoder_runner.capture()`。

这说明 cudagraph 不只服务 decoder-only LLM forward，也可以覆盖稳定 shape 的 multimodal encoder 子图。

---

## 24. spec decode 与 cudagraph

spec decode 会改变每轮执行形态：

```text
主模型 target logits；
draft model / EAGLE / ngram proposal；
rejection sampler；
bonus token；
accepted token 数不固定。
```

因此 spec decode 需要额外的 cudagraph 约束。

代码中的相关事实：

```text
GPUModelRunner.decode_query_len = num_spec_tokens_for_verification + num_new_sampled_tokens_per_step；
CudaGraphManager 用 decode_query_lens / decode_query_len 生成 uniform decode 图；
adaptive verification 存在时走 varlen decode 图，并在 capture 后 profile cost curve。
```

`decode_query_len` 包含 speculative tokens，因此会改变 full decode graph 的 `num_tokens → 请求数` 计算。`ModelCudaGraphManager`、`varlen_decode`、`adaptive_verification` 见 `vllm/v1/worker/gpu/cudagraph_utils.py` 与 `vllm/v1/worker/gpu/model_runner.py`。

---

## 25. LoRA 与 cudagraph

LoRA 会改变执行路径和 active adapter 数量，所以 descriptor 里包含：

```text
num_active_loras
```

capture 哪些 LoRA case 由 `get_lora_capture_cases`（`vllm/v1/worker/gpu/lora_utils.py`）决定：

```text
没有 LoRA：只 capture no-LoRA（[0]）；
cudagraph_specialize_lora=True：[0] + 到 max_loras 的 2 的幂 + max_loras+1；
cudagraph_specialize_lora=False：[0, max_loras+1]。
```

`CudaGraphManager._build_lora_dispatch_map` 预先建立 `实际 num_active_loras → 已 capture case` 的字典映射，`_resolve_effective_loras` 在 runtime 直接查表；超过最大 captured case 的 count 会被 clamp 到最大 case。

这避免为每一种 LoRA 数量都 capture 一张 graph。

---

## 26. data parallel / ubatching 对 cudagraph 的影响

`GPUModelRunner.execute_model` 通过 `dispatch_cg_and_sync_dp` 协调各 DP rank 的 batch：

```python
batch_desc, dp_sync_state = dispatch_cg_and_sync_dp(...)
```

`vllm/v1/worker/gpu/dp_utils.py` 中的逻辑会：

```text
all-reduce 收集各 rank 的 token 数 / padding / cudagraph mode / ubatch 意愿；
对 cudagraph mode 取 min，任一 rank 为 NONE 则全体 NONE；
cudagraph 开启或 ubatching 时 pad 到最大 token 数；
决定是否所有 rank 都 microbatch。
```

`coordinate_batch_across_dp` 在 `vllm/v1/worker/dp_utils.py`，`_synchronize_dp_ranks`、`_post_process_cudagraph_mode` 也在其中。

ubatching 则把 batch 拆成 `num_ubatches` 个 microbatch，descriptor 携带 `num_ubatches`，`ubatch_slices` 放进 forward context。

这说明 cudagraph 不只看单卡 shape，还要看 distributed execution 的一致性。

---

## 27. profiler / metrics 如何观察 cudagraph

如果启用 cudagraph metrics（`observability_config.cudagraph_metrics`），`execute_model` 会构造：

```python
cudagraph_stats = make_cudagraph_stats(batch_desc, num_toks)
```

`make_cudagraph_stats` 在 `vllm/v1/worker/gpu/cudagraph_utils.py`，返回 `CUDAGraphStat`：

```text
num_unpadded_tokens
num_padded_tokens
num_paddings
runtime_mode
```

`CUDAGraphStat` 定义在 `vllm/compilation/cuda_graph.py`；`ModelRunnerOutput` 中带有 `cudagraph_stats: CUDAGraphStat | None`（`vllm/v1/outputs.py`）。

排查时重点看：

```text
runtime_mode 是否频繁 NONE；
num_paddings 是否过多；
是否命中预期 capture size；
是否因 encoder / LoRA / DP 降级；
profiler 中 kernel launch 是否明显减少。
```

---

## 28. capture 失败时如何定位

可以按下面顺序排查：

```text
1. 确认 cudagraph_mode 不是 NONE；
2. 确认 attention backend 支持目标 cudagraph mode；
3. 确认 prefill / decode capture sizes 与 max_cudagraph_capture_size 一致；
4. 确认 batch token 数不超过 captured descriptor；
5. 看 runtime 是否因 encoder input / profile / DP 同步降级为 NONE；
6. 看是否 LoRA active count 没有匹配 captured case；
7. 看 backend fallback 是否换成不支持 capture 的实现；
8. 看 all2all backend 是否在配置层强制关闭了 cudagraph；
9. 打开 graph break / compile debug 日志定位具体 op；
10. 用 profiler 看是否真的 replay，而不是 eager kernel launch。
```

最常见的误判是：

```text
配置里启用了 cudagraph，不代表每个 batch 都会 replay cudagraph。
```

runtime dispatcher 每轮都会重新判断。

---

## 29. 一个完整 runtime 时间线

```text
1. Scheduler 给出本轮 scheduled tokens；
2. GPUModelRunner 统计 num_tokens / num_reqs / uniform_token_count / max_query_len；
3. 判断 LoRA active count、encoder input、profile run；
4. dispatch_cg_and_sync_dp() 返回 BatchExecutionDescriptor 和 DP 同步状态；
5. prepare_inputs() 按 descriptor 计算 num_tokens_after_padding 和 is_padding；
6. prepare_attn() 构造 padded block table / slot mapping；
7. build_attn_metadata() 构造 attention metadata；
8. FULL 走 run_fullgraph()，PIECEWISE 走 run_pw_graph()，NONE 直接 model()；
9. attention / MLP / norm / quantized linear 等算子按 selected backend 执行；
10. sample_tokens() 做 sampling / bookkeeping / async copy；
11. cudagraph_stats 随 ModelRunnerOutput 返回。
```

---

## 30. 容易疑惑的点

### 30.1 padding 会不会改变模型结果？

不会。padding token / request 只是为了匹配 graph shape。`is_padding`、attention metadata、slot mapping 会区分真实 token 和 padding token。

### 30.2 为什么有时启用了 CUDA Graph 仍然走 eager？

因为 runtime dispatcher 没命中 compatible descriptor，或本轮功能不允许 graph，例如 token 数超上限、encoder input、profile run、DP 同步为 NONE、LoRA case 不匹配。

### 30.3 FULL 和 PIECEWISE 哪个更快？

通常 FULL launch overhead 更低，但要求更高；PIECEWISE 更容易覆盖动态场景。实际取决于 attention backend、batch shape、模型结构和功能组合。

### 30.4 fallback 到 torch op 是否一定破坏 CUDA Graph？

不一定。某些 torch op 可以被 capture 或 compile；问题在于它是否引入动态分配、CPU sync、unsupported operation 或改变 graph shape。

### 30.5 compile range 和 capture size 为什么要对齐？

因为 torch compile 产生的分段图和 CUDA Graph replay 的 padded shape 必须落在同一个形状区间。`find_compile_range` 负责用 compile size / compile range 匹配形状；capture size 只决定 runtime padding 目标。

---

## 31. 总结

CUDA Graph / compile 协同链路可以压缩成：

```text
backend capability
  → resolve cudagraph mode
  → CudaGraphManager 生成 capture descriptors
  → pad runtime batch to BatchExecutionDescriptor
  → set ForwardContext
  → run_fullgraph / run_pw_graph / eager
  → selected operators execute on stable shapes
  → fallback to eager when compatibility fails
```

如果只记住一句话：

```text
vLLM 不是让任意动态 batch 直接进入 CUDA Graph，而是先把 batch、attention metadata、LoRA 状态和 backend 能力归一成可 capture 的 BatchExecutionDescriptor，再让算子在稳定 shape 和稳定执行路径下 replay。
```
