# 02. CompilationConfig 和 runtime mode 如何决定执行路径？

源码位置：

- `vllm/config/vllm.py`
- `vllm/config/compilation.py`
- `vllm/config/observability.py`
- `vllm/compilation/wrapper.py`
- `vllm/compilation/backends.py`
- `vllm/compilation/piecewise_backend.py`
- `vllm/compilation/cuda_graph.py`
- `vllm/compilation/breakable_cudagraph.py`
- `vllm/forward_context.py`
- `vllm/v1/worker/gpu/cudagraph_utils.py`
- `vllm/v1/worker/gpu/dp_utils.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/attn_utils.py`
- `vllm/v1/attention/backend.py`

本问题关注：`CompilationConfig` 如何决定 vLLM 能否使用 torch.compile / vLLM compile / CUDA graph；`CUDAGraphMode` 如何表达配置层和运行时的不同模式；`GPUModelRunner` 每轮如何把真实 batch 归一成 `BatchExecutionDescriptor`，并通过 `ForwardContext` 让 wrapper 选择 eager、compiled、capture 或 replay。

---

## 0. 梳理规划

本篇按“配置对象 → 模式语义 → 初始化修正 → 运行时 dispatch → wrapper 执行”的顺序梳理。

要回答的问题分成 10 组：

```text
1. CompilationConfig 管哪些配置？
2. CompilationMode 和 CUDAGraphMode 有什么区别？
3. NONE / STOCK_TORCH_COMPILE / DYNAMO_TRACE_ONCE / VLLM_COMPILE 分别意味着什么？
4. NONE / PIECEWISE / FULL / FULL_DECODE_ONLY / FULL_AND_PIECEWISE 分别意味着什么？
5. prefill token sizes / decode request sizes / compile sizes 如何协作？
6. 配置阶段会在哪些情况下自动降级 cudagraph_mode？
7. attention backend 如何进一步修正最终 runtime mode？
8. GPUModelRunner 每轮如何得到 CUDAGraphMode 和 BatchExecutionDescriptor？
9. ForwardContext 和各 wrapper 如何消费 runtime mode？
10. `cudagraph_runtime_mode=NONE` 和“没有 compile”为什么不是一回事？
```

---

## 1. 一句话回答

`CompilationConfig` 决定系统“最多能使用哪些优化路径”，包括 torch.compile、vLLM compile、CUDA graph mode、capture sizes、compile sizes 和 warmup 相关设置；runtime mode 决定“这一轮实际走哪条路径”，可能是 `FULL` CUDA graph replay、`PIECEWISE` 子图 replay、或者 `NONE` pass-through。

最小主线是：

```text
CompilationConfig
  → VllmConfig 归一和自动降级
  → attention backend 能力修正（get_attn_cg_support → resolve_cudagraph_mode_and_sizes）
  → CudaGraphManager._init_candidates() 生成候选 BatchExecutionDescriptor
  → capture_model() 捕获合法 descriptor 对应的图
  → 每轮 gather_batch_req_state() + dispatch_cg_and_sync_dp()
  → CudaGraphManager.dispatch()
  → FULL: run_fullgraph()；PIECEWISE/eager: set_forward_context(...) + run_pw_graph()/model()
```

一句话记忆：

```text
配置决定“能不能 graph / compile 以及 capture 哪些形状”，runtime mode 决定“这一轮实际 replay 哪个 graph，或回退到普通执行”。
```

---

## 2. CompilationConfig 是什么

`CompilationConfig` 定义在 `vllm/config/compilation.py`，是 vLLM compilation / CUDA graph 的配置中心。

可以把字段分成 7 类。

### 2.1 compile 模式相关

核心字段：

```text
mode
backend
custom_ops
splitting_ops
use_inductor_graph_partition
compile_sizes
compile_ranges_endpoints
inductor_compile_config
inductor_passes
debug_dump_path
cache_dir
compile_cache_save_format
dynamic_shapes_config
```

这些字段决定：

```text
- 是否启用 torch.compile；
- 使用 stock torch.compile 还是 vLLM 自定义 backend；
- 是否进行 piecewise graph split，以及在 FX 层切还是交给 Inductor partition；
- 哪些 op 作为 splitting ops；
- 哪些 shape / range 要提前编译；
- 编译缓存怎么写、debug 图 dump 到哪。
```

其中 `splitting_ops` 的语义取决于 `use_inductor_graph_partition`：

```text
False（默认）：splitting_ops 在 Dynamo FX 层切图，切完再做 Inductor 编译；
True：splitting_ops 注册成 Inductor partition 规则，
      在所有 pass 和 fusion 之后切，编译仍看整图。
```

`compile_sizes` 可以显式列出 static compile shape，也可以包含特殊值 `"cudagraph_capture_sizes"`，表示把 cudagraph capture sizes 同步作为 compile sizes；该展开发生在 `CompilationConfig.post_init_cudagraph_sizes()`。

### 2.2 CUDA graph 模式相关

核心字段：

```text
cudagraph_mode
cudagraph_num_of_warmups
prefill_cudagraph_capture_token_sizes
max_prefill_cudagraph_capture_tokens
decode_cudagraph_capture_request_sizes
max_decode_cudagraph_capture_requests
max_decode_cudagraph_capture_tokens
cudagraph_specialize_lora
use_breakable_cudagraph
cudagraph_decoder_replay
decoder_replay_cudagraph_capture_sizes
decoder_replay_trim_threshold
```

另外两个仍是字段、但已经退化：

```text
cudagraph_capture_sizes      ：V2 runner 的 deprecated 入口，
                               配置解析后统一表示每个被捕获图的 token 数。
max_cudagraph_capture_size   ：同上，解析后表示最宽被捕获图的 token 数。
cudagraph_copy_inputs        ：deprecated，已无效果（runner 直接用持久输入 buffer）。
```

这组字段决定：

```text
- 是否 capture / replay CUDA graph；
- prefill（非 uniform decode）按哪些 token 数捕获；
- uniform decode 按哪些 request 数 × query length 捕获；
- prefill / decode 各自的 token 预算；
- piecewise cudagraph 用 vLLM compile 边界还是 breakable CUDA graph；
- LoRA active adapter 数是否进入 graph key；
- YOCO 类模型的 decoder replay 图规模。
```

注意 `cudagraph_num_of_warmups` 只是配置字段（VllmConfig 在非 eager 时置 1）；当前 GPU runner 的 capture 前置 warmup 并非按该计数循环，而是由 `descs_to_warm()` 选择要 warm 的 descriptor（见 `vllm/v1/worker/gpu/cudagraph_warmup.py`）。

### 2.3 piecewise 依赖关系

`use_breakable_cudagraph` 与 `mode` 共同决定 piecewise 图从哪来：

```text
VLLM_COMPILE + 非空 splitting_ops   → 来自 vLLM compile 切出的子图
VLLM_USE_BREAKABLE_CUDAGRAPH=1      → 来自运行时 stream-capture break
两者都不满足                        → piecewise 图不可用，mode 会被降级
```

`VllmConfig._normalize_piecewise_cudagraph_mode()` 和 `CompilationConfig.resolve_cudagraph_mode_and_sizes()` 里的 `piecewise_capture_available` 检查都围绕这条规则。

### 2.4 multimodal encoder 相关

多模态 encoder 有单独配置：

```text
compile_mm_encoder
cudagraph_mm_encoder
encoder_cudagraph_token_budgets
encoder_cudagraph_max_token_budget
encoder_cudagraph_max_vision_items_per_batch
encoder_cudagraph_max_frames_per_batch
```

原因是：

```text
multimodal encoder 的动态维度是图像数量、token budget、frames 等，
和 decoder forward 的 num_tokens / num_reqs 不是同一组 shape key。
```

相应的实现是 `vllm/v1/worker/encoder_cudagraph.py` 的 `EncoderCudaGraphManager`：按 token budget 档位捕获，运行时选能装下当前 batch 的最小 budget。

### 2.5 pass config / custom pass 相关

`CompilationConfig` 还包含 `PassConfig`，例如：

```text
fuse_norm_quant
fuse_act_quant
fuse_attn_quant
fuse_allreduce_rms
enable_qk_norm_rope_fusion
fuse_rope_kvcache_cat_mla
eliminate_noops
```

这些字段会影响 graph split 和 fusion 路径。它们看起来不是 cudagraph 字段，但会影响：

```text
- 是否能使用 piecewise cudagraph；
  例如 fuse_attn_quant 与 piecewise 不兼容时，
  set_splitting_ops_for_attn_fusion() 会把 mode 改成 FULL。
- 某些 fused path 是否只能 full graph。
```

### 2.6 observability / metrics 相关

运行时 graph 统计不在 `CompilationConfig`，而在 `ObservabilityConfig` 中打开：

```text
cudagraph_metrics
```

打开后，`GPUModelRunner.execute_model()` 会为每轮生成 `CUDAGraphStat`：

```text
num_unpadded_tokens
num_padded_tokens
num_paddings
runtime_mode
```

构造函数是 `vllm/v1/worker/gpu/cudagraph_utils.py` 的 `make_cudagraph_stats()`，结果随 `ModelRunnerOutput.cudagraph_stats` 返回。

### 2.7 compile / capture 时间记录

`CompilationConfig` 中还记录：

```text
compilation_time
encoder_compilation_time
```

由 `monitor_torch_compile()`（`vllm/compilation/monitor.py`）累加，对定位 compile overhead 很重要。

---

## 3. CompilationMode：底层 runnable 怎么来

`CompilationMode` 定义在 `vllm/config/compilation.py`，控制底层 model forward 是 eager 还是 compiled。

### 3.1 NONE

```text
CompilationMode.NONE
```

含义：

```text
不启用 torch.compile / vLLM compile。
```

如果同时：

```text
cudagraph_mode = NONE
```

那就是普通 eager forward。

但要注意：

```text
CompilationMode.NONE 不一定等于没有 CUDA graph。
```

full CUDA graph 可以包住 eager forward，因为 full cudagraph 和 compilation 基本正交。

### 3.2 STOCK_TORCH_COMPILE

```text
CompilationMode.STOCK_TORCH_COMPILE
```

含义：

```text
使用 PyTorch 原生 model.compile / torch.compile。
```

`GPUModelRunner.load_model()` 会调用 `compile_model_with_stock_torch()`：

```text
model.compile(fullgraph=True, backend=...)
```

这条路径更接近 PyTorch 标准 compile，不使用 vLLM 的 piecewise graph split 主流程。同时 `VllmConfig._disable_cudagraphs_for_stock_torch_compile()` 会把 `cudagraph_mode` 降为 `NONE`，并在日志里说明原因。

### 3.3 DYNAMO_TRACE_ONCE

```text
CompilationMode.DYNAMO_TRACE_ONCE
```

含义：

```text
通过 Dynamo 做一次 trace，并去掉 guards，避免后续服务请求反复 recompile。
```

它仍然使用 vLLM 的 compile wrapper 机制（`TorchCompileWithNoGuardsWrapper`），但不走完整的 vLLM piecewise compilation 设计。

### 3.4 VLLM_COMPILE

```text
CompilationMode.VLLM_COMPILE
```

这是 vLLM 自定义 compile 主路径。

典型流程：

```text
@support_torch_compile
  → TorchCompileWithNoGuardsWrapper
  → torch.compile(..., backend=VllmBackend)
  → Dynamo 捕获 FX graph
  → VllmBackend.__call__ → split_graph(splitting_ops)
  → PiecewiseCompileInterpreter 创建 PiecewiseBackend
  → wrap_with_cudagraph_if_needed 决定是否套 CUDAGraphWrapper(PIECEWISE)
  → 编译结果打包成 VllmSerializableFunction
```

关键源码：

- `vllm/compilation/decorators.py`
- `vllm/compilation/wrapper.py`
- `vllm/compilation/backends.py`
- `vllm/compilation/piecewise_backend.py`
- `vllm/compilation/caching.py`
- `vllm/compilation/compiler_interface.py`

---

## 4. CUDAGraphMode：这一轮是否 graph replay

`CUDAGraphMode` 定义在 `vllm/config/compilation.py`，有两层含义：

```text
配置层：用户希望启用哪种 CUDA graph 策略；
运行时：这一轮实际是 FULL、PIECEWISE 还是 NONE。
```

当前它是 tuple-valued enum：

```text
NONE               = 0
PIECEWISE          = 1
FULL               = 2
FULL_DECODE_ONLY   = (FULL, NONE)
FULL_AND_PIECEWISE = (FULL, PIECEWISE)
```

配套方法：

```text
separate_routine()                 ：value 是否为 (decode, mixed) 组合
decode_mode() / mixed_mode()       ：拆出两类 batch 各自的 routine
has_mode(mode)                     ：组合模式是否包含某个具体 routine
requires_piecewise_compilation()   ：是否需要 piecewise 边界
without_piecewise()                ：去掉 piecewise 后的退路
max_cudagraph_mode()               ：组合里最强的 routine
has_full_cudagraphs()              ：是否包含 FULL
valid_runtime_modes()              ：只有 NONE / PIECEWISE / FULL 能进 ForwardContext
```

### 4.1 NONE

```text
CUDAGraphMode.NONE
```

含义：

```text
不 capture / replay CUDA graph。
```

但底层仍可能是 compiled callable。

所以：

```text
cudagraph_runtime_mode=NONE ≠ 完全 eager。
```

它只表示这一轮不做 graph replay。

### 4.2 PIECEWISE

```text
CUDAGraphMode.PIECEWISE
```

含义：

```text
只对 piecewise 子图 capture / replay。
```

子图来源有两种：

```text
- vLLM compile 切出的 FX 子图，外面套 CUDAGraphWrapper(PIECEWISE)；
- breakable CUDA graph：BreakableCUDAGraphWrapper 在运行时按 break 点分段捕获。
```

特点：

```text
- attention / KV update / dynamic Python control flow 通常在 graph 外；
- 对 metadata 动态性更宽容；
- 收益通常小于 full graph；
- 依赖 vLLM compile 或 breakable CUDA graph。
```

### 4.3 FULL

```text
CUDAGraphMode.FULL
```

含义：

```text
capture / replay 整个 model forward。
```

特点：

```text
- 覆盖 embedding、layers、attention、KV update、MLP、norm 等 forward 主体；
- 要求 input buffers、attention metadata、BatchExecutionDescriptor、kernel routine 都稳定；
- 对 backend 支持要求最高；
- 通常 decode 场景最容易命中。
```

当前实现里 FULL 由 `ModelCudaGraphManager` 持有并显式 replay（`run_fullgraph()`），不经过 `CUDAGraphWrapper`。

### 4.4 FULL_DECODE_ONLY

```text
CUDAGraphMode.FULL_DECODE_ONLY
```

含义：

```text
只有 uniform decode 类 batch 尝试 FULL；
prefill / mixed batch 不走 graph（mixed_mode() == NONE）。
```

它适合 attention backend 只支持 decode full graph，或者想省 graph 显存（例如 P/D 分离的 decode 实例）的场景。

### 4.5 FULL_AND_PIECEWISE

```text
CUDAGraphMode.FULL_AND_PIECEWISE
```

含义：

```text
decode 能 FULL 就用 FULL；
其他 batch 走 PIECEWISE；
都不命中时 NONE。
```

典型运行时分流：

```text
普通 decode / spec decode uniform batch
  → FULL

mixed prefill-decode / prefill
  → PIECEWISE

超出预算 / key miss / feature 不兼容
  → NONE
```

这是 V1 的默认配置，也是最能体现 vLLM 混合执行模式的配置。

---

## 5. prefill sizes、decode sizes 和 compile sizes 的关系

### 5.1 prefill 与 decode 分开配置

V2 runner 不再用单一 `cudagraph_capture_sizes` 表达所有档位，而是拆成两组：

```text
prefill_cudagraph_capture_token_sizes
  → 非 uniform decode batch（prefill、混合 batch）的 token 数档位。

decode_cudagraph_capture_request_sizes
  → uniform decode batch 的 request 数档位，
    实际按 num_reqs × query_len 捕获。
```

默认值由平台和 `CUDAGraphCaptureDefaults` 决定，对应的生成函数在 `vllm/config/compilation.py`：

```text
prefill_cudagraph_capture_grid()
decode_cudagraph_capture_grid()
varlen_decode_cudagraph_capture_grid()
decode_cudagraph_capture_shapes()
decode_cudagraph_capture_max_tokens()
validate_cudagraph_capture_grid()
```

`VllmConfig._set_cudagraph_sizes()` 负责把用户配置或默认网格解析成最终档位；`VllmConfig._split_cudagraph_capture_sizes()` 再把 legacy 的 `cudagraph_capture_sizes` / `max_cudagraph_capture_size` 拆到 prefill 与 decode 两组。

### 5.2 decode 图为什么按 request 数 × query length

`decode_cudagraph_capture_shapes()` 的规则是：

```text
对每个 query length q（1 + spec tokens 是常见值），
最多能放 max_reqs 个请求、且总 token 不超过 max_tokens；
把 request 数网格裁到该上限后，
每档生成 (num_reqs, q) 形状。
```

原因是 attention backend 会按捕获时的最大形状决定 buffer 和 kernel 形态，因此：

```text
更宽的 decode 图不能自动服务更长 query 的 batch，
必须把 (q, num_reqs) 一起写进 graph key。
```

`decode_cudagraph_capture_max_tokens()` 会取 `max_cudagraph_capture_size` 与 `max_decode_cudagraph_capture_tokens` 的较小值作为 token 预算。

### 5.3 compile_sizes 与 capture sizes

`compile_sizes` 是 Inductor / piecewise compile 使用的 static shape 集合。

它和 cudagraph capture sizes 关系密切，因为：

```text
如果某个 compiled subgraph 是按 size=A 编译的，
runtime 却被 cudagraph padding 到 size=B，
compiled 查表就得命中能容纳 B 的 range。
```

相关机制：

```text
post_init_cudagraph_sizes()：
  1. 展开 compile_sizes 中的 "cudagraph_capture_sizes"；
  2. 去重 compile_sizes；
  3. 排序 cudagraph_capture_sizes；
  4. 断言 cudagraph_capture_sizes 最大值等于 max_cudagraph_capture_size。

find_compile_range()：
  先看精确 compile size，否则找包含该 token 数的 compile range。

PiecewiseBackend.__call__()：
  用 sym_shape_indices 取 runtime shape，
  在 range_entries 里查已编译的 range，
  查不到就 assert 失败，不会静默 fallback 到 eager。
```

所以 `compile_sizes` 与 capture sizes 必须在配置归一阶段对齐，不能指望运行时悄悄改写。

---

## 6. 配置阶段的自动降级

用户配置的 mode 不是最终结果。`VllmConfig` 和 `CompilationConfig` 会根据模型、环境变量、并行配置、backend 能力自动修正。

### 6.1 enforce_eager

如果：

```text
model_config.enforce_eager=True
```

则 `VllmConfig.__post_init__` 会：

```text
compilation_config.mode = NONE
compilation_config.cudagraph_mode = NONE
```

非 fault-tolerance 场景还会关闭 JIT kernel warmup。

### 6.2 TORCH_COMPILE_DISABLE

如果环境变量 `TORCH_COMPILE_DISABLE=1`，vLLM 会把 `compilation_config.mode` 改成 `NONE`。

### 6.3 mode 不支持 piecewise

`VllmConfig._normalize_piecewise_cudagraph_mode()` 检查：

```text
cudagraph_mode.requires_piecewise_compilation()
and mode != VLLM_COMPILE
and not breakable_cudagraph_enabled
```

满足时用 `without_piecewise()` 降级：

```text
PIECEWISE          → NONE
FULL_AND_PIECEWISE → FULL_DECODE_ONLY
```

降级到 `NONE` 时会同时清空 capture sizes。

### 6.4 splitting_ops 为空或 attention fusion

`CompilationConfig.set_splitting_ops_for_v1()` 会处理两类情况：

```text
splitting_ops == []（显式清空）：
  PIECEWISE          → NONE
  FULL_AND_PIECEWISE → FULL

pass_config.fuse_attn_quant 且不用 inductor graph partition：
  set_splitting_ops_for_attn_fusion() 把 splitting_ops 设为 []，
  并强制 cudagraph_mode = FULL。
```

### 6.5 DeepEP high-throughput + DP

`set_splitting_ops_for_v1()` 中：

```text
all2all_backend == deepep_high_throughput
and data_parallel_size > 1
and cudagraph_mode != NONE
```

会直接禁用 CUDA graph，因为该 All2All backend 与 CUDA Graph 兼容性有限。

### 6.6 pooling model

`VllmConfig.__post_init__` 中，pooling model 不支持 FULL cudagraph，会降级为 `PIECEWISE`。

原因是 pooling 输出形态和请求级 pooling metadata 更动态。

### 6.7 encoder-decoder

encoder-decoder 模型只允许更保守的 cudagraph 模式，会降级为 `FULL_DECODE_ONLY`。

原因：

```text
encoder input / encoder output / cross attention metadata 更动态。
```

逐轮执行时，如果本轮调度了 encoder input，`execute_model()` 会设置 `skip_compiled=True`，并通过 `need_eager` 强制本轮 `NONE`。

### 6.8 KV connector

某些 KV connector 与 FULL graph 不兼容：`KVConnectorFactory` 返回的 connector 类若 `requires_piecewise_for_cudagraph()` 为真，`cudagraph_mode` 会被降为 `PIECEWISE`。

### 6.9 STOCK_TORCH_COMPILE

`VllmConfig._disable_cudagraphs_for_stock_torch_compile()` 会在 stock compile 下把 cudagraph 全部关掉。

### 6.10 其他硬限制

```text
HiSparse + cudagraph_mode=FULL        → 直接 ValueError
MoonEP（use_all2all）                 → cudagraph_mode = NONE
平台不支持 static graph mode          → cudagraph_mode = NONE
piecewise 需要但没有 compile/breakable → 见 resolve_cudagraph_mode_and_sizes 降级
```

---

## 7. attention backend 如何修正 cudagraph mode

FULL graph 是否可用，很大程度取决于 attention backend。

attention backend 通过 `AttentionCGSupport` 声明能力，定义在 `vllm/v1/attention/backend.py`：

```text
ALWAYS (3)：
  支持 mixed prefill-decode 和 uniform decode 的 full graph。

UNIFORM_BATCH (2)：
  只支持所有 request query length 一致的 batch（可用于 spec decode）。

UNIFORM_SINGLE_TOKEN_DECODE (1)：
  只支持普通单 token decode。

NEVER (0)：
  不支持 full cudagraph。
```

能力由 `AttentionMetadataBuilder.get_cudagraph_support()` 返回；`vllm/v1/worker/gpu/attn_utils.py` 的 `get_attn_cg_support()` 对所有 attention group 取最小值，得到 `AttentionCGSupportInfo(min_cg_support, min_cg_attn_backend)`。

`GPUModelRunner.initialize_kv_cache()` 拿到这个结果后调用：

```text
CompilationConfig.resolve_cudagraph_mode_and_sizes(
  min_cg_support,
  min_cg_attn_backend,
  uniform_decode_query_len,
  kv_cache_config=...,
  max_num_reqs=...,
  is_profiling=...,
  piecewise_capture_available=...,
)
```

典型修正：

```text
mixed_mode == FULL 但 backend 不是 ALWAYS：
  splitting_ops 含 attention            → FULL_AND_PIECEWISE
  否则                                  → FULL_DECODE_ONLY
  backend == NEVER                      → 直接 ValueError

decode_mode == FULL 但 backend == NEVER：
  可 piecewise（VLLM_COMPILE + attention 在 split 里，或 inductor partition）
                                        → PIECEWISE
  否则                                  → NONE

spec decode（uniform_decode_query_len > 1）且 backend 弱于 UNIFORM_BATCH：
  splitting_ops 含 attention            → PIECEWISE
  否则                                  → NONE

piecewise 不可用但 mode 仍需要 piecewise：
  without_piecewise() 降级并 warning_once

Mamba 层且 max_num_reqs > num_blocks：
  直接 ValueError（每个 decode 序列需要一个 Mamba cache block）
```

所以调试时要注意：

```text
命令行里配置的 cudagraph_mode 不是最终 runtime mode。
```

最终要看 attention backend 初始化后的 `compilation_config.cudagraph_mode`。

---

## 8. CudaGraphManager：候选 descriptor 和运行时 dispatch

`CudaGraphManager` 定义在 `vllm/v1/worker/gpu/cudagraph_utils.py`，`ModelCudaGraphManager` 是它的模型特化子类。

它维护三类状态：

```text
_capture_descs[mode]                ：按 mode 分组的捕获列表（宽度降序）
_decode_descs[(q, loras, ubatch)]   ：uniform decode 的 request 数查表
_candidates[(num_tokens, loras)]    ：token-keyed 图的候选列表
graphs[BatchExecutionDescriptor]    ：已捕获的 FULL graph
```

dispatch key 是 `BatchExecutionDescriptor`：

```text
cg_mode
num_tokens
num_reqs               （PIECEWISE 可为 None，表示不需要 request padding）
uniform_token_count    （uniform decode 的 query length）
max_query_len          （varlen decode 的 query 上界）
num_active_loras
num_ubatches           （DBO microbatch 数）
```

### 8.1 初始化候选

入口：`CudaGraphManager._init_candidates()`，在构造时调用。

```text
1. cudagraph_mode == NONE：不建任何候选。
2. 读 prefill token sizes，丢掉超过 max_num_seqs * max_model_len 的档位。
3. 读 decode request sizes：
   - separate_routine() 且 decode_mode != NONE 才捕获 decode 图；
   - varlen decode（adaptive verification）按 token-keyed 图捕获；
   - 否则按 (request 数, query length) 生成 decode 候选。
4. 为每个档位 × lora_capture_cases 生成 descriptor，
   必要时追加 DBO microbatch 版本（num_ubatches）。
5. token-keyed 候选按 num_tokens 建查表（键覆盖 0..该档位），
   decode 候选按 request 数建“最小可服务图”索引。
```

`lora_capture_cases` 来自 `get_lora_capture_cases()`：

```text
cudagraph_specialize_lora=True  → [0] + 到 max_loras 的 2 的幂 + max_loras+1
cudagraph_specialize_lora=False → [0, max_loras + 1]
LoRA 未启用                     → [0]
```

### 8.2 运行时 dispatch

入口：`CudaGraphManager.dispatch()`。

```text
effective_loras = _resolve_effective_loras(num_active_loras)

if graphs_captured and num_tokens > 0:
    candidates = _candidates.get((num_tokens, effective_loras), [])
    if uniform_token_count is not None:
        # 先尝试同 query length 的最小 decode 图
        n = cdiv(num_tokens, uniform_token_count)
        candidates = [decode_descs[n], *candidates]
    for desc in candidates:
        if _is_compatible(desc, ...):
            return desc

return BatchExecutionDescriptor(cg_mode=NONE, num_tokens=num_tokens, ...)
```

`_is_compatible()` 的判定维度：

```text
uniform_token_count 匹配（PIECEWISE 为 None 时任意）
max_query_len 上界满足（None 表示不约束）
desc.num_reqs >= num_reqs（PIECEWISE 为 None 表示不要求）
desc.num_tokens >= num_tokens
desc.num_active_loras == effective_loras
desc.num_ubatches == num_ubatches
```

注意两点当前行为：

```text
1. 图还没捕获完（_graphs_captured=False）时 dispatch 一律返回 NONE，
   capture 阶段因此不会被误 dispatch 到半成品图。

2. 超出预算、没有匹配档位时不会抛错，
   自然落到 cg_mode=NONE 的 eager descriptor。
```

### 8.3 DP 场景

`vllm/v1/worker/gpu/dp_utils.py` 的 `dispatch_cg_and_sync_dp()` 是 runner 的入口：

```text
need_eager（profile / skip_compiled）→ 直接 NONE
否则 cudagraph_manager.dispatch(...)

dp_size == 1：本地决定，必要时按 ubatch 阈值改走 eager

dp_size > 1：
  cpu_all_reduce 交换 num_tokens / cg_mode / uniform / max_query_len /
                    num_reqs / allow_ubatching / allow_skip_drafts
  取 cg_mode 最小值作为 synced mode（最保守）
  用各 rank 最大 token 数重新 dispatch
  把结果写回 DPSyncState，供 drafter 复用，避免重复 collective
```

这替代了旧的 `valid_modes` / `invalid_modes` 传参方式：现在是“先本地 dispatch，再跨 rank 取交集/最保守值”。

---

## 9. GPUModelRunner 每轮如何决定 runtime mode

主入口：`GPUModelRunner.execute_model()`。

它先收集 batch 事实：

```text
num_reqs / num_toks / max_query_len
gather_batch_req_state() → BatchReqState + uniform_tok_count
num_active_loras（LoRA 场景）
skip_compiled（encoder-decoder 且本轮有 encoder input）
```

然后：

```text
batch_desc, dp_sync_state = dispatch_cg_and_sync_dp(
    cudagraph_manager,
    num_reqs, num_toks, uniform_tok_count,
    dp_size, dp_rank,
    max_query_len=...,
    need_eager=is_profile or skip_compiled,
    num_active_loras=...,
    allow_ubatching=...,
    uniform_decode=(uniform_tok_count == decode_query_len),
    allow_skip_drafts=scheduler_output.skip_drafts,
)
```

`uniform_tok_count` 由 `get_uniform_decode_token_count()` 判定：只有当 batch 满足 `num_tokens == max_query_len * num_reqs` 且 `decode_graph_eligible` 时才返回 query length，否则为 None。

得到 `batch_desc` 后，后续全部按它准备：

```text
num_tokens_padded = max(num_tokens, batch_desc.num_tokens)
num_reqs_padded    = batch_desc.num_reqs or num_reqs
is_padding 掩码、slot mapping padding
attention metadata shape
ubatch slices（num_ubatches > 1）
```

`cudagraph_stats` 只在 `observability_config.cudagraph_metrics=True` 且非 dummy run 时生成。

---

## 10. ForwardContext 如何传递 runtime mode

`ForwardContext` 定义在 `vllm/forward_context.py`；`set_forward_context()` 是同文件的 context manager。

`execute_model()` 在 PIECEWISE / eager 分支里调用：

```text
set_forward_context(
  attn_metadata,
  vllm_config,
  num_tokens=input_batch.num_tokens_after_padding,
  cudagraph_runtime_mode=batch_desc.cg_mode,
  num_tokens_across_dp=dp_sync_state and dp_sync_state.num_tokens_across_dp,
  batch_descriptor=BatchDescriptor(
      num_tokens=input_batch.num_tokens_after_padding,
      num_active_loras=batch_desc.num_active_loras,
  ),
  ubatch_slices=ubatch_slices,
  slot_mapping=slot_mappings_by_layer,
  skip_compiled=skip_compiled,
  is_padding=input_batch.is_padding,
)
```

这一步的意义是：

```text
ModelRunner 不把 cudagraph_mode 显式传给每层模型；
模型内部的 wrapper、attention layer、custom op 都从 ForwardContext 读取同一个运行态。
```

主要消费方：

```text
CUDAGraphWrapper / BreakableCUDAGraphWrapper：
  读取 cudagraph_runtime_mode / batch_descriptor。

@support_torch_compile 注入的 __call__：
  读取 skip_compiled。

Attention backend：
  读取 attn_metadata / slot_mapping / is_padding。

MoE / DP：
  读取 dp_metadata。

UBatchRunner：
  读取 ubatch_slices。
```

FULL 分支不走这条路径：它直接 `cudagraph_manager.run_fullgraph(batch_desc)`，metadata 在 capture 时已固化。

---

## 11. wrapper 如何根据 runtime mode 执行

### 11.1 PIECEWISE：CUDAGraphWrapper

`CUDAGraphWrapper` 定义在 `vllm/compilation/cuda_graph.py`，实例在 `wrap_with_cudagraph_if_needed()` 或 `maybe_use_cudagraph_partition_wrapper()` 里创建，`runtime_mode=PIECEWISE`。

核心逻辑：

```text
if not is_forward_context_available():
  return runnable(...)

ctx = get_forward_context()
mode = ctx.cudagraph_runtime_mode
batch_descriptor = ctx.batch_descriptor

if mode == NONE or mode != self.runtime_mode:
  return runnable(...)

entry = concrete_cudagraph_entries[batch_descriptor]（不存在则新建）

if entry.cudagraph is None:
  with torch.cuda.graph(graph, pool, stream=current_stream()):
      output = runnable(...)
  entry.output = weak_ref_tensors(output)
  entry.cudagraph = graph
  return output

DEBUG 下校验输入地址与 capture 时一致
entry.cudagraph.replay()
return entry.output
```

这说明：

```text
runtime mode 的最终执行不是在 execute_model 里 if/else，
而是在 wrapper.__call__() 里根据 ForwardContext 自动生效。
```

### 11.2 PIECEWISE：breakable 变体

`BreakableCUDAGraphWrapper` 定义在 `vllm/compilation/breakable_cudagraph.py`，接口与 `CUDAGraphWrapper` 一致：

```text
- 没有 forward context → 直接 eager；
- mode 不匹配 / NONE → 直接 eager；
- 否则按 batch_descriptor（可叠加 key_fn）懒惰 capture，之后 replay。
```

区别是它用 `BreakableCUDAGraphCapture` 在运行时按 stream-capture break 分段，而不是依赖 torch.compile 的 FX 切图。

### 11.3 FULL：显式 replay

```text
if batch_desc.cg_mode == FULL:
    self.kv_connector.pre_forward(...)
    model_output = self.cudagraph_manager.run_fullgraph(batch_desc)
```

`run_fullgraph()` 断言 descriptor 已捕获、同步 offloader 的 copy stream，然后 replay，返回持久输出 buffer 的切片。

---

## 12. runtime mode 和 eager / compiled 的组合关系

### 12.1 cudagraph NONE + compiled callable

```text
CompilationMode = VLLM_COMPILE
cudagraph_runtime_mode = NONE
```

含义：

```text
不 replay CUDA graph，
但底层 model.__call__ 仍可能走 compiled callable。
```

这通常发生在：

```text
- batch 超过 capture 预算；
- BatchExecutionDescriptor 无匹配候选；
- 本轮被 need_eager 强制 eager；
- mixed batch 没有 piecewise 图。
```

### 12.2 cudagraph FULL + eager runnable

```text
CompilationMode = NONE
cudagraph_runtime_mode = FULL
```

含义：

```text
不使用 torch.compile，
但整个 eager model forward 被 full CUDA graph capture/replay。
```

这说明 full CUDA graph 和 compilation 可以正交。

注意：`STOCK_TORCH_COMPILE` 是例外，配置阶段就会把 cudagraph 关掉。

### 12.3 PIECEWISE + vLLM compile

```text
CompilationMode = VLLM_COMPILE
cudagraph_runtime_mode = PIECEWISE
```

含义：

```text
只 replay vLLM compile split 出来的子图，
attention / dynamic ops 可能仍在 graph 外。
```

### 12.4 FULL_AND_PIECEWISE

配置：

```text
CompilationMode = VLLM_COMPILE
CUDAGraphMode = FULL_AND_PIECEWISE
```

runtime：

```text
uniform decode 命中 decode 图：
  cg_mode = FULL，ModelCudaGraphManager 直接 replay；
  图内的 piecewise wrapper 在 capture 时已固化，运行时不再判断。

prefill / mixed 命中 token-keyed 图：
  cg_mode = PIECEWISE，执行 model → 内层 CUDAGraphWrapper replay。

都不命中：
  cg_mode = NONE，直接 eager / compiled forward。
```

---

## 13. 几个典型 runtime 场景

### 13.1 普通 decode

```text
num_tokens = num_reqs
max_query_len = 1
uniform_tok_count = 1
```

如果存在 `(q=1, n=num_reqs)` 或更宽的 decode 图：

```text
cg_mode = FULL
```

否则可能：

```text
PIECEWISE（token-keyed）或 NONE
```

这是 CUDA graph 最容易发挥收益的场景。

### 13.2 speculative decode 验证步

```text
decode_query_len = 1 + num_speculative_tokens（+ drafter 额外 slot）
num_tokens = num_reqs * decode_query_len
uniform_tok_count = decode_query_len
```

如果 attention backend 支持 uniform batch full graph，且捕获了该 query length 的图，可能走 FULL。

否则退到：

```text
PIECEWISE / NONE
```

decode 图的 key 里带 query length，所以 spec 长度变化不会错误复用旧图。

### 13.3 mixed prefill-decode

```text
部分请求 prefill 多 token
部分请求 decode 1 token
uniform_tok_count = None
```

通常难以命中 decode FULL 图。

在 `FULL_AND_PIECEWISE` 下常见结果：

```text
cg_mode = PIECEWISE
```

如果 piecewise 不可用，则：

```text
cg_mode = NONE
```

### 13.4 profiling / encoder input

`need_eager` 为真时直接走 eager descriptor：

```text
is_profile=True            → 内存 profiling 的 dummy run
skip_compiled=True         → encoder-decoder 本轮调度了 encoder input
```

对应实现：

```text
dispatch_cg_and_sync_dp(..., need_eager=is_profile or skip_compiled, ...)
```

原因是这两类 forward 的 metadata 或语义都更动态。

### 13.5 active LoRA

LoRA 会进入 `BatchExecutionDescriptor`：

```text
num_active_loras
```

`_resolve_effective_loras()` 把真实 active 数映射到已捕获的 case（向上取最小 case，超过最大 case 则 clamp）。

如果没有任何 case 能匹配，dispatch 会落到 NONE，而不是复用错图。

### 13.6 超出 capture 预算

如果：

```text
num_tokens 超过最宽的 token-keyed 图
或 decode 图都不满足兼容条件
```

结果：

```text
cg_mode = NONE
```

### 13.7 DBO microbatch

`num_ubatches > 1` 的 descriptor 只在满足阈值时生成；`dispatch` 时也要求 `num_ubatches` 一致。

不满足时，`dispatch_cg_and_sync_dp` 会改走 eager descriptor（仍带 microbatch 切分）。

---

## 14. runtime mode 统计如何观察

如果开启：

```text
observability_config.cudagraph_metrics=True
```

`execute_model()` 会生成：

```text
CUDAGraphStat(
  num_unpadded_tokens,
  num_padded_tokens,
  num_paddings,
  runtime_mode,
)
```

这些统计通过 `ModelRunnerOutput.cudagraph_stats` 返回。

它可以回答：

```text
- 本轮到底是 FULL / PIECEWISE / NONE？
- 真实 token 数是多少？
- padding 到多少？
- padding waste 有多大？
- 某个 workload 为什么 graph 命中率低？
```

---

## 15. 容易混淆的点

### 15.1 `CompilationMode.NONE` 是否等于没有 CUDA graph？

不一定。

```text
CompilationMode.NONE 只表示不 torch.compile；
FULL cudagraph 仍然可以包住 eager forward。
```

### 15.2 `CUDAGraphMode.NONE` 是否等于完全 eager？

不一定。

```text
CUDAGraphMode.NONE 只表示不 replay CUDA graph；
底层仍可能是 torch.compile / vLLM compile 后的 callable。
```

### 15.3 `FULL` 是否表示整个 Engine step 被 capture？

不是。

```text
FULL graph 指 full model forward，
不是 Scheduler + logits + sampler + output processor 的全链路。
```

### 15.4 配置了 FULL 为什么 runtime 不是 FULL？

可能原因：

```text
- attention backend 自动降级（resolve_cudagraph_mode_and_sizes）；
- 本轮不是 uniform decode，decode 图不匹配；
- 本轮被 need_eager 强制 eager；
- BatchExecutionDescriptor 没有匹配候选；
- 超出 capture 预算；
- DP rank 协调后取到更保守的 mode；
- LoRA case 不匹配。
```

### 15.5 capture sizes 是 request 数还是 token 数？

两者都有，取决于图类型：

```text
prefill / mixed 图：token 数（prefill_cudagraph_capture_token_sizes）
uniform decode 图：request 数 × query length
                   （decode_cudagraph_capture_request_sizes）
varlen decode 图：token 数
```

统一描述是 `BatchExecutionDescriptor`：里面既有 `num_tokens`，也可能有 `num_reqs`、`uniform_token_count`、`max_query_len`。

---

## 16. 最小伪代码

### 16.1 初始化配置

```text
config = CompilationConfig(...)
vllm_config.__post_init__():
  _normalize_piecewise_cudagraph_mode(...)
  平台 / 模型能力降级（pooling, encoder-decoder, KV connector, ...）
  _set_cudagraph_sizes() → post_init_cudagraph_sizes()

attn_cg_support = get_attn_cg_support(attn_groups, vllm_config)
config.resolve_cudagraph_mode_and_sizes(
  attn_cg_support.min_cg_support,
  attn_cg_support.min_cg_attn_backend,
  decode_query_len,
  kv_cache_config=...,
  max_num_reqs=...,
  piecewise_capture_available=...,
)

cudagraph_manager = ModelCudaGraphManager(
  vllm_config, device, config.cudagraph_mode, decode_query_lens=..., ...
)
```

### 16.2 每轮 dispatch

```text
num_reqs = len(scheduler_output.num_scheduled_tokens)
num_toks = scheduler_output.total_num_scheduled_tokens
batch_req_state, uniform_tok_count = gather_batch_req_state(scheduler_output, dummy_run)

num_active_loras = get_num_active_loras_for_dispatch(...)
skip_compiled = is_encoder_decoder and scheduled_encoder_inputs

batch_desc, dp_sync_state = dispatch_cg_and_sync_dp(
  cudagraph_manager, num_reqs, num_toks, uniform_tok_count,
  dp_size, dp_rank,
  max_query_len=max_query_len,
  need_eager=is_profile or skip_compiled,
  num_active_loras=num_active_loras,
  allow_ubatching=...,
  uniform_decode=uniform_tok_count == decode_query_len,
)
```

### 16.3 forward 分支

```text
if batch_desc.cg_mode == FULL:
    model_output = cudagraph_manager.run_fullgraph(batch_desc)
else:
    with set_forward_context(
        attn_metadata,
        cudagraph_runtime_mode=batch_desc.cg_mode,
        batch_descriptor=BatchDescriptor(num_tokens=..., num_active_loras=...),
        slot_mapping=slot_mappings_by_layer,
        skip_compiled=skip_compiled,
    ):
        if batch_desc.cg_mode == PIECEWISE:
            model_output = cudagraph_manager.run_pw_graph(model, model_inputs)
        else:
            model_output = model(**model_inputs)
```

```text
# CUDAGraphWrapper.__call__（PIECEWISE）
ctx = get_forward_context()

if ctx.cudagraph_runtime_mode == NONE or ctx.cudagraph_runtime_mode != self.runtime_mode:
    return runnable(...)

entry = concrete_cudagraph_entries[ctx.batch_descriptor]

if entry.cudagraph is None:
    capture runnable
else:
    entry.cudagraph.replay()

return entry.output
```

---

## 17. 一句话总结

`CompilationConfig` 决定 vLLM 的优化上限：是否 compile、是否 cudagraph、capture 哪些 shape、哪些 LoRA / spec / SP / backend 组合合法；运行时 `GPUModelRunner` 再根据本轮 batch、attention backend、LoRA、encoder、DP 协调等因素，把真实执行归一成 `CUDAGraphMode + BatchExecutionDescriptor`，FULL 交给 `ModelCudaGraphManager` 显式 replay，PIECEWISE / NONE 通过 `ForwardContext` 交给 wrapper。

最核心的结论是：

```text
compile mode 决定底层 runnable，cudagraph runtime mode 决定是否 replay；二者相关但不是同一个开关。
```
