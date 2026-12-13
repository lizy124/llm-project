# vLLM V1 Compilation / CUDA Graph 逻辑梳理

源码位置：

- `vllm/config/vllm.py`
- `vllm/config/compilation.py`
- `vllm/config/observability.py`
- `vllm/compilation/`
- `vllm/forward_context.py`
- `vllm/v1/worker/gpu_worker.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/cudagraph_utils.py`
- `vllm/v1/worker/gpu/cudagraph_warmup.py`
- `vllm/v1/worker/gpu/dp_utils.py`
- `vllm/v1/worker/gpu/ubatch_utils.py`
- `vllm/v1/worker/gpu/attn_utils.py`
- `vllm/v1/worker/encoder_cudagraph.py`
- `vllm/v1/attention/backend.py`
- `vllm/v1/attention/backends/`
- `vllm/model_executor/models/`
- `vllm/model_executor/layers/`
- `docs/design/torch_compile.md`
- `docs/design/cuda_graphs.md`

本文按“先定边界，再走初始化 capture，再走 runtime dispatch，最后拆 padding、attention metadata、fallback 和调试”的方式，梳理 vLLM V1 中 `torch.compile`、vLLM compile、CUDA graph capture / replay 如何嵌入 `GPUModelRunner.execute_model()` 主链路。

它和 `executor_worker_model_runner` 的执行链路关系很密切。可以先把它理解成执行层里的性能优化支线：

```text
SchedulerOutput
  → ModelRunner 准备输入、统计 batch 事实
  → CudaGraphManager 判断本轮走哪条执行路径
  → 必要时 padding 到固定 shape
  → 构造 capture / replay 兼容的 attention metadata
  → FULL: 显式 replay；PIECEWISE / NONE: set_forward_context(...) + forward
  → logits / sampler / output
```

本文不把 CUDA graph 讲成一个孤立模块，而是围绕一个核心问题展开：

```text
动态 serving batch 如何被整理成可编译、可 capture、可 replay 的稳定执行形态？
```

---

## 0. 梳理规划

参考 `executor_worker_model_runner` 目录的写法，本目录按“角色定位 → 配置 → 初始化 → runtime → 边界和调试”的顺序组织。

要回答的问题分成 11 组：

```text
1. Compilation 和 CUDA graph 在 vLLM 中分别解决什么问题？
2. CompilationConfig、cudagraph 配置和 runtime mode 如何决定执行路径？
3. Worker warmup / compile / CUDA graph capture 生命周期是什么？
4. 动态 batch 如何通过 padding / shape bucket 变成可 replay 形态？
5. ModelRunner 每轮如何选择 eager、compiled、cudagraph replay？
6. Attention metadata 在 capture 和 replay 时有什么特殊路径？
7. model forward 如何被 compile wrapper / graph manager 包装？
8. sampler / output 是否也被 capture，和 forward graph 的边界在哪里？
9. TP / PP / DP / DBO / MoE 等并行如何影响 compilation / cudagraph？
10. 哪些功能会导致 fallback 或禁用 cudagraph？
11. 如何调试 cudagraph miss、compile overhead、shape mismatch 和 graph replay 问题？
```

阅读顺序建议：

```text
compilation_and_cuda_graph_overview.md
  → 01_compilation_cuda_graph_role.md
  → 02_compile_config_and_runtime_modes.md
  → 03_warmup_and_capture_lifecycle.md
  → 04_batch_padding_and_shape_stability.md
  → 05_cudagraph_dispatch_flow.md
  → 06_attention_metadata_capture.md
  → 07_model_forward_compile_wrapper.md
  → 08_sampler_and_output_interaction.md
  → 09_parallelism_and_cudagraph.md
  → 10_limitations_and_fallbacks.md
  → 11_debugging_and_metrics.md
```

如果只想先抓住主线，可以先读总览，再读 `01`、`02`、`03`、`04`、`05`。

---

## 1. 一句话回答

Compilation / CUDA graph 都是 vLLM 执行层的性能优化机制，但优化对象不同。

```text
torch.compile / vLLM compile：
  优化模型 forward 的 Python / Dynamo / Inductor / custom pass 路径，
  尽量把 forward 转成更稳定、更高效的 compiled graph 或 kernel 组合。

CUDA graph：
  对固定 shape、固定内存地址、固定 kernel launch 序列做 capture，
  运行时 replay，减少每步 decode / small batch 的 kernel launch overhead。
```

它们共同面对的核心矛盾是：

```text
LLM serving 的 batch 是动态的，
但 CUDA graph replay 需要固定 shape、固定地址、固定 kernel launch 形态。
```

因此 vLLM 需要把：

```text
动态请求 / 动态 token / 动态 attention metadata
```

整理成：

```text
BatchExecutionDescriptor + padded buffers + capture-compatible metadata + ForwardContext
```

再交给 compiled forward 或 CUDA graph replay 执行。

一句话记忆：

```text
compile 优化 forward 图本身，CUDA graph 复用固定 shape 的 GPU launch 序列；二者都不改变调度和模型语义，只改变执行路径。
```

---

## 2. 总体流程图

### 2.1 初始化阶段

初始化阶段的目标是把模型、KV cache、compile graph、CUDA graph 都准备好。

```text
Worker.init_device()
  → 初始化 distributed / device / seed / memory snapshot
  → _init_workspace_and_model_runner() 创建 GPUModelRunner

Worker.load_model()
  → GPUModelRunner.load_model()
  → 加载模型权重、model_state / sampler / LoRA / drafter
  → STOCK_TORCH_COMPILE 时 compile_model_with_stock_torch()

Worker.determine_available_memory()
  → profile_run()
  → 可选 profile_cudagraph_memory()

Worker.initialize_from_config(kv_cache_config)
  → allocate KV cache
  → GPUModelRunner.initialize_kv_cache()
      → 建 attention group（get_attn_cg_support）
      → resolve_cudagraph_mode_and_sizes()
      → 创建 ModelCudaGraphManager（_init_candidates 生成候选）

Worker.compile_or_warm_up_model()
  → _compile_or_warm_up_model()
      → _dummy_run(...) 编译 / 预热
      → kernel_warmup() / 可选 warmup_kernels()
      → capture_model()
          → encoder_runner.capture()（可选）
          → cudagraph_manager.capture()
              → create_forward_fn(desc)
              → descs_to_warm() 选中的 descriptor 先 eager warmup（mode=NONE）
              → PIECEWISE: forward_fn(PIECEWISE)
              → FULL: torch.cuda.graph(...) + forward_fn(FULL)
```

关键源码位置：

- `vllm/v1/worker/gpu_worker.py`（`Worker.load_model` / `determine_available_memory` / `initialize_from_config` / `compile_or_warm_up_model`）
- `vllm/v1/worker/gpu/model_runner.py`（`GPUModelRunner.load_model` / `initialize_kv_cache` / `profile_run` / `capture_model`）
- `vllm/v1/worker/gpu/cudagraph_utils.py`（`ModelCudaGraphManager.capture` / `CudaGraphManager.capture`）
- `vllm/v1/worker/gpu/cudagraph_warmup.py`（`descs_to_warm`）

### 2.2 运行阶段

真实请求执行时，CUDA graph dispatch 发生在 forward 前。

```text
SchedulerOutput
  → GPUModelRunner.execute_model()
  → update_pp_decode_requests / finish_requests / free_states / add_requests / update_requests
  → gather_batch_req_state()
      → 排序请求、统计 num_tokens / num_reqs / max_query_len
      → get_uniform_decode_token_count()
  → dispatch_cg_and_sync_dp()
      → CudaGraphManager.dispatch()
      → DP>1 时跨 rank 取最保守 mode 与最大 token 数
      → 得到 BatchExecutionDescriptor
  → prepare_inputs()
      → num_tokens_after_padding = max(num_tokens, batch_desc.num_tokens)
      → is_padding 掩码
  → prepare_attn()
      → block tables / slot mappings（padding 行填 PAD_SLOT_ID）
  → model_state.prepare_attn()
      → attention metadata
  → 执行分支：
      FULL      → cudagraph_manager.run_fullgraph(batch_desc)
      PIECEWISE → set_forward_context(...) + cudagraph_manager.run_pw_graph(...)
      NONE      → set_forward_context(...) + model(**model_inputs)
  → hidden_states / IntermediateTensors
  → sample_tokens → compute_logits / pooling → sampler / output
```

关键源码位置：

- `vllm/v1/worker/gpu/model_runner.py`（`GPUModelRunner.execute_model` / `gather_batch_req_state` / `prepare_inputs` / `prepare_attn`）
- `vllm/v1/worker/gpu/dp_utils.py`（`dispatch_cg_and_sync_dp`）
- `vllm/v1/worker/gpu/cudagraph_utils.py`（`CudaGraphManager.dispatch` / `run_fullgraph` / `run_pw_graph`）
- `vllm/compilation/cuda_graph.py`（`CUDAGraphWrapper.__call__`）

---

## 3. 核心概念

### 3.1 `CompilationMode`

定义位置：`vllm/config/compilation.py`

它描述 torch compile / vLLM compile 层怎么工作：

```text
NONE：
  不使用 torch.compile，模型按 eager pytorch 执行。

STOCK_TORCH_COMPILE：
  使用 PyTorch 原生 model.compile / torch.compile 路径。

DYNAMO_TRACE_ONCE：
  做一次 Dynamo trace 并去掉 guards，避免后续反复 recompile。

VLLM_COMPILE：
  使用 vLLM 自定义 backend、piecewise compilation、custom pass、compile cache。
```

### 3.2 `CUDAGraphMode`

定义位置：`vllm/config/compilation.py`

它描述 CUDA graph 的 capture / replay 模式：

```text
NONE：
  不使用 CUDA graph。

PIECEWISE：
  只 capture / replay piecewise 子图。

FULL：
  capture / replay 整个 model forward。

FULL_DECODE_ONLY：
  值为 (FULL, NONE)，decode 走 FULL，非 decode 场景不走 graph。

FULL_AND_PIECEWISE：
  值为 (FULL, PIECEWISE)，decode 走 FULL，其他 batch 走 PIECEWISE。
```

它是 tuple-valued enum：`decode_mode()` / `mixed_mode()` 拆出两类 routine，`valid_runtime_modes()` 只允许 `NONE` / `PIECEWISE` / `FULL` 进入运行时。

实际运行时每轮最终会落到：

```text
FULL / PIECEWISE / NONE
```

配置里的组合模式会在 `_init_candidates()` 和 `dispatch()` 时拆成具体 runtime mode。

### 3.3 `CompilationConfig`

定义位置：`vllm/config/compilation.py`

它控制：

```text
- compile mode；
- compile backend；
- compile sizes / ranges；
- splitting ops / inductor graph partition；
- cudagraph mode；
- prefill token sizes / decode request sizes；
- prefill / decode 的 token 预算；
- LoRA cudagraph specialization；
- breakable cudagraph 开关；
- multimodal encoder compile / cudagraph；
- debug dump / compile cache。
```

可以记成：

```text
CompilationConfig 是启动时“能不能 compile / 能不能 graph / capture 哪些 shape”的配置入口。
```

### 3.4 `BatchExecutionDescriptor`

定义位置：`vllm/v1/worker/gpu/cudagraph_utils.py`

它是 CUDA graph dispatch / capture 的 key：

```text
cg_mode
num_tokens
num_reqs
uniform_token_count
max_query_len
num_active_loras
num_ubatches
```

含义：

```text
num_tokens：padded 后 token 数；
num_reqs：FULL graph 下 attention metadata 依赖请求数，PIECEWISE 可为 None；
uniform_token_count：uniform decode 的 per-request token 数；
max_query_len：varlen decode 的 query 上界；
num_active_loras：LoRA graph key 维度；
num_ubatches：DBO microbatch 数。
```

`CudaGraphManager` 不是按“当前请求 id”查 graph，而是按 `BatchExecutionDescriptor` 匹配已捕获的图（`_is_compatible()`）。

### 3.5 `BatchDescriptor`

定义位置：`vllm/forward_context.py`

它是 `CUDAGraphWrapper` 的 replay key，字段更少：

```text
num_tokens
num_reqs（PIECEWISE 可为 None）
uniform
num_active_loras
```

区别：

```text
BatchExecutionDescriptor：runner 内部 dispatch / capture 用，信息更全；
BatchDescriptor：写进 ForwardContext，只服务 PIECEWISE wrapper。
FULL 模式不写 batch_descriptor，由 runner 直接 replay。
```

### 3.6 `ForwardContext`

定义位置：`vllm/forward_context.py`

它是 runtime 控制总线，保存：

```text
attn_metadata
slot_mapping
dp_metadata
cudagraph_runtime_mode
batch_descriptor
ubatch_slices
is_padding
skip_compiled
```

`GPUModelRunner.execute_model()` 在 PIECEWISE / eager 分支调用：

```text
set_forward_context(...)
```

然后：

```text
CUDAGraphWrapper / BreakableCUDAGraphWrapper：读取 cudagraph_runtime_mode / batch_descriptor；
compile wrapper：读取 skip_compiled；
attention layer：读取 attn_metadata / slot_mapping / is_padding；
MoE / DP / ubatch：读取 dp_metadata / ubatch_slices。
```

---

## 4. Compilation 和 CUDA graph 的分层关系

这里最容易混淆：

```text
CUDAGraphMode.NONE 不等于没有 torch.compile。
```

要分两层看。

### 4.1 第一层：底层 runnable 是什么

底层 runnable 可能是：

```text
- 原始 eager model.forward；
- PyTorch stock torch.compile 后 callable；
- vLLM VllmBackend 编译后的 VllmSerializableFunction；
- PiecewiseBackend 子图；
- breakable CUDA graph 包装的 forward。
```

这由 `CompilationMode` 和 model wrapper 决定。

### 4.2 第二层：这一轮是否 replay CUDA graph

runtime mode 可能是：

```text
FULL：
  ModelCudaGraphManager 显式 replay。

PIECEWISE：
  CUDAGraphWrapper / BreakableCUDAGraphWrapper 生效。

NONE：
  所有 graph 路径 pass-through。
```

这由 `CudaGraphManager.dispatch()` 和 `ForwardContext` 决定。

所以可能出现：

```text
compiled callable + cudagraph_runtime_mode=NONE：
  不 replay CUDA graph，但仍然是 compiled forward。

eager runnable + cudagraph_runtime_mode=FULL：
  不 torch.compile，但整段 eager forward 被 full CUDA graph replay。

VLLM_COMPILE + FULL_AND_PIECEWISE：
  decode 走 full graph，mixed batch 走 piecewise graph，不满足条件走 compiled/eager fallback。
```

唯一的硬冲突是 `STOCK_TORCH_COMPILE`：`VllmConfig._disable_cudagraphs_for_stock_torch_compile()` 会直接关掉 cudagraph。

---

## 5. Runtime dispatch 的主决策点

运行时选择 eager / compiled / cudagraph replay 的核心入口是：

```text
GPUModelRunner.execute_model() → dispatch_cg_and_sync_dp()
```

它负责：

```text
1. 判断本轮是否 uniform decode（gather_batch_req_state → uniform_tok_count）；
2. 判断是否有 encoder input（skip_compiled）或 profile run（need_eager）；
3. 调 CudaGraphManager.dispatch()；
4. DP 场景下跨 rank 同步 mode 和 padding；
5. 返回 BatchExecutionDescriptor 与 DPSyncState。
```

`CudaGraphManager.dispatch()` 的选择顺序是：

```text
1. 图还没捕获（_graphs_captured=False）或 num_tokens==0 → 返回 NONE descriptor；
2. 按 (num_tokens, effective_loras) 取 token-keyed 候选；
3. uniform decode 先尝试同 query length 的最小 decode 图；
4. 逐个候选做 _is_compatible() 判断；
5. 都不匹配 → 返回 NONE descriptor。
```

可以记成：

```text
FULL / PIECEWISE 优先，NONE 保证正确性。
```

---

## 6. CUDA graph 为什么需要 padding

CUDA graph replay 要求固定 shape。真实 serving batch 每轮都可能变化：

```text
- request 数不同；
- num scheduled tokens 不同；
- prefill / decode / mixed batch 不同；
- spec decode query length 不同；
- LoRA active count 不同；
- DP rank 上本地 token 数不同；
- attention metadata shape 不同。
```

vLLM 的做法是：

```text
真实 num_tokens
  → dispatch 得到 batch_desc（num_tokens 是已捕获的档位）
  → prepare_inputs() 里 num_tokens_after_padding = max(num_tokens, batch_desc.num_tokens)
  → 后续 input buffers / slot_mapping / attention metadata 按 padded shape 准备
```

关键源码：

- `vllm/v1/worker/gpu/model_runner.py`（`prepare_inputs` / `prepare_attn`）
- `vllm/v1/worker/gpu/cudagraph_utils.py`（`_init_candidates` / `dispatch` / `_is_compatible`）

padding 不是简单多算几个 token，它必须保证：

```text
- padding token 不写入真实 KV cache；
- padding request 不读到真实 block；
- padding 位置不参与 logits / sampling；
- attention metadata 的 shape 固定但语义安全；
- output 只切回真实 token / request。
```

最关键的保护是：

```text
padding token 的 slot_mapping = PAD_SLOT_ID（-1）；
padding 行在 input_buffers.is_padding 里标记为 True；
padding request 的 block_table 指向 NULL block。
```

---

## 7. Attention metadata 为什么是 CUDA graph 的核心约束

FULL CUDA graph 包含 attention，因此不只是 `input_ids` shape 固定，attention metadata 也必须能固定。

运行时入口是 `GPUModelRunner.execute_model()` 里的：

```text
attn_metadata = self.model_state.prepare_attn(
    input_batch,
    batch_desc.cg_mode,
    block_tables,
    slot_mappings,
    attn_groups,
    kv_cache_config,
    for_capture=dummy_run and batch_desc.cg_mode == FULL,
)
```

capture 时则走 `prepare_inputs_to_capture()` → `model_state.prepare_attn(..., for_capture=full_cudagraph)`。

构造的 `CommonAttentionMetadata` 会包含：

```text
query_start_loc
seq_lens
num_reqs
num_actual_tokens
max_query_len
max_seq_len
block_table_tensor
slot_mapping
positions
encoder_seq_lens
dcp_local_seq_lens
logits_indices_padded
```

capture 路径的特殊之处：

```text
FULL：for_capture=True，
      AttentionGroup.build_metadata_for_cudagraph_capture()
      → builder.build_for_cudagraph_capture()
      metadata 可以被 graph 复用。

PIECEWISE：for_capture=False，
      attention 作为 breakpoint 在 capture 时按 eager 执行，
      但 attention-like op 仍需要 metadata 才能跑。
```

attention backend 还通过 `AttentionCGSupport` 声明自己支持什么程度的 full graph：

```text
ALWAYS
UNIFORM_BATCH
UNIFORM_SINGLE_TOKEN_DECODE
NEVER
```

定义位置：`vllm/v1/attention/backend.py`。

如果 backend 能力不足，`resolve_cudagraph_mode_and_sizes()` 会在 attention 初始化阶段自动降级：

```text
FULL → FULL_AND_PIECEWISE / FULL_DECODE_ONLY / PIECEWISE / NONE
```

---

## 8. capture 生命周期

CUDA graph 通常不是第一轮真实请求临时 capture，而是在 Worker 初始化 / warmup 阶段提前 capture 一组固定 shape。

主入口：`GPUModelRunner.capture_model()`

```text
GPUModelRunner.capture_model()
  → 没有 encoder / decoder 图可捕获 → warning + 返回 0
  → compilation_counter.num_gpu_runner_capture_triggers += 1
  → freeze_gc_for_cudagraph_capture() + empty_cache()
  → encoder_runner.capture()（可选）
  → cudagraph_manager.capture(...)
  → model_state.capture_inner_cudagraphs(...) / speculator.capture()（可选）
  → lock_workspace()
  → 记录耗时与 graph 显存
```

`CudaGraphManager.capture()` 的捕获顺序：

```text
PIECEWISE first
FULL second
```

每组内部按大 shape 优先 capture。

目的：

```text
先 capture 大图，让小图尽量复用 CUDA graph memory pool，降低额外显存占用；
FULL 图宽度不超过最宽 PIECEWISE 图时，还能直接复用已分配的缓冲。
```

每个 descriptor 的 capture 又分两步：

```text
create_forward_fn(desc)
  → 若 desc 被 descs_to_warm() 选中：先 forward_fn(CUDAGraphMode.NONE) 做 eager warmup
  → FULL / breakable：warmup 后重建 forward_fn（eager 已消费 metadata）
  → 然后 PIECEWISE: forward_fn(PIECEWISE) 或 FULL: torch.cuda.graph(...) + forward_fn(FULL)
```

warmup 用 `NONE`，是为了预热 kernel、workspace、attention backend；真正 capture 时才让 graph manager / wrapper 进入 CUDA graph capture。

---

## 9. Graph wrapper 的边界

`CUDAGraphWrapper` 定义在 `vllm/compilation/cuda_graph.py`。

它不负责准备 input buffers，也不负责判断本轮 batch 是否应该 graph。

源码注释说明：

```text
CUDAGraphWrapper does not store persistent buffers or copy runtime inputs.
We assume implementing them is done outside of the wrapper.
```

因此边界是：

```text
ModelRunner / CudaGraphManager：
  决定本轮 runtime mode 和 padded descriptor；
  准备持久 input buffer、slot_mapping、attention metadata、输出缓冲。

CUDAGraphWrapper / BreakableCUDAGraphWrapper：
  从 ForwardContext 读取 runtime mode 和 BatchDescriptor；
  mode 不匹配就 pass-through；
  key 未 capture 时 capture；
  key 已 capture 时 replay。

ModelCudaGraphManager：
  持有 FULL graph，运行时显式 replay 并切片持久输出。
```

`__call__()` 的核心逻辑：

```text
if not is_forward_context_available():
  return runnable(...)

ctx = get_forward_context()
mode = ctx.cudagraph_runtime_mode
batch_descriptor = ctx.batch_descriptor

if mode == NONE or mode != self.runtime_mode:
  return runnable(...)

entry = concrete_cudagraph_entries[batch_descriptor]
if entry.cudagraph is None:
  capture runnable into torch.cuda.graph
else:
  entry.cudagraph.replay()
return entry.output
```

---

## 10. 和 model forward / logits / sampler 的边界

CUDA graph 的主要边界是三条执行分支：

```text
FULL:
  model_output = cudagraph_manager.run_fullgraph(batch_desc)

PIECEWISE / NONE:
  with set_forward_context(...):
      model_output = run_pw_graph(...) 或 model(**model_inputs)
```

`model(**model_inputs)` 的输入由 `prepare_inputs()` + `model_state.prepare_inputs()` 组装：

```text
input_ids / positions / inputs_embeds / intermediate_tensors / model_kwargs
```

CUDA graph / compile wrapper 主要包住的是：

```text
model backbone forward
  → attention / KV update / layers / MLP / norm
  → hidden_states 或 IntermediateTensors
```

通常不包含：

```text
hidden_states[logits_indices]
compute_logits()
grammar bitmask
Sampler / RejectionSampler
logprobs / prompt_logprobs
ModelRunnerOutput
Scheduler.update_from_output()
OutputProcessor / detokenize / RequestOutput
```

因此：

```text
FULL graph ≈ full model forward，
不是 full Engine step。
```

---

## 11. fallback 是正常路径

CUDA graph 是优化路径，不是正确性路径。

只要本轮不满足固定 shape、稳定地址、稳定 metadata、稳定控制流或 backend 支持条件，vLLM 就会 fallback。

常见 fallback 层级是：

```text
FULL cudagraph
  → PIECEWISE cudagraph
  → NONE / eager or compiled pass-through
```

常见原因包括：

```text
- enforce_eager=True；
- cudagraph_mode 被配置或自动降级为 NONE；
- attention backend 不支持目标 full graph；
- num_tokens 超过最宽被捕获图；
- BatchExecutionDescriptor 无匹配候选；
- 本轮不是 uniform decode；
- encoder-decoder 本轮调度了 encoder input（skip_compiled）；
- profile run（need_eager）；
- LoRA active count 没有对应 graph case；
- DP rank 协调后取到更保守 mode；
- multimodal encoder budget 不命中；
- 某些量化 / MoE / DeepEP / breakable 路径不兼容。
```

fallback 行为应该保证：

```text
输出语义一致；
KV cache 写入一致；
attention metadata 正确；
sampler 不感知前面是否 graph replay；
collective 顺序不死锁。
```

---

## 12. 并行机制为什么会影响 CUDA graph

并行场景下，CUDA graph 不是单卡固定 shape replay。

它还要求：

```text
- 每个 rank 的本地 tensor shape 可稳定描述；
- 所有参与通信的 rank 走相同 collective 顺序；
- DP rank 对 cudagraph mode / padding / ubatch 达成一致；
- TP / SP 对 token 数有对齐要求；
- PP 每个 stage 捕获自己的本地 forward；
- MoE / EP 的 All2All backend 支持对应 capture；
- DBO / microbatching 的 ubatch slices 和 context 稳定。
```

典型影响：

```text
TP / SP：
  token 数要满足 SP 对齐，metadata 的 local sizes 由 DPMetadata 计算。

DP：
  本地先 dispatch，再 cpu_all_reduce 同步，
  cg_mode 取各 rank 最小值，token 数取最大值后重新 dispatch。

PP：
  不同 PP rank 输入输出不同，每个 rank capture 自己的 stage；
  非末 stage 的输出是 IntermediateTensors，由 ModelCudaGraphManager 持久化。

DBO / ubatching：
  一个 batch 被拆成多个 ubatch，每个 ubatch 有自己的 ForwardContext；
  只有 FULL graph 支持 microbatch 候选。

MoE / EP：
  token routing 和 All2All 通信形态影响 graph 兼容性；
  DeepEP high-throughput + DP 会直接禁用 CUDA graph。
```

因此并行场景下的核心问题不是“某个 rank 能不能 graph”，而是：

```text
所有相关 rank 能不能用一致的 shape、metadata 和通信图 replay。
```

---

## 13. 调试思路

调试 compile / CUDA graph 问题时，不要只看“有没有打开 cudagraph”，而要逐层确认：

```text
1. 最终 CompilationConfig 是什么？
2. attention backend 是否自动降级 cudagraph_mode？
3. CudaGraphManager 生成了哪些候选 descriptor？
4. capture_model() 是否真的 capture，耗时和显存是多少？
5. execute_model() 每轮 dispatch 到 FULL / PIECEWISE / NONE 哪个？
6. BatchExecutionDescriptor 是什么，padding 了多少？
7. 本轮是 FULL 显式 replay，还是 PIECEWISE / eager 走了 ForwardContext？
8. graph wrapper 是 replay、capture 还是 pass-through？
9. 输出异常时，padding token、slot_mapping、block_table、attention metadata 是否安全？
```

最有用的运行时指标是 `cudagraph_metrics`。

它记录：

```text
num_unpadded_tokens
num_padded_tokens
num_paddings
runtime_mode
```

生成位置：`vllm/v1/worker/gpu/cudagraph_utils.py` 的 `make_cudagraph_stats()`，随 `ModelRunnerOutput.cudagraph_stats` 返回。

这些指标可以回答：

```text
为什么 runtime_mode 经常是 NONE？
为什么 FULL 很少？
为什么 graph 命中但 padding waste 很大？
为什么 capture 了 graph 但 workload 没收益？
```

---

## 14. 关键对象关系

```text
CompilationConfig
  启动期配置：compile mode、cudagraph mode、prefill token sizes、decode request sizes、compile sizes。

CompilationMode
  决定底层 runnable 是 eager、stock torch.compile、Dynamo trace once 还是 vLLM compile。

CUDAGraphMode
  决定 CUDA graph 运行模式：NONE / PIECEWISE / FULL / 组合模式；
  decode_mode() / mixed_mode() 把它拆成具体 routine。

CudaGraphManager
  按 capture sizes、LoRA cases、uniform decode 等生成候选 descriptor，
  捕获 FULL graph，运行时 dispatch 与 replay。

ModelCudaGraphManager
  CudaGraphManager 的模型特化：准备模型输入、持久化 hidden_states / IntermediateTensors。

BatchExecutionDescriptor
  runner 内部 capture / dispatch key，描述 padded token、request、uniform decode、LoRA case、ubatch 数。

BatchDescriptor
  写进 ForwardContext 的 PIECEWISE replay key。

ForwardContext
  runtime 控制总线，把 cudagraph mode、BatchDescriptor、attention metadata、slot mapping、DP metadata 传给模型内部。

CUDAGraphWrapper / BreakableCUDAGraphWrapper
  读取 ForwardContext，执行 PIECEWISE 的 pass-through / capture / replay。

GPUModelRunner
  负责准备 persistent buffers、padding、slot mapping、attention metadata、preprocess、set_forward_context 和 forward 调用。

AttentionMetadataBuilder
  把 CommonAttentionMetadata 转成 backend-specific metadata，
  并声明 full cudagraph 支持能力。

ModelRunnerOutput.cudagraph_stats
  把本轮 graph dispatch 统计带回 scheduler / metrics。
```

---

## 15. 和其他专题的关系

```text
executor_worker_model_runner：
  解释 ModelRunner 主执行链路，本专题细化其中 compile / cudagraph 分支。

attention：
  attention metadata builder 需要支持 cudagraph capture / replay。

scheduler：
  SchedulerOutput 决定本轮 num_tokens / num_reqs / prefill-decode 形态。

parallelism：
  TP / PP / DP / DBO / MoE 下 graph capture 要考虑 rank、collective 和 intermediate tensors。

multimodal：
  多模态 encoder 有单独的 compile / cudagraph 配置和 fallback 逻辑。

sampling_and_output：
  sampler 通常在 forward graph 边界之外，但 logits shape、async output 和 cudagraph_stats 会受影响。

quantization / lora：
  某些量化 kernel、动态 LoRA mapping 可能限制 cudagraph 或影响 descriptor key。
```

---

## 16. 推荐阅读路线

### 16.1 快速建立全局印象

```text
compilation_and_cuda_graph_overview.md
  → 01_compilation_cuda_graph_role.md
  → 02_compile_config_and_runtime_modes.md
```

### 16.2 按初始化和 capture 阅读

```text
compilation_and_cuda_graph_overview.md
  → 03_warmup_and_capture_lifecycle.md
  → 07_model_forward_compile_wrapper.md
```

### 16.3 按 runtime dispatch 阅读

```text
compilation_and_cuda_graph_overview.md
  → 04_batch_padding_and_shape_stability.md
  → 05_cudagraph_dispatch_flow.md
  → 06_attention_metadata_capture.md
```

### 16.4 按边界和 fallback 阅读

```text
compilation_and_cuda_graph_overview.md
  → 08_sampler_and_output_interaction.md
  → 09_parallelism_and_cudagraph.md
  → 10_limitations_and_fallbacks.md
  → 11_debugging_and_metrics.md
```

---

## 17. 文档定位

```text
compilation_and_cuda_graph_overview.md：
  总览主文档，适合快速建立 compile / cudagraph 全局图。

01-11：
  按问题拆开的专题文档，适合逐段精读职责、配置、capture、padding、dispatch、attention metadata、wrapper、sampler 边界、parallel、fallback 和调试。
```

---

## 18. 一句话总结

Compilation / CUDA graph 是 vLLM 在执行层降低运行时开销的机制。

最核心的主线是：

```text
动态 SchedulerOutput
  → ModelRunner 收集 batch 事实
  → CudaGraphManager 归一成 BatchExecutionDescriptor
  → 按 descriptor padding
  → 构造 capture-compatible attention metadata
  → FULL 显式 replay / PIECEWISE 通过 ForwardContext 交给 wrapper
  → hidden_states
  → graph 外 logits / sampler / output
```

再压缩成一句话：

```text
vLLM 通过 compile、fixed shape、padding、static buffers、attention metadata 约束和 graph replay，把动态 serving 尽量转成可复用的高效 GPU forward；不满足条件时安全回退到 PIECEWISE 或 eager，保证正确性优先。
```
