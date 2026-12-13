# 01. Compilation / CUDA graph 在 vLLM 中负责什么？

源码位置：

- `vllm/config/vllm.py`
- `vllm/config/compilation.py`
- `vllm/compilation/backends.py`
- `vllm/compilation/piecewise_backend.py`
- `vllm/compilation/cuda_graph.py`
- `vllm/compilation/breakable_cudagraph.py`
- `vllm/compilation/decorators.py`
- `vllm/compilation/wrapper.py`
- `vllm/forward_context.py`
- `vllm/v1/worker/gpu/cudagraph_utils.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/dp_utils.py`
- `vllm/v1/worker/gpu_worker.py`

本问题关注：torch.compile 和 CUDA graph 在 vLLM V1 中各自负责什么、边界在哪里，以及它们如何嵌入 `GPUModelRunner.execute_model()` 主链路。

---

## 1. 一句话回答

Compilation / CUDA graph 都是执行优化层，但优化对象不同：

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
LLM serving 的请求、token 数、attention metadata 每轮都动态变化；
CUDA graph replay 却要求 shape 和地址稳定。
```

所以 vLLM 的做法是：

```text
动态 SchedulerOutput
  → ModelRunner 收集 CPU 侧 batch 状态（gather_batch_req_state）
  → CudaGraphManager 归一成 BatchExecutionDescriptor，必要时 padding
  → 把持久 input buffer / slot mapping / attention metadata 按 padded shape 准备
  → FULL：ModelCudaGraphManager.run_fullgraph()
    PIECEWISE：set_forward_context(cudagraph_runtime_mode, batch_descriptor)
                + CUDAGraphWrapper / BreakableCUDAGraphWrapper
    NONE：直接 model(...)
```

---

## 2. 它们分别解决什么问题

### 2.1 torch.compile / vLLM compile

`CompilationMode` 定义在 `vllm/config/compilation.py`：

```text
NONE                 ：不使用 torch.compile，模型按 eager pytorch 执行。
STOCK_TORCH_COMPILE  ：走标准 torch.compile 管线。
DYNAMO_TRACE_ONCE    ：只做一次 Dynamo trace，并去掉 guards，避免后续 recompile。
VLLM_COMPILE         ：vLLM 自定义 Inductor backend、piecewise compilation、custom passes。
```

它主要优化：

```text
- Python eager op 调度开销；
- Dynamo / Inductor 编译后的 graph 执行效率；
- vLLM 自定义 Inductor pass 和 fusion（vllm/compilation/passes/）；
- piecewise compilation 中对 attention / KV update 等 unsafe op 的切分；
- compiled graph 缓存和复用（vllm/compilation/caching.py、compiler_interface.py）。
```

`VLLM_COMPILE` 的实际执行体是：

```text
@support_torch_compile（vllm/compilation/decorators.py）
  → TorchCompileWithNoGuardsWrapper（vllm/compilation/wrapper.py）
  → torch.compile(..., backend=VllmBackend)
  → VllmBackend.__call__ → split_graph() → PiecewiseCompileInterpreter
  → PiecewiseBackend 按 compile range 编译子图
  → 返回 VllmSerializableFunction 作为运行时 callable
```

`STOCK_TORCH_COMPILE` 走的是另一条路：`GPUModelRunner.load_model()` 调 `compile_model_with_stock_torch()`，直接 `model.compile(fullgraph=True, backend=...)`，不经过 vLLM 的 piecewise 主流程。

### 2.2 CUDA graph

`CUDAGraphMode` 也定义在 `vllm/config/compilation.py`：

```text
NONE               ：不 capture / replay CUDA graph。
PIECEWISE          ：只 capture cudagraph-safe 的 piecewise 子图。
FULL               ：capture 整个 forward 图。
FULL_DECODE_ONLY   ：值为 (FULL, NONE)，decode 走 FULL，mixed/prefill 不走 graph。
FULL_AND_PIECEWISE ：值为 (FULL, PIECEWISE)，decode 走 FULL，prefill/mixed 走 PIECEWISE。
```

后两个是“组合模式”，其 value 是一对 `CUDAGraphMode`，通过 `decode_mode()` / `mixed_mode()` 拆成具体 routine；`separate_routine()` 判断是否为组合模式，`valid_runtime_modes()` 只允许 `NONE` / `PIECEWISE` / `FULL` 三个值进入 `ForwardContext`。

它主要优化：

```text
- 小 batch / decode 阶段大量 kernel launch 的 CPU overhead；
- Python 调度和 CUDA launch 序列重复构造；
- 固定 shape 下反复执行同一批 GPU kernel 的开销。
```

### 2.3 二者不是同一层

`CompilationConfig.cudagraph_mode` 的字段文档明确说明：

```text
CUDA graph 逻辑总体上和 compilation 逻辑正交；
piecewise cudagraph 需要 piecewise compilation
（mode=VLLM_COMPILE 且 splitting_ops 非空），
但 full cudagraph 在有无 compilation 的情况下都能工作。
```

所以要分两层记：

```text
compile：让 forward 代码本身更适合高效执行。
cudagraph：把某次固定形态的 GPU 执行序列记录下来，下次直接 replay。
```

但要注意两个例外：

```text
1. CompilationMode.STOCK_TORCH_COMPILE 会和 CUDA graph 冲突：
   VllmConfig._disable_cudagraphs_for_stock_torch_compile()
   会把 cudagraph_mode 改成 NONE。

2. PIECEWISE cudagraph 必须有 piecewise 边界：
   要么来自 vLLM compile 切出的子图，
   要么来自 breakable CUDA graph（VLLM_USE_BREAKABLE_CUDAGRAPH）。
   二者都没有时，ModelCudaGraphManager.capture() 会直接抛 RuntimeError。
```

---

## 3. 在执行链路中的位置

一次正常 `execute_model()` 中，相关位置是：

```text
GPUModelRunner.execute_model()
  → gather_batch_req_state()
      → 排序请求、统计 num_tokens / num_reqs / max_query_len
      → 得到 uniform decode 的 per-request token 数（或 None）
  → dispatch_cg_and_sync_dp()
      → CudaGraphManager.dispatch()
      → 得到 BatchExecutionDescriptor（cg_mode + padded shape）
      → DP>1 时跨 rank 取最保守 mode 和最大 token 数
  → prepare_inputs()（按 batch_desc.num_tokens padding）
  → prepare_attn()（block table / slot mapping，padding 行填 PAD_SLOT_ID）
  → model_state.prepare_attn()（构造 attention metadata）
  → 三种执行分支：
      FULL      → cudagraph_manager.run_fullgraph(batch_desc)
      PIECEWISE → set_forward_context(...) + cudagraph_manager.run_pw_graph(...)
      NONE      → set_forward_context(...) + self.model(**model_inputs)
```

关键入口（按符号）：

- `GPUModelRunner.execute_model`
- `GPUModelRunner.gather_batch_req_state`
- `dispatch_cg_and_sync_dp`（`vllm/v1/worker/gpu/dp_utils.py`）
- `CudaGraphManager.dispatch`
- `ModelCudaGraphManager.run_fullgraph` / `CudaGraphManager.run_pw_graph`
- `set_forward_context`（`vllm/forward_context.py`）

这里有一个容易看错的点：

```text
FULL 模式不再经过顶层的 CUDAGraphWrapper，
而是由 ModelCudaGraphManager 自己持有 graph 并显式 replay；
CUDAGraphWrapper 只服务于 PIECEWISE：
  - vLLM compile 切出的子图（wrap_with_cudagraph_if_needed）
  - inductor graph partition 的分区
  - breakable CUDA graph 的同接口替代实现 BreakableCUDAGraphWrapper
```

---

## 4. `ForwardContext` 是运行时控制总线

`ForwardContext` 保存当前 forward 所需的动态运行时信息：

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

源码位置：`vllm/forward_context.py`，由 `create_forward_context()` / `set_forward_context()` 构造和写入。

`CUDAGraphWrapper.__call__()` 不自己判断 batch 是否该 graph，而是读取 forward context：

```text
batch_descriptor = forward_context.batch_descriptor
cudagraph_runtime_mode = forward_context.cudagraph_runtime_mode
```

这形成一个重要边界：

```text
ModelRunner / CudaGraphManager：
  决定本轮 runtime mode 和 padded shape。

CUDAGraphWrapper：
  信任 forward context，根据 (mode, batch_descriptor) capture 或 replay。
```

补充两点当前实现细节：

```text
1. 没有 forward context 时（例如 vision encoder 的普通 forward），
   CUDAGraphWrapper 直接调用底层 runnable，不尝试 graph。

2. FULL replay 分支在 execute_model 里不重新 set_forward_context：
   graph 在 capture 时已经把 metadata 地址固化进执行序列，
   运行时只需要 replay 并读取持久输出 buffer。
```

---

## 5. 它们不负责什么

Compilation / CUDA graph 不改变模型语义，也不替代调度层。

它们不负责：

```text
- 不决定哪些 request 被调度；
- 不分配 KV cache blocks；
- 不改变 attention 数学语义；
- 不改变 sampler / structured output 规则；
- 不构造最终 RequestOutput；
- 不保证所有动态功能都能被 capture。
```

这些仍然分别属于 Scheduler、KVCacheManager、attention backend、sampler、OutputProcessor。

---

## 6. CUDA graph 的边界在哪里

`CUDAGraphWrapper` 的类注释说明它不管理 persistent buffers，也不把输入复制到内部 static buffer：

```text
CUDAGraphWrapper does not store persistent buffers or copy runtime inputs.
We assume implementing them is done outside of the wrapper.
```

源码位置：`vllm/compilation/cuda_graph.py` 的 `CUDAGraphWrapper` 类文档。

因此边界是：

```text
ModelRunner / CudaGraphManager 负责：
  - persistent input buffer（InputBuffers）
  - block table / slot mapping（BlockTables）
  - attention metadata（model_state.prepare_attn）
  - padded shape 与 is_padding 掩码
  - FULL graph 的输出持久化（hidden_states / aux_hidden_states / intermediate_tensors）

CUDAGraphWrapper / BreakableCUDAGraphWrapper 负责：
  对 BatchDescriptor 对应的 runnable 做 capture / replay（仅 PIECEWISE）。

CudaGraphManager 负责：
  生成候选 BatchExecutionDescriptor、捕获 FULL graph、运行时 dispatch 与 replay。
```

FULL 模式的输出之所以能复用，是因为 `ModelCudaGraphManager.capture()` 里的 `store_capture_output()` 把每次 capture 的输出拷进按最宽 shape 分配的持久 buffer，replay 后直接切片返回。

---

## 7. 为什么 vLLM 需要这些优化

decode 阶段每步通常只追加少量 token：

```text
batch size 可能较小；
每 token 的 GPU kernel 数很多；
Python 调度和 launch overhead 占比变大；
请求持续生成时这个开销会重复很多次。
```

CUDA graph replay 可以把固定 shape 的 kernel launch 序列复用；torch.compile / vLLM compile 可以减少 eager op 组织、融合可融合算子、减少 Python 和 Inductor runtime overhead。

---

## 8. 一句话总结

```text
Compilation / CUDA graph 是 vLLM 执行层的性能优化机制：
compile 优化 forward 图本身，CUDA graph 复用固定 shape 的 GPU launch 序列；
它们不改变调度和模型语义，只要求 ModelRunner 把动态 serving batch 整理成可编译、可 capture、可 replay 的形态。
```
