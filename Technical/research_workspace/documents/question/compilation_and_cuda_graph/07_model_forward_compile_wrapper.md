# 07. Model forward 如何被 compile wrapper / graph runner 包装？

源码位置：

- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/cudagraph_utils.py`
- `vllm/compilation/decorators.py`
- `vllm/compilation/wrapper.py`
- `vllm/compilation/backends.py`
- `vllm/compilation/piecewise_backend.py`
- `vllm/compilation/cuda_graph.py`
- `vllm/compilation/breakable_cudagraph.py`
- `vllm/v1/worker/gpu/ubatch_utils.py`
- `vllm/forward_context.py`
- `docs/design/torch_compile.md`
- `docs/design/cuda_graphs.md`

本问题关注：`GPUModelRunner.execute_model()` 里那次“跑模型”的调用，在加载、编译、warmup 和 CUDA Graph capture 之后实际打到了哪些 wrapper。本文梳理 eager forward、`@support_torch_compile` 注入的 compile wrapper、vLLM 自定义 `VllmBackend/PiecewiseBackend`、`CUDAGraphWrapper(PIECEWISE)`、`ModelCudaGraphManager` 的 FULL replay、`BreakableCUDAGraphWrapper`、`UBatchRunner` 之间的关系，以及运行时如何通过 `BatchExecutionDescriptor` 与 `ForwardContext` 在 compiled / cudagraph replay / eager 之间切换。

---

## 1. 一句话回答

`GPUModelRunner.execute_model()` 不再有一个统一的 `_model_forward()` 薄封装，而是按 `BatchExecutionDescriptor.cg_mode` 显式三分支：

```text
cg_mode == FULL:
    self.cudagraph_manager.run_fullgraph(batch_desc)

cg_mode == PIECEWISE:
    with set_forward_context(..., cudagraph_runtime_mode=PIECEWISE, ...):
        self.cudagraph_manager.run_pw_graph(self.model, model_inputs)

cg_mode == NONE（含 DBO 拆分）:
    with set_forward_context(..., cudagraph_runtime_mode=NONE, ...):
        self.ubatch_runner.run(self.model, model_inputs, ubatch_state)   # DBO
        或 self.model(**model_inputs)                                     # 普通 eager
```

而 `self.model` 本身在加载后可能已经是：

```text
原始 nn.Module
@support_torch_compile 注入了 TorchCompileWithNoGuardsWrapper 行为的 nn.Module
    内部 compiled callable 里每个可编译子图再被 CUDAGraphWrapper(PIECEWISE) 包住
    或者内部子图走 BreakableCUDAGraphWrapper（不开 torch.compile 的 PIECEWISE）

LoRA 模型：load_lora_model() 返回的包装模块
STOCK_TORCH_COMPILE：nn.Module.compile() 原地替换的 callable
```

关键变化是：FULL cudagraph 不再由“套在 self.model 外层的 CUDAGraphWrapper”承担，而是由 `ModelCudaGraphManager` 在 runner 侧显式 capture / replay；PIECEWISE cudagraph 仍然由编译产物内部的 `CUDAGraphWrapper(PIECEWISE)` 承担，由 `ForwardContext` 驱动。

---

## 2. 最小主链路

### 2.1 运行时 forward 主链路

```text
GPUModelRunner.execute_model()
  → update_pp_decode_requests / finish_requests / free_states / add_requests / update_requests
  → gather_batch_req_state()
  → dispatch_cg_and_sync_dp(cudagraph_manager, ...)   # 得到 batch_desc + dp_sync_state
  → prepare_inputs()            # 写入 InputBuffers（FULL graph 的可见输入）
  → prepare_attn()              # block_tables / slot_mappings
  → model_state.preprocess_state()
  → model_state.prepare_attn()  # full/piecewise 生成 attention metadata
  → model_state.prepare_inputs() + model_inputs 组装
  → if cg_mode == FULL:
        cudagraph_manager.run_fullgraph(batch_desc)          # 直接 replay
    else:
        with set_forward_context(..., cudagraph_runtime_mode=cg_mode, ...):
            ubatch_runner.run(...) 或 run_pw_graph(...) 或 model(**model_inputs)
  → 保存 ExecuteModelState(hidden_states, ...)
```

### 2.2 模型加载和包装主链路

```text
GPUModelRunner.load_model()
  → model_loader.load_model()          # 实例化模型类
      → 若类上有 @support_torch_compile，__init__ 中已注入 compile wrapper
  → LoRA / speculator / EPLB / PP intermediate tensors 初始化
  → 若 compilation_config.mode == STOCK_TORCH_COMPILE:
        compile_model_with_stock_torch(self.model, vllm_config)
```

也就是说 `load_model()` 只负责加载与 STOCK 编译，不再在这里给 `self.model` 套 FULL cudagraph wrapper。CUDA graph 相关对象在 KV cache 初始化阶段建立：

```text
GPUModelRunner.initialize_kv_cache()
  → maybe_build_ubatch_runner()            # DBO
  → compilation_config.resolve_cudagraph_mode_and_sizes(...)  # 按 attention CG 能力定档
  → self.cudagraph_manager = ModelCudaGraphManager(...)
  → model_state.capture_inner_cudagraphs() # capture 阶段，模型内部子图
```

---

## 3. execute_model() 里的 forward 分支本身做什么

`execute_model()` 里与“跑模型”直接相关的部分是：

```text
model_inputs = {
    "input_ids": input_ids,
    "positions": input_batch.positions,
    "inputs_embeds": inputs_embeds,
    "intermediate_tensors": None,
    **self.model_state.prepare_inputs(input_batch, self.req_states),
}
```

随后按 `batch_desc.cg_mode` 分派，并且只有非 FULL 分支才设置 `ForwardContext`：

```python
if batch_desc.cg_mode == CUDAGraphMode.FULL:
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
        num_tokens_across_dp=dp_sync_state and dp_sync_state.num_tokens_across_dp,
        batch_descriptor=batch_descriptor,
        ubatch_slices=ubatch_slices,
        slot_mapping=slot_mappings_by_layer,
        skip_compiled=skip_compiled,
        is_padding=input_batch.is_padding,
    ):
        if ubatch_state is not None:
            model_output = self.ubatch_runner.run(self.model, model_inputs, ubatch_state)
        elif batch_desc.cg_mode == CUDAGraphMode.PIECEWISE:
            model_output = self.cudagraph_manager.run_pw_graph(self.model, model_inputs)
        else:
            model_output = self.model(**model_inputs)
```

它不做：

```text
不做 logits：logits 在 sample_tokens() → sample() 里算
不做 sampling：sampler 在 sample_tokens() 里调用
不构造 attention metadata：由 model_state.prepare_attn() 预先构造
不决定 graph key：由 dispatch_cg_and_sync_dp() 决定
```

FULL 分支之所以不传任何 tensor，是因为输入早已写进持久 `InputBuffers`（`prepare_inputs()` 把真实请求写进同一批 buffer 的切片），输出则放在 `ModelCudaGraphManager.hidden_states` / `intermediate_tensors` 这类持久 buffer 里，replay 后按 `desc.num_tokens` 切片返回。

---

## 4. 第一层包装：模型类上的 @support_torch_compile

vLLM 很多模型类会加：

```python
@support_torch_compile
class XxxModel(nn.Module):
    ...
```

### 4.1 decorator 改了什么

`support_torch_compile()` 最重要的动作是：

```text
把 TorchCompileWithNoGuardsWrapper 加到模型类的 bases 里；
替换模型类 __init__；
替换模型类 __call__；
从 forward 的类型注解推断 dynamic_arg_dims；
可选保存 mark_unbacked_dims / enable_if / is_encoder / use_aot_compile。
```

关键代码行为：

```text
cls.__bases__ = cls.__bases__ + (TorchCompileWithNoGuardsWrapper,)
cls.__init__ = wrapped_init
cls.__call__ = wrapped_call
```

所以它不是在外面包一个普通 Python 对象，而是让模型实例本身也具备 compile wrapper 的行为。

### 4.2 dynamic_arg_dims 的含义

如果 decorator 没显式传 `dynamic_arg_dims`，会从 `forward()` 的类型注解推断：

```text
torch.Tensor / torch.Tensor | None / torch.FloatTensor 等 → 默认第 0 维动态
IntermediateTensors / IntermediateTensors | None → 每个内部 tensor 第 0 维动态
```

这和 vLLM 的 batch 表达一致：

```text
大多数模型 forward 的动态维就是 num_tokens。
```

例如：

```text
input_ids.shape[0]
positions.shape[0]
inputs_embeds.shape[0]
intermediate_tensors 中 hidden state 的 shape[0]
```

显式写法还支持 `{dim: shape_id}`，用于让多个维度共享同一个 unbacked symbol；`mark_unbacked_dims` 用于对 dummy 输入（例如 vision 部分）避免 Dynamo 特化 0/1。

### 4.3 do_not_compile 何时为 True

模型实例初始化时会设置：

```text
do_not_compile =
  compilation_config.mode in [NONE, STOCK_TORCH_COMPILE]
  or _should_ignore_torch_compile(cls)          # @ignore_torch_compile
  or enable_if(vllm_config) is False
```

含义：

```text
CompilationMode.NONE：完全 eager，不走 decorator compile；
STOCK_TORCH_COMPILE：由 compile_model_with_stock_torch() 顶层调用 model.compile()；
某些模型/子模块显式 @ignore_torch_compile：跳过；
encoder / multimodal 等可通过 enable_if（如 should_torch_compile_mm_encoder）控制。
```

### 4.4 decorator 注入的 __call__ 做什么

被注入的 `__call__()` 流程：

```text
if "do_not_compile" not in self.__dict__:
    return old_call(...)                  # 不是被装饰的 __init__ 构建的实例

if do_not_compile or torch.compiler.is_compiling():
    return self.forward(...)

if ForwardContext 可用且 skip_compiled:
    return self.forward(...)

if aot_compiled_fn 存在:
    with maybe_use_cudagraph_partition_wrapper(...):
        return aot_compiled_fn(self, ...)

if compiled:
    return TorchCompileWithNoGuardsWrapper.__call__(...)

first call:
    标记 dynamic inputs（必要时把 forward context 的 is_padding 也标动态）
    记录 traced_files
    patch Dynamo / Inductor configs
    AOT：aot_compile() + save_aot_compiled_function() → aot_compiled_fn(...)
    非 AOT：TorchCompileWithNoGuardsWrapper.__call__(...)
    compiled = True
```

也就是说：

```text
第一次真实/dummy forward 会触发 Dynamo tracing 和 backend compilation（或从磁盘加载 AOT 产物）；
之后直接调用 compiled callable 或 aot_compiled_fn；
如果本轮 ForwardContext 要求 skip_compiled，就绕回原始 forward。
```

### 4.5 skip_compiled 是什么

`ForwardContext.skip_compiled` 定义在 `vllm/forward_context.py`。

`GPUModelRunner.execute_model()` 会在 encoder-decoder 模型调度了 encoder input 时置 True：

```text
skip_compiled = True  when is_encoder_decoder and scheduled_encoder_inputs
```

同一分支还会让 `dispatch_cg_and_sync_dp(need_eager=is_profile or skip_compiled)` 直接返回 `cg_mode=NONE`。

含义：

```text
该步 tensor 类型/shape/分支变化太大，不能复用一个 compiled graph；
这时保留 wrapper，但本轮直接走原始 forward。
```

---

## 5. 第二层包装：TorchCompileWithNoGuardsWrapper

定义在 `vllm/compilation/wrapper.py`。它是 `@support_torch_compile` 注入的基类，核心职责是：

```text
创建 torch.compile(self.forward, fullgraph=True, dynamic=False, backend=backend, options=...)
运行时调用 _compiled_callable；
在非 STOCK_TORCH_COMPILE 模式下丢弃 guards，避免反复 Dynamo recompile；
可选使用 bytecode hook 直接 dispatch 到 compiled code；
提供 NVTX tracing 包裹。
```

### 5.1 初始化时创建 compiled callable

`TorchCompileWithNoGuardsWrapper.__init__()` 中：

```text
backend = compilation_config.init_backend(
    vllm_config, prefix=compile_prefix, is_encoder=is_encoder, use_aot_compile=...
)
options = inductor_compile_config  # 仅当 backend == "inductor"
self._compiled_callable = torch.compile(
    self.forward,
    fullgraph=True,
    dynamic=False,
    backend=backend,
    options=options,
)
```

注意：这里创建的是 torch.compile wrapper，真正 Dynamo trace 通常在第一次调用 `_compiled_callable` 时发生。

### 5.2 为什么叫 NoGuards

对于非 `STOCK_TORCH_COMPILE` 模式，它会设置 `guard_filter_fn`：

```text
evaluate_guards=False：torch.compiler.skip_all_guards_unsafe
evaluate_guards=True ：只保留 guard_type == "SHAPE_ENV" 的 guard
```

`evaluate_guards=True` 时还会断言 `VLLM_USE_BYTECODE_HOOK=0` 且 dynamic shapes 不是 UNBACKED。

目的：

```text
vLLM 希望启动/warmup 阶段完成编译；
服务请求期间不因为新 batch shape 触发 Dynamo 重新编译。
```

### 5.3 __call__ 如何执行 compiled callable

大致逻辑：

```text
if VLLM_USE_BYTECODE_HOOK:
    STOCK_TORCH_COMPILE：直接 _compiled_callable(...)
    尚未拿到 compiled bytecode：清 dynamo cache，触发一次编译
    已拿到 bytecode：临时把 forward.__code__ 换成 compiled bytecode 再调用
else:
    with _compilation_context(), (fail_on_recompile or nullcontext()):
        return _compiled_callable(...)
```

`_compilation_context()` 会临时提高 Dynamo `cache_size_limit` / `accumulated_cache_size_limit`。

`bytecode_hook()` 还会检查图里是否出现 `_buffers.update`：在 `cudagraph_mode != NONE` 时这是禁止的，因为会静默破坏 capture。

---

## 6. 第三层：CompilationMode 决定 backend 形态

定义在 `vllm/config/compilation.py`：

```text
NONE = 0
STOCK_TORCH_COMPILE = 1
DYNAMO_TRACE_ONCE = 2
VLLM_COMPILE = 3
```

### 6.1 NONE

```text
不应用 torch.compile；
@support_torch_compile 注入的 __call__ 直接 forward；
如果 cudagraph_mode 也为 NONE，就是完全 eager forward。
```

注意：即使不 compile，仍可能有 FULL cudagraph replay，因为 full cudagraph 和 compilation 是正交的。

### 6.2 STOCK_TORCH_COMPILE

`load_model()` 末尾专门处理：

```text
compile_model_with_stock_torch(self.model, self.vllm_config)
    → backend = compilation_config.init_backend(vllm_config)
    → compilation_counter.stock_torch_compile_count += 1
    → model.compile(fullgraph=True, backend=backend)
```

这条路径使用 PyTorch 原生 `nn.Module.compile()`，同时 decorator 侧 `do_not_compile=True`，不会再走 vLLM 的 piecewise backend。

### 6.3 DYNAMO_TRACE_ONCE

仍然走 `TorchCompileWithNoGuardsWrapper`，但 backend 是普通 torch/inductor backend，不走 vLLM 的 piecewise backend。

特点：

```text
单次 Dynamo trace；
避免后续 recompile；
不做 vLLM 自定义 piecewise 子图编译。
```

### 6.4 VLLM_COMPILE

这是默认的重点路径。

特点：

```text
使用 vLLM 自定义 VllmBackend；
Dynamo 先捕获模型 forward 的 FX graph；
VllmBackend 再按 splitting_ops 拆成 piecewise graphs；
每个可编译 subgraph 交给 PiecewiseBackend；
PiecewiseBackend 再调用 CompilerManager / Inductor 编译多个 shape range；
必要时给 subgraph 外面包 PIECEWISE 的 CUDAGraphWrapper。
```

---

## 7. VllmBackend：vLLM 自定义 torch.compile backend

定义在 `vllm/compilation/backends.py`。它是 `CompilationMode.VLLM_COMPILE` 下 `torch.compile(..., backend=VllmBackend(...))` 的 backend。

### 7.1 VllmBackend 做什么

当 Dynamo 完成 bytecode transform 后，会调用：

```text
VllmBackend.__call__(graph, example_inputs)
```

核心流程：

```text
1. 计算 env / config / code / compiler hash，定 cache_dir 与 local_cache_dir；
2. initialize_cache() 初始化 CompilerManager 的 cache；
3. 若 use_inductor_graph_partition=False：split_graph(graph, splitting_ops)，否则 fx_split_ops 为空；
4. 找出需要编译的 submodule（非 splitting graph）；
5. PiecewiseCompileInterpreter 运行 split_gm，逐个替换为 PiecewiseBackend；
6. 每个 PiecewiseBackend 在构造时 compile_all_ranges() 编译所有 range；
7. compiler_manager.save_to_file() 保存 cache；
8. generate_execution_code(split_gm) + compile_execution_fn(...) 生成 runtime_callable；
9. 返回 VllmSerializableFunction(runtime_callable, ...)。
```

### 7.2 split_graph 如何切分

`split_graph()` 按 `splitting_ops` 切分 FX graph，并先调用 `_decompose_size_nodes()`。

默认 `splitting_ops` 通常是 attention / KV cache update 等 cudagraph 不安全或不希望编译进 piecewise graph 的 op；`set_splitting_ops_for_v1()` 根据 `cudagraph_mode`、`fuse_attn_quant`、`use_inductor_graph_partition` 决定最终列表。

切分结果是：

```text
split_gm
piecewise_graphs: list[SplitItem]
```

每个 `SplitItem` 标记：

```text
submod_name
graph_id
is_splitting_graph
graph: fx.GraphModule
```

其中：

```text
is_splitting_graph=True  → 通常是 attention/custom op 本身，保留 eager 或特殊 op 调用；
is_splitting_graph=False → 两个 splitting op 之间的普通计算，可编译。
```

连续的 splitting op 会被合到同一段；只有 getitem 之类的节点会被并回上游 subgraph，避免 tuple 跨子图传递。

### 7.3 为什么 attention 仍能出现在 Dynamo full graph 中

`docs/design/torch_compile.md` 里说明：attention 内部很复杂，vLLM 会把它包装成 custom op，例如 `torch.ops.vllm.unified_attention_with_output`，让 Dynamo 从外部看它只是一个 op。

这样：

```text
Dynamo 可以捕获完整 forward；
但 VllmBackend 可以在后处理阶段按 attention op 切分；
attention 内部仍由 vLLM runtime / backend 处理。
```

---

## 8. PiecewiseBackend：按 runtime shape 选择已编译子图

定义在 `vllm/compilation/piecewise_backend.py`。

### 8.1 它解决什么问题

vLLM 的 batch 动态维通常是 `num_tokens`。

Inductor 可以编译：

```text
通用 symbolic shape graph
特定 compile_sizes 的 static shape graph
若干 compile_ranges 的 graph
```

`PiecewiseBackend` 就是每个可编译 subgraph 的 runtime dispatcher：

```text
根据 runtime_shape 找到对应 RangeEntry；
调用对应 compiled runnable。
```

它有两种互斥模式：

```text
graph 非空、compiled_runnables 为空：冷启动，自己编译；
graph 为空、compiled_runnables 非空：热启动，直接 load_all_ranges()。
```

### 8.2 初始化时提前编译所有 range

构造时：

```text
self.compile_ranges = compilation_config.get_compile_ranges()
self.compile_sizes = compilation_config.compile_sizes
graph 模式：compile_all_ranges()
cache 模式：load_all_ranges()
```

encoder 编译时还会把最后一个 range 的上界拉到 `2**31 - 1`，因为 encoder 输入 shape 不可预测。

这符合 vLLM 的启动策略：

```text
服务请求不应该触发新的编译；
所有 compilation 在 warmup/profile 阶段完成。
```

### 8.3 runtime __call__ 如何选择 compiled graph

逻辑：

```text
如果 sym_shape_indices 非空：
    runtime_shape = args[sym_shape_indices[0]]
    range_entry = _find_range_for_shape(runtime_shape)
否则（全静态 shape）：
    取唯一已编译的 range_entry
断言 range_entry.compiled
return range_entry.runnable(*args)
```

`_find_range_for_shape()` 通过 `compilation_config.find_compile_range()` 找 range：

```text
如果 runtime_shape 命中某个 concrete compile size（compile_sizes）→ 用 [size, size]；
否则 → 用包含 runtime_shape 的 compile_range。
```

### 8.4 CompilerManager 负责 cache / compile / load

`CompilerManager` 定义在 `vllm/compilation/backends.py`。

职责：

```text
管理 cache 文件；
根据 compile_range 和 graph_index 查缓存；
缓存命中直接 load；
未命中调用 Inductor/Eager/custom compiler 编译；
把 handle 写回 vllm_compile_cache.py。
```

---

## 9. PIECEWISE CUDAGraphWrapper 如何包住 compiled 子图

`PiecewiseCompileInterpreter.call_module()` 在创建 `PiecewiseBackend` 后，会调用：

```text
wrap_with_cudagraph_if_needed(
    piecewise_backend, vllm_config, compilation_config,
    is_first_graph, is_last_graph,
)
```

条件：

```text
compilation_config.cudagraph_mode.has_piecewise_cudagraphs()
并且
not compilation_config.use_inductor_graph_partition
```

满足时返回平台对应的 static graph wrapper 类（`current_platform.get_static_graph_wrapper_cls()`）实例，参数是：

```text
CUDAGraphWrapper(
  runnable=piecewise_backend,
  runtime_mode=CUDAGraphMode.PIECEWISE,
  cudagraph_options=CUDAGraphOptions(
      debug_log_enable=is_first_graph,
      gc_disable=not is_first_graph,
      weak_ref_output=is_last_graph,
  ),
)
```

重要点：

```text
PIECEWISE wrapper 固定绑定 runtime_mode=PIECEWISE；
只有 ForwardContext 说 PIECEWISE 时才 capture/replay；
FULL 或 NONE 模式下它 pass-through。
```

如果 `use_inductor_graph_partition=True`，切分改由 Inductor 做，此时由 decorators 里的 `maybe_use_cudagraph_partition_wrapper()` 通过 `torch._inductor.utils.set_customized_partition_wrappers()` 注入同一个 wrapper 类。

---

## 10. FULL cudagraph：由 ModelCudaGraphManager 显式 capture / replay

FULL graph 不再套在 `self.model` 外层。

### 10.1 谁负责

`GPUModelRunner.cudagraph_manager` 是 `ModelCudaGraphManager`，定义在 `vllm/v1/worker/gpu/cudagraph_utils.py`（父类 `CudaGraphManager`）。它持有：

```text
_capture_descs: dict[CUDAGraphMode, list[BatchExecutionDescriptor]]   # 要 capture 的形态
graphs: dict[BatchExecutionDescriptor, torch.cuda.CUDAGraph]          # FULL graph
hidden_states: torch.Tensor                                          # 持久输出缓冲
aux_hidden_states: list[torch.Tensor]
intermediate_tensors: IntermediateTensors                             # 非 last PP rank
```

### 10.2 capture

`capture_model()` → `cudagraph_manager.capture(...)`，内部：

```text
按 [PIECEWISE, FULL] 顺序 capture（FULL 复用 PIECEWISE 已分配的 pool buffer）；
对每个 desc：
    forward_fn = create_forward_fn(desc)     # 在 graph 外准备输入
    需要 warmup 的 desc 先跑一遍 eager
    PIECEWISE：forward_fn(PIECEWISE)          # 交给编译产物内部的 wrapper
    FULL：
        with capture_pool(...), torch.cuda.graph(graph, pool, stream=...):
            forward_fn(FULL)
        self.graphs[desc] = graph
```

两种模式都通过 `set_forward_context(cudagraph_runtime_mode=cg_mode, ...)` 把模式传下去；只有 PIECEWISE 会额外带 `batch_descriptor`（`num_tokens` + `num_active_loras`），因为 `CUDAGraphWrapper` 需要它做 entry key。FULL 的 forward 直接 `model(**model_inputs)`，PIECEWISE 的 forward 走 `run_pw_graph()`。

`ModelCudaGraphManager` 还要求：PIECEWISE 模式必须在 `use_breakable_cg` 或 `has_compiled_submodule(model)` 之一成立时才能 capture，否则抛 `RuntimeError`。

### 10.3 replay

```text
execute_model() 里 cg_mode == FULL
  → cudagraph_manager.run_fullgraph(batch_desc)
      → get_offloader().sync_prev_onload()
      → self.graphs[desc].replay()
      → last PP rank：返回 self.hidden_states[:desc.num_tokens]（有 aux 时一并返回）
      → 非 last PP rank：按 intermediate_tensor_rows[desc] 切 self.intermediate_tensors
```

所以 FULL 的可见输入是 `InputBuffers` 里的持久切片，可见输出是 `ModelCudaGraphManager` 的持久缓冲；`execute_model()` 不再把 tensor 交给 graph。

### 10.4 FULL wrapper 与 compilation 正交

因此可以出现：

```text
不 compile，但 full cudagraph replay 整个 eager forward；
compile 后，full cudagraph replay 整个 compiled forward；
FULL_AND_PIECEWISE 下，decode 用 FULL graph，mixed batch 用 PIECEWISE 子图。
```

---

## 11. CUDAGraphWrapper 的 runtime 分支

定义在 `vllm/compilation/cuda_graph.py`。当前主要服务于 PIECEWISE 子图（FULL 走 manager）。

### 11.1 输入来自 ForwardContext

每次 `__call__()` 读取：

```text
forward_context.cudagraph_runtime_mode
forward_context.batch_descriptor
```

如果没有 forward context（例如 vision encoder 的独立 forward），直接 `runnable(*args, **kwargs)`。

### 11.2 mode 不匹配就 pass-through

```text
if cudagraph_runtime_mode == NONE
or cudagraph_runtime_mode != self.runtime_mode:
    return self.runnable(*args, **kwargs)
```

因此：

```text
PIECEWISE wrapper 在 FULL / NONE 模式下都不生效；
NONE 模式下所有 cudagraph wrapper 都 pass-through；
同一 mode 的多层嵌套可以共存，各自按 batch_descriptor 分 entry。
```

### 11.3 key 首次出现时 capture

如果 mode 匹配、但 entry 中还没有 graph：

```text
input_addresses = [t.data_ptr() for t in args if isinstance(t, torch.Tensor)]
with capture_pool(graph_pool, vllm_config), torch.cuda.graph(cudagraph, pool, stream=current_stream()):
    output = runnable(*args, **kwargs)
entry.output = weak_ref_tensors(output)
entry.cudagraph = cudagraph
```

通常这些 capture 会在 `capture_model()` 的 dummy run 阶段完成。

### 11.4 key 已存在时 replay

```text
entry.cudagraph.replay()
return entry.output
```

debug 模式下还会检查输入 tensor 地址是否和 capture 时一致。

### 11.5 它不管理 static input buffers

`CUDAGraphWrapper` 注释明确说明：

```text
它不保存 persistent input buffers；
也不把 runtime inputs copy 到 static buffers；
这些由外部逻辑保证。
```

因此是 vLLM 自己在维护地址稳定性：

```text
ModelRunner 维护 InputBuffers（input_ids / positions / is_padding 等）；
每轮把真实请求写到这些持久 buffer 中；
FULL replay 使用这些 buffer；PIECEWISE 子图的输入也来自同一条链路。
wrapper 只负责按 batch_descriptor capture/replay，并在 debug 时校验地址。
```

---

## 12. BreakableCUDAGraphWrapper：不用 torch.compile split 的分段 capture

定义在 `vllm/compilation/breakable_cudagraph.py`。

开关来自 `is_breakable_cudagraph_enabled(compilation_config)`：

```text
compilation_config.use_breakable_cudagraph 已解析时用配置值；
否则回退到环境变量 VLLM_USE_BREAKABLE_CUDAGRAPH。
```

`CudaGraphManager` 里判定：

```text
use_breakable_cg = is_breakable_cudagraph_enabled(compilation_config)
                   and cudagraph_mode.has_piecewise_cudagraphs()
```

满足时 `init_breakable_cg_runner(model)` 创建：

```text
BreakableCUDAGraphWrapper(model, vllm_config, runtime_mode=CUDAGraphMode.PIECEWISE, key_fn=...)
```

### 12.1 它解决什么问题

普通 piecewise cudagraph 依赖 torch.compile / FX split：

```text
Dynamo 捕获 graph
按 attention/custom op split
对可 capture 子图包 CUDAGraphWrapper
```

Breakable CUDAGraph 的思路是：

```text
不预先用 torch.compile 拆图；
运行时进入 BreakableCUDAGraphCapture；
遇到被 @eager_break_during_capture 标记的 op 时结束当前 graph segment；
该 op eager 执行；
然后开始下一个 graph segment；
最终 replay 时按 segments 顺序执行。
```

### 12.2 runtime dispatch 规则

`run_pw_graph()` 是统一入口：

```python
if not self.use_breakable_cg:
    return model(**model_inputs)               # torch-compiled piecewise cudagraph
return self.breakable_cg_runner(**model_inputs)
```

`BreakableCUDAGraphWrapper.__call__()` 和 `CUDAGraphWrapper` 同一套契约：

```text
无 forward context → eager；
runtime_mode 为 NONE 或不匹配 → eager；
否则按 batch_descriptor capture / replay。
```

因此 PIECEWISE 模式下两条实现可互换，由 `use_breakable_cg` 决定。

---

## 13. UBatchRunner：microbatching 场景的执行器

定义在 `vllm/v1/worker/gpu/ubatch_utils.py`。当 `parallel_config.use_ubatching` 时由 `maybe_build_ubatch_runner()` 创建：

```text
self.ubatch_runner = UBatchRunner(vllm_config, device, model_state,
                                  attn_groups, kv_cache_config, max_num_reqs)
```

它的职责是：

```text
把一个 batch 切成 num_ubatches 个 microbatch；
每个 microbatch 一个线程、一个独立 ForwardContext；
线程在模型内部的通信点互相交接（ubatching）；
首次按 batch shape capture 整个 microbatch 调度；
之后 replay。
```

它持有：

```text
num_ubatches
capture_stream        # 线程与 graph capture 共用的 compute stream
comm_stream           # all-reduce-overlap 时绑定的通信 stream
ubatch_query_start_loc / ubatch_seq_lens / ubatch_dcp_local_seq_lens
```

执行路径：

```text
eager（cg_mode=NONE）：ubatch_runner.run(model, model_inputs, ubatch_state)
  → begin_capturable_run(...) 起线程 → finish() 合并各 microbatch 输出

FULL：execute_model 直接走 run_fullgraph，
  graph 内由 begin_capturable_run(..., for_capture=True) 捕获的线程调度 replay
```

每个 microbatch 的 `ForwardContext` 由 `_make_forward_contexts()` 构造，其中 `cudagraph_runtime_mode` 默认 `NONE`；capture 时 `ModelCudaGraphManager` 会把每个 context 的 mode 改成实际 `cg_mode`。

---

## 14. ForwardContext 是所有 wrapper 的控制面

`ForwardContext` 定义在 `vllm/forward_context.py`。

和 compile / cudagraph wrapper 直接相关的字段：

```text
cudagraph_runtime_mode
batch_descriptor
skip_compiled
is_padding
attn_metadata
slot_mapping
ubatch_slices
dp_metadata
```

### 14.1 set_forward_context 写入运行态

`GPUModelRunner.execute_model()` 在非 FULL 分支里：

```text
set_forward_context(
    attn_metadata,
    vllm_config,
    num_tokens=num_tokens_after_padding,
    num_tokens_across_dp=dp_sync_state.num_tokens_across_dp,
    cudagraph_runtime_mode=batch_desc.cg_mode,
    batch_descriptor=BatchDescriptor(num_tokens, num_active_loras),
    ubatch_slices=ubatch_slices,
    slot_mapping=slot_mappings_by_layer,
    skip_compiled=skip_compiled,
    is_padding=input_batch.is_padding,
)
```

`set_forward_context()` 会在这里生成 `dp_metadata`（DP 或 sequence-parallel MoE 时），并在 `num_tokens` 非空且没给 `batch_descriptor` 时兜底构造一个。

### 14.2 wrapper 分别读哪些字段

```text
CUDAGraphWrapper（PIECEWISE 子图）：
  cudagraph_runtime_mode
  batch_descriptor

BreakableCUDAGraphWrapper：
  cudagraph_runtime_mode
  batch_descriptor

@support_torch_compile 注入的 __call__：
  skip_compiled
  is_padding（首次编译时标动态维）

attention / MoE custom ops：
  attn_metadata
  slot_mapping
  dp_metadata
  is_padding

UBatchRunner：
  ubatch_slices / 每 microbatch 自己的 ForwardContext
```

这样一来，`execute_model()` 不需要给模型传 mode 参数，所有下游逻辑都从同一个 context 读取。

---

## 15. 几种典型组合

### 15.1 完全 eager

配置近似：

```text
compilation_mode = NONE
cudagraph_mode = NONE
```

调用链：

```text
execute_model()
  → set_forward_context(cudagraph_runtime_mode=NONE, ...)
  → self.model(**model_inputs)
      → 原始 forward（do_not_compile=True）
```

### 15.2 vLLM compile，无 cudagraph

```text
compilation_mode = VLLM_COMPILE
cudagraph_mode = NONE
```

调用链：

```text
execute_model()
  → set_forward_context(cudagraph_runtime_mode=NONE, ...)
  → self.model(**model_inputs)
      → support_torch_compile 注入的 __call__
          → TorchCompileWithNoGuardsWrapper.__call__
              → torch.compile(..., backend=VllmBackend)
                  → VllmBackend runtime callable
                      → PiecewiseBackend compiled subgraphs
                      → splitting ops / attention eager/custom op
```

没有 cudagraph wrapper 生效。

### 15.3 PIECEWISE cudagraph

```text
compilation_mode = VLLM_COMPILE
cudagraph_mode = PIECEWISE
```

调用链：

```text
execute_model()
  → set_forward_context(cudagraph_runtime_mode=PIECEWISE, batch_descriptor=...)
  → cudagraph_manager.run_pw_graph(self.model, model_inputs)
      → model(**model_inputs)      # torch-compiled callable
          → CUDAGraphWrapper(PIECEWISE) around PiecewiseBackend
              → replay/capture compiled subgraph
          → attention/custom op pass-through outside graph
      # 或 breakable_cg_runner(**model_inputs)：graph segments + eager breaks
```

特点：

```text
attention 不进入 piecewise cudagraph；
普通 FFN/RMSNorm/Linear 等 compiled subgraph 可以 replay；
更兼容，但不是完整 forward graph。
```

### 15.4 FULL cudagraph，无 piecewise

```text
cudagraph_mode = FULL 或 FULL_DECODE_ONLY
```

调用链：

```text
execute_model()
  → dispatch_cg_and_sync_dp() 返回 cg_mode=FULL
  → cudagraph_manager.run_fullgraph(batch_desc)
      → graphs[desc].replay()
      → 返回持久 hidden_states 切片
```

特点：

```text
FULL 直接 replay 整个 model forward，attention 也在其中；
输入来自 InputBuffers，输出来自 ModelCudaGraphManager 的持久缓冲；
不要求必须 VLLM_COMPILE。
```

### 15.5 FULL_AND_PIECEWISE

```text
compilation_mode = VLLM_COMPILE
cudagraph_mode = FULL_AND_PIECEWISE
```

此时：

```text
decode 分支（decode_mode = FULL）→ 命中 FULL descriptor → run_fullgraph
mixed / 未命中 FULL 的 batch（mixed_mode = PIECEWISE）→ run_pw_graph
两者都未命中 → cg_mode = NONE → self.model(**model_inputs)
```

这就是当前的分层设计：FULL 在 runner 侧显式 replay，PIECEWISE 在编译产物内部 replay。

---

## 16. capture_model() 和 wrapper 的关系

`GPUModelRunner.capture_model()`：

```text
capture_encoder = model_state.supports_mm_inputs and encoder_runner.has_cudagraph()
capture_decoder = cudagraph_manager.needs_capture()

if capture_encoder:
    model_state.encoder_runner.capture()
if capture_decoder:
    cudagraph_manager.capture(model, model_state, input_buffers, ...)
    model_state.capture_inner_cudagraphs(...)   # 模型内部子图（如 mamba/linear attn 状态）
    speculator.capture()                        # drafter 自己的 graph
    profile_adaptive_verification()              # adaptive verification 的计时基线
```

所以：

```text
capture_model() 不直接调用 wrapper.capture()；
它通过 create_forward_fn(desc) 准备输入，再用 set_forward_context + forward_fn(mode) 触发
PIECEWISE 子图的 CUDAGraphWrapper 或 FULL 的 torch.cuda.graph capture。
```

---

## 17. 编译失败 / fallback 如何理解

这里要区分几类 fallback。

### 17.1 cudagraph fallback

`CudaGraphManager.dispatch()` 在没命中任何 descriptor 时返回：

```text
BatchExecutionDescriptor(cg_mode=CUDAGraphMode.NONE, num_tokens=..., num_reqs=..., ...)
```

于是 `execute_model()` 走 `self.model(**model_inputs)`，这只是不用 CUDA Graph，底层仍可能是 compiled forward。

### 17.2 compiled fallback

如果：

```text
do_not_compile=True
或
ForwardContext.skip_compiled=True
或
dispatch_cg_and_sync_dp(need_eager=True)
```

模型 `__call__()` 会：

```text
return self.forward(*args, **kwargs)
```

也就是不用 compiled callable。

### 17.3 cache fallback

`CompilerManager` 如果 cache miss：

```text
重新调用 compiler.compile()
```

AOT 路径中若 `_try_load_aot_compiled_fn()` 失败（文件损坏 / 源码变更 / EOF），会 warning 后重新编译；`VLLM_FORCE_AOT_LOAD=1` 时直接抛错。

### 17.4 不是所有 fallback 都意味着 eager

需要特别注意：

```text
cudagraph fallback 到 NONE ≠ torch.compile 关闭；
compiled fallback 到 forward ≠ attention 没有 custom op；
PIECEWISE pass-through ≠ FULL 不会生效（两者在不同层）。
```

最终实际路径要看：

```text
compilation_mode
batch_desc.cg_mode
dispatch 是否命中 descriptor
skip_compiled / need_eager
backend support
```

---

## 18. 为什么 lm head / logits 通常不在 compiled graph 里

`docs/design/torch_compile.md` 中说明，计算图输入主要是 input ids / position ids / weights / buffers，输出是 final hidden states；lm head projection 和 sampling 不在该 graph 中。

在当前 runner 中，`execute_model()` 只产出并保存 `hidden_states`；真正算 logits 是在 `sample_tokens()` 里：

```text
sample_tokens()
  → self.sample(hidden_states, input_batch, grammar_output)
      → sample_hidden_states = hidden_states[input_batch.logits_indices]
      → logits = self.model_state.compute_sample_logits(sample_hidden_states)
```

这意味着本文讨论的 compile wrapper / cudagraph 主要包住的是：

```text
模型 backbone forward → hidden_states
```

而不是完整的：

```text
forward + logits + sampler + scheduler update
```

---

## 19. 最小伪代码

### 19.1 load_model 包装伪代码

```text
self.model = model_loader.load_model(...)

# 模型类如果有 @support_torch_compile，实例初始化时已经注入 compile 行为

if lora_config:
    self.model = self.load_lora_model(self.model, vllm_config, device)

if compilation_config.mode == STOCK_TORCH_COMPILE:
    compile_model_with_stock_torch(self.model, vllm_config)
```

### 19.2 initialize_kv_cache 里建 graph manager

```text
if use_ubatching:
    self.ubatch_runner = maybe_build_ubatch_runner(...)

cudagraph_mode = compilation_config.resolve_cudagraph_mode_and_sizes(...)
self.cudagraph_manager = ModelCudaGraphManager(
    vllm_config, device, cudagraph_mode,
    decode_query_lens=vllm_config.get_decode_cudagraph_query_lens(decode_query_len),
    lora_capture_cases=self.lora_capture_cases,
    varlen_decode=self.adaptive_verification is not None,
    ubatch_runner=self.ubatch_runner,
)
```

### 19.3 model.__call__ 伪代码

```text
# support_torch_compile 注入
if do_not_compile or torch.compiler.is_compiling():
    return forward(...)

if ForwardContext 可用且 skip_compiled:
    return forward(...)

if aot_compiled_fn 存在:
    return aot_compiled_fn(self, ...)

if compiled:
    return TorchCompileWithNoGuardsWrapper.__call__(...)

标记动态维
用 torch.compile(forward, backend=VllmBackend or other backend) 编译一次
compiled = True
return output
```

### 19.4 VllmBackend 伪代码

```text
VllmBackend.__call__(fx_graph, example_inputs):
    计算 hash / 初始化 cache 目录
    split_gm, pieces = split_graph(fx_graph, splitting_ops)

    PiecewiseCompileInterpreter(split_gm, 待编译子图名, ...).run(*fake_args)
        → 每个可编译子图：
              backend = PiecewiseBackend(submod, ...)     # 内部编译所有 range
              split_gm.__dict__[name] = wrap_with_cudagraph_if_needed(backend, ...)
                                                                  # PIECEWISE CUDAGraphWrapper

    保存 compile cache
    runtime_callable = compile_execution_fn(generate_execution_code(split_gm), ...)
    return VllmSerializableFunction(runtime_callable, ...)
```

### 19.5 执行分支伪代码

```text
batch_desc, dp_sync_state = dispatch_cg_and_sync_dp(...)

if batch_desc.cg_mode == FULL:
    model_output = cudagraph_manager.run_fullgraph(batch_desc)
else:
    with set_forward_context(..., cudagraph_runtime_mode=batch_desc.cg_mode,
                             batch_descriptor=..., ...):
        if ubatch_state is not None:
            model_output = ubatch_runner.run(model, model_inputs, ubatch_state)
        elif batch_desc.cg_mode == PIECEWISE:
            model_output = cudagraph_manager.run_pw_graph(model, model_inputs)
        else:
            model_output = model(**model_inputs)
```

---

## 20. 一句话总结

```text
vLLM 把模型执行拆成两层稳定接口：execute_model() 按 BatchExecutionDescriptor.cg_mode 显式选择 FULL replay / PIECEWISE replay / eager；模型对象与编译子图在加载和首次 forward 时被 @support_torch_compile、TorchCompileWithNoGuardsWrapper、VllmBackend、PiecewiseBackend、CUDAGraphWrapper(PIECEWISE) 包装；运行时再由 ForwardContext 控制这些 wrapper 是 compiled call、replay、pass-through 还是原始 eager forward。
```
