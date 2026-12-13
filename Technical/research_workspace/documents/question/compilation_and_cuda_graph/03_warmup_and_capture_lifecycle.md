# 03. Worker warmup 和 CUDA graph capture 生命周期是什么？

源码位置：

- `vllm/config/compilation.py`
- `vllm/compilation/cuda_graph.py`
- `vllm/compilation/breakable_cudagraph.py`
- `vllm/compilation/monitor.py`
- `vllm/compilation/counter.py`
- `vllm/forward_context.py`
- `vllm/v1/worker/gpu_worker.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/cudagraph_utils.py`
- `vllm/v1/worker/gpu/cudagraph_warmup.py`
- `vllm/v1/worker/gpu/attn_utils.py`
- `vllm/v1/worker/gpu/warmup.py`
- `vllm/v1/worker/encoder_cudagraph.py`
- `vllm/v1/attention/backend.py`

本问题关注：Worker 初始化后，模型如何 warmup、compile 和 capture CUDA graphs；哪些逻辑发生在真实请求之前；为什么 CUDA graph 不是第一轮请求临时捕获；capture 阶段如何复用 runner 的输入准备、attention metadata 和 `ForwardContext` 机制。

---

## 0. 梳理规划

本篇按“Worker 生命周期 → compile / warmup → 候选 descriptor → capture 流程 → runtime 复用”的顺序梳理。

要回答的问题分成 11 组：

```text
1. Worker 初始化时 compilation / cudagraph 发生在哪个阶段？
2. load_model() 和 compile_or_warm_up_model() 分别做什么？
3. profile_run / dummy_run / warmup / capture 有什么区别？
4. CudaGraphManager 什么时候生成候选 descriptor？
5. capture_model() 如何枚举要捕获的 PIECEWISE / FULL graph？
6. 为什么 capture 前要先 warmup？
7. capture 如何构造固定 shape 的假 batch？
8. capture 时需要准备哪些 static buffer / metadata / KV cache 状态？
9. CUDAGraphWrapper / BreakableCUDAGraphWrapper 如何被触发 capture？
10. capture 后运行时如何 replay，什么情况下 fallback？
11. 如何观察 capture 耗时、显存和 graph 数量？
```

---

## 1. 一句话回答

CUDA graph 通常不是第一轮真实请求临时捕获的，而是在 Worker 初始化 / warmup 阶段，针对 `CudaGraphManager` 预先算好的一组 `BatchExecutionDescriptor`，用持久输入 buffer 构造固定 shape 假输入，经过 `set_forward_context()` 触发 capture。

最小主线是：

```text
Worker.init_device()
  → _init_workspace_and_model_runner()（创建 GPUModelRunner）

Worker.load_model()
  → GPUModelRunner.load_model()（权重、model_state、sampler）

Worker.determine_available_memory()
  → profile_run()
  → 可选 profile_cudagraph_memory()（估算 graph 显存）

Worker.initialize_from_config(kv_cache_config)
  → allocate KV cache
  → GPUModelRunner.initialize_kv_cache()
      → 建 attention group
      → resolve_cudagraph_mode_and_sizes()
      → 创建 ModelCudaGraphManager（_init_candidates 生成候选）

Worker.compile_or_warm_up_model()
  → _compile_or_warm_up_model()
      → _dummy_run(...) 编译 / 预热非 capture 档位
      → kernel_warmup()
      → 可选 warmup_kernels()
      → capture_model()
          → ModelCudaGraphManager.capture()
              → 逐 descriptor create_forward_fn()
              → 命中 warm 的 descriptor 先 eager forward（mode=NONE）
              → PIECEWISE: forward_fn(PIECEWISE)
              → FULL: torch.cuda.graph(...) + forward_fn(FULL)
```

一句话记忆：

```text
warmup / capture 阶段的目标，是在真实请求到来前，为常见固定 shape 准备可 replay 的 GPU forward 执行图。
```

---

## 2. Worker 初始化中的位置

Compilation / CUDA graph 位于 Worker 设备初始化和模型加载之后，真实 serving 之前。

整体顺序可以写成：

```text
Worker.init_device()
  → 初始化 device / distributed / seed / memory snapshot
  → _init_workspace_and_model_runner() 创建 GPUModelRunner

Worker.load_model()
  → GPUModelRunner.load_model()
  → 加载模型权重、初始化 model_state / sampler / LoRA / drafter
  → STOCK_TORCH_COMPILE 时 compile_model_with_stock_torch()

Worker.determine_available_memory()
  → memory_profiling 窗口内 profile_run()
  → 可选 profile_cudagraph_memory()

Worker.initialize_from_config(kv_cache_config)
  → 初始化 KV cache tensors
  → 创建 CudaGraphManager

Worker.compile_or_warm_up_model()
  → compile / kernel warmup / capture CUDA graphs
  → Worker ready for requests
```

这里要区分三个阶段：

```text
load_model：
  加载权重，创建 model 对象；@support_torch_compile 已经把 compile wrapper 装好。

compile_or_warm_up_model：
  用 dummy run 触发 compile、warmup kernel、capture CUDA graphs。

execute_model：
  真实请求运行时使用已准备好的 compile / cudagraph 路径。
```

---

## 3. load_model() 阶段做哪些准备

`GPUModelRunner.load_model()` 是模型加载和 wrapper 安装阶段。

它会：

```text
1. 用 model_loader.load_model() 实例化模型并加载权重；
2. 初始化 LoRA / drafter / EPLB / communication buffer 等；
3. 构造 model_state、decode_query_len、sampler / pooling runner；
4. 非首个 PP rank 预分配 intermediate_tensors（按最大捕获 shape 尺寸）；
5. STOCK_TORCH_COMPILE 时调用 compile_model_with_stock_torch()。
```

关键点：

```text
load_model() 阶段通常只是把 wrapper 装好，
真正 torch.compile tracing 或 CUDA graph capture 多数要等 dummy forward 触发。
```

例如：

```text
@support_torch_compile 注入的 __call__：
  第一次 forward 时触发 Dynamo trace / backend compile。

CUDAGraphWrapper：
  第一次在允许 capture 的 context 中看到某个 BatchDescriptor 时 capture。

BreakableCUDAGraphWrapper：
  在 ModelCudaGraphManager.capture() 里通过 init_breakable_cg_runner() 创建。
```

---

## 4. compile_or_warm_up_model() 的定位

`compile_or_warm_up_model()` 是 Worker 初始化里连接 compile、warmup 和 cudagraph capture 的入口，实际逻辑在 `_compile_or_warm_up_model()`。

它要完成几类工作：

```text
1. 计算 warmup_sizes：
   compile_sizes 中不属于 cudagraph capture sizes 的档位，
   再补上每个 compile range 的末端。
2. 逐档 _dummy_run(size, skip_eplb=True, remove_lora=False, randomize_inputs=...)，
   触发 compile 和 kernel 冷启动。
3. kernel_warmup(worker) 预热 kernel。
4. 可选 warmup_kernels(...)：按调度器形态跑 prefill / decode 步骤做 JIT 预热。
5. extensible KV cache 场景下做 sizing warmup。
6. 非 enforce_eager 时调用 capture_model() 捕获 CUDA graph。
7. 最后做 sampler warmup、seed 重置、inductor lazy init、JIT monitor 激活、GC 冻结等收尾。
```

这里的关键思想是：

```text
服务请求期间不希望突然开始 Dynamo compile 或 CUDA graph capture。
```

因此 vLLM 尽量把这些成本前置到 Worker 初始化阶段。

---

## 5. attention backend 初始化和 cudagraph mode 最终确定

CUDA graph mode 不能只由配置决定，因为 FULL graph 是否可用依赖 attention backend。

`GPUModelRunner.initialize_kv_cache()` 建好 attention group 后：

```text
attn_cg_support = get_attn_cg_support(attn_groups, vllm_config)
cudagraph_mode = compilation_config.resolve_cudagraph_mode_and_sizes(
    attn_cg_support.min_cg_support,
    attn_cg_support.min_cg_attn_backend,
    decode_query_len,
    kv_cache_config=...,
    max_num_reqs=...,
    is_profiling=...,
    piecewise_capture_available=...,
)
```

`get_attn_cg_support()` 是逐个 `AttentionMetadataBuilder` 调 `get_cudagraph_support()` 后取最弱值：

```text
ALWAYS
UNIFORM_BATCH
UNIFORM_SINGLE_TOKEN_DECODE
NEVER
```

定义位置：`vllm/v1/attention/backend.py` 的 `AttentionCGSupport`。

这一步可能把用户配置修正为：

```text
FULL → FULL_AND_PIECEWISE
FULL → FULL_DECODE_ONLY
FULL → PIECEWISE
FULL → NONE
```

所以 `capture_model()` 使用的是“backend 修正后的最终 cudagraph_mode”，不是用户原始配置值。

---

## 6. CudaGraphManager 什么时候生成候选 descriptor

`CudaGraphManager` 定义在 `vllm/v1/worker/gpu/cudagraph_utils.py`，在 `GPUModelRunner.initialize_kv_cache()` 里随 `resolve_cudagraph_mode_and_sizes()` 之后创建：

```text
self.cudagraph_manager = ModelCudaGraphManager(
    vllm_config,
    device,
    cudagraph_mode,
    decode_query_lens=vllm_config.get_decode_cudagraph_query_lens(decode_query_len),
    lora_capture_cases=lora_capture_cases,
    varlen_decode=adaptive_verification is not None,
    ubatch_runner=ubatch_runner,
)
```

构造函数末尾调用 `_init_candidates()`，把“要捕获什么”一次算清：

```text
1. cudagraph_mode == NONE 时直接返回，不建候选；
2. 读 prefill token sizes，丢掉超过 max_num_seqs * max_model_len 的档位；
3. 读 decode request sizes（或 adaptive verification 的 token 网格）；
4. 按 (shape × lora_capture_cases) 生成 BatchExecutionDescriptor，
   必要时追加 DBO microbatch 版本；
5. 建 _capture_descs（按 mode 分组、宽度降序）、
   _decode_descs（按 query length 查 request 数）、
   _candidates（按 token 数查 token-keyed 图）。
```

这些候选是运行时能 dispatch 到的唯一合法集合：

```text
capture_model() 不自己猜测要 capture 哪些 shape；
它只 capture dispatcher 认为 runtime 可能合法 dispatch 的 BatchExecutionDescriptor。
```

这保证：

```text
初始化 capture key 和运行时 dispatch key 使用同一套规则。
```

---

## 7. capture_model() 主入口

`GPUModelRunner.capture_model()` 是 CUDA graph capture 的主入口。

可以压缩成伪代码：

```text
capture_model(profile_only=False):
  capture_encoder = 支持多模态且 encoder 有 graph 待捕获
  capture_decoder = cudagraph_manager.needs_capture()

  if not capture_encoder and not capture_decoder:
    logger.warning("Skipping encoder and decoder CUDA graph capture. ...")
    return 0

  compilation_counter.num_gpu_runner_capture_triggers += 1

  start_time = perf_counter()
  with freeze_gc_for_cudagraph_capture():
    empty_cache()
    start_free_gpu_memory = get_memory_info()[0]

    with maybe_setup_dummy_loras(lora_config):
      if capture_encoder:
        encoder_runner.capture()
      if capture_decoder:
        cudagraph_manager.capture(...)          # 见第 9 节
        model_state.capture_inner_cudagraphs(...)
        if speculator is not None:
          speculator.capture()
        if adaptive_verification is not None and not profile_only:
          profile_adaptive_verification()
        kv_connector.reset_capture_state()

    empty_cache()
    end_free_gpu_memory = get_memory_info()[0]

  if not profile_only:
    lock_workspace()        # 防止执行期 workspace 扩容破坏 graph 指针

  log "Graph capturing finished in %.0f secs, took %.2f GiB"
  return start_free_gpu_memory - end_free_gpu_memory
```

几个关键点：

```text
1. capture_model() 只在有图可捕获时工作（decoder 或 encoder）；
2. capture 全程禁止 GC，并在结束后清理 allocator cache；
3. 真正 capture 不是 capture_model() 手写每个 torch.cuda.graph，
   而是 ModelCudaGraphManager.capture() 逐 descriptor 执行；
4. capture 耗时和显存会被记录并返回。
```

---

## 8. 候选 descriptor：捕获哪些 graph

`CudaGraphManager._init_candidates()` 生成的 `_capture_descs` 结构是：

```text
dict[CUDAGraphMode, list[BatchExecutionDescriptor]]
```

内容来源：

```text
decode 图：
  separate_routine() 且 decode_mode != NONE 才有；
  普通 spec-decode 用 (request 数, query length) 形状；
  开 adaptive verification 时改用 token-keyed 的 varlen decode 图。

token-keyed 图（prefill / mixed，或只有一套 routine 时的全部 batch）：
  来自 prefill_cudagraph_capture_token_sizes，
  每个 token 档位再乘 lora_capture_cases。
```

每个 mode 内部按 `num_tokens` 降序排列：

```text
descs.sort(key=lambda d: d.num_tokens, reverse=True)
```

设计原因：

```text
先 capture 大 shape，让小 shape 尽量复用大 graph 的 CUDA memory pool，降低额外显存开销。
```

---

## 9. ModelCudaGraphManager.capture()：按 runtime mode 捕获

`ModelCudaGraphManager.capture()` 负责模型相关的输入准备与输出持久化，捕获循环在 `CudaGraphManager.capture()`。

整体结构：

```text
ModelCudaGraphManager.capture(model, model_state, input_buffers,
                              intermediate_tensors, block_tables,
                              attn_groups, kv_cache_config, ...):
  if use_breakable_cg: init_breakable_cg_runner(model)

  if 需要 piecewise 但既没有 compiled 子模块也不是 breakable:
    raise RuntimeError("piecewise CUDA graphs ... unavailable")

  max_tokens = 所有候选 descriptor 的最大 num_tokens
  输出 buffer 按 max_tokens 定容量，首次 capture 时分配（store_capture_output）

  def create_forward_fn(desc): ...
  super().capture(create_forward_fn, progress_bar_desc="Capturing CUDA graphs")
```

`CudaGraphManager.capture()` 的循环：

```text
with graph_capture(device, stream) as context:
  capture_stream = context.stream
  for mode in [PIECEWISE, FULL]:
    descs = _capture_descs.get(mode)
    to_warm = descs_to_warm(descs, compilation_config, max_num_reqs)
    if is_global_first_rank(): descs = tqdm(descs, desc=f"Capturing CUDA graphs ({mode.name})")

    for desc in descs:
      forward_fn = create_forward_fn(desc)
      if desc in to_warm:
        _warmup_for_capture(forward_fn)        # forward_fn(CUDAGraphMode.NONE)
        if desc.cg_mode == FULL or use_breakable_cg:
          forward_fn = create_forward_fn(desc) # eager 已消费掉 metadata，重建

      if desc.cg_mode == PIECEWISE:
        forward_fn(PIECEWISE)                  # 图在 wrapper 内部捕获
      else:
        graph = torch.cuda.CUDAGraph()
        get_offloader().sync_prev_onload()
        with capture_pool(pool, vllm_config), torch.cuda.graph(graph, pool, stream=...):
          forward_fn(FULL)
          get_offloader().join_after_forward()
        graphs[desc] = graph
        compilation_counter.num_cudagraph_captured += 1
```

进度条会直接告诉你当前 capture 的是哪个 mode、多少个 descriptor：

```text
Capturing CUDA graphs (PIECEWISE)
Capturing CUDA graphs (FULL)
```

---

## 10. 为什么 capture 前要 warmup

`_warmup_for_capture()` 的实现只有一行：`forward_fn(CUDAGraphMode.NONE)`。

warmup 使用 `NONE`，不是目标 runtime mode。

原因：

```text
- 让 CUDA kernel / Triton kernel / attention workspace 先初始化；
- 避免把一次性初始化开销 capture 进 graph；
- 触发 torch.compile / Inductor 编译；
- 预热 allocator / stream / backend wrapper；
- 检查 shape 和 metadata 构造是否正常。
```

warmup 是否执行，由 `descs_to_warm()`（`vllm/v1/worker/gpu/cudagraph_warmup.py`）决定：

```text
VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME=0（默认）：所有 descriptor 都 warm；
VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME=1：
  同一个 warmup regime 只 warm 最宽的那个 descriptor，
  regime 由 mode / uniform_token_count / max_query_len / LoRA 数 /
  ubatch 数 / compile range 等非 shape 字段组成。
```

配置里的 `cudagraph_num_of_warmups` 只是保留字段（VllmConfig 在非 eager 时置 1），当前 GPU runner 不按它循环。

真正 capture 只发生在 warmup 之后的那次 forward。

这也解释了：

```text
warmup 慢不一定是 CUDA graph capture 慢；
可能是 torch.compile、Triton JIT、attention workspace 或 kernel 冷启动。
```

---

## 11. prepare_inputs_to_capture() 是 capture 生命周期的核心

`prepare_inputs_to_capture()`（`vllm/v1/worker/gpu/cudagraph_utils.py`）负责给一个 descriptor 造出固定 shape 的输入环境。

### 11.1 构造哪些输入

```text
- InputBatch.make_dummy(num_reqs, num_tokens, input_buffers, max_query_len=...)
- dummy block tables：block_tables.get_dummy_block_tables(num_reqs)
- dummy slot mappings：block_tables.get_dummy_slot_mappings(num_tokens)
- slot_mappings_by_layer
- DCP 场景的 dcp_local_seq_lens / capture context
- attention metadata：model_state.prepare_attn(..., for_capture=full_cudagraph)
```

它不需要真实请求语义，但必须满足：

```text
shape 和 descriptor 一致；
内存地址稳定（直接复用 InputBuffers / BlockTables 的持久 buffer）；
attention backend 看到的 routine 和真实 runtime 一致；
padding token 不污染真实 KV cache。
```

### 11.2 full 与 piecewise 的 metadata 差异

`prepare_inputs_to_capture()` 的注释写明了取舍：

```text
FULL graph：attention 在图内，必须生成可 capture 的 metadata，
            因此 for_capture=True；
PIECEWISE graph：attention 通常是 breakpoint，capture 时按 eager 执行，
            因此 for_capture=False；
            但 attention-like op（sconv、DSV4 compressor 等）
            仍需要 metadata 才能跑起来。
```

`for_capture=True` 时，`AttentionGroup.build_metadata_for_cudagraph_capture()` 会调用 builder 的 `build_for_cudagraph_capture()`。

### 11.3 dummy run 的 slot_mapping 必须安全

dummy run 没有真实 KV slot，`get_dummy_slot_mappings()` 会把 slot mapping 填成 `PAD_SLOT_ID`（-1）：

```text
Dummy runs have no real slot assignments；
slot_mapping 填 -1，让 concat_and_cache 等 kernel 跳过 KV 写入。
```

同时 `input_buffers.is_padding.fill_(True)`，把整批 dummy 行标记为 padding，kernel 可据此跳过真实写入。

这是避免 capture / warmup 污染真实 KV cache 的关键。

---

## 12. capture 时需要准备什么

CUDA graph capture 要求的不只是固定 `input_ids`。

需要稳定的是一整套 forward 环境。

### 12.1 固定 shape 的输入 buffer

包括：

```text
input_ids / positions / inputs_embeds
intermediate_tensors（PP 场景）
slot_mapping / block_table
query_start_loc / seq_lens
attention metadata tensors
```

capture 和 replay 时这些 tensor 的：

```text
shape
地址
参与 kernel 的分支
```

都要稳定。

### 12.2 KV cache 地址稳定

CUDA graph replay 中 attention / KV update 会写读 KV cache。

KV cache tensor 必须在 capture 前已经分配，并且后续 replay 使用同一组 cache buffer。

因此 capture 发生在：

```text
initialize_from_config() 分配 KV cache 之后。
```

### 12.3 attention metadata 结构稳定

FULL graph 下 attention metadata 要固定：

```text
- dataclass 类型；
- tensor shape；
- backend wrapper / plan；
- max_query_len 对应的 routine；
- block_table / slot_mapping shape；
- padding 区域语义。
```

不同 backend 通过 `build_for_cudagraph_capture()` 定制 capture metadata。

### 12.4 collective 顺序稳定

TP / PP / DP / MoE 场景下，capture 还要求：

```text
- 每个 rank 的 communication op 顺序稳定；
- DP ranks 的 cudagraph mode 和 padding 协调一致；
- PP 每个 stage 本地 forward 形态稳定；
- MoE / All2All backend 支持 capture。
```

`graph_capture(device, stream)` 会把 TP / PP / DP group 一起切到 capture 状态。

### 12.5 wrapper 层级稳定

capture 的不是裸 forward，而是当前执行分支的真实层级：

```text
FULL：
  ModelCudaGraphManager.capture → forward_fn(FULL) → model(**model_inputs)
  图内可能包含 compiled / piecewise wrapper，但它们在 capture 时就固化。

PIECEWISE：
  run_pw_graph(model, model_inputs)
    → 默认：torch.compile 后的 PiecewiseBackend，
            外层套 CUDAGraphWrapper(PIECEWISE)
    → breakable：BreakableCUDAGraphWrapper
```

运行时 replay 时，wrapper 层级和 `ForwardContext` 的 mode 必须与 capture 时对应。

---

## 13. CUDAGraphWrapper 如何被触发 capture

`CUDAGraphWrapper.__call__()` 定义在 `vllm/compilation/cuda_graph.py`。

capture PIECEWISE 时，`create_forward_fn()` 里会：

```text
with set_forward_context(
    attn_metadata, vllm_config,
    num_tokens=num_tokens,
    cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE,
    batch_descriptor=BatchDescriptor(num_tokens=..., num_active_loras=...),
    slot_mapping=slot_mappings,
    is_padding=is_padding,
):
    model_output = self.run_pw_graph(model, model_inputs)
```

wrapper 读取 context：

```text
forward_context.cudagraph_runtime_mode
forward_context.batch_descriptor
```

如果 mode 和 wrapper 的 `runtime_mode` 匹配：

```text
1. 找到或创建 entry；
2. 如果 entry.cudagraph is None：
   - 在 capture_pool 和当前 stream 上 with torch.cuda.graph(...): runnable(...)
   - 保存 weak ref 输出和 cudagraph；
   - compilation_counter.num_cudagraph_captured += 1；
3. 后续同 key replay。
```

关键点：

```text
capture_model() 不直接调用 wrapper.capture()；
它通过 set_forward_context + 普通 __call__ 触发 capture 分支。
```

这样 capture 和真实 runtime replay 使用同一个执行入口。

---

## 14. capture 顺序：PIECEWISE 为什么先于 FULL

`CudaGraphManager.capture()` 的循环顺序是：

```text
for mode in [CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL]
```

代码注释给出的原因是：

```text
FULL graphs no wider than the widest PIECEWISE graph fit in its
already allocated buffers in the graph pool.
```

也就是说：

```text
1. 先 capture PIECEWISE，让 compiled 子图和 graph pool 先拿到缓冲区；
2. 再 capture FULL，宽度不超过最宽 PIECEWISE 图的 FULL 图可以复用这些缓冲；
3. 每组内部仍按 num_tokens 降序，大 shape 先出现。
```

这解释了为什么 capture 进度里常看到大 batch size 先被捕获。

---

## 15. capture 失败或跳过时会怎样

### 15.1 没有可捕获的图

如果：

```text
cudagraph_mode == NONE 且 encoder 也没开 graph
```

`capture_model()` 会打印 warning 并直接返回 0。

这不是错误，说明配置或 backend 已经决定不使用 CUDA graph。

### 15.2 piecewise 缺少边界

如果需要 piecewise 图，但模型既没有 `@support_torch_compile` 子模块（`has_compiled_submodule()` 为假）也不是 breakable：

```text
ModelCudaGraphManager.capture() 直接 raise RuntimeError
```

提示改用 `VLLM_USE_BREAKABLE_CUDAGRAPH=1` 或 `cudagraph_mode=NONE/FULL`。

### 15.3 capture key 不存在

dispatch 只会命中 `_capture_descs` / `_decode_descs` / `_candidates` 里的候选。

所以不会出现：

```text
runtime 想 replay 一个根本没被捕获的 descriptor。
```

### 15.4 runtime fallback

如果运行时 batch 不满足任何已捕获 descriptor 的 `_is_compatible()` 条件，`CudaGraphManager.dispatch()` 返回 `cg_mode=NONE`。

这时 runner 走 eager / compiled 分支，正常执行。

也就是说：

```text
graph miss 是正常 fallback，不应该中断请求。
```

### 15.5 已捕获图被清空

elastic EP 扩缩会改变 MoE workspace 指针，`release_graphs()` 会清空 `graphs` 并把 `_graphs_captured` 置 False；之后重新 capture。

清空后 dispatch 一律返回 NONE，避免 replay 指向失效地址的图。

---

## 16. profile_run、warmup、capture 的区别

这几个词容易混淆。

### 16.1 profile_run

`GPUModelRunner.profile_run()` 主要用于：

```text
- 显存 profile；
- 估算可用 KV cache；
- 触发最大形态 dummy run（_dummy_run(max_num_tokens, skip_attn=True, is_profile=True)）；
- 跑 dummy sampler / pooler；
- 检查模型路径可执行。
```

它可能也会 warm up 一些 kernel，但目标不是录 CUDA graph。

### 16.2 warmup

warmup 有两个层次：

```text
1. compile_or_warm_up_model() 里的 _dummy_run(...)：
   让 compile_sizes / compile range 的档位完成编译与 kernel 冷启动。

2. capture 前的 _warmup_for_capture()：
   forward_fn(CUDAGraphMode.NONE)，
   避免把一次性初始化 capture 进 graph。
```

### 16.3 capture

capture 是：

```text
create_forward_fn(desc) + forward_fn(FULL) / forward_fn(PIECEWISE)
```

目标是：

```text
记录固定 shape 的 GPU launch 序列，
FULL 存进 CudaGraphManager.graphs，
PIECEWISE 存进 wrapper 的 entries。
```

### 16.4 replay

replay 发生在真实请求运行时：

```text
FULL：CudaGraphManager.run_fullgraph(desc) → graphs[desc].replay()
PIECEWISE：CUDAGraphWrapper.__call__ → entry.cudagraph.replay()
```

---

## 17. capture 后运行时如何复用

真实请求进来后：

```text
GPUModelRunner.execute_model()
  → gather_batch_req_state()
  → dispatch_cg_and_sync_dp()
  → 得到 batch_desc
  → FULL: cudagraph_manager.run_fullgraph(batch_desc)
    PIECEWISE: set_forward_context(...) + run_pw_graph(...)
    NONE: set_forward_context(...) + model(...)
```

FULL 分支返回的是持久输出 buffer 的切片：

```text
ModelCudaGraphManager.run_fullgraph(desc)
  → super().run_fullgraph(desc)（replay）
  → 非末 PP rank：返回 intermediate_tensors 的切片
  → 末 PP rank：返回 hidden_states[: desc.num_tokens]
                 （需要时再返回 aux_hidden_states）
```

注意：

```text
entry.output / hidden_states 是 capture 时保存的 tensor 引用；
replay 会把新结果写进同一块输出 tensor；
调用方拿到的是同一结构的 output 引用。
```

这就是为什么 input/output buffer 地址稳定非常重要。

DEBUG 日志下，`CUDAGraphWrapper` 会校验 replay 输入 tensor 地址是否和 capture 时一致，不一致直接 assert。

---

## 18. capture 和 torch.compile 的关系

CUDA graph capture 和 torch.compile 不是同一件事。

### 18.1 compile 可能在 warmup 时触发

模型类如果有 `@support_torch_compile`，第一次 dummy forward 会触发：

```text
Dynamo trace
VllmBackend compile
PiecewiseBackend compile_all_ranges
Inductor compile
```

这通常发生在 warmup 阶段，而不是 capture 阶段。

### 18.2 capture 记录的是 compiled 或 eager runnable 的 GPU work

capture 时 wrapper 录的是当前 runnable 的 GPU launch 序列。

这个 runnable 可能是：

```text
- eager forward；
- stock torch.compile forward；
- vLLM compiled runtime callable（VllmSerializableFunction）；
- piecewise compiled subgraph。
```

因此：

```text
compile 是构造更好的 runnable；
cudagraph 是记录 runnable 在固定 shape 下的 GPU 执行序列。
```

### 18.3 piecewise cudagraph 依赖 piecewise 边界

PIECEWISE graph 需要边界来源，二选一：

```text
- vLLM compile 把模型 forward 切成子图；
- breakable CUDA graph 在运行时按 break 点分段。
```

`CompilationConfig.cudagraph_mode` 的字段文档原话：

```text
PIECEWISE cudagraph requires piecewise compilation;
FULL cudagraph can work with or without compilation.
```

---

## 19. capture 统计和日志

### 19.1 capture 耗时和显存

`capture_model()` 会记录：

```text
Graph capturing finished in %.0f secs, took %.2f GiB
```

它回答：

```text
capture 总耗时；
CUDA graph 额外占用显存。
```

如果在此之前跑过 `profile_cudagraph_memory()`，worker 还会打印实际 vs 估算的对比：

```text
CUDA graph pool memory: X GiB (actual), Y GiB (estimated), difference: ...
```

### 19.2 capture 计数器

`compilation_counter` 定义在 `vllm/compilation/counter.py`。

相关字段：

```text
num_gpu_runner_capture_triggers
num_cudagraph_captured
```

更新位置：

- `GPUModelRunner.capture_model()`（每次 capture 入口 +1）
- `CudaGraphManager.capture()` 与 `CUDAGraphWrapper.__call__`（每张图 +1）

### 19.3 compile 耗时

`monitor_torch_compile()` 记录 compile 时间。

它会累加到：

```text
CompilationConfig.compilation_time
CompilationConfig.encoder_compilation_time
```

### 19.4 runtime metrics

capture 完成不代表运行时一定命中 graph。

运行时要看：

```text
cudagraph_metrics
```

它记录：

```text
num_unpadded_tokens
num_padded_tokens
num_paddings
runtime_mode
```

入口是 `observability_config.cudagraph_metrics`，结果随 `ModelRunnerOutput.cudagraph_stats` 返回。

---

## 20. 常见问题

### 20.1 CUDA graph 是不是第一轮请求才 capture？

通常不是。

vLLM 会在 Worker 初始化 / `capture_model()` 阶段提前 capture。

### 20.2 warmup 是不是 capture？

不是。

warmup 用：

```text
forward_fn(CUDAGraphMode.NONE)
```

capture 用：

```text
forward_fn(FULL) 或 forward_fn(PIECEWISE)
```

### 20.3 capture 的 graph 是按 request 数还是 token 数？

核心 key 是 `BatchExecutionDescriptor`。

它包含：

```text
num_tokens
num_reqs
uniform_token_count
max_query_len
num_active_loras
num_ubatches
```

所以既有 token shape，也可能有 request shape、query length 和 LoRA 维度。

### 20.4 capture 完成后为什么 runtime 还会 NONE？

因为运行时 batch 可能不满足 capture key：

```text
- num_tokens 超过最宽图；
- 不是 uniform decode，decode 图不匹配；
- need_eager（profile 或 encoder input）；
- LoRA case 不匹配；
- DP rank 协调后取到更保守 mode；
- attention backend 只支持更窄场景；
- 图被 release_graphs() 清空后尚未重捕。
```

### 20.5 capture OOM 怎么理解？

每个 CUDA graph 都可能占用 graph memory pool。

capture sizes 太多、LoRA cases 太多、FULL + PIECEWISE 都启用、encoder graph 也启用时，启动显存压力会增加。

调试时优先看：

```text
prefill_cudagraph_capture_token_sizes
max_prefill_cudagraph_capture_tokens
decode_cudagraph_capture_request_sizes
max_decode_cudagraph_capture_requests
cudagraph_specialize_lora
Graph capturing finished ... took X GiB
```

如果显存紧张，可以在 memory profiling 阶段打开 `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS`，让 `profile_cudagraph_memory()` 提前估算 graph 用量并给 KV cache 预留空间。

---

## 21. 最小伪代码

### 21.1 Worker 初始化

```text
worker.init_device()
worker.load_model()
worker.determine_available_memory():
  profile_run()
  可选 profile_cudagraph_memory()
worker.initialize_from_config(kv_cache_config):
  allocate_kv_cache()
  model_runner.initialize_kv_cache()   # 建 attention group + CudaGraphManager
worker.compile_or_warm_up_model()
```

### 21.2 compile / warmup / capture

```text
_compile_or_warm_up_model():
  for size in sorted(warmup_sizes, reverse=True):
    _dummy_run(size, skip_eplb=True, remove_lora=False, randomize_inputs=...)
  kernel_warmup(self)
  if enable_jit_warmup or enable_extensible_kv_cache:
    warmup_kernels(model_runner, execute_model, sample_tokens)
  if not enforce_eager:
    with _get_cudagraph_capture_context():
      capture_model()
  _dummy_run(max_num_reqs, skip_eplb=True) + _dummy_sampler_run(...)
```

### 21.3 capture_model

```text
capture_model(profile_only=False):
  if not (capture_encoder or capture_decoder):
    return 0

  compilation_counter.num_gpu_runner_capture_triggers += 1
  with freeze_gc_for_cudagraph_capture():
    empty_cache(); start_free = memory_info()
    with maybe_setup_dummy_loras(lora_config):
      if capture_encoder: encoder_runner.capture()
      if capture_decoder: cudagraph_manager.capture(...)
    empty_cache(); end_free = memory_info()
  if not profile_only: lock_workspace()
  return start_free - end_free
```

### 21.4 manager.capture

```text
capture(create_forward_fn, progress_bar_desc):
  with graph_capture(device, stream) as context:
    capture_stream = context.stream
    for mode in [PIECEWISE, FULL]:
      descs = _capture_descs.get(mode, [])
      to_warm = descs_to_warm(descs, compilation_config, max_num_reqs)
      for desc in descs:
        forward_fn = create_forward_fn(desc)
        if desc in to_warm:
          _warmup_for_capture(forward_fn)      # forward_fn(NONE)
          if desc.cg_mode == FULL or use_breakable_cg:
            forward_fn = create_forward_fn(desc)
        if desc.cg_mode == PIECEWISE:
          forward_fn(PIECEWISE)
        else:
          with capture_pool(pool, vllm_config), torch.cuda.graph(graph, pool, stream=...):
            forward_fn(FULL)
          graphs[desc] = graph
```

### 21.5 create_forward_fn

```text
create_forward_fn(desc):
  lora_capture_hook(desc.num_active_loras, num_reqs, num_tokens)
  num_tokens_across_dp = full((dp_size,), num_tokens) if dp_size > 1 else None
  model_inputs = {
    input_ids / positions / inputs_embeds / intermediate_tensors,
    **model_state.prepare_dummy_inputs(num_reqs, num_tokens),
  }
  attn_metadata, slot_mappings = prepare_inputs_to_capture(
      num_reqs, num_tokens, ..., full_cudagraph=(desc.cg_mode == FULL))
  input_buffers.is_padding.fill_(True)

  def forward_fn(cg_mode):
    with set_forward_context(
        attn_metadata, vllm_config,
        num_tokens=num_tokens,
        cudagraph_runtime_mode=cg_mode,
        batch_descriptor=(PIECEWISE ? BatchDescriptor(...) : None),
        slot_mapping=slot_mappings,
        is_padding=is_padding,
    ):
      if cg_mode == PIECEWISE:
        run_pw_graph(model, model_inputs)
      else:
        store_capture_output(desc, model(**model_inputs))
  return forward_fn
```

---

## 22. 一句话总结

Worker warmup / capture 生命周期的核心是：

```text
先在初始化阶段用 dummy batch 触发 compile 和 kernel warmup，
再对 CudaGraphManager 认为合法的 BatchExecutionDescriptor 执行 CUDA graph capture；
真实请求只负责 dispatch 到已 capture 的 descriptor 并 replay，命不中就 fallback。
```

最核心的流程是：

```text
KV cache ready
  → attention backend ready（get_attn_cg_support）
  → resolve_cudagraph_mode_and_sizes
  → CudaGraphManager 候选 ready
  → compile / kernel warmup
  → warmup dummy forward（mode=NONE）
  → capture forward（FULL / PIECEWISE）
  → CudaGraphManager / wrapper 保存 graph
  → runtime dispatch
  → replay or pass-through
```
