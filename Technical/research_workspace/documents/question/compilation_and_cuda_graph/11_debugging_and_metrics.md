# 11. 如何调试 compile / CUDA graph 问题？

源码位置：

- `vllm/config/compilation.py`
- `vllm/config/observability.py`
- `vllm/config/profiler.py`
- `vllm/compilation/cuda_graph.py`
- `vllm/compilation/breakable_cudagraph.py`
- `vllm/compilation/monitor.py`
- `vllm/compilation/counter.py`
- `vllm/v1/worker/gpu/cudagraph_utils.py`
- `vllm/v1/worker/gpu/cudagraph_warmup.py`
- `vllm/v1/worker/gpu/dp_utils.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu_worker.py`
- `vllm/v1/metrics/loggers.py`
- `vllm/v1/metrics/stats.py`
- `vllm/logger.py`

本问题关注：compile overhead、CUDA graph capture 失败、runtime graph miss、shape / metadata mismatch、fallback、padding waste、性能不达预期时如何定位。

---

## 1. 一句话回答

调试 compilation / CUDA graph 问题，不要只看“有没有打开 cudagraph”，而要沿着这条链路逐层确认：

```text
CompilationConfig
  → attention backend 支持度解析（get_attn_cg_support）
  → resolve_cudagraph_mode_and_sizes 裁剪 mode
  → ModelCudaGraphManager 初始化合法 descriptor
  → capture_model() 是否真的 capture
  → execute_model() 每轮 dispatch
  → ForwardContext 传入的 cudagraph_runtime_mode / BatchDescriptor
  → FULL replay / PIECEWISE wrapper / eager
  → ModelRunnerOutput / SchedulerStats / 日志指标
```

最核心的问题永远是两个：

```text
1. 启动时到底 capture 了哪些 graph descriptor？
2. 运行时每轮 batch 到底 dispatch 到 FULL / PIECEWISE / NONE 中哪一个，为什么？
```

---

## 2. 最小定位路线

遇到 compile / cudagraph 性能或正确性问题时，可以先按这个顺序查：

```text
1. 看最终 CompilationConfig：mode、cudagraph_mode、capture sizes、max_cudagraph_capture_size。
2. 看 attention backend 是否把 cudagraph_mode 降级（resolve_cudagraph_mode_and_sizes 的 warning）。
3. 看 ModelCudaGraphManager 是否生成了 descriptor（needs_capture()）。
4. 看 capture_model() 是否执行、耗时多少、占用多少显存。
5. 看 execute_model() 每轮 dispatch 得到的 BatchExecutionDescriptor.cg_mode。
6. 看是否因为 padding、LoRA、encoder input、profile、DP 协调等导致 fallback。
7. 看 FULL 是否 replay；DEBUG 下还会检查 replay 输入地址是否一致。
8. 看 cudagraph_metrics 表，确认 runtime_mode 频率和 padding waste。
9. 看 compilation_time / encoder_compilation_time，区分 compile 慢还是 runtime 慢。
10. 如有输出异常，再查 padded token、slot_mapping、attention metadata、KV cache 写入是否一致。
```

一句话：

```text
先定位“路径”，再定位“性能”，最后定位“正确性”。
```

---

## 3. 先区分几个常见问题

### 3.1 compile 慢

表现：

```text
- 模型启动很久；
- 日志里 torch.compile took 很长；
- 第一次请求 TTFT 高；
- CPU 占用高，但不一定在 capture graph。
```

主要看：

- `CompilationConfig.mode`
- `CompilationConfig.backend`
- `CompilationConfig.compile_sizes`
- `CompilationConfig.compile_ranges_endpoints`
- `CompilationConfig.compilation_time`
- `CompilationConfig.encoder_compilation_time`
- `compilation_counter.num_backend_compilations`
- `compilation_counter.num_inductor_compiles`
- `compilation_counter.num_cache_entries_updated`

计时入口是 `monitor_torch_compile()`（上下文管理器）：

```text
monitor_torch_compile()
  → 记录 torch_compile_start_time
  → 正常结束后累加 compilation_time / encoder_compilation_time
  → logger.info("%storch.compile took %.2f s in total")
```

只有在 `compilation_config.mode == CompilationMode.VLLM_COMPILE` 时才会累加时间与打日志。

### 3.2 CUDA graph capture 慢或 OOM

表现：

```text
- 启动阶段卡在 Capturing CUDA graphs；
- 日志显示 Graph capturing finished in N secs, took X GiB；
- capture 阶段 OOM；
- capture sizes 太多导致启动慢。
```

主要看：

- `cudagraph_mode`
- `prefill_cudagraph_capture_token_sizes` / `max_prefill_cudagraph_capture_tokens`
- `decode_cudagraph_capture_request_sizes` / `max_decode_cudagraph_capture_requests`
- `cudagraph_capture_sizes` / `max_cudagraph_capture_size`
- `VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME`（是否每个 regime 只 warmup 一次）
- LoRA capture cases
- FULL / PIECEWISE descriptor 数量
- encoder CUDA graph 是否开启（`cudagraph_mm_encoder`）

capture 主入口：

```text
GPUModelRunner.capture_model()
  → ModelCudaGraphManager.capture()
      → 先 PIECEWISE、再 FULL 两轮
      → descs_to_warm() 选需要 eager warmup 的 descriptor
      → 每个 descriptor 走 create_forward_fn() 准备输入后捕获
  → model_state.capture_inner_cudagraphs()
  → speculator.capture()
```

capture 前还有显存预估路径 `GPUModelRunner.profile_cudagraph_memory()`（内部调用 `profile_cudagraph_memory(runner)`）：

```text
用最小 KV cache 跑一遍 capture，FULL 只采样最大的几个 graph 再外推；
结束后丢弃所有 profiling graph。
```

这条路径用于 `determine_available_memory()` 预留 graph 显存，本身不是运行时路径。

### 3.3 graph miss / fallback 太多

表现：

```text
- 已经 capture 了 graph，但运行时 runtime_mode 经常是 NONE；
- throughput 没提升；
- cudagraph_metrics 里 NONE 占比很高；
- 某些 batch size 命中，另一些不命中。
```

主要看：

- 运行时 `num_tokens` 是否超出所有已捕获 descriptor
- 是否命中已捕获的 token 档位 / decode 请求数档位
- `uniform_tok_count` 是否等于 `decode_query_len`
- attention backend 是否支持 FULL
- 本轮是否有 encoder input（`skip_compiled`）、是否处于 profile / dummy run
- LoRA active 数是否有对应 capture case
- DP 协调后是否强制同一个 mode
- PIECEWISE 是否真的存在编译子模块或 breakable cudagraph

runtime dispatch 在：

```text
GPUModelRunner.execute_model()
  → gather_batch_req_state()
  → dispatch_cg_and_sync_dp()
      → CudaGraphManager.dispatch()
      → sync_cudagraph_and_dp_padding()（DP>1）
```

### 3.4 输出异常 / shape mismatch

表现：

```text
- graph replay 后输出错误；
- CUDA illegal memory access；
- attention shape mismatch；
- padding token 污染 KV cache；
- spec decode 下 logits / draft token 对不上。
```

主要看：

- `BatchExecutionDescriptor.num_tokens` 和真实 token 数是否区分清楚
- `num_tokens_after_padding = max(num_tokens, batch_desc.num_tokens)` 是否被正确使用
- `slot_mapping` padding 区是否填 `PAD_SLOT_ID`（-1）
- `attention metadata` 是否按 FULL graph padded shape 构造
- `positions` / `seq_lens` / `query_start_loc` 是否使用同一套 padded / unpadded 语义
- CUDAGraph replay 的输入 tensor 地址是否稳定

DEBUG 模式下，`CUDAGraphWrapper` 会记录 capture 时输入 tensor 地址，replay 时断言地址一致：

```text
Input addresses for cudagraphs are different during replay.
Expected ..., got ...
```

`BreakableCUDAGraphWrapper` 也有同样的检查，并且会把 kwargs 里的 tensor 地址一起收集：

```text
Input tensor addresses changed between capture and replay for ...
```

---

## 4. 配置层：先确认最终打开了什么

### 4.1 mode 和 cudagraph_mode 是两层概念

`CompilationConfig` 里有两组容易混淆的配置。

第一组是 torch.compile / vLLM compile：

```text
CompilationMode.NONE
CompilationMode.STOCK_TORCH_COMPILE
CompilationMode.DYNAMO_TRACE_ONCE
CompilationMode.VLLM_COMPILE
```

第二组是 CUDA graph 模式：

```text
CUDAGraphMode.NONE
CUDAGraphMode.PIECEWISE
CUDAGraphMode.FULL
CUDAGraphMode.FULL_DECODE_ONLY
CUDAGraphMode.FULL_AND_PIECEWISE
```

它们的关系是：

```text
compile 决定底层 runnable 是 eager / torch.compile / vLLM compile；
cudagraph 决定这一轮是否 replay CUDA graph。
```

所以：

```text
cudagraph_runtime_mode = NONE
```

不等于“没有 compile”，只表示这一轮不使用 CUDA graph replay。

### 4.2 默认推荐不是强行 FULL

默认优化级别是 O2，其 `cudagraph_mode` 默认值为 `FULL_AND_PIECEWISE`，语义是：

```text
decode batch 尽量 FULL graph；
prefill / mixed prefill-decode 尽量 PIECEWISE graph；
不满足条件时退到 NONE。
```

注意：开启 breakable cudagraph 时 `compilation_config.mode` 会被置成 `NONE`，此时 piecewise 来自 breakable 路径而不是 torch.compile。

调试时不要只问：

```text
为什么不是 FULL？
```

而要问：

```text
本轮是 uniform decode 吗？
attention backend 支持 FULL 吗？
有没有 encoder input 等禁用 compiled path 的因素？
PIECEWISE 是否有编译子模块或 breakable cudagraph？
```

### 4.3 capture size 决定能命中哪些 shape

关键字段：

```text
prefill_cudagraph_capture_token_sizes
max_prefill_cudagraph_capture_tokens
decode_cudagraph_capture_request_sizes
max_decode_cudagraph_capture_requests
max_decode_cudagraph_capture_tokens
cudagraph_capture_sizes（deprecated）
max_cudagraph_capture_size（deprecated）
compile_sizes
```

规则：

```text
CUDA graph 必须按固定 shape replay；
真实 num_tokens 会被 pad 到某个已捕获的 descriptor；
没有任何 descriptor 装得下时 runtime mode = NONE。
```

`post_init_cudagraph_sizes()` 会对 capture sizes 排序，并保证最大值和 `max_cudagraph_capture_size` 一致；`_set_cudagraph_sizes()` 在用户同时给出不一致的两个值时直接报错。

### 4.4 spec decode 下 decode 档位按请求数 × query length 生成

`CudaGraphManager._init_candidates()` 用 `decode_cudagraph_capture_shapes()` 生成 decode graph：

```text
对每个 query length q，取不超过上限的请求数档位 n，捕获 n * q 个 token 的 graph。
```

adaptive verification 是例外：`varlen_decode=True` 时改用 `get_varlen_decode_cudagraph_token_sizes()` 生成按 token 计数的 decode graph，可以 replay 每个请求 1 到 `decode_query_len` 个 token 的混合 batch。

调试 spec decode 的 graph miss 时，要先确认走的是哪一套档位。

### 4.5 LoRA 会增加 graph key 维度

如果启用 LoRA，descriptor 会带上：

```text
num_active_loras
```

LoRA capture cases 由 `get_lora_capture_cases()` 生成后传给 `ModelCudaGraphManager(..., lora_capture_cases=...)`：

```text
cudagraph_specialize_lora=True  → [0] + 2 的幂次（到 max_loras）+ max_loras+1
cudagraph_specialize_lora=False → [0, max_loras+1]
LoRA 关闭                       → [0]
```

`CudaGraphManager._build_lora_dispatch_map()` 会预计算实际 active 数到已捕获 case 的映射；`_resolve_effective_loras()` 在超出最大 case 时钳到最大 case。

调试 LoRA graph miss 时要看：

```text
当前 batch active LoRA 数；
effective LoRA case；
descriptor.num_active_loras；
是否对应已有 FULL / PIECEWISE graph。
```

---

## 5. attention backend 会改写 cudagraph_mode

### 5.1 为什么配置不是最终结果

用户配置的 `cudagraph_mode` 不是最终 runtime 可用 mode。初始化 attention backend 后，`GPUModelRunner.initialize_kv_cache()` 会检查所有 attention backend 的 CUDA graph 支持度：

```text
GPUModelRunner.initialize_kv_cache()
  → init_attn_backend()
  → get_attn_cg_support()
  → CompilationConfig.resolve_cudagraph_mode_and_sizes()
  → ModelCudaGraphManager(...)
```

### 5.2 支持度取最弱 backend

`get_attn_cg_support()` 会遍历每个 attention group 的 metadata builder：

```text
builder.get_cudagraph_support(vllm_config, group.kv_cache_spec)
```

然后取最小支持度，返回 `AttentionCGSupportInfo`：

```text
min_cg_support
min_cg_attn_backend
```

这意味着：

```text
只要一个 attention group 不支持 FULL，整体 FULL 能力就可能被降级。
```

### 5.3 常见自动降级

`resolve_cudagraph_mode_and_sizes()` 里有几类降级，全部通过 warning 输出：

1. mixed batch FULL 不支持：

```text
support == NEVER → 直接 ValueError
否则 splitting_ops_contain_attention() 时 → FULL_AND_PIECEWISE
     否则 → FULL_DECODE_ONLY
```

2. decode FULL 完全不支持：

```text
mode == VLLM_COMPILE 且（attention 已 piecewise 编译或使用 inductor graph partition）
  → PIECEWISE
否则 → NONE
```

3. spec decode 的 query length 大于 1，但 backend 不支持 UNIFORM_BATCH：

```text
FULL decode → PIECEWISE 或 NONE
```

4. piecewise 捕获不可用：

```text
mode 需要 piecewise 但既无编译子模块也无 breakable cudagraph
  → without_piecewise()
```

5. Mamba cache blocks 不够时直接报错：

```text
max_num_reqs > kv_cache_config.num_blocks
```

### 5.4 调试提示

如果你配置了 `FULL`，但实际不是 FULL，优先找 warning：

```text
CUDAGraphMode.X is not supported with Y backend (support: ...); setting cudagraph_mode=...
```

以及：

```text
Cudagraph mode ... requires piecewise capture, but the loaded model provides
neither a compiled submodule nor breakable CUDA graphs. Overriding to ...
```

---

## 6. manager 层：确认合法 descriptor 有没有初始化

### 6.1 manager 是 runtime dispatch 的唯一 key 源

`CudaGraphManager` 保存三张表：

```text
_candidates      ：(num_tokens, num_active_loras) -> token keyed 候选列表
_decode_descs    ：(query_len, num_active_loras, num_ubatches) -> 按请求数索引的 decode graph
_capture_descs   ：mode -> 待捕获 descriptor 列表（按 num_tokens 降序）
```

`dispatch()` 只从这些表里找 descriptor，找不到就返回 NONE。

所以调试 graph miss 时，不要只看 wrapper 里有没有 graph，要先看 manager 是否认为这个 key 合法。

### 6.2 _init_candidates() 做什么

`_init_candidates()` 会：

```text
1. cudagraph_mode 为 NONE 时直接返回，不建表。
2. 读取 prefill token 档位与 decode 请求数档位。
3. 丢弃超过 max_num_seqs * max_model_len 的 prefill 档位并打 warning。
4. 生成 decode descriptor（按 q 与 n 组合）与 token keyed descriptor。
5. 为 FULL descriptor 生成 ubatch 孪生 descriptor（DBO）。
6. 按 mode 分组并按 num_tokens 降序排列，写入 _capture_descs。
7. 建立 decode 请求数索引表和 token 数到候选列表的映射。
```

### 6.3 capture 顺序

`CudaGraphManager.capture()` 固定按：

```text
PIECEWISE first
FULL second
```

每组内部已经按 `num_tokens` 降序排列。

这么做是为了：

```text
先 capture 大 shape，让小 graph 尽量复用大 graph 的内存池。
```

---

## 7. capture 阶段：怎么确认真的录图了

### 7.1 capture_model() 的关键日志

如果 encoder 与 decoder 都不需要 capture，会看到 warning：

```text
Skipping encoder and decoder CUDA graph capture. To enable encoder capture,
ensure `cudagraph_mm_encoder` is enabled; to enable decoder capture, ensure
`cudagraph_mode` is not `NONE`.
```

正常完成会看到：

```text
Graph capturing finished in %.0f secs, took %.2f GiB
```

这条日志回答的是：

```text
capture 总耗时多少；
capture 后图池大概占了多少显存。
```

### 7.2 capture 期间的 debug 日志与进度条

每个 descriptor 捕获前会打 debug 日志：

```text
CG Capture: mode=%s, batch_desc=%s
```

capture 进度条只在 global first rank 显示，格式是：

```text
Capturing CUDA graphs (PIECEWISE)
Capturing CUDA graphs (FULL)
```

这个字符串能直接告诉你当前 capture 的 mode。

### 7.3 warmup 和 capture 是分开的

`CudaGraphManager.capture()` 中，每个 descriptor 先通过 `create_forward_fn(desc)` 准备输入，然后：

```text
descs_to_warm() 选中的 descriptor → 先跑一次 forward_fn(CUDAGraphMode.NONE)
FULL 或 breakable PIECEWISE    → warmup 后重新 create_forward_fn，因为 eager forward 消耗了准备好的状态
最后再捕获
```

`descs_to_warm()` 的行为由 `VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME` 控制（默认 False，即全部 warmup）：

```text
True：同一 “warmup regime” 内只 warmup 最宽的那个 descriptor
```

所以：

```text
warmup 用 NONE；
真正 capture 用 FULL / PIECEWISE。
```

如果你看到 warmup 很慢，不一定是 graph capture 慢，也可能是 kernel 初始化、attention workspace 初始化、sampler warmup 等。

### 7.4 compilation_counter 能看 capture 次数

`compilation_counter` 记录：

```text
num_gpu_runner_capture_triggers
num_cudagraph_captured
```

更新点：

```text
capture_model()                   → num_gpu_runner_capture_triggers += 1
CudaGraphManager.capture()（FULL） → num_cudagraph_captured += 1
CUDAGraphWrapper 首次 capture entry → num_cudagraph_captured += 1
```

breakable cudagraph 的 wrapper 不额外累加 `num_cudagraph_captured`，所以这个计数只能当参考。

`profile_cudagraph_memory()` 会在 profiling 前后保存 / 还原这两个计数，避免 profiling 影响真实统计。

---

## 8. runtime dispatch：每轮到底走哪条路

### 8.1 execute_model() 中 dispatch 的位置

真实请求执行时，主链路是：

```text
GPUModelRunner.execute_model()
  → kv_connector.handle_preemptions()
  → update_pp_decode_requests() / finish_requests() / free_states()
  → add_requests() / update_requests()
  → gather_batch_req_state()
  → dispatch_cg_and_sync_dp()
  → prepare_inputs() / prepare_attn()
  → run_fullgraph() 或 set_forward_context() + run_pw_graph() / model()
```

runtime dispatch 发生在：

```text
dispatch_cg_and_sync_dp()
  → cudagraph_manager.dispatch()
```

### 8.2 函数输出就是调试重点

`dispatch_cg_and_sync_dp()` 返回：

```text
batch_desc: BatchExecutionDescriptor
dp_sync_state: DPSyncState | None
```

`execute_model()` 后续还会用到：

```text
num_tokens_after_padding
num_tokens_across_dp
ubatch_slices
skip_compiled
is_padding
```

运行时不打印每轮的 descriptor。要观察真实 workload 命中情况，建议打开 `cudagraph_metrics`，或在本地临时加日志打印 `batch_desc.cg_mode` 与 `batch_desc.num_tokens`。

### 8.3 dispatch 的 fallback 条件

`CudaGraphManager.dispatch()` 中，下面情况直接返回 NONE descriptor：

```text
_graphs_captured 为 False；
num_tokens == 0；
没有候选 descriptor，或所有候选都不满足 _is_compatible()。
```

`_is_compatible()` 的具体条件见第 9 章。

### 8.4 decode 优先查请求数表

`dispatch()` 的顺序是：

```text
1. 映射 active LoRA 数到 effective case；
2. uniform decode 时按 (q, effective_loras, num_ubatches) 查请求数表，
   用 cdiv(num_tokens, q) 定位，命中则排到候选首位；
3. 再取 token keyed 候选；
4. 都不命中 → NONE。
```

这解释了为什么：

```text
FULL decode graph 对 batch 形态更敏感；
token keyed graph 更容易命中。
```

---

## 9. 几个最常见的 runtime fallback 原因

### 9.1 num_tokens 超出 capture 覆盖

如果本轮 token 数大于所有已捕获 descriptor 的 `num_tokens`，`_is_compatible()` 的 `desc.num_tokens >= num_tokens` 不成立，dispatch 返回 NONE。

解决方向：

```text
- 增大 max_prefill_cudagraph_capture_tokens 或 decode 请求数上限；
- 显式给出 prefill / decode capture 档位；
- 接受大 prefill eager；
- 降低 max_num_batched_tokens 或让 decode/prefill 形态更稳定。
```

### 9.2 capture 档位太稀导致 padding 浪费或 miss

真实 token 数会 pad 到第一个装得下的 descriptor。典型现象：

```text
num_unpadded_tokens=65
num_padded_tokens=128
num_paddings=63
runtime_mode=FULL/PIECEWISE
```

这说明命中了 graph，但 padding waste 很大，吞吐可能不升反降。

### 9.3 本轮不是 uniform decode

decode graph 通常要求：

```text
所有请求 query length 相同，且等于 decode_query_len
```

这由 `gather_batch_req_state()` 计算出的 `uniform_tok_count` 与 `decode_query_len` 是否相等体现；`BatchReqState.decode_graph_eligible` 还会排除带 prefill 的 batch。

如果 batch 是 mixed prefill-decode，通常无法命中 decode graph，只能走 token keyed PIECEWISE 或 NONE。

### 9.4 profiler / dummy run 强制 eager

`is_profile=True` 时 `need_eager=True`，dispatch 直接给出 NONE descriptor。这是预期行为，不要当成 miss。

### 9.5 encoder-decoder 首轮跳过 compiled

如果 encoder-decoder 本轮有 encoder input：

```text
skip_compiled = True → need_eager = True
```

同时 `set_forward_context(..., skip_compiled=True)` 让编译 wrapper 走非编译路径。

### 9.6 DP rank 需要统一 mode / padding

data parallel 下会调用：

```text
sync_cudagraph_and_dp_padding()
```

同步后 mode 取各 rank 的最小值：

```text
synced_cg_mode = CUDAGraphMode(min(cg_mode_across_dp))
```

所以单 rank 看起来能命中，不代表 DP 整体能按本 rank 原始 shape 运行；只要一个 rank 投票 eager，全体 eager。

### 9.7 LoRA active count 不匹配

dispatch 会先把实际 active 数映射到已捕获 case，再用 `effective_loras` 做候选查找；`_is_compatible()` 还要求 `desc.num_active_loras == effective_loras`。

如果没有匹配 case，则 fallback。

### 9.8 spec decode 档位对不上

spec decode 下 decode graph 是 `n * q` 个 token：

```text
q = decode_query_len = 1 + num_speculative_tokens（再加 drafting slot）
```

如果本轮 token 数不是某个已捕获 `n * q` 形态能覆盖的请求数档位，就会 miss。adaptive verification 场景还要确认 `max_query_len` 不超过捕获时的上限。

### 9.9 ubatching 只支持 FULL

`_is_compatible()` 要求 `desc.num_ubatches == num_ubatches`。DBO 切分后的 eager step（例如 `all-reduce-overlap` 单 rank 场景）不会命中 FULL graph。

---

## 10. ForwardContext 和 wrapper 层怎么判断 replay

### 10.1 set_forward_context 是运行态传递点

非 FULL 模式在 forward 前写入：

```text
set_forward_context(
  attn_metadata,
  vllm_config,
  num_tokens=input_batch.num_tokens_after_padding,
  cudagraph_runtime_mode=batch_desc.cg_mode,
  num_tokens_across_dp=...,
  batch_descriptor=BatchDescriptor(num_tokens, num_active_loras),
  ubatch_slices=...,
  slot_mapping=slot_mappings_by_layer,
  skip_compiled=skip_compiled,
  is_padding=input_batch.is_padding,
)
```

FULL 模式不传输入 tensor，而是直接：

```text
cudagraph_manager.run_fullgraph(batch_desc)
```

真正的分支在 wrapper / compiled callable / attention backend 内部通过 `ForwardContext` 读取。

### 10.2 CUDAGraphWrapper 的三种行为

`vllm/compilation/cuda_graph.py` 的 `CUDAGraphWrapper.__call__()`：

1. 没有 forward context：

```text
直接 runnable(*args, **kwargs)
```

典型是 vision encoder 等不在普通 LM forward context 中的调用。

2. mode 不匹配或 NONE：

```text
cudagraph_runtime_mode == NONE
或 cudagraph_runtime_mode != self.runtime_mode
→ pass-through
```

3. mode 匹配：

```text
BatchDescriptor 无 entry → 创建 entry 并 capture
entry 已有 cudagraph → replay
```

### 10.3 DEBUG 模式下检查输入地址

`CUDAGraphWrapper` 初始化时：

```text
self.is_debugging_mode = logger.isEnabledFor(logging.DEBUG)
```

capture 时记录：

```text
entry.input_addresses = [x.data_ptr() for tensor args]
```

replay 时断言：

```text
new_input_addresses == entry.input_addresses
```

如果这里报错，通常说明：

```text
用于 replay 的输入 tensor 不是同一块持久 buffer；
或某个路径意外创建了新 tensor；
或 wrapper capture 的参数列表和 replay 参数列表不稳定。
```

---

## 11. cudagraph_metrics：最有用的运行时表

### 11.1 如何开启

`ObservabilityConfig` 里有：

```text
cudagraph_metrics: bool = False
```

说明：

```text
Enable CUDA graph metrics (number of padded/unpadded tokens, runtime cudagraph
dispatch modes, and their observed frequencies at every logging interval).
```

打开后，`LoggingStatLogger` 会创建 `CUDAGraphLogging`，并传入当前的 `cudagraph_mode` 与 `cudagraph_capture_sizes`。

### 11.2 每轮 stats 在哪里生成

`GPUModelRunner.execute_model()` 中：

```text
if self.observability_config.cudagraph_metrics:
    cudagraph_stats = make_cudagraph_stats(batch_desc, num_toks)
```

`make_cudagraph_stats()` 在 `cudagraph_utils.py` 中，构造：

```text
CUDAGraphStat(
    num_unpadded_tokens=num_tokens,
    num_padded_tokens=batch_desc.num_tokens,
    num_paddings=batch_desc.num_tokens - num_tokens,
    runtime_mode=str(batch_desc.cg_mode),
)
```

这个 stats 放进 `ExecuteModelState`，`sample_tokens()` 时写入 `ModelRunnerOutput.cudagraph_stats`，再进入 `SchedulerStats.cudagraph_stats`，由 logger 的 `observe()` 收集。

### 11.3 表格长什么样

`CUDAGraphLogging` 的列是：

```text
Unpadded Tokens
Padded Tokens
Num Paddings
Runtime Mode
Count
```

它会先打印配置头：

```text
**CUDAGraph Config Settings:**

- Mode: ...
- Capture sizes: ...
```

然后按相同 `CUDAGraphStat` 聚合频次，按出现次数降序输出表格。

### 11.4 如何解读

#### 情况 A：NONE 很多

```text
Runtime Mode = NONE 占比高
```

说明大部分 batch 没走 graph。优先排查：

```text
cudagraph_mode 是否被降级为 NONE；
num_tokens 是否超出所有 capture 档位；
FULL/PIECEWISE descriptor 是否不存在；
encoder input / profile / DP 协调是否禁用；
```

#### 情况 B：padding 很多

```text
Unpadded Tokens = 33
Padded Tokens   = 64
Num Paddings    = 31
Runtime Mode    = FULL
```

说明命中了 graph，但 padding waste 大。可能吞吐不升反降。

解决方向：

```text
调整 prefill / decode capture 档位；
减少过大的 bucket gap；
按实际 workload 选择 capture sizes；
观察常见 batch token 数分布。
```

#### 情况 C：FULL 很少，PIECEWISE 很多

这不一定是坏事。可能 workload 是 mixed prefill-decode，或者 attention backend 只适合 decode FULL。

要结合：

```text
num_scheduled_tokens 分布；
uniform decode 判断；
TTFT / TPOT；
```

来看。

#### 情况 D：FULL 命中但性能差

优先看：

```text
padding waste；
batch 太小导致 graph replay 收益小；
是否启用了过多 LoRA graph variants；
是否有 DP / MoE 通信瓶颈；
是否 sampler / output copy 成为瓶颈。
```

---

## 12. compile / capture / runtime 三类时间指标

### 12.1 compilation_time

`CompilationConfig` 中记录：

```text
compilation_time
encoder_compilation_time
```

更新在 `monitor_torch_compile()`：

```text
is_encoder=True  → encoder_compilation_time += 耗时
否则             → compilation_time += 耗时
```

Worker 通过 `compile_or_warm_up_model()` 返回 `CompilationTimes`（字段：`language_model`、`encoder`、`num_kv_blocks`）。

Executor 的 `compile_or_warm_up_model()` 会聚合 workers 的编译时间，取最大值写回全局 config：

```text
compilation_config.compilation_time = max(t.language_model for t in compilation_times)
compilation_config.encoder_compilation_time = max(t.encoder for t in compilation_times)
```

EngineCore 初始化日志里也会读取这两个值，输出：

```text
init engine (profile, create kv cache, warmup model) took ... s (compilation: ... s)
```

### 12.2 capture time / graph memory

`capture_model()` 记录：

```text
elapsed_time = end_time - start_time
cuda_graph_size = start_free_gpu_memory - end_free_gpu_memory
```

并打印：

```text
Graph capturing finished in %.0f secs, took %.2f GiB
```

`profile_only=True` 时跳过 `lock_workspace()`（避免把 profiling 的 workspace 锁定），耗时与显存统计仍会打印。

### 12.3 runtime mode / padding

runtime 由 `cudagraph_metrics` 记录：

```text
num_unpadded_tokens
num_padded_tokens
num_paddings
runtime_mode
```

这比单纯看吞吐更能解释“为什么没有加速”。

### 12.4 profiler annotation

`GPUWorker.annotate_profile()` 会给 profiler 加 iteration 级 annotation。

默认格式：

```text
execute_context_{num_ctx_requests}({num_ctx_tokens})_generation_{num_generation_requests}({num_generation_tokens})
```

`ProfilerConfig.detailed_trace_annotation=True` 时格式扩展为：

```text
execute_{total_scheduled_tokens}_context_{n}(sq..sk..sqsq..sqsk..)_generation_{n}(...)
```

其中 `sq` 是 query length，`sk` 是 sequence length，`sqsq` / `sqsk` 是 roofline 估算用的近似量。

如果用 torch profiler / CUDA profiler，这个 annotation 可以帮助区分 prefill 和 generation step。

---

## 13. 正确性调试：shape / metadata / padding

### 13.1 padded 和 unpadded 要分清

`execute_model()` / `prepare_inputs()` 里有两个关键值：

```text
num_tokens（真实调度 token 数）
num_tokens_after_padding = max(num_tokens, batch_desc.num_tokens)
```

如果 batch 走 FULL graph：

```text
attention metadata 也要按 padded shape 构造
```

因为 FULL graph 包含 attention。

### 13.2 slot_mapping padding 区必须是 PAD_SLOT_ID

`PAD_SLOT_ID` 定义为 -1，padding 区处理在两处：

```text
运行时：BlockTables.compute_slot_mappings(..., num_tokens_padded=...)
        超出真实 num_tokens 的部分由 kernel 填 PAD_SLOT_ID
capture：prepare_inputs_to_capture() 中 slot_mappings_buffer.fill_(PAD_SLOT_ID)
```

这防止 padding token 写入真实 KV cache。

如果怀疑 graph replay 污染 KV cache，优先查这里。

### 13.3 dummy run 会把 padding 行标出来

`InputBatch.make_dummy(..., is_padding=...)` 与 `GPUModelRunner.execute_model()` 的 dummy 分支控制 `is_padding`：

```text
capture：input_buffers.is_padding.fill_(True)
dummy run：is_padding = not is_profile（profile 时整批都当真实 token，让 MoE 真正跑满）
真实 batch：VLLM_MOE_SKIP_PADDING 开启时，前 num_tokens 行置 False、其余置 True
```

这说明 capture / profile 的 dummy graph 不应该写入真实 KV cache。

### 13.4 attention metadata capture path

`prepare_inputs_to_capture()` 支持：

```text
full_cudagraph=True  → for_capture=True
full_cudagraph=False → for_capture=False（PIECEWISE）
```

`for_capture=True` 会让 backend 调用 `build_for_cudagraph_capture()` 构造可 replay 的 metadata；`for_capture=False` 则允许 attention 在 capture 时 eager 执行。

如果 capture 失败或 replay shape 不一致，要看 backend 的 `build_for_cudagraph_capture()` 和普通 `build()` 是否构造了兼容 metadata。

### 13.5 seq_lens / query_start_loc / positions 必须同一语义

`prepare_inputs()` 会构造：

```text
query_start_loc
positions
seq_lens
num_computed_tokens
```

`prepare_attn()` / model state 的 `prepare_attn()` 会把它们放进 `CommonAttentionMetadata`。

如果出现 attention shape mismatch，通常要沿着这几项检查。

---

## 14. 输出异常和 NaN 调试

### 14.1 统计 logits 中 NaN

环境变量：

```text
VLLM_COMPUTE_NANS_IN_LOGITS=1
```

对应实现：

```text
vllm/v1/worker/gpu/sample/sampler.py 初始化时读 envs.VLLM_COMPUTE_NANS_IN_LOGITS
采样后由 async_utils 写入 ModelRunnerOutput.num_nans_in_logits（req_id -> 个数）
```

如果同时设置：

```text
VLLM_RAISE_ON_LOGIT_NANS=1
```

会在 `raise_if_nan_logits()` 中直接抛错，而不是只统计。

stats 侧会把出现 NaN 的请求标记为 corrupted，logger 在开启 `VLLM_COMPUTE_NANS_IN_LOGITS` 时输出：

```text
Corrupted: %d reqs
```

### 14.2 eager vs cudagraph 对比

如果怀疑 graph replay 导致输出异常，最直接方法是对比：

```text
cudagraph_mode=NONE
vs
cudagraph_mode=FULL_AND_PIECEWISE / FULL / PIECEWISE
```

重点比较：

```text
sampled_token_ids
logprobs
num_nans_in_logits
KV cache 后续输出是否漂移
```

如果 eager 正常、graph 异常，优先查：

```text
持久输入 buffer 地址；
padding slot_mapping / is_padding；
attention metadata capture path；
backend 是否声明了过高的 cudagraph support；
某个自定义 op 是否 cudagraph unsafe。
```

---

## 15. 日志和调试开关

### 15.1 VLLM_LOGGING_LEVEL=DEBUG

vLLM logger 由 `logger.init_logger()` 初始化。

开启 DEBUG 后常见收益：

```text
- CUDAGraphWrapper / BreakableCUDAGraphWrapper 检查 replay 输入地址；
- capture 阶段打印 CG Capture: mode=..., batch_desc=...；
- custom ops enabled / disabled 日志更详细（custom_op_log_check）；
- compile 相关 debug 日志（depyf dump 路径等）。
```

### 15.2 debug_dump_path / depyf

`CompilationConfig.debug_dump_path` 用于 dump compile debug 信息。

`VllmConfig.compile_debug_dump_path()` 会在路径后追加：

```text
rank_{tp_rank}_dp_{dp_rank}
```

`monitor_torch_compile()` 中，如果：

```text
mode == VLLM_COMPILE
且 compile_debug_dump_path() 不为空
```

会启用 depyf debug dump。

另外，`TorchCompileWithNoGuardsWrapper` 的 bytecode hook 会把 Dynamo 反编译出的 `transformed_code.py` 写到同一路径（若不存在）。

用途：

```text
查看 Dynamo / FX / graph split / Inductor pass 相关产物；
定位 graph break、guard、unexpected recompilation。
```

### 15.3 VLLM_TRACE_FUNCTION

`VLLM_TRACE_FUNCTION` 会启用 Python 函数调用 tracing。

`logger.enable_trace_function_call()` 会调用 `sys.settrace`，只记录 root_dir 下函数，并打印警告：

```text
VLLM_TRACE_FUNCTION is enabled. It will record every function executed by Python.
This will slow down the code. It is suggested to be used for debugging hang or crashes only.
```

注意它是 thread-level 的：只有调用该函数的线程会开启 tracing。

警告：

```text
它会显著拖慢运行，只适合定位 hang / crash，不适合常规性能测试。
```

### 15.4 layerwise NVTX tracing 已废弃

`ObservabilityConfig.enable_layerwise_nvtx_tracing` 的说明是：

```text
Deprecated: per-layer tracing was only implemented by the removed Model Runner V1.
This now only adds NVTX range markers around calls to the compiled model,
and it doesn't work with CUDA graphs enabled.
```

实现位于 `TorchCompileWithNoGuardsWrapper._call_with_optional_nvtx_range()`，marker 名称形如：

```text
Torch Compiled Module (input):{类名}
```

调试建议：

```text
如果要看逐层 NVTX，需要关掉 cudagraph；
否则只能拿到 compiled model 级别的 marker。
```

### 15.5 jit_monitor_verbose

`ObservabilityConfig.jit_monitor_verbose`：

```text
Log every monitored JIT compile with runtime details.
```

相关开关还有 `jit_monitor_mode`（`warn` / `error`）。

`GPUWorker._maybe_activate_jit_monitor()` 在 `kernel_config.enable_jit_warmup` 为真时才启用监控；`enforce_eager` 关闭 JIT warmup 后不会再启用。

用途：

```text
定位运行过程中是否仍在发生 Triton JIT compile；
判断慢请求是否是 JIT 冷启动而不是 cudagraph miss。
```

---

## 16. 性能定位：从 TTFT / TPOT 回到 graph 路径

### 16.1 TTFT 高

优先区分：

```text
启动阶段慢：compile / capture 慢；
首请求慢：JIT / warmup / graph 未命中 / prefill 太大；
请求排队慢：scheduler / KV cache / preemption；
```

compile / capture 相关要看：

```text
compilation_time
encoder_compilation_time
Graph capturing finished in ...
Initial profiling/warmup run took ...
```

最后一条来自 `monitor_profiling_run()`，它还会断言初始 profiling run 期间没有发生 backend 编译。

### 16.2 TPOT 高

decode 阶段 TPOT 高时优先看：

```text
runtime_mode 是否 FULL；
FULL 的 padding waste 是否过大；
是否因为 LoRA / DP / MoE 通信导致 graph 收益被吞掉；
是否 sampler / async output copy 成为瓶颈；
```

如果 decode 仍大量 `NONE`，说明 graph 没命中；如果 decode 命中 `FULL` 但 TPOT 仍高，就要看 kernel / 通信 / padding / batch size。

### 16.3 graph 命中但吞吐下降

常见原因：

```text
- padding 太多；
- capture 档位太粗；
- batch 太小，graph replay 收益不足；
- FULL graph 包含了一些本轮不划算的固定开销；
- LoRA specialized graph 太多，启动成本和显存变高；
- DP/MoE 通信瓶颈主导。
```

这时不要盲目追求 FULL，可以比较：

```text
FULL_AND_PIECEWISE
PIECEWISE
NONE
```

在相同 workload 下的 TTFT / TPOT / throughput / graph memory。

---

## 17. 常见问题对照表

| 现象 | 优先检查 | 关键位置 |
|---|---|---|
| 配了 FULL 但实际不是 FULL | attention backend 支持度、自动降级 warning | `resolve_cudagraph_mode_and_sizes` |
| 启动 capture 很久 | capture 档位、LoRA cases、encoder graphs、warmups | `capture_model` / `CudaGraphManager.capture` |
| capture OOM | graph memory、capture 档位数量、FULL 采样外推 | `profile_cudagraph_memory` |
| runtime_mode 经常 NONE | num_tokens 超覆盖、descriptor 不兼容、feature 禁用 | `CudaGraphManager.dispatch` |
| FULL 少、PIECEWISE 多 | batch 是否 uniform decode、mixed prefill-decode 是否多 | `gather_batch_req_state` |
| graph 命中但性能差 | padding waste、batch 太小、通信/采样瓶颈 | `CUDAGraphLogging` |
| replay 输出异常 | 输入地址、PAD_SLOT_ID、attention metadata capture path | `CUDAGraphWrapper` / `prepare_inputs_to_capture` |
| 第一轮不走 graph | profile / dummy run、encoder input | `dispatch_cg_and_sync_dp` |
| spec decode 下 shape 错 | decode 档位是否为 `n * q` 形态、`max_query_len` 上限 | `_init_candidates` / `_is_compatible` |
| LoRA 下 miss | `num_active_loras` 是否有 captured case | `_resolve_effective_loras` |

---

## 18. 推荐的调试流程示例

### 18.1 先确认最终配置

看最终运行配置中的：

```text
compilation_config.mode
compilation_config.backend
compilation_config.cudagraph_mode
compilation_config.prefill_cudagraph_capture_token_sizes
compilation_config.decode_cudagraph_capture_request_sizes
compilation_config.cudagraph_capture_sizes
compilation_config.max_cudagraph_capture_size
compilation_config.compile_sizes
compilation_config.splitting_ops
compilation_config.use_breakable_cudagraph
observability_config.cudagraph_metrics
```

如果最终 `cudagraph_mode=NONE`，后面不用继续查 replay。

### 18.2 再确认初始化是否降级

搜索日志：

```text
CUDAGraphMode.* is not supported
setting cudagraph_mode=...
requires piecewise capture
Overriding cudagraph_mode
Skipping encoder and decoder CUDA graph capture
Graph capturing finished
```

这一步回答：

```text
启动时到底准备了什么。
```

### 18.3 再看 runtime dispatch

打开 DEBUG 或 cudagraph metrics，看：

```text
CG Capture: mode=..., batch_desc=...
```

以及 cudagraph metrics 表。

这一步回答：

```text
真实 workload 到底命中了什么。
```

### 18.4 最后对照性能

对比：

```text
TTFT
TPOT
prompt throughput
generation throughput
GPU utilization
kernel launch 数
padding waste
runtime_mode 分布
```

如果性能问题和 graph miss 对不上，就说明瓶颈可能不在 cudagraph，而在：

```text
scheduler；
KV cache；
attention backend kernel；
MoE / DP 通信；
sampler；
output D2H copy；
multimodal encoder。
```

---

## 19. 最小心智模型

把调试链路压缩成伪代码：

```text
# 初始化阶段
compilation_config = final_config()
attn_support = get_attn_cg_support(attn_groups, vllm_config)
cudagraph_mode = resolve_cudagraph_mode_and_sizes(
    attn_support.min_cg_support,
    attn_support.min_cg_attn_backend,
    decode_query_len,
    piecewise_capture_available=has_compiled_submodule(model)
                              or is_breakable_cudagraph_enabled(cc),
)
manager = ModelCudaGraphManager(..., cudagraph_mode, ...)

# capture 阶段
for mode in (PIECEWISE, FULL):
    for desc in manager._capture_descs[mode]:      # widest first
        forward_fn = create_forward_fn(desc)
        if desc in descs_to_warm(descs, cc, max_num_reqs):
            forward_fn(CUDAGraphMode.NONE)
            forward_fn = create_forward_fn(desc)
        capture(forward_fn, mode)

# runtime 阶段
num_tokens = scheduler_output.total_num_scheduled_tokens
uniform_tok_count = gather_batch_req_state(...)
batch_desc = manager.dispatch(
    num_reqs, num_tokens, uniform_tok_count,
    num_active_loras=...,
    max_query_len=...,
)

if batch_desc.cg_mode == FULL:
    manager.run_fullgraph(batch_desc)
elif batch_desc.cg_mode == PIECEWISE:
    with set_forward_context(..., cudagraph_runtime_mode=PIECEWISE, batch_descriptor=...):
        manager.run_pw_graph(model, model_inputs)
else:
    with set_forward_context(..., cudagraph_runtime_mode=NONE, ...):
        model(**model_inputs)

# wrapper 内部
if context.mode == NONE or context.mode != wrapper.runtime_mode:
    runnable(...)
elif batch_desc not captured:
    capture(...)
else:
    cudagraph.replay()
```

---

## 20. 一句话总结

```text
compile / CUDA graph 调试的核心不是猜测“为什么慢”，而是把每一轮执行还原成明确证据：最终配置是什么、backend 是否降级、启动 capture 了哪些 descriptor、运行时 dispatch 到 FULL/PIECEWISE/NONE 哪个 mode、padding 浪费多少、wrapper 是 replay 还是 pass-through；这些证据齐了，compile overhead、graph miss、capture OOM、shape mismatch 和性能不达预期都能定位到具体层。
```
