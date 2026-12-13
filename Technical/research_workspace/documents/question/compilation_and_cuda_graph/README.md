# Compilation and CUDA Graph 文档目录

本目录用于梳理 vLLM V1 中 torch.compile、CUDA graph capture / replay、cudagraph batch、padding、shape 固定化和运行时选择逻辑。

编译和 CUDA graph 不是单一优化开关，而是横跨：

```text
配置
  → model load / warmup
  → compile wrapper
  → cudagraph capture
  → fixed shape / padding
  → attention metadata capture path
  → ModelRunner runtime mode
  → graph replay or eager fallback
  → profile / debug / stats
```

它要回答的核心问题是：

```text
vLLM 如何把动态 batch 的推理请求，
尽量映射到可编译、可 capture、可 replay 的固定形态，
同时在不满足条件时安全 fallback 到 eager 路径。
```

---

## 文件清单（本目录共 13 个文件）

```text
README.md
  本文件：目录说明与专题导览。

compilation_and_cuda_graph_overview.md
  总览主文档：从配置、capture、dispatch 到 fallback 的全局梳理。

01_compilation_cuda_graph_role.md
  compilation 与 CUDA graph 各自解决什么问题、边界在哪里。

02_compile_config_and_runtime_modes.md
  CompilationConfig、CompilationMode、CUDAGraphMode 与 capture sizes。

03_warmup_and_capture_lifecycle.md
  worker warmup / compile / capture 的生命周期与入口。

04_batch_padding_and_shape_stability.md
  动态 batch 如何通过 padding / shape bucket 变成可 replay 形态。

05_cudagraph_dispatch_flow.md
  ModelRunner 每轮如何选择 eager / compiled / cudagraph replay。

06_attention_metadata_capture.md
  capture 与 replay 时 attention metadata 的特殊构造路径。

07_model_forward_compile_wrapper.md
  model forward 如何被 compile wrapper / graph wrapper 包装。

08_sampler_and_output_interaction.md
  sampler / output 是否进入 graph，forward graph 的边界在哪。

09_parallelism_and_cudagraph.md
  TP / PP / DP / DBO / MoE 等并行对 compilation / cudagraph 的影响。

10_limitations_and_fallbacks.md
  哪些配置、形态和能力限制会导致 fallback 或禁用 cudagraph。

11_debugging_and_metrics.md
  compile overhead、graph miss、shape mismatch、padding waste 的调试与指标。
```

---

## 阅读顺序建议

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

如果只想先抓主线，可以先读：

```text
compilation_and_cuda_graph_overview.md
  → 02_compile_config_and_runtime_modes.md
  → 03_warmup_and_capture_lifecycle.md
  → 04_batch_padding_and_shape_stability.md
  → 05_cudagraph_dispatch_flow.md
```

---

## 专题导览

```text
想搞清“配置最终变成了什么”
  → 02_compile_config_and_runtime_modes.md

想搞清“启动阶段到底编译 / 捕获了什么”
  → 03_warmup_and_capture_lifecycle.md
  → 11_debugging_and_metrics.md

想搞清“固定 shape 是怎么来的”
  → 04_batch_padding_and_shape_stability.md
  → 06_attention_metadata_capture.md

想搞清“每轮为什么走了 eager”
  → 05_cudagraph_dispatch_flow.md
  → 10_limitations_and_fallbacks.md

想搞清“多卡 / MoE 场景的差异”
  → 09_parallelism_and_cudagraph.md

想定位线上性能问题
  → 11_debugging_and_metrics.md
```

---

## 文档定位

```text
compilation_and_cuda_graph_overview.md：
  总览主文档，建立 vLLM 编译和 CUDA graph 机制的全局图。

01-11：
  按问题拆开的专题文档，逐篇给出源码细节与判定标准。
```

每篇的源码位置清单都按当前代码仓的真实文件给出，正文只引用当前存在的类名 / 函数名 / 配置字段；配置项与运行时 mode 的语义以 `vllm/config/compilation.py` 和 `vllm/v1/worker/gpu/cudagraph_utils.py` 为准。
