# LoRA and Adapters 文档目录

本目录用于梳理 vLLM 中 LoRA / adapter 相关机制。

LoRA 不是单纯的权重加载功能，而是横跨：

```text
用户请求
  → LoRARequest
  → Engine / Scheduler
  → Executor / Worker
  → ModelRunner active LoRA state
  → LoRA manager / adapter cache
  → LoRA layer / punica wrapper
  → model forward
  → output
```

它要回答的核心问题是：

```text
vLLM 如何加载多个 LoRA adapter，
如何在请求级别选择 LoRA，
如何在 batch 内混合不同 LoRA，
如何在 Worker / ModelRunner 中激活和切换 LoRA，
以及 LoRA 如何与量化、并行、CUDA graph、spec decode、多模态和生命周期控制交互。
```

---

## 阅读顺序建议

```text
lora_and_adapters_overview.md
  → 01_lora_role.md
  → 02_lora_request_and_engine_flow.md
  → 03_lora_manager_and_cache.md
  → 04_worker_model_runner_lora_state.md
  → 05_lora_layer_injection.md
  → 06_batch_mixed_lora_execution.md
  → 07_lora_loading_and_weight_mapping.md
  → 08_lora_and_quantization.md
  → 09_lora_and_parallelism.md
  → 10_lora_lifecycle_and_control.md
  → 11_lora_limitations_and_debugging.md
```

如果只想先抓主线，可以先读：

```text
lora_and_adapters_overview.md
  → 02_lora_request_and_engine_flow.md
  → 04_worker_model_runner_lora_state.md
  → 05_lora_layer_injection.md
  → 06_batch_mixed_lora_execution.md
```

---

## 文档列表

```text
lora_and_adapters_overview.md：
  总览主文档，建立 LoRA 在 vLLM 中从请求到 forward 的全局图。

01_lora_role.md：
  LoRA / adapter 在 vLLM 中处于哪一层，和 base model 权重的关系。

02_lora_request_and_engine_flow.md：
  LoRARequest 如何从 API / Engine 进入 Scheduler 和 Worker。

03_lora_manager_and_cache.md：
  LoRA manager 如何加载、缓存、pin、卸载 adapter。

04_worker_model_runner_lora_state.md：
  Worker / ModelRunner 如何维护当前 batch 的 active LoRA 状态。

05_lora_layer_injection.md：
  LoRA layer 如何注入 Linear / Embedding / LM head / MoE。

06_batch_mixed_lora_execution.md：
  同一 batch 中多个 LoRA 请求如何混合执行。

07_lora_loading_and_weight_mapping.md：
  LoRA 权重如何加载、命名映射和切分。

08_lora_and_quantization.md：
  LoRA 如何与量化 base model 共存。

09_lora_and_parallelism.md：
  LoRA 如何与 TP / PP / DP / EP / 多模态并行交互。

10_lora_lifecycle_and_control.md：
  add_lora / remove_lora / pin_lora / list_loras 如何从 Engine 走到 Worker，
  以及 registered cache、active slot、LRU 与 pin 的边界。

11_lora_limitations_and_debugging.md：
  LoRA 限制来自哪几层、典型报错位置，以及逐层调试路径。
```

---

## 相关代码

```text
vllm/config/lora.py：
  LoRAConfig 字段、rank / 容量校验和并行 / 后端组合约束。

vllm/lora/request.py：
  LoRARequest 与 _TensorLoRARequest。

vllm/lora/worker_manager.py：
  WorkerLoRAManager 与 LRUCacheWorkerLoRAManager。

vllm/lora/model_manager.py：
  LoRAModelManager 与 LRUCacheLoRAModelManager，负责注册、激活和 slot 管理。

vllm/lora/lora_model.py：
  LoRAModel、MoEEPLoadSpec 和 checkpoint 加载。

vllm/lora/peft_helper.py：
  adapter_config.json 解析与合法性校验。

vllm/lora/utils.py：
  模块发现、target_modules 过滤、权重名解析和 packed module 映射。

vllm/lora/layers/：
  BaseLayerWithLoRA 及各 Linear / Embedding / MoE wrapper。

vllm/lora/punica_wrapper/：
  按 LoRAMapping 在 forward 中应用 LoRA delta。

vllm/v1/engine/：
  LLMEngine / AsyncLLM / EngineCoreClient / EngineCore 的控制接口。

vllm/v1/core/sched/scheduler.py：
  max_loras 约束与请求跳过逻辑。

vllm/v1/executor/abstract.py：
  通过 collective_rpc 把 LoRA 控制请求广播到所有 worker。

vllm/v1/worker/lora_model_runner_mixin.py：
  ModelRunner 侧 LoRA 入口、dummy LoRA 和 active LoRA 设置。

vllm/v1/worker/gpu/lora_utils.py：
  LoraState 与 CUDA graph 的 active LoRA 计数。

vllm/v1/worker/gpu/mm/lora.py：
  multimodal tower / connector LoRA mapping。

vllm/v1/worker/gpu/model_runner.py：
  GPUModelRunner 中的 LoRA 初始化、执行和 warmup。

vllm/v1/worker/gpu_worker.py：
  GPUWorker 的 LoRA 转发与 warmup 清理。
```

---

## 文档定位

```text
lora_and_adapters_overview.md：
  总览主文档，建立 LoRA 在 vLLM 中从请求到 forward 的全局图。

01-11：
  按问题拆开的专题文档，逐篇对应源码细节和调试入口。
```
