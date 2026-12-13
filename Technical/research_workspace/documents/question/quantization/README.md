# Quantization 文档目录

本目录用于梳理 vLLM 中量化相关机制。

量化不是单一功能点，而是横跨：

```text
用户配置 / quantization_config
  → QuantizationConfig 与 online shorthand
  → model config / load config
  → model registry / layer 创建
  → weight loader
  → quantized linear / MoE / attention / KV cache
  → kernel backend
  → runtime forward
  → 精度、显存、吞吐和兼容性
```

它要回答的核心问题是：

```text
vLLM 如何根据配置识别量化方式，
如何加载量化权重，
如何把普通 layer 替换成量化 layer，
如何选择对应 kernel，
以及量化如何影响 attention、KV cache、MoE、LoRA、并行和输出精度。
```

---

## 阅读顺序建议

```text
quantization_overview.md
  → 01_quantization_role.md
  → 02_quantization_config.md
  → 03_weight_loading_and_param_mapping.md
  → 04_quantized_linear_layers.md
  → 05_weight_only_quantization.md
  → 06_activation_and_dynamic_quantization.md
  → 07_kv_cache_quantization.md
  → 08_attention_backend_interaction.md
  → 09_moe_quantization.md
  → 10_lora_and_quantization.md
  → 11_parallelism_and_quantization.md
  → 12_accuracy_performance_tradeoffs.md
  → 13_limitations_and_debugging.md
```

如果只想先抓主线，可以先读：

```text
quantization_overview.md
  → 02_quantization_config.md
  → 03_weight_loading_and_param_mapping.md
  → 04_quantized_linear_layers.md
  → 07_kv_cache_quantization.md
  → 08_attention_backend_interaction.md
```

---

## 文档列表

```text
quantization_overview.md：
  总览主文档，建立 vLLM 量化机制的全局图。

01_quantization_role.md：
  量化在推理栈中的位置，以及它和显存、带宽、算力的关系。

02_quantization_config.md：
  quantization / quantization_config 如何解析，QuantizationMethods 与 online shorthand 如何生效。

03_weight_loading_and_param_mapping.md：
  checkpoint 权重命名、weight mapper、qweight / scales / zero point 如何加载。

04_quantized_linear_layers.md：
  普通 Linear 如何替换成量化 Linear，quant_method.apply() 如何执行。

05_weight_only_quantization.md：
  AWQ / GPTQ / WNA16 等 weight-only 路径和 kernel 选择。

06_activation_and_dynamic_quantization.md：
  FP8 / INT8 的 activation scheme、dynamic scale 和 online quantization。

07_kv_cache_quantization.md：
  KV cache dtype、page size、per-token-head scale 和 attention backend 交互。

08_attention_backend_interaction.md：
  量化 KV cache 如何影响 attention backend 选择与校验。

09_moe_quantization.md：
  MoE expert 权重、routing、fused MoE kernel 与量化 fallback。

10_lora_and_quantization.md：
  LoRA 与量化权重的组合方式、参数映射和限制。

11_parallelism_and_quantization.md：
  TP / PP / EP / DCP 下量化权重的切分、对齐和通信影响。

12_accuracy_performance_tradeoffs.md：
  量化在显存、吞吐、延迟、精度和数值稳定性之间的取舍模型。

13_limitations_and_debugging.md：
  量化限制来自哪几层，错误如何分类，kernel 为什么 fallback，以及逐层调试路径。
```

---

## 相关代码与测试

```text
vllm/config/quantization.py：
  quantization_config、online shorthand、QuantSpec 的解析入口。

vllm/model_executor/layers/quantization/：
  QuantizationConfig 及 AWQ / GPTQ / FP8 / MXFP4 / online 等实现。

vllm/model_executor/kernels/linear/：
  量化 linear kernel 的注册、选择与 --linear-backend 过滤。

vllm/config/cache.py：
  KV cache dtype、skip layers 和 page size 相关配置。

vllm/v1/kv_cache_interface.py：
  KV cache spec、page size 和量化模式。

vllm/model_executor/warmup/：
  attention / kernel / JIT 等 warmup 入口。

tests/quantization/：
  量化配置、kernel、online quantization 和 KV cache 的相关测试。
```

---

## 文档定位

```text
quantization_overview.md：
  总览主文档，建立 vLLM 量化机制的全局图。

01-13：
  按问题拆开的专题文档，逐篇对应源码细节和调试入口。
```
