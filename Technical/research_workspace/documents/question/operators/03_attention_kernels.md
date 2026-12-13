# 03. Attention 算子如何支撑 prefill / decode？

源码位置：

- `vllm/model_executor/layers/attention/attention.py`
- `vllm/model_executor/layers/attention/mla_attention.py`
- `vllm/v1/attention/backend.py`
- `vllm/v1/attention/selector.py`
- `vllm/v1/attention/backends/registry.py`
- `vllm/v1/attention/backends/flash_attn.py`
- `vllm/v1/attention/backends/triton_attn.py`
- `vllm/v1/attention/backends/flashinfer.py`
- `vllm/v1/attention/backends/mla/`
- `vllm/v1/attention/ops/`
- `vllm/_custom_ops.py`
- `csrc/attention/`
- `csrc/rocm/`

这个问题关注：PagedAttention、FlashAttention、FlashInfer、FlashMLA、Triton attention 等 attention kernel 如何被选择、如何消费 metadata、如何支撑 prefill / decode / mixed batch / cascade / sliding window / MLA 等路径。

---

## 1. 一句话回答

Attention kernel 是 vLLM 推理性能最核心的算子族，负责在不同 batch 状态下高效读取 KV cache 并完成 attention 计算。

最小链路是：

```text
ModelRunner 构造 attention metadata
  → Attention layer forward
  → selected attention backend
  → KV cache update
  → prefill / decode / mixed kernel
  → attention output
```

更完整一点：

```text
SchedulerOutput
  → GPUModelRunner.prepare_inputs()
  → GPUModelRunner.prepare_attn()
  → model attention layer
  → Attention.forward()
  → torch.ops.vllm.unified_attention_with_output()
  → AttentionImpl.forward()
  → FlashAttention / FlashInfer / Triton / ROCm / MLA kernel
```

---

## 2. Attention layer 是统一入口

标准 attention 层入口是 `Attention`；MLA 模型入口是 `MLAAttention`。

源码位置：

- `vllm/model_executor/layers/attention/attention.py` 中的 `Attention`
- `vllm/model_executor/layers/attention/mla_attention.py` 中的 `MLAAttention`

`Attention` 的类注释说明了三件事：

```text
1. 把输入 key / value 存入 KV cache；
2. 执行 multi-head / multi-query / grouped-query attention；
3. 返回 output tensor。
```

关键初始化逻辑在 `Attention.__init__` 中，初始化阶段会确定：

```text
- num_heads / num_kv_heads / head_size / head_size_v / scale；
- sliding_window；
- kv_cache_dtype；
- 是否需要 KV cache quantization；
- 是否需要 per-head quant scales；
- 是否使用 mm_prefix；
- attention backend；
- backend impl；
- 是否把 attention 包成 opaque torch custom op；
- 是否预量化 query（query_quant）；
- 当前 layer 在 static_forward_context 中的注册。
```

一句话：

```text
Attention layer 是模型结构层入口，backend impl 才是真正决定 kernel 路径的执行对象。
```

---

## 3. Attention backend 如何选择

选择入口：`get_attn_backend()`。

源码位置：`vllm/v1/attention/selector.py` 中的 `get_attn_backend`。

主链路：

```text
Attention.__init__()
  → get_attn_backend(head_size, dtype, kv_cache_dtype, ...)
  → AttentionSelectorConfig(...)
  → _cached_get_attn_backend(...)
  → current_platform.get_attn_backend_cls(...)
  → get_valid_backends(...) 内逐个 backend 调 validate_configuration(...)
  → resolve_obj_by_qualname(attention_cls)
  → backend class
```

关键源码：

- `vllm/model_executor/layers/attention/attention.py` 中的 `Attention.__init__`
- `vllm/v1/attention/selector.py` 中的 `AttentionSelectorConfig`
- `vllm/v1/attention/selector.py` 中的 `get_attn_backend`
- `vllm/v1/attention/selector.py` 中的 `_cached_get_attn_backend`
- `vllm/v1/attention/backends/registry.py` 中的 `AttentionBackendEnum`
- `vllm/platforms/cuda.py` 中的 `CudaPlatform.get_attn_backend_cls`、`get_valid_backends`、`_get_backend_priorities`

`AttentionSelectorConfig` 包含：

```text
- head_size；
- dtype；
- kv_cache_dtype；
- block_size；
- use_mla；
- has_sink；
- use_sparse；
- use_mm_prefix；
- use_per_head_quant_scales；
- attn_type；
- has_sliding_window；
- use_non_causal；
- use_batch_invariant；
- use_kv_connector；
- use_pcp；
- use_adaptive_verification；
- use_dcp；
- use_rswa；
- use_hisparse。
```

源码位置：`vllm/v1/attention/selector.py` 中的 `AttentionSelectorConfig`。

---

## 4. backend registry 管理哪些实现

Attention backend 枚举在 `registry.py`。

源码位置：`vllm/v1/attention/backends/registry.py` 中的 `AttentionBackendEnum`。

主要 backend 包括：

```text
- FLASH_ATTN
- FLASH_ATTN_DIFFKV
- TRITON_ATTN
- TRITON_ATTN_DIFFKV
- TRITON_FLASH_ATTN
- ROCM_ATTN
- ROCM_SEGMENTED_ATTN
- ROCM_RDNA_ATTN
- ROCM_AITER_FA
- ROCM_AITER_UNIFIED_ATTN
- ROCM_AITER_MLA
- ROCM_AITER_TRITON_MLA
- ROCM_AITER_MLA_SPARSE
- ROCM_OCTAVE
- FLASHINFER
- FLASHINFER_TS
- TRITON_FLASHINFER
- FLASHINFER_MLA
- TOKENSPEED_MLA
- FLASHINFER_MLA_SPARSE
- TRITON_MLA
- CUTLASS_MLA
- FLASHMLA
- FLASHMLA_SPARSE
- FLASH_ATTN_MLA
- FLASH_ATTN_MLA_SPARSE
- FLEX_ATTENTION
- HPC_ATTN
- CPU_ATTN
- CPU_MLA
- AMX_MLA
- TURBOQUANT
- ULTRAQUANT
- NO_ATTENTION
- CUSTOM
```

同文件还有 mamba 类 backend 枚举 `MambaAttentionBackendEnum`（`SHORT_CONV`、`LINEAR`、`GDN_ATTN` 等）。

registry 还支持覆盖和自定义：

```text
register_backend(AttentionBackendEnum.FLASH_ATTN)
register_backend(AttentionBackendEnum.CUSTOM, "my.module.MyBackend")
```

源码位置：`vllm/v1/attention/backends/registry.py` 中的 `register_backend`。

---

## 5. backend 抽象定义了什么

`AttentionBackend` 是 backend 抽象基类。

源码位置：`vllm/v1/attention/backend.py` 中的 `AttentionBackend`。

它的核心接口包括：

```text
get_name()
get_impl_cls()
get_builder_cls()
get_supported_kernel_block_sizes()
```

并提供 KV cache spec 定制入口：

```text
customize_spec(spec)
```

关键源码：

- `vllm/v1/attention/backend.py` 中的 `AttentionBackend.get_name`
- `vllm/v1/attention/backend.py` 中的 `AttentionBackend.get_impl_cls`
- `vllm/v1/attention/backend.py` 中的 `AttentionBackend.get_builder_cls`
- `vllm/v1/attention/backend.py` 中的 `AttentionBackend.get_supported_kernel_block_sizes`
- `vllm/v1/attention/backend.py` 中的 `AttentionBackend.customize_spec`

同时它提供一组能力检查：

```text
supports_head_size()
supports_head_size_v()
supports_dtype()
supports_kv_cache_dtype()
supports_block_size()
is_mla()
supports_sink()
supports_alibi_sqrt()
supports_mm_prefix()
is_sparse()
supports_per_head_quant_scales()
supports_sliding_window()
supports_rswa()
supports_non_causal()
supports_batch_invariance()
supports_kv_connector()
supports_hisparse()
supports_pcp()
supports_dcp()
supports_non_causal_dcp()
supports_attn_type()
supports_compute_capability()
supports_combination()
validate_configuration()
supported_kv_cache_layouts()
```

关键源码：

- `vllm/v1/attention/backend.py` 中的 `AttentionBackend.validate_configuration`
- `vllm/v1/attention/backend.py` 中的 `AttentionBackend.supports_*` 系列方法
- `vllm/v1/attention/backend.py` 中的 `AttentionBackend.supported_kv_cache_layouts`

一句话：

```text
AttentionBackend 不是 kernel 本身，而是“这个 backend 能不能用于当前配置”的能力描述和 impl / metadata builder 工厂。
```

KV cache 的物理形状不再由 backend 统一声明一个 shape 方法决定，而是由 `vllm/v1/kv_cache_interface.py` 中的 `AttentionSpec` / `KVCacheSpec` 描述，backend 通过 `customize_spec()` 做必要调整。

---

## 6. CUDA 平台如何选择 backend

CUDA 平台选择逻辑在 `CudaPlatform.get_attn_backend_cls()`。

源码位置：`vllm/platforms/cuda.py` 中的 `CudaPlatform.get_attn_backend_cls`。

主流程：

```text
如果用户显式指定 selected_backend：
  → 只校验这个 backend；
  → 不合法则报错；
  → 合法则使用。

否则：
  → _get_backend_priorities() 根据 MLA / compute capability / kv_cache_dtype / head_size 等给出候选顺序；
  → 对每个 backend 执行 validate_configuration()；
  → 收集 invalid_reasons；
  → 选择优先级最高的 valid backend；
  → 如果 block_size 排除了高优先级 backend，打印 warning；
  → 返回 backend class path。
```

关键源码：

- `vllm/platforms/cuda.py` 中的 `CudaPlatform.get_valid_backends`
- `vllm/platforms/cuda.py` 中的 `CudaPlatform.get_attn_backend_cls`
- `vllm/platforms/cuda.py` 中的 `_get_backend_priorities`
- `vllm/v1/attention/backends/registry.py` 中的 `AttentionBackendEnum`

需要特别注意：

```text
用户显式设置 --attention-backend 时，vLLM 不会静默 fallback；
如果这个 backend 对当前配置无效，会直接报错。
```

而自动选择时，vLLM 会从候选里选最高优先级可用 backend。

---

## 7. metadata 如何进入 attention kernel

Attention kernel 不只吃 Q/K/V，还需要 batch / cache metadata。

公共 metadata 结构：`CommonAttentionMetadata`。

源码位置：`vllm/v1/attention/backend.py` 中的 `CommonAttentionMetadata`。

核心字段：

```text
query_start_loc / query_start_loc_cpu：
  每个 request 在 query tensor 中的起始位置。

seq_lens：
  每个 request 当前总序列长度。

num_reqs：
  batch 中 request 数。

num_actual_tokens：
  当前 batch 实际 token 数。

max_query_len：
  batch 中最大 query 长度。

max_seq_len：
  batch 中最大上下文长度。

block_table_tensor：
  request 到 KV cache block 的映射。

slot_mapping：
  当前 token 写入 KV cache 的物理 slot 映射。

causal：
  是否因果 attention，可以是全局 bool 或 per-seq tensor。

encoder_seq_lens / dcp_local_seq_lens：
  encoder / DCP 相关序列长度。

positions：
  当前 token 位置。

is_prefilling：
  request 是否仍在 prefill 阶段。

mm_req_doc_ranges：
  multimodal PrefixLM 双向 attention 范围。

rswa_prefix_lens：
  RSWA 前缀长度。
```

关键源码：

- `vllm/v1/attention/backend.py` 中的 `CommonAttentionMetadata`
- `vllm/model_executor/layers/attention/attention.py` 中的 `get_attention_context`

每个 backend 还有自己的 metadata builder。

抽象类：`AttentionMetadataBuilder`。

源码位置：`vllm/v1/attention/backend.py` 中的 `AttentionMetadataBuilder`。

它负责：

```text
- 接收 CommonAttentionMetadata；
- 转换成 backend-specific metadata；
- 判断 CUDA Graph 支持级别；
- 需要时 reorder batch；
- 需要时 update block table；
- 需要时更新 drafting metadata；
- 为 capture 构造特殊 metadata。
```

关键源码：

- `vllm/v1/attention/backend.py` 中的 `AttentionMetadataBuilder.build`
- `vllm/v1/attention/backend.py` 中的 `AttentionMetadataBuilder.build_for_cudagraph_capture`
- `vllm/v1/attention/backend.py` 中的 `AttentionMetadataBuilder.get_cudagraph_support`
- `vllm/v1/attention/backend.py` 中的 `AttentionMetadataBuilder.update_block_table`

---

## 8. Attention.forward 如何连接 opaque op 和 backend impl

`Attention.forward()` 是 runtime 执行入口。

源码位置：`vllm/model_executor/layers/attention/attention.py` 中的 `Attention.forward`。

关键步骤：

```text
1. 确定 output_dtype；
2. 如果 backend 支持 query quant input 且当前是 FP8 / NVFP4 KV cache，可能先量化 query；
3. 分配 output tensor；
4. 把 query / key / value view 成 [tokens, heads, head_dim]；
5. 如果 backend 的 forward 不包含 KV cache update，则先调用 unified_kv_cache_update；
6. 调用 unified_attention_with_output；
7. 返回 output.view(-1, hidden_size)。
```

关键源码：

- `vllm/model_executor/layers/attention/attention.py` 中的 `Attention.forward`
- `vllm/model_executor/layers/attention/attention.py` 中的 `_init_kv_cache_quant`

注意这里有两种调用模式：

```text
use_direct_call == True：
  直接调用 Python 函数 unified_attention_with_output()。

use_direct_call == False：
  调用 torch.ops.vllm.unified_attention_with_output()。
```

`use_direct_call` 的决定：

```text
self.use_direct_call = not current_platform.opaque_attention_op()
```

源码位置：`vllm/model_executor/layers/attention/attention.py` 中的 `Attention.__init__`。

---

## 9. unified_attention_with_output 做了什么

`unified_attention_with_output()` 是 attention opaque op 的 Python 实现。

源码位置：`vllm/model_executor/layers/attention/attention.py` 中的 `unified_attention_with_output`。

它做的事情很少但很关键：

```text
1. 从 forward context 中按 layer_name 取出 attention metadata；
2. 取出对应 Attention layer；
3. 取出绑定到该 layer 的 KV cache；
4. 调用 self.impl.forward(..., output=output)。
```

关键源码：

- `vllm/model_executor/layers/attention/attention.py` 中的 `get_attention_context`
- `vllm/model_executor/layers/attention/attention.py` 中的 `unified_attention_with_output`
- `vllm/model_executor/layers/attention/attention.py` 中的 `direct_register_custom_op` 调用点

也就是说：

```text
torch.ops.vllm.unified_attention_with_output 不是最终 attention kernel；
它是 compile / graph 友好的统一入口，真正执行由 backend impl.forward() 完成。
```

MLA 层有自己的一对 opaque op：`unified_mla_kv_cache_update` 和 `unified_mla_attention_with_output`，位于 `vllm/model_executor/layers/attention/mla_attention.py`。

---

## 10. KV cache update 和 attention forward 为什么可能分开

`AttentionBackend.forward_includes_kv_cache_update` 表示 backend 的 forward 是否自己包含 KV cache 更新。

源码位置：`vllm/v1/attention/backend.py` 中的 `AttentionBackend.forward_includes_kv_cache_update`。

例如 FlashAttention backend：

```text
forward_includes_kv_cache_update = False
```

源码位置：`vllm/v1/attention/backends/flash_attn.py` 中的 `FlashAttentionBackend`。

Triton backend 也是：

```text
forward_includes_kv_cache_update = False
```

源码位置：`vllm/v1/attention/backends/triton_attn.py` 中的 `TritonAttentionBackend`。

当 backend 不在 forward 内更新 KV cache 时，Attention.forward 会先调用：

```text
unified_kv_cache_update(key, value, layer_name)
```

`unified_kv_cache_update()` 内部会调用 backend impl 的：

```text
do_kv_cache_update(...)
```

源码位置：`vllm/model_executor/layers/attention/attention.py` 中的 `unified_kv_cache_update`。

这一步返回一个 dummy tensor，用作数据依赖，保证 torch.compile 保留 KV cache update 和 attention forward 的顺序。

另外 `supports_kv_cache_update_bypass` 允许模型在 fused QK-norm/RoPE kernel 已写好 KV cache 后，attention forward 传 `key=None`。

---

## 11. KV cache 写入路径

### 11.1 PagedAttention cache writer

PagedAttention 的写入入口：

```text
PagedAttention.write_to_paged_cache()
  → ops.reshape_and_cache(...)
```

源码位置：`vllm/v1/attention/ops/paged_attn.py` 中的 `PagedAttention.write_to_paged_cache`。

`paged_attn.py` 会按平台选择 ops：CUDA-like 用 `vllm._custom_ops`，XPU 用 `vllm._xpu_ops.xpu_ops`。

这个路径把当前 step 的 key / value 根据 `slot_mapping` 写入物理 KV cache。

关键输入：

```text
- key
- value
- key_cache
- value_cache
- slot_mapping
- kv_cache_dtype
- k_scale
- v_scale
- interleaved_v
```

### 11.2 TritonAttention KV cache update

Triton backend 的 cache update：

```text
TritonAttentionImpl.do_kv_cache_update()
  → triton_reshape_and_cache_flash_per_token_head_quant()
  或 triton_reshape_and_cache_flash()
```

关键源码：

- `vllm/v1/attention/backends/triton_attn.py` 中的 `TritonAttentionImpl.do_kv_cache_update`
- `vllm/v1/attention/ops/triton_reshape_and_cache_flash.py` 中的 `triton_reshape_and_cache_flash`
- `vllm/v1/attention/ops/triton_reshape_and_cache_flash.py` 中的 `triton_reshape_and_cache_flash_per_token_head_quant`
- `vllm/v1/attention/ops/triton_reshape_and_cache_flash.py` 中的 `reshape_and_cache_kernel_flash`

它支持：

```text
- 普通 KV cache；
- FP8 KV cache；
- per-token-head quant scales（int4 / int8 / fp8）；
- stride-aware cache writer；
- encoder attention 跳过 cache 写入。
```

### 11.3 MLA KV cache update

MLA impl 的 KV cache update 不写 K/V 两个 cache，而是 concat MLA 的 compressed KV 表示。

调用：

```text
ops.concat_and_cache_mla(
  kv_c,
  k_pe,
  kv_cache,
  slot_mapping,
  kv_cache_dtype,
  scale,
)
```

关键源码：

- `vllm/v1/attention/backend.py` 中的 `MLAAttentionImpl.do_kv_cache_update`
- `vllm/_custom_ops.py` 中的 `concat_and_cache_mla`
- `csrc/torch_bindings.cpp` 中 `_C_cache_ops` 的 `concat_and_cache_mla`

---

## 12. FlashAttention backend

FlashAttention backend 源码：`vllm/v1/attention/backends/flash_attn.py` 中的 `FlashAttentionBackend`。

它声明：

```text
- supported_dtypes: fp16 / bf16；
- supported_kv_cache_dtypes: auto / float16 / bfloat16 / fp8 / fp8_e4m3；
- kernel block size：默认 MultipleOf(16)；SM90 + FA4 + FP8 KV + head_size 512 时为 64；XPU 默认 MultipleOf(64)；
- 支持 sliding window / RSWA；
- 支持 batch invariance；
- 支持 non-causal；
- 支持 decoder / encoder / encoder_only / encoder_decoder；
- FA3 及以上支持 per-head quant scales；
- forward_includes_kv_cache_update = False；
- supports_kv_cache_update_bypass = True。
```

关键源码：

- `vllm/v1/attention/backends/flash_attn.py` 中的 `FlashAttentionBackend.supported_dtypes`
- `vllm/v1/attention/backends/flash_attn.py` 中的 `FlashAttentionBackend.supported_kv_cache_dtypes`
- `vllm/v1/attention/backends/flash_attn.py` 中的 `FlashAttentionBackend.get_supported_kernel_block_sizes`
- `vllm/v1/attention/backends/flash_attn.py` 中的 `FlashAttentionBackend.supports_attn_type`
- `vllm/v1/attention/backends/flash_attn.py` 中的 `FlashAttentionBackend.supports_per_head_quant_scales`

FlashAttention metadata：

源码位置：`vllm/v1/attention/backends/flash_attn.py` 中的 `FlashAttentionMetadata`。

核心字段：

```text
- num_actual_tokens
- max_query_len
- query_start_loc
- max_seq_len
- seq_lens
- block_table
- slot_mapping
- max_dcp_context_kv_len
- dcp_context_kv_lens
- num_decode_reqs / num_prefill_reqs / num_decode_tokens / num_prefill_tokens
- scheduler_metadata
- max_num_splits
- causal
- mm_prefix_query_range_tensor
- rswa_prefix_lens / rswa_window / rswa_window_tensor
```

FlashAttention 的 FA 版本选择在 `fa_utils.py`：

```text
CUDA：根据 compute capability 优先选择 FA3 / FA4 / FA2；
XPU：返回 FA2；
ROCm：返回 None，使用 upstream flash_attn 或 AITER 路径；
attention_config.flash_attn_version 可以 override；
ALiBi / sinks / head_size / batch invariance 会触发降级。
```

关键源码：

- `vllm/v1/attention/backends/fa_utils.py` 中的 `get_flash_attn_version`
- `vllm/v1/attention/backends/fa_utils.py` 中的 `is_fa_version_supported`
- `vllm/v1/attention/backends/fa_utils.py` 中的 `flash_attn_supports_sinks`
- `vllm/v1/attention/backends/fa_utils.py` 中的 `flash_attn_supports_kv_cache_dtype`

---

## 13. TritonAttention backend

Triton backend 源码：`vllm/v1/attention/backends/triton_attn.py` 中的 `TritonAttentionBackend`。

它声明：

```text
- 支持 fp16 / bf16 / fp32；
- 支持 auto / float16 / bfloat16 / fp8 / fp8_e4m3 / fp8_e5m2，
  以及 int4_per_token_head / int8_per_token_head / fp8_per_token_head；
- kernel block size 为 MultipleOf(16)，block_size 需为 16 的倍数；
- 支持 non-causal；
- 支持 batch invariance；
- 支持 mm_prefix；
- 支持 sinks；
- 支持 sliding window / RSWA；
- 支持所有 attention type；
- forward_includes_kv_cache_update = False；
- CUDA Graph support 为 ALWAYS。
```

关键源码：

- `vllm/v1/attention/backends/triton_attn.py` 中的 `TritonAttentionBackend.supported_dtypes`
- `vllm/v1/attention/backends/triton_attn.py` 中的 `TritonAttentionBackend.supported_kv_cache_dtypes`
- `vllm/v1/attention/backends/triton_attn.py` 中的 `TritonAttentionBackend.get_supported_kernel_block_sizes`
- `vllm/v1/attention/backends/triton_attn.py` 中的 `TritonAttentionMetadataBuilder._cudagraph_support`

Triton metadata：

源码位置：`vllm/v1/attention/backends/triton_attn.py` 中的 `TritonAttentionMetadata`。

核心字段包括：

```text
- num_actual_tokens
- max_query_len
- query_start_loc
- max_seq_len
- seq_lens
- block_table
- seq_threshold_3D
- num_par_softmax_segments
- softmax_segm_output / softmax_segm_max / softmax_segm_expsum
- causal
- scheduler_metadata
- mm_prefix_range / mm_prefix_range_tensor
- rswa_prefix_lens / rswa_window
```

TritonAttentionImpl.forward 主链路：

```text
TritonAttentionImpl.forward()
  → 处理 profiling run
  → encoder attention 特殊路径
  → 根据 kv_cache_dtype 拆 key_cache / value_cache / scale cache
  → 取 query_start_loc / seq_lens / block_table
  → 调用 unified_attention(...)
  → kernel_unified_attention[grid](...)
```

关键源码：

- `vllm/v1/attention/backends/triton_attn.py` 中的 `TritonAttentionImpl.forward`
- `vllm/v1/attention/backends/triton_attn.py` 中的 `TritonAttentionImpl._pth_key_value_caches`
- `vllm/v1/attention/ops/triton_unified_attention.py` 中的 `unified_attention`
- `vllm/v1/attention/ops/triton_unified_attention.py` 中的 `kernel_unified_attention`

Triton attention 的 `kernel_unified_attention` 支持：

```text
- paged KV cache；
- query_start_loc；
- block_tables；
- seq_lens；
- ALiBi / ALiBi sqrt；
- softcap；
- sinks；
- sliding window / RSWA；
- causal / per-seq causal；
- multimodal PrefixLM ranges；
- FP8 / per-token-head KV quantization；
- 2D / 3D kernel 模式；
- tensor descriptor 路径。
```

关键源码：`vllm/v1/attention/ops/triton_unified_attention.py` 中的 `kernel_unified_attention`。

---

## 14. FlashInfer backend

FlashInfer backend 源码：`vllm/v1/attention/backends/flashinfer.py` 中的 `FlashInferBackend`。

它直接使用 FlashInfer wrapper：

```text
BatchDecodeWithPagedKVCacheWrapper
BatchPrefillWithPagedKVCacheWrapper
BatchPrefillWithRaggedKVCacheWrapper
BatchPrefillWithCausalBidirectionalRangesWrapper
BatchAttentionWithAttentionSinkWrapper
```

源码位置：`vllm/v1/attention/backends/flashinfer.py` 模块顶部导入。

支持的 KV cache dtype 包括：

```text
- auto
- float16
- bfloat16
- fp8
- fp8_e4m3
- fp8_e5m2
- nvfp4
- nvfp4_4over6
```

源码位置：`vllm/v1/attention/backends/flashinfer.py` 中的 `FlashInferBackend.supported_kv_cache_dtypes`。

block size 支持逻辑更动态：

```text
默认返回 [16, 32, 64]；
当 GQA/MQA、SM100 family、trtllm attention 可用、head_size 为 64/128/256 且未启用 native mm-prefix 时，
额外支持 [128, 256, 512, 1024]。
```

关键源码：

- `vllm/v1/attention/backends/flashinfer.py` 中的 `FlashInferBackend.get_supported_kernel_block_sizes`
- `vllm/v1/attention/backends/flashinfer.py` 中的 `FlashInferBackend.get_supported_kernel_block_sizes_for_layers`

FlashInfer 还包含一些辅助逻辑，例如用 `nvfp4_quantize_append_paged_kv_cache_with_slot_mapping` 处理 NVFP4 KV cache。

---

## 15. PagedAttention 是什么

PagedAttention 的核心不是单个函数，而是一套“用 block table 访问 paged KV cache”的 attention 组织方式。

在 Python 侧的简单包装：

- `vllm/v1/attention/ops/paged_attn.py` 中的 `PagedAttention`

它提供两个基础动作：

```text
split_kv_cache()
  → 把 KV cache tensor 拆成 key_cache / value_cache 视图。

write_to_paged_cache()
  → 调用 ops.reshape_and_cache() 按 slot_mapping 写入 cache。
```

关键源码：

- `vllm/v1/attention/ops/paged_attn.py` 中的 `PagedAttention.split_kv_cache`
- `vllm/v1/attention/ops/paged_attn.py` 中的 `PagedAttention.write_to_paged_cache`

需要区分两条执行路径：

```text
CUDA：attention 统一走 backend impl + torch.ops.vllm.unified_attention_with_output；
      _custom_ops.py 中不再提供 paged_attention_v1 / paged_attention_v2 的通用 Python wrapper。

ROCm：保留 paged attention 路径，_custom_ops.paged_attention_rocm()
      → torch.ops._rocm_C.paged_attention()；
      kernel 位于 csrc/rocm/attention_kernels.cuh、csrc/rocm/attention_dispatch.cu。
```

最小输入关系（ROCm paged attention）：

```text
query
key_cache / value_cache
block_tables
seq_lens
block_size
max_seq_len
scale
k_scale / v_scale
```

PagedAttention 的关键价值是：

```text
request 的逻辑上下文不需要连续存储，kernel 通过 block_table 找到物理 KV cache block。
```

---

## 16. prefill / decode / mixed batch 的差异

### 16.1 prefill

prefill 的特点：

```text
- query_len 通常大于 1；
- 可能是第一次处理 prompt，也可能是 chunked prefill 的一段；
- K/V 新 token 多；
- attention 需要处理 query 内部的新 token 以及已有 context；
- 更适合 varlen flash attention 或 prefill kernel。
```

相关 metadata：

```text
query_start_loc
max_query_len
seq_lens
block_table
slot_mapping
is_prefilling
```

### 16.2 decode

decode 的特点：

```text
- query_len 通常等于 1；
- 每个 request 只追加一个或少量 token；
- 大量读取已有 KV cache；
- 性能瓶颈通常是 memory bandwidth / paged KV access；
- 更适合 paged decode kernel。
```

### 16.3 mixed batch

vLLM V1 中经常出现 decode + prefill 混合 batch。

backend utils 提供 split 逻辑：

- `vllm/v1/attention/backends/utils.py` 中的 `split_decodes_and_prefills`
- `vllm/v1/attention/backends/utils.py` 中的 `split_decodes_prefills_and_extends`

`split_decodes_and_prefills()` 假设 batch 被排成：

```text
decode → short_extend → long_extend → prefill
```

返回：

```text
num_decodes
num_prefills
num_decode_tokens
num_prefill_tokens
```

源码位置：`vllm/v1/attention/backends/utils.py` 中的 `split_decodes_and_prefills`。

batch 的前置重排由各 backend 的 metadata builder 通过 `reorder_batch_threshold` / `_init_reorder_batch_threshold` 控制，不再是独立的 Python 侧公共函数。

---

## 17. cascade attention 和 merge_attn_states

Cascade attention 会把 attention 拆成 prefix 和 suffix 两部分，再合并结果。

合并入口：

- `vllm/v1/attention/ops/merge_attn_states.py` 中的 `merge_attn_states`
- `vllm/_custom_ops.py` 中的 `merge_attn_states`
- `vllm/v1/attention/ops/triton_merge_attn_states.py`

`merge_attn_states()` 做的是：

```text
用 log-sum-exp rescaling 把 prefix_output 和 suffix_output 合并成最终 output，
并对没有 prefix context 的 token 直接复制 suffix_output。
```

fallback 逻辑：

```text
CUDA，或 ROCm CDNA3+，
且 dtype 是 fp32/fp16/bf16，
且 head_dim 满足 native kernel pack size：
  → custom CUDA merge_attn_states
CPU：
  → _merge_attn_states_torch
否则：
  → Triton merge_attn_states
```

关键源码：

- `vllm/v1/attention/ops/merge_attn_states.py` 中的 `merge_attn_states`
- `vllm/v1/attention/ops/merge_attn_states.py` 中的 `_merge_attn_states_torch`
- `vllm/v1/attention/ops/triton_merge_attn_states.py`
- `vllm/_custom_ops.py` 中的 `merge_attn_states`

FlashAttention metadata 中有 cascade / prefix 相关字段：

- `vllm/v1/attention/backends/flash_attn.py` 中的 `FlashAttentionMetadata`
- `scheduler_metadata`、`max_num_splits`、`mm_prefix_query_range_tensor`

Triton metadata 中通过 `scheduler_metadata`、`mm_prefix_range_tensor`、`rswa_*` 字段支撑类似行为。

---

## 18. sliding window / local attention 如何影响 kernel

`Attention.__init__()` 会从 per-layer 或 cache config 中得到 sliding window：

```text
per_layer_sliding_window 优先；
否则使用 cache_config.sliding_window；
否则 None。
```

源码位置：`vllm/model_executor/layers/attention/attention.py` 中的 `Attention.__init__`。

Triton backend 会把 sliding window 转成 `(left, right)`：

```text
None：(-1, -1)
encoder / encoder_only：(sliding_window - 1, sliding_window - 1)
decoder：(sliding_window - 1, 0)
```

源码位置：`vllm/v1/attention/backends/triton_attn.py` 中的 `TritonAttentionImpl.__init__`。

FlashAttention 和 Triton 都会在 metadata / kernel 参数中带入 sliding window 或 window_size。

Triton forward 传参：

- `vllm/v1/attention/backends/triton_attn.py` 中的 `TritonAttentionImpl.forward` 的 `window_size=self.sliding_window`

Triton kernel 参数：

- `vllm/v1/attention/ops/triton_unified_attention.py` 中的 `unified_attention`、`kernel_unified_attention`

---

## 19. KV cache dtype / quantization 如何影响 attention

KV cache dtype 从 `CacheConfig.cache_dtype` 来，进入 Attention 初始化后会影响：

```text
- backend selection；
- kv_cache_torch_dtype；
- KV cache spec / layout；
- 是否创建 q/k/v/prob scale；
- 是否启用 per-head quant scales；
- 是否预量化 query；
- cache writer 如何写入；
- attention kernel 如何 dequant。
```

关键源码：

- `vllm/model_executor/layers/attention/attention.py` 中的 `Attention.__init__`
- `vllm/model_executor/layers/attention/attention.py` 中的 `_init_kv_cache_quant`
- `vllm/v1/kv_cache_interface.py` 中的 `AttentionSpec`

Triton backend 中，per-token-head KV quant 会从 cache 中切出 scale 区域：

- `vllm/v1/attention/backends/triton_attn.py` 中的 `TritonAttentionImpl._ensure_scale_caches`
- `vllm/v1/attention/backends/triton_attn.py` 中的 `TritonAttentionImpl._pth_key_value_caches`
- `vllm/v1/attention/backends/triton_attn.py` 中的 `TritonAttentionBackend.customize_spec`

FlashInfer 支持更多 KV cache dtype，包括 FP8、NVFP4 和 `nvfp4_4over6`：

- `vllm/v1/attention/backends/flashinfer.py` 中的 `FlashInferBackend.supported_kv_cache_dtypes`

---

## 20. MLA / sparse MLA 路径

MLA 路径和标准 Attention 不完全一样，因为它的 KV cache、prefill、decode 形态不同。

相关抽象：

- `vllm/model_executor/layers/attention/mla_attention.py` 中的 `MLAAttention`
- `vllm/model_executor/layers/attention/mla_attention.py` 中的 `MLACommonBackend`
- `vllm/v1/attention/backend.py` 中的 `MLAAttentionImpl`

`MLAAttentionImpl` 定义：

```text
forward_mha()
  MHA-style prefill forward pass。

forward_mqa()
  MQA-style decode forward pass。

do_kv_cache_update()
  concat compressed KV 表示到 MLA KV cache。
```

关键源码：

- `vllm/v1/attention/backend.py` 中的 `MLAAttentionImpl.forward_mha`
- `vllm/v1/attention/backend.py` 中的 `MLAAttentionImpl.forward_mqa`
- `vllm/v1/attention/backend.py` 中的 `MLAAttentionImpl.do_kv_cache_update`
- `vllm/model_executor/layers/attention/mla_attention.py` 中的 `MLAAttention`

MLA backend 分布：

```text
vllm/v1/attention/backends/mla/flashmla.py
vllm/v1/attention/backends/mla/flashinfer_mla.py
vllm/v1/attention/backends/mla/triton_mla.py
vllm/v1/attention/backends/mla/cutlass_mla.py
vllm/v1/attention/backends/mla/flashattn_mla.py
vllm/v1/attention/backends/mla/aiter_triton_mla.py
vllm/v1/attention/backends/mla/rocm_aiter_mla.py
vllm/v1/attention/backends/mla/tokenspeed_mla.py
vllm/v1/attention/backends/mla/cpu_mla.py
vllm/v1/attention/backends/mla/amx_mla.py
vllm/v1/attention/backends/mla/*_sparse.py
```

一句话：

```text
标准 Attention 通常是 Q/K/V + paged KV cache；MLA 是 Q + compressed KV + rope 部分的专用 cache 和专用 prefill/decode backend。
```

---

## 21. CUDA Graph 对 attention kernel 的约束

attention backend 会声明 CUDA Graph 支持级别。

枚举：`AttentionCGSupport`。

源码位置：`vllm/v1/attention/backend.py` 中的 `AttentionCGSupport`。

级别包括：

```text
ALWAYS：
  总是支持，包括 mixed prefill-decode。

UNIFORM_BATCH：
  batch 内 query length 一致时支持（可用于 spec decode）。

UNIFORM_SINGLE_TOKEN_DECODE：
  只支持 query_len == 1 decode。

NEVER：
  不支持。
```

`AttentionMetadataBuilder` 默认 `_cudagraph_support = AttentionCGSupport.NEVER`，通过 `get_cudagraph_support()` 暴露。

关键源码：

- `vllm/v1/attention/backend.py` 中的 `AttentionCGSupport`
- `vllm/v1/attention/backend.py` 中的 `AttentionMetadataBuilder.get_cudagraph_support`
- `vllm/v1/attention/backends/flash_attn.py` 中的 `FlashAttentionMetadataBuilder.get_cudagraph_support`
- `vllm/v1/attention/backends/triton_attn.py` 中的 `TritonAttentionMetadataBuilder._cudagraph_support`

TritonAttention builder 声明为 ALWAYS：

- `vllm/v1/attention/backends/triton_attn.py` 中的 `TritonAttentionMetadataBuilder._cudagraph_support`

Triton builder 还会为了 CUDA Graph 调整 `seq_threshold_3D` 和 softmax segment workspace：

- `vllm/v1/attention/backends/triton_attn.py` 中的 `TritonAttentionMetadataBuilder.build`
- `vllm/v1/attention/backends/triton_attn.py` 中的 `TritonAttentionMetadataBuilder.build_for_cudagraph_capture`

---

## 22. Attention backend 的最小对照

```text
FlashAttention：
  适合高性能 varlen attention；依赖 vllm_flash_attn / flash_attn；
  对 compute capability、FA version、head_size、block_size 有明确限制；
  常用于 prefill / mixed 场景。

TritonAttention：
  vLLM 自有 Triton attention；支持更多 fallback 和特殊 dtype；
  通过 unified_attention kernel 支撑 paged KV；
  对 CUDA Graph 支持强，便于作为稳定通用路径。

FlashInfer：
  使用 FlashInfer paged decode / prefill wrapper；
  支持 FP8 / NVFP4 等 KV cache dtype；
  page size 和 TRT-LLM attention 条件会影响路径。

ROCm / AITER：
  AMD 平台专用优化路径；
  可能使用 AITER flash attention、unified attention 或 ROCm paged attention。

MLA / FlashMLA / CUTLASS_MLA / Triton_MLA：
  服务 DeepSeek 类 MLA 结构；
  prefill / decode、compressed KV、sparse MLA 都有专门路径。

CPU_ATTN / CPU_MLA / AMX_MLA：
  CPU fallback / CPU 平台路径。
```

---

## 23. 如何读 attention kernel 源码

推荐阅读顺序：

```text
1. Attention.__init__()
   看 backend 如何选择，KV cache dtype 如何确定。

2. Attention.forward()
   看 Q/K/V reshape、query quant、KV cache update、opaque op 调用。

3. v1/attention/backend.py
   看 backend / metadata / impl 抽象。

4. v1/attention/selector.py + platforms/cuda.py
   看 backend selection 和 invalid reasons。

5. 具体 backend：flash_attn.py / triton_attn.py / flashinfer.py / mla/*
   看 metadata builder 和 impl.forward。

6. v1/attention/ops/*
   看 Triton wrapper、merge、paged cache writer。

7. csrc/attention/ 和 csrc/rocm/
   看 native merge_attn_states / paged attention kernel。
```

---

## 24. 常见问题定位

### 24.1 为什么没有走预期 backend？

先看：

```text
- 是否显式设置 attention_config.backend / --attention-backend；
- get_attn_backend() 的 AttentionSelectorConfig；
- platform.get_attn_backend_cls() 的 invalid_reasons；
- head_size / dtype / kv_cache_dtype / block_size；
- compute capability；
- use_mla / use_sparse / has_sink / use_mm_prefix；
- batch invariance / non-causal / KV connector / RSWA / DCP / PCP。
```

关键源码：

- `vllm/v1/attention/selector.py` 中的 `get_attn_backend`
- `vllm/platforms/cuda.py` 中的 `CudaPlatform.get_valid_backends`
- `vllm/platforms/cuda.py` 中的 `CudaPlatform.get_attn_backend_cls`

### 24.2 为什么手动 block_size 影响性能？

CUDA selection 中有专门 warning：如果用户指定 `--block-size` 导致高优先级 backend 因 `block_size not supported` 被排除，会警告使用较低优先级 backend。

源码位置：`vllm/platforms/cuda.py` 中的 `CudaPlatform.get_attn_backend_cls`。

### 24.3 为什么 attention 和 KV cache update 分开？

看：

```text
backend.forward_includes_kv_cache_update
Attention.forward()
unified_kv_cache_update()
impl.do_kv_cache_update()
```

关键源码：

- `vllm/v1/attention/backend.py` 中的 `AttentionBackend.forward_includes_kv_cache_update`
- `vllm/model_executor/layers/attention/attention.py` 中的 `Attention.forward`
- `vllm/model_executor/layers/attention/attention.py` 中的 `unified_kv_cache_update`

### 24.4 为什么 merge_attn_states 走 Triton？

看 output / prefix dtype、平台（CUDA / ROCm CDNA3+ / CPU）和 head_dim 是否满足 native CUDA kernel 条件。

关键源码：

- `vllm/v1/attention/ops/merge_attn_states.py` 中的 `merge_attn_states`
- `vllm/v1/attention/ops/merge_attn_states.py` 中的 `supported_platform`
- `vllm/v1/attention/ops/merge_attn_states.py` 中的 `supported_headdim`

### 24.5 为什么 CUDA Graph capture 失败或慢？

看：

```text
- backend 的 AttentionCGSupport；
- builder.build_for_cudagraph_capture()；
- batch 是否 mixed prefill/decode；
- query_len 是否 uniform；
- workspace 是否提前分配；
- attention 是否被 opaque custom op 包住。
```

关键源码：

- `vllm/v1/attention/backend.py` 中的 `AttentionCGSupport`
- `vllm/model_executor/layers/attention/attention.py` 中的 `Attention.__init__`
- `vllm/v1/attention/backends/triton_attn.py` 中的 `TritonAttentionMetadataBuilder.build_for_cudagraph_capture`

---

## 25. 一句话总结

Attention 算子的核心不是单个 kernel，而是一条从 `Attention.forward()` 到 backend selection、metadata builder、KV cache update、prefill/decode kernel、cascade merge、CUDA Graph 支持的完整执行链。

最核心主线是：

```text
ModelRunner attention metadata
  → Attention.forward()
  → get_attn_backend()
  → backend impl.forward()
  → KV cache writer + prefill/decode kernel
  → output tensor
```
