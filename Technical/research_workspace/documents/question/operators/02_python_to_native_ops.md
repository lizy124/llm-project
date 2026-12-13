# 02. Python 层如何调用自定义算子？

源码位置：

- `vllm/_custom_ops.py`
- `vllm/_aiter_ops.py`
- `vllm/_cpu_ops.py`
- `vllm/_xpu_ops.py`
- `vllm/ir/`
- `vllm/kernels/`
- `vllm/utils/torch_utils.py`
- `vllm/model_executor/layers/`
- `vllm/model_executor/layers/attention/attention.py`
- `vllm/model_executor/layers/attention/mla_attention.py`
- `vllm/v1/attention/ops/`
- `vllm/v1/attention/backends/`
- `vllm/platforms/`
- `csrc/torch_bindings.cpp`
- `csrc/moe/torch_bindings.cpp`
- `csrc/rocm/torch_bindings.cpp`
- `csrc/core/registration.h`
- `csrc/`

这个问题关注：Python 层如何通过 wrapper、torch extension、torch.ops、IR provider、Triton 或 fallback 路径调用底层 native op，以及这些入口如何屏蔽不同平台、backend、dtype、shape 的差异。

---

## 1. 一句话回答

Python 层通常不直接操作 CUDA kernel，而是通过 **薄 wrapper + backend dispatch** 调用 native op。

可以先记成：

```text
Python model layer
  → vLLM op wrapper（vllm.ir.ops / vllm._custom_ops）
  → torch.ops / extension binding / Triton function / third-party wrapper / torch fallback
  → concrete kernel
```

在源码里最常见的 5 条路径是：

```text
1. vllm.ir.ops.*
   → 注册的 provider 实现（vllm_c / aiter / oink / native）
   → torch.ops._C / torch.ops.vllm_aiter / torch.ops.oink

2. vllm._custom_ops.*
   → torch.ops._C / torch.ops._rocm_C / torch.ops._moe_C / torch.ops._C_cache_ops

3. torch.ops.vllm.*
   → direct_register_custom_op() 注册的 Python custom op

4. Triton wrapper
   → @triton.jit kernel launch

5. Third-party wrapper
   → FlashAttention / FlashInfer / AITER / zentorch / oneDNN
```

---

## 2. 总览主链路

一个普通模型层进入 native op 的链路通常是：

```text
model_executor/layers/*
  → Python wrapper（ir.ops / _custom_ops / 直接 torch.ops）
  → platform / dtype / shape 判断
  → torch.ops namespace 或 Triton wrapper
  → csrc / Triton / third-party kernel
  → output tensor
```

以 attention 为例：

```text
Attention.forward()
  → torch.ops.vllm.unified_attention_with_output()
  → get_attention_context()
  → self.impl.forward()
  → FlashAttentionImpl / TritonAttentionImpl / FlashInferImpl / MLA impl
  → concrete attention kernel
```

关键源码：

- `vllm/model_executor/layers/attention/attention.py` 中的 `Attention.forward`
- `vllm/model_executor/layers/attention/attention.py` 中的 `unified_attention_with_output`
- `vllm/model_executor/layers/attention/attention.py` 中的 `get_attention_context`

---

## 3. `_custom_ops.py` 的职责

`_custom_ops.py` 是 vLLM Python 层最集中的 native op wrapper 文件。

源码位置：`vllm/_custom_ops.py`

它的特点是：

```text
- 大多数函数很薄，只转发到 torch.ops；
- 一部分函数会分配输出 tensor；
- 一部分函数会按平台 / dtype / env flag 选择不同实现；
- 一部分函数注册 fake impl，支持 torch.compile / fake tensor / shape 推断；
- 它屏蔽了 _C / _rocm_C / _moe_C / _C_cache_ops 的差异。
```

### 3.1 Attention / KV cache 相关 wrapper

代表函数：

```text
paged_attention_rocm()
merge_attn_states()
reshape_and_cache()
reshape_and_cache_flash()
concat_and_cache_mla()
swap_blocks()
gather_and_maybe_dequant_cache()
cp_gather_cache()
```

关键源码：

- `vllm/_custom_ops.py` 中的 `paged_attention_rocm`
- `vllm/_custom_ops.py` 中的 `merge_attn_states`
- `vllm/_custom_ops.py` 中的 `reshape_and_cache`
- `vllm/_custom_ops.py` 中的 `reshape_and_cache_flash`
- `vllm/_custom_ops.py` 中的 `concat_and_cache_mla`
- `vllm/_custom_ops.py` 中的 `swap_blocks`
- `vllm/_custom_ops.py` 中的 `gather_and_maybe_dequant_cache`
- `vllm/_custom_ops.py` 中的 `cp_gather_cache`

典型形式：

```text
_custom_ops.paged_attention_rocm(...)
  → torch.ops._rocm_C.paged_attention(...)

_custom_ops.reshape_and_cache(...)
  → torch.ops._C_cache_ops.reshape_and_cache(...)

_custom_ops.concat_and_cache_mla(...)
  → torch.ops._C_cache_ops.concat_and_cache_mla(...)
```

注意：通用的 CUDA paged attention v1 / v2 Python wrapper 已不在 `_custom_ops.py` 中；CUDA 侧 attention 统一走 backend impl 和 `torch.ops.vllm.unified_attention_with_output`。`_custom_ops.py` 里保留的是 ROCm 专用 `paged_attention_rocm`。

### 3.2 Norm / RoPE / activation 相关 wrapper

Norm / RoPE / activation 主路径已经改为通过 `vllm.ir.ops` 调用，由 provider 落到底层 op：

```text
vllm.ir.ops.rms_norm(...)
vllm.ir.ops.fused_add_rms_norm(...)
vllm.ir.ops.rotary_embedding(...)
vllm.ir.ops.gelu_and_mul_sparse(...)
```

关键源码：

- `vllm/ir/ops/layernorm.py`
- `vllm/ir/ops/rotary_embedding.py`
- `vllm/ir/ops/activation.py`
- `vllm/kernels/vllm_c.py`
- `vllm/kernels/aiter_ops.py`
- `vllm/kernels/oink_ops.py`
- `vllm/_custom_ops.py` 中的 `rms_norm`、`fused_add_rms_norm`、`rotary_embedding`、`fused_qk_norm_rope`（仍作为直接 wrapper 存在）

调用方示例：

- `vllm/model_executor/layers/layernorm.py` 中的 `RMSNorm`
- `vllm/model_executor/layers/rotary_embedding/base.py` 中的 `RotaryEmbedding.forward_native`
- `vllm/model_executor/layers/activation.py`

### 3.3 Quantization 相关 wrapper

代表函数：

```text
awq_dequantize()
awq_gemm()
gptq_gemm()
cutlass_scaled_mm()
cutlass_scaled_mm_azp()
marlin_gemm()
machete_mm()
cutlass_w4a8_mm()
scaled_fp4_quant()
scaled_fp8_quant()
scaled_int8_quant()
```

关键源码：

- `vllm/_custom_ops.py` 中的 `awq_dequantize`
- `vllm/_custom_ops.py` 中的 `awq_gemm`
- `vllm/_custom_ops.py` 中的 `gptq_gemm`
- `vllm/_custom_ops.py` 中的 `cutlass_scaled_mm`
- `vllm/_custom_ops.py` 中的 `marlin_gemm`
- `vllm/_custom_ops.py` 中的 `machete_mm`
- `vllm/_custom_ops.py` 中的 `cutlass_w4a8_mm`
- `vllm/_custom_ops.py` 中的 `scaled_fp4_quant`
- `vllm/_custom_ops.py` 中的 `scaled_fp8_quant`
- `vllm/_custom_ops.py` 中的 `scaled_int8_quant`

有些 wrapper 会带 fallback，例如 `cutlass_scaled_mm()`：

```text
如果是 ROCm 或 B 矩阵形状不满足 CUTLASS 16 对齐条件：
  → triton_scaled_mm()
否则：
  → torch.ops._C.cutlass_scaled_mm()
```

源码位置：`vllm/_custom_ops.py` 中的 `cutlass_scaled_mm`。

线性层 kernel 的选择已经抽到 `vllm/model_executor/kernels/linear/`，由 `KernelConfig.linear_backend` / `linear_backend_per_quant` 控制，wrapper 只是其中一种落地方式。

### 3.4 Fused MoE 相关 wrapper

代表函数：

```text
get_cutlass_moe_mm_data()
cutlass_moe_mm()
cutlass_fp4_moe_mm()
cutlass_mxfp4_moe_mm()
moe_align_block_size()
batched_moe_align_block_size()
moe_wna16_gemm()
topk_softmax()
grouped_topk()
moe_sum()
```

关键源码：

- `vllm/_custom_ops.py` 中的 `get_cutlass_moe_mm_data`
- `vllm/_custom_ops.py` 中的 `cutlass_moe_mm`
- `vllm/_custom_ops.py` 中的 `cutlass_fp4_moe_mm`
- `vllm/_custom_ops.py` 中的 `cutlass_mxfp4_moe_mm`
- `vllm/_custom_ops.py` 中的 `moe_align_block_size`
- `vllm/_custom_ops.py` 中的 `batched_moe_align_block_size`
- `vllm/_custom_ops.py` 中的 `moe_wna16_gemm`
- `vllm/_custom_ops.py` 中的 `topk_softmax`
- `vllm/_custom_ops.py` 中的 `grouped_topk`
- `vllm/_custom_ops.py` 中的 `moe_sum`

调用方示例：

- `vllm/model_executor/layers/fused_moe/fused_moe.py` 中的 `fused_experts`
- `vllm/model_executor/layers/fused_moe/moe_align_block_size.py`
- `vllm/model_executor/layers/fused_moe/router/`

MoE backend 由 `KernelConfig.moe_backend` 选择（`triton`、`cutlass`、`flashinfer_trtllm`、`marlin`、`aiter` 等），具体实现在 `vllm/model_executor/layers/fused_moe/experts/` 与 `modular_kernel.py` 中组织。

### 3.5 Sampling / logits 相关 wrapper

代表函数：

```text
apply_repetition_penalties()
apply_repetition_penalties_cuda()
apply_repetition_penalties_torch()
```

关键源码：

- `vllm/_custom_ops.py` 中的 `apply_repetition_penalties`
- `vllm/_custom_ops.py` 中的 `apply_repetition_penalties_cuda`
- `vllm/_custom_ops.py` 中的 `apply_repetition_penalties_torch`

它展示了最直观的 fallback 模式：

```text
if logits.is_cuda and logits.is_contiguous():
  → CUDA custom op
else:
  → torch 实现
```

源码位置：`vllm/_custom_ops.py` 中的 `apply_repetition_penalties`。

---

## 4. torch.ops namespace 是怎么来的

vLLM 的 C++ / CUDA 扩展通过 Torch Library 注册到不同 namespace。

关键源码：

- `csrc/core/registration.h`（`REGISTER_EXTENSION` 宏）
- `csrc/torch_bindings.cpp`（`STABLE_TORCH_LIBRARY_FRAGMENT` 注册 `_C`、`_C_cuda_utils`、`_C_cache_ops`、`_C_custom_ar`）
- `csrc/moe/torch_bindings.cpp`（注册 `_moe_C`，扩展名 `_moe_C_stable_libtorch`）
- `csrc/rocm/torch_bindings.cpp`（注册 `_rocm_C`）
- `csrc/attention/dcp_utils/`（DCP 相关 op 注册到 `_C`）
- `vllm/kernels/aiter_ops.py`（`Library("vllm_aiter", "FRAGMENT")`）

常见 namespace：

```text
torch.ops._C：
  CUDA / composite / stable libtorch 主 op namespace。

torch.ops._C_cuda_utils：
  CUDA 属性查询相关 op。

torch.ops._rocm_C：
  ROCm 专用 op namespace。

torch.ops._moe_C：
  MoE 相关 op namespace。

torch.ops._C_cache_ops：
  cache 操作相关 namespace。

torch.ops._C_custom_ar：
  custom all-reduce / all-gather / reduce-scatter 相关 namespace。

torch.ops.vllm：
  Python 侧 direct_register_custom_op 注册的 vLLM custom op。

torch.ops.vllm_aiter：
  通过 vllm.kernels.aiter_ops 注册的 AITER 相关 IR op。

torch.ops.oink：
  通过 oink 插件注册的 IR op（vllm.kernels.oink_ops）。
```

---

## 5. C++ / CUDA op 注册链路

一个 native op 从 csrc 暴露到 Python，通常经过：

```text
CUDA / C++ kernel implementation
  → C++ launcher / wrapper
  → STABLE_TORCH_LIBRARY_FRAGMENT / STABLE_TORCH_LIBRARY_IMPL 注册 schema 和实现
  → REGISTER_EXTENSION 导出 torch extension
  → current_platform.import_kernels()
  → Python 使用 torch.ops.<namespace>.<op>() 调用
```

例如 paged attention（ROCm 路径）：

```text
csrc/rocm/attention_kernels.cuh
  → paged attention kernel
  → csrc/rocm/attention_dispatch.cu
  → launcher
  → csrc/rocm/torch_bindings.cpp 注册 paged_attention
  → Python _custom_ops.paged_attention_rocm()
  → torch.ops._rocm_C.paged_attention()
```

关键源码：

- `csrc/rocm/attention_kernels.cuh`
- `csrc/rocm/attention_dispatch.cu`
- `csrc/rocm/torch_bindings.cpp`
- `vllm/_custom_ops.py` 中的 `paged_attention_rocm`

例如 RMSNorm：

```text
csrc/layernorm_kernels.cu
  → rms_norm_kernel
  → rms_norm launcher
  → csrc/torch_bindings.cpp 注册 rms_norm
  → Python vllm.ir.ops.rms_norm()
  → vllm/kernels/vllm_c.py 的 provider 实现
  → torch.ops._C.rms_norm()
```

关键源码：

- `csrc/layernorm_kernels.cu`
- `csrc/torch_bindings.cpp`
- `vllm/ir/ops/layernorm.py`
- `vllm/kernels/vllm_c.py`

---

## 6. `current_platform.import_kernels()` 的作用

`_custom_ops.py` 在导入时会调用：

```text
current_platform.import_kernels()
```

源码位置：`vllm/_custom_ops.py` 模块顶层。

它的作用是让当前平台加载对应 extension，使 `torch.ops._C` / `_moe_C` / `_rocm_C` / CPU ops 等 namespace 可用。

这也是为什么很多 wrapper 可以直接调用 `torch.ops._C.*`：

```text
先由 platform 完成 extension import；
然后 torch.ops namespace 中才会出现对应 op。
```

不同平台会有不同导入逻辑，例如：

```text
CUDA：import vllm._C_stable_libtorch，并尝试 import vllm._moe_C_stable_libtorch；
ROCm：导入 ROCm extension / AITER；
CPU：导入 CPU extension；
XPU：导入 XPU ops（vllm._xpu_ops）；
TPU：可能走不同路径或 fallback。
```

IR op 的 provider 模块由另一个钩子加载：

```text
current_platform.import_ir_kernels()
  → 默认实现 import vllm.kernels
  → 注册 vllm_c / aiter / oink / triton 等 provider
```

源码位置：

- `vllm/platforms/interface.py` 中的 `Platform.import_ir_kernels`
- `vllm/config/kernel.py` 中的 `IrOpPriorityConfig.set_default` / `set_priority`

---

## 7. `direct_register_custom_op()`：Python 函数注册成 torch op

除了 C++ / CUDA extension，vLLM 还会把 Python 函数注册成 `torch.ops.vllm.*`。

注册工具源码：

- `vllm/utils/torch_utils.py` 中的 `direct_register_custom_op`

关键逻辑：

```text
vllm_lib = Library("vllm", "FRAGMENT")

direct_register_custom_op(...)
  → infer_schema(op_func, mutates_args)
  → my_lib.define(op_name + schema, tags=tags)
  → my_lib.impl(op_name, op_func, dispatch_key=current_platform.dispatch_key)
  → my_lib._register_fake(op_name, fake_impl)
```

它的设计目标是：

```text
- 比 torch.library.custom_op 更低调度开销；
- 允许指定 mutates_args；
- 允许指定 target_lib / dispatch_key / tags；
- 按当前平台 dispatch_key 注册实现；
- 支持 fake_impl；
- 给 torch.compile / CUDA Graph 提供稳定 op 边界。
```

### 7.1 Attention opaque op

Attention 层会注册两个关键 custom op：

```text
unified_kv_cache_update
unified_attention_with_output
```

MLA 层另有：

```text
unified_mla_kv_cache_update
unified_mla_attention_with_output
```

关键源码：

- `vllm/model_executor/layers/attention/attention.py` 中的 `unified_kv_cache_update`
- `vllm/model_executor/layers/attention/attention.py` 中的 `unified_attention_with_output`
- `vllm/model_executor/layers/attention/mla_attention.py` 中的 `unified_mla_kv_cache_update`
- `vllm/model_executor/layers/attention/mla_attention.py` 中的 `unified_mla_attention_with_output`

调用链是：

```text
Attention.forward()
  → torch.ops.vllm.unified_kv_cache_update()        # 某些 backend 需要拆出 KV update
  → torch.ops.vllm.unified_attention_with_output()
  → get_attention_context()
  → self.impl.forward(...)
```

关键点：

```text
unified_attention_with_output 自身不是最终 kernel；
它是一个 opaque op 边界，内部再调用具体 attention impl。
```

### 7.2 为什么要注册成 opaque op

Attention 层注释解释了原因：

```text
对于 CUDA-like 和 CPU 平台，vLLM 控制 torch.compile 的方式是把 attention 注册成一个大的 opaque custom op；
其他平台则直接调用，让 torch.compile 自己处理。
```

源码位置：`vllm/model_executor/layers/attention/attention.py` 中 `Attention.__init__` 对 `current_platform.opaque_attention_op()` 的判断。

这可以减少 hot path 上的 Python / dispatcher 开销，也能让 compile / CUDA Graph 看到稳定边界。

---

## 8. fake impl / register_fake 的作用

很多 custom op 旁边会有 fake implementation。

典型源码：

- `vllm/_custom_ops.py` 中的 `_scaled_fp4_quant_fake`
- `vllm/_custom_ops.py` 中的 `_awq_gemm_fake`
- `vllm/_custom_ops.py` 中的 `_gptq_gemm_fake`
- `vllm/_custom_ops.py` 中的 `_marlin_gemm_fake`
- `vllm/model_executor/layers/attention/attention.py` 中的 `unified_kv_cache_update_fake`
- `vllm/model_executor/layers/attention/mla_attention.py` 中的 `unified_mla_kv_cache_update_fake`

它的作用是：

```text
- 在 torch.compile / fake tensor / symbolic shape 阶段返回正确 shape / dtype；
- 避免编译阶段真的执行 CUDA kernel；
- 告诉 PyTorch 哪些参数会被 mutation；
- 支持 out variant 的 buffer 管理。
```

例如 `scaled_fp4_quant` 会注册 fake impl，根据 input shape 创建 fake output 和 scale tensor（`vllm/_custom_ops.py` 中的 `_scaled_fp4_quant_fake`）。

`unified_attention_with_output` 没有单独 fake，因为它原地写入传入的 `output`，`mutates_args` 里声明了 `output` 和 `output_block_scale`。

---

## 9. wrapper 如何做 fallback

vLLM 的 Python wrapper 常见 fallback 条件包括：

```text
- 平台不是 CUDA；
- dtype 不支持；
- head_size / block_size 不满足 kernel 限制；
- tensor 非 contiguous；
- output dtype 不支持 native kernel；
- extension import 失败；
- 用户通过 env flag 强制使用 Triton 或禁用某 backend；
- ROCm / XPU / CPU 需要不同实现。
```

### 9.1 repetition penalties：CUDA / torch fallback

源码位置：`vllm/_custom_ops.py` 中的 `apply_repetition_penalties`。

逻辑：

```text
if logits.is_cuda and logits.is_contiguous():
  → torch.ops._C.apply_repetition_penalties_()
else:
  → apply_repetition_penalties_torch() 的 torch 实现
```

相关源码：

- `vllm/_custom_ops.py` 中的 `apply_repetition_penalties_torch`
- `vllm/_custom_ops.py` 中的 `apply_repetition_penalties_cuda`
- `vllm/_custom_ops.py` 中的 `apply_repetition_penalties`

### 9.2 AWQ：env flag 切换 Triton / CUDA

源码位置：`vllm/_custom_ops.py` 中的 `awq_gemm`、`awq_dequantize`。

逻辑：

```text
if envs.VLLM_USE_TRITON_AWQ:
  → awq_dequantize_triton / awq_gemm_triton
else:
  → torch.ops._C.awq_dequantize / awq_gemm
```

相关源码：

- `vllm/_custom_ops.py` 中的 `awq_dequantize`
- `vllm/_custom_ops.py` 中的 `awq_gemm`
- `vllm/model_executor/layers/quantization/awq_triton.py`

### 9.3 CUTLASS scaled mm：ROCm / shape fallback 到 Triton

源码位置：`vllm/_custom_ops.py` 中的 `cutlass_scaled_mm`。

逻辑：

```text
如果是 ROCm 或 b 矩阵不满足 CUTLASS 16 对齐：
  → triton_scaled_mm()
否则：
  → torch.ops._C.cutlass_scaled_mm()
```

相关源码：

- `vllm/_custom_ops.py` 中的 `cutlass_scaled_mm`
- `vllm/model_executor/layers/quantization/compressed_tensors/triton_scaled_mm.py` 中的 `triton_scaled_mm`

### 9.4 merge_attn_states：平台 / dtype / headdim fallback

源码位置：`vllm/v1/attention/ops/merge_attn_states.py` 中的 `merge_attn_states`。

逻辑：

```text
如果平台是 CUDA，或 ROCm 且 CDNA3+，
且 prefix dtype 是 fp32/fp16/bf16，
且 head_dim 满足 native kernel 的 pack size（fp32: 4，fp16/bf16: 8）：
  → _custom_ops.merge_attn_states()
否则如果是 CPU：
  → _merge_attn_states_torch()
否则：
  → triton_merge_attn_states.merge_attn_states()
```

相关源码：

- `vllm/v1/attention/ops/merge_attn_states.py` 中的 `merge_attn_states`、`_merge_attn_states_torch`
- `vllm/v1/attention/ops/triton_merge_attn_states.py`
- `vllm/_custom_ops.py` 中的 `merge_attn_states`

---

## 10. Triton op 的 Python 调用方式

Triton kernel 通常不是通过 `torch.ops._C` 调用，而是 Python wrapper 直接 launch。

以 Triton attention 为例：

```text
TritonAttentionImpl.forward()
  → unified_attention(...)
  → kernel_unified_attention[grid](...)
```

关键源码：

- `vllm/v1/attention/backends/triton_attn.py` 中的 `TritonAttentionImpl.forward`
- `vllm/v1/attention/ops/triton_unified_attention.py` 中的 `unified_attention`、`kernel_unified_attention`

KV cache 写入的 Triton 路径：

```text
TritonAttentionImpl.do_kv_cache_update()
  → triton_reshape_and_cache_flash_per_token_head_quant()
  或 triton_reshape_and_cache_flash()
  → reshape_and_cache_kernel_flash[grid](...)
```

关键源码：

- `vllm/v1/attention/backends/triton_attn.py` 中的 `TritonAttentionImpl.do_kv_cache_update`
- `vllm/v1/attention/ops/triton_reshape_and_cache_flash.py` 中的 `triton_reshape_and_cache_flash`、`triton_reshape_and_cache_flash_per_token_head_quant`、`reshape_and_cache_kernel_flash`

---

## 11. 第三方 kernel wrapper 的调用方式

### 11.1 FlashAttention

FlashAttention 的平台封装在 `fa_utils.py`。

关键源码：

- `vllm/v1/attention/backends/fa_utils.py` 中的 `get_flash_attn_version`
- `vllm/v1/attention/backends/fa_utils.py` 中的 `flash_attn_supports_kv_cache_dtype`
- `vllm/v1/attention/backends/fa_utils.py` 中的 `is_flash_attn_varlen_func_available`

来源按平台变化：

```text
CUDA：
  vllm.vllm_flash_attn.flash_attn_varlen_func

XPU：
  vllm_xpu_kernels.flash_attn_interface.flash_attn_varlen_func

ROCm：
  upstream flash_attn.flash_attn_varlen_func，如果安装可用
```

### 11.2 FlashInfer

FlashInfer 直接 import wrapper 类：

```text
BatchDecodeWithPagedKVCacheWrapper
BatchPrefillWithPagedKVCacheWrapper
BatchPrefillWithRaggedKVCacheWrapper
BatchPrefillWithCausalBidirectionalRangesWrapper
BatchAttentionWithAttentionSinkWrapper
```

源码位置：`vllm/v1/attention/backends/flashinfer.py` 模块顶部导入。

FlashInfer backend 会根据 page size、KV dtype、TRT-LLM attention 是否可用等条件选择内部路径。

关键源码：

- `vllm/v1/attention/backends/flashinfer.py` 中的 `FlashInferBackend`
- `vllm/v1/attention/backends/flashinfer.py` 中的 `get_supported_kernel_block_sizes`

### 11.3 AITER / ROCm

ROCm 相关路径分布在：

```text
vllm/_aiter_ops.py
vllm/kernels/aiter_ops.py
vllm/v1/attention/backends/rocm_aiter_fa.py
vllm/v1/attention/backends/rocm_aiter_unified_attn.py
vllm/v1/attention/backends/mla/rocm_aiter_mla.py
vllm/v1/attention/ops/rocm_aiter_mla_sparse.py
```

这些路径通常由 platform / backend selection 选择。

### 11.4 XPU / CPU

- `vllm/_xpu_ops.py`：XPU 专用 op（RMSNorm、RoPE、FP8 attention logits 等），通过 `direct_register_custom_op` 注册。
- `vllm/_cpu_ops.py`：CPU 专用 op（MLA decode、slot mapping、CPU sampling、CPU fused MoE 等）。

---

## 12. Python wrapper 和 platform 的关系

平台影响算子路径的方式主要有三种。

### 12.1 import kernels

`_custom_ops.py` 导入时执行：

```text
current_platform.import_kernels()
```

源码位置：`vllm/_custom_ops.py` 模块顶层。

这决定对应 torch extension 是否被加载。

### 12.2 import IR kernels

IR op provider 由平台钩子加载：

```text
current_platform.import_ir_kernels()
  → import vllm.kernels
```

源码位置：`vllm/platforms/interface.py` 中的 `Platform.import_ir_kernels`。

### 12.3 backend selection

Attention backend 选择通过 platform 实现：

```text
get_attn_backend()
  → _cached_get_attn_backend()
  → current_platform.get_attn_backend_cls(...)
  → get_valid_backends() / validate_configuration(...)
  → 返回 backend class
```

关键源码：

- `vllm/v1/attention/selector.py` 中的 `get_attn_backend`
- `vllm/v1/attention/selector.py` 中的 `_cached_get_attn_backend`
- `vllm/platforms/cuda.py` 中的 `CudaPlatform.get_attn_backend_cls`

平台会影响：

```text
- 可用 backend 列表和优先级；
- compute capability；
- dispatch_key；
- 是否 opaque attention op；
- FP8 dtype；
- 是否支持 pinned memory / CUDA Graph / custom all-reduce；
- 是否使用 ROCm / XPU / CPU 专用 op；
- IR op provider 默认优先级。
```

---

## 13. Python 到 native op 的典型源码路径

### 13.1 RMSNorm

```text
RMSNorm layer
  → vllm.ir.ops.rms_norm(x, weight, epsilon)
  → provider 实现（vllm_c）
  → torch.ops._C.rms_norm(...)
  → csrc/layernorm_kernels.cu
```

关键源码：

- `vllm/model_executor/layers/layernorm.py` 中的 `RMSNorm`
- `vllm/ir/ops/layernorm.py` 中的 `rms_norm`
- `vllm/kernels/vllm_c.py` 中的 `rms_norm`
- `csrc/layernorm_kernels.cu`
- `csrc/torch_bindings.cpp`

### 13.2 RoPE

```text
RotaryEmbedding.forward_native()
  → vllm.ir.ops.rotary_embedding(...)
  → provider 实现
  → torch.ops._C.rotary_embedding(...)
```

CUDA 且启用 FlashInfer RoPE 时：

```text
RotaryEmbedding.forward_cuda()
  → torch.ops.vllm.flashinfer_rotary_embedding(...)
```

关键源码：

- `vllm/model_executor/layers/rotary_embedding/base.py` 中的 `RotaryEmbedding.forward_native`、`forward_cuda`
- `vllm/ir/ops/rotary_embedding.py`
- `vllm/kernels/vllm_c.py` 中的 `rotary_embedding`
- `vllm/_custom_ops.py` 中的 `rotary_embedding`、`rotary_embedding_out`

### 13.3 Attention opaque op

```text
Attention.forward()
  → torch.ops.vllm.unified_attention_with_output(...)
  → unified_attention_with_output()
  → self.impl.forward(...)
  → backend-specific kernel
```

关键源码：

- `vllm/model_executor/layers/attention/attention.py` 中的 `Attention.forward`
- `vllm/model_executor/layers/attention/attention.py` 中的 `unified_attention_with_output`
- `vllm/model_executor/layers/attention/attention.py` 中的 `get_attention_context`

### 13.4 Triton attention

```text
TritonAttentionImpl.forward()
  → unified_attention()
  → kernel_unified_attention[grid](...)
```

关键源码：

- `vllm/v1/attention/backends/triton_attn.py` 中的 `TritonAttentionImpl.forward`
- `vllm/v1/attention/ops/triton_unified_attention.py` 中的 `unified_attention`、`kernel_unified_attention`

### 13.5 Quantized GEMM

```text
quantized linear method
  → vllm/model_executor/kernels/linear/ 中的 kernel 选择
  → ops.cutlass_scaled_mm() / ops.gptq_gemm() / ops.awq_gemm()
  → torch.ops._C.* 或 Triton fallback
```

关键源码：

- `vllm/model_executor/kernels/linear/`
- `vllm/_custom_ops.py` 中的 `awq_gemm`
- `vllm/_custom_ops.py` 中的 `gptq_gemm`
- `vllm/_custom_ops.py` 中的 `cutlass_scaled_mm`
- `vllm/model_executor/layers/quantization/`

### 13.6 MoE grouped GEMM

```text
fused_experts()
  → torch.ops.vllm.fused_experts()
  → fused_experts_op()
  → dispatch_fused_moe_kernel()
  → _moe_C / _C grouped GEMM kernels
```

关键源码：

- `vllm/model_executor/layers/fused_moe/fused_moe.py` 中的 `fused_experts`、`fused_experts_op`、`dispatch_fused_moe_kernel`
- `vllm/_custom_ops.py` 中的 `cutlass_moe_mm`
- `vllm/_custom_ops.py` 中的 `get_cutlass_moe_mm_data`

---

## 14. 如何确认实际调用路径

定位某个 op 实际走哪条路径时，按这个顺序查：

```text
1. 从 layer.forward() 找调用入口；
2. 如果调用 ir.ops.xxx，去看 vllm/ir/ops 和 vllm/kernels 的 provider 实现；
3. 如果调用 ops.xxx，去 _custom_ops.py 看 wrapper；
4. 如果调用 torch.ops.vllm.xxx，找 direct_register_custom_op 注册点；
5. 如果是 attention，先看 get_attn_backend() 选了哪个 backend；
6. 看 wrapper 是否有 platform / dtype / shape / env fallback；
7. 再看 csrc torch_bindings 或 Triton wrapper；
8. 最后看 CUDA / Triton kernel。
```

常见判断点：

```text
- current_platform.is_cuda() / is_rocm() / is_xpu() / is_cpu()
- envs.VLLM_USE_TRITON_AWQ
- attention_config.backend
- kv_cache_dtype
- head_size / block_size
- tensor.is_cuda / is_contiguous
- output dtype
- compute capability
- KernelConfig.linear_backend / moe_backend
- KernelConfig.ir_op_priority
```

---

## 15. 一句话总结

Python 层调用 native op 的核心不是“直接调 CUDA kernel”，而是通过 `vllm.ir.ops`、`_custom_ops.py`、`torch.ops.vllm`、backend impl、Triton wrapper 和第三方 wrapper 组成一层分发面；这层负责整理参数、选择实现、处理 fallback、支持 compile / CUDA Graph，并最终把模型层计算落到具体 kernel 上。

最核心链路是：

```text
model layer
  → Python wrapper（ir.ops / _custom_ops）
  → torch.ops / Triton / third-party wrapper
  → native kernel
  → output tensor
```
