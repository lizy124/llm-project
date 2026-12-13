# 07. RMSNorm、activation、RoPE 等基础算子在哪里用？

源码位置：

- `vllm/model_executor/custom_op.py`
- `vllm/model_executor/layers/layernorm.py`
- `vllm/model_executor/layers/activation.py`
- `vllm/model_executor/layers/rotary_embedding/`
- `vllm/model_executor/layers/fused_moe/activation.py`
- `vllm/model_executor/determinism/batch_invariant.py`
- `vllm/ir/`（`vllm/ir/ops/layernorm.py`、`rotary_embedding.py`、`activation.py`）
- `vllm/kernels/`（`vllm_c.py`、`oink_ops.py`、`aiter_ops.py`、`triton/activation.py`）
- `vllm/config/kernel.py`
- `vllm/model_executor/models/llama.py`
- `vllm/model_executor/models/qwen2_vl.py`
- `vllm/model_executor/models/qwen2_5_vl.py`
- `vllm/model_executor/models/qwen3_vl.py`
- `vllm/_custom_ops.py`
- `csrc/`

本问题关注：RMSNorm、LayerNorm、SiluAndMul、GeluAndMul、SwiGLU 变体、RoPE、M-RoPE 等基础算子，如何嵌入 Transformer block 的 attention / MLP 主链路；它们如何通过 `CustomOp` 与 `vllm.ir` 分发到 CUDA/HIP/XPU/CPU/native backend；以及这些算子和 residual、dtype、positions、CUDA Graph、torch.compile、多模态位置编码之间的边界。

---

## 1. 一句话回答

RMSNorm、activation、RoPE 这些基础算子位于模型 layer 内部，是 attention 和 MLP 两条主干前后的高频张量变换：

```text
Transformer block
  → input RMSNorm / fused add RMSNorm
  → qkv projection
  → RoPE / M-RoPE 修改 q/k
  → attention
  → post-attention RMSNorm
  → gate_up projection
  → fused activation: SiluAndMul / GeluAndMul / SwiGLU variant
  → down projection
  → residual / next block
```

在 vLLM 里，它们一般不是由 ModelRunner 直接调用，而是模型结构文件里实例化成 `CustomOp` module；forward 时先由 `CustomOp` 按平台选出 `forward_*` 方法，方法内部再调用 `vllm.ir` 里注册的算子（`ir.ops.rms_norm`、`ir.ops.rotary_embedding` 等），由 IR op 按 provider 优先级挑出具体 kernel 实现。

所以可以把基础算子的主链路概括为：

```text
model architecture
  → layernorm / activation / rotary module
  → CustomOp.dispatch_forward()
  → forward_native / forward_cuda / forward_hip / forward_xpu / forward_cpu
  → vllm.ir op（provider 优先级）
  → torch.ops._C / vllm._custom_ops / Triton / flash-attn / native torch
  → transformed tensor
```

---

## 2. 先给结论：这几类算子分别在哪里用

### 2.1 Norm：block 边界和 residual 路径

典型位置：

```text
input_layernorm
post_attention_layernorm
final norm
```

以 LLaMA 为例：

- `input_layernorm = RMSNorm(...)`
- `post_attention_layernorm = RMSNorm(...)`
- `self.norm = RMSNorm(...)`

位置：`vllm/model_executor/models/llama.py` 的 `LlamaDecoderLayer` / `LlamaModel`

`RMSNorm.forward()` 支持两种形态：

```text
RMSNorm(x)
RMSNorm(x, residual) → fused add + rms norm
```

位置：`vllm/model_executor/layers/layernorm.py` 的 `RMSNorm.forward_native()`

### 2.2 Activation：MLP gate/up 之后

以 LLaMA MLP 为例：

```text
gate_up = gate_up_proj(x)
activated = SiluAndMul(gate_up)
out = down_proj(activated)
```

`SiluAndMul` 的语义是：

```text
silu(x[..., :d]) * x[..., d:]
```

位置：`vllm/model_executor/layers/activation.py` 的 `SiluAndMul`

常见 activation module 包括：

- `SiluAndMul`
- `GeluAndMul`
- `MulAndSilu`
- `SiluAndMulWithClamp`
- `SwigluOAIAndMul`
- `SwigluStepAndMul`
- `SituAndMul`
- `FatreluAndMul`
- `GeluAndMulSparse`
- `GELU` / `GELUTanh` / `NewGELU` / `FastGELU` / `QuickGELU`
- `ReLUSquaredActivation` / `XIELU`

模型按名字取 module 的入口是 `get_act_fn()` 和 `get_act_and_mul_fn()`，背后是 `_ACTIVATION_REGISTRY` 与 `_ACTIVATION_AND_MUL_REGISTRY`。

### 2.3 RoPE：attention 里 q/k projection 之后

以 LLaMA attention 为例：

```text
qkv = qkv_proj(hidden_states)
q, k, v = split(qkv)
q, k = rotary_emb(positions, q, k)
attn_output = attention(q, k, v)
```

位置：`vllm/model_executor/models/llama.py` 的 `LlamaAttention.forward()`

RoPE module 一般由 `get_rope()` 创建。

位置：`vllm/model_executor/layers/rotary_embedding/__init__.py` 的 `get_rope()`

### 2.4 M-RoPE：多模态或扩展位置编码路径

普通 RoPE 的 positions 通常是：

```text
[num_tokens]
```

M-RoPE 的 positions 可能是：

```text
[3, num_tokens]
```

代表多模态 T/H/W 三个位置维度。

M-RoPE 实现在：`vllm/model_executor/layers/rotary_embedding/mrope.py` 的 `MRotaryEmbedding`

当前没有独立的 XD-RoPE 类型；HunYuan-VL 等 checkpoint 里的 `xdrope_section` 只是 `mrope_section` 的旧名字，由 `vllm/transformers_utils/config.py` 的 `_mrope_section()` 统一归一化到 `mrope_section`。

---

## 3. 整体流程图

可以把这些基础算子放进 decoder block 里看：

```text
GPUModelRunner.sample()/execute_model()
  → model.forward(input_ids / inputs_embeds, positions, ...)
      → decoder layer
          → RMSNorm(hidden_states, residual?)
          → qkv projection
          → get q / k / v
          → RotaryEmbedding(positions, q, k)
              → cos_sin_cache index_select
              → ir.ops.rotary_embedding（vllm_c / aiter / native）
              → 或 native apply_rotary
          → Attention(q, k, v)
          → residual add
          → RMSNorm(...)
          → gate_up_proj
          → SiluAndMul / GeluAndMul / SwiGLU variant
          → down_proj
          → residual add
      → final RMSNorm
      → logits / sampler
```

底层调度可以再展开为：

```text
RMSNorm / SiluAndMul / RotaryEmbedding
  → CustomOp.forward()
  → _forward_method
      → forward_cuda / forward_hip / forward_xpu / forward_cpu
      → forward_native fallback
  → vllm.ir op（按 provider 优先级 dispatch）
  → torch.ops._C / vllm._custom_ops / Triton / flash-attn / native torch
```

---

## 4. `CustomOp` 是基础算子的统一调度层

位置：`vllm/model_executor/custom_op.py` 的 `CustomOp`

### 4.1 `CustomOp` 的角色

`CustomOp` 是 vLLM 对基础算子的统一包装：

```text
模型代码只调用 module.forward()
CustomOp 决定真实使用哪个 backend 实现
```

核心逻辑：

```python
def forward(self, *args, **kwargs):
    return self._forward_method(*args, **kwargs)
```

位置：`vllm/model_executor/custom_op.py` 的 `CustomOp.forward()`

`_forward_method` 在 `__init__` 时由 `dispatch_forward(compile_native=...)` 决定。

位置：`vllm/model_executor/custom_op.py` 的 `CustomOp.__init__()` / `CustomOp.dispatch_forward()`

### 4.2 分发规则

`dispatch_forward()` 先判断 custom op 是否启用（`self._enforce_enable or self.enabled()`），启用时按平台返回：

```text
ROCm → forward_hip
CPU  → forward_cpu
TPU  → forward_tpu
XPU  → forward_xpu
OOT  → forward_oot
其他 CUDA-like → forward_cuda
```

没启用时返回 `self.maybe_compile(self.forward_native, enable=compile_native)`。

这意味着同一个模型结构可以在不同平台上使用不同实现，而模型 forward 主体不需要写一堆 if/else。

### 4.3 native fallback 不只是兜底

`forward_native()` 有三类用途：

```text
1. 没有专用 kernel 时作为 fallback；
2. 单元测试 / 数值对比；
3. 某些 torch.compile 或 opaque custom op 内部路径可被编译。
```

`maybe_compile()` 会在 `CompilationMode.NONE`、`backend == "eager"` 或 `enable=False` 时跳过编译；否则按 `_dynamic_arg_dims` 决定 `torch.compile(dynamic=...)` 的编译方式。

所以文档中看到 `forward_native` 不代表它一定慢或一定只用于 CPU，它也是 vLLM 保持算子语义清晰的重要参考实现。

### 4.4 `vllm.ir` 是 `CustomOp` 之下的第二层调度

norm / rope 等算子还有一层更细的 provider 调度。以 RMSNorm 为例：

```text
RMSNorm.forward_native()
  → ir.ops.rms_norm(x, weight, eps, variance_size)
  → IrOp.dispatch() 按 priority 选 impl
  → impls["vllm_c"] / impls["oink"] / impls["aiter"] / impls["native"]
```

关键结构：

```text
vllm/ir/op.py
  IrOp.register_impl(provider, supported=, supports_args=, inplace=, functional_impl=)
  IrOp.set_default(priority) / set_priority(priority)
  IrOp.dispatch()

vllm/ir/ops/layernorm.py
  rms_norm、fused_add_rms_norm（allow_inplace=True）
```

`register_impl()` 的 `supported` 只用于平台/硬件是否可用，`supports_args` 用于 dtype、shape、stride、`variance_size` 等参数级判断；优先级列表里不允许出现不支持的 impl，否则 dispatch 直接 `ValueError`。

默认优先级由 `vllm/config/kernel.py` 的 `IrOpPriorityConfig` 承载，平台在 `current_platform.get_default_ir_op_priority(vllm_config)` 里给出默认值，worker 初始化时由 `KernelConfig.ir_op_priority.set_default()` 安装。

CUDA 平台的默认值（`vllm/platforms/cuda.py`）：

```text
非 Inductor 编译：["vllm_c", "native"]
Inductor 编译：    ["native"]
VLLM_USE_OINK_OPS 打开时 rms_norm / fused_add_rms_norm 前置 "oink"
gelu_and_mul_sparse：["triton", "native"]
rotary_embedding / rotary_embedding_query_only：
  开启 rope kernel 时 ["vllm_c", "native"]
```

XPU 平台的默认值同样是“编译时 native，否则 `vllm_c` 优先”；`gelu_and_mul_sparse` 固定走 native。

`KernelConfig.ir_op_priority` 的字段注释已标注 deprecated（vLLM IR 计划在后续版本移除，届时 kernel 选择回到平台 custom-op 机制），但当前代码仍以它为准。

---

## 5. RMSNorm 的执行路径

### 5.1 RMSNorm 的语义

位置：`vllm/model_executor/layers/layernorm.py` 的 `RMSNorm`

RMSNorm 计算：

```text
x → weight * x / sqrt(mean(x^2) + eps)
```

和 LayerNorm 相比，RMSNorm 不减均值，只按 RMS 缩放。

### 5.2 参数和配置

`RMSNorm.__init__()` 保存：

```text
hidden_size
variance_epsilon
variance_size_override
weight
has_weight
pass_weight
pass_weight_add
```

其中 `variance_size_override = None if var_hidden_size == hidden_size else var_hidden_size`，用于某些模型的特殊 norm 维度；`has_weight=False` 时 `weight` 不作为 `Parameter`，并且 `pass_weight = pass_weight_add = False`，支持无权重 RMSNorm。

### 5.3 普通 RMSNorm 路径

如果没有 residual：

```python
ir.ops.rms_norm(
    x,
    self.weight.data if self.pass_weight else None,
    self.variance_epsilon,
    self.variance_size_override,
)
```

位置：`vllm/model_executor/layers/layernorm.py` 的 `RMSNorm.forward_native()`

IR 层的 native 参考实现：

```text
x 升 float32
variance = mean(x[..., :variance_size]^2)
x = x * rsqrt(variance + eps)
x = x.to(weight.dtype) * weight
x = x.to(orig_dtype)
```

位置：`vllm/ir/ops/layernorm.py` 的 `rms_norm()`

CUDA 上真正执行融合 kernel 的是 `vllm_c` provider（默认优先级下排在 `native` 之前），它调用 `torch.ops._C.rms_norm`；ROCm 上如果输入不是 2D contiguous，会先 reshape 成二维再调 kernel，然后 reshape 回去。

位置：`vllm/kernels/vllm_c.py` 的 `rms_norm()`

`_custom_ops` 里也保留了等价的薄 wrapper：

```text
ops.rms_norm(out, input, weight, epsilon)
```

位置：`vllm/_custom_ops.py` 的 `rms_norm()`

### 5.4 fused add RMSNorm 路径

如果传入 residual：

```python
ir.ops.fused_add_rms_norm.maybe_inplace(
    x,
    residual,
    self.weight.data if self.pass_weight_add else None,
    self.variance_epsilon,
    self.variance_size_override,
)
```

位置：`vllm/model_executor/layers/layernorm.py` 的 `RMSNorm.forward_native()`

`maybe_inplace` 是 `IrOpInplace` 提供的原地重载：允许 `inplace=True` 的 impl 直接写 x / residual；非 inplace 实现则返回新张量。

底层 wrapper：

```text
ops.fused_add_rms_norm(input, residual, weight, epsilon)
```

位置：`vllm/_custom_ops.py` 的 `fused_add_rms_norm()`；CUDA 实现在 `vllm/kernels/vllm_c.py` 的 `fused_add_rms_norm()`

它融合的是：

```text
x = x + residual
residual = x
x = RMSNorm(x)
```

这样可以减少一次读写和一个额外 kernel。

### 5.5 batch invariant 路径

如果设置了 `VLLM_BATCH_INVARIANT`，CUDA 路径会走：

```python
rms_norm_batch_invariant(...)
```

位置：`vllm/model_executor/layers/layernorm.py` 的 `RMSNorm.forward_cuda()`；实现位于 `vllm/model_executor/determinism/batch_invariant.py` 的 `rms_norm_batch_invariant()`

`forward_cuda()` 在没有 batch invariant 时直接返回 `forward_native()`，此时仍由 IR 优先级决定用 `vllm_c` 还是 native。batch invariant 路径要求不能使用 `variance_size_override`（代码里有 `assert`）。

XPU 在 batch invariant 且带 residual 时，走 `ir.ops.fused_add_rms_norm.impls["native"].impl_fn`，其余情况转 `forward_cuda()`。

### 5.6 GemmaRMSNorm

Gemma 的 RMSNorm 和普通 RMSNorm 有差异：

```text
普通 RMSNorm: x * weight
GemmaRMSNorm: x * (1 + weight)
```

位置：`vllm/model_executor/layers/layernorm.py` 的 `GemmaRMSNorm`

`weight` 初始化为全零，`forward_native()` 里显式构造 `weight.float() + 1.0`。XPU 上有融合的 `torch.ops.vllm.xpu_gemma_rms_norm` / `xpu_fused_add_gemma_rms_norm`，kernel 不可用时回退 native。

这类模型差异被封装在专门的 layer 里，上层 decoder block 仍然只是调用 norm module。

### 5.7 RMSNormGated

`RMSNormGated` 支持：

```text
标准 RMSNorm
Group RMSNorm
可选 gate: out = norm(x) * act(z) 或 norm(x * act(z))
```

位置：`vllm/model_executor/layers/layernorm.py` 的 `RMSNormGated`

native 逻辑集中在 `RMSNormGated.forward_static()`，`activation` 支持 `silu` / `sigmoid` / `swish`。

CUDA 路径调用：

```text
torch.ops.vllm.fla_rms_norm_gated
```

该自定义算子注册在 `vllm/model_executor/layers/layernorm.py` 的 `_fla_rms_norm_gated()`，最终调用 FLA 的实现：

```text
vllm.third_party.flash_linear_attention.ops.layernorm_guard.rmsnorm_fn
```

---

## 6. LayerNorm 在哪里

`LayerNorm` 也在 `layernorm.py`，但实现更接近标准 PyTorch。它现在是 `@CustomOp.register("layer_norm")` 的 `CustomOp`：

```python
compute_dtype = torch.promote_types(x.dtype, self.weight.dtype)
F.layer_norm(x.to(compute_dtype), self.normalized_shape, self.weight, self.bias, self.eps)
```

位置：`vllm/model_executor/layers/layernorm.py` 的 `LayerNorm._compute_dtype()` / `LayerNorm.forward_native()`

也就是归约在“输入 dtype 与参数 dtype 中更宽的那个”里做，再 cast 回输入 dtype。`forward_cuda()` 直接走 native；`forward_xpu()` 在 weight/bias 齐全、`torch.ops._C.layer_norm` 存在且不需要加宽归约时调用 `torch.ops.vllm.xpu_layer_norm`，否则 native。

它常用于非 LLaMA 类结构、vision tower、encoder 或一些模型特殊子模块。和 RMSNorm 相比，LayerNorm 的性能优化不是 vLLM decoder block 的主要热点，但仍然是基础算子体系的一部分。

---

## 7. activation fused 算子的执行路径

### 7.1 为什么 gated activation 要 fused

普通 gated MLP 通常是：

```text
gate, up = gate_up_proj(x).chunk(2, dim=-1)
out = activation(gate) * up
```

如果拆成 PyTorch op，会产生：

```text
slice / chunk
activation kernel
mul kernel
临时 tensor 写回显存
```

vLLM 的 fused activation 把这些合在一个 op 里：

```text
输入 [num_tokens, 2 * intermediate]
输出 [num_tokens, intermediate]
```

### 7.2 SiluAndMul

位置：`vllm/model_executor/layers/activation.py` 的 `SiluAndMul`

语义：

```text
silu(x[..., :d]) * x[..., d:]
```

CUDA/XPU 路径：

```text
torch.ops._C.silu_and_mul(out, x)
```

位置：`vllm/model_executor/layers/activation.py` 的 `SiluAndMul.forward_cuda()`

CPU 只有 POWERPC 走 `forward_cuda()`，其他架构走 native。LLaMA MLP 里默认使用它。

位置：`vllm/model_executor/models/llama.py` 的 `LlamaMLP`

### 7.3 GeluAndMul

位置：`vllm/model_executor/layers/activation.py` 的 `GeluAndMul`

语义：

```text
gelu(x[..., :d]) * x[..., d:]
```

它支持：

```text
approximate="none"
approximate="tanh"
```

CUDA/XPU/POWERPC CPU 路径会使用：

```text
torch.ops._C.gelu_and_mul
torch.ops._C.gelu_tanh_and_mul
```

位置：`vllm/model_executor/layers/activation.py` 的 `GeluAndMul.__init__()` / `forward_cuda()`

ROCm 上 PyTorch native 的 tanh GELU 在 `torch.compile` 下不稳定，代码会 warning 并回退到 `approximate="none"`。

### 7.4 MulAndSilu

位置：`vllm/model_executor/layers/activation.py` 的 `MulAndSilu`

语义和 `SiluAndMul` 的左右顺序相反：

```text
x[..., :d] * silu(x[..., d:])
```

CUDA/XPU 用 `torch.ops._C.mul_and_silu`。这类差异通常来自模型权重中 gate/up 的排列方式。

### 7.5 clamp / SwiGLU-OAI 变体

`SiluAndMulWithClamp`：`vllm/model_executor/layers/activation.py` 的 `SiluAndMulWithClamp`

语义：

```text
gate = clamp(gate, max=limit)
up = clamp(up, min=-limit, max=limit)
out = gate * sigmoid(alpha * gate) * (up + beta)
```

CUDA 用 `torch.ops._C.silu_and_mul_with_clamp`；HIP 只在 `alpha == 1.0 and beta == 0.0` 时用融合 kernel，否则回退 native（避免 MiniMax 观察到的精度损失）。

`SwigluOAIAndMul`：`vllm/model_executor/layers/activation.py` 的 `SwigluOAIAndMul`

用于 GPT-OSS 风格 SwiGLU-OAI，gate/up 是交错布局（偶数下标列作为 gate、奇数下标列作为 up），CUDA 用 `torch.ops._C.swigluoai_and_mul`。

`SwigluStepAndMul`：`vllm/model_executor/layers/activation.py` 的 `SwigluStepAndMul`

CUDA 路径用 Triton kernel：

```text
swiglustep_and_mul_triton
_swiglustep_and_mul_kernel
```

位置：`vllm/model_executor/layers/activation.py` 的 `swiglustep_and_mul_triton()`；XPU 用 `torch.ops._C.swiglustep_and_mul`。

`SituAndMul`：Kimi 系列的 SiTU 激活，CUDA 用 `torch.ops._C.situ_and_mul`，`linear_beta is None` 时给 kernel 传 `-1.0` 表示“不裁剪 up”。

`FatreluAndMul`：MiniCPM-S 风格的 FATReLU，CUDA 用 `torch.ops._C.fatrelu_and_mul`。

`GeluAndMulSparse`：Gemma3n 的稀疏 GELU，逻辑在 IR op `gelu_and_mul_sparse`（`vllm/ir/ops/activation.py`），Triton 实现在 `vllm/kernels/triton/activation.py`。

### 7.6 普通 GELU / FastGELU / QuickGELU

这些算子输出 shape 不减半，用于非 gated 激活：

- `GELU`：`vllm/model_executor/layers/activation.py`
- `GELUTanh`：同一文件
- `NewGELU`：同一文件
- `FastGELU`：同一文件
- `QuickGELU`：同一文件
- `ReLUSquaredActivation`：同一文件，CUDA 用 `torch.ops._C.relu_squared`，XPU 用 `torch.ops._C.relu2_no_mul`
- `XIELU`：同一文件，可选安装 `xielu` 扩展，否则用 Python 版

它们通常在 BERT/GPT-NeoX/CLIP/vision encoder 或模型特殊 MLP 中出现。`GELU` 在 ARM CPU 且 `torch.ops._C.activation_lut_bf16` 可用时会走 LUT kernel。

---

## 8. MoE activation 和普通 MLP activation 的关系

普通 dense MLP 常用 `activation.py` 里的 `SiluAndMul` / `GeluAndMul`。

MoE 的 expert activation 则有一套 MoE 专用入口：

```text
vllm/model_executor/layers/fused_moe/activation.py
```

该文件定义 `MoEActivation` 枚举（`SILU`、`GELU`、`GELU_TANH`、`SITU`、`SWIGLUOAI`、`SWIGLUOAI_UNINTERLEAVE`、`SWIGLUSTEP`、`RELU2` 以及 `_NO_MUL` 变体），并通过 `custom_op_name` 映射回 `activation.py` 里的 CustomOp 名字。

在 fused MoE functional 路径中：

```python
apply_moe_activation(
    activation_enum, intermediate_cache2, intermediate_cache1.view(-1, N)
)
```

位置：`vllm/model_executor/layers/fused_moe/fused_moe.py`

`apply_moe_activation(activation, output, input, *, activation_config=..., topk_ids=..., expert_map=..., valid_token_counts=...)` 直接写 `output`，不返回新张量。带 `valid_token_counts` 时走 `_apply_moe_activation_masked()` 的 masked 变体。

原因是 MoE activation 位于 grouped expert GEMM 中间，输入输出 cache 形状和普通 MLP 不完全一样：

```text
普通 MLP: [tokens, 2 * intermediate] → [tokens, intermediate]
MoE MLP:  [tokens, top_k, 2 * intermediate] → [tokens * top_k, intermediate]
```

---

## 9. RoPE 的构造入口：`get_rope()`

位置：`vllm/model_executor/layers/rotary_embedding/__init__.py` 的 `get_rope()`

### 9.1 `get_rope()` 的输入

关键参数：

```text
head_size
max_position
is_neox_style
rope_parameters
dtype
mrope_positions_factor
```

其中 `rope_parameters` 来自模型 config，常见字段有：

```text
rope_theta
rope_type
rope_dim
partial_rotary_factor
factor
alpha
mixed_b
max_trained_positions
original_max_position_embeddings
mrope_section
mrope_interleaved
use_fope
low_freq_factor / high_freq_factor
beta_fast / beta_slow / mscale / mscale_all_dim / attention_factor / truncate
short_factor / long_factor / short_mscale / long_mscale
is_deepseek_v4
```

`rotary_dim` 优先取 `rope_dim`，否则由 `partial_rotary_factor * head_size` 算出。

### 9.2 RoPE 对象会缓存

`get_rope()` 用 `_ROPE_DICT` 按参数缓存 RoPE 对象，key 由 `head_size`、`rotary_dim`、`max_position`、`is_neox_style`、`rope_parameters`（list 会先转 tuple）、`dtype`、`mrope_positions_factor` 组成。

原因是多个 layer 的 RoPE 配置通常相同，cos/sin cache 可以复用构造逻辑，避免重复初始化。

### 9.3 支持的 RoPE 类型

`get_rope()` 会根据 `rope_type` 选择不同实现：

```text
default（带 mrope_section）→ MRotaryEmbedding
default（use_fope=True）→ FourierRotaryEmbedding
default → RotaryEmbedding
bailing_mrope → BailingMRotaryEmbedding
proportional → Gemma4RotaryEmbedding
llama3 → Llama3RotaryEmbedding
mllama4 → Llama4VisionRotaryEmbedding
linear → LinearScalingRotaryEmbedding
ntk → NTKScalingRotaryEmbedding
dynamic（有 alpha）→ DynamicNTKAlphaRotaryEmbedding
dynamic（有 factor）→ DynamicNTKScalingRotaryEmbedding
yarn → YaRNScalingRotaryEmbedding 或 MRotaryEmbedding
bailing_mrope_yarn → BailingMRotaryEmbedding 或 MRotaryEmbedding
deepseek_yarn / deepseek_llama_scaling → DeepseekScalingRotaryEmbedding 或 DeepseekV4ScalingRotaryEmbedding
longrope → Phi3LongRoPEScaledRotaryEmbedding
```

这些变体的差异主要体现在：

```text
inv_freq 如何算；
cos/sin cache 如何缩放；
positions 如何解释；
rotary_dim 如何分段；
是否适配多模态或超长上下文。
```

---

## 10. 普通 RoPE 的执行路径

### 10.1 初始化 cos/sin cache

`RotaryEmbeddingBase` 会在初始化时计算：

```text
cos_sin_cache: [max_position_embeddings, rotary_dim]
```

计算逻辑：

```text
inv_freq = 1 / base^(arange(0, rotary_dim, 2) / rotary_dim)
freqs = positions × inv_freq
cache = concat(cos(freqs), sin(freqs))
```

位置：`vllm/model_executor/layers/rotary_embedding/base.py` 的 `RotaryEmbeddingBase._compute_inv_freq()` / `_compute_cos_sin_cache()`

`cos_sin_cache` 以 `persistent=False` 的 buffer 注册；同时初始化 `apply_rotary_emb = ApplyRotaryEmb(is_neox_style=...)`。如果 AITER 的 Triton RoPE 可用，还会额外缓存一份 `cos_sin_cache_bf16` 供编译路径使用。

### 10.2 forward 输入输出

普通 RoPE 输入：

```text
positions: [num_tokens]
query: [num_tokens, num_q_heads * head_size]
key: [num_tokens, num_kv_heads * head_size] 或 None
```

输出：

```text
rotated query, rotated key
```

`RotaryEmbedding.forward_static()` 是参考实现：`positions.flatten()` → `cos_sin_cache.index_select(0, positions)` → `chunk(2)` 得 cos/sin → query/key reshape 成 `[num_tokens, heads, head_size]` → 对前 `rotary_dim` 做 `ApplyRotaryEmb.forward_static` → 后半段 pass-through → reshape 回原形状。`key is None` 时只旋转 query（跨层 KV 共享场景）。

位置：`vllm/model_executor/layers/rotary_embedding/base.py` 的 `RotaryEmbedding.forward_static()`

### 10.3 native 实现

`forward_native()` 不直接调 kernel，而是走 IR op：

```python
ir.ops.rotary_embedding_query_only(...)   # key is None
ir.ops.rotary_embedding(...)              # 普通情况
```

位置：`vllm/model_executor/layers/rotary_embedding/base.py` 的 `RotaryEmbedding.forward_native()`

IR 的 native 参考实现在 `vllm/ir/ops/rotary_embedding.py`（`rotary_embedding`、`rotary_embedding_query_only`，均 `allow_inplace=True`），做法是 `_lookup_cos_sin()` + `_apply_rope()` + `_rotate()`。

### 10.4 CUDA 实现

`forward_cuda()` 调 `maybe_inplace`：

```python
query_out, key_out = ir.ops.rotary_embedding.maybe_inplace(
    positions, query, key, self.head_size, cos_sin_cache, self.is_neox_style
)
```

位置：`vllm/model_executor/layers/rotary_embedding/base.py` 的 `RotaryEmbedding.forward_cuda()`

`vllm_c` provider 最终调：

```python
ops.rotary_embedding(positions, query, key, head_size, cos_sin_cache, is_neox)
```

位置：`vllm/kernels/vllm_c.py` 的 `rotary_embedding()`；薄 wrapper 在 `vllm/_custom_ops.py` 的 `rotary_embedding()`

注意这里是 in-place 操作：

```text
query 和 key 会被原地修改。
```

eager 下 `forward_cuda()` 在 provider 返回新张量时会 `query.copy_(query_out)` / `key.copy_(key_out)` 保证调用方看到 in-place 效果；`torch.compiler.is_compiling()` 时直接返回 `maybe_inplace` 的输出。`RotaryEmbedding.rope_is_inplace = False`，`RotaryEmbeddingBase.rope_is_inplace = True` 则描述其它子类（如 M-RoPE）的原地语义。

这也是为什么 attention 里通常写：

```python
q, k = self.rotary_emb(positions, q, k)
```

但底层实际上可能已经修改了 q/k tensor。

### 10.5 Neox-style 和 GPT-J-style

旋转方式由 `is_neox_style` 决定。

在 `ApplyRotaryEmb.forward_static()` 中：

```text
Neox-style:
  x1, x2 = chunk(x, 2)

GPT-J-style:
  x1 = 偶数下标列
  x2 = 奇数下标列
```

位置：`vllm/model_executor/layers/rotary_embedding/common.py` 的 `ApplyRotaryEmb.forward_static()`

这两个风格必须和模型训练时的位置编码布局一致，否则输出会明显错误。

---

## 11. `ApplyRotaryEmb` 和 flash-attn / flashinfer 路径

`ApplyRotaryEmb` 是把 cos/sin 应用到一个 tensor 的通用 CustomOp。

位置：`vllm/model_executor/layers/rotary_embedding/common.py` 的 `ApplyRotaryEmb`

### 11.1 forward_native

native 版本直接计算：

```text
o1 = x1 * cos - x2 * sin
o2 = x2 * cos + x1 * sin
```

位置：`vllm/model_executor/layers/rotary_embedding/common.py` 的 `ApplyRotaryEmb.forward_native()` / `forward_static()`

### 11.2 forward_cuda

CUDA 版本调用：

```text
vllm.vllm_flash_attn.layers.rotary.apply_rotary_emb
```

位置：`vllm/model_executor/layers/rotary_embedding/common.py` 的 `ApplyRotaryEmb.forward_cuda()`

### 11.3 HIP 特殊 fallback

ROCm/HIP 下，flash-attn triton rotary kernel 有 grid 维度限制（`_HIP_MAX_GRID_DIM = 65535`）。`forward_hip()` 会按 `rotary_dim` 估算 `grid_y`，超过限制或 batch 超限时回退到 `forward_static()` 的 native PyTorch 实现；`apply_rotary_emb_flash_attn` 未安装时也回退 native。

位置：`vllm/model_executor/layers/rotary_embedding/common.py` 的 `ApplyRotaryEmb.forward_hip()`

### 11.4 flashinfer rotary

`common.py` 里也注册了：

```text
torch.ops.vllm.flashinfer_rotary_embedding
```

位置：`vllm/model_executor/layers/rotary_embedding/common.py` 的 `_flashinfer_rotary_embedding()` / `direct_register_custom_op(...)`

当前 `RotaryEmbeddingBase` 中 flashinfer 路径被注释说明暂时 disabled（`use_flashinfer` 默认 False，只有子类主动设置才启用），但这个 op wrapper 仍保留在代码中，`RotaryEmbedding.forward_cuda()` 在 `self.use_flashinfer` 为真时会调用它。另有 `forward_xpu()` 调用 `torch.ops.vllm.xpu_apply_rotary_emb`，`forward_cpu()` 走 native。

---

## 12. M-RoPE 如何处理多模态 positions

M-RoPE 入口：`vllm/model_executor/layers/rotary_embedding/mrope.py` 的 `MRotaryEmbedding`

### 12.1 positions 形状

M-RoPE 支持两种 positions：

```text
[num_tokens]
  文本或普通 decode 路径

[3, num_tokens]
  多模态 T/H/W positions
```

位置：`vllm/model_executor/layers/rotary_embedding/mrope.py` 的 `MRotaryEmbedding.forward_native()` / `forward_cuda()`

### 12.2 mrope_section

`mrope_section` 描述 rotary_dim 的一半如何分给 T/H/W：

```text
[t_section, h_section, w_section]
```

要求：

```text
sum(mrope_section) == rotary_dim // 2
```

位置：`vllm/model_executor/layers/rotary_embedding/mrope.py` 的 `MRotaryEmbedding.__init__()`

另外 `cache_max_position_num = max_position_embeddings * positions_factor`，用于 Qwen2.5-VL 这类视频位置可能远超 token 数的模型；`positions_factor=1` 表示位置不超过 token 数。

### 12.3 native M-RoPE

native 路径会：

```text
1. cos_sin_cache[positions] 得到 [3, num_tokens, rotary_dim]
2. chunk 成 cos/sin
3. 按 mrope_section 从 T/H/W 三段里拼出每个维度对应的 cos/sin
4. 对 query/key 做普通 rotary
```

位置：`vllm/model_executor/layers/rotary_embedding/mrope.py` 的 `MRotaryEmbedding.forward_native()`

`mrope_interleaved=True` 时用 `apply_interleaved_rope()`；否则用 `cos.split(mrope_section, dim=-1)` 按段取。

### 12.4 CUDA M-RoPE

如果 `positions.ndim == 2`，CUDA 路径会调用 Triton kernel：

```text
triton_mrope(...)
```

位置：`vllm/model_executor/layers/rotary_embedding/mrope.py` 的 `MRotaryEmbedding.forward_cuda()`

Triton kernel：

```text
_triton_mrope_forward
```

位置：`vllm/model_executor/layers/rotary_embedding/mrope.py` 的 `_triton_mrope_forward`

它按 token 维度启动 program，cos/sin 形状是 `(3, num_tokens, rotary_dim // 2)`，对每个 token 的 q/k 头应用 T/H/W 混合后的 cos/sin。`triton_mrope()` 要求 q/k 是 2D 且最后一维 stride 为 1；ROCm 上对相邻 pair 的小 tile 会用 1 个 warp。

文本路径（`positions.ndim == 1`）走 `_forward_text_rope()`，用 `ApplyRotaryEmb` 旋转。

HIP 上 `positions.ndim == 2` 时改为调 `torch.ops.vllm.mrope`，最终仍是 `_mrope_apply()` → `triton_mrope()`。

### 12.5 interleaved M-RoPE

如果 `mrope_interleaved=True`，M-RoPE 不再按连续 TTT...HHH...WWW... 分段，而是按交错布局选择维度。

相关函数：

```text
apply_interleaved_rope()
```

位置：`vllm/model_executor/layers/rotary_embedding/mrope.py` 的 `apply_interleaved_rope()`

kernel 里对应 `is_interleaved` 分支：按 `cos_offsets % 3` 选 H/W，其余归 T。

---

## 13. positions 从哪里来

基础算子文档容易遗漏一点：RoPE 本身不决定 positions，positions 是 ModelRunner 的输入准备阶段生成并传入模型 forward 的。

在 v1 GPU ModelRunner 中，positions 存放在 `InputBatch.positions`，由计算 kernel 按：

```text
pos = num_computed_tokens + block
```

生成。

位置：`vllm/v1/worker/gpu/input_batch.py` 的 `InputBatch.positions` 与 `prepare_pos_seq_lens()` / `_prepare_pos_seq_lens_kernel`

M-RoPE / 多模态路径会在输入准备阶段额外构造 `[3, num_tokens]` 的专用 positions。

然后模型 attention 层只消费：

```text
self.rotary_emb(positions, q, k)
```

因此职责边界是：

```text
ModelRunner / InputBatch：决定每个 token 的 position 是多少。
RotaryEmbedding：决定如何用 position 修改 q/k。
Attention backend：消费已经带位置编码的 q/k。
```

---

## 14. dtype、contiguous 和 shape 对这些算子的影响

### 14.1 RMSNorm

RMSNorm 关注：

```text
hidden_size
variance_epsilon
weight dtype
input dtype
是否有 residual
是否需要 variance_size_override
```

`vllm_c` 的 `rms_norm` provider 只在 `variance_size is None` 且 weight 为 `None` 或与输入 dtype 一致时启用（`rms_no_var_size`）；否则 dispatch 落到 native。native 与 IR 参考实现都会在内部升到更高精度做方差/RMS，再转回原 dtype。

### 14.2 Activation

fused gated activation 要求最后一维能切成两半：

```text
input.shape[-1] == 2 * output.shape[-1]
```

如果模型 gate/up 顺序和 activation module 不匹配，例如该用 `MulAndSilu` 却用了 `SiluAndMul`，输出会错误但 shape 仍可能合法。`SwigluOAIAndMul` 用的是交错奇偶列，语义与“前一半 / 后一半”不同，配置时必须区分。

### 14.3 RoPE

RoPE 关注：

```text
head_size
rotary_dim
positions dtype / device
cos_sin_cache dtype / device
query/key layout
is_neox_style
```

`RotaryEmbeddingBase._match_cos_sin_cache_dtype()` 会把 cache 移到 query 的 device/dtype。

位置：`vllm/model_executor/layers/rotary_embedding/base.py` 的 `RotaryEmbeddingBase._match_cos_sin_cache_dtype()`

在 torch.compile 期间，它会避免修改 module buffer：

```text
if torch.compiler.is_compiling(): return converted cache, 不写回 self.cos_sin_cache
```

CUDA 的 `forward_cuda()` 还会特意保留 cache 原始 dtype（kernel provider 按自己的 dtype 读表、内部用 FP32 计算），只有在 device 不匹配时才做 dtype/device 转换。

这对 CUDA Graph / compile 路径很重要，因为 tracing 期间修改 buffer 可能引入不稳定副作用。

`vllm_c` 的 `rope_supported_args` 要求 `cos_sin_cache.dim() == 2`（FoPE 是 3D，会被排除）且 key 与 query dtype 一致。

---

## 15. CUDA Graph / torch.compile 下的注意点

这些基础算子虽然小，但非常高频，且经常处于 CUDA Graph capture 范围内。

### 15.1 CustomOp 启用状态会进入 compilation config

`CustomOp.dispatch_forward()` 会记录：

```text
enabled_custom_ops
disabled_custom_ops
```

位置：`vllm/model_executor/custom_op.py` 的 `CustomOp.dispatch_forward()`

这会影响 compile/capture 看到的是 custom op 还是 native graph。

### 15.2 IR provider 是 Dynamo 看不到的实现

IR op 在 torch 侧注册为 `CompositeExplicitAutograd`，provider 实现被藏在 torch custom op 之后，Dynamo 只看到 `torch.ops.vllm_ir.*`。所以：

```text
IR impl 源码变化不会自动进入 Dynamo 的 traced files 列表，
需要 IrOpImpl.uuid() 参与 compile factors 才会让编译缓存失效。
```

位置：`vllm/ir/op.py` 的 `IrOpImpl.uuid()`；`vllm/config/kernel.py` 的 `IrOpPriorityConfig.compile_factors()`

### 15.3 in-place op 要稳定

RoPE CUDA op 是 in-place 修改 q/k。

风险点：

```text
- q/k tensor shape 必须和 capture 时一致；
- stride/layout 不能不符合 kernel 预期；
- positions shape 变化要符合 graph replay 路径；
- cache dtype/device 不能在 replay 中反复重建。
```

### 15.4 fused add RMSNorm 的 residual 语义

`fused_add_rms_norm` 可能会原地更新 input/residual，这要求上层模型对 residual 生命周期有明确约定。

调试时要区分：

```text
RMSNorm(x)
RMSNorm(x, residual)
```

它们不只是多一个参数，后者改变了 residual 路径的读写顺序。

### 15.5 activation 的临时 tensor 更少

fused activation 的收益主要来自减少：

```text
chunk/slice 临时 view 后的 materialization
activation output 临时 tensor
mul kernel launch
显存读写
```

在小 batch 下，kernel launch 占比仍可能较高；在大 batch/大 intermediate 下，内存带宽和融合收益更明显。

---

## 16. 常见问题和排查

### 16.1 RMSNorm 输出异常

优先检查：

```text
- eps 是否和模型 config 一致；
- Gemma 是否使用了 GemmaRMSNorm；
- residual 是否被重复 add 或漏 add；
- has_weight=False 的路径是否符合模型定义；
- dtype 是否导致数值误差扩大；
- VLLM_BATCH_INVARIANT 下是否误用了 variance_size_override。
```

### 16.2 activation 输出异常

优先检查：

```text
- hidden_act 是否映射到正确 module；
- gate/up 顺序是否匹配 SiluAndMul / MulAndSilu；
- approximate="none" / "tanh" 是否匹配 checkpoint；
- clamp limit / alpha / beta 是否来自 config；
- 输入最后一维是否确实是 2 * intermediate；
- 是否错把交错布局的模型配成了 SiluAndMul。
```

### 16.3 RoPE 后 attention 异常

优先检查：

```text
- positions 是否正确；
- max_position / rope_scaling 是否和 config 匹配；
- is_neox_style 是否匹配模型；
- rotary_dim / partial_rotary_factor 是否正确；
- M-RoPE 的 positions 是否是 [3, num_tokens]；
- mrope_section 之和是否等于 rotary_dim // 2；
- cache 是否超出 max_position_embeddings（M-RoPE 还要看 positions_factor）；
- 是否用了已废弃的 xdrope 字段而没有归一到 mrope_section。
```

### 16.4 compile / CUDA graph 下异常

优先检查：

```text
- CustomOp 是 enabled 还是 disabled；
- IR op 的 provider 优先级是否落到预期实现；
- 是否走 forward_native 导致 graph 中出现多个 torch ops；
- RoPE 是否在 compile 期间修改 buffer；
- residual fused norm 是否有原地写冲突；
- HIP/ROCm 是否触发 rotary grid fallback。
```

---

## 17. 最终可以记成一张表

| 算子 | 主要文件 | 输入 | 输出 | 典型用途 |
|---|---|---|---|---|
| `RMSNorm` | `layernorm.py` | `x` 或 `x + residual` | normalized x | decoder block 前后 norm |
| `GemmaRMSNorm` | `layernorm.py` | `x` | `x * (1 + w)` norm | Gemma 系模型 |
| `RMSNormGated` | `layernorm.py` | `x`、可选 `z` | gated norm output | FLA / gated norm 模型 |
| `LayerNorm` | `layernorm.py` | `x` | normalized x | encoder / vision / 特殊模型 |
| `SiluAndMul` | `activation.py` | `[tokens, 2d]` | `[tokens, d]` | SwiGLU MLP |
| `GeluAndMul` | `activation.py` | `[tokens, 2d]` | `[tokens, d]` | GeGLU MLP |
| `MulAndSilu` | `activation.py` | `[tokens, 2d]` | `[tokens, d]` | gate/up 顺序相反的 SwiGLU |
| `SiluAndMulWithClamp` | `activation.py` | `[tokens, 2d]` | `[tokens, d]` | clamped SwiGLU |
| `SwigluStepAndMul` | `activation.py` | `[tokens, 2d]` | `[tokens, d]` | step-clamped SwiGLU |
| `RotaryEmbedding` | `rotary_embedding/base.py` | `positions, q, k` | rotated q/k | attention q/k 位置编码 |
| `MRotaryEmbedding` | `rotary_embedding/mrope.py` | `[3, tokens] positions, q, k` | rotated q/k | 多模态 T/H/W 位置编码 |
| `ApplyRotaryEmb` | `rotary_embedding/common.py` | `x, cos, sin` | rotated x | RoPE 内部通用旋转 |

---

## 18. 最小心智模型

如果只记住一条主线：

```text
Norm 管 residual 和尺度，activation 管 MLP 中间非线性，RoPE 管 attention q/k 的位置编码。
```

在 vLLM 里对应为：

```text
模型结构文件负责放置这些 module，
ModelRunner / InputBatch 负责准备 positions，
CustomOp 负责按平台选择 forward_* 方法，
vllm.ir 负责在同一方法内按 provider 优先级选具体 kernel，
_custom_ops / torch.ops._C / Triton / flash-attn 负责真正执行 kernel。
```

再压缩成一句话：

```text
这些基础算子不是调度层组件，而是模型 block 内部的高频计算节点；
它们通过 CustomOp + vllm.ir 隐藏 backend 差异，通过 fused kernel 减少临时张量和 kernel launch，
共同决定 decoder forward 中 attention/MLP 之外的稳定性能开销。
```
