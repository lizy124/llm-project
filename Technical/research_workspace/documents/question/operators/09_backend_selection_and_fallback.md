# 09. 不同算子 backend 如何选择和回退？

源码位置：

- `vllm/platforms/`
- `vllm/v1/attention/selector.py`
- `vllm/v1/attention/backends/registry.py`
- `vllm/v1/attention/backend.py`
- `vllm/config/attention.py`
- `vllm/config/kernel.py`
- `vllm/model_executor/layers/quantization/`
- `vllm/model_executor/layers/fused_moe/`
- `vllm/v1/sample/ops/topk_topp_sampler.py`
- `vllm/v1/sample/ops/topk_topp_triton.py`
- `vllm/v1/worker/gpu/sample/sampler.py`
- `vllm/triton_utils/`
- `vllm/ir/`
- `vllm/kernels/`
- `vllm/envs.py`

这个问题关注：vLLM 如何根据平台、硬件能力、dtype、shape、配置、已安装依赖选择 CUDA extension、Triton、FlashAttention、FlashInfer、CUTLASS、aiter、XPU kernel 或 torch fallback。

---

## 1. 一句话回答

backend selection 决定“同一个上层算子最后由哪个具体实现执行”。vLLM 通常先把用户配置、平台能力和模型 shape 归一成 selector config，再让平台层按候选优先级逐个验证 backend；验证通过就 lazy import 对应实现，验证失败则记录原因并尝试下一个候选，直到选出 backend 或报错。

可以先记成：

```text
operator request
  → user config / env flags
  → platform detection
  → dtype / shape / capability validation
  → dependency import check
  → selected backend
  → fallback backend or error
```

---

## 2. backend selection 分几类

vLLM 中的 backend 选择不是一个全局开关，而是按算子族分别处理：

```text
attention backend
  → platform + AttentionSelectorConfig + AttentionBackendEnum registry

sampling backend
  → Sampler 初始化时探测 FlashInfer / XPU，运行时再按 step 决定用融合还是 native

quantization backend
  → quantization method → QuantizationConfig → layer method / kernel

MoE / linear backend
  → KernelConfig.moe_backend / linear_backend + dtype / quant / expert shape / platform

基础算子 backend
  → CustomOp 选 forward_* + vllm.ir 选 provider
```

所以排查 fallback 时要先确认：

```text
是哪一类算子 fallback，而不是泛泛地说“vLLM fallback”。
```

---

## 3. 平台识别是第一层选择

平台入口在：`vllm/platforms/`

常见平台包括：

```text
CUDA
ROCm
CPU
XPU
TPU / HPU / Neuron / OpenVINO 等扩展平台
UnspecifiedPlatform
```

平台对象通过 `current_platform` 暴露能力查询：

```text
current_platform.is_cuda()
current_platform.is_rocm()
current_platform.is_cpu()
current_platform.is_xpu()
current_platform.is_cuda_alike()
current_platform.get_device_capability()
current_platform.get_attn_backend_cls(...)
current_platform.get_default_ir_op_priority(...)
```

例如采样 backend 会直接判断：

```python
if current_platform.is_cuda():
    ...
elif current_platform.is_xpu():
    ...
```

位置：`vllm/v1/sample/ops/topk_topp_sampler.py` 的 `flashinfer_sampler_supported()` / `xpu_sampler_supported()`

attention backend 则把平台选择封装在：

```python
current_platform.get_attn_backend_cls(
    backend,
    attn_selector_config=attn_selector_config,
    num_heads=num_heads,
)
```

位置：`vllm/v1/attention/selector.py` 的 `_cached_get_attn_backend()`

---

## 4. attention backend selection 主链路

入口是：

```python
def get_attn_backend(
    head_size,
    dtype,
    kv_cache_dtype,
    use_mla=False,
    has_sink=False,
    use_sparse=False,
    use_mm_prefix=False,
    use_per_head_quant_scales=False,
    attn_type=None,
    num_heads=None,
    has_sliding_window=False,
)
```

位置：`vllm/v1/attention/selector.py` 的 `get_attn_backend()`

注意它不再接收 `block_size`、`use_non_causal`、`use_kv_connector` 等参数，而是从当前 `vllm_config` 推导：

```text
block_size：只有 cache_config.user_specified_block_size 为真才传，否则 None
use_kv_connector：kv_transfer_config 是 KV transfer 实例
use_non_causal：attention_config.use_non_causal
use_batch_invariant：envs.VLLM_BATCH_INVARIANT
use_pcp：prefill_context_parallel_size > 1
use_dcp：decode_context_parallel_size > 1
use_adaptive_verification：speculative_config.enable_adaptive_verification（dspark_head 例外）
use_rswa：model_config.rswa_window 非空
use_hisparse：use_sparse 且 attention_config.hisparse_config 非空
```

随后构造：

```python
AttentionSelectorConfig(
    head_size=head_size,
    dtype=dtype,
    kv_cache_dtype=kv_cache_dtype,
    block_size=block_size,
    use_mla=use_mla,
    has_sink=has_sink,
    use_sparse=use_sparse,
    use_mm_prefix=use_mm_prefix,
    use_per_head_quant_scales=use_per_head_quant_scales,
    attn_type=attn_type,
    has_sliding_window=has_sliding_window,
    use_non_causal=...,
    use_batch_invariant=...,
    use_kv_connector=...,
    use_pcp=...,
    use_adaptive_verification=...,
    use_dcp=...,
    use_rswa=...,
    use_hisparse=...,
)
```

位置：`vllm/v1/attention/selector.py` 的 `AttentionSelectorConfig`

backend 选择还支持按 KV cache group 覆盖：

```python
if attention_config.backend_per_kind:
    kind = get_attn_spec_kind(use_mla, has_sliding_window, attn_type)
    backend = attention_config.backend_per_kind.get(kind.value, backend)
```

`get_attn_spec_kind()` 把 layer 映射成 `KVCacheSpecKind`（`MLA_ATTENTION`、`SLIDING_WINDOW_MLA`、`SLIDING_WINDOW`、`FULL_ATTENTION`、`CROSS_ATTENTION`、`ENCODER_ONLY_ATTENTION`）。

最后调用：

```python
_cached_get_attn_backend(
    backend=backend,
    attn_selector_config=attn_selector_config,
    num_heads=num_heads,
    _run_kv_cache_dtype=...,
)
```

位置：`vllm/v1/attention/selector.py` 的 `_cached_get_attn_backend()`

关键点：

```text
get_attn_backend() 不直接 import 所有 backend；
它把选择交给 current_platform；
最后再通过 resolve_obj_by_qualname lazy import backend class。
```

---

## 5. AttentionBackendEnum 是 registry

backend 名称和实现类路径集中在：

```python
class AttentionBackendEnum(Enum, metaclass=_AttentionBackendEnumMeta):
```

位置：`vllm/v1/attention/backends/registry.py` 的 `AttentionBackendEnum`

常见项包括：

```text
FLASH_ATTN
FLASHINFER
TRITON_ATTN
TRITON_FLASH_ATTN
FLEX_ATTENTION
TURBOQUANT
FLASH_ATTN_MLA
FLASHINFER_MLA
FLASHMLA
TRITON_MLA
CUTLASS_MLA
ROCM_ATTN
ROCM_AITER_FA
ROCM_AITER_MLA
ROCM_AITER_TRITON_MLA
ROCM_AITER_UNIFIED_ATTN
CPU_ATTN
CPU_MLA
AMX_MLA
XPU_ATTN
XPU_MLA_SPARSE
CUSTOM
```

每个 enum 值保存默认 class path：

```python
FLASH_ATTN = "vllm.v1.attention.backends.flash_attn.FlashAttentionBackend"
```

取实际类要调：

```python
AttentionBackendEnum.FLASH_ATTN.get_class()
```

`get_class()` 内部走 `get_path()` + `resolve_obj_by_qualname()`，并优先使用 `_ATTN_OVERRIDES` 里的运行时覆盖。

并支持运行时覆盖或新增：

```python
register_backend(AttentionBackendEnum.FLASH_ATTN)          # 装饰器覆盖
register_backend("CUSTOM_MLA", "my.module.MyBackend")      # 新增
```

位置：`vllm/v1/attention/backends/registry.py` 的 `register_backend()`

`CUSTOM` 的 value 是 `None`，必须注册后才能使用，否则 `get_path()` 抛 `ValueError`。

这意味着 attention backend 的选择结果最终是一个 class，而不是字符串开关。

---

## 6. CUDA attention backend 如何选

CUDA 平台的核心逻辑在：`vllm/platforms/cuda.py`

### 6.1 候选优先级

CUDA 上先按模型类型和设备能力生成候选列表：

```python
def _get_backend_priorities(
    use_mla, device_capability, num_heads=None,
    kv_cache_dtype=None, use_non_causal=False,
    head_size=None, use_mm_prefix=False,
)
```

位置：`vllm/platforms/cuda.py` 的 `_get_backend_priorities()`（带 `@cache`）

非 MLA 场景：

```text
Blackwell / major == 10 且非 non-causal:
  [TRITON_FLASHINFER（有 mm prefix 时）]
  → FLASHINFER → FLASH_ATTN → TRITON_ATTN → FLEX_ATTENTION → TURBOQUANT

其他 CUDA:
  [TRITON_FLASH_ATTN（major == 9 且有 mm prefix 时）]
  → FLASH_ATTN → FLASHINFER → TRITON_ATTN → FLEX_ATTENTION → TURBOQUANT
```

位置：`vllm/platforms/cuda.py` 的 `_get_backend_priorities()`

MLA 场景会按 capability 分三支：

```text
major == 10:
  FLASHINFER_MLA → TOKENSPEED_MLA → CUTLASS_MLA
  → FLASH_ATTN_MLA → FLASHMLA → TRITON_MLA → *sparse_backends

major == 12:
  TRITON_MLA → FLASHINFER_MLA_SPARSE_SM120

其他:
  FLASH_ATTN_MLA → FLASHMLA → FLASHINFER_MLA → TRITON_MLA → *sparse_tail
```

其中 `sparse_backends` 在 fp8 量化 KV cache 下优先 `FLASHINFER_MLA_SPARSE` / `FLASHMLA_SPARSE`；bf16 下会按 `num_heads <= 16` 决定是否把 `FLASH_ATTN_MLA_SPARSE_FA4` 放最前。`sparse_tail` 在 `head_size == 512` 时把 `FLASHINFER_MLA_SPARSE_SM90` 提前。

### 6.2 validate_configuration

CUDA 平台会逐个候选 backend 做 lazy import + 验证：

```python
backend_class = _get_attn_backend_class(backend)
invalid_reasons_i = backend_class.validate_configuration(
    device_capability=device_capability,
    **attn_selector_config._asdict(),
)
```

位置：`vllm/platforms/cuda.py` 的 `get_valid_backends()`

如果验证失败，会记录：

```text
backend → priority → invalid reasons
```

如果 import 失败，原因是：

```text
ImportError / OSError → "ImportError: ..." 形式的 invalid reason
```

### 6.3 最终选择

如果用户显式指定 backend，会先验证指定 backend：

```text
指定 backend 有效：直接使用；
指定 backend 无效：抛 ValueError，不自动静默回退。
```

位置：`vllm/platforms/cuda.py` 的 `get_attn_backend_cls()`

如果用户没有指定，则从有效候选里选优先级最高的一个：

```python
selected_candidate = min(
    valid_backends_priorities,
    key=lambda candidate: candidate.priority,
)
```

并记录 debug 日志：

```text
Using X attention backend out of potential backends: [...]
```

注意这条日志是 `logger.debug_once`，默认日志级别下看不到。

---

## 7. block size、KV cache dtype 为什么会触发 fallback

`AttentionBackend.validate_configuration()` 会逐项检查 `AttentionSelectorConfig`，可能给出：

```text
head_size not supported
dtype not supported
kv_cache_dtype not supported
block_size not supported
partial multimodal token full attention not supported
MLA not supported / non-MLA not supported
attention sinks not supported
sparse not supported / non-sparse not supported
per-head quant scales not supported
compute capability not supported
attention type ... not supported
sliding window / non-causal / batch invariant / kv connector / pcp / dcp / rswa / hisparse 不支持
```

位置：`vllm/v1/attention/backend.py` 的 `AttentionBackend.validate_configuration()`

CUDA 平台还有一个专门提示：如果用户指定 `--block-size` 导致更高优先级 backend 被排除，会打印 warning：

```text
--block-size precluded higher-priority backend(s) ... Consider removing --block-size
```

位置：`vllm/platforms/cuda.py` 的 `get_attn_backend_cls()`

这类 fallback 通常不是 correctness 问题，但可能是性能问题。

---

## 8. selected backend 和 KV cache layout 的关系

attention backend 的 KV cache layout 能力通过：

```python
backend.supported_kv_cache_layouts()
```

声明。

位置：`vllm/v1/attention/backend.py` 的 `AttentionBackend.supported_kv_cache_layouts()`

但选择哪个 layout 不再由 `selector.get_attn_backend()` 单点决定。selector 里的注释明确写了：

```text
The KV cache layout is resolved across all of the model's backends at once
in the engine core; a single selection cannot see its peers.
```

位置：`vllm/v1/attention/selector.py` 的 `_cached_get_attn_backend()`

原因是同一模型可能同时存在 full attention、sliding window、MLA、sparse 等多个 KV cache group，每个 group 选到的 backend 可能要求不同 layout；必须由 engine core 汇总所有 backend 后再定一套统一布局。

这仍会影响：

```text
slot mapping
block table
attention metadata
KV connector
CUDA Graph capture
```

---

## 9. ROCm / CPU / XPU 的 attention 选择

### 9.1 ROCm

ROCm 平台逻辑在：`vllm/platforms/rocm.py`

候选优先级由：

```python
def _get_backend_priorities(use_mla, use_sparse, use_kv_connector=False)
```

给出：

```text
sparse → ROCM_AITER_MLA_SPARSE

MLA:
  aiter MLA 可用 → ROCM_AITER_MLA → TRITON_MLA → ROCM_AITER_TRITON_MLA
  否则 → TRITON_MLA

非 MLA:
  ROCM_ATTN（有 KV connector 时跳过）
  → ROCM_AITER_FA（AITER MHA 可用时）
  → ROCM_AITER_UNIFIED_ATTN（AITER 可用时）
  → ROCM_AITER_UNIFIED_ATTN（RDNA + AITER，rdna4 时插到最前）
  → TRITON_ATTN → TURBOQUANT → ROCM_OCTAVE → ULTRAQUANT
```

位置：`vllm/platforms/rocm.py` 的 `_get_backend_priorities()`

`get_valid_backends()` 还有两处 ROCm 特判：

```text
encoder-decoder 模型移除 ROCM_ATTN（其 legacy layout 与 encoder 不兼容）
gfx1201 / gfx1100 上把 TRITON_ATTN 与 ROCM_ATTN 交换（fp8_e5m2 除外）
```

此外 `_uses_turboquant()` / `_uses_ultraquant()` 会识别 `turboquant_*` 和 `ultraquant_4bit` KV cache dtype。

### 9.2 CPU

CPU 平台入口：`vllm/platforms/cpu.py` 的 `get_attn_backend_cls()`

行为：

```text
sparse → NotImplementedError
MLA：kv_cache_dtype 只允许 None / auto / bfloat16 / float16；
     x86 且 AMX 可用时优先 AMX_MLA（除非显式要求 CPU_MLA），否则 CPU_MLA
非 MLA：显式指定非 CPU_ATTN 会打 info 日志；
        CPU_ATTN 不支持该 kv_cache_dtype 时抛 ValueError；否则 CPU_ATTN
```

CPU fallback 更关注 correctness 和可运行性，性能模型与 CUDA 完全不同。

### 9.3 XPU

XPU 平台逻辑在：`vllm/platforms/xpu.py` 的 `get_attn_backend_cls()`

行为：

```text
kv_cache_dtype 为 turboquant_* → TURBOQUANT
use_sparse → XPU_MLA_SPARSE
use_mla → TRITON_MLA（显式指定）或 FLASH_ATTN_MLA；
          FLASH_ATTN_MLA 验证失败时 info 日志后回退 TRITON_MLA
显式 TRITON_ATTN / XPU_ATTN → 对应 backend
use_batch_invariant → TRITON_ATTN（显式 FLASH_ATTN 时 warning）
use_mm_prefix → TRITON_FLASH_ATTN 或 TRITON_ATTN（显式 FLASH_ATTN 时 warning）
dtype == float32 → TRITON_ATTN
其余 → FlashAttention
```

---

## 10. sampling backend selection

sampling 的 top-k / top-p backend 不走 AttentionBackendEnum。当前实现里没有 `TopKTopPSampler` 类，`Sampler` 在构造时探测后端、每个 step 再决定是否走融合路径。

位置：`vllm/v1/worker/gpu/sample/sampler.py` 的 `Sampler.__init__()`

初始化时：

```text
self.use_flashinfer = (not return_sampling_mask) and flashinfer_sampler_supported()
self.use_xpu_sampler = (
    not return_sampling_mask
    and not use_fp64_gumbel
    and xpu_sampler_supported()
)
```

每个 step 再算：

```text
fused_sampler_eligible =
    有 top_k 或 top_p
    且本 step 不需要返回 processed logits / processed logprobs
    且没有 greedy 请求
    且没有显式 seed 请求
```

只有 `fused_sampler_eligible` 且 `use_flashinfer` / `use_xpu_sampler` 时才走融合采样；否则：

```text
apply_top_k_top_p(logits, k, p)
  → gumbel_sample(...)
```

### 10.1 FlashInfer sampler 的 fallback 条件

`flashinfer_sampler_supported()` 会检查：

```text
必须是 CUDA；
VLLM_USE_FLASHINFER_SAMPLER 不能关闭；
FlashInfer kernels 必须可用；
FlashInferBackend 支持当前 compute capability；
SM 数必须大于 16；
FlashInfer 能为当前 GPU / CUDA 工具链 JIT 编译；
用户强制开启但不支持时抛 RuntimeError；
默认场景不支持则 warning 后 fallback。
```

位置：`vllm/v1/sample/ops/topk_topp_sampler.py` 的 `flashinfer_sampler_supported()`

运行时还有一层限制：`logprobs_mode` 为 processed 模式且本 step 要返回这些 logprobs 时，`fused_sampler_eligible` 为假，不会使用 FlashInfer。

### 10.2 XPU sampler

`xpu_sampler_supported()` 要求平台是 XPU 且 `VLLM_XPU_USE_SAMPLER_KERNEL` 打开。`xpu_sample()` 调 `torch.ops.vllm.xpu_topk_topp_sampler`；因为它只从设备默认 generator 取噪声，`use_fp64_gumbel` 打开时被禁用，有显式 seed 请求时也因 `fused_sampler_eligible` 为假而不用。

位置：`vllm/v1/sample/ops/topk_topp_sampler.py` 的 `xpu_sampler_supported()` / `xpu_sample()`

### 10.3 Triton / CPU / PyTorch top-k top-p fallback

`apply_top_k_top_p(logits, k, p)` 的分支：

```text
p、k 都为空 → 直接返回
HAS_TRITON 且 topk_topp_triton.is_supported(vocab_size) → Triton
CPU 且架构为 X86 / ARM / POWERPC / S390X → apply_top_k_top_p_cpu
其他 → apply_top_k_top_p_pytorch
```

位置：`vllm/v1/sample/ops/topk_topp_sampler.py` 的 `apply_top_k_top_p()`

`is_supported(vocab_size)` 要求 `1 < vocab_size < 1<<20` 且设备在受支持列表，没有 batch size 阈值。

位置：`vllm/v1/sample/ops/topk_topp_triton.py` 的 `is_supported()`

---

## 11. quantization backend selection

量化 backend 入口是：

```python
def get_quantization_config(quantization: str) -> type[QuantizationConfig]
```

位置：`vllm/model_executor/layers/quantization/__init__.py` 的 `get_quantization_config()`

它把字符串量化方法映射到 config class：

```text
awq / awq_marlin / auto_awq → AutoAWQConfig
fp8 → Fp8Config
w4afp8 → W4AFP8Config
fbgemm_fp8 → FBGEMMFp8Config
auto_gptq / gptq / gptq_marlin → AutoGPTQConfig
compressed-tensors → CompressedTensorsConfig
experts_int8 → ExpertsInt8Config
quark → QuarkConfig
moe_wna16 → MoeWNA16Config
torchao → TorchAOConfig
inc → INCConfig
mxfp4 → Mxfp4Config
gpt_oss_mxfp4 → GptOssMxfp4Config
modelopt / modelopt_fp4 / modelopt_mxfp8 / modelopt_int8 / modelopt_mixed → ModelOpt*Config
mxfp8 → ModelOptMxFp8Config（checkpoint 方法名）
humming → HummingConfig
deepseek_v4_fp8 → DeepseekV4FP8Config / DeepseekV41FP8Config（按平台）
inkling2 → Inkling2QuantConfig
online → OnlineQuantizationConfig
online shorthands（fp8_per_tensor 等）→ OnlineQuantizationConfig
```

位置：`vllm/model_executor/layers/quantization/__init__.py` 的 `method_to_config`

注意 `bitsandbytes` 已不在映射表中；`awq_marlin` 现在也映射到 `AutoAWQConfig`，具体选 Marlin 还是别的 kernel 由 config/method 继续决定。

这一步只解决“用哪个 QuantizationConfig”，真正每层用哪个 kernel 还要由 config / method 继续决定。

量化 fallback 常见发生点：

```text
- checkpoint 的 quant_method 和用户 --quantization 不一致；
- platform.supported_quantization 不支持该方法；
- group_size / pack_factor / weight bits 不满足 kernel 要求；
- dtype 或 compute capability 不支持 Marlin / CUTLASS / scaled_mm；
- layer 类型不支持量化 method，退回未量化或报错；
- MoE / LoRA / TP 组合受限。
```

---

## 12. quantization selection 和平台能力

`register_quantization_config()` 会在注册自定义 quantization method 时同步更新平台支持列表：

```python
if sq := current_platform.supported_quantization:
    sq.append(quantization)
```

位置：`vllm/model_executor/layers/quantization/__init__.py` 的 `register_quantization_config()`

这说明量化方法不是只由 Python config 决定，还要看当前平台声明是否支持。

不同 quant config 内部通常还会继续检查：

```text
get_min_capability()
get_supported_act_dtypes()
get_quant_method(layer, prefix)
override_quantization_method(...)
```

位置：`vllm/model_executor/layers/quantization/base_config.py` 的 `QuantizationConfig`

这些检查会决定最终使用：

```text
Marlin
AWQ Triton
CUTLASS scaled mm
DeepGEMM
torchao
custom CUDA op
PyTorch fallback
```

---

## 13. MoE / linear backend selection

MoE 和 linear 的后端选择集中在：

```text
vllm/config/kernel.py
vllm/model_executor/layers/fused_moe/
vllm/model_executor/layers/quantization/*moe*
vllm/_custom_ops.py
```

`KernelConfig.moe_backend` 接受 `"auto"` 或具体名字：

```text
triton / batched_triton / triton_unfused
deep_gemm / deep_gemm_mega_moe
cutlass
flashinfer_trtllm / flashinfer_cutlass / flashinfer_cutedsl / flashinfer_b12x
flashinfer_moe_ep_cutedsl / flashinfer_moe_ep_mega_deep_gemm
b12x / marlin / humming / hpc / emulation
aiter / aiter_mega_moe / aiter_triton_mxfp4_bf16 / aiter_triton_mxfp4_mxfp4
aiter_flydsl_mxfp4_bf16 / aiter_triton_mxfp8_mxfp8
flydsl / rdna3 / rdna3_int4_int8
```

位置：`vllm/config/kernel.py` 的 `InTreeMoEBackend` / `KernelConfig.moe_backend`

`validate_moe_backend()` 会拒绝既不在内置列表、也不在 `current_platform.get_moe_backends()` 里的名字；`set_platform_defaults()` 还会调用 `bind_passthrough_all2all_backend()` 处理 FlashInfer MoE-EP 这类自己负责 dispatch/combine 的 backend（把 `all2all_backend` 绑定为 `passthrough`，并拒绝与之冲突的组合）。

`KernelConfig.linear_backend` 用同样的方式选择 linear GEMM kernel（`cutlass`、`flashinfer_*`、`deep_gemm`、`marlin`、`humming`、`triton`、`torch`、`aiter`、`machete`、`fbgemm`、`conch`、`exllama`、`emulation`、`xpu`、`xpu_woq` 等），并支持 `linear_backend_per_quant` 按量化方式覆盖。

MoE 的 backend 选择维度通常比 dense linear 更多：

```text
num_experts
top_k
hidden size / intermediate size
dtype
quantization method
expert parallel / tensor parallel
all2all backend
grouped topk 是否启用
fused shared experts 是否启用
平台 CUDA / ROCm / XPU
```

MoE fallback 的风险通常是性能，而不是语义：同样的路由和专家计算可以由不同 kernel 完成，但吞吐差异很大。

---

## 14. 基础算子 backend selection

基础算子包括：

```text
RMSNorm / LayerNorm
SiluMul / GeluAndMul
RoPE / M-RoPE
scaled activation
cache reshape / KV cache copy
```

它们经过两层分派：

```text
CustomOp：按平台选 forward_cuda / forward_hip / forward_xpu / forward_cpu / forward_native
vllm.ir：在同一 forward 内按 provider 优先级选具体 kernel
```

IR provider 实现来自：

```text
vllm/ir/ops/layernorm.py、rotary_embedding.py、activation.py   （op 定义 + native）
vllm/kernels/vllm_c.py                                        （torch.ops._C）
vllm/kernels/oink_ops.py                                      （torch.ops.oink）
vllm/kernels/aiter_ops.py                                     （ROCm AITER）
vllm/kernels/triton/activation.py                             （Triton）
```

优先级在 worker 初始化时由 `KernelConfig.ir_op_priority.set_default()` 安装，默认值由 `current_platform.get_default_ir_op_priority(vllm_config)` 提供。

选择维度包括：

```text
current_platform
provider 的 supported（平台/硬件是否可用）
provider 的 supports_args（shape / dtype / stride / variance_size）
HAS_TRITON
是否处于 Inductor 编译（编译时优先 native）
是否启用 ROCm aiter 相关 env flag
是否启用 VLLM_USE_OINK_OPS
```

这类算子如果 fallback 到 torch，通常不会改变结果，但可能增加 kernel launch 数量和内存带宽压力。

---

## 15. optional dependency import 是 fallback 的常见原因

很多 backend 是 lazy import 的。典型例子：

```python
backend_class = backend.get_class()
```

位置：`vllm/v1/attention/backends/registry.py` 的 `AttentionBackendEnum.get_class()`

它最终调用 `vllm/utils/import_utils.py` 的 `resolve_obj_by_qualname()`。

如果导入失败：

```text
ImportError / OSError → 当前 backend 无效 → 尝试下一个候选
```

位置：`vllm/platforms/cuda.py` 的 `get_valid_backends()`

sampling 的 FlashInfer 也是 lazy import：`flashinfer_sample()` 内部才 `import flashinfer`，`flashinfer_sampler_supported()` 用 `has_flashinfer()` 判断 kernel 是否可用。

所以看到 fallback 时，要区分：

```text
依赖没装；
依赖装了但硬件不支持；
依赖支持但当前 shape / dtype 不支持；
用户 env flag 主动禁用。
```

---

## 16. env flags 如何影响 backend

常见 env flag 包括：

```text
VLLM_USE_FLASHINFER_SAMPLER
VLLM_XPU_USE_SAMPLER_KERNEL
VLLM_ROCM_USE_AITER
VLLM_ROCM_USE_AITER_MLA
VLLM_ROCM_USE_AITER_MHA
VLLM_ROCM_USE_AITER_LINEAR
VLLM_ROCM_USE_AITER_RMSNORM
VLLM_ROCM_USE_AITER_TRITON_ROPE
VLLM_USE_OINK_OPS
VLLM_BATCH_INVARIANT
```

这些 flag 可能影响：

```text
候选 backend 列表；
是否允许某个 optimized kernel；
是否走 batch invariant mode；
是否启用 aiter / Triton / FlashInfer / oink；
不支持时是 warning fallback 还是直接 error。
```

注意 attention backend 不再通过 `VLLM_ATTENTION_BACKEND` 选择，而是走 `AttentionConfig.backend` / `--attention-backend` 与 `backend_per_kind`。

需要注意：

```text
显式指定 backend 通常更严格；
自动选择 backend 通常会继续尝试 fallback。
```

---

## 17. fallback 是正常兼容还是性能问题

可以用下面标准判断。

### 17.1 正常兼容

```text
CPU / XPU 平台使用本平台 backend；
小 batch 采样使用 gumbel + PyTorch top-k/top-p；
没有 top-k / top-p 时融合 sampler 不启用；
有显式 seed 或 greedy 请求，融合 sampler 不启用；
模型 shape 不满足特定 kernel 要求，自动选择另一个 backend。
```

这类 fallback 不一定需要处理。

### 17.2 可能是性能问题

```text
CUDA 上 attention 没有选到 FlashAttention / FlashInfer / Triton；
量化模型没有走 Marlin / CUTLASS / scaled_mm；
MoE 没有走 fused kernel 或指定 backend；
top-p 大 batch 走 PyTorch sort；
logprobs 模式导致融合 sampler 禁用；
block_size 人工设置排除了高优先级 backend；
IR provider 优先级落到 native。
```

这类需要结合 profiler、日志和吞吐指标判断。

### 17.3 需要修配置或环境

```text
用户显式指定 backend 但 validate_configuration 失败；
optional dependency ImportError；
compute capability 不满足最低要求；
quantization method 在当前平台不支持；
moe_backend / linear_backend 名字不在允许列表；
自定义 backend 没有 register；
compile_sizes 和 cudagraph padding 冲突。
```

这类通常会报错或明确 warning。

---

## 18. 如何确认实际 backend

### 18.1 attention

看日志（多数是 debug 级别，需要打开 debug logging）：

```text
Using X attention backend out of potential backends: [...]
Some attention backends are not valid ... Reasons: {...}
--block-size N precluded higher-priority backend(s) ...
```

相关位置：

```text
vllm/platforms/cuda.py          get_attn_backend_cls()
vllm/v1/attention/selector.py   _cached_get_attn_backend()
```

### 18.2 sampling

看日志：

```text
Using FlashInfer for top-p & top-k sampling.
FlashInfer top-p/top-k sampling unavailable ...; falling back.
FlashInfer top-p/top-k sampling disabled via VLLM_USE_FLASHINFER_SAMPLER=0.
Using the fused XPU kernel for top-p & top-k sampling.
```

相关位置：`vllm/v1/sample/ops/topk_topp_sampler.py`

### 18.3 quantization

看模型加载日志、quant config、layer 类型和 profiler kernel name。

重点确认：

```text
quant_method
实际 QuantizationConfig
linear layer 的 quant_method
权重参数名：qweight / scales / qzeros / weight_scale 等
profiler 里是否出现 marlin / cutlass / scaled_mm / deep_gemm / aiter / triton kernel
```

### 18.4 MoE

看 profiler kernel name 和 fused_moe 相关日志：

```text
fused_moe
grouped_topk
cutlass_moe
marlin_moe
deep_gemm
flashinfer
aiter_moe
all2all dispatch / combine
```

---

## 19. backend fallback 与 CUDA Graph 的关系

backend selection 会影响 CUDA Graph：

```text
有些 attention backend 支持 full cudagraph；
有些只能 piecewise；
有些动态 shape / 动态 metadata 会迫使 runtime mode NONE；
fallback 到 torch op 可能引入 graph break 或额外 allocation；
backend 支持的 KV cache layout 会影响 slot mapping 和 capture shape。
```

`GPUModelRunner` 初始化时会结合 attention metadata builder 给出的 cudagraph 支持能力解析模式：

```python
cg_support = builder.get_cudagraph_support(vllm_config, kv_cache_spec)
cudagraph_mode = self.compilation_config.resolve_cudagraph_mode_and_sizes(...)
```

位置：`vllm/v1/worker/gpu/attn_utils.py` 的 `get_cudagraph_support` 调用；`vllm/v1/worker/gpu/model_runner.py` 的 `resolve_cudagraph_mode_and_sizes` 调用

所以 backend selection 和 cudagraph mode 是互相约束的：

```text
先选 attention backend；
再看 backend 支持哪些 cudagraph mode；
再初始化 cudagraph dispatcher 的 capture keys。
```

---

## 20. 一个完整 attention backend 选择时间线

```text
1. 模型层创建 attention module；
2. 调 get_attn_backend(head_size, dtype, kv_cache_dtype, ...)
3. 从 vllm_config 推导 block_size / use_kv_connector / use_non_causal / pcp / dcp 等；
4. 构造 AttentionSelectorConfig；
5. 读取 vllm_config.attention_config.backend，必要时按 backend_per_kind 覆盖；
6. current_platform.get_attn_backend_cls(backend, attn_selector_config, num_heads)；
7. 如果用户指定 backend，先 validate 指定 backend，失败抛 ValueError；
8. 如果未指定，生成候选优先级列表；
9. 对每个候选 lazy import + validate_configuration；
10. 选择优先级最高的有效 backend；
11. 返回 backend class 给 attention layer 使用；
12. KV cache layout 由 engine core 汇总所有 backend 后统一确定。
```

---

## 21. 一个完整 sampling backend 选择时间线

```text
1. ModelRunner 创建 Sampler；
2. Sampler 初始化时调用 flashinfer_sampler_supported() / xpu_sampler_supported()；
3. 固定 self.use_flashinfer / self.use_xpu_sampler；
4. 每个 step 由 SamplingStates 判断本 batch 的 top_k / top_p / greedy / explicit seed；
5. 计算 fused_sampler_eligible；
6. 可用且 eligible → flashinfer_sample 或 xpu_sample；
7. 否则 → apply_top_k_top_p（Triton / CPU / PyTorch）+ gumbel_sample；
8. 需要 logprobs 时 compute_topk_scores；
9. 返回 sampled token 和可选 logprobs。
```

---

## 22. 容易疑惑的点

### 22.1 fallback 是否一定代表错误？

不是。自动 backend selection 的目标就是在当前配置下选一个可运行实现。只有当 fallback 导致明显性能退化，或用户显式要求某 backend 却失败时，才需要重点处理。

### 22.2 用户显式指定 backend 会自动回退吗？

attention 场景下通常不会静默回退。指定 backend 无效（validate 失败或 import 失败）会抛 `ValueError`，因为这说明用户明确要求了某实现。

位置：`vllm/platforms/cuda.py` 的 `get_attn_backend_cls()`

### 22.3 为什么同一模型换 GPU 后 backend 变了？

因为 compute capability 会改变候选优先级和 validate 结果。例如 Blackwell（major 10）上非 MLA 默认 FlashInfer 优先，其他 CUDA 上 FlashAttention 优先；MLA 的 sparse 组合也按 capability 分 SM100 / SM120 / 其他三支。

### 22.4 为什么打开 logprobs 会影响 sampler backend？

融合 sampler 不能返回 post-top-k/top-p 的 logits/logprobs。所以当 `logprobs_mode` 属于 processed 模式、且本 step 要为某些请求返回这些 logprobs 时，`fused_sampler_eligible` 为假，会回退到 `apply_top_k_top_p + gumbel_sample`。

位置：`vllm/v1/worker/gpu/sample/sampler.py` 的 `Sampler.sample()`；`vllm/v1/sample/ops/topk_topp_sampler.py` 的 `flashinfer_sampler_supported()` docstring

### 22.5 为什么 block size 会影响 attention backend？

某些 backend 只支持特定 block size。用户指定 `--block-size` 时，selector 会把 `block_size` 传进 `validate_configuration`，不支持该 block size 的 backend 被判为 invalid，可能排除更快 backend 并打印 warning。

---

## 23. 总结

backend selection 可以压缩为：

```text
config / env / platform
  → selector config
  → candidate priority list
  → validate dtype / shape / capability / dependency
  → selected backend class
  → kernel execution
  → fallback warning or error
```

如果只记住一句话：

```text
vLLM 的 backend 选择是分算子族进行的能力匹配系统：attention 走平台 registry 和 validate_configuration，sampling 在 Sampler 内按平台和 step 条件分派，quantization / MoE / linear 由各自 config 和 kernel 条件继续细分，基础算子则先过 CustomOp、再过 vllm.ir 的 provider 优先级。
```
