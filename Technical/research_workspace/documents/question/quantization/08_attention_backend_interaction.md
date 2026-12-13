# 08. 量化如何影响 attention backend？

源码位置：

- `vllm/v1/attention/selector.py`
- `vllm/v1/attention/backend.py`
- `vllm/v1/attention/backends/registry.py`
- `vllm/v1/attention/backends/flash_attn.py`
- `vllm/v1/attention/backends/flashinfer.py`
- `vllm/v1/attention/backends/triton_attn.py`
- `vllm/v1/attention/backends/turboquant_attn.py`
- `vllm/v1/attention/backends/utils.py`
- `vllm/v1/kv_cache_interface.py`
- `vllm/v1/kv_cache_layout.py`
- `vllm/model_executor/layers/attention/attention.py`
- `vllm/model_executor/layers/quantization/kv_cache.py`
- `vllm/platforms/cuda.py`
- `vllm/platforms/interface.py`

本问题关注：KV cache dtype、KV scale、per-token-head scale、NVFP4 / TurboQuant 这类特殊 KV cache layout、MLA / sparse MLA、head size、block size、backend 能力声明如何共同决定 attention backend 选择；以及选中 backend 后，量化 KV cache 如何在 forward 中写入、读取和传递 scale。

---

## 1. 一句话回答

量化会把 attention backend 选择从“哪个 backend 最快”变成：

```text
哪个 backend：
  1. 支持当前模型 dtype；
  2. 支持当前 kv_cache_dtype；
  3. 支持当前 head_size / block_size；
  4. 支持当前 attention 形态（普通 / MLA / sparse / sliding window / sink / non-causal）；
  5. 支持当前 KV cache scale 形式；
  6. 支持当前 KV cache layout；
  7. 在这些约束下优先级最高。
```

核心结论：

```text
KV cache 量化直接参与 backend selection；
权重量化通常不直接选择 attention backend；
但量化 checkpoint 可能携带 KV cache scheme / scale，从而间接影响 attention backend。
```

可以先记：

```text
FP16 / BF16 KV cache：
  FlashAttention / FlashInfer / Triton 都可能可选。

FP8 KV cache：
  需要 backend 支持 fp8 cache dtype 和 k/v scale。

per-token-head KV scale：
  需要 backend 显式 supports_per_head_quant_scales()。

NVFP4 KV cache：
  基本走 FlashInfer + TRTLLM / Blackwell 相关路径。

TurboQuant KV cache：
  走 TurboQuantAttentionBackend，使用专用 packed K+V cache layout。
```

---

## 2. 总体链路

attention backend 选择发生在 Attention layer 初始化阶段。

主链路是：

```text
Attention.__init__()
  → 解析 cache_config.cache_dtype
  → 询问 quant_config.get_kv_cache_dtype(prefix)
  → 处理 quant_config.kv_cache_scheme
  → 处理 kv_cache_dtype_skip_layers
  → get_attn_backend(...)
  → AttentionSelectorConfig
  → current_platform.get_attn_backend_cls(...)
  → backend.validate_configuration(...)
  → 选择最高优先级可用 backend
  → backend.get_impl_cls()
  → impl.forward(...)
```

对应源码：

- `vllm/model_executor/layers/attention/attention.py` 的 `Attention.__init__()`
- `vllm/v1/attention/selector.py` 的 `get_attn_backend()` / `_cached_get_attn_backend()`
- `vllm/platforms/cuda.py` 的 `CudaPlatformBase.get_attn_backend_cls()`
- `vllm/v1/attention/backend.py` 的 `AttentionBackend.validate_configuration()`

量化相关字段主要进入这里：

```text
kv_cache_dtype
use_per_head_quant_scales
use_mla
use_sparse
head_size
block_size
attn_type
has_sliding_window
```

---

## 3. Attention layer 里量化信息如何进入 backend selector

### 3.1 kv_cache_dtype 的来源

在 `Attention.__init__()` 中，KV cache dtype 先来自：

```text
cache_config.cache_dtype
```

如果没有 cache_config，则默认为：

```text
auto
```

之后如果 `quant_config` 不为空且仍为 `auto`，会调用：

```python
quant_config.get_kv_cache_dtype(prefix)
```

用 checkpoint 声明的 dtype 覆盖。

位置：`vllm/model_executor/layers/attention/attention.py` 的 `Attention.__init__()`

### 3.2 checkpoint 的 kv_cache_scheme 可以把 auto 改成 fp8

如果 quant_config 中带有：

```text
kv_cache_scheme
```

并且当前 `kv_cache_dtype == "auto"`，Attention 会把它改成：

```text
fp8
```

并把 `cache_config.cache_dtype` 同步为 `fp8`。

位置：`vllm/model_executor/layers/attention/attention.py` 的 `Attention.__init__()`

同时 `kv_cache_scheme["strategy"] == "attn_head"` 会打开：

```text
use_per_head_quant_scales = True
```

这说明：

```text
即使用户没有显式传 --kv-cache-dtype，
量化 checkpoint 也可能通过 kv_cache_scheme 让 Attention 走 FP8 KV cache。
```

### 3.3 kv_cache_dtype_skip_layers 可以局部跳过 KV cache 量化

如果配置了：

```text
cache_config.kv_cache_dtype_skip_layers
```

Attention 会按 layer index 或 sliding_window 类型跳过量化 KV cache。

跳过后：

```text
kv_cache_dtype = "auto"
```

位置：`vllm/model_executor/layers/attention/attention.py` 的 `Attention.__init__()`

这意味着：

```text
同一个模型里，不同 attention layer 可能使用不同 KV cache dtype。
```

这会进一步影响 KV cache spec、page size、backend 支持和 cache 分组。

---

## 4. get_attn_backend() 的输入是什么

`get_attn_backend()` 定义在：`vllm/v1/attention/selector.py`

签名：

```python
get_attn_backend(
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

然后构造：

```python
AttentionSelectorConfig
```

位置：`vllm/v1/attention/selector.py`

除了上面这些参数，它还会从全局配置补入：

```text
block_size：仅当用户显式指定 --block-size 时非空
use_non_causal：来自 attention_config.use_non_causal
use_batch_invariant：来自 VLLM_BATCH_INVARIANT
use_kv_connector：来自 kv_transfer_config.is_kv_transfer_instance
use_pcp / use_dcp：来自 parallel_config
use_rswa：来自 model_config.rswa_window
use_hisparse：来自 attention_config.hisparse_config
use_adaptive_verification：来自 speculative_config
```

这个 config 里和量化最相关的是：

```text
kv_cache_dtype：
  当前 KV cache 的 dtype / 量化格式。

use_per_head_quant_scales：
  是否使用 per-head / per-token-head scale。

use_mla：
  是否是 MLA attention。

use_sparse：
  是否是 sparse attention。

block_size：
  用户显式 block size 会参与 backend 校验。
```

注意：

```text
selector 不直接看 quantization="awq" / "gptq"；
它主要看 Attention 实际需要的 KV cache dtype 和 attention 形态。
```

另外 `attention_config.backend_per_kind` 可以按 `KVCacheSpecKind` 覆盖某个 KV group 的 backend；selector 用 `get_attn_spec_kind()` 把 `use_mla` / `has_sliding_window` / `attn_type` 映射成 kind。

---

## 5. backend 能力声明在哪里

所有 attention backend 都继承：

```python
AttentionBackend
```

位置：`vllm/v1/attention/backend.py`

它提供一组能力声明：

```text
supported_dtypes
supported_kv_cache_dtypes
supported_kv_cache_layouts()
get_supported_kernel_block_sizes()
get_supported_kernel_block_sizes_for_layers()
supports_head_size()
supports_head_size_v()
supports_dtype()
supports_kv_cache_dtype()
supports_block_size()
supports_per_head_quant_scales()
supports_compute_capability()
supports_attn_type()
supports_combination()
supports_sliding_window()
supports_rswa()
supports_non_causal()
supports_batch_invariance()
supports_kv_connector()
supports_hisparse()
supports_pcp()
supports_dcp()
is_mla()
is_sparse()
customize_spec()
```

其中和量化最相关的是：

```text
supported_kv_cache_dtypes
supports_kv_cache_dtype()
supports_per_head_quant_scales()
supported_kv_cache_layouts()
customize_spec()
```

`customize_spec()` 是量化布局的落点：backend 在这里修改 `AttentionSpec` 的 `state_content_bytes` / `num_head_slots`，从而决定 per-token-head、NVFP4、TurboQuant 等格式的 page 内容。

---

## 6. validate_configuration 如何过滤 backend

`AttentionBackend.validate_configuration()` 是 backend selection 的统一过滤器。

位置：`vllm/v1/attention/backend.py` 的 `AttentionBackend.validate_configuration()`

它会检查：

```text
1. head_size 是否支持；
2. model dtype 是否支持；
3. kv_cache_dtype 是否支持；
4. block_size 是否支持；
5. mm_prefix 是否支持；
6. MLA / non-MLA 是否匹配；
7. sink attention 是否支持；
8. sparse / non-sparse 是否匹配；
9. per-head quant scales 是否支持；
10. compute capability 是否支持；
11. attention type 是否支持；
12. sliding window / R-SWA / non-causal 是否支持；
13. batch invariance / KV connector / HiSparse / PCP / DCP 是否支持；
14. adaptive verification 所需的 device-cpu query lens 能力是否支持；
15. backend 自定义 supports_combination() 是否拒绝该组合。
```

量化相关失败原因通常是：

```text
kv_cache_dtype not supported
per-head quant scales not supported
compute capability not supported
block_size not supported
```

这也是为什么同一个模型在不同 GPU、不同 `--kv-cache-dtype` 下会选到不同 backend。

---

## 7. CUDA 平台如何给 backend 排优先级

CUDA 平台入口是：

```python
CudaPlatformBase.get_attn_backend_cls(...)
```

位置：`vllm/platforms/cuda.py`

流程是：

```text
1. 如果用户显式指定 backend，先只校验它；
2. 如果指定 backend 不合法，直接报错；
3. 如果未指定，则调用 get_valid_backends()；
4. get_valid_backends() 调用 _get_backend_priorities() 枚举候选；
5. 对每个 backend 调 validate_configuration()；
6. 选择合法 backend 中优先级最高的那个。
```

对应源码：`vllm/platforms/cuda.py` 的 `CudaPlatformBase.get_valid_backends()` / `CudaPlatformBase.get_attn_backend_cls()`

### 7.1 非 MLA 普通 attention 的优先级

在 CUDA 上，`_get_backend_priorities()` 对非 MLA 情况返回：

Blackwell / compute capability major 10 且 causal：

```text
FLASHINFER
FLASH_ATTN
TRITON_ATTN
FLEX_ATTENTION
TURBOQUANT
```

开启 mm_prefix 时，TRITON_FLASHINFER 会插到最前面。

其他情况（非 major 10，或 major 10 但 non-causal）：

```text
FLASH_ATTN
FLASHINFER
TRITON_ATTN
FLEX_ATTENTION
TURBOQUANT
```

major 9 且开启 mm_prefix 时，TRITON_FLASH_ATTN 会插到最前面。

位置：`vllm/platforms/cuda.py` 的 `_get_backend_priorities()`

### 7.2 MLA 的优先级

如果 `use_mla=True`，候选变成 MLA backend。

major 10：

```text
FLASHINFER_MLA
TOKENSPEED_MLA
CUTLASS_MLA
FLASH_ATTN_MLA
FLASHMLA
TRITON_MLA
+ sparse 子列表
```

其中 sparse 子列表在量化 KV cache 下是：

```text
FLASHINFER_MLA_SPARSE
FLASHMLA_SPARSE
```

BF16 KV cache 且 `num_heads <= 16` 时是：

```text
FLASH_ATTN_MLA_SPARSE_FA4
FLASHINFER_MLA_SPARSE
FLASHMLA_SPARSE
```

否则是：

```text
FLASHMLA_SPARSE
FLASHINFER_MLA_SPARSE
```

major 12：

```text
TRITON_MLA
FLASHINFER_MLA_SPARSE_SM120
```

其他 CUDA GPU：

```text
FLASH_ATTN_MLA
FLASHMLA
FLASHINFER_MLA
TRITON_MLA
+ sparse 尾部
```

`head_size == 512` 时，FLASHINFER_MLA_SPARSE_SM90 会放到 sparse 尾部最前。

位置：`vllm/platforms/cuda.py` 的 `_get_backend_priorities()`

### 7.3 量化 KV cache 会改变 MLA sparse 优先级

在 major 10 + MLA sparse 场景：

```text
kv_cache_dtype 是量化 KV cache
  → FLASHINFER_MLA_SPARSE / FLASHMLA_SPARSE 排在最前
```

这说明 KV cache 量化不只是“某个 backend 支不支持”，还会影响候选优先级。

---

## 8. KV cache quant mode 如何表示

KV cache 量化模式定义在：`vllm/v1/kv_cache_interface.py` 的 `KVQuantMode`

核心枚举：

```text
KVQuantMode.NONE
KVQuantMode.FP8_PER_TENSOR
KVQuantMode.INT8_PER_TOKEN_HEAD
KVQuantMode.FP8_PER_TOKEN_HEAD
KVQuantMode.INT4_PER_TOKEN_HEAD
KVQuantMode.NVFP4
KVQuantMode.TURBOQUANT_K8V4
KVQuantMode.TURBOQUANT_4BIT_NC
KVQuantMode.TURBOQUANT_K3V4_NC
KVQuantMode.TURBOQUANT_3BIT_NC
KVQuantMode.NVFP4_DS_MLA
KVQuantMode.ULTRAQUANT_4BIT
KVQuantMode.OCTAVE_K3V4
KVQuantMode.OCTAVE_K3V3
KVQuantMode.OCTAVE_K3V3_COMPACT
KVQuantMode.CUSTOM
```

`get_kv_quant_mode()` 把字符串映射成枚举。

位置：`vllm/v1/kv_cache_interface.py` 的 `get_kv_quant_mode()`

规则是：

```text
注册了 handler              → handler.quant_mode()
int4_per_token_head         → INT4_PER_TOKEN_HEAD
int8_per_token_head         → INT8_PER_TOKEN_HEAD
fp8_per_token_head          → FP8_PER_TOKEN_HEAD
nvfp4_ds_mla                → NVFP4_DS_MLA
其他 nvfp4 前缀             → NVFP4
turboquant_ 前缀            → 按枚举名映射
octave_ 前缀                → 按枚举名映射
ultraquant_4bit             → ULTRAQUANT_4BIT
fp8 前缀                    → FP8_PER_TENSOR
其他                        → NONE
```

这个 mode 会进入：

```text
AttentionSpec.kv_quant_mode
backend impl.kv_quant_mode
kernel dispatch
page size 计算
```

---

## 9. KV cache spec 与 page size 如何受量化影响

`AttentionSpec` 定义在：`vllm/v1/kv_cache_interface.py`

它包含：

```text
num_kv_heads
head_size / head_size_v
dtype
kv_quant_mode
num_head_slots
state_content_bytes
page_size_padded
tokens_per_state
```

### 9.1 普通 KV cache page size

普通 full attention 的真实 page size 是：

```text
num_heads * num_states * state_content_size_bytes
```

其中：

```text
num_heads：默认 num_kv_heads
num_states：block_size / tokens_per_state，普通 attention 即 block_size
state_content_size_bytes：(head_size + head_size_v) * dtype_size
```

位置：`vllm/v1/kv_cache_interface.py` 的 `KVCacheSpec.unpadded_page_size_bytes` / `AttentionSpec.state_content_size_bytes`

一个 page 同时容纳 K 和 V，但不再依赖固定 leading `2` 维度。

### 9.2 per-token-head scale 会影响 page 内容

如果：

```text
kv_quant_mode.is_per_token_head
```

backend 在 `customize_spec()` 里覆盖 `state_content_bytes`。

以 Triton 为例：

```text
content = (head_size_k + head_size_v) * dtype_size + 2 * sizeof(float32)
```

位置：`vllm/v1/attention/backends/triton_attn.py` 的 `TritonAttentionBackend.customize_spec()`

原因是：

```text
per-token-head scale 虽然由 backend 在写 cache 时计算，
但存储位置就在 page 的每个 head slot 内，需要预算进 page size。
```

### 9.3 NVFP4 有特殊 packed 维度

如果：

```text
kv_quant_mode.is_nvfp4
```

`FlashInferBackend.customize_spec()` 会设置：

```text
num_head_slots = 2 * num_kv_heads
state_content_bytes = nvfp4_kv_cache_full_dim(head_size)
```

位置：`vllm/v1/attention/backends/flashinfer.py` 的 `FlashInferBackend.customize_spec()`

`nvfp4_kv_cache_full_dim()` 定义在 `vllm/utils/torch_utils.py`：

```text
head_size // 2 + head_size // 16
```

也就是说 NVFP4 不是简单把 head_size 除以 2，而是：

```text
packed fp4 data + fp8 block scales
```

K 和 V 各占一个 head slot，由 `NVFP4AttentionSpec` 再拆成 data / scale 分量。

---

## 10. KV cache layout：KVCacheLayout 如何影响 backend

KV cache layout 定义在：`vllm/v1/kv_cache_layout.py` 的 `KVCacheLayout`

逻辑形状统一是 `[L, B, H, N, C]`，枚举值是物理 stride 顺序：

```text
LBHNC
LBNHC
LHBNC
BLHNC
BLNHC
BHLNC
```

位置：`vllm/v1/kv_cache_layout.py` 的 `KVCacheLayout`

兼容旧名字：

```text
NHD → LBNHC
HND → LBHNC
```

位置：`vllm/config/cache.py` 的 `_LAYOUT_COMPAT_ALIASES`

layout 由 `resolve_kv_cache_layout()` 在 engine core 统一解析：

```text
1. cache_config 上已有 layout 时直接使用；
2. 收集每个 worker 的 backend supported_kv_cache_layouts()，取交集；
3. 以最多 worker 排在第一位的 layout 为优先；
4. 混合 HNC 形状时只保留 block-compact layout；
5. 显式 VLLM_KV_CACHE_LAYOUT 必须在候选集合内；
6. 否则采用 KV connector 的偏好（若在候选集合内）；
7. 最后取候选第一项。
```

位置：`vllm/v1/attention/backends/utils.py` 的 `resolve_kv_cache_layout()` / `get_supported_kv_cache_layouts()` / `get_kv_connector_cache_layout()`

某些 backend 通过 `supported_kv_cache_layouts()` 限制可选集合，例如：

```text
FlashInfer：
  major 10 返回 LBHNC / BLHNC；
  其他情况返回 get_flashinfer_kv_cache_layouts()，因为 FlashInfer 只认 NHD / HND 页。

CPU_ATTN：
  只支持 LBHNC。
```

对应源码：

- `vllm/v1/attention/backends/flashinfer.py` 的 `FlashInferBackend.supported_kv_cache_layouts()`
- `vllm/v1/attention/backends/cpu_attn.py` 的 `CPUAttentionBackend.supported_kv_cache_layouts()`

这说明量化格式如果只能被某个 backend 支持，也会间接要求某种 KV cache layout。

---

## 11. FlashAttention backend 与量化 KV cache

源码：`vllm/v1/attention/backends/flash_attn.py`

### 11.1 基础支持

`FlashAttentionBackend` 默认支持：

```text
auto
float16
bfloat16
fp8
fp8_e4m3
```

位置：`vllm/v1/attention/backends/flash_attn.py` 的 `FlashAttentionBackend.supported_kv_cache_dtypes`

### 11.2 FP8 KV cache 支持有限

`supports_kv_cache_dtype()` 会：

```text
fp8_e5m2：
  直接拒绝。

XPU：
  接受 FP8。

其他量化 dtype：
  调用 flash_attn_supports_kv_cache_dtype()。
```

`flash_attn_supports_kv_cache_dtype()` 的要求是：

```text
FP8 KV cache 必须使用 FA3，且设备 capability family 为 90；
或 FA4，且 family 为 90 / 100（family 90 还要求 head_size 在支持列表内）。
```

位置：`vllm/v1/attention/backends/fa_utils.py` 的 `flash_attn_supports_kv_cache_dtype()`

这意味着：

```text
同样是 fp8 KV cache，FlashAttention 不一定能用；
如果条件不满足，selector 会 fallback 到 FlashInfer / Triton 等 backend。
```

### 11.3 per-head quant scale 支持

FlashAttention 的：

```python
supports_per_head_quant_scales()
```

要求 FlashAttention version >= 3。

位置：`vllm/v1/attention/backends/flash_attn.py` 的 `FlashAttentionBackend.supports_per_head_quant_scales()`

### 11.4 KV cache update 不在 forward 内部

FlashAttentionBackend 声明：

```python
forward_includes_kv_cache_update = False
supports_kv_cache_update_bypass = True
```

位置：`vllm/v1/attention/backends/flash_attn.py` 的 `FlashAttentionBackend`

所以 Attention layer 会在 forward 前 / 中显式处理 KV cache 写入。

FlashAttention 的 `do_kv_cache_update()` 中会调用：

```text
reshape_and_cache_flash(..., kv_cache_dtype, layer._k_scale, layer._v_scale)
```

位置：`vllm/v1/attention/backends/flash_attn.py` 的 `FlashAttentionImpl.do_kv_cache_update()`

也就是说 FP8 KV cache 的写入需要带上：

```text
k_scale
v_scale
kv_cache_dtype
slot_mapping
```

---

## 12. TritonAttention backend 与量化 KV cache

源码：`vllm/v1/attention/backends/triton_attn.py`

### 12.1 支持的 KV cache dtype

TritonAttentionBackend 支持：

```text
auto
float16
bfloat16
fp8
fp8_e4m3
fp8_e5m2
int4_per_token_head
int8_per_token_head
fp8_per_token_head
```

位置：`vllm/v1/attention/backends/triton_attn.py` 的 `TritonAttentionBackend.supported_kv_cache_dtypes`

这说明 Triton 是普通 attention 中覆盖 KV cache 量化类型比较广的 backend。

### 12.2 per-token-head scale 路径

Triton 在初始化时记录：

```python
self._kv_quant_mode = get_kv_quant_mode(kv_cache_dtype)
self._is_per_token_head_quant = self._kv_quant_mode.is_per_token_head
```

位置：`vllm/v1/attention/backends/triton_attn.py` 的 `TritonAttentionImpl.__init__()`

在 impl 中维护：

```text
_k_scale_cache
_v_scale_cache
_is_per_token_head_quant
_kv_quant_mode
```

如果是 per-token-head quant，会调用：

```text
triton_reshape_and_cache_flash_per_token_head_quant(...)
```

位置：`vllm/v1/attention/backends/triton_attn.py` 的 `TritonAttentionImpl.do_kv_cache_update()`

这条路径与普通 FP8 per-tensor scale 不同：

```text
per-tensor scale：
  使用 layer._k_scale / layer._v_scale。

per-token-head scale：
  scale 内联在 KV page 的每个 head slot 内，由写 cache kernel 计算并写入。
```

### 12.3 普通量化 KV cache update

非 per-token-head 但仍是量化 KV cache 时，Triton 会调用：

```text
triton_reshape_and_cache_flash(..., kv_cache_dtype, layer._k_scale, layer._v_scale)
```

位置：`vllm/v1/attention/backends/triton_attn.py` 的 `TritonAttentionImpl.do_kv_cache_update()`

因此 Triton 的职责包括：

```text
1. 把本轮 key/value 按 slot_mapping 写入 KV cache；
2. 如果 KV cache 是 fp8/int8 等量化格式，写入时应用量化；
3. decode / prefill 时读取量化 cache 并使用对应 descale。
```

---

## 13. FlashInfer backend 与量化 KV cache

源码：`vllm/v1/attention/backends/flashinfer.py`

### 13.1 支持范围

FlashInfer backend 支持多种量化 KV cache，包括：

```text
fp8 / fp8_e4m3 / fp8_e5m2
nvfp4 / nvfp4_4over6
```

并且内部会把 vLLM 的字符串 dtype 转成 FlashInfer 需要的 dtype。

相关位置：`vllm/v1/attention/backends/flashinfer.py` 的 `FlashInferBackend.supported_kv_cache_dtypes`

### 13.2 FP8 KV cache 与 TRTLLM 路径

FlashInfer 里有专门的 TRTLLM 相关路径：

```text
trtllm_batch_context_with_kv_cache
trtllm_batch_decode_with_kv_cache
```

FP8 prefill 中，如果需要把 FP8 KV cache 转给 TRTLLM path，会使用：

```text
trtllm_prefill_attn_kvfp8_dequant(..., k_scale, v_scale)
```

位置：`vllm/v1/attention/backends/flashinfer.py` 的 `trtllm_prefill_attn_kvfp8_dequant()`

内部会执行：

```text
fp8_k * k_scale
fp8_v * v_scale
```

### 13.3 NVFP4 KV cache

FlashInfer 对 NVFP4 有特殊逻辑：

```text
kv_cache_dtype 以 nvfp4 开头
```

会设置：

```text
is_kvcache_nvfp4 = True
```

位置：`vllm/v1/attention/backends/flashinfer.py` 的 `FlashInferImpl.__init__()`

NVFP4 要求：

```text
trtllm-gen FP4 FMHA kernels
Blackwell / device capability family 100
FP4 data + FP8 block scales
```

`FlashInferBackend.supports_kv_cache_dtype()` 对 nvfp4 的要求是：

```text
FA2 路径上只接受 "nvfp4"；
否则要求 family 100 且 prefill / decode 都支持 TRTLLM attention。
```

NVFP4 和普通 FP8 最大区别是：

```text
普通 FP8：
  通常依赖 layer._k_scale / layer._v_scale。

NVFP4：
  KV cache 中还包含 packed fp4 data 和 block scales，
  decode / prefill 需要把 data 和 block scales 分开传入 kernel。
```

### 13.4 FlashInfer 也会消费 k/v scale

FlashInfer impl forward 中，量化 KV cache 会使用：

```text
layer._k_scale_float
layer._v_scale_float
layer._k_scale
layer._v_scale
```

这说明 backend 并不是只看 cache dtype，它还必须拿到 Attention layer 上已经准备好的 scale。

---

## 14. TurboQuant backend 与专用 KV cache layout

源码：`vllm/v1/attention/backends/turboquant_attn.py`

TurboQuant 是最明显的“量化格式决定 backend”的例子。

### 14.1 支持的 dtype

TurboQuantAttentionBackend 支持：

```text
turboquant_k8v4
turboquant_4bit_nc
turboquant_k3v4_nc
turboquant_3bit_nc
```

位置：`vllm/v1/attention/backends/turboquant_attn.py` 的 `TurboQuantAttentionBackend.supported_kv_cache_dtypes`

并且：

```python
supports_kv_cache_dtype(cls, kv_cache_dtype)
```

只接受 `turboquant_` 开头的 dtype。

位置：`vllm/v1/attention/backends/turboquant_attn.py` 的 `TurboQuantAttentionBackend.supports_kv_cache_dtype()`

### 14.2 专用 cache 内容

TurboQuant 通过 `customize_spec()` 设置：

```text
state_content_bytes = tq.slot_size_aligned
```

位置：`vllm/v1/attention/backends/turboquant_attn.py` 的 `TurboQuantAttentionBackend.customize_spec()`

它没有普通 backend 的 leading `2` 维度。

普通 KV cache 按逻辑形状 `[L, B, H, N, C]` 组织，每个 head 的 `C` 同时包含 K 与 V 的内容。

TurboQuant 则是把 K 和 V 打包在同一个 slot 里：

```text
[key_packed | value_fp16 | padding]
```

位置：`vllm/v1/attention/backends/turboquant_attn.py` 的模块 docstring

### 14.3 执行模型

TurboQuant 注释里直接说明：

```text
Prefill：
  对未压缩 K/V 做普通 attention，随后量化 K 并把 K+V 存入 combined cache slot。

Decode：
  从 compressed cache 计算 attention scores，解包 FP16 values，softmax 后加权求和。
```

位置：`vllm/v1/attention/backends/turboquant_attn.py` 的模块 docstring

因此 TurboQuant 不是普通 backend 上加一个 dtype，而是：

```text
专用 cache layout + 专用 store kernel + 专用 decode kernel。
```

---

## 15. Attention.forward 中 scale 和 backend 如何协作

Attention layer 的 forward 入口在：

```python
Attention.forward(...)
```

位置：`vllm/model_executor/layers/attention/attention.py` 的 `Attention.forward()`

### 15.1 scale 初始化

Attention 初始化时会通过 `set_default_quant_scales()` 注册：

```text
_q_scale
_k_scale
_v_scale
_prob_scale
```

位置：`vllm/model_executor/layers/attention/attention.py` 的 `set_default_quant_scales()`

如果 quant_method 需要从 checkpoint 加载 KV scale，会通过：

```text
BaseKVCacheMethod.create_weights()
```

注册临时参数：

```text
q_scale
k_scale
v_scale
prob_scale
```

位置：`vllm/model_executor/layers/quantization/kv_cache.py` 的 `BaseKVCacheMethod.create_weights()`

加载后再在：

```text
BaseKVCacheMethod.process_weights_after_loading()
```

中写回 `_q_scale / _k_scale / _v_scale / _prob_scale`。

位置：`vllm/model_executor/layers/quantization/kv_cache.py` 的 `BaseKVCacheMethod.process_weights_after_loading()`

### 15.2 runtime query quantization

当前代码没有按 layer 一次性计算 KV scale 的辅助路径。

Attention 只会在条件满足时构造 `QuantFP8` 对 query 做量化：

```text
impl.supports_quant_query_input
且 kv_cache_dtype 以 fp8 / nvfp4 开头
且不是 per_token_head 结尾
```

位置：`vllm/model_executor/layers/attention/attention.py` 的 `Attention.__init__()`

forward 中使用：

```python
query, _ = self.query_quant(query, self._q_scale)
```

### 15.3 backend forward 消费 scale

backend impl 的 forward 签名是：

```python
forward(layer, query, key, value, kv_cache, attn_metadata, output,
        output_scale=None, output_block_scale=None)
```

抽象定义：`vllm/v1/attention/backend.py` 的 `AttentionImpl.forward()`

这里直接把 `layer` 传给 backend，因此 backend 可以访问：

```text
layer._q_scale
layer._k_scale
layer._v_scale
layer._q_scale_float
layer._k_scale_float
layer._v_scale_float
```

这就是为什么 scale 存在 Attention layer 上，而不是单独塞进 metadata。

---

## 16. forward_includes_kv_cache_update 的意义

`AttentionBackend` 有一个字段：

```python
forward_includes_kv_cache_update
```

位置：`vllm/v1/attention/backend.py` 的 `AttentionBackend`

它表示：

```text
backend.forward() 是否自己负责 KV cache update。
```

基类默认是 `True`。

例如：

```text
FlashAttentionBackend.forward_includes_kv_cache_update = False
TritonAttentionBackend.forward_includes_kv_cache_update = False
FlashInferBackend.forward_includes_kv_cache_update = False
TurboQuantAttentionBackend.forward_includes_kv_cache_update = False
```

当它为 False 时，Attention layer 会通过：

```text
unified_kv_cache_update()
```

调用 backend 的 `do_kv_cache_update()` 显式写 cache。

另外 `supports_kv_cache_update_bypass` 表示 forward 是否允许在 fused op 已写 cache 后省略 key/value。

这对量化很关键，因为写 KV cache 时必须知道：

```text
slot_mapping
kv_cache_dtype
k_scale
v_scale
per-token-head scale cache
NVFP4 block scales
TurboQuant packed slot layout
```

---

## 17. block table / slot mapping 与量化 backend 的关系

量化不改变 block table / slot mapping 的基本语义。

```text
block table：
  请求 → KV block ids。

slot mapping：
  token → KV cache slot。
```

但是量化会改变：

```text
slot 对应的物理存储格式。
```

例如：

```text
普通 FP16 KV cache：
  slot 中存 K/V 的 fp16/bf16 数值。

FP8 KV cache：
  slot 中存 fp8 K/V，读写时带 k/v scale。

per-token-head KV cache：
  slot 中除量化 K/V 外，还为每个 token/head 内联 fp32 scale。

NVFP4 KV cache：
  slot 中包含 packed fp4 data + fp8 block scales。

TurboQuant：
  slot 是 key_packed + value_fp16 的 combined layout。
```

所以：

```text
调度层仍然只分配 block；
backend 决定一个 slot 内部如何解释量化数据。
```

---

## 18. cascade attention / prefix / sliding window 与量化

attention metadata builder 会把：

```text
common_prefix_len
block_table
slot_mapping
seq_lens
query_start_loc
sliding_window
```

翻译成 backend-specific metadata。

例如 FlashAttention / Triton metadata 中都有：

```text
use_cascade
common_prefix_len
prefix_kv_lens
suffix_kv_lens
```

位置：

- `vllm/v1/attention/backends/flash_attn.py` 的 `FlashAttentionMetadata`
- `vllm/v1/attention/backends/triton_attn.py` 的 `TritonAttentionMetadata`

量化本身不改变 cascade 的语义，但它会影响：

```text
1. cascade 路径能不能读取该量化 KV cache；
2. prefix KV 是否需要先 dequant；
3. backend 是否支持 sliding window + 当前 kv_cache_dtype；
4. block_size / layout 是否满足 kernel 要求。
```

因此某些 backend 可能单独支持 FP8，也单独支持 sliding window，但不一定支持二者组合；这种组合限制会在 `supports_combination()` 中拒绝。

---

## 19. MLA / Sparse MLA 与量化 KV cache

MLA 的 backend 抽象不同于普通 AttentionImpl。

MLA 抽象定义在：

```text
MLAAttentionImpl
```

位置：`vllm/v1/attention/backend.py` 的 `MLAAttentionImpl`

MLA 的 KV cache update 使用：

```python
ops.concat_and_cache_mla(..., kv_cache_dtype=kv_cache_dtype, scale=k_scale)
```

位置：`vllm/v1/attention/backend.py` 的 `MLAAttentionImpl.do_kv_cache_update()`

这里注意：

```text
MLA cache update 传的是 k_scale，
不是普通 attention 的 k_scale + v_scale 双 scale。
```

因为 MLA cache 存的是压缩后的：

```text
kv_c_normed + k_pe
```

而不是普通 MHA 的 K/V 两份张量。

### 19.1 MLA backend 选择也受 kv_cache_dtype 影响

CUDA 的 `_get_backend_priorities()` 在 `use_mla=True` 时会进入 MLA backend 列表。

位置：`vllm/platforms/cuda.py` 的 `_get_backend_priorities()`

如果是 major 10 sparse MLA 且 KV cache 量化，会优先 FlashInfer sparse MLA。

这说明：

```text
MLA + 量化 KV cache 是一个单独的 backend 选择问题，
不能直接套普通 attention backend 的经验。
```

---

## 20. 用户显式指定 backend 时会发生什么

用户可以通过 attention backend 配置指定 backend。

`get_attn_backend()` 读取：

```text
vllm_config.attention_config.backend
vllm_config.attention_config.backend_per_kind
```

位置：`vllm/v1/attention/selector.py` 的 `get_attn_backend()`

CUDA 平台逻辑是：

```text
如果 selected_backend 不为空：
  只校验这个 backend；
  如果 validate_configuration() 返回 invalid reasons，直接 ValueError；
  不会自动 fallback。
```

位置：`vllm/platforms/cuda.py` 的 `CudaPlatformBase.get_attn_backend_cls()`

因此如果用户强制：

```text
--attention-backend FLASH_ATTN
--kv-cache-dtype fp8_e5m2
```

但 FlashAttention 不支持这个组合，就会报错，而不是自动改用 Triton / FlashInfer。

---

## 21. backend registry 的作用

attention backend 枚举在：`vllm/v1/attention/backends/registry.py` 的 `AttentionBackendEnum`

它列出了所有 backend，每个枚举值是默认 class path。节选：

```text
FLASH_ATTN
FLASH_ATTN_DIFFKV
TRITON_ATTN
TRITON_ATTN_DIFFKV
TRITON_FLASH_ATTN
FLASHINFER
FLASHINFER_TS
FLASHINFER_MLA
TOKENSPEED_MLA
TRITON_MLA
CUTLASS_MLA
FLASHMLA
FLASHMLA_SPARSE
FLASHINFER_MLA_SPARSE
FLASH_ATTN_MLA
FLASH_ATTN_MLA_SPARSE
FLEX_ATTENTION
TURBOQUANT
ULTRAQUANT
ROCM_OCTAVE
CPU_ATTN
CPU_MLA
CUSTOM
```

例如：

```text
FLASH_ATTN → vllm.v1.attention.backends.flash_attn.FlashAttentionBackend
FLASHINFER → vllm.v1.attention.backends.flashinfer.FlashInferBackend
TRITON_ATTN → vllm.v1.attention.backends.triton_attn.TritonAttentionBackend
TURBOQUANT → vllm.v1.attention.backends.turboquant_attn.TurboQuantAttentionBackend
```

它还支持：

```python
register_backend(...)
```

位置：`vllm/v1/attention/backends/registry.py` 的 `register_backend()` / `AttentionBackendEnum.register()`

这意味着第三方 backend 也可以加入同一套 selection / validation 机制，只要实现 `AttentionBackend` 抽象。

---

## 22. 和 KV cache 初始化的关系

backend 不只决定 forward kernel，还通过 `customize_spec()` 决定 KV cache 的 page 内容。

抽象接口：

```python
customize_spec(spec) -> AttentionSpec
```

位置：`vllm/v1/attention/backend.py` 的 `AttentionBackend.customize_spec()`

不同 backend 的 KV cache 内容可能不同：

```text
FlashAttention / Triton / FlashInfer：
  通常是 K/V 分离的 head slot；Triton 的 per-token-head 会在 slot 内加 scale。

TurboQuant：
  K+V packed 到同一个 slot，没有 leading 2 维度。

NVFP4：
  每个 KV head 拆成 data 和 scale 两个 slot，最后一维是 packed dim。
```

因此 backend selection 必须先于 KV cache 物理分配。

如果 backend 要求某种 layout，`resolve_kv_cache_layout()` 会把最终结果写入 `CacheConfig.kv_cache_layout`；随后 `allocate_kv_cache()` 按这个 layout 创建视图。

---

## 23. 和 KV connector 的关系

`AttentionSelectorConfig` 中有：

```text
use_kv_connector
```

位置：`vllm/v1/attention/selector.py` 的 `AttentionSelectorConfig`

它来自：

```text
vllm_config.kv_transfer_config.is_kv_transfer_instance
```

位置：`vllm/v1/attention/selector.py` 的 `get_attn_backend()`

backend 会通过：

```python
supports_kv_connector()
```

声明是否支持 KV connector。

位置：`vllm/v1/attention/backend.py` 的 `AttentionBackend.supports_kv_connector()`

这和量化的关系是：

```text
KV connector 需要理解 KV cache 的物理 layout；
量化 KV cache 改变 layout / dtype / scale；
所以某些 backend + quantized KV + connector 的组合可能不合法。
```

---

## 24. 量化影响 backend 的几类典型场景

### 24.1 fp8_e5m2 KV cache 导致 FlashAttention 被过滤

如果配置：

```text
kv_cache_dtype = fp8_e5m2
```

FlashAttention 的 `supports_kv_cache_dtype()` 直接拒绝。

位置：`vllm/v1/attention/backends/fa_utils.py` 的 `flash_attn_supports_kv_cache_dtype()`

因此 selector 会尝试 FlashInfer / Triton。

### 24.2 per-token-head scale 导致 backend 被过滤

如果：

```text
use_per_head_quant_scales=True
```

但 backend：

```python
supports_per_head_quant_scales() == False
```

则 `validate_configuration()` 会加入：

```text
per-head quant scales not supported
```

位置：`vllm/v1/attention/backend.py` 的 `AttentionBackend.validate_configuration()`

### 24.3 TurboQuant dtype 只匹配 TurboQuant backend

如果：

```text
kv_cache_dtype = turboquant_k3v4_nc
```

普通 FlashAttention / Triton / FlashInfer 不支持，TurboQuant backend 支持。

位置：`vllm/v1/attention/backends/turboquant_attn.py` 的 `TurboQuantAttentionBackend.supports_kv_cache_dtype()`

### 24.4 NVFP4 需要 FlashInfer / TRTLLM 特殊路径

如果：

```text
kv_cache_dtype = nvfp4
```

FlashInfer 会进入 `is_kvcache_nvfp4` 路径，并要求 family 100 的 TRTLLM attention 能力（或 FA2 路径上的 `nvfp4`）。

位置：`vllm/v1/attention/backends/flashinfer.py` 的 `FlashInferBackend.supports_kv_cache_dtype()`

### 24.5 用户指定 block size 可能排除更高优先级 backend

如果用户显式指定 `--block-size`，backend 必须：

```text
supports_block_size(block_size)
```

例如 Triton 要求 block_size 是 16 的倍数。

CUDA 平台会在高优先级 backend 因 block_size 不支持被排除时 warning。

位置：`vllm/platforms/cuda.py` 的 `CudaPlatformBase.get_attn_backend_cls()`

量化 KV cache 常常对 block size / page size 更敏感，因此这个限制更容易触发。

---

## 25. Attention backend 和权重量化的边界

容易混淆的一点是：

```text
AWQ / GPTQ / FP8 Linear 权重量化
```

通常影响的是：

```text
Linear / MLP / QKV projection / output projection / MoE expert GEMM
```

它们不直接决定 attention backend。

attention backend 更关心的是：

```text
query/key/value tensor dtype
KV cache dtype
KV cache scale
KV cache layout
attention metadata
```

但是两者会在模型 forward 中相遇：

```text
QKV projection 可能是量化 Linear；
它输出 query/key/value；
Attention backend 再把 key/value 写入量化或非量化 KV cache。
```

因此：

```text
权重量化影响 QKV 从哪里来；
KV cache 量化影响 QKV 进入 cache 后如何存和读。
```

---

## 26. 容易疑惑的点

### 26.1 `--quantization fp8` 是否一定会使用 FP8 KV cache？

不一定。

`--quantization` 主要描述权重 / activation 量化方法。

KV cache 是否 FP8 主要看：

```text
--kv-cache-dtype
checkpoint kv_cache_scheme
cache_config.cache_dtype
```

### 26.2 FP8 权重和 FP8 KV cache 是一回事吗？

不是。

```text
FP8 权重：
  静态模型参数低精度存储 / 计算。

FP8 KV cache：
  推理过程中产生的历史 key/value 低精度存储。
```

它们使用的 scale、kernel、生命周期都不同。

### 26.3 为什么同样的 kv_cache_dtype 在不同 GPU 上 backend 不一样？

因为 backend selection 同时检查：

```text
compute capability
FlashAttention / FlashInfer 版本
head size
block size
MLA / sparse / sink 等组合能力
```

例如 FlashAttention 的 FP8 KV cache 支持在 CUDA 上要求 FA3/FA4 和 capability family 90/100。

### 26.4 per-token-head scale 为什么不是普通 k/v scale？

普通 FP8 per-tensor scale 是：

```text
一个 layer 的 k_scale / v_scale
```

per-token-head scale 是：

```text
每个 token、每个 KV head 都可能有独立 scale
```

所以 backend 需要额外的 scale cache，不能只读 `layer._k_scale` / `layer._v_scale`。

### 26.5 backend metadata 是否包含 k_scale / v_scale？

通常不包含。

backend forward 会拿到整个 `layer`，然后从 layer 上读取：

```text
_k_scale
_v_scale
_q_scale
```

metadata 更多负责：

```text
block_table
slot_mapping
seq_lens
query_start_loc
cascade / prefix / decode 信息
```

### 26.6 为什么 TurboQuant 要单独 backend？

因为它不只是换 dtype，而是换了 KV cache 物理 layout：

```text
普通 backend：K/V 分离。
TurboQuant：K+V packed 到一个 slot。
```

普通 backend 无法解释这种 slot。

### 26.7 显式指定 backend 会自动 fallback 吗？

不会。

用户指定 backend 后，如果当前量化配置不支持，会直接报错。

---

## 27. 最小心智模型

可以把 attention backend selection 记成：

```text
AttentionSelectorConfig 是问题描述；
AttentionBackend.validate_configuration() 是能力过滤；
current_platform.get_attn_backend_cls() 是优先级决策；
backend impl.forward() 是真正消费量化 KV cache 的地方。
```

量化相关最小主线是：

```text
cache_config.cache_dtype
  → Attention.kv_cache_dtype
  → get_attn_backend(kv_cache_dtype, use_mla, use_sparse, ...)
  → backend.supports_kv_cache_dtype()
  → backend.customize_spec()
  → backend forward / do_kv_cache_update 使用 k_scale、v_scale、slot_mapping
```

再压缩成一句话：

```text
KV cache 量化决定 attention backend 能不能选、KV cache 怎么分配、cache 写入时怎么量化、cache 读取时怎么反量化。
```

---

## 28. 总结

量化影响 attention backend 的核心点可以归纳为：

```text
1. kv_cache_dtype 进入 AttentionSelectorConfig；
2. backend 通过 supported_kv_cache_dtypes / supports_kv_cache_dtype 声明支持范围；
3. per-token-head scale 需要 backend 显式 supports_per_head_quant_scales；
4. FP8 / NVFP4 / TurboQuant 会改变 KV cache 的 page 内容或 layout；
5. FlashAttention / FlashInfer / Triton / TurboQuant 对量化 KV cache 的支持范围不同；
6. MLA / sparse MLA 会走另一组 backend，并且量化 KV cache 会改变优先级；
7. Attention layer 上的 _k_scale / _v_scale / _q_scale 是 backend 执行量化 cache 读写的关键输入；
8. 用户显式指定 backend 时，量化组合不合法会直接报错。
```

如果只记一句话：

```text
attention backend 选择的本质，是在模型形态、硬件能力、KV cache 量化格式和 kernel layout 约束之间找一个可执行且优先级最高的实现。
```
