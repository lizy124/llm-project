# 04. KV Cache 相关算子负责什么？

源码位置：

- `vllm/_custom_ops.py`
- `vllm/v1/kv_cache_interface.py`
- `vllm/v1/kv_cache_layout.py`
- `vllm/v1/attention/backend.py`
- `vllm/v1/attention/ops/paged_attn.py`
- `vllm/v1/attention/ops/triton_reshape_and_cache_flash.py`
- `vllm/v1/attention/backends/flash_attn.py`
- `vllm/v1/attention/backends/triton_attn.py`
- `vllm/v1/attention/backends/flashinfer.py`
- `vllm/v1/attention/backends/fa_utils.py`
- `vllm/model_executor/layers/attention/attention.py`
- `vllm/model_executor/layers/attention/mla_attention.py`
- `vllm/config/cache.py`
- `csrc/cache_kernels.cu`
- `csrc/cache_kernels_fused.cu`
- `csrc/nvfp4_kv_cache_kernels.cu`
- `csrc/torch_bindings.cpp`

这个问题关注：KV cache 写入、复制、reshape、swap、gather、block 操作、slot mapping、KV cache quantization 等底层算子如何把逻辑 token 位置映射到物理 cache 张量。

---

## 1. 一句话回答

KV cache 算子负责把模型产生的 K/V 状态写入、搬移或读取到正确的 cache block 位置。

最小链路是：

```text
Scheduler 分配 block
  → SchedulerOutput 携带 block / cache 相关信息
  → ModelRunner 准备 slot_mapping / block_table
  → model forward 产生 K/V
  → KV cache kernel 按 slot_mapping 写入 cache
  → attention kernel 按 block_table 读取 cache
```

如果只记一个边界：

```text
slot_mapping 管“当前 token 写到哪里”，block_table 管“attention 读历史上下文时从哪些 block 读”。
```

---

## 2. KV cache 算子层处于哪一层

KV cache 算子不负责分配 cache block，也不负责调度请求。

职责边界是：

```text
Scheduler / KVCacheManager：
  决定哪些 request 拿到哪些 logical / physical blocks。

ModelRunner：
  根据 SchedulerOutput 和当前 batch 生成 slot_mapping、block_table、seq_lens、query_start_loc。

Attention layer / backend：
  使用这些 metadata 调用 cache 写入和 attention 读取 kernel。

KV cache kernels：
  真正执行 reshape、cache write、copy、swap、gather、dequant。
```

这和执行层文档的关系是：

```text
../executor_worker_model_runner/06_prepare_inputs_and_attention_metadata.md
  → 准备 slot_mapping / block table

../executor_worker_model_runner/09_worker_kv_cache_interaction.md
  → 解释 Worker / ModelRunner 如何使用 KV cache

operators/04_kv_cache_kernels.md
  → 解释这些状态最后如何进入底层 cache op
```

---

## 3. KV cache 的核心数据结构

### 3.1 KVCacheSpec

KV cache 规格定义在 `vllm/v1/kv_cache_interface.py` 的 `KVCacheSpec`。

`KVCacheSpec` 是所有 cache spec 的基类，至少包含：

```text
block_size：
  一个 cache block / page 包含多少 token。

block_stride_alignment：
  相邻物理 block 起点之间的字节对齐要求，可以是整数或 MultipleOf。

tokens_per_state：
  一个存储 state 覆盖多少 token；>1 表示压缩多个 token 成一个 state，
  <1 表示一个 token 存多个 state。

page_size_padded：
  若 page 实际占用字节数大于内容大小，则记录 padding 后的 page size。
```

派生属性（由子类实现 `num_heads` / `state_content_size_bytes` 后得到）：

```text
page_size_bytes：
  一个 page 实际需要多少字节，有 padding 时返回 page_size_padded。
unpadded_page_size_bytes：
  不含 padding 的 page 字节数。
num_states / get_num_kernel_states(kernel_block_size)：
  一个 page 内包含多少个存储 state。
```

关键符号：

- `KVCacheSpec`
- `KVCacheSpec.unpadded_page_size_bytes`
- `KVCacheSpec.page_size_bytes`
- `KVCacheSpec.get_block_stride_alignment`
- `KVCacheSpec.get_num_kernel_states`
- `KVCacheSpec.uses_slot_mapping`
- `KVCacheSpec.has_layer_views`

### 3.2 AttentionSpec

标准 attention 的 KV cache 规格是 `AttentionSpec`。

核心字段：

```text
- block_size
- num_kv_heads
- head_size
- head_size_v
- dtype
- kv_quant_mode
- num_head_slots
- state_content_bytes
- kv_head_major_slots
- tokens_per_state
- cache_role
- page_size_padded
```

`page_size_bytes` 由 `num_heads * num_states * state_content_size_bytes` 推导；
`state_content_size_bytes` 默认按 `(head_size + head_size_v) * dtype 字节数` 计算，
若设置了 `state_content_bytes`（典型是 per-token-head 量化把 fp32 scale 内联在 head 数据后）则直接使用它。

MLA 的 `MLAAttentionSpec` 继承 `AttentionSpec`，额外带 `cache_dtype_str`、`alignment`、
`model_version`，并把 `head_size_v` 固定为 0（latent 向量没有独立 V），
`alignment` 非空时会在初始化阶段把 `page_size_padded` 向上对齐。

关键符号：

- `AttentionSpec`
- `AttentionSpec.state_content_size_bytes`
- `MLAAttentionSpec`
- `HiSparsePageSpec` / `HiSparseHotPageSpec`
- `MambaSpec`

### 3.3 KVQuantMode

KV cache quantization mode 用 enum 表示，避免 kernel 内反复 string matching。

源码位置：`vllm/v1/kv_cache_interface.py` 的 `KVQuantMode`。

支持模式：

```text
NONE = 0
FP8_PER_TENSOR = 1
INT8_PER_TOKEN_HEAD = 2
FP8_PER_TOKEN_HEAD = 3
INT4_PER_TOKEN_HEAD = 4
NVFP4 = 5
TURBOQUANT_K8V4 = 6
TURBOQUANT_4BIT_NC = 7
TURBOQUANT_K3V4_NC = 8
TURBOQUANT_3BIT_NC = 9
NVFP4_DS_MLA = 10
ULTRAQUANT_4BIT = 11
OCTAVE_K3V4 = 12
OCTAVE_K3V3 = 13
OCTAVE_K3V3_COMPACT = 14
CUSTOM = 15
```

便捷判断属性：

```text
is_per_token_head
is_nvfp4
is_octave
is_turboquant
is_ultraquant
```

映射函数：

- `get_kv_quant_mode()`：把 `kv_cache_dtype` 字符串映射成 `KVQuantMode`；
  先查询 `vllm/config/cache.py` 的 `KVCacheDTypeHandler` 注册表，
  未注册的字符串再按前缀 / 精确匹配落到内置模式。
- `is_quantized_kv_cache()`
- `kv_cache_uses_per_token_head_scales()`

dtype handler 注册表相关符号：

- `KVCacheDTypeHandler`
- `register_kv_cache_dtype`
- `get_kv_cache_dtype_handler`
- `is_known_kv_cache_dtype`

一句话：

```text
kv_cache_dtype 是用户/配置层字符串，KVQuantMode 是 attention backend 和 kernel 更容易消费的内部模式。
```

---

## 4. KV cache tensor layout 谁决定

cache tensor 的物理布局由 `KVCacheSpec` + `KVCacheLayout` 描述，而不是由每个
attention kernel 各自约定一套 shape。

抽象接口在 `vllm/v1/attention/backend.py` 的 `AttentionBackend`：

```text
get_supported_kernel_block_sizes(kv_cache_spec)
get_supported_kernel_block_sizes_for_layers(kv_cache_spec, layer_names)
supports_block_size(block_size)
get_preferred_block_size(default_block_size)
customize_spec(spec)
forward_includes_kv_cache_update
```

`customize_spec()` 是 backend 调整本层 spec 的钩子，例如
`TritonAttentionBackend.customize_spec()` 在 per-token-head 量化模式下
把每个 head 的 fp32 scale 计入 `state_content_bytes`，
从而让 page 大小包含内联 scale。

逻辑布局定义在 `vllm/v1/kv_cache_layout.py` 的 `KVCacheLayout`：

```text
LBHNC  [L, B, H, N, C]  identity
LBNHC  [L, B, N, H, C]
LHBNC  [L, H, B, N, C]
BLHNC  [B, L, H, N, C]
BLNHC  [B, L, N, H, C]
BHLNC  [B, H, L, N, C]
```

`KVCacheLayout.stride_order` 给出 5 个逻辑轴到物理轴的映射。

真正的字节视图在 `vllm/v1/kv_cache_interface.py` 中生成：

- `compute_layer_kv_cache_shape_bytes()`：返回单层 4D 逻辑形状 `(B, H, N, C)`，C 以字节计。
- `compute_layout_strides()`：按 `KVCacheLayout` 计算 `[L, B, H, N, C]` 的字节 stride。
- `create_kv_cache_views()`：把一块扁平 int8 buffer 按 layer / block stride 切成每层 4D 视图。

因此：

```text
KV cache 算子不能脱离 spec 和 layout 理解。
同样是 “KV cache”，FlashAttention / Triton / MLA / NVFP4 可能有不同物理布局，
但都通过 KVCacheSpec + KVCacheLayout 描述成统一的 [B, H, N, C] 逻辑视图。
```

---

## 5. Python wrapper：_custom_ops.py 的 cache op

KV cache native op 的 Python 入口集中在 `vllm/_custom_ops.py`。

关键 wrapper：

```text
reshape_and_cache()
reshape_and_cache_flash()
concat_and_cache_mla()
concat_and_cache_mla_grouped()
concat_and_cache_mla_rope_fused()
swap_blocks()
swap_blocks_batch()
convert_fp8()
gather_and_maybe_dequant_cache()
cp_gather_cache()
cp_gather_and_upconvert_fp8_kv_cache()
```

这些 wrapper 主要转发到：

```text
torch.ops._C_cache_ops.*
```

例如：

```text
reshape_and_cache()
  → torch.ops._C_cache_ops.reshape_and_cache(...)

reshape_and_cache_flash()
  → torch.ops._C_cache_ops.reshape_and_cache_flash(...)

swap_blocks()
  → torch.ops._C_cache_ops.swap_blocks(...)
```

---

## 6. C++ / CUDA 注册入口

`_C_cache_ops` 的 schema 和实现注册在 `csrc/torch_bindings.cpp`。

schema 包括：

```text
swap_blocks
swap_blocks_batch
reshape_and_cache
reshape_and_cache_flash
concat_and_cache_mla
concat_and_cache_mla_grouped
concat_and_cache_mla_rope_fused
convert_fp8
gather_and_maybe_dequant_cache
cp_gather_cache
cp_gather_and_upconvert_fp8_kv_cache
cp_gather_and_upconvert_nvfp4_kv_cache
indexer_k_quant_and_cache
concat_mla_q
cp_gather_indexer_k_quant_cache
```

实现注册分平台：

```text
STABLE_TORCH_LIBRARY_IMPL(_C_cache_ops, CPU, ops)
  → 只注册 swap_blocks_batch

STABLE_TORCH_LIBRARY_IMPL(_C_cache_ops, CUDA, ops)
  → 注册其余 cache op 及辅助 op
```

扩展入口是 `_C_stable_libtorch`（`REGISTER_EXTENSION`）。

---

## 7. native cache kernel 文件

核心 native 实现在：

```text
csrc/cache_kernels.cu
csrc/cache_kernels_fused.cu
csrc/nvfp4_kv_cache_kernels.cu
```

`csrc/cache_kernels.cu` 中的关键 kernel / launcher：

```text
swap_blocks()
swap_blocks_batch()
reshape_and_cache_kernel()
reshape_and_cache_flash_kernel()
concat_and_cache_mla_kernel()
concat_and_cache_ds_mla_kernel()
indexer_k_quant_and_cache_kernel()
cp_gather_indexer_k_quant_cache_kernel()
reshape_and_cache()
reshape_and_cache_flash()
concat_and_cache_mla()
convert_fp8_kernel()
convert_fp8()
gather_and_maybe_dequant_cache()
cp_gather_cache()
cp_gather_and_upconvert_fp8_kv_cache()
```

`csrc/cache_kernels_fused.cu`：

```text
concat_and_cache_mla_rope_fused_kernel()
concat_and_cache_mla_rope_fused()
```

`csrc/nvfp4_kv_cache_kernels.cu`：

```text
reshape_and_cache_nvfp4_kernel()
reshape_and_cache_nvfp4_dispatch()
```

`swap_blocks()` 按 block 粒度直接做一次 copy，不经过额外的 reshape 或临时缓冲。

---

## 8. slot_mapping：写入 cache 的关键

`slot_mapping` 表示当前 step 产生的每个 token 应该写入 KV cache 的哪个物理 slot。

在 cache 写入 op 中，它是必需输入：

```text
reshape_and_cache(key, value, key_cache, value_cache, slot_mapping, kv_cache_dtype, k_scale, v_scale, interleaved_v)
reshape_and_cache_flash(key, value, key_cache, value_cache, slot_mapping, kv_cache_dtype, k_scale, v_scale)
concat_and_cache_mla(kv_c, k_pe, kv_cache, slot_mapping, kv_cache_dtype, scale, skip_scale)
```

在 `Attention.forward()` 中，slot_mapping 不是显式参数，而是从 forward context 中按 layer 取出：

```text
get_attention_context(layer_name)
  → forward_context.slot_mapping（dict）
  → layer_slot_mapping = slot_mapping.get(layer_name)
```

然后：

```text
unified_kv_cache_update()
  → attn_layer.impl.do_kv_cache_update(attn_layer, key, value, kv_cache, layer_slot_mapping)
```

`unified_kv_cache_update()` 会返回一个空 tensor，用于建立与 attention forward 的数据依赖。

---

## 9. block_table：attention 读取 cache 的关键

`block_table` / `block_table_tensor` 描述每个 request 的逻辑 block 到物理 KV cache block 的映射。

它在 `CommonAttentionMetadata` 中保存为 `block_table_tensor`：

源码位置：`vllm/v1/attention/backend.py` 的 `CommonAttentionMetadata`。

attention backend 会把它放进 backend-specific metadata：

```text
FlashAttention metadata
TritonAttentionMetadata
FlashInfer metadata
```

Triton attention forward 把它传给 attention kernel wrapper；
具体 kernel 通过 block table 定位历史 token 所在物理 block。

一句话：

```text
slot_mapping 是写路径，block_table 是读路径。
```

---

## 10. 标准 Attention 的 cache 写入主线

标准 Attention 的执行入口是 `vllm/model_executor/layers/attention/attention.py` 的
`Attention.forward()`。

是否需要在 attention forward 之前单独写 cache，由 backend 的
`forward_includes_kv_cache_update` 决定：

```text
if not attn_backend.forward_includes_kv_cache_update
   and kv_sharing_target_layer_name is None
   and key is not None and value is not None:
    kv_cache_dummy_dep = unified_kv_cache_update(key, value, self.layer_name)
unified_attention_with_output(query, key, value, output, self.layer_name,
                              kv_cache_dummy_dep=kv_cache_dummy_dep)
```

`unified_kv_cache_update()` 的逻辑：

```text
get_attention_context(layer_name)
  → 取 attn_layer / kv_cache / layer_slot_mapping
  → 如果 layer_slot_mapping 不为空
  → 调用 attn_layer.impl.do_kv_cache_update(...)
  → 返回 key.new_empty(0) 建立数据依赖
```

dummy tensor 的意义是：

```text
确保 torch.compile 保留 KV cache update 和 attention forward 的执行顺序。
```

`Attention.forward()` 有两种调用方式：`use_direct_call` 时直接调用 Python 函数，
否则通过 `torch.ops.vllm.unified_kv_cache_update` 与
`torch.ops.vllm.unified_attention_with_output` 这两个 custom op。

---

## 11. PagedAttention 写入路径

PagedAttention Python wrapper 在 `vllm/v1/attention/ops/paged_attn.py`。

`PagedAttention.write_to_paged_cache()`：

```text
PagedAttention.write_to_paged_cache()
  → ops.reshape_and_cache(
       key,
       value,
       key_cache,
       value_cache,
       slot_mapping.flatten(),
       kv_cache_dtype,
       k_scale,
       v_scale,
       interleaved_v,
    )
```

它适合标准 paged KV cache 写入；`interleaved_v` 用于 V 在 cache 中交错存放的布局。

同文件还有 `PagedAttention.split_kv_cache()`，把一块 `[2, num_blocks, ...]` 的 cache
拆成 key_cache / value_cache 两个视图。

---

## 12. Flash / Triton cache 写入路径

TritonAttention 的 cache update（`TritonAttentionImpl.do_kv_cache_update()`）：

```text
TritonAttentionImpl.do_kv_cache_update()
  → 如果是 encoder attention，直接 return
  → 如果是 per-token-head quant，取 _pth_key_value_caches() 与 k/v scale cache，
    调用 triton_reshape_and_cache_flash_per_token_head_quant()
  → 否则把 kv_cache transpose(1,2) 后 split 成 key_cache / value_cache，
    调用 triton_reshape_and_cache_flash()
```

Triton cache writer 在 `vllm/v1/attention/ops/triton_reshape_and_cache_flash.py`：

```text
reshape_and_cache_kernel_flash
_reshape_cache_per_token_head
triton_reshape_and_cache_flash_per_token_head_quant
triton_reshape_and_cache_flash
reshape_and_cache_kernel_flash_diffkv
triton_reshape_and_cache_flash_diffkv
```

FlashAttention 相关工具在 `vllm/v1/attention/backends/fa_utils.py` 中按平台提供 `reshape_and_cache_flash`：

```text
CUDA：from vllm._custom_ops import reshape_and_cache_flash
XPU：ops.reshape_and_cache_flash
ROCm：ops.reshape_and_cache_flash（vllm._custom_ops）
```

`FlashAttentionImpl.do_kv_cache_update()` 同样按 `AttentionType` 跳过 encoder 路径，
再调用 `reshape_and_cache_flash()` 完成 scatter 写入。

---

## 13. MLA cache 写入路径

MLA 的 cache 不是标准 K/V 两个 tensor，而是 compressed KV 表示。

抽象方法在 `vllm/v1/attention/backend.py` 的 `MLAAttentionImpl.do_kv_cache_update()`：

```text
ops.concat_and_cache_mla(
  kv_c_normed,
  k_pe.squeeze(1),
  kv_cache,
  slot_mapping.flatten(),
  kv_cache_dtype=kv_cache_dtype,
  scale=k_scale,
  skip_scale=skip_scale,
)
```

`vllm/model_executor/layers/attention/mla_attention.py` 的 `MLAAttention`
在 forward 路径中直接调用 `self.impl.do_kv_cache_update(...)`。

另外还有融合 RoPE 的 MLA cache 写入：

```text
concat_and_cache_mla_rope_fused(positions, q_pe, k_pe, kv_c, cos_sin_cache,
                                is_neox, slot_mapping, kv_cache,
                                kv_cache_dtype, kv_cache_scale)
```

native 实现：

```text
csrc/cache_kernels_fused.cu
  concat_and_cache_mla_rope_fused_kernel()
  concat_and_cache_mla_rope_fused()
```

这条路径用于把 RoPE 和 MLA cache insert 合并，减少单独 kernel / memory pass。

另外还有 `concat_and_cache_mla_grouped()`，一次对多层 MLA cache 写入，
参数为 `kv_cache_ptrs / block_size / block_stride / entry_stride / kv_scales`，
主要服务于多层 cache 指针打包的场景。

---

## 14. swap_blocks / swap_blocks_batch

`swap_blocks()` 用于按 block 粒度在两个 cache tensor 之间复制。

语义：

```text
src / dst 被视为连续 block 序列；
block_mapping shape = (num_blocks_to_copy, 2)；
block_mapping[i][0] 是 source block；
block_mapping[i][1] 是 destination block；
block_mapping 必须是 int64 且在 CPU 上。
```

`swap_blocks_batch()` 是批量版本，用一次 driver call 提交多段 raw pointer copy：

```text
swap_blocks_batch(src_ptrs, dst_ptrs, sizes, is_src_access_order_any=False)
```

特点：

```text
- src_ptrs / dst_ptrs / sizes 都是 CPU tensor；
- CUDA/ROCm 上指针 dtype 是 int64，XPU 上是 uint64；
- CUDA 12.8+ 可用 cuMemcpyBatchAsync；
- 旧 CUDA fallback 到 cudaMemcpyAsync 循环；
- is_src_access_order_any=True 时放宽为 CU_MEMCPY_SRC_ACCESS_ORDER_ANY；
- XPU 走不同调用签名（不传 access order）。
```

native 实现入口在 `csrc/cache_kernels.cu` 的 `swap_blocks()` 与 `swap_blocks_batch()`。

---

## 15. convert_fp8 和 KV cache quantization

`convert_fp8()` 用于把 cache 转成 FP8 存储：

```text
convert_fp8(output, input, scale=1.0, kv_dtype="fp8")
  → torch.ops._C_cache_ops.convert_fp8(...)
```

native kernel 是 `csrc/cache_kernels.cu` 的 `convert_fp8_kernel()` 与 `convert_fp8()`。

KV cache quantization 对 page size 和 kernel 路径都有影响。

`AttentionSpec.page_size_bytes`：

```text
- per-token-head 模式由 backend customize_spec() 把 2 个 fp32 scale 字节
  计入 state_content_bytes；
- NVFP4 使用 packed fp4 data + fp8 block scales 的内容大小；
- MLA / DeepSeekV4 可用 alignment 把 page_size_padded 向上对齐。
```

NVFP4 专用 cache writer：

```text
csrc/nvfp4_kv_cache_kernels.cu
  reshape_and_cache_nvfp4_kernel()
  reshape_and_cache_nvfp4_dispatch()
```

---

## 16. gather cache / dequant cache

`gather_and_maybe_dequant_cache()` 用于从 paged cache 中 gather token，并在需要时 dequant 到目标 dtype。

输入包括：

```text
- src_cache
- dst
- block_table
- cu_seq_lens
- token_to_seq
- num_tokens
- kv_cache_dtype
- scale
- seq_starts（可选）
```

native kernel / launcher 在 `csrc/cache_kernels.cu` 的
`gather_and_maybe_dequant_cache()`。

CP / DCP 相关 gather：

```text
cp_gather_cache()
cp_gather_and_upconvert_fp8_kv_cache()
cp_gather_indexer_k_quant_cache()
```

其中 `cp_gather_and_upconvert_fp8_kv_cache()` 额外接收
`workspace_starts`、`host_cache`、`host_row_ids`、`device_row_ids`，
用于把 FP8 KV cache gather 并上采样到 BF16 workspace（支持非驻留行的 host 回退）。

这些路径通常服务于 context parallel、MLA、sparse attention 或需要把局部 cache gather 到 workspace 的场景。

---

## 17. cache op 和 attention kernel 的关系

KV cache op 和 attention op 是配套关系，不是替代关系。

典型 decode / prefill 执行中：

```text
1. 当前 token 的 K/V 先通过 cache writer 写入 KV cache；
2. attention kernel 通过 block_table + seq_lens 读取历史 KV cache；
3. 对 prefill / mixed batch，可能还要合并 prefix / suffix attention states；
4. 对 quantized KV cache，读取时可能需要 dequant 或使用 kernel 内量化路径。
```

Attention.forward 中这两个阶段被显式串起来：

```text
unified_kv_cache_update()
  → dummy dependency
  → unified_attention_with_output()
```

---

## 18. CUDA Graph 下的 cache 地址稳定性

CUDA Graph / torch.compile 下，KV cache op 需要满足：

```text
- cache tensor 地址稳定；
- output / workspace 预分配；
- kernel 顺序不能被编译器错误重排；
- shape 尽量稳定；
- fallback 分支不能随 batch 随意变化。
```

`unified_kv_cache_update()` 返回 dummy tensor 就是为顺序依赖服务；
`unified_attention_with_output()` 接受并丢弃 `kv_cache_dummy_dep`，
用参数关系让 torch.compile 保持顺序。

Attention 层把 attention 包成 `torch.ops.vllm.unified_attention_with_output`
等 custom op，也和 graph / compile 稳定性有关。

---

## 19. 常见问题排查

### 19.1 shape mismatch

重点检查：

```text
- KVCacheSpec / AttentionSpec 的 block_size、num_kv_heads、head_size 是否和模型一致；
- backend.get_supported_kernel_block_sizes() 是否接受当前 block_size；
- kv_cache_dtype 是否改变 head dim 或 page size；
- per-token-head / NVFP4 是否需要额外 scale storage（customize_spec 是否生效）；
- KVCacheLayout 与 backend 期望的 stride order 是否一致。
```

关键源码：

- `vllm/v1/kv_cache_interface.py` 的 `AttentionSpec`
- `vllm/v1/attention/backend.py` 的 `AttentionBackend.get_supported_kernel_block_sizes`
- `vllm/v1/attention/backends/triton_attn.py` 的 `customize_spec`
- `vllm/v1/kv_cache_layout.py` 的 `KVCacheLayout`

### 19.2 illegal memory access

重点检查：

```text
- slot_mapping 是否越界；
- block_table 是否包含无效 block id；
- block_size_in_bytes 是否和 cache block 实际大小一致；
- KV cache tensor stride / layout 是否符合 backend；
- quantized cache 是否用正确 view / dtype 读取。
```

相关入口：

- `vllm/_custom_ops.py` 的 `reshape_and_cache` / `swap_blocks`
- `vllm/v1/attention/backends/triton_attn.py` 的 `TritonAttentionImpl.do_kv_cache_update`

### 19.3 prefix cache 命中但结果异常

重点检查：

```text
- block_table 是否正确指向 prefix blocks；
- common_prefix_len / cascade metadata 是否正确；
- merge_attn_states 是否使用正确 dtype / head_dim 路径；
- slot_mapping 是否只写当前新 token。
```

相关入口：

- `vllm/v1/attention/backend.py` 的 `CommonAttentionMetadata`
- `vllm/v1/attention/ops/merge_attn_states.py`

### 19.4 quantized KV cache 输出异常

重点检查：

```text
- kv_cache_dtype → KVQuantMode 映射（get_kv_quant_mode）；
- k_scale / v_scale 是否加载或初始化（_k_scale / _v_scale）；
- should_load_quant_weights / set_default_quant_scales 是否按预期触发；
- gather_and_maybe_dequant_cache 是否用正确 scale；
- FP8 / NVFP4 是否使用匹配 kernel。
```

相关入口：

- `vllm/v1/kv_cache_interface.py` 的 `get_kv_quant_mode`
- `vllm/model_executor/layers/attention/attention.py` 的
  `should_load_quant_weights`、`set_default_quant_scales`、`_init_kv_cache_quant`
- `vllm/_custom_ops.py` 的 `convert_fp8` / `gather_and_maybe_dequant_cache`

---

## 20. 推荐阅读路线

### 20.1 从系统侧理解

```text
../executor_worker_model_runner/09_worker_kv_cache_interaction.md
  → 04_kv_cache_kernels.md
  → 03_attention_kernels.md
```

### 20.2 从写入路径理解

```text
model_executor/layers/attention/attention.py
  → unified_kv_cache_update()
  → backend impl do_kv_cache_update()
  → _custom_ops.reshape_and_cache*()
  → csrc/cache_kernels.cu
```

### 20.3 从读取路径理解

```text
CommonAttentionMetadata.block_table_tensor
  → backend-specific metadata.block_table
  → attention impl.forward()
  → paged / flash / triton / flashinfer attention kernel
```

---

## 21. 一句话总结

KV cache 算子的核心职责是把 ModelRunner 准备好的 `slot_mapping`、`block_table`、`kv_cache_dtype` 和 backend-specific layout，落实成真实的 cache 写入、搬移、gather、dequant 和读取路径；它是 Scheduler 的 block 分配和 Attention kernel 的 paged 读取之间的底层桥梁。

最核心主线是：

```text
block allocation
  → slot_mapping / block_table
  → reshape_and_cache / concat_and_cache / swap / gather
  → attention reads paged KV cache
```
