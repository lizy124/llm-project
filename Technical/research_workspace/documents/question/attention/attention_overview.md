# vLLM V1 Attention 子系统逻辑梳理

源码位置：

- `vllm/v1/attention/`
- `vllm/v1/attention/backends/`
- `vllm/v1/attention/backends/mla/`
- `vllm/model_executor/layers/attention/`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/attn_utils.py`
- `vllm/v1/worker/gpu/input_batch.py`
- `vllm/v1/worker/gpu/block_table.py`
- `vllm/v1/worker/gpu/kv_connector.py`
- `vllm/v1/worker/utils.py`
- `vllm/v1/kv_cache_interface.py`
- `vllm/v1/core/kv_cache_manager.py`
- `vllm/v1/core/block_pool.py`
- `vllm/forward_context.py`
- `vllm/config/attention.py`
- `vllm/platforms/cuda.py`
- `vllm/compilation/`

本文用于总览 vLLM V1 Attention 子系统，重点梳理 attention 在执行链路中的位置：backend 如何选择，metadata 如何构造，prefill / decode 如何区分，slot mapping / block table 如何连接 paged KV cache，attention forward 如何读写 KV，以及 KV connector hook、CUDA graph / compile 如何挂接。除特别说明外，本文的 `GPUModelRunner` 指 GPU worker 的 runner（`v1/worker/gpu/model_runner.py`）；CPU / XPU worker 有各自的 runner，但 attention metadata / block table / slot mapping 的职责边界一致。

---

## 0. 梳理规划

参考 `executor_worker_model_runner` 目录的写法，本文按“先定角色，再走主链路，再拆关键阶段，最后总结接口和数据结构”的方式组织。

要回答的问题分成 10 组：

```text
1. Attention 子系统在 vLLM V1 中是哪一层？负责什么，不负责什么？
2. AttentionBackend / AttentionMetadataBuilder / AttentionImplBase 各自负责什么？
3. vLLM 如何选择 FlashAttention / FlashInfer / FlashMLA / Triton 等 backend？
4. GPUModelRunner 如何构造 attention metadata？
5. prefill / decode / chunked prefill / mixed batch / spec decode 的 metadata 有什么差异？
6. slot mapping / block table 如何把 request tokens 映射到 paged KV cache？
7. attention forward 如何读写 KV cache？
8. prefix cache 命中如何影响 attention？
9. KV connector hook 如何挂到 attention layer 边界？
10. CUDA graph / torch.compile 对 attention 路径有什么约束？
```

阅读顺序建议：

```text
attention_overview.md
  → 01_attention_role.md
  → 02_backend_selection.md
  → 03_attention_metadata_builder.md
  → 04_prefill_decode_metadata.md
  → 05_slot_mapping_and_block_table.md
  → 06_attention_forward_flow.md
  → 07_kv_cache_layout_and_backend.md
  → 08_cascade_attention.md
  → 09_attention_and_kv_connector_hooks.md
  → 10_cuda_graph_compile_interaction.md
```

如果要专门理解各种 attention 名词、算法家族和 backend 家族，再读：

```text
attention_methods/11_attention_variants_overview.md
  → attention_methods/12_flash_attention_family.md
  → attention_methods/13_paged_attention.md
  → attention_methods/14_mha_mqa_gqa.md
  → attention_methods/15_mla_attention.md
  → attention_methods/16_sliding_window_and_local_attention.md
  → attention_methods/17_flashinfer_flashmla_triton_backends.md
  → attention_methods/18_hma_and_kv_cache_layout.md
```

---

## 1. 一句话总览

vLLM V1 的 attention 子系统不是单独一段 kernel 调用，而是一条从“调度结果”到“模型层执行”的翻译链：

```text
SchedulerOutput
  → GPUModelRunner.execute_model()
  → GPUModelRunner.prepare_inputs()
  → GPUModelRunner.prepare_attn()
  → block table / slot mapping
  → ModelState.prepare_attn() / build_attn_metadata()
  → set_forward_context(attn_metadata, slot_mapping, ...)
  → model attention layers
  → AttentionBackend / AttentionImplBase
  → paged KV cache read / write
  → hidden states / logits / sampling
```

一句话记忆：

```text
Scheduler 决定本轮跑哪些 token；
ModelRunner 把这些 token 翻译成 attention metadata；
Attention layer / backend 根据 metadata 读写 paged KV cache 并执行 attention kernel。
```

attention 子系统横跨三类代码：

```text
1. 抽象和 backend：
   vllm/v1/attention/

2. 模型层入口：
   vllm/model_executor/layers/attention/

3. 每轮执行时的 metadata 构造：
   vllm/v1/worker/gpu/model_runner.py
   vllm/v1/worker/gpu/attn_utils.py
   vllm/v1/worker/gpu/input_batch.py
   vllm/v1/worker/gpu/block_table.py
   vllm/v1/worker/utils.py
```

所以理解 attention 不能只看 `flash_attn.py` 或某个 kernel，而要一起看：

```text
backend 选择
  → KV cache spec / layout
  → BlockTables block table
  → slot mapping
  → CommonAttentionMetadata
  → backend-specific metadata
  → ForwardContext
  → Attention.forward()
  → AttentionImpl.forward()
```

---

## 2. Attention 子系统负责什么，不负责什么

### 2.1 它负责什么

Attention 子系统负责把“当前 batch 的 token、位置、KV 布局”变成具体 backend 可执行的 attention 调用。

核心职责包括：

```text
- 根据平台、模型结构、dtype、KV dtype、block size 等条件选择 backend；
- 声明每种 backend 能消费的 KV cache layout，并配合 KV cache spec 决定 cache 视图；
- 把 block table / slot mapping / seq lens / query_start_loc 组装成 metadata；
- 在模型 forward 期间让每一层 attention 能取到自己的 metadata、KV cache 和 slot mapping；
- 将当前 token 的 K/V 写入 paged KV cache；
- 从 block table 指向的历史 KV blocks 中读取上下文；
- 根据 prefill / decode / mixed batch / spec decode / sliding window 选择不同 kernel 路径；
- 配合 KV connector 做逐层 KV load / save；
- 配合 CUDA graph / torch.compile 处理固定形状、opaque op 和 graph capture。
```

### 2.2 它不负责什么

Attention 子系统不负责调度、采样和资源账本本身。

```text
不负责：
- 决定哪些 request 本轮被调度；
- 决定 token budget；
- 分配、抢占、释放 KV block 的账本；
- 决定 prefix cache 命中；
- 决定外部 KV 什么时候可用；
- 计算 logits 后采样 token；
- 处理最终 RequestOutput。
```

这些由 Scheduler、KVCacheManager、ModelRunner sampling 阶段和 EngineCore 负责。

边界可以记成：

```text
Scheduler / KVCacheManager：
  管“哪些 token 能跑、哪些 KV block 可用”。

ModelRunner / Attention metadata：
  管“这些 token 和 KV block 如何喂给 attention”。

AttentionBackend / AttentionImpl：
  管“用哪个 kernel 真正算 attention”。
```

---

## 3. 核心角色

### 3.1 `AttentionBackend`

源码位置：`vllm/v1/attention/backend.py`

`AttentionBackend` 是“后端能力描述 + 工厂入口 + KV cache layout 声明”。

它负责：

```text
- 声明 backend 名称；
- 返回 impl class；
- 返回 metadata builder class；
- 声明支持哪些 head size、dtype、kv cache dtype、kernel block size；
- 声明是否支持 MLA、sparse、sink、non-causal、sliding window、R-SWA、KV connector、batch invariant、DCP / PCP 等；
- 声明能消费哪些 KV cache layout；
- 在 backend 选择时做 validate_configuration()。
```

典型接口包括：

```text
get_name()
get_impl_cls()
get_builder_cls()
full_cls_name()
get_supported_head_sizes()
get_supported_kernel_block_sizes()
get_preferred_block_size()
customize_spec()
supported_kv_cache_layouts()
validate_configuration()
supports_*()
```

需要注意：当前代码中 KV cache 的 shape / stride 由 `KVCacheSpec`（例如 `AttentionSpec`、`MLAAttentionSpec`）描述，再由全局 layout 决定物理视图；backend 只通过 `customize_spec()` 和 `supported_kv_cache_layouts()` 参与。

一句话：

```text
AttentionBackend 说明“这个 backend 能不能用、能消费哪种 KV cache layout、最终谁来执行”。
```

### 3.2 `CommonAttentionMetadata`

源码位置：`vllm/v1/attention/backend.py`

`CommonAttentionMetadata` 是所有 backend 共享的 batch 级 attention 描述。

它携带：

```text
query_start_loc / query_start_loc_cpu：每个 request 的 query token 起止边界；
seq_lens：每个 request 当前序列长度；
num_reqs：当前 request 数；
num_actual_tokens：metadata 当前携带的 token 数；普通路径等于真实 token 数，但 FULL CUDA graph / padding 路径可能包含 padded token；
max_query_len：本轮单 request 最大 query 长度；
max_seq_len：当前最大上下文长度；
block_table_tensor：request → KV blocks；
slot_mapping：token → KV cache slot；
causal：是否 causal；
logits_indices_padded / num_logits_indices / max_logits_per_req：KV sharing fast prefill 等路径需要的 logits 边界；
encoder_seq_lens / encoder_seq_lens_cpu：encoder-decoder cross attention；
dcp_local_seq_lens / dcp_local_seq_lens_cpu_upper_bound：DCP 场景每个 rank 可见的本地上下文长度；
positions：token 位置；
is_prefilling：哪些 request 处于 prefill/chunked prefill；
seq_lens_cpu_upper_bound：CPU 上的 seq_lens 安全上界；
req_idx：batch 行到 runner 请求表的索引；
mm_req_doc_ranges：多模态 PrefixLM 的 bidirectional token 区间；
rswa_prefix_lens：R-SWA 每请求 prompt 长度；
mamba_prefill_checkpoints：Mamba hybrid 的 prefix checkpoint 信息。
```

它不是最终 kernel 参数，而是 backend-specific builder 的输入。

一句话：

```text
CommonAttentionMetadata 是“所有 backend 都能看懂的公共 batch 描述”。
```

### 3.3 `AttentionMetadataBuilder`

源码位置：`vllm/v1/attention/backend.py`

`AttentionMetadataBuilder` 负责把 `CommonAttentionMetadata` 转换成某个 backend 私有的 metadata。

它负责：

```text
- 接收 CommonAttentionMetadata；
- 结合 KVCacheSpec / layer_names / vLLM config / device；
- 构造 FlashAttentionMetadata、FlashInferMetadata、TritonAttentionMetadata、MLACommonMetadata 等；
- 处理 CUDA graph capture 所需的固定 shape metadata；
- 声明该 backend 对 CUDA graph 的支持级别；
- 声明是否支持 update_block_table() / update_draft_decode_metadata()。
```

典型接口：

```text
build(common_prefix_len, common_attn_metadata, fast_build=False)
build_for_cudagraph_capture(common_attn_metadata)
update_block_table(metadata, blk_table, slot_mapping)
update_draft_decode_metadata(metadata)
get_cudagraph_support(vllm_config, kv_cache_spec)
get_varlen_cudagraph_max_query_len(vllm_config, kv_cache_spec)
_init_reorder_batch_threshold(...)
```

`build()` 的 `common_prefix_len` 参数已废弃，调用方固定传 0；当前代码没有 cascade attention 选择逻辑。

一句话：

```text
AttentionMetadataBuilder 负责“把公共 metadata 翻译成某个 backend 能直接消费的格式”。
```

### 3.4 `AttentionImplBase` / `AttentionImpl`

源码位置：

- `vllm/v1/attention/backend.py`

`AttentionImplBase` 是具体 attention 执行实现的基类，保存通用属性：

```text
num_heads
head_size
scale
DCP / PCP world size 和 rank
是否需要返回 decode LSE
是否支持 PCP / DCP
是否支持 quant query input
```

`AttentionImpl` 定义普通 attention 的 forward 接口，构造参数还接收：

```text
num_kv_heads
alibi_slopes
sliding_window
kv_cache_dtype
logits_soft_cap
attn_type
kv_sharing_target_layer_name
```

对 MLA，则使用 `MLAAttentionImpl`，拆成：

```text
forward_mha()：prefill 侧 MHA 路径；
forward_mqa()：decode 侧 MQA 路径；
do_kv_cache_update()：MLA KV cache 写入。
```

一句话：

```text
AttentionImplBase / AttentionImpl 负责“真正调 kernel 算 attention”。
```

### 3.5 `Attention layer`

源码位置：`vllm/model_executor/layers/attention/attention.py`

模型里的 attention layer 是后端实现和模型 forward 的连接点。

它负责：

```text
- 在初始化时选择 backend；
- 创建 backend impl；
- 注册到 `compilation_config.static_forward_context`，forward 时经 `ForwardContext.no_compile_layers` 访问；
- forward 时从 ForwardContext 取当前层的 metadata / KV cache / slot mapping；
- 必要时先写 KV cache；
- 调用 backend impl forward；
- 对 torch.compile 暴露 unified attention opaque op。
```

一句话：

```text
Attention layer 是“模型层里调用 attention backend 的统一入口”。
```

### 3.6 `ForwardContext`

源码位置：`vllm/forward_context.py`

`ForwardContext` 是模型 forward 生命周期内的隐式参数区。

它保存：

```text
attn_metadata：按 layer name 组织的 attention metadata；
slot_mapping：按 layer name 组织的 slot mapping；
no_compile_layers：forward 期间可直接访问的静态 layer 对象映射，来源于 compilation_config.static_forward_context；
cudagraph_runtime_mode：当前是 FULL / PIECEWISE / NONE；
batch_descriptor：CUDA graph dispatch 需要的 batch 描述；
ubatch_slices：microbatch 切片；
is_padding：padding token 掩码；
dp_metadata：DP 场景的 token 信息。
```

`GPUModelRunner.execute_model()` 在模型 forward 前调用 `set_forward_context()` 注入这些信息。

一句话：

```text
ForwardContext 让模型内部 attention layer 不用显式传参，也能拿到本轮 metadata 和 KV cache。
```

---

## 4. Backend 如何选择

### 4.1 选择入口在 Attention layer 初始化

模型构建 attention layer 时，如果没有显式传入 `attn_backend`，会调用 `get_attn_backend()`。

源码位置：

- `vllm/model_executor/layers/attention/attention.py`
- `vllm/v1/attention/selector.py`

选择入口显式参数包括：

```text
head_size
dtype
kv_cache_dtype
use_mla
has_sink
use_sparse
use_mm_prefix
use_per_head_quant_scales
attn_type
num_heads
has_sliding_window
```

`block_size` 不再作为 `get_attn_backend()` 的参数传入，而是由 selector 从 `cache_config.user_specified_block_size` 推导：只有用户显式指定 block size 时才作为硬约束；否则为 `None`，让 platform / backend 反向推荐。`use_kv_connector`、`use_pcp`、`use_dcp`、`use_rswa`、`use_hisparse`、`use_adaptive_verification` 由 selector 从全局 config 推导。

也就是说 backend 选择不是只看平台，而是同时看模型结构、KV cache 配置和运行功能。

### 4.2 selector 层做配置归一

`AttentionSelectorConfig` 负责把这些条件归一成一个可缓存的配置对象。

源码位置：`vllm/v1/attention/selector.py`

然后 `_cached_get_attn_backend()` 会：

```text
1. 读取 vllm_config.attention_config.backend；
2. 如果 attention_config.backend_per_kind 命中当前 KV cache group 的 kind，则优先使用该覆盖值；
3. 否则使用全局 backend（用户指定或 None）；
4. 委托 current_platform.get_attn_backend_cls() 选择；
5. 通过 resolve_obj_by_qualname() 解析成 backend 类；
6. 返回 type[AttentionBackend]。
```

注意：`get_attn_backend()` 本身不再设置全局 KV cache layout。当前 layout 由 engine core 汇集所有 worker / backend 的 `supported_kv_cache_layouts()` 后统一解析（`resolve_kv_cache_layout`），再下发给 worker。

### 4.3 registry 维护 backend 枚举

源码位置：`vllm/v1/attention/backends/registry.py`

`AttentionBackendEnum` 维护 backend 名称到 class path 的映射，例如：

```text
FLASH_ATTN
FLASH_ATTN_DIFFKV
FLASHINFER
FLASHINFER_TS
TRITON_ATTN
TRITON_ATTN_DIFFKV
TRITON_FLASH_ATTN
TRITON_FLASHINFER
FLEX_ATTENTION
FLASHMLA
FLASHMLA_SPARSE
FLASH_ATTN_MLA
FLASH_ATTN_MLA_SPARSE
FLASHINFER_MLA
FLASHINFER_MLA_SPARSE
FLASHINFER_MLA_SPARSE_SM120
FLASHINFER_MLA_SPARSE_SM90
CUTLASS_MLA
TOKENSPEED_MLA
ROCM_AITER_MLA
ROCM_AITER_TRITON_MLA
ROCM_AITER_MLA_SPARSE
ROCM_AITER_FA
ROCM_AITER_UNIFIED_ATTN
ROCM_ATTN
ROCM_SEGMENTED_ATTN
ROCM_RDNA_ATTN
ROCM_OCTAVE
CPU_ATTN
CPU_MLA
AMX_MLA
XPU_ATTN
XPU_MLA_SPARSE
TURBOQUANT
ULTRAQUANT
HPC_ATTN
B12X
NO_ATTENTION
CUSTOM
```

registry 还支持 `register_backend()` 自定义 / 覆盖 backend，以及独立的 `MambaAttentionBackendEnum`（`MAMBA2`、`SHORT_CONV`、`LINEAR`、`GDN_ATTN`）。

### 4.4 CUDA 平台的自动优先级

源码位置：`vllm/platforms/cuda.py` 的 `_get_backend_priorities()`

CUDA 平台会按优先级尝试 backend。

非 MLA 常见优先级可以理解为：

```text
Blackwell / compute capability major 10，且非 non-causal：
  FlashInfer → FlashAttention → Triton → FlexAttention → TurboQuant
  （multimodal prefix 时先在队首加入 TRITON_FLASHINFER）

其他 CUDA（包括 SM10 的 non-causal）：
  FlashAttention → FlashInfer → Triton → FlexAttention → TurboQuant
  （SM90 + multimodal prefix 时先在队首加入 TRITON_FLASH_ATTN）
```

MLA backend 会根据 device capability、head count、KV dtype、sparse 需求等走另一套优先级。

最终逻辑是：

```text
如果用户指定 backend：
  validate_configuration() 通过就用，否则报错。

如果 auto：
  按平台优先级逐个 validate_configuration()；
  选择第一个满足条件的 backend。
```

### 4.5 FlashAttention backend 示例

源码位置：`vllm/v1/attention/backends/flash_attn.py`

`FlashAttentionBackend` 说明了典型 backend 需要定义什么：

```text
get_name()：FLASH_ATTN
get_impl_cls()：FlashAttentionImpl
get_builder_cls()：FlashAttentionMetadataBuilder
forward_includes_kv_cache_update：False
get_supported_kernel_block_sizes() / get_preferred_block_size()
customize_spec() / supported_kv_cache_layouts()
supports_head_size() / supports_dtype() / supports_kv_cache_dtype()
supports_sliding_window() / supports_non_causal() / supports_mm_prefix() / supports_sink()
supports_combination() / validate_configuration()
```

对应关系是：

```text
FlashAttentionBackend
  → FlashAttentionMetadataBuilder
  → FlashAttentionMetadata
  → Attention.forward() 先调用 unified_kv_cache_update()
  → FlashAttentionImpl.forward()
  → flash_attn_varlen_func
```

---

## 5. GPUModelRunner 如何构造 attention metadata

### 5.1 初始化阶段：按 KV cache group 创建 builders

`GPUModelRunner.initialize_kv_cache()` 会调用 `init_attn_backend()` 创建 attention groups 和 metadata builders。

源码位置：

- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/attn_utils.py`
- `vllm/v1/worker/utils.py`

核心过程：

```text
1. 把 KV-sharing 层加入其 target 所在的 KV cache group；
2. 遍历每个 KV cache group 的 layer；
3. 读取每层 attention layer 的 backend；
4. 按 backend 的 full_cls_name() + KVCacheSpec + num_heads_q 聚合成 AttentionGroup；
5. 为每个 attention group 调用 create_metadata_builders()；
6. 汇总所有 builder 的 CUDA graph support，得到 AttentionCGSupportInfo；
7. 用 compilation_config.resolve_cudagraph_mode_and_sizes() 解析最终 cudagraph mode。
```

这说明 metadata builder 不是每一层都单独创建，而是按 group 复用。

原因是：

```text
同一个 KV cache group 内，多层 attention 往往共享 block table、slot mapping 和 metadata 结构；
复用 builder / metadata 可以减少构造开销。
```

注意：同一 group 内 ubatching 开启时会有多个 builder 实例（每个 ubatch 一个），避免内部持久 buffer 互相覆盖。

### 5.2 execute_model 阶段主链路

源码入口：`vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.execute_model()`

构造 attention metadata 所处位置：

```text
GPUModelRunner.execute_model()
  → prepare_inputs()
  → prepare_attn()
  → model_state.preprocess_state()
  → build_slot_mappings_by_layer()
  → model_state.prepare_attn()
      → build_attn_metadata()
  → model_state.prepare_inputs()
  → set_forward_context()
  → model(...) / cudagraph_manager.run_pw_graph()
  → kv_connector.finish_forward()
  → sample_tokens()
```

其中 attention 相关最关键的是三步：

```text
prepare_inputs()
  准备 input_ids / positions / query_start_loc / seq_lens / logits_indices 等 token 级输入。

prepare_attn()
  由 BlockTables 生成 by-kv-cache-group 的 block table 和 slot mapping。

model_state.prepare_attn()
  构造 CommonAttentionMetadata，并交给各 backend builder 生成最终 metadata。
```

### 5.3 `prepare_inputs()` 先把 request 状态变成 token 级张量

源码位置：`vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.prepare_inputs()`

它会做：

```text
1. 根据本轮调度结果生成 batch 内的请求顺序（sort_batch_req_ids：decode / 短 extend / prefill）；
2. 用 idx_mapping 把 request 状态映射到 batch 行；
3. 生成 query_start_loc / positions / seq_lens / is_prefilling；
4. 生成 logits_indices / cu_num_logits；
5. 处理 padding、DP、LoRA、spec decode 等信息；
6. 生成 InputBatch。
```

可以把它理解成：

```text
把“请求级状态”压平成“本轮 token 级输入”。
```

### 5.4 `prepare_attn()` 同时服务 metadata 和 forward context

源码位置：`vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.prepare_attn()`

它返回两种 mapping：

```text
block_tables：
  tuple[Tensor, ...]
  按 KV cache group 组织，交给 attention metadata builder。

slot_mappings：
  Tensor，形状 [num_kv_cache_groups, num_tokens_padded]
  先由 BlockTables.compute_slot_mappings() 生成；
  再由 build_slot_mappings_by_layer() 展开成 layer_name → Tensor，交给 ForwardContext / attention layer。
```

为什么要两份？

```text
metadata 构造按 KV cache group 更自然；
模型 forward 时按 layer name 查 metadata / KV cache 更自然。
```

padding token 的 slot mapping 会填 `PAD_SLOT_ID`（值为 -1），让 KV cache update 跳过无效位置。

### 5.5 `build_attn_metadata()` 是核心翻译层

源码位置：

- `vllm/v1/worker/gpu/attn_utils.py`
- `vllm/v1/worker/gpu/model_states/default.py` 的 `ModelState.prepare_attn()`

它的主要流程：

```text
1. 根据 cudagraph mode 决定使用真实还是 padded 的 num_reqs / num_tokens；
2. 计算 query_start_loc / max_query_len / max_seq_len；
3. 遍历 KV cache group；
4. 取每个 group 的 block_table 和 slot_mapping；
5. 构造 CommonAttentionMetadata；
6. 补充 DCP / encoder / multimodal / KV sharing fast prefill 相关字段；
7. 遍历 group 内 AttentionGroup；
8. 调用 builder.build() / build_for_cudagraph_capture() / update_block_table()；
9. 生成 per-layer attn_metadata。
```

最终产出：

```text
attn_metadata：
  dict[layer_name, backend_specific_metadata]
```

spec decode 场景不再单独返回 `spec_decode_common_attn_metadata`；相关 token 布局由 `InputBatch` 的 logits / cu_num_logits 和 sampler 状态承载。

---

## 6. prefill / decode / mixed batch / spec decode 如何体现在 metadata 中

### 6.1 vLLM V1 不是用单个 mode 标记所有情况

vLLM V1 的 attention metadata 通常不是简单写一个字段：

```text
mode = prefill 或 decode
```

而是通过这些字段共同表达：

```text
num_scheduled_tokens
query_start_loc
max_query_len
seq_lens
num_computed_tokens
positions
is_prefilling
logits_indices
cu_num_logits
```

因此 prefill、decode、chunked prefill、mixed batch 可能出现在同一个 batch 中。

### 6.2 decode

普通 decode 的典型特征：

```text
每个 request 本轮通常调度 1 个 token；
query_start_loc 差分基本都是 1；
max_query_len = 1；
seq_lens = num_computed_tokens + 1；
logits_indices = 每个 request 当前 token 的位置；
slot mapping 指向新 token 应写入的 KV slot。
```

如果启用 speculative decoding，则每个 request 可能是：

```text
1 个真实 token + N 个 draft token
```

此时 uniform decode query length 变为：

```text
1 + num_spec_tokens
```

### 6.3 prefill

prefill 的典型特征：

```text
某个 request 本轮调度多个 prompt token；
max_query_len 可能大于 1；
positions 从 num_computed_tokens 开始连续增长；
slot mapping 会覆盖这一段 prompt token 写入 KV cache 的位置；
通常只需要最后位置的 logits 用于采样。
```

如果请求 prompt logprobs，则可能需要额外位置的 logits，但这属于 logits / sampling 阶段的需求。

### 6.4 chunked prefill

chunked prefill 是“长 prompt 被拆成多个 step 计算”。

它的特征：

```text
num_computed_tokens < num_prompt_tokens；
本轮只处理 prompt 的一个 chunk；
positions 从已计算位置继续；
seq_lens 只推进到当前 chunk 末尾；
非最后 chunk 产生的 sampled token 会被采样阶段忽略。
```

所以 chunked prefill 不是一种独立 backend，而是通过 `num_computed_tokens`、`num_scheduled_tokens` 和 logits selection 共同表达。

### 6.5 mixed batch

vLLM serving 中常见 mixed batch：

```text
request A：decode 1 token
request B：prefill 128 tokens
request C：chunked prefill 64 tokens
request D：spec decode 1 + N tokens
```

这些 request 会被压平成一个 token batch。

关键边界靠 `query_start_loc` 表达：

```text
query_start_loc = [0, len(A), len(A)+len(B), ...]
```

attention backend 通过 `query_start_loc`、`seq_lens`、`block_table`、`slot_mapping` 分清每个 request。

### 6.6 spec decode

spec decode 会影响两类 metadata：

```text
1. attention metadata：
   本轮 query 可能包含多个 draft token，seq_lens / positions / slot_mapping 都要覆盖这些位置。

2. sampling metadata：
   需要知道哪些 logits 对应 draft token 验证，哪些对应 bonus token。
```

当前 GPU runner 中，这部分由 `InputBatch` 的 `logits_indices` / `cu_num_logits` 以及 `vllm/v1/worker/gpu/sample/` 下的 sampler 状态承载；attention 侧仍只消费 `CommonAttentionMetadata` 中与本轮 token / KV 相关的字段。

---

## 7. block table / slot mapping 如何连接 paged KV cache

### 7.1 三层结构

Worker / ModelRunner 侧的 KV cache 使用可以分成三层：

```text
1. 底层 KV cache tensor
   Worker 初始化时分配的 GPU KV cache 物理内存。

2. BlockTables block table
   request index → block ids。

3. slot mapping / attention metadata
   token → 具体 KV cache slot。
```

主链路：

```text
Scheduler 分配 block ids
  → GPUModelRunner 把 block ids 写入请求状态
  → prepare_inputs() 计算 positions / query_start_loc
  → BlockTables.gather_block_tables() / compute_slot_mappings()
  → prepare_attn()
  → build_slot_mappings_by_layer()
  → build_attn_metadata()
  → AttentionImpl 使用 block table 读历史 KV，用 slot mapping 写当前 KV
```

### 7.2 block table 是请求级映射

`block table` 记录每个 request 拥有哪些 KV blocks。

语义：

```text
request index
  → logical token block index
  → physical KV block id
```

它用于告诉 attention kernel：

```text
当前 request 的历史上下文 KV 分布在哪些 physical blocks。
```

### 7.3 slot mapping 是 token 级映射

`slot mapping` 记录本轮每个 token 的 K/V 要写到 KV cache 的哪个 slot。

语义：

```text
当前 batch 第 i 个 token
  → request index
  → token position
  → block id + block 内 offset
  → KV cache slot
```

它用于告诉 KV update：

```text
当前算出来的 key/value 应该写入哪个位置。
```

### 7.4 两者不是一回事

```text
block table：
  request → block ids
  偏历史上下文读取。

slot mapping：
  token → KV cache slot
  偏当前 token 写入。
```

Attention backend 同时需要两者：

```text
读历史 KV：看 block table + seq_lens。
写当前 KV：看 slot mapping。
```

---

## 8. Attention forward 如何读写 KV cache

### 8.1 forward 外层先设置 context

`GPUModelRunner.execute_model()` 在 `self.model(...)` 前设置：

```text
set_forward_context(
  attn_metadata,
  vllm_config,
  num_tokens,
  cudagraph_runtime_mode,
  num_tokens_across_dp,
  batch_descriptor,
  ubatch_slices,
  slot_mapping,
  skip_compiled,
  is_padding,
)
```

源码位置：`vllm/v1/worker/gpu/model_runner.py`

这样模型内部 attention layer 可以通过当前 context 拿到 metadata。

### 8.2 Attention layer 从 context 取当前层信息

模型执行到某层 attention 时，会通过 layer name 取：

```text
当前层 backend-specific attn_metadata；
当前层 Attention module；
当前层 KV cache tensor；
当前层 slot mapping。
```

源码位置：`vllm/model_executor/layers/attention/attention.py` 的 `get_attention_context()`

### 8.3 写 KV cache

对普通 attention，当前 token 的 key/value 需要写入 paged KV cache。

写入依据是：

```text
key tensor / value tensor
  + kv_cache tensor
  + slot_mapping
  + kv_cache_dtype / scale
```

多数 V1 attention backend（如 FlashAttention、FlashInfer、Triton、Flex、CPU、ROCm 等）声明 `forward_includes_kv_cache_update=False`，因此 `Attention.forward()` 会先通过 `unified_kv_cache_update()` 写 KV cache，再调用 backend forward。如果某个 backend 声明 `forward_includes_kv_cache_update=True`，KV 写入才会留在 impl forward 内部完成。

FlashAttention 的 `do_kv_cache_update()` 会调用 `reshape_and_cache_flash()`，按照 `slot_mapping` 写 KV cache。

源码位置：`vllm/v1/attention/backends/flash_attn.py`

### 8.4 读 KV cache

attention kernel 读取历史 KV 时依赖：

```text
kv_cache tensor
block_table
seq_lens
query_start_loc
max_seq_len
max_query_len
```

FlashAttention 非 encoder 路径会把这些 metadata 传给 varlen flash attention kernel。

对于 paged KV cache，kernel 不是读取一段连续 `[0:seq_len]` 内存，而是通过 block table 找到每个逻辑 block 对应的物理 block。

### 8.5 输出 hidden states

backend impl forward 输出 attention 后的 hidden states，然后模型继续执行 MLP / 后续层。

最后一个 PP rank 会再基于 `logits_indices` 计算 logits：

```text
hidden_states[logits_indices]
  → model.compute_logits()
  → ExecuteModelState
  → sample_tokens()
```

`execute_model()` 计算 logits 后缓存 `ExecuteModelState` 并返回 `None`，EngineCore 随后调用 `sample_tokens()` 生成 `ModelRunnerOutput`。所以 attention 的输出不是最终 token，而是模型 hidden states 的一部分。

---

## 9. KV cache layout 和 backend 的关系

### 9.1 backend 声明能消费的 layout

当前代码中 cache 形状由 spec 和全局 layout 决定，而不是由 backend 直接给出：

```text
AttentionSpec / MLAAttentionSpec 描述每层 KV cache 的 block size、head 数、head size、dtype、量化模式；
CacheConfig 的全局 kv_cache_layout 决定物理维度顺序；
AttentionBackend.supported_kv_cache_layouts() 声明该 backend 能消费的 layout。
```

因此 `AttentionBackend` 提供：

```text
supported_kv_cache_layouts()
customize_spec()
get_supported_kernel_block_sizes()
get_preferred_block_size()
```

### 9.2 layout 由 engine core 统一解析

`resolve_kv_cache_layout()` 会汇集所有 worker / backend 支持的 layout，选出一个所有 backend 都能接受、且最多 backend 首选的 layout。worker 再按该 layout 创建 KV cache 视图。

这也是为什么 backend 选择发生在模型 attention layer 初始化阶段，而 layout 解析发生在 engine core 的 KV cache 初始化之前。

### 9.3 KV connector 对 layout 的约束

KV connector 依赖跨层统一的 KV cache 视图和 layout。相关约束由 backend 的 `supported_kv_cache_layouts()` 与 connector 自身偏好共同决定；如果 connector 的偏好与所有 backend 的交集冲突，会退回兼容 layout 或报错。

---

## 10. prefix cache 如何影响 attention

### 10.1 prefix cache 命中先发生在 Scheduler / KVCacheManager

prefix cache 命中不是 attention backend 自己发现的。

大致链路：

```text
KVCacheManager 发现 prefix blocks 可复用
  → Scheduler 更新 num_computed_tokens / block_ids
  → SchedulerOutput 携带这些状态给 Worker
  → Worker 更新请求状态
  → attention metadata 中体现为 block table + num_computed_tokens + positions
```

Worker / attention 侧只消费结果。

### 10.2 当前代码没有 cascade attention 路径

当前 `AttentionMetadataBuilder.build()` 的 `common_prefix_len` 参数已废弃，调用方固定传 0；backend 中也没有 cascade attention 选择逻辑。多个 request 共享 prefix 的收益，主要体现在：

```text
Scheduler 命中 prefix cache 后减少本轮需要计算的 token；
attention 只对剩余 suffix token 做 forward；
历史 prefix KV 通过 block table + seq_lens 正常读取。
```

### 10.3 common_prefix_len 的位置

`SchedulerOutput` 已不再携带 `num_common_prefix_blocks`；attention metadata 也不再据此拆 prefix / suffix。

### 10.4 对 metadata 和 CUDA graph 的影响

由于没有 cascade 分支，attention metadata 不需要 prefix/suffix 专用字段，CUDA graph 也不需要为 cascade 单独降级。

---

## 11. KV connector hook 如何挂到 attention layer 边界

### 11.1 ModelRunner 侧包住整个 forward

KV connector 在 ModelRunner 侧的入口是 `KVConnector` / `ActiveKVConnector`。

源码位置：`vllm/v1/worker/gpu/kv_connector.py`

forward 前后大致流程：

```text
pre_forward(scheduler_output, input_batch, attn_metadata)
  → 绑定 connector metadata
  → start_load_kv
  → model forward
finish_forward()
  → wait_for_save / 收集完成状态
no_forward(scheduler_output)
  → 0-token step 时推进 KV transfer
```

在 `GPUModelRunner.execute_model()` 中，KV connector 的 `pre_forward()` / `finish_forward()` 分别包住模型 forward。

源码位置：`vllm/v1/worker/gpu/model_runner.py`

### 11.2 Attention layer 侧做逐层 wait/save

源码位置：`vllm/model_executor/layers/attention/kv_transfer_utils.py`

`maybe_transfer_kv_layer` 装饰 attention custom op。

每层 attention 执行时：

```text
attention layer 前：
  connector.wait_for_layer_load(layer_name)

attention layer 后：
  connector.save_kv_layer(layer_name, kv_cache, attn_metadata)
```

这样 KV connector 可以做到逐层 KV load / save，而不是只能在整个模型 forward 前后做粗粒度操作。

### 11.3 0-token step 也可能需要 connector

如果本轮没有 token 需要 forward，但外部 KV 传输仍要推进，会走：

```text
kv_connector.no_forward(scheduler_output)
```

这说明：

```text
KV connector 的生命周期不完全等同于模型 forward 生命周期；
有些 step 只是在推进 KV transfer 状态。
```

---

## 12. CUDA graph / torch.compile 对 attention 路径的约束

### 12.1 backend builder 声明 CUDA graph 支持级别

源码位置：`vllm/v1/attention/backend.py`

`AttentionCGSupport` 常见级别：

```text
ALWAYS：
  该 backend 对 CUDA graph 支持较完整，支持 mixed prefill-decode。

UNIFORM_BATCH：
  需要 batch 内 query length 一致，可用于 spec decode。

UNIFORM_SINGLE_TOKEN_DECODE：
  只适合单 token decode 这类固定形状。

NEVER：
  不支持 CUDA graph。
```

每个 `AttentionMetadataBuilder` 通过 `get_cudagraph_support()` 暴露自己的能力，通过 `get_varlen_cudagraph_max_query_len()` 暴露 FULL graph 可重放的最大逐请求 query 长度。

### 12.2 ModelRunner 汇总所有 builder 的限制

`init_attn_backend()` 返回 `AttentionCGSupportInfo`，`GPUModelRunner` 会取最保守的支持级别，再调用 `compilation_config.resolve_cudagraph_mode_and_sizes()` 解析最终 cudagraph mode 和 capture sizes。

源码位置：

- `vllm/v1/worker/gpu/attn_utils.py`
- `vllm/v1/worker/gpu/model_runner.py`

这意味着：

```text
只要某个 attention backend 不支持某种 graph 模式，整个模型执行就要降级到兼容模式。
```

### 12.3 runtime 根据 batch descriptor 选择 FULL / PIECEWISE / NONE

`BatchExecutionDescriptor` 与 `ModelCudaGraphManager` 会判断：

```text
- 当前是否 uniform decode；
- token 数是否命中 capture size；
- 是否有 encoder input；
- 是否需要 DP padding；
- 是否需要 microbatch；
- LoRA / compile config 是否允许 graph replay。
```

源码位置：`vllm/v1/worker/gpu/cudagraph_utils.py`

最终通过 `cudagraph_manager` 选择：

```text
FULL
PIECEWISE
NONE
```

### 12.4 CUDA graph capture 需要专门构造 metadata

capture / warmup 时会跑 dummy input。

注意点：

```text
- dummy run 也要构造 attention metadata；
- slot mapping 通常填 PAD_SLOT_ID（-1），避免真实写 KV cache；
- capture 时调用 build_for_cudagraph_capture()；
- max_seq_len 使用 max_model_len，避免 kernel 选择在 replay 时不一致。
```

源码位置：

- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/model_states/default.py`
- `vllm/v1/worker/utils.py`

### 12.5 torch.compile 通过 opaque attention op 隔离复杂逻辑

源码位置：`vllm/model_executor/layers/attention/attention.py`

Attention layer 通常会把 attention 包成：

```text
torch.ops.vllm.unified_attention_with_output
```

这样做的意义是：

```text
- 对 torch.compile 来说，attention 是一个 opaque custom op；
- 编译器不需要理解复杂的 paged KV / block table / backend 分支；
- attention 内部仍可按当前 backend 调 FlashAttention / FlashInfer / Triton 等 kernel；
- KV connector hook 也可以包在 custom op 边界上。
```

---

## 13. 主链路完整展开

把 attention 放回一次 `execute_model()`，完整关系是：

```text
EngineCore.step()
  → Scheduler.schedule()
      → 决定 scheduled requests
      → 分配 / 复用 KV blocks
      → 输出 kv_connector_metadata

  → Executor.execute_model()
  → Worker.execute_model()
  → GPUModelRunner.execute_model()
      → 判断 batch execution（cudagraph mode / padding / ubatch）
      → prepare_inputs()
          → 生成 InputBatch
          → query_start_loc / positions / seq_lens / is_prefilling
          → logits_indices / cu_num_logits

      → prepare_attn()
          → gather_block_tables()
          → compute_slot_mappings()

      → model_state.preprocess_state()
      → build_slot_mappings_by_layer()

      → model_state.prepare_attn()
          → build_attn_metadata()
          → CommonAttentionMetadata
          → backend-specific AttentionMetadata
          → per-layer attn_metadata

      → model_state.prepare_inputs()
      → set_forward_context(attn_metadata, slot_mapping, batch_descriptor, ...)
      → kv_connector.pre_forward()
      → execute_model() 内的 model(**model_inputs)
          → model layers
          → Attention.forward()
          → unified_attention_with_output()
          → get_attention_context(layer_name)
          → KV connector wait_for_layer_load()
          → KV cache update by slot_mapping
          → backend impl forward reads block_table / kv_cache
          → KV connector save_kv_layer()

      → kv_connector.finish_forward()
      → hidden_states
      → compute_logits(hidden_states[logits_indices])
      → 保存 ExecuteModelState
      → return None

  → EngineCore / model_executor.sample_tokens()
      → ModelRunnerOutput
  → Scheduler.update_from_output()
```

这条链路里，attention 的核心输入可以压缩成：

```text
query / key / value tensor
  + KV cache tensor
  + block table
  + slot mapping
  + seq_lens
  + query_start_loc
  + backend-specific metadata
```

---

## 14. 关键数据结构关系

### 14.1 `AttentionBackend`

后端能力与 KV cache layout 的声明者。

```text
backend name
impl class
metadata builder class
supported kernel block sizes / preferred block size
supported KV cache layouts / customize_spec
capability validation
```

### 14.2 `AttentionSelectorConfig`

backend 选择时的归一化输入。

```text
head_size / dtype / kv_cache_dtype / block_size
use_mla / use_sparse / has_sink / use_mm_prefix
attn_type / has_sliding_window
use_non_causal / use_batch_invariant
use_kv_connector / use_pcp / use_dcp / use_rswa / use_hisparse
use_adaptive_verification
```

### 14.3 `AttentionGroup`

ModelRunner 初始化阶段把多个 layer 聚合成的 attention metadata 构造单元。

```text
backend class + KVCacheSpec + num_heads_q + layer_names
```

### 14.4 `CommonAttentionMetadata`

公共 batch 描述。

```text
query_start_loc
seq_lens
max_query_len
max_seq_len
block_table_tensor
slot_mapping
positions
is_prefilling
```

### 14.5 backend-specific `AttentionMetadata`

具体 backend 的运行时 metadata。

例如 FlashAttentionMetadata 会额外保存：

```text
scheduler_metadata
max_num_splits
mm_prefix_query_range_tensor
rswa_prefix_lens / rswa_window
dcp_context_kv_lens / max_dcp_context_kv_len
```

### 14.6 `ForwardContext`

forward 生命周期内的隐式参数区。

```text
per-layer attn_metadata
per-layer slot_mapping
no_compile_layers / static_forward_context 中注册的静态对象
cudagraph_runtime_mode
batch_descriptor
ubatch_slices
is_padding
```

### 14.7 `BlockTables` block table

请求级 KV block 映射。

```text
req_index → block ids
```

### 14.8 `slot_mapping`

token 级 KV slot 映射。

```text
token_index → kv cache slot
```

---

## 15. 和已有专题的关系

Attention 子系统和以下专题强相关：

```text
../executor_worker_model_runner/06_prepare_inputs_and_attention_metadata.md
  解释 ModelRunner 如何准备 input_ids / positions / attention metadata。

../executor_worker_model_runner/07_model_forward_and_logits.md
  解释 set_forward_context、model(**model_inputs)、hidden_states / logits 的位置。

../executor_worker_model_runner/09_worker_kv_cache_interaction.md
  解释 Worker / ModelRunner 如何使用 block table / slot mapping / KV connector。

../kv_cache_transfer/07_worker_kv_connector_flow.md
  解释 KV connector 如何在 Worker / ModelRunner 中 load/save KV。

../scheduler/05_prefix_and_external_kv_hits.md
  解释 prefix cache / external KV 命中如何先在 Scheduler 侧体现。

../scheduler/06_kv_block_allocation_and_preemption.md
  解释 KV block 分配、抢占和释放的资源账本。
```

可以按下面方式串起来：

```text
Scheduler 文档：
  解释 block 为什么这样分配。

executor_worker_model_runner 文档：
  解释 SchedulerOutput 如何进入 Worker 并变成 forward。

attention 文档：
  解释 forward 内 attention metadata / KV cache / backend kernel 如何工作。

kv_cache_transfer 文档：
  解释外部 KV load/save 如何插入 attention 层边界。
```

---

## 16. 容易混淆的点

### 16.1 AttentionBackend 是 kernel 吗？

不是。

`AttentionBackend` 是能力描述和工厂入口；真正执行的是 `AttentionImpl` 及其调用的底层 kernel。

### 16.2 CommonAttentionMetadata 是最终 kernel 参数吗？

不是。

它是公共描述，最终还要经 `AttentionMetadataBuilder` 转成 backend-specific metadata。

### 16.3 block table 和 slot mapping 是一回事吗？

不是。

```text
block table：request → block ids
slot mapping：token → KV cache slot
```

### 16.4 prefill / decode 是两个完全不同 batch 吗？

不是。

vLLM 可以 mixed batch，prefill、decode、chunked prefill、spec decode 通过 `query_start_loc`、`seq_lens`、`positions`、`is_prefilling` 等字段共同表达。

### 16.5 prefix cache 是 attention backend 自己发现的吗？

不是。

prefix cache 命中主要由 Scheduler / KVCacheManager 决定；attention 侧只消费已经分配好的 block table 和 num_computed_tokens。

### 16.6 KV connector 是 forward 后统一处理的吗？

不是。

它既在 ModelRunner forward 外层有生命周期，也在每层 attention 前后有 hook。

### 16.7 CUDA graph 只影响模型外层吗？

不是。

CUDA graph 会影响：

```text
attention metadata shape
padding token / request
slot mapping 是否填 PAD_SLOT_ID
builder 是否走 build_for_cudagraph_capture()
backend 是否支持 graph replay
custom op / compile 边界
```

---

## 17. 推荐阅读路线

### 17.1 快速建立全局印象

```text
attention_overview.md
  → 01_attention_role.md
  → 02_backend_selection.md
  → 06_attention_forward_flow.md
```

### 17.2 按执行链路完整阅读

```text
attention_overview.md
  → 03_attention_metadata_builder.md
  → 04_prefill_decode_metadata.md
  → 05_slot_mapping_and_block_table.md
  → 06_attention_forward_flow.md
  → 07_kv_cache_layout_and_backend.md
```

### 17.3 深入 prefix / external KV

```text
08_cascade_attention.md
  → 09_attention_and_kv_connector_hooks.md
  → ../scheduler/05_prefix_and_external_kv_hits.md
  → ../kv_cache_transfer/07_worker_kv_connector_flow.md
```

### 17.4 深入 backend 和算法家族

```text
attention_methods/12_flash_attention_family.md
  → attention_methods/13_paged_attention.md
  → attention_methods/15_mla_attention.md
  → attention_methods/17_flashinfer_flashmla_triton_backends.md
  → attention_methods/18_hma_and_kv_cache_layout.md
```

### 17.5 深入 CUDA graph / compile

```text
10_cuda_graph_compile_interaction.md
  → ../executor_worker_model_runner/10_executor_worker_lifecycle.md
  → vllm/v1/worker/gpu/cudagraph_utils.py
  → vllm/compilation/
```

---

## 18. 文档定位

```text
attention_overview.md：
  总览主文档，适合快速建立 attention 子系统全局图。

01-10：
  按问题拆开的专题文档，适合逐段精读 attention 主链路源码。

attention_methods/11-18：
  专门解释各种 attention 名词、结构、backend、KV layout 和优化策略。
```

---

## 19. 一句话总结

vLLM V1 attention 子系统的本质，是把 Scheduler 已经决定好的“本轮请求和 KV blocks”，翻译成 attention backend 可执行的 `block table + slot mapping + metadata + KV cache layout`，再通过 ForwardContext 注入模型 forward，让每层 attention backend 正确读写 paged KV cache。

最核心的主线是：

```text
SchedulerOutput
  → InputBatch / block table
  → positions / query_start_loc / seq_lens
  → slot mapping
  → CommonAttentionMetadata
  → backend-specific AttentionMetadata
  → ForwardContext
  → Attention.forward()
  → AttentionImpl.forward()
  → paged KV cache read/write
  → hidden states
```

如果只记住一句话：

```text
block table 告诉 attention “历史 KV 在哪些 block”，slot mapping 告诉 attention “当前 KV 写到哪里”，metadata builder 告诉 backend “这一批 token 应该怎么被 kernel 看见”。
```
