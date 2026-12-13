# 06. Attention metadata 在 CUDA graph capture 下有什么特殊处理？

源码位置：

- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/attn_utils.py`
- `vllm/v1/worker/gpu/cudagraph_utils.py`
- `vllm/v1/worker/gpu/model_states/`
- `vllm/v1/worker/gpu/block_table.py`
- `vllm/v1/attention/backend.py`
- `vllm/v1/attention/backends/flash_attn.py`
- `vllm/v1/attention/backends/triton_attn.py`
- `vllm/v1/attention/backends/flashinfer.py`
- `vllm/v1/attention/backends/mla/`
- `vllm/v1/worker/utils.py`

本问题关注：`GPUModelRunner` 在 CUDA Graph capture / replay 场景下如何构造 attention metadata；哪些字段需要按 padded shape 固定；哪些字段可以每轮更新；为什么 full cudagraph 对 attention metadata 的要求比 piecewise cudagraph 更高；不同 attention backend 如何通过 `build_for_cudagraph_capture()` 和 `AttentionCGSupport` 表达自己的能力边界。

---

## 1. 一句话回答

CUDA Graph replay 要求 kernel launch 形态、输入 tensor 地址和关键 metadata shape 稳定；对 attention 来说，这不只是 `input_ids / positions` 固定，还包括 `query_start_loc / seq_lens / block_table / slot_mapping / max_query_len / max_seq_len / backend wrapper / scheduler metadata` 等 attention metadata 必须在 capture 和 replay 间保持同一种结构。

主链路是：

```text
GPUModelRunner.execute_model()
  → dispatch_cg_and_sync_dp()
      → 得到 BatchExecutionDescriptor（cg_mode / num_tokens / num_reqs）
  → prepare_inputs()
      → 按 padded 尺寸写 input buffer、query_start_loc、seq_lens
  → prepare_attn()
      → gather_block_tables(num_reqs_padded=...)
      → compute_slot_mappings(num_tokens_padded=...)
  → model_state.prepare_attn() 或 UBatchRunner.prepare()
      → build_attn_metadata()
      → 构造 CommonAttentionMetadata
      → capture 时 for_cudagraph_capture=True
      → 每个 AttentionMetadataBuilder 生成 backend metadata
  → FULL: run_fullgraph()
    其他: set_forward_context(attn_metadata, cudagraph_runtime_mode, batch_descriptor, ...)
          → attention layer 从 ForwardContext 取 metadata
```

所以可以把核心结论压缩成：

```text
CudaGraphManager 决定要不要固定 shape；
build_attn_metadata() 把固定后的 shape 翻译成 attention metadata；
AttentionMetadataBuilder 决定某个 backend 如何在 capture/replay 下保持 metadata 可复用。
```

---

## 2. 先给结论：哪些字段最关键

`CommonAttentionMetadata` 是所有 backend metadata 的公共输入，定义在 `vllm/v1/attention/backend.py`。

关键字段可以分成六类。

### 2.1 batch 边界字段

```text
query_start_loc
query_start_loc_cpu
num_reqs
num_actual_tokens
max_query_len
max_seq_len
```

含义：

- `query_start_loc`：每个 request 的 query token 在本轮 token buffer 里的起止位置（GPU）
- `query_start_loc_cpu`：CPU 副本，`token_to_req_indices()` 等需要它
- `num_reqs`：本轮 request 数；full cudagraph 下可能是 padded request 数
- `num_actual_tokens`：名字叫 actual，但在 full cudagraph 下可能是 padded token 数（字段注释里已标注 “rename to num_tokens since it may be padded”）
- `max_query_len`：区分 decode / spec decode / prefill 的关键字段
- `max_seq_len`：很多 backend 用它选 kernel 或 plan workspace

### 2.2 KV cache 索引字段

```text
block_table_tensor
slot_mapping
seq_lens
seq_lens_cpu_upper_bound
```

含义：

- `block_table_tensor`：request → KV block id 映射
- `slot_mapping`：token → KV cache slot 映射
- `seq_lens`：每个 request 当前上下文长度
- `seq_lens_cpu_upper_bound`：CPU 上的上界；prefill 行与异步 spec decode 之外的行是精确值

在 cudagraph padding 下：

```text
padding request 的 block_table 行是 0（NULL_BLOCK_ID）；
padding token 的 slot_mapping 是 PAD_SLOT_ID（-1）；
seq_lens / query_start_loc 的切片长度要和 padded request 数一致；
padding request 的 seq_lens 是 0，query_start_loc 尾部非递减到 padded token 数。
```

### 2.3 控制 attention 行为的字段

```text
causal
is_prefilling
mm_req_doc_ranges
positions
rswa_prefix_lens
```

含义：

- `causal`：是否因果 attention；PrefixLM / 多模态 prefix 可能局部非因果，也可以是按 KV cache group 的 tensor
- `is_prefilling`：Mamba / linear 等 backend 用它区分真实 decode 与短 extend
- `mm_req_doc_ranges`：多模态 PrefixLM 的 bidirectional token 区间
- `positions`：某些 backend 用来预计算 position-dependent metadata
- `rswa_prefix_lens`：R-SWA 的每请求 prefix 长度

### 2.4 encoder / cross attention 字段

```text
encoder_seq_lens
encoder_seq_lens_cpu
```

只在 cross attention / encoder-decoder 相关 KV cache group 中使用。

capture 时 encoder length 不能随便为空，因为 backend 可能用它确定 `max_seqlen_k` 或 plan 形态（见第 12 节）。

### 2.5 DCP / PCP 字段

```text
dcp_local_seq_lens
dcp_local_seq_lens_cpu_upper_bound
req_idx
```

Decode Context Parallelism 下，每个 rank 看到本地 shard 的 context length；capture/replay 时它也必须按 padded request 数切片并拷到 GPU。`req_idx` 标记每行请求在 runner 请求表里的下标，PCP 切片共享同一行的多个 chunk 会相邻。

### 2.6 spec decode / fast prefill / Mamba 辅助字段

```text
logits_indices_padded
num_logits_indices
max_logits_per_req
mamba_prefill_checkpoints
```

- 前三个由 `FastPrefillHelper.prepare()` 填充，用于 KV-sharing fast prefill（此时 backend 只需要 logits 行的 metadata）
- `mamba_prefill_checkpoints` 是 Mamba 的 per-group 显式 prefill checkpoint 映射

---

## 3. attention metadata 为什么会影响 CUDA Graph

CUDA Graph capture 记录的是一段 GPU work graph。

对 attention 来说，graph 是否能 replay 取决于：

```text
1. kernel launch grid 是否稳定；
2. 参与 kernel 的 tensor shape 是否稳定；
3. wrapper / plan 对象是否复用同一类执行路径；
4. kernel 内部读取的 metadata tensor 地址是否稳定；
5. prefill / decode / DCP / encoder 分支是否和 capture 时一致。
```

attention metadata 正好决定这些东西。

### 3.1 max_query_len 决定 kernel routine

`max_query_len` 是最关键的 shape 语义之一。

普通 decode：

```text
max_query_len = 1
```

spec decode 验证步：

```text
max_query_len = decode_query_len
              = num_spec_tokens_for_verification
                + num_new_sampled_tokens_per_step
```

mixed prefill-decode：

```text
max_query_len = 本轮最长 prefill chunk 长度
```

capture 侧，`CudaGraphManager` 把这个上界写进 `BatchExecutionDescriptor.max_query_len`；dispatch 时 `_is_compatible()` 要求 `desc.max_query_len >= 实际 max_query_len`，因此“为 1 token decode 录的图”不会被拿去 replay 一个长 prefill。

`AttentionMetadataBuilder.get_varlen_cudagraph_max_query_len()` 让 backend 声明自己能 replay 的最大每请求 query 长度：`ALWAYS` 之外需要显式上界，`NEVER` 视为不可 replay。

### 3.2 block_table 和 slot_mapping 决定 KV cache 写读位置

attention forward 通常会：

```text
先 reshape/cache 当前 token 的 K/V
再根据 block_table 读历史 KV
```

如果 full cudagraph capture 录的是 padded shape，replay 时 padding token 也会进入固定 shape 的 kernel launch。

因此：

```text
padding token 的 slot_mapping 必须是 PAD_SLOT_ID（-1），避免写入真实 KV cache；
padding request 的 block_table 行必须是 0（NULL_BLOCK_ID），避免读到旧 request 的 block。
```

### 3.3 metadata Python 对象结构也要稳定

不同 backend metadata 可能包含：

```text
FlashAttentionMetadata
TritonAttentionMetadata
FlashInferMetadata
MLACommonMetadata
MambaAttentionMetadata
```

这些 dataclass 里可能又包含：

```text
wrapper 对象
scheduler_metadata tensor
workspace buffer
prefix metadata
```

如果 capture 时 metadata 有某个字段，replay 时换成另一种结构，就可能导致：

```text
走不同 Python 分支；
调用不同 kernel；
kernel launch 参数数量或 shape 变化；
graph replay 不再安全。
```

---

## 4. build_attn_metadata() 的整体职责

入口：`vllm/v1/worker/gpu/attn_utils.py` 的 `build_attn_metadata()`，由 `model_state.prepare_attn()` 调用。

它不是某一个 backend 的逻辑，而是统一做四层转换：

```text
1. 接收入参里的本轮公共 batch 信息（num_reqs / num_tokens / query_start_loc / seq_lens / ...）；
2. 每个 KV cache group 构造一份 CommonAttentionMetadata；
3. 按 attention group（backend + kv_cache_spec + num_heads_q 去重）派发给 builder；
4. 返回 per-layer attn_metadata，放入 ForwardContext。
```

整体伪代码：

```text
build_attn_metadata(...):
  seq_lens = seq_lens[:num_reqs]
  rswa_prefix_lens → 不足 num_reqs 时补 0（FULL graph 的 padded request 必须 prompt_len = 0）
  dcp_local_seq_lens / dcp_local_seq_lens_cpu_upper_bound / seq_lens_cpu_upper_bound 都切到 num_reqs

  for i in range(num_kv_cache_groups):
      groups = groups_with_metadata_builders(attn_groups[i])
      common_attn_metadata = CommonAttentionMetadata(
          query_start_loc      = query_start_loc_gpu,
          query_start_loc_cpu  = query_start_loc_cpu,
          seq_lens             = seq_lens,
          seq_lens_cpu_upper_bound = seq_lens_cpu_upper_bound,
          max_seq_len          = max_seq_len,
          num_reqs             = num_reqs,
          num_actual_tokens    = num_tokens,
          max_query_len        = max_query_len,
          block_table_tensor   = block_tables[i],
          slot_mapping         = slot_mappings[i],
          causal               = group_causal,
          ...  # dcp / positions / is_prefilling / mm_req_doc_ranges / rswa_prefix_lens / req_idx
          **model_specific_attn_metadata.get_extra_common_attn_kwargs(i, num_reqs),
      )

      for attn_group in groups:
          builder = attn_group.get_metadata_builder(ubatch_idx)
          if 可复用（MambaSpec 且 supports_update_block_table 且无 prefill checkpoint）:
              metadata = builder.update_block_table(cached, block_table, slot_mapping)
          elif for_cudagraph_capture:
              metadata = attn_group.build_metadata_for_cudagraph_capture(cm, ubatch_idx)
          else:
              metadata = attn_group.build_metadata(cm, ubatch_idx, **extra_kwargs)
          for layer_name in attn_group.layer_names:
              attn_metadata[layer_name] = metadata
```

`AttentionGroup.build_metadata_for_cudagraph_capture()`（`vllm/v1/worker/utils.py`）只是把调用转给 `builder.build_for_cudagraph_capture()`，并在 backend 需要 kernel block size 时先把 block table 映射成 kernel block table。

`build_attn_metadata()` 里的 `causal` 支持三种形态：

```text
bool                    → 所有 group 共用
torch.Tensor            → 所有 group 共用
Mapping[int, bool]      → 按 KV cache group id 取，默认 True
```

用于 hybrid drafter（混合 SWA / full attention）这类模型。

---

## 5. capture 路径和普通路径的核心差异

### 5.1 capture 时 max_seq_len 用 max_model_len

`model_state.prepare_attn()` 中：

```text
if for_capture:
    # Capture with worst-case max_seq_len so the graph is valid at any replay.
    max_seq_len = self.max_model_len
else:
    max_seq_len = seq_lens_cpu_upper_bound[:num_reqs].max().item()
```

这样做是为了让某些 backend 在 capture 时看到足够大的 `max_seq_len`，尤其是 sliding window 模型或会按 `max_seq_len` 选择 kernel / 划分 workspace 的 backend。

注意：这并不表示真实 replay 时所有 request 的 `seq_lens` 都等于 `max_model_len`；它只是让 metadata 中的上界足够覆盖目标执行路径。

### 5.2 capture 时调用 build_for_cudagraph_capture()

核心分支在 `build_attn_metadata()`：

```text
if for_cudagraph_capture:
    metadata = attn_group.build_metadata_for_cudagraph_capture(common_attn_metadata, ubatch_idx)
else:
    metadata = attn_group.build_metadata(common_attn_metadata, ubatch_idx, **extra_kwargs)
```

`AttentionMetadataBuilder` 的默认实现是：

```text
build_for_cudagraph_capture(cm):
    return build(common_prefix_len=0, common_attn_metadata=cm)
```

所以：

```text
没有重写的 backend，capture metadata 和普通 build 基本一致；
重写的 backend，可以专门调整 capture 下的 seq_lens / wrapper / workspace / scheduler metadata。
```

`build()` 的 `common_prefix_len` 参数已标注为 deprecated、恒为 0，只为兼容树外 builder 保留。

### 5.3 普通路径可以复用 metadata 并更新 block table

非 capture 路径中，`build_attn_metadata()` 有一个 `cached_metadata` 缓存，但复用条件很窄：

```text
builder.supports_update_block_table
且 isinstance(attn_group.kv_cache_spec, MambaSpec)
且 common_attn_metadata.mamba_prefill_checkpoints is None
```

满足时：

```text
metadata = builder.update_block_table(cached_metadata, block_table, slot_mapping)
```

也就是说，当前主路径里“同 spec 同 builder 的多个 group 只差 block table”的复用只服务 Mamba 状态索引；其它 backend（如 FlashAttention、GDN、ShortConv）虽然声明了 `supports_update_block_table`，但 `build_attn_metadata()` 的这个分支不会对它们生效。

---

## 6. FULL cudagraph 下为什么要 padded attention metadata

在 `model_state.prepare_attn()` 中：

```text
if cudagraph_mode == CUDAGraphMode.FULL:
    num_reqs  = input_batch.num_reqs_after_padding
    num_tokens = input_batch.num_tokens_after_padding
else:
    num_reqs  = input_batch.num_reqs
    num_tokens = input_batch.num_tokens
```

如果本轮 dispatch 到 `FULL`，attention 也在完整 graph 内，因此 attention metadata 必须按 captured shape 准备。

### 6.1 slot_mapping 使用 padded token 数

`prepare_attn()` 调用 `BlockTables.compute_slot_mappings(..., num_tokens_padded=input_batch.num_tokens_after_padding)`，内核把真实 token 数之后的 slot 全填 `PAD_SLOT_ID`。

### 6.2 block_table 使用 padded request 数

`prepare_attn()` 调用：

```text
block_tables.gather_block_tables(idx_mapping,
                                num_reqs_padded=input_batch.num_reqs_after_padding,
                                num_computed_tokens=...)
```

内核把 `batch_idx >= num_reqs` 的行整行写 0，保证 padding request 不会继承旧 request 的 block id。

### 6.3 CommonAttentionMetadata 使用 padded 长度

`cm` 中：

```text
query_start_loc   = input_batch.query_start_loc[:num_reqs + 1]
seq_lens          = input_batch.seq_lens[:num_reqs]
num_reqs          = num_reqs
num_actual_tokens = num_tokens
positions         = input_batch.positions
```

其中 `num_reqs` / `num_tokens` 在 FULL 下是 after_padding 值。

注意 `num_actual_tokens` 在 full cudagraph 下实际表达的是“metadata 要暴露给 kernel 的 token 数”，可能已经包含 padding。

---

## 7. capture metadata 如何被创建

CUDA Graph capture 的 metadata 由 `prepare_inputs_to_capture()`（`vllm/v1/worker/gpu/cudagraph_utils.py`）创建，由 `CudaGraphManager.capture()` / `ModelCudaGraphManager.capture()` 在录每张图前调用。

### 7.1 先构造可控的 dummy batch

```text
num_reqs   = desc.dummy_num_reqs(max_num_reqs)
num_tokens = desc.num_tokens
max_query_len = desc.max_query_len or desc.uniform_token_count
                （FULL 且两者都为 None 时取 num_tokens）
input_batch = InputBatch.make_dummy(num_reqs, num_tokens, input_buffers, max_query_len=...)
```

`InputBatch.make_dummy()` 会把：

```text
seq_lens[num_reqs:] = 0
query_start_loc[num_reqs + 1:] = num_tokens
input_ids / positions 前 num_tokens 清零
is_padding.fill_(True)
```

其中 `uniform_token_count` 不为空时，会保留 `num_tokens // uniform_token_count` 个真实行，其余作为 padding 行。

### 7.2 dummy block table / slot mapping

```text
input_block_tables = block_tables.get_dummy_block_tables(num_reqs)  # 行清零
slot_mappings      = block_tables.get_dummy_slot_mappings(num_tokens)  # 全部 PAD_SLOT_ID
```

两者的注释都强调：必须返回 **forward 时同一个持久 tensor**，不能新分配，否则 capture 记录的地址与运行时不一致。

### 7.3 用 for_capture 区分 FULL 与 PIECEWISE

```text
attn_metadata = model_state.prepare_attn(
    input_batch,
    CUDAGraphMode.NONE,
    input_block_tables,
    slot_mappings,
    attn_groups,
    kv_cache_config,
    for_capture=full_cudagraph,
)
```

`prepare_inputs_to_capture()` 里有一大段注释解释为什么两种图都要建 metadata、但只有 FULL 用 `for_capture=True`：

```text
FULL：attention 在 graph 内，必须生成 capture-safe 的 metadata；
PIECEWISE：break 点的 attention 在 capture 时 eager 执行，
           某些 backend（如 linear attention）无法为 prefill 生成 capturable metadata，
           所以必须 for_capture=False；
           但 attention-like op（如 sconv / compressor）仍需要 metadata 才能执行。
```

### 7.4 padding 行在 dummy run 中也要安全

dummy run 没有真实 KV slot，所以：

```text
slot_mappings 全部 PAD_SLOT_ID
block_tables 行清零（写到保留的 null block）
is_padding 整块 True
```

这保证 capture / warmup 不会把 dummy token 写入真实 KV cache。

### 7.5 运行时 warmup 走的是同一套路径

`GPUModelRunner._dummy_run()` 通过 `execute_model(dummy_run=True)` 走完整的 dispatch → prepare_inputs → prepare_attn → forward 链路，其中 `for_capture` 条件是：

```text
for_capture = dummy_run and batch_desc.cg_mode == CUDAGraphMode.FULL
```

所以 warmup 时 FULL 图的 metadata 会被重新 stage，PIECEWISE 图则按普通路径构建。

---

## 8. AttentionCGSupport：backend 如何声明能力

`AttentionMetadataBuilder` 用 `_cudagraph_support` 声明 full cudagraph 支持级别，定义在 `vllm/v1/attention/backend.py` 的 `AttentionCGSupport`：

```text
ALWAYS (=3)
  支持 mixed prefill-decode 和 uniform decode 的 full cudagraph。

UNIFORM_BATCH (=2)
  只支持所有 request query length 一致的 batch。
  普通 decode 和 spec decode 验证步通常属于这个场景。

UNIFORM_SINGLE_TOKEN_DECODE (=1)
  只支持 query_len == 1 的 decode。

NEVER (=0)
  不支持 full cudagraph attention。
```

不要直接读 `_cudagraph_support`，要调用 classmethod：

```text
builder.get_cudagraph_support(vllm_config, kv_cache_spec)
```

因为部分 backend 会按配置动态返回（例如 FlashInfer 在 DCP / fa2 native decode / trtllm 可用性之间切换）。

`init_attn_backend()` 建好每个 `AttentionGroup` 的 metadata builder 之后，调用 `get_attn_cg_support()` 取最弱能力：

```text
min_cg_support = min(all builder.get_cudagraph_support(...))
min_cg_attn_backend = 报出最弱能力的 backend 名
→ AttentionCGSupportInfo(min_cg_support, min_cg_attn_backend)
```

`AttentionCGSupportInfo.narrow()` 允许在 `init_attn_backend()` 之外建立的 group（例如 encoder-only 层）继续收紧这个结论。

随后 `GPUModelRunner` 调用 `compilation_config.resolve_cudagraph_mode_and_sizes(min_cg_support, ...)` 修正最终 `cudagraph_mode`：

```text
mixed FULL 但 backend 不是 ALWAYS
  → 有 piecewise 切分就 FULL_AND_PIECEWISE，否则 FULL_DECODE_ONLY
decode FULL 但 backend NEVER
  → 有 piecewise 编译就 PIECEWISE，否则 NONE
spec decode（uniform_decode_query_len > 1）但 backend 弱于 UNIFORM_BATCH
  → PIECEWISE 或 NONE
没有 compiled 子模块也没有 breakable cudagraph
  → without_piecewise()
```

`NEVER` 且配置了 mixed FULL 时会直接 `ValueError` 提示改用 `PIECEWISE`。

---

## 9. backend build_for_cudagraph_capture() 的典型差异

不同 backend 对 capture metadata 的处理差异很大。下面只抓关键设计点。

### 9.1 TritonAttention

`TritonAttentionMetadataBuilder`：

```text
_cudagraph_support = ALWAYS
supports_draft_decode_metadata_update = True（R-SWA 时为 False）
```

它重写了 `build_for_cudagraph_capture()`：

```text
attn_metadata = self.build(0, common_attn_metadata)
attn_metadata.seq_lens.fill_(1)
return attn_metadata
```

注释说明：

```text
full graph capture 时如果 seq_lens 设置为 max_model_len，capture 会非常慢；
因此 capture metadata 中把 seq_lens 填成 1。
```

这体现了一个重要原则：

```text
capture metadata 不一定等于真实请求 metadata；
它只要能录到正确 kernel 形态，并让 replay 时用稳定 tensor 地址/shape 即可。
```

### 9.2 FlashAttention

`FlashAttentionMetadataBuilder` 的 `_cudagraph_support` 按 FA 版本决定：

```text
FA3 / FA4 或 XPU → ALWAYS
其它（FA2）      → UNIFORM_BATCH
```

并且：

```text
supports_update_block_table = True
```

FlashAttention metadata 中比较特殊的是 `scheduler_metadata`。

当 `use_full_cuda_graph and aot_schedule` 时，builder 会预分配固定大小：

```text
self.scheduler_metadata = zeros(1 + round_up(max_batch_size, 4) * 4)
max_batch_size = max(max_num_seqs, max_cudagraph_size)
```

大小里的 `+1` 是 tile_count_semaphore，每 batch 元素 4 个 slot 分别是 prepare_varlen / dynamic_split / sort_batches / head_swizzle。

同时设定 split 上界：

```text
self.max_num_splits = attention_config.flash_attn_max_num_splits_for_cuda_graph
```

`_store_scheduler_metadata()` 在 build 时把本轮 scheduler metadata 拷到固定 buffer 的前 n 项，并把剩余部分置 0：

```text
self.scheduler_metadata[:n] = scheduler_metadata
self.scheduler_metadata[n:] = 0
return self.scheduler_metadata[:n]
```

目的：

```text
保持 full graph 下 scheduler metadata 的地址/容量稳定；
避免无效 scheduler slot 被 kernel 线程块读取导致覆盖输出。
```

### 9.3 FlashInfer

`FlashInferMetadataBuilder.get_cudagraph_support()` 是动态的：

```text
decode_context_parallel_size > 1 → UNIFORM_SINGLE_TOKEN_DECODE
fa2 native decode + causal          → UNIFORM_BATCH
fa2 native decode + non-causal      → UNIFORM_SINGLE_TOKEN_DECODE
trtllm attention 可用（且 XQA 头维度/量化满足）→ UNIFORM_BATCH
否则                                → NEVER
```

它的特殊点是 wrapper / plan 对象。`_get_decode_wrapper()` 在 `use_cudagraph=True` 时按 batch size 和 `q_len_per_req` 缓存独立 wrapper：

```text
_decode_wrappers_cudagraph[(batch_size, q_len_per_req)]
```

构造 cudagraph decode wrapper 时会传：

```text
use_cuda_graph=True
paged_kv_indptr_buffer=...
paged_kv_indices_buffer=...
paged_kv_last_page_len_buffer=...
```

这说明 FlashInfer 的 CUDA Graph 兼容性不只依赖 tensor shape，还依赖 FlashInfer wrapper 内部 plan 是否使用固定 buffer。

### 9.4 MLA backend

MLA 系列 backend 的能力分布（当前代码）：

```text
FlashInferMLAMetadataBuilder        ALWAYS
FlashAttnMLAMetadataBuilder         UNIFORM_BATCH
FlashMLAMetadataBuilder             UNIFORM_BATCH
TritonMLAMetadataBuilder            UNIFORM_BATCH
AiterMLAMetadataBuilder             UNIFORM_BATCH
TokenspeedMLAMetadataBuilder        UNIFORM_BATCH
FlashInferMLASparse*Builder         UNIFORM_BATCH
FlashMLASparseMetadataBuilder       UNIFORM_BATCH
ROCMAiterMLASparseMetadataBuilder   UNIFORM_BATCH
DeepseekSparseSWAMetadataBuilder    UNIFORM_BATCH
CutlassMLAMetadataBuilder           UNIFORM_SINGLE_TOKEN_DECODE
XPUMLASparseMetadataBuilder         NEVER
KpoolTailMetadataBuilder            ALWAYS
```

含义是：

```text
多数 MLA full cudagraph 只覆盖 uniform decode / spec decode 验证这类 query length 一致场景；
mixed prefill-decode 要退到 PIECEWISE 或 NONE；
Cutlass MLA 只覆盖单 token decode。
```

### 9.5 Mamba / GDN / Linear 类 backend

这类 backend 不一定是传统 attention，但仍通过同一套 attention metadata builder 接口参与 dispatch。

`BaseMambaAttentionMetadataBuilder`：

```text
_cudagraph_support = UNIFORM_BATCH
supports_update_block_table = True（有 spec decode 时关闭）
```

它重写的 `build_for_cudagraph_capture()` 明确只支持 decode：

```text
assert max_query_len <= 1 + num_spec_tokens
assert num_reqs <= decode_cudagraph_max_bs
assert max_query_len == 1 + num_spec_tokens
num_accepted_tokens = diff(query_start_loc)（有 spec token 时）
return self.build(0, cm, num_accepted_tokens=num_accepted_tokens)
```

`GDN`、`ShortConv`、`LinearAttention` 等状态类 backend 也是 `UNIFORM_BATCH` 或 `UNIFORM_SINGLE_TOKEN_DECODE`，同样需要按 padded request 数切片，否则 full graph 下 shape 不一致。

---

## 10. block_table / slot_mapping 的可更新性

### 10.1 update_block_table()

在 hybrid KV cache 或多个 KV cache group 场景中，不同 group 的 metadata 可能完全相同，只是：

```text
block_table_tensor 不同
slot_mapping 不同
```

如果每个 group 都重新 build backend metadata，成本较高。

所以 builder 可以声明：

```text
supports_update_block_table = True
```

并实现：

```text
update_block_table(metadata, blk_table, slot_mapping)
```

接口在 `vllm/v1/attention/backend.py`，注释说明只有 `supports_update_block_table=True` 时才需要实现。

### 10.2 它和 cudagraph replay 的关系

`update_block_table()` 不是直接做 graph replay，而是 metadata 构建层的复用。

但它体现了 cudagraph 兼容 metadata 的一个关键约束：

```text
metadata 对象结构可以复用；
动态变化的部分尽量收敛为 tensor 内容更新；
不要每轮创建完全不同的 Python 对象结构和 kernel 分支。
```

### 10.3 当前主路径的复用范围

如第 5.3 节所述，`build_attn_metadata()` 里的复用只对满足以下条件的 group 生效：

```text
supports_update_block_table
且 kv_cache_spec 是 MambaSpec
且 mamba_prefill_checkpoints is None
```

注释说明：同 spec 同 builder 的 Mamba group 只差 state 索引，后面的 group 从第一个 group 的 metadata 重新 gather 即可；capture 时也这样做，让 FULL graph 共享 batch 级 buffer。

---

## 11. spec decode：drafter 有自己的 cudagraph manager

主模型 metadata 的 padded 形态不会被 drafter 复用。当前代码里 drafter / speculator 有独立的一套：

```text
SpeculatorCudaGraphManager（vllm/v1/worker/gpu/spec_decode/autoregressive/cudagraph_utils.py）
DFlashCudaGraphManager（vllm/v1/worker/gpu/spec_decode/dflash/cudagraph.py）
```

各自维护自己的 `BatchExecutionDescriptor` 候选和 capture 循环，并在 `propose()` 中自己调用 `dispatch_cg_and_sync_dp()`（见 `spec_decode/autoregressive/speculator.py`）。

几个值得注意的点：

```text
1. SpeculatorCudaGraphManager.capture() 每次 warmup / capture 都重新构建 dummy 输入
   和 attention metadata（prepare_inputs_to_capture(..., slot_mappings_buffer=...)），
   因为共享持久 buffer 里的 query_start_loc / seq_lens / FA3 scheduler metadata
   内容必须与被 capture 的 descriptor 一致；
2. SpeculatorBatchDescriptor 在 BatchExecutionDescriptor 上加了 num_speculative_tokens，
   动态 spec decode 会为每个 draft token 数展开一张图；
3. AttentionMetadataBuilder.supports_draft_decode_metadata_update
   表示 update_draft_decode_metadata() 可以用 capture-safe 算子从持久 device buffer
   重建全部 decode metadata，从而把“刷新 metadata”录进 draft decode graph，
   步骤之间与批次之间都不需要再 eager build。
```

也就是说：

```text
主模型 FULL graph 需要 padded metadata；
drafter 需要的是“按自己 dispatch 出来的 descriptor”固定的 metadata；
两者各自独立，不共享同一个 metadata 对象的 shape 语义。
```

---

## 12. encoder / cross attention 的 capture 处理

`_get_encoder_seq_lens()`（`vllm/v1/worker/gpu/model_states/encoder_decoder.py`）按 KV cache group 生成 encoder seq lens：

```text
for_capture=False → encoder_seq_lens 只填真实调度到的行
for_capture=True  → 全部填 self.max_encoder_len
```

注释说明 capture 时要用足够大的 encoder length，让 `max_seqlen_k` 以正确的值被录进 cross-attention。

只有 `CrossAttentionManager` 类型的 KV cache group 会拿到这份 seq lens；写入时还会把 `encoder_seq_lens_gpu[num_reqs:]` 置 0，保证 padding 行安全。

真实 runtime 中，encoder-decoder 首轮带 encoder inputs 时走 eager：

```text
skip_compiled = is_encoder_decoder and scheduler_output.scheduled_encoder_inputs
need_eager    = is_profile or skip_compiled
```

这两层一起保证：

```text
可预测的 decoder step 可以走 cudagraph；
带 encoder input 的动态首轮既不走 compiled，也不走 cudagraph。
```

---

## 13. ubatch / DBO 下的 metadata 切分

如果启用 microbatching / DBO，attention metadata 不是一个 dict，而是每个 microbatch 一份。

### 13.1 每个 ubatch 一套 metadata builder

`init_attn_backend()` 里：

```text
num_metadata_builders = get_num_ubatches(vllm_config.parallel_config)
```

注释说明原因：

```text
microbatch 并发构建 metadata，部分 builder 把准备好的 metadata 存在自己身上
（MLA 存在 prefill backend 上），因此每个 ubatch 需要自己的 builder。
```

同时 microbatches 共享同一个 attention backend workspace（它们都在同一条 compute stream 上串行发 attention），所以除了第一个 builder 用 `_get_workspace_buffer()` 之外，其余 builder 都 `set_workspace_buffer()` 复用同一块。

### 13.2 每个 ubatch 用 ubatch_idx 构建

`UBatchRunner.prepare()`（`vllm/v1/worker/gpu/ubatch_utils.py`）：

```text
for i, ubatch_slice in enumerate(ubatch_slices):
    ubatch = _slice_input_batch(input_batch, ubatch_slice, ...)
    ubatch_slot_mappings = slot_mappings[:, ubatch_slice.token_slice]
    ubatch_block_tables = block_tables[:, ubatch_slice.request_slice]
    model_state.prepare_attn(ubatch, cg_mode, ubatch_block_tables, ubatch_slot_mappings,
                             attn_groups, kv_cache_config,
                             ubatch_idx=i,
                             for_capture=for_capture)
```

`ubatch_idx` 一路传到 `build_attn_metadata()` → `attn_group.get_metadata_builder(ubatch_idx)`。

### 13.3 padded / unpadded 的边界

`_slice_input_batch()` 里明确区分：

```text
num_reqs_padded / num_tokens_padded：slice 的完整跨度（含 CUDA graph padding）
num_reqs / num_tokens：截断到真实 request / token 的部分
```

所以 trailing microbatch 即使整段落在 padding 里，也能得到一个“0 个 query token”的合法 batch，和 dummy run 的形状一致。

---

## 14. decode 图与 prefill 图的 metadata 差异

当前 capture 网格把两类图分开录，metadata 形态也不同。

### 14.1 request-keyed decode 图（uniform decode）

```text
BatchExecutionDescriptor(num_tokens = num_reqs * q,
                         num_reqs    = num_reqs,
                         uniform_token_count = q)
```

metadata 特点：

```text
num_reqs / num_tokens 都是固定值；
每请求 query 长度恒为 q，backend 可以选 decode routine；
FA3 这类 backend 会按 q 预分配 scheduler metadata / split 上界。
```

### 14.2 token-keyed prefill / mixed 图

```text
BatchExecutionDescriptor(num_tokens = N,
                         num_reqs    = None（PIECEWISE）或 min(N, max_num_reqs)（FULL）,
                         uniform_token_count = None,
                         max_query_len = 可能为 None)
```

metadata 特点：

```text
只固定 token 数；
query 长度分布可以变化，所以 capture 时用 num_tokens 作为 max_query_len 上界
（prepare_inputs_to_capture 里 full_cudagraph 且 max_query_len 为 None 时）；
PIECEWISE 下 num_reqs 不做 padding，attention 按真实 shape 执行。
```

---

## 15. ForwardContext 中 metadata 的作用

`build_attn_metadata()` 生成的结果不会直接作为参数传给每个 attention layer。

PIECEWISE / eager：

```text
set_forward_context(
  attn_metadata,
  vllm_config,
  num_tokens=...,
  cudagraph_runtime_mode=cudagraph_mode,
  num_tokens_across_dp=...,
  batch_descriptor=BatchDescriptor(...),
  ubatch_slices=...,
  slot_mapping=slot_mappings_by_layer,
  skip_compiled=...,
  is_padding=...,
)
```

FULL：

```text
metadata 直接用于写回 capture 时固定的持久 buffer，
随后 cudagraph_manager.run_fullgraph(batch_desc) replay；
这条路径不重新 set_forward_context。
```

`ForwardContext` 中的关键字段：

```text
attn_metadata
slot_mapping
cudagraph_runtime_mode
batch_descriptor
ubatch_slices
dp_metadata
skip_compiled
is_padding
```

attention layer 在 forward 时从 context 中按 layer name 取自己的 metadata。

这有两个好处：

```text
1. ModelRunner 不需要把 metadata 显式塞进每层 forward 参数；
2. CUDAGraphWrapper 和 attention backend 看到的是同一个 runtime context，dispatch 决策一致。
```

---

## 16. capture / replay 时哪些内容固定，哪些内容可变

可以按“对象结构、tensor shape、tensor 内容”三层理解。

### 16.1 必须固定的内容

```text
metadata dataclass 类型
关键 tensor shape
kernel routine 分支
wrapper / plan 类型
descriptor 对应的 num_tokens / num_reqs / uniform_token_count
max_query_len 对应的 decode / prefill routine
```

例如：

```text
capture 是 uniform decode，replay 不能突然变成 mixed prefill-decode；
capture 是 FULL metadata，replay 不能换成 PIECEWISE 的 metadata 布局；
FlashInfer cudagraph decode wrapper 不能换成普通 decode wrapper。
```

### 16.2 可以更新的内容

```text
block_table 内容
slot_mapping 内容
seq_lens 内容
query_start_loc 内容
scheduler_metadata 内容
paged_kv_indices 内容
paged_kv_last_page_len 内容
```

前提是：

```text
tensor 地址和 shape 稳定；
backend 允许用同一 metadata 对象 / 同一 wrapper 表达这些变化；
padding 区域被安全填充。
```

### 16.3 需要特殊防护的内容

```text
padding request 的 block_table 行（必须为 0）
padding token 的 slot_mapping（必须为 PAD_SLOT_ID）
FA scheduler_metadata 未使用区域（必须清零）
FlashInfer paged_kv buffers
DCP local seq_lens / 上界
rswa_prefix_lens 的 padding 行（必须为 0）
cross attention 的 encoder_seq_lens padding 行（必须为 0）
```

这些字段如果处理不好，常见错误不是“无法 capture”，而是：

```text
replay 读到旧 block；
padding token 写入真实 KV；
attention kernel 走错 routine；
无效 scheduler slot 覆盖输出；
CPU/GPU metadata 不一致。
```

---

## 17. 常见场景串起来看

### 17.1 普通 decode + FULL cudagraph

```text
uniform_token_count = 1
max_query_len = 1
num_tokens_after_padding = captured num_tokens
num_reqs_after_padding  = captured num_reqs
cg_mode = FULL
```

metadata 特点：

```text
query_start_loc / seq_lens 按 padded req 数切片；
slot_mapping 按 padded token 数，尾部为 PAD_SLOT_ID；
block_table padding 行为 0；
backend build 出 decode routine 对应 metadata；
运行时 manager 直接 replay，不再 set_forward_context。
```

### 17.2 spec decode 验证步 + FULL cudagraph

```text
uniform_token_count = decode_query_len
max_query_len = decode_query_len
```

metadata 特点：

```text
主模型用 padded metadata（num_tokens = num_reqs * decode_query_len）；
drafter 用自己的 SpeculatorCudaGraphManager / DFlashCudaGraphManager dispatch 和 capture；
backend 至少需要 UNIFORM_BATCH，否则初始化阶段就被降级。
```

### 17.3 mixed prefill-decode + FULL_AND_PIECEWISE

```text
uniform_token_count = None
max_query_len = 最长 prefill chunk
```

典型 dispatch：

```text
FULL decode 图不匹配（uniform_token_count 对不上）；
token-keyed PIECEWISE 图命中；
attention 不进入 full graph；
metadata 按真实 token / request 数构造（for_capture=False）。
```

### 17.4 有 padding request 的 FULL 图

```text
num_reqs = 13，captured num_reqs = 16
```

metadata 特点：

```text
14..16 行的 seq_lens = 0
14..16 行的 block_table = 0
13..16 的 slot_mapping = PAD_SLOT_ID
rswa_prefix_lens / encoder_seq_lens 的 padding 行 = 0
```

### 17.5 encoder-decoder 首轮

```text
scheduled_encoder_inputs 非空
```

metadata 特点：

```text
cross attention group 需要 encoder_seq_lens；
skip_compiled = True → need_eager → cg_mode = NONE；
后续纯 decoder step 才可能进入 cudagraph。
```

---

## 18. 最小伪代码

### 18.1 execute_model 中的 attention metadata

```text
batch_desc, dp_sync_state = dispatch_cg_and_sync_dp(...)
cg_mode = batch_desc.cg_mode

input_batch = prepare_inputs(scheduler_output, batch_req_state, batch_desc, num_active_loras)
block_tables, slot_mappings = prepare_attn(input_batch)
#   gather_block_tables(..., num_reqs_padded=num_reqs_after_padding)
#   compute_slot_mappings(..., num_tokens_padded=num_tokens_after_padding)

if batch_desc.num_ubatches > 1:
    ubatch_state = ubatch_runner.prepare(input_batch, block_tables, slot_mappings,
                                        batch_desc, dp_sync_state, for_capture=...)
else:
    slot_mappings_by_layer = build_slot_mappings_by_layer(slot_mappings, kv_cache_config)
    attn_metadata = model_state.prepare_attn(
        input_batch,
        cg_mode,
        block_tables,
        slot_mappings,
        attn_groups,
        kv_cache_config,
        for_capture=(dummy_run and cg_mode == CUDAGraphMode.FULL),
    )

if cg_mode == FULL:
    model_output = cudagraph_manager.run_fullgraph(batch_desc)
else:
    with set_forward_context(attn_metadata, vllm_config, ...):
        model_output = ...
```

### 18.2 model_state.prepare_attn 里的尺寸选择

```text
if cudagraph_mode == FULL:
    num_reqs, num_tokens = input_batch.num_reqs_after_padding, input_batch.num_tokens_after_padding
else:
    num_reqs, num_tokens = input_batch.num_reqs, input_batch.num_tokens

max_seq_len = self.max_model_len if for_capture else seq_lens_cpu_upper_bound[:num_reqs].max()

attn_metadata = build_attn_metadata(
    attn_groups=attn_groups,
    num_reqs=num_reqs,
    num_tokens=num_tokens,
    query_start_loc_gpu=input_batch.query_start_loc[:num_reqs + 1],
    query_start_loc_cpu=torch.from_numpy(input_batch.query_start_loc_np[:num_reqs + 1]),
    max_query_len=max_query_len,
    seq_lens=input_batch.seq_lens,
    max_seq_len=max_seq_len,
    block_tables=block_tables,
    slot_mappings=slot_mappings,
    kv_cache_config=kv_cache_config,
    for_cudagraph_capture=for_capture,
    ...
)
```

### 18.3 builder 分支

```text
if can_reuse_metadata_and_update_block_table:
    metadata = attn_group.get_metadata_builder(ubatch_idx).update_block_table(
        cached, block_table, slot_mapping)
elif for_cudagraph_capture:
    metadata = attn_group.build_metadata_for_cudagraph_capture(cm, ubatch_idx)
else:
    metadata = attn_group.build_metadata(cm, ubatch_idx, **extra_kwargs)
```

---

## 19. 一句话总结

```text
attention metadata 是 full CUDA Graph 能否安全 replay 的核心约束：ModelRunner 必须把真实动态 batch 规整成固定 padded metadata，backend builder 必须把这些字段转换成稳定的 kernel plan / wrapper / tensor 结构；凡是 metadata 形态无法固定的场景，就会退到 PIECEWISE 或 eager，而不是强行 replay。
```
