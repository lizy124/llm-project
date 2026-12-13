# 06. ModelRunner 如何准备输入和 attention metadata？

源码位置：

- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/input_batch.py`
- `vllm/v1/worker/gpu/states.py`
- `vllm/v1/worker/gpu/block_table.py`
- `vllm/v1/worker/gpu/attn_utils.py`
- `vllm/v1/worker/gpu/model_states/`（`interface.py`、`default.py`、`encoder_decoder.py`、`mamba_hybrid.py` 等）
- `vllm/forward_context.py`
- `vllm/v1/attention/backend.py`

本问题关注：`SchedulerOutput` 进入 `GPUModelRunner.execute_model()` 之后，`ModelRunner` 如何把请求级状态变成本轮 forward 需要的张量和 metadata，具体包括 `input_ids / inputs_embeds / positions / slot_mapping / block_table / attention metadata / spec decode metadata / multimodal metadata` 等；这些数据分别从哪里来、在哪一层组装、哪些字段只为某些模型或 attention backend 服务。

---

## 1. 一句话回答

`ModelRunner` 的输入准备不是“一次性造出一个大 batch”，而是分成四步：

```text
1. 状态同步（execute_model 开头）
   → finish_requests / free_states / add_requests / update_requests
   → 把 SchedulerOutput 同步到 RequestState / BlockTables / Sampler

2. gather_batch_req_state() + dispatch_cg_and_sync_dp()
   → 把调度结果整理成 batch 顺序的数组，并决定 cudagraph / padding 形态

3. prepare_inputs()
   → 把请求状态整理成本轮 forward 的 input_ids / positions / query_start_loc /
     seq_lens / logits_indices（写入 InputBuffers，并封装成 InputBatch）

4. prepare_attn() + model_state.prepare_attn()
   → 先 gather block tables、计算 slot mappings；
   → 再按 KV cache group / attention group 构造 CommonAttentionMetadata 与 per-layer metadata
```

模型输入的最后整形由 `model_state.prepare_inputs_embeds()` 与 `model_state.prepare_inputs()` 完成：前者负责多模态 / prompt_embeds 的 `inputs_embeds`，后者负责 M-RoPE positions、encoder-decoder 的 `encoder_outputs` 等模型特有输入。

所以可以把主链路概括为：

```text
SchedulerOutput
  → finish_requests / free_states / add_requests / update_requests
  → gather_batch_req_state()
  → dispatch_cg_and_sync_dp()
  → prepare_inputs()
  → prepare_attn()                    # block_tables + slot_mappings
  → model_state.preprocess_state()
  → build_slot_mappings_by_layer()
  → model_state.prepare_attn()        # → build_attn_metadata()
  → model_state.prepare_inputs_embeds()
  → model_state.prepare_inputs()
  → set_forward_context(...) / run_fullgraph()
  → 模型 forward
```

---

## 2. 先给结论：这几类数据分别在哪里准备

### 2.1 请求级状态先落到 RequestState

`GPUModelRunner` 不是每轮都重建全部请求状态，而是维护一份持久的 `RequestState`（`vllm/v1/worker/gpu/states.py`）。`finish_requests()` / `add_requests()` / `update_requests()` 会把 `SchedulerOutput` 里的新增、继续、结束、抢占等变化同步进去。

`RequestState` 里最关键的几类信息是：

- `req_id_to_index` / `index_to_req_id` / `free_indices`：req_id 与槽位的映射
- `all_token_ids`：每个请求的完整 token 序列（UVA / GPU 张量）
- `prompt_len` / `prefill_len` / `total_len`：三类长度
- `num_computed_tokens` / `num_computed_tokens_np` / `num_computed_prefill_tokens`：计算进度
- `last_sampled_tokens` / `draft_tokens` / `next_prefill_tokens`：采样与 spec decode 状态

Block table 由 `vllm/v1/worker/gpu/block_table.py` 的 `BlockTables` 持有；采样参数由 `Sampler.sampling_states` 持有；模型特有状态由 `ModelState` 子类持有。

### 2.2 prepare_inputs() 负责把持久状态压成本轮输入

`prepare_inputs()` 的产物是一个 `InputBatch`，其中包含：

```text
input_ids
positions
query_start_loc / query_start_loc_np
seq_lens / seq_lens_cpu_upper_bound
logits_indices
cu_num_logits
idx_mapping / expanded_idx_mapping
num_scheduled_tokens / num_draft_tokens
is_padding
is_prefilling / has_prefill / decode_graph_eligible
```

它不再单独产出 `inputs_embeds`、`prev_positions`、`discard_request_mask` 这些旧字段：

```text
inputs_embeds → model_state.prepare_inputs_embeds()
positions 的 M-RoPE / XD-RoPE 变体 → model_state.prepare_inputs() 覆盖 positions
seq_lens 上界 → seq_lens_cpu_upper_bound
```

其中 `logits_indices` 决定哪些位置要拿去做 logits / sampling。

### 2.3 prepare_attn() + model_state.prepare_attn() 负责把 batch 状态翻译成 attention backend 可消费的 metadata

attention backend 不直接读 `InputBatch`，它们读的是 `CommonAttentionMetadata` 和由具体 `AttentionMetadataBuilder` 构造的 per-layer metadata。

`build_attn_metadata()`（`vllm/v1/worker/gpu/attn_utils.py`）会先为每个 KV cache group 构造一份 `CommonAttentionMetadata`，里面包括：

- `query_start_loc` / `query_start_loc_cpu`
- `seq_lens` / `seq_lens_cpu_upper_bound`
- `num_reqs` / `num_actual_tokens`
- `max_seq_len` / `max_query_len`
- `block_table_tensor`
- `slot_mapping`
- `positions`
- `causal`
- `is_prefilling`
- `dcp_local_seq_lens` / `dcp_local_seq_lens_cpu_upper_bound`
- `mm_req_doc_ranges`
- `rswa_prefix_lens`
- `req_idx`
- `mamba_prefill_checkpoints`

再按 group 补充 model-specific 字段：

- encoder-decoder：`encoder_seq_lens` / `encoder_seq_lens_cpu`（只在 cross-attention group 上有）
- Mamba hybrid：模型自己的 `is_prefilling` 等字段，可覆盖默认值
- fast prefill：`logits_indices_padded` / `num_logits_indices` / `max_logits_per_req`

最后按 KV cache group、attention group、ubatch、spec decode 等维度调用 builder。

### 2.4 model_state.prepare_inputs_embeds() / prepare_inputs() 负责把特殊输入路径合并成最终 forward 输入

`ModelState` 处理的是“模型真正 forward 前最后一公里”的问题：

- 文本模型：默认不提供 `inputs_embeds`，直接使用 `input_ids`
- 多模态模型：`DefaultModelState` 跑 encoder、gather MM embeddings，合成 `inputs_embeds`
- prompt_embeds：`PromptEmbedsState` 把外部 embedding 覆盖到 `inputs_embeds`
- encoder-decoder：`EncoderDecoderModelState` 提供 `encoder_outputs`
- M-RoPE / XD-RoPE：`DefaultModelState.prepare_inputs()` 用 `rope_state` 重新计算并返回 `positions`
- PP 非首 rank：`pp_handler.prepare_intermediate_tensors()` 同步 `intermediate_tensors`

---

## 3. 整体流程图

可以把输入准备理解成下面这条线：

```text
SchedulerOutput
  → finish_requests / free_states / add_requests / update_requests
      → 维护 self.req_states / self.block_tables / self.sampler

  → gather_batch_req_state()
      → batch 顺序 req_ids / idx_mapping / num_scheduled_tokens
      → is_prefilling / has_prefill / num_draft_tokens / decode_graph_eligible

  → dispatch_cg_and_sync_dp()
      → cudagraph 模式 / padding / DP 对齐 / batch_descriptor

  → prepare_inputs()
      → prepare_prefill_inputs()      写 input_ids（prefill 行）
      → prepare_pos_seq_lens()        写 positions / seq_lens
      → combine_sampled_and_draft_tokens()  写 last sampled / draft token，
                                             产出 logits_indices
      → 封装 InputBatch

  → prepare_attn()
      → gather_block_tables()         生成 block_tables
      → compute_slot_mappings()       生成 slot_mappings

  → model_state.preprocess_state()    Mamba 前缀缓存预拷贝

  → build_slot_mappings_by_layer()    gid 级 slot mapping → layer 级映射

  → model_state.prepare_attn()
      → build_attn_metadata()
          → CommonAttentionMetadata
          → 每个 attention builder 生成 per-layer metadata

  → model_state.prepare_inputs_embeds()
      → 多模态 / prompt_embeds → inputs_embeds

  → model_state.prepare_inputs()
      → M-RoPE positions / encoder_outputs / 模型特定 kwargs

  → set_forward_context(...) 或 run_fullgraph()
```

---

## 4. execute_model 开头的状态同步

这一层不负责真正构造 forward 输入，但它决定了后面准备什么。

入口：`GPUModelRunner.execute_model()`。

### 4.1 清理结束请求

`finished_req_ids` 与 `preempted_req_ids` 会一起从 `RequestState` 中释放槽位，同时清理：

- `model_state`
- `draft_tokens_handler`
- `pooling_runner` / `pp_handler`
- `encoder_cache`
- `prompt_logprobs_worker`
- `lora_state`

这样后续 `prepare_inputs()` 看到的 batch 就只剩当前活跃请求。

### 4.2 补齐新请求

`scheduled_new_reqs` 会被转换成 `RequestState` 槽位状态并加入 `req_states`，再登记到 `BlockTables` / `Sampler` / `ModelState`。

新请求里最关键的来源包括：

- `prefill_token_ids`（写入 `all_token_ids`）
- `prompt_len` / `num_computed_tokens`
- `mm_features`
- `sampling_params` / `pooling_params`
- `block_ids`
- `lora_request`

### 4.3 更新现有请求

对 `scheduled_cached_reqs`，`update_requests()` 会更新：

- `num_computed_tokens_np`（CPU 乐观镜像）
- 追加 `new_block_ids`
- 刷新 `num_computed_prefill_tokens`
- zero 新分配 block / 执行 KV block CoW copy

### 4.4 先更新，再准备输入

这一步很重要，因为 `prepare_inputs()` 读取的全是 `RequestState` / `BlockTables` 里的当前态。

也就是说：

```text
InputBatch 不是 SchedulerOutput 的原始副本，
而是 SchedulerOutput 经过状态同步后，按 batch 行投影出来的本轮执行描述。
```

---

## 5. prepare_inputs() 如何生成本轮 token 级输入

入口：`GPUModelRunner.prepare_inputs(scheduler_output, batch_req_state, batch_desc, num_active_loras)`。

它的职责可以概括成一句话：

```text
把“每个请求本轮要走多少 token、当前已经走到哪里”
翻译成模型可直接消费的 token / position / sampling 索引张量。
```

### 5.1 先把计算规模定下来

```python
num_tokens = batch_req_state.num_tokens
num_tokens_after_padding = max(num_tokens, batch_desc.num_tokens)
```

`is_padding` 是 `InputBuffers.is_padding` 的切片：真实 token 为 False，CUDA graph 补齐部分为 True。

### 5.2 构造 batch 行到槽位的映射

`idx_mapping` 来自 `batch_req_state.idx_mapping_np`：

```text
idx_mapping[batch_idx] = req_state_idx
```

随后 `num_scheduled_tokens_np`、`prefill_len_np`、`num_computed_prefill_tokens_np` 都是按 batch 行排列的数组。

### 5.3 计算 cu_num_logits 与 expanded 映射

普通情况（无 draft 且每步只采 1 个 token）：

```text
total_num_draft_tokens = 0
total_num_logits = num_reqs
cu_num_logits = 0, 1, 2, ..., num_reqs
expanded_idx_mapping = idx_mapping
expanded_local_pos = 全 0
```

有 draft / 每步多个 token 时：

```text
num_logits = num_draft_tokens_per_req + num_bonus_tokens
cu_num_logits = cumsum(num_logits)
expanded_idx_mapping, expanded_local_pos = expand_idx_mapping(...)
```

adaptive verification 还可能在 GPU 侧重新分配 draft 预算（`compact_batch()` / `reallocate_drafts()`）。

### 5.4 计算 query_start_loc

```python
query_start_loc_np[0] = 0
np.cumsum(num_scheduled_tokens_np, out=query_start_loc_np[1 : num_reqs + 1])
query_start_loc_np[num_reqs + 1 :] = num_tokens     # FULL CUDA graph 补齐
```

`query_start_loc` 是 attention 里很常见的前缀和边界数组：

```text
[0, 2, 7, 10]
```

表示三条请求分别占用 2、5、3 个 token。

补齐部分的边界都写成 `num_tokens`，保证 FA3 等要求 `query_start_loc` 非递减的 backend 也能接受。

### 5.5 写 prefill 行的 input_ids

如果本轮有 prefill：

```python
prepare_prefill_inputs(
    self.input_buffers.input_ids,
    self.req_states.next_prefill_tokens,
    idx_mapping,
    query_start_loc,
    self.req_states.all_token_ids.gpu,
    self.req_states.prefill_len.gpu,
    self.req_states.num_computed_tokens.gpu,
)
```

对应的 Triton kernel 会：

```text
1. 对仍在 prefill 的请求，从 all_token_ids[num_computed : num_computed + query_len]
   拷贝 token 到 input_ids；
2. 把紧接着的 num_prefill_lookahead 个 token 写进 next_prefill_tokens，
   供后续步骤使用。
```

已进入 decode 的请求不在这里处理。

### 5.6 计算 positions 与 seq_lens

```python
prepare_pos_seq_lens(
    idx_mapping,
    query_start_loc,
    self.req_states.num_computed_tokens.gpu,
    self.input_buffers.positions,
    self.input_buffers.seq_lens,
)
```

对应 kernel 对每个 batch 行：

```text
seq_len = num_computed_tokens + query_len
positions[query_start + i] = num_computed_tokens + i
```

并额外用一个 thread block 把未使用的 `seq_lens` 行清零，供 FULL CUDA graph 使用。

注意 positions 是在 GPU 侧算的，直接读 GPU 上的 `num_computed_tokens`；不再有 NumPy 先算 positions 再上传的路径。

### 5.7 写 last sampled token / draft token 并产出 logits_indices

```python
logits_indices = combine_sampled_and_draft_tokens(
    self.input_buffers.input_ids,
    idx_mapping,
    self.req_states.last_sampled_tokens,
    query_start_loc,
    seq_lens,
    self.req_states.prefill_len.gpu,
    self.req_states.draft_tokens,
    cu_num_logits,
    total_num_logits,
    self.model_state.num_new_sampled_tokens_per_step,
)
```

对应 kernel 对每个请求：

```text
1. logits 行位于 [query_end - num_logits, query_end)；
2. 若已越过 prefill，把 last_sampled_token 写到 query_end - num_logits；
3. 若有 draft token，把它们写到 query_end - num_draft_tokens 之后；
4. 输出 logits_indices（每个 logits 行的全局 token 位置）。
```

这就是 decode 阶段 `input_ids` 里“最后一个 token + draft tokens”的来源。

### 5.8 计算 seq_lens_cpu_upper_bound

```python
seq_lens_cpu_upper_bound_np[:num_reqs] = num_computed_tokens_np + num_scheduled_tokens_upper_bound
```

它是 CPU 侧的序列长度上界：

```text
默认假设本轮调度的 token 都会成为有效序列长度。
```

它后面会用于：

```text
- max_seq_len 的估计
- attention metadata 的 seq_lens_cpu_upper_bound 字段
```

补齐行保持 0。

### 5.9 R-SWA 的 prompt_lens

```python
if self.model_config.rswa_window is not None:
    prompt_lens = self.req_states.prompt_len.gpu[idx_mapping]
```

只有 R-SWA（rolling sliding window attention）模型需要。

### 5.10 封装 InputBatch

最后把以上张量、数组和 `fast_prefill` / `mamba_prefill_checkpoints` 一起传给 `InputBatch(...)`；PCP 场景再交给 `pcp_manager.partition_batch()`。

### 5.11 LoRA hot-swap

如果启用了 LoRA，`execute_model()` 在 `prepare_inputs()` 之后会调用：

```python
lora_inputs = self.lora_state.make_lora_inputs(...)
self._set_active_loras(*lora_inputs)
```

把当前 batch 的 LoRA 激活状态同步好，避免 forward 时走错适配器。

---

## 6. block table 和 slot mapping 是怎么来的

`block_table` 是“请求 → KV blocks”的逻辑映射；`slot_mapping` 是“token 位置 → KV cache slot”的实际展开映射。

### 6.1 block table 在 BlockTables 里

`vllm/v1/worker/gpu/block_table.py` 的 `BlockTables` 维护多个 KV cache group 的 block 表：

```text
self.block_tables        # 每个 group 一张 StagedWriteTensor
self.input_block_tables  # forward 实际使用的张量（CUDA graph 会 capture 其地址）
self.slot_mappings       # [num_groups, max_num_batched_tokens]
```

核心职责：

- `append_block_ids(req_index, new_block_ids, overwrite)`：追加或覆盖某请求的 block ids（staged，随后 `apply_staged_writes()` 提交）
- `gather_block_tables(idx_mapping, num_reqs_padded, num_computed_tokens=...)`：按 batch 行 gather 到 `input_block_tables`，并做 sliding-window 屏蔽
- `compute_slot_mappings(idx_mapping, query_start_loc, positions, num_tokens_padded)`：为每个 KV cache group 计算 slot mapping

### 6.2 slot mapping 的语义

slot mapping 解决的是这个问题：

```text
第 i 个 token 在 KV cache 里对应哪个实际 slot？
```

对 paged attention 来说，这通常由：

```text
block_id + block 内 offset
```

共同决定。

`compute_slot_mappings()` 的 Triton kernel 会：

```text
1. 若某 group 关闭了 slot mapping（Mamba / GDN 等 recurrent state cache），直接填 PAD_SLOT_ID；
2. 普通 group：slot = block_ids[position // block_size] * block_size + position % block_size；
3. idx_mapping 为 -1 的 dummy / padding 行一律填 PAD_SLOT_ID；
4. DCP 场景按 cp_rank / cp_interleave 把非本地 slot 填成 PAD_SLOT_ID；
5. 从实际 token 数到 num_tokens_padded 的补齐区域填 PAD_SLOT_ID。
```

### 6.3 block table / slot mapping 由 prepare_attn() 统一生成

```python
block_tables = self.block_tables.gather_block_tables(
    input_batch.idx_mapping,
    num_reqs_padded=input_batch.num_reqs_after_padding,
    num_computed_tokens=self.req_states.num_computed_tokens.gpu,
)
slot_mappings = self.block_tables.compute_slot_mappings(
    input_batch.idx_mapping,
    input_batch.query_start_loc,
    input_batch.positions,
    num_tokens_padded=input_batch.num_tokens_after_padding,
)
```

`gather_block_tables()` 传入 `num_computed_tokens` 时，会对 sliding-window group 做屏蔽：

```text
把完全落在该请求首个调度位置窗口之前的 block 换成 null block。
```

原因是这些 block 可能已被 sliding-window manager 释放并复用，但 attention kernel 仍会读到跨窗口边界的 KV tile，未屏蔽的 NaN 会污染输出。

### 6.4 为什么还要区分 by-gid 和 by-layer

`build_slot_mappings_by_layer(slot_mappings, kv_cache_config)` 把每个 KV cache group 的 slot mapping 行按 `kv_cache_group.layer_names` 映射成字典：

```text
gid 级 slot mapping → layer 级映射
```

因为一个 KV cache group 里可能包含多个 attention layer，它们共享同一条 slot mapping；而 forward context 里按 layer name 访问更方便。

注意这个函数本身不再做 padding 或重排，padding 已经在 `compute_slot_mappings()` 的 kernel 里完成。

---

## 7. attention metadata 如何组装

### 7.1 入口：model_state.prepare_attn()

```python
attn_metadata = self.model_state.prepare_attn(
    input_batch,
    batch_desc.cg_mode,
    block_tables,
    slot_mappings,
    attn_groups,
    self.kv_cache_config,
    for_capture=dummy_run and batch_desc.cg_mode == CUDAGraphMode.FULL,
)
```

`DefaultModelState.prepare_attn()` 会：

```text
1. FULL 模式用 padded 的 num_reqs / num_tokens；其他模式用实际值；
2. 取 query_start_loc_cpu / query_start_loc_gpu；
3. 计算 max_query_len / max_seq_len（capture 时用 max_model_len）；
4. 取 mm_prefix_ranges 生成 req_doc_ranges；
5. 取 R-SWA 的 prompt_lens、DCP 的 local seq_lens；
6. 调用 build_attn_metadata(...)。
```

`EncoderDecoderModelState.prepare_attn()` 会额外构造 `EncoderDecoderAttnMetadata(encoder_seq_lens=...)`，只挂在 cross-attention group 上，并禁止 ubatch（`assert ubatch_idx == 0`）。

`MambaHybridModelState.prepare_attn()` 会提供 Mamba 特有的 metadata / `is_prefilling` 等字段。

### 7.2 构造 CommonAttentionMetadata

`CommonAttentionMetadata` 定义在 `vllm/v1/attention/backend.py`，`build_attn_metadata()` 为每个 KV cache group 构造一份：

```python
CommonAttentionMetadata(
    query_start_loc=query_start_loc_gpu,
    query_start_loc_cpu=query_start_loc_cpu,
    seq_lens=seq_lens,
    seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
    max_seq_len=max_seq_len,
    num_reqs=num_reqs,
    num_actual_tokens=num_tokens,
    max_query_len=max_query_len,
    block_table_tensor=block_table,
    slot_mapping=slot_mapping,
    causal=group_causal,
    dcp_local_seq_lens=dcp_local_seq_lens,
    dcp_local_seq_lens_cpu_upper_bound=dcp_local_seq_lens_cpu_upper_bound,
    positions=positions,
    is_prefilling=group_is_prefilling,
    mm_req_doc_ranges=mm_req_doc_ranges,
    rswa_prefix_lens=rswa_prefix_lens,
    req_idx=req_idx,
    **common_attn_metadata_extra_kwargs,
)
```

它可以理解为：

```text
所有 attention backend 都会用到的公共 batch 描述。
```

注意它不再缓存 `_seq_lens_cpu` / `_num_computed_tokens_cpu` 字段：`num_computed_tokens` 由 `compute_num_computed_tokens()` 按需从 `seq_lens - query_lens` 推出。

### 7.3 per-layer metadata 由 builder 构造

`AttentionMetadataBuilder` 是抽象基类，定义在 `vllm/v1/attention/backend.py`。每种 backend 都会实现自己的 builder。

它通常接收：

- `common_prefix_len`
- `CommonAttentionMetadata`
- 以及少量 backend / model-specific 参数（`get_extra_attn_kwargs()` 提供）

然后返回某种 `AttentionMetadata` 实例。

`AttentionGroup`（`vllm/v1/worker/utils.py`）负责把同一个 builder 产物挂到该 attention group 的所有 layer name 上。

### 7.4 按 KV cache group / attention group 构造

```text
for 每个 KV cache group:
    groups = 该 group 中带 metadata builder 的 attention group
    block_table = block_tables[gid]
    slot_mapping = slot_mappings[gid]
    构造 CommonAttentionMetadata
    for 每个 attention group:
        builder = group.get_metadata_builder(ubatch_idx)
        metadata = builder.build(...) / build_for_cudagraph_capture(...)
        挂到 group 的所有 layer name
```

这样做的原因是：

- 不同 group 可能有不同 block size / cache spec
- 不同 group 的 block table / slot mapping 不同
- 不同 backend 可能对 metadata 形状要求不同
- 同一个 attention group 内的多个 layer 可以共享 metadata

### 7.5 builder 缓存与 update_block_table

`build_attn_metadata()` 维护 `cached_metadata`，但复用条件很窄：

```python
attn_metadata_builder.supports_update_block_table
and isinstance(attn_group.kv_cache_spec, MambaSpec)
and common_attn_metadata.mamba_prefill_checkpoints is None
```

满足时，后续 Mamba group 可以复用前一个 group 的 metadata，只通过：

```python
attn_metadata_builder.update_block_table(cached_metadata[key], block_table, slot_mapping)
```

替换 block table / slot mapping 与 state indices。

普通 attention group 不走这条复用路径，每个 group 都独立 `build()`。

### 7.6 CUDA graph capture 路径

如果是 cudagraph capture：

```python
metadata = attn_group.build_metadata_for_cudagraph_capture(
    common_attn_metadata, ubatch_idx
)
```

此时通常需要：

- 更保守的 `max_seq_len`（`DefaultModelState` 直接用 `max_model_len`）
- 固定形状的 padding
- 避免依赖动态分支

### 7.7 传给 attention backend 的常见字段

典型字段包括：

- `query_start_loc` / `query_start_loc_cpu`
- `seq_lens` / `seq_lens_cpu_upper_bound`
- `max_seq_len`
- `max_query_len`
- `block_table_tensor`
- `slot_mapping`
- `positions`
- `causal`
- `is_prefilling`
- `dcp_local_seq_lens`
- `encoder_seq_lens`
- `mm_req_doc_ranges`
- `rswa_prefix_lens`
- `req_idx`
- `mamba_prefill_checkpoints`

这些字段最终会决定：

```text
attention kernel 该看哪些 token、
从哪些 KV slot 取值、
哪些位置属于 prefill / decode、
哪些位置要做 padding 或局部可见性限制。
```

---

## 8. 模型输入如何整形

### 8.1 文本模型

最简单的路径：

```text
input_ids = input_batch.input_ids
inputs_embeds = None
positions = input_batch.positions
```

只有 `uses_inputs_embeds`（多模态或 prompt_embeds）且是 first PP rank 时才会准备 `inputs_embeds`。

### 8.2 多模态模型

`DefaultModelState.prepare_inputs_embeds()`：

```text
1. execute_mm_encoder(scheduled_encoder_inputs) 跑 encoder 并缓存输出；
2. gather_mm_embeddings() 取出本轮需要的 embedding 与 is_mm_embed；
3. encoder_runner.get_inputs_embeds(input_ids, mm_embeds, is_mm_embed) 合成 inputs_embeds；
4. 若启用 MM pruning，先由 mm_pruner 重算 / 裁剪 embedding 与 M-RoPE positions。
```

这里有个关键原则：

```text
多模态输入不是单独一条通路，而是被折叠进统一的 inputs_embeds 流。
```

如果模型要求原始 input_ids（`requires_raw_input_tokens(model)` 返回 True），`execute_model()` 不会把 `input_ids` 置空。

### 8.3 prompt_embeds

`DefaultModelState` 在启用 `--enable-prompt-embeds` 时创建 `PromptEmbedsState`：

```text
PromptEmbedsState.add_request()      # 记录每个请求的 prompt embeds
PromptEmbedsState.apply(...)         # 按 num_computed_tokens 把本轮窗口的 embedding
                                     # 覆盖到 inputs_embeds 对应位置
PromptEmbedsState.apply_staged_writes()
```

纯 prompt_embeds 文本路径下，`DefaultModelState` 会先对 `input_ids` 做 embedding lookup，再用 `PromptEmbedsState` 覆盖外部 embedding 位置。

### 8.4 encoder-decoder

`EncoderDecoderModelState.prepare_inputs_embeds()`：

```text
只有当 scheduler_output.scheduled_encoder_inputs 非空时才跑 encoder；
结果写入 self.encoder_outputs。
```

`prepare_inputs()` 则把它作为模型 kwargs 返回：

```python
{"encoder_outputs": self.encoder_outputs}
```

纯 decode 步的 cross-attention K/V 已在 KV cache 里，不会重复执行 encoder。

另外，`execute_model()` 对 encoder-decoder 有特殊处理：

```python
if self.is_encoder_decoder and scheduler_output.scheduled_encoder_inputs:
    skip_compiled = True
```

即本轮调度了 encoder 输入时走 eager / 非编译路径，因为 cross-attention cache 会被动态 encoder 输出更新。

### 8.5 M-RoPE / XD-RoPE

`DefaultModelState` 在构建时通过 `get_rope_state(...)` 得到 `rope_state`。如果模型使用 M-RoPE / XD-RoPE：

```python
self.rope_state.prepare_positions(
    input_batch.idx_mapping[: input_batch.num_reqs],
    input_batch.query_start_loc,
    req_states.prefill_len.gpu,
    input_batch.positions,
)
positions = self.rope_state.get_positions(input_batch.num_tokens_after_padding)
return {"positions": positions}
```

这个返回值会覆盖 `model_inputs` 里默认的 `positions`。

### 8.6 PP / intermediate_tensors

非首个 pipeline stage 不自己构造完整 token 输入：

```python
model_inputs["input_ids"] = None
model_inputs["inputs_embeds"] = None
model_inputs["intermediate_tensors"] = self.pp_handler.prepare_intermediate_tensors(
    self.intermediate_tensors,
    None if dummy_run else intermediate_tensors,
    model_inputs["positions"],
    input_batch,
)
```

如果模型需要原始 input_ids，则保留 `input_ids`，只清空 `inputs_embeds`。

---

## 9. forward context 里为什么还要放 attention metadata 和 slot mapping

`set_forward_context()` 在 `vllm/forward_context.py` 定义。

它把这些信息放进一个线程 / 作用域级上下文中：

- `attn_metadata`
- `slot_mapping`
- `batch_descriptor`
- `ubatch_slices`
- `cudagraph_runtime_mode`
- `num_tokens_across_dp`
- `skip_compiled`
- `is_padding`
- `additional_kwargs`

这样模型层在执行 attention op 时，不需要把这些参数层层手传。

可以把它理解为：

```text
forward_context 是模型 forward 的隐式参数区。
```

这也是为什么 `build_attn_metadata()` 不能只返回一个对象就结束：它最终要进入 forward context，供 attention layer / backend 在执行时取用。

需要区分两种 forward 路径：

```text
FULL cudagraph：
  capture 时已经固化 forward context 与 metadata 缓冲区；
  replay 时只调用 cudagraph_manager.run_fullgraph(batch_desc)，
  不再重新进入 set_forward_context()。

PIECEWISE / eager：
  每个 step 都进入 set_forward_context(...)，
  再调用 run_pw_graph(...) 或 self.model(**model_inputs)。
```

---

## 10. 几个最容易混淆的概念

### 10.1 input_ids 和 positions 不是一回事

- `input_ids`：token 本身的 ID
- `positions`：token 在序列中的位置

两者常常一起喂给模型，但职责完全不同。

### 10.2 block table 和 slot mapping 不是一回事

- `block_table`：请求当前持有哪些 KV blocks
- `slot_mapping`：当前 token 的绝对位置对应哪个 slot

前者偏“索引关系”，后者偏“展开后的位置映射”。

### 10.3 CommonAttentionMetadata 不是最终 kernel 参数

它只是公共输入容器。最终 attention backend 还会通过 builder 变成更具体的 per-layer metadata。

### 10.4 spec decode metadata 不等于 sampling metadata

- `Sampler` 持有的 per-request 采样状态（`SamplingStates`）：采样参数
- `InputBatch` 的 `cu_num_logits` / `logits_indices` / `num_draft_tokens_per_req`：spec decode 过程中 logits / draft / bonus token 的位置关系

两者会同时存在，但用途不同。

### 10.5 multimodal encoder 输入不直接替代所有 token 输入

多模态模型通常仍然需要 token ids、positions、slot mapping，只是部分位置的表示会被 embedding 或 encoder 输出覆盖。

---

## 11. 最终可以记成一张表

| 阶段 | 主要函数 | 核心产物 | 作用 |
|---|---|---|---|
| 同步请求状态 | `finish_requests()` / `free_states()` / `add_requests()` / `update_requests()` | `req_states`、`block_tables`、`sampler` | 把 SchedulerOutput 变成 Worker 侧持久态 |
| 整理 batch 顺序 | `gather_batch_req_state()` | `BatchReqState`、`uniform_tok_count` | 把请求映射成 batch 行数组 |
| 决定执行形态 | `dispatch_cg_and_sync_dp()` | `BatchExecutionDescriptor`、`DPSyncState` | 决定 cudagraph / padding / ubatch / DP 对齐 |
| 生成 token 输入 | `prepare_inputs()` | `InputBatch`（`input_ids`、`positions`、`logits_indices`） | 把 batch 压缩成本轮 token 级输入 |
| 生成 slot 映射 | `prepare_attn()` | `block_tables`、`slot_mappings` | 把 block table 变成 slot 映射 |
| 生成 attention metadata | `model_state.prepare_attn()` → `build_attn_metadata()` | `attn_metadata` | 供 attention backend 使用 |
| 整理模型输入 | `model_state.prepare_inputs_embeds()` / `prepare_inputs()` | `inputs_embeds`、`positions`、`encoder_outputs` | 合并多模态 / prompt_embeds / encoder-decoder / PP |
| 注入 forward 上下文 | `set_forward_context()` | `ForwardContext` | 让模型内部 attention 层取到 metadata |

---

## 12. 一句话总结

`ModelRunner` 的输入准备本质上是一个“从请求状态到 forward 张量和 attention 元数据的逐层翻译过程”：

```text
SchedulerOutput
  → RequestState / BlockTables 持久状态
  → batch 行数组（idx_mapping / num_scheduled_tokens）
  → token 级输入（input_ids / positions / seq_lens / logits_indices）
  → slot mapping / block table
  → attention metadata
  → multimodal / spec decode / encoder-decoder 整形
  → forward context
  → 模型执行
```

如果只记住一句话，就是：

```text
RequestState 负责“记住状态”，
prepare_inputs 负责“算出这轮喂什么”，
prepare_attn / build_attn_metadata 负责“告诉 attention 怎么看”，
model_state 负责“把特殊输入折成模型能吃的形状”。
```
