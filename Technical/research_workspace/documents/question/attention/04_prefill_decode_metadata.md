# 04. Prefill / Decode metadata 有什么差异？

源码位置：

- `vllm/v1/core/sched/output.py`
- `vllm/v1/core/sched/scheduler.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/input_batch.py`
- `vllm/v1/worker/gpu/attn_utils.py`
- `vllm/v1/worker/gpu/model_states/default.py`
- `vllm/v1/worker/gpu/block_table.py`
- `vllm/v1/attention/backend.py`
- `vllm/v1/attention/backends/utils.py`
- `vllm/v1/attention/backends/flashinfer.py`
- `vllm/v1/attention/backends/gdn_attn.py`
- `vllm/v1/attention/backends/mamba_attn.py`
- `vllm/model_executor/layers/attention/mla_attention.py`

本文用于梳理 prefill、decode、chunked prefill、mixed batch、spec decode 在 attention metadata 中的差异：Scheduler 如何表达“本轮每个请求跑多少 token”，GPUModelRunner 如何把它翻译成 `query_start_loc / seq_lens / max_query_len / max_seq_len / slot_mapping / is_prefilling`，以及具体 attention backend 如何根据这些字段选择 prefill kernel、decode kernel 或 mixed path。

---

## 1. 本文要回答的问题

```text
prefill 和 decode 在 attention metadata 中分别需要哪些字段？
query_start_loc / seq_lens / max_query_len / max_seq_len 如何计算？
chunked prefill 如何表示？
mixed prefill + decode batch 如何处理？
spec decode tokens 如何影响 attention metadata？
哪些 metadata 字段决定 backend 走 prefill kernel 还是 decode kernel？
为什么有些 backend 要求 batch 按 decode → prefill 排序？
CommonAttentionMetadata 和 backend-specific metadata 如何分工？
```

---

## 2. 一句话回答

prefill / decode 的本质差异不是一个单独 flag，而是由一组 metadata 共同表达：

```text
query_start_loc 说明本轮每个 request 的 query token 边界；
seq_lens 说明每个 request 当前可见的总 KV 长度；
max_query_len / max_seq_len 说明 batch 最大 query / context 形态；
slot_mapping 说明本轮 token 写入 KV cache 的位置；
is_prefilling 说明 request 是否仍在 prompt / prefill 阶段；
block_table 说明每个 request 读哪些历史 KV blocks。
```

最小链路是：

```text
SchedulerOutput.num_scheduled_tokens
  → GPUModelRunner.gather_batch_req_state()
      → BatchReqState（排序后的 req_ids、num_scheduled_tokens、is_prefilling_np）
  → GPUModelRunner.prepare_inputs()
      → query_start_loc / positions / seq_lens / logits_indices
  → GPUModelRunner.prepare_attn()
      → block_tables / slot_mappings
  → GPUModelRunner.model_state.prepare_attn()
      → build_attn_metadata()
          → CommonAttentionMetadata
          → AttentionMetadataBuilder.build(common_prefix_len, common_attn_metadata)
              → backend-specific AttentionMetadata
  → set_forward_context(...)
  → Attention.forward()
```

如果只记住一句话：

```text
prefill / decode 差异在 Scheduler 侧表现为“本轮每个请求调度几个 token”，在 ModelRunner 侧表现为 query 边界、总序列长度和 KV 写入位置，在 backend 侧表现为是否拆成 prefill / decode kernel 路径。
```

---

## 3. 先看上游：SchedulerOutput 怎么表达本轮执行形态

`SchedulerOutput` 是 attention metadata 的上游源头之一。

位置：`vllm/v1/core/sched/output.py` 中的 `SchedulerOutput`

关键字段：

```text
num_scheduled_tokens: dict[str, int]
  req_id -> 本轮为该请求调度多少 token。

total_num_scheduled_tokens: int
  所有请求本轮 token 数之和。

scheduled_spec_decode_tokens: dict[str, list[int]]
  req_id -> 本轮要验证的 speculative draft token ids。

scheduled_encoder_inputs: dict[str, list[int]]
  encoder-decoder 模型本轮要执行的 encoder 输入。
```

源码里写得很直接：

```text
num_scheduled_tokens：Number of tokens scheduled for each request
total_num_scheduled_tokens：Equal to sum(num_scheduled_tokens.values())
scheduled_spec_decode_tokens：如果请求没有 spec decode tokens，则不在 dict 中
```

### 3.1 prefill / decode 在 SchedulerOutput 中没有单独枚举

Scheduler 不会给每个请求显式写：

```text
phase = PREFILL / DECODE
```

它主要通过这几个值间接表达：

```text
num_scheduled_tokens[req_id]
request.num_computed_tokens
request.num_tokens
request.prefill_len
scheduled_spec_decode_tokens
```

典型情况：

```text
纯 decode：
  num_scheduled_tokens[req] = 1
  request 已经完成 prompt prefill。

纯 prefill：
  num_scheduled_tokens[req] > 1
  request.num_computed_tokens 通常还在 prompt 范围内。

chunked prefill：
  num_scheduled_tokens[req] 可能是 1，也可能 > 1；
  request.num_computed_tokens > 0，但仍小于 prefill 长度。

spec decode：
  num_scheduled_tokens[req] 通常包含 target token + draft tokens；
  scheduled_spec_decode_tokens[req] 记录 draft token ids。
```

所以 attention metadata 里的 prefill / decode 判断，不能只看 `num_scheduled_tokens == 1`。

---

## 4. spec decode tokens 从哪里来

Scheduler 在调度 running request 时会处理 speculative decode。

核心公式：

```text
num_scheduled_spec_tokens
  = num_new_tokens
    + request.num_computed_tokens
    - request.num_tokens
    - request.num_output_placeholders
```

如果这个值大于 0，就把对应数量的 `request.spec_token_ids` 放入：

```text
scheduled_spec_decode_tokens[request_id]
```

位置：`vllm/v1/core/sched/scheduler.py` 中 `Scheduler.schedule()` 的 running request 调度分支

这意味着：

```text
num_scheduled_tokens 表达本轮总共跑几个 token；
scheduled_spec_decode_tokens 表达其中哪些 token 是 draft token。
```

两者会在 ModelRunner 里共同影响：

```text
query length / query_start_loc
logits_indices / cu_num_logits
num_draft_tokens_per_req
num_decode_draft_tokens_cpu
Mamba / GDN 这类 stateful backend 的 metadata
```

---

## 5. prepare_inputs() 如何生成 query_start_loc / positions / seq_lens

入口：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.prepare_inputs()`

它接收：

```text
scheduler_output
batch_req_state: BatchReqState
batch_desc: BatchExecutionDescriptor
num_active_loras
```

它做的核心事情是：

```text
把每个 request 本轮调度多少 token，展开成 token 级输入和 request 边界。
```

### 5.1 先排序 batch

在 `GPUModelRunner.gather_batch_req_state()` 中，会先调用：

```text
sort_batch_req_ids(num_tokens_per_req, draft_tokens, decode_query_len)
```

位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `sort_batch_req_ids()`

它的排序键是：

```text
decode / verification 请求在前；
short_extend 次之；
prefill 最后。
```

对应源码注释：

```text
Order verification/decode -> short_extend -> prefill;
split_decodes_and_prefills relies on decode-like requests leading.
```

排序后的 `req_ids` 决定本轮 batch 的行顺序，后续 `idx_mapping`、`query_start_loc`、`seq_lens` 都按这个顺序排列。

### 5.2 req_indices：把 request 维度展开成 token 维度

如果本轮每个请求调度 token 数是：

```text
[2, 5, 3]
```

那么 `query_start_loc` 会变成：

```text
query_start_loc = [0, 2, 7, 10]
```

每个 token 属于哪个 request，由 `query_start_loc` 推导。`InputBatch` 的 `idx_mapping` 则把 batch row 映射回持久请求状态行 `req_state_idx`。

### 5.3 positions：当前 token 在整条序列中的绝对位置

`prepare_inputs()` 调用：

```text
prepare_pos_seq_lens(
    idx_mapping,
    query_start_loc,
    req_states.num_computed_tokens.gpu,
    input_buffers.positions,
    input_buffers.seq_lens,
)
```

位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `prepare_pos_seq_lens()`

核心公式：

```text
positions = num_computed_tokens[req_state_idx] + query_pos
seq_lens  = num_computed_tokens + num_scheduled_tokens
```

含义是：

```text
绝对 token position = 这个请求之前已经算过的 token 数 + 本轮内偏移。
```

这个字段后面会用于：

```text
1. 计算 RoPE / M-RoPE / XD-RoPE positions；
2. 计算 slot_mapping；
3. 传入 CommonAttentionMetadata，供部分 backend 构造 mask / sparse metadata。
```

### 5.4 query_start_loc：packed query 的 request 边界

`query_start_loc` 是 `num_scheduled_tokens` 的前缀和。

如果本轮是：

```text
num_scheduled_tokens = [2, 5, 3]
```

那么：

```text
query_start_loc = [0, 2, 7, 10]
```

它表示：

```text
request 0 的 query token 在 packed query[0:2]
request 1 的 query token 在 packed query[2:7]
request 2 的 query token 在 packed query[7:10]
```

位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.prepare_inputs()`

如果 CUDA graph / padding 需要更多行，会把 `query_start_loc` 剩余行填成 `num_tokens`，保持非递减，避免 FlashAttention 这类 kernel 不接受非法边界：

```text
query_start_loc_np[num_reqs + 1 :] = num_tokens
```

### 5.5 seq_lens：每个 request 当前可见的总序列长度

核心公式：

```text
seq_lens = num_computed_tokens + num_scheduled_tokens
```

位置：`vllm/v1/worker/gpu/model_runner.py` 中 `prepare_inputs()` 的 `prepare_pos_seq_lens(...)` 调用

含义是：

```text
当前 attention 能看到的 KV 长度 = 历史已经计算的 KV + 本轮新写入的 KV。
```

这点对 prefill / decode 都成立：

```text
prefill：seq_lens 是 prompt 已计算部分 + 当前 prompt chunk；
decode：seq_lens 是历史上下文 + 当前 decode token；
spec decode：seq_lens 通常按 optimistic 方式假设 draft token 被接受。
```

### 5.6 seq_lens_cpu_upper_bound：为什么叫 upper bound

`prepare_inputs()` 中还会计算：

```text
seq_lens_cpu_upper_bound = num_computed_tokens + num_scheduled_tokens_upper_bound
```

位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.prepare_inputs()`

它叫 upper bound，是因为 async spec decode / adaptive verification 中 draft token 未必都会被接受，但 metadata 构造阶段会先按“都接受”计算上界。

这个值后面用于：

```text
max_seq_len
split_decodes_prefills_and_extends() 的 CPU 侧判断
部分 backend 的 CPU side planning
```

---

## 6. max_query_len / max_seq_len 如何计算

### 6.1 max_query_len

在 `model_states/default.py` 的 `DefaultModelState.prepare_attn()` 中：

```text
max_query_len = input_batch.max_query_len
if max_query_len is None:
    max_query_len = input_batch.num_scheduled_tokens.max()
```

也就是说：

```text
max_query_len = max(num_scheduled_tokens_per_request)
```

`input_batch.max_query_len` 只在 adaptive verification 或 CUDA graph descriptor 承诺更大 query 长度时被显式设置。

典型含义：

```text
max_query_len = 1
  通常是 decode-only batch。

max_query_len > 1
  可能是纯 prefill、chunked prefill、mixed batch，也可能是 spec decode。
```

注意：

```text
max_query_len > 1 不等于一定是 prompt prefill。
```

因为 spec decode 在 decode 阶段也可能一次验证多个 draft tokens。

### 6.2 max_seq_len

`prepare_attn()` 中普通路径计算：

```text
max_seq_len = seq_lens_cpu_upper_bound[:num_reqs].max()
```

如果是 CUDA graph capture，则会保守地使用：

```text
max_seq_len = self.max_model_len
```

原因是 capture 阶段需要更稳定的 shape 和 kernel 选择。

位置：`vllm/v1/worker/gpu/model_states/default.py` 中的 `DefaultModelState.prepare_attn()`

---

## 7. slot_mapping 和 block_table 在 prefill / decode 中的作用

`query_start_loc / seq_lens` 描述的是“看哪些 token”；`slot_mapping / block_table` 描述的是“KV cache 在哪里”。

### 7.1 block_table

`block_table` 是 request 到 KV cache block 的映射。

它回答：

```text
这个 request 当前持有哪些 KV blocks？
```

`GPUModelRunner.prepare_attn()` 中按 KV cache group 取出 block table：

```text
block_tables = self.block_tables.gather_block_tables(
    input_batch.idx_mapping,
    num_reqs_padded=input_batch.num_reqs_after_padding,
    num_computed_tokens=self.req_states.num_computed_tokens.gpu,
)
```

不同 KV cache group 可能有不同 block table，所以后面会按 group 替换。

### 7.2 slot_mapping

`slot_mapping` 是 token 到实际 KV cache slot 的映射。

它回答：

```text
本轮第 i 个 query token 的 K/V 要写入哪个 slot？
```

`GPUModelRunner.prepare_attn()` 中会调用：

```text
slot_mappings = self.block_tables.compute_slot_mappings(
    input_batch.idx_mapping,
    input_batch.query_start_loc,
    input_batch.positions,
    num_tokens_padded=input_batch.num_tokens_after_padding,
)
```

输出形状是 `[num_kv_cache_groups, num_tokens_padded]`，kernel 会把真实 token 之后的区域填成 `PAD_SLOT_ID`。

### 7.3 prefill / decode 中二者的差异

```text
prefill：
  slot_mapping 覆盖一段 prompt tokens，通常一次写多个 KV slots。
  block_table 需要覆盖当前 prompt chunk 会用到的 blocks。

decode：
  slot_mapping 通常每个 request 一个新 slot。
  block_table 主要用于读取已有历史 KV blocks，同时写入当前新 token。

chunked prefill：
  slot_mapping 只覆盖当前 chunk 的 tokens；
  block_table 覆盖已经分配给 prompt 的 blocks；
  seq_lens 表达历史 prompt chunk + 当前 chunk。
```

---

## 8. CommonAttentionMetadata 如何承载这些字段

定义位置：`vllm/v1/attention/backend.py` 中的 `CommonAttentionMetadata`

`CommonAttentionMetadata` 是所有 backend 的公共输入，不是最终 kernel 参数。

核心字段包括：

```text
query_start_loc
query_start_loc_cpu
seq_lens
num_reqs
num_actual_tokens
max_query_len
max_seq_len
block_table_tensor
slot_mapping
causal
positions
is_prefilling
seq_lens_cpu_upper_bound
encoder_seq_lens
encoder_seq_lens_cpu
dcp_local_seq_lens
mm_req_doc_ranges
rswa_prefix_lens
req_idx
mamba_prefill_checkpoints
```

构造位置：`vllm/v1/worker/gpu/attn_utils.py` 中的 `build_attn_metadata()`

### 8.1 query 相关字段

```text
query_start_loc
query_start_loc_cpu
max_query_len
num_actual_tokens
```

它们描述 packed query tensor 的布局。

其中：

```text
num_actual_tokens = metadata 当前携带的 token 数。
```

名称有历史包袱：PIECEWISE / eager 路径下等于真实 token 数；FULL CUDA graph 路径下 `prepare_attn()` 传入的是 padded token 数，因此 `num_actual_tokens` 也会是 padded 值。backend 应结合 `query_start_loc`、`num_reqs`、padding slot `PAD_SLOT_ID`、block table padding 行等，避免把 padding 当真实 token。

位置：`vllm/v1/worker/gpu/model_states/default.py` 中的 `DefaultModelState.prepare_attn()`

### 8.2 sequence 相关字段

```text
seq_lens
seq_lens_cpu_upper_bound
max_seq_len
```

`seq_lens` 表示每个 request 当前序列长度。

`CommonAttentionMetadata.compute_num_computed_tokens()` 可以反推历史长度：

```text
num_computed_tokens = seq_lens - query_lens
query_lens = query_start_loc[1:] - query_start_loc[:-1]
```

`seq_lens_cpu_upper_bound` 的源码注释很关键：

```text
prefill rows 上是精确值；
非 async spec decode 行上也是精确值；
async spec decode 的 decode 行上是 optimistic upper bound。
```

位置：`vllm/v1/attention/backend.py` 中 `CommonAttentionMetadata.seq_lens_cpu_upper_bound`

### 8.3 is_prefilling

`is_prefilling` 在 `GPUModelRunner.gather_batch_req_state()` 中计算：

```text
prefill_len_np = req_states.prefill_len.np[idx_mapping_np]
num_computed_prefill_tokens_np = req_states.num_computed_prefill_tokens[idx_mapping_np]
is_prefilling_np = num_computed_prefill_tokens_np < prefill_len_np
```

位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.gather_batch_req_state()`

它的语义是：

```text
request 是否仍在 prefill 阶段。
```

注意 `prefill_len` 和 `prompt_len` 不同：`prefill_len` 是送进 model runner 的 token 总数（preemption 恢复等情况下可能大于 prompt 长度），`prompt_len` 是原始 prompt 长度。

这个字段特别重要，因为：

```text
query_len = 1 不一定就是 decode；
也可能是 short chunked prefill。
```

Mamba / GDN 等 stateful backend 会用它区分 actual decode 和 short extend。

---

## 9. Prefill metadata 的典型形态

纯 prefill 通常意味着：

```text
某些 request 还没有完成 prompt；
本轮 query_len 可能很长；
max_query_len > 1；
seq_lens = 已计算 prompt tokens + 当前 prompt tokens；
slot_mapping 覆盖当前 prompt token 的 KV 写入位置；
is_prefilling = True。
```

例如两个请求第一次 prefill：

```text
num_computed_tokens = [0, 0]
num_scheduled_tokens = [4, 3]

query_start_loc = [0, 4, 7]
positions = [0, 1, 2, 3, 0, 1, 2]
seq_lens = [4, 3]
max_query_len = 4
max_seq_len = 4
is_prefilling = [True, True]
```

对 backend 来说，这批 token 的特点是：

```text
1. 每个请求本轮 query span 可能包含多个 token；
2. causal mask 需要覆盖 query 内部自回归关系；
3. K/V 会批量写入多个 slot；
4. 历史 KV 可能为空，也可能来自 prefix cache / chunked prefill。
```

---

## 10. Decode metadata 的典型形态

纯 decode 通常意味着：

```text
每个 request 已完成 prompt；
本轮每个 request 调度 1 个新 token；
max_query_len = 1；
query_start_loc = [0, 1, 2, 3, ...]；
seq_lens = 历史上下文长度 + 1；
slot_mapping 每个 request 对应一个新 KV slot；
is_prefilling = False。
```

例如三个请求 decode：

```text
num_computed_tokens = [10, 20, 30]
num_scheduled_tokens = [1, 1, 1]

query_start_loc = [0, 1, 2, 3]
positions = [10, 20, 30]
seq_lens = [11, 21, 31]
max_query_len = 1
max_seq_len = 31
is_prefilling = [False, False, False]
```

对 backend 来说，这批 token 的特点是：

```text
1. 每个请求只追加一个 token；
2. attention 主要是当前 query 对历史 KV 的读取；
3. 很多 backend 可以使用更高效的 decode kernel；
4. CUDA graph 通常更容易支持 decode-only uniform batch。
```

---

## 11. Chunked prefill 如何表示

chunked prefill 的关键点是：

```text
request 有历史上下文，但还没完成 prompt prefill。
```

例如某请求 prompt 长度是 100，之前已经计算 64 个 token，本轮继续算 16 个 token：

```text
num_computed_tokens = 64
prefill_len = 100
num_scheduled_tokens = 16

query_start_loc span = 16
positions = [64, 65, ..., 79]
seq_lens = 80
is_prefilling = True
```

这和 decode 的区别是：

```text
decode：
  num_computed_tokens >= prefill_len
  is_prefilling = False

chunked prefill：
  num_computed_tokens < prefill_len
  is_prefilling = True
```

即使 chunked prefill 本轮只调度 1 个 token，也不能简单当成普通 decode。

这就是为什么 `split_decodes_and_prefills()` 有参数：

```text
treat_short_extends_as_decodes
```

以及为什么 `is_prefilling` 会被放进 `CommonAttentionMetadata`。

---

## 12. Mixed batch 如何表示

mixed batch 指同一轮里同时有：

```text
decode request
chunked prefill request
pure prefill request
spec decode request
```

在公共 metadata 中，它们不会变成多个 metadata，而是先统一 packed 到一组字段里：

```text
query_start_loc = 所有 request 的 query 边界
seq_lens = 所有 request 当前总长度
positions = 所有 query token 的绝对位置
slot_mapping = 所有 query token 的 KV slot
is_prefilling = 每个 request 是否仍在 prefill
```

例如：

```text
request A：decode，query_len = 1，seq_len = 101
request B：chunked prefill，query_len = 16，seq_len = 80
request C：pure prefill，query_len = 32，seq_len = 32

num_scheduled_tokens = [1, 16, 32]
query_start_loc = [0, 1, 17, 49]
seq_lens = [101, 80, 32]
max_query_len = 32
max_seq_len = 101
is_prefilling = [False, True, True]
```

之后是否拆分，要看具体 backend。

---

## 13. 为什么 backend 要求 batch 按 decode → prefill 排序

很多高性能 attention kernel 假设 batch 前部是 decode、后部是 prefill，这样才能用一个连续区间切开。

当前 runner 在 `GPUModelRunner.gather_batch_req_state()` 中通过 `sort_batch_req_ids()` 完成排序：

```text
decode / verification 在前
其余按 num_scheduled_tokens 升序（short extend 在前、prefill 在后）
```

位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `sort_batch_req_ids()`

注意 extend 与 pure prefill 并没有被严格分成两段：`split_decodes_prefills_and_extends()` 的注释也说明 extend 段可能包含没有上下文的请求，并由 extend 路径处理。

### 13.1 builder 侧的分类阈值

`AttentionMetadataBuilder.reorder_batch_threshold` 表示该 builder 把多长 query 视为 decode：

位置：`vllm/v1/attention/backend.py` 中的 `AttentionMetadataBuilder.reorder_batch_threshold`

如果 backend 支持把 spec decode 当作 decode kernel 处理，阈值可能提升到：

```text
max_decode_query_len(vllm_config)
  = 1 + num_speculative_tokens + max_num_new_slots_for_drafting
```

位置：`vllm/v1/attention/backend.py` 中的 `max_decode_query_len()`

这说明：

```text
backend 可以通过 builder 的阈值反向影响 runner 对 batch 的排序与切分预期。
```

### 13.2 split_decodes_and_prefills() 如何切边界

`split_decodes_and_prefills()` 假设 batch 已按上面的顺序排列，然后根据 query length 找 prefill / decode 边界。

返回：

```text
num_decodes
num_prefills
num_decode_tokens
num_prefill_tokens
```

位置：`vllm/v1/attention/backends/utils.py` 中的 `split_decodes_and_prefills()`

核心判断包括：

```text
max_query_len <= decode_threshold
  可以整体视为 decode 区域。

query_len > decode_threshold
  进入 prefill 区域。

require_uniform=True
  decode 区域还要求 query_len 一致（padding 行 query_len == 0 例外）。

treat_short_extends_as_decodes=False
  会用 is_prefilling 把 short extend 也归入 prefill。
```

另有 `split_decodes_prefills_and_extends()`，把 batch 拆成 decode / extend / prefill 三段：

位置：`vllm/v1/attention/backends/utils.py` 中的 `split_decodes_prefills_and_extends()`

---

## 14. FlashAttention 风格：公共 metadata 直接贴近 kernel 参数

FlashAttention 类 backend 通常更接近：

```text
CommonAttentionMetadata
  → FlashAttentionMetadata
  → varlen / paged KV attention kernel
```

典型字段：

```text
query_start_loc
seq_lens
block_table
slot_mapping
max_query_len
max_seq_len
causal
```

它不一定在 metadata 结构中显式持有：

```text
prefill = ...
decode = ...
```

而是依赖 varlen query、paged KV、query_start_loc、seq_lens 等字段统一表达。

心智模型：

```text
FlashAttention 更偏“用一套 varlen/paged 参数覆盖 prefill、decode、mixed batch”。
```

具体字段和 DCP 等细节已在 `03_attention_metadata_builder.md` 中展开。

---

## 15. FlashInfer 风格：显式拆 prefill / decode

FlashInfer builder 是最典型的显式拆分案例。

入口：`vllm/v1/attention/backends/flashinfer.py` 中的 `FlashInferMetadataBuilder.build()`

它先判断是否走 decode 路由：

```text
route_decode = not dynamic_causal and (causal or self.use_xqa)
```

只有走 decode 路由时才调用：

```text
split_decodes_and_prefills(
    common_attn_metadata,
    decode_threshold=self.reorder_batch_threshold,
    require_uniform=...,
    treat_short_extends_as_decodes=...,
)
```

位置：`vllm/v1/attention/backends/flashinfer.py` 中的 `FlashInferMetadataBuilder.build()`

否则直接把整批都当作 prefill：

```text
num_decodes = 0
num_prefills = num_reqs
num_decode_tokens = 0
num_prefill_tokens = num_actual_tokens
```

得到四个数量后构造：

```text
FlashInferMetadata(
  num_decodes=...,
  num_decode_tokens=...,
  num_prefills=...,
  num_prefill_tokens=...,
  prefill=None,
  decode=None,
  causal=...,
)
```

位置：`vllm/v1/attention/backends/flashinfer.py` 中的 `FlashInferMetadata`

### 15.1 prefill path

如果 `num_prefill_tokens > 0`，FlashInfer 会处理 prefill 区域。

关键切片：

```text
prefill_start = num_decodes
qo_indptr_prefill = query_start_loc[prefill_start:] - query_start_loc[prefill_start]
seq_lens_prefill = seq_lens[prefill_start:]
block_table_prefill = block_table[prefill_start:]
```

如果走 TRT-LLM prefill，会构造：

```text
TRTLLMPrefill(
  block_tables,
  seq_lens,
  cum_seq_lens_q,
  cum_seq_lens_kv,
  max_q_len,
  max_seq_len,
)
```

如果走 FlashInfer native prefill，会创建 prefill wrapper 并 plan：

```text
BatchPrefillWithPagedKVCacheWrapper.plan(...)
```

然后：

```text
attn_metadata.prefill = FIPrefill(wrapper=prefill_wrapper)
```

### 15.2 decode path

如果 `num_decodes > 0`，FlashInfer 会处理 decode 区域。

如果走 TRT-LLM / XQA decode，会构造：

```text
FlashInferTrtllmAPIDecode(
  kernel=FlashInferDecodeKernel.XQA | TRTLLM_GEN,
  block_tables=block_table[:num_decodes],
  seq_lens=seq_lens[:num_decodes],
  max_seq_len=max_seq_len,
)
```

如果走 FlashInfer native decode，则 plan decode wrapper：

```text
fast_plan_decode(...)
attn_metadata.decode = FIDecode(wrapper=decode_wrapper)
```

### 15.3 FlashInfer 的心智模型

FlashInfer metadata 可以理解成：

```text
CommonAttentionMetadata
  → 先按 query_len / threshold 拆成 decode 区域和 prefill 区域
  → decode 区域使用 decode wrapper / FlashInferTrtllmAPIDecode
  → prefill 区域使用 prefill wrapper / TRTLLMPrefill
  → mixed batch 在一个 FlashInferMetadata 中同时携带 prefill 和 decode 子 metadata
```

当前 FlashInfer metadata 没有 cascade 子对象，builder 也不再做 cascade 拆分。

---

## 16. MLA 风格：prefill / decode 是两套计算路径

MLA attention 的差异更大，因为它不只是普通 attention kernel 的 metadata 变体。

MLA 通常会构造类似：

```text
MLACommonMetadata(
  prefill=MLACommonPrefillMetadata | None,
  decode=MLACommonDecodeMetadata | None,
)
```

位置：`vllm/model_executor/layers/attention/mla_attention.py` 中的 `MLACommonMetadata`

prefill 和 decode 对应不同计算方式：

```text
prefill：更接近 MHA-style，对当前 query chunk 做注意力计算；
decode：更接近 MQA-style，读取 compressed KV cache。
```

这类 backend 需要显式知道：

```text
哪些 token 属于 prefill；
哪些 token 属于 decode；
chunked prefill 的上下文如何切分；
DCP / local context 如何构造；
spec decode 是否能当 decode path 处理。
```

所以对 MLA 来说：

```text
max_query_len / query_start_loc / seq_lens 不只是 kernel 参数，还是拆分 prefill/decode 子路径的依据。
```

---

## 17. Mamba / GDN 风格：query_len=1 也不一定是 decode

Mamba / GDN 不是传统 attention，但复用了 attention metadata builder 管线。

它们特别依赖：

```text
is_prefilling
num_accepted_tokens
num_decode_draft_tokens_cpu
state indices
mamba_prefill_checkpoints
```

`model_states/mamba_hybrid.py` 会在 spec decode 时把：

```text
num_accepted_tokens
num_decode_draft_tokens_cpu
```

作为额外 kwargs 传给 builder。

这里要分清两层语义：

1. GDN 的普通拆分路径确实会调用：

```text
split_decodes_and_prefills(m, decode_threshold=1)
```

位置：`vllm/v1/attention/backends/gdn_attn.py` 中的 `GDNAttentionMetadataBuilder.build()`

2. 但“单 token prefill 也可能被改判成 decode/update row”这个特例，当前源码里是 Mamba 的 FULL-CG 逻辑。

Mamba 的 `_compute_common_metadata()` 会先检查：

```text
has_prior_state = seq_lens_cpu > query_lens_cpu
stateful_prefill_rows = is_prefilling & has_prior_state
prefill_to_decode = stateful_prefill_rows & (query_lens_cpu == 1)
```

若命中，就把这些行的 `is_prefilling` 从 `True` 改成 `False`，再执行：

```text
split_decodes_and_prefills(
    common_attn_metadata,
    decode_threshold=decode_threshold,
    treat_short_extends_as_decodes=False,
)
```

位置：`vllm/v1/attention/backends/mamba_attn.py` 中的 `_compute_common_metadata()`

因此它不能只看 `query_len`，因为 stateful layer 还需要区分：

```text
真正 decode：更新已有 recurrent / state cache；
short chunked prefill：仍在初始化或推进 prompt state；
spec decode：可能有 accepted / rejected draft token，需要修正 state；
Mamba FULL-CG 下的单 token prefill：虽然仍处于 prefill 语义，但可能为了图复用被当作 decode/update row。
```

所以 `is_prefilling` 的价值在这些 backend 上最明显，而上述单 token 改判应明确归因到 Mamba 的 FULL-CG 逻辑。

---

## 18. Spec decode 对 attention metadata 的影响

spec decode 会让 decode 阶段不再是“每个 request 一个 query token”。

它可能变成：

```text
target token + draft token(s)
```

因此：

```text
query_len 可能 > 1；
max_query_len 可能 > 1；
logits_indices 不再只是每个 request 最后一个 token；
某些 backend 可以把这类 batch 当作 decode；
某些 backend 必须把 spec decode 和普通 decode / prefill 分开处理。
```

### 18.1 prepare_inputs() 中的 spec decode 分支

判断：

```text
draft_tokens = scheduler_output.scheduled_spec_decode_tokens
```

如果没有 draft token 且每步只采样一个 token：

```text
cu_num_logits = arange(num_reqs + 1)
expanded_idx_mapping = idx_mapping
expanded_local_pos = zeros(num_reqs)
```

如果有 spec decode：

```text
num_draft_tokens_per_req[req] = len(draft_token_ids)
num_bonus_tokens = model_state.num_new_sampled_tokens_per_step
cu_num_logits = cumsum(num_draft_tokens_per_req + num_bonus_tokens)
```

然后由 `combine_sampled_and_draft_tokens()` 生成 `logits_indices`，并把 last sampled token / draft token 直接填回 `input_ids`。

位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.prepare_inputs()` 与 `combine_sampled_and_draft_tokens()`

`InputBatch` 中会记录：

```text
num_draft_tokens
num_draft_tokens_per_req
cu_num_logits
cu_num_logits_np
expanded_idx_mapping
expanded_local_pos
```

位置：`vllm/v1/worker/gpu/input_batch.py` 中的 `InputBatch`

### 18.2 SpecDecodeMetadata 已不再是独立结构

当前代码没有 `SpecDecodeMetadata` 类。

sampler 需要的 draft / bonus / logits 位置信息，由：

```text
logits_indices
cu_num_logits / cu_num_logits_np
num_draft_tokens_per_req
```

以及 `Speculator` / `RejectionSampler` 自己维护的状态共同表达。

### 18.3 execute_model() 保存的状态

`execute_model()` 会把本轮执行状态保存进：

```text
ExecuteModelState(
  input_batch,
  attn_metadata,
  slot_mappings_by_layer,
  hidden_states,
  aux_hidden_states,
  dp_sync_state,
  finished_req_ids,
  ec_connector_output,
  cudagraph_stats,
  num_spec_tokens_to_schedule,
)
```

位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `ExecuteModelState`

后续 `sample_tokens()` 使用这份状态继续采样。

---

## 19. 哪些字段决定走 prefill kernel 还是 decode kernel

没有一个统一字段叫：

```text
kernel_type = PREFILL / DECODE
```

不同 backend 有不同判断，但常见依据是：

```text
query_lens = query_start_loc[1:] - query_start_loc[:-1]
max_query_len
seq_lens / seq_lens_cpu_upper_bound
is_prefilling
reorder_batch_threshold
scheduled_spec_decode_tokens / num_decode_draft_tokens_cpu
require_uniform
cudagraph mode
```

### 19.1 最常见判断

```text
query_len <= decode_threshold
  倾向 decode。

query_len > decode_threshold
  倾向 prefill / extend。
```

但要补充：

```text
如果仍在 prefill 阶段，query_len <= threshold 可能是 short extend；
如果 spec decode 开启，query_len > 1 也可能仍想走 decode-like kernel；
如果 require_uniform=True，query_len 不一致时部分请求会被归入 prefill 区域；
如果 DCP / CUDA graph / backend 能力不支持，可能 fallback 到更保守路径。
```

### 19.2 backend 差异

```text
FlashAttention：
  多数情况下用 varlen / paged KV 统一表达，不一定显式拆 prefill / decode 子对象。

FlashInfer：
  显式 split，metadata 中有 prefill / decode 子对象。

MLA：
  prefill / decode 对应不同计算路径，metadata 明确拆分。

Mamba / GDN：
  需要结合 is_prefilling、accepted tokens、state index、spec draft tokens 判断。

FlexAttention：
  更关注 mask / block mask 构造，prefill / decode 差异会反映在 query layout 和 mask 上。
```

---

## 20. CUDA graph / padding 对 metadata 的影响

CUDA graph 希望 shape 稳定，所以 metadata 里可能出现 padded 版本：

```text
num_tokens_after_padding
num_reqs_after_padding
query_start_loc padded rows
block_table padded rows
slot_mapping padded tokens
seq_lens padded rows
```

在 `model_states/default.py` 中：

```text
FULL：
  num_reqs = input_batch.num_reqs_after_padding
  num_tokens = input_batch.num_tokens_after_padding

PIECEWISE / eager：
  num_reqs = input_batch.num_reqs
  num_tokens = input_batch.num_tokens
```

位置：`vllm/v1/worker/gpu/model_states/default.py` 中的 `DefaultModelState.prepare_attn()`

对 padding 行：

```text
block_table 用 0（null block）填充；
is_prefilling 只按真实 request 构造，padding request 不参与 prefill 判断；
query_start_loc 保持非递减；
slot_mapping 的 padding token 区域填 `PAD_SLOT_ID`（-1）。
```

这对 prefill / decode 判断的影响是：

```text
backend 必须区分真实 request / token 和 padded request / token；
full CUDA graph 往往更偏好 uniform decode；
mixed prefill + decode 的 graph 支持取决于 backend 的 AttentionCGSupport。
```

`AttentionCGSupport` 中就有：

```text
UNIFORM_SINGLE_TOKEN_DECODE
UNIFORM_BATCH
ALWAYS
NEVER
```

位置：`vllm/v1/attention/backend.py` 中的 `AttentionCGSupport`

---

## 21. common_prefix_len 和 cascade 的现状

`AttentionMetadataBuilder.build()` 仍然带一个 `common_prefix_len` 参数，但源码注释已经写明：

```text
common_prefix_len: Deprecated and always 0. Kept for compatibility
with out-of-tree builders.
```

位置：`vllm/v1/attention/backend.py` 中的 `AttentionMetadataBuilder.build()`

当前事实是：

```text
SchedulerOutput 不携带 num_common_prefix_blocks；
runner 构造 metadata 时固定传 common_prefix_len=0；
backend metadata 中没有 cascade 子对象或 cascade wrapper。
```

因此不再有“cascade attention 改变 prefill / decode 执行计划”这条路径。

---

## 22. 五个场景对照

### 22.1 纯 prefill

```text
num_computed_tokens = [0, 0]
num_scheduled_tokens = [128, 96]
query_start_loc = [0, 128, 224]
seq_lens = [128, 96]
max_query_len = 128
is_prefilling = [True, True]
slot_mapping = 224 个 prompt token 的 KV 写入位置
```

backend 行为：

```text
FlashAttention：varlen prefill / paged KV path。
FlashInfer：num_decodes=0，num_prefills=2。
MLA：prefill metadata 非空，decode metadata 可能为空。
```

### 22.2 纯 decode

```text
num_computed_tokens = [128, 256, 300]
num_scheduled_tokens = [1, 1, 1]
query_start_loc = [0, 1, 2, 3]
seq_lens = [129, 257, 301]
max_query_len = 1
is_prefilling = [False, False, False]
slot_mapping = 3 个新 token 的 KV 写入位置
```

backend 行为：

```text
FlashInfer：num_decodes=3，num_prefills=0。
CUDA graph：最容易走 decode-only graph。
Mamba / GDN：按 decode 更新 state。
```

### 22.3 chunked prefill

```text
num_computed_tokens = [64]
prefill_len = [200]
num_scheduled_tokens = [32]
query_start_loc = [0, 32]
seq_lens = [96]
max_query_len = 32
is_prefilling = [True]
```

backend 行为：

```text
它不是普通 decode，即使已有历史 KV；
它是 prompt extend / chunked prefill；
backend 可能走 prefill / extend kernel。
```

### 22.4 mixed prefill + decode

```text
request A decode：query_len=1，is_prefilling=False
request B chunked prefill：query_len=16，is_prefilling=True
request C pure prefill：query_len=64，is_prefilling=True
```

公共 metadata：

```text
query_start_loc = [0, 1, 17, 81]
seq_lens = [历史A+1, 历史B+16, 64]
max_query_len = 64
is_prefilling = [False, True, True]
```

backend 行为：

```text
FlashAttention：可能统一 varlen 处理。
FlashInfer / MLA：倾向拆 decode / prefill。
runner 会先用 sort_batch_req_ids() 把 decode-like 请求排在前面，其余按 query 长度排序。
```

### 22.5 spec decode

```text
request A decode + 4 draft tokens：query_len = 5
scheduled_spec_decode_tokens[A] = [d1, d2, d3, d4]
```

metadata 变化：

```text
max_query_len 可能从 1 变成 5；
logits_indices 来自 combine_sampled_and_draft_tokens() 与 cu_num_logits；
num_bonus_tokens = model_state.num_new_sampled_tokens_per_step；
num_draft_tokens_per_req 记录每个 request 的 draft 数；
backend reorder threshold 可能提升，让 spec decode 仍被视为 decode-like。
```

---

## 23. 调试入口

如果要调试 prefill / decode metadata，建议按这条顺序看：

```text
1. Scheduler.schedule()
   看 num_scheduled_tokens、scheduled_spec_decode_tokens。

2. GPUModelRunner.add_requests() / update_requests()
   看 RequestState 中 num_computed_tokens、prefill_len、block table 是否更新正确。

3. GPUModelRunner.gather_batch_req_state()
   看 sort_batch_req_ids() 的排序、idx_mapping_np、is_prefilling_np。

4. GPUModelRunner.prepare_inputs()
   看 query_start_loc、positions、seq_lens、logits_indices、cu_num_logits。

5. GPUModelRunner.prepare_attn()
   看 block_tables 和 slot_mappings 是否与 positions / block table 对齐。

6. DefaultModelState.prepare_attn() / build_attn_metadata()
   看 CommonAttentionMetadata 中 max_query_len、max_seq_len、is_prefilling、block_table、slot_mapping。

7. split_decodes_and_prefills()
   看 backend 如何把 common metadata 拆成 decode / prefill 区域。

8. 具体 backend builder.build()
   看 FlashInfer / MLA / GDN / FlashAttention 如何生成 backend-specific metadata。

9. set_forward_context() / Attention.forward()
   看 layer 是否取到了正确 metadata。
```

常看位置：

```text
vllm/v1/worker/gpu/model_runner.py 的 GPUModelRunner.prepare_inputs()
vllm/v1/worker/gpu/model_runner.py 的 GPUModelRunner.prepare_attn()
vllm/v1/worker/gpu/attn_utils.py 的 build_attn_metadata()
vllm/v1/attention/backend.py 的 CommonAttentionMetadata
vllm/v1/attention/backends/utils.py 的 split_decodes_and_prefills()
vllm/v1/attention/backends/flashinfer.py 的 FlashInferMetadataBuilder
```

---

## 24. 容易疑惑的点

### 24.1 max_query_len = 1 是否一定是 decode？

不一定。

如果 request 仍然满足：

```text
num_computed_prefill_tokens < prefill_len
```

那么即使本轮只调度 1 个 token，它仍可能是 short chunked prefill。

另外在 Mamba 的 FULL-CG 路径里，还存在更细的特例：

```text
query_len = 1
is_prefilling = True
seq_lens_cpu > query_lens_cpu
```

这类“已有 prior state 的单 token prefill”会先被改写 `is_prefilling`，再按 decode/update row 参与后续拆分；这属于图复用需要下的 Mamba 特例，不应推广成通用规则。

### 24.2 max_query_len > 1 是否一定是 prefill？

不一定。

spec decode 中，decode 阶段也可能一次验证多个 draft token：

```text
query_len = 1 + num_draft_tokens
```

所以 backend 会用 `reorder_batch_threshold` 和 spec decode 配置决定是否把它当作 decode-like batch。

### 24.3 seq_lens 是历史长度还是总长度？

在 attention metadata 中，`seq_lens` 表示当前可见总长度：

```text
seq_lens = 历史已计算 tokens + 本轮 query tokens
```

如果需要历史已计算长度，可以用：

```text
CommonAttentionMetadata.compute_num_computed_tokens()
```

即：

```text
seq_lens - query_len
```

### 24.4 query_start_loc 和 seq_lens 为什么都需要？

它们回答的问题不同：

```text
query_start_loc：本轮 query tensor 怎么切 request；
seq_lens：每个 request 可以 attend 到多长的 KV 上下文。
```

prefill / decode 的差异必须同时看这两个维度。

### 24.5 slot_mapping 和 block_table 谁决定写 KV？

```text
block_table：request 持有哪些 KV blocks；
slot_mapping：本轮每个 token 写入哪个具体 KV slot。
```

真正 token 级写入位置看 `slot_mapping`。

### 24.6 scheduled_spec_decode_tokens 会直接进入 attention kernel 吗？

不会直接进入普通 attention kernel。

它先在 `prepare_inputs()` 中变成：

```text
logits_indices
cu_num_logits
num_draft_tokens_per_req
```

再间接影响 attention metadata 和 backend 分类。

### 24.7 CommonAttentionMetadata 是最终 kernel 参数吗？

不是。

```text
CommonAttentionMetadata 是公共语言；
AttentionMetadataBuilder 是翻译器；
FlashAttentionMetadata / FlashInferMetadata / MLACommonMetadata / GDNAttentionMetadata 等才是 backend 方言。
```

---

## 25. 最终可以记成一张表

| 场景 | query_start_loc / max_query_len | seq_lens / max_seq_len | is_prefilling | slot_mapping | backend 常见路径 |
|---|---|---|---|---|---|
| 纯 prefill | query span 长，`max_query_len > 1` | 当前 prompt chunk 后的总长度 | `True` | 多个 prompt token 写入 slots | prefill / varlen / prompt kernel |
| 纯 decode | 每请求通常 1 token，`max_query_len = 1` | 历史上下文 + 1 | `False` | 每请求一个新 slot | decode kernel / decode graph |
| chunked prefill | 当前 chunk 的 query span | 已算 prompt + 当前 chunk | `True` | 当前 chunk 写入 slots | extend / prefill path |
| mixed batch | 不同 request query_len 不同 | 每行独立总长度 | 混合 | 扁平 token 级映射 | 统一 varlen或拆 prefill/decode |
| spec decode | decode 阶段也可能 `query_len > 1` | optimistic 总长度 | 通常 `False`，但要看请求状态 | target + draft token slots | spec-as-decode 或专用分流 |
| CUDA graph padding | padded query_start_loc 非递减 | padded rows 安全填充 | 只按真实 request 构造 | padded slot 填 `PAD_SLOT_ID` | uniform decode / fixed shape path |

---

## 26. 总结

Prefill / decode metadata 可以压缩成下面这条线：

```text
SchedulerOutput.num_scheduled_tokens
  → 每个请求本轮 query_len
  → sort_batch_req_ids()
  → query_start_loc / max_query_len
  → positions
  → seq_lens / max_seq_len
  → slot_mapping / block_table
  → is_prefilling
  → CommonAttentionMetadata
  → backend-specific AttentionMetadata
  → prefill kernel / decode kernel / mixed path
```

最小心智模型是：

```text
query_start_loc 决定“本轮 query 怎么切”；
seq_lens 决定“每行能看多长历史 KV”；
slot_mapping 决定“本轮 K/V 写到哪里”；
is_prefilling 修正“query_len=1 但仍是 prefill”的歧义；
backend builder 决定“这些公共字段最终走哪个 kernel”。
```

如果只记住一句话：

```text
vLLM V1 不靠一个 phase enum 区分 prefill / decode，而是把调度结果翻译成 query 边界、序列长度、KV cache 映射和 prefill 状态，再由具体 attention backend 按自己的 kernel 能力解释这些 metadata。
```
