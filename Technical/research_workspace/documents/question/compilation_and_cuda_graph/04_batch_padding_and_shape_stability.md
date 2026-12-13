# 04. 动态 batch 如何通过 padding 获得 shape 稳定性？

源码位置：

- `vllm/config/compilation.py`
- `vllm/forward_context.py`
- `vllm/v1/worker/gpu/cudagraph_utils.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/input_batch.py`
- `vllm/v1/worker/gpu/block_table.py`
- `vllm/v1/worker/gpu/ubatch_utils.py`
- `vllm/v1/worker/gpu/dp_utils.py`
- `vllm/v1/worker/gpu/attn_utils.py`
- `vllm/v1/attention/backend.py`
- `vllm/v1/attention/backends/`

本问题关注：vLLM 如何把每轮动态变化的 request / token / attention metadata 映射到 CUDA graph 可 replay 的固定 shape；padding 到 capture bucket 后，`input_ids`、`positions`、`slot_mapping`、`block_table`、`query_start_loc`、`seq_lens`、`ubatch` slices、logits / output 如何保证只影响真实 token，不让 padding token 污染 KV cache 或输出。

---

## 0. 梳理规划

本篇按“为什么需要 padding → padding bucket 如何选 → padded shape 影响哪些对象 → padding 如何保证语义安全”的顺序梳理。

要回答的问题分成 11 组：

```text
1. CUDA graph 为什么需要 shape 稳定？
2. vLLM 的动态 batch 到底动态在哪里？
3. capture 网格和 BatchExecutionDescriptor 如何形成 shape bucket？
4. CudaGraphManager.dispatch() 如何决定 padded shape？
5. DP / ubatch / SP 如何额外影响 padding？
6. input_ids / positions / inputs_embeds 如何按 padded size 使用？
7. slot_mapping padding 为什么必须填 PAD_SLOT_ID（-1）？
8. block_table / query_start_loc / seq_lens / attention metadata 如何按 padded request 处理？
9. logits_indices / sampler / output 如何只消费真实 token？
10. dummy run / capture 时 padding 如何避免污染 KV cache？
11. padding waste 如何通过 cudagraph_metrics 观察？
```

---

## 1. 一句话回答

CUDA graph replay 要求 shape、内存地址和 kernel launch 形态稳定；vLLM 通过 `CudaGraphManager.dispatch()` 把真实 `num_tokens / num_reqs / uniform_token_count / max_query_len / num_active_loras` 映射到已 capture 的 `BatchExecutionDescriptor`，再把输入 buffer、slot mapping、attention metadata、ubatch slices 等补到 padded shape，同时用 `PAD_SLOT_ID=-1`、`NULL_BLOCK_ID=0`、真实 `logits_indices` 和 output slicing 保证 padding token 不影响 KV cache、attention、sampling 和最终输出。

最小主线是：

```text
真实 SchedulerOutput
  → gather_batch_req_state()：num_tokens / num_reqs / uniform_tok_count / max_query_len
  → dispatch_cg_and_sync_dp()
  → BatchExecutionDescriptor(cg_mode, num_tokens=padded, num_reqs=padded|None, ...)
  → prepare_inputs()：num_tokens_after_padding / num_reqs_after_padding
  → prepare_attn()：block_tables / slot_mappings 按 padded 尺寸
  → model_state.prepare_attn()：padded attention metadata
  → FULL: cudagraph_manager.run_fullgraph(batch_desc)
    PIECEWISE: set_forward_context(...) + cudagraph_manager.run_pw_graph(...)
    NONE: set_forward_context(...) + self.model(...)
  → hidden_states[input_batch.logits_indices] → logits → sampler
```

一句话记忆：

```text
padding 是把动态 serving batch 变成 CUDA graph 固定 shape 的桥；安全填充和输出裁剪保证它不改变模型语义。
```

---

## 2. 为什么需要 padding

CUDA graph capture 记录的是一段 GPU work graph。

它要求：

```text
- kernel launch 序列稳定；
- tensor shape 稳定；
- tensor 地址稳定；
- backend metadata 对象结构稳定；
- attention routine 分支稳定；
- collective / communication 顺序稳定。
```

但 vLLM serving 的 batch 每轮都在变。

### 2.1 request 数动态

每轮 Scheduler 可能调度不同数量的请求：

```text
上一轮：32 个 decode request
下一轮：29 个 decode request + 1 个 prefill request
再下一轮：5 个大 prefill request
```

`num_reqs` 会影响：

```text
query_start_loc 长度；
seq_lens 长度；
block_table 行数；
FULL attention metadata shape；
BatchExecutionDescriptor.num_reqs。
```

### 2.2 token 数动态

每个请求本轮 scheduled token 数不同。

例如：

```text
普通 decode：每个 request 1 token；
spec decode 验证：每个 request decode_query_len 个 token；
chunked prefill：某些 request 一次处理几十到几千 token；
mixed batch：prefill 和 decode 混合。
```

`num_tokens` 会影响：

```text
input_ids / positions 长度；
slot_mapping 长度；
attention metadata 的 num_actual_tokens；
hidden_states shape；
graph key（BatchExecutionDescriptor）。
```

### 2.3 attention metadata 动态

attention metadata 不只是几个数字，而是一整套：

```text
query_start_loc
seq_lens
seq_lens_cpu_upper_bound
block_table_tensor
slot_mapping
max_query_len
max_seq_len
num_reqs
num_actual_tokens
positions
is_prefilling
encoder_seq_lens
dcp_local_seq_lens
backend wrapper / scheduler metadata
```

FULL graph 包含 attention，所以这些对象的 shape 和结构必须与 capture 时一致。

### 2.4 LoRA / spec decode / multimodal / DP 也会改变 shape

额外动态因素包括：

```text
LoRA active adapter 数（num_active_loras）；
spec decode 的 decode_query_len；
multimodal / encoder output；
DP rank 上本地 token 数；
DBO / ubatch 切分；
encoder-decoder 首轮的 encoder inputs；
PP 的 intermediate_tensors shape。
```

所以 vLLM 不能简单按真实 batch 直接 replay graph，而要先把真实 batch 映射到固定 bucket。

---

## 3. padding 后的 graph key：BatchExecutionDescriptor 和 BatchDescriptor

当前代码里有两套 descriptor，职责不同。

### 3.1 BatchExecutionDescriptor：FULL / eager 的 batch 描述

定义在 `vllm/v1/worker/gpu/cudagraph_utils.py` 的 `BatchExecutionDescriptor`：

```text
cg_mode
num_tokens
num_reqs              # None 表示不需要 request padding（PIECEWISE）
uniform_token_count   # None 表示 graph 不约束每请求 query 长度
max_query_len         # 每请求 query 长度的上界
num_active_loras
num_ubatches          # DBO 拆成的 microbatch 数，1 表示不拆
```

它是 `CudaGraphManager.graphs: dict[BatchExecutionDescriptor, torch.cuda.CUDAGraph]` 的 key，也是 `dispatch()` 的返回值。

`num_reqs=None` 的语义写在字段注释里：PIECEWISE graph 可以接受任意请求数，因此不需要 request padding；FULL graph 则按 `min(num_tokens, max_num_reqs)` 固定行数。

### 3.2 BatchDescriptor：piecewise wrapper 的 replay key

`BatchDescriptor` 定义在 `vllm/forward_context.py`，字段是：

```text
num_tokens
num_reqs
uniform
num_active_loras
```

它现在只用于 torch.compile piecewise graph 的 `CUDAGraphWrapper` 缓存 key。`GPUModelRunner.execute_model()` 在 PIECEWISE / eager 分支里只填：

```text
BatchDescriptor(num_tokens=input_batch.num_tokens_after_padding,
                num_active_loras=batch_desc.num_active_loras)
```

也就是说，piecewise graph 只按 token 数（和 LoRA case）区分，不按请求数、不按 uniform 区分。

### 3.3 uniform_token_count

`uniform_token_count` 表示本轮所有请求的 query 长度一致，取值为 `gather_batch_req_state()` 返回的 `uniform_tok_count`。

它来自 `vllm/v1/worker/utils.py` 的 `get_uniform_decode_token_count()`：

```text
if decode_graph_eligible and num_tokens == max_query_len * num_reqs:
    return max_query_len
return None
```

普通 decode：

```text
uniform_token_count = 1
```

spec decode 验证步：

```text
uniform_token_count = decode_query_len
                    = num_spec_tokens_for_verification
                      + model_state.num_new_sampled_tokens_per_step
```

mixed prefill-decode：

```text
uniform_token_count = None
```

`decode_graph_eligible` 还会额外排除“形状像 decode、其实是 prompt chunk”的 batch：`gather_batch_req_state()` 要求没有 prefill，或所有 prefill 行都是“上下文已存在、本轮只进 1 个新 token”的短续写。

### 3.4 LoRA 字段

```text
num_active_loras
```

用于区分 LoRA kernel / mapping 的 graph key。`CudaGraphManager._resolve_effective_loras()` 会把真实 active LoRA 数映射到已 capture 的 case（`lora_capture_cases`），超过最大 case 时 clamp。

如果 LoRA active count 落不到任何已 capture case，dispatch 只能返回 eager descriptor。

---

## 4. capture 网格如何形成 padding bucket

当前配置不再用一个 `cudagraph_capture_sizes` 同时描述 prefill 和 decode，而是分开两套网格，定义在 `vllm/config/compilation.py`：

```text
prefill_cudagraph_capture_token_sizes
  非 uniform decode batch（含 prefill、混合 query 长度）的 token 网格。

decode_cudagraph_capture_request_sizes
  uniform decode batch 的 request 数网格，每个 request 有 q 个 token。
```

相关上限：

```text
max_cudagraph_capture_size
max_prefill_cudagraph_capture_tokens
max_decode_cudagraph_capture_requests
max_decode_cudagraph_capture_tokens
```

### 4.1 token 数到 padded graph size

`CudaGraphManager._init_candidates()` 负责建立候选表，规则是：

```text
prefill / mixed：
  对 prefill_cudagraph_capture_token_sizes 里每个 token 数生成一个 descriptor；
  超过 max_num_seqs * max_model_len 的 size 会被丢弃并打 warning。

uniform decode：
  用 decode_cudagraph_capture_shapes(sizes, decode_max_reqs, max_tokens)
  把 request 数网格展开成 (num_reqs, q) 对，每个 descriptor 的 num_tokens = num_reqs * q。
```

`decode_cudagraph_capture_shapes()` 的语义：

```text
对每个 query 长度 q，limit = min(max_num_reqs(q), max_tokens // q)；
只保留 <= limit 的 request 数，超过 limit 的第一个 size 记在 limit 上，
更大的 size 视为不可达（因为 batch 会先 pad 到更小的 graph）。
```

`decode_cudagraph_capture_max_tokens()` 取：

```text
min(max_cudagraph_capture_size, max_decode_cudagraph_capture_tokens)
```

自适应验证（`adaptive_verification`）打开时，decode batch 的 query 长度混合，改用 token-keyed graph，token 网格来自 `get_varlen_decode_cudagraph_token_sizes()`。

### 4.2 dispatch 的匹配规则

`CudaGraphManager.dispatch()` 拿到真实 batch 后：

```text
1. 把 num_active_loras 解析成已 capture 的 case；
2. 如果 graphs 已 capture 且 num_tokens > 0：
   - token-keyed 候选：_candidates[(num_tokens, effective_loras)]；
   - 若 uniform_token_count 不为 None，再把 _decode_descs[(q, loras, num_ubatches)][n]
     放到候选最前面，其中 n = cdiv(num_tokens, uniform_token_count)；
   - 逐个用 _is_compatible() 检查，第一个通过的就是本轮 descriptor。
3. 都不通过 → 返回 eager descriptor（cg_mode=NONE，num_tokens=真实值）。
```

`_is_compatible()` 的判定是：

```text
desc.uniform_token_count is None or desc.uniform_token_count == uniform_token_count
desc.max_query_len is None or (max_query_len is not None and desc.max_query_len >= max_query_len)
desc.num_reqs is None or desc.num_reqs >= num_reqs
desc.num_tokens >= num_tokens
desc.num_active_loras == num_active_loras
desc.num_ubatches == num_ubatches
```

也就是说：FULL decode graph 必须 token 数、request 数、query 长度、LoRA case、ubatch 数全部装得下；PIECEWISE 的 descriptor 用 `num_reqs=None`、`uniform_token_count=None`、`max_query_len=None` 放宽到只按 token 数匹配。

举例（普通 decode，`q=1`，request 网格含 1/2/4/8/16）：

```text
真实 num_tokens = 13，num_reqs = 13
→ 命中 num_reqs=16、num_tokens=16 的 decode graph
→ padded num_tokens = 16，padded num_reqs = 16
```

### 4.3 找不到候选就退 eager，不报错

dispatch 永远返回一个 descriptor。找不到 graph 时返回：

```text
BatchExecutionDescriptor(cg_mode=NONE,
                         num_tokens=num_tokens,
                         num_reqs=num_reqs,
                         num_active_loras=effective_loras,
                         num_ubatches=num_ubatches)
```

所以“超出 capture 范围”、“LoRA case 没录”、“request 数超过最大图”都表现为同一件事：本轮按真实 shape 执行。

---

## 5. dispatch_cg_and_sync_dp() 做什么

入口：`vllm/v1/worker/gpu/dp_utils.py` 的 `dispatch_cg_and_sync_dp()`，由 `GPUModelRunner.execute_model()` 调用。

它是运行时 shape 归一的中心：

```text
1. 由 gather_batch_req_state() 得到 num_tokens、uniform_tok_count、decode_graph_eligible；
   decode_graph_eligible=False 时把 max_query_len 置 None，避免短 prefill 被当成 decode graph 命中；
2. 计算 num_active_loras（LoRA 场景）；
3. encoder-decoder 且本轮有 scheduled_encoder_inputs → skip_compiled=True；
4. need_eager = is_profile or skip_compiled；
5. 非 eager 时调用 cudagraph_manager.dispatch(...)；
6. dp_size > 1 时再做跨 rank 协调（见第 7 节），dp_size == 1 时直接返回。
```

输出：

```text
batch_desc: BatchExecutionDescriptor
dp_sync_state: DPSyncState | None
```

后续用到的派生值：

```text
num_tokens_after_padding = max(num_tokens, batch_desc.num_tokens)
num_reqs_after_padding   = batch_desc.num_reqs or num_reqs
```

这些值决定：

```text
slot_mapping 是否 padded；
attention metadata 是否 padded；
ubatch slices 是否覆盖 padded 区域；
ForwardContext.num_tokens；
piecewise wrapper 的 BatchDescriptor key；
FULL graph replay 的 descriptor。
```

---

## 6. SP / DP / DBO 的额外 token 对齐

当前 GPU runner 里没有“为了 sequence parallelism 先把 token 数 round_up 到 TP size”的步骤；SP 的 token 切分发生在模型内部：

```text
ForwardContext.DPMetadata.sp_local_sizes()
  → _compute_sp_num_tokens(num_tokens_across_dp_cpu, sequence_parallel_size, pcp_size, use_ep)
  → 先按 sequence_parallel_size 向上取整，再 repeat_interleave 得到每个 SP rank 的本地 token 数
```

因此 runner 侧与 graph shape 相关的对齐只有三件事：

```text
1. CUDA graph padding：dispatch 选出的 descriptor；
2. DP padding：跨 rank 统一 token 数（第 7 节）；
3. DBO padding：microbatch 切分覆盖 padded 区域（第 8 节）。
```

模型内部的 SP padding 行由 `ForwardContext.is_padding`（以及部分模型的 `sp_padding_mask`）标记，参与 MoE 路由时按 padding 处理。

---

## 7. DP padding 和 mode 协调

Data Parallel 下，每个 DP rank 本地 batch 可能不同。

例如：

```text
rank0：num_tokens = 17
rank1：num_tokens = 24
rank2：num_tokens = 3
```

如果各 rank 独立决定 graph mode，可能出现通信顺序不一致。

因此 `dispatch_cg_and_sync_dp()` 在 `dp_size > 1` 时调用 `sync_cudagraph_and_dp_padding()`，用一个 7 × dp_size 的 int32 CPU tensor 做 `cpu_all_reduce_`，收集：

```text
num_tokens
cg_mode
uniform_token_count
max_query_len
allow_ubatching
num_reqs
allow_skip_drafts
```

协调规则：

```text
synced_cg_mode = 所有 rank 的 min(mode)
  任一 rank NONE → 全体 NONE
synced_num_reqs = 所有 rank 的 max(num_reqs)
synced_uniform_token_count：所有 rank 一致才保留，否则 None
synced_max_query_len：所有 rank 都给出上界才用 max，否则 None
token padding：synced_desc = cudagraph_manager.dispatch(synced_num_reqs,
                                                        max(num_tokens_across_dp), ...)
              → 所有 rank 用同一个 padded token 数
```

协调结果放进 `DPSyncState`：

```text
num_tokens_across_dp   # 每 rank 一个，值都是统一后的 padded token 数
uniform_token_count
max_query_len
eager                  # 统一走 eager 时 True，此时不做 padding
num_reqs
skip_drafts
```

`DPSyncState` 的所有字段在任何 rank 上都相同，代码里明确要求“不要往里面加 per-rank 值”。

dp_size > 1 且开启 DBO 时还有一路分支：所有 rank 都同意拆 microbatch，则：

```text
ubatch_num_tokens = max(num_tokens_across_dp)
num_ubatches = get_num_ubatches(parallel_config)
ubatch_desc = cudagraph_manager.dispatch(synced_num_reqs, ubatch_num_tokens, ...,
                                         num_ubatches=num_ubatches)
```

若没有匹配的 microbatch graph，或某个 rank 的第二个 microbatch 会是空的（`2 * min(num_tokens) < graph 的 num_tokens`），整组退 eager。

这样保证：

```text
所有 DP rank 的 graph mode、padding、communication shape 一致。
```

---

## 8. DBO / ubatching 的 padded slices

如果启用 DBO / microbatching，一个 batch 会被拆成多个 ubatch。

`CudaGraphManager._maybe_ubatch_twin()` 在建立候选时额外生成 microbatch 版 descriptor：

```text
条件：有 ubatch_runner、desc.cg_mode == FULL、desc.num_reqs 不为 None、
      num_tokens 能被 num_reqs 整除（uniform），
      num_tokens >= num_ubatches，且满足 check_ubatch_thresholds()。
产物：replace(desc, num_ubatches=num_ubatches, uniform_token_count=...)
```

运行时切分入口：`vllm/v1/worker/gpu/ubatch_utils.py` 的 `UBatchRunner.prepare()`，它调用 `create_ubatch_slices()` 在 **DP padded 后的** token / request 数上切分：

```text
普通情况：在 padded token 数的中点切；
          尾部 microbatch 可能整段落在 padding 里，
          此时把它的 request slice clamp 到最后一个 request，得到 0 个 query token 的形状。
uniform 多 token（spec decode 验证）：按 request 边界切，
          保证每个 microbatch 仍是 uniform decode。
```

每个 ubatch 各自构建 attention metadata：

```text
for each ubatch_slice:
    _slice_input_batch(input_batch, ubatch_slice, ...)
    ubatch_slot_mappings = slot_mappings[:, token_slice]
    ubatch_block_tables = block_tables[:, request_slice]
    model_state.prepare_attn(ubatch, cg_mode, ..., ubatch_idx=i, for_capture=...)
```

`_slice_input_batch()` 里区分 padded / unpadded：

```text
num_reqs_padded / num_tokens_padded：slice 的完整跨度（含 padding）
num_reqs / num_tokens：截断到真实 request / token 的部分
```

所以 FULL graph 下 microbatch 的 shape 与 captured descriptor 对齐，而采样仍然只跑一次、只覆盖真实 batch。

---

## 9. slot_mapping 如何 padding

`slot_mapping` 描述：

```text
本轮每个 token 要写入 KV cache 的哪个 slot。
```

入口：`GPUModelRunner.prepare_attn()` 调用 `BlockTables.compute_slot_mappings()`，传入：

```text
num_tokens_padded = input_batch.num_tokens_after_padding
```

内核 `_compute_slot_mappings_kernel` 里：

```text
真实 request 行：按 query_start_loc / positions 算 slot；
最后一个 program：从 query_start_loc[num_reqs]（真实 token 数）开始，
                到 max_num_tokens 全部写 PAD_SLOT_ID。
```

`PAD_SLOT_ID` 定义在 `vllm/v1/attention/backends/utils.py`，值为 `-1`。

注释说明了为什么要从“真实 token 数”而不是“padded 数”开始填：chunked prefill 时，真实 token 数与 padded 之间可能残留上一轮的合法 slot id。

语义：

```text
padding token 不属于任何真实 request，不能写入真实 KV cache。
```

很多 KV update / concat_and_cache kernel 会把 `slot_mapping=-1` 视为跳过。

这非常关键：

```text
如果 padding token 写入了真实 KV cache，后续 decode 会读到污染的 key/value，输出可能漂移。
```

### 9.1 FULL graph 为什么更依赖 padded slot_mapping

FULL graph 的 kernel 以固定 shape 启动，padding token 也会进入 kernel launch。因此 FULL 路径必须：

```text
num_tokens_padded = input_batch.num_tokens_after_padding
```

而 PIECEWISE / eager 只把真实 token 数交给 attention（见第 15 节）。

### 9.2 dummy run 也填 PAD_SLOT_ID

dummy run 没有真实 slot assignment，走 `BlockTables.get_dummy_slot_mappings()`：

```text
self.slot_mappings.fill_(PAD_SLOT_ID)
```

注释特别说明：**整块 buffer 都要填**，不只前 `num_tokens` 个，因为 padding 逻辑复杂、kernel 可能读到范围之外。

这样 capture / warmup 不会把 dummy token 写入真实 KV cache。

---

## 10. block_table 如何 padding

`block_table` 描述：

```text
每个 request 的 logical block → physical KV block id 映射。
```

FULL graph 下，如果 request 数被 padding，padding request 的 block table 不能继承旧数据。

`GPUModelRunner.prepare_attn()` 调用 `BlockTables.gather_block_tables()`：

```text
gather_block_tables(idx_mapping, num_reqs_padded=input_batch.num_reqs_after_padding, ...)
```

`_gather_block_tables_kernel` 对 padding 行的处理是：

```text
if batch_idx >= num_reqs:
    # Zero out padded rows.
    store 0
```

`NULL_BLOCK_ID` 定义在 `vllm/v1/attention/backends/utils.py`，值为 `0`，所以 padding 行的 block table 全是 null block。

语义：

```text
padding request 不应该读取任何真实 KV block。
```

这和 `slot_mapping=-1` 是一对保护：

```text
slot_mapping=-1：防止 padding token 写 KV；
block_table 行全 0：防止 padding request 读 KV。
```

dummy 路径同理，`get_dummy_block_tables()` 会把 `input_block_tables` 的前 `num_rows` 行 `zero_()`，注释写明目的是让 dummy run 的 mamba state 写到保留的 null block，而不是上一轮真实步骤残留的、可能已被释放并重新分配的 block id。

---

## 11. query_start_loc / seq_lens 如何 padding

attention backend 需要知道每个 request 的 token 边界和序列长度。

`prepare_inputs()` 里：

```text
num_reqs_padded = batch_desc.num_reqs or num_reqs
query_start_loc_np[0] = 0
np.cumsum(num_scheduled_tokens_np, out=query_start_loc_np[1:num_reqs + 1])
# Pad for full CUDA graph mode.
# Some attention backends like FA3 require query_start_loc to be non-decreasing.
query_start_loc_np[num_reqs + 1:] = num_tokens
query_start_loc_np = query_start_loc_np[:num_reqs_padded + 1]
seq_lens = input_buffers.seq_lens[:num_reqs_padded]
```

`model_state.prepare_attn()`（默认实现在 `vllm/v1/worker/gpu/model_states/default.py`）再决定用哪套长度：

```text
if cudagraph_mode == FULL:
    num_reqs  = input_batch.num_reqs_after_padding
    num_tokens = input_batch.num_tokens_after_padding
else:
    num_reqs  = input_batch.num_reqs
    num_tokens = input_batch.num_tokens
```

于是 `build_attn_metadata()` 生成的 `CommonAttentionMetadata` 里：

```text
query_start_loc   = input_batch.query_start_loc[:num_reqs + 1]
query_start_loc_cpu = input_batch.query_start_loc_np[:num_reqs + 1]
seq_lens          = input_batch.seq_lens[:num_reqs]
num_reqs          = num_reqs
num_actual_tokens = num_tokens
positions         = input_batch.positions[:num_tokens_after_padding]
```

注意：

```text
FULL graph 下 num_actual_tokens 可能包含 padding token。
```

它表达的是 attention metadata 暴露给 kernel 的 fixed shape，而不是最终真实 output token 数。

真实输出仍然靠 `logits_indices` / output 处理过滤。

padding request 的 `seq_lens` 在 dummy 路径里是 0（`InputBatch.make_dummy()` 写 `input_buffers.seq_lens[num_reqs:] = 0`），`query_start_loc` 的尾部保持非递减地等于 `num_tokens`。

---

## 12. max_query_len 为什么重要

`max_query_len` 决定 attention backend 走哪类 routine。

```text
普通 decode：
  max_query_len = 1

spec decode 验证步：
  max_query_len = decode_query_len
                = num_spec_tokens_for_verification
                  + num_new_sampled_tokens_per_step

mixed prefill-decode：
  max_query_len = 本轮最长 prefill chunk
```

在 dispatch 侧它被当作**上界**使用：`BatchExecutionDescriptor.max_query_len` 表示“这张 graph 能承受的最大每请求 query 长度”，`_is_compatible()` 要求 `desc.max_query_len >= max_query_len`。

非 decode-eligible 的 batch（含真正的 prefill）会把 `max_query_len` 置 `None`，这样它不会命中任何声明了上界的 varlen decode graph：

```text
if not batch_req_state.decode_graph_eligible:
    # A query-length bound alone would admit a short prefill.
    max_query_len = None
```

`build_attn_metadata()` 还会把这个上界传给 backend，`get_varlen_cudagraph_max_query_len()` 则让 backend 声明自己可 replay 的最大每请求 query 长度（`ALWAYS` 之外需要显式上界，`NEVER` 视为无上界即不可用）。

因此 `uniform_token_count` 和 `max_query_len` 是 shape 稳定性的关键组成部分。

---

## 13. input_ids / positions / inputs_embeds 如何使用 padded size

ModelRunner 内部维护持久 buffer（`InputBuffers`），例如：

```text
input_ids
positions
inputs_embeds（按模型通过 model_state.dummy_inputs_embeds 准备）
```

真实请求只写前 `num_tokens` 部分；`prepare_inputs()` 交给 forward 的是 padded 视图：

```text
input_ids = self.input_buffers.input_ids[:num_tokens_after_padding]
positions = self.input_buffers.positions[:num_tokens_after_padding]
is_padding = self.input_buffers.is_padding[:num_tokens_after_padding]
```

dummy 路径更直接：`InputBatch.make_dummy()` 把：

```text
input_ids  = input_buffers.input_ids[:num_tokens_after_padding].zero_()
positions  = input_buffers.positions[:num_tokens_after_padding].zero_()
is_padding = fill_(is_padding 参数)
```

padding 区域必须是安全值：

```text
text-only 路径：padding token 的 input id / position 不进入采样输出；
               KV 写入由 slot_mapping=-1 保护；
               MoE 路由在 VLLM_MOE_SKIP_PADDING 打开时按 is_padding 跳过。
multimodal / prompt_embeds 路径：inputs_embeds buffer 同样按 padded num_tokens 准备，
               但 mm embedding gather 只针对真实 token window。
```

`is_padding` 在真实步骤里只在 `VLLM_MOE_SKIP_PADDING` 打开时显式写：

```text
is_padding[:num_tokens].fill_(False)
is_padding[num_tokens:].fill_(True)
```

dummy / capture 时则整块填 True（显存 profile 除外，profile 需要把 dummy token 也路由到 expert 以测到真实 MoE 显存）。

---

## 14. logits_indices 和 output 如何只消费真实 token

padding 后 forward 可能产生：

```text
hidden_states.shape[0] = num_tokens_after_padding
```

但真实 logits 只按 `logits_indices` 指定的位置计算。`sample()` 中：

```text
sample_hidden_states = hidden_states[input_batch.logits_indices]
logits = self.model_state.compute_sample_logits(sample_hidden_states)
```

`logits_indices` 在 `prepare_inputs()` 中由 `combine_sampled_and_draft_tokens()` 生成，输入是真实 request 的 `query_start_loc`、`seq_lens`、`cu_num_logits`，不会指向 padding 行。

因此：

```text
padding hidden states 可以存在，
但不会进入 logits / sampler / output。
```

最终 `ModelRunnerOutput` 也只按 `input_batch.req_ids` 里的真实 request 组装。

这保证了：

```text
padding 改变执行形状，不改变用户可见输出。
```

---

## 15. FULL 和 PIECEWISE 对 padding 的要求不同

### 15.1 FULL graph

FULL graph 包含整个 model forward，包括 attention，运行时由：

```text
batch_desc.cg_mode == CUDAGraphMode.FULL
  → cudagraph_manager.run_fullgraph(batch_desc)
```

显式 replay。这条路径**不重新调用 `set_forward_context()`**，而是依赖 capture 时就固定在 graph 里的持久 buffer，因此本轮必须先按 padded shape 把数据写回去：

```text
- input_ids / positions / inputs_embeds 按 padded num_tokens；
- slot_mapping 按 padded num_tokens；
- block_table 按 padded num_reqs；
- query_start_loc / seq_lens 按 padded num_reqs；
- attention metadata 按 padded shape，且 for_capture=True 刷新；
- graph key 就是 batch_desc 本身。
```

### 15.2 PIECEWISE graph

PIECEWISE 只 capture compiled 子图，attention 在 graph 外（作为 break 点 eager 执行）。

运行时：

```text
set_forward_context(..., cudagraph_runtime_mode=PIECEWISE,
                    batch_descriptor=BatchDescriptor(num_tokens=num_tokens_after_padding, ...))
model_output = cudagraph_manager.run_pw_graph(self.model, model_inputs)
```

因此：

```text
attention metadata 按真实 shape 构造（num_reqs / num_tokens 取 unpadded 值）；
piecewise 子图自己的 compiled shape 仍按 padded token size replay；
若开启 breakable PIECEWISE，break 点 kernel 从 forward context 读真实 batch，
图内 kernel 靠 padded slot_mapping 里 slot == -1 的行自己跳过 padding。
```

### 15.3 NONE

`CUDAGraphMode.NONE` 下不需要为了 graph 固定 attention metadata，按真实 shape 执行：

```text
set_forward_context(..., cudagraph_runtime_mode=NONE, ...)
model_output = self.model(**model_inputs)
```

但仍可能存在：

```text
DP 协调需要的 token padding（DPSyncState.eager 时不做 padding）；
ubatching 的切分；
compiled callable 的 shape range。
```

所以 NONE 不等于完全没有任何 padding，只是没有 CUDA graph replay 相关的 fixed bucket padding。

---

## 16. capture / dummy run 中的 padding

capture 阶段由 `CudaGraphManager.capture()` / `ModelCudaGraphManager.capture()` 驱动，不再经过运行时 dispatch：直接遍历 `_capture_descs` 里的 `BatchExecutionDescriptor`。

每个 descriptor 的输入由 `create_forward_fn()` 准备：

```text
num_tokens = desc.num_tokens
num_reqs   = desc.dummy_num_reqs(max_num_reqs)
             = desc.num_reqs or min(desc.num_tokens, max_num_reqs)
input_ids  = input_buffers.input_ids[:num_tokens]
positions  = input_buffers.positions[:num_tokens]
attn_metadata, slot_mappings = prepare_inputs_to_capture(...)
input_buffers.is_padding.fill_(True)
```

`prepare_inputs_to_capture()`（`vllm/v1/worker/gpu/cudagraph_utils.py`）做四件事：

```text
1. InputBatch.make_dummy(num_reqs, num_tokens, input_buffers, max_query_len=...)
   FULL graph 且没给 max_query_len 时用 num_tokens 作为上界
   （混合图可能 replay 一个铺满整个 batch 的 prefill）；
2. block_tables.get_dummy_block_tables(num_reqs) → 行清零
   slot_mappings = get_dummy_slot_mappings(num_tokens) → 全部 PAD_SLOT_ID；
3. build_slot_mappings_by_layer() 展开到每个 layer；
4. model_state.prepare_attn(input_batch, CUDAGraphMode.NONE, ...,
                            for_capture=full_cudagraph)
```

注意第 4 步传的 `cudagraph_mode` 是 `CUDAGraphMode.NONE`，即 metadata 按真实（dummy）batch 尺寸构建，只有 `for_capture` 区分 FULL 与 PIECEWISE：FULL 用 `for_capture=True`（生成可被 graph capture 的 metadata），PIECEWISE 用 `False`。

capture 顺序与 warmup：

```text
for mode in [PIECEWISE, FULL]:
    to_warm = descs_to_warm(descs, compilation_config, max_num_reqs)
    for desc in descs:
        forward_fn = create_forward_fn(desc)
        if desc in to_warm:
            forward_fn(CUDAGraphMode.NONE)      # eager warmup
            if desc.cg_mode == FULL or use_breakable_cg:
                forward_fn = create_forward_fn(desc)   # 重新准备 metadata
        capture ...
```

FULL 的 capture 用 `torch.cuda.CUDAGraph()` + `capture_pool(...)` + `torch.cuda.graph(...)`，capture 后 `self.graphs[desc] = graph`。

`_dummy_run()` 走的是完整 `execute_model(dummy_run=True)` 路径（dispatch → prepare_inputs → prepare_attn → forward），用于 warmup / 显存 profile；它的 `for_capture` 条件是：

```text
for_capture = dummy_run and batch_desc.cg_mode == CUDAGraphMode.FULL
```

这样保证：

```text
capture 时的 BatchExecutionDescriptor 和运行时 dispatch 生成的 descriptor 语义一致；
FULL 的 metadata 在 capture 与 replay 之间结构一致。
```

如果 capture 和 runtime 使用不同 padding 规则，会导致：

```text
capture graph key 存在，runtime 却不能安全 replay。
```

---

## 17. padding waste 如何观测

如果开启：

```text
observability_config.cudagraph_metrics=True
```

`execute_model()` 会调用 `make_cudagraph_stats(batch_desc, num_toks)`（`vllm/v1/worker/gpu/cudagraph_utils.py`）创建：

```text
CUDAGraphStat(
  num_unpadded_tokens=num_tokens,
  num_padded_tokens=batch_desc.num_tokens,
  num_paddings=batch_desc.num_tokens - num_tokens,
  runtime_mode=str(batch_desc.cg_mode),
)
```

`CUDAGraphLogging`（`vllm/compilation/cuda_graph.py`）按 `Counter` 聚合成表：

```text
Unpadded Tokens
Padded Tokens
Num Paddings
Runtime Mode
Count
```

如果出现：

```text
Unpadded Tokens = 33
Padded Tokens   = 64
Num Paddings    = 31
Runtime Mode    = FULL
```

说明 graph 命中了，但 padding waste 很大，性能未必更好。

调优方向：

```text
- 调整 prefill_cudagraph_capture_token_sizes；
- 调整 decode_cudagraph_capture_request_sizes 与 max_decode_cudagraph_capture_requests；
- 用 max_decode_cudagraph_capture_tokens 约束 decode 图宽度；
- 接受大 prefill eager、小 decode graph；
- 观察真实 num_tokens / num_reqs 分布。
```

---

## 18. padding 的正确性要求

padding 的核心目标是：

```text
改变执行形状，不改变语义。
```

必须满足：

```text
1. padding token 不写入 KV cache；
2. padding request 不读取真实 KV block；
3. padding token 不参与 logits 计算；
4. padding token 不进入 sampler；
5. padding request 不出现在 ModelRunnerOutput；
6. attention backend 对 padding metadata 的处理安全；
7. DP / TP / PP / MoE 通信 shape 不分叉；
8. capture 和 replay 的 tensor 地址和 shape 一致。
```

关键保护：

```text
slot_mapping padding = PAD_SLOT_ID(-1)
block_table padding  = 0（NULL_BLOCK_ID）
logits_indices 只用真实 token
request output 只用真实 req_ids
is_padding 掩码 + VLLM_MOE_SKIP_PADDING 跳过 padding 的 MoE 路由
DP ranks 统一 mode / padding（DPSyncState）
```

---

## 19. 常见错误模式

### 19.1 padding token 污染 KV cache

症状：

```text
CUDA graph replay 后后续 token 输出异常；
长请求输出漂移；
偶发 illegal memory access。
```

优先检查：

```text
_compute_slot_mappings_kernel 是否从 query_start_loc[num_reqs] 开始填 PAD_SLOT_ID；
get_dummy_slot_mappings() 是否整块 buffer 都填 PAD_SLOT_ID。
```

### 19.2 padding request 读到旧 block

症状：

```text
attention 输出异常；
只有 FULL graph 下复现；
换 eager 后正常。
```

优先检查：

```text
_gather_block_tables_kernel 对 batch_idx >= num_reqs 的行是否写 0；
get_dummy_block_tables() 是否把 input_block_tables 的前 num_rows 行清零。
```

### 19.3 metadata padded / unpadded 混用

症状：

```text
shape mismatch；
attention backend assert；
spec decode 下 drafter metadata 错误。
```

检查：

```text
model_state.prepare_attn() 是否只在 FULL 下用 num_reqs_after_padding / num_tokens_after_padding；
UBatchRunner 里每个 ubatch 是否用 ubatch_idx 取到自己的 builder；
drafter 是否用自己的 cudagraph manager 单独 dispatch。
```

### 19.4 logits_indices 指向 padding token

症状：

```text
采样出无效 token；
logprobs shape 对不上；
ModelRunnerOutput 多出请求或 token。
```

检查：

```text
prepare_inputs() 生成 logits_indices 时是否只基于真实 scheduled tokens；
num_reqs_after_padding 是否被误用进 cu_num_logits。
```

### 19.5 DP rank padding 不一致

症状：

```text
DP / MoE 场景 hang；
collective mismatch；
某些 rank graph replay，某些 rank eager。
```

检查：

```text
sync_cudagraph_and_dp_padding() 是否统一了 mode（min）和 token 数（max）；
DPSyncState.num_tokens_across_dp 是否传入 ForwardContext / forward context 的 DPMetadata；
ubatch 分支是否所有 rank 都同意拆（allow_ubatching 全 1）。
```

---

## 20. 几个典型场景

### 20.1 普通 decode，batch size 命中 capture size

```text
num_reqs = 16
num_tokens = 16
decode_cudagraph_capture_request_sizes 含 16
uniform_token_count = 1
```

结果：

```text
BatchExecutionDescriptor.num_tokens = 16
num_reqs_after_padding = 16
num_paddings = 0
runtime_mode = FULL
```

这是最理想的 graph replay 场景。

### 20.2 普通 decode，batch size 不命中但可 padding

```text
num_reqs = 13
num_tokens = 13
decode graph 的 request 数网格 = [1, 2, 4, 8, 16]
```

结果：

```text
BatchExecutionDescriptor.num_tokens = 16
BatchExecutionDescriptor.num_reqs = 16
num_paddings = 3
slot_mapping[13:16] = PAD_SLOT_ID
block_table 行 13..15 = 0
seq_lens[13:16] = 0
```

输出仍然只包含 13 个真实请求。

### 20.3 mixed prefill-decode

```text
num_tokens = 96
num_reqs = 12
uniform_token_count = None
```

可能结果：

```text
FULL decode descriptor 不匹配（uniform_token_count 对不上）；
token-keyed 的 prefill / mixed descriptor 命中 → runtime_mode 可能是 PIECEWISE 或 FULL；
PIECEWISE 下 attention metadata 按真实 shape；
compiled 子图按 padded token size replay。
```

### 20.4 超出 capture 范围

```text
num_tokens = 4096
prefill_cudagraph_capture_token_sizes 最大 = 1024
```

结果：

```text
dispatch 找不到 desc.num_tokens >= 4096 的候选
→ runtime_mode = NONE
→ BatchExecutionDescriptor.num_tokens = 4096
按真实 shape 执行，不为了 graph padding。
```

这是正常 fallback。

### 20.5 DP + MoE

```text
rank0 num_tokens=17
rank1 num_tokens=24
rank2 num_tokens=3
```

DP 协调后：

```text
synced_num_reqs = max(num_reqs)
synced_cg_mode  = min(cg_mode)
synced_desc = dispatch(synced_num_reqs, 24, ...)
所有 rank 用同一个 padded token 数；
若任一 rank NONE → 全体 eager，各自按真实 batch 执行（DPSyncState.eager=True）。
```

目的：

```text
保证 MoE / DP communication shape 和 graph mode 一致。
```

### 20.6 spec decode

```text
decode_query_len = 1 + num_spec_tokens_for_verification（+ model_state 的额外采样 token）
num_reqs = 8
num_tokens = num_reqs * decode_query_len
uniform_token_count = decode_query_len
```

capture 侧对应的图是 `num_reqs * q` token 的 decode graph，`q` 来自 `get_decode_cudagraph_query_lens()`；decode 图宽度同时受 `max_decode_cudagraph_capture_tokens` 限制，超出预算的 request 数不会 capture。

---

## 21. 和 attention metadata 文档的关系

本篇关注 padding 的总原则和对象流。

更细的 attention backend 细节见：

```text
06_attention_metadata_capture.md
```

那里会展开：

```text
- CommonAttentionMetadata 字段；
- build_for_cudagraph_capture() / build_metadata_for_cudagraph_capture()；
- FlashAttention / TritonAttention / FlashInfer / MLA 的特殊处理；
- scheduler_metadata / wrapper / plan / workspace 的 shape 稳定性；
- FULL 与 PIECEWISE capture 时 for_capture 的差异。
```

---

## 22. 最小伪代码

### 22.1 dispatch 和 padding

```text
num_tokens_unpadded = scheduler_output.total_num_scheduled_tokens
num_reqs = len(scheduler_output.num_scheduled_tokens)

batch_req_state, uniform_tok_count = gather_batch_req_state(scheduler_output, dummy_run)
num_tokens_unpadded = batch_req_state.num_tokens
max_query_len = None if not batch_req_state.decode_graph_eligible else ...

batch_desc, dp_sync_state = dispatch_cg_and_sync_dp(
    cudagraph_manager,
    num_reqs,
    num_tokens_unpadded,
    uniform_tok_count,
    dp_size,
    dp_rank,
    max_query_len=max_query_len,
    need_eager=is_profile or skip_compiled,
    num_active_loras=num_active_loras,
    parallel_config=parallel_config,
    allow_ubatching=(ubatch_runner is not None),
    uniform_decode=(uniform_tok_count == decode_query_len),
    allow_skip_drafts=scheduler_output.skip_drafts,
)

num_tokens_padded = batch_desc.num_tokens
num_reqs_padded = batch_desc.num_reqs or num_reqs
cg_mode = batch_desc.cg_mode
```

### 22.2 slot mapping / block table

```text
input_batch = prepare_inputs(scheduler_output, batch_req_state, batch_desc, num_active_loras)
# num_tokens_after_padding / num_reqs_after_padding 已在 InputBatch 里

block_tables, slot_mappings = prepare_attn(input_batch)
# gather_block_tables(..., num_reqs_padded=num_reqs_after_padding)
# compute_slot_mappings(..., num_tokens_padded=num_tokens_after_padding)
# 尾部 slot 由 kernel 填 PAD_SLOT_ID，尾部 block 行由 kernel 写 0
```

### 22.3 attention metadata

```text
attn_metadata = model_state.prepare_attn(
    input_batch,
    batch_desc.cg_mode,
    block_tables,
    slot_mappings,
    attn_groups,
    kv_cache_config,
    for_capture=dummy_run and batch_desc.cg_mode == CUDAGraphMode.FULL,
)
# FULL：num_reqs/num_tokens 取 after_padding；其余取真实值
```

### 22.4 forward 和 output

```text
if batch_desc.cg_mode == FULL:
    model_output = cudagraph_manager.run_fullgraph(batch_desc)
else:
    with set_forward_context(attn_metadata, vllm_config,
                             num_tokens=input_batch.num_tokens_after_padding,
                             cudagraph_runtime_mode=batch_desc.cg_mode,
                             batch_descriptor=BatchDescriptor(num_tokens=..., num_active_loras=...),
                             slot_mapping=slot_mappings_by_layer,
                             is_padding=input_batch.is_padding):
        model_output = (cudagraph_manager.run_pw_graph(self.model, model_inputs)
                        if batch_desc.cg_mode == PIECEWISE
                        else self.model(**model_inputs))

sample_hidden_states = hidden_states[input_batch.logits_indices]  # only real positions
logits = model_state.compute_sample_logits(sample_hidden_states)
sampler_output = sample(logits)                                   # only real requests
```

---

## 23. 一句话总结

动态 batch padding 的核心不是“随便补几个 token”，而是：

```text
用 BatchExecutionDescriptor 把真实 batch 映射到已 capture 的固定 shape，
再让 input buffer、slot_mapping、block_table、attention metadata、ubatch slices 与这个 fixed shape 对齐，
同时通过 -1 slot、null block、真实 logits_indices 和 output slicing 保证 padding 不改变语义。
```

最小心智模型：

```text
真实 batch 决定语义，padded batch 决定 graph shape；
所有 padding 位置都必须对 KV、attention、logits、output 安全不可见。
```
