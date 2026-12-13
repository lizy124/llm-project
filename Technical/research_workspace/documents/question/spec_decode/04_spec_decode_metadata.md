# 04. spec decode 的 draft / target / bonus 位置如何描述？

源码位置：

- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/input_batch.py`
- `vllm/v1/worker/gpu/spec_decode/rejection_sampler.py`
- `vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py`
- `vllm/v1/worker/gpu/spec_decode/draft_logits.py`
- `vllm/v1/worker/gpu/sample/sampler.py`
- `vllm/v1/core/sched/output.py`

本问题关注：`SchedulerOutput.scheduled_spec_decode_tokens` 进入 `GPUModelRunner.prepare_inputs()` 后，如何变成一个可执行的 logits 行布局；这个布局如何描述 target verification 行、bonus 行、draft token ids；这些信息如何被 `RejectionSampler`、logprobs、speculator 和部分 attention backend 消费。

---

## 1. 一句话回答

spec decode 的“行号说明书”不是独立 dataclass，而是落在 `InputBatch` 上的一组张量：

```text
cu_num_logits / cu_num_logits_np
logits_indices
expanded_idx_mapping / expanded_local_pos
num_draft_tokens / num_draft_tokens_per_req
```

它把 Scheduler 侧的：

```text
每个请求本轮要验证几个 draft tokens
```

翻译成 Worker / sampler 可执行的：

```text
1. target model 哪些 logits row 用来验证 draft tokens；
2. 哪个 logits row 用来采 bonus token；
3. flattened draft tokens 如何和 target logits 对齐；
4. 每个请求本轮最多会返回几个 sampled tokens。
```

如果只记一句话：

```text
这不是“请求状态”，而是“本轮 spec decode 的 logits 行号布局”，保存在 InputBatch 上，随 execute_model 传给 sample_tokens。
```

---

## 2. 它解决什么问题

普通 decode 中，每个请求只需要一个 logits row：

```text
请求 i：
  取最后一个 query token 的 hidden state
  → 算 1 行 logits
  → sample 1 个 token
```

spec decode 中，每个请求可能有 K 个 draft tokens：

```text
请求 i：
  target model 需要验证 K 个 draft token
  如果 K 个都接受，还要再采 1 个 bonus token
```

所以每个请求最多需要：

```text
K 个 target verification logits row
+ num_bonus_tokens 个 bonus logits row
```

`num_bonus_tokens` 取自 `ModelState.num_new_sampled_tokens_per_step`（普通生成模型为 1）。

这套布局就是把这些 row 的位置展开并记录下来，供 sampler / rejection sampler / logprobs 使用。

---

## 3. 核心对象关系

```text
SchedulerOutput.scheduled_spec_decode_tokens
  → GPUModelRunner.gather_batch_req_state()
      → BatchReqState.num_draft_tokens_np
  → GPUModelRunner.prepare_inputs()
      → num_draft_tokens_per_req / num_draft_tokens
      → cu_num_logits / cu_num_logits_np
      → combine_sampled_and_draft_tokens() → logits_indices
      → expand_idx_mapping() → expanded_idx_mapping / expanded_local_pos
      → InputBatch
  → GPUModelRunner.sample()
      → hidden_states[input_batch.logits_indices]
      → model_state.compute_sample_logits(sample_hidden_states)
      → RejectionSampler(logits, input_batch, draft_logits)
```

其中最关键的是：

```text
logits_indices：
  决定 compute_sample_logits 输入哪些 hidden states。

expanded_local_pos：
  在同一请求的 logits block 内给每一行编号，
  编号 0 是上下文行，1..K 是 draft token 行，最后一行是 bonus 行。
```

---

## 4. 布局的字段定义

定义位置：`vllm/v1/worker/gpu/input_batch.py` 中的 `InputBatch` dataclass。

```python
    # [total_num_logits]
    logits_indices: torch.Tensor
    # [num_reqs + 1]
    cu_num_logits: torch.Tensor
    cu_num_logits_np: np.ndarray
```

```python
    # Identical to idx_mapping except for spec decoding.
    expanded_idx_mapping: torch.Tensor
    # [total_num_logits] position within request for each logit
    expanded_local_pos: torch.Tensor
```

```python
    # Sum of draft tokens scheduled across requests.
    num_draft_tokens: int
    # [num_reqs] number of draft tokens scheduled for each request, if any.
    num_draft_tokens_per_req: np.ndarray | None
```

字段含义：

| 字段 | 形状 | 含义 |
|---|---:|---|
| `logits_indices` | `[total_num_logits]` | 从 full hidden states 中取哪些行去算 logits |
| `cu_num_logits` | `[num_reqs + 1]` | 每个请求 logits 行区间的 inclusive 边界，`[0] = 0` |
| `cu_num_logits_np` | `[num_reqs + 1]` | 上面张量的 CPU 版本，chunk 切分和 logprobs 用 |
| `expanded_idx_mapping` | `[total_num_logits]` | 每个 logits 行属于哪个 request state 槽位 |
| `expanded_local_pos` | `[total_num_logits]` | 每个 logits 行在所属请求 block 内的局部编号 |
| `num_draft_tokens` | `int` | 本轮 batch 内 draft token 总数 |
| `num_draft_tokens_per_req` | `[num_reqs]` | 每个请求本轮有几个 draft tokens |

`total_num_logits` 的计算在 `prepare_inputs()` 中：

```python
total_num_logits = num_reqs * num_bonus_tokens + total_num_draft_tokens
```

其中 `num_bonus_tokens = self.model_state.num_new_sampled_tokens_per_step`，
`total_num_draft_tokens = int(num_draft_tokens_per_req.sum())`。

---

## 5. 字段之间的层次关系

可以把这些字段分成三层。

### 5.1 请求级长度信息

```text
num_draft_tokens
num_draft_tokens_per_req
cu_num_logits / cu_num_logits_np
```

它们回答：

```text
每个请求有几个 draft token？
flatten 后每个请求的 logits 区间在哪里？
```

### 5.2 logits 行号信息

```text
logits_indices
expanded_idx_mapping
expanded_local_pos
```

它们回答：

```text
从 hidden_states 里取哪些行算 logits？
算出来的 logits 中，每行属于哪个请求、在请求内是第几行？
```

### 5.3 draft token 本体

```text
req_states.draft_tokens  →  input_ids（由 combine_sampled_and_draft_tokens 写入）
```

它回答：

```text
target logits 要验证的 token id 是什么？
```

注意：draft token id 存在 worker 侧的 `RequestState.draft_tokens` 里，
`SchedulerOutput.scheduled_spec_decode_tokens` 的 list 值在 GPU worker 中只用来数长度。

---

## 6. 布局在哪里构造

构造入口在 `GPUModelRunner.prepare_inputs()`。

当本轮没有任何 draft token，且每步只采 1 个 token（最常见）：

```python
draft_tokens = scheduler_output.scheduled_spec_decode_tokens
num_draft_tokens_per_req = None
if not draft_tokens and self.model_state.num_new_sampled_tokens_per_step == 1:
    # No draft token scheduled (common case).
    total_num_draft_tokens = 0
    total_num_logits = num_reqs
    cu_num_logits_np = np.arange(num_reqs + 1, dtype=np.int32)
    cu_num_logits = torch.arange(
        num_reqs + 1, device=self.device, dtype=torch.int32
    )
    expanded_idx_mapping = idx_mapping
    expanded_local_pos = torch.zeros(
        num_reqs, dtype=torch.int32, device=self.device
    )
```

当本轮有 scheduled draft tokens（或者 bonus 数不为 1）：

```python
num_draft_tokens_per_req = batch_req_state.num_draft_tokens_np
if num_draft_tokens_per_req is None:
    num_draft_tokens_per_req = np.zeros(num_reqs, dtype=np.int32)
num_bonus_tokens = self.model_state.num_new_sampled_tokens_per_step
total_num_draft_tokens = int(num_draft_tokens_per_req.sum())
total_num_logits = num_reqs * num_bonus_tokens + total_num_draft_tokens
num_logits = num_draft_tokens_per_req + num_bonus_tokens
cu_num_logits_np = np.empty(num_reqs + 1, dtype=np.int32)
cu_num_logits_np[0] = 0
np.cumsum(num_logits, out=cu_num_logits_np[1:])
cu_num_logits = async_tensor_h2d(cu_num_logits_np, device=self.device)
```

也就是说：

```text
SchedulerOutput.scheduled_spec_decode_tokens
  只给 req_id -> draft token list。

gather_batch_req_state()
  把它转换成按 batch 顺序排列的 num_draft_tokens_np。

prepare_inputs()
  再把长度信息转换成 logits 行布局。
```

---

## 7. prepare_inputs() 之前已经准备好的基础布局

### 7.1 batch 顺序由 sort_batch_req_ids 决定

`gather_batch_req_state()` 先给 batch 排序：

```python
def sort_batch_req_ids(
    num_tokens_per_req: dict[str, int],
    draft_tokens: dict[str, list[int]],
    decode_query_len: int,
) -> list[str]:
    # Order verification/decode -> short_extend -> prefill;
    # split_decodes_and_prefills relies on decode-like requests leading.
    key = lambda r: (
        not draft_tokens.get(r),
        (num := num_tokens_per_req[r]) != decode_query_len,
        num,
    )
    return sorted(num_tokens_per_req, key=key)
```

含义：

```text
有 draft 的请求排最前；
其次是 query 长度等于 decode_query_len 的请求；
最后是普通 prefill / 短请求。
```

后面所有 `[num_reqs]` 数组都按这个顺序排列，`idx_mapping` 把 batch 行映射回 request state 槽位。

### 7.2 num_draft_tokens_np 来自 SchedulerOutput

```python
num_draft_tokens_np = None
if draft_tokens:
    num_drafts_iter = (len(draft_tokens.get(req_id, ())) for req_id in req_ids)
    num_draft_tokens_np = np.fromiter(
        num_drafts_iter, dtype=np.int32, count=num_reqs
    )
```

位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.gather_batch_req_state`。

### 7.3 query_start_loc

```python
query_start_loc_np = np.empty(self.max_num_reqs + 1, dtype=np.int32)
query_start_loc_np[0] = 0
np.cumsum(num_scheduled_tokens_np, out=query_start_loc_np[1 : num_reqs + 1])
query_start_loc_np[num_reqs + 1 :] = num_tokens
```

`query_start_loc_np[i+1]` 是请求 i 在 flattened query tokens 中的结束位置，
也正是 logits 行区间的右边界。

### 7.4 prefill / decode 形态判断

`prepare_inputs()` 对 spec 布局有一个硬约束：

```python
# combine_sampled_and_draft_tokens places a request's logits rows
# at [query_end - num_logits, query_end). Fewer query rows than
# that would silently select the preceding request's hidden states.
assert (num_scheduled_tokens_np >= num_logits).all()
```

也就是说，一个请求本轮至少要被调度 `draft_len + num_bonus_tokens` 个 token，
否则它的 logits 行会越界到前一个请求的 hidden states。

---

## 8. prepare_inputs() 的输入输出

入口：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.prepare_inputs`。

```python
def prepare_inputs(
    self,
    scheduler_output: SchedulerOutput,
    batch_req_state: "BatchReqState",
    batch_desc: BatchExecutionDescriptor,
    num_active_loras: int,
) -> InputBatch:
```

输入：

```text
scheduler_output：
  ScheduledSpec 的原始信息（req_id -> draft token list）。

batch_req_state：
  gather_batch_req_state() 整理好的 CPU 侧 batch 状态：
  req_ids / num_scheduled_tokens / num_draft_tokens_np / idx_mapping_np ...

batch_desc：
  cudagraph / padding 决策结果，给出 num_tokens 和 num_reqs 的 padded 值。
```

输出是一个完整的 `InputBatch`，其中 spec 相关字段：

```text
num_draft_tokens
num_draft_tokens_per_req
cu_num_logits / cu_num_logits_np
logits_indices
expanded_idx_mapping / expanded_local_pos
```

---

## 9. 为什么每个请求是 draft_len + num_bonus_tokens 行

第一步：

```python
num_logits = num_draft_tokens_per_req + num_bonus_tokens
```

如果：

```text
num_draft_tokens_per_req = [3, 0, 2]
num_bonus_tokens = 1
```

那么：

```text
num_logits = [4, 1, 3]
```

原因：

```text
每个请求除了验证 draft tokens，还需要 bonus logits row。
```

即使某个请求没有 draft tokens，也仍然需要普通 sampling row。

---

## 10. cu_num_logits 如何计算

`cu_num_logits` 表示：

```text
每个请求占用 logits tensor 的哪一段。
```

```python
cu_num_logits_np = np.empty(num_reqs + 1, dtype=np.int32)
cu_num_logits_np[0] = 0
np.cumsum(num_logits, out=cu_num_logits_np[1:])
cu_num_logits = async_tensor_h2d(cu_num_logits_np, device=self.device)
```

例子：

```text
num_logits = [4, 1, 3]
cu_num_logits = [0, 4, 5, 8]
```

它和普通 decode 的差别：

```text
普通 decode：
  cu_num_logits = np.arange(num_reqs + 1)
  每请求 1 行。

spec decode：
  cu_num_logits 的步长是 draft_len + num_bonus_tokens。
```

`cu_num_logits` 是 kernel 侧的分段边界：`_rejection_kernel` 用
`start_idx = cu_num_logits[req]`、`end_idx = cu_num_logits[req + 1]`，
并用 `num_draft_tokens = end_idx - start_idx - 1` 推出该请求的 draft 数。

---

## 11. logits_indices 如何计算

`logits_indices` 表示：

```text
从本轮 full hidden_states 中取哪些 token positions 来算 logits。
```

它由 Triton kernel 生成，入口是 `input_batch.py` 中的 `combine_sampled_and_draft_tokens`：

```python
def combine_sampled_and_draft_tokens(
    input_ids: torch.Tensor,
    idx_mapping: torch.Tensor,
    last_sampled_tokens: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    prefill_len: torch.Tensor,
    draft_tokens: torch.Tensor,
    cu_num_logits: torch.Tensor,
    num_logits: int,
    num_new_sampled_tokens: int = 1,  # excl accepted draft tokens, a.k.a bonus tokens
) -> torch.Tensor:
```

kernel 中每个请求做三件事：

```python
    cu_num_logits_start = tl.load(cu_num_logits_ptr + batch_idx)
    cu_num_logits_end = tl.load(cu_num_logits_ptr + batch_idx + 1)
    num_logits = cu_num_logits_end - cu_num_logits_start
    num_draft_tokens = num_logits - NUM_NEW_SAMPLED_TOKENS

    query_end = tl.load(query_start_loc_ptr + batch_idx + 1)
    logits_start = query_end - num_logits
    tl.store(
        logits_indices_ptr + cu_num_logits_start + block,
        logits_start + block,
        mask=block < num_logits,
    )
```

含义：

```text
每个请求的 logits 行 = 本轮 scheduled tokens 的最后 num_logits 行；
即 [query_end - num_logits, query_end)。
```

同一个 kernel 还顺手把本轮要验证的 token 写进 `input_ids`：

```python
    # Write the last sampled token ID to input_ids.
    last_token_id = tl.load(last_sampled_tokens_ptr + req_state_idx)
    tl.store(input_ids_ptr + logits_start, last_token_id)

    # Write the draft tokens (if any) to input_ids.
    tl.store(
        input_ids_ptr + query_end - num_draft_tokens + block,
        draft_tokens,
        mask=mask,
    )
```

所以：

```text
input_ids[logits_start]                 = 上一轮 sample 出的 token（上下文行）
input_ids[query_end - draft .. query_end) = 本轮 draft tokens
```

---

## 12. 为什么 logits 行包含 bonus 行

对每个请求，logits 行包含：

```text
[draft verification positions..., bonus position]
```

例如第一个请求 draft_len=3、bonus=1：

```text
logits_indices for req0 = [0, 1, 2, 3]
```

其中：

```text
0,1,2：用于验证 3 个 draft tokens
3：用于 all accepted 时采 bonus token
```

所以 `logits_indices` 的长度是：

```text
sum(num_draft_tokens + num_bonus_tokens)
= total_draft_tokens + batch_size * num_bonus_tokens
```

---

## 13. target 行和 bonus 行如何区分

同一请求 block 内的行用 `expanded_local_pos` 编号：

```text
local pos 0            ：上下文行，验证第 1 个 draft token
local pos 1 .. K-1     ：验证第 2 .. K 个 draft token
local pos K            ：bonus 行
```

`expanded_local_pos` 由 `expand_idx_mapping()` 生成：

```python
def expand_idx_mapping(
    idx_mapping: torch.Tensor,
    total_num_logits: int,
    cu_num_logits: torch.Tensor,
    max_expand_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_reqs = idx_mapping.shape[0]
    expanded_idx_mapping = idx_mapping.new_empty(total_num_logits)
    expanded_local_pos = torch.empty(
        total_num_logits, dtype=torch.int32, device=idx_mapping.device
    )
    _expand_idx_mapping_kernel[(num_reqs,)](
        idx_mapping,
        expanded_idx_mapping,
        expanded_local_pos,
        cu_num_logits,
        BLOCK_SIZE=triton.next_power_of_2(max_expand_len),
    )
    return expanded_idx_mapping, expanded_local_pos
```

kernel 每行写：

```python
    req_state_idx = tl.load(idx_mapping_ptr + req_idx)
    tl.store(expanded_idx_mapping_ptr + start_idx + block, req_state_idx, mask=mask)
    tl.store(expanded_local_pos_ptr + start_idx + block, block, mask=mask)
```

`max_expand_len` 传入的是 `self.decode_query_len`：

```python
self.decode_query_len = (
    self.vllm_config.num_spec_tokens_for_verification
    + self.model_state.num_new_sampled_tokens_per_step
)
```

rejection sampler 就是把 `expanded_local_pos` 当作“请求内步号”在使用：
kernel 里 `_is_bonus_logit` 通过下一行的 local pos 是否回到 0 判断当前行是否是某请求的最后一行。

---

## 14. draft token ids 如何进入 input_ids

`combine_sampled_and_draft_tokens()` 的 `draft_tokens` 参数来自：

```python
self.req_states.draft_tokens
```

也就是 worker 侧 `RequestState` 里的 `[max_num_reqs, num_speculative_steps]` 张量：

```python
        # Draft tokens.
        self.draft_tokens = torch.zeros(
            self.max_num_reqs,
            self.num_speculative_steps,
            dtype=torch.int64,
            device=device,
        )
```

它由上一轮 `sample_tokens()` 写入：

```python
            self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens
```

之后 rejection sampler 用同一个 token 序列推断“要验证哪个 token”：

```python
draft_sampled, pos = gather_draft_sampled(
    input_batch.input_ids,
    input_batch.positions,
    input_batch.logits_indices,
    input_batch.expanded_idx_mapping,
    input_batch.expanded_local_pos,
    self.sampler.req_states.prefill_len.gpu,
)
```

kernel 中真正比较的是“下一行”的 token：

```python
        logit_idx = start_idx + i
        draft_sampled = tl.load(draft_sampled_ptr + logit_idx + 1).to(tl.int64)
        # -1 is used for placeholder draft token ids that should be rejected.
        is_valid_draft = draft_sampled >= 0
```

也就是说：

```text
logits row 0 → 验证 local input row 1 的 token
logits row 1 → 验证 local input row 2 的 token
...
```

---

## 15. 一个完整索引例子

假设 3 个请求：

```text
num_scheduled_tokens        = [3, 1, 4]
num_draft_tokens_per_req    = [2, 0, 3]
num_bonus_tokens            = 1
```

先算每请求行数：

```text
num_logits = [3, 1, 4]
cu_num_logits = [0, 3, 4, 8]
total_num_logits = 3 + 1 + 4 = 8
```

`query_start_loc`（含 0）：

```text
[0, 3, 4, 8]
```

每个请求的 logits 行：

```text
req0: query_end=3, num_logits=3 → [0, 1, 2]
req1: query_end=4, num_logits=1 → [3]
req2: query_end=8, num_logits=4 → [4, 5, 6, 7]
```

合并后：

```text
logits_indices = [0, 1, 2, 3, 4, 5, 6, 7]
```

`expanded_local_pos`：

```text
[0,1,2, 0, 0,1,2,3]
```

`expanded_idx_mapping`：

```text
[idx(req0) x3, idx(req1) x1, idx(req2) x4]
```

角色划分：

```text
req0：行 0/1 验证 draft，行 2 采 bonus
req1：行 3 采 bonus（同时也是普通 decode 的采样行）
req2：行 4/5/6 验证 draft，行 7 采 bonus
```

input_ids 在 `combine_sampled_and_draft_tokens()` 中写成：

```text
req0 的 3 行：[last_sampled, d0, d1]
req1 的 1 行：[last_sampled]
req2 的 4 行：[last_sampled, d0, d1, d2]
```

---

## 16. 为什么无 draft 请求也有 bonus 行

在 mixed batch 中，有些请求可能没有 draft tokens。

例如：

```text
num_draft_tokens_per_req = [3, 0, 2]
```

第二个请求没有 draft，但仍然需要正常 decode 采样 1 个 token。

因此它的：

```text
num_logits = 0 + 1 = 1
```

这一行落在 `expanded_local_pos = 0`，在 rejection sampler 里就是 bonus 行。

对无 draft 请求来说：

```text
bonus token 其实就是普通 decode 的 sampled token。
```

这让 `RejectionSampler` 可以用同一套 `[draft verification + bonus]` 格式处理 mixed batch。

---

## 17. 布局如何影响 compute_logits

`execute_model()` 的 forward 结束后，`sample_tokens()` 调用 `sample()`：

```python
sample_hidden_states = hidden_states[input_batch.logits_indices]
logits = self.model_state.compute_sample_logits(sample_hidden_states)
```

位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.sample`。

这一步非常重要：

```text
full hidden_states：
  包含本轮所有 scheduled tokens 的 hidden states。

sample_hidden_states：
  只保留需要采样 / 验证的位置。

logits：
  shape = [total_num_logits, vocab_size]
```

所以 `InputBatch.logits_indices` 直接决定：

```text
compute_sample_logits 的行数和行顺序。
```

---

## 18. 布局如何进入 sample_tokens()

`execute_model()` 结束时把整个 `InputBatch` 暂存进 `ExecuteModelState`：

```python
        self.execute_model_state = ExecuteModelState(
            input_batch=input_batch,
            attn_metadata=attn_metadata,
            slot_mappings_by_layer=slot_mappings_by_layer,
            hidden_states=hidden_states,
            aux_hidden_states=aux_hidden_states,
            dp_sync_state=dp_sync_state,
            finished_req_ids=finished_req_ids,
            ec_connector_output=ec_connector_output,
            cudagraph_stats=cudagraph_stats,
            num_spec_tokens_to_schedule=(
                0 if skip_drafts else scheduler_output.num_spec_tokens_to_schedule
            ),
        )
```

随后 `sample_tokens()` 解包：

```python
        input_batch = self.execute_model_state.input_batch
        attn_metadata = self.execute_model_state.attn_metadata
        slot_mappings_by_layer = self.execute_model_state.slot_mappings_by_layer
        hidden_states = self.execute_model_state.hidden_states
        aux_hidden_states = self.execute_model_state.aux_hidden_states
        dp_sync_state = self.execute_model_state.dp_sync_state
        finished_req_ids = self.execute_model_state.finished_req_ids
        ec_connector_output = self.execute_model_state.ec_connector_output
        cudagraph_stats = self.execute_model_state.cudagraph_stats
        num_spec_tokens = self.execute_model_state.num_spec_tokens_to_schedule
        self.execute_model_state = None
```

因此：

```text
prepare_inputs() 生成的 logits 行布局
  → ExecuteModelState.input_batch
  → sample_tokens()
  → sample()
```

---

## 19. sample() 如何根据布局分流

入口：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.sample`。

如果没有 draft token，或者没有 rejection sampler：

```python
        elif input_batch.num_draft_tokens == 0 or self.rejection_sampler is None:
            assert self.sampler is not None
            sampler_output = self.sampler(logits, input_batch)
```

否则：

```python
        else:
            # Rejection sampling for spec decoding.
            assert self.rejection_sampler is not None
            assert self.speculator is not None
            sampler_output = self.rejection_sampler(
                logits,
                input_batch,
                # Draft logits are needed for probabilistic rejection sampling.
                self.speculator.draft_logits,
            )
```

所以：

```text
input_batch.num_draft_tokens == 0
  → 普通 Sampler

input_batch.num_draft_tokens > 0
  → RejectionSampler
```

注意分流看的是 batch 级 `num_draft_tokens`，
所以一个 mixed batch 里只要有一个请求有 draft，整批都走 rejection sampler，
无 draft 的请求按“只有 bonus 行”处理。

---

## 20. RejectionSampler 如何使用这套布局

入口：`vllm/v1/worker/gpu/spec_decode/rejection_sampler.py` 中的 `RejectionSampler.__call__`。

```python
    def __call__(
        self,
        logits: torch.Tensor,
        input_batch: InputBatch,
        draft_logits: DraftLogitsCache | None = None,
    ) -> SamplerOutput:
```

### 20.1 先按行布局收集 draft tokens

```python
        draft_sampled, pos = gather_draft_sampled(
            input_batch.input_ids,
            input_batch.positions,
            input_batch.logits_indices,
            input_batch.expanded_idx_mapping,
            input_batch.expanded_local_pos,
            self.sampler.req_states.prefill_len.gpu,
        )
```

`gather_draft_sampled()` 还负责把 prefill 区间里的占位 draft 标成 `-1`：

```python
    is_placeholder = (local_pos > 0) & (pos - local_pos < prefill_len)
    token_id = tl.where(is_placeholder, -1, token_id)
```

### 20.2 再按行布局切 chunk

```python
            lo = int(cu_num_logits_np[start])
            hi = int(cu_num_logits_np[end])
            chunk_cu_num_logits_np = cu_num_logits_np[start : end + 1] - lo
            chunk_cu_num_logits = input_batch.cu_num_logits[start : end + 1] - lo
```

chunk 边界完全由 `cu_num_logits` 决定，保证一个请求的 logits 行不会被拆开。

### 20.3 最后交给 rejection_sample

```python
        sampled, num_sampled = rejection_sample(
            processed_logits,
            draft_logits,
            draft_sampled,
            cu_num_logits,
            pos,
            idx_mapping,
            expanded_idx_mapping,
            expanded_local_pos,
            ...
        )
```

---

## 21. 输出如何表达 rejected / 未使用位置

`rejection_sample()` 的输出形状是：

```python
    sampled = draft_sampled.new_empty(
        num_reqs, num_speculative_steps + 1, dtype=torch.int64
    )
    num_sampled = sampled.new_empty(num_reqs, dtype=torch.int32)
```

含义：

```text
sampled[req, 0 : num_sampled[req]]：
  accepted prefix + recovered token 或 bonus token。

sampled[req, num_sampled[req] : ]：
  不参与输出，后续会被裁掉。
```

`num_sampled` 由接受长度推出，`num_rejected` 由 `get_num_sampled_and_rejected()` 计算：

```python
    logits_start = tl.load(cu_num_logits_ptr + batch_idx)
    logits_end = tl.load(cu_num_logits_ptr + batch_idx + 1)
    num_logits = logits_end - logits_start

    num_rejected = num_logits - num_sampled
```

也就是：

```text
num_rejected = draft_len + num_bonus_tokens - num_sampled
```

---

## 22. cu_num_logits 为什么是 [num_reqs + 1] 前缀和

`cu_num_logits` 比请求数多一个元素，首元素是 0：

```text
cu_num_logits[0] = 0
cu_num_logits[i+1] = cu_num_logits[i] + num_logits[i]
```

它同时充当三种用途：

```text
1. kernel 侧请求 i 的 logits 行区间：[cu_num_logits[i], cu_num_logits[i+1])；
2. 请求级参数展开到行级时的分段边界；
3. logprobs 收集时“每个请求生成了几个 token”的上界。
```

在 kernel 里常见写法：

```python
    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)
    num_draft_tokens = end_idx - start_idx - 1
```

---

## 23. expanded_idx_mapping / expanded_local_pos 的作用

这两个张量把“行级”信息映射回“请求级”信息。

`expanded_idx_mapping`：

```text
logits row → request state 槽位（不是 batch 行号）
```

rejection sampler 用它去读该请求的 temperature / seed / draft logits：

```python
    seed = tl.load(seed_ptr + req_state_idx)
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
```

`expanded_local_pos`：

```text
logits row → 请求内步号
```

用途：

```text
1. 判断是否 bonus 行（下一行 local pos 回到 0）；
2. 定位 draft logits 的 step 维度；
3. penalties / 模板等按“生成到第几个 token”展开的逻辑。
```

注意：没有 spec decode 时，`expanded_idx_mapping` 直接等于 `idx_mapping`，
`expanded_local_pos` 全 0。

---

## 24. draft token 与 target logits 的一一对应

`RejectionSampler` 的核心假设是：

```text
每个请求的 draft token 数 = 该请求 logits 行数 - num_bonus_tokens
```

在 `_rejection_kernel` 里：

```python
    num_draft_tokens = end_idx - start_idx - 1
    for i in range(num_draft_tokens):
        logit_idx = start_idx + i
        draft_sampled = tl.load(draft_sampled_ptr + logit_idx + 1).to(tl.int64)
```

也就是说：

```text
logits row (start + i) 验证 input row (start + i + 1) 的 draft token。
```

这就是整套布局最核心的不变量：**一个 draft token 恰好对应一个前一行 logits**。

---

## 25. 请求级参数如何展开到行级

spec decode 下 sampling 参数是请求级，但 logits 是行级。
`expanded_idx_mapping` 就是展开依据。`Sampler.apply_sampling_params()` 把它作为 `LogitsContext` 的一部分：

```python
        ctx = LogitsContext(
            expanded_idx_mapping=expanded_idx_mapping,
            idx_mapping=idx_mapping,
            idx_mapping_np=idx_mapping_np,
            expanded_local_pos=expanded_local_pos,
            input_ids=input_ids,
            pos=pos,
            seq_lens_upper_bound_np=seq_lens_upper_bound_np,
        )
```

之后依次叠加：

```python
        for processor in self.logits_processors:
            logits = processor.apply(logits, ctx)

        self.thinking_budget_state.apply(logits, ctx)
        self.sampling_states.apply_temperature(logits, expanded_idx_mapping, idx_mapping_np)
        self.sampling_states.apply_min_p(logits, expanded_idx_mapping, idx_mapping_np)
        return self.sampling_states.apply_top_k_top_p(logits, expanded_idx_mapping, idx_mapping_np)
```

普通 decode 时 `expanded_idx_mapping == idx_mapping`，所以同一套代码对两种模式都成立。

---

## 26. penalties / bad words 的上下文如何随 draft 行递进

penalties / bad words 的上下文取自 `input_ids` 和 `pos`：

```python
        pos = input_batch.positions[input_batch.logits_indices]
        input_ids = input_batch.input_ids[input_batch.logits_indices]
```

因为 `combine_sampled_and_draft_tokens()` 已经把 draft tokens 写进 `input_ids`，
同一请求第 i 行看到的 token 历史自然包含它前面那些 draft tokens：

```text
row 0 的上下文：原 output
row 1 的上下文：原 output + draft[0]
row 2 的上下文：原 output + draft[0] + draft[1]
```

所以 penalties / bad words 的上下文不是固定的，而是随 draft 位置递增。

---

## 27. 布局和 draft logits 的关系

`DraftLogitsCache` 保存上一轮 drafter 的 pre-temperature logits：

```python
class DraftLogitsCache:
    """Pre-temperature draft logits, cached by a draft step for the next
    verification.
    ...
        # [num_rows, num_steps, vocab_size]
        self.values = torch.full(
            (num_rows, num_steps, vocab_size), fill, dtype=dtype, device=device
        )
```

布局通过三件事对齐：

```text
1. row：由 row_mapping 把 request state 映射到本 rank 的 cache 行；
2. step：由 expanded_local_pos 推出（第 i 个 draft 用第 i 个 step）；
3. vocab：draft 词表可以小于 target 词表，kernel 用 draft_vocab_size 做 mask。
```

kernel 侧读取：

```python
        draft_logit = (
            tl.load(
                draft_logits_ptr
                + tl.maximum(
                    draft_logits_row(req_state_idx, draft_logits_row_mapping_ptr), 0
                )
                * draft_logits_stride_0
                + draft_step * draft_logits_stride_1
                + token,
                mask=mask & (token < draft_vocab_size),
                other=float("-inf"),
            ).to(tl.float32)
            / draft_temp
        )
```

注意注释：draft logits 存的是 pre-temperature 值，读出来后要除以 `draft_temp`。

如果 speculator 不提供 draft 概率（例如贪心 draft），`rejection_sample()` 收到 `draft_logits_cache=None`，
按 one-hot draft 处理：`draft_log_prob = 0.0`。

---

## 28. 布局和下一轮 drafter 的关系

`sample_tokens()` 里，speculator 的入参包含行级信息：

```python
                draft_tokens = self.speculator.propose(
                    input_batch,
                    attn_metadata,
                    slot_mappings_by_layer,
                    spec_hidden_states,
                    aux_hidden_states,
                    num_sampled,
                    num_rejected,
                    self.req_states.last_sampled_tokens,
                    self.req_states.next_prefill_tokens,
                    self.sampler.sampling_states.draft_temperature.gpu,
                    self.sampler.sampling_states.seeds.gpu,
                    num_speculative_tokens=num_spec_tokens,
                    dp_sync_state=dp_sync_state,
                    mm_inputs=mm_inputs,
                )
```

speculator 靠这些信息定位每个请求“本轮真正采到了哪个 token”：

```text
num_sampled[req]：该请求本轮输出长度
num_rejected[req]：该请求本轮被拒的 draft 数
last_sampled：该请求最后一个采样 token
```

产出的 draft tokens 再写回 request state：

```python
            self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens
```

于是下一轮 `prepare_inputs()` 可以直接把它们写进 `input_ids`。

---

## 29. 布局和 attention metadata 的关系

行布局本身不是 attention metadata，但其中一项会喂给部分 backend：
`num_draft_tokens_per_req`。

`MambaHybridModelState.prepare_attn()` 里：

```python
            num_decode_draft_tokens_np = np.full(num_reqs, -1, dtype=np.int32)
            num_draft_tokens_per_req = input_batch.num_draft_tokens_per_req
            if num_draft_tokens_per_req is None:
                num_draft_tokens_per_req = np.zeros(input_batch.num_reqs, np.int32)
            is_decode = (
                ~is_prefilling_np
                & (input_batch.num_scheduled_tokens > 0)
                & (input_batch.num_scheduled_tokens <= self.num_speculative_tokens + 1)
            )
            num_decode_draft_tokens_np[: input_batch.num_reqs] = np.where(
                is_decode, num_draft_tokens_per_req, -1
            )
            num_decode_draft_tokens_cpu = torch.from_numpy(num_decode_draft_tokens_np)
```

也就是说：

```text
sampler 看的：cu_num_logits / logits_indices / expanded_*
hybrid backend 看的：num_decode_draft_tokens_cpu + num_accepted_tokens
```

两者来自同一批 draft 数，但不是同一个对象。

---

## 30. 占位 draft：prefill 后的第一轮

`gather_draft_sampled()` 里有一段注释说明占位 draft 的来源：

```python
    # Drafts are only proposed after sampling past the prefill, so any draft
    # slots in a step starting within the prefill are placeholders (e.g. the
    # padded first step after a P/D remote KV load).
    is_placeholder = (local_pos > 0) & (pos - local_pos < prefill_len)
    token_id = tl.where(is_placeholder, -1, token_id)
```

对应的 scheduler 侧会把这些请求当作“prefill 但按 decode 跑”：

```python
            one_token_ext = (num_new_tokens == 1) & (num_computed_prefill_tokens_np > 0)
            prefill_runs_as_decode_np = is_prefilling_np & one_token_ext
```

kernel 侧把它们标成 `-1`，rejection sampler 看到 `draft_sampled < 0` 就一律拒绝，
从而不会接受一个从未被真正 propose 过的 draft。

---

## 31. dummy batch 的布局

`InputBatch.make_dummy()` 构造的 batch 没有 draft：

```python
        logits_indices = query_start_loc[1 : num_reqs + 1] - 1
        cu_num_logits = torch.arange(num_reqs + 1, device=device, dtype=torch.int32)
        cu_num_logits_np = np.arange(num_reqs + 1, dtype=np.int32)
```

同时：

```python
            num_draft_tokens=0,
            num_draft_tokens_per_req=None,
```

因此 cudagraph capture / profile 走的是“每请求 1 行”的普通布局。
真实 batch 走 spec 布局时，由 `decode_query_len` 预留这些行。

---

## 32. 和普通 decode 布局的区别

普通 decode：

```text
logits_indices = query_start_loc[1:] - 1
cu_num_logits = arange(num_reqs + 1)
expanded_local_pos = zeros(num_reqs)
```

含义：

```text
每个请求只取本轮最后一个 scheduled token 的 hidden state。
```

spec decode：

```text
logits_indices = 每个请求最后 draft_len + num_bonus_tokens 个位置
cu_num_logits 的步长 = draft_len + num_bonus_tokens
expanded_local_pos = 0..draft_len
```

含义：

```text
每个请求取最后 draft_len + num_bonus_tokens 个 hidden states：
  draft_len 个用于 target verification；
  num_bonus_tokens 个用于 bonus sampling。
```

所以 spec decode 下：

```text
logits rows 不再是 “batch_size 行”；
而是 “total_draft_tokens + batch_size * num_bonus_tokens 行”。
```

---

## 33. 为什么行号不是 full hidden_states 的行号

这是一个容易混淆点。

`logits_indices` 是相对于：

```text
full hidden_states
```

的行号。

而 `expanded_local_pos` 是相对于：

```text
该请求在本轮 logits 中的 block
```

的局部编号，不是 hidden states 行号，也不是 token position。

关系是：

```text
full hidden states row
  --logits_indices-->
compute_sample_logits input row
  --cu_num_logits + expanded_local_pos-->
RejectionSampler 使用的 (请求, 步号)
```

`logits_indices` 的值本身等于该 token 在 flattened query tokens 中的位置，
因为 logits 行和 hidden states 行是一一对应的。

---

## 34. 为什么用“下一行”的 input id 做 draft token

对于语言模型，位置 `p` 的 logits 预测的是位置 `p + 1` 的 token。

所以验证 draft token 时：

```text
logits row for position p
  对应 draft token at position p + 1（请求内下一行）
```

代码：

```python
        logit_idx = start_idx + i
        draft_sampled = tl.load(draft_sampled_ptr + logit_idx + 1).to(tl.int64)
```

这也是为什么每个请求需要 `draft_len + num_bonus_tokens` 个 logits 行：

```text
K 个 draft token 的验证，需要 K 个 target logits；
最后一个 row 不验证 draft，专门作为 bonus row。
```

---

## 35. 为什么请求没有 draft 也能走 rejection sampler

当 batch 中至少一个请求有 draft tokens，`sample()` 就走 `RejectionSampler`。

这时所有请求都会进入这套布局的 batch 维度。

对没有 draft 的请求：

```text
num_draft_tokens_per_req[i] = 0
num_logits[i] = num_bonus_tokens
kernel 里的 num_draft_tokens = 0，不进入验证循环
```

它最后等价于：

```text
普通采样 1 个 token。
```

---

## 36. chunked prefill 与 num_decode_draft_tokens_cpu

在 `MambaHybridModelState.prepare_attn()` 里，只有“看起来像 decode”的请求才写入 draft 数：

```python
            num_decode_draft_tokens_np = np.full(num_reqs, -1, dtype=np.int32)
            ...
            # Test request state, not num_scheduled_tokens == draft_count+1:
            # adaptive rewrites num_scheduled_tokens to an even split, so that
            # equality rarely holds and would demote every verify row to decode.
            is_decode = (
                ~is_prefilling_np
                & (input_batch.num_scheduled_tokens > 0)
                & (input_batch.num_scheduled_tokens <= self.num_speculative_tokens + 1)
            )
```

也就是说：

```text
num_draft_tokens_per_req：
  sampler 布局用的 draft 数。

num_decode_draft_tokens_cpu：
  hybrid backend 用的 draft 数，chunked prefill 行写 -1 屏蔽。
```

GDN 用 `num_decode_draft_tokens_cpu >= 0` 选 spec decode 行：

```python
        if not self.use_spec_decode or num_decode_draft_tokens_cpu is None:
            ...
        spec_sequence_masks_cpu = num_decode_draft_tokens_cpu >= 0
```

---

## 37. logprobs 如何依赖布局

`RejectionSampler._get_logprobs_tensors()` 先把行级 sampled 结果压平：

```python
        flat_sampled = torch.zeros(
            num_logits, dtype=sampled.dtype, device=sampled.device
        )
        _flatten_sampled_kernel[(num_reqs,)](
            flat_sampled,
            sampled,
            sampled.stride(0),
            num_sampled,
            cu_num_logits,
            num_warps=1,
        )
```

然后判断是否需要按请求边界切分：

```python
        expanded_logits = num_logits != num_reqs
        cu_num_generated_tokens: list[int] | torch.Tensor | None = None
        if expanded_logits:
            if self.enable_adaptive_verification:
                # Adaptive verification keeps the true per-request boundaries
                # on device only; cu_num_logits_np holds the pre-compacted layout.
                cu_num_generated_tokens = cu_num_logits.clone()
            else:
                cu_num_generated_tokens = cu_num_logits_np.tolist()
        return compute_topk_scores(
            logits,
            num_logprobs,
            flat_sampled,
            cu_num_generated_tokens,
            ...
        )
```

也就是说：

```text
logprobs 的分段边界就是 cu_num_logits；
一个请求生成了几个 token 由 num_sampled 决定。
```

---

## 38. 布局的关键不变量

这套布局必须满足这些关系：

```text
len(num_draft_tokens_per_req) == num_reqs
cu_num_logits.shape[0] == num_reqs + 1
cu_num_logits[0] == 0
cu_num_logits[-1] == total_num_logits
logits_indices.shape[0] == total_num_logits
expanded_idx_mapping.shape[0] == total_num_logits
expanded_local_pos.shape[0] == total_num_logits
num_draft_tokens == sum(num_draft_tokens_per_req)
```

并且：

```text
logits.shape[0] == total_num_logits
sampled.shape == [num_reqs, num_speculative_steps + 1]
num_sampled[i] <= num_logits[i]
```

这些不变量一旦错位，后果通常是：

```text
验证错 token；
bonus token 取错行；
logprobs 对不上输出；
rejection sampler 接受 / 拒绝结果错误。
```

---

## 39. 容易混淆的点

### 39.1 `logits_indices` 是 logits 行号吗？

既是 hidden states 行号，也是它自己的行选择依据。

```text
logits_indices：
  从 full hidden_states 取 rows，行值就是 flattened query token 位置。

expanded_local_pos：
  在取出来的这批 rows 中，每行在所属请求 block 内的编号。
```

### 39.2 `expanded_local_pos == 0` 是 bonus 行吗？

不是。

```text
local pos 0：上下文行，验证第 1 个 draft
local pos draft_len：bonus 行
```

`_is_bonus_logit` 判断的是“本请求 block 的最后一行”，实现上通过下一行 local pos 回到 0 来识别。

### 39.3 `scheduled_spec_decode_tokens` 里的 token id 会被 worker 用吗？

不用于写 `input_ids`。

```text
worker 只取它的长度（len）来布置 logits 行；
真正的 token id 来自 RequestState.draft_tokens。
```

### 39.4 `num_draft_tokens == 0` 的请求会消失吗？

不会。

它没有 target verification 行，但仍有一个 bonus / normal sampling 行。

### 39.5 这套布局会修改 request 状态吗？

不会。

它只描述本轮 logits 布局。真正修改 GPU 侧 request state 的是 `post_update()`
（`vllm/v1/worker/gpu/input_batch.py`），Scheduler 侧状态由 `Scheduler.update_from_output()` 更新。

### 39.6 这套布局是 attention metadata 吗？

不是。

它主要给 sampler / logits / speculator 使用。attention backend 用的是各自的 metadata builder，
只在 Mamba / GDN 等 backend 中额外用到 draft 数和 accepted 数。

---

## 40. 总结

这套布局的核心职责是把：

```text
每个请求的 scheduled draft token 数
```

转换成：

```text
flatten logits 行布局
```

完整链路可以记为：

```text
SchedulerOutput.scheduled_spec_decode_tokens
  → gather_batch_req_state()
  → BatchReqState.num_draft_tokens_np
  → prepare_inputs()
      → num_logits = drafts + num_bonus_tokens
      → cu_num_logits
      → combine_sampled_and_draft_tokens() → logits_indices
      → expand_idx_mapping() → expanded_idx_mapping / expanded_local_pos
  → hidden_states[logits_indices]
  → model_state.compute_sample_logits()
  → RejectionSampler
      → target 行验证 draft
      → bonus 行采 bonus
      → 输出 accepted / recovered / bonus tokens
```

如果只记一句话：

```text
把“每个请求几个 draft token”翻译成“哪些 hidden rows 算 logits、每行属于哪个请求的第几步、哪一行采 bonus”。
```
