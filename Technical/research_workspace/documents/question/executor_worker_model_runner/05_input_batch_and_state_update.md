# 05. Worker / ModelRunner 如何维护 batch 和请求状态？

源码位置：

- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/states.py`
- `vllm/v1/worker/gpu/input_batch.py`
- `vllm/v1/worker/gpu/block_table.py`
- `vllm/v1/worker/gpu/sample/sampler.py`
- `vllm/v1/worker/gpu/model_states/interface.py`
- `vllm/v1/core/sched/output.py`

本问题关注：`SchedulerOutput` 进入 Worker / ModelRunner 后，Worker 侧如何缓存请求状态、维护跨轮持久的 `RequestState`、按轮构造 `InputBatch`、增删请求、更新 token / block / sampling / LoRA / pooling / spec decode 状态，并为后续 `prepare_inputs()`、attention metadata 构造和模型 forward 提供稳定输入。

---

## 1. 一句话回答

Worker / ModelRunner 不是每轮都从头构造完整请求状态，而是维护一份 **Worker 侧持久请求状态 `RequestState`**，再每轮按调度结果构造一份 **只属于本轮执行的 `InputBatch`**。

核心结构是：

```text
GPUModelRunner.req_states：RequestState
  req_id -> 槽位索引（slot index）
  按槽位保存 all_token_ids / prompt_len / prefill_len / total_len /
  num_computed_tokens / last_sampled_tokens / draft_tokens 等持久状态。

InputBatch：
  本轮真正参与执行的 batch 描述。
  由 prepare_inputs() 每轮新建，包含 req_ids、idx_mapping、
  query_start_loc、seq_lens、input_ids、positions、logits_indices 等。
```

每轮执行前，`GPUModelRunner.execute_model()` 会用 `SchedulerOutput` 更新持久状态：

```text
1. 删除 finished / preempted 请求；
2. 释放 encoder cache；
3. 新增 / 重新加入请求（含 streaming 输入、抢占恢复）；
4. 更新 cached 请求的 num_computed_tokens / block ids；
5. zero 新分配 block / 执行 KV block CoW copy；
6. 把调度结果整理成 batch 顺序的数组（gather_batch_req_state）；
7. 构造本轮 InputBatch、block tables、attention metadata。
```

所以：

```text
Scheduler 决定本轮哪些请求执行；
ModelRunner 把这些决定同步到 RequestState，并生成一次性 InputBatch。
```

---

## 2. 核心对象关系

```text
SchedulerOutput
  → GPUModelRunner.execute_model()
      → finish_requests() / free_states()
      → add_requests() / update_requests()
          → self.req_states: RequestState
          → self.block_tables: BlockTables
          → self.model_state: ModelState
          → self.sampler: Sampler
      → gather_batch_req_state()
      → prepare_inputs() → self.input_buffers（InputBuffers）+ InputBatch
      → prepare_attn() / model_state.prepare_attn()
      → 模型 forward
      → sample_tokens() → postprocess_sampled()
```

可以把它分成三层：

```text
RequestState：
  跨轮持久的单请求状态，按固定槽位（slot index）存放。

InputBuffers：
  预分配的 GPU scratch 缓冲区（input_ids / positions / query_start_loc / seq_lens 等），
  每轮被 prepare_inputs() 覆盖写入。

InputBatch：
  本轮执行的只读描述，引用 InputBuffers 的切片，并携带 idx_mapping 等映射。
```

---

## 3. SchedulerOutput 提供哪些状态更新信息

`SchedulerOutput` 定义在 `vllm/v1/core/sched/output.py`。

关键字段：

```python
@dataclass
class SchedulerOutput:
    scheduled_new_reqs: list[NewRequestData]
    scheduled_cached_reqs: CachedRequestData
    num_scheduled_tokens: dict[str, int]
    total_num_scheduled_tokens: int
    scheduled_spec_decode_tokens: dict[str, list[int]]
    scheduled_encoder_inputs: dict[str, list[int]]
    finished_req_ids: set[str]
    free_encoder_mm_hashes: list[str]
    encoder_input_updates: dict[str, dict[int, ...]]
    preempted_req_ids: set[str] | None = None
    has_structured_output_requests: bool = False
    new_block_ids_to_zero: list[int] | None = None
    kv_cache_block_copies: list[KVCacheBlockCopy] | None = None
    mamba_prefill_checkpoints: dict[int, dict[str, tuple[int, int]]] | None = None
    num_spec_tokens_to_schedule: int = 0
    skip_drafts: bool = False
    ...
```

这些字段在 Worker 侧的作用是：

| 字段 | Worker 侧用途 |
|---|---|
| `scheduled_new_reqs` | 首次调度的新请求，需要完整请求数据 |
| `scheduled_cached_reqs` | 已经在 Worker 缓存过的请求，只发送增量 |
| `num_scheduled_tokens` | 本轮每个请求要执行多少 token |
| `total_num_scheduled_tokens` | 判断本轮是否真的 forward |
| `scheduled_spec_decode_tokens` | 更新 spec decode token 占位 |
| `scheduled_encoder_inputs` | 多模态 / encoder 输入调度 |
| `encoder_input_updates` | 复用已有 encoder 输出时更新 encoder 输入 |
| `finished_req_ids` | 通知 Worker 清理请求状态 |
| `preempted_req_ids` | 被抢占请求同样需要释放 Worker 槽位 |
| `free_encoder_mm_hashes` | 释放 encoder cache |
| `has_structured_output_requests` | 标记本轮是否有 structured output 请求 |
| `new_block_ids_to_zero` | 新分配 KV block 需要先 zero，避免脏数据 |
| `kv_cache_block_copies` | 新 block zero 后、forward 前执行 KV block CoW copy |
| `mamba_prefill_checkpoints` | Mamba prefill 的显式 checkpoint，挂在对应 batch 行上 |
| `num_spec_tokens_to_schedule` | 本轮要 proposal 的 draft token 数 |
| `skip_drafts` | 本轮不 proposal draft（DP 对齐结果） |

`NewRequestData` 的关键字段：

```text
req_id
prompt_token_ids
prompt_embeds / prompt_is_token_ids
prefill_token_ids      # 真正送进 model runner 的 prefill 序列
mm_features
sampling_params / pooling_params
block_ids
num_computed_tokens
lora_request
```

`CachedRequestData` 的关键字段：

```text
req_ids
new_token_ids          # 仅 pipeline parallel 使用，非 PP 时为空
new_block_ids          # 追加到请求已有 block ids 之后
num_computed_tokens
num_output_tokens
```

---

## 4. RequestState 是什么

定义在 `vllm/v1/worker/gpu/states.py`。

```python
class RequestState:
    def __init__(self, max_num_reqs, max_model_len, max_num_batched_tokens,
                 num_speculative_steps, vocab_size, device, ...):
        ...
```

它保存所有活跃请求在 Worker 侧需要反复使用的状态：

```text
req_id_to_index / index_to_req_id / free_indices    # req_id 与槽位的双向映射
all_token_ids                                       # [max_num_reqs, max_model_len]
prompt_len / prefill_len / total_len                # 三类长度
num_computed_tokens                                 # GPU 侧已计算 token 数
num_computed_tokens_np                              # 乐观的 CPU 镜像
num_computed_prefill_tokens                         # 已计算的 prefill token 数
last_sampled_tokens                                 # 每请求最近一次采样 token
max_seq_len                                         # prompt_len + max_tokens
draft_tokens                                        # [max_num_reqs, num_speculative_steps]
next_prefill_tokens                                 # prefill lookahead token
```

### 4.1 三个长度必须分清

源码注释明确区分：

```text
prompt_len   ：用户原始 prompt 的 token 数；
prefill_len  ：送进 model runner 的 prefill 序列长度，
               可能包含 prompt + 部分 output tokens，因此 prefill_len >= prompt_len；
total_len    ：prompt_len + output_len，随请求推进不断增长。
```

这解释了为什么 prompt logprobs、频率惩罚等功能必须区分 prompt 与 output token：`num_computed_prefill_tokens` 只统计到 `prefill_len` 为止。

### 4.2 槽位分配与释放

```python
def add_request(self, req_id, prompt_len, all_token_ids,
                num_computed_tokens, max_tokens) -> None:
    req_idx = self.free_indices.pop()
    self.req_id_to_index[req_id] = req_idx
    self.index_to_req_id[req_idx] = req_id
    ...
```

```python
def remove_request(self, req_id: str) -> int | None:
    req_idx = self.req_id_to_index.pop(req_id, None)
    if req_idx is None:
        return None
    self.index_to_req_id.pop(req_idx, None)
    self.free_indices.append(req_idx)
    return req_idx
```

槽位是复用的：被删除请求的槽位进入 `free_indices`，后续新请求直接复用。因此 **batch 行顺序与槽位顺序无关**，必须靠 `InputBatch.idx_mapping` 做间接映射。

### 4.3 staged write

`all_token_ids` / `total_len` / `num_computed_tokens` 是 `StagedWriteTensor`，`prompt_len` / `prefill_len` 是 `UvaBackedTensor`：

```text
先 stage_write(...) 把改动记在主机侧；
再 apply_staged_writes() 用一次 kernel / 一次 UVA 拷贝提交到 GPU。
```

`add_requests()` 末尾会统一调用：

```python
self.req_states.apply_staged_writes()
self.model_state.apply_staged_writes()
self.sampler.apply_staged_writes()
```

批量提交比逐请求零散拷贝更省钱，也保证同一轮内多处修改原子可见。

---

## 5. InputBatch 是什么

定义在 `vllm/v1/worker/gpu/input_batch.py`。

```python
@dataclass(slots=True)
class InputBatch:
    req_ids: list[str]
    num_reqs: int
    num_reqs_after_padding: int
    idx_mapping: torch.Tensor
    idx_mapping_np: np.ndarray
    ...
```

`InputBatch` 是**本轮的只读执行描述**，由 `GPUModelRunner.prepare_inputs()` 新建，随本轮 forward 生命周期结束而废弃。它不是一个长期维护的 batch，也不再提供 `add_request()` / `remove_request()` / `condense()` 之类的增删接口。

### 5.1 请求索引

```text
req_ids              # batch_idx -> req_id
idx_mapping          # batch_idx -> RequestState 槽位（int64 GPU tensor）
idx_mapping_np       # 同一映射的 NumPy 版本
expanded_idx_mapping # spec decode 下按 logits 行展开的映射
expanded_local_pos   # 每个 logit 在其请求内部的位置
```

这两个字段回答：

```text
当前 batch 中有哪些请求？
每个 request 对应 RequestState 的哪个槽位？
```

### 5.2 token 状态

```text
num_scheduled_tokens          # [num_reqs] 本轮每个请求调度多少 token
num_tokens                    # batch 实际 token 数
num_tokens_after_padding      # CUDA graph 补齐后的 token 数
num_draft_tokens              # 本轮 draft token 总数
num_draft_tokens_per_req      # 每个请求的 draft token 数
input_ids / positions / is_padding   # 长度 num_tokens_after_padding 的 GPU 切片
```

### 5.3 序列长度与 prefill 标记

```text
query_start_loc / query_start_loc_np   # [num_reqs + 1] 前缀和边界
seq_lens                              # [num_reqs] GPU 侧序列长度
seq_lens_cpu_upper_bound              # [num_reqs] CPU 侧上界
dcp_local_seq_lens                    # DCP 场景的本地 seq_lens
num_computed_tokens_np                # 本轮各请求已计算 token 数
prefill_len_np
num_computed_prefill_tokens_np
is_prefilling_np                      # num_computed_prefill_tokens < prefill_len
has_prefill
prefill_runs_as_decode_np             # 只推 1 个新 prompt token 的 prefill 行按 decode 算
decode_graph_eligible
```

### 5.4 logits 与结构化输出

```text
logits_indices       # [total_num_logits] 参与 logits / 采样的 token 行
cu_num_logits        # [num_reqs + 1] 每个请求的 logits 行数前缀和
cu_num_logits_np
has_structured_output_reqs
```

### 5.5 其余可选字段

```text
prompt_lens                 # 仅 R-SWA 场景
max_seq_len_np              # 仅 PP + prefill
max_query_len               # adaptive verification 下外部保证的 query 上界
fast_prefill                # KV-sharing fast prefill 的 logits 索引
pcp                         # PCP rank-local batch 元数据
num_admitted_draft_tokens   # adaptive verification + batch-sharded sampling
mamba_prefill_checkpoints   # Mamba prefill checkpoint
```

---

## 6. 为什么 Worker 侧要缓存请求状态

Scheduler 每轮不会把所有请求完整数据都重新发送给 Worker。

`SchedulerOutput` 里明确区分：

```text
scheduled_new_reqs：
  第一次调度的新请求（也包括被抢占后恢复的请求、streaming 输入的下一个 chunk），
  发送完整请求数据。

scheduled_cached_reqs：
  已经在 Worker 缓存过的请求，只发送增量。
```

这样做的目的：

```text
减少 EngineCore → Worker 的通信量；
避免每轮重复传 prompt / sampling params / mm features；
让 Worker 侧持续维护请求状态，提升调度和执行效率。
```

因此，Worker 侧必须维护：

```text
self.req_states：跨轮请求状态（按槽位）
self.input_batch：本轮执行描述（每轮重建）
```

---

## 7. 状态更新的入口

入口在 `vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.execute_model()`：

```python
if not dummy_run:
    self.draft_tokens_handler.begin_step(scheduler_output)
    has_forward = scheduler_output.total_num_scheduled_tokens > 0
    self.update_pp_decode_requests(has_forward)
    self.finish_requests(scheduler_output)
    self.free_states(scheduler_output)
    self.add_requests(scheduler_output)
    self.update_requests(scheduler_output)
    ...
    self.block_tables.apply_staged_writes()
```

顺序不是随意的：

```text
update_pp_decode_requests → 先补收上一步 PP 采样结果
finish_requests            → 先腾槽位
free_states                → 再释放 encoder cache
add_requests               → 再加入新请求
update_requests            → 最后更新已有请求的 block / 计算进度
```

更新后的状态直接服务于后面的：

```text
gather_batch_req_state()
prepare_inputs()
prepare_attn()
model forward
sample_tokens() / postprocess_sampled()
```

---

## 8. 第一步：删除 finished / preempted 请求

`finish_requests()`：

```python
finished_req_ids = scheduler_output.finished_req_ids
if self.speculator is not None and finished_req_ids:
    self.speculator.on_requests_finished(finished_req_ids)
preempted_req_ids = scheduler_output.preempted_req_ids
if preempted_req_ids:
    finished_req_ids = finished_req_ids.union(preempted_req_ids)
for req_id in sorted(finished_req_ids):
    self._remove_request(req_id)
```

两个关键点：

```text
1. preempted_req_ids 会被并入 finished 集合；
2. 按 req_id 排序后释放槽位，保证所有 TP rank 以同样顺序释放槽位。
```

第 2 点很重要：batch-sharded sampling 等特性会根据槽位索引推导某个 rank 拥有哪些请求，如果各 rank 释放顺序不同，映射会错位。

`_remove_request()` 的清理顺序也有讲究：

```python
self.model_state.remove_request(req_id)      # 先让 model_state 还能查到槽位
self.draft_tokens_handler.discard(req_id)
req_idx = self.req_states.remove_request(req_id)
if req_idx is None:
    return False
self.pooling_runner.remove_request(req_idx)  # 若存在
self.pp_handler.on_req_idx_freed(req_idx)    # 若存在
self.encoder_cache.remove_request(req_id)    # 若存在
self.prompt_logprobs_worker.remove_request(req_id)
self.lora_state.remove_request(req_id)
```

`model_state.remove_request()` 必须放在 `req_states.remove_request()` 之前，否则 model_state 就查不到该请求的槽位了。

状态变化：

```text
finished / preempted req_id
  → model_state 清理（M-RoPE / prompt_embeds / Mamba 状态等）
  → draft_tokens_handler 丢弃 draft
  → RequestState 槽位回收
  → pooling / PP / encoder cache / prompt logprobs / LoRA 状态清理
```

注意：`finished_req_ids` 和 `scheduled_new_reqs` 可能重叠。

例如一个请求被 abort / 抢占后，又以同一个 request id 重新提交。`add_requests()` 会先 `_remove_request()` 再重新加入，因此同一轮内也会得到“先清理旧请求，再按新请求加入”的效果。

---

## 9. 第二步：释放 encoder cache

`free_states()`：

```python
if self.encoder_cache is not None:
    for mm_hash in scheduler_output.free_encoder_mm_hashes:
        self.encoder_cache.free_encoder_cache(mm_hash)
```

这和多模态 / encoder-decoder 请求有关：Scheduler 判定某些 encoder 输出不再被任何请求引用时，通知 Worker 释放对应的 encoder cache 条目。

encoder 输入的增量更新则放在 `add_requests()` 之后：

```python
for req_id, updates in scheduler_output.encoder_input_updates.items():
    self.encoder_cache.update_encoder_inputs(req_id, updates)
```

---

## 10. 第三步：处理 scheduled_new_reqs

`add_requests()` 遍历：

```python
for new_req_data in scheduler_output.scheduled_new_reqs:
    req_id = new_req_data.req_id
    self._remove_request(req_id)
    ...
```

### 10.1 为什么先 remove

```text
streaming input 的后续 chunk 会以 new request 形式出现，但 req_id 已存在；
被抢占后恢复的请求也会重新走 scheduled_new_reqs。
```

统一先 `_remove_request()`，再完整重建，避免旧状态（旧 prompt、旧 block、旧 output tokens）残留。

### 10.2 重建请求状态

```python
prompt_len = new_req_data.prompt_len
sampling_params = new_req_data.sampling_params
self.req_states.add_request(
    req_id=req_id,
    prompt_len=prompt_len,
    all_token_ids=new_req_data.prefill_token_ids,
    num_computed_tokens=new_req_data.num_computed_tokens,
    max_tokens=sampling_params.max_tokens if sampling_params else 1,
)
req_index = self.req_states.req_id_to_index[req_id]
```

注意 `all_token_ids` 用的是 `new_req_data.prefill_token_ids`，而不是 `prompt_token_ids`：抢占恢复时 prefill 序列可能已包含部分 output tokens。

### 10.3 通知各子系统

```python
self.adaptive_verification.add_request(req_index)     # 若启用
self.speculator.add_request(req_index, new_req_data)  # 若启用
self.pooling_runner.add_request(req_id, req_index, new_req_data.pooling_params,
                                new_req_data.prompt_token_ids)
self.encoder_cache.add_request(req_id, new_req_data.mm_features)
self.model_state.add_request(req_index, new_req_data)
self.block_tables.append_block_ids(req_index, new_req_data.block_ids, overwrite=True)
self.lora_state.add_request(req_id, req_index, new_req_data.lora_request)
```

在最后一个 PP rank 且有 sampling params 时：

```python
self.sampler.add_request(req_index, new_req_data.sampling_params)
self.prompt_logprobs_worker.add_request(req_id, req_index, new_req_data.sampling_params)
```

`model_state.add_request()` 是模型相关的：

```text
DefaultModelState        → 初始化 M-RoPE positions、prompt_embeds 状态、MM prefix ranges
EncoderDecoderModelState → 记录该请求的 encoder_seq_lens
MambaHybridModelState    → 初始化 Mamba / hybrid 状态
```

如果 `model_state.get_mrope_position_delta()` 返回非 None，还会通知 KV connector：

```python
self.kv_connector.record_mrope_position_delta(req_id, mrope_position_delta)
```

### 10.4 统一提交 staged write

循环结束后：

```python
if scheduler_output.scheduled_new_reqs:
    self.req_states.apply_staged_writes()
    self.model_state.apply_staged_writes()
    if self.sampler is not None:
        self.sampler.apply_staged_writes()
```

所以新请求的所有主机侧修改会在这一轮 forward 之前一次性落到 GPU / UVA。

---

## 11. 第四步：更新 scheduled_cached_reqs

`update_requests()`：

```python
reqs = scheduler_output.scheduled_cached_reqs
num_computed_tokens_np = self.req_states.num_computed_tokens_np
for req_id, num_computed_tokens, req_new_block_ids in zip(
    reqs.req_ids, reqs.num_computed_tokens, reqs.new_block_ids
):
    req_index = self.req_states.req_id_to_index[req_id]
    num_computed_tokens_np[req_index] = num_computed_tokens
    if req_new_block_ids is not None:
        self.block_tables.append_block_ids(
            req_index, req_new_block_ids, overwrite=False
        )
```

这一步更新的是：

```text
num_computed_tokens（CPU 乐观镜像）
新分配的 block ids（追加而非覆盖）
```

注意这里只写 `num_computed_tokens_np`。GPU 侧的 `num_computed_tokens` 不在这里直接写，而是由上一轮 `postprocess_sampled()` 中的 `post_update()` kernel 推进；CPU 镜像表示“调度侧确认的上界”。

### 11.1 更新 num_computed_prefill_tokens

```python
np.minimum(
    self.req_states.num_computed_tokens_np,
    self.req_states.prefill_len.np,
    out=self.req_states.num_computed_prefill_tokens,
)
```

这个数组用来判断请求是否还在 prefill 阶段：

```text
is_prefilling = num_computed_prefill_tokens < prefill_len
```

### 11.2 zero 新分配 block

```python
if scheduler_output.new_block_ids_to_zero:
    self.kv_block_zeroer.zero_block_ids(scheduler_output.new_block_ids_to_zero)
```

作用：

```text
Scheduler 本轮新分配了 KV cache block；
Worker 在使用前先清零 GPU memory；
避免 stale NaN / 脏数据污染 attention 或 SSM 计算。
```

### 11.3 执行 KV block CoW copy

```python
if scheduler_output.kv_cache_block_copies:
    copy_kv_cache_blocks_inplace(
        self.kv_caches,
        self.kv_cache_config.num_blocks,
        scheduler_output.kv_cache_block_copies,
    )
```

这一步在 zero 新 block 之后、forward 读取这些 block 之前执行，用于把 Scheduler 侧记录的 copy-on-write block copy 应用到 Worker 的 KV cache（常见于部分前缀缓存命中）。

### 11.4 spec decode 的 draft token

`update_requests()` **不直接写** spec draft tokens。draft token 有两处来源：

```text
1. 上一轮 sample_tokens() 中 speculator.propose() 的结果，写入 self.req_states.draft_tokens；
2. 本轮 prepare_inputs() 的 combine_sampled_and_draft_tokens()，
   根据 self.req_states.draft_tokens 把 draft token 填进 input_ids，
   并计算 logits_indices / cu_num_logits。
```

因此，如果 speculative decoding 搭配 structured output，Scheduler 可能丢弃不符合 schema 的 draft tokens；Worker 侧则以 `req_states.draft_tokens` 中实际保存的内容为准。

---

## 12. 第五步：把调度结果整理成 batch 顺序

`gather_batch_req_state()` 负责把按 `req_id` 组织的信息转成按 batch 行组织的 NumPy 数组。

batch 行顺序由：

```python
req_ids = sort_batch_req_ids(
    num_tokens_per_req, draft_tokens, self.decode_query_len
)
```

决定；随后：

```python
num_scheduled_tokens = [num_tokens_per_req[req_id] for req_id in req_ids]
idx_mapping_np       = [req_states.req_id_to_index[req_id] for req_id in req_ids]
prefill_len_np       = req_states.prefill_len.np[idx_mapping_np]
num_computed_prefill_tokens_np = req_states.num_computed_prefill_tokens[idx_mapping_np]
is_prefilling_np     = num_computed_prefill_tokens_np < prefill_len_np
```

此外还会计算：

```text
has_prefill
max_seq_len_np（仅 PP + prefill）
num_draft_tokens_np
prefill_runs_as_decode_np（只有 1 个新 prompt token 的 prefill 行按 decode 算）
decode_graph_eligible
```

最后返回 `BatchReqState` 与 `uniform_tok_count`。`uniform_tok_count` 等于 `decode_query_len` 时，本轮才有可能走 uniform decode 图。

注意：`scheduler_output.num_scheduled_tokens` 本身不会被 worker 改写。adaptive verification 的 `compact_batch()` 只修改本地的 `num_scheduled_tokens_np` 与 `cu_num_logits_np`，原始 SchedulerOutput 保持不变。

---

## 13. 第六步：构造本轮 InputBatch

`prepare_inputs()` 用 `BatchReqState` 和 `BatchExecutionDescriptor` 生成本轮 `InputBatch`。核心动作：

```text
1. 计算 num_tokens_after_padding / is_padding；
2. 把 idx_mapping_np 拷到 GPU；
3. 计算 cu_num_logits（含 spec decode / adaptive verification）；
4. 填 query_start_loc（含 CUDA graph padding）；
5. has_prefill 时调用 prepare_prefill_inputs() 写 input_ids；
6. prepare_pos_seq_lens() 写 positions / seq_lens；
7. combine_sampled_and_draft_tokens() 写 last sampled token / draft token，产出 logits_indices；
8. 计算 seq_lens_cpu_upper_bound、prompt_lens；
9. 组装 InputBatch（PCP 场景再交给 pcp_manager.partition_batch）。
```

这部分细节在 `06_prepare_inputs_and_attention_metadata.md` 中展开。

---

## 14. 为什么不再需要 condense / batch reorder

旧设计里 `InputBatch` 是持久矩阵，删除请求会留下空洞，需要把后面的请求前移（紧凑化），还需要 attention backend 的 batch reorder。

当前设计不再需要：

```text
删除请求只会释放 RequestState 槽位（free_indices 复用）；
batch 行顺序每轮由 sort_batch_req_ids() 重新决定；
InputBatch 每轮新建，行天然紧凑；
请求与槽位之间通过 idx_mapping 间接寻址。
```

这也是为什么 attention metadata 构造里不再有“先紧凑化再重排”的步骤，而只需要按 batch 行给出 `idx_mapping`、`query_start_loc`、`seq_lens`。

---

## 15. 采样状态在哪里维护

Sampling 参数不再放在 `InputBatch` 里，而是由 `Sampler` 持有：

```text
vllm/v1/worker/gpu/sample/sampler.py
  Sampler.sampling_states: SamplingStates
```

新请求加入时：

```python
self.sampler.add_request(req_index, new_req_data.sampling_params)
```

`Sampler.add_request()` 会把参数写入 `SamplingStates`，并返回是否需要处理（例如是否要构建 logits processor 掩码）。随后统一通过：

```python
self.sampler.apply_staged_writes()
```

提交到 GPU。

这样做的结果是：

```text
温度 / top_p / top_k / 惩罚项 / seed / logprobs 等参数按 RequestState 槽位存放，
与 batch 行顺序解耦；
本轮 batch 只通过 idx_mapping 去引用这些槽位。
```

---

## 16. 执行后状态如何更新

### 16.1 最后 PP rank：postprocess_sampled

`sample_tokens()` 中采样完成后：

```python
self.postprocess_sampled(
    input_batch.idx_mapping,
    sampler_output.sampled_token_ids,
    num_sampled,
    num_rejected,
    input_batch.query_start_loc,
)
```

`postprocess_sampled()` 调用 `post_update()` kernel，按 batch 行更新对应槽位：

```text
1. 把本轮 sampled tokens 追加进 all_token_ids；
2. 更新 last_sampled_tokens 与 total_len；
3. 用 query_len - num_rejected 推进 num_computed_tokens；
4. spec decode 下把 draft tokens 写回 req_states.draft_tokens；
5. 若启用频率惩罚，更新 output_bin_counts。
```

然后：

```python
self.model_state.postprocess_state(
    idx_mapping, num_sampled, self.req_states.num_computed_tokens.gpu
)
```

让 Mamba hybrid 等模型修正自身的 recurrent state。

注意 `idx_mapping` 中的 `-1` 表示该行是 dummy / padding 行，`post_update()` 会直接跳过。

### 16.2 非最后 PP rank：postprocess_num_computed_tokens

```python
self.postprocess_num_computed_tokens(input_batch)
```

它调用 `post_update_num_computed_tokens()`，把 `num_computed_tokens` 乐观推进 `query_len`。如果后续发生 rejection，会在下一步 `update_requests()` 时被 Scheduler 给出的值覆盖修正。

### 16.3 pooling 模型

pooling 模型走 `GPUModelRunner.pool()`：

```python
pooler_output, finished_mask = self.pooling_runner.pool(
    hidden_states, input_batch, self.req_states
)
```

随后同样调用 `postprocess_num_computed_tokens(input_batch)` 推进计算进度。

---

## 17. RequestState 与 prepare_inputs 的关系

```text
RequestState
  → 提供 idx_mapping / num_computed_tokens / prefill_len / all_token_ids /
    last_sampled_tokens / draft_tokens / next_prefill_tokens
  → prepare_inputs() 生成 input_ids / positions / seq_lens / logits_indices
  → prepare_attn() 生成 block tables / slot mappings
  → model_state.prepare_attn() 生成 attention metadata
  → forward
```

如果 `RequestState` 的槽位映射、token 序列、block table 不一致，后续会直接影响：

```text
input_ids
positions
slot_mapping
block table
attention metadata
sampling logits 索引
```

---

## 18. 和 Scheduler 状态的边界

### 18.1 Scheduler 保存什么

Scheduler 负责：

```text
Request.status
waiting / kv_holding_waiting / async_kv_waiting / running
num_computed_tokens
KV block allocation
spec decode 接受 / 拒绝后的请求状态
finished / preempt / abort
```

### 18.2 Worker 保存什么

Worker / ModelRunner 保存：

```text
RequestState：请求执行侧缓存（token 序列、长度、计算进度、draft tokens）
InputBuffers：GPU scratch 缓冲区
Sampler.sampling_states：采样参数
LoRA / pooling / encoder cache 执行侧状态
```

### 18.3 它们如何同步

```text
SchedulerOutput：Scheduler → Worker，同步计划和状态增量；
ModelRunnerOutput：Worker → Scheduler，同步实际执行结果。
```

Worker 侧不是 Scheduler 状态的副本：`num_computed_tokens_np` 是乐观上界，GPU 侧 `num_computed_tokens` 是真实推进值，两者在每轮执行前后通过 `update_requests()` / `postprocess_sampled()` 对齐。

---

## 19. 容易疑惑的点

### 19.1 `req_states` 和 `InputBatch` 是一回事吗？

不是。

```text
req_states：
  跨轮持久的请求状态，按槽位索引。

InputBatch：
  本轮执行的只读描述，按 batch 行索引，通过 idx_mapping 指向槽位。
```

一个请求可能还在 `req_states`，但本轮没被调度，因此不在 `InputBatch`。

### 19.2 从 batch 移除是否表示请求结束？

不一定。

本轮未调度、被抢占、暂时跳过的请求不会进入本轮 `InputBatch`，但它的 `RequestState` 仍在。只有 `finished_req_ids` / `preempted_req_ids` 才会释放槽位。

### 19.3 为什么抢占请求也要释放槽位？

因为抢占意味着 Worker 侧不再持有该请求的 KV cache / 状态；恢复时 Scheduler 会把它当作 `scheduled_new_reqs` 重新发送完整数据。

### 19.4 为什么 scheduled_new_reqs 和 scheduled_cached_reqs 要分开？

为了减少通信。

新请求需要发送完整请求数据；已缓存请求只需要发送本轮变化的增量。

### 19.5 为什么 streaming request 会以 new request 形式出现但 req_id 已存在？

因为 streaming input 的后续 chunk 会更新同一个 request 的 prompt / block / computed 状态。

Worker 侧的处理方式是 `_remove_request()` 后完整重建，不再为 streaming chunk 保留单独的增量更新路径。

### 19.6 为什么 num_computed_tokens 有 CPU / GPU 两份？

CPU 侧 `num_computed_tokens_np` 是 Scheduler 确认的乐观值，用来判断 prefill 是否完成、计算 `seq_lens_cpu_upper_bound`；GPU 侧 `num_computed_tokens` 由 `post_update()` kernel 在采样后真实推进，供转成 positions / seq_lens 的 kernel 使用。

---

## 20. 总结

Worker / ModelRunner 维护 batch 和请求状态的核心是：

```text
RequestState：跨轮请求状态（按槽位）
InputBuffers：GPU scratch 缓冲区
InputBatch：本轮执行描述（按 batch 行）
SchedulerOutput：每轮状态增量
```

完整流程可以记为：

```text
SchedulerOutput
  → 删除 finished / preempted 请求
  → 释放 encoder cache
  → add_requests（含 streaming / 抢占恢复）
  → update_requests（num_computed_tokens / block ids / zero / CoW）
  → apply_staged_writes
  → gather_batch_req_state（按 batch 顺序整理）
  → prepare_inputs → InputBatch
  → forward / sample
  → postprocess_sampled（推进 num_computed_tokens / all_token_ids / draft tokens）
```

如果只记一句话：

```text
Scheduler 维护全局调度状态，RequestState 维护 Worker 侧持久请求状态，InputBatch 描述本轮执行 batch；三者靠 SchedulerOutput 每轮对齐。
```
