# 05. slot mapping 和 block table 如何工作？

源码位置：

- `vllm/v1/core/sched/scheduler.py`
- `vllm/v1/core/sched/output.py`
- `vllm/v1/core/kv_cache_manager.py`
- `vllm/v1/core/kv_cache_utils.py`
- `vllm/v1/core/block_pool.py`
- `vllm/v1/worker/gpu/states.py`
- `vllm/v1/worker/gpu/input_batch.py`
- `vllm/v1/worker/gpu/block_table.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/attn_utils.py`
- `vllm/v1/worker/utils.py`
- `vllm/v1/attention/backend.py`
- `vllm/v1/attention/backends/utils.py`
- `vllm/model_executor/layers/attention/attention.py`
- `vllm/model_executor/layers/attention/cross_attention.py`

本问题关注：vLLM V1 中 request 的逻辑 token 序列如何通过 `block table` 和 `slot mapping` 映射到 paged KV cache 的物理位置；Scheduler、KVCacheManager、RequestState / BlockTables、attention metadata builder、attention backend 分别维护哪一部分；以及 prefix cache、chunked prefill、spec decode、context parallelism、CUDA graph padding、KV connector、多 KV cache group、hybrid block 等路径如何影响这套映射。

---

## 1. 一句话回答

`block table` 和 `slot mapping` 是 vLLM paged KV cache 的两级地址翻译：

```text
block table：request 维度的“逻辑 block index → 物理 KV block id”映射；
slot mapping：本轮 token 维度的“token position → 物理 KV slot id”映射。
```

最常见的地址计算可以理解为：

```text
position
  → logical_block_index = position // block_size
  → block_id = block_table[request_row, logical_block_index]
  → block_offset = position % block_size
  → slot_id = block_id * block_size + block_offset
```

所以：

```text
block table 解决“这个请求当前有哪些 KV blocks”；
slot mapping 解决“本轮每个 token 的 K/V 写到哪个 KV slot”；
attention metadata 把 block table / slot mapping 交给 backend；
attention forward 用 slot mapping 写当前 K/V，用 block table 读历史 K/V。
```

如果只记住一句话：

```text
block table 是页表，slot mapping 是本轮 token 的展开后物理地址。
```

---

## 2. 先给最小主链路

在 GPU runner 中，主链路是：

```text
Scheduler.schedule()
  → KVCacheManager.allocate_slots()
  → KVCacheBlocks.get_block_ids()
  → SchedulerOutput.scheduled_new_reqs / scheduled_cached_reqs
  → GPUModelRunner.add_requests() / update_requests()
      → BlockTables.append_block_ids()
      → BlockTables.apply_staged_writes()
  → GPUModelRunner.prepare_inputs()
      → query_start_loc / positions / seq_lens
  → GPUModelRunner.prepare_attn()
      → BlockTables.gather_block_tables()
      → BlockTables.compute_slot_mappings()
  → build_slot_mappings_by_layer()
  → model_state.prepare_attn()
      → build_attn_metadata()
          → CommonAttentionMetadata(block_table_tensor, slot_mapping, ...)
          → AttentionMetadataBuilder.build(...)
  → set_forward_context(..., slot_mapping=slot_mappings_by_layer)
  → Attention.forward()
  → unified_kv_cache_update() / unified_attention_with_output()
  → backend impl.forward(...)
```

关键位置：

- `KVCacheManager.allocate_slots()`：`vllm/v1/core/kv_cache_manager.py`
- `GPUModelRunner.prepare_inputs()`：`vllm/v1/worker/gpu/model_runner.py`
- `GPUModelRunner.prepare_attn()`：`vllm/v1/worker/gpu/model_runner.py`
- `build_slot_mappings_by_layer()`：`vllm/v1/worker/gpu/attn_utils.py`
- `get_attention_context()`：`vllm/model_executor/layers/attention/attention.py`
- `unified_kv_cache_update()`：`vllm/model_executor/layers/attention/attention.py`
- `unified_attention_with_output()`：`vllm/model_executor/layers/attention/attention.py`

这里有两个输出视图：

```text
slot_mappings（[num_groups, num_tokens]）：给 metadata builder 使用，按 KV cache group 取行；
slot_mappings_by_layer（dict[layer_name, tensor]）：给 forward context 使用，按 layer_name 查。
```

---

## 3. 需要先分清四个概念

### 3.1 position：token 的逻辑序列位置

`position` 是 token 在单个 request 序列中的绝对位置。

`prepare_inputs()` 中通过 `prepare_pos_seq_lens()` 在 GPU 上构造：

```text
positions = num_computed_tokens[req_state_idx] + 本轮内偏移
seq_lens  = num_computed_tokens + num_scheduled_tokens
```

位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `prepare_pos_seq_lens()`

例如一个请求已经计算 128 个 token，本轮调度 3 个 token：

```text
query_pos = [0, 1, 2]
positions = [128, 129, 130]
```

它后续同时用于：

```text
1. 取出 input_ids（prefill token 由 prepare_prefill_inputs 写入）；
2. 计算普通 RoPE / M-RoPE / XD-RoPE 位置；
3. 计算 slot_mapping；
4. 进入 CommonAttentionMetadata，供部分 backend 构造 mask / sparse metadata。
```

### 3.2 block：KV cache 的分页单位

`block` 是 KV cache 的页。

`KVCacheSpec.block_size` 表示一个 KV block 容纳多少 token。

位置：`vllm/v1/kv_cache_interface.py` 中的 `KVCacheSpec.block_size`

例如 `block_size = 16`：

```text
positions 0..15    → logical block 0
positions 16..31   → logical block 1
positions 32..47   → logical block 2
```

### 3.3 block_id：物理 KV block 编号

`block_id` 是 block pool 中的物理 block 编号。

`BlockPool` 初始化时会创建：

```text
self.blocks = [KVCacheBlock(idx) for idx in range(num_gpu_blocks)]
```

位置：`vllm/v1/core/block_pool.py` 中的 `BlockPool.__init__()`

注意：`BlockPool` 会从 free queue 中取出一个 block 作为 `null_block`，用于 padding / null block：

```text
self.null_block = self.free_block_queue.popleft()
self.null_block.is_null = True
```

因此很多路径会把 padding block table 行填成 0，即 null block。

约定：

```text
NULL_BLOCK_ID = 0
```

位置：`vllm/v1/attention/backends/utils.py`

### 3.4 slot：KV cache 中 token 级物理位置

slot 是 block 内部展开后的 token 位置：

```text
slot_id = block_id * block_size + block_offset
```

attention backend 会用 slot id 把当前 token 的 K/V 写入 KV cache。

常见约定：

```text
PAD_SLOT_ID = -1
```

位置：`vllm/v1/attention/backends/utils.py`

含义是：

```text
这个 token 对当前 rank / 当前 padded 区域不是有效 KV 写入位置，KV update 应跳过。
```

---

## 4. block table 和 slot mapping 的职责边界

可以把职责切成四层：

| 层级 | 负责什么 | 不负责什么 |
|---|---|---|
| Scheduler / KVCacheManager | 分配、复用、释放物理 KV blocks | 不计算 token 级 slot mapping |
| SchedulerOutput | 携带每个 request 的 block ids / new block ids / scheduled token 数 | 不携带 GPU slot tensor |
| RequestState / BlockTables / InputBatch | 保存 request row 到 block ids 的映射，并按 positions 计算 slot mapping | 不决定调度策略 |
| Attention backend | 消费 block table / slot mapping 执行 KV read/write 和 attention | 不分配 blocks |

这条边界非常重要：

```text
Scheduler 管资源；
Worker / ModelRunner 管执行态；
BlockTables 管地址翻译；
Attention backend 管 kernel 如何解释这些地址。
```

换句话说：

```text
Scheduler 决定“给你哪些页”；
ModelRunner 决定“这一轮哪些 token 要写”；
slot mapping 决定“这些 token 写到页内哪个位置”；
backend 决定“怎么用这些地址跑 kernel”。
```

---

## 5. Scheduler 负责分配 blocks，不负责算 slot mapping

Scheduler 在 `schedule()` 中决定本轮每个 request 要执行多少 token，并通过 `KVCacheManager.allocate_slots()` 分配 KV blocks。

运行中请求路径：

```text
new_blocks = self.kv_cache_manager.allocate_slots(request, num_new_tokens, ...)
req_to_new_blocks[request_id] = new_blocks
num_scheduled_tokens[request_id] = num_new_tokens
```

位置：`vllm/v1/core/sched/scheduler.py` 中 `Scheduler.schedule()` 的 running request 分支

等待请求 / 新请求路径也会调用 `allocate_slots()`，并把请求当前完整 blocks 放入 `req_to_new_blocks`。

SchedulerOutput 构造时：

```text
NewRequestData.from_request(req, req_to_new_blocks[req.request_id].get_block_ids(), ...)
```

位置：`vllm/v1/core/sched/scheduler.py` 中 `Scheduler.schedule()` 构造 `new_reqs_data` 的片段

对于 cached / running request，会通过 `_make_cached_request_data()` 生成增量数据。

位置：`vllm/v1/core/sched/scheduler.py` 中的 `_make_cached_request_data()`

SchedulerOutput 最终包含：

```text
scheduled_new_reqs
scheduled_cached_reqs
num_scheduled_tokens
total_num_scheduled_tokens
scheduled_spec_decode_tokens
new_block_ids_to_zero
kv_cache_block_copies
mamba_prefill_checkpoints
```

核心点：

```text
SchedulerOutput 只携带 block ids 和本轮 token 数；
slot mapping 是 Worker / ModelRunner 根据 block table + positions 现场算出来的。
```

---

## 6. SchedulerOutput 中 block ids 的形态

`NewRequestData` 中的字段是：

```text
block_ids: tuple[list[int], ...]
```

位置：`vllm/v1/core/sched/output.py` 中的 `NewRequestData`

`CachedRequestData` 中的字段是：

```text
new_block_ids: list[tuple[list[int], ...] | None]
```

位置：`vllm/v1/core/sched/output.py` 中的 `CachedRequestData`

这里的外层 tuple 是 KV cache group：

```text
block_ids[group_id] = [physical_block_id_0, physical_block_id_1, ...]
```

这意味着：

```text
一个 request 在不同 KV cache group 中可以有不同 block list；
attention metadata 构造时必须按 group 取对应 block table / slot mapping。
```

关于追加与替换：

```text
新请求：block_ids 是该 request 当前的完整 block list，worker 用 overwrite=True 写入；
继续请求：new_block_ids 只包含本轮新增 block ids，worker 用 overwrite=False 追加；
preempted 请求：被释放后重新回到 waiting，下次调度时作为新请求重新下发完整 block_ids。
```

因此 `CachedRequestData` 不再携带 `resumed_req_ids` 之类的恢复标记，覆盖语义由“新请求整行写入”保证。

---

## 7. KVCacheManager 分配的是 KVCacheBlocks

`KVCacheManager.allocate_slots()` 是 Scheduler 和 KV cache 分配器之间的核心接口。

位置：`vllm/v1/core/kv_cache_manager.py` 中的 `KVCacheManager.allocate_slots()`

它处理的内容不只是“新分配几个 block”，还包括：

```text
prefix cache hit blocks
external KV connector computed tokens
需要新计算的 tokens
lookahead / spec decode slots
sliding window / skipped blocks
watermark / reserved blocks
encoder-decoder cross-attention blocks
```

函数注释里的布局很关键：

```text
----------------------------------------------------------------------
| < comp > | < new_comp > | < ext_comp >  | < new >  | < lookahead > |
----------------------------------------------------------------------
                                          |   < to be computed >     |
----------------------------------------------------------------------
                      |            < to be allocated >           |
----------------------------------------------------------------------
```

位置：`vllm/v1/core/kv_cache_manager.py` 中 `KVCacheManager.allocate_slots()` 的 docstring

源码注释里 `<to be computed>` 覆盖 `<new> + <lookahead>`，但 `allocate_slots()` 进一步说明真正会提交进 prefix cache 的 token 会被 cap 到 `request.num_tokens`，避免把可能被拒绝的 draft token 作为已定稿 KV 缓存。

含义：

```text
comp：request 已经计算过的 token；
new_comp：本轮新命中的 vLLM prefix cache token；
ext_comp：connector 外部 KV 已经有的 token；
new：本轮要实际计算的新 token，包括未验证 draft token；
lookahead：spec decode / EAGLE 等预留 token。
```

真正要分配 slots 的范围大致是：

```text
ext_comp + new + lookahead
```

本轮模型 forward 的主输入来自 `num_new_tokens` 对应的 scheduled tokens；lookahead 主要是为 speculative proposer 预留 KV 空间，最终是否提交仍取决于后续接受结果。

这解释了一个容易混淆的点：

```text
某些 token 不需要本地 forward 计算，但仍需要本地 KV slot 和 block table entry，
因为后续 attention 要从本地 KV cache 统一读取它们。
```

---

## 8. KVCacheBlocks 是跨 KV cache group 的结果

`KVCacheBlocks` 定义：

```text
blocks: tuple[Sequence[KVCacheBlock], ...]
```

位置：`vllm/v1/core/kv_cache_manager.py` 中的 `KVCacheBlocks`

语义是：

```text
blocks[group_id][block_index] = KVCacheBlock
```

它提供 `get_block_ids()`：

```text
tuple([blk.block_id for blk in group] for group in self.blocks)
```

位置：`vllm/v1/core/kv_cache_manager.py` 中的 `KVCacheBlocks.get_block_ids()`

返回形态：

```text
tuple[list[int], ...]
```

外层 tuple 对应 KV cache group，内层 list 是该 group 的 physical block ids。

所以 SchedulerOutput 里的 block ids 已经是物理 block id，而不是逻辑 block index。

逻辑 block index 是后面用 position 除以 block size 得到的。

---

## 9. prefix cache 如何影响 block table

prefix cache 命中时，Scheduler 侧会先找到已计算 blocks：

```text
KVCacheManager.get_computed_blocks(request)
```

位置：`vllm/v1/core/kv_cache_manager.py` 中的 `KVCacheManager.get_computed_blocks()`

如果 prefix caching 关闭，或者请求不允许读取 prefix cache，则返回空 blocks。

如果命中，它会返回：

```text
computed_blocks
num_new_computed_tokens
```

随后 `allocate_slots()` 会把这些 computed blocks 和新分配 blocks 一起纳入请求当前 blocks。

效果是：

```text
block table 中的 block 不一定都是本轮新写入的；
它可能包含 prefix cache 命中的历史 block、connector load 的 block、新分配待写 block。
```

注意一个细节：

```text
当所有 prompt token 都命中 cache 时，也通常要重算最后一个 token 来得到 logits。
```

源码里通过 `request.get_max_cache_hit_length()` 把命中长度限制在 `num_tokens - 1` 来实现。

位置：`vllm/v1/core/kv_cache_manager.py` 中的 `KVCacheManager.get_computed_blocks()`

所以 prefix cache 命中并不等于本轮完全没有 token 进入 slot mapping。

---

## 10. Worker 侧持久保存 request 状态和 block table

GPU runner 中，持久状态分两部分：

```text
RequestState：request_id → req_state_idx，以及 num_computed_tokens、prefill_len 等；
BlockTables：req_state_idx → 各 KV cache group 的 block ids。
```

`RequestState` 定义在：

```text
vllm/v1/worker/gpu/states.py
```

其中 `RequestState` 维护：

```text
req_id_to_index: dict[str, int]
num_computed_tokens
num_computed_tokens_np
num_computed_prefill_tokens
prefill_len
```

`BlockTables` 定义在：

```text
vllm/v1/worker/gpu/block_table.py
```

runner 初始化时创建：

```text
self.block_tables = BlockTables(
    block_sizes=[g.block_size for g in kv_cache_groups],
    max_num_reqs=...,
    max_num_batched_tokens=...,
    max_num_blocks_per_group=[...],
    ...
)
```

位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.initialize_kv_cache()`

它和 `req_id_to_index` 必须严格同步：

```text
request_id → req_state_idx → block_table row
```

`InputBatch` 只是本轮 batch 的视图，通过 `idx_mapping` 指向 `req_state_idx`，不是持久状态。

---

## 11. 新请求：overwrite 写入整行

新请求进入 Worker 时会先注册 request 状态，然后写入完整 block ids：

```text
self.req_states.add_request(...)
req_index = self.req_states.req_id_to_index[req_id]
self.block_tables.append_block_ids(
    req_index, new_req_data.block_ids, overwrite=True
)
```

位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.add_requests()`

`overwrite=True` 的语义是：

```text
从 row 的第 0 个 block 开始重写该 request 的 block table。
```

底层 `BlockTables.append_block_ids()`：

```text
start = self.num_blocks.np[i, req_index] if not overwrite else 0
...
self.block_tables[i].stage_write(req_index, start, block_ids)
self.num_blocks.np[i, req_index] = end
```

位置：`vllm/v1/worker/gpu/block_table.py` 中的 `BlockTables.append_block_ids()`

---

## 12. 继续请求：overwrite=False 追加

对已经在 Worker 缓存中的 request，SchedulerOutput 只发送新 block ids。

`GPUModelRunner.update_requests()` 中：

```text
num_computed_tokens_np[req_index] = num_computed_tokens
if req_new_block_ids is not None:
    self.block_tables.append_block_ids(
        req_index, req_new_block_ids, overwrite=False
    )
```

位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.update_requests()`

`overwrite=False` 的语义是：

```text
这个 request 已经有 block table row，从 num_blocks[group, req_index] 之后追加本轮新增 block ids。
```

---

## 13. preemption：释放后作为新请求重新加入

如果请求被 preemption：

```text
Scheduler 侧：
  _free_request_blocks(request)
  request.status = RequestStatus.PREEMPTED
  request.num_computed_tokens = 0
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler._preempt_request()`

Worker 侧：

```text
scheduler_output.preempted_req_ids 被并入 finished_req_ids；
GPUModelRunner.finish_requests() → _remove_request() 释放 req_state_idx；
BlockTables 对应 row 不再被引用。
```

位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.finish_requests()` 与 `_remove_request()`

下次调度时，该请求出现在 `scheduled_new_reqs` 中，worker 用 `overwrite=True` 重写整行 block ids。

原因：

```text
preemption 会释放旧 blocks；
恢复后 KVCacheManager 可能重新分配一批新 blocks；
旧 block table row 已经无效，不能继续 append。
```

---

## 14. request 结束和 req_state_idx 复用

`RequestState.remove_request()` 会：

```text
pop req_id_to_index[req_id]
free_indices.append(req_idx)
```

位置：`vllm/v1/worker/gpu/states.py` 中的 `RequestState.remove_request()`

随后新请求可以复用这个 `req_idx`。由于新请求的 `append_block_ids(..., overwrite=True)` 会从第 0 个 block 开始重写，旧 row 内容不会泄漏。

和旧实现不同，当前 runner 不做 batch 行交换：

```text
InputBatch 每轮按 req_ids 重新构造；
batch row 与 req_state_idx 通过 idx_mapping 解耦；
不需要 clear_row / swap_row / move_row 同步。
```

---

## 15. BlockTables 的结构

`BlockTables` 统一管理所有 KV cache group：

```text
BlockTables
  block_tables[group]：StagedWriteTensor，[max_num_reqs, max_num_blocks]
  num_blocks[group, req]：每个 request 当前有效 block 数
  input_block_tables[group]：本轮 forward 使用的 gathered block table
  slot_mappings[group, token]：本轮每个 group 的 slot mapping
  block_table_ptrs / block_table_strides / block_sizes_tensor：kernel 参数
```

位置：`vllm/v1/worker/gpu/block_table.py` 中的 `BlockTables`

一行 block table 可以理解为：

```text
block_table[req_state_idx] = [block_id_0, block_id_1, block_id_2, ...]
```

`num_blocks[group, req_state_idx]` 表示该 row 当前有效 block 数。

`slot_mappings` 则是本轮 token 级输出，不是 request 级持久状态。

---

## 16. hybrid block：allocation block size 和 kernel block size 可以不同

`block_size` 是 KV manager / cache allocation 的 block size。

`kernel_block_size` 是 attention kernel 实际使用的 block size。

如果二者不同，`AttentionGroup` 会维护：

```text
kernel_block_size
kernel_block_stride
kernel_block_table
kernel_block_offsets
```

对应函数：

```text
map_to_kernel_block_table(...)
map_kv_cache_to_kernel_blocks(...)
```

位置：`vllm/v1/worker/utils.py` 中的 `AttentionGroup`

在构造 metadata 前，`AttentionGroup.build_metadata()` 会用 `_with_kernel_block_table()` 把：

```text
block_table_tensor
```

替换成展开后的 kernel block table：

```text
kernel_block_id = block_id * stride + k
```

其中 `k` 取 `kernel_block_offsets`，`stride` 优先用 `kernel_block_stride`，否则用 `blocks_per_kv_block`。

这解释了为什么：

```text
Scheduler / KVCacheManager 分配的是 allocation block id；
最终给 attention kernel 的 block table 可能是展开后的 kernel block id。
```

---

## 17. prepare_inputs() / prepare_attn() 何时计算 slot mapping

slot mapping 在 `GPUModelRunner.prepare_attn()` 中计算，此时 positions / query_start_loc 已经由 `prepare_inputs()` 准备好。

### 17.1 先把 staged block table 写入 GPU

在 `execute_model()` 中：

```text
self.block_tables.apply_staged_writes()
```

位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.execute_model()`

这一步把本轮 `append_block_ids()` 暂存的 block ids 一次性提交到 GPU block table。

### 17.2 计算 positions / query_start_loc / seq_lens

`prepare_inputs()` 中：

```text
query_start_loc = cumsum(num_scheduled_tokens)
prepare_pos_seq_lens(idx_mapping, query_start_loc, num_computed_tokens, positions, seq_lens)
```

例如本轮每个请求调度 token 数是：

```text
[2, 5, 3]
```

则：

```text
query_start_loc = [0, 2, 7, 10]
positions       = num_computed_tokens[req_state_idx] + 本轮内偏移
```

位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.prepare_inputs()`

### 17.3 gather block table

```text
block_tables = self.block_tables.gather_block_tables(
    input_batch.idx_mapping,
    num_reqs_padded=input_batch.num_reqs_after_padding,
    num_computed_tokens=self.req_states.num_computed_tokens.gpu,
)
```

### 17.4 计算 slot mapping

```text
slot_mappings = self.block_tables.compute_slot_mappings(
    input_batch.idx_mapping,
    input_batch.query_start_loc,
    input_batch.positions,
    num_tokens_padded=input_batch.num_tokens_after_padding,
)
```

输入是：

```text
idx_mapping：batch row → req_state_idx；
query_start_loc：每个 request 在扁平 token batch 中的起止边界；
positions：本轮每个 token 的逻辑序列位置；
num_tokens_padded：输出宽度（含 CUDA graph padding）。
```

输出：

```text
slot_mappings: [num_kv_cache_groups, num_tokens_padded]
```

---

## 18. slot mapping kernel 的核心逻辑

Triton kernel 定义在 `worker/gpu/block_table.py`。

位置：`vllm/v1/worker/gpu/block_table.py` 中的 `_compute_slot_mappings_kernel`

每个 request 一段 token：

```text
start_idx = query_start_loc[batch_idx]
end_idx   = query_start_loc[batch_idx + 1]
```

对每个 token：

```text
position = positions[token_index]
block_index = local_positions // kv_block_size
block_number = block_table[req_state_idx, block_index]
block_offset = local_positions % kv_block_size
slot_id = block_number * kv_block_size + block_offset
```

普通无 CP 情况下：

```text
local_positions = positions
slot_id = block_number * block_size + (position % block_size)
```

这就是最直观的 slot mapping。

kernel 还会检查：

```text
mapping_enabled = slot_mapping_enabled[group]
is_real_req = req_state_idx >= 0
```

如果 group 不启用 slot mapping（例如不需要 per-token 写位的 cache），或该 batch row 是 dummy / padding 请求，则直接写 `PAD_SLOT_ID`，不读 block table row。

---

## 19. Context Parallelism 如何改变 slot mapping

如果启用 PCP / DCP，总 CP world size 会影响 slot 计算。

kernel 中：

```text
virtual_block_size = kv_block_size * CP_SIZE
virtual_block_indices = positions // virtual_block_size
virtual_block_offsets = positions % virtual_block_size
is_local = virtual_block_offsets // CP_INTERLEAVE % CP_SIZE == cp_rank
rounds = virtual_block_offsets // (CP_INTERLEAVE * CP_SIZE)
remainder = virtual_block_offsets % CP_INTERLEAVE
local_offsets = rounds * CP_INTERLEAVE + remainder
local_positions = virtual_block_indices * kv_block_size + local_offsets
local_positions = where(sharded, local_positions, positions)
```

不是本 rank 负责的 token，会写成：

```text
PAD_SLOT_ID
```

位置：`vllm/v1/worker/gpu/block_table.py` 中的 `_compute_slot_mappings_kernel`

所以 CP 下：

```text
逻辑 position 仍然是全局序列位置；
block table row 仍然描述 request 的 KV blocks；
但当前 rank 只负责其中一部分 KV slot；
不属于当前 rank 的 token 在本 rank slot_mapping 中是 PAD_SLOT_ID。
```

---

## 20. padding slot 为什么是 -1

slot mapping kernel 最后会把 unused token 区域填成 `PAD_SLOT_ID`。

kernel 中：

```text
if batch_idx == tl.num_programs(1) - 1:
    actual_num_tokens = query_start_loc[batch_idx]
    store PAD_ID for [actual_num_tokens, max_num_tokens)
```

位置：`vllm/v1/worker/gpu/block_table.py` 中的 `_compute_slot_mappings_kernel`

`get_dummy_slot_mappings()` 也会把整个 buffer 填成 `PAD_SLOT_ID`：

```text
self.slot_mappings.fill_(PAD_SLOT_ID)
```

位置：`vllm/v1/worker/gpu/block_table.py` 中的 `BlockTables.get_dummy_slot_mappings()`

目的：

```text
CUDA graph / padded batch 下，真实 token 后面会有 padded token；
这些 padded token 不能误写 KV cache；
因此 slot_mapping padded 区域必须是 -1 / PAD_SLOT_ID。
```

---

## 21. block table padding 为什么用 null block

CUDA graph 要求形状稳定，所以 request 维度也可能 padding。

`gather_block_tables()` 的 kernel 中：

```text
if batch_idx >= num_reqs:
    store 0 for the whole padded row
```

位置：`vllm/v1/worker/gpu/block_table.py` 中的 `_gather_block_tables_kernel`

`get_dummy_block_tables()` 也会先：

```text
for block_table in self.input_block_tables:
    block_table[:num_rows].zero_()
```

原因：

```text
block 0 是 null block / padding block；
padded request 不应该读到随机历史 KV；
填 0 可以让 padding 行安全。
```

和 slot mapping 的区别：

```text
padded token：slot_mapping = -1，表示不写 KV；
padded request row：block_table = 0，表示读 null block。
```

---

## 22. 两种 slot mapping 视图

slot mapping 计算完后，runner 会调用：

```text
slot_mappings_by_layer = build_slot_mappings_by_layer(slot_mappings, self.kv_cache_config)
```

位置：`vllm/v1/worker/gpu/attn_utils.py` 中的 `build_slot_mappings_by_layer()`

### 22.1 by group：给 metadata builder

`build_attn_metadata()` 内部按 group 取：

```text
block_table = block_tables[i]
slot_mapping = slot_mappings[i]
```

并放进 `CommonAttentionMetadata`。

### 22.2 by layer：给 forward context

`build_slot_mappings_by_layer()`：

```text
for slot_mapping, kv_cache_group in zip(slot_mappings, kv_cache_groups):
    for layer_name in kv_cache_group.layer_names:
        slot_mappings_by_layer[layer_name] = slot_mapping
```

它会进入：

```text
set_forward_context(..., slot_mapping=slot_mappings_by_layer)
```

位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.execute_model()`

attention layer 后续按 `layer_name` 取自己的 slot mapping。

### 22.3 ubatch 情况

如果启用 ubatching，`UBatchRunner.prepare()` 会按 `ubatch_slice.token_slice` 切分：

```text
ubatch_slot_mappings = slot_mappings[:, ubatch_slice.token_slice]
slot_mappings_by_layer.append(
    build_slot_mappings_by_layer(ubatch_slot_mappings, self.kv_cache_config)
)
```

位置：`vllm/v1/worker/gpu/ubatch_utils.py` 中的 `UBatchRunner.prepare()`

这样每个 ubatch 的 forward context 只看到自己的 token slice。

---

## 23. block table / slot mapping 如何进入 CommonAttentionMetadata

`build_attn_metadata()` 会构造 `CommonAttentionMetadata`。

位置：`vllm/v1/worker/gpu/attn_utils.py` 中的 `build_attn_metadata()`

核心字段：

```text
CommonAttentionMetadata(
    query_start_loc=...,
    seq_lens=...,
    num_reqs=...,
    num_actual_tokens=...,
    max_query_len=...,
    max_seq_len=...,
    block_table_tensor=block_table,
    slot_mapping=slot_mapping,
    causal=...,
    is_prefilling=...,
    positions=...,
)
```

对于多个 KV cache group，外层循环按 `kv_cache_gid` 逐组构造：

```text
for i in range(num_kv_cache_groups):
    block_table = block_tables[i]
    slot_mapping = slot_mappings[i]
    ...
```

之后每个 attention group 调用 builder：

```text
attn_group.build_metadata(common_attn_metadata, ubatch_idx, ...)
  → builder.build(common_prefix_len, common_attn_metadata)
```

位置：`vllm/v1/worker/utils.py` 中的 `AttentionGroup.build_metadata()`

同一个 attention group 内的多个 layer 会共享同一份 backend-specific metadata，但 forward context 仍按 layer name 建索引。

---

## 24. block_table_tensor 用于读历史 KV

`block_table_tensor` 回答：

```text
这个 request 的历史上下文分布在哪些物理 KV blocks。
```

backend builder 会把它翻译成自己 kernel 需要的表示。

常见方式：

```text
FlashAttention：直接使用 paged KV block table；
FlashInfer：转成 paged_kv_indptr / paged_kv_indices / paged_kv_last_page_len；
FlexAttention：用 block table 构造 physical-to-logical mapping 和 block mask；
CPU backend：保存 block_table / slot_mapping 并构造 CPU scheduler metadata。
```

这就是为什么 prefix cache 命中的 blocks 也必须进入 block table：

```text
虽然本轮不重算这些 token 的 K/V，
但 attention 仍然要通过 block table 读到它们。
```

---

## 25. slot_mapping 用于写当前 K/V

标准 attention forward 中，会通过 forward context 取出：

```text
attn_metadata
attn_layer
kv_cache
layer_slot_mapping
```

位置：`vllm/model_executor/layers/attention/attention.py` 中的 `get_attention_context()`

如果 backend 的 KV update 不包含在 attention forward 内，则会显式调用：

```text
unified_kv_cache_update(key, value, layer_name)
```

位置：`vllm/model_executor/layers/attention/attention.py` 中的 `unified_kv_cache_update()`

内部会调用：

```text
attn_layer.impl.do_kv_cache_update(attn_layer, key, value, kv_cache, layer_slot_mapping)
```

如果 backend 自己在 forward 内完成 KV cache update，则 `slot_mapping` 通常会作为 backend metadata 的一部分或 impl.forward 的上下文参数被消费。

核心点：

```text
block table 偏读历史 KV；
slot mapping 偏写当前 K/V。
```

---

## 26. GPU runner 的 BlockTables

当前 GPU runner 使用：

```text
vllm/v1/worker/gpu/model_runner.py
vllm/v1/worker/gpu/input_batch.py
vllm/v1/worker/gpu/block_table.py
```

这套 `BlockTables` 的设计偏 GPU-native / staged write：

```text
BlockTables
  block_tables[group]：持久 block table staging tensor
  input_block_tables[group]：本轮 forward 使用的 gathered block table
  slot_mappings[group, token]：本轮每个 group 的 slot mapping
  num_blocks[group, req]：每个 request 当前有效 block 数
```

---

## 27. BlockTables 的 block table 更新路径

新请求加入时：

```text
self.block_tables.append_block_ids(
    req_index, new_req_data.block_ids, overwrite=True
)
```

继续请求如果有新 block ids：

```text
self.block_tables.append_block_ids(
    req_index, req_new_block_ids, overwrite=False
)
```

`append_block_ids()` 内部会：

```text
start = num_blocks[group, req_index]  # overwrite=False
start = 0                             # overwrite=True
写入 staged block table
更新 num_blocks[group, req_index]
```

然后通过：

```text
apply_staged_writes()
```

把 staged writes 应用到 GPU block table。

---

## 28. 如何 gather block tables

`GPUModelRunner.prepare_attn()` 中：

```text
block_tables = self.block_tables.gather_block_tables(
    input_batch.idx_mapping,
    num_reqs_padded=input_batch.num_reqs_after_padding,
    num_computed_tokens=self.req_states.num_computed_tokens.gpu,
)
```

`_gather_block_tables_kernel` 会：

```text
for each group_id, batch_idx:
  if batch_idx >= num_reqs:
      zero out padded row
  else:
      req_idx = idx_mapping[batch_idx]
      copy src_block_table[group_id][req_idx] → input_block_table[group_id][batch_idx]
```

位置：`vllm/v1/worker/gpu/block_table.py` 中的 `_gather_block_tables_kernel`

对 attention backend 来说，最终看到的仍然是：

```text
本轮 batch row → block ids
```

当存在 sliding window group 且传入 `num_computed_tokens` 时，kernel 还会把窗口起点之前的 block 替换成 null block，避免读到已经释放或复用的页。

---

## 29. 如何计算 slot mappings

`GPUModelRunner.prepare_attn()` 中：

```text
slot_mappings = self.block_tables.compute_slot_mappings(
    input_batch.idx_mapping,
    input_batch.query_start_loc,
    input_batch.positions,
    num_tokens_padded=input_batch.num_tokens_after_padding,
)
```

`BlockTables.compute_slot_mappings()` 启动 kernel：

```text
_compute_slot_mappings_kernel[(num_groups, num_reqs + 1)](...)
```

kernel 的维度是：

```text
program_id(0)：KV cache group id
program_id(1)：batch row / padding sentinel
```

核心计算：

```text
req_state_idx = idx_mapping[batch_idx]
positions = pos[token_offsets]
block_indices = local_positions // kv_block_size
block_numbers = block_table[group][req_state_idx, block_indices]
slot_ids = block_numbers * kv_block_size + block_offsets
```

输出形态：

```text
slot_mappings: [num_kv_cache_groups, num_tokens_padded]
```

所以 GPU 路径和 CPU 路径的差异主要是执行设备与工程组织：

```text
GPU：一个 BlockTables 对象统一管理所有 group 的 block table 和 slot_mappings；
CPU：CPUBlockTables 提供同名接口，用 CPU tensor 实现。
```

地址翻译语义不变。

---

## 30. 两套实现的对照

| 维度 | GPU runner | CPU runner |
|---|---|---|
| runner 文件 | `worker/gpu/model_runner.py` | `worker/cpu/model_runner.py` |
| InputBatch 文件 | `worker/gpu/input_batch.py` | `worker/cpu/input_batch.py` |
| block table 文件 | `worker/gpu/block_table.py` | `worker/cpu/block_table.py` |
| block table 对象 | `BlockTables` | `CPUBlockTables` |
| 持久 row | request state index | request state index |
| 本轮 row 映射 | `idx_mapping` gather | `idx_mapping` gather |
| block table 提交 | `apply_staged_writes()` + `gather_block_tables()` | 直接写入 CPU tensor |
| slot mapping 输出 | `slot_mappings[group, token]` | `slot_mappings[group, token]` |
| padding token | kernel 填 `PAD_SLOT_ID` | kernel 填 `PAD_SLOT_ID` |

共同点：

```text
1. Scheduler 仍只分配 blocks；
2. Worker 仍维护 request → block ids；
3. positions 仍是 token 逻辑序列位置；
4. slot mapping 仍是 position + block table 的展开结果；
5. attention backend 仍通过 block table 读历史 KV，通过 slot mapping 写当前 K/V。
```

---

## 31. prefill / decode 下 slot mapping 的差异

`slot_mapping` 的公式不区分 prefill / decode，但输入的 `positions` 和 `query_start_loc` 不同。

### 31.1 纯 prefill

例如两个请求第一次 prefill：

```text
num_computed_tokens = [0, 0]
num_scheduled_tokens = [4, 3]
query_start_loc = [0, 4, 7]
positions = [0, 1, 2, 3, 0, 1, 2]
```

slot mapping 会为 7 个 prompt token 生成 7 个写入位置。

特点：

```text
一次写多个 KV slots；
可能跨多个 logical blocks；
block table 需要覆盖当前 prompt chunk 使用到的 blocks。
```

### 31.2 纯 decode

例如三个请求 decode：

```text
num_computed_tokens = [128, 256, 300]
num_scheduled_tokens = [1, 1, 1]
query_start_loc = [0, 1, 2, 3]
positions = [128, 256, 300]
```

slot mapping 每个 request 通常只有一个新 slot。

特点：

```text
slot_mapping 写当前新 token；
block table 读完整历史上下文；
很多 backend 可以走 decode kernel 或 CUDA graph decode path。
```

### 31.3 chunked prefill

例如 prompt 长度 100，已算 64，本轮继续算 16：

```text
num_computed_tokens = 64
num_scheduled_tokens = 16
positions = [64, 65, ..., 79]
seq_lens = 80
```

slot mapping 只覆盖当前 chunk。

关键点：

```text
chunked prefill 仍然写 KV cache；
中间 chunk 的 KV 写入有效；
是否把本 chunk 末尾 token 作为输出，由 scheduler 根据 request 是否完成 prefill 决定；
block table 随请求推进持续追加或复用 blocks。
```

---

## 32. spec decode / lookahead 如何影响 block table 和 slot mapping

Spec decode 会让一次调度包含：

```text
target token + draft tokens + bonus token / lookahead slots
```

Scheduler 会通过 `num_lookahead_tokens` 给 KV manager 预留额外 slots。

位置：`vllm/v1/core/kv_cache_manager.py` 中的 `KVCacheManager.allocate_slots()`

`allocate_slots()` 注释中明确：

```text
new includes unverified draft tokens
lookahead = num_lookahead_tokens
```

影响：

```text
1. block table 可能包含为 draft / lookahead 分配的 blocks；
2. slot mapping 可以为本轮调度的 draft token 计算写入位置；
3. lookahead 预留的是后续可能使用的 KV 空间，不一定对应本轮普通 attention 输入；
4. 最终只有 accepted tokens 推进请求状态；
5. rejected draft 对应的 token 进度会在 scheduler update / output update 阶段修正。
```

在 `prepare_inputs()` 中，如果有 spec decode：

```text
num_draft_tokens_per_req[req] = len(draft_token_ids)
num_bonus_tokens = model_state.num_new_sampled_tokens_per_step
cu_num_logits = cumsum(num_draft_tokens_per_req + num_bonus_tokens)
logits_indices = combine_sampled_and_draft_tokens(...)
```

位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.prepare_inputs()`

注意：

```text
scheduled_spec_decode_tokens 不直接进入普通 attention kernel；
它先影响 input_ids / positions / logits_indices，
再间接影响 attention metadata 和 slot mapping。
```

---

## 33. KV connector / external KV load 如何影响映射

KV connector 可能让某些 tokens 的 KV 来自远端，而不是本地 forward 计算。

Scheduler 中会计算：

```text
num_external_computed_tokens
load_kv_async
```

如果需要远端 load：

```text
load_kv_async = True
num_new_tokens = 0
```

但仍然会调用：

```text
KVCacheManager.allocate_slots(..., num_external_computed_tokens=...)
```

这意味着：

```text
远端 KV 最终也要落到本地 KV cache blocks；
这些 block ids 也会进入 block table；
后续 attention 统一通过 block table 读取，不关心 KV 是本地算的还是远端 load 的。
```

如果 async load 尚未完成，请求会进入：

```text
WAITING_FOR_REMOTE_KVS
```

KV load 失败时，Scheduler 会根据 invalid blocks 调整 computed token 数，触发重算或失败处理。

---

## 34. sliding window / skipped blocks 对 block table 的影响

`allocate_slots()` 在分配新 blocks 前会先调用：

```text
remove_skipped_blocks(request.request_id, total_computed_tokens)
```

位置：`vllm/v1/core/kv_cache_manager.py` 中的 `KVCacheManager.remove_skipped_blocks()`

注释说明：

```text
Free the blocks that are skipped during the attention computation
(e.g., tokens outside the sliding window).
```

这意味着：

```text
对 sliding window attention，过早位置的 KV block 可能被移除或替换成 null block；
block table 不一定保留从 position 0 开始的所有历史 blocks；
backend / cache coordinator 会保证可见窗口内的 block table 语义正确。
```

`gather_block_tables()` 还会在 sliding window group 下主动把窗口起点之前的 block 替换成 null block。

文档层面可以这样理解：

```text
block table 表示“当前 attention 还需要、且本地持有的 blocks”；
不是请求从出生以来所有 blocks 的永久日志。
```

---

## 35. CUDA graph padding 的完整图景

CUDA graph 需要稳定 shape，因此会产生两类 padding：

```text
request 维度 padding：num_reqs → num_reqs_after_padding
token 维度 padding：num_tokens → num_tokens_after_padding
```

`prepare_inputs()` 中：

```text
num_tokens_after_padding = max(num_tokens, batch_desc.num_tokens)
num_reqs_padded = batch_desc.num_reqs or num_reqs
```

对应安全填充值：

```text
padded request rows：block_table 填 0（null block）；
padded token entries：slot_mapping 填 -1 / PAD_SLOT_ID；
is_prefilling 只按真实 request 构造；
query_start_loc padding：保持非递减（剩余行填 num_tokens）。
```

目的：

```text
padding token 不写 KV cache；
padding request 不读随机 block；
CUDA graph replay 时不会因为旧数据污染 attention。
```

---

## 36. Encoder-only / cross-attention 的特殊性

不是所有 attention 都使用普通 decoder paged KV cache。

### 36.1 encoder-only

`EncoderOnlyAttention.get_kv_cache_config()` 返回 `None`：

```text
Encoder-only attention is prefill-only and keeps no autoregressive KV cache.
```

位置：`vllm/model_executor/layers/attention/encoder_only_attention.py` 中的 `EncoderOnlyAttention.get_kv_cache_config()`

因此 encoder-only layer 不产生 KV cache spec，也不进入任何 KV cache group。

它的 metadata 仍会被构造，只是 builder 会强制：

```text
new_common_attn_metadata.causal = False
```

位置：`vllm/model_executor/layers/attention/encoder_only_attention.py` 中的 `EncoderOnlyAttentionBuilder.build()`

### 36.2 cross-attention

cross-attention 的 slot mapping 不是普通 decoder token 的 slot mapping，而是 encoder KV cache 的 slot mapping：

```text
CrossAttentionBuilder.build()
  → causal = False
  → max_seq_len = max(encoder_seq_lens_cpu)
  → seq_lens = encoder_seq_lens
  → _get_cross_slot_mapping(...)
  → attn_metadata.slot_mapping = slot_mapping
```

位置：`vllm/model_executor/layers/attention/cross_attention.py` 中的 `CrossAttentionBuilder.build()` 与 `_get_cross_slot_mapping()`

所以不要把 decoder self-attention 的 block table 语义机械套到所有 attention 类型。

---

## 37. 一个具体地址翻译例子

假设：

```text
block_size = 16
request A 的 block_table row = [10, 25, 7]
本轮 positions = [30, 31, 32]
```

计算：

```text
position 30:
  logical_block_index = 30 // 16 = 1
  block_id = block_table[A, 1] = 25
  block_offset = 30 % 16 = 14
  slot_id = 25 * 16 + 14 = 414

position 31:
  logical_block_index = 1
  block_id = 25
  block_offset = 15
  slot_id = 415

position 32:
  logical_block_index = 2
  block_id = 7
  block_offset = 0
  slot_id = 112
```

所以本轮 slot mapping 是：

```text
[414, 415, 112]
```

如果这是 prefill 跨 block 边界，slot mapping 会自然跨到下一个 block；如果是 decode token，它通常只映射到当前最后一个 block 的某个 offset。

---

## 38. 一个 prefix cache 例子

假设：

```text
block_size = 16
prompt 长度 = 80
prefix cache 命中前 64 tokens
本轮需要重新计算 position 64..79
```

那么：

```text
prefix cache hit blocks 可能是 logical blocks 0..3
新计算 tokens 使用 logical block 4
block table row 可能类似：[cached_b0, cached_b1, cached_b2, cached_b3, new_b4]
slot_mapping 只覆盖本轮 positions 64..79
```

关键点：

```text
命中的 blocks 进入 block table；
但命中的 tokens 不进入本轮 slot_mapping；
slot_mapping 只描述本轮 scheduled tokens。
```

---

## 39. 一个 chunked prefill 例子

假设：

```text
block_size = 16
prompt 长度 = 100
第一轮调度 64 tokens
第二轮调度 32 tokens
```

第一轮：

```text
num_computed_tokens = 0
positions = 0..63
slot_mapping 写 logical blocks 0..3
```

第二轮：

```text
num_computed_tokens = 64
positions = 64..95
slot_mapping 写 logical blocks 4..5
```

此时：

```text
block table row 已经包含第一轮 blocks；
如果第二轮需要新 blocks，SchedulerOutput 会发送 new_block_ids；
worker append_block_ids 后，slot mapping 才能把 positions 64..95 映射到正确 physical blocks。
```

第二轮如果不是最后 prefill chunk，其 KV 写入仍然有效，只是本轮末尾 token 不作为最终输出。

---

## 40. 一个 spec decode 例子

假设某 decode request 已经完成 100 tokens，本轮验证 4 个 draft tokens：

```text
num_computed_tokens = 100
num_scheduled_tokens = 5  # target + 4 draft
positions = [100, 101, 102, 103, 104]
```

slot mapping 会给 5 个 token 都计算潜在写入位置。

如果 draft 全部接受：

```text
请求进度可以推进到 105；
这些 slot 都成为有效 KV。
```

如果只接受 2 个 draft：

```text
请求最终逻辑进度会修正；
后续 scheduler / KV manager 会按接受数量处理；
被拒绝 draft 对应的乐观状态不会作为最终输出继续推进。
```

所以：

```text
slot mapping 可以为本轮调度的 draft token 分配物理位置；
lookahead 只保证后续 speculative 路径有可用 KV 空间；
请求最终状态由 accepted tokens 决定。
```

---

## 41. 容易疑惑的点

### 41.1 block table 是每轮重新构造的吗？

不是完全重新构造。

`BlockTables` 持久保存每个 active request 的 block table row：

```text
新请求 append_block_ids(overwrite=True)；
继续请求 append_block_ids(overwrite=False)；
本轮 forward 前 gather_block_tables() 按 idx_mapping 生成本轮 batch block table。
```

### 41.2 slot mapping 是持久状态吗？

不是请求级持久状态。

slot mapping 是每轮根据当前：

```text
positions + query_start_loc + block table
```

计算出来的 token 级映射。它只描述本轮 scheduled tokens。

### 41.3 block id 和 slot id 是一回事吗？

不是。

```text
block_id：KV cache 页号；
slot_id：KV cache token 位置号。
slot_id = block_id * block_size + offset。
```

### 41.4 为什么 block table 里可能有 prefix cache blocks？

因为 prefix cache 命中的 blocks 是当前 request 的历史上下文。

即使不重算，也必须通过 block table 让 attention 读到它们。

### 41.5 为什么 padded slot 要填 -1？

因为 padded token 不应该写 KV cache。

`-1` / `PAD_SLOT_ID` 是告诉 KV update kernel：

```text
跳过这个 token。
```

### 41.6 为什么 padded block table row 要填 0？

因为 `0` 是 `NULL_BLOCK_ID` / null block。

padded request 不应该读到随机 block，填 null block 可以让 padded row 安全。

### 41.7 为什么有 group 视图和 layer 视图两份 slot mapping？

因为 metadata builder 按 KV cache group 工作，而 forward context / attention layer 按 layer name 查找。

它们是同一批 tensor 的不同索引视图：

```text
group 视图：给 metadata builder；
layer 视图：给 Attention.forward / KV update。
```

### 41.8 CP 下为什么有些 slot 是 PAD_SLOT_ID？

Context parallelism 下，一个 token 的 KV 只属于某个 CP rank。

对其他 rank 来说，它不是本地 KV slot，所以 slot mapping 写 `PAD_SLOT_ID`。

### 41.9 kernel_block_size 和 block_size 为什么会不同？

KV manager 的 allocation block size 是内存管理单位；attention kernel 可能只支持某些 block size。

hybrid block 会把一个 allocation block 展开成多个 kernel block。

### 41.10 slot mapping 是否决定 attention 能看多长历史？

不完全是。

```text
slot_mapping：本轮 token 写到哪里；
seq_lens / query_start_loc：本轮 query 能看多长上下文；
block_table：这些上下文分布在哪些 blocks；
mask / backend metadata：哪些 token 可见。
```

所以 attention 可见性不是只由 slot mapping 决定。

### 41.11 block table row 的顺序是否等于 request 到达顺序？

不保证。

row 顺序由 `req_state_idx` 分配决定，可能因为：

```text
请求结束；
req_state_idx 复用；
CUDA graph padding；
ubatching；
```

而变化。batch 本轮的行顺序则由 `sort_batch_req_ids()` 决定。

### 41.12 block table 中的 block id 是否一定连续？

不一定。

物理 block 来自 block pool，可能因为复用、prefix cache、preemption、sliding window、connector load 等原因不连续。

连续的是逻辑 block index，不是物理 block id。

---

## 42. 调试入口

如果要调试 slot mapping / block table，建议按这条顺序看：

```text
1. Scheduler.schedule()
   看 num_scheduled_tokens、req_to_new_blocks、scheduled_new_reqs、scheduled_cached_reqs。

2. KVCacheManager.allocate_slots()
   看 prefix cache / external KV / new / lookahead 分别分配了哪些 blocks。

3. SchedulerOutput
   看 NewRequestData.block_ids 和 CachedRequestData.new_block_ids。

4. GPUModelRunner.add_requests() / update_requests()
   看 req_state 的 num_computed_tokens / prefill_len 与 block ids 是否更新正确。

5. BlockTables.append_block_ids() / apply_staged_writes()
   看 request row 到 block ids 是否写入正确。

6. GPUModelRunner.prepare_inputs()
   看 idx_mapping、query_start_loc、positions、seq_lens。

7. BlockTables.gather_block_tables() / compute_slot_mappings()
   看 block_tables 和 slot_mappings 是否和 positions / block table 对齐。

8. build_slot_mappings_by_layer()
   看 by_gid / by_layer 是否切到正确 group / layer。

9. model_state.prepare_attn() / build_attn_metadata()
   看 CommonAttentionMetadata 中 block_table_tensor / slot_mapping。

10. get_attention_context(layer_name)
    看 attention layer 取到的 metadata、kv_cache、layer_slot_mapping。

11. backend impl.forward() / do_kv_cache_update()
    看 backend 如何消费 block table / slot mapping。
```

常看位置：

```text
vllm/v1/core/sched/scheduler.py 的 Scheduler.schedule()
vllm/v1/core/kv_cache_manager.py 的 KVCacheManager.allocate_slots()
vllm/v1/worker/gpu/model_runner.py 的 GPUModelRunner.prepare_inputs()
vllm/v1/worker/gpu/model_runner.py 的 GPUModelRunner.prepare_attn()
vllm/v1/worker/gpu/block_table.py 的 BlockTables
vllm/v1/worker/gpu/attn_utils.py 的 build_slot_mappings_by_layer()
vllm/v1/worker/gpu/attn_utils.py 的 build_attn_metadata()
vllm/model_executor/layers/attention/attention.py 的 get_attention_context()
```

---

## 43. 最终可以记成一张表

| 阶段 | 主要函数 / 类 | 核心产物 | 作用 |
|---|---|---|---|
| KV block 分配 | `KVCacheManager.allocate_slots()` | `KVCacheBlocks` | 为 request 分配 / 复用物理 KV blocks |
| 调度输出 | `SchedulerOutput` | `block_ids` / `new_block_ids` | 把 block ids 从 Scheduler 传给 Worker |
| 持久状态更新 | `GPUModelRunner.add_requests()` / `update_requests()` | `RequestState` 状态、`BlockTables` row | 更新 Worker 侧请求状态 |
| block table | `BlockTables` | `block_tables` / `input_block_tables` | 保存 request row → block ids |
| GPU 提交 | `apply_staged_writes()` | GPU block table tensor | 把 block table 拷到 GPU |
| token 位置计算 | `prepare_inputs()` | `positions` / `query_start_loc` | 得到本轮 token 的逻辑位置和边界 |
| slot 计算 | `compute_slot_mappings()` | `slot_mapping` | 把本轮 token 映射到 KV slot |
| metadata 构造 | `build_attn_metadata()` | `CommonAttentionMetadata` | 把 block table / slot mapping 交给 backend builder |
| forward 上下文 | `set_forward_context()` | `slot_mapping by layer` | attention layer 按 layer 取 slot mapping |
| attention 执行 | backend impl | KV read/write + attention output | 用 block table 读历史 KV，用 slot mapping 写当前 KV |

---

## 44. 总结

slot mapping 和 block table 的完整链路可以压缩成：

```text
Scheduler 决定本轮跑哪些 token
  → KVCacheManager 分配 / 复用物理 KV blocks
  → SchedulerOutput 携带 block ids
  → Worker 持久保存 request 的 block table row
  → prepare_inputs 计算 positions / query_start_loc / seq_lens
  → BlockTables kernel 计算 token 级 slot_mapping
  → build_attn_metadata 把 block_table + slot_mapping 给 backend
  → set_forward_context 把 layer 级 slot_mapping 给 Attention.forward
  → backend 用 slot_mapping 写 K/V，用 block_table 读历史 K/V
```

如果只记一句话：

```text
block table 是 request 到 KV page 的映射，slot mapping 是本轮 token 到 KV slot 的映射；前者让 attention 找到历史上下文，后者让当前 token 的 K/V 写到正确位置。
```

再压缩成最小心智模型：

```text
Scheduler 分 block；
RequestState / BlockTables 记 block table；
prepare_inputs 算 position；
BlockTables 算 slot；
metadata builder 组织给 backend；
attention kernel 按这些地址读写 KV cache。
```
