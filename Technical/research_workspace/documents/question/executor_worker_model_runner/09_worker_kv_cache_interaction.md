# 09. Worker / ModelRunner 如何使用 KV Cache？

源码位置：

- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/input_batch.py`
- `vllm/v1/worker/gpu/block_table.py`
- `vllm/v1/worker/gpu/attn_utils.py`
- `vllm/v1/worker/gpu/states.py`
- `vllm/v1/worker/gpu/kv_connector.py`
- `vllm/v1/worker/gpu_worker.py`
- `vllm/v1/core/sched/scheduler.py`
- `vllm/v1/core/sched/output.py`
- `vllm/v1/outputs.py`

本问题关注：Scheduler 已经把请求调度好并分配了 KV block 后，Worker / ModelRunner 如何真正使用这些 KV cache；block table 如何映射到请求；slot mapping 如何写入 attention kernel；prefix cache / external KV / lookahead / encoder cache 对 KV 使用有什么影响；KV connector 如何把远端 KV 的 load/save、finished_recving、finished_sending 穿过执行链路。

---

## 1. 一句话回答

Scheduler 决定 **要不要给请求分配 KV block**，Worker / ModelRunner 决定 **这些 block 在本轮 forward 里怎么被使用**。

核心关系可以概括成：

```text
Scheduler：
  分配 block，决定哪些请求本轮能跑。

Worker / ModelRunner：
  维护 BlockTables，构造 slot mapping，
  把 KV block 交给 attention backend，
  并在 KV connector / prefix cache / external KV / lookahead 场景下处理特殊状态。
```

Worker 侧实际关心的是：

```text
1. 请求的 block_ids 是什么，追加到哪一行；
2. 当前 batch 里的每个请求对应哪个 req_state_idx；
3. 每个 token 应该写入 KV cache 的哪个 slot；
4. 新 block 是否需要 zero；
5. CoW block copy 是否需要在 forward 前应用；
6. prefix cache / external KV / lookahead 该如何影响本轮执行；
7. KV connector 的 load / save / finished_recving / finished_sending / invalid_block_ids 如何贯穿执行。
```

---

## 2. KV cache 在 Worker 侧的总体结构

Worker / ModelRunner 侧的 KV cache 使用大致分成三层：

```text
1. 底层 KV cache tensor
   → initialize_kv_cache() 中 init_kv_cache() 分配的 GPU cache 物理内存。

2. BlockTables
   → 把 req_state_idx 映射到每个 KV cache group 的 block ids。

3. slot mapping / attention metadata
   → 把每个 token 映射到 KV cache 的具体写入 slot，供 attention backend 使用。
```

对应主链路：

```text
Scheduler 选出请求
  → 分配 block ids
  → Worker 通过 append_block_ids() 写入 BlockTables
  → prepare_inputs() 计算 positions / logits_indices
  → prepare_attn() 计算 block tables / slot mappings
  → model_state.prepare_attn() 组装 attention metadata
  → forward 时 attention backend 使用 block table + slot mapping
```

---

## 3. KV cache 初始化发生在哪里

### 3.1 Worker 先加载模型，再初始化 KV cache

在 `GPUWorker.initialize_from_config()` 中，KV cache 的初始化由：

```python
self.model_runner.initialize_kv_cache(
    kv_cache_config, kv_cache_allocation_context=allocation_context
)
```

完成。

位置：`GPUWorker.initialize_from_config`（`vllm/v1/worker/gpu_worker.py`）

这里的顺序是：

```text
1. 更新 cache_config.num_gpu_blocks；
2. 记录 kv_cache_layout / hash_block_size / cache_hit_alignment_tokens；
3. ensure_kv_transfer_initialized()；
4. 取出 kv transfer 或标准分配器的 memory pool context；
5. 调用 model_runner.initialize_kv_cache()；
6. 如果 needs_kv_cache_zeroing，再调用 model_runner._init_kv_zero_meta()。
```

`GPUModelRunner.initialize_kv_cache()` 负责与 KV cache 布局相关的一切：

```text
init_attn_backend() → attn_groups / kernel_block_sizes
构造 BlockTables
构造 UBatchRunner / ModelCudaGraphManager
init_kv_cache() → 分配 KV cache tensor 并 bind 到 attention layer
model_state.initialize_kv_cache()
get_kv_connector() → NO_OP_KV_CONNECTOR 或 ActiveKVConnector
```

如果是 profiling，`self.kv_connector` 固定为 `NO_OP_KV_CONNECTOR`，避免 profiling 阶段触发真实传输。

### 3.2 KV zero metadata

为了避免新分配 block 里有脏数据，Worker 会在外层预先构造：

```python
self.model_runner._init_kv_zero_meta()
```

位置：`GPUWorker.initialize_from_config`、`GPUModelRunner._init_kv_zero_meta`

它创建 `KVBlockZeroer`：

```python
self.kv_block_zeroer = KVBlockZeroer(
    self.device,
    attn_groups_iter=(g for groups in self.attn_groups for g in groups),
    kernel_block_sizes=self.kernel_block_sizes,
    static_forward_context=self.compilation_config.static_forward_context,
    num_blocks=self.kv_cache_config.num_blocks,
)
```

之后真正需要 zero 的 block id 会通过：

```python
self.kv_block_zeroer.zero_block_ids(scheduler_output.new_block_ids_to_zero)
```

位置：`GPUModelRunner.update_requests`

结合 `GPUModelRunner.update_requests()` 中：

```python
if scheduler_output.new_block_ids_to_zero:
    assert self.kv_block_zeroer is not None
    self.kv_block_zeroer.zero_block_ids(scheduler_output.new_block_ids_to_zero)
if scheduler_output.kv_cache_block_copies:
    copy_kv_cache_blocks_inplace(
        self.kv_caches,
        self.kv_cache_config.num_blocks,
        scheduler_output.kv_cache_block_copies,
    )
```

可以理解为：

```text
Scheduler 分配了新 block；
Worker 在真正使用前清零这些 block；
如果存在 partial-hit / CoW block copy，再在 forward 前执行 KV block copy。
```

---

## 4. KV block 如何映射到请求

### 4.1 请求状态保存的 KV 相关字段

在 Worker 侧，每个请求的 `RequestState`（`vllm/v1/worker/gpu/states.py`）保存与 KV 使用相关的进度：

```python
num_computed_tokens: StagedWriteTensor
num_computed_tokens_np: np.ndarray  # 乐观 CPU 镜像
num_computed_prefill_tokens: np.ndarray
```

`RequestState` 不再保存 `block_ids`；block ids 由 `BlockTables` 按 `req_state_idx` 维护。

### 4.2 BlockTables

`BlockTables`（`vllm/v1/worker/gpu/block_table.py`）按 KV cache group 维护 block table：

```python
self.block_tables = BlockTables(
    block_sizes=[g.block_size for g in kv_cache_groups],
    max_num_reqs=self.max_num_reqs,
    max_num_batched_tokens=self.max_num_tokens,
    max_num_blocks_per_group=max_num_blocks_per_group,
    device=self.device,
    slot_mapping_enabled=[g.uses_slot_mapping for g in kv_cache_groups],
    dcp_sharded=[g.dcp_sharded for g in kv_cache_groups],
    sliding_window_reach=[g.sliding_window_reach for g in kv_cache_groups],
    cp_size=self.dcp_size,
    cp_rank=self.dcp_rank,
    cp_interleave=self.cp_interleave,
)
```

位置：`GPUModelRunner.initialize_kv_cache`

它的作用是：

```text
把 req_state_idx → block ids 的关系组织成 attention backend 可用的 block table，
再按 batch 的 idx_mapping gather 成 forward 用的 block table。
```

### 4.3 add_requests 时写入 block ids

当请求被加入时：

```python
self.block_tables.append_block_ids(
    req_index, new_req_data.block_ids, overwrite=True
)
```

位置：`GPUModelRunner.add_requests`

这一步非常关键，意味着：

```text
请求不是直接拿着“block ids 列表”去 forward，
而是先进入 BlockTables，再由 attention metadata 读取。
```

新增或更新的 block 先 stage，随后在 `execute_model()` 中统一落地：

```python
self.block_tables.apply_staged_writes()
```

### 4.4 update_requests 时追加 block ids

已有请求本轮新分配的 block 通过：

```python
self.block_tables.append_block_ids(
    req_index, req_new_block_ids, overwrite=False
)
```

追加到对应行；删除请求时，`req_states.remove_request()` 释放 slot，该 slot 可被后续请求复用。

这说明 block table 是 batch 维护过程的一部分，不是独立静态表。

---

## 5. slot mapping 是什么

`slot mapping` 是 attention kernel 真正使用的“token → KV cache slot”映射。

### 5.1 compute_slot_mappings 的入口

在 `prepare_attn()` 中：

```python
slot_mappings = self.block_tables.compute_slot_mappings(
    input_batch.idx_mapping,
    input_batch.query_start_loc,
    input_batch.positions,
    num_tokens_padded=input_batch.num_tokens_after_padding,
)
```

位置：`GPUModelRunner.prepare_attn`

这一步把：

```text
block table + 每个 token 的 position
```

转成：

```text
slot mapping
```

供 attention backend 使用。padding 位置填 `PAD_SLOT_ID`。

### 5.2 slot mapping 在 attention metadata 里被使用

随后 `build_slot_mappings_by_layer()` 把每个 KV cache group 的 slot mapping 展开到该 group 的所有 layer，再进入 `CommonAttentionMetadata`：

```python
slot_mappings_by_layer = build_slot_mappings_by_layer(
    slot_mappings, self.kv_cache_config
)
```

位置：`GPUModelRunner.execute_model`、`build_slot_mappings_by_layer`（`vllm/v1/worker/gpu/attn_utils.py`）

也就是说：

```text
block table 是请求级结构；
slot mapping 是 token 级结构；
attention backend 最终消费两者。
```

---

## 6. 为什么 attention backend 需要 block table + slot mapping

attention backend 需要知道：

```text
1. 当前 token 的 KV 应写到哪里；
2. 当前 query 应读取哪些历史 KV blocks；
3. prefix / cascade / sliding window 应该如何解释这些 blocks。
```

因此 `CommonAttentionMetadata`（`vllm/v1/attention/backend.py`）包含：

```text
query_start_loc / query_start_loc_cpu
seq_lens
block_table_tensor
slot_mapping
max_query_len / max_seq_len
dcp_local_seq_lens
positions
is_prefilling
seq_lens_cpu_upper_bound
rswa_prefix_lens
```

位置：`build_attn_metadata`（`vllm/v1/worker/gpu/attn_utils.py`）

attention backend 不是自己推断 block 关系，而是直接消费这份 metadata。

---

## 7. Prefix cache 在 Worker 侧怎么体现

Prefix cache 的结果并不直接等于“本轮少算多少 token”，而是先体现在 Scheduler 里：

```text
prefix cache 命中 → num_computed_tokens 增加 → allocate_slots 时复用已有 blocks。
```

Worker 侧主要消费的是已经确定的 block ids 和 computed token 数。

### 7.1 请求状态里保存 num_computed_tokens

在 `RequestState` 中：

```python
self.num_computed_tokens = StagedWriteTensor(...)
self.num_computed_tokens_np = np.zeros(...)
```

位置：`vllm/v1/worker/gpu/states.py`

`add_requests()` / `update_requests()` 把它同步成本轮 Scheduler 给出的值。

### 7.2 prepare_inputs 里用它计算 positions 和 seq_lens

```python
prepare_pos_seq_lens(
    idx_mapping,
    query_start_loc,
    self.req_states.num_computed_tokens.gpu,
    self.input_buffers.positions,
    self.input_buffers.seq_lens,
)
```

位置：`GPUModelRunner.prepare_inputs`、`prepare_pos_seq_lens`（`vllm/v1/worker/gpu/input_batch.py`）

因此 prefix cache 的影响最终表现为：

```text
当前 token 位置从 num_computed_tokens 继续往后排；
已经复用的历史 KV 不需要重新写；
block table 里已有的 block 继续使用。
```

### 7.3 partial prompt / chunked prefill 也依赖它

如果只是部分 prompt 被本轮计算，`num_computed_tokens` 和 `prefill_len` 的关系会决定：

```text
当前请求处于 prefill 还是 decode（is_prefilling_np）；
query positions 和 slot mapping 怎么算；
哪些 token 需要 sample（cu_num_logits / logits_indices）。
```

---

## 8. external KV / KV connector 如何影响 Worker

### 8.1 KV connector 的职责

`vllm/v1/worker/gpu/kv_connector.py` 把 KV transfer 的生命周期封装到执行链路里。

核心接口（`KVConnector`）：

```text
handle_preemptions()
pre_forward()
finish_forward()
post_forward()
finalize_step()
no_forward()
poll() / next_poll_time()
transfer_results_taker()
add_kv_checksums()
```

`ActiveKVConnector` 是真实实现，`NO_OP_KV_CONNECTOR` 是未配置 KV transfer 时的空实现。

### 8.2 forward 前绑定 metadata

```python
kv_connector_metadata = scheduler_output.kv_connector_metadata
assert kv_connector_metadata is not None
self.kv_connector.bind_connector_metadata(kv_connector_metadata)
self._pending_load_kwargs = self._build_load_kwargs(
    scheduler_output, input_batch, attn_metadata
)
```

位置：`ActiveKVConnector.pre_forward`

这说明：

```text
Scheduler 已经决定 KV transfer 相关元信息；
Worker 在 forward 前把这份 metadata 绑定到连接器。
```

同步加载（`has_sync_kv_loads`）会在 forward 前启动；异步加载则留到 `post_forward()` 再启动，避免占用关键路径。

### 8.3 forward 后收尾

```python
transfer_results = self.kv_connector.get_transfer_results(finished_req_ids)
output = self._build_transfer_output(transfer_results)
output.kv_connector_worker_meta = (
    self.kv_connector.build_connector_worker_meta()
)
output.kv_connector_stats = self.kv_connector.get_kv_connector_stats()
output.kv_cache_events = self.kv_connector.get_kv_connector_kv_cache_events()
...
if not defer_finalize:
    self.kv_connector.clear_connector_metadata()
```

位置：`ActiveKVConnector.post_forward`

所以 KV connector 的输出最终会被塞进 `ModelRunnerOutput.kv_connector_output`，然后传回 Scheduler。`KVConnectorOutput` 还带有：

```text
finished_sending / finished_recving
failed_recving / invalid_block_ids
kv_connector_stats / kv_cache_events / kv_connector_worker_meta
mrope_position_deltas
expected_finished_count
kv_checksums
```

位置：`vllm/v1/outputs.py`，`KVConnectorOutput`

### 8.4 轮询完成的传输

当 connector 支持 transfer polling 时，`post_forward()` 会先把已完成的 transfer 结果暂存，等输出真正取用时再挂上去：

```python
if self._polls:
    self._hold_transfer_results(output)
    output = KVConnectorOutput()
```

位置：`ActiveKVConnector.post_forward`

`poll()` 在两次 step 之间被 Worker 调用，把新完成的结果追加到暂存队列；`transfer_results_taker()` 返回的函数在 `AsyncOutput.get_output()` 中把它们合并到 `ModelRunnerOutput`。

---

## 9. 什么是 no_forward

当本轮没有可执行 token，但仍然需要 KV transfer 维护时，会走：

```python
self.kv_connector.no_forward(scheduler_output)
```

位置：`GPUModelRunner.execute_model`

`ActiveKVConnector.no_forward()` 内部会：

```text
pre_forward()
finish_forward()
post_forward(finished_req_ids)
```

也就是说：

```text
即使没有 forward，也要给 KV connector 一个执行机会：
绑定 metadata、启动加载、回收 finished_sending / finished_recving / invalid_block_ids 等输出。
```

0-token step 和所有 DP rank 都无 token 的 step 都会走这条路径，随后再合并 EC connector 在无 forward 时的输出：

```python
empty_output = self.kv_connector.no_forward(scheduler_output)
output = self._merge_ec_connector_no_forward(scheduler_output, empty_output)
return self.kv_connector.add_kv_checksums(output)
```

位置：`GPUModelRunner.execute_model`、`GPUModelRunner._merge_ec_connector_no_forward`

这在以下场景很常见：

```text
- 只有 KV transfer 在推进；
- 0-token step；
- 某些请求本轮只需要收尾，不需要模型计算。
```

---

## 10. KV connector 和 execute_model 的关系

在 `GPUModelRunner.execute_model()` 里：

```python
with set_forward_context(...):
    self.kv_connector.pre_forward(
        scheduler_output, input_batch, attn_metadata=attn_metadata
    )
    model_output = self.model(**model_inputs)
self.kv_connector.finish_forward()
```

位置：`GPUModelRunner.execute_model`

这说明 KV connector 是包在 forward 周围的上下文，不是 forward 后单独补一次。

### 10.1 defer finalize

如果启用了 speculative decoding，会在采样阶段设置：

```python
defer_kv_finalize = self.speculator is not None
model_runner_output.kv_connector_output = self.kv_connector.post_forward(
    finished_req_ids, defer_finalize=defer_kv_finalize
)
```

位置：`GPUModelRunner.sample_tokens`

原因是：

```text
draft model 可能也要写 KV；
所以 connector finalize 要延后到 draft 之后。
```

### 10.2 finalize_step()

只有 `defer_finalize=True` 的 spec decode 场景，sample 阶段才会在 drafter 之后调用：

```python
if defer_kv_finalize:
    self.kv_connector.finalize_step()
```

位置：`GPUModelRunner.sample_tokens`、`ActiveKVConnector.finalize_step`

它会：

```text
wait_for_save()
clear_connector_metadata()
```

非 spec decode 场景下，`post_forward()` 的 `not defer_finalize` 分支会直接完成 `wait_for_save()` 和 `clear_connector_metadata()`。

---

## 11. async load KV 的特殊路径

Scheduler 在 waiting 阶段如果发现外部 KV 命中并且可以异步 load，会令请求进入：

```text
WAITING_FOR_REMOTE_KVS
```

并且本轮可能 `num_new_tokens = 0`。

Worker 侧对应行为是：

```text
不一定 forward，但要保留 block / connector 状态；
等待 finished_recving 后再恢复请求。
```

对应 `SchedulerOutput` 会携带：

```text
kv_connector_metadata
finished_req_ids
has_sync_kv_loads
has_pending_kv_transfers
```

Worker / ModelRunner 通过 KV connector 把这条链路串起来：同步 load（`has_sync_kv_loads`）在 `pre_forward()` 阶段启动；异步 load 在 `post_forward()` 阶段启动，并在后续 step 通过 `poll()` / `transfer_results_taker()` 收集结果。0-token step 调用 `no_forward()`。

Scheduler 侧在 `update_from_output()` 处理到 `finished_recving` 后，先把请求 ID 记入 `finished_recving_kv_req_ids`；后续调度时 `_handle_blocked_waiting_request()` 检查到该 ID 才会调用 `_update_waiting_for_remote_kv()`，把请求从 `WAITING_FOR_REMOTE_KVS` 恢复到可调度状态。

位置：`Scheduler.update_from_output`、`Scheduler._handle_blocked_waiting_request`、`Scheduler._update_waiting_for_remote_kv`（`vllm/v1/core/sched/scheduler.py`）

---

## 12. 新 block zero 和 CoW copy 为什么要放在 Worker 侧

`Scheduler` 只知道应该分配哪些 block、哪些 block 需要复制，不负责真正操作 GPU KV cache memory。

Scheduler 侧会在每轮构造 `SchedulerOutput` 前 drain：

```python
new_block_ids_to_zero = self.kv_cache_manager.take_new_block_ids()
if not self.needs_kv_cache_zeroing:
    return None
return new_block_ids_to_zero or None

kv_cache_block_copies, cow_retained_blocks = (
    self.kv_cache_manager.take_kv_cache_block_copies()
)
```

位置：`Scheduler._get_new_block_ids_to_zero`、`Scheduler` 构造 `SchedulerOutput` 的路径

Worker 侧在 `update_requests()` 中先 zero 新 block，再执行 pending KV block copy：

```python
if scheduler_output.new_block_ids_to_zero:
    self.kv_block_zeroer.zero_block_ids(scheduler_output.new_block_ids_to_zero)
if scheduler_output.kv_cache_block_copies:
    copy_kv_cache_blocks_inplace(
        self.kv_caches,
        self.kv_cache_config.num_blocks,
        scheduler_output.kv_cache_block_copies,
    )
```

位置：`GPUModelRunner.update_requests`

原因是：

```text
zero / copy 都是设备侧 KV cache memory 操作；
Scheduler 只做资源账本和 copy 计划；
Worker 负责在 forward 前把物理内存状态落地。
```

`SchedulerOutput` 中对应字段也明确说明了这条边界：

```text
new_block_ids_to_zero：
  本轮新分配的 block，Worker 使用前清零。

kv_cache_block_copies：
  在 zero 之后、forward 之前应用的 CoW 拷贝。
```

位置：`vllm/v1/core/sched/output.py`

---

## 13. 为什么 slot mapping 要在 prepare_inputs 阶段算

`slot mapping` 与本轮 token 的位置、已计算 token 数、spec decode、chunked prefill 都有关，因此必须在 batch 已经稳定后再算。

它依赖：

```text
InputBatch.idx_mapping
RequestState.num_computed_tokens
BlockTables 中已落地的 block ids
query_start_loc
positions
```

位置：`GPUModelRunner.prepare_inputs`、`GPUModelRunner.prepare_attn`

所以顺序是：

```text
finish_requests / add_requests / update_requests
  → block_tables.apply_staged_writes()
  → InputBatch 就位
  → prepare_inputs()
  → prepare_attn()
  → compute_slot_mappings()
  → model_state.prepare_attn()
```

这也是为什么 KV cache 交互和 batch 维护要放在一起看。

---

## 14. attention metadata 中的 KV 相关字段

`CommonAttentionMetadata` 会携带很多和 KV 相关的信息：

```text
query_start_loc / query_start_loc_cpu
seq_lens
block_table_tensor
slot_mapping
max_seq_len
positions
dcp_local_seq_lens
is_prefilling
seq_lens_cpu_upper_bound
rswa_prefix_lens
mm_req_doc_ranges
```

位置：`build_attn_metadata`（`vllm/v1/worker/gpu/attn_utils.py`）、`vllm/v1/attention/backend.py`

这些字段说明：

```text
attention backend 不只是看 query / key / value 张量，
还需要知道这个 batch 的 block 布局和位置布局。
```

---

## 15. KV cache 和 batch 执行的关系

Worker 侧 batch 执行不是简单“把 token 拼成一个大张量”，而是：

```text
1. 通过 BlockTables 记录每个请求的 KV 布局；
2. 通过 slot mapping 告诉 attention kernel 本轮 token 写入哪些 slot；
3. 通过 seq_lens / num_computed_tokens 跟踪每个请求当前上下文长度；
4. 通过 prepare_inputs() 和 prepare_attn() 形成完整 forward 输入。
```

因此 KV cache 和 batch 执行是绑定在一起的：

```text
没有 block table，就无法稳定复用历史 KV；
没有 slot mapping，就无法把当前 token 写到正确位置；
没有 num_computed_tokens，就无法知道每个请求当前应该从哪里继续。
```

---

## 16. 与 Scheduler 的边界

### 16.1 Scheduler 负责

```text
- allocate_slots() 判断 block 是否够；
- prefix cache / external KV / lookahead / encoder budget 的调度决策；
- 抢占和恢复；
- 分配 new_block_ids_to_zero；
- 生成 kv_cache_block_copies 并管理 CoW retained blocks 的延迟释放；
- 决定哪些请求进入 running / waiting。
```

### 16.2 Worker / ModelRunner 负责

```text
- 接收 scheduler 分配结果；
- 把 block ids 追加进 BlockTables；
- 计算 slot mapping；
- 在 attention metadata 里使用这些映射；
- 处理 KV connector 的实际 load/save/finalize；
- 真正 zero 设备上的新 block；
- 在 forward 前执行 KV block copy。
```

### 16.3 一句话总结边界

```text
Scheduler 管“资源账本”，Worker 管“物理落地”。
```

---

## 17. 容易疑惑的点

### 17.1 block table 和 slot mapping 是一回事吗？

不是。

```text
block table：请求 → block ids
slot mapping：token → 具体 KV slot
```

### 17.2 prefix cache 是不是 Worker 自己发现的？

不是。

prefix cache 命中与可复用 block 的决定主要在 Scheduler / KVCacheManager；Worker 只消费结果。

### 17.3 外部 KV 命中是不是 forward 之后才处理？

不是。

KV connector 是包在 forward 上下文中的，load/save 和 finalize 都穿过执行链路；同步 load 在 forward 前启动，异步 load 在 forward 后启动但同样属于本 step 的输出。

### 17.4 0-token step 是否完全不碰 KV cache？

不是。

0-token step 仍然调用 `kv_connector.no_forward()`；如果配置了 KV connector，它仍可能需要 load/save/finalize 或回收 finished 通知。

### 17.5 新 block 为什么还要 zero？

为了防止残留数据污染 attention / SSM 计算，尤其是新分配显存并不会天然清零。

### 17.6 kv_cache_block_copies 是 Scheduler 还是 Worker 做？

Scheduler 负责从 KV cache manager drain 出 copy 计划和 CoW retained blocks；Worker 在 `update_requests()` 中调用 `copy_kv_cache_blocks_inplace()`，真正把 block 内容复制到设备 KV cache。

---

## 18. 总结

Worker / ModelRunner 使用 KV cache 的主链路可以压缩成：

```text
Scheduler 分配 block / copy 计划
  → Worker zero 新 block 并应用 CoW block copy
  → Worker 把 block ids 追加进 BlockTables
  → prepare_inputs() 计算 positions / logits_indices
  → prepare_attn() 计算 block tables / slot mappings
  → model_state.prepare_attn() 组装 attention metadata
  → forward / attention backend 使用这些映射
  → KV connector 处理远端 KV load/save/finalize
```

如果只记住一句话：

```text
Scheduler 负责“分配 KV 资源”，Worker 负责“把 KV 资源变成模型 forward 能用的 block table 和 slot mapping”。
```
