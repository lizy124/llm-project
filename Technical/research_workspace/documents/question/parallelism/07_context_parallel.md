# 07. Context Parallel / DCP / PCP 如何切分上下文？

源码位置：

- `vllm/config/parallel.py`
- `vllm/distributed/parallel_state.py`
- `vllm/v1/worker/cp_utils.py`
- `vllm/v1/worker/gpu/cp_utils.py`
- `vllm/v1/worker/gpu/pcp_manager.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/block_table.py`
- `vllm/v1/worker/gpu/attn_utils.py`
- `vllm/v1/worker/utils.py`
- `vllm/v1/core/kv_cache_utils.py`
- `vllm/v1/core/single_type_kv_cache_manager.py`
- `vllm/v1/core/kv_cache_coordinator.py`
- `vllm/v1/core/sched/scheduler.py`
- `vllm/v1/kv_cache_interface.py`
- `vllm/v1/attention/backend.py`
- `vllm/v1/attention/backends/utils.py`
- `vllm/v1/attention/backends/flash_attn.py`
- `vllm/v1/attention/backends/flashinfer.py`
- `vllm/v1/attention/ops/dcp.py`
- `vllm/v1/attention/ops/pcp.py`
- `vllm/v1/attention/ops/merge_attn_states.py`
- `vllm/v1/attention/ops/cp_common.py`

本问题关注：Context Parallel、Decode Context Parallel、Prefill Context Parallel 如何把长上下文或 attention 计算拆给多个 rank，DCP 如何把 KV cache 按上下文维度分片，PCP 如何切分 prefill 的 query chunk，为什么 attention partial output 不能简单相加，LSE 在 merge 中起什么作用，以及哪些 attention backend 支持这些路径。

---

## 1. 一句话回答

Context Parallel 是 attention / context 维度的并行：

```text
把同一个请求的上下文 KV 按 CP 规则映射到多个 rank；
每个 rank 主要读写自己负责的本地历史 KV 分片，并参与对应 attention 计算；
attention backend 计算局部 attention output + 局部 softmax LSE；
最后用 LSE 语义正确地合并 partial attention states。
```

在 vLLM v1 里最主要的落地形态是 DCP：

```text
DCP = Decode Context Parallel
  → decode 阶段复用 TP / PCP 的 GPU，
    把 KV context 切到多个 DCP rank 上。
```

另一种形态是 PCP：

```text
PCP = Prefill Context Parallel
  → 把 prefill 的 query chunk 分给多个 PCP rank，
    KV cache 在每个 PCP rank 上保持完整副本。
```

一句话记忆：

```text
DCP 是“把长上下文 attention 的 KV 维度拆给多个 rank 合作算”；
PCP 是“把长 prefill 的 query 维度拆给多个 rank，各自对着完整 KV 算”。
```

---

## 2. 本文要回答的问题

```text
CP / DCP / PCP 分别是什么？
DCP 切的是 query、KV context，还是 prefill/decode 阶段？
DCP 为什么复用 TP / PCP group，而不增加 world size？
cp_kv_cache_interleave_size 如何影响 KV cache slot？
为什么 attention merge 需要 LSE？
backend 为什么要声明 can_return_lse_for_decode / supports_pcp / supports_dcp？
FlashAttention DCP 路径如何拆 context attention 和 query attention？
DCP 和 KV cache block table / slot mapping / seq_lens metadata 有什么关系？
DCP 和 hybrid KV cache / sliding window / speculative decoding 有哪些限制？
```

---

## 3. 先给结论：CP 在 vLLM 里切的是什么

Context Parallel 不是 TP / PP / DP 的替代品，它切的是 **同一个请求的上下文维度**。

可以先用 decode 阶段理解 DCP：

```text
一个请求已有很长 KV cache：
  K/V positions: 0 ... N-1

DCP size = 4 时：
  rank 0 保存/计算其中一部分 KV positions
  rank 1 保存/计算其中一部分 KV positions
  rank 2 保存/计算其中一部分 KV positions
  rank 3 保存/计算其中一部分 KV positions

每个 rank 对自己负责的 KV context 做 attention，
再把 partial attention state 合并成完整 output。
```

关键点：

```text
1. KV context 被切分；
2. query 需要 all-gather 到各个 DCP rank（或每个 rank 复制 query 投影）；
3. 每个 rank 的 attention output 只是局部 softmax 结果；
4. 局部 output 必须用 LSE 重新归一化后合并。
```

PCP 切的是另一维：

```text
同一个 prefill 请求的 query token 按 chunk 分给多个 PCP rank；
每个 PCP rank 都持有完整 KV cache 副本；
最后用 hidden states all-gather 把各 rank 的结果拼回全局 batch。
```

---

## 4. CP / DCP / PCP 的区别

| 名称 | 全称 | 主要阶段 | vLLM 里的状态 |
|---|---|---|---|
| CP | Context Parallel | 泛指 context 维度并行 | 抽象概念，配置和 kernel 里体现为 cp size / cp rank |
| DCP | Decode Context Parallel | decode + attention context | 主要落地路径，FlashAttention / FlashInfer / MLA 等 backend 声明 `supports_dcp` |
| PCP | Prefill Context Parallel | prefill | 由 `PCPManager` 在 MRV2 worker 侧切分 prefill batch，backend 通过 `supports_pcp()` 声明支持 |

配置字段在 `ParallelConfig` 中：

```text
prefill_context_parallel_size
decode_context_parallel_size
cp_kv_cache_interleave_size
dcp_comm_backend
```

它们的关系是：

```text
PCP 与 DCP 是两个独立的配置维度；
DCP group 的构成取决于 PCP 是否开启：
  - pcp_size == 1：DCP 复用 TP ranks，要求 tp_size % dcp_size == 0
  - pcp_size > 1：dcp_size 只能取 1、pcp_size、tp_size * pcp_size
```

注意：`cp_kv_cache_interleave_size` 只描述 **DCP 内部** KV token 在各 DCP rank 之间的交错粒度；PCP 不参与这层 KV 交错（见第 22 节）。

---

## 5. 配置层：ParallelConfig 如何定义 DCP / PCP

`ParallelConfig` 中的关键字段：

```text
prefill_context_parallel_size: int = 1
decode_context_parallel_size: int = 1
dcp_comm_backend: "ag_rs" | "a2a" | None
cp_kv_cache_interleave_size: int = 1
dcp_kv_cache_interleave_size: int = 1   # 旧字段，已被 cp_kv_cache_interleave_size 取代
dcp_q_replicate: bool | None
```

### 5.1 decode_context_parallel_size

注释里说得很直接：

```text
DCP 不改变 world size；
pcp == 1 时它复用 TP group 的 GPU；
pcp > 1 时它可以横跨 PCP 轴，或横跨整个 TP x PCP 块。
```

校验逻辑（`ParallelConfig.__post_init__`）：

```text
pcp == 1：tp % dcp == 0，否则报错
pcp > 1 ：dcp ∈ {1, pcp, tp * pcp}，否则报错
```

### 5.2 dcp_comm_backend

DCP 当前有两类通信 backend：

```text
ag_rs：AllGather + ReduceScatter，默认路径；
a2a：All-to-All exchange partial output + LSE，再用 Triton kernel combine。
```

`None` 表示取模型默认值，模型可以在 `verify_and_update_config` 里调用 `set_dcp_defaults()` 指定。

如果设置：

```text
dcp_comm_backend = "a2a"
```

则 backend 只有在：

```text
decode_context_parallel_size > 1
```

时才会选择 a2a 合并路径。

### 5.3 cp_kv_cache_interleave_size

它定义 DCP 下 KV cache 在 DCP rank 之间的交错粒度：

```text
interleave_size = 1：
  token i 存在 dcp_rank i % dcp_world_size

interleave_size = block_size：
  更接近 block 级切分；
  前一个 rank 的 block 填满后再轮到下一个 rank。
```

约束（`VllmConfig.validate_block_size()`）：

```text
block_size >= cp_kv_cache_interleave_size
block_size % cp_kv_cache_interleave_size == 0
```

此外，PD 分离场景下 `adjust_dcp_kv_cache_interleave_size()` 会按 NIXL / MoRIIO 的传输要求自动把 interleave 调成 local block size；如果启用了 speculative decoding，或用户显式设置过 `dcp_kv_cache_interleave_size`，则不自动调整。

### 5.4 dcp_q_replicate

```text
把 MLA 的 query 投影在 DCP group 内复制；
decode 时每个 rank 直接得到完整的 group-local head 集合，
从而跳过每步的 query all-gather，代价是投影被重复计算。
```

---

## 6. 进程组：DCP / PCP group 如何建立

`parallel_state.py` 中有两个全局 group：

```text
_DCP → get_dcp_group()
_PCP → get_pcp_group()
```

初始化 model parallel group 时，rank layout 是：

```text
ExternalDP x DP x PP x PCP x TP
```

DCP group 的构建方式：

```text
如果 dcp_size > 1：
  先把 rank tensor 的最后两维（PCP, TP）转置；
  再按 dcp_size reshape 成组，并对组内成员排序。
```

源码注释强调：

```text
DCP 先横跨 PCP，再横跨 TP，从而支持完整的 TP x PCP group。
```

PCP group 的构建方式：

```text
把 rank tensor 中的 PP 与 PCP 维度转置，
再按 prefill_context_parallel_size reshape 成 group。
```

因此：

```text
TP 决定权重/头维度如何切；
DCP 决定 attention context KV 如何在已有 ranks 内切；
PCP 决定 prefill query chunk 如何在已有 ranks 内切。
```

Attention impl 侧还有一个查询入口：

```text
get_dcp_world_size_and_rank(enabled)
  → 返回 (dcp_world_size, dcp_rank)
  → group 未初始化或显式 disabled 时返回 (1, 0)
```

---

## 7. Scheduler 层如何感知 CP

`Scheduler` 初始化时会读取：

```text
self.dcp_world_size = parallel_config.decode_context_parallel_size
```

这个值会继续传给 KV cache manager / metrics 等组件。Scheduler 不直接读 `prefill_context_parallel_size`（PCP 由 worker 侧 `PCPManager` 处理）。

Scheduler 层的核心职责不是做 attention merge，而是保证：

```text
1. block size / prefix cache 对齐规则与 CP 一致；
2. 不兼容功能提前禁用或报错；
3. KV cache allocation 不产生 backend 无法解释的 block table。
```

例如，一些功能会因为 CP 被禁用：

```text
enable_kv_checksum 不能与 context parallelism 同时使用
（decode_context_parallel_size > 1 或 prefill_context_parallel_size > 1 时直接报错）。
```

---

## 8. KV cache block size 与 CP 的关系

`resolve_kv_cache_block_sizes()` 是 CP 和 KV cache 对齐关系的关键入口，返回：

```text
(scheduler_block_size, hash_block_size)
```

单 KV cache group 时：

```text
如果该 group 是 dcp_sharded：
  scheduler_block_size = cache_config.block_size * dcp
否则：
  scheduler_block_size = cache_config.block_size
hash_block_size = scheduler_block_size
```

这表示：

```text
Scheduler 以“完整 DCP group 覆盖的一组 token”为对齐单位；
不参与 DCP 分片的 group（如 draft 的复制 cache）保持原始 block size。
```

多 KV cache groups 时：

```text
group_block_sizes = [block_size * (dcp if group.dcp_sharded else 1) for group in groups]
scheduler_block_size = LCM(group_block_sizes)
hash_block_size = prefix_match_unit，或各可前缀缓存 group 的 GCD
```

因此当前限制是：

```text
Context Parallel 可以与多 block size 的 hybrid KV cache groups 共存；
但参与 DCP 分片（dcp_sharded == True）的 group 必须是 FullAttentionManager 及其子类，
SlidingWindow / ChunkedLocal / Mamba 等其他 group 必须保持 dcp_sharded == False。
```

这些限制在 `kv_cache_coordinator.py` 和 `single_type_kv_cache_manager.py` 中以断言形式存在：

```text
DCP with hybrid KV cache layouts only supports
full-attention, Mamba, and replicated draft groups

SlidingWindowManager / ChunkedLocalAttentionManager / MambaManager：
DCP not support ...
```

---

## 9. ModelRunner 初始化时如何接入 DCP

GPU ModelRunner 初始化时会保存：

```text
self.dcp_size = parallel_config.decode_context_parallel_size
self.use_dcp = self.dcp_size > 1
self.dcp_rank = get_dcp_group().rank_in_group if use_dcp else 0
self.cp_interleave = parallel_config.cp_kv_cache_interleave_size
```

初始化 KV cache 时，DCP 会影响每个请求需要的 block table 长度。每个 group 的宽度由 `KVCacheGroup.block_table_width()` 给出，内部使用：

```text
max_num_blocks_per_req = ceil(max_len / (block_size * kv_shard_count))
kv_shard_count = dcp_world_size if group.dcp_sharded else 1
```

含义是：

```text
同一个全局上下文被 dcp_size 个 rank 分摊；
每个 dcp_sharded group 在每个 rank 上只需要约 1 / dcp_size 的 KV blocks。
```

随后 `BlockTables` 会带着 CP 参数初始化：

```text
BlockTables(
  block_sizes=...,
  max_num_reqs=...,
  max_num_batched_tokens=...,
  max_num_blocks_per_group=...,
  slot_mapping_enabled=...,
  dcp_sharded=[g.dcp_sharded for g in kv_cache_groups],
  sliding_window_reach=[g.sliding_window_reach for g in kv_cache_groups],
  cp_size=self.dcp_size,
  cp_rank=self.dcp_rank,
  cp_interleave=self.cp_interleave,
)
```

如果存在 `PCPManager`，初始化后会调用 `pcp_manager.set_block_tables(self.block_tables)`，并同步 `cp_interleave`。

所以：

```text
DCP 在 Worker 侧首先体现为 CP-aware block table / slot mapping。
```

---

## 10. CP-aware slot mapping 如何工作

`BlockTables.compute_slot_mappings()` 会把 CP 参数传入 Triton kernel：

```text
CP_SIZE
cp_rank
CP_INTERLEAVE
dcp_sharded（per group）
```

普通 slot mapping 公式是：

```text
block_index = position // block_size
block_offset = position % block_size
block_number = block_table[request, block_index]
slot_id = block_number * block_size + block_offset
```

DCP / CP 下（只对 `dcp_sharded` 的 group 生效）：

```text
virtual_block_size = block_size * CP_SIZE
virtual_block_index = position // virtual_block_size
virtual_block_offset = position % virtual_block_size
```

然后判断这个 position 是否属于当前 rank：

```text
is_local = virtual_block_offset // CP_INTERLEAVE % CP_SIZE == cp_rank
```

如果属于当前 rank：

```text
rounds = virtual_block_offset // (CP_INTERLEAVE * CP_SIZE)
remainder = virtual_block_offset % CP_INTERLEAVE
local_offset = rounds * CP_INTERLEAVE + remainder
local_position = virtual_block_index * block_size + local_offset
slot_id = block_number * block_size + (local_position % block_size)
```

如果不属于当前 rank：

```text
slot_id = PAD_SLOT_ID
```

对非 dcp_sharded 的 group，kernel 直接使用原始 `position`：

```text
local_position = position
```

这就是 CP 的 KV 写入核心：

```text
全局 position → 当前 rank 的本地 KV slot；
非本 rank 负责的 token 不写 KV cache。
```

`vllm/v1/worker/gpu/cp_utils.py` 里还有一个等价的单点辅助函数 `cp_local_slot()`，形式更直观：

```python
block_offsets = positions % (block_size * CP_SIZE)
is_local = block_offsets // CP_INTERLEAVE % CP_SIZE == cp_rank
rounds = block_offsets // (CP_INTERLEAVE * CP_SIZE)
remainder = block_offsets % CP_INTERLEAVE
local_offsets = rounds * CP_INTERLEAVE + remainder
slot = where(is_local, block_numbers * block_stride + local_offsets, PAD_ID)
```

---

## 11. 用例子理解 cp_kv_cache_interleave_size

假设：

```text
CP_SIZE = 2
block_size = 8
```

### 11.1 interleave_size = 1

token 级轮转：

```text
position 0 → rank 0
position 1 → rank 1
position 2 → rank 0
position 3 → rank 1
...
```

rank 0 本地 offset：

```text
position 0 → local offset 0
position 2 → local offset 1
position 4 → local offset 2
```

### 11.2 interleave_size = 4

每 4 个 token 轮转：

```text
position 0-3   → rank 0
position 4-7   → rank 1
position 8-11  → rank 0
position 12-15 → rank 1
```

这种方式更接近块状布局，可能减少某些场景的碎片或通信复杂度。

---

## 12. dcp_local_seq_lens 是什么

DCP 下 attention backend 不能只看全局 `seq_lens`。

原因：

```text
seq_lens 是请求的全局上下文长度；
但每个 DCP rank 只持有其中一部分 KV。
```

因此 Worker 会构造：

```text
dcp_local_seq_lens
```

它表示：

```text
每个 request 在当前 DCP rank 上实际可见的本地 KV 长度。
```

Worker 侧入口是 `vllm/v1/worker/gpu/cp_utils.py` 中的 `prepare_dcp_local_seq_lens()`，它把结果写进调用方持有的 buffer，并返回 padding 后的视图：

```text
rounds = seq_lens // (dcp_size * cp_interleave)
remainder = seq_lens % (dcp_size * cp_interleave)

remainder = clamp(remainder - dcp_rank * cp_interleave, 0, cp_interleave)

local_seq_lens = rounds * cp_interleave + remainder
```

同一套公式还有一个纯 torch 版本 `get_dcp_local_seq_lens()`，位于 `vllm/v1/attention/backends/utils.py`，被 attention metadata builder（例如 FlashAttention 计算 `dcp_context_kv_lens`）和 PCP+DCP 路径复用。

这和 slot mapping 使用的是同一套 interleave 规则。

---

## 13. Attention metadata 中的 CP 字段

`CommonAttentionMetadata` 是 attention backend 的公共 metadata（`vllm/v1/attention/backend.py`）。

与 CP / DCP 相关的字段包括：

```text
query_start_loc / query_start_loc_cpu
seq_lens
max_seq_len
block_table_tensor
slot_mapping
dcp_local_seq_lens
dcp_local_seq_lens_cpu_upper_bound
positions
```

其中：

```text
block_table_tensor：告诉 backend 当前 request 使用哪些本地 blocks；
slot_mapping：告诉 KV cache update 当前 token 写到本 rank 哪个 slot；
dcp_local_seq_lens：告诉 backend 当前 rank 本地 context 长度；
dcp_local_seq_lens_cpu_upper_bound：同一批次的 CPU 侧上界（PCP+DCP 下也用于给 sparse backend 垫高 KV gather）；
seq_lens：仍保留全局语义，用于 batch / query 组织。
```

metadata 的组装在 `vllm/v1/worker/gpu/attn_utils.py` 的 `build_attn_metadata()` 中完成，它会把 `dcp_local_seq_lens` 截到 `num_reqs` 后写入 `CommonAttentionMetadata`。

所以 CP 不是只影响通信，也会影响 attention metadata 的基础语义。

---

## 14. attention backend 的 CP 能力检查

`check_attention_cp_compatibility()` 位于 `vllm/v1/worker/cp_utils.py`，会逐层检查 attention layer 及其 impl。

如果：

```text
pcp_size * dcp_size > 1
```

则进入 CP 兼容性检查。

### 14.1 DCP 要求

DCP 要求：

```text
layer_impl.need_to_return_lse_for_decode == True
```

如果不满足，会报错：

```text
Decode Context Parallelism (DCP) requires attention implementations to return the softmax LSE during decode
```

### 14.2 PCP 要求

PCP 要求 backend 的 `supports_pcp()` 返回 True：

```text
assert backend.supports_pcp()
```

另外，sparse MLA 的 PCP（且 dcp_size == 1）在启用 CUDA graph 时需要 layer 声明 `supports_sparse_pcp_cudagraph`，否则直接报 `NotImplementedError`，要求设置 `-cc.cudagraph_mode=NONE`。

### 14.3 speculative decoding + interleave 限制

如果启用了 speculative decoding，且：

```text
cp_kv_cache_interleave_size > 1
```

还要求：

```text
supports_mtp_with_cp_non_trivial_interleave_size == True
```

这说明 CP 不只是通信配置，还必须得到 attention backend / speculative decode path 的联合支持。

---

## 15. 为什么 DCP merge 需要 LSE

attention 输出是：

```text
softmax(QK^T) V
```

如果把 KV context 分成两段：

```text
KV = [KV_a, KV_b]
```

每个 rank 分别计算：

```text
out_a = softmax(scores_a) V_a
out_b = softmax(scores_b) V_b
```

不能直接：

```text
out = out_a + out_b
```

因为 `out_a` 和 `out_b` 各自的 softmax 分母不同。

正确合并需要知道每段的 log-sum-exp：

```text
lse_a = log(sum(exp(scores_a)))
lse_b = log(sum(exp(scores_b)))
lse = log(exp(lse_a) + exp(lse_b))
```

然后按权重合并：

```text
out = exp(lse_a - lse) * out_a
    + exp(lse_b - lse) * out_b
```

这就是为什么 attention backend 必须能返回 LSE。

注意 LSE 的底数必须与 backend 一致：`AttentionImplBase.lse_base_on_e` 为 True 表示自然对数，False 表示以 2 为底；`ops/dcp.py` 的合并 kernel 会按这个标记切换 `exp` / `pow(2, ...)`。

---

## 16. merge_attn_states 的语义

`merge_attn_states()`（`vllm/v1/attention/ops/merge_attn_states.py`）的职责是：

```text
把 prefix/context partial output 和 suffix/query partial output
按 LSE 重新归一化后合并。
```

函数参数体现了这一点：

```text
output
prefix_output
prefix_lse
suffix_output
suffix_lse
output_lse（可选）
prefill_tokens_with_context（可选）
output_scale（可选，FP8 输出）
```

文档注释里也说明：

```text
使用 log-sum-exp rescaling method 合并 partial attention outputs。
```

对 `token index < prefill_tokens_with_context` 的行做加权合并，其余行直接拷贝 suffix output；`prefill_tokens_with_context=0` 时直接返回。

这类合并常见于两种场景：

```text
1. DCP：不同 rank 分别算不同 KV context 的 partial attention；
2. prefix/suffix attention：prefix cache 与本轮新 token 分开算后合并。
```

---

## 17. FlashAttention DCP 路径总览

FlashAttention backend 中：

```text
FlashAttentionImpl.can_return_lse_for_decode = True
FlashAttentionImpl.supports_dcp = True
```

初始化时会根据配置选择 DCP combine 函数：

```text
如果 decode_context_parallel_size > 1 且 dcp_comm_backend == "a2a":
  dcp_combine = dcp_a2a_lse_reduce
否则：
  dcp_combine = cp_lse_ag_out_rs
```

forward 时，如果：

```text
self.dcp_world_size > 1
```

就进入：

```python
self._forward_with_dcp(...)
```

否则走普通 FlashAttention varlen 路径。

---

## 18. FlashAttention _forward_with_dcp 做了什么

DCP FlashAttention 路径可以拆成三段：

```text
1. context attention：
   当前 rank 用本地 KV cache 计算所有 DCP ranks 的 query 对本地 context 的 attention。

2. DCP combine：
   跨 DCP ranks 用 LSE 合并 context attention partial states。

3. query attention：
   对本轮 query/new token 内部再算一段 attention，
   最后与 context attention 用 merge_attn_states 合并。
```

### 18.1 没有历史 context 时的短路

如果：

```text
attn_metadata.max_dcp_context_kv_len == 0
```

则直接调用一次普通 varlen attention（`cu_seqlens_k = cu_seqlens_q`，`causal = attn_metadata.causal`，`return_softmax_lse=True`）后返回，不做 all-gather 和 merge。

metadata builder 侧用 `should_skip_dcp_context_attention()` 判断是否可以跳过，并强调必须用 rank-invariant 的全局 context 长度判断，否则各 rank 会走不同分支导致集合通信挂死。

### 18.2 all-gather query

首先：

```python
query_across_dcp = get_dcp_group().all_gather(query, dim=1)
```

含义：

```text
每个 rank 需要看到所有 DCP rank 的 query，
才能用自己本地 KV context 计算对应 partial attention。
```

（如果模型开启了 `dcp_q_replicate`，MLA 路径会改为复制 query 投影，跳过这一步。）

### 18.3 对本地 KV context 做 attention

然后调用 `flash_attn_varlen_func()`：

```text
q = query_across_dcp
k = key_cache
v = value_cache
seqused_k = attn_metadata.dcp_context_kv_lens
max_seqlen_k = attn_metadata.max_dcp_context_kv_len
block_table = attn_metadata.block_table
return_softmax_lse = True
causal = False
```

这里 `causal=False` 的原因是：

```text
这段只算“历史 context KV”；
query 对历史 context 全部可见，因果关系已经由 context/query 拆分处理。
```

metadata builder 中：

```text
context_kv_lens = seq_lens - query_lens
local_context_kv_lens = get_dcp_local_seq_lens(context_kv_lens, dcp_world_size, dcp_rank, cp_kv_cache_interleave_size)
max_dcp_context_kv_len = ceil(max_seq_len / (dcp_world_size * cp_interleave)) * cp_interleave
```

### 18.4 DCP combine

context attention 得到：

```text
context_attn_out
context_lse    # FlashAttention 返回 [H, B]，combine 前会 transpose 成 [B, H]
```

然后调用：

```text
self.dcp_combine(context_attn_out, context_lse.transpose(0, 1), get_dcp_group(), return_lse=True)
```

默认 `cp_lse_ag_out_rs` 做的是：

```text
all_gather LSE
→ correct_attn_out 按全局 LSE 修正 output
→ reduce_scatter output（沿 head 维）
→ 返回当前 rank 负责的 heads / lse
```

如果使用 `a2a` backend，则走 all-to-all + Triton reduce 路径。

### 18.5 query attention

随后用本 rank 的 `query/key/value` 再算本轮 query token 之间的 attention：

```text
q = query
k = key
v = value
cu_seqlens_q = cu_seqlens_k = attn_metadata.query_start_loc
causal = attn_metadata.causal
return_softmax_lse = True
```

这段处理的是：

```text
本轮新 token 之间的 causal attention。
```

attention sinks（`s_aux`）只在这一段传入，保证 sink 在合并后的 softmax 分母里只计一次。

### 18.6 合并 context 和 query 两段 attention

最后：

```python
merge_attn_states(
    output,
    context_attn_out_cor,
    context_lse_cor,
    query_attn_out,
    query_lse,
)
```

这一步把：

```text
历史 context attention
+
本轮 query attention
```

用 LSE 语义合并成最终 output。

---

## 19. DCP 中为什么既有 context attention 又有 query attention

decode / extend 场景里，一个 token 的可见 KV 可以拆成：

```text
历史 KV cache：已经写入 cache 的 context；
本轮新 K/V：当前 forward 里刚产生的 key/value。
```

DCP 的 KV cache 只覆盖历史 context 的本地分片；但当前 forward 的 new K/V 还在本 rank 的 query batch 里。

因此 FlashAttention DCP 路径拆成：

```text
context_attn：query attends to distributed KV cache；
query_attn：query attends to current-step K/V；
merge：用 LSE 合并两段 attention state。
```

这和普通 attention 一次性看完整 KV 的结果等价，但更适合分布式 KV cache。

---

## 20. cp_lse_ag_out_rs 的通信语义

默认 DCP combine 是：

```text
cp_lse_ag_out_rs
```

名字可以拆开看：

```text
cp：context parallel
lse：需要 softmax LSE
ag：all-gather
out：attention output
rs：reduce-scatter
```

核心流程：

```text
1. all-gather 每个 rank 的 partial LSE；
2. 用所有 LSE 计算全局 softmax 归一化；
3. 修正本 rank partial output；
4. reduce-scatter 得到当前 rank 的最终 output 分片。
```

具体到实现（`vllm/v1/attention/ops/dcp.py`）：

```text
_cp_lse_common()：
  mask_dcp_empty_shards_() 把空 shard 的 LSE 置为 -inf
  cp_group.all_gather(lse, dim=0) → [world_size, B, H]
  correct_attn_out() 用 Triton kernel 完成 rescale

cp_lse_ag_out_rs()：
  cp_group.reduce_scatter(out, dim=1)
  按 cp_num_heads 切出本 rank 的 lse

cp_lse_ag_out_ar()：
  结构相同，但最后用 cp_group.all_reduce(out) 而不是 reduce_scatter
```

这不是普通 all-reduce，因为 attention output 的合并权重依赖 LSE。

---

## 21. dcp_a2a_lse_reduce 的位置

`dcp_a2a_lse_reduce()` 是 DCP 的另一个通信后端，同样在 `vllm/v1/attention/ops/dcp.py`。

配置：

```text
dcp_comm_backend = "a2a"
```

会让 backend 使用：

```text
dcp_a2a_lse_reduce
```

它的目标是减少某些模型上的 NCCL 调用次数，尤其是 MLA 场景：

```text
All-to-All exchange partial outputs + LSE
→ Triton kernel combine
```

MLA 侧由 `MLADCPManager` 统一选择实现：

```text
use_a2a = parallel_config.dcp_comm_backend == "a2a"
combine = 直接 symmetric-memory A2A / dcp_a2a_lse_reduce / cp_lse_ag_out_rs
query_gather = 可选（use_pcp 时为 None，由 PCP 路径自己处理 query）
v_up_proj_combine = 可选，把 W_UV 投影融进 merge
```

所以：

```text
ag_rs 是默认通用路径；
a2a 是更专门的通信优化路径。
```

---

## 22. PCP 当前怎么体现

PCP 字段在配置、进程组、能力检查中存在：

```text
prefill_context_parallel_size
get_pcp_group()
backend.supports_pcp() / impl.supports_pcp
```

但 PCP 的运行态路径与 DCP 完全不同：PCP 不是“把 KV 切到多个 rank”，而是 **在 worker 侧改写每一步的 batch**。

### 22.1 PCPManager 的 DualChunkSwap 切分

`vllm/v1/worker/gpu/pcp_manager.py` 中的 `PCPManager` 是 MRV2 的 PC batch manager：

```text
model runner 保留全局 scheduled batch；
PCPManager 只把 per-step InputBatch 改写成 rank-local 行；
采样/后处理前再用全局 batch 视图恢复。
```

prefill 的切分方式是：

```text
num_chunks = 2 * pcp_world_size
chunk_size = ceil(query_len / num_chunks)

PCP=4 时每个 prefill 被切成 8 个 chunk：
  full:  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
  rank 0:  0                           7
  rank 1:      1                   6
  rank 2:          2           5
  rank 3:              3   4
```

decode 以及“短到填不满所有 chunk”的 prefill 会走复制分支：

```text
replicated_requests() 判断该请求是否每个 PCP rank 都拿完整 query；
replicated 的 decode 行 KV 相同，只由 rank 0 作为规范写入者。
```

如果 `pcp_shard_decode_requests` 为真（即 PCP-only、DCP 关闭），decode 请求会在 PCP rank 间分配单一 owner；否则（DCP 场景）每个参与 rank 都必须跑 decode query。

### 22.2 KV cache 在 PCP 下是复制的

PCP 只切 query，不切 KV：

```text
每个 PCP rank 都保留完整 KV cache 副本；
切分出来的 prefill chunk 的 K/V 通过 ops/pcp.py 的 gather 逻辑补齐到每个 rank；
decode 行的 KV 也在 rank 间同步。
```

对应实现：

```text
PCPManager.prepare_slot_mappings() 仍然是全局 batch 的 slot mapping，
再按 padded_gather_idx 复制成 gathered slot mapping；

gathered_kv_write_mask 保证复制行只被规范 rank 写入。
```

### 22.3 PCP 的启用约束

`PCPManager.validate_config()` 明确限制了当前能力边界：

```text
只支持 MLA 模型；
不支持 encoder-decoder；
MM 输入只在特定 CUDA 模型上支持；
不支持 LoRA；
speculator 通过 pcp_unsupported_reason() 声明不支持原因；
PCP + DCP 只支持 sparse MLA；
full CUDA graph 只支持 decode-only routine；
PCP + DCP 要求 dcp_comm_backend == "ag_rs"。
```

### 22.4 PCP 与 DCP 共享什么

```text
两者共享 PCP/DCP group 概念、cp_kv_cache_interleave_size（仅 DCP 使用）、
以及 attention impl 里的 dcp_rank / pcp_rank 字段。
```

但 DCP 在 FlashAttention `_forward_with_dcp()` 中有完整的 LSE 合并链路；PCP 的重点是 batch 切分 + hidden states / KV gather。

---

## 23. DCP 与 KV cache update 的关系

attention layer 的 KV cache update 通常会调用：

```text
reshape_and_cache_flash(key, value, key_cache, value_cache, slot_mapping, ...)
```

这里的 `slot_mapping` 已经经过 CP-aware kernel 处理：

```text
属于当前 rank 的 token → 有效 slot id；
不属于当前 rank 的 token → PAD_SLOT_ID。
```

因此 KV cache update 不需要重新理解 DCP 的切分规则。

它只要按 slot mapping 写入即可：

```text
slot_mapping 决定写入；
PAD_SLOT_ID 屏蔽非本 rank token。
```

---

## 24. DCP 与 block table 的关系

DCP 下 block table 仍然是 request → block ids 的映射，但 block 的含义变成：

```text
一个 block 表示当前 rank 上的一段本地 KV storage。
```

全局 position 到本地 block 的索引使用：

```text
virtual_block_index = position // (block_size * CP_SIZE)
```

这意味着：

```text
多个 CP ranks 共同覆盖一个全局 block span；
每个 rank 在这个 span 内只保存自己的 interleaved tokens。
```

对 `dcp_sharded == False` 的 group，block index 仍是 `position // block_size`。

所以 DCP 不只是 attention backend 的通信优化，它从 block table 层就改变了 global position → local slot 的映射。

---

## 25. DCP 与 prefix cache 的关系

对参与 DCP 分片的 group：

```text
scheduler_block_size = block_size * dcp
```

这意味着 prefix cache / num_computed_tokens 的对齐粒度必须覆盖完整 DCP group。

原因：

```text
如果只按单 rank 的本地 block 对齐，
不同 DCP rank 可能对同一个 global prefix 是否完整有不同判断，
导致 slot mapping / prefix cache hit 不一致。
```

多个 group 时，`scheduler_block_size = LCM(各 group 有效 block size)`，`hash_block_size` 按 `prefix_match_unit` 或可缓存 group 的 GCD 取，并必须整除所有可缓存 group 的 block size。

因此 Scheduler 用更大的 `scheduler_block_size` 作为全局安全边界。

---

## 26. DCP 与 hybrid KV cache 的限制

当前源码允许 DCP 与多 group / 多 block size 的 hybrid KV cache 共存，但有明确条件。

`kv_cache_coordinator.py` 在 `dcp_world_size > 1` 时断言：

```text
每个 group 要么是 FullAttentionManager 及其子类，
要么该 group 的 dcp_sharded == False。
```

也就是：

```text
DCP 分片只发生在 full-attention 型 group 上；
SlidingWindow / ChunkedLocal 等 group 必须复制（dcp_sharded=False），
否则在各自的 manager 里触发断言：
  SlidingWindowManager：DCP not support sliding window.
  ChunkedLocalAttentionManager：DCP not support chunked local attn now.
  MambaManager：DCP not support mamba now.
```

此外 draft model 在 DCP target 下运行于 DCP=1 时，`GPUModelRunner.get_kv_cache_layer_configs()` 会把 draft layer 的 spec 改成 `dcp_sharded=False`，保持复制 cache。

根本原因是两种机制都会影响 block 对齐：

```text
hybrid：不同 attention/cache group 有不同 block/table 语义；
DCP：同一 group 内 global context 又被多个 ranks 分片。
```

两者叠加需要 LCM 化的 scheduler block size、hash block size 对齐，以及 per-group 的 slot mapping 开关。

---

## 27. DCP 与 mask / sliding window / ALiBi / softcap

FlashAttention DCP 路径仍会把这些参数传给 `flash_attn_varlen_func()`：

```text
alibi_slopes
window_size
softcap
```

但要注意：

```text
DCP context attention 使用 causal=False；
query attention 使用 attn_metadata.causal；
sliding window 需要在这两段 attention 中保持等价语义。
```

而 KV cache 侧目前不允许 sliding window group 参与 DCP 分片（见第 26 节），所以“DCP + sliding window”的实际组合是受限的。

另外 `AttentionBackend.validate_configuration()` 在 backend 选择阶段就会检查：

```text
use_pcp  → 需要 supports_pcp()
use_dcp  → 需要 supports_dcp()
non-causal MLA + DCP → 需要 supports_non_causal_dcp()
```

所以 backend 支持 DCP 并不只是“能通信”，还要保证：

```text
局部分片 attention + LSE merge 后，
和原始完整 attention 的 mask / window / ALiBi 语义一致。
```

这也是为什么 DCP 支持需要 backend 显式声明。

---

## 28. DCP 在 FA2 混合 batch 上的特殊拆分

对 FlashAttention v2，`vllm/v1/worker/cp_utils.py` 里有一条额外的兼容路径：

```text
should_split_fa2_dcp_context_attention(...)
  fa_version == 2
  且 max_query_len > 1
  且存在 prefill 行
  且（存在 decode 行 或 部分 prefill 行没有 context）
```

这是为了处理：

```text
decode 行、带 context 的 extend 行、零 context 的纯 prefill 行
同时出现在一个 DCP 混合 batch 里时，FA2 paged-varlen context attention 可能失败。
```

`split_dcp_context_queries()` 会把重排后的 DCP context query 拆成 decode 区和 extend 区，再由 `run_split_fa2_dcp_context_attention()` 分别调用 `flash_attn_varlen_func()`：

```text
decode 区：max_seqlen_q=1，scheduler_metadata=None
extend 区：max_seqlen_q=max_seqlen_q，scheduler_metadata=None
两段都 causal=False、return_softmax_lse=True，LSE 写回同一块 [H * dcp_world_size, tokens] 缓冲
```

源码注释说明这是 FA2 专属兼容路径，等 FA4 支持对应 head_size 形状后可以移除。

---

## 29. DCP 与 speculative decoding / MTP

`check_attention_cp_compatibility()` 中有一条特殊检查：

```text
如果 speculative_config 不为空，且 cp_kv_cache_interleave_size > 1，
则要求 supports_mtp_with_cp_non_trivial_interleave_size。
```

原因是 speculative decoding / MTP 会让一次 forward 中出现多个 draft token，这些 token 的 KV 写入和验收逻辑本来就复杂。

如果再叠加非 1 的 CP interleave：

```text
draft token → global position → local CP slot → accepted/rejected 状态
```

需要 backend / metadata 明确支持，否则很容易写错 KV 或合并错 logits。

另外 `adjust_dcp_kv_cache_interleave_size()` 在存在 speculative config 时直接跳过自动调整，源码注释是：

```text
MLA backend needs interleave 1 for speculative decoding with DCP.
```

---

## 30. AttentionImplBase 中的 CP 能力字段

attention backend 通过这些字段声明能力（`vllm/v1/attention/backend.py`）：

```text
can_return_lse_for_decode
lse_base_on_e
supports_pcp
supports_dcp
supports_mtp_with_cp_non_trivial_interleave_size
need_to_return_lse_for_decode
dcp_world_size
dcp_rank
pcp_world_size
pcp_rank
total_cp_world_size
total_cp_rank
```

含义分别是：

```text
can_return_lse_for_decode：backend 理论上能返回 decode LSE；
need_to_return_lse_for_decode：当前配置下必须返回 LSE，在 __new__ 中计算为
                                dcp_world_size > 1 and can_return_lse_for_decode；
lse_base_on_e：返回的 LSE 是自然对数还是以 2 为底；
supports_pcp / supports_dcp：是否支持 prefill / decode context parallel；
supports_mtp_with_cp_non_trivial_interleave_size：是否支持 MTP + CP 非平凡 interleave；
dcp_world_size / dcp_rank：当前 DCP group 信息（来自 get_dcp_world_size_and_rank）；
pcp_world_size / pcp_rank：当前 PCP group 信息；
total_cp_world_size / total_cp_rank：当前等于 dcp_world_size / dcp_rank。
```

注意最后一行：PCP 不参与 attention impl 的 CP rank 计算，因为 PCP 下 KV cache 是复制的，attention 的 context 切分只由 DCP 决定。

`AttentionBackend` 类本身还提供 `supports_pcp()` / `supports_dcp()` / `supports_non_causal_dcp()` 这些 classmethod，供 selector 和兼容性检查使用。

DCP 运行时真正依赖的是：

```text
backend 能拿到 partial output + partial LSE，
并且能用 DCP group 正确通信合并。
```

---

## 31. Forward context 如何把 CP metadata 传给模型层

ModelRunner 准备好：

```text
attn_metadata
slot_mappings_by_layer
```

后，会通过 forward context 注入模型 forward。

模型里的 attention layer 不需要层层传参，它通过 `get_attention_context(layer_name)` 拿到：

```text
当前 layer 的 AttentionMetadata
当前 layer 的 Attention layer 实例
当前 layer 的 KV cache tensor
当前 layer 的 slot_mapping
```

DCP 下这些对象已经包含：

```text
CP-aware slot mapping；
DCP local seq lens；
DCP backend 需要的 block table / seq lens 信息。
```

`build_slot_mappings_by_layer()` 会把每组 slot mapping 展开到该 group 的每个 layer 名上，因此同一 group 的层共享同一份 CP-aware slot mapping。

---

## 32. 完整主链路

把 DCP 从配置到 backend 串起来：

```text
启动配置
  → ParallelConfig.decode_context_parallel_size
  → 校验（pcp == 1 时 tp % dcp == 0；pcp > 1 时 dcp ∈ {1, pcp, tp*pcp}）
  → 初始化 get_dcp_group()

KV cache / Scheduler
  → resolve_kv_cache_block_sizes()
      → scheduler_block_size = block_size * dcp（仅 dcp_sharded group）
      → 多 group 时取 LCM
  → Scheduler 保存 dcp_world_size
  → KVCacheManager 按 CP 对齐后的 block size 分配 blocks

Worker / ModelRunner
  → self.dcp_size / self.dcp_rank / self.cp_interleave
  → initialize_kv_cache()
      → 每个 group 的 block table 宽度按 block_size * dcp 缩小
      → BlockTables(cp_size, cp_rank, cp_interleave, dcp_sharded=...)
  → prepare_dcp_local_seq_lens()
  → prepare_attn()
      → gather_block_tables()
      → compute_slot_mappings()
  → build_attn_metadata()
      → CommonAttentionMetadata.dcp_local_seq_lens
      → block_table_tensor / slot_mapping

Attention backend
  → check_attention_cp_compatibility()
  → FlashAttentionImpl.forward()
  → _forward_with_dcp()
      → all_gather query
      → local context attention returns output + LSE
      → cp_lse_ag_out_rs / dcp_a2a_lse_reduce
      → query attention returns output + LSE
      → merge_attn_states()
  → final attention output
```

PCP 链路并行存在：

```text
PCPManager.partition_batch()
  → 把全局 batch 改写成 rank-local DualChunkSwap 行
  → prepare_slot_mappings() 生成 gathered slot mapping
  → forward 后 restore_hidden_states() 用 get_pcp_group().all_gather 拼回全局
```

---

## 33. 和 TP / PP / DP 的区别

| 并行方式 | 切分对象 | 典型目的 | 是否改变 request 的 context 语义 |
|---|---|---|---|
| TP | 权重 / heads / hidden dim | 单层计算并行 | 不直接切 context |
| PP | layer pipeline | 模型层流水 | 不直接切 context |
| DP | 请求副本 / batch | 吞吐扩展 | 不切单请求 context |
| DCP | decode KV context | 长上下文 decode 降低单 rank KV 压力 | 切同一请求的 KV context |
| PCP | prefill query chunk | 长 prefill attention 并行 | 切同一请求的 prefill query，KV 复制 |

DCP 的特殊点是：

```text
它复用已有 GPU，不增加 world size；
但会改变 KV cache 在这些 ranks 上的布局。
```

PCP 的特殊点是：

```text
它切的是 worker 侧 per-step batch，而不是 KV cache 布局；
KV cache 在每个 PCP rank 上保持完整副本。
```

---

## 34. 容易混淆的点

### 34.1 DCP 是不是 tensor parallel？

不是。

TP 切权重 / heads；DCP 切 context KV。

但 DCP 复用 TP group 中的 GPU（pcp == 1 时），所以配置上要求 `tp % dcp == 0`。

### 34.2 DCP 是不是只改通信？

不是。

DCP 同时影响：

```text
KV cache block 数；
slot mapping；
dcp_local_seq_lens；
attention metadata；
attention backend merge。
```

### 34.3 partial attention output 为什么不能直接 all-reduce？

因为每个 partial output 的 softmax 分母不同。

必须用 LSE 重新归一化后再合并。

### 34.4 can_return_lse_for_decode 和 need_to_return_lse_for_decode 是一回事吗？

不是。

```text
can_return_lse_for_decode：backend 有这个能力（类属性）；
need_to_return_lse_for_decode：当前配置确实需要它返回 LSE（__new__ 中按 dcp_world_size 计算）。
```

DCP 会让后者成为必须条件。

### 34.5 DCP 会不会减少每个 rank 的 KV cache？

会，但只对 dcp_sharded 的 group。

`GPUModelRunner` 初始化 block table 时使用：

```text
max_len / (block_size * dcp_world_size)
```

也就是每个 DCP rank 只保存上下文的一部分。

### 34.6 PCP 是否等同于 DCP？

不是。

PCP 面向 prefill，切的是 query chunk，KV cache 复制；必须 `backend.supports_pcp()`。
DCP 面向 decode/context KV 分片，必须 `need_to_return_lse_for_decode`。

### 34.7 DCP 可以和所有 KV cache layout 一起用吗？

不能。

DCP 分片只支持 full-attention 型 group；sliding window / chunked local / mamba group 必须保持复制。

---

## 35. 最终可以记成一张表

| 阶段 | 关键函数 / 类 | 核心产物 | 作用 |
|---|---|---|---|
| 配置定义 | `ParallelConfig` | `decode_context_parallel_size`、`prefill_context_parallel_size`、`cp_kv_cache_interleave_size` | 打开 DCP / PCP |
| 配置校验 | `ParallelConfig.__post_init__` | `tp % dcp == 0` 或 `dcp ∈ {1, pcp, tp*pcp}` | 确保 DCP 可复用已有 ranks |
| 进程组 | `get_dcp_group()`、`get_pcp_group()` | DCP / PCP group | 提供 CP 通信域 |
| KV 对齐 | `resolve_kv_cache_block_sizes()` | `scheduler_block_size = block_size * dcp`（或多 group LCM） | 保证 prefix cache / scheduler 对齐 |
| Worker 初始化 | `GPUModelRunner.initialize_kv_cache()` | `BlockTables(cp_size, cp_rank, cp_interleave, dcp_sharded)` | 初始化 CP-aware block table |
| slot 映射 | `BlockTables.compute_slot_mappings()` / `cp_local_slot()` | CP-aware `slot_mapping` | global position → local KV slot |
| 本地长度 | `prepare_dcp_local_seq_lens()` / `get_dcp_local_seq_lens()` | `dcp_local_seq_lens` | 计算当前 DCP rank 本地 KV 长度 |
| metadata | `CommonAttentionMetadata` | block table / slot mapping / local seq lens | 传给 backend |
| 能力检查 | `check_attention_cp_compatibility()` | LSE / PCP / MTP 支持检查 | 防止 backend 不兼容 |
| DCP backend | `FlashAttentionImpl._forward_with_dcp()` | partial output + LSE | 执行 DCP attention |
| 合并 | `cp_lse_ag_out_rs()` / `dcp_a2a_lse_reduce()` / `merge_attn_states()` | final output | LSE 语义正确合并 |
| PCP 调度 | `PCPManager.partition_batch()` / `restore_hidden_states()` | rank-local batch / 全局 hidden states | 切 prefill query chunk |

---

## 36. 总结

Context Parallel 在 vLLM 中可以压缩成下面这条链路：

```text
ParallelConfig
  → DCP / PCP process group
  → KV cache block size 对齐
  → CP-aware block table
  → CP-aware slot mapping
  → dcp_local_seq_lens
  → CommonAttentionMetadata
  → backend 返回 partial output + LSE
  → CP group 通信合并
  → merge_attn_states 得到最终 attention output
```

如果只记住三句话：

```text
1. DCP 切的是 decode 阶段的 KV context，不是简单切 batch。
2. DCP 从 KV cache slot mapping 开始就改变 global position 到 local slot 的映射。
3. DCP attention output 必须依赖 LSE 合并，不能直接 sum / all-reduce。
```

再补一句 PCP：

```text
PCP 切的是 prefill 的 query chunk，KV cache 在每个 PCP rank 上保持完整副本，
最后由 hidden states all-gather 拼回全局 batch。
```
