# 08. KV cache 如何受并行策略影响？

源码位置：

- `vllm/config/model.py`
- `vllm/config/parallel.py`
- `vllm/distributed/parallel_state.py`
- `vllm/model_executor/layers/attention/attention.py`
- `vllm/model_executor/layers/attention/mla_attention.py`
- `vllm/v1/kv_cache_interface.py`
- `vllm/v1/kv_cache_layout.py`
- `vllm/v1/core/kv_cache_utils.py`
- `vllm/v1/core/kv_cache_manager.py`
- `vllm/v1/core/kv_cache_coordinator.py`
- `vllm/v1/core/single_type_kv_cache_manager.py`
- `vllm/v1/worker/gpu/input_batch.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/block_table.py`
- `vllm/v1/worker/gpu/attn_utils.py`
- `vllm/v1/worker/utils.py`
- `vllm/v1/worker/gpu/kv_connector.py`
- `vllm/v1/attention/backend.py`
- `vllm/v1/attention/backends/utils.py`
- `vllm/v1/attention/backends/flash_attn.py`

本问题关注：KV cache 在 TP / PP / DP / EP / CP 下如何放置和访问，`block table / slot mapping` 是否随并行维度变化，KV cache shape 和 layout 如何由 attention backend、`KVCacheSpec` 与 `KVCacheLayout` 共同决定，以及 KV connector / external KV transfer 如何适配并行执行。

---

## 1. 一句话回答

KV cache 不是一个全局共享的大缓存，而是 **每个执行 rank 根据自己的并行身份持有本地 KV cache**。

可以先压缩成这条链路：

```text
ModelConfig / ParallelConfig
  → 计算本 rank 的 attention heads / KV heads / layer 范围 / DCP rank
  → Attention.get_kv_cache_spec()
      生成本 rank、本 layer 的 KVCacheSpec
  → KVCacheConfig / KVCacheGroup
      按 manager 策略和 block size 分组成 KV cache groups
  → allocate_kv_cache / create_kv_cache_views
      分配统一 backing allocation，并切成 per-layer [B, H, N, C] 视图
  → ModelRunner / InputBatch
      维护 block table，计算 slot mapping
  → Attention metadata / ForwardContext
      把 block table、slot mapping、seq_lens、dcp_local_seq_lens 传给 backend
  → Attention backend
      在本 rank KV cache 上写入本地 K/V，读取本地或 CP 分片 K/V
      必要时通过 TP/CP/PP/DP 周边通信完成整体执行
```

一句话记忆：

```text
TP 决定本 rank 有多少 KV heads，PP 决定本 rank 有哪些 layers，DP 决定有多少份独立 KV cache replica，DCP 决定同一请求的 KV context 是否按 position 分散到多个 ranks。
```

---

## 2. 本文要回答的问题

```text
TP 下 KV heads 是否按 rank 分片？
GQA / MQA 下 total KV heads 小于 TP size 怎么办？
PP 下哪些 stage 持有 KV cache？
DP 下不同 replica 的 KV cache 是否共享？
EP 会不会改变 attention KV cache？
DCP / PCP 如何改变 KV block、slot mapping 和本地 seq_lens？
block table / slot mapping 在并行下分别表示什么？
KV cache shape 为什么由 attention backend 和 KVCacheSpec 共同决定？
KV cache layout（LBNHC / LBHNC ...）是什么？
KV connector / external KV transfer 如何适配并行 rank？
```

---

## 3. 最小主链路

KV cache 与并行策略的关系可以分成六层：

```text
1. 配置层
   ParallelConfig 定义 TP / PP / DP / EP / DCP / PCP。

2. 模型层
   ModelConfig 根据 parallel_config 计算本 rank num_heads / num_kv_heads / layer 范围。

3. KV spec 层
   Attention / MLAAttention 为本 rank 的 attention layer 生成 KVCacheSpec。

4. KV 分配层
   KVCacheManager 按 request 分配逻辑 blocks；Worker 按 KVCacheConfig 分配物理 tensor。

5. batch 映射层
   BlockTables.block_tables 记录 request → block ids；slot_mapping 记录 token → local KV slot。

6. backend 执行层
   attention backend 根据 metadata 在本 rank KV cache 上更新和读取 KV。
```

对应到源码主路径：

```text
ModelConfig.get_num_kv_heads()
ModelConfig.get_num_attention_heads()
ModelConfig.get_layers_start_end_indices()
  → Attention.get_kv_cache_spec() / MLAAttention.get_kv_cache_spec()
  → AttentionSpec / MLAAttentionSpec / MambaSpec
  → KVCacheGroup(manager_config, block_size, dcp_sharded)
  → KVCacheConfig
  → GPUWorker.initialize_from_config()
  → GPUModelRunner.initialize_kv_cache()
  → init_kv_cache()
  → allocate_kv_cache() / create_kv_cache_views()
  → bind_kv_cache()
  → BlockTables.append_block_ids()
  → BlockTables.compute_slot_mappings()
  → build_attn_metadata() → CommonAttentionMetadata(block_table_tensor, slot_mapping, dcp_local_seq_lens)
  → Attention.forward() / backend impl.forward()
```

---

## 4. KV cache 的几层含义先分清

### 4.1 KVCacheSpec：描述一层 cache 应该长什么样

`KVCacheSpec`（`vllm/v1/kv_cache_interface.py`）是 per-layer 的 cache 规格。

当前代码里的具体 spec 类型包括：

```text
AttentionSpec          # 普通 paged attention（full attention 与 sliding window 共用）
MLAAttentionSpec       # MLA 的 compressed latent KV
HiddenStateCacheSpec   # 以 MLA latent 形式缓存 hidden states
MambaSpec              # Mamba 的 recurrent state（MultiComponentSpec）
HiSparsePageSpec / HiSparseHotPageSpec
ComponentSpec / MultiComponentSpec
```

sliding window 是 **manager 策略**（`SlidingWindowManager`），不是单独的 spec 类型；它仍然使用 `AttentionSpec`。

普通 attention 的核心字段是：

```text
block_size
dcp_sharded            # 该层/该 group 的 token positions 是否被 DCP 分片
num_kv_heads
head_size
head_size_v
dtype
kv_quant_mode
page_size_padded
block_stride_alignment
```

它表达的是：

```text
一个 KV block 有多少 token；
每个 token 有多少本地 KV heads；
每个 head 的维度是多少；
K/V 是否量化；
一个 page / block 要占多少 bytes。
```

### 4.2 KVCacheGroup / KVCacheConfig：描述本 worker 实际有哪些 cache group

KV cache 不一定每层一组。vLLM 会把 spec 相同、manager 策略相同、block size 相同的 layers 放进 KV cache groups。

可以理解为：

```text
KVCacheSpec：单层需要什么 cache。
ManagerConfig：这组 layers 用哪个 SingleTypeKVCacheManager 子类、带哪些参数。
KVCacheGroup：一组 layer 的 specs + manager 策略 + block_size + dcp_sharded + prefix_cacheable。
KVCacheConfig：当前 worker/rank 的全部 KV cache group 配置。
```

多 KV cache group 常见于：

```text
- sliding window + full attention 混合；
- MLA / full attention 混合；
- Mamba / attention hybrid；
- cross-layer KV sharing；
- encoder-decoder / cross attention 特殊路径。
```

`KVCacheGroup.from_layers()` 还会断言：

```text
同一 group 的 layers 必须共享 manager 策略、block size 和 dcp_sharded。
```

### 4.3 物理 KV cache tensor：真正的 GPU memory

Worker 初始化时会拿到已经规划好的 KV cache tensor，再按 layout 切成 per-layer 视图。

关键路径：

```text
KVCacheTensor(size, layers, layer_stride, block_stride, offset)
  → allocate_kv_cache() 分配一块统一 backing buffer
  → create_kv_cache_views(raw, spec, num_blocks, layout, tensor, kernel_block_size)
  → 每层得到一个 [B, H, N, C] 视图（C 以 bytes 计）
  → bind_kv_cache() 绑定到 forward context 的 attention layer
```

这说明：

```text
KV cache 的逻辑 block/page 由 KVCacheSpec 决定；
物理 stride / layout 由 KVCacheLayout（LBNHC / LBHNC / ...）和 KVCacheTensor 的 stride 字段决定；
最终 attention layer 通过 bind_kv_cache 拿到自己的 tensor view。
```

### 4.4 block table：请求到 blocks 的映射

`block table` 是请求级映射：

```text
request row → block ids
```

在 GPU block table 实现里：

```text
BlockTables.block_tables[group_id][req_index, block_index] = block_id
```

`BlockTables` 内部维护：

```text
num_kv_cache_groups x [max_num_reqs, max_num_blocks]
```

它不直接告诉某个 token 写哪个 slot，而是告诉：

```text
某个 request 在某个 KV cache group 下拥有哪些 blocks。
```

### 4.5 slot mapping：token 到本地 KV slot 的映射

`slot mapping` 是 token 级映射：

```text
token position → local KV cache slot id
```

普通情况下公式可以理解为：

```text
block_index  = position // block_size
block_offset = position % block_size
block_number = block_table[request, block_index]
slot_id      = block_number * block_size + block_offset
```

`BlockTables.compute_slot_mappings()` 用 Triton kernel 同时处理所有 group 和所有 token。

attention update 时通常只消费 slot mapping，不再重新理解 request 的 block 表。

---

## 5. TP 如何影响 KV cache

### 5.1 TP 先改变本 rank 的 attention heads

`ModelConfig.get_num_attention_heads()` 返回的是本 rank 的 local heads：

```text
local_num_heads = total_num_attention_heads // tensor_parallel_size
```

这意味着传给 `Attention(...)` 的 `num_heads` 通常已经不是全局值。

### 5.2 TP 改变本 rank 的 KV heads

普通 attention 的 KV heads 由：

```python
return max(1, total_num_kv_heads // parallel_config.tensor_parallel_size)
```

决定（`ModelConfig.get_num_kv_heads()`）。

关键点是 `max(1, ...)`：

```text
如果 total KV heads >= TP：
  每个 rank 持有 total_num_kv_heads / TP 个 KV heads。

如果 total KV heads < TP：
  每个 rank 至少持有 1 个 KV head。
  KV heads 会在多个 TP ranks 上复制或形成本地可用视图。
```

这对 MQA / GQA 很重要。

### 5.3 MLA 的 KV heads 固定为 1

如果模型使用 MLA：

```text
get_num_kv_heads() 直接返回 1。
```

因为 MLA decode 路径更接近 MQA：KV cache 存的是 compressed latent KV，而不是传统每个 query head 对应一组 K/V。

### 5.4 TP 后 KVCacheSpec 记录的是本 rank local KV heads

`Attention.get_kv_cache_spec()` 会把 `self.num_kv_heads` 写入 spec：

```text
AttentionSpec(
  block_size=...,
  num_kv_heads=self.num_kv_heads,
  head_size=self.head_size,
  head_size_v=self.head_size_v,
  dtype=...,
  kv_quant_mode=...,
)
```

所以：

```text
KV cache 的物理形状是 per-rank 的。
TP 已经体现在 num_kv_heads 上。
```

### 5.5 TP 下每个 rank 写自己的 KV cache

attention forward 中会把 K/V reshape 成本地形状：

```text
key   → [num_tokens, local_num_kv_heads, head_size]
value → [num_tokens, local_num_kv_heads, head_size_v]
```

然后通过当前 layer 的 `kv_cache` 和 `slot_mapping` 更新本 rank KV cache。

因此 TP 下不是所有 rank 写同一份 KV cache，而是：

```text
每个 TP rank 持有自己本地 heads 对应的 KV cache。
```

### 5.6 TP 不改变 block id 的逻辑语义

TP 改变的是 head 维度，不是 request 的 block 分配语义。

也就是说：

```text
block_id = 第几个 KV block
```

在 TP rank 上仍然表示本 rank 本地 KV cache tensor 中的 block。

但同一个 request 在不同 TP ranks 上会有各自本地的 KV cache 内容：

```text
rank 0 block 10：保存 rank 0 负责的 KV heads；
rank 1 block 10：保存 rank 1 负责的 KV heads；
...
```

block id 可以相同，但物理 tensor 是 rank-local 的。

---

## 6. GQA / MQA 下 TP 与 KV cache 的特殊点

### 6.1 MHA

MHA 通常满足：

```text
total_num_attention_heads == total_num_kv_heads
```

TP 后：

```text
local_q_heads  = total_q_heads / TP
local_kv_heads = total_kv_heads / TP
```

每个 rank 的 KV cache 保存自己那组 KV heads。

### 6.2 GQA

GQA 通常满足：

```text
total_q_heads > total_kv_heads
```

TP 后需要看 `total_kv_heads` 和 `TP` 的大小关系：

```text
如果 total_kv_heads >= TP：
  KV heads 按 TP rank 分片。

如果 total_kv_heads < TP：
  每个 TP rank 至少有 1 个 KV head，KV heads 会被复制到多个 rank 的本地 cache 视图。
```

backend 内部常用本地值计算：

```text
num_queries_per_kv = local_num_heads // local_num_kv_heads
```

### 6.3 MQA

MQA 可以看作：

```text
total_num_kv_heads = 1
```

如果 `TP > 1`，`max(1, total_num_kv_heads // TP)` 仍然让每个 rank 有 1 个本地 KV head。

否则某些 rank 会没有 KV head，attention kernel 无法正常执行。

### 6.4 DCP + GQA 的额外校验

`ModelConfig.verify_with_parallel_config()` 在非 MLA 模型上要求：

```text
dcp_size > pcp_size 时：
  tp_size > total_num_kv_heads（除非模型声明 supports_multi_kv_head_dcp 让 DCP group 横跨整个 KV head）
  query heads per KV head 必须能被 dcp_size（或 dcp_size // pcp_size）整除
```

这说明 GQA / MQA 下 DCP 不能随意配置。

### 6.5 容易误解的点

```text
误解：TP=8 且 total_kv_heads=1 时，只有一个 rank 持有 KV cache。

实际：每个 TP rank 至少有一个 local KV head 视图，KV cache 是 rank-local 的。
```

---

## 7. PP 如何影响 KV cache

### 7.1 PP 切的是 layers，不是 heads

Pipeline parallel 根据当前 rank 计算负责的 layer 范围：

```text
pp_rank = (rank // (tensor_parallel_size * prefill_context_parallel_size)) % pipeline_parallel_size
start, end = get_pp_indices(total_num_hidden_layers, pp_rank, pp_size)
```

所以 PP 对 KV cache 的直接影响是：

```text
当前 PP rank 只构造 / 持有自己 stage 内 attention layers 的 KV cache。
```

### 7.2 每个 PP stage 只绑定自己的 KV cache

`bind_kv_cache()` 会把已分配的 `kv_caches[layer_name]` 绑定到 forward context 里的 attention layer：

```text
forward_context.no_compile_layers[layer_name].kv_cache = kv_cache
```

这意味着：

```text
如果某个 layer 不在当前 PP stage，当前 rank 不会持有它的 attention layer，也不会绑定它的 KV cache。
```

### 7.3 PP 下请求会穿过多个 stage，但 KV cache 不跨 stage 合并

PP forward 大致是：

```text
first PP rank：接收 token / embeddings，执行前几层；
middle PP rank：接收 intermediate tensors，执行中间层；
last PP rank：执行末尾层，并负责 logits / sampling。
```

KV cache 的归属仍然是：

```text
stage 0 的 layers → stage 0 ranks 的 KV cache；
stage 1 的 layers → stage 1 ranks 的 KV cache；
...
```

不会出现一个 PP rank 直接读取另一个 PP rank 某层 KV cache 的常规路径。

### 7.4 PP 对 block table 的影响

从 request 语义看，同一个请求在各 PP stage 都需要对应的 KV blocks。

但从物理视角看：

```text
每个 PP stage 的 block table 指向当前 stage 本地 layers 的 KV cache。
```

因此 PP 下要注意：

```text
block id 是当前 rank / 当前 stage 本地 KV cache 的 block id；
不是跨 PP stages 的全局物理内存地址。
```

### 7.5 PP 与 speculative decoding

源码里 speculative draft model 相关逻辑只在 last PP rank 上初始化：

```text
if self.is_last_pp_rank:
  self.speculator = init_speculator(...)
```

这说明 PP 不只是影响 KV cache layer 归属，也影响：

```text
哪些 rank 执行 logits / sampling / speculative decode 相关逻辑。
```

但 attention KV cache 本身仍按 layer 所在 PP stage 分配。

---

## 8. DP 如何影响 KV cache

### 8.1 DP replica 的 KV cache 是独立的

Data parallel 扩展的是 replica / batch 维度。

每个 DP replica 有自己的：

```text
running requests
InputBatch
KVCacheManager
BlockPool
KV cache tensors
block table
slot mapping
attention metadata
```

因此：

```text
DP 不共享同一份 KV cache。
```

### 8.2 DP 不改变单个 attention backend 的 KV shape

对单个 replica 内的某个 rank：

```text
local_num_heads / local_num_kv_heads 仍由 TP 决定；
layer 范围仍由 PP 决定；
context 切分仍由 DCP 决定。
```

DP 主要增加的是：

```text
系统中有多少份独立的 KV cache 副本在并行服务不同请求。
```

### 8.3 DP 外层需要同步执行状态，但不是同步 KV tensor

DP 可能需要同步：

```text
- 哪些 replica 仍有未完成请求；
- pause / stop / engine progress；
- profile / padding / 0-token step；
- 外部 launcher 或外部负载均衡下的调度协调。
```

但常规推理中不会把一个 replica 的 KV cache tensor 直接同步给另一个 replica。

### 8.4 DP 与 KV connector 的关系

如果启用了 external KV transfer，DP replica-local 的原则仍然存在，但 connector 需要知道：

```text
哪个 request；
哪些 block ids；
属于哪个 worker / rank；
load / save 是否完成；
是否有 invalid block ids；
```

Worker 侧会在 forward 前后调用 KV connector，并把 `kv_connector_worker_meta` 等信息带回 Scheduler。

所以：

```text
DP 本身不共享 KV cache；
KV connector 是额外的跨实例 / 跨进程 KV 传输机制，需要显式 metadata 协调。
```

---

## 9. EP 如何影响 KV cache

### 9.1 EP 主要作用在 MoE expert 层

Expert parallel 切分的是 MoE experts，不是 dense attention 的 KV cache。

因此 EP 对 attention KV cache 的直接影响通常是：

```text
没有直接改变 KV cache shape；
没有直接改变 block table / slot mapping 公式；
没有让 attention KV heads 按 expert rank 切分。
```

### 9.2 EP 与 attention 的交叉点在 hidden states 和执行一致性

MoE 模型中 attention 和 expert layers 交替出现：

```text
attention → MoE MLP → attention → MoE MLP ...
```

EP 会影响 attention 前后的 hidden states 如何 dispatch / combine，但 attention KV cache 仍由 attention layer 自己管理。

`parallel_state.py` 中 EP group 的宽度是：

```text
data_parallel_size * prefill_context_parallel_size * tensor_parallel_size
```

并提供 expert dispatch / combine 相关通信能力。

### 9.3 DP + EP 场景需要更关注一致性

在 DP + EP 下，系统可能需要保证同一个 DP group 内 expert 输出、padding、profile run 等行为一致。

但这属于 MoE / hidden state 执行约束，不是 KV cache 分配公式变化。

可以总结为：

```text
EP 不直接改 KV cache；
EP 改的是 attention 周边 MoE 层的 expert dispatch / combine 和 hidden state 布局。
```

---

## 10. CP / DCP / PCP 如何影响 KV cache

### 10.1 CP 切的是同一请求的 context KV

Context Parallel 的核心是：

```text
把同一个 request 的 KV context 按 position 分散到多个 CP ranks。
```

这和 TP / PP / DP 都不一样：

```text
TP：切 heads / hidden / weights；
PP：切 layers；
DP：切 replica / requests；
DCP：切同一个请求的 context positions。
```

### 10.2 DCP 复用已有 rank，不增加 world size

`ParallelConfig.decode_context_parallel_size` 的注释说明：

```text
DCP does not expand the process world size.
pcp == 1 时复用 TP ranks；pcp > 1 时横跨 PCP 轴或整个 TP x PCP 块。
```

校验逻辑：

```text
pcp == 1：tp_size % dcp_size == 0
pcp > 1 ：dcp_size ∈ {1, pcp_size, tp_size * pcp_size}
```

所以 DCP 和 TP 的关系是：

```text
TP 决定已有 rank 如何切权重 / heads；
DCP 复用这些 rank，在现有 rank mesh 上组织 context-parallel 通信域。
```

### 10.3 cp_kv_cache_interleave_size 只服务 DCP

`cp_kv_cache_interleave_size` 的注释定义的是 DCP 内部交错：

```text
Store interleave_size tokens on dcp_rank i, then store next
interleave_size tokens on dcp_rank i+1.
```

因此 CP-aware KV cache 布局看的是 dcp_rank / dcp_world_size，不是 PCP rank。

### 10.4 DCP 会减少每个 rank 最坏 KV memory

per-group 的最坏 KV 内存由 `KVCacheGroup.max_memory_usage_bytes()` 计算：

```text
blocks = manager_cls.max_allocated_blocks_per_request(config, spec.block_size, spec.dcp_sharded, vllm_config)
bytes  = blocks * spec.page_size_bytes
```

而 manager 的默认实现里：

```text
if dcp_sharded and dcp_world_size > 1:
  max_model_len = ceil(max_model_len / dcp_world_size)
max_blocks = ceil(max_model_len / block_size)
```

含义是：

```text
同一个请求的上下文 KV 被多个 DCP ranks 分摊；
每个 dcp_sharded group 的每个 rank 只需要保存约 1 / dcp_world_size 的 KV tokens。
```

### 10.5 SlidingWindow / ChunkedLocal / Mamba 当前拒绝 DCP 分片

`single_type_kv_cache_manager.py` 中相关断言：

```text
SlidingWindowManager.max_allocated_blocks_per_request：
  "DCP not support sliding window."
SlidingWindowManager / ChunkedLocalAttentionManager / MambaManager：
  assert dcp_world_size == 1, "DCP not support ..."
```

这说明 CP 不是一个能和所有 KV cache 类型无条件叠加的开关。

### 10.6 PCP 不改变 KV cache 布局

PCP 下 KV cache 在每个 PCP rank 上保持完整副本；PCP 只切 worker 侧的 prefill query chunk（`PCPManager`），
并通过 `get_pcp_group().all_gather` 把 hidden states 拼回全局 batch。

---

## 11. CP-aware slot mapping 如何改变写入位置

### 11.1 普通 slot mapping

普通情况下：

```text
block_index  = position // block_size
block_offset = position % block_size
slot_id = block_number * block_size + block_offset
```

### 11.2 CP 下 slot mapping 会判断 token 属不属于当前 rank

CP 下（只对 `dcp_sharded` 的 group）公式变成：

```text
virtual_block_size   = block_size * CP_SIZE
virtual_block_index  = position // virtual_block_size
virtual_block_offset = position %  virtual_block_size

is_local = virtual_block_offset // CP_INTERLEAVE % CP_SIZE == cp_rank

rounds       = virtual_block_offset // (CP_INTERLEAVE * CP_SIZE)
remainder    = virtual_block_offset % CP_INTERLEAVE
local_offset = rounds * CP_INTERLEAVE + remainder
local_position = virtual_block_index * block_size + local_offset
slot_id = block_number * block_size + (local_position % block_size)
```

如果不是当前 rank 负责的 token：

```text
slot_id = PAD_SLOT_ID
```

对非 dcp_sharded 的 group：

```text
local_position = position
```

这就是 CP 对 KV cache 写入最直接的影响：

```text
global position 不再总是写当前 rank；
只有属于当前 CP rank 的 positions 才写本地 KV cache。
```

### 11.3 cp_kv_cache_interleave_size 的直观理解

假设：

```text
CP_SIZE = 2
block_size = 8
```

如果：

```text
CP_INTERLEAVE = 1
```

则 token 级轮转：

```text
position 0 → rank 0
position 1 → rank 1
position 2 → rank 0
position 3 → rank 1
```

如果：

```text
CP_INTERLEAVE = 4
```

则每 4 个 token 轮转：

```text
position 0-3   → rank 0
position 4-7   → rank 1
position 8-11  → rank 0
position 12-15 → rank 1
```

所以 `cp_kv_cache_interleave_size` 控制的是：

```text
global positions 在 DCP ranks 间交错存储的粒度。
```

---

## 12. DCP local seq lens 为什么需要单独计算

### 12.1 全局 seq_lens 不等于本 rank 可见 KV 长度

在 DCP 下：

```text
seq_lens：请求的全局上下文长度；
dcp_local_seq_lens：当前 DCP rank 本地实际保存 / 可见的上下文长度。
```

Worker 在构造 attention metadata 时会计算：

```text
prepare_dcp_local_seq_lens(
  dcp_local_seq_lens,   # 调用方持有的 buffer
  seq_lens,
  num_reqs,
  dcp_size,
  dcp_rank,
  cp_interleave,
  num_reqs_padded=...,
)
```

其 Triton kernel 使用与 slot mapping 相同的规则：

```text
rounds      = seq_lens // (dcp_size * cp_interleave)
remainder   = seq_lens % (dcp_size * cp_interleave)
remainder   = clamp(remainder - dcp_rank * cp_interleave, 0, cp_interleave)
local_lens  = rounds * cp_interleave + remainder
```

### 12.2 attention backend 需要它做本地 context attention

DCP backend 不能只拿全局 `seq_lens`，否则会以为本 rank 拥有完整 KV context。

它需要知道：

```text
当前 rank 的本地 KV context 有多长；
block table 中哪些 blocks 对应本地 context；
本地 partial attention 应该覆盖哪些 positions。
```

因此 `CommonAttentionMetadata` 专门包含：

```text
dcp_local_seq_lens
dcp_local_seq_lens_cpu_upper_bound
```

FlashAttention metadata builder 用 `get_dcp_local_seq_lens()`（`vllm/v1/attention/backends/utils.py`）把

```text
context_kv_lens = seq_lens - query_lens
```

转成 `dcp_context_kv_lens`，并据此决定 `max_dcp_context_kv_len`。

---

## 13. block table 在 CP 下的语义变化

CP 下 block table 仍然是：

```text
request → block ids
```

但 block 的含义变成：

```text
当前 CP rank 本地 KV storage 中的 block。
```

global position 到本地 block 的索引使用：

```text
position // (block_size * CP_SIZE)
```

这表示：

```text
多个 CP ranks 共同覆盖一个全局 block span；
每个 rank 在这个 span 里只保存自己负责的 interleaved positions。
```

所以：

```text
CP 不只是 attention backend 的通信优化；
它从 slot mapping / block table 解释层就改变了 global position → local slot 的映射。
```

---

## 14. KV cache shape 为什么和 backend 相关

### 14.1 spec 决定逻辑形状，layout 决定物理 stride

逻辑形状由 `compute_layer_kv_cache_shape_bytes()` 给出：

```text
(num_blocks * blocks_per_page, num_heads, num_kernel_states, state_content_size_bytes)
```

物理 stride 由 `compute_layout_strides()` 按 `KVCacheLayout.stride_order` 计算，例如：

```text
LBNHC = (0, 1, 3, 2, 4)   # [L, B, N, H, C]
LBHNC = ...
LHBNC = ...
BLHNC / BLNHC / BHLNC ...
```

`KVCacheLayout` 定义在 `vllm/v1/kv_cache_layout.py`；旧名字 `NHD` / `HND` 分别是 `LBNHC` / `LBHNC` 的别名。

所以：

```text
具体 shape / stride 不能由 Scheduler 推断，必须由 spec + layout 共同决定。
```

### 14.2 backend 声明它能消费哪些 layout

`AttentionBackend.supported_kv_cache_layouts()` 返回：

```text
该 backend kernel 能消费的 layout 元组（最优先在前）；
None 表示 kernel 不关心 layout、没有偏好。
```

例如某些 backend 只支持 `LBNHC`，某些支持 `LBNHC / LBHNC / BLHNC` 等。

### 14.3 KV cache tensor reshape 入口

`allocate_kv_cache()`（`vllm/v1/worker/utils.py`）会：

```text
1. 校验所有 KVCacheTensor 共享同一块 backing allocation；
2. 分配 raw buffer；
3. 对每个 tensor 调 create_kv_cache_views():
   根据 raw 字节数算 num_blocks；
   按 spec.block_size / kernel_block_size 算 kernel blocks；
   按 layout + layer_stride / block_stride 构造 as_strided 视图；
4. 返回 layer_name → tensor view。
```

所以：

```text
KV cache layout 是 attention backend（支持集合）、KVCacheSpec 和 KVCacheLayout 共同决定的，不是固定格式。
```

---

## 15. attention metadata 如何承接 KV cache 与并行

`CommonAttentionMetadata` 是 backend builder 的公共输入（`vllm/v1/attention/backend.py`）。

和 KV cache / 并行最相关的字段包括：

```text
query_start_loc / query_start_loc_cpu
seq_lens
num_reqs
num_actual_tokens
max_query_len
max_seq_len
block_table_tensor
slot_mapping
causal
encoder_seq_lens
dcp_local_seq_lens
dcp_local_seq_lens_cpu_upper_bound
positions
is_prefilling
seq_lens_cpu_upper_bound
```

可以按职责理解：

```text
block_table_tensor：
  request → local blocks。

slot_mapping：
  current tokens → local KV slots。

seq_lens / max_seq_len：
  全局逻辑上下文长度。

dcp_local_seq_lens：
  DCP 下当前 rank 的本地上下文长度。

positions：
  global token positions，用于 RoPE、slot mapping、某些 backend metadata。

query_start_loc：
  batch 内每个 request 的 query span 边界。
```

注意：

```text
attention backend 不直接读 Scheduler 的 KVCacheManager；
它读的是 ModelRunner 构造好的 block table / slot mapping / metadata。
```

---

## 16. KV cache group / attention group 与并行的关系

### 16.1 为什么要分 group

不同 attention layers 可能有不同 KV cache spec、manager 策略或 backend metadata 需求。

因此 vLLM 会形成：

```text
KV cache group：
  KV cache 分配和 block table 的单位。

attention group：
  attention metadata builder 和 backend 构造的单位。
```

### 16.2 多 group 下 block table / slot mapping 是按 group 组织的

`BlockTables` 内部维护：

```text
block_tables[group_id]  : [max_num_reqs, max_num_blocks]
slot_mappings           : [num_kv_cache_groups, max_num_batched_tokens]
```

这说明：

```text
同一个 request 在不同 KV cache groups 下可能有不同 block table；
同一个 token 在不同 group 下也可能映射到不同 slot。
```

### 16.3 CP + hybrid KV cache 的当前限制

Context Parallel 会改变 block 对齐和 slot mapping。

当前代码允许 DCP 与多 group / 多 block size 的 hybrid KV cache 共存，但有条件：

```text
scheduler_block_size = LCM(各 group 有效 block size)
每个参与 DCP 分片的 group 必须是 FullAttentionManager 及其子类；
SlidingWindow / ChunkedLocal / Mamba group 必须 dcp_sharded == False。
```

相关限制在 `resolve_kv_cache_block_sizes()`、`kv_cache_coordinator.py` 和各 manager 的断言中体现。

---

## 17. Prefix cache 在并行下怎么理解

### 17.1 Prefix cache 的 block hash 是逻辑层面的

Prefix cache 命中发生在 Scheduler / KVCacheManager 层。

它判断的是：

```text
某个请求前缀对应的 blocks 是否已经存在并可复用。
```

Worker / ModelRunner 只消费结果：

```text
num_computed_tokens
block_ids
new_block_ids_to_zero
```

### 17.2 TP 下 prefix cache 复用的是各 rank 本地 KV heads

TP rank 的 KV cache 是本地 heads 视图。

因此 prefix cache 命中可以理解为：

```text
同一个逻辑 prefix 在每个 TP rank 上复用对应本地 KV heads 的 blocks。
```

### 17.3 PP 下 prefix cache 复用各 stage 的 layers

PP stage 只持有自己 layers 的 KV cache。

因此同一请求的 prefix cache 在物理上分布在不同 PP stages：

```text
stage 0 复用 stage 0 layers 的 prefix KV；
stage 1 复用 stage 1 layers 的 prefix KV；
...
```

### 17.4 DCP 下 prefix cache 对齐粒度必须覆盖完整 DCP group

启用 DCP 分片时，Scheduler 对该 group 使用更大的 scheduler block size：

```text
scheduler_block_size = cache_config.block_size * dcp
```

多 group 时再取 LCM；`hash_block_size` 由 `prefix_match_unit` 或可缓存 group 的 GCD 给出，并必须整除所有可缓存 group 的 block size。

原因是：

```text
prefix cache 的逻辑 block 必须覆盖所有 DCP ranks 的 interleaved positions；
否则不同 DCP ranks 可能对同一个 prefix 是否完整产生不同判断。
```

---

## 18. KV connector / external KV transfer 如何适配并行

### 18.1 KV connector 包在 forward 上下文周围

`vllm/v1/worker/gpu/kv_connector.py` 中的 `KVConnector` 定义了 ModelRunner 依赖的生命周期：

```text
handle_preemptions(scheduler_output)
pre_forward(scheduler_output, input_batch, attn_metadata)
finish_forward()
post_forward(finished_req_ids, defer_finalize) -> KVConnectorOutput | None
finalize_step()
no_forward(scheduler_output) -> ModelRunnerOutput
add_kv_checksums(output)
poll() / next_poll_time() / transfer_results_taker()
```

`ActiveKVConnector` 负责把 KV caches 注册给 `get_kv_transfer_group()`：

```text
kv_connector.register_kv_caches(kv_caches_dict)
```

所以 KV connector 不是 attention forward 后的旁路补丁，而是：

```text
嵌在 ModelRunner 执行上下文里的 KV load/save 生命周期。
```

### 18.2 KV connector 需要 backend 支持

`AttentionBackend` 提供：

```text
supports_kv_connector()
```

默认返回 `True`，但某些平台 / backend 可能因为 KV layout 不兼容而不支持。

例如 ROCm 平台上：

```text
Keep ROCM_ATTN disabled for KV connectors until connector transfer
semantics are validated for its asymmetric native K/V cache views.
```

也就是 `ROCM_ATTN` 在 `use_kv_connector` 时不会出现在候选 backend 列表里。

### 18.3 external KV transfer 必须理解 rank-local KV cache

因为 KV cache 是 rank-local 的，external KV transfer 不能只说：

```text
request X 的 block 10
```

还必须隐含或显式处理：

```text
- TP rank：这份 block 对应哪些 local KV heads；
- PP rank：这份 block 对应哪些 layers；
- DP replica：这份 block 属于哪个 replica / worker；
- CP rank：这份 block 对应哪些 interleaved positions / cp_kv_cache_interleave_size；
- KV cache group：这份 block 属于哪个 group；
- backend layout：这份 block 在 tensor 中如何排列。
```

### 18.4 connector 也要按 backend layout / stride 工作

KV connector 注册的是 `kv_caches_dict` 里的真实 tensor 视图（由 `create_kv_cache_views()` 生成），并复用 `copy_kv_blocks` 等 host transfer 操作。

这说明：

```text
external KV transfer 传输的不是抽象 token，而是 backend layout 下的 KV block bytes / tensor view。
```

### 18.5 0-token step 也可能推进 KV connector

如果本轮没有可执行 token，但有 KV transfer 需要推进，ModelRunner 会走：

```text
kv_connector.no_forward(scheduler_output)
```

因此：

```text
没有 forward 不等于完全不碰 KV 状态；
KV connector 仍可能 load / save / finalize。
```

---

## 19. 并行策略对 block table / slot mapping 的影响汇总

### 19.1 TP

```text
block table：
  逻辑上仍是 request → block ids。

slot mapping：
  仍是 token → local slot。

变化点：
  local slot 对应本 TP rank 的 local KV heads。
```

### 19.2 PP

```text
block table：
  当前 PP stage 本地 layers 的 request → block ids。

slot mapping：
  当前 stage 本地 attention layers 使用。

变化点：
  当前 rank 只持有本 stage layers 的 KV cache。
```

### 19.3 DP

```text
block table：
  每个 DP replica 独立维护。

slot mapping：
  每个 DP replica 独立计算。

变化点：
  不同 replica 不共享 KV cache。
```

### 19.4 EP

```text
block table：
  不因 EP 本身改变。

slot mapping：
  不因 EP 本身改变。

变化点：
  EP 影响 MoE hidden state dispatch / combine，不直接影响 dense attention KV cache。
```

### 19.5 CP / DCP

```text
block table：
  block 表示当前 DCP rank 本地 storage 中的 block。

slot mapping：
  global position → local slot；非本 rank token → PAD_SLOT_ID。

变化点：
  同一个 request 的 context KV 被多个 DCP ranks 分摊；
  非 dcp_sharded 的 group 仍按原始 position 映射。
```

---

## 20. 并行策略对 KV cache shape 的影响汇总

### 20.1 TP 改变 num_kv_heads

```text
KV cache shape 中的 num_kv_heads 是 local_num_kv_heads。
```

例如普通 attention 可理解为：

```text
[num_blocks, num_kv_heads, block_size, 2 * head_size]
```

或 backend / layout 自定义的等价布局。

### 20.2 PP 改变 layer 数量

```text
当前 rank 只为本 PP stage 的 layers 分配 KV cache。
```

它不直接改变单层 KV cache 的 head shape。

### 20.3 DP 增加 replica 数量

```text
DP 不改变单个 replica 内 KV cache shape；
它增加 KV cache 副本数量。
```

### 20.4 EP 不改变 attention KV cache shape

```text
EP 不直接改变 dense attention KV shape。
```

### 20.5 CP 减少本地可保存的 context tokens

```text
max_model_len_local ≈ ceil(max_model_len / dcp_world_size)   # 仅 dcp_sharded group
```

但单个 local block 的 shape 仍由 spec + layout 决定。

### 20.6 backend + layout 决定最终 tensor layout

最终 layout 入口是：

```text
AttentionBackend.supported_kv_cache_layouts()
create_kv_cache_views(raw, spec, num_blocks, layout, tensor, kernel_block_size)
```

因此即使并行参数相同，不同 backend / 不同 `VLLM_KV_CACHE_LAYOUT` 的物理 KV cache layout 也可能不同。

---

## 21. 从一次 forward 看 KV cache 与并行

可以把一次执行串成下面这条线：

```text
Scheduler
  → 为请求分配 / 复用 KV blocks
  → 输出 block_ids / num_computed_tokens / new_block_ids_to_zero / kv_connector_metadata

Worker / ModelRunner
  → add_requests / update_requests / finish_requests / free_states
      更新请求状态，把 block_ids 写入 InputBatch / BlockTables
  → block_tables.apply_staged_writes()
  → prepare_inputs()
      计算 positions / query_start_loc / seq_lens
  → BlockTables.compute_slot_mappings()
      普通：position → block_id + offset
      CP：position → 当前 DCP rank local slot 或 PAD_SLOT_ID
  → model_state.prepare_attn() → build_attn_metadata()
      构造 block_table_tensor / slot_mapping / dcp_local_seq_lens
  → set_forward_context(...)
      把 metadata 和 per-layer slot mapping 放进 forward context

Attention layer
  → query/key/value reshape 成 local heads
  → 用 slot_mapping 更新本 rank KV cache
  → 用 block_table + seq_lens 读取历史 KV
  → DCP 时只读本地 context KV，并用 LSE 合并 partial outputs
```

这条链路里：

```text
Scheduler 管逻辑资源账本；
Worker 管本 rank 物理 cache 和映射；
backend 管具体 KV layout 与 attention kernel。
```

---

## 22. 与 attention backend 的关系

### 22.1 backend 选择会受 KV cache dtype / block size / connector / CP 影响

`AttentionBackend.validate_configuration()` 会检查：

```text
head_size
dtype
kv_cache_dtype
block_size
use_mla
has_sink
use_sparse
use_mm_prefix
use_per_head_quant_scales
attn_type
has_sliding_window
use_non_causal
use_batch_invariant
use_kv_connector
use_pcp
use_dcp
use_rswa
use_hisparse
use_adaptive_verification
```

其中和 KV cache / 并行关系较强的是：

```text
TP：改变 local heads / KV heads；
DCP：要求 backend 能返回 decode LSE（supports_dcp + can_return_lse_for_decode）；
PCP：要求 backend 声明 supports_pcp()；
KV connector：要求 layout / backend 支持外部 KV 传输；
block size：影响 paged attention kernel 支持性。
```

### 22.2 DCP 要求 backend 返回 LSE

`AttentionImplBase` 中：

```text
need_to_return_lse_for_decode = dcp_world_size > 1 and can_return_lse_for_decode
```

DCP 下 partial attention output 不能直接相加，必须用 LSE 修正。

### 22.3 DCP 的 merge 不是普通 all-reduce

DCP 每个 rank 计算的是：

```text
partial_out_i = softmax(Q K_i^T) V_i
partial_lse_i = logsumexp(Q K_i^T)
```

最终需要：

```text
用所有 partial_lse_i 计算全局 softmax 分母，
再加权合并 partial_out_i。
```

相关合并路径包括：

```text
cp_lse_ag_out_rs
cp_lse_ag_out_ar
dcp_a2a_lse_reduce
merge_attn_states
```

它们分别位于 `vllm/v1/attention/ops/dcp.py` 和 `vllm/v1/attention/ops/merge_attn_states.py`。

---

## 23. KV cache 与 CUDA graph / padding 的关系

CUDA graph 要求很多 tensor shape 稳定，因此 KV cache 映射也要支持 padding。

`BlockTables.compute_slot_mappings()` 的 Triton kernel 会在最后一个 program 中把 padding 区域填成：

```text
PAD_SLOT_ID
```

它从实际 token 数开始填，而不是从 padded 数开始，原因是：

```text
chunked prefill 时，真实 token 与 padded token 之间可能残留上一步的有效 slot id。
```

这很重要：

```text
padding token 不应该写入真实 KV cache；
旧 step 残留的 slot id 不能污染当前 cudagraph 执行。
```

DCP 下非本 rank token 也会映射成 `PAD_SLOT_ID`。

因此 `PAD_SLOT_ID` 同时承担两类语义：

```text
1. padding / 无效 token；
2. CP 下不属于当前 rank 的 token。
```

---

## 24. 和 Scheduler / KVCacheManager 的边界

### 24.1 Scheduler / KVCacheManager 负责

```text
- 判断请求是否能分配 KV blocks；
- prefix cache lookup / block hash；
- allocate_slots / free / evict；
- 维护 block ref_cnt；
- 处理 preemption / recompute；
- 生成 block_ids / new_block_ids_to_zero；
- 生成 KV connector metadata；
- 在 CP 下使用正确 scheduler_block_size / hash_block_size。
```

### 24.2 Worker / ModelRunner 负责

```text
- 分配或接收本 rank 物理 KV cache tensor；
- 将 block_ids 写入 InputBatch / BlockTables；
- zero 新分配的 physical blocks；
- 计算 positions / slot mapping；
- 构造 CommonAttentionMetadata；
- 将 KV cache 绑定到 attention layers；
- 驱动 KV connector load/save/finalize。
```

### 24.3 Attention backend 负责

```text
- 声明支持的 KV cache layout；
- 更新本 rank KV cache；
- 根据 block table / slot mapping / seq_lens 读取 KV；
- DCP 下执行 partial attention 和 LSE merge；
- 声明自己支持哪些 dtype / block size / connector / CP 能力。
```

### 24.4 一句话边界

```text
Scheduler 管“应该用哪些 blocks”，ModelRunner 管“这些 blocks 在本 rank 怎么映射成 slots”，backend 管“这些 slots 的 KV tensor 怎么读写”。
```

---

## 25. 容易混淆的点

### 25.1 KV cache 是所有 ranks 共享的吗？

不是。

```text
KV cache 是 rank-local 的物理 tensor。
```

不同并行维度只是在逻辑上让这些本地 KV cache 共同组成完整执行。

### 25.2 TP 下 block id 相同是否表示同一块物理内存？

不是。

```text
不同 TP ranks 上的 block id 只是各自本地 KV cache tensor 的索引。
```

它们保存的是不同 local KV heads 或复制后的 local KV head 视图。

### 25.3 PP rank 会持有所有 layers 的 KV cache 吗？

不会。

```text
PP rank 只持有自己 stage 内 attention layers 的 KV cache。
```

### 25.4 DP replicas 会共享 prefix cache 的物理 blocks 吗？

常规推理中不会。

```text
DP replica 的 KV cache / block table / slot mapping 是独立的。
```

如果要跨实例复用，需要 external KV transfer / connector 显式介入。

### 25.5 EP 会改变 attention KV heads 吗？

不会。

```text
EP 切 MoE experts，不切 dense attention KV heads。
```

attention KV heads 主要由 TP / model config 决定。

### 25.6 DCP 是不是只改 attention 通信？

不是。

DCP 同时改变：

```text
- 每 rank 最大 KV memory；
- global position 到 local slot 的映射；
- block table 的解释；
- dcp_local_seq_lens；
- attention backend partial output + LSE merge。
```

### 25.7 block table 和 slot mapping 是一回事吗？

不是。

```text
block table：request → block ids
slot mapping：token → local KV slot
```

### 25.8 KV cache shape 是不是固定 `[2, num_blocks, block_size, heads, dim]`？

不是。

```text
最终 shape / stride 由 KVCacheSpec、KVCacheLayout 和 backend 支持的 layout 集合共同决定。
```

MLA、FlashInfer、ROCm、量化 KV cache、blocks-first layout 都可能不同。

### 25.9 CP 下非本 rank token 会写 KV cache 吗？

不会。

```text
slot mapping 会把非本 rank token 映射为 PAD_SLOT_ID。
```

### 25.10 KV connector 是否只需要 request id？

不够。

KV connector 还必须处理：

```text
layer / group / block id / rank / backend layout / CP interleave / load-save 状态。
```

---

## 26. 最终可以记成一张表

| 并行维度 | 对 KV cache 的直接影响 | 对 block table / slot mapping 的影响 | 关键源码 |
|---|---|---|---|
| TP | 改变本 rank `num_heads / num_kv_heads`，KV cache 保存 local KV heads | block id 仍是本地 block；slot 对应本 rank local heads | `ModelConfig.get_num_kv_heads`、`Attention.get_kv_cache_spec` |
| PP | 当前 rank 只持有本 stage layers 的 KV cache | block table 指向本 stage 本地 layers 的 blocks | `ModelConfig.get_layers_start_end_indices`、`bind_kv_cache` |
| DP | 每个 replica 有独立 KV cache 副本 | 每个 replica 独立维护 block table / slot mapping | `ParallelConfig`、`KVCacheManager` |
| EP | 不直接改变 dense attention KV cache | 不直接改变 block table / slot mapping | `parallel_state.py` 的 EP group |
| DCP | 同一请求 context KV 按 DCP ranks 分片（仅 dcp_sharded group） | global position → local slot；非本 rank → `PAD_SLOT_ID` | `resolve_kv_cache_block_sizes`、`BlockTables.compute_slot_mappings` |
| PCP | KV cache 复制；只切 prefill query chunk | slot mapping 在全局 batch 上计算后再按 gather 索引复制 | `PCPManager.prepare_slot_mappings` |
| layout | 决定 KV cache tensor shape / stride | connector 和 kernel 必须按 layout 解释 KV blocks | `KVCacheLayout`、`create_kv_cache_views` |
| KV connector | 跨实例 load/save KV blocks | 需要理解 rank-local block、group、layout、finished 状态 | `vllm/v1/worker/gpu/kv_connector.py` |

---

## 27. 一句话总结

KV cache 与并行策略的完整关系可以记成：

```text
TP：切 heads，所以 KV cache 存 local KV heads。
PP：切 layers，所以 KV cache 只存在于对应 pipeline stage。
DP：切 replica，所以每个 replica 有独立 KV cache。
EP：切 experts，不直接切 attention KV cache。
CP / DCP：切 context positions（仅 dcp_sharded group），所以 slot mapping 会把 global position 映射成本 rank local slot。
PCP：切 prefill query chunk，KV cache 在每个 PCP rank 上保持完整副本。
backend + layout：决定 KV cache tensor 的最终 shape / stride / kernel 读写方式。
```

如果只保留一句话：

```text
KV cache 在 vLLM 中始终以 rank-local 物理 tensor 存在；并行策略决定“这个 rank 应该保存哪些 heads、哪些 layers、哪些 context positions”，block table 和 slot mapping 则把 Scheduler 的逻辑 blocks 翻译成 attention backend 能读写的本地 KV slots。
```
