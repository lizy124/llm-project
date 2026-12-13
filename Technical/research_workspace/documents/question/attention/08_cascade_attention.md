# 08. Cascade attention 在当前 vLLM 中如何工作？

源码位置：

- `vllm/config/model.py`
- `vllm/config/vllm.py`
- `vllm/v1/attention/backend.py`
- `vllm/v1/attention/backends/flash_attn.py`
- `vllm/v1/attention/backends/flashinfer.py`
- `vllm/v1/attention/ops/merge_attn_states.py`
- `vllm/v1/worker/gpu/attn_utils.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/utils.py`
- `vllm/v1/core/kv_cache_coordinator.py`

本文用于梳理 cascade attention 在当前代码中的真实状态：它是否还存在、`common_prefix_len` 现在表示什么、共享 prefix KV blocks 由谁负责、AttentionMetadataBuilder 与 FlashAttention 是否还有 cascade 分支，以及共享 prefix 的收益现在通过哪些路径实现。

---

## 1. 本文要回答的问题

```text
当前 vLLM 中还有 cascade attention 吗？
disable_cascade_attn 配置项还存在吗？
SchedulerOutput 还携带 num_common_prefix_blocks 吗？
KVCacheManager 还计算 batch 内公共 prefix blocks 吗？
GPUModelRunner 还计算 cascade_attn_prefix_lens 吗？
AttentionMetadataBuilder.build() 的 common_prefix_len 参数表示什么？
FlashAttentionMetadata 还有 use_cascade / prefix_kv_lens / suffix_kv_lens 吗？
FlashAttention forward 还拆 prefix / suffix 两次 kernel 吗？
cascade_attention() 与 merge_attn_states() 现在分别在哪里使用？
共享 prefix KV 在 attention kernel 中如何被利用？
```

---

## 2. 一句话回答

当前 vLLM 中不存在 cascade attention 实现。

```text
没有 cascade_attention() 函数；
没有 use_cascade_attention() 启发式；
没有 disable_cascade_attn 配置；
没有 SchedulerOutput.num_common_prefix_blocks；
没有 cascade_attn_prefix_lens 计算；
FlashAttentionMetadata 没有 use_cascade / common_prefix_len / prefix_kv_lens /
suffix_kv_lens 字段。
```

唯一残留的是 `AttentionMetadataBuilder.build()` 的第一个形参 `common_prefix_len`。它的文档字符串明确写着：

```text
common_prefix_len: Deprecated and always 0. Kept for compatibility
    with out-of-tree builders.
```

也就是说：

```text
共享 prefix KV blocks 仍然存在，但它由 prefix cache 负责复用；
attention kernel 直接通过 block table 读取这些 blocks，
不再拆成 prefix / suffix 两次 attention 再 merge。
```

如果只记住一句话：

```text
prefix cache 让请求共享 KV blocks；attention 直接在 block table 上做一次完整 attention，
当前代码里没有 cascade attention 的二次 kernel 拆分。
```

---

## 3. cascade attention 和 prefix cache 的关系

### 3.1 prefix cache 仍然存在

Prefix cache 的核心仍是：

```text
多个请求如果有相同 prompt prefix，Scheduler / KVCacheManager 可以让它们复用已经计算好的 KV blocks。
```

它影响：

```text
num_computed_tokens
block ids
block table
request 持有的 KV blocks
```

### 3.2 prefix cache 命中统计仍在 coordinator

`KVCacheCoordinator.find_longest_cache_hit()` 在缓存查找路径中返回：

```text
cache_hit_blocks
hit_length
num_uncached_common_prefix_tokens
```

其中 `num_uncached_common_prefix_tokens = longest_hit_length - hit_length`，含义是“本可复用但尚未缓存的那段共享 prefix 长度”。

这只是 prefix cache 的命中与未命中统计，不是 cascade attention 的输入，也不会传给 attention metadata。

### 3.3 cascade attention 已不在链路中

当前不存在从 prefix cache 到 attention kernel 的 cascade 分支：

```text
prefix cache 命中
  → 请求的 block table 直接包含共享 blocks
  → attention backend 按 block table 读取完整历史 KV
  → 一次 attention 计算完成
```

---

## 4. 配置入口：已无 cascade 开关

当前 `ModelConfig` 中不存在 `disable_cascade_attn`，`VllmConfig` 中也不存在任何 cascade 相关的开关或校验。

因此：

```text
没有“默认禁用、用户 opt-in”的 cascade 配置；
没有 async speculative decoding 下强制关闭 cascade 的逻辑；
没有 VLLM_BATCH_INVARIANT 下关闭 cascade 的逻辑；
没有 DBO / ubatching 下关闭 cascade 的逻辑；
没有 full CUDA graph 无 piecewise 时对 cascade 的 warning。
```

与 batch invariant 相关的现行检查位于 `init_attn_backend()`：

```text
if envs.VLLM_BATCH_INVARIANT and not attn_backend.supports_batch_invariance():
    raise RuntimeError(...)
```

它约束的是 backend 能力，不是 cascade。

---

## 5. 配置层不再自动禁用 cascade

因为 cascade 能力本身不存在，配置层没有任何“自动关闭 cascade”的代码。

当前配置层与 attention 执行形态相关的真实逻辑是：

```text
AttentionConfig.backend / backend_per_kind
  选择或覆盖 attention backend。

CompilationConfig.cudagraph_mode
  由 resolve_cudagraph_mode_and_sizes() 根据 backend 的 AttentionCGSupport 降级。
```

这些都和 prefix / cascade 无关。

---

## 6. SchedulerOutput 中已无 num_common_prefix_blocks

当前 `SchedulerOutput` 与 KV connector / 调度相关的字段是：

```text
kv_connector_metadata
has_sync_kv_loads
has_pending_kv_transfers
kv_checksum_scheduled
kv_connector_block_state
kv_checksums_to_send
```

不存在：

```text
num_common_prefix_blocks
```

因此 Schedule → Worker 之间没有“每 KV cache group 的公共 prefix block 数”这条信息。

---

## 7. KVCacheManager 不再计算公共 prefix blocks

当前 `KVCacheManager` / `KVCacheCoordinator` 中没有 `get_num_common_prefix_blocks()`。

`SingleTypeKVCacheManager` 的实现关注的是：

```text
block 分配与释放
prefix cache 查找
num_computed_tokens 推进
```

而不是“统计 batch 内所有请求共享了多少个开头 block”。

### 7.1 prefix cache 依然会带来共享 blocks

如果多个请求命中同一段 prefix，它们的 block table 会指向相同的物理 blocks。

这仍然会减少：

```text
重复 KV 计算
重复 KV 存储
```

只是 attention kernel 不再为此做特殊拆分。

---

## 8. GPUModelRunner 不再计算 cascade_attn_prefix_lens

当前 `GPUModelRunner` 中不存在：

```text
cascade_attn_enabled
_compute_cascade_attn_prefix_lens()
_compute_cascade_attn_prefix_len()
cascade_attn_prefix_lens
use_cascade_attn
```

执行路径改为：

```text
execute_model()
  → kv_connector.handle_preemptions(scheduler_output)
  → gather_batch_req_state(...)
  → dispatch_cg_and_sync_dp(...)
  → prepare_inputs(...)
  → prepare_attn(...)
  → model_state.prepare_attn(...)
  → kv_connector.pre_forward(...)
  → run_fullgraph / run_pw_graph / model(...)
  → kv_connector.finish_forward()
```

没有任何一步计算 cascade prefix。

---

## 9. common_prefix_len 只作为 deprecated 形参存在

`AttentionMetadataBuilder.build()` 的签名是：

```text
build(common_prefix_len, common_attn_metadata, fast_build=False)
```

`common_prefix_len` 的语义是：

```text
Deprecated and always 0.
```

`AttentionGroup.build_metadata()` 的默认参数同样是：

```text
common_prefix_len: int = 0
```

并原样传给 `builder.build(common_prefix_len, ...)`。

`build_for_cudagraph_capture()` 的默认实现也显式传 0：

```text
return self.build(
    common_prefix_len=0, common_attn_metadata=common_attn_metadata
)
```

因此：

```text
这个参数只是为 out-of-tree builder 保留的兼容位，
当前 in-tree 路径永远不会传入非 0 值。
```

---

## 10. blocks → tokens 的 cascade 换算已不存在

当前没有：

```text
common_prefix_len = num_common_prefix_blocks * block_size
common_prefix_len = min(common_prefix_len, num_computed_tokens.min())
common_prefix_len = common_prefix_len // block_size * block_size
```

这几步原本用于把“共享 block 数”换算成“安全的 cascade prefix token 长度”。

现在 attention 直接使用 `CommonAttentionMetadata` 中的：

```text
seq_lens
query_start_loc
block_table_tensor
slot_mapping
max_query_len / max_seq_len
```

各 backend 按自身的 causal mask 和 block table 解释完整上下文。

---

## 11. backend builder 不再有 use_cascade_attention

`AttentionMetadataBuilder` 的接口只有：

```text
_cudagraph_support
get_cudagraph_support()
get_varlen_cudagraph_max_query_len()
build()
update_block_table()
build_for_cudagraph_capture()
update_draft_decode_metadata()
```

不存在 `use_cascade_attention()`。

因此：

```text
所有 backend 都走同一条 build 路径；
不会再出现“某个 builder 支持 cascade、另一个不支持”的分叉。
```

---

## 12. FlashAttention 的 cascade 启发式已删除

`FlashAttentionMetadataBuilder` 中没有：

```text
use_cascade_attention()
common_prefix_len 阈值 256
num_reqs < 8
dcp_world_size > 1
与 FlashDecoding 的性能模型比较
```

它的 build 逻辑关注：

```text
query_start_loc / seq_lens / max_query_len / max_seq_len
block_table_tensor / slot_mapping / causal
AOT scheduler metadata（aot_schedule）
max_num_splits（CUDA graph 场景）
sliding window 配置
```

`common_prefix_len` 虽然仍在签名里，但 build 过程不使用它。

---

## 13. prepare_attn / build_attn_metadata 如何传递 metadata

当前 ModelRunner 侧构造 metadata 的入口是：

```text
prepare_attn(input_batch)
  → block_tables.gather_block_tables(...)
  → block_tables.compute_slot_mappings(...)
  → model_state.prepare_attn(...)
      → build_attn_metadata(...)
```

`build_attn_metadata()` 按 KV cache group 逐个构造 `CommonAttentionMetadata`，再调用：

```text
attn_group.build_metadata(common_attn_metadata, ubatch_idx, **extra_kwargs)
```

其中 `common_prefix_len` 默认为 0。

因此：

```text
cascade 不再是 per attention group 的可选项；
每个 group 都只构造一次完整 attention metadata。
```

---

## 14. FlashAttentionMetadata 无 cascade 字段

当前 `FlashAttentionMetadata` 的字段是：

```text
num_actual_tokens
max_query_len
query_start_loc
max_seq_len
seq_lens
block_table
slot_mapping
max_dcp_context_kv_len
dcp_context_kv_lens
num_decode_reqs / num_prefill_reqs / num_decode_tokens / num_prefill_tokens
scheduler_metadata
max_num_splits
causal
mm_prefix_query_range_tensor
rswa_prefix_lens / rswa_window / rswa_window_tensor
```

不存在：

```text
use_cascade
common_prefix_len
cu_prefix_query_lens
prefix_kv_lens
suffix_kv_lens
prefix_scheduler_metadata
```

也就是说 metadata 只描述“这一轮完整 batch 的 attention”，不描述 prefix / suffix 拆分。

---

## 15. FlashAttentionMetadataBuilder 不再构造 prefix / suffix

`FlashAttentionMetadataBuilder.build()` 直接根据完整 batch 构造一份 metadata：

```text
num_reqs = common_attn_metadata.num_reqs
num_actual_tokens = common_attn_metadata.num_actual_tokens
max_query_len / max_seq_len
query_start_loc / seq_lens / block_table_tensor / slot_mapping
causal
```

然后按需生成：

```text
scheduler_metadata（FA3 AOT schedule，可写入预分配 buffer）
max_num_splits（CUDA graph decode）
dcp_context_kv_lens（DCP）
mm_prefix_query_range_tensor（multimodal PrefixLM）
rswa_*（reference sliding window attention）
```

没有“为 prefix 构造一个 batch_size=1 的 non-causal 计划”。

---

## 16. FlashAttentionImpl.forward 没有 cascade 分支

`FlashAttentionImpl.forward()` 的分支是：

```text
attn_metadata is None
  → profiling run，output.fill_(0)

attn_type in (ENCODER_ONLY, ENCODER)
  → _forward_encoder_attention(...)

其它（DECODER / ENCODER_DECODER 的 decoder 侧）
  → 常规 paged FlashAttention 路径
```

不存在：

```text
if not attn_metadata.use_cascade: ... else: cascade_attention(...)
```

---

## 17. cascade_attention() 已不存在

当前 `flash_attn.py` 中没有 `cascade_attention()`。

`merge_attn_states()` 仍然存在，但它现在服务于别的路径：

```text
vllm/v1/attention/ops/merge_attn_states.py
  → 被 DCP context attention 合并使用
  → 被 MLA chunked prefill context 合并使用
```

在 FlashAttentionImpl 中，`merge_attn_states()` 出现在 DCP context attention 合并处：

```text
context_attn_out_cor / context_lse_cor
query_attn_out / query_lse
  → merge_attn_states(output, ...)
```

它合并的是“DCP context 段”和“query 段”，不是 cascade 的 prefix / suffix。

---

## 18. “prefix non-causal 为什么安全”不再适用

原来那套论证依赖：

```text
common_prefix_len <= min(num_computed_tokens)
```

现在没有 prefix kernel，也没有 `causal=False` 的 prefix attention。

当前 correctness 由常规机制保证：

```text
每个 query 的可见范围由 seq_lens + causal mask + block table 决定；
chunked prefill 下 num_computed_tokens 决定本轮 query 的起始位置；
padded token 通过 slot_mapping = PAD_SLOT_ID 与 num_actual_tokens 排除。
```

---

## 19. chunked prefill / mixed batch 与共享 prefix

cascade 移除后，chunked prefill 与共享 prefix 仍可同时出现，方式是：

```text
请求可能仍在 prompt prefill 阶段；
num_computed_tokens 表示本轮开始前已完成的 prefix；
block table 已包含 prefix cache 命中的 blocks；
本轮 query token 只写入新 slot；
attention kernel 按 seq_lens 和 causal 解释完整上下文。
```

这里不需要任何“prefix 不能覆盖本轮 chunk token”的额外截断，因为本来就没有把 prefix 单独抽出来做 non-causal attention。

---

## 20. sliding window / local attention / ALiBi / DCP

这些能力和 cascade 没有关系了。

当前约束来自各 backend 自身：

```text
sliding window
  → 通过 sliding_window / window_size 进入 kernel，并使用对应 KV cache manager。

local attention
  → 通过 ChunkedLocalAttention 包装 metadata builder，把 batch 改造成局部可见的 virtual batches。

ALiBi
  → backend 在 attention score 上加位置偏置。

DCP
  → 通过 dcp_local_seq_lens / dcp_context_kv_lens 等字段表达，
    FlashAttention 在 DCP 路径上用 merge_attn_states 合并 context 段。
```

不存在“这些场景禁用 cascade”的判定，因为 cascade 本身不存在。

---

## 21. 和 CUDA graph 的关系

cascade 不再影响 CUDA graph 决策。

当前 ModelRunner 选择执行形态时使用：

```text
dispatch_cg_and_sync_dp(
    cudagraph_manager,
    num_reqs,
    num_toks,
    uniform_tok_count,
    dp_size,
    dp_rank,
    max_query_len=...,
    need_eager=is_profile or skip_compiled,
    ...
)
```

`need_eager` 的来源是：

```text
is_profile
  内存 profiling / dummy run。

skip_compiled
  encoder-decoder 模型本轮调度了 encoder inputs 时为 True，
  以 eager 方式更新 cross-attention cache。
```

没有 `use_cascade_attn` 参与 `disable_full` 判断。

---

## 22. 和 backend 支持的关系

cascade 是“已删除能力”，不再属于任何 backend 的 builder 能力。

当前 backend 之间的差异体现在：

```text
AttentionCGSupport（CUDA graph 支持等级）
forward_includes_kv_cache_update
支持的 dtype / kv cache dtype / head size / block size
sliding window / sink / non-causal / encoder-decoder 支持
```

FlashAttention、FlashInfer、Triton、FlexAttention 等 backend 都不再声明 cascade。

---

## 23. 一个完整例子：多个 decode 请求共享长 prefix

假设：

```text
block_size = 16
batch 内 16 个请求共享前 64 个 blocks
每个请求本轮 decode 1 个 token
backend = FlashAttention
```

执行链路：

```text
1. Scheduler / KV cache manager
   prefix cache 命中的 blocks 直接进入请求的 block table。

2. SchedulerOutput
   携带本轮 scheduled tokens；不再携带 num_common_prefix_blocks。

3. GPUModelRunner.execute_model()
   gather_batch_req_state → dispatch_cg_and_sync_dp → prepare_inputs → prepare_attn。

4. build_attn_metadata()
   CommonAttentionMetadata 携带完整 seq_lens / block_table / slot_mapping。

5. FlashAttentionMetadataBuilder.build()
   common_prefix_len=0；构造一份完整 batch metadata。

6. FlashAttentionImpl.forward()
   按 block table 读取共享 prefix blocks 与各请求私有 blocks，
   用 causal mask 完成一次 attention。
```

结果仍然是正确的一次完整 attention；共享 prefix 减少的是 KV 计算与存储，而不是 attention kernel 的次数。

---

## 24. 一个完整例子：为什么不再有 min(num_computed_tokens) 截断

假设两个请求共享 blocks `[A, B, C, D, E]`，但本轮 query 不同：

```text
Request 1:
  computed = [A, B, C]
  query = [D, E, X]

Request 2:
  computed = [A, B, C, D]
  query = [E, Y]
```

当前路径下：

```text
Request 1 的可见范围由 seq_lens 与 causal mask 决定：
  query D 只能看到 A, B, C；
  query E 只能看到 A, B, C, D；
  query X 能看到 A, B, C, D, E。

Request 2 同理。
```

因为每个请求独立做 causal attention，不需要把共享 prefix 抽出来统一做 non-causal attention，也就不需要 `min(num_computed_tokens)` 截断。

---

## 25. 容易疑惑的点

### 25.1 当前还能开启 cascade attention 吗？

不能。

代码中不存在 cascade 实现，也没有开关。不存在任何配置项可以让 attention 重新走 prefix / suffix 两次 kernel。

### 25.2 有 common prefix blocks 就一定会加速吗？

共享 blocks 仍然能节省：

```text
prefix 的 KV 计算
prefix 的 KV 存储
```

但它不改变 attention kernel 的拆分方式；kernel 仍按完整上下文计算。

### 25.3 `common_prefix_len` 还算“真实共享 token 数”吗？

不算。

它当前恒为 0，只是兼容 out-of-tree builder 的占位参数。

### 25.4 为什么 `merge_attn_states()` 还在？

因为它还被其它路径使用：

```text
DCP context attention 合并
MLA chunked prefill context 合并
```

这些合并的语义是“两段 attention state 的 LSE 合并”，与 cascade 无关。

### 25.5 prefix cache 和 cascade 的关系怎么记？

```text
prefix cache：调度 / KV block 层的复用机制，仍然存在。
cascade attention：attention kernel 层的 prefix/suffix 拆分优化，当前不存在。
```

---

## 26. 最终可以记成一张表

| 阶段 | 主要函数 / 类 | 核心输入 | 核心输出 | 当前作用 |
|---|---|---|---|---|
| 配置控制 | `ModelConfig` | 用户配置 | 无 cascade 开关 | 不再控制 cascade |
| prefix 复用 | `KVCacheCoordinator` | 请求 prefix | `cache_hit_blocks` / `hit_length` | 决定哪些 KV blocks 可复用 |
| 调度输出 | `SchedulerOutput` | scheduled tokens | `num_scheduled_tokens` 等 | 不再携带公共 prefix block 数 |
| runner 执行 | `GPUModelRunner.execute_model()` | SchedulerOutput | 执行形态与 metadata | 不再计算 cascade prefix |
| metadata 构造 | `AttentionGroup.build_metadata()` | CommonAttentionMetadata | backend metadata | `common_prefix_len=0` |
| builder 接口 | `AttentionMetadataBuilder.build()` | `common_prefix_len`（废弃） | metadata | 参数恒为 0 |
| FA metadata | `FlashAttentionMetadata` | 完整 batch | 无 cascade 字段 | 只描述一次完整 attention |
| FA forward | `FlashAttentionImpl.forward()` | Q/K/V、KV cache、metadata | attention output | 按 block table 一次算完 |
| state 合并 | `merge_attn_states()` | 两段 output + LSE | 合并 output | 用于 DCP / MLA chunked context |

---

## 27. 总结

当前 vLLM 的 attention 主链路可以压缩成：

```text
prefix cache / block sharing
  → block table 中包含共享 blocks
  → CommonAttentionMetadata 携带 seq_lens / query_start_loc / block_table / slot_mapping
  → backend builder 构造完整 batch metadata
  → attention kernel 一次完成 causal attention
```

没有：

```text
cascade_attn_prefix_lens
use_cascade_attention 启发式
prefix / suffix 两次 kernel
prefix non-causal + suffix causal + LSE merge
```

如果只记住最小心智模型：

```text
共享 prefix 的收益由 prefix cache 在 KV block 层实现；
attention 侧不再有 cascade 拆分，而是直接按 block table 读完整上下文。
```
