# 09. 并行机制如何影响 CUDA graph / compile？

源码位置：

- `vllm/config/parallel.py`
- `vllm/config/compilation.py`
- `vllm/config/vllm.py`
- `vllm/forward_context.py`
- `vllm/v1/worker/gpu/cudagraph_utils.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/dp_utils.py`
- `vllm/v1/worker/gpu/pp_utils.py`
- `vllm/v1/worker/gpu/ubatch_utils.py`
- `vllm/v1/worker/gpu/cp_utils.py`
- `vllm/v1/worker/cp_utils.py`
- `vllm/v1/worker/ubatch_utils.py`
- `vllm/v1/worker/dp_utils.py`
- `vllm/v1/worker/gpu_worker.py`
- `vllm/compilation/cuda_graph.py`
- `vllm/compilation/backends.py`
- `vllm/compilation/wrapper.py`

本问题关注：Tensor Parallel、Pipeline Parallel、Data Parallel、Expert Parallel / sequence-parallel MoE、Context Parallel（DCP/PCP）、Dual Batch Overlap（DBO / microbatching）等并行机制，如何影响 vLLM 中的 torch.compile、CUDA graph capture / replay、batch padding、通信顺序和 fallback。

---

## 0. 梳理规划

按“先讲总原则，再逐个并行维度展开，最后给典型组合和排查方法”的方式梳理。

要回答的问题分成 14 组：

```text
1. 并行为什么会影响 CUDA graph？
2. 并行信息在哪里进入 cudagraph dispatch？
3. ForwardContext / DPSyncState 各自携带什么并行信息？
4. BatchExecutionDescriptor（graph key）包含哪些并行相关信息？
5. attention backend 的 CUDA graph 能力如何决定 cudagraph_mode 与 capture size？
6. Tensor Parallel 对 shape、collective 有什么影响？
7. Data Parallel 下为什么要跨 rank 协调 padding 和 cudagraph mode？
8. DPMetadata 如何进入 ForwardContext？
9. Pipeline Parallel 下每个 PP rank 捕获的 graph 为什么不同？
10. DBO / microbatching 如何拆分 metadata、slot_mapping 和 graph？
11. Expert Parallel / MoE / All2All 为什么会影响 CUDA graph 兼容性？
12. Context Parallel / DCP / PCP 对 attention metadata 有什么约束？
13. LoRA / routed experts 等并行相关特性有什么边界？
14. capture / replay 时哪些并行信息必须稳定？出问题看哪些对象？
```

本篇不重复展开 `05_cudagraph_dispatch_flow.md` 的完整 dispatch 逻辑，也不重复展开 `06_attention_metadata_capture.md` 的 backend metadata 细节；重点放在“并行维度为什么会改变 cudagraph 可用性和 graph key”。

---

## 1. 一句话回答

并行场景下，CUDA graph 不是“单卡模型 forward 的固定 shape replay”。

它还要求：

```text
1. 每个 rank 的本地 tensor shape 可被稳定描述；
2. 所有参与通信的 rank 走相同的 collective 顺序；
3. 需要同步的 rank 对 cudagraph mode / padding / microbatching 达成一致；
4. ForwardContext 中的 attention metadata、DP metadata、slot mapping、ubatch slices 与 capture 时结构一致；
5. 某些通信 kernel / All2All backend 本身必须支持 CUDA graph capture。
```

因此并行机制影响 CUDA graph 的核心不是“能不能并行”，而是：

```text
并行后的计算图和通信图能不能在 capture 与 replay 之间保持同一种形态。
```

---

## 2. 主链路：并行信息在哪里进入 cudagraph dispatch

真实执行入口仍在 `GPUModelRunner.execute_model()`：

```text
update_pp_decode_requests()
  → finish_requests()
  → free_states()
  → add_requests()
  → update_requests()
  → gather_batch_req_state()          # 真实 token / request 数、是否 decode-graph eligible
  → dispatch_cg_and_sync_dp(...)      # 本地 dispatch + 跨 DP rank 协调
  → prepare_inputs()
  → prepare_attn()
  → model_state.preprocess_state()
  → model_state.prepare_attn()
  → set_forward_context(...) / run_fullgraph(...)
```

其中并行最集中影响的是：

```text
dispatch_cg_and_sync_dp()
set_forward_context()
ForwardContext / DPSyncState
CudaGraphManager.dispatch()
worker 层 PP recv / send
UBatchRunner
DPMetadata
```

`dispatch_cg_and_sync_dp()`（`vllm/v1/worker/gpu/dp_utils.py`）的职责包括：

```text
1. 按 need_eager（profile / skip_compiled）强制 NONE；
2. 否则调用 cudagraph_manager.dispatch(...) 选本地 descriptor；
3. dp_size == 1 时直接返回；all-reduce-overlap 的 DBO 拆分在这里改走 eager；
4. dp_size > 1 时调用 sync_cudagraph_and_dp_padding(...) 做跨 rank 协调；
5. 若传入 dp_sync_state（drafter 复用 target 的 shape），直接复用不再通信。
```

核心代码形态：

```python
batch_desc = cudagraph_manager.dispatch(
    num_reqs,
    num_tokens,
    uniform_token_count,
    num_active_loras=num_active_loras,
    max_query_len=max_query_len,
)

if dp_size == 1:
    # all-reduce-overlap：拆分是本地决定，拆分步走 eager
    return batch_desc, None

return sync_cudagraph_and_dp_padding(cudagraph_manager, batch_desc, ...)
```

最终并行信息进入 `ForwardContext`（非 FULL 分支）：

```python
with set_forward_context(
    attn_metadata,
    self.vllm_config,
    num_tokens=input_batch.num_tokens_after_padding,
    cudagraph_runtime_mode=batch_desc.cg_mode,
    num_tokens_across_dp=dp_sync_state and dp_sync_state.num_tokens_across_dp,
    batch_descriptor=batch_descriptor,
    ubatch_slices=ubatch_slices,
    slot_mapping=slot_mappings_by_layer,
    skip_compiled=skip_compiled,
    is_padding=input_batch.is_padding,
):
    ...
```

FULL 分支不设 context，而是 `cudagraph_manager.run_fullgraph(batch_desc)` 直接 replay。

---

## 3. ForwardContext / DPSyncState 是并行 + cudagraph 的控制面

`ForwardContext`（`vllm/forward_context.py`）中和并行 / CUDA graph 相关的字段：

```python
@dataclass
class ForwardContext:
    no_compile_layers: dict[str, Any]
    attn_metadata: dict[str, AttentionMetadata] | list[dict[str, AttentionMetadata]]
    slot_mapping: dict[str, torch.Tensor] | list[dict[str, torch.Tensor]]
    dp_metadata: DPMetadata | None = None
    cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE
    batch_descriptor: BatchDescriptor | None = None
    ubatch_slices: UBatchSlices | None = None
    is_padding: torch.Tensor | None = None
    skip_compiled: bool = False
```

`DPSyncState`（`vllm/v1/worker/gpu/dp_utils.py`）是“这一轮各 rank 达成的共识”：

```python
@dataclass(frozen=True, slots=True)
class DPSyncState:
    num_tokens_across_dp: torch.Tensor   # 每 rank 的 token 数（已含 padding）
    uniform_token_count: int | None      # 全体一致的 uniform decode 长度；None 表示不一致
    max_query_len: int | None            # varlen decode graph 的 query 长度上界
    eager: bool                          # 全体同意走 eager
    num_reqs: int                        # 各 rank 中最大的真实 request 数
    skip_drafts: bool = False            # 全体同意本步跳过 draft
```

两者分工：

| 对象 | 并行含义 | CUDA graph 含义 |
|---|---|---|
| `BatchExecutionDescriptor` | 当前 rank / DP 协调后的 padded batch 形态 | capture / replay 的 key |
| `ForwardContext.batch_descriptor` | PIECEWISE 子图看到的 padded batch | `CUDAGraphWrapper` 的 entry key |
| `cudagraph_runtime_mode` | 所有 wrapper 走 FULL / PIECEWISE / NONE | 决定 replay、capture 或 pass-through |
| `dp_metadata` | DP / MoE / SP 中跨 rank token 数 | MoE custom op 读取 token 分布 |
| `ubatch_slices` | DBO / microbatch 切分 | `UBatchRunner` 按 slice 建立子 context |
| `attn_metadata` | TP/CP/PP/DBO 下的 per-layer attention 描述 | FULL graph 下必须稳定 |
| `slot_mapping` | 每层 KV 写入位置，ubatch 下是 list | padding token 必须是安全 slot |
| `is_padding` | 哪些行是 padding token | 编译期标动态维、MoE 跳过 padding 行 |
| `skip_compiled` | encoder-decoder / profile 等动态路径 | 可绕过 compiled call |

所以并行机制不会作为一堆显式参数传给 `model(**model_inputs)`；它们被折叠进 `BatchExecutionDescriptor` 与 `ForwardContext`，由 wrapper / attention / MoE custom op 在 forward 内部读取。

---

## 4. BatchExecutionDescriptor：CUDA graph key 中包含哪些并行相关信息

`BatchExecutionDescriptor` 定义在 `vllm/v1/worker/gpu/cudagraph_utils.py`：

```python
@dataclass(frozen=True)
class BatchExecutionDescriptor:
    cg_mode: CUDAGraphMode
    num_tokens: int
    num_reqs: int | None          # None 表示 PIECEWISE（不需要 request padding）
    uniform_token_count: int | None = None
    max_query_len: int | None = None
    num_active_loras: int = 0
    num_ubatches: int = 1
```

字段含义：

```text
cg_mode：FULL / PIECEWISE / NONE，决定走哪条 replay 路径。
num_tokens：padded 后 token 数，最重要的 graph shape key。
num_reqs：FULL graph 下 attention metadata 可能依赖 request 数；PIECEWISE 为 None。
uniform_token_count：uniform decode 的每请求 query 长度；varlen decode graph 不设。
max_query_len：varlen decode（adaptive verification）graph 允许的 query 长度上界。
num_active_loras：LoRA kernel grid 可能依赖 active adapter 数。
num_ubatches：DBO 拆分数量；1 表示不拆分。
```

匹配由 `_is_compatible()` 完成：

```text
uniform_token_count 为 None 的 descriptor 可服务任意 uniform_token_count；
max_query_len 为 None 表示该 graph 不约束 query 长度（调用方也没法匹配带约束的 graph）；
num_reqs 为 None 表示不需要 request padding；
num_tokens >= 实际 token 数；
num_active_loras 必须一致；
num_ubatches 必须一致。
```

并行影响主要体现在：

```text
TP：要求每 rank 局部 shape 与权重 shard 对应的 kernel 形态一致。
DP：可能把各 rank num_tokens pad 到同一个最大值，并把 mode 降到共同下限。
PP：每个 PP rank 的 graph key 本地一致，但输入/输出类型不同。
DBO：num_tokens 还会按 num_ubatches 拆分。
LoRA：active LoRA 数进入 graph key。
```

---

## 5. attention backend 的 CUDA graph 能力如何定档 cudagraph_mode 与 capture size

并行配置不是唯一约束，attention backend 才是硬门槛。

`GPUModelRunner.initialize_kv_cache()` 里：

```text
attn_groups, attn_cg_support = init_attn_backend(...)
additional_attn_cg_support = model_state.get_additional_cg_support()
attn_cg_support = attn_cg_support.narrow(*additional_attn_cg_support)

cudagraph_mode = compilation_config.resolve_cudagraph_mode_and_sizes(
    attn_cg_support.min_cg_support,
    attn_cg_support.min_cg_attn_backend,
    self.decode_query_len,
    kv_cache_config=self.kv_cache_config,
    max_num_reqs=self.max_num_reqs,
    is_profiling=is_profiling,
    piecewise_capture_available=piecewise_capture_available,
)
```

`AttentionCGSupport`（`vllm/v1/attention/backend.py`）的取值：

```text
ALWAYS                  # 支持 mixed prefill-decode 的 FULL
UNIFORM_BATCH           # 只支持 query 长度一致的 batch（spec decode 可用）
UNIFORM_SINGLE_TOKEN_DECODE  # 只支持 query_len == 1 的 decode
NEVER                   # 不支持 cudagraph
```

`resolve_cudagraph_mode_and_sizes()` 的降级规则：

```text
mixed FULL 但 support != ALWAYS：
    NEVER → 直接 ValueError；
    否则按 splitting_ops 是否含 attention → FULL_AND_PIECEWISE 或 FULL_DECODE_ONLY。

decode FULL 但 support == NEVER：
    VLLM_COMPILE 且（attention 被 piecewise 编译 / use_inductor_graph_partition）→ PIECEWISE；
    否则 → NONE。

decode FULL + spec decode（uniform_decode_query_len > 1）但 support < UNIFORM_BATCH：
    含 attention splitting（或 inductor partition）→ PIECEWISE；
    否则 → NONE。

需要 piecewise 编译但 piecewise_capture_available=False：
    cudagraph_mode.without_piecewise()。

Mamba 模型 + FULL + max_num_reqs > kv_cache_config.num_blocks：
    直接 ValueError（每个 decode 序列要占一个 Mamba cache block）。
```

capture size 也在这里按并行宽度定：

```text
prefill_cudagraph_capture_token_sizes / max_prefill_cudagraph_capture_tokens
    → 非 uniform decode 的所有 batch 的 token-keyed graph；
decode_cudagraph_capture_request_sizes / max_decode_cudagraph_capture_requests
    → uniform decode 的 request-count graph（n 个请求 × query 长度 q）；
max_decode_cudagraph_capture_tokens
    → decode graph 的 token 预算；
CudaGraphManager._init_candidates() 里还会用
    max_num_reqs * model_config.max_model_len 裁掉过大的 prefill size。
```

含义：

```text
并行/attention 能力决定“能开哪种 cudagraph”；
capture size 决定“每个 rank 本地能命中哪些 graph”；
两者叠加后，DP 才有“协调到共同 mode 与共同 padding”的前提。
```

---

## 6. Tensor Parallel 对 compile / CUDA graph 的影响

### 6.1 TP 改变每个 rank 上的局部计算 shape

Tensor Parallel 会把权重、head、hidden dim 或 vocab 等维度切到多个 rank。

从 CUDA graph 视角看，TP 影响三类东西：

```text
1. 每个 rank 的 matmul / attention 局部 shape；
2. 每层后的 all-reduce / all-gather / reduce-scatter 通信；
3. 某些 compile pass 是否要融合 GEMM + communication。
```

vLLM 的 graph key 不直接写入 `tensor_parallel_size`，因为 TP size 是进程生命周期内固定配置，不是每轮动态值。

但 TP size 会通过这些路径间接影响 graph：

```text
- 模型加载时每个 rank 的权重 shard 不同；
- compilation hash / pass config 不同；
- attention backend 的 world size / head 数不同；
- communication custom op / collective kernel 不同；
- batch-invariant / EP / 部分 fused pass 是否可用不同。
```

### 6.2 TP collective 顺序必须稳定

CUDA graph replay 捕获的是一段 GPU work，包括通信 kernel 或 NCCL-like op。

所以 TP 下必须保证：

```text
所有 TP rank 在 capture 和 replay 中执行相同顺序的 collectives；
不能某个 rank replay graph，另一个 rank 走 eager 且通信顺序不同；
不能同一层有的 rank 进入 fused communication，有的 rank 不进入。
```

这也是为什么并行相关的 dispatch / fallback 往往要在 rank 之间协调（DP all_reduce），而不能每个 rank 完全独立决定。

`capture()` 本身在 `graph_capture(device, stream)` 上下文里跑（`vllm/distributed/parallel_state.py`），该上下文同时持有 TP / PP / DP group 的 capture 相关状态，保证各 rank 在同一个 capture stream 语义下推进。

### 6.3 spec decode 下 TP 与 query 长度

spec decode 的 uniform decode query 长度是：

```text
uniform_decode_query_len = 1 + num_speculative_tokens
```

对 `UNIFORM_SINGLE_TOKEN_DECODE` 的 backend，这个长度 > 1 就足以让 `resolve_cudagraph_mode_and_sizes()` 把 decode FULL 降级为 PIECEWISE 或 NONE。TP 本身不改这个数字，但 TP 下 attention backend 的能力矩阵决定了最终档位。

---

## 7. Data Parallel 对 CUDA graph 的影响

### 7.1 DP rank 的本地 batch 可能不一样

Data Parallel 下，每个 rank 可以服务不同请求，本地 token 数可能不同：

```text
DP rank 0：num_tokens = 17
DP rank 1：num_tokens = 24
DP rank 2：num_tokens = 3
```

如果每个 rank 独立 dispatch，就可能出现：

```text
rank 0 命中 FULL graph；
rank 1 超出 capture size 走 NONE；
rank 2 pad 到另一个 graph size；
MoE / DP communication 看到不同 token 布局。
```

这会破坏通信顺序或导致 custom op 的跨 rank metadata 不一致。

### 7.2 vLLM 用 CPU all_reduce 协调 DP rank

入口：`sync_cudagraph_and_dp_padding()`。

它把每个 rank 的信息放进一个 `7 x dp_size` 的 int32 CPU tensor：

```python
tensor[0][dp_rank] = num_tokens
tensor[1][dp_rank] = desired_batch_desc.cg_mode.value
tensor[2][dp_rank] = uniform_token_count or 0      # 0 表示 None
tensor[3][dp_rank] = max_query_len or -1           # -1 表示 None
tensor[4][dp_rank] = int(allow_ubatching)
tensor[5][dp_rank] = num_reqs
tensor[6][dp_rank] = int(allow_skip_drafts)

if should_skip_dp_coordination():
    tensor[:] = tensor[:, dp_rank, None].clone()    # 单 rank 自洽（profile / 特殊 runner）
else:
    get_dp_group().cpu_all_reduce_(tensor)
```

这一步让所有 rank 都知道彼此的：

```text
真实 token 数；
期望的 cudagraph mode；
uniform query 长度；
query 长度上界；
是否愿意 microbatch；
request 数；
是否愿意跳过 draft。
```

若开启 fault tolerance，还会先跑一次 TP cpu group 的 barrier，并把 `get_dp_group().dead_dp_ranks` 对应的列删掉，让下面的 min / all 只看见存活 rank。

### 7.3 DP cudagraph mode 取最小值

```text
synced_cg_mode = CUDAGraphMode(int(cg_mode_across_dp.min()))
```

含义：

```text
只要有一个 DP rank 不能安全使用某种 mode，所有 DP rank 都降到共同下限；
避免某些 rank replay、某些 rank eager 导致通信图不一致。
```

### 7.4 DP padding 只在命中共同 graph 时发生

```python
synced_desc = cudagraph_manager.dispatch(
    synced_num_reqs,
    int(num_tokens_across_dp.max()),
    synced_uniform_token_count,
    num_active_loras=num_active_loras,
    max_query_len=synced_max_query_len,
)
if synced_desc.cg_mode != CUDAGraphMode.NONE:
    num_tokens_across_dp_full[:] = synced_desc.num_tokens
    return synced_desc, DPSyncState(...)
```

含义：

```text
只有“所有 rank 的 mode 都不是 NONE 且能找到同一张 graph”时，才把各 rank pad 到同一个 token 数；
找不到共同 graph 时，每个 rank 退回自己的真实 token 数 + eager（eager=True）。
```

其他一致项：

```text
uniform_token_count：全体相同才保留，否则置 None（不报错，None 本身是答案）；
max_query_len：全部非 -1 时取最大值，否则 None（禁用 varlen decode graph）；
skip_drafts：全体允许才 True；
ubatching：全体允许且达到阈值，才会一起拆 microbatch。
```

---

## 8. DPMetadata 如何进入 forward

`DPMetadata` 定义：

```python
@dataclass
class DPMetadata:
    num_tokens_across_dp_cpu: torch.Tensor
    local_sizes: list[int] | None = None
```

创建逻辑 `DPMetadata.make()`：

```python
assert parallel_config.data_parallel_size > 1 or parallel_config.use_sequence_parallel_moe
assert parallel_config.is_moe_model is not False
dp_rank = parallel_config.data_parallel_rank
assert num_tokens_across_dp_cpu[dp_rank] == num_tokens
return DPMetadata(num_tokens_across_dp_cpu)
```

`set_forward_context()` 会接收 `num_tokens_across_dp`，并在 DP 或 sequence-parallel MoE 且是 MoE 模型时生成 `dp_metadata`：

```python
if (data_parallel_size > 1 or use_sequence_parallel_moe) and is_moe_model is not False \
        and (attn_metadata is not None or num_tokens is not None):
    if num_tokens_across_dp is None and data_parallel_size > 1:
        _, num_tokens_across_dp, _ = coordinate_batch_across_dp(
            num_tokens_unpadded=num_tokens,
            parallel_config=parallel_config,
            allow_microbatching=False,
        )
    dp_metadata = DPMetadata.make(parallel_config, num_tokens, num_tokens_across_dp)
```

这个 metadata 主要给：

```text
MoE / EP custom op；
sequence-parallel MoE / all2all；
需要知道跨 DP ranks token 分布的通信 kernel。
```

例如 `DPMetadata.sp_local_sizes()` 会把 DP token 数进一步按 sequence parallel size 与 PCP size 展开：

```python
sp_tokens = (num_tokens_across_dp_cpu + sequence_parallel_size - 1) // sequence_parallel_size
sp_tokens = sp_tokens.repeat_interleave(sequence_parallel_size)
```

`cu_tokens_across_sp()` 则给出跨 SP rank 的累计 token 数，供 MoE 切分使用。

---

## 9. Pipeline Parallel 对 CUDA graph 的影响

### 9.1 不同 PP rank 的 forward 输入不同

Pipeline Parallel 下：

```text
PP first rank：输入 token ids / embeddings / positions。
PP middle rank：输入上一 stage 的 IntermediateTensors。
PP last rank：输出 hidden states，并计算 logits / sampling。
```

非 first rank 在 `GPUWorker.execute_model()` 中先收上一 stage：

```python
intermediate_tensors = self._pp_transport.recv(get_pp_group())
```

非 last rank 执行完后通过 `PPHandler` 的 send 路径把 IntermediateTensors 发给下一 stage；`execute_model()` 末尾返回的是 `pp_handler.send_positions(...)[:input_batch.num_tokens]`。

### 9.2 每个 PP rank 捕获的是本 rank 子模型 graph

由于每个 PP rank 只持有部分 layers，CUDA graph capture 的范围也是本 rank 的 partial forward。

这意味着：

```text
rank 0 graph：token/embedding 输入 → rank0 layers → IntermediateTensors；
中间 rank graph：IntermediateTensors → 本 rank layers → IntermediateTensors；
最后 rank graph：IntermediateTensors → final hidden states。
```

所以 PP 下不能把整个跨 rank pipeline 当成一个 CUDA graph。

vLLM 的做法是：

```text
每个 Worker / ModelRunner 各自决定本地 cudagraph dispatch；
PP 通信由 GPUWorker / PPHandler 在 ModelRunner 前后组织；
通信顺序由 PP group 的 send/recv 保证。
```

### 9.3 PP 下 intermediate_tensors 必须地址稳定

`load_model()` 里非 first PP rank 会一次性分配：

```python
self.intermediate_tensors = self.pp_handler.allocate_intermediate_tensors(
    self.model,
    self.model_config.dtype,
    self.max_num_tokens,
    self.model_config.mrope_num_dims,
)
```

注释说明意图：按最大 capture size 分配，运行时把收到的数据 copy 进同一批地址，这样 FULL graph capture 时的指针在 replay 时依然有效。

capture 时用 `pp_handler.intermediate_tensor_inputs(intermediate_tensors, num_tokens)` 做切片；运行时用 `pp_handler.prepare_intermediate_tensors(...)`。

输出侧：

```text
last rank：hidden_states / aux_hidden_states；
非 last rank：ModelCudaGraphManager 按 intermediate_tensor_rows[desc] 切持久缓冲区返回。
```

### 9.4 PP + spec decode 的 sampled token 传递

`sample_tokens()` 里：

```text
last rank 采样后 pp_handler.broadcast(sampled_token_ids, num_sampled, num_rejected, input_batch)；
非 last rank pp_handler.receive(input_batch, recv_drafts=num_spec_tokens > 0)；
num_spec_tokens > 0 时再 pp_handler.broadcast_drafts(draft_tokens)。
```

`PPHandler` 把这些 broadcast/recv 放在 side stream 上，避免默认 stream 被对端调用阻塞。

### 9.5 external_launcher + PP 不支持

`VllmConfig._get_model_runner_unsupported_features()`：

```python
if distributed_executor_backend == "external_launcher" and pipeline_parallel_size > 1:
    unsupported.append("pipeline parallelism with external_launcher")
```

原因：该 runner 不做“把 PP 输出广播给所有 torchrun rank”的同步。

---

## 10. DBO / microbatching 如何影响 CUDA graph

### 10.1 是否 ubatch 由配置阈值 + DP 共识决定

`ParallelConfig` 中：

```text
enable_dbo / ubatch_size
num_ubatches = 2 if enable_dbo else ubatch_size
use_ubatching = enable_dbo or ubatch_size > 1
dbo_decode_token_threshold / dbo_prefill_token_threshold
dbo_schedule
```

`check_ubatch_thresholds()`：

```python
if not config.use_ubatching:
    return False
if uniform_decode:
    return num_tokens >= config.dbo_decode_token_threshold
else:
    return num_tokens >= config.dbo_prefill_token_threshold
```

`sync_cudagraph_and_dp_padding()` 要求：

```python
if torch.all(allow_ubatching_across_dp == 1):
    ...
```

含义：

```text
DBO / ubatching 要么所有 DP rank 都启用，要么都不启用；
不能某些 rank split microbatch，另一些 rank 不 split。
```

并且用各 rank 的最小 token 数判定阈值：`int(num_tokens_across_dp.min())`，因为阈值随 token 数单调。

### 10.2 ubatch 只能配 FULL graph

`CudaGraphManager._maybe_ubatch_twin()` 只为 `cg_mode == FULL` 的 descriptor 生成 microbatch 变体；capture 时：

```python
def ubatch_forward_fn(cg_mode):
    assert cg_mode != CUDAGraphMode.PIECEWISE, "DBO does not support PIECEWISE cudagraphs"
```

eager 拆分则通过 `dispatch_cg_and_sync_dp()` 在 `dp_size == 1` 且 `dbo_schedule == "all-reduce-overlap"` 时直接返回 `cg_mode=NONE, num_ubatches=...`。

### 10.3 ubatch slices 拆分 token / request / metadata

`UBatchRunner.prepare()` 用 `create_ubatch_slices(input_batch, num_ubatches, uniform_token_count)` 建立切片，并对每个 microbatch：

```text
_slice_input_batch(...)   # query_start_loc / seq_lens / dcp_local_seq_lens 重定位到该 microbatch
slot_mappings[:, token_slice]
block_tables[i][request_slice]
model_state.prepare_attn(ubatch, cg_mode, ...)
```

切片数量固定，`ubatch_query_start_loc` / `ubatch_seq_lens` / `ubatch_dcp_local_seq_lens` 都提前按 `max_num_reqs` 分配，保证 replay 前后地址稳定。

### 10.4 UBatchRunner 为每个 ubatch 创建独立 ForwardContext

`UBatchRunner._make_forward_contexts()`：

```python
create_forward_context(
    attn_metadata[i],
    self.vllm_config,
    dp_metadata=DPMetadata.make(parallel_config, num_tokens, num_tokens_across_dp)
        if dp_size > 1 else None,
    cudagraph_runtime_mode=CUDAGraphMode.NONE,
    ubatch_slices=ubatch_slices,
    slot_mapping=slot_mappings_by_layer[i],
    is_padding=is_padding[i],
)
```

含义：

```text
DBO 下 ForwardContext 不再是单个 batch 的 context；
外层 context 中 attn_metadata / slot_mapping 可能是 list；
每个 ubatch 线程内部再切换到自己的 context；
capture 时 ModelCudaGraphManager 会把各 context 的 cudagraph_runtime_mode 改成实际 cg_mode。
```

### 10.5 ubatch CUDA graph 按总 token 数缓存

执行形态：

```text
eager（cg_mode=NONE）：ubatch_runner.run(model, model_inputs, ubatch_state)
    → begin_capturable_run(...) 起线程 → finish() 合并输出

FULL：execute_model 走 run_fullgraph，replay 的是 capture 时用
    begin_capturable_run(..., for_capture=True) 录下的整个 microbatch 调度
```

所以 DBO 的 CUDA graph 形态不是简单的单 forward replay，而是：

```text
主线程 + ubatch 线程 + compute stream / comm stream + per-ubatch ForwardContext。
```

### 10.6 DBO 的组合限制

`VllmConfig._get_dbo_unsupported_features()` 列出当前不能和 DBO 组合的特性：

```text
dual batch overlap with LoRA
dual batch overlap with pipeline parallelism
dual batch overlap with prefill context parallelism
dual batch overlap with multimodal models（all-reduce-overlap 调度除外）
dual batch overlap with hybrid models
```

---

## 11. Expert Parallel / MoE 对 CUDA graph 的影响

### 11.1 MoE 需要 DP token 分布

`ParallelConfig` 中：

```text
data_parallel_size：MoE layers 按 TP x DP 切分；
enable_expert_parallel：MoE 层使用 expert parallelism 而非 tensor parallelism；
all2all_backend：MoE expert parallel 通信 backend。
```

MoE / EP 的关键问题是：

```text
每个 rank 的 token 会根据 routing 被发给不同 expert；
All2All / allgather / reducescatter 的通信量依赖 token 分布；
CUDA graph replay 要求这种通信 kernel 的 launch 形态和 buffer 结构稳定。
```

因此 vLLM 需要：

```text
DPMetadata.num_tokens_across_dp_cpu
sequence parallel local_sizes
ForwardContext 中的 MoE layer 顺序（all_moe_layers / moe_layer_index）
stable custom op execution order
```

### 11.2 DeepEP high-throughput 会禁用 CUDA graphs

`CompilationConfig.__post_init__()` 中：

```python
if (
    all2all_backend == "deepep_high_throughput"
    and data_parallel_size > 1
    and self.cudagraph_mode != CUDAGraphMode.NONE
):
    self.cudagraph_mode = CUDAGraphMode.NONE
```

日志说明：

```text
DeepEP high-throughput kernels are optimized for prefill and are incompatible with CUDA Graphs。
```

所以 EP/MoE backend 不是只影响性能，还可能直接改变 `cudagraph_mode`。

### 11.3 sequence-parallel MoE 的触发条件

`ParallelConfig.use_sequence_parallel_moe`：

```python
return (
    all2all_backend in (
        "allgather_reducescatter", "deepep_high_throughput", "deepep_low_latency",
        "deepep_v2", "flashinfer_nvlink_one_sided", "passthrough",
        "mori_high_throughput", "mori_low_latency", "mori",
        "nixl_ep", "mooncake_ep",
    )
    and enable_expert_parallel
    and tensor_parallel_size > 1
    and data_parallel_size > 1
)
```

注释解释：

```text
attention o_proj 后 all_reduce 让 TP group 输入被复制；
如果 EP + All2All 下继续复制 token，会造成重复计算和通信；
因此要用 sequence parallel 避免多余工作。
```

它的直接后果是 `set_forward_context()` 即使 `data_parallel_size == 1` 也会构造 `DPMetadata`，MoE custom op 因此能拿到跨 rank 的 token 分布。

这进一步说明：

```text
TP、DP、EP 不是彼此独立影响 cudagraph；
MoE 通信形态可能反过来要求 sequence parallel；
sequence parallel 又要求 MoE 的 graph 形态与 token 分布表达稳定。
```

---

## 12. Context Parallel / DCP / PCP 的影响

### 12.1 ParallelConfig 约束 DCP 与 TP / PCP 的组合

`ParallelConfig.__post_init__()`：

```python
tp, pcp, dcp = tensor_parallel_size, prefill_context_parallel_size, decode_context_parallel_size
if pcp == 1:
    # DCP reuses the TP ranks when PCP is disabled.
    if tp % dcp != 0:
        raise ValueError(f"tp_size={tp} must be divisible by dcp_size={dcp}.")
elif dcp not in (1, pcp, tp * pcp):
    raise ValueError(
        "When PCP is enabled, DCP must be disabled, span the PCP axis, "
        "or span the full TP x PCP axis."
    )
```

DCP 复用 TP group，不改变总 world size，但会把 TP group 再切分成 context parallel groups；PCP 则参与 EP group 的规模（`ep_size = tp * pcp * dp`）。

### 12.2 attention backend 必须支持 DCP / PCP 能力

`check_attention_cp_compatibility()`（`vllm/v1/worker/cp_utils.py`）在 `initialize_kv_cache()` 里被调用：

```python
if pcp_size > 1 and check_pcp and get_attn_backend is not None:
    backend = get_attn_backend()
    assert backend.supports_pcp(), (
        f"PCP requires attention backend support, but {backend.get_name()} does not support PCP."
    )
    if (dcp_size == 1 and cudagraph_mode not in (None, CUDAGraphMode.NONE)
            and backend.is_mla() and backend.is_sparse()
            and not getattr(layer, "supports_sparse_pcp_cudagraph", False)):
        raise NotImplementedError(
            "Sparse MLA PCP does not yet support CUDA graphs for ..."
        )
```

这说明：

```text
CP 不只是改变 block table；
attention backend 必须显式声明 PCP 支持；
“sparse MLA + PCP + 任何 cudagraph” 目前是明确不支持的组合。
```

### 12.3 DCP 的 metadata 准备

`vllm/v1/worker/gpu/cp_utils.py` 的 `prepare_dcp_local_seq_lens()` 在每次 forward 前生成本地 seq lens：

```text
execute_model() 中 dcp_size > 1 时：
    input_batch.dcp_local_seq_lens = prepare_dcp_local_seq_lens(
        input_buffers.dcp_local_seq_lens, input_batch.seq_lens, input_batch.num_reqs,
        self.dcp_size, self.dcp_rank, self.cp_interleave,
        num_reqs_padded=input_batch.num_reqs_after_padding,
    )
```

capture 时 `prepare_inputs_to_capture()` 也走同一条路径；FULL graph 还会用 `set_dcp_capture_context()` 把 context 放在 null block 上，避免“宿主侧跳过 DCP context attention”的行为被烧进 graph。

UBatchRunner 里每个 microbatch 也有独立的 `ubatch_dcp_local_seq_lens`。

---

## 13. LoRA 与并行 graph key

LoRA 不一定是并行机制，但它会和并行 batch 一起影响 CUDA graph key。

`BatchDescriptor` / `BatchExecutionDescriptor` 中有：

```text
num_active_loras
```

capture case 由 `get_lora_capture_cases(lora_config, compilation_config)` 生成（`GPUModelRunner.__init__` 里写入 `self.lora_capture_cases = [0]` 或实际列表），`CudaGraphManager` 对每个 case 生成一组 descriptor。

运行时把实际 active LoRA 数映射到最小的已捕获 case：

```python
def _build_lora_dispatch_map(self):
    ...
    for n in range(1, captured_with_lora[-1] + 1):
        while captured_with_lora[case_idx] < n:
            case_idx += 1
        dispatch_map[n] = captured_with_lora[case_idx]

def _resolve_effective_loras(self, num_active_loras):
    if num_active_loras <= 0 or not self._lora_dispatch_map:
        return num_active_loras
    return self._lora_dispatch_map.get(num_active_loras, self._max_lora_case)
```

含义：

```text
某些 LoRA kernel grid 依赖 active LoRA 数；
graph key 必须区分 no-LoRA / with-LoRA / active count bucket；
否则 replay 的 kernel launch 形态可能不匹配；
DP 协调里 num_active_loras 不需要跨 rank 一致，因为它不会改变 bucket 的 token 数。
```

---

## 14. 当前 GPU ModelRunner 中并行相关的 unsupported

`VllmConfig._get_model_runner_unsupported_features()`：

```python
unsupported = []
if distributed_executor_backend == "external_launcher" and pipeline_parallel_size > 1:
    unsupported.append("pipeline parallelism with external_launcher")
if parallel_config.use_ubatching:
    unsupported.extend(self._get_dbo_unsupported_features())
return unsupported
```

其中 DBO 侧的具体项见 10.6。

这说明：

```text
PP output broadcast、DBO 与 LoRA/PP/PCP/多模态/hybrid 的组合，仍是明确的边界；
遇到这些组合应显式报错，而不是静默退化成不一致的通信图。
```

---

## 15. capture 阶段并行信息如何固定

CUDA graph capture 在 warmup / profile 阶段发生：

```text
GPUModelRunner.capture_model()
  → freeze_gc_for_cudagraph_capture()
  → maybe_setup_dummy_loras()
  → cudagraph_manager.capture(...)          # 内部 graph_capture(device, stream)
  → model_state.capture_inner_cudagraphs(...)
  → speculator.capture()
  → profile_adaptive_verification()
  → lock_workspace()
```

`CudaGraphManager.capture()` 的并行相关动作：

```text
按 [PIECEWISE, FULL] 顺序 capture（FULL 复用 PIECEWISE 已分配的 pool buffer）；
desc.num_ubatches > 1 时在 ubatch_runner.capture_stream 上 capture；
其余在当前 stream 上 capture，并记录 self.capture_stream；
每张 graph 的输入都来自 InputBuffers（capture 时 fill is_padding=True）。
```

并行场景下 capture 不是只固定 `num_tokens`，还要固定：

```text
TP：本 rank 的 shard 形态与 collective 顺序；
DP：是否需要 padding 到跨 rank 最大 token 数（由 dispatch 决定，capture 按 descriptor 走）；
PP：本 rank 是 first/middle/last，输入是否是 intermediate_tensors；
DBO：是否按 ubatch 切分，每个 ubatch 的 token/request slice 与线程/stream；
EP/MoE：All2All backend 和 DP token 分布表达；
CP：attention metadata 中 local seq lens / LCP 结构。
```

真正进入 wrapper 的 key 仍是：

```text
cg_mode + BatchExecutionDescriptor
```

但这个 key 的生成已经吸收了并行约束。

---

## 16. replay 阶段哪些内容必须一致

### 16.1 必须一致的内容

```text
1. cudagraph_runtime_mode：FULL / PIECEWISE / NONE；
2. batch_descriptor：num_tokens / num_reqs / uniform_token_count / max_query_len /
   num_active_loras / num_ubatches；
3. tensor 地址：InputBuffers / attention metadata buffers / PP intermediate tensors；
4. collective 顺序：TP / PP / DP / EP 通信不能错序；
5. attention metadata 结构：backend metadata 类型和关键 shape；
6. ubatch slice 数和线程/stream 调度结构；
7. DP ranks 是否都使用同一种 mode 和 padding 策略。
```

### 16.2 可以变的内容

```text
1. block_table tensor 内容；
2. slot_mapping tensor 内容；
3. seq_lens / query_start_loc 内容；
4. token ids / positions 内容；
5. DPMetadata 中每个 rank 的 token 数内容（padded 计数本身由 descriptor 固定）；
6. MoE routing 结果内容；
7. is_padding 的具体取值（形状固定）。
```

前提是：

```text
tensor shape 和地址稳定；
通信 buffer 形态稳定；
padding 区域被安全填充（slot_mapping 用 PAD_SLOT_ID）；
backend 允许这些内容在 replay 前更新。
```

---

## 17. 典型组合场景

### 17.1 TP only + 普通 decode + FULL cudagraph

```text
TP size > 1
DP = PP = 1
uniform_decode = True
num_tokens = num_reqs
```

特点：

```text
每个 TP rank capture 自己的 shard forward；
通信 collectives 在每个 rank 上顺序稳定；
dispatch 用 (query_len, num_active_loras, num_ubatches) 查 decode 表，
取“能装下当前请求数的最小 graph”。
```

### 17.2 TP + spec decode

```text
uniform_decode_query_len = 1 + num_speculative_tokens
attention backend 至少 UNIFORM_BATCH 才保留 decode FULL
```

要求：

```text
decode graph 的 query 长度必须与 backend 能力匹配，
否则 resolve_cudagraph_mode_and_sizes() 会降级为 PIECEWISE 或 NONE。
```

### 17.3 DP + MoE + CUDA graph

```text
data_parallel_size > 1
is_moe_model = True
cudagraph_mode != NONE
```

流程：

```text
本地 dispatch → DP cpu_all_reduce 协调 → mode 取 min → 命中共同 graph 时各 rank pad 到同一 token 数 →
ForwardContext 写入 DPMetadata。
```

核心原因：

```text
MoE / EP communication 需要跨 DP ranks 一致的 token 分布描述和 graph mode。
```

### 17.4 DP 中某个 rank 不能用 cudagraph

```text
rank0：FULL
rank1：NONE
rank2：FULL
```

协调后：

```text
synced_cg_mode = min(...) = NONE
所有 rank 都退回各自真实 token 数的 eager，DPSyncState.eager = True
```

这样保证 collective 顺序一致。

### 17.5 PP + spec decode

```text
pipeline_parallel_size > 1
num_speculative_steps > 0
```

行为：

```text
last rank 采样后 pp_handler.broadcast(...) 把 sampled tokens / num_sampled / num_rejected 发给其它 rank；
num_spec_tokens > 0 时再 broadcast_drafts(draft_tokens)；
非 last rank 在 sample_tokens() 里 pp_handler.receive(..., recv_drafts=True)。
```

这说明：

```text
PP 的 graph 只是本地 stage graph；
跨 stage 的采样结果同步走 side-stream 的广播，不在 graph 里。
```

### 17.6 DBO + FULL graph

```text
use_ubatching = True
check_ubatch_thresholds(...) 为真
所有 DP rank 都允许 ubatching
命中 num_ubatches > 1 的 FULL descriptor
```

执行形态：

```text
ModelCudaGraphManager.capture:
    ubatch_runner.prepare(..., for_capture=True)
    input_buffers.is_padding.fill_(True)
    begin_capturable_run(..., for_capture=True) 在 graph 内 finish()
execute_model:
    run_fullgraph(batch_desc) 直接 replay 整个 microbatch 调度
```

### 17.7 DeepEP high-throughput + DP

```text
all2all_backend = deepep_high_throughput
data_parallel_size > 1
```

配置阶段直接：

```text
cudagraph_mode = NONE
```

因为该 All2All backend 当前与 CUDA Graph 不兼容。

---

## 18. 常见误解

### 18.1 TP size 会出现在 BatchExecutionDescriptor 里吗？

不会直接出现。

TP size 是静态配置，影响模型 shard、compile pass、通信 op 和 attention backend 能力；而不是每轮动态 graph key。

### 18.2 DP rank 可以各自决定 cudagraph mode 吗？

不能。

本地先 dispatch，随后通过 DP CPU all_reduce 同步，最终 mode 取所有 rank 的最小值；连 `uniform_token_count` / `max_query_len` / `skip_drafts` / ubatching 也都是“全体同意才生效”。

### 18.3 cudagraph fallback 到 NONE 是否等于不 compile？

不等于。

`CUDAGraphMode.NONE` 只表示不 replay CUDA graph；底层仍可能是 torch.compile / vLLM compile 后的 callable。

### 18.4 PP 下能 capture 跨 rank pipeline 吗？

不能按单个 CUDA graph capture 整个 pipeline。

每个 PP rank capture 自己本地 forward；rank 间 send/recv 由 Worker / PPHandler 组织。

### 18.5 DBO 是简单把 batch 拆两半吗？

不是。

它还要拆：

```text
input_ids / positions / inputs_embeds / intermediate_tensors；
attention metadata；
slot_mapping；
DPMetadata（每个 microbatch 自己的 token 数）；
ForwardContext；
compute / comm stream 调度。
```

### 18.6 piecewise cudagraph 一定更兼容吗？

不一定。

它要求 piecewise 捕获可用（编译出子图或开 breakable cudagraph）；若 `piecewise_capture_available=False`，`resolve_cudagraph_mode_and_sizes()` 会用 `without_piecewise()` 降级。

---

## 19. 排查并行 + cudagraph 问题看哪些对象

优先看：

```text
ParallelConfig：
  tensor_parallel_size
  pipeline_parallel_size
  data_parallel_size
  enable_expert_parallel
  all2all_backend
  enable_dbo / ubatch_size / dbo_schedule
  dbo_decode_token_threshold / dbo_prefill_token_threshold
  decode_context_parallel_size / prefill_context_parallel_size
  cp_kv_cache_interleave_size

CompilationConfig：
  mode
  cudagraph_mode
  prefill_cudagraph_capture_token_sizes / max_prefill_cudagraph_capture_tokens
  decode_cudagraph_capture_request_sizes / max_decode_cudagraph_capture_requests
  max_decode_cudagraph_capture_tokens
  splitting_ops
  use_inductor_graph_partition
  use_breakable_cudagraph

GPUModelRunner runtime：
  batch_desc.cg_mode / batch_desc.num_tokens / batch_desc.num_reqs
  dp_sync_state（num_tokens_across_dp / uniform_token_count / max_query_len /
                 eager / num_reqs / skip_drafts）
  should_ubatch / ubatch_slices_padded
  cudagraph_stats

ForwardContext：
  dp_metadata
  batch_descriptor
  cudagraph_runtime_mode
  ubatch_slices
  attn_metadata
  slot_mapping
  is_padding
```

如果开启：

```text
observability_config.cudagraph_metrics=True
```

`GPUModelRunner` 会在 `execute_model()` 里生成：

```python
make_cudagraph_stats(batch_desc, num_toks)
# → CUDAGraphStat(
#       num_unpadded_tokens=num_tokens,
#       num_padded_tokens=batch_desc.num_tokens,
#       num_paddings=batch_desc.num_tokens - num_tokens,
#       runtime_mode=str(batch_desc.cg_mode),
#   )
```

`CUDAGraphLogging`（`vllm/compilation/cuda_graph.py`）会把这些统计聚合成表格输出，包含 `Unpadded Tokens / Padded Tokens / Num Paddings / Runtime Mode / Count`。

这对判断“为什么 pad 了这么多 / 为什么 fallback 到 NONE”很有用。

---

## 20. 从“回答问题”的角度总结

如果要问：

```text
并行机制如何影响 CUDA graph / compile？
```

可以回答：

```text
并行机制会把 CUDA graph 的约束从“单个 rank 的 tensor shape 固定”扩展为“所有相关 rank 的计算 shape、通信顺序、metadata 结构和 runtime mode 都固定”。

Tensor Parallel 改变每个 rank 的局部计算图，并引入 all-reduce / all-gather / reduce-scatter 等 collective；spec decode 下 decode FULL 是否可用还取决于 attention backend 是否能处理 query 长度 > 1 的 uniform batch。

Pipeline Parallel 让不同 PP rank 的 forward 输入/输出不同：首 rank 处理 token ids，中间 rank 处理 IntermediateTensors，末 rank 产出 final hidden states；每个 rank capture 的只是本地 stage graph，intermediate tensors 按最大 capture size 预分配以保证地址稳定。PP + spec decode 的采样结果由 PPHandler 在 side stream 上广播/接收。

Data Parallel 下各 rank 本地 batch 可能不同，所以 vLLM 会用 CPU all_reduce 同步每个 rank 的真实 token 数、cudagraph mode、uniform query 长度、query 长度上界、request 数、是否 ubatch、是否跳过 draft。最终 cudagraph mode 取最小值；命中共同 graph 时才把各 rank pad 到相同 token 数，否则全体退回各自真实 token 数的 eager。DPMetadata 把跨 rank token 分布放进 ForwardContext。

DBO / microbatching 会把一个 batch 拆成多个 ubatch，并为每个 ubatch 创建独立 ForwardContext、attention metadata、slot_mapping 和 DPMetadata；只有 FULL 支持 microbatch graph，capture / replay 覆盖整个 ubatch 调度过程。

Expert Parallel / MoE 会引入 All2All、routing、DP token 分布和 sequence-parallel MoE 等约束；某些 backend 例如 DeepEP high-throughput 当前会直接禁用 CUDA Graph。Context Parallel / DCP / PCP 则要求 attention backend 显式支持，sparse MLA + PCP + cudagraph 目前直接报错。

所以并行场景下 cudagraph 的难点不是某个 rank 能不能 replay，而是所有 rank 能不能用一致的 shape、metadata 和通信图 replay；不能满足时，vLLM 会通过 padding、mode 同步、降级为 FULL_DECODE_ONLY / PIECEWISE 或 fallback 到 NONE 来保持正确性。
```

---

## 21. 最关键流程图

```text
单 rank 本地 dispatch

num_tokens / num_reqs / uniform_token_count / max_query_len / num_active_loras
  → CudaGraphManager.dispatch()
      → uniform decode：按 (query_len, loras, ubatches) 查 decode 表
      → 其它：按 (num_tokens, loras) 查 token-keyed 候选
      → _is_compatible() 过滤
  → local cudagraph_mode + BatchExecutionDescriptor
```

```text
DP 协调

local num_tokens / cg_mode / uniform_token_count / max_query_len / allow_ubatching / num_reqs
  → dp cpu_all_reduce_（FT 时先 barrier 并剔除 dead rank 列）
  → synced_cg_mode = min(all modes)
  → uniform_token_count / max_query_len / skip_drafts / ubatching 全体一致才生效
  → 命中共同 graph：num_tokens_across_dp 全置为该 graph 的 num_tokens
  → 未命中：全体 eager，各自保留真实 token 数
  → DPSyncState
```

```text
ForwardContext

BatchExecutionDescriptor
  + cudagraph_runtime_mode
  + DPMetadata(num_tokens_across_dp)
  + ubatch_slices
  + attn_metadata
  + slot_mapping
  + is_padding
  → model(**model_inputs) / run_pw_graph(...)
      → CUDAGraphWrapper / UBatchRunner / attention / MoE custom ops
```

```text
PP 外层

if not first PP rank:
  recv IntermediateTensors

ModelRunner.execute_model()
  → local cudagraph / compile / attention

if not last PP rank:
  send IntermediateTensors
else:
  sample_tokens() → broadcast sampled tokens / drafts
```

---

## 22. 最小心智模型

如果只记一个模型：

```text
CUDA graph key 描述的是“本 rank 要 replay 的本地计算形态”；
并行机制决定这个本地形态能否和其他 rank 的通信形态同时稳定。
```

再压缩成一句话：

```text
并行场景下，vLLM 必须同时固定计算 shape 和通信 shape；TP 改 shard 与 collective，PP 改输入输出边界，DP 要跨 rank 同步 mode / padding / ubatch 决策，EP/MoE 要 backend 支持对应通信与 token 分布，CP/DCP/PCP 要 attention backend 显式支持，任何一环不稳定就退到更保守的 cudagraph mode 或 eager 路径。
```
