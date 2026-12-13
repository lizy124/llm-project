# 05. ModelRunner 每轮如何选择 eager / compiled / cudagraph replay？

源码位置：

- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/cudagraph_utils.py`
- `vllm/v1/worker/gpu/dp_utils.py`
- `vllm/v1/worker/gpu/ubatch_utils.py`
- `vllm/compilation/cuda_graph.py`
- `vllm/forward_context.py`
- `vllm/v1/attention/backend.py`
- `vllm/config/compilation.py`

本问题关注：真实请求执行时，`GPUModelRunner.execute_model()` 如何判断本轮是否可以使用 CUDA Graph，如何把判断结果带进 forward，以及最终如何 dispatch 到 eager / compiled / cudagraph capture / cudagraph replay 路径。

---

## 1. 一句话回答

vLLM V1 的 cudagraph dispatch 不是在 `model forward` 里临时判断，而是在 forward 前先由 `dispatch_cg_and_sync_dp()`（`vllm/v1/worker/gpu/dp_utils.py`）决定本轮的 `CUDAGraphMode` 和 `BatchExecutionDescriptor`：FULL 模式由 `CudaGraphManager.run_fullgraph()` 显式 replay 录好的 graph；PIECEWISE / eager 模式把 `cudagraph_runtime_mode` 和 `BatchDescriptor` 写进 `ForwardContext`，模型外层的 `CUDAGraphWrapper` 命中已 capture 的 key 就 replay，没有命中或 mode 为 `NONE` 就普通调用底层 runnable。

主链路是：

```text
GPUModelRunner.execute_model()
  → add_requests / update_requests / block_tables.apply_staged_writes() 等状态更新
  → gather_batch_req_state()
      → num_tokens / num_reqs / max_query_len / uniform_tok_count / decode_graph_eligible
  → 统计 num_active_loras、判断 skip_compiled（encoder inputs）
  → dispatch_cg_and_sync_dp()
      → cudagraph_manager.dispatch() 选 BatchExecutionDescriptor
      → dp_size > 1 时跨 rank 协调 padding 和 cg_mode
  → prepare_inputs()（写出 padded 的 input buffer / query_start_loc / seq_lens）
  → prepare_attn()（block_tables / slot_mappings，按 padded 尺寸）
  → model_state.prepare_attn() 或 UBatchRunner.prepare()（attention metadata）
  → FULL:       cudagraph_manager.run_fullgraph(batch_desc)
    PIECEWISE:  set_forward_context(..., cudagraph_runtime_mode=PIECEWISE, batch_descriptor=BatchDescriptor(...))
                + cudagraph_manager.run_pw_graph(model, model_inputs)
    NONE:       set_forward_context(..., cudagraph_runtime_mode=NONE, ...)
                + model(**model_inputs)
  → sample()
```

所以：

```text
CudaGraphManager 决定“本轮应该用哪个 graph descriptor”；
ForwardContext 负责把 PIECEWISE / eager 的决定传给 compiled wrapper；
CUDAGraphWrapper 负责 piecewise graph 的 capture / replay / fallback；
FULL graph 由 manager 直接 replay，不经过 wrapper。
```

---

## 2. 先给结论：每轮 dispatch 看哪些东西

每轮 cudagraph dispatch 的核心输入不是“请求数量”一个字段，而是下面几类信息组合起来的 batch 描述。

### 2.1 token shape

来自 `SchedulerOutput` 和 `gather_batch_req_state()` 返回的 `BatchReqState`：

- `num_tokens`：本轮真实 scheduled token 总数
- `num_reqs`：当前 batch 的请求数
- `max_query_len`：单个请求本轮最多执行多少 token
- `uniform_tok_count`：所有请求 query 长度一致时等于该长度，否则 `None`

`uniform_tok_count` 来自 `vllm/v1/worker/utils.py` 的 `get_uniform_decode_token_count()`：

```text
decode_graph_eligible 且 num_tokens == max_query_len * num_reqs
→ 返回 max_query_len
否则 → None
```

`decode_graph_eligible` 由 `gather_batch_req_state()` 判定：没有 prefill，或者所有 prefill 行都是“已有上下文、本轮只进 1 个新 token”的短续写；它用来排除“形状像 decode、其实是 prompt chunk”的 batch。

uniform decode 的 query 长度上界是 `GPUModelRunner.decode_query_len`：

```text
decode_query_len = num_spec_tokens_for_verification
                 + model_state.num_new_sampled_tokens_per_step
```

所以它既覆盖普通 decode（`1`），也覆盖 speculative decode 的验证步。

### 2.2 cudagraph 配置

来自 `compilation_config`：

- `cudagraph_mode`
- `prefill_cudagraph_capture_token_sizes`
- `decode_cudagraph_capture_request_sizes`
- `max_cudagraph_capture_size`
- `max_prefill_cudagraph_capture_tokens`
- `max_decode_cudagraph_capture_requests`
- `max_decode_cudagraph_capture_tokens`
- `cudagraph_specialize_lora`
- `cudagraph_num_of_warmups`

这些配置决定：

```text
哪些 token 数 / request 数会被 capture；
小 batch 要 pad 到哪个 captured size；
FULL / PIECEWISE / FULL_DECODE_ONLY / FULL_AND_PIECEWISE 是否可用；
LoRA 是否要按 active adapter 数拆 graph key。
```

### 2.3 attention backend 能力

attention backend 通过 `AttentionCGSupport` 表达 full cudagraph 支持程度：

```text
ALWAYS
UNIFORM_BATCH
UNIFORM_SINGLE_TOKEN_DECODE
NEVER
```

`init_attn_backend()`（`vllm/v1/worker/gpu/attn_utils.py`）返回 `AttentionCGSupportInfo`（`min_cg_support` + `min_cg_attn_backend`），`GPUModelRunner` 再调用：

```text
compilation_config.resolve_cudagraph_mode_and_sizes(
    attn_cg_support.min_cg_support,
    attn_cg_support.min_cg_attn_backend,
    self.decode_query_len,
    kv_cache_config=...,
    max_num_reqs=...,
    piecewise_capture_available=...,
)
```

由它把配置的 `cudagraph_mode` 修正为 backend 真正支持的形态。

典型含义是：

```text
backend 报 NEVER 且配置了 FULL mixed batch → 抛 ValueError（提示改用 PIECEWISE）；
backend 不是 ALWAYS 却要求 mixed FULL → 降级到 FULL_AND_PIECEWISE 或 FULL_DECODE_ONLY；
decode FULL 但 backend NEVER → 有 piecewise 编译就降 PIECEWISE，否则 NONE；
spec decode（uniform_decode_query_len > 1）但 backend 弱于 UNIFORM_BATCH → PIECEWISE 或 NONE；
没有 compiled 子模块也没有 breakable cudagraph → 去掉 piecewise 部分。
```

### 2.4 runtime feature 限制

即使配置允许 cudagraph，本轮也可能因为动态特性被降级：

- `is_profile=True`：need_eager
- encoder-decoder 且本轮有 `scheduled_encoder_inputs` → `skip_compiled=True` → need_eager
- `num_tokens` 落不到任何候选 descriptor：返回 NONE descriptor
- `uniform_token_count` 与已 capture 的 decode 图不一致：只能落到 token-keyed 图或 eager
- `max_query_len` 超过 backend 声明的 varlen 上界：不命中该类图
- `num_active_loras` 的 case 没 capture：落到 NONE
- DP ranks 需要统一 padding / mode：任一 rank eager 则整体 eager
- 复用到的 `DPSyncState.eager=True`：本轮直接 eager，不再 dispatch
- 开启 `all-reduce-overlap` DBO 的 dp_size == 1 分支：拆 microbatch 的那一步直接跑 eager

### 2.5 LoRA dispatch key

LoRA 通过 `num_active_loras` 进入 dispatch：

```text
CudaGraphManager._resolve_effective_loras(num_active_loras)
  → 查 _lora_dispatch_map，把真实值映射到已 capture 的 case
  → 超过最大 case 时 clamp 到最大 case
```

`cudagraph_specialize_lora` 打开时，capture 会为每个 LoRA case 分别录图。

---

## 3. 初始化阶段：先把“哪些 graph 合法”建好

运行时不是看到某个 batch size 才随便决定 capture。`CudaGraphManager.__init__()` 会先建立三张表。

### 3.1 ModelCudaGraphManager 创建

`GPUModelRunner.load_model()` 里：

```text
self.cudagraph_manager = ModelCudaGraphManager(
    vllm_config,
    device,
    cudagraph_mode,
    decode_query_lens=vllm_config.get_decode_cudagraph_query_lens(self.decode_query_len),
    lora_capture_cases=self.lora_capture_cases,
    varlen_decode=(self.adaptive_verification is not None),
    ubatch_runner=self.ubatch_runner,
)
```

`decode_query_lens` 是 `{query_len: max_num_reqs}` 的映射；动态 spec decode 下不同 batch size 的 draft token 数不同，因此可能有多个 query 长度。

### 3.2 _init_candidates() 建立候选描述符

`CudaGraphManager._init_candidates()` 的职责是：

```text
输入：最终 cudagraph_mode + decode_query_lens + 各 capture 网格 + LoRA cases
输出：
  _capture_descs：{mode: [BatchExecutionDescriptor]}，capture 用，按 num_tokens 降序
  _decode_descs ：{(q, loras, num_ubatches): [desc by request count]}，uniform decode 用
  _candidates   ：{(num_tokens, loras): [desc...]}，token-keyed 用
```

它会：

1. `cudagraph_mode == NONE` 时直接返回，不建任何表。
2. prefill / mixed 部分按 `prefill_cudagraph_capture_token_sizes` 展开，`mixed_mode` 为 PIECEWISE 时 `num_reqs=None`，为 FULL 时 `num_reqs=min(num_tokens, max_num_reqs)`。
3. decode 部分按 `decode_cudagraph_capture_shapes()` 展开成 `(num_reqs, q)`，每个 descriptor 的 `num_tokens = num_reqs * q`、`uniform_token_count = q`。
4. 对每个 FULL descriptor 尝试 `_maybe_ubatch_twin()`，为 DBO 追加 microbatch 版本。
5. 按 mode 汇总并排序，写入 `_capture_descs`。
6. 把 uniform decode 图按 request 数展开成“最小可容纳图”查表，写入 `_decode_descs`。
7. 把 token-keyed 图按 token 数区间展开，写入 `_candidates`。

### 3.3 BatchExecutionDescriptor 是 dispatch 的 key

定义在 `vllm/v1/worker/gpu/cudagraph_utils.py`：

```text
BatchExecutionDescriptor(
  cg_mode,
  num_tokens,
  num_reqs=None,
  uniform_token_count=None,
  max_query_len=None,
  num_active_loras=0,
  num_ubatches=1,
)
```

字段含义：

- `cg_mode`：这张图录制的 runtime mode（FULL 或 PIECEWISE）
- `num_tokens`：padded 后的 token 数
- `num_reqs`：请求数；`None` 表示不需要 request padding（PIECEWISE）
- `uniform_token_count`：uniform decode 的每请求 query 长度；`None` 表示不约束
- `max_query_len`：每请求 query 长度上界
- `num_active_loras`：LoRA specialization 的 case
- `num_ubatches`：DBO 拆成的 microbatch 数

配套方法 `dummy_num_reqs(max_num_reqs)` 给出“这张图至少要几行 request”：

```text
num_reqs or min(num_tokens, max_num_reqs)
```

### 3.4 PIECEWISE key 更“宽松”

建表时 PIECEWISE descriptor 用的是：

```text
num_reqs=None
uniform_token_count=None
max_query_len=None
```

表示 piecewise graph 只需要按 token 数匹配，不需要精确区分请求数、uniform routine 和 query 长度。

FULL graph 则需要更精确，因为 full graph 包含 attention，attention 的调度 metadata 依赖请求数、每请求 query 长度等。

### 3.5 BatchDescriptor 只服务于 piecewise wrapper

`BatchDescriptor`（`vllm/forward_context.py`）保留 `num_tokens / num_reqs / uniform / num_active_loras` 四个字段，但 `execute_model()` 在 PIECEWISE / eager 分支只构造：

```text
BatchDescriptor(num_tokens=input_batch.num_tokens_after_padding,
                num_active_loras=batch_desc.num_active_loras)
```

也就是说，piecewise graph 的 replay key 只有 token 数和 LoRA case。

---

## 4. capture 阶段：先把候选 graph 录好

CUDA Graph capture 发生在模型加载 / warmup 阶段，不是在每个真实请求里重新录图。

### 4.1 capture_model() 入口

`GPUModelRunner.capture_model()`：

```text
if not encoder capture and not cudagraph_manager.needs_capture():
    warning 并返回
else:
    freeze_gc_for_cudagraph_capture()
    maybe_setup_dummy_loras()
    if capture_encoder:
        model_state.encoder_runner.capture()
    cudagraph_manager.capture(model, model_state, input_buffers, intermediate_tensors,
                              block_tables, attn_groups, kv_cache_config,
                              pcp_manager=..., lora_capture_hook=..., pp_handler=...)
    model_state.capture_inner_cudagraphs(...)
    speculator.capture()（若有）
    kv_connector.reset_capture_state()
```

FULL 与 PIECEWISE graph 都存在 `CudaGraphManager.graphs` 里，key 是 `BatchExecutionDescriptor`。

### 4.2 capture 顺序

`CudaGraphManager.capture()` 的顺序是：

```text
PIECEWISE first
FULL second
```

每组内部按 `num_tokens` 从大到小排序（`_init_candidates()` 已经排好）。

这样做的目的：

```text
FULL graph 只要不比最宽的 PIECEWISE graph 更宽，就能复用它在 graph pool 里已分配的 buffer。
```

### 4.3 warmup 和 capture 分开

每个 descriptor 会先 warmup，再 capture：

```text
forward_fn = create_forward_fn(desc)
if desc in to_warm:
    forward_fn(CUDAGraphMode.NONE)          # eager warmup
    if desc.cg_mode == FULL or use_breakable_cg:
        forward_fn = create_forward_fn(desc)  # eager 已消费掉准备好的 metadata，重建
capture
```

`to_warm` 由 `descs_to_warm()`（`vllm/v1/worker/gpu/cudagraph_warmup.py`）给出：默认全部 warm，`VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME` 打开时每个 warmup regime 只 warm 最宽的一张。

warmup 使用 `NONE`，目的是让 kernel / workspace / attention backend 先初始化；真正 capture 时才使用 `FULL` 或 `PIECEWISE`。

### 4.4 capture 用的输入和 attention metadata

`ModelCudaGraphManager.capture()` 为每个 descriptor 准备：

```text
num_tokens = desc.num_tokens
num_reqs   = desc.dummy_num_reqs(self.max_num_reqs)
input_ids  = input_buffers.input_ids[:num_tokens]
positions  = input_buffers.positions[:num_tokens]
inputs_embeds = model_state.dummy_inputs_embeds(num_tokens)（multimodal / prompt_embeds）
attn_metadata, slot_mappings = prepare_inputs_to_capture(
    num_reqs, num_tokens, model_state, input_buffers, block_tables,
    attn_groups, kv_cache_config,
    full_cudagraph=(desc.cg_mode == FULL),
    max_query_len=desc.max_query_len or desc.uniform_token_count,
)
input_buffers.is_padding.fill_(True)
```

`prepare_inputs_to_capture()` 会构造 dummy `InputBatch`、dummy block tables（行清零）、dummy slot mappings（全部 `PAD_SLOT_ID`），再用 `model_state.prepare_attn(..., for_capture=full_cudagraph)` 建 attention metadata。

### 4.5 FULL capture 需要可 capture 的 attention metadata

FULL graph 包含整个 model forward，包括 attention，所以 `for_capture=True`：

```text
FULL     → for_capture=True  （生成 CUDA graph 可用的 metadata）
PIECEWISE→ for_capture=False （break 点 attention 在 capture 时 eager 执行）
```

`for_capture=True` 的额外效果包括 `max_seq_len` 直接取 `self.max_model_len`（详见 06 篇第 5.1 节）。

---

## 5. 真实执行：execute_model() 中的 dispatch 位置

真实请求进入 `GPUModelRunner.execute_model()` 后，dispatch 位于输入准备和 attention metadata 构建之间。

核心顺序：

```text
add_requests / update_requests / finish_requests / free_states ...
gather_batch_req_state(...)
dispatch_cg_and_sync_dp(...)
prepare_inputs(...)
prepare_attn(...)
model_state.preprocess_state(...)
_set_active_loras(...)（若有 LoRA）
model_state.prepare_attn(...) 或 UBatchRunner.prepare(...)
run_fullgraph / set_forward_context + run_pw_graph / set_forward_context + model(...)
sample(...)
```

### 5.1 为什么 dispatch 在 attention metadata 前

因为 FULL graph 需要 padded attention metadata，而 padded 尺寸来自 descriptor：

```text
num_tokens_after_padding = max(num_tokens, batch_desc.num_tokens)
num_reqs_after_padding   = batch_desc.num_reqs or num_reqs
```

如果本轮 dispatch 到 `FULL`，那么：

- `slot_mapping` 要按 padded token 维度准备
- `block_table` 要按 padded request 维度准备
- attention metadata 要传入 padded 的 `num_reqs / num_tokens`
- padding token 的 slot 要填 `PAD_SLOT_ID`
- ubatch slicing 也要覆盖 padded 区域

如果本轮不是 `FULL`，attention 按真实 token 数构造，piecewise graph 或 eager 路径不要求 full forward 的 padded attention 形状。

### 5.2 dispatch_cg_and_sync_dp() 做什么

入口：`vllm/v1/worker/gpu/dp_utils.py` 的 `dispatch_cg_and_sync_dp()`。

它做四件事：

```text
1. need_eager 或复用到的 sync 是 eager → 直接给 NONE descriptor，不 dispatch
2. 否则调 cudagraph_manager.dispatch(num_reqs, num_tokens, uniform_token_count,
                                     num_active_loras=..., max_query_len=...)
3. dp_size == 1：返回 (batch_desc, None)；
   all-reduce-overlap DBO 需要拆 microbatch 时改成带 num_ubatches 的 eager descriptor
4. dp_size > 1：调 sync_cudagraph_and_dp_padding() 做跨 rank 协调
```

输出是：

```text
batch_desc: BatchExecutionDescriptor
dp_sync_state: DPSyncState | None
```

### 5.3 uniform_token_count 的意义

`uniform_token_count` 表示本轮所有请求 query length 一样。

普通 decode：

```text
每个请求 1 个 token
num_tokens == num_reqs
uniform_token_count == 1
```

spec decode 验证步：

```text
每个请求 decode_query_len 个 token
num_tokens == num_reqs * decode_query_len
uniform_token_count == decode_query_len
```

只有 uniform decode 才可能命中“按 request 数索引”的 FULL decode 图；很多 attention backend 只在这种 batch 下支持 full cudagraph，所以它直接影响 mode 解析和 dispatch 结果。

### 5.4 profile / encoder inputs 会强制 eager

`execute_model()` 传入：

```text
need_eager = is_profile or skip_compiled
skip_compiled = is_encoder_decoder and scheduler_output.scheduled_encoder_inputs
```

`need_eager=True` 时 dispatcher 直接返回：

```text
BatchExecutionDescriptor(cg_mode=NONE, num_tokens=num_tokens,
                         num_reqs=num_reqs, num_active_loras=num_active_loras)
```

所以无论 key 是否存在，本轮都返回 `NONE`。

---

## 6. CudaGraphManager.dispatch() 如何选 descriptor

`dispatch()` 是运行时选择 CUDA Graph 的中心逻辑。

### 6.1 先解析 LoRA case，再取候选

```text
effective_loras = _resolve_effective_loras(num_active_loras)
if self._graphs_captured and num_tokens > 0:
    candidates = self._candidates.get((num_tokens, effective_loras), [])
    if uniform_token_count is not None:
        decode_descs = self._decode_descs.get((uniform_token_count, effective_loras, num_ubatches), [])
        n = cdiv(num_tokens, uniform_token_count)
        if n < len(decode_descs):
            candidates = [decode_descs[n], *candidates]
    for desc in candidates:
        if _is_compatible(desc, num_reqs, num_tokens, uniform_token_count,
                          effective_loras, max_query_len, num_ubatches):
            return desc
```

`n = cdiv(num_tokens, uniform_token_count)` 让“DP 已经 pad 过的 token 数”也能命中同一张 decode 图。

### 6.2 快速 fallback 到 NONE

以下情况直接返回 eager descriptor：

```text
graphs 尚未 capture（_graphs_captured=False）
num_tokens == 0
_candidates / _decode_descs 里没有兼容项
```

条件是 `_is_compatible()` 的六项检查任一不满足：

```text
uniform_token_count 对不上
max_query_len 超过 desc 上界（或 desc 声明了上界但调用方没给）
num_reqs 超出 desc 的请求行数
num_tokens 超出 desc 的 token 数
num_active_loras 不等
num_ubatches 不等
```

### 6.3 把真实 token 数 pad 到 capture size

返回的 descriptor 里 `num_tokens` 就是本轮的 padded token 数，例如 decode 网格含 8/16 时：

```text
真实 num_tokens=5  → padded num_tokens=8
真实 num_tokens=9  → padded num_tokens=16
```

后续 attention metadata / input buffer / slot mapping 都会按这个 padded shape 处理。

### 6.4 decode 图优先，然后 token-keyed 图

dispatch 的搜索顺序：

```text
1. uniform decode 时，先试“按 request 数索引”的 decode 图（只为它准备的那张）
2. 再试 token-keyed 候选（prefill / mixed，以及装不下时的更大 token 图）
3. 都不行 → NONE
```

这就是 `FULL_AND_PIECEWISE` 的核心：

```text
uniform decode 能命中 FULL decode 图 → 用 FULL；
非 uniform / mixed prefill-decode → 通常落到 PIECEWISE 的 token-keyed 图；
没有匹配 → NONE。
```

### 6.5 PIECEWISE descriptor 使用放宽的 key

PIECEWISE descriptor 建表时 `num_reqs=None`、`uniform_token_count=None`、`max_query_len=None`，因此 `_is_compatible()` 只剩 token 数（和 LoRA case / ubatch 数）参与比较：

```text
同一个 token size 的 piecewise graph 可以服务任意请求数、任意的每请求长度分布。
```

---

## 7. dispatch 结果如何传下去

`execute_model()` 在 forward 前分三条路径。

### 7.1 FULL：显式 replay

```text
if batch_desc.cg_mode == CUDAGraphMode.FULL:
    kv_connector.pre_forward(scheduler_output, input_batch, attn_metadata=attn_metadata)
    model_output = self.cudagraph_manager.run_fullgraph(batch_desc)
```

`run_fullgraph()` 先 `assert desc in self.graphs`，`get_offloader().sync_prev_onload()` 之后 `self.graphs[desc].replay()`。

这条路径**不调用 `set_forward_context()`**：输入 tensor、attention metadata、slot mapping 都是 capture 时固定的持久 buffer，本轮由 `prepare_inputs()` / `prepare_attn()` / `model_state.prepare_attn()` 写回。`ModelCudaGraphManager.run_fullgraph()` 再把 `hidden_states` 按 `desc.num_tokens` 切出来返回。

### 7.2 PIECEWISE / eager：写 ForwardContext

```text
batch_descriptor = BatchDescriptor(num_tokens=input_batch.num_tokens_after_padding,
                                   num_active_loras=batch_desc.num_active_loras)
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

`ForwardContext` 中和 cudagraph dispatch 直接相关的字段是：

```text
cudagraph_runtime_mode
batch_descriptor
skip_compiled
attn_metadata
slot_mapping
ubatch_slices
dp_metadata
is_padding
```

关键点：

```text
模型内部不接收 cudagraph_mode 参数；
compiled piecewise wrapper / attention / skip_compiled 分支都从 ForwardContext 读运行态。
```

### 7.3 ubatch：每个 microbatch 一个 ForwardContext

`UBatchRunner.prepare()` 会给每个 microbatch 建一个 `ForwardContext`，携带该 microbatch 的 `attn_metadata`、`slot_mapping`、`ubatch_slices`、`is_padding` 和 `DPMetadata`（`num_tokens` 是该 microbatch 的 token 数）。外层 `set_forward_context()` 里的那个上下文由 `UBatchRunner.run()` 用它自己的上下文覆盖。

---

## 8. execute_model 里为什么分支这么少

`execute_model()` 只需要三个分支：

```text
FULL       → cudagraph_manager.run_fullgraph(batch_desc)
PIECEWISE  → set_forward_context + cudagraph_manager.run_pw_graph(model, model_inputs)
eager      → set_forward_context + model(**model_inputs)
```

这不是说明没有 dispatch，而是说明 dispatch 被下沉到：

```text
CudaGraphManager（graph 选择、capture、replay）
compiled piecewise wrapper（CUDAGraphWrapper）
breakable cudagraph wrapper（BreakableCUDAGraphWrapper）
attention backend（metadata 构建）
ForwardContext
```

换句话说：

```text
execute_model() 负责“决定”；
run_fullgraph / run_pw_graph 负责“执行”；
CUDAGraphWrapper 负责 piecewise 子图的“执行路径分发”。
```

---

## 9. CUDAGraphWrapper 如何 capture / replay / fallback

`CUDAGraphWrapper`（`vllm/compilation/cuda_graph.py`）是 compiled piecewise 子图的执行分支。

### 9.1 wrapper 绑定 runtime mode

每个 wrapper 初始化时绑定一个 mode，当前代码**只使用 PIECEWISE**：

- `vllm/compilation/backends.py` 的 piecewise backend 固定传 `runtime_mode=CUDAGraphMode.PIECEWISE`
- `vllm/compilation/decorators.py` 的 inductor graph partition 同样固定传 `PIECEWISE`

FULL graph 不再由 wrapper 承载，而是由 `CudaGraphManager` 直接 replay。

运行时它从 `ForwardContext` 读取：

```text
forward_context.cudagraph_runtime_mode
forward_context.batch_descriptor
```

### 9.2 mode 不匹配就 pass-through

如果：

```text
cudagraph_runtime_mode == NONE
或
cudagraph_runtime_mode != wrapper.runtime_mode
```

则直接：

```text
return self.runnable(*args, **kwargs)
```

这就是 eager / compiled fallback 的关键：

```text
fallback 不需要抛异常；wrapper 只是不启用 cudagraph，继续调用底层 runnable。
```

如果当前没有 forward context（例如 vision encoder 的独立 forward），也直接 pass-through。

### 9.3 key 首次出现时 capture

如果 mode 匹配，但 `batch_descriptor` 不在 `concrete_cudagraph_entries` 中：

```text
创建 CUDAGraphEntry
with capture_pool(self.graph_pool, vllm_config):
    with torch.cuda.graph(cudagraph, pool=graph_pool, stream=current_stream()):
        output = runnable(*args, **kwargs)
保存 weak_ref(output) 和 cudagraph
```

正常情况下这些 key 在 `capture_model()` 阶段已经 capture；运行时再遇到新 key 也能承接。

### 9.4 key 已存在时 replay

如果 entry 已有 `cudagraph`：

```text
entry.cudagraph.replay()
return entry.output
```

debug 模式下还会断言输入 tensor 地址与 capture 时一致，避免 replay 时输入地址变化导致错误。

### 9.5 FULL 和 PIECEWISE 不再靠嵌套 wrapper 区分

现在只有一种 wrapper mode：

```text
FULL      → 由 CudaGraphManager.run_fullgraph() 直接 replay，wrapper 不参与
PIECEWISE → wrapper 生效
NONE      → wrapper pass-through
```

这让 `FULL_AND_PIECEWISE` 仍然可以共存，但判别点在 `execute_model()` 的分支，而不是 wrapper 的层级。

---

## 10. eager / compiled / cudagraph 的真实关系

这里容易混淆：`CUDAGraphMode.NONE` 不等价于“完全没有 torch.compile”。

可以分成两层看：

```text
第一层：是否使用 cudagraph replay
  - FULL
  - PIECEWISE
  - NONE

第二层：底层 runnable 是什么
  - eager model
  - torch.compile 后的 model
  - piecewise compiled 子图
```

因此：

```text
cudagraph_runtime_mode=NONE
```

只表示本轮不 capture/replay CUDA Graph；底层仍可能是 compiled callable。

`skip_compiled=True` 才表示绕过 compiled path，例如 encoder-decoder 带 encoder input 的首轮：

```text
skip_compiled = is_encoder_decoder and scheduler_output.scheduled_encoder_inputs
```

并且这个 `skip_compiled` 同时让 dispatch 走 `need_eager`，所以这一轮既不走 compiled，也不走 cudagraph。

---

## 11. 几个典型 runtime 场景

### 11.1 普通 decode，FULL_AND_PIECEWISE

```text
num_reqs = N
num_tokens = N
max_query_len = 1
uniform_token_count = 1
```

dispatch 倾向：

```text
FULL decode 图（按 request 数索引）命中 → CUDAGraphMode.FULL
否则 token-keyed PIECEWISE 图命中 → CUDAGraphMode.PIECEWISE
否则 NONE
```

forward 时：

```text
FULL：manager replay 整个 model forward，attention metadata 用 padded shape
PIECEWISE：wrapper replay compiled 子图，attention 按真实 shape eager 执行
```

### 11.2 spec decode 验证步

```text
decode_query_len = num_spec_tokens_for_verification + num_new_sampled_tokens_per_step
num_tokens = num_reqs * decode_query_len
uniform_token_count = decode_query_len
```

如果 attention backend 支持 uniform batch full graph（`UNIFORM_BATCH` 及以上），可走 `FULL`；否则走 `PIECEWISE` 或 `NONE`。

### 11.3 mixed prefill-decode

```text
部分请求 prefill 多 token
部分请求 decode 1 token
uniform_token_count = None
```

在 `FULL_AND_PIECEWISE` 下通常：

```text
FULL decode 图不匹配（uniform_token_count 对不上）
token-keyed PIECEWISE 图命中 → CUDAGraphMode.PIECEWISE
```

如果没有 piecewise compilation / piecewise 图，则退到 `NONE`。

### 11.4 带 encoder inputs 的 encoder-decoder 首轮

如果本轮有 `scheduled_encoder_inputs`：

```text
skip_compiled = True
need_eager = True
→ CUDAGraphMode.NONE
```

含义：

```text
首轮带 encoder 的路径动态性更强，不走 compiled / cudagraph；
后续纯 decoder step 才可能使用 cudagraph / compiled path。
```

### 11.5 active LoRA

如果当前 batch 有 LoRA：

```text
num_active_loras = len(active adapters)
effective_loras  = _resolve_effective_loras(num_active_loras)
```

dispatcher 会把它映射到 capture 时准备的 LoRA case，形成不同 `BatchExecutionDescriptor`。

如果对应 LoRA case 不存在，则 fallback 到 `NONE`。

### 11.6 超出 capture 范围

如果 `num_tokens` 大于所有候选 descriptor 的 `num_tokens`：

```text
CUDAGraphMode.NONE
BatchExecutionDescriptor(num_tokens=真实值, num_reqs=真实值)
```

不会报错，只是不使用 cudagraph。

### 11.7 DBO 与 all-reduce-overlap

`allow_ubatching` 且 `parallel_config.dbo_schedule == "all-reduce-overlap"`、`dp_size == 1` 时：

```text
拆 microbatch 的这一步直接构造
BatchExecutionDescriptor(cg_mode=NONE, num_tokens=num_tokens,
                         num_reqs=num_reqs, num_ubatches=get_num_ubatches(...))
```

DBO 的 CUDA graph 只支持 FULL，因此 `_maybe_ubatch_twin()` 也只给 FULL descriptor 追加 microbatch 版本。

---

## 12. DP 场景下为什么要二次协调

在 data parallel 场景，多个 DP rank 的本地 batch 可能不同。

`dispatch_cg_and_sync_dp()` 在本地 dispatch 后调用 `sync_cudagraph_and_dp_padding()`：

```text
1. 一个 7 x dp_size 的 int32 CPU tensor 记录本 rank 的
   num_tokens / cg_mode / uniform_token_count / max_query_len /
   allow_ubatching / num_reqs / allow_skip_drafts；
2. get_dp_group().cpu_all_reduce_(tensor)（或 should_skip_dp_coordination() 时直接自复制）；
3. 取 min(cg_mode)、max(num_reqs)、max(num_tokens_across_dp)；
4. 用 synced_num_reqs 和 max token 数再 dispatch 一次，得到所有 rank 共用的 descriptor；
5. 结果封装成 DPSyncState（所有字段在所有 rank 上相同）。
```

协调后：

```text
synced_cg_mode != NONE 且能 dispatch 到同一张图
  → num_tokens_across_dp 全部改成该图的 num_tokens
否则
  → 各 rank 按真实 batch 跑 eager（DPSyncState.eager=True）
```

原因是：

```text
MoE / DP / SP 场景下，各 rank 需要一致的通信和 graph shape；
不能 rank0 replay graph、rank1 eager，或者各自 padding 到不同 shape。
```

---

## 13. padding 后哪些数据也要跟着变

dispatch 返回的 `batch_desc.num_tokens` 可能大于真实 `num_tokens`。

后续会用 padded size 影响：

```text
num_tokens_after_padding = max(num_tokens, batch_desc.num_tokens)
num_reqs_after_padding   = batch_desc.num_reqs or num_reqs
slot_mapping / block_table
attention metadata 的 num_reqs / num_tokens
input_ids / positions / inputs_embeds 切片长度
ForwardContext.num_tokens（PIECEWISE / eager）
ubatch slices
```

### 13.1 slot_mapping 的 padding

`prepare_attn()` 把 `num_tokens_after_padding` 传给 `compute_slot_mappings()`，内核从真实 token 数开始把剩余 slot 填 `PAD_SLOT_ID`（`-1`）。

这对 full cudagraph 很重要，因为 reshape/cache 类 kernel 看到固定 shape，但 padding token 不能写入真实 KV cache。

### 13.2 block_table 的 padding

`gather_block_tables(..., num_reqs_padded=num_reqs_after_padding, ...)` 会把 `batch_idx >= num_reqs` 的行整行写 0（`NULL_BLOCK_ID`），避免 padding request 读到旧 request 的 block。

### 13.3 FULL 才需要 pad attention

`model_state.prepare_attn()` 里：

```text
if cudagraph_mode == FULL:
    num_reqs  = input_batch.num_reqs_after_padding
    num_tokens = input_batch.num_tokens_after_padding
else:
    num_reqs  = input_batch.num_reqs
    num_tokens = input_batch.num_tokens
```

`FULL` graph 包含 attention，所以 metadata 也必须固定 shape；`PIECEWISE` graph 不 capture attention，因此 metadata 按真实 shape 构造。

---

## 14. fallback 语义

CUDA Graph dispatch 的 fallback 是正常路径，不是异常路径。

典型 fallback 原因：

```text
cudagraph_mode 被配置为 NONE
attention backend 不支持目标 mode（初始化阶段已降级或直接报错）
num_tokens / num_reqs 落不到任何已 capture 的 descriptor
uniform_token_count 与已 capture 的 decode 图不一致
max_query_len 超出 backend 声明的上界
本轮 is_profile / 带 encoder inputs
LoRA case 未 capture
DP 协调后任一 rank eager（或复用到 eager 的 DPSyncState）
```

fallback 行为：

```text
dispatch 返回 cg_mode=NONE 的 BatchExecutionDescriptor；
execute_model 走 eager 分支，set_forward_context(..., NONE, ...)；
CUDAGraphWrapper 看到 NONE 后 pass-through；
底层 runnable 正常执行；
输出语义保持一致，只是没有 cudagraph replay 加速。
```

如果开启 `observability_config.cudagraph_metrics`，`execute_model()` 会记录：

```text
num_unpadded_tokens
num_padded_tokens
num_paddings
runtime_mode
```

并交给 `CUDAGraphLogging` 聚合成表。

---

## 15. 最小伪代码

把真实链路压缩成伪代码，可以这样理解：

```text
# execute_model()
add_requests(scheduler_output)
update_requests(scheduler_output)

batch_req_state, uniform_tok_count = gather_batch_req_state(scheduler_output, dummy_run)
num_reqs = len(scheduler_output.num_scheduled_tokens)
num_toks = batch_req_state.num_tokens
max_query_len = None if not batch_req_state.decode_graph_eligible else max(...)

num_active_loras = get_num_active_loras_for_dispatch(...) if lora_config else 0
skip_compiled = is_encoder_decoder and scheduler_output.scheduled_encoder_inputs

batch_desc, dp_sync_state = dispatch_cg_and_sync_dp(
    cudagraph_manager,
    num_reqs, num_toks, uniform_tok_count,
    dp_size, dp_rank,
    max_query_len=max_query_len,
    need_eager=is_profile or skip_compiled,
    num_active_loras=num_active_loras,
    parallel_config=parallel_config,
    allow_ubatching=(ubatch_runner is not None),
    uniform_decode=(uniform_tok_count == decode_query_len),
    allow_skip_drafts=scheduler_output.skip_drafts,
)

input_batch = prepare_inputs(scheduler_output, batch_req_state, batch_desc, num_active_loras)
block_tables, slot_mappings = prepare_attn(input_batch)

if batch_desc.num_ubatches > 1:
    ubatch_state = ubatch_runner.prepare(input_batch, block_tables, slot_mappings,
                                        batch_desc, dp_sync_state,
                                        for_capture=dummy_run and batch_desc.cg_mode == FULL)
else:
    attn_metadata = model_state.prepare_attn(input_batch, batch_desc.cg_mode,
                                             block_tables, slot_mappings, attn_groups,
                                             kv_cache_config,
                                             for_capture=dummy_run and batch_desc.cg_mode == FULL)

if batch_desc.cg_mode == FULL:
    model_output = cudagraph_manager.run_fullgraph(batch_desc)
else:
    with set_forward_context(attn_metadata, vllm_config,
                             num_tokens=input_batch.num_tokens_after_padding,
                             cudagraph_runtime_mode=batch_desc.cg_mode,
                             batch_descriptor=BatchDescriptor(num_tokens=..., num_active_loras=...),
                             slot_mapping=slot_mappings_by_layer,
                             ubatch_slices=ubatch_slices,
                             skip_compiled=skip_compiled,
                             is_padding=input_batch.is_padding):
        model_output = (ubatch_runner.run(model, model_inputs, ubatch_state)
                        if ubatch_state is not None
                        else cudagraph_manager.run_pw_graph(model, model_inputs)
                        if batch_desc.cg_mode == PIECEWISE
                        else model(**model_inputs))
```

`CudaGraphManager.dispatch()` 可以简化为：

```text
effective_loras = _resolve_effective_loras(num_active_loras)
if _graphs_captured and num_tokens > 0:
    candidates = _candidates.get((num_tokens, effective_loras), [])
    if uniform_token_count is not None:
        n = cdiv(num_tokens, uniform_token_count)
        candidates = [_decode_descs[(uniform_token_count, effective_loras, num_ubatches)][n], *candidates]
    for desc in candidates:
        if _is_compatible(desc, ...):
            return desc
return BatchExecutionDescriptor(cg_mode=NONE, num_tokens=num_tokens, num_reqs=num_reqs, ...)
```

`CUDAGraphWrapper.__call__()` 则可以简化为：

```text
if not is_forward_context_available():
    return runnable(...)

ctx = get_forward_context()
if ctx.cudagraph_runtime_mode == NONE or ctx.cudagraph_runtime_mode != self.runtime_mode:
    return runnable(...)

entry = concrete_cudagraph_entries[ctx.batch_descriptor]
if entry.cudagraph is None:
    capture runnable into CUDA graph
    return output

entry.cudagraph.replay()
return entry.output
```

---

## 16. 一句话总结

```text
vLLM 的 cudagraph dispatch 核心是：先把本轮 batch 归一成 BatchExecutionDescriptor，再由 CudaGraphManager 选择 FULL / PIECEWISE / NONE；FULL 直接 replay，PIECEWISE 通过 ForwardContext 让 CUDAGraphWrapper replay compiled 子图，eager 直接调用 model；所有不满足固定 shape 或 backend 能力的场景都安全退回普通执行路径。
```
