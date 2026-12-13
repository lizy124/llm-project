# 10. 哪些场景会导致 cudagraph fallback？

源码位置：

- `vllm/config/compilation.py`
- `vllm/config/vllm.py`
- `vllm/config/parallel.py`
- `vllm/forward_context.py`
- `vllm/compilation/cuda_graph.py`
- `vllm/compilation/breakable_cudagraph.py`
- `vllm/compilation/wrapper.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/cudagraph_utils.py`
- `vllm/v1/worker/gpu/dp_utils.py`
- `vllm/v1/worker/gpu/attn_utils.py`
- `vllm/v1/attention/backend.py`
- `vllm/v1/worker/encoder_cudagraph.py`
- `vllm/v1/worker/gpu/pool/pooling_runner.py`

本问题关注：哪些配置、模型特性、输入形态、attention backend 能力、parallelism 组合或调试路径会导致 vLLM 放弃 CUDA Graph / torch compile 优化路径，fallback 到 piecewise graph 或 eager；以及 fallback 如何保证执行正确性。

---

## 1. 一句话回答

CUDA Graph 不是正确性路径，而是优化路径。

只要本轮执行不能满足：

```text
固定 shape、稳定 tensor 地址、稳定 kernel launch、稳定 attention metadata、稳定控制流、backend 支持 capture
```

vLLM 就会 fallback。

fallback 的层级通常是：

```text
FULL cudagraph
  → PIECEWISE cudagraph
  → NONE / eager forward
```

也就是说：

```text
能整图 replay 就整图 replay；
整图不安全就只 replay 编译子图或 breakable 子图；
子图也不可用、或没命中已捕获的 descriptor，就普通 eager 执行。
```

最小记忆：

```text
cudagraph miss 不是异常；eager fallback 是语义兜底。
```

---

## 2. 本文要回答的问题

```text
哪些配置会直接禁用 cudagraph？
FULL / PIECEWISE / NONE 是如何降级的？
batch size 没命中 capture size 时怎么办？
为什么 prefill、mixed batch、spec decode 更容易 fallback？
attention backend 如何声明自己能不能 full cudagraph？
LoRA、multimodal、encoder-decoder、pooling、quantization 有哪些限制？
DP / TP / SP / DCP / DeepEP 会如何影响 cudagraph？
debug / profile 为什么会强制 eager？
fallback 后如何保证 KV cache、attention metadata、sampling 语义正确？
```

---

## 3. 先给总图：fallback 发生在哪几层

vLLM 的 cudagraph fallback 不是单点判断，而是分布在 4 层。

```text
1. 配置归一层
   VllmConfig / CompilationConfig 根据模型、backend、环境变量、并行配置
   自动修正 cudagraph_mode / capture sizes。

2. 初始化层
   GPUModelRunner.initialize_kv_cache() 用 attention backend 的实际支持度
   再裁剪一次 mode，然后由 ModelCudaGraphManager 决定 capture 哪些 descriptor。

3. 每轮 dispatch 层
   GPUModelRunner.execute_model() 根据本轮 num_reqs / num_tokens / uniform decode /
   LoRA / encoder input / DP 同步结果选择 FULL / PIECEWISE / NONE。

4. wrapper 执行层
   FULL 命中就 cudagraph replay；
   PIECEWISE 走编译子图自带的 CUDAGraphWrapper 或 BreakableCUDAGraphWrapper；
   NONE 直接调用原始 model forward。
```

完整链路可以写成：

```text
engine args / VllmConfig
  → CompilationConfig 校验和自动降级
  → GPUModelRunner.initialize_kv_cache()
      → init_attn_backend() / get_attn_cg_support()
      → CompilationConfig.resolve_cudagraph_mode_and_sizes()
      → ModelCudaGraphManager(...)
  → compile_or_warm_up_model() / capture_model()
  → 每轮 execute_model()
      → gather_batch_req_state()
      → dispatch_cg_and_sync_dp()
      → prepare_inputs() / prepare_attn()
      → run_fullgraph() / run_pw_graph() / model(**model_inputs)
```

所以 fallback 可以发生在：

```text
还没开始运行时：配置层直接禁用；
初始化 capture 时：某些 descriptor 根本不 capture；
每轮执行时：本轮 batch 不满足已捕获 descriptor；
forward 时：context 要求跳过 compiled path。
```

---

## 4. cudagraph mode 的基本语义

### 4.1 CUDAGraphMode 有运行时模式和组合模式

`CUDAGraphMode` 定义在：

```text
vllm/config/compilation.py
```

核心运行时模式是：

```text
NONE
PIECEWISE
FULL
```

`CUDAGraphMode.valid_runtime_modes()` 只包含这三个值，`is_valid_runtime_mode()` 用于判断某个 mode 能否作为每轮的 runtime mode。

配置层还支持组合模式（value 是二元组）：

```text
FULL_DECODE_ONLY   = (FULL, NONE)
FULL_AND_PIECEWISE = (FULL, PIECEWISE)
```

可以这样理解：

| mode | 含义 |
|---|---|
| `NONE` | 不使用 cudagraph，普通 eager / compiled callable 执行 |
| `PIECEWISE` | 只对被 torch compile 切出来的子图或 breakable 断点间区段做 cudagraph |
| `FULL` | 对整个 model forward 捕获 / replay |
| `FULL_DECODE_ONLY` | decode 走 FULL，其余 batch 走 NONE |
| `FULL_AND_PIECEWISE` | decode 走 FULL，prefill / mixed batch 走 PIECEWISE |

组合模式通过方法拆开：

```text
decode_mode()       ：separate routine 时取 value[0]
mixed_mode()        ：separate routine 时取 value[1]
has_mode(mode)      ：判断组合模式里是否包含某个运行时 mode
without_piecewise() ：去掉 PIECEWISE 后的等价 mode
max_cudagraph_mode()：组合模式里更强的那一个
```

实际运行时每轮最终还是会落到：

```text
FULL / PIECEWISE / NONE
```

### 4.2 FULL 和 PIECEWISE 的差别

`FULL` 要求更高：

```text
整个 model forward 的输入 shape、attention metadata、控制流、kernel launch 都要稳定。
```

`PIECEWISE` 要求低一些：

```text
只要求被 compile 切出来的局部子图（或 breakable 断点之间的区段）满足 replay 条件；
模型外层 Python 控制流、attention 等 cudagraph-unsafe op 可以留在 graph 外。
```

因此很多降级不是：

```text
FULL → eager
```

而是：

```text
FULL → PIECEWISE → eager
```

或者：

```text
FULL → FULL_DECODE_ONLY
```

---

## 5. 配置层：哪些配置会直接禁用或降级 cudagraph

### 5.1 enforce_eager 直接禁用 compile 和 cudagraph

`VllmConfig.__post_init__` 中，如果 `model_config.enforce_eager=True`，会直接禁用 compile 和 cudagraph：

```text
compilation_config.mode = CompilationMode.NONE
compilation_config.cudagraph_mode = CUDAGraphMode.NONE
```

同时在未开启 fault tolerance 时关闭 JIT kernel warmup（`kernel_config.enable_jit_warmup = False`）。

语义是：

```text
enforce_eager 是用户明确要求 eager；
此时不应该再偷偷走 cudagraph replay。
```

后续在 `current_platform.support_static_graph_mode()` 分支里还会再处理一次 enforce_eager：

```text
cudagraph_mode = CUDAGraphMode.NONE
max_cudagraph_capture_size = 0
cudagraph_capture_sizes = []
```

### 5.2 TORCH_COMPILE_DISABLE=1 禁用 compile

`VllmConfig.__post_init__` 检测到环境变量 `TORCH_COMPILE_DISABLE=1` 时，会把：

```text
compilation_config.mode = CompilationMode.NONE
```

然后 `VllmConfig._normalize_piecewise_cudagraph_mode()` 会把依赖 piecewise 编译的 mode 降级：

```text
FULL_AND_PIECEWISE → FULL_DECODE_ONLY
PIECEWISE          → NONE
```

如果降级结果是 `NONE`，还会清空：

```text
max_cudagraph_capture_size = 0
cudagraph_capture_sizes = []
```

这会影响 `PIECEWISE`，因为 piecewise cudagraph 依赖编译子图或 breakable cudagraph：

```text
既没有 compile 子图，也没有 breakable cudagraph，就没有 piecewise graph 的基础。
```

### 5.3 VLLM_USE_BREAKABLE_CUDAGRAPH 会改变默认 compile pipeline

`VllmConfig._maybe_enable_breakable_cudagraph()` 的优先级是：

```text
环境变量 VLLM_USE_BREAKABLE_CUDAGRAPH 显式设置 → 以其为准；
否则平台/架构默认需要 breakable cudagraph → 自动开启；
否则 VLLM_BATCH_INVARIANT 且矩阵族命中批不变性调优表 → 自动开启。
```

开启后写入 `compilation_config.use_breakable_cudagraph`，并把：

```text
compilation_config.mode = CompilationMode.NONE
```

也就是说，breakable cudagraph 路径不经过 torch.compile 的 FX 切图，而是在 runtime 流捕获中遇到带 `eager_break_during_capture` 标记的 break point 就断开、eager 执行，再续接下一段捕获。

判断某个 config 是否启用 breakable 的入口是 `is_breakable_cudagraph_enabled(compilation_config)`。

### 5.4 mode 不是 VLLM_COMPILE 时，依赖 piecewise 的模式会被降级

`VllmConfig._normalize_piecewise_cudagraph_mode()` 的规则：

```text
cudagraph_mode.requires_piecewise_compilation()
且 compilation_config.mode != CompilationMode.VLLM_COMPILE
且未启用 breakable cudagraph
→ cudagraph_mode = cudagraph_mode.without_piecewise()
```

原因是：

```text
PIECEWISE cudagraph 的 graph boundary 来自 vLLM compile pipeline 或 breakable cudagraph；
两者都没有时，就没有可捕获的 piecewise 子图。
```

### 5.5 pooling model 不支持 FULL cudagraph

在 `VllmConfig.__post_init__` 的平台支持分支里，如果 `model_config.pooler_config is not None` 且当前 mode 含 full cudagraph：

```text
FULL / FULL_AND_PIECEWISE → PIECEWISE
```

原因是 pooling 输出形态和生成模型不同，通常更动态：

```text
生成模型：通常关注每轮 logits / sampling token；
pooling 模型：输出可能和请求级 pooling 位置、pooling method、序列长度有关。
```

### 5.6 encoder-decoder 只允许 NONE 或 FULL_DECODE_ONLY

encoder-decoder 模型（`model_config.is_encoder_decoder`）的 cudagraph 模式会被限制：

```text
不在 (NONE, FULL_DECODE_ONLY) 的 mode → FULL_DECODE_ONLY
```

原因是 encoder-decoder 有两类动态：

```text
encoder input / encoder output 动态；
cross attention metadata 动态。
```

运行时还有一层保护：本轮带有 `scheduled_encoder_inputs` 时，`GPUModelRunner.execute_model()` 会设置：

```text
skip_compiled = True
```

并把它作为 `need_eager` 传给 dispatch，因此该步直接走 eager，不 replay graph。

### 5.7 某些 KV connector 要求 PIECEWISE

`VllmConfig.__post_init__` 会检查 KV connector：

```text
kv_transfer_config.is_kv_transfer_instance
且当前 mode 含 full cudagraph
且 connector_cls.requires_piecewise_for_cudagraph(extra_config)
→ cudagraph_mode = CUDAGraphMode.PIECEWISE
```

基类 `KVConnectorBase_V1.requires_piecewise_for_cudagraph()` 的注释说明原因：

```text
逐层异步的 wait_for_layer_load / save_kv_layer 无法被 CUDA graph 捕获，
replay 时会被跳过并造成数据竞争；
PIECEWISE 允许在 graph 片段之间执行 Python 代码，从而保证同步。
```

### 5.8 eager 下 capture sizes 会被清空

`VllmConfig._set_cudagraph_sizes()` 在以下情况走 else 分支：

```text
model_config.enforce_eager
或 compilation_config.cudagraph_mode == CUDAGraphMode.NONE
```

此时清空：

```text
max_cudagraph_capture_size = 0
cudagraph_capture_sizes = []
```

这很重要：

```text
后续 manager 看到空 capture sizes，就不会再生成任何可捕获 descriptor。
```

---

## 6. attention backend 层：backend 能力会自动降级 cudagraph

### 6.1 attention backend 会声明 full cudagraph 支持等级

attention backend 通过 `AttentionCGSupport` 表达自己的 cudagraph 能力，定义在：

```text
vllm/v1/attention/backend.py
```

等级从强到弱：

```text
ALWAYS
UNIFORM_BATCH
UNIFORM_SINGLE_TOKEN_DECODE
NEVER
```

含义：

| 支持等级 | 含义 |
|---|---|
| `ALWAYS` | 支持 mixed prefill-decode 的 full cudagraph |
| `UNIFORM_BATCH` | 只支持所有请求 query length 相同的 batch（可用于 spec decode） |
| `UNIFORM_SINGLE_TOKEN_DECODE` | 只支持 query_len == 1 的 decode |
| `NEVER` | 不支持 full cudagraph |

具体 backend 实现通过 `AttentionMetadataBuilder._cudagraph_support` 声明，读取入口是 `AttentionMetadataBuilder.get_cudagraph_support()`。

### 6.2 支持度取最弱 backend，并据此修正 mode

`GPUModelRunner.initialize_kv_cache()` 中先调用 `init_attn_backend()`，再调用 `get_attn_cg_support()`。

`get_attn_cg_support()` 遍历所有 attention group 的 metadata builder，取支持度最小的一项，返回 `AttentionCGSupportInfo`：

```text
min_cg_support
min_cg_attn_backend
```

然后调用 `CompilationConfig.resolve_cudagraph_mode_and_sizes()` 做最终裁剪。典型规则：

```text
mixed batch FULL 不被支持（support != ALWAYS）：
  NEVER → 直接 ValueError，提示改用 PIECEWISE 并确认 VLLM_COMPILE；
  否则  → splitting_ops_contain_attention() 时降 FULL_AND_PIECEWISE，否则降 FULL_DECODE_ONLY

decode FULL 不被支持（support == NEVER）：
  mode == VLLM_COMPILE 且（attention 已 piecewise 编译或使用 inductor graph partition）
    → PIECEWISE
  否则 → NONE

spec decode（uniform_decode_query_len > 1）且 support < UNIFORM_BATCH：
  splitting_ops_contain_attention() 时 → PIECEWISE
  否则 → NONE
```

也就是说，用户配置的 mode 只是目标值，最终值还要经过 backend 能力裁剪。

### 6.3 piecewise 不可用时再去掉 piecewise

`resolve_cudagraph_mode_and_sizes()` 还接收 `piecewise_capture_available`：

```text
piecewise_capture_available =
    is_breakable_cudagraph_enabled(compilation_config)
    or has_compiled_submodule(model)
```

如果当前 mode 需要 piecewise 捕获但两者都没有：

```text
cudagraph_mode = cudagraph_mode.without_piecewise()
```

即 `PIECEWISE → NONE`、`FULL_AND_PIECEWISE → FULL_DECODE_ONLY`，并打 warning。

经过全部降级后，如果 mode 仍含 full cudagraph 而 backend 是 `NEVER`，直接抛 `ValueError`，不会静默接受一个不可 replay 的配置。

### 6.4 backend 选择阶段还有形态约束

`AttentionBackend.validate_configuration()` 会在选择 backend 时列出不可用理由，其中与 cudagraph 场景相关的包括：

```text
partial multimodal token full attention not supported
per-head quant scales not supported
batch invariance not supported
KV connector not supported
non-causal MLA attention with DCP not supported
DCP not supported / PCP not supported / HiSparse not supported
device-cpu query lens mismatch not supported, this is needed for adaptive verification
```

这些是“该 backend 能否用于这个模型形态”的判断；某个 backend 能用于该形态后，它能不能 full cudagraph 仍由 `AttentionCGSupport` 表达。

### 6.5 DCP 和 spec decode 会改变 metadata 约束

metadata builder 对 speculative decode 和 DCP 有专门入口 `_init_reorder_batch_threshold(reorder_batch_threshold, supports_spec_as_decode, supports_dcp_with_varlen)`：

```text
支持 spec-as-decode 的 backend：
  reorder_batch_threshold 会抬到 max_decode_query_len(vllm_config)。

开启 DCP 且 backend 不支持 varlen DCP：
  reorder_batch_threshold 被钳回 1。
```

`max_decode_query_len()` 的计算是：

```text
1 + num_speculative_tokens + max_num_new_slots_for_drafting
```

这说明：

```text
spec decode / DCP 不是简单扩大 batch size；
它会改变 attention metadata 的合法结构。
```

另外，adaptive verification 场景下，full cudagraph 能否 replay 变长 decode batch 由 `AttentionMetadataBuilder.get_varlen_cudagraph_max_query_len()` 声明，`get_varlen_cudagraph_unsupported_backend()` 会挑出第一个不满足该上限的 backend。

---

## 7. capture size 层：batch shape 不在捕获集合里会 fallback

### 7.1 capture sizes 是 cudagraph 可 replay 的档位

capture 档位在 `VllmConfig._set_cudagraph_sizes()` 中解析，再由 `_split_cudagraph_capture_sizes()` 拆成前后缀两套：

```text
prefill_cudagraph_capture_token_sizes / max_prefill_cudagraph_capture_tokens
decode_cudagraph_capture_request_sizes / max_decode_cudagraph_capture_requests
```

旧字段 `cudagraph_capture_sizes`、`max_cudagraph_capture_size` 仍可用，但文档中已标注 deprecated，解析后会写成“每个已捕获 graph 的 token 数”和“最宽 graph 的 token 数”。

默认生成规则（用户未显式给出时）：

```text
max_cudagraph_capture_size =
    min(max_num_seqs * uniform_decode_query_len * 2, 平台默认 legacy_max_tokens)
再被 max_num_batched_tokens 截断
```

prefill 档位默认是：

```text
[1, 2, 4] + range(8, min(max+1, 256), 8) + range(256, max+1, 16)
必要时补上 max_num_batched_tokens
```

`performance_mode == "interactivity"` 时改成 1 到 32 的连续小档位；spec decode 场景还会把 uniform decode 的 request 数档位换算成 token 数追加进来。

之后 `_split_cudagraph_capture_sizes()` 决定 prefill / decode 两套档位，优先级是：

```text
显式设置 prefill_cudagraph_capture_token_sizes / decode_cudagraph_capture_request_sizes
  → 直接使用（超范围会被丢弃并 warning，超过 cap 则报错）
否则平台提供 split 默认值（get_cudagraph_capture_defaults）
  → get_prefill_cudagraph_capture_grid() / get_decode_cudagraph_capture_grid()
否则退回共享档位
  → prefill = cudagraph_capture_sizes
  → decode = 把共享 token 数按各 query length 向上取整成请求数
```

`vllm/config/compilation.py` 中对应的网格函数是：

```text
prefill_cudagraph_capture_grid()
decode_cudagraph_capture_grid()
varlen_decode_cudagraph_capture_grid()
decode_cudagraph_capture_shapes()
```

### 7.2 运行时 batch 会 pad 到下一个可用 descriptor

`ModelCudaGraphManager._init_candidates()` 会把已捕获的 descriptor 建成“任意 token 数 → 候选列表”的映射：

```text
token keyed graph：对 (prev_size, size] 区间内每个 token 数，都会给出该 graph；
decode graph     ：按 query length 建请求数索引表。
```

`dispatch()` 的匹配条件是 `_is_compatible()`：

```text
uniform_token_count 必须相同或为 None
max_query_len 必须不超过 descriptor 的上限
num_reqs 必须不超过 descriptor 的请求数
desc.num_tokens >= num_tokens
num_active_loras 必须相等
num_ubatches 必须相等
```

因此真实 token 数会 pad 到第一个更大的已捕获 graph。举例：

```text
已捕获 token 数 = [1, 2, 4, 8]
真实 num_tokens = 5
→ 选 num_tokens = 8 的 graph
```

`GPUModelRunner.prepare_inputs()` 里对应：

```text
num_tokens_after_padding = max(num_tokens, batch_desc.num_tokens)
```

### 7.3 没有任何 descriptor 覆盖时返回 NONE

如果本轮 token 数超过所有已捕获 graph，`dispatch()` 在候选列表里找不到兼容项，返回：

```text
BatchExecutionDescriptor(cg_mode=CUDAGraphMode.NONE, ...)
```

原因很简单：

```text
没有对应或更大的 captured graph 可以 replay；
为了正确性只能 eager。
```

另外，`_init_candidates()` 会丢弃超过 `max_num_seqs * max_model_len` 的 prefill 档位并打 warning，因为一个 batch 不可能有那么多 token。

### 7.4 graph 尚未捕获或 mode 为 NONE 时直接 NONE

`dispatch()` 还有几个直接 fallback 条件：

```text
_graphs_captured 为 False（尚未 capture）；
num_tokens == 0；
cudagraph_mode 解析结果为 NONE，_init_candidates 没有生成任何 descriptor。
```

这类 fallback 通常不是输入问题，而是初始化或配置已经决定不用 cudagraph。

### 7.5 capture sizes 的一致性约束

`CompilationConfig.post_init_cudagraph_sizes()` 负责收尾：

```text
compile_sizes 去重，支持字符串 "cudagraph_capture_sizes" 展开；
cudagraph_capture_sizes 升序排序；
若列表非空，最后一个必须等于 max_cudagraph_capture_size。
```

如果用户同时显式给了不一致的 `max_cudagraph_capture_size` 和 `cudagraph_capture_sizes`，`_set_cudagraph_sizes()` 会直接抛 `ValueError`。

---

## 8. 每轮 dispatch：GPUModelRunner 如何选择 FULL / PIECEWISE / NONE

### 8.1 主决策点在 dispatch_cg_and_sync_dp()

`GPUModelRunner.execute_model()` 每轮先做：

```text
1. 从 SchedulerOutput 取 num_reqs / num_toks / max_query_len；
2. gather_batch_req_state() 得到 batch_req_state 与 uniform_tok_count；
3. 统计本轮 active LoRA 数；
4. encoder-decoder 有 encoder input 时设置 skip_compiled；
5. 调 dispatch_cg_and_sync_dp()，内部走 CudaGraphManager.dispatch() 和 DP 同步；
6. 得到 BatchExecutionDescriptor（含 cg_mode）与 DPSyncState。
```

对应主线：

```text
execute_model()
  → gather_batch_req_state()
  → dispatch_cg_and_sync_dp()
  → prepare_inputs()
  → prepare_attn()
  → run_fullgraph() / run_pw_graph() / model(**model_inputs)
```

### 8.2 uniform decode 是 FULL 的重要前提

`gather_batch_req_state()` 会返回 `uniform_tok_count`，并在 `BatchReqState` 里给出 `decode_graph_eligible`。

uniform decode 的直觉含义是：

```text
所有请求本轮执行相同数量的 query token，且该长度等于 decode_query_len。
```

普通 decode 时通常是：

```text
decode_query_len = 1
```

speculative decode 验证步是：

```text
decode_query_len = 1 + num_speculative_tokens（再加 drafting 额外 slot）
```

如果 batch 里混了 prefill 和 decode，或者不同请求 query length 不一致，就不会被判定为 uniform decode。

### 8.3 profile / dummy run 强制 eager

`dispatch_cg_and_sync_dp()` 的 `need_eager` 参数为真时，直接构造：

```text
BatchExecutionDescriptor(cg_mode=CUDAGraphMode.NONE, ...)
```

`execute_model()` 传入的条件是：

```text
need_eager = is_profile or skip_compiled
```

也就是说：

```text
初始 memory profiling / dummy run 不走 graph；
需要跳过 compiled path 的步骤也不走 graph。
```

### 8.4 encoder output 存在时会跳过 compiled path

encoder-decoder 当前步如果带 `scheduled_encoder_inputs`，会设置 `skip_compiled=True`，并通过 forward context 的 `skip_compiled` 字段传给编译 wrapper，本轮直接 eager。

原因是 encoder output / cross attention metadata 形态动态：

```text
不同请求 encoder length 不同；
encoder output tensor 可能每轮变化；
cross attention 的 max_seqlen_k / metadata 也会变化。
```

### 8.5 PIECEWISE 需要编译子模块或 breakable cudagraph

`ModelCudaGraphManager.capture()` 在开始 capture 前检查：

```text
cudagraph_mode.has_piecewise_cudagraphs()
且既没有 use_breakable_cg，也没有 has_compiled_submodule(model)
→ RuntimeError
```

报错信息会提示：

```text
Set VLLM_USE_BREAKABLE_CUDAGRAPH=1 or cudagraph_mode=NONE/FULL.
```

正常流程下，`resolve_cudagraph_mode_and_sizes()` 已先用 `piecewise_capture_available` 把不可用的 piecewise 去掉，所以这个断言主要用于兜底配置绕过。

### 8.6 execute_model 显式分流 FULL / PIECEWISE / NONE

`execute_model()` 中真正的分流是：

```text
FULL      → cudagraph_manager.run_fullgraph(batch_desc)
PIECEWISE → cudagraph_manager.run_pw_graph(model, model_inputs)
NONE      → model(**model_inputs)
```

其中 `run_pw_graph()` 内部再分流：

```text
use_breakable_cg 为真 → breakable_cg_runner(**model_inputs)
否则                  → model(**model_inputs)，由编译子图的 CUDAGraphWrapper 处理
```

也就是说代码把 fallback 表达得很直接：

```text
没有 graph，就直接调用普通 model forward。
```

---

## 9. BatchExecutionDescriptor：为什么 key miss 会 fallback

### 9.1 descriptor 是 cudagraph dispatch 的 key

cudagraph 不是只按 `num_tokens` 查表，还会考虑 batch 语义。`BatchExecutionDescriptor` 的字段是：

```text
cg_mode
num_tokens
num_reqs（None 表示不需要 request padding，用于 PIECEWISE）
uniform_token_count
max_query_len
num_active_loras
num_ubatches
```

含义：

```text
同样 num_tokens，如果 request 数不同，attention metadata 可能不同；
同样 batch size，如果 LoRA active 数不同，LoRA kernel / mapping 可能不同；
同样 token 数，如果 uniform decode 和 mixed batch 不同，attention routine 可能不同；
DBO 切成 N 个 microbatch 的 graph 只能服务同样切成 N 份的 batch。
```

### 9.2 dispatch 优先级

`CudaGraphManager.dispatch()` 的查找顺序是：

```text
1. 先把实际 active LoRA 数映射到已捕获的 LoRA case；
2. 若本轮是 uniform decode：
     按 (uniform_token_count, effective_loras, num_ubatches) 取 decode 表，
     用 cdiv(num_tokens, uniform_token_count) 直接定位请求数档位，
     该 descriptor 排在候选首位；
3. 再取 (num_tokens, effective_loras) 对应的 token keyed 候选；
4. 逐个用 _is_compatible() 校验，命中即返回；
5. 全不命中返回 NONE descriptor。
```

这也是 fallback 的核心：

```text
不是配置里有 FULL 就一定 FULL；
必须本轮 descriptor 命中已捕获的 graph。
```

### 9.3 padding 后的 descriptor 必须和 capture descriptor 一致

如果真实 batch 被 pad 到某个 capture size，那么：

```text
input_ids / positions / slot_mapping / attention metadata
```

都要按 padded shape 构造；`prepare_inputs()` 与 `prepare_attn()` 都使用 `num_tokens_after_padding` / `num_reqs_after_padding`。

否则会出现：

```text
graph replay 期待 shape = 8；
实际 metadata 只有 shape = 5；
```

这会破坏 replay 安全性。

---

## 10. attention metadata：为什么它是 fallback 的高发点

### 10.1 CUDA Graph capture 不只要求输入 tensor shape 固定

对 attention 来说，下面这些也要稳定：

```text
query_start_loc
query_start_loc_cpu
seq_lens
block_table_tensor
slot_mapping
max_query_len
max_seq_len
num_reqs
positions
encoder_seq_lens
dcp_local_seq_lens
backend metadata object / wrapper / plan
```

这些字段由 model state 的 `prepare_attn()` 构造，并交给具体 `AttentionMetadataBuilder`。

### 10.2 padding token 不能污染 KV cache

full cudagraph 下，padding token 也会进入固定 shape 的 graph。为了正确性：

```text
padding 区间 slot_mapping 填 PAD_SLOT_ID（-1）；
padding 行的 block table 指向 dummy block；
padding token 的 logits / sampling 位置不能被当成真实输出。
```

代码里对应：

```text
BlockTables.compute_slot_mappings(..., num_tokens_padded=...)
    超出真实 num_tokens 的部分由 kernel 填 PAD_SLOT_ID
InputBuffers.is_padding
    capture 与 dummy run 时填 True，随 forward context 传下去
```

否则 replay 时可能把 padding token 写进真实 KV cache。

### 10.3 max_query_len 会决定 attention routine

`max_query_len` 直接影响 attention 走 decode、spec decode 还是 prefill/mixed path。

```text
普通 decode：max_query_len = 1
spec decode：max_query_len = 1 + num_speculative_tokens 再加 drafting slot
prefill / mixed：max_query_len = 本轮最长 query chunk
```

`prepare_inputs_to_capture()` 里对 mixed FULL graph 有专门处理：

```text
full_cudagraph 且 max_query_len 为 None → max_query_len = num_tokens
```

因为 mixed graph 可能 replay 一个横跨整个 batch 的单条 prefill，即使 dummy batch 是“每个请求一个 token”。

如果 capture 时是 decode，replay 时变成 mixed prefill，就不能复用同一个 full graph。

### 10.4 FULL 与 PIECEWISE 的 metadata 构造不同

`prepare_inputs_to_capture()` 对两种 graph 走不同路径：

```text
FULL      → for_capture=True，要求 attention 与 attention-like op 都产出可捕获 metadata
PIECEWISE → for_capture=False，断点处的 attention 在 capture 时 eager 执行
```

原因是部分 backend（例如 linear attention）无法为 prefill 生成可捕获 metadata；设成 `for_capture=False` 可以让它们正常 eager 执行，而 cudagraph-unsafe op 本来就在 graph 外。

`AttentionMetadataBuilder.build_for_cudagraph_capture()` 是可选的专用入口，默认实现就是调用普通 `build(common_prefix_len=0, ...)`：

```text
capture 阶段 metadata 不是普通 metadata 的无脑复用；
backend 需要时可以显式声明自己怎么构造可 replay 的 metadata。
```

### 10.5 PIECEWISE 的 key 走 ForwardContext

FULL 模式直接调用 `run_fullgraph(batch_desc)`，不经过 wrapper 查表。PIECEWISE 模式则由 `execute_model()` 写入 forward context：

```text
set_forward_context(..., cudagraph_runtime_mode=PIECEWISE,
                    batch_descriptor=BatchDescriptor(num_tokens, num_active_loras))
```

编译子图的 `CUDAGraphWrapper` 或 `BreakableCUDAGraphWrapper` 以这个 `BatchDescriptor` 为 key 做 capture / replay；key 不存在时会 lazy capture。因此在 PIECEWISE 路径上，`BatchDescriptor` 的字段变化会直接决定是否新建一张 graph。

---

## 11. LoRA：active adapter 数动态会影响 graph key

### 11.1 LoRA 会进入 cudagraph key

LoRA 的运行时状态会作为 descriptor 字段参与 dispatch：

```text
num_active_loras
```

`execute_model()` 通过 `get_num_active_loras_for_dispatch()` 得到本轮 active 数，再传给 `dispatch_cg_and_sync_dp()`。

需要注意它对“混合 batch”的处理：

```text
有 LoRA 请求同时也有无 LoRA 请求时，会把无 LoRA 请求也算作一个额外 active LoRA；
原因是 LoRA kernel 会把它们当作一路 adapter 处理。
dummy run 且启用 LoRA 时直接返回 max_loras + 1。
```

原因是：

```text
不同 active LoRA 数可能对应不同 LoRA mapping、不同 kernel 参数、不同权重选择路径。
```

### 11.2 cudagraph_specialize_lora 决定是否按 active count 细分 graph

配置项：

```text
CompilationConfig.cudagraph_specialize_lora（默认 True）
```

语义是：

```text
True ：为 2 的幂次个 active LoRA（到 max_loras 为止）外加 max_loras+1 各捕获一套 graph；
False：只捕获 [0, max_loras+1] 两套，LoRA 版 graph 复用到所有情况。
```

`enable_lora` 为 False 时该配置无效。capture case 列表由 `get_lora_capture_cases()` 生成（LoRA 关闭时返回 `[0]`），再传给 `ModelCudaGraphManager(..., lora_capture_cases=...)`。

### 11.3 运行时 active LoRA 不一定精确命中

`CudaGraphManager._build_lora_dispatch_map()` 会预计算：

```text
实际 active LoRA 数 → 最小的、能服务它的已捕获 case
```

`_resolve_effective_loras()` 再据此映射：

```text
num_active_loras <= 0 或没有已捕获 LoRA case → 原样返回
否则 → 查表；超过最大 case 时钳到最大 case
```

可以总结为：

```text
LoRA 不是任意 active-count 都精确 capture；
运行时会复用或钳制到最近的已捕获 case；
descriptor 里 num_active_loras 必须与 graph 完全相等才会命中。
```

---

## 12. multimodal / encoder cudagraph：视觉输入动态会触发 fallback

### 12.1 多模态 encoder 有单独的 cudagraph 配置

相关配置项在 `CompilationConfig` 中：

```text
compile_mm_encoder
cudagraph_mm_encoder
encoder_cudagraph_token_budgets
encoder_cudagraph_max_token_budget
encoder_cudagraph_max_vision_items_per_batch
encoder_cudagraph_max_frames_per_batch
```

原因是 multimodal encoder 和 decoder forward 的动态性不同：

```text
图像数量动态；
每张图 token 数动态；
视频 frame 数动态；
encoder 输出 shape 动态；
不同 processor / model 的视觉分支不同。
```

所以它不能简单套用 decoder 的 capture sizes，而是按 token budget 单独建档。

### 12.2 encoder graph 有 token budget 与 item 上限

`EncoderCudaGraphManager` 负责 encoder graph 的 capture / replay：

```text
capture()：按 path 与 token budget 从大到小捕获；
_execute_local()：每个 path 只用一次 replay，取能装下整个 batch 的最小 budget。
```

如果某个 path 的 batch 超过已捕获 budget，或者 item 数超过 `max_batch_size`：

```text
该 path 的 budget 为 None → 直接 encoder_eager_forward(...)
```

含义：

```text
当前 multimodal 输入超过已捕获 token budget；
或者 vision items / frames 不满足预算；
则不 replay encoder graph，直接普通执行 encoder。
```

### 12.3 多 path encoder 可以整体 eager

`_execute_local()` 会计算：

```text
all_eager = 所有有 token 的 path budget 都为 None
eager_fast_path = all_eager and config.eager_fallback_fast_path
```

触发 `eager_fast_path` 时不再做 item 排序与切片，直接整批 eager forward。

这类 fallback 是为了避免：

```text
一部分 encoder 子路径 replay graph，另一部分 shape 不匹配。
```

需要注意：`EncoderCudaGraphManager` 目前对“多 path + capture axes”的组合会直接 `NotImplementedError`，这属于配置限制而非运行时 fallback。

### 12.4 encoder graph 的开启条件

`GPUModelRunner.needs_cudagraph_capture()` 与 `capture_model()` 里：

```text
capture_encoder = model_state.supports_mm_inputs and encoder_runner.has_cudagraph()
```

`has_cudagraph()` 为真等价于存在 `EncoderCudaGraphManager`，也就是启用了 `cudagraph_mm_encoder`。

encoder 与 decoder 都不需要 capture 时，`capture_model()` 会打 warning 并直接返回 0：

```text
Skipping encoder and decoder CUDA graph capture...
```

---

## 13. speculative decode：query length 和 capture 档位都会变

### 13.1 spec decode 的 uniform query length 不是 1

普通 decode：

```text
decode_query_len = 1
```

spec decode：

```text
decode_query_len = 1 + num_speculative_tokens（再加 drafting 额外 slot）
```

这会影响：

```text
num_tokens 如何换算成 num_reqs；
哪些 capture 档位是合法的；
full decode graph 的 descriptor 如何生成。
```

### 13.2 decode graph 按“请求数 × query length”捕获

`ModelCudaGraphManager._init_candidates()` 中，uniform decode graph 来自：

```text
decode_cudagraph_capture_shapes(
    decode_sizes,
    decode_max_reqs,
    decode_cudagraph_capture_max_tokens(compilation_config),
)
```

它的含义是：

```text
对每个 query length q，取不超过该 q 能映射到的最大请求数、
且不超过 token 预算的请求数档位 n，捕获 n 个请求（n * q 个 token）的 graph。
```

由于 batch 会 pad 到第一个装得下的 graph，超过上限的第一个档位会被钳到上限，更大的档位不可达——这一点在函数 docstring 里写明。

adaptive verification（变长验证）走另一条路：`varlen_decode=True` 时改用 `get_varlen_decode_cudagraph_token_sizes()` 生成按 token 计数的 decode graph，可以 replay 每个请求 1 到 `decode_query_len` 个 token 的混合 batch。

### 13.3 backend 不支持 spec batch 时会自动降级

`resolve_cudagraph_mode_and_sizes()` 中：

```text
cudagraph_mode.decode_mode() == FULL
且 uniform_decode_query_len > 1
且 min_cg_support < AttentionCGSupport.UNIFORM_BATCH
→ splitting_ops_contain_attention() 时 PIECEWISE，否则 NONE
```

### 13.4 full-CG spec decode 仍有特殊 metadata 路径

`CommonAttentionMetadata.unpadded()` 上方的注释仍保留：

```text
TODO(lucas): remove once we have FULL-CG spec-decode support
```

同时 `_is_compatible()` 对 `max_query_len` 有显式约束：descriptor 的 `max_query_len` 为 None 时不会匹配任何声明了 query 长度上界的 batch；varlen decode graph 则要求 `max_query_len` 不超过捕获时的 `decode_query_len`。

这说明：

```text
spec decode 对 full cudagraph 仍然是高复杂度场景；
不是所有 backend / batch 形态都能无条件 replay。
```

---

## 14. quantization：大多不改变语义，但可能限制 graph

### 14.1 量化通常不改变 forward 语义

量化主要改变：

```text
权重存储格式；
scale / zero point；
packing；
GEMM kernel；
attention quant kernel。
```

它不必然导致 cudagraph fallback。

### 14.2 per-head quant scales 会影响 backend 可用性

`AttentionBackend.validate_configuration()` 会在 backend 不支持时给出：

```text
per-head quant scales not supported
```

也就是说，这类形态首先会影响 backend 选择；选定 backend 后能否 full cudagraph 仍取决于它的 `AttentionCGSupport`。

### 14.3 fuse_attn_quant 和 piecewise cudagraph 互斥

`CompilationConfig.set_splitting_ops_for_v1()` 里，当：

```text
pass_config.fuse_attn_quant 为真
且 use_inductor_graph_partition 为假
```

会走 `set_splitting_ops_for_attn_fusion()`：

```text
splitting_ops 若为 None → 置为 []，且含 piecewise cudagraph 的 mode 改成 FULL，并打 warning
并断言 attention op 不在 splitting_ops 中
```

可以理解为：

```text
某些 fused quant attention 路径不能安全地被切成 piecewise graph；
要么走 full，要么被 backend 能力进一步降级。
```

---

## 15. pooling：输出形态动态，FULL 会被禁用

pooling model 在配置层会禁用 full cudagraph（`VllmConfig.__post_init__`）：

```text
FULL / FULL_AND_PIECEWISE → PIECEWISE
```

`PoolingRunner` 本身还有任务白名单，不支持的 task 在初始化时直接报错：

```text
embed / classify / token_embed / token_classify / embed&token_classify / plugin
```

原因是 pooling 和生成式 decode 的输出不同：

```text
生成式 decode：通常只需要最后若干 logits；
pooling：需要根据 pooling method 从序列中抽取或聚合 embedding；
不同请求 pooling 位置和输出 shape 更动态。
```

所以策略是：

```text
不要 FULL；
能 PIECEWISE 就 PIECEWISE；
否则 eager。
```

---

## 16. parallelism：DP / TP / SP / DCP / DeepEP 都会影响 fallback

### 16.1 DP 下所有 rank 的 cudagraph mode 需要统一

DP 场景下，不同 DP rank 本轮 batch shape 可能不同。`sync_cudagraph_and_dp_padding()` 用一个长度为 7 的 CPU tensor 做 all-reduce，同步：

```text
num_tokens
cg_mode
uniform_token_count
max_query_len
allow_ubatching
num_reqs
allow_skip_drafts
```

同步后的 mode 取更保守的一侧：

```text
synced_cg_mode = CUDAGraphMode(min(cg_mode_across_dp))
```

只要有一个 rank 投票 eager，全体就按 eager 处理，并把 `DPSyncState.eager` 置为 True，后续同一 batch 的 dispatch 直接复用该决定（`reuse_eager`）。

直觉是：

```text
只要一个 rank 不能 graph，全体都可能要降级。
```

### 16.2 DP 下 token 数也会对齐 padding

同步时 token 数取各 rank 最大值：

```text
synced token padding = max(num_tokens_across_dp)
```

确定 descriptor 后还会回写：

```text
num_tokens_across_dp = synced_desc.num_tokens
```

原因是：

```text
跨 rank collective 要求参与方 shape 一致；
cudagraph replay 也要求每个 rank 的 launch 形态稳定。
```

另外，`should_skip_dp_coordination()` 为真时不做 collective，只用本 rank 的列填充，属于单 rank 调试/特殊场景。

### 16.3 ubatching（DBO）只支持 FULL

`CudaGraphManager._maybe_ubatch_twin()` 只会为 FULL descriptor 生成“切成 N 个 microbatch”的孪生 descriptor，并要求：

```text
num_tokens 能被 num_reqs 整除
num_tokens 不小于 microbatch 数
通过 check_ubatch_thresholds()
```

DP 侧只有在所有 rank 都允许 ubatching 时才启用，并对齐到 `num_tokens` 的最大值。

在单 rank 且 `dbo_schedule == "all-reduce-overlap"` 时，`dispatch_cg_and_sync_dp()` 会把切分后的 batch 直接置为 NONE（split step 走 eager）。

### 16.4 DeepEP high-throughput + DP 会禁用 CUDA Graphs

`CompilationConfig.set_splitting_ops_for_v1()` 中：

```text
all2all_backend == "deepep_high_throughput"
且 data_parallel_size > 1
且 cudagraph_mode != NONE
→ cudagraph_mode = NONE
```

日志会说明原因：

```text
DeepEP high-throughput kernels 面向 prefill 优化，与 CUDA Graphs 不兼容；
需要 decode graph 时可换 deepep_low_latency / nixl_ep / allgather_reducescatter。
```

### 16.5 DCP 有独立的并行合法性约束

DCP 配置约束在 `ParallelConfig` 的校验里：

```text
pcp == 1 时：tensor_parallel_size 必须能被 decode_context_parallel_size 整除；
pcp != 1 时：dcp 必须是 1、pcp 或 tp * pcp 之一。
```

DCP 会改变每个 rank 的 context shard 和 attention metadata，因此也会影响 cudagraph 能力判断；full graph 下 `prepare_inputs_to_capture()` 还会用 `set_dcp_capture_context()` 把 DCP context 一起捕获，避免 host 侧跳过 DCP context attention 的行为被固化进 graph。

### 16.6 MoE sequence parallel 是特殊优化，不等同普通 SP 入参

`ParallelConfig.use_sequence_parallel_moe` 是一个属性而非独立维度：当 all2all backend 属于受支持集合、开启 expert parallel、且 TP>1、DP>1 时为真。

```text
allgather_reducescatter / deepep_high_throughput / deepep_low_latency / deepep_v2 /
flashinfer_nvlink_one_sided / passthrough / mori_* / nixl_ep / mooncake_ep
```

它的作用是避免 attention 输出在 TP 组内复制后再送进 expert 造成的重复计算与通信。

它会影响：

```text
expert 输入是否 replicated；
all2all 前后的 token layout；
piecewise graph 是否能稳定分割。
```

---

## 17. debug / profile / instrumentation：调试路径会禁用或绕开 graph

### 17.1 profile / dummy run 走 eager

如 8.3 所述，`execute_model()` 在 `is_profile=True` 时把 `need_eager=True` 传给 dispatch，本轮直接构造 NONE descriptor。

`capture_model()` 之前还有专门的显存预估路径 `GPUModelRunner.profile_cudagraph_memory()`（内部函数 `profile_cudagraph_memory(runner)`）：

```text
用最小 KV cache 跑一遍 capture，FULL 只采样最大的若干个 graph，再按每图成本外推；
结束后丢弃所有 profiling graph。
```

这条路径的意义是给 `Worker.determine_available_memory()` 预留 graph capture 的显存，本身不是运行时路径。

### 17.2 layerwise NVTX tracing 已废弃

`ObservabilityConfig.enable_layerwise_nvtx_tracing` 现在的含义是：

```text
Deprecated：per-layer tracing 只由已删除的 Model Runner V1 实现；
现在只在调用 compiled model 前后加 NVTX range marker；
与 CUDA graphs 同时开启时无效。
```

对应实现在 `TorchCompileWithNoGuardsWrapper._call_with_optional_nvtx_range()`。

所以调试时不能指望它在 graph replay 路径里给出逐层信息。

### 17.3 compiled forward 中修改 buffer 会直接报错

`TorchCompileWithNoGuardsWrapper.bytecode_hook()` 在检测到 Dynamo 生成了对 `<module>._buffers.update` 的调用，且：

```text
compilation_config.cudagraph_mode != CUDAGraphMode.NONE
```

会反编译并抛出 `RuntimeError`，提示不能在使用 cudagraph 时于 forward 内修改 module buffer。

原因是：

```text
CUDA Graph replay 假设捕获的内存地址和状态使用方式稳定；
forward 内修改 module buffer 会让 capture/replay 的状态语义变得危险。
```

这类问题通常不是 fallback，而是明确报错提醒模型实现不满足 graph 假设。

---

## 18. fallback 场景总表

| 场景 | 触发条件 | fallback 行为 | 关键位置 |
|---|---|---|---|
| 显式 eager | `enforce_eager=True` | 禁用 compile/cudagraph，清空 capture sizes | `VllmConfig.__post_init__` / `_set_cudagraph_sizes` |
| torch compile 被禁用 | `TORCH_COMPILE_DISABLE=1` | mode 置 NONE，piecewise 依赖被去掉 | `VllmConfig.__post_init__` / `_normalize_piecewise_cudagraph_mode` |
| compile mode 不支持 piecewise | `mode != VLLM_COMPILE` 且未开 breakable | 依赖 piecewise 的 mode 去掉 piecewise | `VllmConfig._normalize_piecewise_cudagraph_mode` |
| pooling model | `pooler_config` 非空 | `FULL* → PIECEWISE` | `VllmConfig.__post_init__` |
| encoder-decoder | `is_encoder_decoder` | 限制为 `NONE/FULL_DECODE_ONLY`，带 encoder input 时 eager | `VllmConfig.__post_init__` / `execute_model` |
| KV connector | `requires_piecewise_for_cudagraph()` | `FULL* → PIECEWISE` | `VllmConfig.__post_init__` |
| attention backend 不支持 full | `AttentionCGSupport` 限制 | `FULL* → FULL_DECODE_ONLY / PIECEWISE / NONE`，NEVER 时报错 | `resolve_cudagraph_mode_and_sizes` |
| piecewise 不可用 | 无编译子模块且未开 breakable | `PIECEWISE → NONE`，`FULL_AND_PIECEWISE → FULL_DECODE_ONLY` | `resolve_cudagraph_mode_and_sizes` |
| 超出 capture 覆盖 | 无 descriptor 覆盖本轮 token 数 | `NONE` | `CudaGraphManager.dispatch` |
| descriptor key miss | 请求数 / uniform / LoRA / microbatch 不匹配 | `NONE` | `CudaGraphManager._is_compatible` |
| profile / dummy run | `is_profile=True` | `NONE` | `dispatch_cg_and_sync_dp` |
| encoder input | 本轮有 `scheduled_encoder_inputs` | `skip_compiled`，eager | `GPUModelRunner.execute_model` |
| LoRA active count 动态 | case 未精确捕获 | 映射到已捕获 case 或钳到最大 case | `_resolve_effective_loras` |
| multimodal encoder budget miss | 找不到合适 encoder budget | encoder eagerly forward | `EncoderCudaGraphManager._execute_local` |
| spec decode | query len > 1 且 backend 不足 | `PIECEWISE` 或 `NONE` | `resolve_cudagraph_mode_and_sizes` |
| per-head quant scales | backend 不支持 | backend 选择阶段被拒 | `AttentionBackend.validate_configuration` |
| DeepEP + DP | high-throughput backend + DP>1 | 禁用 CUDA graphs | `CompilationConfig.set_splitting_ops_for_v1` |
| DP rank 不一致 | 任一 rank 投票 eager | 全体取更保守 mode | `sync_cudagraph_and_dp_padding` |
| buffer mutation | compiled forward 修改 module buffer | 抛 `RuntimeError` | `TorchCompileWithNoGuardsWrapper.bytecode_hook` |

---

## 19. fallback 后如何保证正确性

fallback 的核心目标不是快，而是：

```text
输出语义一致；
KV cache 写入一致；
attention metadata 正确；
logits / sampler 不受影响；
collective 顺序不死锁；
不因为 graph miss 中断请求。
```

### 19.1 shape 不匹配时 eager 重新按真实 shape 执行

如果没有 graph，普通 forward 会按本轮真实输入执行：

```text
num_tokens_after_padding = max(真实 num_tokens, descriptor.num_tokens)
```

NONE descriptor 的 `num_tokens` 就是真实 token 数，因此不会强行套用更大的 capture shape。

### 19.2 padding token 会被显式隔离

如果为了复用 graph 做了 padding：

```text
padding token 不应该写 KV cache；
padding 行不应该读真实 block；
padding logits 不应该参与采样。
```

因此相关字段会使用：

```text
slot_mapping 的 padding 区 = PAD_SLOT_ID（-1）
block_table 的 dummy 行指向 dummy block
is_padding 标记随 forward context 传入，供 MoE 等模块跳过 padding 行
```

### 19.3 DP 先统一 mode，避免 rank 间分叉

DP 下如果各 rank mode 不一致，可能导致 collective 顺序不同。所以会先同步：

```text
每个 rank 本轮能用什么 cudagraph mode；
本轮需要 pad 到多少 token。
```

再执行 forward；后续同一 batch 的 dispatch 直接复用 `DPSyncState`。

### 19.4 cudagraph 是透明优化，不改变 sampler 语义

不管 forward 是：

```text
FULL replay
PIECEWISE replay
eager
```

最终都要产生相同语义的：

```text
hidden_states
logits
sampling metadata
ModelRunnerOutput
```

采样阶段不应该知道“前面是不是 graph replay”。

---

## 20. 常见疑问

### 20.1 batch size 没命中 capture size，一定 eager 吗？

不一定。

如果真实 token 数小于等于某个已捕获 graph 的 token 数，通常会：

```text
pad 到第一个装得下的 descriptor
```

然后 replay 对应 graph。

只有当：

```text
超过所有已捕获 graph；
或 padded 后的 descriptor 在请求数 / uniform / LoRA / microbatch 上不兼容；
或 runtime feature 禁用了 graph；
```

才会 fallback 到 `NONE`。

### 20.2 prefill 为什么比 decode 更容易 fallback？

因为 prefill 的动态性更强：

```text
每个请求 query length 不同；
max_query_len 更大且变化；
block_table / seq_lens / query_start_loc 更动态；
可能混合 decode request；
attention kernel 可能走不同 routine。
```

普通 decode 更容易满足：

```text
每个 request 相同 query length；
shape 小且稳定；
metadata 结构相似。
```

### 20.3 FULL 不可用时，为什么 PIECEWISE 可能还可用？

因为 FULL 要 capture 整个 model forward。

PIECEWISE 只 capture 局部 compile 子图（或 breakable 断点间区段）：

```text
动态 attention metadata、Python 控制流、部分 preprocessing
可以留在 graph 外。
```

所以它的适用范围更广，但收益也通常比 full graph 小。

### 20.4 fallback 会影响输出吗？

理论上不应该。

fallback 只改变执行路径：

```text
replay captured graph
vs
调用普通 forward
```

不改变模型数学语义。

如果 fallback 后输出不一致，通常说明：

```text
padding mask；
KV cache slot_mapping；
attention metadata；
LoRA mapping；
DP rank 对齐；
```

某处存在 bug。

### 20.5 cudagraph fallback 是错误吗？

不是。

正常 serving 中会频繁出现：

```text
大 prefill eager；
小 decode cudagraph；
某些 multimodal encoder eager；
某些 batch PIECEWISE；
某些 batch FULL。
```

这是预期的混合执行模式。

---

## 21. 最终可以记成一张图

```text
配置层：
  enforce_eager / env / compile mode / breakable / model type / kv connector
    → 修正 cudagraph_mode

初始化层：
  attention backend 支持度（AttentionCGSupport）
    → resolve_cudagraph_mode_and_sizes() 再裁剪一次
  capture sizes / LoRA cases / prefill vs decode descriptor
    → ModelCudaGraphManager 生成可捕获 descriptor 集合

运行时：
  num_tokens / num_reqs / uniform decode / LoRA / encoder input / profile / DP 对齐
    → dispatch 命中 descriptor 或返回 NONE

执行层：
  FULL      → run_fullgraph() replay
  PIECEWISE → run_pw_graph()（编译子图或 breakable）
  NONE      → eager model forward
```

一句话总结：

```text
vLLM 的 cudagraph fallback 本质是“先按配置和 backend 能力确定可用优化上限，再按每轮 descriptor 尝试命中 graph；命中就 replay，没命中就 eager，始终以 correctness 为底线”。
```
