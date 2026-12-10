# 06. Attention / MLP / Norm blocks 如何在模型中复用？

源码位置：

- `vllm/model_executor/layers/attention/attention.py`
- `vllm/model_executor/layers/linear.py`
- `vllm/model_executor/layers/layernorm.py`
- `vllm/model_executor/layers/activation.py`
- `vllm/model_executor/layers/rotary_embedding/__init__.py`
- `vllm/model_executor/layers/vocab_parallel_embedding.py`
- `vllm/model_executor/models/llama.py`
- `vllm/model_executor/models/gemma2.py`
- `vllm/model_executor/models/deepseek_v2.py`

本问题关注：vLLM 里不同模型文件为什么看起来都在重复写 `Attention / MLP / DecoderLayer`，但底层并没有重复实现矩阵并行、量化、KV cache、RoPE、RMSNorm、激活函数等算子；这些基础 blocks 分别封装在哪些 layer 组件里；标准 decoder block 的执行顺序是什么；Llama / Gemma / DeepSeek 这类模型如何在同一套底座上组合出不同架构。

---

## 1. 一句话回答

vLLM 的模型实现通常只负责“拼装架构”，真正可复用的执行能力放在 `model_executor/layers` 下面：

```text
Attention block：
  QKVParallelLinear / rotary_emb / Attention / RowParallelLinear

MLP block：
  MergedColumnParallelLinear / activation / RowParallelLinear

Norm block：
  RMSNorm / GemmaRMSNorm / LayerNorm / RMSNormGated，以及 fused add + norm

Position block：
  get_rope() 根据 rope_parameters 选择 RoPE / YaRN / M-RoPE / XD-RoPE 等实现
```

以 Llama 为例，一个 decoder layer 可以压缩成：

```text
hidden_states
  → input_layernorm
  → self_attn(qkv_proj → rope → Attention → o_proj)
  → post_attention_layernorm
  → mlp(gate_up_proj → activation → down_proj)
  → hidden_states, residual
```

模型之间的差异主要体现在：

```text
用哪种 norm；
用哪种 activation；
attention 是否 sliding window / MLA / cross attention；
MLP 是 dense 还是 MoE；
RoPE 参数和位置编码变体；
residual / norm 的排列方式。
```

底层的 tensor parallel、量化权重加载、KV cache 写入、attention backend 选择、CUDA custom op 等逻辑则尽量复用同一批 layer 组件。

---

## 2. 先看标准 Llama block 如何拼出来

Llama 是最典型的“标准 decoder-only block”例子（`Mistral` 直接继承并替换了 attention / decoder layer 子类）。

对应：`vllm/model_executor/models/llama.py`

### 2.1 LlamaMLP

Llama MLP 不是写三个普通 `nn.Linear`，而是复用 vLLM 的并行 linear：

```python
self.gate_up_proj = MergedColumnParallelLinear(...)
self.down_proj = RowParallelLinear(...)
self.act_fn = SiluAndMul()
```

对应：`LlamaMLP.__init__()`

forward 很短：

```python
def forward(self, x):
    x, _ = self.gate_up_proj(x)
    x = maybe_fused_act_quant(self.act_fn, x, self.down_proj)
    x, _ = self.down_proj(x)
    return x
```

对应：`LlamaMLP.forward()`

这说明：

```text
gate_proj + up_proj 被融合成一个 column-parallel 投影；
SwiGLU 的 silu(gate) * up 由 SiluAndMul 处理；
down_proj 使用 row-parallel，并在需要时做 TP all-reduce；
maybe_fused_act_quant 允许把激活与下游量化融合。
```

### 2.2 LlamaAttention

Llama attention 也是“组合式”：

```python
self.qkv_proj = QKVParallelLinear(...)
self.o_proj = RowParallelLinear(...)
self.rotary_emb = get_rope(...)
self.attn = Attention(...)   # attn_type == ENCODER_ONLY 时用 EncoderOnlyAttention
```

对应：`LlamaAttention.__init__()` / `_init_rotary_emb()`

forward 链路是：

```python
qkv, _ = self.qkv_proj(hidden_states)
q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
q, k = self.rotary_emb(positions, q, k)
attn_output = self.attn(q, k, v)
output, _ = self.o_proj(attn_output)
```

对应：`LlamaAttention.forward()`

也就是说：

```text
模型文件决定 q/k/v 怎么投影、RoPE 怎么套、输出怎么投影；
真正的 paged attention / KV cache / backend kernel 在 Attention layer 内部完成。
```

### 2.3 LlamaDecoderLayer

标准 decoder layer 的组合：

```python
self.self_attn = attn_layer_type(...)
self.mlp = LlamaMLP(...)
self.input_layernorm = RMSNorm(...)
self.post_attention_layernorm = RMSNorm(...)
```

对应：`LlamaDecoderLayer.__init__()`

forward 中 residual 和 norm 的组织方式是：

```text
第一次进入 layer：
  residual = hidden_states
  hidden_states = input_layernorm(hidden_states)

后续 layer：
  hidden_states, residual = input_layernorm(hidden_states, residual)

attention 后：
  hidden_states, residual = post_attention_layernorm(hidden_states, residual)
  hidden_states = mlp(hidden_states)
```

对应：`LlamaDecoderLayer.forward()`

这里的重点是：

```text
RMSNorm.forward(x, residual) 不是普通 norm；
它可以走 fused_add_rms_norm，把 residual add 和 norm 融合在一起。
```

---

## 3. Attention block 复用了哪些底层能力

Attention block 可以拆成五层：

```text
hidden_states
  → qkv projection
  → q/k/v split
  → position embedding
  → Attention layer
  → output projection
```

### 3.1 QKVParallelLinear：q/k/v 的融合投影和 TP 切分

对应：`QKVParallelLinear`，`vllm/model_executor/layers/linear.py`

`QKVParallelLinear` 继承 `StackedColumnParallelLinear`，作用是把 attention 的 Q、K、V 三个投影合并成一个 column-parallel linear。

它的关键输入包括：

```text
hidden_size
head_size
total_num_heads
total_num_kv_heads
v_head_size
bias
quant_config
prefix
```

它会根据 tensor parallel size 计算本 rank 的：

```text
num_heads：本 rank 的 query heads
num_kv_heads：本 rank 的 key/value heads
num_kv_head_replicas：当 KV heads 少于 TP size 时的复制倍数
output_sizes：[q_proj_size, k_proj_size, v_proj_size]
```

这就是为什么 GQA / MQA 能复用同一个 linear：

```text
num_attention_heads 可以大于 num_key_value_heads；
Q heads 按 TP 切分；
KV heads 在数量不足时可以跨 rank 复制。
```

### 3.2 Attention：统一入口，后端可替换

对应：`Attention`，`vllm/model_executor/layers/attention/attention.py`

`Attention` 的注释直接说明它负责三件事：

```text
1. 把输入 key / value 存入 KV cache；
2. 执行 MHA / MQA / GQA attention；
3. 返回 attention output。
```

初始化时会根据 head size、dtype、KV cache dtype、attention type 等选择 backend：

```python
if attn_backend is None:
    self.attn_backend = get_attn_backend(...)
else:
    self.attn_backend = attn_backend
...
impl_cls = self.attn_backend.get_impl_cls()
self.impl = impl_cls(...)
```

因此模型文件里写的是：

```python
self.attn = Attention(...)
```

但运行时真正可能走：

```text
FlashAttention / FlashInfer / Triton attention / Flex attention / 其他平台 backend
```

具体由 selector 和平台能力决定，而不是每个模型单独判断。

### 3.3 Attention.forward 不显式接收 attention metadata

`Attention.forward()` 的显式参数是 q/k/v 和输出形状 / dtype，不把 attention metadata 放进模型 forward 参数：

```python
def forward(
    self,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output_shape: torch.Size | None = None,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor
```

但注释说明 attention metadata 来自 forward context：

```text
attn_metadata 由 ModelRunner.execute_model() 外层的 set_forward_context 设置，
Attention 通过 get_forward_context().attn_metadata 读取。
```

真正取 context 的辅助函数是 `get_attention_context()`：

```python
forward_context = get_forward_context()
attn_metadata_raw = forward_context.attn_metadata
...
attn_layer = forward_context.no_compile_layers[layer_name]
kv_cache = attn_layer.kv_cache
slot_mapping = forward_context.slot_mapping
layer_slot_mapping = slot_mapping.get(layer_name)
```

对应：`get_attention_context()`

所以 attention block 的隐式依赖是：

```text
ModelRunner 构造 attention metadata / slot mapping
  → set_forward_context(...)
  → Attention.forward(q, k, v)
  → unified_kv_cache_update / unified_attention_with_output
  → backend impl.forward(..., kv_cache, attn_metadata, ...)
```

### 3.4 KV cache 写入和 attention 计算的关系

`Attention.forward()` 中，如果 backend 不自己包含 KV cache update，会先调用：

```text
unified_kv_cache_update(key, value, layer_name)
```

然后再调用：

```text
unified_attention_with_output(query, key, value, output, layer_name)
```

对应：`Attention.forward()` / `unified_kv_cache_update()` / `unified_attention_with_output()`

`unified_kv_cache_update()` 内部会拿到当前 layer 的 slot mapping，然后调用 backend 的 `do_kv_cache_update()`。

`unified_attention_with_output()` 则调用：

```python
self.impl.forward(
    self,
    query,
    key,
    value,
    kv_cache,
    attn_metadata,
    output=output,
    output_scale=output_scale,
    output_block_scale=output_block_scale,
)
```

这说明：

```text
模型层只产生 q/k/v；
KV 写入哪个 slot、attention 看哪些 block，由 ModelRunner 的 metadata 和 Attention backend 决定。
```

### 3.5 output projection 复用 RowParallelLinear

attention output 最后通常走：

```python
output, _ = self.o_proj(attn_output)
```

`o_proj` 是 `RowParallelLinear`。

它的语义是：

```text
输入维度按 TP 切分；
每个 rank 计算部分输出；
需要时通过 tensor_model_parallel_all_reduce 合并结果。
```

对应：`RowParallelLinear`，`vllm/model_executor/layers/linear.py`

---

## 4. MLP block 复用了哪些底层能力

标准 gated MLP 的形态是：

```text
x
  → gate_up_proj(x)
  → activation(gate, up)
  → down_proj(x)
```

### 4.1 MergedColumnParallelLinear：融合 gate_proj 和 up_proj

对应：`MergedColumnParallelLinear`，`vllm/model_executor/layers/linear.py`

`MergedColumnParallelLinear` 继承 `StackedColumnParallelLinear`，作用是把多个 column-parallel linear 沿输出维度拼起来。

Llama 用它表示：

```text
gate_proj + up_proj
```

对应：`LlamaMLP.gate_up_proj`

对应权重加载时，Llama 通过 `WeightsMapper` 把 HF checkpoint 的两个名字映射到一个 fused 参数：

```python
".gate_proj": (".gate_up_proj", 0),
".up_proj": (".gate_up_proj", 1),
```

对应：`LlamaModel.hf_to_vllm_mapper`

因此文档里看到的：

```text
gate_up_proj
```

并不是 HuggingFace 原始结构里一定存在的单个权重，而是 vLLM 为推理和 TP 做的 fused module。

### 4.2 SiluAndMul / GeluAndMul：GLU 激活也被封装

Llama 使用：

```python
self.act_fn = SiluAndMul()
```

对应：`LlamaMLP.__init__()`

`SiluAndMul` 定义在 `vllm/model_executor/layers/activation.py`，是 `CustomOp`。

它做的是：

```text
x[..., :d] = gate
x[..., d:] = up
return silu(gate) * up
```

对应：`SiluAndMul.forward_native()`

Gemma2 则使用：

```python
self.act_fn = GeluAndMul(approximate="tanh")
```

对应：`Gemma2MLP.__init__()`

这说明 MLP 的底层组织可以复用，只替换 activation 就能适配不同模型。

### 4.3 RowParallelLinear：down_proj 和 TP 归并

MLP 的 down projection 通常是：

```python
self.down_proj = RowParallelLinear(...)
```

它会根据 `reduce_results` 决定是否 all-reduce：

```python
if self.reduce_results and self.tp_size > 1:
    output = tensor_model_parallel_all_reduce(output_parallel)
else:
    output = output_parallel
```

对应：`RowParallelLinear.forward()`

因此 dense MLP 在 TP 下可以记成：

```text
gate_up_proj：column parallel，输出每个 rank 的 intermediate shard
activation：本地执行
down_proj：row parallel，把结果规约回 hidden_size
```

### 4.4 MoE 不是重写 MLP，而是替换 MLP block

DeepSeekV2 同时有 dense MLP 和 MoE。

Dense MLP 仍然是：

```python
MergedColumnParallelLinear
SiluAndMul
RowParallelLinear
```

对应：`DeepseekV2MLP`，`vllm/model_executor/models/deepseek_v2.py`

MoE block 则用：

```python
self.gate = GateLinear(...)
self.shared_experts = DeepseekV2MLP(...)  # 可选
self.experts = FusedMoEFactory(
    shared_experts=self.shared_experts,
    gate=self.gate,
    ...
)
```

对应：`DeepseekV2MoE.__init__()`

forward 里：

```text
hidden_states
  → 可选 sequence_parallel_chunk
  → FusedMoEFactory 生成的 experts(hidden_states, router_logits=hidden_states)
  → 可选 tensor_model_parallel_all_gather
```

对应：`DeepseekV2MoE.forward()`

所以 MoE 可以理解为：

```text
把标准 dense MLP 替换成 router + experts，
但底层专家计算、量化、并行仍然复用 vLLM 的 layer / fused_moe 组件。
```

---

## 5. Norm block：为什么 RMSNorm 可以同时处理 residual

vLLM 的 norm 组件在：`vllm/model_executor/layers/layernorm.py`。

### 5.1 RMSNorm

对应：`RMSNorm`，`vllm/model_executor/layers/layernorm.py`

核心语义是：

```text
x -> weight * x / sqrt(mean(x^2) + eps)
```

但它的 forward 支持：

```python
def forward_native(
    self,
    x: torch.Tensor,
    residual: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
```

如果没有 residual：

```text
ir.ops.rms_norm(x, weight, eps, ...)
```

如果有 residual：

```text
ir.ops.fused_add_rms_norm.maybe_inplace(x, residual, weight, eps, ...)
```

这就是 LlamaDecoderLayer 能写成：

```python
hidden_states, residual = self.input_layernorm(hidden_states, residual)
```

对应：`LlamaDecoderLayer.forward()`

而不是显式写：

```text
hidden_states = hidden_states + residual
residual = hidden_states
hidden_states = rms_norm(hidden_states)
```

### 5.2 GemmaRMSNorm

Gemma 系列用 `GemmaRMSNorm`。

它和普通 RMSNorm 的区别写在注释里：

```text
1. x * (1 + w) 而不是 x * w；
2. dtype 转换顺序不同。
```

对应：`GemmaRMSNorm`，`vllm/model_executor/layers/layernorm.py`

Gemma2DecoderLayer 里使用了四个 norm：

```python
input_layernorm
post_attention_layernorm
pre_feedforward_layernorm
post_feedforward_layernorm
```

对应：`Gemma2DecoderLayer.__init__()`

forward 顺序也和 Llama 不完全一样：

```text
input norm
  → attention
  → post_attention norm
  → pre_feedforward norm + residual
  → mlp
  → post_feedforward norm
```

对应：`Gemma2DecoderLayer.forward()`

这说明：

```text
同样复用 Attention / MLP / Norm 底座，
但模型文件可以自由决定 norm 的数量和排列方式。
```

### 5.3 LayerNorm

`LayerNorm` 是更传统的 mean-centered norm，内部使用 `F.layer_norm`，但会按输入与参数 dtype 中较宽者做规约，再转回输入 dtype：

```python
compute_dtype = self._compute_dtype(x)
if compute_dtype != x.dtype:
    return F.layer_norm(
        x.to(compute_dtype),
        self.normalized_shape,
        self.weight,
        self.bias,
        self.eps,
    ).type_as(x)
return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
```

对应：`LayerNorm.forward_native()`，`vllm/model_executor/layers/layernorm.py`

DeepSeekV2 的 MLA 相关路径里会用到 `LayerNorm`，例如 indexer 中的：

```python
self.k_norm = LayerNorm(self.head_dim, eps=1e-6, dtype=torch.float32)
```

对应：`Indexer.__init__()`，`vllm/model_executor/models/deepseek_v2.py`

所以 norm block 不是只有 RMSNorm；模型可以选择 RMSNorm、GemmaRMSNorm、LayerNorm 或 `RMSNormGated`。

---

## 6. RoPE / position block 如何复用

RoPE 入口在：`vllm/model_executor/layers/rotary_embedding/__init__.py`。

模型通常不直接实例化某个具体 RoPE 类，而是调用：

```python
self.rotary_emb = get_rope(...)
```

Llama 对应：`LlamaAttention._init_rotary_emb()`；Gemma2 对应：`Gemma2Attention.__init__()`。

### 6.1 get_rope() 的输入

`get_rope()` 主要接收：

```text
head_size
max_position
is_neox_style
rope_parameters
dtype
mrope_positions_factor
```

对应：`get_rope()`，`vllm/model_executor/layers/rotary_embedding/__init__.py`

它会先计算：

```text
base = rope_parameters["rope_theta"] 或默认 10000
scaling_type = rope_parameters["rope_type"] 或 "default"
rotary_dim = rope_parameters["rope_dim"] 或 int(head_size * partial_rotary_factor)
```

### 6.2 get_rope() 会缓存 RoPE 实例

缓存 key 包括：

```text
head_size
rotary_dim
max_position
is_neox_style
rope_parameters（转成可哈希的 tuple）
dtype
mrope_positions_factor
```

对应：`_ROPE_DICT` / `get_rope()`

因此相同配置下不会反复创建 RoPE 对象。

### 6.3 支持的 RoPE 变体

`get_rope()` 会根据 `rope_type` 选择：

```text
bailing_mrope：BailingMRotaryEmbedding
default：RotaryEmbedding / MRotaryEmbedding（含 mrope_section 时）/ FourierRotaryEmbedding（use_fope 时）
proportional：Gemma4RotaryEmbedding
llama3：Llama3RotaryEmbedding
mllama4：Llama4VisionRotaryEmbedding
linear：LinearScalingRotaryEmbedding
ntk：NTKScalingRotaryEmbedding
dynamic：DynamicNTKAlphaRotaryEmbedding 或 DynamicNTKScalingRotaryEmbedding
yarn / bailing_mrope_yarn：YaRNScalingRotaryEmbedding / MRotaryEmbedding / BailingMRotaryEmbedding
deepseek_yarn / deepseek_llama_scaling：DeepseekScalingRotaryEmbedding 或 DeepseekV4ScalingRotaryEmbedding
longrope：Phi3LongRoPEScaledRotaryEmbedding
```

未知的 `rope_type` 会直接抛出 `ValueError`。

所以模型 attention 里只需要：

```python
q, k = self.rotary_emb(positions, q, k)
```

具体是普通 RoPE、M-RoPE、YaRN 还是长上下文缩放，由 config 的 `rope_parameters` 决定。

---

## 7. Linear layer 复用的核心：并行、量化、权重加载

很多模型文件都 import：

```text
QKVParallelLinear
MergedColumnParallelLinear
ColumnParallelLinear
RowParallelLinear
ReplicatedLinear
```

这些并不是简单封装 `torch.nn.Linear`，而是把 vLLM 推理需要的通用能力放在一起。

### 7.1 LinearBase 统一处理 quant_method

`LinearBase` 定义在 `vllm/model_executor/layers/linear.py`。

初始化时会选择量化方法：

```python
if quant_config is None:
    self.quant_method = UnquantizedLinearMethod()
elif quant_method := resolve_quant_method(quant_config, self, prefix=prefix):
    self.quant_method = quant_method
else:
    raise ValueError("All linear layers should support quant method.")
```

也就是说，模型文件只传：

```text
quant_config=quant_config
```

具体是 FP8、AWQ、GPTQ、Marlin、bitsandbytes 还是非量化，由 quant config 和 linear layer 共同决定。

### 7.2 ColumnParallelLinear

对应：`ColumnParallelLinear`，`vllm/model_executor/layers/linear.py`

语义：

```text
权重按输出维度切分：A = [A1, A2, ..., Ap]
每个 rank 得到一部分 output features
必要时 gather_output 做 all-gather
```

核心 forward：

```python
output_parallel = apply_flattened(apply, input_)
if self.gather_output and self.tp_size > 1:
    output = tensor_model_parallel_all_gather(output_parallel)
else:
    output = output_parallel
```

对应：`ColumnParallelLinear.forward()`

QKV 和 gate_up 都是 column-parallel 的特化。

### 7.3 RowParallelLinear

对应：`RowParallelLinear`，`vllm/model_executor/layers/linear.py`

语义：

```text
权重按输入维度切分；
输入可以已经被切分，也可以在 forward 内切分；
每个 rank 计算部分结果；
需要时 all-reduce 得到完整 output。
```

核心 forward：

```text
if self.input_is_parallel:
    input_parallel = input_
else:
    input_parallel = split_tensor_along_last_dim(...)
output_parallel = apply_flattened(apply, input_parallel)
if self.reduce_results and self.tp_size > 1:
    output = tensor_model_parallel_all_reduce(output_parallel)
```

attention 的 `o_proj` 和 MLP 的 `down_proj` 通常都使用它。

### 7.4 packed_modules_mapping 和 fused 权重加载

LlamaForCausalLM 声明：

```python
packed_modules_mapping = {
    "qkv_proj": ["q_proj", "k_proj", "v_proj"],
    "gate_up_proj": ["gate_proj", "up_proj"],
}
```

对应：`LlamaForCausalLM.packed_modules_mapping`

LlamaModel 的 `hf_to_vllm_mapper` 也会把 HF 权重名映射到 fused 参数，`LlamaModel.load_weights()` 交给 `AutoWeightsLoader` 使用该 mapper：

```text
q_proj / k_proj / v_proj → qkv_proj
gate_proj / up_proj → gate_up_proj
```

对应：`LlamaModel.hf_to_vllm_mapper` / `LlamaModel.load_weights()`

这说明模型结构看起来是 vLLM 自己的 fused 形态，但仍能加载 HuggingFace 原始 checkpoint。

---

## 8. Decoder block 的完整数据流

以 Llama 为基准，一个 layer 的完整数据流是：

```text
输入：hidden_states, residual, positions

1. Norm
   residual = hidden_states                       # 第一层或 residual 为空时
   hidden_states = input_layernorm(hidden_states)

2. Self Attention
   qkv = qkv_proj(hidden_states)
   q, k, v = split(qkv)
   q, k = rotary_emb(positions, q, k)
   attn_output = Attention(q, k, v)
   hidden_states = o_proj(attn_output)

3. Norm
   hidden_states, residual = post_attention_layernorm(hidden_states, residual)

4. MLP
   gate_up = gate_up_proj(hidden_states)
   hidden_states = activation(gate_up)
   hidden_states = down_proj(hidden_states)

输出：hidden_states, residual
```

对应源码：

- `LlamaAttention.forward()`：`vllm/model_executor/models/llama.py`
- `LlamaMLP.forward()`：`vllm/model_executor/models/llama.py`
- `LlamaDecoderLayer.forward()`：`vllm/model_executor/models/llama.py`

如果再放到整个 model 里：

```text
embed_tokens(input_ids)
  → layers[start_layer:end_layer]
  → final norm
  → hidden_states
  → compute_logits(hidden_states)  # 在 ModelRunner 采样阶段调用
```

LlamaModel forward 对应：`LlamaModel.forward()`

---

## 9. Pipeline Parallel 下 block 如何切分

`LlamaModel` 通过 `make_layers()` 创建层，并记录：

```python
self.start_layer, self.end_layer, self.layers = make_layers(...)
```

对应：`LlamaModel.__init__()` / `make_layers()`，`vllm/model_executor/models/utils.py`

forward 时只执行当前 PP rank 负责的切片：

```python
for idx, layer in enumerate(
    islice(self.layers, self.start_layer, self.end_layer),
    start=self.start_layer,
):
    hidden_states, residual = layer(...)
```

对应：`LlamaModel.forward()`

非最后 PP rank 返回：

```python
IntermediateTensors(
    {
        "hidden_states": hidden_states,
        "residual": residual,
        **self.pack_local_aux_hidden_states(aux_hidden_states),
    }
)
```

最后 PP rank 才执行 final norm：

```python
hidden_states, _ = self.norm(hidden_states, residual)
```

所以 block 复用和 PP 的关系是：

```text
每个 rank 仍然执行同样的 DecoderLayer block；
只是 layers[start_layer:end_layer] 不同；
rank 之间通过 IntermediateTensors 传 hidden_states / residual。
```

---

## 10. 变体一：Gemma2 只是换了 norm / activation / sliding window 规则

Gemma2Attention 仍然是：

```text
QKVParallelLinear
get_rope
Attention
RowParallelLinear
```

对应：`Gemma2Attention`，`vllm/model_executor/models/gemma2.py`

但它的差异包括：

```text
scaling = config.query_pre_attn_scalar ** -0.5；
attention 可带 attn_logits_soft_cap；
根据 config.layer_types 决定每层是否 sliding_attention；
MLP 使用 GeluAndMul(approximate="tanh")；
norm 使用 GemmaRMSNorm；
DecoderLayer 有 input / post_attention / pre_feedforward / post_feedforward 四个 norm。
```

这说明：

```text
Gemma2 不需要重写 attention backend 或 TP linear；
它只是用同一批组件拼出自己的 block 顺序和参数。
```

---

## 11. 变体二：DeepSeekV2 把 MLP 换成 MoE，把 Attention 换成 MLA

DeepSeekV2 展示了更复杂的复用方式。

### 11.1 Dense MLP 仍是标准 gated MLP

`DeepseekV2MLP` 和 LlamaMLP 非常像：

```text
MergedColumnParallelLinear
SiluAndMul
RowParallelLinear
```

对应：`DeepseekV2MLP`，`vllm/model_executor/models/deepseek_v2.py`

区别是它额外支持：

```text
is_sequence_parallel
reduce_results
```

用于 MoE / sequence parallel 场景。

### 11.2 MoE block 使用 FusedMoEFactory

`DeepseekV2MoE` 里：

```text
GateLinear：产生 router logits
DeepseekV2MLP：可选 shared experts
FusedMoEFactory：执行 routed experts
```

对应：`DeepseekV2MoE.__init__()`

forward 里直接复用 experts 对象：

```text
final_hidden_states = self.experts(
    hidden_states=hidden_states, router_logits=hidden_states
)
```

对应：`DeepseekV2MoE.forward()`

因此 MoE 不是 attention block 的变体，而是 FFN / MLP block 的替换。

### 11.3 MLA attention 是 Attention block 的深度变体

DeepSeekV2 的 decoder layer 会根据配置选择：

```text
use_mha：DeepseekAttention
model_config.use_mla：DeepseekV2MLAAttention
否则：DeepseekV2Attention
```

对应：`DeepseekV2DecoderLayer.__init__()`

MLA / sparse MLA 相关路径还会接入特殊的 KV cache spec，例如 `DeepseekV32IndexerCache` 的 `get_kv_cache_config()` 返回：

```python
spec = MLAAttentionSpec(...)
return FullAttentionManager.layer_config(spec)
```

对应：`DeepseekV32IndexerCache.get_kv_cache_config()`

这说明：

```text
标准 Attention layer 适合 MHA / MQA / GQA；
MLA 这类结构差异太大时，会在模型文件里定义专门 attention block；
但它仍然接入 vLLM 的 KV cache spec、linear、norm、quant_config、forward context 等基础设施。
```

---

## 12. Attention / MLP / Norm 的边界怎么理解

可以按职责边界记：

| block | 模型文件负责 | 共享 layer 负责 |
|---|---|---|
| Attention | head 数、KV head 数、RoPE 参数、是否 sliding / MLA、qkv/o_proj 怎么连 | QKV TP 切分、KV cache、attention backend、slot mapping、量化、输出规约 |
| MLP | intermediate size、activation 类型、dense 还是 MoE、shared experts | fused gate/up、row/column parallel、activation custom op、expert kernel、量化 |
| Norm | pre-norm / post-norm 排列、用 RMSNorm 还是 GemmaRMSNorm / LayerNorm | fused add + norm、平台 custom op、dtype 处理 |
| Position | positions 张量如何传入、模型 config 的 rope 参数 | RoPE 实例缓存、scaling 变体、M-RoPE / XD-RoPE / YaRN 等实现 |

---

## 13. 为什么 vLLM 要这样拆

这样拆的好处是：

```text
1. 新模型只要写架构组合，不必重写 attention kernel；
2. TP / PP / EP / quantization 的复杂逻辑集中在共享 layer；
3. 权重加载可以把 HF checkpoint 映射到 vLLM fused 参数；
4. attention backend 可以按平台和配置切换；
5. CUDA graph / torch.compile / custom op 更容易统一处理。
```

一个典型新增 decoder-only 模型，通常需要实现：

```text
ModelForCausalLM
  → Model
  → DecoderLayer
  → Attention
  → MLP / MoE
  → load_weights / packed_modules_mapping
```

但这些类内部大部分还是复用：

```text
QKVParallelLinear
MergedColumnParallelLinear
RowParallelLinear
Attention
RMSNorm / LayerNorm
get_rope
LogitsProcessor
ParallelLMHead
```

---

## 14. 常见疑惑

### 14.1 Attention 类是不是一个完整 transformer attention block？

不是。

`Attention` 只负责拿已经算好的 `q / k / v` 做 KV cache update 和 attention backend 调用。

完整 attention block 还包括：

```text
qkv_proj
RoPE / position embedding
Attention
output projection
```

这些通常在模型文件的 `LlamaAttention`、`Gemma2Attention` 等类里组合。

### 14.2 MLP 里的 gate_proj / up_proj 为什么经常看不到？

因为 vLLM 通常用 `MergedColumnParallelLinear` 合并成 `gate_up_proj`。

加载权重时再把 checkpoint 里的：

```text
gate_proj
up_proj
```

映射进 fused 参数。

### 14.3 Norm 为什么返回 tuple？

当传入 residual 时，`RMSNorm` 会执行 fused add + rms norm，并返回：

```text
hidden_states, residual
```

这让 decoder layer 可以减少显式 add / norm 的中间操作。

### 14.4 Attention metadata 为什么不在模型 forward 参数里？

因为它由 ModelRunner 构造，并通过 `set_forward_context()` 放进 forward context。

模型只传 `q / k / v`，Attention layer 内部通过 layer name 找到对应的 metadata、KV cache 和 slot mapping。

### 14.5 每个模型都必须用同一个 LlamaMLP / LlamaAttention 吗？

不是。

模型可以写自己的 `Gemma2Attention`、`DeepseekV2MoE`、`DeepseekV2MLAAttention`。

但只要底层结构相同，就会继续复用 vLLM 的 linear、activation、norm、attention backend、RoPE 等组件。

---

## 15. 总结

vLLM 的模型架构复用可以记成三层：

```text
模型架构层：
  LlamaDecoderLayer / Gemma2DecoderLayer / DeepseekV2DecoderLayer
  决定 block 顺序、norm 位置、dense/MoE、attention 变体。

共享组件层：
  QKVParallelLinear / MergedColumnParallelLinear / RowParallelLinear
  Attention / RMSNorm / GemmaRMSNorm / LayerNorm / get_rope / activation op。

运行时后端层：
  attention backend、KV cache、slot mapping、tensor parallel collectives、quant_method、custom ops。
```

一句话压缩：

```text
模型文件负责“搭积木”，layers 目录负责“积木怎么高效执行”；Attention / MLP / Norm blocks 的复用点就在这些共享 layer 组件和 forward context 机制里。
```
