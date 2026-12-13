# 08. LoRA 如何与量化 base model 共存？

源码位置：

- `vllm/config/lora.py`
- `vllm/lora/layers/base_linear.py`
- `vllm/lora/layers/column_parallel_linear.py`
- `vllm/lora/layers/row_parallel_linear.py`
- `vllm/lora/layers/fused_moe.py`
- `vllm/lora/layers/utils.py`
- `vllm/lora/lora_model.py`
- `vllm/lora/lora_weights.py`
- `vllm/lora/model_manager.py`
- `vllm/model_executor/layers/linear.py`
- `vllm/model_executor/layers/quantization/`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/lora_utils.py`
- `vllm/v1/worker/lora_model_runner_mixin.py`

本问题关注：量化 base model 与 LoRA adapter 同时启用时，权重存储、layer 包装、forward 顺序、dtype、kernel、CUDA graph 和兼容边界如何处理。

---

## 1. 一句话回答

LoRA + 量化在 vLLM 中通常表示：base model 的 Linear/MoE 权重按量化 backend 存储和执行；LoRA adapter 作为额外的低秩 A/B 权重，以 `LoRAConfig.lora_dtype` 保存，forward 时先计算量化 base output，再把 LoRA delta 加到同一个 output 上。

最小公式：

```text
final_output = quantized_base_layer(x) + lora_delta(x, active_lora_mapping)
```

主链路是：

```text
quantized base model load
  → LinearBase.quant_method = AWQ / GPTQ / FP8 / compressed tensors / ...
  → LoRAModelManager 把支持 LoRA 的 LinearBase 替换成 LoRA wrapper
  → LoRA wrapper.forward()
      → _get_quant_method().apply(base_layer, x, bias)
      → punica_wrapper.add_lora_linear / add_shrink / add_expand
      → output += LoRA delta
  → 后续 layer / logits / sampling
```

所以：

```text
量化负责 base layer 怎么算；
LoRA 负责 adapter delta 怎么叠加；
两者在 LoRA-wrapped layer 的 forward 中汇合。
```

MoE 是一个例外：`FusedMoEWithLoRA` 不只是“外面加一层”，它会把 base 的 MoE quant method 换成 `FusedMoEModularMethod`，并要求 experts kernel 支持 LoRA。

---

## 2. base model 量化发生在哪里

vLLM 的 Linear 层通过 `LinearBase.quant_method` 抽象具体执行方式。

`LinearBase.__init__()` 中：

```python
self.quant_method: QuantizeMethodBase
if quant_config is None:
    self.quant_method = UnquantizedLinearMethod()
elif quant_method := resolve_quant_method(quant_config, self, prefix=prefix):
    self.quant_method = quant_method
else:
    raise ValueError("All linear layers should support quant method.")
```

`resolve_quant_method()` 位于 `vllm/model_executor/layers/quantization/base_config.py`，它负责把 checkpoint 量化方法和可选的 online quantization 组合起来，最后返回实际使用的 `QuantizeMethodBase`。

`LinearMethodBase.apply()` 是量化 / 非量化 Linear 的统一执行入口：

```python
def apply(
    self,
    layer: torch.nn.Module,
    x: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    raise NotImplementedError
```

非量化只是其中一种方法：

```python
class UnquantizedLinearMethod(LinearMethodBase):
    def apply(self, layer, x, bias=None):
        if envs.VLLM_BATCH_INVARIANT and (...):
            return linear_batch_invariant(x, layer.weight, bias)
        return self._gemm_impl(layer, x, layer.weight, bias)
```

`self._gemm_impl` 在 `UnquantizedLinearMethod.__init__()` 中由 `dispatch_unquantized_gemm(linear_backend)` 选择。

量化方法则在：

```text
vllm/model_executor/layers/quantization/
```

例如 AWQ、GPTQ、FP8、Marlin、compressed tensors 等，都会通过对应 `quant_method.apply()` 被调用。

---

## 3. LoRA layer 如何包住量化 Linear

对普通 Linear，LoRA 不替换 `quant_method`。它把原来的 `LinearBase` 包在 LoRA wrapper 的 `base_layer` 里。

`BaseLinearLayerWithLoRA.__init__()`：

```python
self.base_layer = base_layer
self.input_size = self.base_layer.input_size
self.tp_size = self.base_layer.tp_size
self.tp_rank = self.base_layer.tp_rank
self.device = _get_lora_device(self.base_layer)
```

`BaseLinearLayerWithLoRA` 还声明：

```python
requires_unquantized_input = True
```

含义是：adapter 分支需要原始（未量化）activation，base layer 是否消费预量化 activation 不影响 LoRA 分支。

这说明：

```text
base_layer 仍然是原来的 LinearBase；
如果它是量化 Linear，量化权重仍在 base_layer 上；
LoRA wrapper 只是在外面加一层 adapter delta 逻辑。
```

`LoRAModelManager._create_lora_modules()` 负责替换 module：

```python
new_module = replace_submodule(self.model, module_name, new_module)
```

`from_layer()` 会选择合适的 LoRA wrapper。

MoE 例外：`FusedMoEWithLoRA.__init__()` 会：

```python
routed_experts._ensure_moe_quant_config_init()
...
self._moe_kernel = moe_kernel
self.base_layer._replace_quant_method(
    FusedMoEModularMethod(self.base_layer._quant_method, moe_kernel)
)
```

也就是说，MoE LoRA 会把 base quant method 包装成 modular method，让 LoRA kernel 和量化 experts kernel 协同执行。

---

## 4. forward 顺序：先量化 base，再 LoRA delta

### 4.1 普通 Linear LoRA

`BaseLinearLayerWithLoRA._apply_sync()`：

```python
apply = partial(self._get_quant_method().apply, self.base_layer, bias=bias)
output = apply_flattened(apply, x)
return self._apply_lora_to_output(x, output)
```

`_apply_lora_to_output()`：

```python
lora_output = self.punica_wrapper.add_lora_linear(
    output, x, self.lora_a_stacked, self.lora_b_stacked, 1.0, self.output_slices
)
if not current_platform.can_update_inplace():
    output = lora_output
return output
```

所以执行顺序明确是：

```text
x
  → base_layer.quant_method.apply()
  → base output
  → punica_wrapper.add_lora_linear(output, x, A, B, mapping)
  → final output
```

`ReplicatedLinearWithLoRA` 是另一个分支：它的 `apply()` 直接调用 `_apply_base_forward(x)`，即先走 `self.base_layer(x)`，让 `GateLinear` 等子类的自定义 forward / 输出 dtype 生效，再加 LoRA delta。

### 4.2 ColumnParallelLinear LoRA

Column parallel 的通用 `_mcp_apply()` 也是先调用量化 base：

```python
output = layer._get_quant_method().apply(layer.base_layer, x, bias)
```

然后执行 LoRA shrink / all-gather / expand：

```python
shrunk_buffers = layer.punica_wrapper.add_shrink(buffers, x, layer.lora_a_stacked, 1.0)
buffers = tensor_model_parallel_all_gather(buffers)
lora_output = layer.punica_wrapper.add_expand(
    output, buffers, layer.lora_b_stacked, layer.output_slices,
    offset_start=0, add_input=True,
)
```

### 4.3 RowParallelLinear fully-sharded LoRA

Fully sharded row parallel 路径同样先算 base：

```python
output = self._get_quant_method().apply(self.base_layer, x, bias)
```

然后：

```text
add_shrink → all_reduce buffer → add_expand → output
```

---

## 5. 量化权重和 LoRA 权重分别放在哪里

### 5.1 量化 base 权重在 base_layer 上

量化方式不同，base layer 上的权重属性也不同。

LoRA 工具函数 `_get_lora_device()` 为了找 LoRA tensor 应放在哪个设备，会识别多种 base layer 权重属性：

```python
if hasattr(base_layer, "routed_experts"):
    base_layer = base_layer.routed_experts

if hasattr(base_layer, "weight"):
    return base_layer.weight.device
elif hasattr(base_layer, "weight_packed"):
    return base_layer.weight_packed.device
elif hasattr(base_layer, "qweight"):
    return base_layer.qweight.device
elif hasattr(base_layer, "ark_linear"):
    return base_layer.ark_linear.qweight.device
elif hasattr(base_layer, "w2_weight"):
    return base_layer.w2_weight.device
elif hasattr(base_layer, "w2_weight_packed"):
    return base_layer.w2_weight_packed.device
elif hasattr(base_layer, "w2_qweight"):
    return base_layer.w2_qweight.device
else:
    raise ValueError(...)
```

对应关系：

```text
routed_experts：
  MoERunner 内部的 routed experts 子层，先下钻再取设备。

weight：
  非量化 Linear。

weight_packed：
  compressed tensors 等 packed 权重。

qweight：
  GPTQ / AWQ 类量化权重。

ark_linear：
  INC WNA16（AutoRound）权重。

w2_weight / w2_weight_packed / w2_qweight：
  MoE 层对应的非量化 / packed / quantized 权重。
```

这说明 LoRA wrapper 不直接解码量化权重；它只需要知道 base layer 的设备，真正量化计算由 `quant_method.apply()` 完成。

### 5.2 LoRA 权重在 lora_a_stacked / lora_b_stacked 上

LoRA wrapper 初始化时预分配 LoRA slot。

普通 Linear：

```python
self.lora_a_stacked = tuple(
    torch.zeros(
        max_loras, 1, lora_a_out_size, self.input_size,
        dtype=lora_config.lora_dtype, device=self.device,
    )
    for _ in range(self.n_slices)
)
self.lora_b_stacked = tuple(
    torch.zeros(
        max_loras, 1, lora_b_out_size, lora_config.max_lora_rank,
        dtype=lora_config.lora_dtype, device=self.device,
    )
    for _ in range(self.n_slices)
)
```

Column parallel 与 Merged column parallel 会按 `n_slices` / `output_slices` 建多个 stacked tensor。

这些 stacked tensor 的含义是：

```text
第 0 维：LoRA slot index；
后续维度：rank/input/output 维度；
dtype：LoRAConfig.lora_dtype；
device：跟随 base layer 设备。
```

adapter 激活时，权重会被 copy 进去：

```python
self.lora_a_stacked[0][index, 0, : lora_a.shape[0], : lora_a.shape[1]].copy_(
    lora_a, non_blocking=True
)
self.lora_b_stacked[0][index, 0, : lora_b.shape[0], : lora_b.shape[1]].copy_(
    lora_b, non_blocking=True
)
```

---

## 6. LoRA dtype 如何确定

`LoRAConfig.lora_dtype`：

```python
lora_dtype: torch.dtype | LoRADType = "auto"
```

`verify_with_model_config()`：

```python
if self.lora_dtype in (None, "auto"):
    self.lora_dtype = model_config.dtype
elif isinstance(self.lora_dtype, str):
    self.lora_dtype = getattr(torch, self.lora_dtype)
```

加载 checkpoint tensor 时：

```python
loras[module_name].lora_a = tensor.to(device=device, dtype=dtype)
loras[module_name].lora_b = tensor.to(device=device, dtype=dtype)
```

预分配 slot 时：

```python
dtype=lora_config.lora_dtype
```

所以通常情况是：

```text
base model 可以是 int4/int8/fp8/packed 量化；
LoRA A/B 通常是 fp16 或 bf16；
"auto" 时跟随 model_config.dtype，而不是跟随 base quantized storage dtype。
```

这就是“量化 base + 非量化 LoRA delta”的常见组合。

---

## 7. LoRA adapter 本身是否量化？

从当前主路径看，vLLM 的 LoRA 权重加载是：

```text
checkpoint tensor → tensor.to(dtype=LoRAConfig.lora_dtype) → lora_a/lora_b
```

`LoRALayerWeights` 保存的是普通 tensor：

```python
lora_a: torch.Tensor
lora_b: torch.Tensor
```

执行时 LoRA delta 通过 punica wrapper 的 LoRA kernel 计算。

因此要区分：

```text
base model quantization：
  vLLM 支持多种低 bit / packed / fp8 base 权重。

LoRA adapter quantization：
  当前主路径不是把 LoRA A/B 当作 AWQ/GPTQ base weight 那样量化存储，
  而是按 lora_dtype 作为额外低秩权重执行。
```

即：

```text
量化 base model 不等于量化 LoRA adapter。
```

---

## 8. 哪些量化 Linear 可以和 LoRA 共存

LoRA wrapper 能否包住一个 layer，主要看三件事：

```text
1. 这个 layer 类型是否是 vLLM LoRA wrapper 支持的类型；
2. 这个 base layer 是否有可用 quant_method.apply() 和可识别的权重设备属性；
3. 对 MoE，experts kernel 是否声明 supports_lora()。
```

`_all_lora_classes` 包含：

```text
DeepseekV4CompressorKVScoreWithLoRA
DeepseekV4GroupedWoAWithLoRA
Step5FusedQKVIndexerWithLoRA
Step5SparseIndexerWWithLoRA
Glm5NextIndexerWkWeightsWithLoRA
MLAKVBProjWithLoRA
MLAKVBProjWithShardedLoRA
VocabParallelEmbeddingWithLoRA
ColumnParallelLinearWithLoRA
MergedColumnParallelLinearWithLoRA
QKVParallelLinearWithLoRA
MergedQKVParallelLinearWithLoRA
RowParallelLinearWithLoRA
ReplicatedLinearWithLoRA
LogitsProcessorWithLoRA
ColumnParallelLinearWithShardedLoRA
QKVParallelLinearWithShardedLoRA
MergedColumnParallelLinearWithShardedLoRA
MergedColumnParallelLinearVariableSliceWithLoRA
MergedQKVParallelLinearWithShardedLoRA
RowParallelLinearWithShardedLoRA
FusedMoEWithLoRA
FusedMoE3DWithLoRA
```

分类头 wrapper（`ClassificationHeadWithLoRA`、`TokenClassificationHeadWithLoRA`）不在这个元组里，由 `from_layer_classification()` 单独创建。

这些 wrapper 判断的是 `ColumnParallelLinear`、`RowParallelLinear`、`QKVParallelLinear`、`MoERunner`、`VocabParallelEmbedding` 等 vLLM layer 类型，而不是某个量化算法名。

因为量化被封装在：

```text
base_layer.quant_method.apply()
```

只要量化 backend 实现了这个接口，并且 layer 类型能被 LoRA wrapper 替换，就可以走 LoRA + 量化组合。

MoE 还多一层门槛：`FusedMoEWithLoRA` 断言

```text
routed_experts.quant_method.is_monolithic 为 False；
quant_method.supports_internal_mk 为 True；
moe_kernel.supports_lora() 为 True。
```

不满足时会直接报错，提示换 `moe_backend='triton'` / `'auto'`，或给量化 experts 类混入 `LoRAExpertsMixin`。

---

## 9. WEIGHT_LOADER_V2_SUPPORTED 和 LoRA 的关系

`vllm/model_executor/layers/linear.py` 中列出支持 weight_loader_v2 的 LinearMethod：

```python
WEIGHT_LOADER_V2_SUPPORTED = [
    "UnquantizedLinearMethod",
    "CompressedTensorsLinearMethod",
    "CompressedTensorsLinearTransformMethod",
    "HummingNvFP4HadamardLinearMethod",
    "AutoAWQMarlinLinearMethod",
    "AutoAWQLinearMethod",
    "AutoGPTQLinearMethod",
    "Fp8LinearMethod",
    "FBGEMMFp8LinearMethod",
    "QuarkLinearMethod",
    "HummingLinearMethod",
]
```

同一个文件还提供 `register_weight_loader_v2_supported_method(cls)` 装饰器，ModelOpt 系列方法通过它自注册。

这说明 vLLM 的 base model 权重加载层面知道很多量化 LinearMethod。

但 LoRA 是否能叠加，不是仅看这个列表，而是看：

```text
- 最终 layer 是不是 LoRA wrapper 支持的 Linear/MoE/Embedding/LM head 类型；
- quant_method.apply() 能否返回可加 LoRA delta 的 output；
- LoRA wrapper 能否找到 base layer device；
- 对应平台是否支持 LoRA kernel；
- MoE experts kernel 是否 supports_lora()。
```

---

## 10. base output 和 LoRA output 的 dtype / shape 对齐

LoRA wrapper 的策略是：

```text
1. base quant_method.apply() 产生 output；
2. LoRA kernel 以 output 和 x 为输入；
3. LoRA delta 加到 output 上；
4. 返回与 base output 相同语义的 tensor。
```

普通 Linear `_apply_lora_to_output()` 会处理 3D input：

```python
if x.ndim == 3 and output.ndim == 3:
    output = output.flatten(0, 1)
    x = x.flatten(0, 1)
...
if original_shape is not None:
    output = output.reshape(original_shape)
```

原因是 punica 通常按二维 token 矩阵处理：

```text
(seq_len, hidden_dim)
```

但某些后端 / 多模态 encoder 可能给三维输入：

```text
(batch, seq_len, hidden_dim)
```

所以 wrapper 会 flatten 后加 LoRA，再 reshape 回原形状。

---

## 11. scaling 如何处理

LoRA 权重对象中保存 scaling：

```python
self.scaling = self.lora_alpha / self.rank
```

如果是 rsLoRA，`PEFTHelper` 会使用：

```text
lora_alpha / sqrt(r)
```

如果 adapter 带 `rank_pattern` / `alpha_pattern`，`LoRALayerWeights.from_config()` 会按 module 解析出各自的 rank 和 scaling。

`LoRALayerWeights.optimize()` 会把 scaling 合并进 `lora_b`：

```python
self.lora_b *= self.scaling
self.scaling = 1
```

`PackedLoRALayerWeights.optimize()` 对 packed 子 LoRA 也做类似处理。

`LoRAModelManager._create_merged_loras_inplace()` 会对 lora 权重调用 optimize：

```python
for lora in lora_model.loras.values():
    lora.optimize()
```

这意味着执行时 LoRA kernel 通常不再单独处理原始 alpha/r scaling，而是使用已经合并过 scaling 的 `lora_b`。

---

## 12. fully_sharded_loras 与量化 base 的关系

`LoRAConfig.fully_sharded_loras` 控制 LoRA A/B 在 TP 下如何切分：

```python
fully_sharded_loras: bool = False
```

这个参数不是 base model 量化参数，而是 LoRA delta 的并行策略。

例如普通 Linear 创建 LoRA 权重时：

```python
lora_a_out_size = (
    lora_config.max_lora_rank
    if not lora_config.fully_sharded_loras
    else divide(lora_config.max_lora_rank, self.tp_size)
)
lora_b_out_size = self.output_size
```

RowParallel fully sharded 还会切 `lora_b`。

MoE 还引入 `max_expert_lora_rank`：

```python
max_expert_lora_rank: int | None = None
```

它限制 routed MoE expert 的 slot rank，必须不超过 `max_lora_rank`；dense 和 attention 层仍用 `max_lora_rank`。如果开启 fully_sharded_loras，该 rank 还必须能被 MoE TP size 整除。

所以：

```text
base quantization 决定 base_layer.quant_method；
fully_sharded_loras 决定 LoRA delta 在 TP 下如何分摊；
max_expert_lora_rank 单独限制 MoE expert slot。
```

三者是不同维度。

---

## 13. CUDA graph / compile 与动态 LoRA

LoRA 会影响 CUDA graph 捕获，因为 active LoRA 数量和 mapping 会影响 kernel metadata。

`LoRAConfig.specialize_active_lora`：

```text
按 active LoRA adapter 数量构造 lora kernel grid；
开启后会为不同 active LoRA 数量捕获不同 CUDA graph；
可能提升变动 LoRA 使用模式的性能，但增加启动时间和内存。
```

注意：该字段的说明明确写了 “Only takes effect when cudagraph_specialize_lora is True”。

捕获 case 的单一来源是 `vllm/lora/utils.py` 的 `get_captured_lora_counts()`：

```python
if not specialize:
    return [max_loras + 1]
return [
    n for n in range(1, max_loras + 2) if (n & (n - 1)) == 0 or n == max_loras + 1
]
```

GPU 侧再包装成 capture cases：`vllm/v1/worker/gpu/lora_utils.py` 的 `get_lora_capture_cases()` 根据 `cudagraph_specialize_lora`、`specialize_active_lora` 返回 `[0] + [c for c in captured if c > 0]` 或 `[0, max_loras + 1]`。

`GPUModelRunner` 在构造时建立 `LoraState`，并在 `prepare_inputs()` 中根据当前 batch 计算 LoRA 状态：

```python
lora_inputs = self.lora_state.make_lora_inputs(
    input_batch.req_ids,
    input_batch.idx_mapping_np,
    input_batch.num_scheduled_tokens,
    np.diff(input_batch.cu_num_logits_np),
)
self._set_active_loras(*lora_inputs)
```

profiling / dummy run 时会创建 dummy LoRA，保证图捕获和内存评估覆盖 LoRA 路径：

```text
vllm/v1/worker/lora_model_runner_mixin.py 的 maybe_dummy_run_with_lora()
vllm/v1/worker/gpu/model_runner.py 的 dummy run 调用
vllm/v1/worker/gpu/lora_utils.py 的 create_lora_capture_hook()
```

---

## 14. 双 CUDA stream LoRA

LoRA 支持一个可选的双流执行模式：

```text
VLLM_LORA_ENABLE_DUAL_STREAM
```

`LoRAConfig._validate_lora_config()` 校验：

```python
if envs.VLLM_LORA_ENABLE_DUAL_STREAM and not current_platform.is_cuda_alike():
    raise ValueError("Dual CUDA streams are only supported on CUDA platforms.")
if envs.VLLM_LORA_ENABLE_DUAL_STREAM and self.fully_sharded_loras:
    logger.warning_once(...)
    envs.VLLM_LORA_ENABLE_DUAL_STREAM = False
```

`BaseLinearLayerWithLoRA.apply()` 中：

```python
if self._enable_aux_cuda_stream and is_forward_context_available():
    return torch.ops.vllm.lora_linear_async(self.layer_name, output_size, x, bias)
else:
    return self._apply_sync(x, bias)
```

异步路径中，base layer 和 LoRA delta 可并行执行：

```text
base_fn：quant_method.apply(...)
lora_fn：punica_wrapper.add_lora_linear(..., add_inputs=False)
output.add_(lora_result)
```

这仍然不改变语义：

```text
final output = base output + LoRA delta
```

只是尝试让两部分计算重叠。

MoE 也有双流路径：`FusedMoEWithLoRA._build_lora_context()` 在非 fully sharded 且 aux stream 可用时，把 `aux_stream` / `events` 放进 `MoELoRAContext`。

---

## 15. MoE 量化与 LoRA

LoRA 对 MoE 有专门 wrapper：

```text
FusedMoEWithLoRA
FusedMoE3DWithLoRA
```

`_get_lora_device()` 识别 MoE 权重属性：

```text
routed_experts
w2_weight
w2_weight_packed
w2_qweight
```

MoE LoRA kernel config 中有一条重要注释：

```text
LoRA shrink/expand operates on bf16/fp16 adapters regardless of the
base MoE weight's block-wise quantization.
```

对应实现是 `try_get_optimal_moe_lora_config()`，它在查 MoE kernel config 时不把 base MoE 的 `block_shape` 当作 LoRA shrink/expand 的配置因素。

含义是：

```text
MoE base experts 可以是 block-wise quantized；
LoRA A/B delta 仍按 LoRA dtype 执行；
LoRA kernel 配置不把 base MoE 的 block_shape 当作 LoRA shrink/expand 的配置因素。
```

当前 MoE LoRA 还要求走 modular kernel：

```text
1. RoutedExperts._ensure_moe_quant_config_init() 确保 moe_quant_config 已构造；
2. quant_method.supports_internal_mk 必须为 True；
3. moe_kernel.impl 必须是 FusedMoEKernelModularImpl；
4. fused_experts 必须混入 LoRAExpertsMixin，从而 supports_lora() 为 True。
```

旧式 modular kernel、monolithic kernel、MegaMoE backend 都不支持 LoRA：

```text
FusedMoEWithLoRA 初始化时报 "Old-style modular kernel not supported."
LoRAConfig.verify_with_kernel_config() 拒绝 MEGA_MOE_BACKENDS / aiter_mega_moe。
```

另外 `LoRAConfig.verify_with_parallel_config()` 明确禁止 LoRA 与 EPLB 同时使用，因为 EPLB 会移动 expert，而 LoRA 权重不会随 expert rebalance 迁移。

---

## 16. 性能和显存开销在哪里

启用 LoRA + 量化后，base model 显存会因量化降低，但 LoRA 仍会增加额外资源：

```text
1. 每个 LoRA-wrapped layer 预分配 lora_a_stacked / lora_b_stacked；
2. 大小与 max_loras、max_lora_rank、max_expert_lora_rank、target modules、hidden sizes 有关；
3. 每轮 forward 额外执行 LoRA shrink / expand 或 add_lora_linear；
4. batch 内 active LoRA 数会影响 LoRA kernel metadata / graph capture；
5. CPU cache 还保存已注册 adapter 的 LoRAModel 权重。
```

关键配置：

```text
max_loras：
  GPU 同时活跃 LoRA slot 数，直接影响预分配 LoRA buffer。

max_lora_rank：
  每个 LoRA slot 的最大 rank，直接影响 A/B buffer 宽度。

max_expert_lora_rank：
  单独限制 routed MoE expert 的 slot rank，默认跟随 max_lora_rank。

max_cpu_loras：
  CPU 侧最多缓存多少 LoRAModel。

target_modules：
  限制哪些 module 注入 LoRA，可降低开销。

specialize_active_lora：
  可能提升运行性能，但增加图捕获数量和启动/内存成本。
```

---

## 17. 常见误区

### 17.1 base model 量化是否表示 LoRA adapter 也量化？

不是。

base model 的权重由 quantization backend 管理；LoRA A/B 由 `LoRAConfig.lora_dtype` 控制，通常是 fp16/bf16。

### 17.2 某量化方式支持普通 forward，是否一定支持 LoRA？

不一定。

还要看：

```text
- 最终 layer 类型是否能被 LoRA wrapper 替换；
- wrapper 是否能找到 base layer device；
- quant_method.apply() 输出是否能被 LoRA delta 原地或非原地相加；
- 平台是否支持对应 LoRA kernel；
- MoE experts kernel 是否 supports_lora()。
```

### 17.3 LoRA 会不会反量化 base weight 再相加？

从当前主路径看，不会。

LoRA wrapper 只调用：

```text
base_layer.quant_method.apply(...)
```

拿到 base output 后加 LoRA delta。它不直接读取、反量化、修改 base quantized weight。

### 17.4 LoRA rank 越大是否只影响 adapter 文件大小？

不是。

`max_lora_rank` / `max_expert_lora_rank` 会影响：

```text
- LoRA slot 预分配大小；
- LoRA shrink/expand kernel 的计算量；
- CUDA graph / profiling 覆盖的内存；
- TP fully sharded 下 rank 切分合法性。
```

### 17.5 量化节省的显存是否会被 LoRA 完全抵消？

通常不会完全抵消，但取决于：

```text
max_loras × max_lora_rank × target_modules × hidden size
```

如果 `max_loras` 和 `max_lora_rank` 设置过大，LoRA buffer 和 CPU cache 会成为明显开销。

---

## 18. 调试时看哪些位置

### 18.1 确认 LoRA 是否启用

看：

```text
VllmConfig.lora_config 是否为 None
```

模型加载时：

```python
if self.lora_config:
    self.model = self.load_lora_model(self.model, self.vllm_config, self.device)
```

### 18.2 确认 base layer 是否量化

看对应 LinearBase 的：

```text
base_layer.quant_method
base_layer.quant_config
```

### 18.3 确认 LoRA 是否包住了 layer

看 LoRAModelManager：

```text
self.modules: dict[str, BaseLayerWithLoRA]
```

### 18.4 确认 adapter 是否 active

看：

```text
lora_index_to_id
_active_adapters
```

### 18.5 确认 token 使用哪个 LoRA

看 `vllm/v1/worker/gpu/lora_utils.py` 中 `LoraState.make_lora_inputs()` 生成的：

```text
prompt_lora_mapping
token_lora_mapping
active_lora_requests
```

---

## 19. 最小心智模型

LoRA 与量化共存可以分成三层：

```text
第一层：base quantization
  LinearBase.quant_method 决定 base layer 如何使用低 bit / packed / fp8 权重计算 output。

第二层：LoRA adapter
  LoRA A/B 以 lora_dtype 保存，按 adapter slot 预分配并在激活时写入。

第三层：runtime mapping
  LoRAMapping 告诉 punica wrapper 每个 token 用哪个 LoRA slot，
  LoRA wrapper 把 delta 加到 base output 上。
```

如果只记住一句话：

```text
量化和 LoRA 在 vLLM 里不是互相替代的机制：量化压缩并执行 base layer，LoRA 以额外低秩权重计算 delta，二者在 LoRA-wrapped layer 的 forward 中通过 base output + LoRA delta 汇合。
```
