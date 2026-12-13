# 02. 用户量化配置如何变成 QuantizationConfig？

源码位置：

- `vllm/engine/arg_utils.py`
- `vllm/config/model.py`
- `vllm/config/quantization.py`
- `vllm/config/vllm.py`
- `vllm/config/cache.py`
- `vllm/config/load.py`
- `vllm/model_executor/model_loader/weight_utils.py`
- `vllm/model_executor/model_loader/utils.py`
- `vllm/model_executor/layers/quantization/__init__.py`
- `vllm/model_executor/layers/quantization/base_config.py`
- `vllm/platforms/interface.py`

本问题只关注：用户传入的 `--quantization`、`--quantization-config`、checkpoint 自带 `quantization_config` / `compression_config`、`load_format`、`kv_cache_dtype` 如何在配置阶段被解析和校验，最终变成 `VllmConfig.quant_config`。至于 `quant_config` 如何作用到 Linear / MoE / Attention，在后续专题展开。

---

## 1. 一句话回答

用户量化配置会先进入 `EngineArgs`，再写入 `ModelConfig`，由 `ModelConfig._verify_quantization()` 确定量化方法名，最后由 `VllmConfig._get_quantization_config()` 调用 `get_quant_config()` 读取 checkpoint / 用户配置并构造具体 `QuantizationConfig` 对象。

最小链路是：

```text
CLI / API / checkpoint metadata
  → EngineArgs
  → resolve_quantization_config()
  → ModelConfig.quantization / ModelConfig.quantization_config
  → ModelConfig._verify_quantization()
  → VllmConfig._get_quantization_config()
  → get_quant_config()
  → get_quantization_config(method).from_config(...)
  → VllmConfig.quant_config
```

三个关键层次：

```text
ModelConfig.quantization：
  方法名字符串，例如 awq / gptq / fp8 / online。

ModelConfig.quantization_config：
  用户侧在线量化配置，类型可以是 QuantizationConfigArgs。

VllmConfig.quant_config：
  真正传给模型和 layer 的 QuantizationConfig 实例。
```

---

## 2. 配置阶段的对象关系

```text
EngineArgs
  ├─ quantization
  ├─ quantization_config
  ├─ load_format
  ├─ kv_cache_dtype
  └─ kv_cache_dtype_skip_layers
       ↓
ModelConfig
  ├─ quantization
  ├─ quantization_config
  └─ allow_deprecated_quantization
       ↓
CacheConfig
  ├─ cache_dtype
  └─ kv_cache_dtype_skip_layers
       ↓
LoadConfig
  └─ load_format
       ↓
VllmConfig
  └─ quant_config
```

这说明：

```text
权重量化配置、KV cache dtype 配置、权重加载格式配置，是三条相关但不同的配置线。
```

---

## 3. EngineArgs：用户配置从哪里进入

`EngineArgs` 中和量化相关的字段包括：

```text
quantization
quantization_config
load_format
kv_cache_dtype
kv_cache_dtype_skip_layers
```

它们分别对应 `EngineArgs.quantization`、`EngineArgs.quantization_config`、`EngineArgs.load_format`、`EngineArgs.kv_cache_dtype`、`EngineArgs.kv_cache_dtype_skip_layers`。

### 3.1 先解析在线量化配置

`EngineArgs.__post_init__()` 会调用 `resolve_quantization_config`：

```python
self.quantization_config = resolve_quantization_config(
    self.quantization, self.quantization_config
)
```

这一步只处理：

```text
--quantization 的在线量化 shorthand
--quantization-config 的用户侧覆盖规则
```

它不会读取 checkpoint 文件。

### 3.2 再创建 ModelConfig / CacheConfig / LoadConfig

`EngineArgs.create_model_config()` 创建 `ModelConfig` 时会传入：

```text
quantization
quantization_config
allow_deprecated_quantization
```

创建 `CacheConfig` 前，会先解析：

```python
resolve_kv_cache_dtype_string(self.kv_cache_dtype, model_config)
```

这一步把用户侧 `--kv-cache-dtype auto` 解析成更明确的 cache dtype。

---

## 4. `resolve_quantization_config()` 做什么

入口在 `vllm/config/quantization.py` 的 `resolve_quantization_config()`。

它处理的是用户侧在线量化配置。

### 4.1 QuantSpec / QuantizationConfigArgs

核心结构：

```text
QuantSpec：
  weight
  activation
  hadamard_size

QuantizationConfigArgs：
  linear
  moe
  ignore
  targets
```

`linear` 应用于 `LinearBase`，`moe` 应用于 `FusedMoEFactory` / `RoutedExperts`，`ignore` 用来跳过指定 layer，`targets` 提供按层名的在线量化覆盖（与 `linear` / `moe` 互斥）。

`QuantSpec` 记录显式设置的字段（`fields_set`）：未设置和显式 `null` 语义不同，`activation: null` 表示“不做激活量化”。

### 4.2 在线量化 shorthand

`_ONLINE_SHORTHANDS` 支持的 shorthand：

```text
fp8_per_tensor
fp8_per_block
fp8_per_channel
mxfp8
mxfp4
mxfp4_hadamard32
int8_per_channel_weight_only
nvfp4_per_token
nvfp4_weight_only
lut_b_moe
```

另外 `online` 表示“完全依赖 quantization_config 提供规则”。

例如：

```text
--quantization fp8_per_tensor
```

会展开成：

```text
QuantizationConfigArgs(
  linear=QuantSpec(weight=kFp8StaticTensorSym),
  moe=QuantSpec(weight=kFp8StaticTensorSym),
)
```

### 4.3 合并规则

`resolve_quantization_config()` 的规则：

```text
1. 如果 quantization 是传统 checkpoint 方法：
   - 没有 quantization_config 时返回 None；
   - 有 quantization_config 时把它转成 QuantizationConfigArgs 返回（用于在 checkpoint 方法之上做在线叠加）。

2. 如果 quantization 是在线量化 shorthand：
   - 先生成 base QuantizationConfigArgs。

3. 如果同时传了 quantization_config：
   - 用户显式字段覆盖 shorthand（merge_quantization_config）；
   - 未显式字段继承 shorthand。

4. 如果 quantization 是 mxfp4 / mxfp8 这类延迟 shorthand：
   - 只有当模型被确认未量化时才合并 shorthand 默认值，避免误量化 checkpoint 跳过的层。
```

这一步输出的是：

```text
ModelConfig.quantization_config
```

而不是最终的 `QuantizationConfig` 对象。

---

## 5. ModelConfig：确定量化方法名

`ModelConfig` 里保存：

```python
quantization: QuantizationMethods | str | None = None
quantization_config: dict[str, Any] | QuantizationConfigArgs | None = None
allow_deprecated_quantization: bool = False
```

`quantization` 会由 `validate_quantization_before()` 统一成小写。

### 5.1 checkpoint 自带量化配置

`ModelConfig._verify_quantization()` 会读取：

```python
quant_cfg = self.model_arch_config.quantization_config
```

如果 checkpoint 有：

```json
{
  "quantization_config": {
    "quant_method": "awq"
  }
}
```

且用户没有显式传 `--quantization`，则 vLLM 会把：

```text
self.quantization = quant_method
```

如果用户传入的 `--quantization` 和 checkpoint 的 `quant_method` 不一致，会报错。

### 5.2 override_quantization_method

有些 checkpoint 的 `quant_method` 只是存储格式，vLLM 运行时可能要改成更合适的方法。

`_verify_quantization()` 会遍历若干量化 config，并调用：

```python
method.override_quantization_method(
    quant_cfg, self.quantization, hf_config=self.hf_config
)
```

优先顺序由 `overrides` 列表决定。典型原因：

```text
GPTQ checkpoint 可能改用 gptq_marlin；
AWQ checkpoint 可能改用 awq_marlin；
ModelOpt / MXFP4 / DeepSeek V4 FP8 / Inkling2 需要特殊识别；
用户指定 humming 时要优先走 humming。
```

### 5.3 方法名校验

`_verify_quantization()` 会检查：

```text
1. 是否在 QUANTIZATION_METHODS 中；
2. 当前 platform 是否支持（current_platform.verify_quantization）；
3. 是否是 deprecated quantization（DEPRECATED_QUANTIZATION_METHODS）。
```

其中平台校验在存在在线权重量化叠加时会延迟，交由具体 layer 选择后再校验。

这一步完成后，`ModelConfig.quantization` 才是 vLLM 认可的方法名。

---

## 6. QuantizationMethods 注册表

方法名列表在 `vllm/model_executor/layers/quantization/__init__.py` 的 `QuantizationMethods` / `QUANTIZATION_METHODS`。

常见方法包括：

```text
awq / auto_awq / awq_marlin
auto_gptq / gptq / gptq_marlin
fp8 / w4afp8 / fbgemm_fp8
compressed-tensors
modelopt / modelopt_fp4 / modelopt_mxfp8 / modelopt_int8 / modelopt_mixed
quark / torchao / inc / experts_int8 / moe_wna16
mxfp4 / gpt_oss_mxfp4 / deepseek_v4_fp8 / inkling2 / humming
online / fp8_per_tensor / fp8_per_block / fp8_per_channel / mxfp8 / mxfp4
int8_per_channel_weight_only / nvfp4_per_token / nvfp4_weight_only / lut_b_moe / mxfp4_hadamard32
```

字符串到配置类的映射在：

```python
get_quantization_config(quantization)
```

例如：

```text
"awq" / "auto_awq" / "awq_marlin" → AutoAWQConfig
"gptq" / "auto_gptq" / "gptq_marlin" → AutoGPTQConfig
"fp8"                             → Fp8Config
"compressed-tensors"              → CompressedTensorsConfig
"mxfp8"                           → ModelOptMxFp8Config
"mxfp4"                           → Mxfp4Config
"online"                          → OnlineQuantizationConfig
```

在线 shorthand（如 `fp8_per_tensor`）通过 `method_to_config.setdefault(...)` 注册为 `OnlineQuantizationConfig`。

---

## 7. VllmConfig：构造真正的 quant_config

`VllmConfig` 上有：

```python
quant_config: QuantizationConfig | None = None
```

`VllmConfig.__post_init__()` 会调用：

```python
VllmConfig._get_quantization_config(model_config, load_config)
```

### 7.1 _get_quantization_config 流程

入口：`VllmConfig._get_quantization_config()`。

它做：

```text
1. 如果 model_config.quantization is None：
   返回 None。

2. 调用 get_quant_config(model_config, load_config)：
   构造 QuantizationConfig 实例。

3. 获取当前 device capability。

4. 校验 capability >= quant_config.get_min_capability()。

5. 校验 model_config.dtype in quant_config.get_supported_act_dtypes()。

6. 调用 quant_config.maybe_update_config(model_name, hf_config, revision)。

7. 返回 quant_config。
```

这一步之后，`VllmConfig.quant_config` 才真正可供模型初始化使用。

---

## 8. get_quant_config 如何读取配置

`get_quant_config()` 定义在 `vllm/model_executor/model_loader/weight_utils.py`。

它先用方法名找到配置类：

```python
quant_cls = get_quantization_config(model_config.quantization)
```

然后按优先级读取配置。

### 8.1 HF config / compression_config

优先读取：

```text
model_config.hf_config.quantization_config
model_config.hf_config.text_config.quantization_config
model_config.hf_config.compression_config
```

如果存在且完整：

```python
return make_checkpoint_config(hf_quant_config)
```

`make_checkpoint_config()` 内部会调用 `quant_cls.from_config(hf_quant_config)`，并在有在线量化配置时叠加 `OnlineQuantizationConfig`。

compressed-tensors 会额外补：

```text
total_num_heads
total_num_kv_heads
```

用于 TP-aware attention scale 加载（条件是 `quant_method == "compressed-tensors"` 且存在 `config_groups`）。

### 8.2 hf_overrides

如果 HF config 不足，会尝试：

```text
hf_overrides["quantization_config_file"]
hf_overrides["quantization_config_dict_json"]
```

分别走 `quant_cls.from_config_file(...)` / `quant_cls.from_config_dict_json(...)`。

### 8.3 在线量化

如果 `model_config.quantization_config` 不为空，且 `quant_cls` 是 `OnlineQuantizationConfig`，会校验每个 spec 至少设置了 weight key，然后构造：

```python
quant_cls(args=model_config.quantization_config)
```

注释说明：

```text
Online quantization doesn't read from checkpoint configs - it quantizes fp16/bf16 weights on the fly during loading.
```

### 8.4 量化配置文件

最后尝试在模型目录找量化方法声明的配置文件：

```python
quant_cls.get_config_filenames()
```

例如 GPTQ 通常查找：

```text
quantize_config.json
```

如果 `get_config_filenames()` 为空，`fp8` 会提示改用 `fp8_per_tensor`，在线 shorthand 会直接构造 `OnlineQuantizationConfig`，否则返回 `quant_cls()` 默认实例。

---

## 9. QuantizationConfig 抽象负责什么

抽象类在 `vllm/model_executor/layers/quantization/base_config.py` 的 `QuantizationConfig`。

它负责描述某个量化方法的配置和能力：

```text
get_name()
  返回方法名。

get_supported_act_dtypes()
  返回支持的 activation dtype。

get_min_capability()
  返回最低 GPU capability。

get_config_filenames()
  返回量化配置文件名。

from_config(config)
  从 checkpoint / json 配置构造对象。

override_quantization_method(...)
  根据 checkpoint 元数据修正最终方法名。

get_quant_method(layer, prefix)
  为具体 layer 选择 quant_method。

get_cache_scale_mapper()
  提供 KV cache scale 名称映射。

maybe_update_config(...)
  根据模型名 / HF config 做后处理更新。
```

本文只说明这些接口如何在配置阶段被构造；具体 `get_quant_method()` 如何影响 Linear / MoE / Attention，见 `04_quantized_linear_layers.md`、`07_kv_cache_quantization.md`、`09_moe_quantization.md`。

---

## 10. load_format 和 quantization 的边界

`LoadConfig.load_format` 在 `vllm/config/load.py` 的 `LoadConfig`。

它控制“用什么 loader / 文件格式读权重”，例如：

```text
auto
hf
dummy
fastsafetensors
instanttensor
ipc_cache
mistral
modelexpress
npcache
pt
runai_streamer
runai_streamer_sharded
safetensors
sharded_state
tensorizer
```

它不是量化方法本身。

边界是：

```text
load_format：
  怎么读文件。

quantization：
  读出来的 tensor 如何解释、如何创建参数、如何后处理、forward 用哪个 kernel。
```

典型组合：

```text
load_format=safetensors + quantization=gptq
  → DefaultModelLoader 读 safetensors；
  → AutoGPTQConfig 解释 qweight / scales / qzeros。

load_format=sharded_state + quantization=awq
  → ShardedStateLoader 直接读本 rank 已切分好的 shard；
  → AutoAWQConfig 解释 qweight / qzeros / scales。
```

权重加载细节见：`03_weight_loading_and_param_mapping.md`。

---

## 11. kv_cache_dtype 是另一条配置线

`kv_cache_dtype` 最终进入：

```text
CacheConfig.cache_dtype
```

它控制的是 KV cache 存储格式，不等同于 `ModelConfig.quantization`。

```text
quantization：
  控制权重 / activation / MoE / layer quant method。

kv_cache_dtype：
  控制推理时历史 K/V cache 的 dtype / quant mode。
```

`CacheConfig` 还包含：

```text
kv_cache_dtype_skip_layers
```

用于跳过指定 layer 的 KV cache 量化。

KV cache 量化的完整机制见：`07_kv_cache_quantization.md`。

---

## 12. 几种典型配置路径

### 12.1 不启用权重量化

```text
用户不传 --quantization
checkpoint 没有 quantization_config
  → ModelConfig.quantization = None
  → VllmConfig.quant_config = None
```

结果：layer 使用未量化 method。

### 12.2 checkpoint 自带量化配置

```text
config.json.quantization_config.quant_method = "awq"
  → ModelConfig._verify_quantization() 推断 quantization
  → get_quant_config() 读取 HF quantization_config
  → AutoAWQConfig.from_config(...)
  → VllmConfig.quant_config
```

### 12.3 用户显式指定 checkpoint 量化方法

```text
--quantization gptq
  → ModelConfig.quantization = "gptq"
  → 如果 checkpoint 标注不匹配则报错
  → get_quant_config() 读取 GPTQ 配置
  → AutoGPTQConfig
```

### 12.4 用户启用在线量化

```text
--quantization fp8_per_tensor
  → resolve_quantization_config()
  → QuantizationConfigArgs
  → get_quant_config()
  → OnlineQuantizationConfig(args)
```

### 12.5 用户只量化 KV cache

```text
--kv-cache-dtype fp8
  → CacheConfig.cache_dtype = fp8
  → ModelConfig.quantization 可以仍然是 None
```

这说明 KV cache 可以独立量化，不要求权重量化。

---

## 13. 调试时看哪些配置位置

```text
用户参数是否进入：
  EngineArgs.__post_init__
  EngineArgs.create_model_config
  resolve_kv_cache_dtype_string

方法名为什么变成某个值：
  ModelConfig._verify_quantization
  QuantizationConfig.override_quantization_method
  quant_method 与 checkpoint 不一致的报错

最终 QuantizationConfig 对象是什么：
  VllmConfig._get_quantization_config
  get_quant_config
  get_quantization_config

KV cache dtype 为什么是某个值：
  CacheConfig.cache_dtype
  CacheConfig._validate_cache_dtype
  resolve_kv_cache_dtype_string
```

---

## 14. 容易混淆的点

### 14.1 `ModelConfig.quantization` 是 QuantizationConfig 吗？

不是。它只是方法名字符串。

真正对象是：

```text
VllmConfig.quant_config
```

### 14.2 `quantization_config` 是否总来自用户？

不是。

```text
HF config 的 quantization_config：
  checkpoint 自带量化元数据。

ModelConfig.quantization_config：
  用户侧在线量化配置。
```

### 14.3 `load_format` 是否等于量化方法？

不是。`load_format` 决定怎么读文件，`quantization` 决定怎么解释和执行权重。

### 14.4 `kv_cache_dtype=auto` 是否一定不量化 KV cache？

不一定。`auto` 可能从模型量化元数据推断出 FP8 / NVFP4 等 KV cache dtype。

---

## 15. 最小心智模型

```text
EngineArgs：
  收集用户输入。

ModelConfig：
  确定量化方法名，并和 checkpoint metadata 对齐。

VllmConfig：
  构造真正的 QuantizationConfig 对象，并校验平台 / dtype。

QuantizationConfig：
  后续供模型 layer 查询 quant_method。
```

一句话总结：

```text
02 这篇只解释“配置如何变成 QuantizationConfig”；至于 QuantizationConfig 如何创建参数、加载权重和调用 kernel，交给后续 layer / loader / backend 专题展开。
```
