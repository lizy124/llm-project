# 06. 权重加载和量化如何接入？

源码位置：

- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu_worker.py`
- `vllm/model_executor/model_loader/__init__.py`
- `vllm/model_executor/model_loader/base_loader.py`
- `vllm/model_executor/model_loader/default_loader.py`
- `vllm/model_executor/model_loader/dummy_loader.py`
- `vllm/model_executor/model_loader/ipc_weight_cache_loader.py`
- `vllm/model_executor/model_loader/sharded_state_loader.py`
- `vllm/model_executor/model_loader/tensorizer_loader.py`
- `vllm/model_executor/model_loader/weight_utils.py`
- `vllm/model_executor/model_loader/ep_weight_filter.py`
- `vllm/model_executor/model_loader/utils.py`
- `vllm/model_executor/models/utils.py`
- `vllm/model_executor/models/llama.py`
- `vllm/model_executor/layers/linear.py`
- `vllm/model_executor/layers/quantization/__init__.py`
- `vllm/model_executor/layers/quantization/base_config.py`
- `vllm/config/vllm.py`
- `vllm/config/quantization.py`

本问题关注：模型实例创建后，vLLM 如何根据 `LoadConfig` 选择 loader，如何查找和下载权重文件，如何把 checkpoint tensor 迭代成 `(name, tensor)`，如何映射到 vLLM 模型参数，以及量化配置如何影响模型层创建、参数形状、权重切片、后处理和最终 kernel 调用。

---

## 0. 梳理规划

本篇按“谁触发加载 → 选择哪个 loader → 权重文件如何变成 tensor 流 → tensor 流如何进入模型参数 → 量化如何改变这一切”的顺序梳理。

要回答的问题分成 10 组：

```text
1. 权重加载在 V1 执行链路的哪里触发？
2. LoadConfig.load_format 如何决定 ModelLoader？
3. BaseModelLoader.load_model() 的固定流程是什么？
4. DefaultModelLoader 如何查找、下载、过滤权重文件？
5. safetensors / pt / fastsafetensors / instanttensor iterator 如何产出权重？
6. model.load_weights() 如何把 checkpoint 名称映射到 vLLM 参数？
7. QKV / GateUp 这类 fused 参数如何加载？
8. quant_config 在哪里生成并校验？
9. Linear / MoE 等层如何根据 quant_config 创建量化参数和 quant_method？
10. 权重加载后，量化方法如何做 repack / online quant / kernel 格式转换？
```

阅读顺序建议：

```text
01_config_entry_and_engine_args.md
  → 02_vllm_config_aggregation.md
  → 04_load_config_and_model_loader.md
  → 06_weight_loading_and_quantization.md
  → executor_worker_model_runner/03_model_runner_role.md
```

---

## 1. 一句话回答

权重加载是 `ModelLoader` 把外部 checkpoint 的 `(weight_name, tensor)` 流映射进 vLLM 模型参数的过程；量化会改变“参数怎么创建、tensor 怎么切片、加载后怎么 repack、forward 时用哪个 quant_method/kernel”。

最小主线是：

```text
GPUModelRunner.load_model()
  → get_model_loader(load_config)
  → BaseModelLoader.load_model()
  → initialize_model(vllm_config)
  → loader.load_weights(model, model_config)
  → weights_iterator: Iterable[(name, tensor)]
  → model.load_weights(weights)
  → param.weight_loader(...)
  → process_weights_after_loading()
  → model.eval()
```

量化主线是：

```text
EngineArgs.quantization / quantization_config
  → ModelConfig.quantization / quantization_config
  → VllmConfig.__post_init__()
  → VllmConfig._get_quantization_config()
  → vllm_config.quant_config
  → initialize_model() / configure_quant_config()
  → resolve_quant_method(quant_config, layer, prefix)
  → quant_method.create_weights()
  → quant_method.apply() / process_weights_after_loading()
```

一句话压缩：

```text
LoadConfig 决定怎么读 checkpoint，QuantizationConfig 决定 checkpoint tensor 被解释成什么参数和用什么 kernel 跑。
```

---

## 2. 权重加载在哪里触发

V1 GPU 路径的触发点是 `GPUModelRunner.load_model()`，位于 `vllm/v1/worker/gpu/model_runner.py`。

核心代码是：

```python
if model is None and load_dummy_weights:
    self.load_config.load_format = "dummy"
self.eplb.prepare_load()
with DeviceMemoryProfiler() as m:
    model_loader = get_model_loader(self.vllm_config.load_config)
    self.model = model or model_loader.load_model(
        vllm_config=self.vllm_config,
        model_config=self.vllm_config.model_config,
    )
```

加载链路是：

```text
Worker.load_model()
  → ModelRunner.load_model()
  → get_model_loader(load_config)
  → loader.load_model(vllm_config, model_config)
```

加载完成后，`GPUModelRunner.load_model()` 还会继续处理：

```text
LoRA 包装（self.load_lora_model）；
EAGLE3 auxiliary hidden state 层配置；
DraftModelSpeculator 的 draft 模型加载；
MoE / EPLB 状态注册与异步 loop；
PP 非首 stage 的 intermediate tensors 分配；
offloader post_init；
stock torch compile。
```

也就是说，权重加载不是孤立阶段，而是模型进入可执行状态前的核心初始化阶段。

---

## 3. LoadConfig 如何选择 ModelLoader

入口函数是：

```python
def get_model_loader(load_config: LoadConfig) -> BaseModelLoader:
```

其中 `get_model_loader_cls()` 根据 `load_config.load_format` 查表：

```python
_LOAD_FORMAT_TO_MODEL_LOADER: dict[str, type[BaseModelLoader]] = {
    "auto": DefaultModelLoader,
    "hf": DefaultModelLoader,
    "dummy": DummyModelLoader,
    "fastsafetensors": DefaultModelLoader,
    "instanttensor": DefaultModelLoader,
    "ipc_cache": IpcWeightCacheLoader,
    "mistral": DefaultModelLoader,
    "modelexpress": ModelExpressModelLoader,
    "npcache": DefaultModelLoader,
    "pt": DefaultModelLoader,
    "runai_streamer": RunaiModelStreamerLoader,
    "runai_streamer_sharded": ShardedStateLoader,
    "safetensors": DefaultModelLoader,
    "sharded_state": ShardedStateLoader,
    "tensorizer": TensorizerLoader,
}
```

因此常见格式含义是：

```text
auto / hf / safetensors / pt / npcache / mistral：DefaultModelLoader；
fastsafetensors / instanttensor：仍走 DefaultModelLoader，但 iterator 不同；
sharded_state / runai_streamer_sharded：ShardedStateLoader；
tensorizer：TensorizerLoader；
dummy：DummyModelLoader；
ipc_cache：IpcWeightCacheLoader（从本地 preload daemon 的权重缓存取已后处理权重）；
modelexpress / runai_streamer：专用 loader。
```

`get_model()` 只是一个轻包装：

```python
loader = get_model_loader(load_config or vllm_config.load_config)
return loader.load_model(
    vllm_config=vllm_config, model_config=model_config, prefix=prefix
)
```

---

## 4. BaseModelLoader 的固定流程

所有 loader 都继承 `BaseModelLoader`，定义在 `vllm/model_executor/model_loader/base_loader.py`。

它定义两个抽象方法：

```python
def download_model(self, model_config: ModelConfig) -> None

def load_weights(self, model: nn.Module, model_config: ModelConfig) -> None
```

真正的模板方法是 `BaseModelLoader.load_model()`：

```python
with set_default_torch_dtype(model_config.dtype):
    with target_device:
        model = self.create_model(
            vllm_config=vllm_config,
            model_config=model_config,
            prefix=prefix,
        )

    self.load_weights(model, model_config)

    if _has_online_quant(model):
        finalize_layerwise_processing(model, model_config)

    process_weights_after_loading(model, model_config, target_device)

model = model.eval()
bind_model_loader(model, self)
return model
```

其中 `create_model()` 负责：

```text
initialize_model()：创建模型结构和空参数；
log_online_quantization()：打印在线量化层信息；
log_model_inspection()：按需打印模型结构。
```

这个模板说明了几个关键边界：

```text
initialize_model()：只创建模型结构和空参数；
loader.load_weights()：把 checkpoint tensor 加进参数；
finalize_layerwise_processing()：online quant 场景的 layer-wise 处理；
process_weights_after_loading()：量化 repack、attention 后处理、torchao reload 元信息；
model.eval()：返回可推理模型；
bind_model_loader()：记录模型由哪个 loader 加载，供后续 reload 使用。
```

---

## 5. 模型实例如何创建，quant_config 如何传进去

模型初始化函数是：

```python
def initialize_model(
    vllm_config: VllmConfig,
    *,
    prefix: str = "",
    model_class: type[nn.Module] | None = None,
    model_config: ModelConfig | None = None,
) -> nn.Module:
```

它先解析模型架构：

```python
if model_class is None:
    model_class, _ = get_model_architecture(model_config)
model_class = as_expert_substitution_model(model_class, model_config)
```

如果 `vllm_config.quant_config` 存在，会先配置量化映射：

```python
if vllm_config.quant_config is not None:
    configure_quant_config(vllm_config.quant_config, model_class)
```

新式模型类会直接接收完整 `VllmConfig`：

```python
with set_current_vllm_config(vllm_config, check_compile=True, prefix=prefix):
    model = model_class(vllm_config=vllm_config, prefix=prefix)
    record_metadata_for_reloading(model)
    return model
```

这意味着模型内部可以读取：

```text
vllm_config.model_config
vllm_config.cache_config
vllm_config.parallel_config
vllm_config.load_config
vllm_config.quant_config
vllm_config.lora_config
vllm_config.compilation_config
```

如果模型类仍是旧式签名（`__init__` 不接收 `vllm_config` 和 `prefix`），`initialize_model()` 会发出 `DeprecationWarning`，并按参数名尝试回填 `config`、`cache_config`、`quant_config`、`lora_config`、`scheduler_config`。

以 LLaMA 为例，`LlamaForCausalLM.__init__()` 直接取：

```python
config = vllm_config.model_config.hf_config
quant_config = vllm_config.quant_config
```

然后创建 `ParallelLMHead(..., quant_config=quant_config)`，内部 LLaMA 层也会把 `quant_config` 继续传给 attention / MLP 里的 Linear 层。

---

## 6. DefaultModelLoader 如何准备权重文件

`DefaultModelLoader` 是最常用的 loader，定义在 `vllm/model_executor/model_loader/default_loader.py`。

### 6.1 _prepare_weights() 的职责

```python
def _prepare_weights(
    self,
    model_name_or_path: str,
    subfolder: str | None,
    revision: str | None,
    fall_back_to_pt: bool,
    allow_patterns_overrides: list[str] | None,
) -> tuple[str, list[str], bool, str]:
    """Prepare weights for the model.

    If the model is not local, it will be downloaded."""
```

它主要做：

```text
1. ModelScope 下载替换；
2. 判断 model_name_or_path 是否本地目录；
3. 根据 load_format 决定 allow_patterns；
4. 非本地模型从 HuggingFace 下载；
5. 本地模型直接 glob 查找；
6. safetensors 场景下载/使用 index 文件过滤重复 shard；
7. pt/bin 场景过滤训练用文件；
8. 找不到任何权重就报错。
```

### 6.2 load_format 到文件模式的映射

`_prepare_weights()` 中的规则是：

```text
load_format == "auto"：
  如果 repo 里有 consolidated*.safetensors，按 mistral；否则按 hf。

load_format == "hf"：
  allow_patterns = ["*.safetensors", "*.bin"]

load_format in {"safetensors", "fastsafetensors", "instanttensor"}：
  allow_patterns = ["*.safetensors"]

load_format == "mistral"：
  allow_patterns = ["consolidated*.safetensors"]
  index_file = "consolidated.safetensors.index.json"

load_format == "pt"：
  allow_patterns = ["*.pt"]

load_format == "npcache"：
  allow_patterns = ["*.bin"]
```

如果 `fall_back_to_pt=True` 且当前不是显式 safetensors 格式，还会追加：

```text
*.pt
```

如果模型类提供 `allow_patterns_overrides`，会直接覆盖上述 patterns。

### 6.3 远程下载和本地查找

非本地模型会调用：

```python
hf_folder = download_weights_from_hf(
    model_name_or_path,
    self.load_config.download_dir,
    allow_patterns,
    revision,
    subfolder=subfolder,
    ignore_patterns=self.load_config.ignore_patterns,
)
```

本地模型则直接使用目录：

```python
hf_folder = model_name_or_path
```

之后按 pattern 查找：

```python
hf_weights_files += glob.glob(os.path.join(hf_folder, pattern))
```

### 6.4 safetensors index 过滤

safetensors 场景下，为避免同时加载 consolidated 和 sharded 文件，会用 index 过滤：

```python
hf_weights_files = filter_duplicate_safetensors_files(
    hf_weights_files, hf_folder, index_file
)
```

`filter_duplicate_safetensors_files()` 会读取 `model.safetensors.index.json` 里的 `weight_map`，只保留 index 中出现的文件。

### 6.5 非 safetensors 文件过滤

非 safetensors 场景会过滤训练态文件：

```text
training_args.bin
optimizer.bin
optimizer.pt
scheduler.pt
scaler.pt
```

对应函数是 `weight_utils.py` 中的 `filter_files_not_needed_for_inference()`。

---

## 7. HuggingFace 下载逻辑

下载函数是：

```python
def download_weights_from_hf(
    model_name_or_path,
    cache_dir,
    allow_patterns,
    revision=None,
    subfolder=None,
    ignore_patterns=None,
) -> str
```

它做几件事：

```text
1. 如果不是 HF offline，先尝试列 repo 文件；
2. 如果要下载 safetensors 且存在 index 文件，就只下载 weight_map 指向的 shard；
3. 否则选择第一个能匹配到文件的 allow_pattern；
4. 用文件锁避免多进程重复下载；
5. 调用 hf_api().snapshot_download()；
6. 如果当前 pattern 已经下载到权重，就不再尝试后续 pattern。
```

这说明 `DefaultModelLoader` 的“下载”不是简单拉整个 repo，而是尽量只拉推理需要的权重文件。

---

## 8. 权重 iterator 如何产出 `(name, tensor)`

`DefaultModelLoader._get_weights_iterator(source)` 是 iterator 选择点。它先调用 `_prepare_weights()` 得到：

```text
hf_folder
hf_weights_files
use_safetensors
index_file
```

然后根据格式选择 iterator：

```text
npcache                  → np_cache_weights_iterator()
fastsafetensors          → fastsafetensors_weights_iterator()
instanttensor            → instanttensor_weights_iterator()
safetensors 普通路径      → safetensors_weights_iterator()
safetensors 多线程        → multi_thread_safetensors_weights_iterator()
pt/bin 普通路径           → pt_weights_iterator()
pt/bin 多线程             → multi_thread_pt_weights_iterator()
```

此外，`--mm-encoder-only` 会先用 `filter_mm_encoder_only_safetensors_files()` 丢掉纯语言模型 shard；模型提供 `is_unused_checkpoint_weight` 时，会用 `filter_safetensors_files_by_weight_name()` 跳过只含无用权重的 shard。

最后它会给每个权重名加 source prefix：

```python
return ((source.prefix + name, tensor) for (name, tensor) in weights_iterator)
```

### 8.1 safetensors_weights_iterator

`safetensors_weights_iterator()` 定义在 `vllm/model_executor/model_loader/weight_utils.py`，输入是 safetensors shard 文件列表，输出是：

```text
yield name, param
```

普通路径：

```python
with safe_open(st_file, framework="pt") as f:
    for name in f.keys():
        if should_skip_weight(name, local_expert_ids):
            continue
        param = f.get_tensor(name)
        yield name, param
```

它还支持：

```text
eager：一次性读入整个 safetensors 文件；
torchao：从 flattened torchao tensor subclass 反扁平；
prefetch：网络文件系统且权重能放进 RAM 时预取；
local_expert_ids：EP 场景下读盘前跳过非本 rank expert 权重。
```

其中 `should_skip_weight()` 定义在 `vllm/model_executor/model_loader/ep_weight_filter.py`。

### 8.2 pt_weights_iterator

`pt_weights_iterator()` 逐个 `torch.load()` checkpoint shard：

```python
state = torch.load(bin_file, map_location=pt_load_map_location, weights_only=True)
yield from state.items()
del state
```

### 8.3 fastsafetensors / instanttensor

`fastsafetensors_weights_iterator()` 使用 `fastsafetensors.parallel_loader.ParallelLoader`，支持流水加载和 GDS fallback。

`instanttensor_weights_iterator()` 使用 `instanttensor`，要求 NVIDIA GPU，并支持 `local_expert_ids` 与 Engram 表 CPU offload。

---

## 9. DefaultModelLoader 如何调用模型 load_weights

`DefaultModelLoader.get_all_weights()` 先生成主权重 source：

```python
primary_weights = DefaultModelLoader.Source(
    model_config.model,
    model_config.revision,
    prefix="",
    fall_back_to_pt=getattr(model, "fall_back_to_pt_during_load", True),
    allow_patterns_overrides=getattr(model, "allow_patterns_overrides", None),
    is_unused_weight=getattr(model, "is_unused_checkpoint_weight", None),
)
yield from self._get_weights_iterator(primary_weights)
```

如果模型声明了 `secondary_weights`，还会继续加载第二来源：

```python
secondary_weights = getattr(model, "secondary_weights", ())
for source in secondary_weights:
    yield from self._get_weights_iterator(source)
```

真正加载权重前会先做两类过滤：

```python
self._init_ep_weight_filter(model, model_config)
self._init_mm_encoder_only_weight_filter(model, model_config)
loaded_weights = model.load_weights(self.get_all_weights(model_config, model))
```

其中 `_init_ep_weight_filter()` 只在 MoE + expert parallel + `enable_ep_weight_filter` 时启用，计算 `local_expert_ids`，让 iterator 在读取磁盘前跳过非本 rank 的 expert 权重。EP size/rank 的计算与 `FusedMoEParallelConfig` 一致：

```text
ep_size = dp_size * pcp_size * tp_size
ep_rank = dp_rank * pcp_size * tp_size + pcp_rank * tp_size + tp_rank
```

开启 EPLB 时，过滤器改用 `compute_eplb_local_expert_ids()` 按初始专家放置过滤；`enable_elastic_ep` 下会跳过过滤。

加载后会记录耗时，并在特定场景检查哪些参数没加载：

```text
默认只对非量化模型启用 loaded weights tracking；
量化模型因为有 online scale、postprocess 参数、checkpoint 辅助 tensor 等特殊项，默认不严格检查所有 parameter 都来自 checkpoint。
```

`track_weights_loading()` 会忽略 online quantization scale、postprocess 生成的参数，以及 `StackedColumnParallelLinear` 中缺失但允许由 padding 处理的 shard。

---

## 10. 模型 load_weights 如何映射参数

vLLM 模型一般有两种加载方式：

```text
1. 模型自己手写 load_weights()；
2. 使用 AutoWeightsLoader 通用递归加载器。
```

### 10.1 LLaMA 通过 WeightsMapper 处理 fused 参数映射

`LlamaModel` 展示了典型 fused 参数映射。当前实现不再手写 `stacked_params_mapping` 加载循环，而是在类级别声明 `hf_to_vllm_mapper`，再交给 `AutoWeightsLoader`。

它定义：

```python
hf_to_vllm_mapper = WeightsMapper(
    orig_to_new_stacked={
        ".q_proj": (".qkv_proj", "q"),
        ".k_proj": (".qkv_proj", "k"),
        ".v_proj": (".qkv_proj", "v"),
        ".gate_proj": (".gate_up_proj", 0),
        ".up_proj": (".gate_up_proj", 1),
    }
)
```

含义是：

```text
checkpoint 里的 q_proj / k_proj / v_proj
  → vLLM 模型里的 qkv_proj 一个 fused 参数

checkpoint 里的 gate_proj / up_proj
  → vLLM 模型里的 gate_up_proj 一个 fused 参数
```

加载流程是：

```python
def load_weights(self, weights):
    loader = AutoWeightsLoader(self)
    return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
```

`WeightsMapper.apply()` 会把映射后的 `shard_id` 挂到 tensor 上，后续由 `AutoWeightsLoader` 递归进入目标参数或目标子模块。

几个细节：

```text
rotary_emb.inv_freq / cos_cached / sin_cached 会由 AutoWeightsLoader.REMOVE_UNUSED_ROTARY_EMBEDS_MAPPER 跳过；
KV cache scale 名称与量化 checkpoint 权重名通过 quant_config.get_cache_scale_mapper() / get_checkpoint_weight_mapper() 统一映射；
GPTQ 多出来的 bias 由 AutoWeightsLoader 的 ignore_unexpected_suffixes 忽略；
PP 当前 rank 缺失的 StageMissingLayer / PPMissingLayer 会跳过；
fused 参数的 shard_id 由 WeightsMapper 写到 tensor.shard_id，再传给目标模块或参数的 weight_loader。
```

### 10.2 LlamaForCausalLM 使用 AutoWeightsLoader

外层 `LlamaForCausalLM.load_weights()` 使用通用加载器：

```python
def load_weights(self, weights):
    loader = AutoWeightsLoader(self)
    return loader.load_weights(weights)
```

tie word embeddings 的 `lm_head` 与 `embed_tokens` 指向同一个参数，`AutoWeightsLoader` 通过 `_get_tied_embedding_params()` 识别 aliased params，只加载第一个到达的名字，避免同一份存储被写两次。

### 10.3 AutoWeightsLoader 做什么

`AutoWeightsLoader` 定义在 `vllm/model_executor/models/utils.py`，构造参数是：

```python
def __init__(
    self,
    module: nn.Module,
    *,
    ignore_unexpected_prefixes: list[str] | None = None,
    ignore_unexpected_suffixes: list[str] | None = None,
) -> None:
```

它的目标是：

```text
递归遍历 module / child module / parameter；
遇到子 module 自己实现 load_weights() 就委托给它；
遇到 parameter 就调用 param.weight_loader 或 default_weight_loader；
支持 ignore_unexpected_prefixes / ignore_unexpected_suffixes；
支持 WeightsMapper 做名称改写，并通过 orig_to_new_stacked 携带 fused 参数 shard_id；
自动合并 quant_config.get_cache_scale_mapper() 和 get_checkpoint_weight_mapper()。
```

参数加载的关键代码是：

```python
weight_loader = getattr(param, "weight_loader", default_weight_loader)
weight_loader(param, weight_data)
```

递归加载模块的关键代码是：

```python
if module != self.module:
    module_load_weights = getattr(module, "load_weights", None)
    if callable(module_load_weights):
        loaded_params = module_load_weights(weights)
        ...
elif child_prefix in child_params:
    yield from self._load_param(prefix, child_params[child_prefix], child_weights)
```

最终入口是：

```python
def load_weights(self, weights, *, mapper: WeightsMapper | None = None) -> set[str]:
    self.ignore_unexpected_suffixes.append(".bias")
    mapper = mapper or WeightsMapper()
    ...
    weights = mapper.apply(weights)
    weights = self._filter_skipped(weights)
    return set(self._load_module("", self.module, weights))
```

### 10.4 WeightsMapper

`WeightsMapper` 用来把 checkpoint 名称改成 vLLM 模型名称，或忽略某些权重。

支持的映射方式包括：

```text
weights_transforms
orig_to_new_renaming
orig_to_new_regex
orig_to_new_substr
orig_to_new_prefix
orig_to_new_suffix
orig_to_new_stacked
```

如果某个映射目标是 `None`，对应权重会被忽略。`orig_to_new_stacked` 的值是 `(new_name, shard_id)`，用于把拆开的 HF 参数映射到 fused 参数并指定 shard。

---

## 11. param.weight_loader 从哪里来

权重最终不是简单 `param.data.copy_(tensor)`，而是经常走参数自己的 `weight_loader`。

### 11.1 LinearBase 选择 quant_method

`LinearBase.__init__()` 会根据 `quant_config` 选择线性层实现：

```python
if quant_config is None:
    self.quant_method = UnquantizedLinearMethod()
elif quant_method := resolve_quant_method(quant_config, self, prefix=prefix):
    self.quant_method = quant_method
else:
    raise ValueError("All linear layers should support quant method.")
```

`resolve_quant_method()` 定义在 `vllm/model_executor/layers/quantization/base_config.py`，负责把 checkpoint quant method 与配置的 online quantization 组合起来。

这一步决定了：

```text
参数如何创建；
参数是否 packed；
是否存在 scale / zero_point；
forward 调用哪个 apply；
加载后是否需要 process_weights_after_loading。
```

### 11.2 quant_method.create_weights() 创建参数并挂 weight_loader

未量化线性层的 `UnquantizedLinearMethod.create_weights()` 会创建 `ModelWeightParameter`：

```python
weight = ModelWeightParameter(
    data=torch.empty(
        sum(output_partition_sizes),
        input_size_per_partition,
        dtype=params_dtype,
    ),
    input_dim=1,
    output_dim=0,
    weight_loader=weight_loader,
)
layer.register_parameter("weight", weight)
set_weight_attrs(weight, extra_weight_attrs)
```

量化方法也实现同样接口，但创建的参数可能是：

```text
PackedColumnParameter
PackedvLLMParameter
BlockQuantScaleParameter
PerTensorScaleParameter
RowvLLMParameter
各种 scale / zero_point / group size 相关参数
```

这些参数的形状、packed_factor、packed_dim、input_dim、output_dim 都会影响加载时如何切片。

### 11.3 ColumnParallelLinear 的 weight_loader

`ColumnParallelLinear` 创建权重时会把 loader 传给 quant method：

```python
self.quant_method.create_weights(
    layer=self,
    input_size_per_partition=self.input_size_per_partition,
    output_partition_sizes=self.output_partition_sizes,
    input_size=self.input_size,
    output_size=self.output_size,
    params_dtype=self.params_dtype,
    weight_loader=(
        self.weight_loader_v2
        if self.quant_method.__class__.__name__ in WEIGHT_LOADER_V2_SUPPORTED
        else self.weight_loader
    ),
)
```

普通 `weight_loader()` 会按 TP rank 切 output 维：

```python
if output_dim is not None and not is_sharded_weight:
    shard_size = param_data.shape[output_dim]
    start_idx = self.tp_rank * shard_size
    loaded_weight = loaded_weight.narrow(output_dim, start_idx, shard_size)
param_data.copy_(loaded_weight)
```

`weight_loader_v2()` 则交给 `BasevLLMParameter`：

```python
param.load_column_parallel_weight(loaded_weight=loaded_weight)
```

### 11.4 MergedColumnParallelLinear 如何加载 fused 参数

`MergedColumnParallelLinear` 继承 `StackedColumnParallelLinear`，用于多个矩阵沿 output 维拼接，例如 GateUp。

它的 `weight_loader()` 接收 `loaded_shard_id`：

```python
def weight_loader(
    self,
    param: Parameter,
    loaded_weight: torch.Tensor,
    loaded_shard_id: tuple[int, ...] | int | None = None,
):
```

如果 checkpoint 已经 fused，`loaded_shard_id is None`；如果 checkpoint 是拆开的 `gate_proj` / `up_proj`，模型的 `load_weights()` 会传 `0` / `1`；如果是连续多个 shard 合并加载，还可以传 tuple。

它会处理：

```text
output_dim 切片；
TP rank 切片；
packed_dim / packed_factor 修正；
Marlin tile size 修正；
BlockQuantScaleParameter 的 block scale shard 修正；
per-tensor scale 标量加载到 fused array。
```

`StackedColumnParallelLinear` 还负责 `padding_size` 场景：对 padding 区域清零，并在 reload 时零填充。

### 11.5 QKVParallelLinear 如何加载 Q/K/V

`QKVParallelLinear` 继承 `StackedColumnParallelLinear`，专门处理 attention 里的 Q/K/V 拼接。

模型 checkpoint 通常是：

```text
q_proj.weight
k_proj.weight
v_proj.weight
```

vLLM 参数通常是：

```text
qkv_proj.weight
```

模型 `load_weights()` 会把 `shard_id` 传成：

```text
"q" / "k" / "v"
```

随后 `QKVParallelLinear.weight_loader()` 根据 shard id、TP rank、KV head 分布、packed_dim 等规则写入 `qkv_proj` 的对应位置。`weight_loader_v2()` 通过 `param.load_qkv_weight(...)` 完成同样工作。

---

## 12. quant_config 在哪里生成

量化入口参数来自 `EngineArgs`：

```text
quantization
quantization_config
allow_deprecated_quantization
```

在 `EngineArgs.__post_init__()` 里，会先解析用户传入的 online quant shorthand 和 `quantization_config`：

```python
self.quantization_config = resolve_quantization_config(
    self.quantization,
    self.quantization_config,
)
```

`resolve_quantization_config()` 定义在 `vllm/config/quantization.py`，它把 `--quantization` shorthand 和 `--quantization-config` 合并成 `QuantizationConfigArgs`。

当前 online shorthand 包括：

```text
fp8_per_tensor / fp8_per_block / fp8_per_channel
mxfp8 / mxfp4 / mxfp4_hadamard32
int8_per_channel_weight_only
nvfp4_per_token / nvfp4_weight_only
lut_b_moe
online（表示使用 quantization_config）
```

`_DEFERRED_ONLINE_SHORTHANDS`（`mxfp4`、`mxfp8`）只有在 checkpoint 没有量化元数据时才按 online 解释，避免覆盖预量化 checkpoint 的格式。

### 12.1 VllmConfig.__post_init__ 创建 quant_config

`VllmConfig.__post_init__()` 中，如果 `quant_config` 还没有设置，会根据 `model_config.quantization` 创建：

```python
if self.quant_config is None and self.model_config is not None:
    self.quant_config = VllmConfig._get_quantization_config(
        self.model_config, self.load_config
    )
```

实际创建函数是：

```python
quant_config = get_quant_config(model_config, load_config)
```

这里还会校验：

```text
当前 GPU capability >= quant_config.get_min_capability()；
model_config.dtype 在 quant_config.get_supported_act_dtypes() 里；
quant_config.maybe_update_config(model, hf_config=..., revision=...) 可按模型补充配置。
```

### 12.2 get_quant_config 如何读取量化配置

`get_quant_config()` 定义在 `vllm/model_executor/model_loader/weight_utils.py`。

它先根据 quantization 字符串找到配置类：

```python
quant_cls = get_quantization_config(model_config.quantization)
```

然后按优先级读取配置：

```text
1. HF config 里的 quantization_config；
2. HF text_config.quantization_config；
3. HF config 里的 compression_config；
4. hf_overrides["quantization_config_file"]；
5. hf_overrides["quantization_config_dict_json"]；
6. 纯 online quant 的 QuantizationConfigArgs；
7. 从模型目录下载/读取量化 json 文件；
8. 如果 quant method 没有 config 文件要求，则使用默认 quant_cls()；
9. 对 online shorthand 使用 _ONLINE_SHORTHANDS 合并后的默认配置。
```

如果 checkpoint 已有量化配置，同时用户又给了 `quantization_config`，`maybe_compose_online_quantization()` 会把用户配置挂到 `checkpoint_config.online_quantization_config`，让 checkpoint 量化方法作为主方法、online 配置作为补充。

### 12.3 quantization 字符串到 Config 类的注册表

`get_quantization_config()` 定义在 `vllm/model_executor/layers/quantization/__init__.py`。

`method_to_config` 当前包括：

```text
awq / awq_marlin / auto_awq
fp8 / w4afp8 / fbgemm_fp8
modelopt / modelopt_fp4 / modelopt_mxfp8 / modelopt_int8 / modelopt_mixed
auto_gptq / gptq / gptq_marlin
compressed-tensors
experts_int8
quark
moe_wna16
torchao
inc
mxfp4 / gpt_oss_mxfp4
deepseek_v4_fp8
inkling2
humming
online
mxfp8
```

所有 `_ONLINE_SHORTHANDS` 也会 `setdefault` 注册为 `OnlineQuantizationConfig`。

也支持外部注册：

```python
@register_quantization_config("my_quant")
class MyQuantConfig(QuantizationConfig):
    ...
```

---

## 13. QuantizationConfig / QuantizeMethodBase 的接口边界

基础接口在：`vllm/model_executor/layers/quantization/base_config.py`

### 13.1 QuantizationConfig

`QuantizationConfig` 要实现：

```python
def get_name(self) -> QuantizationMethods

def get_supported_act_dtypes(self) -> list[torch.dtype]

def get_min_capability(cls) -> int

def get_config_filenames() -> list[str]

def from_config(cls, config: dict[str, Any]) -> QuantizationConfig

def get_quant_method(self, layer: torch.nn.Module, prefix: str) -> QuantizeMethodBase | None
```

其中最关键的是：

```text
get_quant_method(layer, prefix)
```

它决定某个 layer 是否使用该量化方法，以及返回哪种 `QuantizeMethodBase`。`resolve_quant_method()` 会在这个结果之上继续应用 online quantization 配置。

`QuantizationConfig` 还定义了 `get_cache_scale_mapper()` 和 `get_checkpoint_weight_mapper()`，供 `AutoWeightsLoader` 自动处理量化相关的 checkpoint 权重名。

### 13.2 QuantizeMethodBase

`QuantizeMethodBase` 要实现：

```python
def create_weights(self, layer, *weight_args, **extra_weight_attrs)

def apply(self, layer, *args, **kwargs) -> torch.Tensor
```

可选后处理：

```python
def process_weights_after_loading(self, layer: nn.Module) -> None:
    return
```

类属性还包括：

```text
requires_device_loading：后处理是否需要参数位于目标设备；
uses_meta_device：是否在 meta device 上创建权重，用于 online quantization；
supports_pre_processed_weights：是否支持已后处理权重（权重缓存 IPC 场景）。
```

所以量化方法的职责边界是：

```text
create_weights()：定义参数形状、packed 参数、scale、zero point、weight_loader 属性；
weight_loader()：在加载阶段把 checkpoint tensor 放入参数；
process_weights_after_loading()：加载完后 repack / 转置 / online quant；
apply()：forward 阶段调用对应 kernel。
```

---

## 14. 权重加载后处理

`BaseModelLoader.load_model()` 在 `load_weights()` 后调用：

```python
process_weights_after_loading(model, model_config, target_device)
```

`process_weights_after_loading()` 定义在 `vllm/model_executor/model_loader/utils.py`。

它先处理词嵌入与 lm_head 的重新 tie：

```python
maybe_retie_word_embeddings(model, model_config)
```

然后遍历模型模块：

```python
quant_method = getattr(module, "quant_method", None)
if isinstance(quant_method, QuantizeMethodBase):
    ...
    with loading_context, timing_context:
        if shared_expert_loader is not None:
            shared_expert_loader.finalize(module)
        quant_method.process_weights_after_loading(module)
    if hasattr(module, "update_param_tp_status"):
        module.update_param_tp_status()
```

其中：

```text
device_loading_context()：CPU offload 场景下把参数临时移到目标设备，处理完再移回；
online_quantization_timing_context()：累计 online quant 耗时；
supports_pre_processed_weights：权重已预处理时，跳过不支持的 quant method。
```

最后调用：

```python
finalize_model_weights(model, target_device)
```

`finalize_model_weights()` 定义在 `weight_utils.py`，按“子模块先于父模块”的顺序执行每个 module 自己的 post-load hook，跳过 quantized layer 及其子模块（它们由 quant_method 处理）。

### 14.1 online quant 的特殊处理

`BaseModelLoader._has_online_quant()` 会检查 module 的 `quant_method.uses_meta_device`：

```python
if getattr(quant_method, "uses_meta_device", False):
    return True
```

如果存在 online quant，会调用：

```python
finalize_layerwise_processing(model, model_config)
```

含义是：

```text
online quant 通常不是直接从 checkpoint 读取 packed 权重，而是在加载 fp16/bf16 权重过程中或之后按层量化；
因此它需要额外的 layer-wise finalize 流程，避免峰值显存过高并生成量化后的参数格式。
```

---

## 15. 量化如何影响 kernel 和编译配置

量化不仅影响权重加载，也会影响 kernel 选择和编译配置。

### 15.1 Linear.forward 调用 quant_method.apply

所有 Linear 层 forward 最终会调用 quant_method 的 `apply`。例如 `ReplicatedLinear.forward()`：

```python
bias = self.bias if not self.skip_bias_add else None
output = apply_flattened(partial(self.quant_method.apply, self, bias=bias), x)
```

`ColumnParallelLinear.forward()`：

```python
apply = partial(self.quant_method.apply, self, bias=bias)
output_parallel = apply_flattened(apply, input_)
```

所以量化方法真正接管 forward 的位置是：

```text
quant_method.apply(layer, input, bias)
```

不同 quant method 可以在这里调用不同 kernel。

### 15.2 VllmConfig 根据量化打开 custom op

`VllmConfig.__post_init__()` 后面会根据 quant_config 判断是否有 blocked weights：

```python
def has_blocked_weights():
    if self.quant_config is not None:
        if hasattr(self.quant_config, "weight_block_size"):
            return self.quant_config.weight_block_size is not None
        elif hasattr(self.quant_config, "has_blocked_weights"):
            return self.quant_config.has_blocked_weights()
    return False
```

如果有 blocked weights，会默认打开 `quant_fp8` custom op：

```python
if has_blocked_weights():
    self.compilation_config.enable_custom_op_by_default("quant_fp8")
```

这说明量化信息会继续影响编译/算子选择，不只是加载时用一次。

---

## 16. 特殊 loader 和特殊格式的定位

### 16.1 IpcWeightCacheLoader

`load_format="ipc_cache"` 会选择 `IpcWeightCacheLoader`。

它从本地 preload daemon 的权重缓存中接收已经后处理过的权重：模型先在 meta device 上初始化，再通过 IPC 把 daemon 的 tensor 注册进模型，并调用 `process_weights_after_loading()` 重建进程内状态。其 extra config 支持 `socket_path`、`socket_dir`、`fallback`、`connect_timeout_s`、`state_timeout_s`。

### 16.2 ShardedStateLoader

`load_format="sharded_state"` 或 `runai_streamer_sharded` 会使用 `ShardedStateLoader`。

它用于已经按 vLLM 运行时分片保存的 checkpoint，通常不需要像 HF checkpoint 那样再做完整的 QKV/GateUp 名称映射和 TP 切片。

### 16.3 TensorizerLoader

`load_format="tensorizer"` 会使用 `TensorizerLoader`。

`EngineArgs.create_load_config()` 中会把 tensorizer 参数整理到：

```text
model_loader_extra_config["tensorizer_config"]
```

### 16.4 DummyModelLoader

`load_format="dummy"` 会使用 `DummyModelLoader`。

`GPUModelRunner.load_model(load_dummy_weights=True)` 会临时设置：

```python
self.load_config.load_format = "dummy"
```

这种路径通常用于 profiling、dummy run 或不需要真实权重的初始化流程。`DummyModelLoader.load_weights()` 会为每个需要加载的 module 填入随机值；online quant layer 则先 materialize，再走量化后处理。

---

## 17. 完整链路图

### 17.1 普通 safetensors / HF 权重加载

```text
用户参数：
  --model Qwen/... --load-format auto/safetensors/hf

配置阶段：
  EngineArgs.create_engine_config()
    → LoadConfig(load_format=...)
    → VllmConfig(load_config=...)

执行层：
  GPUModelRunner.load_model()
    → get_model_loader(vllm_config.load_config)
    → DefaultModelLoader.load_model()

模型实例化：
  initialize_model(vllm_config)
    → get_model_architecture(model_config)
    → model_class(vllm_config=vllm_config)
    → LinearBase(..., quant_config=vllm_config.quant_config)

权重准备：
  DefaultModelLoader._prepare_weights()
    → download_weights_from_hf() 或本地 glob
    → filter_duplicate_safetensors_files()
    → hf_weights_files

权重读取：
  safetensors_weights_iterator(hf_weights_files)
    → yield (name, tensor)

模型加载：
  model.load_weights(weights)
    → AutoWeightsLoader 或模型自定义 load_weights
    → param.weight_loader(param, tensor, shard_id?)
    → param.data.copy_ 或 BasevLLMParameter.load_*

后处理：
  process_weights_after_loading()
    → quant_method.process_weights_after_loading()
    → finalize_model_weights()

返回：
  model.eval()
```

### 17.2 量化 checkpoint 加载

```text
用户参数或 HF config：
  --quantization fp8 / awq / gptq / compressed-tensors / ...
  或 config.json: quantization_config / compression_config

配置阶段：
  VllmConfig.__post_init__()
    → get_quant_config(model_config, load_config)
    → get_quantization_config(method)
    → QuantizationConfig.from_config(...)
    → capability / dtype 校验
    → vllm_config.quant_config

模型实例化：
  initialize_model(vllm_config)
    → configure_quant_config(quant_config, model_class)
    → model_class(vllm_config=...)
    → LinearBase(quant_config=quant_config)
    → resolve_quant_method(quant_config, layer, prefix)
    → quant_method.create_weights(...)

权重加载：
  checkpoint tensor
    → model.load_weights()
    → param.weight_loader / weight_loader_v2
    → packed weight / scale / zero_point / block scale 参数

后处理：
  quant_method.process_weights_after_loading()
    → repack / transpose / online quant / kernel layout conversion

forward：
  Linear.forward()
    → quant_method.apply(layer, x, bias)
```

### 17.3 online quantization 组合链路

```text
--quantization fp8_per_tensor / mxfp4 / nvfp4_weight_only / ...
  → resolve_quantization_config()
  → QuantizationConfigArgs
  → get_quant_config()
  → checkpoint quant config 或 OnlineQuantizationConfig
  → quant_config.online_quantization_config
  → resolve_quant_method()
  → online quant_method.create_weights() / process_weights_after_loading()
```

---

## 18. 关键边界：谁负责什么

### 18.1 LoadConfig / ModelLoader 负责

```text
决定用哪个 loader；
查找本地权重文件；
从 HF / ModelScope 下载权重；
过滤重复或无关文件；
构造权重 iterator；
调用 model.load_weights()；
触发加载后处理。
```

### 18.2 模型 load_weights 负责

```text
识别 checkpoint 名称；
跳过无用权重；
处理 HF 名称和 vLLM 名称差异；
处理 q/k/v、gate/up、专家权重等映射；
处理 PP 当前 rank 不存在的参数；
找到目标 parameter 并调用 weight_loader。
```

### 18.3 parameter / layer weight_loader 负责

```text
按 TP rank 切片；
按 fused shard_id 写入对应片段；
处理 packed_dim / packed_factor；
处理 block quant scale shape；
处理 padding / Marlin 等特殊布局；
最终把 tensor 写入参数。
```

### 18.4 QuantizationConfig / QuantizeMethod 负责

```text
从 checkpoint config 或用户配置创建量化配置；
校验硬件 capability 和 dtype；
决定哪些 layer 使用哪种 quant method；
创建 packed weights / scale / zero_point 参数；
加载后做 repack / online quant / layout 转换；
forward 时调用对应 quant kernel。
```

### 18.5 不属于权重加载层的职责

```text
不负责请求调度；
不负责 KV cache block 分配；
不负责一次 batch 的 input_ids / positions / attention metadata 构造；
不负责采样；
不负责 detokenize 和 RequestOutput 构造。
```

这些分别属于 Scheduler、Worker KV cache 初始化、ModelRunner、Sampler、OutputProcessor。

---

## 19. 小结

权重加载可以理解为三层协作：

```text
文件层：
  LoadConfig / ModelLoader / weight_utils
  负责找到权重文件，并产出 (name, tensor) 流。

模型映射层：
  model.load_weights() / AutoWeightsLoader / WeightsMapper
  负责把 checkpoint 名称映射到 vLLM 参数名称。

参数解释层：
  Linear / parameter.weight_loader / QuantizeMethod
  负责 TP 切片、fused 参数切片、量化 packed 格式和后处理。
```

追踪一个权重为什么加载失败或形状不匹配时，建议按这个顺序看：

```text
1. load_format 选中了哪个 ModelLoader？
2. _prepare_weights() 找到了哪些文件？
3. iterator yield 出来的 name 和 tensor shape 是什么？
4. model.load_weights() 是否改名或跳过了这个 name？
5. 目标 param 是否存在？
6. param.weight_loader 是哪个 layer 挂上的？
7. 是否涉及 TP、QKV/GateUp fused、PP missing layer？
8. 是否涉及 quant_config、packed_factor、scale、zero_point、block scale？
9. process_weights_after_loading() 是否又改变了参数格式？
```

这也是量化接入的核心判断：

```text
同一个 checkpoint tensor，在非量化路径下可能只是 copy_；
在量化路径下，它可能被切片、解包、重排、repack，或作为 scale / zero_point 辅助参数参与 kernel 选择。
```
