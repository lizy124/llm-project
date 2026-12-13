# 07. LoRA 权重如何加载和映射？

源码位置：

- `vllm/lora/request.py`
- `vllm/lora/worker_manager.py`
- `vllm/lora/peft_helper.py`
- `vllm/lora/lora_model.py`
- `vllm/lora/lora_weights.py`
- `vllm/lora/model_manager.py`
- `vllm/lora/utils.py`
- `vllm/lora/layers/`
- `vllm/model_executor/models/utils.py`
- `vllm/model_executor/utils.py`

本问题关注：外部 LoRA checkpoint 中的权重，如何经过 PEFT config 校验、权重文件读取、名字解析、target module 校验、packed/fused module 合并、TP/EP 切分，最终放入 vLLM 内部 LoRA layer 的 slot。

---

## 1. 一句话回答

LoRA 权重加载的核心，是把 PEFT checkpoint 中的 `lora_A` / `lora_B` 权重名，映射到 vLLM 已经 LoRA-wrapped 的内部 module 名，并在进入 GPU slot 前处理 rank、alpha/scaling、fused layer、MoE expert、TP/EP 切分和模型自定义命名映射。

主链路是：

```text
LoRARequest(lora_name, lora_int_id, lora_path)
  → WorkerLoRAManager.add_adapter()
  → _load_adapter()
  → get_adapter_absolute_path()
  → PEFTHelper.from_local_dir(adapter_config.json)
  → peft_helper.validate_legal(LoRAConfig)
  → LoRAModel.from_local_checkpoint()
      → 读取 adapter_model.safetensors / bin / pt
      → _validate_lora_modules()
      → parse_fine_tuned_lora_name()
      → LoRALayerWeights.from_config()
      → 填充 lora_a / lora_b tensor
  → LoRAModelManager.add_adapter()
      → _validate_moe_lora_format()
      → _create_merged_loras_inplace()
      → pack fused / MoE LoRA 权重
      → optimize() 合并 scaling
  → activate_adapter()
      → 找 GPU slot
      → module.set_lora(index, lora_a, lora_b)
      → TP 下 slice_lora_a / slice_lora_b
```

最小心智模型：

```text
checkpoint key 是外部训练框架命名；
vLLM module name 是内部执行层命名；
LoRA loader 负责把二者对齐；
LoRAModelManager 负责把对齐后的权重放进 LoRA layer slot。
```

---

## 2. 输入对象：LoRARequest 只提供 adapter 身份和路径

`LoRARequest` 定义在 `vllm/lora/request.py`，是一个 `msgspec.Struct`（`omit_defaults=True`、`array_like=True`）。

字段：

```python
lora_name: str
lora_int_id: int
lora_path: str = ""
base_model_name: str | None = None
load_inplace: bool = False
is_3d_lora_weight: bool = False
```

它在加载链路里的作用是：

```text
lora_name：
  adapter 名字，用于请求级识别和 LoRARequest eq/hash。

lora_int_id：
  runtime 整数 ID，也就是后续 LoRAModel.id 和 LoRA slot mapping 的 adapter_id。

lora_path：
  adapter checkpoint 的路径或 HF / ModelScope repo id。

base_model_name：
  adapter 声明所属 base model 名称，供 resolver / serving 层识别和校验，
  权重加载器本身不用它读取 tensor。

load_inplace：
  强制重新加载同 id adapter，用新权重替换旧权重。

is_3d_lora_weight：
  MoE LoRA checkpoint 是否是 3D fused 格式（每层一个 fused
  gate_up_proj / down_proj tensor），供 mixed MoE LoRA 路径判断。
  只在 enable_mixed_moe_lora_format=True 时被消费。
```

`LoRARequest.__post_init__()` 要求：

```text
lora_int_id > 0；
lora_path 不能为空。
```

这里要注意：

```text
0 在 runtime mapping 中通常表示 no-LoRA；
所以真实 adapter 的 lora_int_id 必须从 1 开始。
```

`LoRARequest` 还提供 `adapter_id`、`name`、`path` 三个只读属性，`__eq__` / `__hash__` 只由 `(lora_name, lora_int_id)` 决定。

同一文件里还有 `_TensorLoRARequest`：这是 worker 本地、供 verl 等内部集成使用的请求类型，携带 `_lora_tensors` 和 `_peft_config`，绕开磁盘 checkpoint，直接走 `LoRAModel.from_lora_tensors()`。

---

## 3. WorkerLoRAManager 负责把请求变成 LoRAModel

`WorkerLoRAManager.add_adapter()` 在 `gpu_sync_allowed()` 作用域内执行：

```python
loaded_adapter = self._load_adapter(adapter_request)
loaded = self._adapter_manager.add_adapter(loaded_adapter)
self._adapter_manager.activate_adapter(loaded_adapter.id)
```

LRU worker manager 的 `LRUCacheWorkerLoRAManager.add_adapter()` 流程是：

```python
if lora_request.lora_int_id not in self.list_adapters() or lora_request.load_inplace:
    lora = self._load_adapter(lora_request)
    self._adapter_manager.remove_adapter(lora.id)
    if len(self._adapter_manager) + 1 > self._adapter_manager.capacity:
        self._adapter_manager.remove_oldest_adapter()
    loaded = self._adapter_manager.add_adapter(lora)
else:
    loaded = self._adapter_manager.get_adapter(lora_request.lora_int_id) is not None
self._adapter_manager.activate_adapter(lora_request.lora_int_id)
```

`WorkerLoRAManager` 路径也类似，只是 `add_adapter()` 先判重，然后加载、注册、激活，没有 LRU 自动淘汰；容量淘汰由 `LRUCacheLoRAModelManager` 负责。

这说明：

```text
1. 如果 adapter 未加载，先从 checkpoint 读取并构造 LoRAModel；
2. 如果 load_inplace=True，即使同 id 已存在也重新加载；
3. 先验证新 adapter 可加载，再淘汰旧 adapter；
4. CPU cache 超容量时淘汰 oldest；
5. 最后激活 adapter 到 GPU slot。
```

---

## 4. 路径解析：本地路径、HF、ModelScope

`_load_adapter()` 先解析路径：

```python
lora_path = get_adapter_absolute_path(lora_request.lora_path)
```

`get_adapter_absolute_path()` 逻辑：

```text
如果 lora_path 是绝对路径：
  原样返回。

如果以 ~ 开头：
  expanduser。

如果相对路径在本地存在：
  转成 abspath。

否则：
  按 envs.VLLM_USE_MODELSCOPE 选择 ModelScope 或 Hugging Face Hub，
  调用 snapshot_download。

下载失败：
  记录异常，返回原始路径；后续读取 checkpoint 时再失败。
```

所以 `lora_path` 支持：

```text
- 本地绝对路径；
- 本地相对路径；
- ~ 用户目录路径；
- Hugging Face repo id；
- ModelScope repo id。
```

---

## 5. adapter_config.json 如何读取和校验

### 5.1 PEFTHelper 读取配置

`WorkerLoRAManager._load_adapter()` 中：

```python
lora_path = get_adapter_absolute_path(lora_request.lora_path)
peft_helper = PEFTHelper.from_local_dir(
    lora_path, self.max_position_embeddings
)
```

`PEFTHelper.from_local_dir()` 会读取：

```text
adapter_config.json
```

并把 `vllm_max_position_embeddings` 注入配置后调用 `from_dict()`。

如果是 `_TensorLoRARequest`，则直接用 `PEFTHelper.from_dict({**lora_request._peft_config, "vllm_max_position_embeddings": ...})`，不读磁盘。

### 5.2 PEFTHelper 关心哪些字段

`PEFTHelper` 必需字段：

```python
r: int
lora_alpha: int
target_modules: list[str] | str
```

其他字段：

```python
bias: Literal["none"] = "none"
modules_to_save: list[str] | None = None
task_type: str | None = None
use_rslora: bool = False
use_dora: bool = False
lora_bias: bool = False
init_lora_weights: bool | str = True
alora_invocation_tokens: list[int] | None = None
layer_replication: list[list[int]] | None = None
use_bdlora: dict | None = None
use_qalora: bool = False
rank_pattern: dict[str, int] = {}
alpha_pattern: dict[str, float] = {}
vllm_lora_scaling_factor: float = 1.0
vllm_max_position_embeddings: int | None = False
```

`rank_pattern` / `alpha_pattern` 是 PEFT 的 per-module 覆盖，vLLM 通过 `PEFTHelper.get_rank_and_scaling(module_name)` 解析。

### 5.3 scaling 如何计算

`PEFTHelper.__post_init__()` 中会调用 `_scaling()`：

```python
def _scaling(self, rank: int, alpha: float) -> float:
    if self.use_rslora:
        return alpha / math.sqrt(rank)
    return alpha / rank
```

如果存在 `rank_pattern` / `alpha_pattern`，`get_rank_and_scaling()` 会先按 PEFT 规则匹配 module 名，再返回该 module 的 rank 和 scaling。

后面 `LoRALayerWeights.from_config()` 会把解析出的 scaling 写入权重对象：

```python
rank, scaling = peft_helper.get_rank_and_scaling(peft_module_name or module_name)
return cls(
    module_name,
    rank,
    peft_helper.lora_alpha,
    None,
    None,
    scaling,
)
```

### 5.4 合法性校验

`_load_adapter()` 会调用：

```python
peft_helper.validate_legal(self.lora_config)
```

校验内容：

```text
modules_to_save 只能是 None 或 ["classifier", "score"]；
DoRA 不支持；
lora_bias 不支持；
init_lora_weights 只接受受支持的初始化；
aLoRA、layer_replication、BD-LoRA、QALoRA 不支持；
rank（含 rank_pattern 的最大值）不能大于 LoRAConfig.max_lora_rank；
bias 必须为 none。
```

这说明当前 vLLM LoRA loader 对 PEFT 特性是有明确边界的。

`PEFTHelper.__post_init__()` 还会处理分类任务的隐式 `modules_to_save`：当 `task_type` 是 `SEQ_CLS` / `TOKEN_CLS` 时，把 `classifier` 和 `score` 加入 `modules_to_save`（并去掉 `pre_classifier`）。

---

## 6. expected_lora_modules 如何生成

`WorkerLoRAManager._load_adapter()` 会从 `LoRAModelManager` 拿到：

```python
supported_lora_modules = self._adapter_manager.supported_lora_modules
packed_modules_mapping = self._adapter_manager.packed_modules_mapping
```

然后构造 expected module 列表：

```python
expected_lora_lst = []
for module in supported_lora_modules:
    if module in packed_modules_mapping:
        expected_lora_lst.extend(packed_modules_mapping[module])
    else:
        expected_lora_lst.append(module)
    if module == "experts":
        expected_lora_lst.append(module)
expected_lora_modules = set(expected_lora_lst)
```

含义：

```text
vLLM 内部可能有 fused runtime module，比如 qkv_proj / gate_up_proj / experts；
checkpoint 里可能按 unfused 子模块保存，比如 q_proj / k_proj / v_proj / gate_proj / up_proj；
expected_lora_modules 要接受这些 adapter-visible 子模块名。
```

`packed_modules_mapping` 来自：

```python
process_packed_modules_mapping(
    self.model,
    force_2d_moe=self._enable_mixed_moe_lora_format,
    enable_moe_shared_loras=self._enable_moe_shared_loras,
)
```

`process_packed_modules_mapping()` 会处理普通 packed modules 和 MoE experts：

```text
- 非 MoE 模型：直接返回 get_packed_modules_mapping(model)；
- MoE 模型：
  - enable_moe_shared_loras=True 时，experts → ["experts.w1", "experts.w2", "experts.w3"]；
  - 2D MoE 或 force_2d_moe 时，按 get_moe_expert_mapping() 展开 per-expert 名称。
```

---

## 7. checkpoint 文件如何读取

`LoRAModel.from_local_checkpoint()` 支持几种文件：

```python
adapter_model.safetensors
adapter_model.bin
adapter_model.pt
```

### 7.1 safetensors

如果存在 `adapter_model.safetensors`：

```text
1. safe_open；
2. 先用 f.keys() 做 expected module 校验；
3. 遍历 f.keys()；
4. 如启用 EP MoE slicing，跳过 remote expert key；
5. f.get_tensor(module) 读取 tensor。
```

### 7.2 bin / pt

如果是 `adapter_model.bin` 或 `adapter_model.pt`：

```python
tensors = torch.load(lora_file_path, map_location=device, weights_only=True)
cls._validate_lora_modules(tensors, ...)
```

如果有 `moe_ep_spec`，会在 dict 里过滤 remote expert key，避免后续 dtype 转换和 pin_memory 处理这些张量。

### 7.3 只支持上述三种权重文件

`from_local_checkpoint()` 只识别 `adapter_model.safetensors`、`adapter_model.bin`、`adapter_model.pt`。三者都不存在时直接抛：

```text
ValueError: <lora_dir> doesn't contain tensors
```

---

## 8. checkpoint key 如何解析成 vLLM module name

核心函数：`parse_fine_tuned_lora_name()`，位于 `vllm/lora/utils.py`。

位置：`vllm/lora/utils.py` 的 `parse_fine_tuned_lora_name()`。

它处理 PEFT 常见命名：

```text
base_model.model.xxx.lora_A.weight
base_model.model.xxx.lora_B.weight
xxx.lora_A.weight
xxx.lora_B.weight
xxx.lora_embedding_A
xxx.lora_embedding_B
score.weight / classifier.weight（分类头 modules_to_save）
```

核心逻辑：

```python
if name.startswith("base_model.model."):
    name = name.replace("base_model.model.", "")
    if weights_mapper:
        mapped_name = weights_mapper._map_name(name)
        if mapped_name is None:
            raise ValueError("Mapped LoRA weight name cannot be None.")
        name = "base_model.model." + mapped_name
else:
    if weights_mapper:
        mapped_name = weights_mapper._map_name(name)
        if mapped_name is None:
            raise ValueError("Mapped LoRA weight name cannot be None.")
        name = mapped_name

start_index = 2 if name.startswith("base_model.model.") else 0
parts = name.split(".")
if (parts[-1] == "weight" or parts[-1] == "bias") and len(parts) >= 2:
    if parts[-2] in ["lora_A", "lora_B"] and parts[-1] == "weight":
        new_name = ".".join(parts[start_index:-2])
        return new_name, parts[-2] == "lora_A"
    elif parts[-2] in ["score", "classifier"]:
        new_name = parts[-2]
        return new_name, False

if parts[-1] == "lora_embedding_A" or parts[-1] == "lora_embedding_B":
    new_name = ".".join(parts[start_index:-1])
    return new_name, parts[-1] == "lora_embedding_A"

raise ValueError(f"{name} is unsupported LoRA weight")
```

返回值是：

```text
(module_name, is_lora_a)
```

例如：

```text
base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight
  → module_name = model.layers.0.self_attn.q_proj
  → is_lora_a = True

base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight
  → module_name = model.layers.0.self_attn.q_proj
  → is_lora_a = False
```

如果模型提供 `hf_to_vllm_mapper`，会先映射名字。`WorkerLoRAManager._load_adapter()` 用的是：

```python
hf_to_vllm_mapper = getattr(model, "hf_to_vllm_mapper", None)
if hf_to_vllm_mapper is not None:
    hf_to_vllm_mapper = hf_to_vllm_mapper.get_rename_mapper()
```

这里只保留 rename，忽略 stacking 和 deletion，因为这一步只关心 module 名。

这对 Qwen-VL 等 HF checkpoint 命名和 vLLM 内部命名不一致的模型很重要。

---

## 9. unexpected module 如何报错

`LoRAModel._validate_lora_modules()` 是一个 classmethod，被 `from_local_checkpoint()` 和 `from_lora_tensors()` 复用。

核心规则：

```text
跳过 base embedding weights；
跳过包含 base_layer 的 PEFT 特殊 key；
跳过模型指定 skip_prefixes；
解析 module_name；
如果是 experts，按 expert suffix 检查 expected_lora_modules；
否则检查 module_name 最后一段是否在 expected_lora_modules
  或 peft_helper.modules_to_save 中；
如果 module_name 命中 unsupported_lora_modules，也报错；
不符合就加入 unexpected_modules；
最后抛 ValueError。
```

错误大意是：

```text
expected target modules in {...} but received [...]
Please verify that the loaded LoRA module is correct
```

这说明 vLLM 不会默默加载完全不匹配的 adapter；checkpoint 的 target module 必须能对齐当前 base model 支持的 LoRA module。

---

## 10. LoRAModel.from_lora_tensors 如何组装权重

读取 tensors 后：

```python
return cls.from_lora_tensors(...)
```

`from_local_checkpoint()` 会传入 `lora_model_id`（未指定时用 `get_lora_id()`）、`device`、`dtype`、`model_vocab_size`、`weights_mapper`、`skip_prefixes`。

`from_lora_tensors()` 的核心循环：

```python
for tensor_name, tensor in tensors.items():
    if moe_ep_spec is not None and _is_remote_expert_key(tensor_name, moe_ep_spec):
        continue
    if is_base_embedding_weights(tensor_name):
        continue
    if skip_prefixes and cls._should_skip_module(tensor_name, skip_prefixes):
        continue
    module_name, is_lora_a = parse_fine_tuned_lora_name(tensor_name, weights_mapper)
    if module_name in modules_to_save_names:
        full_parameters.setdefault(module_name, {})[
            tensor_name.split(".")[-1]
        ] = tensor.to(device=device)
        continue
    if module_name not in loras:
        peft_module_name, _ = parse_fine_tuned_lora_name(tensor_name)
        loras[module_name] = LoRALayerWeights.from_config(
            module_name, peft_helper, peft_module_name
        )
    if is_lora_a:
        loras[module_name].lora_a = tensor.to(device=device, dtype=dtype)
    else:
        loras[module_name].lora_b = tensor.to(device=device, dtype=dtype)
```

这里有几个关键点。

### 10.1 先按 config 建 LoRALayerWeights

```python
LoRALayerWeights.from_config(module_name, peft_helper, peft_module_name)
```

`from_config()` 先填：

```text
rank = peft_helper.get_rank_and_scaling(...) 返回的 rank
lora_alpha = peft_helper.lora_alpha
scaling = peft_helper.get_rank_and_scaling(...) 返回的 scaling
lora_a = None
lora_b = None
```

然后再按 tensor name 填 A/B。

### 10.2 dtype 在加载时转换

```python
tensor.to(device=device, dtype=dtype)
```

`dtype` 来自 `LoRAConfig.lora_dtype`。

`LoRAConfig.verify_with_model_config()` 中：

```python
if self.lora_dtype in (None, "auto"):
    self.lora_dtype = model_config.dtype
elif isinstance(self.lora_dtype, str):
    self.lora_dtype = getattr(torch, self.lora_dtype)
```

### 10.3 embedding LoRA 要校验 vocab size

如果 key 是 `lora_embedding_A`，并且提供了 `model_vocab_size`：

```python
if (
    "lora_embedding_A" in tensor_name
    and model_vocab_size is not None
    and model_vocab_size < tensor.shape[1]
):
    raise RuntimeError(...)
```

说明 embedding LoRA 的 vocab 可以小于 base model vocab（常见于只训练部分 token 的 adapter），但不能超过。

### 10.4 base embedding weights 被跳过

```python
if is_base_embedding_weights(tensor_name):
    continue
```

`is_base_embedding_weights()` 硬编码跳过：

```text
.embed_tokens.base_layer.weight
.lm_head.base_layer.weight
```

### 10.5 分类头走 modules_to_save

如果 module 名命中 `peft_helper.modules_to_save`（`classifier` / `score`），tensor 不进入 `loras`，而是收集到 `full_parameters`，最后构造成 `LoRAFullModuleWeights`。当前一个 adapter 最多支持一个完整分类模块，否则报错。

---

## 11. LoRALayerWeights 如何保存 rank / alpha / scaling

`LoRALayerWeights` 表示单个 module 的 LoRA A/B：

```python
module_name: str
rank: int
lora_alpha: int
lora_a: torch.Tensor
lora_b: torch.Tensor
scaling: float
```

如果 scaling 没传，则默认：

```text
scaling = lora_alpha / rank
```

`optimize()` 会把 scaling 合进 `lora_b`：

```python
if self.scaling == 1:
    return self
self.lora_b *= self.scaling
self.scaling = 1
```

这样后续执行时可以少处理一个 scaling 乘法。

`PackedLoRALayerWeights` 是 `LoRALayerWeights` 的子类，`lora_alpha` / `lora_a` / `lora_b` / `scaling` 都是按 slice 的列表。它提供：

```text
pack()：
  普通 packed layer，每个子 LoRA 先 optimize，再按 slice 组合。

pack_moe(loras, module_name, is_non_gated_moe=False)：
  MoE expert 的 w1/w2/w3 按 expert 堆叠成 stacked tensor；
  non-gated MoE 允许 w3 复用 w1，并把 w3 的 scaling 置 1 避免重复缩放。

pack_moe_stacked(loras, module_name)：
  shared-outer 布局，w1/w2/w3 已带 expert 维（expert-dim 1），直接组合。
```

---

## 12. LoRAModelManager 如何包装模型层

LoRA 权重能加载成功，还要模型层已经被替换成 LoRA wrapper。

`LoRAModelManager.__init__()` 会：

```text
1. get_supported_lora_modules(model)；
2. 创建 registered / active 两个 AdapterLRUCache；
3. 读取 mixed MoE / shared MoE 开关，计算 _is_3d_moe_model；
4. process_packed_modules_mapping(model, ...)；
5. _init_punica_wrapper()；
6. _create_lora_modules() 替换模型 module；
7. 识别分类头；
8. _build_moe_ep_load_spec() 生成 EP load spec。
```

### 12.1 supported_lora_modules

`get_supported_lora_modules()` 会遍历 `model.named_modules()`，收集：

```text
- 任意 module 声明的 embedding_modules；
- 所有 LinearBase 的最后一段名字；
- 所有 MoERunner 的最后一段名字。
```

### 12.2 target_modules 过滤

`_match_target_modules()` 现在只是转发到 `is_in_target_modules()`：

```python
return is_in_target_modules(
    module_name,
    self.lora_config.target_modules,
    self.packed_modules_mapping,
)
```

`is_in_target_modules()` 支持：

```text
target_modules=None：全部支持模块通过；
模块 suffix 命中 target_modules；
完整 module_name 命中 target_modules；
packed parent/child 互相匹配。
```

运行时是否支持还由 `is_supported_lora_module()` 检查：

```python
module_suffix not in supported_lora_modules → False
module 必须是 LinearBase / MoERunner / VocabParallelEmbedding / BaseLayerWithLoRA
```

### 12.3 替换 module

`_create_lora_modules()` 遍历 `self.model.named_modules(remove_duplicate=False)`：

```python
for module_name, module in named_modules:
    if isinstance(module, PPMissingLayer):
        continue
    if module_name.rsplit(".", 1)[-1] in self.disabled_embedding_modules:
        continue
    if isinstance(module, MoERunner):
        if not module.moe_config.is_lora_enabled:
            ...
            continue
    elif self.lora_config.target_modules is None:
        if not is_supported_lora_module(module_name, module, self.supported_lora_modules):
            ...
            continue
    elif not self._match_target_modules(module_name) and not is_classifier_head:
        continue

    punica_wrapper = self._get_punica_wrapper(module_name)
    if punica_wrapper is None:
        continue

    parts = module_name.split(".")[-1]
    packed_moduled_lst = self.packed_modules_mapping.get(parts, [])
    if isinstance(module, MoERunner):
        packed_moduled_lst = ["w13"] if self._is_3d_moe_model else ["w1", "w3"]

    new_module = from_layer(...)  # 或 from_layer_classification(...)
    new_module = replace_submodule(self.model, module_name, new_module)
```

此外还有几处关键逻辑：

```text
- 同一个 module 的 alias（例如 MoERunner 的 block 路径）会复用已包装对象，
  避免 alias 被单独 reset 清空 canonical 权重；
- lm_head 命中时，额外包装对应的 logits_processor；
- 命中 target_modules 但无法被任何 wrapper 替换时，显式 target_modules 下报错，
  否则只警告并忽略；
- 分类头由 from_layer_classification() 包装，不走 _all_lora_classes。
```

`from_layer()` 会按 `_all_lora_classes` 顺序选择第一个能替换的 wrapper，并调用 `create_lora_weights(max_loras, lora_config, model_config)`。

位置：`vllm/lora/utils.py` 的 `from_layer()`。

当前 `_all_lora_classes` 顺序是：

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

注意：

```text
- 顺序敏感：更具体的 wrapper 必须排在通用 merged / column parallel 之前；
- FusedMoEWithLoRA 与 FusedMoE3DWithLoRA 不在元组开头，
  因为 MoE 的替换还受 packed_modules_list 长度约束；
- 分类头 wrapper 不在这个元组里，由 from_layer_classification() 单独选择。
```

---

## 13. fused / packed layer 如何映射

很多 vLLM runtime layer 是 fused 的，例如：

```text
q_proj + k_proj + v_proj → qkv_proj
gate_proj + up_proj → gate_up_proj
MoE experts.N.w1/w2/w3 → experts
```

checkpoint 可能保存 unfused 子模块。vLLM 通过 `packed_modules_mapping` 做对齐。

### 13.1 packed_modules_mapping 的来源

```python
self.packed_modules_mapping = process_packed_modules_mapping(
    self.model,
    force_2d_moe=self._enable_mixed_moe_lora_format,
    enable_moe_shared_loras=self._enable_moe_shared_loras,
)
```

普通模型走：

```python
return get_packed_modules_mapping(model)
```

MoE 模型会额外展开 expert 映射。

### 13.2 添加 adapter 时先合并 packed LoRA

`LoRAModelManager._add_adapter()` 会先调用：

```python
self._validate_moe_lora_format(lora)
self._create_merged_loras_inplace(lora)
```

`_create_merged_loras_inplace()` 遍历 packed modules：

```text
1. 对每个 fused runtime module，找到对应的 checkpoint 子模块 LoRA；
2. 如果 module 名以 .experts 结尾，先用 _restrict_to_local_experts()
   把候选列表收敛到本 rank 的 expert 块；
3. 缺失的子模块用 None 占位；
4. 普通 packed layer 用 PackedLoRALayerWeights.pack()；
5. MoE experts：
   - shared-outer 布局用 pack_moe_stacked()；
   - 否则用 pack_moe()（non-gated MoE 先补齐三元组）；
6. 删除原始子模块 LoRA，保留 packed 后的 LoRA。
```

合并不是终点。`_create_merged_loras_inplace()` 还会：

```text
- 对所有 lora 调 optimize()；
- 对 FusedMoE3DWithLoRA 调 _stack_moe_lora_weights()；
- 对 FusedMoEWithLoRA：
  - mixed 格式且 adapter 声明 3D 时调 _convert_3d_to_2d_moe_lora()；
  - 否则调 _slice_moe_lora_ep()；
- 如果配置了 max_expert_lora_rank，检查 adapter rank 不超过 expert slot rank；
- 最后统一做 pin_memory。
```

---

## 14. MoE / Expert Parallel 特殊处理

### 14.1 读取阶段跳过非本地 expert

`MoEEPLoadSpec` 保存：

```python
ep_rank: int
local_num_experts: int
global_num_experts: int
```

如果启用 expert parallel，`from_local_checkpoint()` 会在读取 safetensors key 时跳过远端 expert：

```python
if moe_ep_spec is not None and _is_remote_expert_key(module, moe_ep_spec):
    continue
```

对于 `.bin/.pt`，先读入 dict，再过滤。

`_is_remote_expert_key()` 通过查找 `.experts.` 后的数字 expert index，判断是否落在本 rank 的连续 expert 区间内。

### 14.2 manager 阶段限制本 rank experts

`_create_merged_loras_inplace()` 中，如果 module name 是 `.experts`，会限制到本 rank local experts。

`_restrict_to_local_experts()` 只对非 3D 的 `FusedMoEWithLoRA` 且 `use_ep=True` 生效；它把 `[e=0,w1, e=0,w2, e=0,w3, ...]` 形式的列表切片到本 rank 的连续 expert 块。

`_slice_moe_lora_ep()` 对已 pack 成 list 的 per-expert tensor 再做一次本 rank 切片；shared factor 的 expert 维为 1，保持不变。

### 14.3 EP 的额外约束

`FusedMoEWithLoRA._ep_check()` 要求：

```text
expert_placement_strategy 必须是 "linear"；
all2all_backend 必须是 "allgather_reducescatter"；
不支持 sequence parallel。
```

`_verify_lora_config()` 还禁止：

```text
enable_expert_parallel=True 与 fully_sharded_loras=True 同时开启。
```

### 14.4 mixed MoE LoRA format 与 shared-outer

`LoRAConfig.enable_mixed_moe_lora_format`：

```text
允许 2D-format 和 3D-format MoE LoRA adapters 在同一部署中服务。
```

启用后，`LoRAModelManager` 强制使用 universal 2D wrapper（`FusedMoEWithLoRA`），并在 adapter 声明 `is_3d_lora_weight=True` 时做 3D→2D 转换。

`LoRAConfig.enable_moe_shared_loras`：

```text
允许 shared-outer 布局，w13 的 lora_A 和 w2 的 lora_B 在所有 expert 间共享，
存成 expert-dim 1，执行时广播到 expert 数。
```

`LoRARequest.is_3d_lora_weight` 会在 `_load_adapter()` 末尾写到 LoRAModel：

```python
lora.is_3d_lora_weight = lora_request.is_3d_lora_weight
```

---

## 15. activate_adapter 如何把 LoRA 权重放入 GPU slot

加载好的 `LoRAModel` 还只是 adapter 权重集合；执行前要激活到 slot。

`LoRAModelManager.activate_adapter()`：

```text
1. 如果已经 active，返回 False；
2. 在 lora_index_to_id 找第一个空 slot；
3. 遍历每个 LoRA-wrapped module；
4. 分类头先处理 modules_to_save（set_module_to_save / reset_module_to_save）；
5. 找到这个 module 对应的 LoRALayerWeights；
6. module.set_lora(index, lora_a, lora_b)；
7. 如果没有对应权重，module.reset_lora(index)；
8. active_adapters[lora_id] = None；
9. lora_index_to_id[index] = lora_model.id。
```

`LRUCacheLoRAModelManager.activate_adapter()` 额外处理 GPU active cache：如果 slot 已满，先 `remove_oldest()`，再调用父类激活，最后 `touch`。

这一步才真正把 adapter 权重复制到 LoRA layer 预分配的 stacked tensor：

```text
lora_a_stacked[index]
lora_b_stacked[index]
```

值得注意的是，EP/PP 场景下某个 worker 可能一个权重都没应用，`activate_adapter()` 会输出一次 debug 提示，说明这是 pipeline / expert parallelism 下的正常现象。

---

## 16. TP 下权重如何切分

LoRA layer 在 `set_lora()` 中根据 TP 做切分。

### 16.1 ColumnParallelLinear

Column parallel 下，通常切 `lora_b` 的 output dim：

```python
shard_size = self.output_size
start_idx = self.tp_rank * shard_size
end_idx = (self.tp_rank + 1) * shard_size
lora_b = lora_b[start_idx:end_idx, :]
```

当 `ColumnParallelLinearWithLoRA` 包住 `MergedColumnParallelLinear` 且只有一个 packed group 时，会按左右半区切。

`MergedColumnParallelLinearWithLoRA` 则按 `output_ids` / `output_slices` 逐 slice 切 `lora_b`。

### 16.2 QKVParallelLinear

QKV 切分需要分别处理 Q/K/V：

```text
Q 按 q heads 切；
K/V 按 kv heads 和 num_kv_head_replicas 切；
最后 cat 成当前 rank 的 lora_b。
```

对于 checkpoint 中 Q/K/V 分成三个 LoRA 的情况，使用 `MergedQKVParallelLinearWithLoRA`，它设置：

```python
self.output_slices = (
    self.q_proj_shard_size,
    self.kv_proj_shard_size,
    self.kv_proj_shard_size,
)
self.output_ids = (
    self.q_shard_id,
    self.kv_shard_id,
    self.kv_shard_id,
)
```

### 16.3 RowParallelLinear

Row parallel 下，通常切 `lora_a` 的 input dim：

```python
shard_size = self.input_size
start_idx = self.tp_rank * shard_size
end_idx = (self.tp_rank + 1) * shard_size
lora_a = lora_a[:, start_idx:end_idx]
```

Fully sharded RowParallel 还会切 `lora_b`，并在执行时对 shrink buffer 做 all_reduce。

---

## 17. embedding / lm_head 如何处理

LoRA 支持 embedding 和 logits processor / lm_head 路径。

`get_supported_lora_modules()` 会读取模型的 `embedding_modules`。

默认情况下，如果：

```text
target_modules is None 且 enable_embedding_modules=False
```

`_create_lora_modules()` 会把模型声明的 embedding modules 放进 `disabled_embedding_modules`，跳过包装；`warn_disabled_embedding_modules()` 会在 adapter 含这些权重时提示用户用 `--enable-lora-embedding-modules` 开启。

`from_layer()` 支持：

```text
VocabParallelEmbeddingWithLoRA
LogitsProcessorWithLoRA（lm_head 路径单独调用 from_layer_logits_processor）
```

`_create_lora_modules()` 遇到 `lm_head` 时，还会包装 logits processor：

```python
new_module = replace_submodule(
    self.model,
    logits_processor_module_name,
    from_layer_logits_processor(
        logits_processor_module,
        module,
        self.lora_slots,
        self.lora_config,
        self.model.config,
    ),
)
```

加载 embedding LoRA 时会校验 vocab size（LoRA vocab 不能大于 base vocab）。

这说明 embedding / lm_head LoRA 不是普通 Linear 的简单拷贝，需要处理 vocab parallel 和 logits processor 的输出路径。

---

## 18. skip_prefixes 和模型自定义命名

某些模型会定义不应加载 LoRA 的前缀，例如 MTP 层。

`WorkerLoRAManager._load_adapter()`：

```python
lora_skip_prefixes = getattr(model, "lora_skip_prefixes", None)
```

`LoRAModel.from_lora_tensors()` 和 `_validate_lora_modules()` 都会跳过这些 prefix。

命名映射由模型的 `hf_to_vllm_mapper` 处理：

```python
hf_to_vllm_mapper = getattr(model, "hf_to_vllm_mapper", None)
if hf_to_vllm_mapper is not None:
    hf_to_vllm_mapper = hf_to_vllm_mapper.get_rename_mapper()
```

这解决的问题是：

```text
HF checkpoint 名字和 vLLM 内部 module 名字不完全一致。
```

---

## 19. 常见失败点

### 19.1 adapter_config.json 缺字段

`PEFTHelper.from_dict()` 会检查必需字段。

### 19.2 rank 超过 max_lora_rank

```text
LoRA rank（含 rank_pattern 最大值）> LoRAConfig.max_lora_rank
```

会在 `validate_legal()` 报错。

### 19.3 bias / DoRA / modules_to_save / 其他 PEFT 特性不支持

同样在 `validate_legal()` / `_validate_features()` 报错。当前允许的 `modules_to_save` 只有 `classifier` / `score`。

### 19.4 checkpoint 没有权重文件

如果没有：

```text
adapter_model.safetensors
adapter_model.bin
adapter_model.pt
```

会抛：

```text
ValueError: <lora_dir> doesn't contain tensors
```

### 19.5 target modules 不匹配

`_validate_lora_modules()` 会抛：

```text
expected target modules in ... but received ...
```

### 19.6 module 匹配到了但不能被 wrapper 替换

如果用户显式指定 `target_modules`，但 vLLM 找不到可用 wrapper，会抛错：

```text
LoRA target module ... matched the deployment configuration but could not be
wrapped by any LoRA layer implementation.
```

如果没有显式 target_modules，只记录 warning 并忽略。

---

## 20. 最小心智模型

LoRA 权重加载可以拆成四个阶段：

```text
阶段 1：读配置
  adapter_config.json → PEFTHelper(r, alpha, target_modules, rank_pattern, scaling)

阶段 2：读权重
  adapter_model.safetensors/bin/pt → tensor dict

阶段 3：名字映射
  PEFT key → parse_fine_tuned_lora_name() → vLLM module name
  hf_to_vllm_mapper / packed_modules_mapping / skip_prefixes 参与修正

阶段 4：进入执行层
  LoRALayerWeights / PackedLoRALayerWeights
    → LoRAModel
    → LoRAModelManager.add_adapter()
    → activate_adapter()
    → module.set_lora(slot, A, B)
```

如果只记住一句话：

```text
vLLM 加载 LoRA 的关键不是简单读 tensor，而是把 PEFT checkpoint 的外部命名和 vLLM 内部 fused、parallel、MoE、embedding/lm_head module 对齐，然后把处理后的 A/B 权重复制进 LoRA layer 的运行时 slot。
```
