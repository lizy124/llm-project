# 01. LoRA / adapter 在 vLLM 中负责什么？

源码位置：

- `vllm/config/lora.py`
- `vllm/lora/request.py`
- `vllm/lora/worker_manager.py`
- `vllm/lora/model_manager.py`
- `vllm/lora/lora_model.py`
- `vllm/lora/lora_weights.py`
- `vllm/lora/layers/`
- `vllm/lora/punica_wrapper/`
- `vllm/v1/worker/lora_model_runner_mixin.py`
- `vllm/v1/worker/gpu/lora_utils.py`
- `vllm/v1/worker/gpu/input_batch.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/mm/lora.py`
- `vllm/v1/worker/gpu_worker.py`

本问题关注：LoRA 在 vLLM 中的职责、边界，以及它和 base model、adapter 管理、batch 执行、KV cache、量化、sampling 的关系。

---

## 1. 一句话回答

vLLM 中的 LoRA 是一套“请求级可切换的低秩增量权重执行系统”。

它让多个请求共享同一个常驻 base model，同时每个请求可以选择不同 adapter；执行时，vLLM 根据当前 batch 的 LoRA 映射，把对应 adapter 的低秩 delta 叠加到被 LoRA 包装的 layer 输出上。

主链路可以压缩成：

```text
base model 常驻加载
  → --enable-lora 创建 LoRAConfig
  → GPUModelRunner.load_model() 包装 LoRA manager 和 LoRA layer
  → 用户请求携带 LoRARequest
  → Request / LoraState 记录每个 request 的 lora_id
  → 每轮执行前 _set_active_loras()
  → WorkerLoRAManager 加载 / 缓存 / 激活 adapter
  → LoRAMapping 告诉 kernel 每个 token 用哪个 LoRA
  → LoRA-wrapped layer 执行 base output + LoRA delta
  → logits / sampling / output
```

最小心智模型：

```text
base model：
  常驻、共享、一次加载。

LoRA adapter：
  可动态加载、缓存、卸载、pin；
  请求级选择；
  batch 内可混用；
  forward 时作为低秩增量叠加。

LoRARequest：
  请求想用哪个 adapter 的选择信息，不等于 adapter 已经加载。

LoRA manager：
  负责加载、缓存、激活 adapter，并把 LoRA 权重放进 layer 的 slot。
```

---

## 2. LoRA 解决什么问题

### 2.1 一个 base model 服务多个微调任务

没有 LoRA 时，如果每个任务都需要一份完整微调模型，服务端通常要：

```text
任务 A → 加载完整模型 A
任务 B → 加载完整模型 B
任务 C → 加载完整模型 C
```

这会放大显存、加载时间和部署复杂度。

LoRA 的目标是：

```text
共享一份 base model；
每个任务只加载小得多的 adapter delta；
请求级决定使用哪个 adapter。
```

在 vLLM 里，这对应：

```text
base model weights：
  由正常 model loader 加载。

LoRA weights：
  由 WorkerLoRAManager / LoRAModelManager 加载和管理。
```

### 2.2 支持请求级 adapter 选择

用户请求携带 `LoRARequest`。

定义：`vllm/lora/request.py` 的 `LoRARequest`

字段：

```python
lora_name: str
lora_int_id: int
lora_path: str = ""
base_model_name: str | None = None
load_inplace: bool = False
is_3d_lora_weight: bool = False
```

含义：

```text
lora_name：
  adapter 的名字。

lora_int_id：
  adapter 的整数 ID，用于 runtime mapping 和 LoRA slot。
  必须 > 0；0 通常表示无 LoRA。

lora_path：
  adapter checkpoint 路径，不能为空。

base_model_name：
  可用于记录 adapter 对应的 base model。

load_inplace：
  即使相同 lora_int_id 已存在，也强制重新加载并原地替换。

is_3d_lora_weight：
  MoE LoRA 权重格式标记，仅在 enable_mixed_moe_lora_format=True 时使用；
  否则忽略，按 base model 的磁盘格式推断。
```

`LoRARequest.__eq__()` / `__hash__()` 同时比较 `lora_name` 和 `lora_int_id`。注释说明原因：同名 adapter 在运行时被重新加载会拿到新的 `lora_int_id`，而旧 ID 的请求可能仍在运行，引擎需要同时保留两者。

`vllm/lora/request.py` 还定义了 `_TensorLoRARequest`，它是 worker 本地接口，用于框架（如 verl）在 worker 侧直接持有 adapter tensor，不经过 engine 请求或公开的 `add_lora` RPC。

`LoRARequest` 只是“选择 adapter 的请求信息”。它不会自己修改模型，也不会自己加载权重。

### 2.3 支持 batch 内混合多个 LoRA

V1 中每个请求的 LoRA 绑定关系保存在 `LoraState`。

定义：`vllm/v1/worker/gpu/lora_utils.py` 的 `LoraState`

```python
class LoraState:
    def __init__(self, max_num_reqs: int):
        self.lora_ids = np.zeros(max_num_reqs, dtype=np.int32)
        self.lora_ids.fill(NO_LORA_ID)
        # req_id -> lora_request
        self.lora_requests: dict[str, LoRARequest] = {}
```

其中 `NO_LORA_ID = 0`。

请求加入时：

```python
def add_request(
    self, req_id: str, req_index: int, lora_request: LoRARequest | None
) -> None:
    if lora_request is not None:
        self.lora_requests[req_id] = lora_request
        self.lora_ids[req_index] = lora_request.lora_int_id
    else:
        self.lora_ids[req_index] = NO_LORA_ID
```

请求移除时：

```python
def remove_request(self, req_id: str) -> None:
    self.lora_requests.pop(req_id, None)
```

执行前会展开成 token 级 mapping：

```python
lora_ids = self.lora_ids[idx_mapping]
prompt_lora_mapping = tuple(lora_ids.repeat(num_logits))
token_lora_mapping = tuple(lora_ids.repeat(num_scheduled_tokens))
active_lora_requests: set[LoRARequest] = self.get_activate_loras(req_ids)
```

定义：`vllm/v1/worker/gpu/lora_utils.py` 的 `LoraState.make_lora_inputs` 与 `LoraState.get_activate_loras`

这就是 batch mixed LoRA 的基础：

```text
同一个 batch 里：
  request 0 用 LoRA 1；
  request 1 无 LoRA；
  request 2 用 LoRA 3；

vLLM 会把 request 级 LoRA 选择展开到 token 级 mapping，
LoRA kernel 根据 mapping 对不同 token 应用不同 adapter。
```

### 2.4 支持运行时加载、卸载、pin

Worker 侧控制接口：

```python
def add_lora(self, lora_request: LoRARequest) -> bool:
    return self.model_runner.add_lora(lora_request)

def remove_lora(self, lora_id: int) -> bool:
    return self.model_runner.remove_lora(lora_id)

def list_loras(self) -> set[int]:
    return self.model_runner.list_loras()

def pin_lora(self, lora_id: int) -> bool:
    return self.model_runner.pin_lora(lora_id)
```

定义：`vllm/v1/worker/gpu_worker.py` 的 `Worker.add_lora` / `remove_lora` / `list_loras` / `pin_lora`

ModelRunner mixin 再转给 `lora_manager`：

```python
def add_lora(self, lora_request):
    return self.lora_manager.add_adapter(lora_request)

def remove_lora(self, lora_id):
    return self.lora_manager.remove_adapter(lora_id)

def pin_lora(self, lora_id):
    return self.lora_manager.pin_adapter(lora_id)

def list_loras(self):
    return self.lora_manager.list_adapters()
```

定义：`vllm/v1/worker/lora_model_runner_mixin.py` 的 `LoRAModelRunnerMixin.add_lora` 等方法；它们都先调用 `_ensure_lora_enabled()`

所以 LoRA 不只是模型结构上的低秩层，它在 vLLM 里还包含一套 runtime lifecycle 管理。

---

## 3. LoRA 在 vLLM 中处于哪一层

可以把 LoRA 拆成六层。

### 3.1 配置层：LoRAConfig

定义：`vllm/config/lora.py` 的 `LoRAConfig`

关键字段：

```python
max_lora_rank: MaxLoRARanks = 16
max_expert_lora_rank: int | None = None
max_loras: int = Field(default=1, ge=1)
split_k_reduction: Literal["atomic", "kernel"] = "atomic"
fully_sharded_loras: bool = False
max_cpu_loras: int | None = None
lora_dtype: torch.dtype | LoRADType = "auto"
target_modules: list[str] | None = None
enable_embedding_modules: bool = False
default_mm_loras: dict[str, str] | None = None
enable_tower_connector_lora: bool = False
specialize_active_lora: bool = False
enable_mixed_moe_lora_format: bool = False
enable_moe_shared_loras: bool = False
max_lora_cls_labels: int | None = None
```

职责：

```text
定义 LoRA 能力是否存在以及资源上限；
定义单 batch 最多多少个 LoRA；
定义最大 rank（dense/attention 与 MoE expert 可分别限制）；
定义 CPU cache 容量；
定义 LoRA dtype；
定义哪些 target modules 允许注入 LoRA；
定义 embedding / lm_head LoRA、多模态 tower/connector LoRA 和 MoE LoRA 特性。
```

注意 `LoRAConfig` 只有在启用 LoRA 时才进入 `VllmConfig`。在 `vllm/engine/arg_utils.py` 的 `EngineArgs.create_engine_config()` 中大致是：

```text
--enable-lora 为 True
  → 构造 LoRAConfig
否则
  → lora_config = None
```

### 3.2 请求层：LoRARequest

`LoRARequest` 表达单个请求想使用哪个 adapter。

它随请求进入 Engine / Scheduler / Worker，但职责只到“声明选择”。

它不负责：

```text
- 校验 adapter checkpoint 是否真实存在；
- 加载 adapter 权重；
- 决定 adapter 放入哪个 GPU slot；
- 执行 LoRA delta；
- 修改 sampling 参数。
```

这些事情分别由 worker manager、model manager、LoRA layer 和 sampler 负责。

### 3.3 Worker 管理层：WorkerLoRAManager

定义：`vllm/lora/worker_manager.py` 的 `WorkerLoRAManager`

`WorkerLoRAManager` 是 worker 侧 adapter 管理入口。

它负责：

```text
- 通过 create_lora_manager() 创建 LoRAModelManager；
- 从 lora_path 加载 adapter checkpoint；
- 用 PEFTHelper 校验 LoRA 配置合法性；
- 把 checkpoint 转成 LoRAModel；
- add / remove / pin / list adapter；
- 每轮执行前确保当前 batch 需要的 adapter 已加载并激活。
```

加载 adapter 的核心流程：

```text
_load_adapter(lora_request)
  → 由 supported_lora_modules + packed_modules_mapping 得到 expected_lora_modules
  → get_adapter_absolute_path(lora_request.lora_path)
  → PEFTHelper.from_local_dir(...)
  → peft_helper.validate_legal(lora_config)
  → 读取模型 hf_to_vllm_mapper / lora_skip_prefixes
  → LoRAModel.from_local_checkpoint(...)
  → 标记 is_3d_lora_weight，并做 MoE 格式 / classification head 校验
  → 返回 LoRAModel
```

定义：`vllm/lora/worker_manager.py` 的 `WorkerLoRAManager._load_adapter`

### 3.4 模型管理层：LoRAModelManager

定义：`vllm/lora/model_manager.py` 的 `LoRAModelManager`

`LoRAModelManager` 直接持有被 LoRA 化的模型，并管理 adapter slot。

核心字段：

```text
_registered_adapters：
  AdapterLRUCache，已加载到 manager 的 LoRAModel，受 max_cpu_loras 限制。

_active_adapters：
  AdapterLRUCache[None]，当前已经放入 GPU slot、可用于 forward 的 adapters。

lora_index_to_id：
  GPU slot index → lora_int_id，长度等于 max_loras。

modules：
  module name → BaseLayerWithLoRA wrapper。

packed_modules / packed_modules_mapping：
  qkv / gate_up / MoE experts 等 packed 权重的映射。

punica_wrapper_mapping：
  不同模型部分（language / tower / connector）对应的 LoRA kernel wrapper。
```

它做两类核心工作。

第一类：把 base model 中支持 LoRA 的 module 替换成 LoRA wrapper。

```python
new_module = replace_submodule(self.model, module_name, new_module)
```

定义：`vllm/lora/model_manager.py` 的 `LoRAModelManager._create_lora_modules`

第二类：把某个 LoRA adapter 的权重放进每个 LoRA layer 的 slot。

```python
module.set_lora(index, module_lora.lora_a, module_lora.lora_b)
```

定义：`vllm/lora/model_manager.py` 的 `LoRAModelManager.activate_adapter`

### 3.5 Layer 层：BaseLayerWithLoRA / BaseLinearLayerWithLoRA

定义：`vllm/lora/layers/base.py` 的 `BaseLayerWithLoRA`

`BaseLayerWithLoRA` 定义 LoRA wrapper 必须支持的操作：

```text
create_lora_weights(max_loras, lora_config, model_config)
reset_lora(index)
set_lora(index, lora_a, lora_b)
set_mapping(punica_wrapper)
slice_lora_a(lora_a)
slice_lora_b(lora_b)
can_replace_layer(...)
```

以 Linear 为例，LoRA forward 的核心是：

```python
output = apply_flattened(apply, x)
return self._apply_lora_to_output(x, output)
```

其中 `apply = partial(self._get_quant_method().apply, self.base_layer, bias=bias)`。

定义：`vllm/lora/layers/base_linear.py` 的 `BaseLinearLayerWithLoRA._apply_sync`

然后：

```python
lora_output = self.punica_wrapper.add_lora_linear(
    output, x, self.lora_a_stacked, self.lora_b_stacked, 1.0, self.output_slices
)
```

定义：`vllm/lora/layers/base_linear.py` 的 `BaseLinearLayerWithLoRA._apply_lora_to_output`

这说明 LoRA layer 的语义是：

```text
先算 base layer output；
再按当前 token_lora_mapping 计算 LoRA delta；
把 delta 加到 output。
```

不是替换 base weight，也不是重新加载一份完整 layer。

### 3.6 Kernel / mapping 层：LoRAMapping + punica wrapper

`LoRAMapping` 在 ModelRunner 的 mixin 中构造：

```python
lora_mapping = LoRAMapping(
    token_lora_mapping,
    prompt_lora_mapping,
    is_prefill=True,
    type=mapping_type,
)
```

定义：`vllm/v1/worker/lora_model_runner_mixin.py` 的 `LoRAModelRunnerMixin._set_active_loras`

随后：

```python
self.lora_manager.set_active_adapters(lora_requests, lora_mapping)
```

`LoRAModelManager._set_adapter_mapping()` 会把 mapping 写进对应 punica wrapper：

```python
punica_wrapper.update_metadata(
    mapping,
    self.lora_index_to_id,
    self.lora_slots + 1,
    self.vocab_size,
)
```

定义：`vllm/lora/model_manager.py` 的 `LoRAModelManager._set_adapter_mapping`

这层解决的问题是：

```text
同一个 batch 的不同 token 应该使用哪个 LoRA slot。
```

---

## 4. LoRA 和 base model 的关系

### 4.1 base model 先正常加载

`GPUModelRunner.load_model()` 中先用普通 model loader 加载 base model：

```python
self.model = model or model_loader.load_model(
    vllm_config=self.vllm_config,
    model_config=self.vllm_config.model_config,
)
```

定义：`vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.load_model`

如果启用了 LoRA，再包装：

```python
if self.lora_config:
    self.model = self.load_lora_model(
        self.model, self.vllm_config, self.device
    )
```

### 4.2 LoRA 不是完整模型热切换

LoRA 不会把 base model 换掉。

它做的是：

```text
base output = base_layer(x)
lora delta = B(A(x)) * scaling
final output = base output + lora delta
```

在当前代码里，Linear wrapper 的执行方式就是：

```text
_get_quant_method().apply(...)
  → _apply_lora_to_output(...)
  → punica_wrapper.add_lora_linear(...)
```

定义：`vllm/lora/layers/base_linear.py` 的 `_apply_sync` / `_apply_lora_to_output`

所以：

```text
base model weights：
  始终是主要模型参数。

LoRA adapter weights：
  是请求级增量参数，挂在支持 LoRA 的 module 上。
```

### 4.3 LoRA 需要模型声明支持

`load_lora_model()` 会检查：

```python
if not supports_lora(model):
    raise ValueError(f"{model.__class__.__name__} does not support LoRA yet.")
```

定义：`vllm/v1/worker/lora_model_runner_mixin.py` 的 `LoRAModelRunnerMixin.load_lora_model`

`create_lora_manager()` 也会检查：

```python
if not isinstance(model, SupportsLoRA):
    raise ValueError(f"Model {type(model)} is not supported for LoRA.")
```

定义：`vllm/lora/model_manager.py` 的 `create_lora_manager`

`LoRAConfig.verify_with_model_config()` 还会拒绝未实现 `SupportsLoRA` 的模型（draft runner 除外）。

这说明 LoRA 不是任意 torch module 都自动可用；模型需要暴露 vLLM 认可的 LoRA 支持接口和可替换模块。

---

## 5. LoRA 和 adapter 管理的关系

在 vLLM 当前代码里，LoRA 是 adapter 的具体实现之一，但实际源码主路径集中在 `vllm/lora/`。

可以这样区分：

```text
adapter：
  泛指挂在 base model 上的增量能力。

LoRA adapter：
  使用低秩 A/B 权重实现的 adapter。

LoRARequest：
  请求级 adapter 选择信息。

LoRAModel：
  已加载的 adapter 权重集合。

LoRAModelManager：
  负责把 LoRAModel 注册、激活到模型 slot。

WorkerLoRAManager：
  负责 worker 侧加载 checkpoint 和生命周期控制。
```

本目录名叫 `lora_and_adapters`，但当前 vLLM 代码中没有 `vllm/adapter_commons/` 这个实际目录；梳理时应以 `vllm/lora/` 为准。

---

## 6. LoRA 的执行时主链路

### 6.1 初始化阶段

```text
EngineArgs / CLI
  → enable_lora=True
  → LoRAConfig
  → VllmConfig.lora_config
  → GPUModelRunner.load_model()
  → load base model
  → load_lora_model()
  → LRUCacheWorkerLoRAManager
  → LoRAModelManager
  → replace supported modules with LoRA wrappers
```

关键源码符号：

```text
LoRAConfig
LoRAModelRunnerMixin.load_lora_model
WorkerLoRAManager.create_lora_manager
LoRAModelManager._create_lora_modules
```

### 6.2 请求进入阶段

```text
用户请求
  → LoRARequest
  → EngineCoreRequest.lora_request
  → Request.lora_request
  → NewRequestData.lora_request
  → GPUModelRunner.add_requests()
  → LoraState.add_request()
  → LoraState.lora_ids[req_index] / lora_requests[req_id]
```

新请求进入 ModelRunner 时会保存：

```python
self.lora_state.add_request(req_id, req_index, new_req_data.lora_request)
```

定义：`vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.add_requests`

### 6.3 每轮执行前

在 `prepare_inputs()` 相关流程中，如果启用 LoRA：

```python
if self.lora_config:
    # Activate LoRA adapters.
    lora_inputs = self.lora_state.make_lora_inputs(
        input_batch.req_ids,
        input_batch.idx_mapping_np,
        input_batch.num_scheduled_tokens,
        np.diff(input_batch.cu_num_logits_np),
    )
    self._set_active_loras(*lora_inputs)
```

定义：`vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.prepare_inputs`

`_set_active_loras()` 会：

```text
1. LoraState.make_lora_inputs() 生成 prompt_lora_mapping / token_lora_mapping；
2. 构造 LoRAMapping；
3. WorkerLoRAManager.set_active_adapters()；
4. 必要时加载 adapter；
5. 激活 adapter 到 GPU slot；
6. 更新 punica wrapper metadata。
```

对应源码符号：

```text
LoraState.make_lora_inputs
LoRAModelRunnerMixin._set_active_loras
WorkerLoRAManager.set_active_adapters
LoRAModelManager.activate_adapter / _set_adapter_mapping
```

### 6.4 forward 阶段

```text
model forward
  → LoRA-wrapped Linear / Embedding / LM head
  → base layer output
  → punica wrapper 根据 token_lora_mapping 选择 LoRA slot
  → 加上 LoRA delta
  → 后续 logits / pooling / sampling
```

Linear 的典型源码：

```text
BaseLinearLayerWithLoRA._apply_sync
BaseLinearLayerWithLoRA._apply_lora_to_output
```

---

## 7. LoRA 不负责什么

### 7.1 不负责调度 token budget

Scheduler 决定：

```text
哪些请求本轮执行；
每个请求执行多少 token；
KV block 如何分配；
prefill / decode 如何推进。
```

LoRA 只影响这些 token 在模型 forward 时使用哪组增量权重。

`max_loras` 限制的是：

```text
单个 batch 中最多多少个 distinct LoRA adapter。
```

不是 token budget，也不是 request 数量上限。

### 7.2 不直接改变 sampling 规则

LoRA 会改变模型 hidden states / logits 的来源，因为权重 delta 被叠加到了 forward 里。

但它不直接改变：

```text
temperature
top_p
top_k
presence penalty
frequency penalty
stop tokens
structured output grammar
```

这些仍由 `SamplingParams`、sampler、grammar manager 等模块控制。

可以理解为：

```text
LoRA 改变“模型算出来的 logits”；
sampling 改变“如何从 logits 选 token”。
```

### 7.3 不直接改变 decoder KV cache 分配方式

LoRA 不负责 KV block 分配、prefix cache 命中或 KV connector。

但是要注意语义影响：

```text
同一段 prompt，如果使用不同 LoRA，模型计算结果不同；
因此 prefix cache / KV cache 的正确性必须考虑模型权重相关因素。
```

vLLM 在 prefix cache key 中会带上 LoRA 名称和路径（见 `vllm/v1/core/kv_cache_utils.py` 的 `_gen_lora_extra_hash_keys`），但 KV block 的分配与释放仍由 KV cache manager 负责。

从职责上说：

```text
KV cache manager 管 KV block；
LoRA manager 管 adapter 权重和 active mapping。
```

### 7.4 不是 tokenizer 或 prompt template

LoRARequest 不等于 prompt template，也不替代 tokenizer。

同一个 adapter 可能配套某种 prompt 格式，但在 vLLM 内部：

```text
prompt tokenization / chat template：输入处理层职责；
LoRA adapter：模型权重增量职责。
```

`InputProcessor._validate_lora()` 只校验“未启用 LoRA 却传了 lora_request”，并提示已弃用 per-LoRA tokenizer 支持。

### 7.5 不是完整模型热切换

LoRA 不加载一份新 base model；它复用当前模型结构。

如果 adapter 和 base model 不匹配，应该在加载 / 校验阶段失败，而不是把 base model 换成 adapter 声称的模型。

---

## 8. LoRA 和量化的关系

LoRA 可以和量化 base model 共存，但职责不同。

在 Linear LoRA wrapper 中，base output 仍通过 base layer 的 quant method 执行：

```python
apply = partial(self._get_quant_method().apply, self.base_layer, bias=bias)
output = apply_flattened(apply, x)
```

LoRA delta 再通过 LoRA 权重和 punica wrapper 叠加：

```python
self.punica_wrapper.add_lora_linear(...)
```

定义：`vllm/lora/layers/base_linear.py` 的 `_apply_sync` / `_apply_lora_to_output`

所以边界是：

```text
量化：
  base model 权重如何存储和执行。

LoRA：
  adapter delta 如何加载、激活和叠加。
```

LoRA 的 dtype 由 `LoRAConfig.lora_dtype` 控制：

```text
"auto" 时默认使用 base model dtype。
```

实际赋值发生在 `LoRAConfig.verify_with_model_config()`：

```python
if self.lora_dtype in (None, "auto"):
    self.lora_dtype = model_config.dtype
```

---

## 9. LoRA 和多模态 adapter 的关系

普通语言模型 LoRA 主要作用在 language model 模块。

多模态模型还可能支持 tower / connector LoRA：

```python
enable_tower_connector_lora: bool = False
```

`LoRAModelManager._maybe_init_mm()` 会为不同模型部分准备不同 punica wrapper：

```text
language_model wrapper
tower_model wrapper
connector wrapper
```

定义：`vllm/lora/model_manager.py` 的 `LoRAModelManager._maybe_init_mm`

执行多模态 encoder 前，如果支持 tower/connector LoRA，会基于 encoder input 构造独立 mapping：

```python
def set_active_mm_loras(...):
    ...
    lora_manager.set_active_adapters(
        lora_requests,
        LoRAMapping(
            tuple(token_lora_mapping),
            tuple(prompt_lora_mapping),
            is_prefill=True,
            type=LoRAMappingType.TOWER,
        ),
    )
```

connector 也类似：

```python
lora_manager.set_active_adapters(
    lora_requests,
    LoRAMapping(
        index_mapping=tuple(connector_token_mapping.tolist()),
        prompt_mapping=tuple(prompt_lora_mapping),
        is_prefill=True,
        type=LoRAMappingType.CONNECTOR,
    ),
)
```

定义：`vllm/v1/worker/gpu/mm/lora.py` 的 `set_active_mm_loras`；由 `GPUModelRunner.prepare_inputs` 调用。

所以多模态 LoRA 的角色可以理解为：

```text
language LoRA：
  作用于语言模型 token forward。

tower / connector LoRA：
  作用于多模态 encoder / projector 等模块。
```

但这个能力是实验特性，并非所有多模态模型都支持。`LoRAConfig.verify_with_compilation_config()` 还会拒绝它与 `cudagraph_mm_encoder=True` 同时使用。

---

## 10. LoRA 和并行的关系

LoRA 不替代 TP / PP / DP；它必须适配这些并行方式。

从当前代码能看到几个关键点。

### 10.1 Tensor parallel 下需要切 LoRA A/B

`BaseLayerWithLoRA` 定义：

```text
slice_lora_a()
slice_lora_b()
```

定义：`vllm/lora/layers/base.py` 的 `BaseLayerWithLoRA`

`set_lora()` 时如果 `tp_size > 1` 会切分：

```python
if self.tp_size > 1:
    lora_a = self.slice_lora_a(lora_a)
    lora_b = self.slice_lora_b(lora_b)
```

定义：`vllm/lora/layers/base_linear.py` 的 `BaseLinearLayerWithLoRA.set_lora`

### 10.2 fully_sharded_loras 控制切分方式

`LoRAConfig.fully_sharded_loras` 的注释说明：

```text
默认只对部分 LoRA 计算做 tensor parallel shard；
开启后使用 fully sharded layers；
在高 sequence length / 高 rank / 高 TP size 时可能更快。
```

同时它与 `VLLM_LORA_ENABLE_DUAL_STREAM` 不兼容，`_validate_lora_config()` 会给出告警并关闭该环境变量。

### 10.3 PP 下只有存在的 layer 会被包装

`LoRAModelManager._create_lora_modules()` 会跳过 `PPMissingLayer`：

```python
if isinstance(module, PPMissingLayer):
    continue
```

定义：`vllm/lora/model_manager.py` 的 `LoRAModelManager._create_lora_modules`

这说明 pipeline parallel 下，每个 stage 只对本 rank 实际持有的模块注入 LoRA。

---

## 11. LoRA 生命周期的三个状态

### 11.1 Registered

adapter 已经作为 `LoRAModel` 注册到 manager：

```text
_registered_adapters[lora_id] = LoRAModel
```

定义：`vllm/lora/model_manager.py` 的 `LoRAModelManager._add_adapter`

它表示：

```text
adapter 已加载到 manager 管理范围内，通常在 CPU/cache 侧有权重对象。
```

### 11.2 Active

adapter 已经被放入 GPU LoRA slot：

```python
self._active_adapters[lora_id] = None
self.lora_index_to_id[index] = lora_model.id
```

并逐模块 `module.set_lora(index, module_lora.lora_a, module_lora.lora_b)`。

定义：`vllm/lora/model_manager.py` 的 `LoRAModelManager.activate_adapter`

它表示：

```text
这个 adapter 可以被当前 forward 的 LoRAMapping 引用。
```

### 11.3 Mapped

当前 batch 的 token/prompt mapping 已经写入 punica wrapper：

```python
punica_wrapper.update_metadata(
    mapping,
    self.lora_index_to_id,
    self.lora_slots + 1,
    self.vocab_size,
)
```

定义：`vllm/lora/model_manager.py` 的 `LoRAModelManager._set_adapter_mapping`

`set_adapter_mapping()` 会同时比较 mapping 和当前 slot 布局（`lora_index_to_id`），两者任一变化才更新 metadata。原因是 out-of-band 的 `add_lora()` 可能在 running batch 不变时触发 LRU 淘汰并重新分配 slot。

它表示：

```text
当前这次 forward 中，每个 token 应该用哪个 active LoRA slot。
```

三个状态的关系：

```text
registered：adapter 已被 manager 认识；
active：adapter 权重已进入 LoRA slot；
mapped：本轮 batch 的 token 已指向具体 LoRA slot。
```

---

## 12. LoRA 的限制和边界

### 12.1 lora_int_id 必须大于 0

`LoRARequest.__post_init__()` 会检查：

```python
if self.lora_int_id < 1:
    raise ValueError(f"id must be > 0, got {self.lora_int_id}")
```

定义：`vllm/lora/request.py` 的 `LoRARequest.__post_init__`

因为 runtime 中 `0` 用来表示“无 LoRA”。

### 12.2 单 batch LoRA 数不能超过 max_loras

LRU worker manager 会检查：

```python
if len(loras_map) > self._adapter_manager.lora_slots:
    raise RuntimeError(...)
```

定义：`vllm/lora/worker_manager.py` 的 `LRUCacheWorkerLoRAManager._apply_adapters`

普通 worker manager 用 `adapter_slots` 做同样检查：

定义：`vllm/lora/worker_manager.py` 的 `WorkerLoRAManager._apply_adapters`

### 12.3 CPU cache 容量不能小于 GPU LoRA slots

`LoRAConfig._validate_lora_config()` 校验：

```python
if self.max_cpu_loras is None:
    self.max_cpu_loras = self.max_loras
elif self.max_cpu_loras < self.max_loras:
    raise ValueError(...)
```

定义：`vllm/config/lora.py` 的 `LoRAConfig._validate_lora_config`（`model_validator(mode="after")`）

含义：

```text
CPU 侧至少要能容纳 GPU 同时活跃的 LoRA 数。
```

`LoRAModelManager.__init__()` 里也有 `assert self.capacity >= self.lora_slots`。

### 12.4 只支持被 vLLM 识别的 target modules

`_create_lora_modules()` 中分两种情况：

```text
target_modules 为 None：
  用 is_supported_lora_module(module_name, module, supported_lora_modules) 判断。

指定了 target_modules：
  用 _match_target_modules(module_name) 判断，
  它内部调用 is_in_target_modules(module_name, target_modules, packed_modules_mapping)。
```

定义：`vllm/lora/model_manager.py` 的 `LoRAModelManager._create_lora_modules` / `_match_target_modules`

如果用户指定了 `target_modules`，但匹配到的模块无法被 LoRA wrapper 替换，会抛 `ValueError`；未指定 `target_modules` 时只告警并跳过。

---

## 13. 容易疑惑的点

### 13.1 LoRARequest 是否代表 adapter 已经加载？

不是。

`LoRARequest` 只携带 adapter 的 name / id / path。真正加载发生在：

```text
WorkerLoRAManager._load_adapter()
```

定义：`vllm/lora/worker_manager.py` 的 `WorkerLoRAManager._load_adapter`

### 13.2 add_lora 和请求携带 LoRARequest 是一回事吗？

不是。

```text
请求携带 LoRARequest：
  表示这个请求希望使用某个 adapter。

add_lora：
  控制面显式把 adapter 加载到 worker manager。
```

在 LRU manager 下，如果请求需要的 LoRA 尚未加载，执行前也会自动加载。

### 13.3 LoRA 是否改变 tokenizer？

不改变。

LoRA 可能带 extra vocab 或 embedding/lm_head 相关权重，但 tokenizer 和 chat template 仍是输入处理层职责。

### 13.4 LoRA 是否改变 KV cache？

不直接管理 KV cache。

LoRA 改变 forward 计算，因此从语义上会影响 KV 的内容；但 KV block 的分配、释放、prefix cache 管理仍在 KV cache manager。prefix cache key 会包含 LoRA 名称与路径，避免不同 adapter 复用同一份 KV。

### 13.5 无 LoRA 请求在 mapping 中如何表达？

`LoraState` 中 `NO_LORA_ID = 0`，无 LoRA 请求的 `lora_ids[req_index]` 为 0。

定义：`vllm/v1/worker/gpu/lora_utils.py` 的 `LoraState.add_request`

LoRARequest 的 `lora_int_id` 必须大于 0，也正是为了把 0 留给 no-LoRA。

### 13.6 LoRA 是否只用于 Linear？

不只。

当前 LoRA layer 目录包含：

```text
base_linear.py
column_parallel_linear.py
row_parallel_linear.py
replicated_linear.py
vocab_parallel_embedding.py
logits_processor.py
fused_moe.py
classifier.py
custom_layer.py
```

所以它可以作用于 Linear、Embedding、LM head/logits processor、MoE、classification head 等被支持模块。

---

## 14. 总结

LoRA 在 vLLM 中不是一个单独的 layer 小功能，而是一条贯穿配置、请求、worker 管理、batch 状态、layer wrapper 和 kernel mapping 的执行链路。

最完整的压缩版是：

```text
LoRAConfig 决定服务是否启用 LoRA 以及资源上限；
LoRARequest 决定某个请求想用哪个 adapter；
WorkerLoRAManager 负责加载和生命周期；
LoRAModelManager 负责把 adapter 放入模型 LoRA slot；
LoraState 负责 batch 内 request/token 到 lora_id 的映射；
LoRA-wrapped layer 负责执行 base output + LoRA delta；
sampler 仍然只消费最终 logits。
```

如果只记住一句话：

```text
LoRA 是 vLLM 中请求级可切换的增量权重机制；它复用 base model，通过 manager 管理 adapter，通过 token 级 mapping 支持 batch 混合执行，并在 LoRA layer 中把低秩 delta 叠加到模型 forward 上。
```
