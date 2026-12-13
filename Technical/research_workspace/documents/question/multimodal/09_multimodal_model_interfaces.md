# 09. 多模态模型类需要提供什么接口？

源码位置：

- `vllm/model_executor/models/interfaces.py`
- `vllm/model_executor/models/utils.py`
- `vllm/model_executor/models/registry.py`
- `vllm/multimodal/registry.py`
- `vllm/multimodal/inputs.py`
- `vllm/multimodal/processing/processor.py`
- `vllm/multimodal/encoder_budget.py`
- `vllm/config/model.py`
- `vllm/config/multimodal.py`
- `vllm/v1/worker/gpu/mm/encoder_runner.py`
- `vllm/v1/worker/gpu/mm/lora.py`
- `vllm/v1/worker/gpu/mm/rope.py`
- `vllm/v1/worker/gpu/model_states/interface.py`
- `vllm/v1/worker/gpu/model_states/mm_pruning.py`
- `vllm/v1/worker/encoder_cudagraph.py`
- `vllm/model_executor/models/llava.py`
- `vllm/model_executor/models/qwen2_vl.py`

本问题关注：vLLM 如何识别一个模型是多模态模型；多模态模型类需要提供哪些接口；processor 如何把原始 image / audio / video / prompt_embeds 转成模型 kwargs 和 placeholder；`GPUModelRunner` 通过 `ModelState` / `EncoderRunner` 如何调用模型侧 encoder、缓存 multimodal embeddings、把 embeddings 合并回文本 token 位置，并继续 decoder forward。

---

## 1. 一句话回答

vLLM 中多模态模型类的核心契约是实现 `SupportsMultiModal`：

```text
模型类继承 SupportsMultiModal
  → 通过 MULTIMODAL_REGISTRY.register_processor(...) 注册 processor / info / dummy builder
  → ModelRegistry.inspect_model_cls() 标记 supports_multimodal=True
  → ModelConfig 初始化 MultiModalConfig
  → ModelConfig.supports_multimodal_inputs 判断本次是否真正启用多模态输入
  → EncoderRunner.execute_mm_encoder() 调用 model.embed_multimodal(**mm_kwargs_batch)
  → EncoderRunner.gather_mm_embeddings() 取 encoder cache 中当前窗口需要的 embedding
  → model.embed_input_ids(input_ids, multimodal_embeddings, is_multimodal)
  → _merge_multimodal_embeddings() 把多模态 embedding scatter 到 placeholder token 位置
  → model.forward(..., inputs_embeds=inputs_embeds, **model_inputs)
```

所以多模态模型类不只是多一个 vision tower。它至少要回答三类问题：

```text
1. 我是不是多模态模型？
   通过继承 SupportsMultiModal / supports_multimodal=True 暴露给 registry。

2. 原始媒体如何进入模型？
   通过 MULTIMODAL_REGISTRY.register_processor(...) 注册处理器，产出 mm_kwargs、mm_hashes、mm_placeholders。

3. 媒体特征如何变成 decoder 可吃的输入？
   通过 embed_multimodal() 生成 embedding，再通过 embed_input_ids() / _merge_multimodal_embeddings() 合并到文本 embedding。
```

---

## 2. 最小主链路

以 V1 `GPUModelRunner` 为主，执行链路可以记为：

```text
请求进入引擎前 / processor 阶段：
raw multimodal data
  → MultiModalProcessor.apply(...)
  → prompt_token_ids
  → mm_kwargs
  → mm_hashes
  → mm_placeholders / PlaceholderRange
  → MultiModalFeatureSpec

调度和 worker 阶段：
SchedulerOutput.scheduled_encoder_inputs
  → ModelState.execute_mm_encoder()
  → EncoderRunner.prepare_mm_inputs()
  → EncoderRunner.execute_mm_encoder()
  → model.embed_multimodal(**mm_kwargs_batch)
  → EncoderCache.encoder_outputs[identifier] = embedding

本轮 forward 前：
EncoderRunner.gather_mm_embeddings()
  → 按当前 token window 从 encoder_outputs 切片
  → 生成 mm_embeds
  → 生成 is_mm_embed bool mask

合并输入：
model.embed_input_ids(
    input_ids,
    multimodal_embeddings=mm_embeds,
    is_multimodal=is_mm_embed,
)
  → text embeddings
  → _merge_multimodal_embeddings()
  → inputs_embeds

真正 forward：
GPUModelRunner.execute_model() 组出 model_inputs：
    input_ids=None 或 raw input_ids,
    positions=positions,
    inputs_embeds=inputs_embeds,
    **model_state.prepare_inputs(...),
  → model.forward()
  → hidden_states
  → compute_logits() / pooler
```

关键分界点在 `ModelState.prepare_inputs_embeds()`：

```text
支持多模态 + PP first rank：
  跑多模态 encoder，合并 embeddings，forward 使用 inputs_embeds。

普通文本模型：
  不提前 embed，forward 使用 input_ids。

encoder-decoder 模型：
  也复用 EncoderRunner.execute_mm_encoder()，但 encoder 输出通过 forward 的
  encoder_outputs kwarg 传给 decoder，不走 prompt replacement 合并路径。
```

---

## 3. vLLM 如何识别模型是多模态模型

### 3.1 模型类层：`SupportsMultiModalEmbeddings` 与 `SupportsMultiModal`

当前接口分两层。底层是"能合并外部多模态 embedding"的模型：

```python
@runtime_checkable
class SupportsMultiModalEmbeddings(Protocol):
    supports_multimodal_embeddings: ClassVar[Literal[True]] = True

    @overload
    def embed_input_ids(
        self,
        input_ids: Tensor,
        multimodal_embeddings: None = None,
        *,
        is_multimodal: Tensor | None = None,
    ) -> Tensor: ...
```

上层才是完整的多模态模型协议：

```python
@runtime_checkable
class SupportsMultiModal(SupportsMultiModalEmbeddings, Protocol):
    supports_multimodal: ClassVar[Literal[True]] = True
```

这意味着模型类只要继承 `SupportsMultiModal`，`supports_multimodal(model)` 就会返回 True。

判断函数非常直接：

```python
def supports_multimodal(model):
    return getattr(model, "supports_multimodal", False)
```

把两层拆开的意义是：某些 draft 模型只消费 target 已合并好的 embeddings，不需要自己的 processor，只需要 `SupportsMultiModalEmbeddings`。

### 3.2 capability flag 与辅助判断

`SupportsMultiModal` 上还声明了几个能力开关：

```text
supports_multimodal_raw_input_only  ：模型支持多模态，但只吃 raw input，不走常规 embedding 合并路径。
supports_encoder_tp_data            ：是否支持 multimodal_config.mm_encoder_tp_mode="data"。
supports_mm_device_do_normalize      ：是否支持 multimodal_config.mm_device_do_normalize。
supports_tower_connector_lora        ：是否支持 lora_config.enable_tower_connector_lora。
requires_raw_input_tokens            ：即使走多模态 inputs_embeds，模型 forward 仍需要原始 input_ids。
```

对应辅助判断函数在 `vllm/model_executor/models/interfaces.py`：

```text
supports_multimodal(model)
supports_multimodal_embeddings(model)
supports_multimodal_raw_input_only(model)
requires_raw_input_tokens(model)
supports_multimodal_encoder_tp_data(model)
supports_multimodal_pruning(model)
```

它们都是对模型（类或实例）上同名类属性的 `getattr`。

另外还有两个独立的可选协议：

```text
SupportsMultiModalPruning：
  supports_multimodal_pruning / supported_video_pruning_methods / recompute_mrope_positions(...)

SupportsEncoderCudaGraph：
  supports_encoder_cudagraph / get_encoder_cudagraph_config() / get_input_modality(...)
  / get_max_frames_per_video() / get_encoder_cudagraph_budget_range(...)
  / get_encoder_cudagraph_item_specs(...) / select_encoder_cudagraph_items(...)
  / prepare_encoder_cudagraph_capture_inputs(...)
```

### 3.3 registry 层：`_ModelInfo.supports_multimodal`

`ModelRegistry` inspect 模型类时会把接口能力固化到 `_ModelInfo`：

```python
supports_multimodal=supports_multimodal(model),
supports_multimodal_raw_input_only=supports_multimodal_raw_input_only(model),
requires_raw_input_tokens=requires_raw_input_tokens(model),
supports_multimodal_encoder_tp_data=supports_multimodal_encoder_tp_data(model),
supported_video_pruning_methods=...,
supports_mm_device_do_normalize=...,
```

对外判断多模态模型的方法是 `ModelRegistry.is_multimodal_model(architectures, model_config)`，它 inspect 模型类后返回 `model_info.supports_multimodal`。

而模型类的解析链路是：

```text
HF config.architectures
  → ModelRegistry.inspect_model_cls(...)
  → _normalize_arch(...)
  → _try_inspect_model_cls(...)
  → _ModelInfo.from_model_cls(...)
```

或真正加载时：

```text
HF config.architectures
  → ModelRegistry.resolve_model_cls(...)
  → _try_load_model_cls(...)
```

### 3.4 `ModelConfig` 层：只有支持多模态才初始化 `MultiModalConfig`

`ModelConfig` 初始化时会在 `_model_info.supports_multimodal` 为真时构造 `MultiModalConfig`：

```python
if self._model_info.supports_multimodal:
    mm_config_kwargs = dict(...)
    self.multimodal_config = MultiModalConfig(**mm_config_kwargs)
```

`ModelConfig.is_multimodal_model` 不是再次 inspect 模型类，而是看 `multimodal_config` 是否存在：

```python
@property
def is_multimodal_model(self) -> bool:
    return self.multimodal_config is not None
```

所以这里有两个层次：

```text
模型类能力：_model_info.supports_multimodal
运行时配置：model_config.multimodal_config is not None
```

模型类支持多模态，才会有 `MultiModalConfig`；有 `MultiModalConfig`，才会被运行时当作多模态模型配置处理。

`ModelConfig` 还会用 `_model_info.supported_video_pruning_methods` 校验用户选择的 video pruning 方法是否被该模型实现。

### 3.5 `ModelConfig.supports_multimodal_inputs`：支持不等于本次启用

运行时真正用来判断"要不要建多模态基础设施"的是：

```python
@property
def supports_multimodal_inputs(self) -> bool:
    return self._cached_supports_multimodal_inputs()
```

它内部调用 `_supports_multimodal_inputs()`，主干逻辑是：

```python
if not self.is_multimodal_model:
    return False

info = MULTIMODAL_REGISTRY.get_processing_info(self)

if all(mm_config.get_limit_per_prompt(modality) == 0
       for modality in info.supported_mm_limits):
    if mm_config.enable_mm_embeds:
        return True
    return False

return True
```

这段逻辑说明：

```text
模型类支持多模态
  不代表当前请求一定走多模态；

如果所有 supported modalities 的 limit 都是 0：
  默认按 text-only 跑；

但如果 enable_mm_embeds=True：
  即使 encoder 不跑，也要保留多模态基础设施，
  因为用户可能传入预计算 embeddings。
```

另外，模型声明了 `SupportsMultiModal` 却没有注册 processor 时，`get_processing_info()` 会抛 `ValueError`；除 `runner_type == "draft"` 外会打 warning 并按 text-only 处理。`_cached_supports_multimodal_inputs()` 按 `(is_multimodal_model, runner_type, mm_config 关键字段)` 缓存结果，避免重复查询 registry。

---

## 4. 多模态模型类的核心接口

### 4.1 `get_placeholder_str()`：聊天模板里的占位字符串

接口：

```python
@classmethod
def get_placeholder_str(cls, modality: str, i: int) -> str | None:
    ...
```

它用于告诉上层渲染 / chat utils：某种 modality 的第 i 个 item 在 prompt 中应该用什么字符串占位。

LLaVA 示例：

```python
if modality.startswith("image"):
    return "<image>"

raise ValueError("Only image modality is supported")
```

Qwen2-VL 示例：

```python
if modality.startswith("image"):
    return "<|vision_start|><|image_pad|><|vision_end|>"
if modality.startswith("video"):
    return "<|vision_start|><|video_pad|><|vision_end|>"

raise ValueError("Only image or video modality is supported")
```

### 4.2 `embed_multimodal()`：模型侧 encoder 入口

接口：

```python
def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
    ...
```

这是模型类最核心的多模态接口。`EncoderRunner.execute_mm_encoder()` 最终调用的就是它：

```python
batch_outputs = self.model.embed_multimodal(**mm_kwargs_batch)
```

返回类型是 `MultiModalEmbeddings`：

```python
MultiModalEmbeddings = list[Tensor] | Tensor | tuple[Tensor, ...]
```

约定：

```text
1. 可以返回 list / tuple，每个元素是一个媒体 item 的 2D tensor；
2. 也可以返回一个 3D tensor，用 batch 维度表示多个媒体 item；
3. 返回顺序必须和媒体 item 在 prompt 中出现的顺序一致。
```

接口 docstring 明确写了这个顺序约束：returned multimodal embeddings must be in the same order as the appearances of their corresponding multimodal data item in the input prompt。

### 4.3 `embed_input_ids()`：文本 embedding 和多模态 embedding 的统一入口

`SupportsMultiModal` 提供了默认实现：

```python
def embed_input_ids(
    self,
    input_ids: Tensor,
    multimodal_embeddings: MultiModalEmbeddings | None = None,
    *,
    is_multimodal: Tensor | None = None,
) -> Tensor:
    inputs_embeds = self._embed_text_input_ids(
        input_ids,
        self.get_language_model().embed_input_ids,
        is_multimodal=is_multimodal,
    )

    if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
        return inputs_embeds

    return _merge_multimodal_embeddings(
        inputs_embeds=inputs_embeds,
        multimodal_embeddings=multimodal_embeddings,
        is_multimodal=_require_is_multimodal(is_multimodal),
    )
```

它做两件事：

```text
1. 调 language model 的 embed_input_ids() 得到文本 embeddings；
2. 如果有 multimodal_embeddings，就按 is_multimodal mask 把它们覆盖到 placeholder 位置。
```

`is_multimodal` 是必填项（传 multimodal_embeddings 时），缺失会由 `_require_is_multimodal()` 抛出明确的 `ValueError`。

`EncoderRunner.get_inputs_embeds()` 中，多模态路径会调用：

```python
x = self.model.embed_input_ids(
    input_ids, multimodal_embeddings=mm_embeds, is_multimodal=is_mm_embed
)
self.inputs_embeds[: x.shape[0]] = x
return self.inputs_embeds
```

注意：`embed_input_ids()` 的默认实现依赖 `get_language_model()` 能找到底层语言模型。

### 4.4 `get_language_model()`：找到真正的文本 decoder

它优先使用 `_mark_language_model()` 记录的 `_language_model_names`，并按名称公共前缀逐级 `getattr` 下去：

```text
_language_model_names
  → common_prefix(...)
  → getattr(...)
  → _is_language_model(candidate)
  → 返回语言模型
```

`_is_language_model()` 的判断是：对象同时有可调用的 `embed_input_ids` 和 `forward`。

结果会缓存在模块级 `_language_model_by_module`（`weakref.WeakKeyDictionary`）里，避免每步重复查找。

如果模型类没有用 `_mark_language_model()`，也没有 child 暴露 `embed_input_ids`，默认 `embed_input_ids()` 会失败。

典型写法见 LLaVA：

```python
with self._mark_language_model(vllm_config):
    self.language_model = init_vllm_registered_model(...)
```

Qwen2-VL 也是同样模式：

```python
with self._mark_language_model(vllm_config):
    self.language_model = init_vllm_registered_model(
        vllm_config=vllm_config,
        prefix=maybe_prefix(prefix, "language_model"),
        architectures=["Qwen2ForCausalLM"],
    )
```

### 4.5 `_mark_tower_model()` / `_mark_language_model()` / `_mark_composite_model()`

`SupportsMultiModal` 提供三个 context manager：

```text
_mark_language_model(vllm_config, *, targets=None)
_mark_tower_model(vllm_config, modalities, *, targets=None, auto_offload=True)
_mark_composite_model(vllm_config, *, language_targets, tower_targets)
```

它们的作用不是 forward，而是初始化、裁剪和 offload：

```text
_mark_language_model：
  标记语言模型模块；
  在 --mm-encoder-only 模式下可以把 language model 换成 StageMissingLayer，跳过初始化。

_mark_tower_model：
  标记视觉 / 音频 / 视频 tower；
  当某个 modality 的 --limit-mm-per-prompt 为 0 时，可以跳过对应 tower 初始化；
  auto_offload 为真时会把 tower 权重交给 offloader 包装。

_mark_composite_model：
  同时标记 language model 和多个 modality tower，内部用 ExitStack 组合上面两个。
```

LLaVA：

```text
_mark_tower_model(vllm_config, "image")
  → input_norm
  → vision_tower
  → multi_modal_projector

_mark_language_model(vllm_config)
  → language_model
```

Qwen2-VL：

```text
_mark_tower_model(vllm_config, {"image", "video"})
  → visual

_mark_language_model(vllm_config)
  → language_model
```

### 4.6 `configure_mm_token_handling()`：处理 OOV 多模态 token

接口实现：

```python
def configure_mm_token_handling(self, vocab_size: int, mm_token_ids: list[int]):
    self._has_oov_mm_tokens = any(tok_id >= vocab_size for tok_id in mm_token_ids)
```

如果 placeholder token id 超出文本 vocab，`embed_input_ids()` 不能直接把这些 id 喂给 embedding table。默认实现会在 `_embed_text_input_ids()` 中把多模态位置先 mask 成 0，再取文本 embedding：

```python
if is_multimodal is not None and self._has_oov_mm_tokens:
    in_vocab_ids = input_ids.masked_fill(
        is_multimodal.to(device=input_ids.device, non_blocking=True), 0
    )
    return embed_input_ids(in_vocab_ids)

return embed_input_ids(input_ids)
```

随后多模态 embedding 会覆盖这些位置，所以 placeholder id 本身不会影响最终输入。

LLaVA 在初始化中调用：

```python
self.configure_mm_token_handling(
    vocab_size=config.text_config.vocab_size,
    mm_token_ids=[config.image_token_index],
)
```

### 4.7 `forward()` / `compute_logits()` / `load_weights()`：仍然是普通模型契约

多模态模型最终仍然需要像普通 generation model 一样暴露：

```text
forward(input_ids=None, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs)
compute_logits(hidden_states)
load_weights(weights)
```

LLaVA 的 forward docstring 说明了关键点：prompt 中已经为图像 embedding 插入了足够的 placeholder token，因此 `positions` 和 attention metadata 与最终 embedding 序列长度一致。

它实际 forward 给语言模型：

```python
hidden_states = self.language_model.model(
    input_ids, positions, intermediate_tensors, inputs_embeds=inputs_embeds
)
```

logits 仍然委托给语言模型：

```python
return self.language_model.compute_logits(hidden_states)
```

### 4.8 `get_mm_mapping()` / `get_mm_lora_token_counts()`：LoRA 和模块映射需要

多模态模型还会提供：

```text
get_mm_mapping() -> MultiModelKeys
get_mm_lora_token_counts(*, modality, mm_kwargs, num_mm_embeds) -> (tower_tokens, connector_tokens)
```

它们不是最小 forward 路径必需，但被 tower / connector LoRA 路径使用。

`get_mm_lora_token_counts()` 是 `SupportsMultiModal` 上的方法，基类默认抛 `NotImplementedError`，要求模型显式实现才能支持 tower/connector LoRA。

`set_active_mm_loras()`（`vllm/v1/worker/gpu/mm/lora.py`）调用：

```python
tower_tokens, connector_tokens = model.get_mm_lora_token_counts(
    modality=mm_feature.modality,
    mm_kwargs=mm_feature.data,
    num_mm_embeds=pos_info.get_num_embeds(),
)
```

然后分别设置 `LoRAMappingType.TOWER` 与 `LoRAMappingType.CONNECTOR` 的 mapping；connector mapping 还要求 `model.get_mm_mapping()` 声明了 `connector` 字段。

LLaVA 示例：

```python
def get_mm_mapping(self) -> MultiModelKeys:
    return MultiModelKeys.from_string_field(
        language_model="language_model",
        connector="multi_modal_projector",
        tower_model="vision_tower",
    )
```

它的 `get_mm_lora_token_counts()` 在 CLIP vision config 下返回 `(num_images * num_vision_tokens, num_mm_embeds)`，其他配置返回 `(num_mm_embeds, num_mm_embeds)`。

Qwen2-VL 则按 spatial merge 折算：

```python
merge_size = vision_config.spatial_merge_size
return num_mm_embeds * merge_size**2, num_mm_embeds
```

### 4.9 可选协议：`SupportsMultiModalPruning`

pruning 模型（Qwen2.5-VL / Qwen3-VL / Nemotron-Nano-VL EVS 等）实现：

```text
supports_multimodal_pruning = True
supported_video_pruning_methods = ("evs",)   # 可按模型覆盖
recompute_mrope_positions(input_ids, multimodal_embeddings, mrope_positions, num_computed_tokens)
  -> (multimodal_embeddings, mrope_positions, mrope_position_delta)
```

`MultiModalPruner.recompute()` 会在 `DefaultModelState.prepare_inputs_embeds()` 里调用它，把裁剪后变化的视觉 token 数同步到 M-RoPE 位置上。

pruning 模型的 `embed_multimodal()` 会把 mrope-position 通道追加在 embedding 尾部，`MultiModalPruner` 负责剥离（`strip()` / 返回 cleaned embeddings）。

### 4.10 可选协议：`SupportsEncoderCudaGraph`

希望 encoder 也被 CUDA graph 捕获的模型实现：

```text
supports_encoder_cudagraph = True
get_encoder_cudagraph_config() -> EncoderCudaGraphConfig     # 必填
get_input_modality(mm_kwargs) -> str                          # 默认 "image"
get_max_frames_per_video() -> int
get_encoder_cudagraph_budget_range(vllm_config) -> (min, max)  # 协议有默认实现
get_encoder_cudagraph_item_specs(mm_kwargs) -> list[EncoderItemSpec]
select_encoder_cudagraph_items(mm_kwargs, indices) -> ...
prepare_encoder_cudagraph_capture_inputs(...) -> ...
```

`EncoderCudaGraphManager` 在 `ModelState.__init__()` 中创建，条件是未强制 eager、`compilation_config.cudagraph_mm_encoder` 打开、且 `supports_encoder_cudagraph(model)`。执行时 `EncoderRunner.execute_mm_encoder()` 用 `cg_manager.is_captured()` / `cg_manager.supports_batch(modality, mm_kwargs_batch)` 判断能否用 graph 回放。

Qwen2-VL 只实现了前三项（`get_encoder_cudagraph_config` / `get_input_modality` / `get_max_frames_per_video`），其余走协议默认实现。

---

## 5. processor 注册：模型类还必须告诉 vLLM 怎么处理原始媒体

### 5.1 `MULTIMODAL_REGISTRY.register_processor(...)`

多模态模型类通常会被装饰器包住：

```python
@MULTIMODAL_REGISTRY.register_processor(
    processor_factory,
    info=processing_info_factory,
    dummy_inputs=dummy_inputs_builder_factory,
)
class SomeMultimodalModel(nn.Module, SupportsMultiModal, ...):
    ...
```

注册逻辑会写入模型类：

```python
model_cls._processor_factory = _ProcessorFactories(
    info=info,
    dummy_inputs=dummy_inputs,
    processor=processor,
)
```

`MultiModalRegistry._get_model_cls()` 会要求多模态模型类有 `_processor_factory`：

```python
if not hasattr(model_cls, "_processor_factory"):
    raise ValueError("Model class ... has no registered multimodal processor")
```

所以：

```text
继承 SupportsMultiModal
  只说明模型类有多模态能力；

注册 processor
  才说明 vLLM 知道如何把请求里的媒体数据转成这个模型的输入格式。
```

`MultiModalRegistry` 对外只暴露 `get_processing_info()` / `create_processor()`（以及 `requires_rust_frontend()` 之类的处理器属性查询），`supports_multimodal_inputs` 这类判断已经移到 `ModelConfig` 上。

### 5.2 processor 产物：`prompt_token_ids` / `mm_kwargs` / `mm_hashes` / `mm_placeholders`

processor 的核心职责是：

```text
1. 调 HF processor / 自定义 processor，把原始媒体转成 pixel_values / grid_thw / audio features 等；
2. 修改 prompt，把 <image> / <video> 等占位符扩展成真实数量的 placeholder token；
3. 记录每个媒体 item 在 prompt token 序列中的 range；
4. 生成 hash，便于 worker 侧 encoder cache 复用；
5. 生成 dummy inputs，用于 profiling / cache / memory planning。
```

`PromptUpdate` 定义了如何插入或替换 prompt 中的占位内容：

```python
class PromptUpdate(ABC):
    modality: str
    target: PromptUpdateTarget

    @property
    def content(self) -> PromptUpdateContent: ...

    @property
    def mode(self) -> UpdateMode: ...
```

具体子类有 `PromptInsertion` / `PromptReplacement`，`UpdateMode` 描述 `insert` / `replace` 模式。`PromptUpdateDetails.is_embed` 则精确标记一段 replacement 里哪些 token 真的要被 embedding 覆盖。

`find_mm_placeholders()` / `PlaceholderFeaturesInfo` 最终把结果转成 `PlaceholderRange`：

```python
@dataclass(slots=True)
class PlaceholderFeaturesInfo:
    modality: str
    item_idx: int
    start_idx: int
    tokens: list[int]
    is_embed: torch.Tensor | None

    def to_range(self) -> PlaceholderRange:
        return PlaceholderRange(
            offset=self.start_idx,
            length=self.length,
            is_embed=self.is_embed,
        )
```

其中 `is_embed` 很重要：某些模型的替换文本里并不是所有 token 都要被多模态 embedding 覆盖，`is_embed` 可以精确标记哪些位置是 embedding 位置。

### 5.3 dummy inputs：不是可选的边角功能

注册 processor 时必须提供 `dummy_inputs`。`BaseMultiModalProcessor.get_dummy_mm_inputs()` 会用它生成 profiling 输入，`MultiModalBudget`（`vllm/multimodal/encoder_budget.py`）则用它算出：

```text
encoder_compute_budget
encoder_cache_size
mm_max_toks_per_item / mm_max_items_per_prompt / mm_max_items_per_batch
```

`Scheduler` 初始化时用这些值设置 `max_num_encoder_input_tokens` 和 `EncoderCacheManager` 的 `cache_size`；`EncoderRunner.profile_encoder_cache()` 用 `budget.get_dummy_encoder_profile_inputs()` 系列方法构造 profiling 输入并实测 encoder cache 占用。

因此新增一个多模态模型时，只实现 `embed_multimodal()` 不够，还要补齐 processing info 和 dummy input builder。

---

## 6. `GPUModelRunner` / `ModelState` 如何调用这些接口

### 6.1 `ModelState.execute_mm_encoder()`：收集本轮需要跑 encoder 的媒体输入

入口：

```python
def execute_mm_encoder(
    self, scheduled_encoder_inputs: dict[str, list[int]]
) -> None:
```

它先把本轮 item 收集出来：

```text
mm_hashes, mm_kwargs = self.encoder_runner.prepare_mm_inputs(scheduled_encoder_inputs)
```

特殊情况：`prompt_embeds` 是 passthrough modality，已经是模型 embedding 空间的 tensor，不需要 encoder，`prepare_mm_inputs()` 里直接写进 `encoder_outputs`。

普通 image / audio / video 会经过分组 batching：

```python
if mm_kwargs:
    with self.encoder_runner.timed_encoder_operation(scheduled_encoder_inputs.keys()):
        encoder_outputs = self.encoder_runner.execute_mm_encoder(mm_kwargs)
    self.encoder_cache.encoder_outputs.update(zip(mm_hashes, encoder_outputs))
```

`EncoderRunner.execute_mm_encoder()` 内部：

```python
for modality, num_items, mm_kwargs_batch in group_and_batch_mm_kwargs(...):
    batch_outputs = model.embed_multimodal(**mm_kwargs_batch)   # 或 encoder cudagraph
    sanity_check_mm_encoder_outputs(batch_outputs, expected_num_items=num_items)
    encoder_outputs.extend(batch_outputs)
return [encoder_outputs[i] for i in np.argsort(order)]
```

### 6.2 为什么要分组 batching

`group_and_batch_mm_kwargs()` 的注释说明了当前策略：

```text
如果 item 字段不同（例如混合 image 和 embedding 输入）、或 MultiModalSharedField 取值不同，
就必须拆组；为了让 embed_multimodal 实现简单，同一个 batch 还被限制为同一 modality。
```

`EncoderRunner` 在分组前先按 modality 做稳定排序，把同 modality 的 item 聚在一起，再在输出后用 `np.argsort(order)` 还原输入顺序。

原因是 `embed_multimodal()` 的返回顺序必须和 prompt 中媒体出现顺序一致；如果任意重排 encoder batch，就必须额外重排 encoder outputs。

### 6.3 `gather_mm_embeddings()`：只取当前 chunk 需要的 embedding

入口：

```python
def gather_mm_embeddings(
    self, input_batch: InputBatch, draft_lookahead: int = 0
) -> tuple[list[torch.Tensor], torch.Tensor]:
```

它不是把整段 prompt 的所有多模态 embedding 都塞进本轮 forward，而是按当前调度窗口切片：

```text
input_batch.num_computed_tokens_np
input_batch.num_scheduled_tokens
mm_feature.mm_position.offset
mm_feature.mm_position.length
  → start_idx / end_idx
  → curr_embeds_start / curr_embeds_end
  → encoder_output[...] 切片
```

同时它会构造 `is_mm_embed`：

```python
is_mm_embed = torch.zeros(total_num_scheduled_tokens, dtype=torch.bool,
                          device="cpu", pin_memory=PIN_MEMORY)
...
is_mm_embed[req_start_pos + start_idx : req_start_pos + end_idx] |= (
    True if is_embed is None else is_embed
)
```

这个 mask 是后面 `_merge_multimodal_embeddings()` 的 scatter 位置依据。

### 6.4 `ModelState.prepare_inputs_embeds()`：把多模态路径折叠成统一 forward 输入

`DefaultModelState` 的多模态路径是：

```python
if self.supports_mm_inputs:
    self.execute_mm_encoder(scheduled_encoder_inputs)

input_ids_unpadded = input_batch.input_ids[: input_batch.num_tokens]

mm_embeds, is_mm_embed = self.gather_mm_embeddings(input_batch)
if self.mm_pruner is not None and mm_embeds:
    mm_embeds = self.mm_pruner.recompute(mm_embeds, input_batch, req_states)
    self.apply_staged_writes()

inputs_embeds = self.encoder_runner.get_inputs_embeds(
    input_ids_unpadded, mm_embeds, is_mm_embed
)
return inputs_embeds[: input_batch.num_tokens_after_padding]
```

`GPUModelRunner.execute_model()` 决定 forward 是否还传 `input_ids`：

```python
if inputs_embeds is not None and not requires_raw_input_tokens(self.model):
    input_ids = None
```

大多数多模态 decoder 只需要 `inputs_embeds`，所以 `input_ids=None`。少数模型声明 `requires_raw_input_tokens=True` 时，runner 会同时传 raw input ids。

### 6.5 真正的 forward 仍然由模型 `forward()` 完成

多模态合并完成后，后续和普通模型一样进入：

```python
self.model(
    input_ids=input_ids,
    positions=positions,
    intermediate_tensors=intermediate_tensors,
    inputs_embeds=inputs_embeds,
    **model_inputs,
)
```

这部分在执行文档的 `07_model_forward_and_logits.md` 中已经梳理过。这里要强调的是：多模态模型类的 `forward()` 必须能接受 `inputs_embeds`，并把它交给底层语言模型。

LLaVA / Qwen2-VL 都是直接把 `inputs_embeds` 转交给 `self.language_model.model(...)`。

---

## 7. embedding 合并的精确语义

### 7.1 `_merge_multimodal_embeddings()` 做的是覆盖，不是拼接

合并函数定义在 `vllm/model_executor/models/utils.py`：

```python
def _merge_multimodal_embeddings(
    inputs_embeds: torch.Tensor,
    multimodal_embeddings: NestedTensors,
    is_multimodal: torch.Tensor,
) -> torch.Tensor:
    mm_embeds_flat = _flatten_embeddings(multimodal_embeddings)
    inputs_embeds[is_multimodal] = mm_embeds_flat.to(dtype=input_dtype)
    return inputs_embeds
```

它的语义是：

```text
prompt token 序列已经提前插入 placeholder token；
KV cache、position、attention metadata 都按插入后的 token 长度计算；
合并时只把 placeholder token 对应位置的 text embedding 覆盖为多模态 embedding；
不会在 forward 前再改变序列长度。
```

这也是为什么 processor 必须准确计算 placeholder token 数。

### 7.2 数量不匹配会直接报错

如果 `mm_embeds_flat` 的 token 数和 `is_multimodal.sum()` 不一致，会报：

```text
Attempted to assign ... multimodal tokens to ... placeholders
```

这类错误通常说明：

```text
processor 计算的 placeholder 数量
  和
model.embed_multimodal() 实际输出的 feature token 数量
不一致。
```

排查时要同时看：

```text
ProcessingInfo / DummyInputsBuilder 的 feature token 估计
PromptReplacement / PromptInsertion 的 placeholder 展开
模型 vision/audio encoder 的输出 token 数
projector 是否改变 token 数
spatial merge / pixel shuffle / pruning 是否改变 token 数
```

### 7.3 `is_embed` 支持“只有部分 placeholder token 覆盖 embedding”

`PromptUpdateDetails.is_embed` 可以指定 full replacement 中哪些 token 真的由多模态 embedding 覆盖。

runner 侧会读取 `pos_info.is_embed`：

```python
if (is_embed := pos_info.is_embed) is not None:
    is_embed = is_embed[start_idx:end_idx]
    mm_embeds_item = encoder_output[curr_embeds_start:curr_embeds_end]
else:
    mm_embeds_item = encoder_output[start_idx:end_idx]
```

然后对 `is_mm_embed` 做 OR：

```python
is_mm_embed[req_start_pos + start_idx : req_start_pos + end_idx] |= (
    True if is_embed is None else is_embed
)
```

这使得像 Qwen 系列那样包含 `<|vision_start|>` / `<|vision_end|>` 的结构可以只替换中间真正的视觉 pad token，而不是覆盖所有特殊 token。

---

## 8. 代表模型：LLaVA

LLaVA 是典型的 image-only 多模态 decoder 模型。

### 8.1 类声明和注册

```python
@MULTIMODAL_REGISTRY.register_processor(
    _build_llava_or_pixtral_hf_processor,
    info=_build_llava_or_pixtral_hf_info,
    dummy_inputs=LlavaDummyInputsBuilder,
)
class LlavaForConditionalGeneration(
    nn.Module,
    SupportsLoRA,
    SupportsMultiModal,
    SupportsPP,
    SupportsEagle,
    SupportsEagle3,
):
    supports_tower_connector_lora = True
    supports_mm_device_do_normalize = True
```

这里同时完成：

```text
1. 注册 processor；
2. 标记 SupportsMultiModal；
3. 声明支持 LoRA / PP / Eagle 等其他能力；
4. 打开 tower/connector LoRA 与 device normalize 能力。
```

### 8.2 模块组成

初始化中：

```text
_mark_tower_model(vllm_config, "image")：
  input_norm
  vision_tower
  multi_modal_projector

_mark_language_model(vllm_config)：
  language_model
```

其中：

```text
vision_tower：CLIP / SigLIP / PixtralHF vision model
multi_modal_projector：把 vision hidden size 投影到 text hidden size
language_model：vLLM 注册的底层 CausalLM
```

### 8.3 输入解析和 encoder

LLaVA 支持两类 image 输入：

```text
pixel_values：需要 vision_tower + projector；
image_embeds：已经是 image embedding，直接进入后续处理。
```

解析由 `_parse_and_validate_image_input()` 完成，Pixtral-HF 的 `image_embeds` 会被显式拒绝。

处理路径：

```text
pixel_values
  → _process_image_pixels()
  → _image_pixels_to_features()
  → vision_tower(...)
  → multi_modal_projector(...)
  → image_embeds

image_embeds
  → 直接返回 data
```

`embed_multimodal()` 只是把这条路径包装成统一接口：

```python
def embed_multimodal(self, **kwargs):
    image_input = self._parse_and_validate_image_input(**kwargs)
    if image_input is None:
        return []

    return self._process_image_input(image_input)
```

### 8.4 forward

LLaVA forward 不再自己合并 image embedding，因为 runner 已经通过 `embed_input_ids()` 合并好了。它只需要把 `inputs_embeds` 传给语言模型：

```python
hidden_states = self.language_model.model(
    input_ids, positions, intermediate_tensors, inputs_embeds=inputs_embeds
)
```

---

## 9. 代表模型：Qwen2-VL

Qwen2-VL 是 image + video、多尺度视觉 token、M-RoPE 和 encoder cudagraph 更完整的例子。

### 9.1 支持 image / video placeholder

```python
if modality.startswith("image"):
    return "<|vision_start|><|image_pad|><|vision_end|>"
if modality.startswith("video"):
    return "<|vision_start|><|video_pad|><|vision_end|>"
```

### 9.2 支持 encoder tensor parallel data mode

类上声明：

```python
supports_encoder_tp_data = True
supports_mm_device_do_normalize = True
supports_tower_connector_lora = True
```

初始化时按配置开关：

```python
self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
```

`_process_image_input()` / `_process_video_input()` 在 data 模式下调用 `run_dp_sharded_mrope_vision_model(...)`，否则直接调 `self.visual(...)`。`ModelConfig` 会在用户配置 `mm_encoder_tp_mode="data"` 时检查 `supports_encoder_tp_data`，不支持则回退到 `weights`。

### 9.3 image / video 输入解析

Qwen2-VL image 输入支持：

```text
pixel_values + image_grid_thw
image_embeds + image_grid_thw
```

video 输入支持：

```text
pixel_values_videos + video_grid_thw
video_embeds + video_grid_thw
```

`grid_thw` 决定每个 item 的输出 token 数。处理后会按每个 image / video item split：

```python
sizes = (grid_thw.prod(-1) // merge_size // merge_size).tolist()
return image_embeds.split(sizes)
```

video 同理，其中 `merge_size = self.visual.spatial_merge_size`。

### 9.4 `embed_multimodal()` 保持 modality 顺序

Qwen2-VL 会先按 kwargs 出现顺序解析 modalities：

```python
for input_key in kwargs:
    if input_key in ("pixel_values", "image_embeds") and "images" not in modalities:
        modalities["images"] = self._parse_and_validate_image_input(**kwargs)
    if input_key in ("pixel_values_videos", "video_embeds") and "videos" not in modalities:
        modalities["videos"] = self._parse_and_validate_video_input(**kwargs)
```

然后按 `modalities` 的 key 顺序拼接 outputs：

```python
for modality in modalities:
    if modality == "images":
        multimodal_embeddings += tuple(image_embeddings)
    if modality == "videos":
        multimodal_embeddings += tuple(video_embeddings)
```

这是为了满足 `SupportsMultiModal.embed_multimodal()` 的顺序约束：输出 embedding 顺序必须和 prompt 中对应媒体 item 出现顺序一致。

### 9.5 M-RoPE 位置

Qwen2-VL 会根据 image / video grid 计算 3 维位置：

```text
iter_mm_grid_thw(mm_features)
  → offset, grid_t, grid_h, grid_w, t_factor
  → get_mrope_input_positions(input_tokens, mm_features)
  → llm_positions: shape (num_dims, seq_len)
  → mrope_position_delta
```

`get_mrope_input_positions()` 会被 `RopeState.init_prefill_positions()` 调用，所以它要求 `mm_features` 里的 `data` 仍然可见（`iter_mm_grid_thw()` 里有 `assert data is not None`）。

这解释了为什么多模态接口不只关心 embedding：有些模型还需要 processor / feature spec 提供 grid 信息，以便 runner 或模型计算正确的 position ids。

### 9.6 Encoder CUDA Graph 可选接口

Qwen2-VL 实现了 encoder cudagraph 的三个模型侧方法：

```text
get_encoder_cudagraph_config()
get_input_modality(mm_kwargs)
get_max_frames_per_video()
```

其中 `get_encoder_cudagraph_config()` 返回 `EncoderCudaGraphConfig`，声明 `modalities=["image", "video"]`、graph 里需要原地更新的 `buffer_keys`、`out_hidden_size` 和 `max_frames_per_video`。

其余能力（`get_encoder_cudagraph_budget_range` / `get_encoder_cudagraph_item_specs` / `select_encoder_cudagraph_items` / `prepare_encoder_cudagraph_capture_inputs`）由 `SupportsEncoderCudaGraph` 协议提供默认实现；模型只在需要自定义分片或 padding 逻辑时才覆盖。

执行侧对应关系是：

```text
EncoderRunner.execute_mm_encoder()
  → cg_manager.is_captured()
  → cg_manager.supports_batch(modality, mm_kwargs_batch)
  → cg_manager.execute(mm_kwargs_batch)   # 命中则用 graph 输出
  → 否则 model.embed_multimodal(**mm_kwargs_batch)
```

---

## 10. 新增一个多模态模型时的接口清单

### 10.1 最小必需

```text
模型类：
  - 继承 nn.Module
  - 继承 SupportsMultiModal
  - 实现 / 继承 forward(..., input_ids, positions, inputs_embeds, ...)
  - 实现 compute_logits(hidden_states) 或对应 pooling 接口
  - 实现 load_weights(weights)

多模态接口：
  - get_placeholder_str(modality, i)
  - embed_multimodal(**kwargs) -> MultiModalEmbeddings
  - 能让默认 get_language_model() 找到底层 LLM，通常用 _mark_language_model(...)
  - 如果有 OOV 多模态 token，初始化时调用 configure_mm_token_handling(...)

processor 注册：
  - @MULTIMODAL_REGISTRY.register_processor(...)
  - ProcessingInfo：声明支持哪些 modality、每个媒体 item 有多少 feature tokens 等
  - MultiModalProcessor：把原始媒体转成 mm_kwargs，并插入 / 替换 prompt placeholders
  - DummyInputsBuilder：为 profiling / encoder budget 生成 dummy multimodal inputs
```

### 10.2 常见但非最小必需

```text
模块标记：
  - _mark_tower_model(vllm_config, modality)
  - _mark_composite_model(...)

LoRA / 模块映射：
  - get_mm_mapping()
  - get_mm_lora_token_counts(modality=..., mm_kwargs=..., num_mm_embeds=...)

位置编码：
  - get_mrope_input_positions(...)     # SupportsMRoPE
  - recompute_mrope_positions(...)     # SupportsMultiModalPruning

encoder cudagraph：
  - get_encoder_cudagraph_config()
  - get_input_modality(...)
  - get_max_frames_per_video()
  - 其余 item spec / capture 输入方法按需覆盖

特殊执行：
  - supports_encoder_tp_data = True
  - supports_multimodal_raw_input_only = True
  - requires_raw_input_tokens = True
  - supports_mm_device_do_normalize = True
```

### 10.3 最容易出错的契约

```text
1. embed_multimodal() 返回顺序必须和 prompt 中媒体出现顺序一致。

2. embed_multimodal() 输出 token 数必须和 processor 插入的 embedding placeholder 数一致。

3. 如果 replacement 里有不该被 embedding 覆盖的特殊 token，必须正确设置 is_embed。

4. 如果多模态 token id 超出 vocab，必须调用 configure_mm_token_handling()，否则 embedding lookup 可能越界。

5. forward() 必须支持 inputs_embeds；多模态路径下 runner 默认会提前把 token ids 转成 embeddings。

6. ProcessingInfo / DummyInputsBuilder 的 token 估计必须和真实 encoder 输出一致，否则 profiling、调度预算、合并阶段都会出问题。

7. 如果模型有 image + video / audio + video 等多 modality，embed_multimodal() 不能随意重排输出。

8. 实现 get_mm_lora_token_counts() 时，tower token 数必须和 tower encoder 实际消费的 token 数一致，
   connector token 数必须和 connector 实际输出的 token 数一致，否则 LoRA kernel 会读写越界。
```

---

## 11. 容易混淆的接口名

当前代码里以下几类命名容易和真正的接口混在一起，需要注意区分：

```text
"多模态 embedding 生成"
  → 模型侧统一接口是 SupportsMultiModal.embed_multimodal(**kwargs)

"embedding 合并"
  → 通用实现是 models.utils._merge_multimodal_embeddings(...)
  → 由 SupportsMultiModal.embed_input_ids(...) 调用

"文本 embedding 获取"
  → SupportsMultiModalEmbeddings.embed_input_ids(...) 内部通过
    get_language_model().embed_input_ids(...) 取文本 embedding
  → 底层语言模型自己的 embedding 方法不是多模态主入口

"tower / connector token 计数"
  → 由 SupportsMultiModal.get_mm_lora_token_counts(...) 一次返回
    (tower_tokens, connector_tokens)
  → 运行时不再有分别取 encoder token 数和 connector token 数的独立接口
```

因此梳理当前 vLLM 多模态模型接口时，应以这些名字为准：

```text
SupportsMultiModalEmbeddings
SupportsMultiModal
SupportsMultiModalPruning
SupportsEncoderCudaGraph
MULTIMODAL_REGISTRY.register_processor
get_placeholder_str
embed_multimodal
embed_input_ids
get_language_model
_merge_multimodal_embeddings
_mark_language_model / _mark_tower_model
get_mm_mapping
get_mm_lora_token_counts
```

---

## 12. 总结

多模态模型类和普通语言模型类的差异不在 logits 侧，而在 forward 前的输入构造侧。

可以按三层理解：

```text
注册层：
  ModelRegistry 识别 SupportsMultiModal；
  ModelConfig 初始化 MultiModalConfig；
  MultiModalRegistry 绑定 processor。

处理层：
  processor 把原始媒体变成 mm_kwargs；
  processor 把 prompt 中的占位符扩展成准确数量的 placeholder token；
  PlaceholderRange 记录每个媒体 item 对应 token 区间。

执行层：
  ModelState.execute_mm_encoder() → EncoderRunner 调 model.embed_multimodal() 跑 encoder；
  EncoderCache.encoder_outputs 按 identifier 缓存输出；
  EncoderRunner.gather_mm_embeddings() 按本轮 chunk 取 embedding；
  model.embed_input_ids() 把文本 embedding 和多模态 embedding 合并；
  model.forward(..., inputs_embeds=...) 继续正常 decoder forward。
```

最终接口契约可以压缩成一句：

```text
多模态模型类必须让 vLLM 知道“哪里放媒体 token、如何把媒体转成 embedding、如何把 embedding 放回 decoder 输入序列”。
```
