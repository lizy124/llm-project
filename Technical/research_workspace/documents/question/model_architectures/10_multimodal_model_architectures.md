# 10. 多模态模型架构如何接入？

源码位置：

- `vllm/multimodal/registry.py`
- `vllm/multimodal/processing/processor.py`
- `vllm/multimodal/inputs.py`
- `vllm/v1/core/sched/output.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/model_states/default.py`
- `vllm/v1/worker/gpu/model_states/encoder_decoder.py`
- `vllm/v1/worker/gpu/mm/encoder_runner.py`
- `vllm/v1/worker/gpu/mm/encoder_cache.py`
- `vllm/v1/worker/gpu/mm/rope.py`
- `vllm/v1/worker/gpu/mm/lora.py`
- `vllm/model_executor/models/interfaces.py`
- `vllm/model_executor/models/utils.py`
- `vllm/model_executor/models/llava.py`
- `vllm/model_executor/models/qwen2_vl.py`
- `vllm/model_executor/models/qwen2_audio.py`

本问题关注：vision-language / audio-language / video-language 等多模态模型，如何在 vLLM 中把图像、视频、音频或预计算 embedding 接入语言模型 backbone；多模态 placeholder 如何生成；encoder 输出如何缓存；`GPUModelRunner` 如何把多模态 embedding 合入 `inputs_embeds`；模型类需要实现哪些接口；M-RoPE / load weights / LoRA / encoder cache 这些细节如何配合。

---

## 1. 一句话回答

vLLM 的多模态模型架构，本质上是把“非文本输入”先经过 processor 变成 placeholder token 和 `mm_features`，再由 `EncoderRunner` 调用模型的 modality encoder / projector 得到 hidden-size 对齐的 multimodal embeddings，最后用 `embed_input_ids()` 把这些 embeddings 覆盖到 placeholder 对应位置，形成 `inputs_embeds` 送入语言模型 backbone。

主链路是：

```text
用户输入 text + image / video / audio
  → MultiModalRegistry 创建模型专属 processor
  → BaseMultiModalProcessor.apply()
  → HF processor 处理原始模态数据
  → prompt update / placeholder replacement
  → MultiModalFeatureSpec(prompt_token_ids, mm_kwargs, identifier, mm_position)
  → Request.mm_features
  → SchedulerOutput.scheduled_encoder_inputs
  → EncoderRunner.execute_mm_encoder()
  → model.embed_multimodal(**mm_kwargs)
  → EncoderCache.encoder_outputs[mm_hash] = multimodal embeddings
  → EncoderRunner.gather_mm_embeddings()
  → model.embed_input_ids(input_ids, multimodal_embeddings, is_multimodal)
  → inputs_embeds
  → model.forward(inputs_embeds=...)
  → language_model.model(...)
  → compute_logits / pooler
```

所以多模态模型接入不是单点逻辑，而是四层协议：

```text
processor 层：决定 placeholder 和 mm_kwargs；
Scheduler 层：决定本轮哪些 encoder input 要执行、哪些 cache 可以释放；
ModelRunner 层：执行 encoder、缓存 embedding、合并 inputs_embeds；
Model class 层：定义 tower / projector / language_model / forward / load_weights。
```

---

## 2. 最小心智模型

多模态模型可以先压缩成这个结构：

```text
text tokens
  → token embedding

image / video / audio / prompt_embeds
  → modality encoder 或 passthrough
  → projector / merger
  → hidden-size 对齐的 multimodal embeddings

placeholder mask
  → 把 multimodal embeddings scatter 到 token embeddings 对应位置
  → inputs_embeds
  → language model backbone
  → hidden states
  → logits / pooling output
```

关键点：

```text
1. 多模态输入最终不是作为 input_ids 直接进入 LLM；
2. 语言模型看到的是已经融合好的 inputs_embeds；
3. placeholder token 的数量必须和 encoder/projector 输出 token 数一致；
4. KV cache / attention metadata 使用替换后的 token 序列长度；
5. 图像、视频、音频差异主要在 processor、tower、projector 和 position 计算中。
```

---

## 3. 多模态架构的典型组成

以大多数 VLM / ALM 为例，模型类通常包含三块。

```text
modality tower：
  CLIP / SigLIP / ViT / Qwen2VisionTransformer / audio encoder / video encoder

connector / projector：
  MLP projector / linear projector / merger / resampler

language model：
  Qwen / Llama / Mistral / Gemma / Phi 等 CausalLM backbone
```

在模型类里经常能看到：

```text
self.vision_tower / self.visual / self.audio_tower
self.multi_modal_projector / visual.merger
self.language_model
```

例如 LLaVA：

```text
vision_tower(pixel_values)
  → image_features
  → multi_modal_projector(image_features)
  → image_embeds
  → language_model.model(inputs_embeds=...)
```

对应源码：`vllm/model_executor/models/llava.py` 中 `LlavaForConditionalGeneration`

例如 Qwen2-VL：

```text
visual(pixel_values, grid_thw)
  → image/video embeddings
  → split by grid_thw
  → language_model.model(inputs_embeds=..., positions=mrope_positions)
```

对应源码：`vllm/model_executor/models/qwen2_vl.py` 中 `Qwen2VLForConditionalGeneration`

例如 Qwen2-Audio：

```text
audio_tower(input_features, attention_mask)
  → selected_audio_feature
  → multi_modal_projector
  → split by audio_output_lengths
  → language_model.model(inputs_embeds=...)
```

对应源码：`vllm/model_executor/models/qwen2_audio.py` 中 `Qwen2AudioForConditionalGeneration`

---

## 4. 模型类必须实现的接口

多模态模型通常继承或满足 `SupportsMultiModal`（它继承 `SupportsMultiModalEmbeddings`）。

源码：`vllm/model_executor/models/interfaces.py` 中 `SupportsMultiModal`

核心接口是：

```text
supports_multimodal = True
get_placeholder_str(modality, i)
embed_multimodal(**kwargs)
get_language_model()
configure_mm_token_handling(vocab_size, mm_token_ids)
embed_input_ids(input_ids, multimodal_embeddings, is_multimodal)
```

相关类属性：

```text
supports_multimodal_raw_input_only
supports_encoder_tp_data
supports_mm_device_do_normalize
supports_tower_connector_lora
requires_raw_input_tokens
_processor_factory
_language_model_names
_tower_model_names
_has_oov_mm_tokens
```

### 4.1 `get_placeholder_str()`

`get_placeholder_str()` 给 processor / chat template 一个“用户可见”的占位符形式。

LLaVA：

```python
def get_placeholder_str(cls, modality: str, i: int) -> str | None:
    if modality.startswith("image"):
        return "<image>"
```

位置：`vllm/model_executor/models/llava.py` 中 `LlavaForConditionalGeneration.get_placeholder_str`

Qwen2-VL：

```python
if modality.startswith("image"):
    return "<|vision_start|><|image_pad|><|vision_end|>"
if modality.startswith("video"):
    return "<|vision_start|><|video_pad|><|vision_end|>"
```

位置：`vllm/model_executor/models/qwen2_vl.py` 中 `Qwen2VLForConditionalGeneration.get_placeholder_str`

Qwen2-Audio：

```python
if modality.startswith("audio"):
    return f"Audio {i}: <|audio_bos|><|AUDIO|><|audio_eos|>"
```

位置：`vllm/model_executor/models/qwen2_audio.py` 中 `Qwen2AudioForConditionalGeneration.get_placeholder_str`

注意：这个字符串不一定等于最终 prompt 里的所有 feature placeholder。最终会由 processor 根据 encoder 输出长度插入或替换成足够多的 placeholder token。

### 4.2 `embed_multimodal()`

`embed_multimodal()` 是 EncoderRunner 调用多模态 encoder 的统一入口。

语义是：

```text
输入：HF processor 产出的 mm_kwargs；
输出：MultiModalEmbeddings，通常是 tuple/list/tensor，每个 item 对应一个 image/video/audio；
要求：输出顺序必须和 prompt 中多模态 item 出现顺序一致。
```

LLaVA 的实现：

```text
_parse_and_validate_image_input()
  → _process_image_input()
  → vision_tower
  → multi_modal_projector
  → image embeddings
```

位置：`vllm/model_executor/models/llava.py` 中 `LlavaForConditionalGeneration.embed_multimodal`、`_process_image_input`

Qwen2-VL 的实现：

```text
_parse_and_validate_multimodal_inputs()
  → _process_image_input() / _process_video_input()
  → visual(...)
  → split by grid_thw
```

位置：`vllm/model_executor/models/qwen2_vl.py` 中 `Qwen2VLForConditionalGeneration._process_image_input`、`_process_video_input`

Qwen2-Audio 的实现：

```text
_parse_and_validate_audio_input()
  → _process_audio_input()
  → audio_tower
  → multi_modal_projector
  → split by audio_output_lengths
```

位置：`vllm/model_executor/models/qwen2_audio.py` 中 `Qwen2AudioForConditionalGeneration._process_audio_input`

### 4.3 `embed_input_ids()`

`embed_input_ids()` 是把文本 embedding 和多模态 embedding 合并的关键。

默认实现位置：`vllm/model_executor/models/interfaces.py` 中 `SupportsMultiModal.embed_input_ids`

流程是：

```text
1. 先调用 language_model.embed_input_ids(input_ids) 得到文本 embeddings；
2. 如果有 OOV multimodal token，先把对应 input_ids mask 成 0，避免 embedding lookup 越界；
3. 调用 _merge_multimodal_embeddings()；
4. 用 is_multimodal mask 把多模态 embeddings 覆盖到 placeholder 位置。
```

真正 scatter 的函数是 `_merge_multimodal_embeddings()`。

位置：`vllm/model_executor/models/utils.py` 中 `_merge_multimodal_embeddings`

关键逻辑：

```python
inputs_embeds[is_multimodal] = mm_embeds_flat.to(dtype=input_dtype)
```

如果数量对不上，会报：

```text
Attempted to assign ... multimodal tokens to ... placeholders
```

这就是多模态接入最常见的问题之一：

```text
placeholder token 数量 != encoder/projector 输出 embedding 数量。
```

### 4.4 `_mark_language_model()` 和 `_mark_tower_model()`

多模态模型构造时经常使用：

```text
with self._mark_tower_model(vllm_config, "image"):
  创建 vision/audio tower 和 connector

with self._mark_language_model(vllm_config):
  创建 language_model
```

位置：`vllm/model_executor/models/interfaces.py` 中 `SupportsMultiModal._mark_tower_model`、`_mark_language_model`

作用是：

```text
1. 标记哪些子模块是 language model；
2. 标记哪些子模块是 tower model；
3. 支持 --mm-encoder-only；
4. 支持 limit-mm-per-prompt=0 时跳过 tower 初始化；
5. 给权重加载、LoRA、模块分组提供结构信息。
```

---

## 5. Processor 层如何生成 placeholder 和 mm_features

多模态输入进入模型前，先经过 `MultiModalRegistry` 和模型注册的 processor。

注册入口：`vllm/multimodal/registry.py` 中 `MultiModalRegistry.register_processor`

创建 processor：`vllm/multimodal/registry.py` 中 `MultiModalRegistry.create_processor`

获取 processing info：`vllm/multimodal/registry.py` 中 `MultiModalRegistry.get_processing_info`

### 5.1 Registry 做什么

`MultiModalRegistry` 负责：

```text
1. 根据 model_config 找到模型类；
2. 找到模型类上注册的 _processor_factory；
3. 创建 ProcessingInfo / DummyInputsBuilder / BaseMultiModalProcessor；
4. 判断是否支持 multimodal inputs；
5. 提供 processor 时序统计接口。
```

如果模型类没有注册 processor，vLLM 会把它当成 text-only 路径或报错。

### 5.2 BaseMultiModalProcessor.apply() 主流程

入口：`vllm/multimodal/processing/processor.py` 中 `BaseMultiModalProcessor.apply`

主链路是：

```text
BaseMultiModalProcessor.apply()
  → _cached_apply_hf_processor()
  → _apply_hf_processor_main()
  → MultiModalKwargsItems.from_hf_inputs()
  → _get_mm_prompt_updates()
  → _maybe_apply_prompt_updates()
  → _apply_prompt_updates() 或 _find_mm_placeholders()
  → MultiModalFeatureSpec(...)
```

### 5.3 PromptUpdate 决定怎么改 prompt

抽象类：`vllm/multimodal/processing/processor.py` 中 `PromptUpdate`

两种更新模式：

```text
PromptInsertion：把 placeholder 插到指定位置后面；
PromptReplacement：把用户 prompt 里的占位符替换成 feature placeholders。
```

例如用户只写一个 `<image>`，但视觉 encoder 输出 576 个 image tokens，则 processor 会把它替换成足够多的 `<image>` feature placeholders。这样：

```text
prompt_token_ids 长度 = 文本 token 数 + 多模态 embedding token 数
attention / KV cache / positions 才能提前按真实长度分配。
```

### 5.4 PlaceholderRange 记录什么

`PlaceholderRange` 定义在 `vllm/multimodal/inputs.py`。

它记录：

```text
offset：placeholder 在 prompt token 序列中的起点；
length：placeholder 覆盖的 token 数；
is_embed：可选 bool mask，表示其中哪些位置要被 embedding 覆盖。
```

`is_embed` 很重要，因为有些模型的 placeholder 包含 BOS/EOS/包裹 token：

```text
<|vision_start|> <|image_pad|> ... <|vision_end|>
```

其中可能只有 `<|image_pad|>` 对应视觉 embedding，start/end 仍然作为普通文本 token 或特殊 token 处理。

相关方法：

```text
get_num_embeds()
get_embeds_indices_in_range(start_idx, end_idx)
extract_embeds_range()
```

### 5.5 MultiModalFeatureSpec 记录什么

`MultiModalFeatureSpec` 定义在 `vllm/multimodal/inputs.py`。

关键字段：

```text
modality：image / video / audio / prompt_embeds；
identifier：多模态输入 hash，用作 encoder cache key；
mm_position：PlaceholderRange；
data：MultiModalKwargsItem，保存 HF processor 输出的张量。
```

---

## 6. SchedulerOutput 如何携带多模态信息

进入 V1 执行层后，多模态信息主要在 `SchedulerOutput` 里传给 Worker。

定义位置：`vllm/v1/core/sched/output.py` 中 `SchedulerOutput`

和多模态直接相关的字段：

```text
scheduled_new_reqs[].mm_features
scheduled_encoder_inputs
free_encoder_mm_hashes
encoder_input_updates
```

### 6.1 `NewRequestData.mm_features`

`NewRequestData` 定义位置：`vllm/v1/core/sched/output.py`。

其中：

```text
prompt_token_ids：已经包含 placeholder 的 token ids；
mm_features：每个多模态 item 的 modality、identifier、mm_position、data；
prompt_embeds：可选的预计算 prompt embeddings；
prompt_is_token_ids：混合 token ids / embeddings 时的标记；
prefill_token_ids：本 rank 实际要 prefill 的 token ids。
```

`GPUModelRunner` 的请求管理逻辑会把 `new_req_data.mm_features` 放进 `EncoderCache.mm_features[req_id]`。

### 6.2 `scheduled_encoder_inputs`

字段含义是：

```text
req_id -> encoder input indices that need processing
```

例如：

```text
{"req-A": [0, 1]}
```

表示这个请求的第 0 个和第 1 个多模态 item 需要在本轮跑 encoder。

为什么不是每一步都跑？

```text
1. decode 阶段通常不需要再次处理图像/音频；
2. encoder 输出可以按 mm_hash 缓存在 GPU 侧；
3. chunked prefill 时，同一个 encoder 输出可能跨多个 prefill chunk 被消费。
```

### 6.3 `free_encoder_mm_hashes` 和 `encoder_input_updates`

`free_encoder_mm_hashes` 由 Scheduler 给出，Worker 在更新请求状态时释放对应 encoder cache：

```python
for mm_hash in scheduler_output.free_encoder_mm_hashes:
    self.encoder_cache.free_encoder_cache(mm_hash)
```

位置：`vllm/v1/worker/gpu/model_runner.py` 中 `GPUModelRunner.free_states`

`encoder_input_updates` 用于在 `execute_model` 前把最新的 mm_kwargs 写入 `EncoderCache`：

```python
for req_id, updates in scheduler_output.encoder_input_updates.items():
    self.encoder_cache.update_encoder_inputs(req_id, updates)
```

这说明多模态 encoder cache 的生命周期由 Scheduler 决定，Worker 只按指令更新和释放。

---

## 7. GPUModelRunner 中的多模态主链路

`GPUModelRunner.execute_model()` 中，多模态真正进入模型的位置在 `inputs_embeds` 准备阶段。

主流程：

```text
execute_model()
  → 更新请求状态 / 处理 encoder_input_updates / 释放 cache
  → prepare_inputs()
  → prepare_attn()
  → if uses_inputs_embeds and is_first_pp_rank:
       model_state.prepare_inputs_embeds(...)
  → self.model(**model_inputs)
```

多模态相关细节集中在：

```text
EncoderCache.add_request / update_encoder_inputs / free_encoder_cache
ModelState.prepare_inputs_embeds()
EncoderRunner.execute_mm_encoder()
EncoderRunner.gather_mm_embeddings()
EncoderRunner.get_inputs_embeds()
```

---

## 8. 请求状态如何保存 mm_features

新请求进入 Worker 时，`EncoderCache.add_request()` 保存 `mm_features`：

```python
self.mm_features[req_id] = list(mm_features)
```

位置：`vllm/v1/worker/gpu/mm/encoder_cache.py` 中 `EncoderCache.add_request`

`EncoderCache` 有两个 dict：

```python
self.mm_features: dict[str, list[MultiModalFeatureSpec]] = {}
self.encoder_outputs: dict[str, torch.Tensor] = {}
```

对应：

```text
mm_features：请求级多模态元数据；
encoder_outputs：mm_hash -> GPU 侧 encoder / projector 输出。
```

同时，如果模型使用 M-RoPE，`DefaultModelState.add_request()` 会在新请求阶段预计算 positions：

```python
if self.rope_state is not None:
    mm_features = [
        f for f in new_req_data.mm_features if f.modality != "prompt_embeds"
    ]
    self.rope_state.init_prefill_positions(
        req_index,
        self.model,
        new_req_data.prefill_token_ids,
        mm_features=mm_features,
        position_delta=position_delta,
    )
```

位置：`vllm/v1/worker/gpu/model_states/default.py` 中 `DefaultModelState.add_request`

这一步说明：

```text
多模态位置信息不是 forward 时临时猜的，而是在请求进入 batch 状态时就基于 prefill_token_ids + mm_features 计算。
```

`prompt_embeds` 会在 `init_prefill_positions()` 前被过滤掉；这些预计算 embedding 没有 image/video 的 grid_thw 信息，因此按文本位置处理。

---

## 9. `EncoderRunner.execute_mm_encoder()` 如何运行 tower / projector

入口：`vllm/v1/worker/gpu/mm/encoder_runner.py` 中 `EncoderRunner.execute_mm_encoder`

### 9.1 先从 SchedulerOutput 取本轮需要跑的 encoder input

```text
EncoderRunner.prepare_mm_inputs()
  → 遍历 scheduler_output.scheduled_encoder_inputs
  → 根据 req_id 找到 encoder_cache.mm_features[req_id]
  → 收集 mm_hashes / mm_kwargs
```

这一步只处理本轮 scheduler 认为需要 encoder 的多模态 item。

### 9.2 `prompt_embeds` 是 passthrough modality

`prompt_embeds` 不需要 encoder，因为它已经在模型 embedding 空间中。

处理逻辑：

```text
如果 modality == "prompt_embeds"：
  直接把 data["embedding"] 张量写入 encoder_cache.encoder_outputs[mm_hash]
  从待编码列表中过滤掉
```

位置：`vllm/v1/worker/gpu/mm/encoder_runner.py` 中 `EncoderRunner.prepare_mm_inputs`

这说明 vLLM 把“预计算 embedding”也统一成 encoder_cache + gather 的路径。

### 9.3 按 modality 分组 batch

核心逻辑：

```text
for modality, num_items, mm_kwargs_batch in group_and_batch_mm_kwargs(...):
    batch_outputs = model.embed_multimodal(**mm_kwargs_batch)
    sanity_check_mm_encoder_outputs(batch_outputs, expected_num_items=num_items)
    encoder_outputs.extend(batch_outputs)
```

这一步调用的就是模型类实现的 `embed_multimodal()`。

如果该 modality 已有 captured encoder CUDA graph，会先尝试 `cudagraph_manager.execute()`，否则回退到 eager 调用。

### 9.4 encoder 输出写入 GPU 侧 cache

```python
for mm_hash, output in zip(mm_hashes, encoder_outputs):
    self.encoder_cache.encoder_outputs[mm_hash] = output
```

cache key 是 `mm_feature.identifier`，通常来自多模态输入 hash。

---

## 10. `gather_mm_embeddings()` 如何把 encoder cache 切回本轮 token window

入口：`vllm/v1/worker/gpu/mm/encoder_runner.py` 中 `EncoderRunner.gather_mm_embeddings`

它解决的问题是：

```text
encoder 输出可能是整张图 / 整段视频 / 整段音频的 embedding；
但本轮 prefill 可能只调度了 prompt 的一段 token window；
所以需要只取本轮 scheduled token 范围内对应的 multimodal embeddings。
```

主逻辑：

```text
for req_id in req_ids:
  num_scheduled_tokens = num_scheduled_tokens[i]
  num_computed_tokens = num_computed_tokens[i]
  找出当前 window 内的 mm_features
  根据 PlaceholderRange 计算 start_idx / end_idx
  从 encoder_cache.encoder_outputs[mm_hash] 取对应切片
  标记 is_mm_embed mask
```

关键对象：

```text
mm_feature.mm_position.offset
mm_feature.mm_position.length
mm_feature.mm_position.is_embed
mm_feature.identifier
```

### 10.1 chunked prefill 为什么需要切片

如果一个图像 placeholder 覆盖 576 个 token，但本轮只执行其中一部分：

```text
num_computed_tokens = 128
num_scheduled_tokens = 64
```

那么 `gather_mm_embeddings()` 只取这 64 个 token window 里对应的视觉 embedding。

这让多模态模型可以和 chunked prefill、KV cache、prefix cache 共存。

### 10.2 `is_mm_embed` 是最终 scatter mask

`is_mm_embed` 是 CPU pinned bool tensor，长度等于本轮 scheduled tokens。

```text
True  的位置：用 multimodal embeddings 覆盖；
False 的位置：保留普通 token embedding。
```

返回值：

```text
(mm_embeds, is_mm_embed)
```

### 10.3 全 decode 时跳过 gather

非 realtime 模型在全部请求都进入 decode 后不会再有 media embedding，`gather_mm_embeddings()` 会直接返回：

```python
return [], is_mm_embed
```

realtime 模型（`supports_realtime`）例外，仍会持续收集媒体 embedding。

---

## 11. `prepare_inputs_embeds()` 如何合并到 inputs_embeds

入口：`vllm/v1/worker/gpu/model_states/default.py` 中 `DefaultModelState.prepare_inputs_embeds`

多模态路径的判断条件是：

```text
self.model_state.supports_mm_inputs
and self.uses_inputs_embeds
and self.is_first_pp_rank
```

### 11.1 decoder-only 多模态模型

主流程：

```text
1. execute_mm_encoder(scheduled_encoder_inputs)
2. gather_mm_embeddings(input_batch)
3. 可选 mm_pruner.recompute(...) 并 apply_staged_writes()
4. encoder_runner.get_inputs_embeds(input_ids, mm_embeds, is_mm_embed)
5. prompt_embeds_state.apply(...) 覆盖 token-id 位置
```

`EncoderRunner.get_inputs_embeds()` 内部：

```python
x = self.model.embed_input_ids(
    input_ids, multimodal_embeddings=mm_embeds, is_multimodal=is_mm_embed
)
self.inputs_embeds[: x.shape[0]] = x
return self.inputs_embeds
```

这里有一个重要设计：

```text
多模态模型统一使用 inputs_embeds 路径，即使文本 token 也先变成 embedding。
```

如果同一批次启用了预计算 `prompt_embeds`，`PromptEmbedsState.apply()` 会在 `inputs_embeds` 的 token-id 位置上覆盖预计算 embedding。

原因是：

```text
同一个 batch 里既有普通 text token embedding，也有 soft token / vision embedding；
用 inputs_embeds 可以把它们统一成一种输入形态。
```

### 11.2 raw input tokens 例外

`GPUModelRunner.execute_model()` 中：

```python
if inputs_embeds is not None and not requires_raw_input_tokens(self.model):
    input_ids = None
```

`requires_raw_input_tokens()` 定义在 `vllm/model_executor/models/interfaces.py`。

大多数多模态模型只传 `inputs_embeds`，但少数模型可能还需要 raw `input_ids`。

### 11.3 encoder-decoder 多模态模型

如果是 encoder-decoder 模型，多模态输入不是替换 decoder prompt，而是进入 encoder outputs。

`EncoderDecoderModelState.prepare_inputs_embeds()` 会：

```python
self.encoder_outputs = self.encoder_runner.execute_mm_encoder(mm_kwargs)
```

`prepare_inputs()` 再返回：

```python
return {"encoder_outputs": self.encoder_outputs}
```

位置：`vllm/v1/worker/gpu/model_states/encoder_decoder.py` 中 `EncoderDecoderModelState`

这类模型的心智模型是：

```text
encoder 处理多模态输入；
decoder 根据 encoder_outputs 生成文本。
```

---

## 12. M-RoPE positions 如何接入

多模态模型不仅要合并 embeddings，还要处理 position ids。

### 12.1 RopeState 的 position buffer

`RopeState` 定义在 `vllm/v1/worker/gpu/mm/rope.py`，由 `get_rope_state()` 在 `model_config.uses_mrope=True` 时创建。

初始化时创建：

```text
shape=(mrope_num_dims, max_num_tokens + 1) 的 positions buffer；
每个请求的 prefill positions 和 prefill_delta。
```

### 12.2 新请求阶段预计算 prompt positions

`DefaultModelState.add_request()` 调用：

```python
prefill_positions, delta = mrope_model.get_mrope_input_positions(
    prefill_token_ids, mm_features
)
```

位置：`vllm/v1/worker/gpu/mm/rope.py` 中 `RopeState.init_prefill_positions`

### 12.3 每轮执行阶段切出 scheduled positions

`DefaultModelState.prepare_inputs()` 调用：

```python
self.rope_state.prepare_positions(
    input_batch.idx_mapping[: input_batch.num_reqs],
    input_batch.query_start_loc,
    req_states.prefill_len.gpu,
    input_batch.positions,
)
positions = self.rope_state.get_positions(input_batch.num_tokens_after_padding)
```

逻辑是：

```text
prefill prompt 部分：从 req_state 预计算 positions 中取；
decode completion 部分：按 delta 在线推进。
```

### 12.4 Qwen2-VL 的 M-RoPE 实现

Qwen2-VL 实现了 `SupportsMRoPE.get_mrope_input_positions()`。

位置：`vllm/model_executor/models/qwen2_vl.py` 中 `Qwen2VLForConditionalGeneration.get_mrope_input_positions`

它会通过 `iter_mm_grid_thw()` 遍历 image / video 的 grid 信息：

```text
offset
llm_grid_t
llm_grid_h
llm_grid_w
t_factor
```

然后构造 3D position ids：

```text
text：三个维度相同；
image/video：按 temporal / height / width grid 展开；
video：t_factor 由 tokens_per_second 决定。
```

所以 Qwen2-VL forward 看到的 `positions` 不是一维，而是：

```text
(3, seq_len)
```

对应 forward docstring：`vllm/model_executor/models/qwen2_vl.py` 中 `Qwen2VLForConditionalGeneration.forward`。

当前仓库只有这一套多维 RoPE 路径（`model_config.uses_mrope` + `SupportsMRoPE`），没有独立的 XD-RoPE 分支。

---

## 13. 几个典型模型族对比

### 13.1 LLaVA：CLIP/SigLIP/Pixtral tower + MLP projector

结构：

```text
<image> placeholders
  → vision_tower(pixel_values)
  → multi_modal_projector
  → image_embeds
  → embed_input_ids scatter
  → language_model.model(inputs_embeds=...)
```

关键源码：

```text
LlavaForConditionalGeneration
  → _mark_tower_model(vllm_config, "image")
  → vision_tower
  → multi_modal_projector
  → _process_image_input()
  → embed_multimodal()
  → forward()
```

位置：`vllm/model_executor/models/llava.py`

LLaVA 的 forward 注释特别说明：

```text
input_ids 已经提前插入足够多的 image placeholder token，
这样 positions 和 attention metadata 与视觉 embedding token 数一致。
```

### 13.2 Qwen2-VL：视觉 transformer + merger + M-RoPE

结构：

```text
<|vision_start|><|image_pad|><|vision_end|>
  → visual(pixel_values, grid_thw)
  → split by grid_thw / spatial_merge_size
  → M-RoPE 3D positions
  → language_model.model(inputs_embeds=..., positions=(3, seq_len))
```

关键源码：

```text
Qwen2VLForConditionalGeneration
  → visual = Qwen2VisionTransformer
  → language_model = Qwen2ForCausalLM
  → _process_image_input()
  → _process_video_input()
  → get_mrope_input_positions()
  → embed_multimodal()
```

Qwen2-VL 同时支持：

```text
image
video
image_embeds
video_embeds
mm_encoder_tp_mode="data"（supports_encoder_tp_data=True）
encoder CUDA graph
M-RoPE
```

### 13.3 Qwen2-Audio：audio encoder + linear projector

结构：

```text
<|audio_bos|><|AUDIO|><|audio_eos|>
  → audio_tower(input_features, attention_mask)
  → multi_modal_projector
  → 根据 audio_output_lengths mask / split
  → language_model.model(inputs_embeds=...)
```

关键源码：

```text
Qwen2AudioForConditionalGeneration
  → audio_tower
  → multi_modal_projector
  → _process_audio_input()
  → embed_multimodal()
  → forward()
```

音频模型常见特点：

```text
1. 原始输入通常先被 HF processor 转成 input_features；
2. 有 feature_attention_mask；
3. encoder 输出长度由音频长度决定；
4. projector 后要按 audio_output_lengths 拆回每个 audio item。
```

---

## 14. load_weights 和名称映射差异

多模态模型通常需要加载三类权重：

```text
language_model.*
vision_tower / visual / audio_tower.*
multi_modal_projector / merger / connector.*
```

不同 HF checkpoint 的命名前缀经常不一致，所以模型类常用 `WeightsMapper` 或自定义 `load_weights()`。

### 14.1 LLaVA

映射：

```text
model.language_model.       → language_model.model.
model.vision_tower.         → vision_tower.
model.multi_modal_projector.→ multi_modal_projector.
lm_head.                    → language_model.lm_head.
```

位置：`vllm/model_executor/models/llava.py` 中 `LlavaForConditionalGeneration.hf_to_vllm_mapper`

加载：

```python
loader = AutoWeightsLoader(self)
return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
```

### 14.2 Qwen2-VL

映射：

```text
model.language_model. → language_model.model.
model.visual.         → visual.
lm_head.              → language_model.lm_head.
model.                → language_model.model.
```

位置：`vllm/model_executor/models/qwen2_vl.py` 中 `Qwen2VLForConditionalGeneration.hf_to_vllm_mapper`

### 14.3 Qwen2-Audio

Qwen2-Audio 使用 `AutoWeightsLoader(self)` 直接加载。

位置：`vllm/model_executor/models/qwen2_audio.py` 中 `Qwen2AudioForConditionalGeneration.load_weights`

### 14.4 tower / connector / language model 映射

一些多模态模型还提供：

```python
def get_mm_mapping(self) -> MultiModelKeys:
```

用于说明哪些模块属于：

```text
language_model
connector
tower_model
```

LLaVA：`vllm/model_executor/models/llava.py` 中 `LlavaForConditionalGeneration.get_mm_mapping`

Qwen2-VL：`vllm/model_executor/models/qwen2_vl.py` 中 `Qwen2VLForConditionalGeneration.get_mm_mapping`

这个映射对多模态 LoRA、模块分组、权重管理很重要。

---

## 15. 多模态 LoRA 如何挂接

多模态 LoRA 不只可能作用在语言模型上，还可能作用在：

```text
tower model：vision/audio encoder；
connector：projector / merger；
language model：LLM backbone。
```

`GPUModelRunner.execute_model()` 中，如果支持多模态 LoRA，会在准备 inputs_embeds 前调用：

```python
set_active_mm_loras(
    model=self.model,
    lora_manager=self.lora_manager,
    encoder_cache=self.encoder_cache,
    req_id_to_index=self.req_states.req_id_to_index,
    lora_state=self.lora_state,
    scheduled_encoder_inputs=scheduled_encoder_inputs,
)
```

位置：`vllm/v1/worker/gpu/mm/lora.py` 中 `set_active_mm_loras`

关键逻辑：

```text
1. 根据 mm_lora_refs 找到每个多模态 item 属于哪个请求；
2. 从 lora_state 获取 lora_id；
3. 用 model.get_mm_lora_token_counts() 计算 tower token 数；
4. 如果有 connector，再用返回的 connector token 数；
5. 分别设置 LoRAMappingType.TOWER 和 LoRAMappingType.CONNECTOR。
```

因此支持多模态 LoRA 的模型通常需要实现：

```text
get_mm_lora_token_counts(*, modality, mm_kwargs, num_mm_embeds)
get_mm_mapping()
supports_tower_connector_lora = True
```

LLaVA 示例：`vllm/model_executor/models/llava.py` 中 `LlavaForConditionalGeneration.get_mm_lora_token_counts`

---

## 16. encoder cache 与 processor cache 的区别

多模态里有两类 cache，容易混淆。

### 16.1 processor cache

位置：`vllm/multimodal/cache/base.py` 中 `BaseMultiModalProcessorCache`，由 `vllm/multimodal/cache/factories.py` 中 `processor_cache_from_config()` 创建。

作用：

```text
缓存 HF processor 处理后的 mm_kwargs / prompt updates，
减少 API/engine 侧重复图像预处理、token 替换、hash 计算等开销。
```

它发生在模型 encoder 前，并可以通过 `BaseMultiModalProcessor._get_cache_missing_items()` 只处理未命中的 item。

### 16.2 encoder cache

位置：`vllm/v1/worker/gpu/mm/encoder_cache.py` 中 `EncoderCache`

```python
self.mm_features: dict[str, list[MultiModalFeatureSpec]] = {}
self.encoder_outputs: dict[str, torch.Tensor] = {}
```

作用：

```text
缓存 GPU 侧 modality encoder / projector 的输出 embedding，
避免 decode 或 chunked prefill 后续 step 重复跑视觉/音频 encoder。
```

写入位置：`EncoderRunner.execute_mm_encoder()`

读取位置：`EncoderRunner.gather_mm_embeddings()`

释放位置：`GPUModelRunner.free_states()` 调 `free_encoder_cache()`

两者区别：

```text
processor cache：缓存输入预处理结果，通常在 CPU / 进程间层；
encoder cache：缓存模型 encoder 输出，位于 GPU ModelRunner 侧。
```

---

## 17. 多模态和 Attention / KV Cache 的关系

多模态 embedding 合入 `inputs_embeds` 后，对 attention / KV cache 来说，它们就是普通序列 token。

### 17.1 placeholder 先扩展，KV cache 才能对齐

如果图像 encoder 输出 576 个 embedding，那么 prompt 中必须有 576 个可替换位置。这样：

```text
positions 长度一致；
slot_mapping 长度一致；
attention metadata 长度一致；
KV cache 写入位置一致。
```

LLaVA forward 注释强调了这一点。

### 17.2 先准备 batch，再 gather mm embeddings

`DefaultModelState.prepare_inputs_embeds()` 在 `prepare_inputs()` / `prepare_attn()` 之后执行，因此：

```text
batch 可能被 attention backend / persistent batch 优化重排，
所以多模态 embedding 必须在最终 batch 顺序确定后再 gather。
```

### 17.3 多模态不改变 decode token 语义

prefill 阶段：

```text
text token + multimodal placeholder embeddings 一起写入 KV cache。
```

decode 阶段：

```text
通常只输入上一步生成的新 token，不再重复输入图像/音频 embedding。
```

这也是为什么需要 encoder cache 和 scheduled_encoder_inputs。

---

## 18. 多模态 pruning / dynamic embedding 数

有些模型会在 encoder 后裁剪视觉 token，导致实际 embedding 数和原始 placeholder 数发生变化。

vLLM 用 `SupportsMultiModalPruning` 表示这类能力。

定义位置：`vllm/model_executor/models/interfaces.py` 中 `SupportsMultiModalPruning`

它需要实现：

```text
recompute_mrope_positions(input_ids, multimodal_embeddings, mrope_positions, num_computed_tokens)
```

`DefaultModelState` 会通过 `maybe_create_mm_pruner()` 创建 `MultiModalPruner`；在 `prepare_inputs_embeds()` 中，如果开启 pruning，会调用：

```python
mm_embeds = self.mm_pruner.recompute(mm_embeds, input_batch, req_states)
self.apply_staged_writes()
```

`MultiModalPruner` 的实现要点：

```text
1. pruning 模型会把 mrope 位置通道追加在 media embedding 的尾列；
2. 先 strip 掉这些通道，得到干净的 embedding；
3. 用裁剪后的 embeddings 重算 mrope positions；
4. 把新 positions 写回 RopeState。
```

含义是：

```text
视觉 token 被 prune 后，原先按未裁剪序列计算的 M-RoPE positions 不再准确，
需要根据裁剪后的 multimodal embeddings 重算。
```

---

## 19. 多模态和 Pipeline Parallel 的边界

在 pipeline parallel 下，多模态 encoder 和 embedding 合并只发生在 first PP rank。

`GPUModelRunner.execute_model()` 中：

```text
if self.uses_inputs_embeds and self.is_first_pp_rank:
    执行 encoder / gather / embed_input_ids
```

非 first PP rank：

```text
不会重新处理 input_ids / inputs_embeds，
而是接收上一个 PP stage 发来的 IntermediateTensors。
```

模型类 forward 也会处理这个情况：

```text
if intermediate_tensors is not None:
    inputs_embeds = None
```

LLaVA、Qwen2-VL、Qwen2-Audio 的 forward 都有这段逻辑。

---

## 20. 开发一个新多模态模型要实现什么

如果要在 vLLM 中新增一个 decoder-only 多模态模型，一般需要补齐以下内容。

### 20.1 模型类

```text
1. 继承 nn.Module 和 SupportsMultiModal；
2. 构造 tower / connector / language_model；
3. 用 _mark_tower_model() 标记多模态 tower；
4. 用 _mark_language_model() 标记 LLM；
5. 实现 get_placeholder_str()；
6. 实现 embed_multimodal(**kwargs)；
7. forward(input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs)；
8. compute_logits(hidden_states)；
9. load_weights() 和必要的 WeightsMapper；
10. 如支持 LoRA，提供 get_mm_mapping() 和 get_mm_lora_token_counts()。
```

### 20.2 Processor

```text
1. 注册 MULTIMODAL_REGISTRY.register_processor；
2. 实现 ProcessingInfo，声明支持的 modality 和限制；
3. 实现 DummyInputsBuilder，用于 profile / memory planning；
4. 实现 _get_mm_fields_config()，把 HF processor 输出字段映射到 mm_kwargs；
5. 实现 _get_prompt_updates()，保证 placeholder 数量等于 encoder 输出 embedding 数；
6. 处理 image/video/audio embeds 等 passthrough 输入。
```

### 20.3 Position / special rope

如果模型需要特殊 position ids：

```text
M-RoPE：实现 SupportsMRoPE.get_mrope_input_positions()；
Pruning：实现 SupportsMultiModalPruning.recompute_mrope_positions()。
```

### 20.4 权重加载

需要确认：

```text
HF checkpoint 里的 language_model / tower / connector 前缀；
是否需要 mapper；
是否有 fused qkv / gate_up 等 packed modules；
mm_encoder_only 或 limit-mm-per-prompt=0 时缺失模块如何跳过。
```

---

## 21. 容易疑惑的点

### 21.1 多模态模型 forward 里为什么看不到 image 参数？

因为 decoder-only 多模态模型在 `ModelState.prepare_inputs_embeds()` 阶段已经把 image/video/audio 转成 `inputs_embeds` 了。

模型 forward 通常只接收：

```text
input_ids
positions
intermediate_tensors
inputs_embeds
**kwargs
```

真正处理图像/音频的是 `embed_multimodal()`，不是主 forward。

### 21.2 placeholder token 是给 LLM 读的吗？

不是直接读原始 placeholder 的语义。

placeholder 的主要作用是：

```text
1. 在 token 序列中占位；
2. 让 attention / KV cache / positions 按真实长度构建；
3. 给 is_multimodal mask 提供替换位置。
```

随后这些位置的 token embedding 会被多模态 embedding 覆盖。

### 21.3 为什么需要 `mm_hash`？

`mm_hash` 是多模态 item 的稳定标识（`MultiModalFeatureSpec.identifier`），用于：

```text
processor cache；
encoder cache；
跨 step 复用 encoder output；
Scheduler 指示 Worker 释放 cache。
```

### 21.4 为什么有 `scheduled_encoder_inputs`？

因为不是每个 step 都需要跑 encoder。

```text
prefill 首次遇到某个 image/audio：需要跑 encoder；
后续 chunk 或 decode：通常只从 encoder_cache 取；
请求结束：Scheduler 通过 free_encoder_mm_hashes 释放。
```

### 21.5 `is_embed` 是什么？

`PlaceholderRange.is_embed` 表示 placeholder 范围中哪些 token 位置真的要被多模态 embedding 替换。

这用于支持带 wrapper token 的模板，例如：

```text
<|vision_start|><|image_pad|>...<|vision_end|>
```

其中 start/end 可能不对应 encoder embedding。

### 21.6 为什么多模态模型通常用 `inputs_embeds` 而不是 `input_ids`？

因为图像/音频 embedding 不是词表 id，无法通过 embedding table lookup 得到。

统一成 `inputs_embeds` 后，LLM backbone 只需要处理 hidden-size 相同的连续向量序列。

### 21.7 多模态 encoder 输出数量不匹配会怎样？

`_merge_multimodal_embeddings()` 会在赋值失败时检查：

```text
num_actual_tokens != num_expected_tokens
```

然后抛出 placeholder 数量不匹配错误。

### 21.8 图像 embedding 会每个 decode step 都重新算吗？

通常不会。

首次需要时 `EncoderRunner.execute_mm_encoder()` 写入 `encoder_cache`，后续 `gather_mm_embeddings()` 从 cache 取，直到 Scheduler 通过 `free_encoder_mm_hashes` 释放。

### 21.9 多模态模型和 pooling 模型冲突吗？

不冲突。

`Worker.execute_model()` 在 forward 后判断：

```text
is_pooling_model → GPUModelRunner.pool()
否则 → sample_tokens()
```

所以多模态 embedding 只是输入形态，输出可以是 generation，也可以是 pooling / embedding / rerank。

### 21.10 encoder-decoder 多模态模型是不是同一套替换逻辑？

不完全相同。

decoder-only 模型通常把多模态 embedding scatter 到 decoder prompt 的 `inputs_embeds`；encoder-decoder 模型则把 `EncoderRunner.execute_mm_encoder()` 的结果作为 `encoder_outputs` 传给 decoder。

---

## 22. 总结

多模态模型接入主链路可以压缩成：

```text
MultiModalRegistry / Processor
  → HF processor
  → placeholder update
  → MultiModalFeatureSpec
  → EncoderCache.mm_features
  → SchedulerOutput.scheduled_encoder_inputs
  → EncoderRunner.execute_mm_encoder()
  → model.embed_multimodal()
  → EncoderCache.encoder_outputs
  → EncoderRunner.gather_mm_embeddings()
  → model.embed_input_ids(..., multimodal_embeddings, is_multimodal)
  → inputs_embeds
  → model.forward(inputs_embeds=..., positions=...)
  → language_model
  → logits / pooler
```

如果只记一句话：

```text
vLLM 的多模态模型不是让 LLM 直接读图片或音频，而是把非文本输入编码成和 token embedding 同维度的 soft tokens，再用 placeholder mask 精确覆盖到 inputs_embeds 中。
```

再压缩成最小心智模型：

```text
processor 负责占位；
Scheduler 负责安排 encoder；
EncoderRunner / EncoderCache 负责编码、缓存、合并；
模型类负责 tower/projector/backbone/权重映射；
最终 LLM 只看到融合后的 inputs_embeds。
```
