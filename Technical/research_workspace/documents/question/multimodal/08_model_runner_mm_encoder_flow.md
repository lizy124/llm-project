# 08. ModelRunner 如何执行多模态 encoder？

源码位置：

- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/mm/encoder_runner.py`
- `vllm/v1/worker/gpu/mm/encoder_cache.py`
- `vllm/v1/worker/gpu/mm/lora.py`
- `vllm/v1/worker/gpu/mm/rope.py`
- `vllm/v1/worker/gpu/model_states/interface.py`
- `vllm/v1/worker/gpu/model_states/default.py`
- `vllm/v1/worker/gpu/model_states/encoder_decoder.py`
- `vllm/v1/worker/gpu/model_states/encoder_only.py`
- `vllm/v1/worker/gpu/model_states/mm_pruning.py`
- `vllm/v1/worker/gpu/model_states/prompt_embeds.py`
- `vllm/v1/worker/gpu/ec_connector.py`
- `vllm/v1/worker/gpu/input_batch.py`
- `vllm/v1/worker/encoder_cudagraph.py`
- `vllm/v1/worker/mm_encoder_model_runner.py`
- `vllm/v1/core/sched/output.py`
- `vllm/v1/core/sched/scheduler.py`
- `vllm/multimodal/inputs.py`
- `vllm/multimodal/utils.py`
- `vllm/model_executor/models/interfaces.py`

本文关注：Scheduler 已经把本轮需要处理的多媒体 encoder input 放进 `SchedulerOutput.scheduled_encoder_inputs` 后，`GPUModelRunner` 如何在 forward 前通过 `ModelState` / `EncoderRunner` 执行 multimodal encoder，如何复用 encoder cache，如何按 placeholder span 收集多模态 embedding，并最终把它和文本 token embedding 合并成 `inputs_embeds` 进入统一的模型 forward。

它不是逐个模型文件的视觉塔实现说明，而是回答执行层里最关键的问题：

```text
1. SchedulerOutput 里和多模态 encoder 相关的字段是什么？
2. ModelRunner 什么时候执行 multimodal encoder？
3. GPUModelRunner / ModelState / EncoderRunner 三层如何分工？
4. EncoderRunner.execute_mm_encoder() 的输入来自哪里，输出缓存在哪里？
5. EncoderRunner.gather_mm_embeddings() 如何把 encoder output 对齐到本轮 token window？
6. inputs_embeds 是怎么由 text embedding + mm embedding 合并出来的？
7. prompt_embeds、encoder-decoder、pipeline parallel、LoRA、EC connector 分别怎么接入？
```

---

## 0. 梳理规划

本文按“先定边界，再走主链路，再拆关键阶段，最后总结特殊分支”的顺序组织。

要回答的问题分成 8 组：

```text
1. 多模态 encoder flow 的边界是什么？
2. SchedulerOutput 怎样描述本轮需要 encode 的多模态 item？
3. Worker 侧请求状态里如何保存 mm_features？
4. GPUModelRunner / ModelState / EncoderRunner 如何分工，各自在什么条件下走多模态分支？
5. prepare_mm_inputs() / execute_mm_encoder() 如何 batch 多模态输入、调用模型 encoder、写入 encoder cache？
6. gather_mm_embeddings() 如何按 placeholder range 和本轮 token window 收集 embedding？
7. get_inputs_embeds() 如何把文本 token embedding 和多模态 embedding merge 成 inputs_embeds？
8. prompt_embeds、LoRA、EC connector、M-RoPE、PP、encoder-only 实例有什么特殊处理？
```

阅读顺序建议：

```text
08_model_runner_mm_encoder_flow.md
  → 03_parser_processor_mapper.md
  → 05_feature_spec_and_cache.md
  → ../executor_worker_model_runner/06_prepare_inputs_and_attention_metadata.md
  → ../executor_worker_model_runner/07_model_forward_and_logits.md
```

如果只想抓住主线，先看第 2、3、4、5、6 节。

---

## 1. 一句话回答

```text
GPUModelRunner 在 execute_model() 的输入准备阶段、模型 forward 前处理多模态输入：
先根据 SchedulerOutput.scheduled_encoder_inputs 调 ModelState.execute_mm_encoder()，
由 EncoderRunner.prepare_mm_inputs() 找出本轮要 encode 的 mm_features，
由 EncoderRunner.execute_mm_encoder() 执行或复用 multimodal encoder output，写入 EncoderCache.encoder_outputs；
再由 EncoderRunner.gather_mm_embeddings() 按每个 request 的 token window 和 placeholder range 收集 mm embeddings；
最后 EncoderRunner.get_inputs_embeds() 调用模型 embed_input_ids() 把 text embedding 与 mm embeddings
合并成 inputs_embeds，交给统一的模型 forward。
```

也可以压缩成：

```text
scheduled_encoder_inputs
  → ModelState.execute_mm_encoder()
  → EncoderRunner.prepare_mm_inputs()
  → EncoderRunner.execute_mm_encoder()
  → EncoderCache.encoder_outputs[identifier]
  → EncoderRunner.gather_mm_embeddings()
  → EncoderRunner.get_inputs_embeds()
  → model.embed_input_ids(..., multimodal_embeddings, is_multimodal)
  → inputs_embeds
  → model forward
```

---

## 2. 入口总览

多模态 encoder 不在 `execute_model()` 一开始就跑，而是在 `InputBatch`、block table、attention metadata 都准备好之后、真正模型 forward 前的输入准备阶段跑。

最小主链路是：

```text
EngineCore.step()
  → Scheduler.schedule()
  → SchedulerOutput
  → Executor.execute_model()
  → Worker.execute_model()
  → GPUModelRunner.execute_model()
      → free_states()
      → add_requests()
      → update_requests()
      → encoder_cache.update_encoder_inputs(...)
      → gather_batch_req_state()
      → dispatch_cg_and_sync_dp()
      → prepare_inputs()
      → prepare_attn()
      → model_state.prepare_attn(...)
      → set_active_mm_loras(...)
      → ec_connector.maybe_get_output(...)
          → model_state.prepare_inputs_embeds(scheduled_encoder_inputs, input_batch, req_states)
              → ModelState.execute_mm_encoder(...)
                  → encoder_runner.prepare_mm_inputs(...)
                  → encoder_runner.execute_mm_encoder(...)
                  → encoder_cache.encoder_outputs.update(...)
              → encoder_runner.gather_mm_embeddings(...)
              → encoder_runner.get_inputs_embeds(...)
      → model_state.prepare_inputs(...)
      → model forward（input_ids 或 inputs_embeds）
```

这里要特别注意当前的职责分层，三层各管一件事：

```text
GPUModelRunner（vllm/v1/worker/gpu/model_runner.py）
  通用执行器：管理请求状态、InputBatch、batch 调度、CUDA graph、LoRA、EC connector。
  它不知道“多模态”具体长什么样，只在 execute_model() 的输入准备阶段调用 ModelState。

ModelState（vllm/v1/worker/gpu/model_states/）
  按模型形态实现 inputs_embeds 的准备：
  DefaultModelState（decoder-only，含多模态）、EncoderDecoderModelState、
  EncoderOnlyModelState、MambaHybridModelState。

EncoderRunner（vllm/v1/worker/gpu/mm/encoder_runner.py）
  真正跑多模态 encoder、维护 encoder cache、按 token window 收集 embedding。
```

`ModelState` 的选择在 `init_model_state()` / `resolve_model_state_cls()` 中完成：模型类若定义了 `get_model_state_cls()` 就优先使用；否则含 `CrossAttention` 层用 `EncoderDecoderModelState`，含 `AttentionType.ENCODER_ONLY` 层用 `EncoderOnlyModelState`，hybrid / attention-free 用 `MambaHybridModelState`，其余用 `DefaultModelState`。

对应关键源码符号：

- `SchedulerOutput.scheduled_encoder_inputs` / `free_encoder_mm_hashes` / `encoder_input_updates`
- `Scheduler._try_schedule_encoder_inputs()`
- `GPUModelRunner.execute_model()`
- `GPUModelRunner.prepare_inputs()`
- `ModelState.prepare_inputs_embeds()`
- `ModelState.execute_mm_encoder()`
- `ModelState.gather_mm_embeddings()`
- `EncoderRunner.prepare_mm_inputs()`
- `EncoderRunner.execute_mm_encoder()`
- `EncoderRunner.gather_mm_embeddings()`
- `EncoderRunner.get_inputs_embeds()`
- `EncoderCache`
- `SupportsMultiModal.embed_multimodal()`
- `SupportsMultiModalEmbeddings.embed_input_ids()`

---

## 3. SchedulerOutput 传了什么

### 3.1 `scheduled_encoder_inputs`

`SchedulerOutput` 里和本问题最直接相关的是：

```text
scheduled_encoder_inputs: dict[str, list[int]]
```

它的含义是：

```text
req_id -> 本轮需要处理的 encoder input 下标列表
```

例如：

```text
scheduled_encoder_inputs = {
  "req-1": [0, 1],
  "req-7": [0],
}
```

表示：

```text
- req-1 的第 0 个、第 1 个多模态 item 需要在本轮跑 encoder；
- req-7 的第 0 个多模态 item 需要在本轮跑 encoder。
```

注意这里传的是下标，不是图像 tensor 本身。

真正的多模态数据在 worker 侧 `EncoderCache.mm_features` 里：

```text
encoder_cache.mm_features[req_id][mm_input_id]
```

### 3.2 `free_encoder_mm_hashes`

另一个相关字段是：

```text
free_encoder_mm_hashes: list[str]
```

它表示 Scheduler 认为某些 encoder output 已经不需要了，worker 可以从 GPU 侧 encoder cache 释放。

`GPUModelRunner.free_states()` 会在每轮开始时处理它：

```text
for mm_hash in scheduler_output.free_encoder_mm_hashes:
    self.encoder_cache.free_encoder_cache(mm_hash)
```

也就是说：

```text
Scheduler 管 encoder cache 的生命周期决策；
ModelRunner / EncoderCache 管 GPU 侧 encoder output 的实际存取。
```

### 3.3 `encoder_input_updates`

`SchedulerOutput` 还带有：

```text
encoder_input_updates: dict[str, dict[int, MultiModalKwargsItem | None]]
```

它由 `Scheduler._get_encoder_input_updates()` 生成，用于把本轮真正要 encode 的 mm kwargs 数据补进 worker 侧 `mm_features`。`GPUModelRunner.execute_model()` 在 `add_requests()` / `update_requests()` 之后调用：

```text
encoder_cache.update_encoder_inputs(req_id, updates)
```

`EncoderCache.update_encoder_inputs()` 用 `dataclasses.replace` 替换对应下标的 `MultiModalFeatureSpec.data`，保留 EngineCore 侧的原始 payload 供 replay 使用。

### 3.4 `NewRequestData.mm_features`

新请求第一次被调度时，`SchedulerOutput.scheduled_new_reqs` 会携带 `NewRequestData`，其中包含：

```text
mm_features: list[MultiModalFeatureSpec]
prompt_embeds: torch.Tensor | None
prompt_is_token_ids: list[bool] | None
prefill_token_ids: list[int]
```

`GPUModelRunner.add_requests()` 会把 mm_features 交给 `EncoderCache.add_request()`，同时交给 `ModelState.add_request()` 初始化 RoPE / prompt embeds 等状态。核心关系是：

```text
NewRequestData.mm_features
  → EncoderCache.add_request()
  → encoder_cache.mm_features[req_id]
  → prepare_mm_inputs() / gather_mm_embeddings() / set_active_mm_loras()
```

### 3.5 `ec_connector_metadata`

EC connector 元数据挂在 `SchedulerOutput.ec_connector_metadata` 上，由 `GPUModelRunner.prepare_inputs()` 里的 `self.ec_connector.maybe_get_output(scheduler_output)` 消费。

---

## 4. MultiModalFeatureSpec 是什么

`MultiModalFeatureSpec` 描述一个请求里的一个多模态 item，定义在 `vllm/multimodal/inputs.py`。

核心字段是：

```text
data: MultiModalKwargsItem | None
modality: str
identifier: str
mm_position: PlaceholderRange
mm_hash: str | None
skip_mm_cache: bool
is_metadata_only: bool
```

可以这样理解：

```text
MultiModalFeatureSpec =
  一个多模态 item 的数据 + 类型 + cache key + 在 prompt 里的 placeholder 位置
```

### 4.1 `data`

`data` 是已经经过 processor 处理后、可以传给模型 `embed_multimodal()` 的 kwargs item。

如果 `data is None`，说明该 item 可能已经在缓存中，或者不需要在当前进程间重复传输。

`EncoderRunner.prepare_mm_inputs()` 会跳过 `data is None` 的 item：

```text
if mm_feature.data is None:
    continue
```

### 4.2 `modality`

`modality` 表示输入类型，例如：

```text
image / video / audio / prompt_embeds
```

`EncoderRunner.execute_mm_encoder()` 会按 modality 排序并分组 batch，以便同类输入一起进入对应模型 encoder。

### 4.3 `identifier`

`identifier` 是 encoder output cache 的 key。

`EncoderRunner.execute_mm_encoder()` 的产物最终由 `ModelState.execute_mm_encoder()` 写入：

```text
self.encoder_cache.encoder_outputs.update(zip(mm_hashes, encoder_outputs))
```

这里的 `mm_hashes[i]` 就是 `mm_feature.identifier`。

`identifier` 由 `InputProcessor._get_mm_identifier()` 生成：

```text
未启用 tower/connector LoRA：identifier = mm_hash
启用 tower/connector LoRA 且有 LoRA 请求：identifier = f"{adapter_hash}:{mm_hash}"
```

### 4.4 `mm_position`

`mm_position` 是 `PlaceholderRange`，定义在 `vllm/multimodal/inputs.py`。

它描述多模态 placeholder 在 prompt token 序列里的位置：

```text
offset: int
length: int
is_embed: torch.Tensor | None
```

例如：

```text
Prompt tokens:
  [<image_0_placeholder_0>, ..., <image_0_placeholder_335>, "What", "is", "this"]

PlaceholderRange:
  offset = 0
  length = 336
```

相关方法：

```text
get_num_embeds()                 # 该 placeholder range 内真正的 embedding 个数
get_embeds_indices_in_range()    # 把 token window 映射到 encoder output 的 embedding window
extract_embeds_range()           # 提取 embedding 区间
```

如果 `is_embed` 不为空，说明 placeholder span 内不是每个位置都要替换成 embedding。

---

## 5. Scheduler 如何决定本轮 encode 哪些 item

Scheduler 的 `_try_schedule_encoder_inputs()` 负责根据本轮 token window、encoder cache、encoder compute budget 来决定哪些多模态 item 要进入 `scheduled_encoder_inputs`。

它的核心输入是：

```text
request.mm_features
num_computed_tokens
num_new_tokens
encoder_compute_budget
```

主逻辑是：

```text
1. 如果本轮没有新 token，或请求没有 encoder input，直接返回空列表。
2. 用 get_mm_features_in_window() 找到和本轮 token window 重叠的 mm_features。
3. 对每个 mm_feature：
   - encoder-decoder 且 encoder 已经处理过，则跳过；
   - 如果 disable_chunked_mm_input 且本轮只覆盖 item 的一部分，则回退 num_new_tokens
     到该 item 之前（chunk 起点已经落在 item 内部时直接置 0）；
   - 同一步里同 identifier 已调度过，记录为 duplicate 并跳过；
   - 如果本地 encoder cache 已经命中，则跳过；
   - 如果可以从 EC connector 加载，则按外部加载路径处理；
   - 如果 encoder cache 空间或 encoder compute budget 不够，则停止或回退；
   - 否则把该 item 下标加入 encoder_inputs_to_schedule。
4. 返回 encoder_inputs_to_schedule 和修正后的 num_new_tokens。
```

关键点：

```text
Scheduler 不是“看到多模态请求就一定跑 encoder”。
它只会在本轮 token window 需要这个 encoder output，且 cache / budget 允许时，才把 item 下标放进 scheduled_encoder_inputs。
```

`get_mm_features_in_window()` 定义在 `vllm/multimodal/utils.py`，作用是按 token window 找重叠的多模态 placeholder：

```text
get_mm_features_in_window(mm_features, start, end) -> (lo, hi)
```

它假设 `mm_features` 已经按 `mm_position.offset` 排序且互不重叠，通过二分查找返回与 `[start, end)` 有重叠的 feature 下标范围。`EncoderRunner.gather_mm_embeddings()` 和 `MultiModalPruner` 都复用同一个函数。

---

## 6. 多模态分支在 `ModelState` 里怎么选

`GPUModelRunner.execute_model()` 只在满足下面条件时准备 `inputs_embeds`：

```text
self.uses_inputs_embeds and self.is_first_pp_rank
```

其中：

```text
self.supports_mm_inputs = self.model_config.supports_multimodal_inputs
self.uses_inputs_embeds = self.supports_mm_inputs or self.model_config.enable_prompt_embeds
```

`encoder_cache` 也只在第一 PP rank 且支持多模态时创建：

```text
if self.supports_mm_inputs and self.is_first_pp_rank:
    self.encoder_cache = EncoderCache()
```

`ModelState.__init__()` 里把 `encoder_cache is not None` 作为 `self.supports_mm_inputs`，并据此创建 `EncoderRunner`。

### 6.1 decoder-only 多模态路径

`DefaultModelState.prepare_inputs_embeds()` 是典型 VLM decoder-only 模型的路径，例如文本 token 序列中混入 image placeholder，然后把 image embedding merge 到 `inputs_embeds`。

执行顺序是：

```text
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

这里最重要的结论是：

```text
多模态模型默认走 inputs_embeds，而不是只把 input_ids 传给模型。
```

原因是多模态 embedding 已经不再是普通 vocab id 能表达的内容，必须在 forward 前把 token embedding 和 mm embedding 合并好。

另外，`prepare_inputs_embeds()` 先处理了本轮没有 token 的边界情况：

```text
if input_batch.num_tokens == 0:
    return self.dummy_inputs_embeds(input_batch.num_tokens_after_padding).zero_()
```

空 batch 仍要跑 padded forward，但不能对空 token batch 做 embedding 和 TP all-reduce。

### 6.2 prompt_embeds 路径

`enable_prompt_embeds` 打开时，`DefaultModelState` 会创建 `PromptEmbedsState`。

它不是普通的 multimodal encoder 路径，而是请求里直接给了预计算 prompt embeddings：

```text
- PromptEmbedsState.add_request() 在 add_request 阶段把每个请求的 embeddings 拷到 GPU；
- 维护一张 UVA pointer table（embeds_ptrs / mask_ptrs / embeds_lens）；
- 每步 PromptEmbedsState.apply() 用一个 triton kernel 把这些 embedding 行覆盖到 inputs_embeds；
- 有 is_token_ids mask 时，只覆盖非 token-id 行。
```

和 `is_mm_embed` 路径的关系是：

```text
prompt_embeds 覆盖发生在 encoder_runner.get_inputs_embeds() 之后，
所以 token-id 位置先由 embed_input_ids() 生成，再被 prompt embeds 行覆盖。
```

### 6.3 text-only 路径

没有多模态输入时（`self.supports_mm_inputs == False`），`DefaultModelState` 走：

```text
input_embeddings = self.model.embed_input_ids(input_ids_unpadded)
self.inputs_embeds[: input_embeddings.shape[0]] = input_embeddings
inputs_embeds = self.inputs_embeds
```

这也是为什么 vLLM 不把所有请求都统一转成 embedding：

```text
纯文本模型在 runner 外仍可保留 input_ids → embedding layer 的 CUDA graph 形态；
只有当 uses_inputs_embeds 为真时才生成 inputs_embeds。
```

### 6.4 encoder-decoder 路径

`EncoderDecoderModelState.prepare_inputs_embeds()` 走另一套：

```text
if not scheduled_encoder_inputs:
    self.encoder_outputs = []
    return None

encoder_inputs = 按 input_batch.req_ids 顺序过滤后的 scheduled_encoder_inputs
_, mm_kwargs = self.encoder_runner.prepare_mm_inputs(encoder_inputs)
self.encoder_outputs = self.encoder_runner.execute_mm_encoder(mm_kwargs)
```

随后 `EncoderDecoderModelState.prepare_inputs()` 把 encoder output 作为 forward kwarg 返回一次：

```text
model_inputs = {"encoder_outputs": self.encoder_outputs}
self.encoder_outputs = []
```

它和 decoder-only multimodal 的差异是：

```text
decoder-only multimodal：
  encoder output 会替换 prompt placeholder，形成 inputs_embeds。

encoder-decoder：
  encoder output 不替换 decoder token embedding，
  而是作为 encoder_outputs 传给 decoder cross-attention；
  首步写入 cross-attention KV cache 后，后续 decode step 直接读 cache。
```

因此 `EncoderDecoderModelState` 不把 encoder output 写进 `encoder_cache`。

### 6.5 encoder-only 实例

`--mm-encoder-only` 或 encoder-cache 解耦的 producer 侧使用 `MMEncoderModelRunner`（`vllm/v1/worker/mm_encoder_model_runner.py`，继承 `GPUModelRunner`）：

```text
- 不建 KV cache、不跑 sampler、不捕获 decoder graph；
- get_kv_cache_layer_configs() 返回空；
- execute_model() 只做请求状态更新 + prepare_inputs() + set_active_mm_loras()，
  然后在 EC connector 上下文里调 model_state.execute_mm_encoder()，
  返回 make_empty_encoder_model_runner_output() 生成的空输出。
```

`ModelState.execute_mm_encoder()` 因此被拆出来，正是给“不跑语言模型、只跑 encoder”的调用方用的。

---

## 7. `EncoderRunner.execute_mm_encoder()` 如何执行 encoder

`EncoderRunner.execute_mm_encoder()` 是真正运行多模态 encoder 的函数，签名为：

```text
execute_mm_encoder(mm_kwargs: list[tuple[str, MultiModalKwargsItem]]) -> list[torch.Tensor]
```

它可以拆成 6 步。

### 7.1 从 SchedulerOutput 批量取出本轮 item

第一步是 `ModelState.execute_mm_encoder()` 调：

```text
mm_hashes, mm_kwargs = self.encoder_runner.prepare_mm_inputs(scheduled_encoder_inputs)
```

`prepare_mm_inputs()` 遍历：

```text
scheduled_encoder_inputs.items()
```

然后对每个 `(req_id, mm_input_id)` 取：

```text
mm_features = self.encoder_cache.mm_features[req_id]
mm_feature = mm_features[mm_input_id]
```

跳过三类 item：

```text
- data is None；
- identifier 已经在 encoder_cache.encoder_outputs 中（例如 scheduler 同一步淘汰后又重新分配，
  但 worker 仍持有 tensor）；
- prompt_embeds（单独 passthrough 处理）。
```

最终产出两组列表：

```text
mm_hashes: list[str]
mm_kwargs: list[tuple[str, MultiModalKwargsItem]]
```

含义分别是：

```text
mm_hashes：encoder output cache key；
mm_kwargs：真正传给模型 embed_multimodal() 的数据，附带 modality 用于分组。
```

### 7.2 特判 `prompt_embeds`

`prompt_embeds` 是 passthrough modality，它已经处在模型 embedding space 里，不需要再跑 vision/audio encoder。

处理方式是：

```text
embeds = mm_feature.data["embedding"].data
self.encoder_cache.encoder_outputs[mm_feature.identifier] = async_tensor_h2d(
    embeds, device=self.device
)
continue
```

这一步的意义是：

```text
即使 prompt_embeds 不跑 encoder，也把它放进 encoder_outputs，
这样后面的 gather_mm_embeddings() 可以复用同一套 is_mm_embed / placeholder splice 逻辑。
```

### 7.3 准备多模态 LoRA mapping

LoRA mapping 不在 `EncoderRunner` 内部构造，而是在 `GPUModelRunner.prepare_inputs()` 里、进入 EC connector 上下文之前调用 `set_active_mm_loras()`（`vllm/v1/worker/gpu/mm/lora.py`）。

它只在下面三个条件都成立时才工作：

```text
scheduled_encoder_inputs 非空
encoder_cache 不为 None
lora_manager.supports_tower_connector_lora() 为真
```

关键点是：

```text
主 batch 的 token mapping 不能直接复用到 encoder batch，
因为 encoder batch 是按多模态 item 分组的，和 decoder token batch 结构不同。
```

所以这里会单独构造：

```text
LoRAMappingType.TOWER
LoRAMappingType.CONNECTOR
```

其中 token 数量来自模型接口 `model.get_mm_lora_token_counts(modality=..., mm_kwargs=..., num_mm_embeds=...)`，返回 `(tower_tokens, connector_tokens)`；connector 侧还需要 `model.get_mm_mapping()` 里声明的 connector 字段。

`set_active_mm_loras()` 的筛选条件必须和 `prepare_mm_inputs()` 严格一致：跳过 `prompt_embeds`、`data is None`、以及已在 `encoder_outputs` 中的 item。否则 tower/connector mapping 覆盖的 token 数会超过 encoder 实际产出，LoRA kernel 会读写越界。

### 7.4 按 modality group + batch

真正执行 encoder 前，`execute_mm_encoder()` 先对 item 做稳定排序，再按 modality 分组：

```text
order = sorted(range(len(mm_kwargs)), key=lambda i: mm_kwargs[i][0])
for modality, num_items, mm_kwargs_batch in group_and_batch_mm_kwargs(
    [mm_kwargs[i] for i in order], device=self.device, pin_memory=PIN_MEMORY
):
```

`group_and_batch_mm_kwargs()` 定义在 `vllm/multimodal/utils.py`，它按 modality 分组，并在组内用 `group_and_batch_mm_items()` 继续拆 batch。原因是：

```text
不同 modality 的输入字段、shape、processor 输出格式不同，不能无脑拼成一个 batch。
字段不同或 MultiModalSharedField 取值不同的 item 也必须拆开。
同 modality 且字段兼容的 item 可以尽量 batch，提高 encoder 吞吐。
```

因为后续 `encoder_outputs` 需要和 `mm_hashes` 按顺序 zip 写入 cache，排序后的输出最后会还原成输入顺序：

```text
return [encoder_outputs[i] for i in np.argsort(order)]
```

### 7.5 调用 `model.embed_multimodal()`

普通路径下，encoder 调用是：

```text
batch_outputs = self.model.embed_multimodal(**mm_kwargs_batch)
```

如果配置了 encoder CUDA graph，会优先尝试：

```text
cg_manager = self.cudagraph_manager
cudagraph_output = (
    cg_manager.execute(mm_kwargs_batch)
    if cg_manager is not None
    and cg_manager.is_captured()
    and cg_manager.supports_batch(modality, mm_kwargs_batch)
    else None
)
batch_outputs = cudagraph_output if cudagraph_output is not None else self.model.embed_multimodal(**mm_kwargs_batch)
```

模型接口定义在 `vllm/model_executor/models/interfaces.py` 的 `SupportsMultiModal.embed_multimodal()`：

```text
embed_multimodal(**kwargs) -> MultiModalEmbeddings
```

它要求返回的 embedding 顺序和 prompt 中多模态 item 出现顺序一致。返回类型 `MultiModalEmbeddings` 可以是：

```text
- list / tuple of 2D tensors；
- 或单个 3D tensor，batch 维对应多个 item。
```

这说明：

```text
EncoderRunner 不理解每个模型的 vision tower / audio tower 细节。
它只负责把 kwargs batch 交给模型的统一接口 embed_multimodal()。
具体怎么从 pixel_values / video / audio 变成 hidden_size embedding，是模型类自己的职责。
```

encoder CUDA graph 的能力由 `SupportsEncoderCudaGraph` 协议提供，`EncoderCudaGraphManager` 在 `ModelState.__init__()` 中创建：条件是未强制 eager、`compilation_config.cudagraph_mm_encoder` 打开、且 `supports_encoder_cudagraph(model)`。

### 7.6 写入 encoder cache

每个 batch 执行后会检查输出数量：

```text
sanity_check_mm_encoder_outputs(batch_outputs, expected_num_items=num_items)
encoder_outputs.extend(batch_outputs)
```

回到 `ModelState.execute_mm_encoder()`：

```text
if mm_kwargs:
    with self.encoder_runner.timed_encoder_operation(scheduled_encoder_inputs.keys()):
        encoder_outputs = self.encoder_runner.execute_mm_encoder(mm_kwargs)
    self.encoder_cache.encoder_outputs.update(zip(mm_hashes, encoder_outputs))
```

这里的 cache 是 worker / `EncoderCache` 侧状态（`vllm/v1/worker/gpu/mm/encoder_cache.py`）：

```text
self.mm_features: dict[str, list[MultiModalFeatureSpec]] = {}
self.encoder_outputs: dict[str, torch.Tensor] = {}
```

它保存的是：

```text
identifier -> encoder output embedding tensor
```

`timed_encoder_operation()` 由 `observability_config.enable_mm_processor_stats` 控制是否统计，统计结果通过 `get_encoder_timing_stats()` 汇总。

---

## 8. `gather_mm_embeddings()` 如何对齐 placeholder

`execute_mm_encoder()` 只是把每个多模态 item 的完整 encoder output 算出来并缓存。

真正决定“本轮 forward 哪些 token 位置要替换成多模态 embedding”的，是 `EncoderRunner.gather_mm_embeddings()`。

签名：

```text
gather_mm_embeddings(req_ids, total_num_scheduled_tokens, num_scheduled_tokens,
                     query_start_loc, prefill_lens, num_computed_tokens,
                     draft_lookahead=0) -> (list[torch.Tensor], torch.Tensor)
```

`ModelState.gather_mm_embeddings()` 负责把 `InputBatch` 的字段传进去：

```text
input_batch.req_ids
input_batch.num_tokens
input_batch.num_scheduled_tokens
input_batch.query_start_loc_np
input_batch.prefill_len_np
input_batch.num_computed_tokens_np
```

它返回：

```text
mm_embeds: list[torch.Tensor]
is_mm_embed: torch.Tensor
```

### 8.1 `mm_embeds`

`mm_embeds` 是本轮需要 merge 到输入序列里的多模态 embedding 列表。

它不是简单地返回每个 item 的完整 encoder output，而是会根据本轮 token window 截取。

### 8.2 `is_mm_embed`

`is_mm_embed` 是一个 CPU bool tensor，长度等于本轮扁平 token batch 的 token 数（即传入的 `total_num_scheduled_tokens`，来自 `InputBatch.num_tokens`）。

它表示本轮扁平化 token batch 中哪些位置应该用多模态 embedding 覆盖文本 embedding。

后面调用 `model.embed_input_ids()` 时会传入：

```text
is_multimodal=is_mm_embed
```

### 8.3 非 realtime 模型跳过纯 decode 请求

`EncoderRunner` 初始化时会记录 `self.is_realtime = supports_realtime(model)`。

非 realtime 模型的多模态 embedding 只出现在 prompt 里，所以：

```text
is_decode = num_computed_tokens >= prefill_lens
if is_decode.all():
    return [], is_mm_embed
exclude_embeddings = is_decode.tolist()
```

对每个 request，`exclude_embeddings[i]` 为真的直接跳过。

### 8.4 按 request 遍历本轮 batch

函数按 `req_ids` 遍历本轮 persistent batch：

```text
query_start = num_computed_tokens.tolist()
query_end = (num_computed_tokens + num_scheduled_tokens).tolist()
for i, req_id in enumerate(req_ids):
    cur_query_start = query_start[i]
    cur_query_end = query_end[i]
```

如果 `draft_lookahead` 不为 0（drafter 的 look-ahead），函数会先把 `num_computed_tokens` 整体加上它。

`cur_query_start == cur_query_end` 的请求（例如空闲 PCP rank 保留的请求）直接跳过。

### 8.5 找到和本轮 window 重叠的 mm_features

调用：

```text
mm_features = self.encoder_cache.mm_features[req_id]
lo, hi = get_mm_features_in_window(mm_features, start=cur_query_start, end=cur_query_end)
```

这一步避免扫描所有多模态 item。

### 8.6 计算当前 item 在本轮 window 里的相对范围

对每个重叠的 `mm_feature`：

```text
pos_info = mm_feature.mm_position
start_pos = pos_info.offset
num_encoder_tokens = pos_info.length

start_idx = max(cur_query_start - start_pos, 0)
end_idx = min(cur_query_end - start_pos, num_encoder_tokens)
curr_embeds_start, curr_embeds_end = pos_info.get_embeds_indices_in_range(start_idx, end_idx)
```

含义是：

```text
start_idx / end_idx 是本轮 token window 与该 placeholder span 的重叠部分，
并且是相对于 placeholder 起点的下标。
```

举例：

```text
placeholder: offset=100, length=10，对应 token [100, 110)
本轮 window: [106, 114)

start_idx = 6
end_idx = 10

说明本轮只需要该多模态 item 的后 4 个 placeholder token 对应的 embedding。
```

如果这一段里没有任何真正的 embedding，直接跳过：

```text
if curr_embeds_start == curr_embeds_end:
    continue
```

### 8.7 `is_embed` 的作用

如果 `PlaceholderRange.is_embed is None`，说明 placeholder span 里的每个位置都对应一个 embedding：

```text
mm_embeds_item = encoder_output[start_idx:end_idx]
```

如果 `is_embed` 不为空，说明 placeholder span 里只有部分位置需要 embedding：

```text
is_embed = is_embed[start_idx:end_idx]
mm_embeds_item = encoder_output[curr_embeds_start:curr_embeds_end]
```

这解决了一个重要问题：

```text
placeholder token window 和 encoder output embedding window 不一定是一一等长映射。
```

### 8.8 从 encoder cache 取结果

`gather_mm_embeddings()` 不直接运行 encoder，而是要求 encoder output 已经存在：

```text
mm_hash = mm_feature.identifier
encoder_output = self.encoder_cache.encoder_outputs.get(mm_hash, None)
if encoder_output is None:
    if start_pos + draft_lookahead >= cur_query_end:
        continue
    raise RuntimeError(f"Encoder cache miss for {mm_hash}.")
```

所以多模态主线有一个强约束：

```text
如果本轮 token window 需要某个 mm embedding，
那么这个 identifier 必须已经由本轮 execute_mm_encoder() 写入 cache，
或者由之前步骤 / EC connector 提前放进 cache。
```

唯一的宽松点是 drafter 的 +1 look-ahead：落在已处理边界之后的 feature 可能还没 encode，此时回退到 token embedding 供 draft 使用。

### 8.9 附加 modality 元信息并生成 mask

`req_start_pos` 记录当前 request 在本轮扁平化 batch 中的起点：

```text
req_start_pos = int(query_start_loc[i]) + start_pos - cur_query_start
```

然后给 embedding tensor 附加 modality 和 placement，供 Omni 这类 interleaved merge 路径使用：

```text
set_mm_embedding_modality(
    mm_embeds_item,
    mm_feature.modality,
    (req_start_pos + start_idx, req_start_pos + end_idx, is_embed),
)
```

最后设置 mask：

```text
is_mm_embed[req_start_pos + start_idx : req_start_pos + end_idx] |= (
    True if is_embed is None else is_embed
)
mm_embeds.append(mm_embeds_item)
```

最终 `is_mm_embed` 的坐标系不是 request 内部坐标，而是：

```text
本轮所有 scheduled tokens 拼成的 flat token batch 坐标。
```

这正好和 `input_batch.input_ids[: input_batch.num_tokens]` 对齐。

---

## 9. `embed_input_ids()` 如何 merge embedding

多模态 decoder-only 路径里，`EncoderRunner.get_inputs_embeds()` 完成最后一步：

```text
x = self.model.embed_input_ids(
    input_ids, multimodal_embeddings=mm_embeds, is_multimodal=is_mm_embed
)
self.inputs_embeds[: x.shape[0]] = x
return self.inputs_embeds
```

`self.inputs_embeds` 是 `EncoderRunner` 预分配的形状 `(max_num_tokens, hidden_size)` buffer，`get_inputs_embeds()` 把结果拷进去后返回整块 buffer，`ModelState` 再切到 `num_tokens_after_padding`。

模型协议定义在 `vllm/model_executor/models/interfaces.py`，`SupportsMultiModalEmbeddings.embed_input_ids()`（`SupportsMultiModal` 继承它）做三件事：

```text
1. 先调用 language model 的 embed_input_ids，把普通 input_ids 变成 text embeddings；
2. 如果模型存在 out-of-vocabulary multimodal tokens，会先把 multimodal 位置 mask 成 0，避免 embedding lookup 越界；
3. 调用 _merge_multimodal_embeddings()，用 multimodal_embeddings 覆盖 is_multimodal=True 的位置。
```

对应源码逻辑是：

```text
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

也就是说，多模态 forward 的常见形态是：

```text
model(
  input_ids=None,
  inputs_embeds=<text + mm merged embeddings>,
  positions=...,
  ...
)
```

但如果模型声明 `requires_raw_input_tokens=True`，runner 会同时保留 raw input ids：

```text
if inputs_embeds is not None and not requires_raw_input_tokens(self.model):
    input_ids = None
```

---

## 10. 和普通文本 forward 的关系

可以把普通文本和多模态请求对比如下：

```text
普通文本请求：
  input_ids
    → prepare_inputs() 不生成 inputs_embeds
    → model(input_ids=input_ids, inputs_embeds=None)
    → 模型内部 embedding layer
    → hidden states

多模态 decoder-only 请求：
  input_ids + mm_features
    → set_active_mm_loras()
    → model_state.prepare_inputs_embeds()
    → model_state.execute_mm_encoder()
    → encoder_cache.encoder_outputs
    → gather_mm_embeddings()
    → encoder_runner.get_inputs_embeds()
    → inputs_embeds
    → model(input_ids=None 或 raw input_ids, inputs_embeds=inputs_embeds)
    → hidden states

encoder-decoder 多模态请求：
  scheduled_encoder_inputs
    → model_state.execute_mm_encoder()
    → model_state.prepare_inputs() 返回 encoder_outputs
    → model(..., encoder_outputs=...)
```

汇合点是：

```text
GPUModelRunner.prepare_inputs() 返回的 model_inputs 字典型输入
```

区别主要发生在 `ModelState.prepare_inputs_embeds()` / `ModelState.prepare_inputs()`。

---

## 11. prompt_embeds 和 multimodal embeddings 如何共存

`prompt_embeds` 有两种相关形态，需要分开看。

### 11.1 作为 modality 的 `prompt_embeds`

在 `EncoderRunner.prepare_mm_inputs()` 中，`modality == "prompt_embeds"` 被当作 passthrough modality。

它不会跑 encoder，而是直接：

```text
self.encoder_cache.encoder_outputs[mm_feature.identifier] = async_tensor_h2d(embeds, device=self.device)
```

然后后续 `gather_mm_embeddings()` 按普通 mm feature 处理它。

这保证了：

```text
prompt_embeds 可以和 image / video / audio 走同一套 placeholder splice 逻辑。
```

### 11.2 请求级 `prompt_embeds`

如果 `enable_prompt_embeds` 打开，`DefaultModelState` 会持有 `PromptEmbedsState`。

它做两件事：

```text
add_request()：
  把 new_req_data.prompt_embeds 异步拷到 GPU，记录 pointer / length；
  prompt_is_token_ids 作为 mask 一并拷贝。

apply(input_batch, num_computed_tokens, inputs_embeds)：
  用 _apply_prompt_embeds_kernel 按 request 和 token 分块，把 embedding 行覆盖到 inputs_embeds。
```

含义是：

```text
- 已经消费完 prompt embeds 的请求（num_computed >= embeds_len）直接跳过；
- 有 is_token_ids mask 时，标记为 token-id 的行不覆盖；
- 整条覆盖路径在 GPU 上完成，没有 python 循环和逐步 H2D 拷贝。
```

它发生在 `encoder_runner.get_inputs_embeds()` 之后，因此：

```text
token-id 位置先用 embed_input_ids() 生成（并允许 mm embedding 覆盖），
prompt-embed 位置再被 PromptEmbedsState 覆盖。
```

---

## 12. EC connector 与 encoder cache

`GPUModelRunner.execute_model()` 的 inputs_embeds 分支包了一层：

```text
with self.ec_connector.maybe_get_output(scheduler_output) as ec_connector_output:
    inputs_embeds = self.model_state.prepare_inputs_embeds(
        scheduled_encoder_inputs, input_batch, self.req_states
    )
```

`ECConnector` / `ActiveECConnector` 定义在 `vllm/v1/worker/gpu/ec_connector.py`，由 `get_ec_connector()` 按是否启用 EC transfer、是否 encoder-decoder、是否有 encoder_cache 选择 `NO_OP_EC_CONNECTOR` 或 `ActiveECConnector`。

`maybe_get_output()` 在做的事：

```text
1. scheduler_output.ec_connector_metadata 为空时直接 yield None；
2. bind_connector_metadata()；
3. producer：start_save_caches(encoder_cache=self.encoder_cache)；
4. consumer：start_load_caches(self.encoder_cache)；
5. 记住进入前的 cache key 集合；
6. 上下文退出前，对这一步新增的 mm_hash 调 save_caches()；
7. finally 里回填 finished_sending / finished_recving / stats / worker_meta。
```

这说明 encoder cache 不只可以由本地 `execute_mm_encoder()` 生成，还可以和外部 EC connector 协作。

从 ModelRunner 视角看，约束仍然很简单：

```text
gather_mm_embeddings() 只认 encoder_cache.encoder_outputs。
只要进入 gather 前 cache 里已经有该 identifier，后续 merge 逻辑不关心它来自本地 encoder、
prompt_embeds passthrough，还是外部 connector 加载。
```

---

## 13. M-RoPE / XD-RoPE 与多模态 pruning

M-RoPE 位置状态在 `RopeState`（`vllm/v1/worker/gpu/mm/rope.py`），由 `get_rope_state()` 在 `model_config.uses_mrope` 为真时创建。

prefill 位置来自模型接口 `SupportsMRoPE.get_mrope_input_positions()`：

```text
prefill_positions, delta = mrope_model.get_mrope_input_positions(prefill_token_ids, mm_features)
self.rope_state.init_prefill_positions(req_index, model, prefill_token_ids, mm_features=..., position_delta=...)
```

`DefaultModelState.add_request()` 会先过滤掉 `prompt_embeds`（它是 passthrough modality，没有 grid 信息），再初始化位置；纯文本请求在 P/D 分离场景下会从 `get_transferred_mrope_position_delta()` 取 delta。

多模态 pruning（EVS 等）由 `MultiModalPruner`（`vllm/v1/worker/gpu/model_states/mm_pruning.py`）处理，只在下面条件都成立时创建：

```text
rope_state 不为 None
encoder_cache 不为 None
uses_multimodal_pruning(model_config, model) 为真
  → multimodal_config.is_multimodal_pruning_enabled()
  → supports_multimodal_pruning(model)
```

`DefaultModelState.prepare_inputs_embeds()` 里的调用是：

```text
mm_embeds = self.mm_pruner.recompute(mm_embeds, input_batch, req_states)
self.apply_staged_writes()
```

`MultiModalPruner.recompute()` 做的事：

```text
1. 按 request 把扁平的 mm_embeds 重新分段（_num_window_embeds() 复用 gather 的窗口逻辑）；
2. 从 RopeState 读该请求已 stage 的 prefill 位置；
3. 调 model.recompute_mrope_positions(input_ids=..., multimodal_embeddings=..., mrope_positions=..., num_computed_tokens=...)；
4. 用 update_prefill_positions() 写回新位置与 delta；
5. 用 copy_mm_embedding_modality() 保留 modality/placement，并返回去掉附加位置通道的 embedding。
```

原因是：

```text
多模态 pruning 可能改变实际进入 language model 的视觉 token 数；
原始按未裁剪 placeholder 算出的 M-RoPE positions 需要同步修正。
```

draft forward 用 `MultiModalPruner.strip()`：只剥离追加的 mrope-position 通道，不重算位置，因为 speculator 复用 target 已修正的位置。

`DefaultModelState.positions_depend_on_encoder` 标记该状态的位置是否依赖 encoder output；只有第一 PP stage 跑 encoder，后续 stage 从它那里取位置。

---

## 14. Pipeline parallel 场景

`GPUModelRunner` 在初始化时记录 `is_first_pp_rank = get_pp_group().is_first_rank`。

`encoder_cache` 与 `EncoderRunner` 也只在第一 PP rank 存在：

```text
if self.supports_mm_inputs and self.is_first_pp_rank:
    self.encoder_cache = EncoderCache()
```

`execute_model()` 里准备 inputs_embeds 的条件明确要求：

```text
self.uses_inputs_embeds and self.is_first_pp_rank
```

非 first rank 不重新跑多模态 encoder，也不重新构造 inputs_embeds，而是接收上一 pipeline stage 的 intermediate tensors：

```text
if not self.is_first_pp_rank:
    if not requires_raw_input_tokens(self.model):
        model_inputs["input_ids"] = None
    model_inputs["inputs_embeds"] = None

    assert intermediate_tensors is not None
    model_inputs["intermediate_tensors"] = (
        self.pp_handler.prepare_intermediate_tensors(
            self.intermediate_tensors, intermediate_tensors, model_inputs["positions"], input_batch
        )
    )
```

这符合 PP 的职责划分：

```text
first rank：负责 token / embedding 输入入口，包括 multimodal merge；
后续 rank：消费上一 stage 的 hidden states / intermediate tensors。
```

---

## 15. 为什么 `execute_mm_encoder()` 和 `gather_mm_embeddings()` 分开

这两个阶段分开是必要的。

### 15.1 `execute_mm_encoder()` 面向 item

它处理的是：

```text
- 本轮哪些多模态 item 要 encode；
- 如何按 modality 排序并 batch；
- 如何调用模型 tower / connector（或 encoder CUDA graph）；
- 如何写入 encoder_outputs。
```

它的单位是：

```text
多模态 item
```

### 15.2 `gather_mm_embeddings()` 面向 token window

它处理的是：

```text
- 本轮每个 request schedule 了哪些 token；
- 这些 token 和哪些 placeholder range 重叠；
- 每个 placeholder range 需要 encoder output 的哪一段；
- flat token batch 中哪些位置要被 mm embedding 替换。
```

它的单位是：

```text
本轮 scheduled token window
```

这就是为什么 encoder output 要先进入 `encoder_cache`：

```text
item 级 encoder 计算 和 token-window 级 embedding splice 不是同一个维度。
```

另外，`execute_mm_encoder()` 还被 `MMEncoderModelRunner` 单独使用，而 `gather_mm_embeddings()` 只属于有语言模型 forward 的实例。

---

## 16. 关键不变量

梳理代码时可以抓住这些不变量。

### 16.1 `scheduled_encoder_inputs` 只携带下标

```text
SchedulerOutput.scheduled_encoder_inputs 不携带 tensor 数据，
它只告诉 worker：本轮哪些 req_id 的哪些 mm_features 需要处理。
```

### 16.2 `mm_feature.identifier` 是 encoder cache key

```text
execute_mm_encoder() 写 encoder_outputs[identifier]；
gather_mm_embeddings() 读 encoder_outputs[identifier]。
```

### 16.3 `PlaceholderRange` 决定 splice 坐标

```text
mm_position.offset / length 决定 placeholder 在 token 序列中的位置；
is_embed 决定 placeholder 内哪些位置真的消费 encoder embedding。
```

### 16.4 `is_mm_embed` 坐标系是 flat scheduled token batch

它和下面这个张量对齐：

```text
input_batch.input_ids[: input_batch.num_tokens]
```

不是单个 request 内的坐标。

### 16.5 decoder-only multimodal 最终主要走 `inputs_embeds`

```text
text-only：input_ids → forward
multimodal：input_ids → embed_input_ids(...mm...) → inputs_embeds → forward
```

### 16.6 encoder-decoder 不做 placeholder replacement

```text
encoder-decoder 的 encoder output 作为 encoder_outputs 传入 decoder，
不会 merge 到 decoder input embeddings 里，也不写入 encoder_cache。
```

### 16.7 LoRA mapping 的 item 集合必须和 prepare_mm_inputs 的 item 集合一致

```text
set_active_mm_loras() 与 prepare_mm_inputs() 用同一套跳过条件：
prompt_embeds、data is None、已在 encoder_outputs 中的 item 都不算。
```

---

## 17. 典型例子

假设一个请求的 prompt 里有一张图：

```text
tokens:
  ["<image>", "<image>", "<image>", "<image>", "What", "is", "this"]

mm_features[0]:
  modality = "image"
  identifier = "img-hash-xxx"
  mm_position = PlaceholderRange(offset=0, length=4)
```

第一轮 prefill schedule 了 7 个 token。

Scheduler 会看到本轮 window `[0, 7)` 覆盖 image placeholder，于是：

```text
scheduled_encoder_inputs = {req_id: [0]}
```

ModelRunner 执行：

```text
ModelState.execute_mm_encoder():
  encoder_runner.prepare_mm_inputs()
    → mm_hashes = ["img-hash-xxx"]
    → mm_kwargs = [("image", image_kwargs)]
  encoder_runner.execute_mm_encoder()
    → model.embed_multimodal(...)
  encoder_cache.encoder_outputs["img-hash-xxx"] = image_embeds

ModelState.gather_mm_embeddings():
  window [0, 7) 与 placeholder [0, 4) 重叠
    → 取 encoder_outputs["img-hash-xxx"] 的前 4 行
    → is_mm_embed 的前 4 个位置置 True

encoder_runner.get_inputs_embeds():
  先得到 7 个 text embeddings
  再用 4 个 image embeddings 覆盖 is_mm_embed=True 的位置

model forward:
  inputs_embeds = [image_embeds(4), text_embeds(3)]
```

如果是 chunked prefill，本轮只 schedule `[0, 2)`，那么：

```text
gather_mm_embeddings() 只取 image_embeds 的前 2 行
is_mm_embed 只标记本轮 flat batch 的前 2 个位置。
```

后续轮次 schedule `[2, 7)` 时，会继续从 `encoder_cache.encoder_outputs` 取剩余 image embeddings，而不需要重新跑 encoder。

---

## 18. 常见问题

### 18.1 为什么 scheduler schedule 的是 encoder input 下标，而不是 embedding？

因为 scheduler 负责资源决策，不负责 GPU 上的模型计算。

```text
Scheduler：决定哪些 item 需要 encode，管理 encoder budget/cache 生命周期；
ModelRunner / EncoderRunner：持有模型和 GPU cache，实际运行 encoder 并 merge embeddings。
```

### 18.2 为什么 `gather_mm_embeddings()` 可能 cache miss？

如果本轮 token window 需要某个 placeholder embedding，但 `encoder_outputs[identifier]` 不存在，当前实现会允许 drafter 的 +1 look-ahead 跳过尚未编码的后续 feature；否则抛出：

```text
RuntimeError(f"Encoder cache miss for {mm_hash}.")
```

通常说明：

```text
- Scheduler 没有把对应 item 放进 scheduled_encoder_inputs；
- encoder cache 被提前释放；
- external EC connector 没有把需要的 item 放回本地 cache；
- chunked / speculative / prefix cache 相关的 token window 计算出了错。
```

### 18.3 为什么 prompt_embeds 要写入 encoder_cache？

因为后续 gather / merge 逻辑统一从 `encoder_outputs` 取 embedding。

```text
prompt_embeds 写入 encoder_outputs 后，
就可以像 image/audio/video encoder output 一样按 placeholder range 被 splice。
```

### 18.4 为什么 text-only 不也统一转成 inputs_embeds？

性能原因。

text-only 时 `uses_inputs_embeds` 为假，runner 不构造 inputs_embeds，模型继续吃 `input_ids`，embedding layer 可以留在 CUDA graph 内。

多模态必须提前 merge embedding，所以只能走 `inputs_embeds` 或 `input_ids + inputs_embeds` 的 forward 形态。

### 18.5 encoder output 的顺序为什么重要？

`EncoderRunner.execute_mm_encoder()` 内部按 modality 排序再分组，最后用 `np.argsort(order)` 还原输入顺序；`ModelState.execute_mm_encoder()` 再按 `zip(mm_hashes, encoder_outputs)` 写 cache：

```text
self.encoder_cache.encoder_outputs.update(zip(mm_hashes, encoder_outputs))
```

所以 `embed_multimodal()` 的输出顺序必须和输入 item 顺序一致。

模型接口也明确要求：

```text
returned multimodal embeddings must be in the same order as their corresponding multimodal data item in the input prompt.
```

---

## 19. 和其它模块的关系

### 19.1 和 Scheduler 的关系

```text
Scheduler 决定：
  - 本轮 token window；
  - 哪些 encoder input 要 schedule；
  - encoder compute budget 是否足够；
  - encoder cache 何时释放。

ModelRunner / ModelState / EncoderRunner 执行：
  - 根据 scheduled_encoder_inputs 找到 mm_features；
  - 运行 embed_multimodal；
  - 管理 GPU 侧 encoder_outputs；
  - 把 mm embeddings merge 到 inputs_embeds。
```

### 19.2 和 InputBatch 的关系

`InputBatch` 维护本轮 request 顺序、token ids、num_scheduled_tokens、query_start_loc、prefill_len、num_computed_tokens、LoRA mapping 等 batch 状态。

`GPUModelRunner.gather_batch_req_state()` 和 `prepare_inputs()` 会先把这些状态整理成 flat token batch。

多模态 gather 必须发生在 InputBatch 构造之后，因为：

```text
InputBatch 决定了本轮 request 顺序和 num_tokens；
gather_mm_embeddings() 需要按最终的 req_ids 顺序构造 flat is_mm_embed mask。
```

### 19.3 和模型类的关系

模型类负责实现：

```text
embed_multimodal(**kwargs)
embed_input_ids(input_ids, multimodal_embeddings, is_multimodal)
get_mm_lora_token_counts(modality=..., mm_kwargs=..., num_mm_embeds=...)
get_mm_mapping()                    # 可选，connector LoRA 需要
recompute_mrope_positions(...)      # 可选，SupportsMultiModalPruning
get_encoder_cudagraph_config(...)   # 可选，SupportsEncoderCudaGraph
```

`EncoderRunner` 只依赖 `SupportsMultiModal` / `SupportsEncoderCudaGraph` / `SupportsMRoPE` 等协议，不硬编码具体模型的视觉塔结构。

---

## 20. 一句话总结

`GPUModelRunner` 的多模态 encoder flow 本质上是把“item 级多模态 encoder 计算”和“token-window 级 embedding 替换”分成两步，并且把模型形态差异下沉到 `ModelState`：`ModelState.execute_mm_encoder()` 根据 `scheduled_encoder_inputs` 执行或复用 encoder output，写入 `EncoderCache.encoder_outputs`；`EncoderRunner.gather_mm_embeddings()` 再根据 `PlaceholderRange` 和本轮 scheduled token window 收集 `mm_embeds` 与 `is_mm_embed`，`EncoderRunner.get_inputs_embeds()` 调用 `embed_input_ids()` 合并成 `inputs_embeds`，最后进入统一的模型 forward。

最核心的主线是：

```text
SchedulerOutput.scheduled_encoder_inputs
  → encoder_cache.mm_features[req_id][mm_input_id]
  → ModelState.execute_mm_encoder()
  → EncoderRunner.prepare_mm_inputs()
  → EncoderRunner.execute_mm_encoder()
  → model.embed_multimodal(...)
  → EncoderCache.encoder_outputs[identifier]
  → EncoderRunner.gather_mm_embeddings()
  → mm_embeds + is_mm_embed
  → EncoderRunner.get_inputs_embeds()
  → model.embed_input_ids(...)
  → inputs_embeds
  → model forward
```
