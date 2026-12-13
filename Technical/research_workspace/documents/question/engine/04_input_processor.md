# 04. InputProcessor 如何把用户输入转成 EngineCoreRequest？

源码位置：`vllm/v1/engine/input_processor.py`

本问题关注：`InputProcessor` 在外层 Engine 中的位置，以及它如何把用户侧的 prompt / EngineInput / params / LoRA / 多模态输入处理成 EngineCore 能接收的 `EngineCoreRequest`。

---

## 1. 一句话回答

`InputProcessor` 属于外层 Engine 的输入预处理层。

它的核心职责是：

```text
用户输入 / PromptType / EngineInput
  → 参数校验
  → prompt 规范化 / renderer 渲染 / tokenization / embeds 识别
  → encoder-decoder 输入拆分
  → 多模态特征整理
  → SamplingParams / PoolingParams 复制和补全
  → EngineCoreRequest
```

一句话：

```text
InputProcessor 不负责调度和执行模型；
它负责把外部输入规范化为 EngineCoreRequest，让 EngineCore 后续能把它转换成 Scheduler 内部 Request。
```

完整链路是：

```text
LLMEngine / AsyncLLM
  → InputProcessor.process_inputs()
  → EngineCoreRequest
  → EngineCoreClient.add_request()
  → EngineCore.preprocess_add_request()
  → Request.from_engine_core_request()
  → Scheduler.add_request()
```

---

## 2. InputProcessor 位于哪一层

`InputProcessor` 在外层 Engine 初始化时创建。

同步 `LLMEngine` 中：

```python
# Convert EngineInput --> EngineCoreRequest.
self.input_processor = InputProcessor(self.vllm_config, renderer)
```

位置：`vllm/v1/engine/llm_engine.py` 中的 `LLMEngine.__init__()`。

异步 `AsyncLLM` 中也持有 `InputProcessor`，请求进入时同样会调用：

```python
request = self.input_processor.process_inputs(...)
```

位置：`vllm/v1/engine/async_llm.py` 中的 `AsyncLLM.add_request()`。

所以层次关系是：

```text
LLMEngine / AsyncLLM：
  面向用户输入，持有 InputProcessor。

InputProcessor：
  负责把用户输入转成 EngineCoreRequest。

EngineCore：
  不直接处理用户原始 prompt，而是接收 EngineCoreRequest。

Scheduler：
  不接收 EngineCoreRequest，而是接收 EngineCore 转换后的内部 Request。
```

也就是说：

```text
InputProcessor 是 EngineCore 外面的输入边界层。
```

---

## 3. InputProcessor 初始化时保存哪些上下文

`InputProcessor.__init__()` 入口：

```python
class InputProcessor:
    def __init__(
        self,
        vllm_config: VllmConfig,
        renderer: BaseRenderer | None = None,
        *,
        mm_registry: MultiModalRegistry = MULTIMODAL_REGISTRY,
    ) -> None:
```

位置：`vllm/v1/engine/input_processor.py` 中的 `InputProcessor.__init__()`。

初始化时会保存多类配置：

```python
self.vllm_config = vllm_config
self.model_config = model_config = vllm_config.model_config
self.cache_config = vllm_config.cache_config
self.lora_config = vllm_config.lora_config
self.scheduler_config = vllm_config.scheduler_config
self.speculative_config = vllm_config.speculative_config
self.structured_outputs_config = vllm_config.structured_outputs_config
self.observability_config = vllm_config.observability_config
self.diffusion_config = vllm_config.diffusion_config
```

同时还会准备：

```python
self.validate_logits_processors_params = (
    self._build_logits_processors_params_validator()
)
self.generation_config_fields = model_config.try_get_generation_config()
```

这些配置会用于后续：

```text
参数校验；
模型输入长度校验；
SamplingParams.verify；
structured output 参数校验；
speculative decoding 参数校验；
自定义 logits processor 参数校验；
LoRA 输入校验；
多模态输入预算校验；
diffusion 采样参数校验。
```

### 3.1 renderer

初始化时会保存 renderer：

```python
self.renderer = renderer or renderer_from_config(vllm_config)
```

位置：`vllm/v1/engine/input_processor.py` 中的 `InputProcessor.__init__()`。

renderer 提供：

```text
tokenizer；
EOS token id；
默认 completion tokenization 参数；
多模态 processor cache；
render_cmpl / render_chat 输出的 EngineInput 支持；
token id 合法性校验。
```

`InputProcessor.tokenizer` 也来自 renderer：

```python
@property
def tokenizer(self) -> TokenizerLike | None:
    return self.renderer.tokenizer
```

位置：`vllm/v1/engine/input_processor.py` 中的 `InputProcessor.tokenizer`。

### 3.2 多模态预算

如果模型支持多模态输入：

```python
self.supports_mm_inputs = model_config.supports_multimodal_inputs
self.mm_encoder_cache_size = 0
self.skip_prompt_length_check = False
if self.supports_mm_inputs:
    mm_budget = MultiModalBudget(vllm_config, mm_registry)
    self.mm_encoder_cache_size = mm_budget.encoder_cache_size
    self.skip_prompt_length_check = (
        mm_budget.processor.info.skip_prompt_length_check
    )
    mm_budget.reset_cache()  # Not used anymore
```

位置：`vllm/v1/engine/input_processor.py` 中的 `InputProcessor.__init__()`。

这说明 `InputProcessor` 会提前知道：

```text
当前模型是否支持多模态；
多模态 encoder cache size；
是否跳过 encoder prompt length check。
```

这些信息后续用于校验图像 / 音频 / 视频等多模态 placeholder 的 embedding token 数是否超过预算。

### 3.3 异步处理入口

初始化最后为 `process_inputs()` 准备两个异步包装：

```python
self._process_text_inputs_async = make_async(
    self.process_inputs, executor=self.renderer._executor
)
self._process_mm_inputs_async = make_async(
    self.process_inputs, executor=self.renderer._mm_executor
)
```

位置：`vllm/v1/engine/input_processor.py` 中的 `InputProcessor.__init__()`。

`process_inputs_async()` 按 prompt 是否携带多模态数据选择线程池：

```python
async def process_inputs_async(self, request_id, prompt, *args, **kwargs):
    if _has_multimodal_data(prompt):
        fn = self._process_mm_inputs_async
    else:
        fn = self._process_text_inputs_async
    return await fn(request_id, prompt, *args, **kwargs)
```

位置：`vllm/v1/engine/input_processor.py` 中的 `InputProcessor.process_inputs_async()`。

---

## 4. process_inputs() 总流程

`InputProcessor` 的核心入口是：

```python
def process_inputs(
    self,
    request_id: str,
    prompt: PromptType | EngineInput,
    params: SamplingParams | PoolingParams,
    supported_tasks: tuple[SupportedTask, ...],
    arrival_time: float | None = None,
    lora_request: LoRARequest | None = None,
    tokenization_kwargs: dict[str, Any] | None = None,
    trace_headers: Mapping[str, str] | None = None,
    priority: int = 0,
    data_parallel_rank: int | None = None,
    resumable: bool = False,
    session_id: str | None = None,
    kv_hints: KvHintsEnvelope | None = None,
) -> EngineCoreRequest:
```

位置：`vllm/v1/engine/input_processor.py` 中的 `InputProcessor.process_inputs()`。

主流程可以概括为：

```text
process_inputs()
  → _validate_params(params, supported_tasks)
  → _validate_lora(lora_request)
  → 校验 data_parallel_rank
  → 如果 prompt 已经是 EngineInput，直接使用
  → 否则解析 raw prompt，用 renderer.render_cmpl() 渲染成 EngineInput
  → split_enc_dec_input(engine_input)
  → current_platform.validate_request(engine_input, params)
  → _validate_model_inputs(encoder_input, decoder_input)
  → 从 decoder_input 取 prompt_token_ids / prompt_embeds / prompt_is_token_ids
  → clone 并补全 SamplingParams 或 PoolingParams
  → 如果是 multimodal，整理 mm_features
  → return EngineCoreRequest(...)
```

可以理解为：

```text
process_inputs() 的输出只有一个核心对象：EngineCoreRequest。
```

---

## 5. 第一步：校验 SamplingParams / PoolingParams

`process_inputs()` 一开始先调用：

```python
watermarking = self._validate_params(params, supported_tasks)
self._validate_lora(lora_request)
```

位置：`vllm/v1/engine/input_processor.py` 中的 `InputProcessor.process_inputs()`。

### 5.1 SamplingParams 校验

如果是 generation 请求：

```python
if isinstance(params, SamplingParams):
    supported_generation_tasks = [
        task for task in supported_tasks if task in GENERATION_TASKS
    ]
    if not supported_generation_tasks:
        raise VLLMValidationError("This model does not support generation")

    params.verify(
        self.model_config,
        self.speculative_config,
        self.structured_outputs_config,
        self.tokenizer,
    )
```

位置：`vllm/v1/engine/input_processor.py` 中的 `InputProcessor._validate_params()`。

这一步确认：

```text
当前模型支持 generation；
SamplingParams 和 model_config 兼容；
speculative decoding 参数合法；
structured output 参数合法；
tokenizer 相关参数合法。
```

之后还会检查：

```text
prompt_logprob_token_ids 与 kv_sharing_fast_prefill 不兼容；
自定义 logits processor 参数合法；
diffusion 模型的采样参数合法；
return_sampling_mask 时 temperature / top_k 的取值；
thinking_token_budget 需要启用 reasoning_config；
trace_decode_token_ids 需要 --enable-trace-replay。
```

### 5.2 thinking_token_budget 限制

如果设置了 `thinking_token_budget`，会额外检查 reasoning config：

```python
if params.thinking_token_budget is not None and (
    self.vllm_config.reasoning_config is None
    or not self.vllm_config.reasoning_config.enabled
):
    raise VLLMValidationError(
        "thinking_token_budget is set but reasoning_config is "
        "not configured. Please set --reasoning-parser "
        "and/or --reasoning-config to use thinking_token_budget."
    )
```

位置：`vllm/v1/engine/input_processor.py` 中的 `InputProcessor._validate_params()`。

含义是：

```text
thinking_token_budget 只有在 reasoning_config 启用时可用。
```

### 5.3 PoolingParams 校验

如果是 pooling 请求：

```python
elif isinstance(params, PoolingParams):
    supported_pooling_tasks = [
        task for task in supported_tasks if task in POOLING_TASKS
    ]
    if not supported_pooling_tasks:
        raise VLLMValidationError("This model does not support pooling")
```

位置：`vllm/v1/engine/input_processor.py` 中的 `InputProcessor._validate_params()`。

如果 `params.task` 没有设置，会按模型支持任务自动补默认值：

```python
if params.task is None:
    if "token_embed" in supported_pooling_tasks:
        params.task = "token_embed"
    elif "token_classify" in supported_pooling_tasks:
        params.task = "token_classify"
    elif "plugin" in supported_pooling_tasks:
        params.task = "plugin"

if params.task not in supported_pooling_tasks:
    raise VLLMValidationError(...)
```

位置：`vllm/v1/engine/input_processor.py` 中的 `InputProcessor._validate_params()`。

然后校验 task 是否支持并调用：

```python
params.verify(self.model_config)
```

### 5.4 params 类型必须二选一

如果既不是 `SamplingParams`，也不是 `PoolingParams`：

```python
raise TypeError(
    f"params must be either SamplingParams or PoolingParams, "
    f"but got {type(params).__name__}"
)
```

位置：`vllm/v1/engine/input_processor.py` 中的 `InputProcessor._validate_params()`。

所以 `InputProcessor` 明确把请求分成两类：

```text
generation request：SamplingParams
pooling request：PoolingParams
```

另外，`_validate_params()` 会返回解析出的 watermarking 结果，调用方把它写到请求私有的 params 副本上，避免修改调用方持有的 params 对象。

---

## 6. 第二步：校验 LoRA 请求

LoRA 校验入口：

```python
def _validate_lora(self, lora_request: LoRARequest | None) -> None:
```

位置：`vllm/v1/engine/input_processor.py` 中的 `InputProcessor._validate_lora()`。

如果请求没带 LoRA，直接返回：

```python
if lora_request is None:
    return
```

如果请求带了 LoRA，但引擎没有启用 LoRA：

```python
if not self.lora_config:
    raise VLLMValidationError(
        f"Got lora_request {lora_request} but LoRA is not enabled!"
    )
```

位置：`vllm/v1/engine/input_processor.py` 中的 `InputProcessor._validate_lora()`。

如果有 tokenizer，还会提示不同 LoRA 使用不同 tokenizer 的支持已废弃：

```python
logger.warning_once(
    "vLLM has deprecated support for supporting different "
    "tokenizers for different LoRAs. ..."
)
```

这说明：

```text
InputProcessor 只校验 LoRA 请求是否合法；
真正加载 / 卸载 / pin LoRA adapter 是 EngineCore / Worker 侧能力。
```

---

## 7. 第三步：校验 data_parallel_rank

`process_inputs()` 会校验请求指定的 `data_parallel_rank`：

```python
parallel_config = self.vllm_config.parallel_config
dp_size = parallel_config.data_parallel_size
dp_local_size = parallel_config.data_parallel_size_local
num_ranks = dp_local_size if parallel_config.local_engines_only else dp_size
if data_parallel_rank is not None and not (0 <= data_parallel_rank < num_ranks):
    raise VLLMValidationError(...)
```

位置：`vllm/v1/engine/input_processor.py` 中的 `InputProcessor.process_inputs()`。

含义是：

```text
如果调用方显式指定 data_parallel_rank，InputProcessor 会先确认它在当前可用 rank 范围内。
```

这个字段后续会进入 `EngineCoreRequest.data_parallel_rank`，供 EngineCore / DP 相关逻辑使用。

---

## 8. 第四步：区分 EngineInput 和 raw prompt

`InputProcessor` 接收的 `prompt` 可能是两类：

```text
1. 已经处理好的 EngineInput；
2. 原始 PromptType。
```

### 8.1 已经是 EngineInput

判断条件是：

```python
if isinstance(prompt, dict) and "type" in prompt:
    if arrival_time is None:
        arrival_time = prompt.get("arrival_time", time.time())

    engine_input: EngineInput = prompt
```

位置：`vllm/v1/engine/input_processor.py` 中的 `InputProcessor.process_inputs()`。

这种情况下直接使用该 `EngineInput`，不会再做 tokenization。

### 8.2 raw prompt

如果不是 EngineInput，会走兼容路径：

```python
if self.lora_config is not None and isinstance(params, SamplingParams):
    self.lora_config.validate_prompt_logprobs(params)

logger.warning_once(
    "Passing raw prompts to InputProcessor is deprecated "
    "and will be removed in the future. You should instead pass "
    "the outputs of Renderer.render_cmpl() or Renderer.render_chat()."
)

if arrival_time is None:
    arrival_time = time.time()

parsed_prompt = parse_model_prompt(model_config, prompt)
tok_params = renderer.default_cmpl_tok_params.with_kwargs(
    **(tokenization_kwargs or {})
)

(engine_input,) = renderer.render_cmpl(
    [parsed_prompt],
    tok_params,
)
```

位置：`vllm/v1/engine/input_processor.py` 中的 `InputProcessor.process_inputs()`。

因此 raw prompt 的处理链路是：

```text
raw PromptType
  → parse_model_prompt()
  → Renderer.render_cmpl()
  → EngineInput
  → 后续统一处理
```

---

## 9. 第五步：平台级请求校验

拿到 `engine_input` 后，会先调用：

```python
current_platform.validate_request(engine_input, params)
```

位置：`vllm/v1/engine/input_processor.py` 中的 `InputProcessor.process_inputs()`。

这一步把平台相关限制提前挡住。

可以理解为：

```text
InputProcessor 不只做模型参数校验，也会让当前平台检查这个 request 是否可运行。
```

具体校验细节取决于 `current_platform` 的实现。

---

## 10. 第六步：拆分 encoder / decoder 输入

接着调用：

```python
encoder_input, decoder_input = split_enc_dec_input(engine_input)
```

然后执行：

```python
self._validate_model_inputs(encoder_input, decoder_input)
```

位置：`vllm/v1/engine/input_processor.py` 中的 `InputProcessor.process_inputs()`。

含义是：

```text
EngineInput 可能同时包含 encoder 输入和 decoder 输入；
InputProcessor 会先拆开，再分别校验。
```

对于 decoder-only 模型，通常关注 decoder input。

对于 encoder-decoder 或多模态模型，encoder input / decoder input 都可能参与后续调度。

平台校验和模型输入校验放在同一个 `try` 块里；一旦失败，`InputProcessor` 会把本次涉及的 mm hash 交给 `renderer.queue_mm_cache_invalidations()`，避免被拒绝的请求留下缓存条目。

---

## 11. 第七步：校验模型输入长度和 token id

模型输入校验入口：

```python
def _validate_model_inputs(
    self,
    encoder_input: SingletonInput | None,
    decoder_input: SingletonInput,
):
    if encoder_input is not None:
        self._validate_model_input(encoder_input, prompt_type="encoder")

    self._validate_model_input(decoder_input, prompt_type="decoder")
```

位置：`vllm/v1/engine/input_processor.py` 中的 `InputProcessor._validate_model_inputs()`。

### 11.1 prompt 长度校验

单个输入校验里先计算 prompt length：

```python
prompt_len = length_from_prompt_token_ids_or_embeds(prompt_ids, prompt_embeds)
self._validate_prompt_len(prompt_len, prompt_type)
```

位置：`vllm/v1/engine/input_processor.py` 中的 `InputProcessor._validate_model_input()`。

`_validate_prompt_len()` 会处理三类情况。

第一，某些多模态 processor 可以跳过 encoder 长度校验：

```python
if self.skip_prompt_length_check and prompt_type == "encoder":
    return
```

位置：`vllm/v1/engine/input_processor.py` 中的 `InputProcessor._validate_prompt_len()`。

第二，decoder prompt 不能为空：

```python
if prompt_len == 0 and prompt_type == "decoder":
    raise VLLMValidationError(f"The {prompt_type} prompt cannot be empty")
```

第三，长度不能超过对应上限：

```python
max_prompt_len = (
    model_config.max_model_len
    if prompt_type == "decoder"
    else self.mm_encoder_cache_size
)
if prompt_len > max_prompt_len:
    raise VLLMValidationError(...)
```

对 generate runner，如果任一输入的 `prompt_len` 刚好等于该输入类型的上限，也会报错：decoder 上限是 `model_config.max_model_len`，encoder 上限是 `mm_encoder_cache_size`。

```python
elif prompt_len == max_prompt_len and model_config.runner_type == "generate":
    raise VLLMValidationError(...)
```

原因是 generation 至少还要生成一个 token：

```text
prompt length == 当前输入类型上限
  → 没有空间生成 output token
  → 对 generate runner 不合法
```

### 11.2 多模态 encoder cache size 校验

如果输入类型是 multimodal：

```python
if prompt_input["type"] == "multimodal":
    decoder_mm_positions = prompt_input["mm_placeholders"]
    mm_hashes = prompt_input["mm_hashes"]
    num_embeds_by_hash: dict[str, int] = {}
    for modality, mm_positions in decoder_mm_positions.items():
        for mm_hash, mm_position in zip(
            mm_hashes[modality], mm_positions, strict=True
        ):
            num_embeds = mm_position.get_num_embeds()
            num_embeds_by_hash[mm_hash] = num_embeds
            if num_embeds > self.mm_encoder_cache_size:
                raise VLLMValidationError(...)
```

位置：`vllm/v1/engine/input_processor.py` 中的 `InputProcessor._validate_model_input()`。

这一步检查单个多模态 item 的 embedding token 数是否超过预分配 encoder cache size。

此外，如果关闭了 chunked prefill，还会检查 decoder prompt 下所有多模态 item 的 embedding token 总数：

```python
total_num_embeds = sum(num_embeds_by_hash.values())
if (
    prompt_type == "decoder"
    and not self.scheduler_config.enable_chunked_prefill
    and not self.vllm_config.is_mm_encoder_only
    and total_num_embeds > self.mm_encoder_cache_size
):
    raise VLLMValidationError(...)
```

因为关闭 chunked prefill 时，一轮就要把所有 item 的 encoder 输出同时放进 encoder cache。

### 11.3 token id 是否越界

对非 embeds 输入，如果 `prompt_ids` 非空，会交给 renderer 校验：

```python
# Shared by generate, embedding and pooling requests.
if prompt_ids:
    self.renderer.validate_token_ids(prompt_ids)
```

位置：`vllm/v1/engine/input_processor.py` 中的 `InputProcessor._validate_model_input()`。

也就是说，token id 的 vocab 范围校验由 renderer 负责，`InputProcessor` 只负责在合适的时机调用它；embeds / mixed-mode 输入中附带的 `prompt_token_ids` 不走这段校验。

---

## 12. 第八步：提取 decoder token ids / embeds

校验完成后，`process_inputs()` 从 `decoder_input` 里取出实际送入 EngineCore 的 prompt 表示。

如果 decoder 输入是 embeds：

```python
if decoder_input["type"] == "embeds":
    prompt_embeds = decoder_input["prompt_embeds"]
    prompt_token_ids = decoder_input.get("prompt_token_ids")
    prompt_is_token_ids = decoder_input.get("is_token_ids")
```

否则使用 token ids：

```python
else:
    prompt_token_ids = decoder_input["prompt_token_ids"]
    prompt_embeds = None
    prompt_is_token_ids = None
```

位置：`vllm/v1/engine/input_processor.py` 中的 `InputProcessor.process_inputs()`。

这里的三种字段含义是：

```text
prompt_token_ids：
  token id 形式的 prompt。

prompt_embeds：
  预计算 embedding 形式的 prompt。

prompt_is_token_ids：
  mixed-mode 输入中每个位置是 token id 还是 prompt embed 的 mask。
```

这些字段会原样进入 `EngineCoreRequest`。

---

## 13. 第九步：复制并补全 SamplingParams / PoolingParams

`InputProcessor` 不直接复用用户传入的 params，而是 clone。

### 13.1 SamplingParams

如果是 `SamplingParams`：

```python
sampling_params = params.clone()
self.apply_watermarking(sampling_params, watermarking)
prompt_len = length_from_prompt_token_ids_or_embeds(
    prompt_token_ids, prompt_embeds
)
```

位置：`vllm/v1/engine/input_processor.py` 中的 `InputProcessor.process_inputs()`。

随后校验一批与 prompt 有关的参数：

```text
routed_experts_prompt_start 是否落在 [0, prompt_len]；
aux output 的 object 请求数；
prompt_logprob_start 必须小于 prompt_len - 1；
prompt_logprob_token_ids 的行数必须等于可打分行数。
```

如果用户没有设置 `max_tokens`，会补成模型剩余长度：

```python
if sampling_params.max_tokens is None:
    sampling_params.max_tokens = (
        self.model_config.max_model_len - prompt_len
    )
    if sampling_params.min_tokens > sampling_params.max_tokens:
        raise VLLMValidationError(...)
```

然后用 generation config 和 tokenizer 更新参数：

```python
sampling_params.update_from_generation_config(
    self.generation_config_fields,
    self.renderer.get_eos_token_id(),
)
if self.tokenizer is not None:
    sampling_params.update_from_tokenizer(self.tokenizer)
if sampling_params.trace_decode_token_ids:
    self._normalize_trace_replay_params(sampling_params, prompt_len)
```

位置：`vllm/v1/engine/input_processor.py` 中的 `InputProcessor.process_inputs()`。

所以 SamplingParams 在进入 EngineCore 前已经完成：

```text
clone；
watermarking 解析结果写入；
prompt 相关的 logprob / routed experts 参数校验；
max_tokens 默认值补全；
generation_config 合并；
tokenizer 相关 stop/eos 信息更新；
trace replay 参数归一化。
```

### 13.2 PoolingParams

如果是 pooling 请求：

```python
pooling_params = params.clone()
```

位置：`vllm/v1/engine/input_processor.py` 中的 `InputProcessor.process_inputs()`。

所以 EngineCoreRequest 中只会有一个参数分支非空：

```text
sampling_params != None, pooling_params == None
或
sampling_params == None, pooling_params != None
```

---

## 14. 第十步：整理多模态 mm_features

如果 decoder 输入是 multimodal：

```python
if decoder_input["type"] == "multimodal":
    decoder_mm_inputs = decoder_input["mm_kwargs"]
    decoder_mm_positions = decoder_input["mm_placeholders"]
    decoder_mm_hashes = decoder_input["mm_hashes"]
    skip_mm_cache = bool(decoder_input.get("skip_mm_cache", False))
    metadata_only = decoder_input.get("mm_metadata_only", {})
```

位置：`vllm/v1/engine/input_processor.py` 中的 `InputProcessor.process_inputs()`。

### 14.1 校验 mm_hashes

先确保所有 hash leaf 都是字符串：

```python
if not all(
    isinstance(leaf, str) for leaf in json_iter_leaves(decoder_mm_hashes)
):
    raise ValueError(...)
```

这说明多模态 cache / identifier 依赖稳定的字符串 hash。

### 14.2 按输入序列位置排序多模态项

然后按多模态 placeholder 在输入序列中的位置排序：

```python
sorted_mm_idxs = argsort_mm_positions(decoder_mm_positions)
```

注释说明：

```python
# Merge and flatten multimodal placeholders, hashes and inputs
# from dictionaries to lists, and sort them by each item's position
# in the input sequence.
```

也就是说，多模态输入原本可能按 modality 分组：

```text
image: [...]
audio: [...]
video: [...]
```

但 EngineCoreRequest 需要的是按序列位置展开后的 `mm_features` 列表。

### 14.3 构造 MultiModalFeatureSpec

每个多模态 item 会变成一个 `MultiModalFeatureSpec`：

```python
mm_features.append(
    MultiModalFeatureSpec(
        data=mm_item,
        modality=modality,
        identifier=self._get_mm_identifier(
            base_mm_hash,
            lora_request,
        ),
        mm_position=decoder_mm_positions[modality][idx],
        mm_hash=base_mm_hash,
        skip_mm_cache=item_skip_mm_cache or is_metadata_only,
        is_metadata_only=is_metadata_only,
    )
)
```

位置：`vllm/v1/engine/input_processor.py` 中的 `InputProcessor.process_inputs()`。

字段含义可以理解为：

| 字段 | 含义 |
|---|---|
| `data` | 多模态实际数据或预处理结果 |
| `modality` | image / audio / video 等模态名 |
| `identifier` | 用于多模态缓存识别的 id |
| `mm_position` | 多模态 placeholder 在 token 序列中的位置 |
| `mm_hash` | 原始多模态 hash |
| `skip_mm_cache` | 本次是否跳过 mm cache |
| `is_metadata_only` | 是否只有元数据、没有 embedding |

### 14.4 LoRA 会影响多模态 identifier

`identifier` 来自：

```python
self._get_mm_identifier(base_mm_hash, lora_request)
```

如果启用了 `enable_tower_connector_lora`，多模态 embedding 会随 LoRA 改变，所以 identifier 要带上 adapter 的 name + path 哈希：

```python
if (
    lora_request is None
    or self.lora_config is None
    or not self.lora_config.enable_tower_connector_lora
):
    return mm_hash
adapter_hash = hash_factors(
    {"lora_name": lora_request.lora_name, "lora_path": lora_request.lora_path}
)
return f"{adapter_hash}:{mm_hash}"
```

位置：`vllm/v1/engine/input_processor.py` 中的 `InputProcessor._get_mm_identifier()`。

含义是：

```text
同一个图片 / 多模态输入，在不同 LoRA 下可能产生不同 embedding；
因此 cache key 不能只看 mm_hash，还要区分 LoRA adapter。
```

---

## 15. 最后一步：构造 EngineCoreRequest

`process_inputs()` 最后返回：

```python
return EngineCoreRequest(
    request_id=request_id,
    prompt_token_ids=prompt_token_ids,
    prompt_embeds=prompt_embeds,
    prompt_is_token_ids=prompt_is_token_ids,
    mm_features=mm_features,
    sampling_params=sampling_params,
    pooling_params=pooling_params,
    arrival_time=arrival_time,
    lora_request=lora_request,
    cache_salt=decoder_input.get("cache_salt"),
    priority=priority,
    data_parallel_rank=data_parallel_rank,
    trace_headers=trace_headers,
    resumable=resumable,
    session_id=session_id,
    kv_hints=kv_hints,
)
```

位置：`vllm/v1/engine/input_processor.py` 中的 `InputProcessor.process_inputs()`。

这就是 `InputProcessor` 的核心产物。

它不会创建 Scheduler 内部的 `Request`。

它只创建跨 Engine / EngineCore 边界的：

```text
EngineCoreRequest
```

---

## 16. EngineCoreRequest 包含什么

`EngineCoreRequest` 定义在：

```python
class EngineCoreRequest(msgspec.Struct, array_like=True, omit_defaults=True, gc=False):
```

位置：`vllm/v1/engine/__init__.py` 中的 `EngineCoreRequest`。

主要字段包括：

```python
request_id: str
prompt_token_ids: np.ndarray | None
mm_features: list[MultiModalFeatureSpec] | None
sampling_params: SamplingParams | None
pooling_params: PoolingParams | None
arrival_time: float
lora_request: LoRARequest | None
cache_salt: str | None
data_parallel_rank: int | None
prompt_embeds: torch.Tensor | None = None
prompt_is_token_ids: list[bool] | None = None
client_index: int = 0
current_wave: int = 0
priority: int = 0
trace_headers: Mapping[str, str] | None = None
resumable: bool = False
external_req_id: str | None = None
reasoning_ended: bool | None = None
reasoning_parser_kwargs: dict[str, Any] | None = None
abort_immediately: bool = False
session_id: str | None = None
kv_hints: KvHintsEnvelope | None = None
block_hashes: list[bytes] | None = None
```

可以分成几类：

```text
输入内容：
  prompt_token_ids / prompt_embeds / prompt_is_token_ids / mm_features

请求参数：
  sampling_params / pooling_params

请求元信息：
  request_id / external_req_id / arrival_time / priority / trace_headers / session_id

并行和分布式：
  data_parallel_rank / current_wave / client_index / kv_hints

扩展能力：
  lora_request / cache_salt / resumable / block_hashes
  reasoning_* / abort_immediately
```

其中 `prompt_token_ids` 在类型上允许 ndarray：多进程前端发送时会把它打包成 int32 ndarray，长 prompt 时走带外传输；同进程 client 直接传 list。

---

## 17. assign_request_id：把外部 id 转成内部 id

`InputProcessor` 还有一个重要静态方法：

```python
@staticmethod
def assign_request_id(request: EngineCoreRequest):
```

位置：`vllm/v1/engine/input_processor.py` 中的 `InputProcessor.assign_request_id()`。

注释说明：

```python
"""Replace the externally supplied request ID with an internal request ID
that adds 8 random characters in order to ensure uniqueness.
"""
```

逻辑是：

```python
if request.external_req_id is not None:
    raise ValueError(...)
request.external_req_id = request.request_id
if envs.VLLM_DISABLE_REQUEST_ID_RANDOMIZATION:
    logger.warning_once(...)
else:
    request.request_id = f"{request.external_req_id}-{random_uuid():.8}"
```

所以外部 id 和内部 id 的关系是：

```text
调用方传入：
  request_id = 用户 id

assign_request_id() 后：
  external_req_id = 用户 id
  request_id = 用户 id + 随机后缀
```

这样做的原因是：

```text
内部 Scheduler / EngineCore 需要唯一 request_id；
用户可能重复传入相同 id；
OutputProcessor 和 abort 仍然需要保留用户可见的 external_req_id。
```

注意：

```text
process_inputs() 本身不会自动调用 assign_request_id()；
LLMEngine / AsyncLLM 在 process_inputs() 后调用它。
```

同步路径位置：`vllm/v1/engine/llm_engine.py` 中的 `LLMEngine.add_request()`。

异步路径位置：`vllm/v1/engine/async_llm.py` 中的 `AsyncLLM.add_request()`。

---

## 18. InputProcessor 和 LLMEngine.add_request() 的关系

同步 `LLMEngine.add_request()` 中，如果用户传入的不是 `EngineCoreRequest`，会调用：

```python
request = self.input_processor.process_inputs(
    request_id,
    prompt,
    params,
    supported_tasks=self.get_supported_tasks(),
    arrival_time=arrival_time,
    lora_request=lora_request,
    tokenization_kwargs=tokenization_kwargs,
    trace_headers=trace_headers,
    priority=priority,
    session_id=session_id,
    kv_hints=kv_hints,
)
prompt_text, _, _ = extract_prompt_components(self.model_config, prompt)
```

位置：`vllm/v1/engine/llm_engine.py` 中的 `LLMEngine.add_request()`。

之后做 LoRA 登记和 id 随机化：

```python
if request.lora_request is not None:
    self._register_lora(request.lora_request)
self.input_processor.assign_request_id(request)
```

位置：`vllm/v1/engine/llm_engine.py` 中的 `LLMEngine.add_request()`。

然后按 `n` 分叉：

```python
if n == 1:
    self.output_processor.add_request(request, prompt_text, None, 0)
    self.engine_core.add_request(request)
    return req_id

parent_req = ParentRequest(request)
for idx in range(n):
    request_id, child_params = parent_req.get_child_info(idx)
    child_request = request if idx == n - 1 else copy(request)
    child_request.request_id = request_id
    child_request.sampling_params = child_params

    self.output_processor.add_request(child_request, prompt_text, parent_req, idx)
    self.engine_core.add_request(child_request)
```

位置：`vllm/v1/engine/llm_engine.py` 中的 `LLMEngine.add_request()`。

同步请求入口主线是：

```text
LLMEngine.add_request()
  → InputProcessor.process_inputs()
  → EngineCoreRequest
  → InputProcessor.assign_request_id()
  → n == 1: OutputProcessor.add_request() + EngineCoreClient.add_request()
  → n > 1:  ParentRequest 拆分 child，再逐个注册并送入 EngineCore
```

这说明：

```text
InputProcessor 只负责输入转换；
请求真正进入 EngineCore 是 EngineCoreClient.add_request() 完成的；
n > 1 的拆分发生在 InputProcessor 之后、外层 Engine 中。
```

---

## 19. InputProcessor 和 AsyncLLM.add_request() 的关系

异步普通请求中，逻辑也类似。已经渲染好的 `EngineInput`（dict 且带 `type`）直接调用 `process_inputs()`；raw prompt 则走 `process_inputs_async()`，避免 tokenization / 多模态处理阻塞事件循环：

```python
if isinstance(prompt, dict) and "type" in prompt:
    request = self.input_processor.process_inputs(
        request_id,
        prompt,
        params,
        supported_tasks=await self.get_supported_tasks(),
        ...
    )
else:
    request = await self.input_processor.process_inputs_async(
        request_id,
        prompt,
        params,
        supported_tasks=await self.get_supported_tasks(),
        ...
    )
prompt_text, _, _ = extract_prompt_components(self.model_config, prompt)
```

位置：`vllm/v1/engine/async_llm.py` 中的 `AsyncLLM.add_request()`。

异步路径额外可能设置 reasoning 字段：

```python
if reasoning_ended is not None:
    request.reasoning_ended = reasoning_ended
if reasoning_parser_kwargs is not None:
    request.reasoning_parser_kwargs = reasoning_parser_kwargs
```

然后同样调用：

```python
self.input_processor.assign_request_id(request)
```

接着创建该请求专属的输出收集器：

```python
queue = RequestOutputCollector(params.output_kind, request.request_id)
```

最后由 `_add_request()` 注册输出状态并异步送入 EngineCore：

```python
self.output_processor.add_request(request, prompt, parent_req, index, queue)
await self.engine_core.add_request_async(request)
```

位置：`vllm/v1/engine/async_llm.py` 中的 `AsyncLLM._add_request()`。

`n > 1` 时和同步路径一样用 `ParentRequest` 拆分 child request，并让所有 child 共享同一个 `queue`。

所以同步和异步普通请求的输入处理一致：

```text
都先走 InputProcessor.process_inputs()（或异步包装）；
都得到 EngineCoreRequest；
都由外层 Engine 调 assign_request_id()；
差异在后续 output collector 和 EngineCoreClient 调用方式。
```

---

## 20. streaming input 中 InputProcessor 如何使用

异步 streaming input 是一个特殊路径。

入口在 `AsyncLLM.add_request()`：

```python
if isinstance(prompt, AsyncGenerator):
    ...
    return await self._add_streaming_input_request(...)
```

位置：`vllm/v1/engine/async_llm.py` 中的 `AsyncLLM.add_request()`。

### 20.1 用 dummy token 创建校验 request / finished signal

`_add_streaming_input_request()` 先用 dummy token `[0]` 创建一个 request 做校验；这个 same request 在输入流关闭后作为 finished signal 发送：

```python
final_req = self.input_processor.process_inputs(
    request_id=request_id,
    prompt=TokensPrompt(prompt_token_ids=[0]),
    params=sampling_params,
    **inputs,
)
self.input_processor.assign_request_id(final_req)
internal_req_id = final_req.request_id
```

位置：`vllm/v1/engine/async_llm.py` 中的 `AsyncLLM._add_streaming_input_request()`。

这一步得到一个内部 request id，用于整个 streaming session；后续 chunk 使用 `request_id=internal_req_id`，流结束时发送的 `final_req` 也保留同一个 internal request id。

同时会创建 `StreamingInputOutputCollector`，它在 chunk 边界内不合并输出：

```python
queue = StreamingInputOutputCollector(
    sampling_params.output_kind, internal_req_id
)
```

### 20.2 每个 input chunk 都重新 process_inputs

每收到一个 chunk：

```python
req = self.input_processor.process_inputs(
    request_id=internal_req_id,
    prompt=input_chunk.prompt,
    params=sp,
    resumable=True,
    **inputs,
)
req.external_req_id = request_id
```

位置：`vllm/v1/engine/async_llm.py` 中的 `handle_inputs()`。

关键点：

```text
每个 chunk 都会经过 InputProcessor.process_inputs()；
request_id 使用同一个 internal_req_id；
resumable=True；
external_req_id 手动设置成用户原始 request_id。
```

如果 chunk 使用 prompt embeds，会报错：

```python
if req.prompt_embeds is not None:
    raise VLLMValidationError(
        "prompt_embeds not supported for streaming inputs"
    )
```

### 20.3 输入流结束时发送 finished signal

输入流结束时，如果 session 仍然存在，会发送这个 non-resumable `final_req`：

```python
if self.output_processor.has_request(internal_req_id):
    await self._add_request(final_req, None, None, 0, queue)
```

位置：`vllm/v1/engine/async_llm.py` 中的 `handle_inputs()`。

如果一个 chunk 都没发过，则直接向 queue 放入 `STREAM_FINISHED`，让 `generate()` 循环结束。

`Scheduler.add_request()` 发现同 request id 已存在且 `StreamingUpdate.from_request(final_req)` 为 `None`，于是将 streaming-input session 标记结束，而不是把它当成新的真实 prompt chunk。

所以 streaming input 的主线是：

```text
AsyncGenerator input
  → final_req = process_inputs(dummy token [0])
  → assign_request_id(final_req)
  → internal_req_id
  → 每个 chunk:
       process_inputs(request_id=internal_req_id, resumable=True)
       req.external_req_id = 用户 request_id
       EngineCoreClient.add_request_async(req)
  → 输入结束:
       发送保留同一个 internal_req_id 的 non-resumable final_req
       Scheduler 将 streaming-input session 标记结束
```

---

## 21. InputProcessor 和 EngineCore.preprocess_add_request() 的边界

`InputProcessor` 的输出是 `EngineCoreRequest`。

真正转换成 Scheduler 内部 `Request` 的地方是 EngineCore：

```python
req = Request.from_engine_core_request(
    request, self.request_block_hasher, frontend_hashes
)
```

位置：`vllm/v1/engine/core.py` 中的 `EngineCore.preprocess_add_request()`。

`preprocess_add_request()` 在转换前还会做几件事：

```text
mm_receiver_cache.get_and_update_features() 处理多模态特征；
LoRA 的 prompt logprobs 校验；
watermark enforce；
aux output 的 object 请求准备；
前端传入的 block hashes 处理。
```

`Request.from_engine_core_request()` 会把 `EngineCoreRequest` 字段复制进内部 `Request`：

```python
return cls(
    request_id=request.request_id,
    client_index=request.client_index,
    prompt_token_ids=request.prompt_token_ids,
    prompt_embeds=request.prompt_embeds,
    prompt_is_token_ids=request.prompt_is_token_ids,
    mm_features=request.mm_features,
    sampling_params=request.sampling_params,
    pooling_params=request.pooling_params,
    arrival_time=request.arrival_time,
    lora_request=request.lora_request,
    cache_salt=request.cache_salt,
    priority=request.priority,
    trace_headers=request.trace_headers,
    block_hasher=block_hasher,
    resumable=request.resumable,
    reasoning_ended=request.reasoning_ended,
    reasoning_parser_kwargs=request.reasoning_parser_kwargs,
    abort_immediately=request.abort_immediately,
    block_hashes=block_hashes,
)
```

位置：`vllm/v1/request.py` 中的 `Request.from_engine_core_request()`。

注意：内部 `Request` 会再初始化很多调度状态，例如：

```text
Request.status
structured_output_request
kv_transfer_params
num_prompt_tokens
output_token_ids
num_output_placeholders
spec_token_ids
num_computed_tokens
block_hashes
skip_reading_prefix_cache
streaming_queue
abort_immediately
```

相关位置：`vllm/v1/request.py` 中的 `Request.__init__()`。

所以边界很清楚：

```text
InputProcessor：
  外部输入 → EngineCoreRequest

EngineCore.preprocess_add_request：
  EngineCoreRequest → Request

Scheduler：
  Request → waiting / running 队列与 deferred_waiting 集合组成的状态机
```

---

## 22. Structured output 在 InputProcessor 中做了什么

`InputProcessor` 本身不编译 grammar，也不推进 grammar。

它只在 `SamplingParams.verify()` 时参与 structured output 参数校验：

```python
params.verify(
    self.model_config,
    self.speculative_config,
    self.structured_outputs_config,
    self.tokenizer,
)
```

位置：`vllm/v1/engine/input_processor.py` 中的 `InputProcessor._validate_params()`。

真正的 structured output request 创建发生在内部 `Request` 初始化：

```python
self.structured_output_request = StructuredOutputRequest.from_sampling_params(
    sampling_params
)
```

如果有 structured output request，会设置初始状态：

```python
if self.structured_output_request is not None:
    self.status = RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
```

位置：`vllm/v1/request.py` 中的 `Request.__init__()`。

grammar 初始化发生在 EngineCore：

```python
if req.use_structured_output:
    self.structured_output_manager.grammar_init(req)
```

位置：`vllm/v1/engine/core.py` 中的 `EngineCore.preprocess_add_request()`。

因此：

```text
InputProcessor 只校验 structured output 参数；
Request 初始化创建 structured_output_request；
EngineCore 初始化 grammar；
EngineCore 在 preprocess_add_request 中调用 grammar_init；
Scheduler 在 grammar 编译完成前跳过该请求（进入 deferred_waiting），下一轮再尝试调度。
```

---

## 23. prompt_embeds / mixed-mode 输入的处理边界

`InputProcessor` 支持 decoder 输入是 embeds：

```python
prompt_embeds = decoder_input["prompt_embeds"]
prompt_token_ids = decoder_input.get("prompt_token_ids")
prompt_is_token_ids = decoder_input.get("is_token_ids")
```

这些字段进入 `EngineCoreRequest` 后，会继续传入内部 `Request`：

```python
prompt_embeds=request.prompt_embeds,
prompt_is_token_ids=request.prompt_is_token_ids,
```

内部 `EngineCoreRequest` / `Request` 注释说明 `prompt_is_token_ids` 用于 mixed-mode：

```python
# Per-position mask for mixed-mode inputs (e.g chat completion with
# prompt_embeds content parts). `True` means the position is a real
# token ID; `False` means the position uses a pre-computed entry from
# `prompt_embeds`. `None` for pure-tokens and pure-embeds requests.
```

位置：`vllm/v1/engine/__init__.py` 中的 `EngineCoreRequest.prompt_is_token_ids`。

所以 InputProcessor 的职责是：

```text
识别输入是 token ids、embeds，还是 mixed-mode；
把相关字段放入 EngineCoreRequest；
不负责后续 block hash / KV cache / model runner 如何使用 embeds。
```

---

## 24. 多模态 cache 注入：inject_into_mm_cache()

除了 `process_inputs()`，InputProcessor 还有一个多模态 cache 辅助方法：

```python
def inject_into_mm_cache(
    self,
    mm_hashes: dict[str, list[str]],
    mm_kwargs: dict[str, list],
) -> None:
```

位置：`vllm/v1/engine/input_processor.py` 中的 `InputProcessor.inject_into_mm_cache()`。

注释说明它用于：

```text
当 mm_kwargs 已经被外部 HF processor 处理过时，
把这些预处理结果注入 renderer 的 mm_processor_cache，
避免后续相同图片 / 多模态输入重复处理，
并保证 cache hit rate 指标准确。
```

核心逻辑是：

```python
cache = self.renderer.mm_processor_cache
if cache is None:
    return
...
items[i], _ = cache.get_and_update_item(
    (items[i], []),
    mm_hash,
)
...
self.renderer.update_mm_cache_stats()
```

这不是普通请求的主路径，但说明 `InputProcessor` 也承担了外层多模态输入缓存的一部分维护工作。

---

## 25. InputProcessor 不负责什么

`InputProcessor` 只负责输入侧规范化，不负责以下事情。

### 25.1 不负责输出 detokenize

输出 token 转文本发生在 `OutputProcessor`：

```text
EngineCoreOutput.new_token_ids
  → OutputProcessor.process_outputs()
  → IncrementalDetokenizer.update()
  → RequestOutput.text
```

`InputProcessor` 只负责输入，不处理输出。

### 25.2 不负责 Scheduler 调度

它不会维护：

```text
waiting
kv_holding_waiting
async_kv_waiting
deferred_waiting
token_budget
KV block allocation
preemption
```

这些属于 Scheduler。

### 25.3 不负责 Worker forward

它不会调用模型，也不会调用 `model_executor.execute_model()`。

模型执行发生在：

```text
EngineCore.step()
  → model_executor.execute_model()
  → Worker / ModelRunner
```

### 25.4 不负责 EngineCoreRequest → Request

这个转换发生在：

```text
EngineCore.preprocess_add_request()
  → Request.from_engine_core_request()
```

不是 `InputProcessor`。

### 25.5 不负责 prefix cache / block hash 查询

`InputProcessor` 会把 `cache_salt` 放进 `EngineCoreRequest`，但不会计算 prefix cache 命中。

block hashes 和 prefix cache 相关逻辑发生在内部 `Request` / Scheduler：

```text
Request.update_block_hashes()
Scheduler waiting 调度阶段查询 prefix cache / external KV cache
```

### 25.6 不负责 structured output grammar 编译和推进

它只参与参数校验。

真正 grammar 初始化和推进发生在：

```text
EngineCore.structured_output_manager.grammar_init()
Scheduler.get_grammar_bitmask()
Scheduler.update_from_output() 中 grammar.accept_tokens()
```

---

## 26. 输入对象转换完整流程图

```text
用户请求
  │
  ├─ request_id
  ├─ prompt: PromptType | EngineInput
  ├─ params: SamplingParams | PoolingParams
  ├─ lora_request
  ├─ trace_headers
  ├─ priority
  ├─ data_parallel_rank
  ├─ session_id
  ├─ kv_hints
  └─ resumable

InputProcessor.process_inputs()
  │
  ├─ _validate_params()
  │    ├─ SamplingParams.verify()
  │    └─ PoolingParams.verify()
  │
  ├─ _validate_lora()
  │
  ├─ validate data_parallel_rank
  │
  ├─ prompt already EngineInput ?
  │    ├─ yes: engine_input = prompt
  │    └─ no: parse_model_prompt() + renderer.render_cmpl()
  │
  ├─ split_enc_dec_input()
  │    ├─ encoder_input
  │    └─ decoder_input
  │
  ├─ current_platform.validate_request()
  │
  ├─ _validate_model_inputs()
  │    ├─ prompt length
  │    ├─ multimodal encoder cache size
  │    └─ token id validation (renderer)
  │
  ├─ extract decoder prompt
  │    ├─ prompt_token_ids
  │    ├─ prompt_embeds
  │    └─ prompt_is_token_ids
  │
  ├─ clone params
  │    ├─ SamplingParams: watermarking / prompt checks / max_tokens /
  │    │                  generation_config / tokenizer / trace replay
  │    └─ PoolingParams: clone
  │
  ├─ multimodal ?
  │    └─ build mm_features sorted by position
  │
  └─ EngineCoreRequest
```

---

## 27. EngineCoreRequest 后续流向图

`InputProcessor` 结束后，请求并没有进入 Scheduler。

后续主线是：

```text
EngineCoreRequest
  │
  ├─ LLMEngine / AsyncLLM
  │    ├─ InputProcessor.assign_request_id()
  │    ├─ OutputProcessor.add_request()
  │    └─ EngineCoreClient.add_request()
  │
  ├─ EngineCoreClient
  │    ├─ InprocClient: 直接调用 EngineCore.preprocess_add_request()
  │    └─ MPClient: 序列化发送 ADD 消息
  │
  ├─ EngineCore.preprocess_add_request()
  │    ├─ mm_receiver_cache 处理
  │    ├─ Request.from_engine_core_request()
  │    └─ structured output grammar_init()
  │
  ├─ EngineCore.add_request()
  │
  └─ Scheduler.add_request()
       ├─ self.requests[request_id] = Request
       ├─ self.waiting
       └─ self.deferred_waiting
```

所以关键对象边界是：

```text
用户输入
  → EngineInput
  → EngineCoreRequest
  → Request
  → Scheduler 队列状态
```

---

## 28. 一个完整例子：普通文本 generation 请求

假设用户传入：

```text
request_id = "req-a"
prompt = "hello"
params = SamplingParams(max_tokens=None)
lora_request = None
```

流程是：

```text
1. _validate_params() 确认模型支持 generation；
2. SamplingParams.verify() 校验参数；
3. _validate_lora(None) 直接返回；
4. prompt 不是 EngineInput，parse_model_prompt() + renderer.render_cmpl()；
5. 得到 decoder_input["prompt_token_ids"]；
6. 校验 prompt length 和 token id 范围；
7. clone SamplingParams，写入 watermarking 结果；
8. 因为 max_tokens=None，补成 max_model_len - prompt_len；
9. 用 generation config 和 tokenizer 更新 SamplingParams；
10. 无多模态，mm_features=None；
11. 返回 EngineCoreRequest。
```

返回对象大致包含：

```text
EngineCoreRequest(
  request_id="req-a",
  prompt_token_ids=[...],
  prompt_embeds=None,
  mm_features=None,
  sampling_params=cloned_and_updated_params,
  pooling_params=None,
  arrival_time=...,
  priority=0,
)
```

随后外层 Engine 调用：

```text
assign_request_id()
  → external_req_id="req-a"
  → request_id="req-a-xxxxxxxx"
```

---

## 29. 一个完整例子：Pooling 请求

假设用户传入：

```text
params = PoolingParams(task=None)
```

`InputProcessor` 会：

```text
1. 检查模型是否支持 POOLING_TASKS；
2. 如果 task=None，按支持列表自动选择 token_embed / token_classify / plugin；
3. 检查 task 是否在 supported_pooling_tasks；
4. params.verify(model_config)；
5. clone PoolingParams；
6. 构造 EngineCoreRequest(pooling_params=cloned_params, sampling_params=None)。
```

后续内部 `Request` 初始化时：

```python
if pooling_params is not None:
    # Pooling models.
    self.max_tokens = 1
```

位置：`vllm/v1/request.py` 中的 `Request.__init__()`。

这说明 pooling 请求不是自回归生成 token，而是执行一次 pooling 相关输出。

---

## 30. 一个完整例子：多模态请求

假设 decoder input 是 multimodal，并包含两个图片 placeholder。

InputProcessor 会：

```text
1. 从 decoder_input 取 mm_kwargs / mm_placeholders / mm_hashes；
2. 校验所有 mm_hash leaf 都是字符串；
3. 用 argsort_mm_positions() 按输入序列位置排序；
4. 每个多模态 item 构造成 MultiModalFeatureSpec；
5. 如果 LoRA 会影响 tower connector，多模态 identifier 加上 adapter 哈希；
6. 把 mm_features 放入 EngineCoreRequest。
```

结果是：

```text
EngineCoreRequest.mm_features = [
  MultiModalFeatureSpec(... position 更靠前 ...),
  MultiModalFeatureSpec(... position 更靠后 ...),
]
```

后续 EngineCore / Scheduler / Worker 会基于这些 `mm_features` 处理 encoder input、encoder cache 和多模态 embedding。

---

## 31. 容易疑惑的点

### 31.1 InputProcessor 输出的是 Request 吗？

不是。

```text
InputProcessor 输出 EngineCoreRequest；
EngineCore.preprocess_add_request() 才把 EngineCoreRequest 转成内部 Request。
```

转换位置：`vllm/v1/request.py` 中的 `Request.from_engine_core_request()`。

### 31.2 InputProcessor 会不会直接进入 Scheduler？

不会。

主线是：

```text
InputProcessor.process_inputs()
  → EngineCoreRequest
  → EngineCoreClient.add_request()
  → EngineCore.preprocess_add_request()
  → Scheduler.add_request()
```

### 31.3 process_inputs() 会不会自动随机化 request_id？

不会。

`process_inputs()` 返回的 `EngineCoreRequest.request_id` 仍是传入的 request_id。

随机化发生在外层 Engine 调用：

```python
self.input_processor.assign_request_id(request)
```

位置：`vllm/v1/engine/llm_engine.py`、`vllm/v1/engine/async_llm.py` 中调用 `assign_request_id()` 的位置。

### 31.4 为什么要 clone SamplingParams / PoolingParams？

因为 `InputProcessor` 会补全或更新 params，例如：

```text
SamplingParams.max_tokens；
watermarking 解析结果；
generation_config 字段；
tokenizer 相关 EOS / stop 信息；
trace replay 参数；
PoolingParams.task 默认值。
```

SamplingParams 的后续补全会在 clone 上进行；PoolingParams 也会 clone 后进入 EngineCoreRequest。但要注意，PoolingParams.task 的默认值是在校验阶段、clone 之前填充的，因此这一步会修改原始 params。

### 31.5 InputProcessor 是否负责 stop string？

不负责输出侧 stop string 检查。

它只在 `SamplingParams.verify()` 和 tokenizer 更新阶段处理参数合法性。

真正根据生成文本检查 stop string 的地方是 `OutputProcessor` 的 detokenizer。

### 31.6 InputProcessor 是否处理 structured output grammar？

不直接处理 grammar 编译。

它只把 structured output 相关参数交给 `SamplingParams.verify()` 校验。

后续：

```text
Request.from_engine_core_request()
  → StructuredOutputRequest.from_sampling_params()
EngineCore.preprocess_add_request()
  → grammar_init()
Scheduler
  → 等 grammar ready 后再调度
```

### 31.7 EngineInput 和 raw prompt 有什么区别？

`EngineInput` 已经是 renderer 处理过的结构，包含 `type` 字段。

raw prompt 需要：

```text
parse_model_prompt()
Renderer.render_cmpl()
```

源码提示 raw prompt 直接传给 InputProcessor 的路径会被废弃，推荐使用：

```text
Renderer.render_cmpl()
Renderer.render_chat()
```

### 31.8 多模态 mm_features 的顺序重要吗？

重要。

InputProcessor 会用：

```python
argsort_mm_positions(decoder_mm_positions)
```

把多模态项按它们在输入序列中的位置排序，保证后续 encoder / decoder 对齐。

### 31.9 InputProcessor 校验 prompt 长度时看哪个上限？

decoder 输入看：

```text
model_config.max_model_len
```

encoder 输入看：

```text
mm_encoder_cache_size
```

对应代码：`vllm/v1/engine/input_processor.py` 中的 `InputProcessor._validate_prompt_len()`。

### 31.10 streaming input 为什么每个 chunk 都 process_inputs？

因为每个 chunk 也是一段新的输入，需要做相同的参数、prompt、多模态、平台和长度校验。

但它们共享同一个 internal request id：

```text
request_id=internal_req_id
resumable=True
```

这样 Scheduler 能把它识别为同一个 streaming session 的后续输入。

---

## 32. 从“回答问题”的角度总结

如果要问：

```text
InputProcessor 如何把用户输入转成 EngineCoreRequest？
```

可以回答：

```text
InputProcessor 是 LLMEngine / AsyncLLM 持有的输入预处理组件。
它先校验 SamplingParams / PoolingParams、LoRA 和 data_parallel_rank，
再把 raw prompt 或 EngineInput 统一成 engine_input，
通过 split_enc_dec_input() 拆分 encoder / decoder 输入，
校验 prompt 长度、token id 范围和多模态 encoder cache size，
然后提取 prompt_token_ids / prompt_embeds / prompt_is_token_ids，
clone 并补全 SamplingParams 或 PoolingParams，
最后把多模态输入整理成按序列位置排序的 mm_features，
构造 EngineCoreRequest 返回给外层 Engine。
```

核心公式是：

```text
process_inputs()
  = validate(params, lora, dp_rank)
  + normalize(prompt → EngineInput)
  + validate(model inputs)
  + clone/update params
  + collect mm_features
  + EngineCoreRequest
```

后续外层 Engine 会：

```text
InputProcessor.assign_request_id()
  → external_req_id / internal request_id
OutputProcessor.add_request()
  → 注册输出状态
EngineCoreClient.add_request()
  → 送入 EngineCore
```

---

## 33. 最关键流程图

```text
InputProcessor.process_inputs()

_validate_params(params, supported_tasks)
  ├─ SamplingParams:
  │    ├─ model supports generation?
  │    ├─ params.verify(model/spec/structured/tokenizer)
  │    ├─ prompt_logprob / logits processor / diffusion 检查
  │    └─ reasoning_config / trace replay 检查
  └─ PoolingParams:
       ├─ model supports pooling?
       ├─ fill default task
       └─ params.verify(model_config)

_validate_lora(lora_request)
  └─ LoRA request requires lora_config

validate data_parallel_rank

normalize prompt
  ├─ EngineInput: use directly
  └─ raw PromptType: parse_model_prompt() + renderer.render_cmpl()

split_enc_dec_input(engine_input)
  ├─ encoder_input
  └─ decoder_input

current_platform.validate_request(engine_input, params)

_validate_model_inputs()
  ├─ prompt length
  ├─ multimodal encoder cache size / total embeds
  └─ token id validation (renderer)

extract decoder prompt
  ├─ prompt_token_ids
  ├─ prompt_embeds
  └─ prompt_is_token_ids

clone/update params
  ├─ SamplingParams.clone()
  │    ├─ apply_watermarking()
  │    ├─ prompt 相关参数校验
  │    ├─ fill max_tokens
  │    ├─ update_from_generation_config()
  │    ├─ update_from_tokenizer()
  │    └─ _normalize_trace_replay_params()
  └─ PoolingParams.clone()

multimodal input
  ├─ validate mm_hashes
  ├─ argsort_mm_positions()
  └─ MultiModalFeatureSpec(...)

return EngineCoreRequest(...)
```

```text
外层后续：

EngineCoreRequest
  → assign_request_id()
  → OutputProcessor.add_request()
  → EngineCoreClient.add_request()
  → EngineCore.preprocess_add_request()
  → Request.from_engine_core_request()
  → Scheduler.add_request()
```

---

## 34. 和其它文档的关系

`02_llm_engine_sync.md` 解释的是：

```text
同步 LLMEngine 如何作为外层 Engine 连接 InputProcessor、EngineCoreClient 和 OutputProcessor。
```

本篇聚焦其中的输入侧：

```text
InputProcessor.process_inputs()
```

`engine_core/02_request_entry.md` 解释的是：

```text
EngineCoreRequest 如何进入 EngineCore，再变成 Scheduler 内部 Request。
```

本篇解释的是它前一段：

```text
用户输入如何先变成 EngineCoreRequest。
```

`scheduler/01_request_states.md` 解释的是：

```text
Request 进入 Scheduler 后如何处在 waiting / kv_holding_waiting / async_kv_waiting / running 状态。
```

本篇强调：

```text
InputProcessor 不维护这些状态；
它只产生 EngineCoreRequest，状态机从 EngineCore 转成 Request 后才开始。
```
