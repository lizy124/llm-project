# 02. LoRARequest 如何从用户请求进入执行链路？

源码位置：

- `vllm/lora/request.py`
- `vllm/v1/engine/llm_engine.py`
- `vllm/v1/engine/async_llm.py`
- `vllm/v1/engine/input_processor.py`
- `vllm/v1/engine/__init__.py`
- `vllm/v1/engine/core.py`
- `vllm/v1/request.py`
- `vllm/v1/core/sched/scheduler.py`
- `vllm/v1/core/sched/output.py`
- `vllm/v1/worker/gpu/lora_utils.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/lora_model_runner_mixin.py`
- `vllm/lora/worker_manager.py`

本问题关注：用户请求携带的 `LoRARequest` 如何进入 `EngineCoreRequest`、Scheduler 侧 `Request`、`SchedulerOutput.NewRequestData`，最终如何被 Worker / ModelRunner 转成当前 batch 的 LoRA mapping，并驱动 LoRA manager 加载和激活 adapter。

---

## 1. 一句话回答

`LoRARequest` 是请求级的 adapter 选择信息。

它不会在 Engine / Scheduler 里执行 LoRA，也不等于 adapter 已经加载到 GPU；它只是一路跟随请求状态流转，直到 Worker 构造本轮 batch 时，被转换成：

```text
req_index -> lora_int_id
req_id -> LoRARequest
per-token LoRA mapping
```

然后 ModelRunner 在 forward 前调用 LoRA manager 激活本轮需要的 adapter。

主链路是：

```text
用户请求 / LLMEngine.add_request(lora_request=...)
  → InputProcessor._validate_lora()
  → EngineCoreRequest.lora_request
  → LLMEngine._register_lora()
  → EngineCore.preprocess_add_request()
  → Request.lora_request
  → Scheduler.schedule()
  → NewRequestData.lora_request
  → GPUModelRunner.add_requests()
  → LoraState.add_request()
  → LoraState.make_lora_inputs()
  → LoRAModelRunnerMixin._set_active_loras()
  → WorkerLoRAManager.set_active_adapters()
  → LoRA layer 按 mapping 执行
```

所以：

```text
Engine / Scheduler 负责携带 LoRARequest；
Worker / ModelRunner 负责把 LoRARequest 变成可执行的 adapter mapping；
LoRA manager 负责 adapter 的加载、缓存、激活和映射下发。
```

---

## 2. LoRARequest 是什么

`LoRARequest` 定义在：`vllm/lora/request.py` 的 `LoRARequest`

核心字段：

```python
class LoRARequest(msgspec.Struct, omit_defaults=True, array_like=True):
    lora_name: str
    lora_int_id: int
    lora_path: str = ""
    base_model_name: str | None = msgspec.field(default=None)
    load_inplace: bool = False
    is_3d_lora_weight: bool = False
```

字段含义：

| 字段 | 含义 |
|---|---|
| `lora_name` | adapter 的逻辑名称，参与 `__eq__` / `__hash__` |
| `lora_int_id` | adapter 的整数 ID，执行时写入 LoRA mapping，必须大于 0，也参与 `__eq__` / `__hash__` |
| `lora_path` | adapter checkpoint 路径，加载 adapter 时使用，不能为空 |
| `base_model_name` | 可选 base model 标识，主要是元数据 |
| `load_inplace` | True 时即使相同 ID 已存在，也强制重新加载并原地替换 |
| `is_3d_lora_weight` | MoE LoRA 权重格式标记；只有启用 enable_mixed_moe_lora_format 时才被读取 |

初始化校验：

```python
def __post_init__(self):
    if self.lora_int_id < 1:
        raise ValueError(f"id must be > 0, got {self.lora_int_id}")

    # Ensure lora_path is not empty
    assert self.lora_path, "lora_path cannot be empty"
```

定义：`vllm/lora/request.py` 的 `LoRARequest.__post_init__`

还有三个兼容属性：

```python
adapter_id -> lora_int_id
name       -> lora_name
path       -> lora_path
```

容易忽略的一点：

```text
LoRARequest 的相等性和 hash 按 (lora_name, lora_int_id) 判断，不按 lora_path 判断。
```

对应代码：

```python
def __eq__(self, value: object) -> bool:
    return (
        isinstance(value, self.__class__)
        and self.lora_name == value.lora_name
        and self.lora_int_id == value.lora_int_id
    )

def __hash__(self) -> int:
    return hash((self.lora_name, self.lora_int_id))
```

定义：`vllm/lora/request.py` 的 `LoRARequest.__eq__` / `__hash__`

注释给出的原因是：同名 adapter 在运行时被重新加载会拿到新的 `lora_int_id`，而旧 ID 的请求可能仍在运行，引擎需要同时保留两者。

这会影响 `set[LoRARequest]` 去重：只有同名且同 ID 的 LoRA 才会被视为同一个请求对象。

此外，`vllm/lora/request.py` 还定义了 `_TensorLoRARequest`，用于 worker 本地直接以 tensor 形式加载 adapter（内部集成接口，不经过 engine 请求或公开的 `add_lora` RPC）。

---

## 3. 用户请求入口

V1 入口在 `LLMEngine.add_request()`：`vllm/v1/engine/llm_engine.py` 的 `LLMEngine.add_request`

函数签名包含：

```python
def add_request(
    self,
    request_id: str,
    prompt: EngineCoreRequest | PromptType | EngineInput,
    params: SamplingParams | PoolingParams,
    arrival_time: float | None = None,
    lora_request: LoRARequest | None = None,
    tokenization_kwargs: dict[str, Any] | None = None,
    trace_headers: Mapping[str, str] | None = None,
    priority: int = 0,
    session_id: str | None = None,
    prompt_text: str | None = None,
    kv_hints: KvHintsEnvelope | None = None,
) -> str:
```

如果传进来的不是已经构造好的 `EngineCoreRequest`，会调用 `InputProcessor.process_inputs()`：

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
```

随后有两步关键动作：

```python
if request.lora_request is not None:
    self._register_lora(request.lora_request)
self.input_processor.assign_request_id(request)
```

`_register_lora()` 会拒绝“同一个 `lora_int_id` 被不同 adapter 复用”的情况：若该 ID 已记录为另一个 `(lora_name, lora_path)`，且 `load_inplace` 不为 True，则抛 `VLLMValidationError`。在线服务端自行分配 ID，因此只有离线调用方可能遇到冲突。

定义：`vllm/v1/engine/llm_engine.py` 的 `LLMEngine._register_lora`

这里有一个重要细节：

```text
用户传入的 request_id 会被 assign_request_id() 改成内部 request_id；
LoRARequest 不会被改写，仍挂在 EngineCoreRequest 上。
```

---

## 4. InputProcessor 如何处理 LoRARequest

`InputProcessor.process_inputs()` 定义在：`vllm/v1/engine/input_processor.py` 的 `InputProcessor.process_inputs`

开始时会校验 params 和 LoRA：

```python
self._validate_params(params, supported_tasks)
self._validate_lora(lora_request)
```

### 4.1 _validate_lora()

定义：`vllm/v1/engine/input_processor.py` 的 `InputProcessor._validate_lora`

```python
def _validate_lora(self, lora_request: LoRARequest | None) -> None:
    if lora_request is None:
        return

    # LoRA request passed in while LoRA is not enabled
    if not self.lora_config:
        raise VLLMValidationError(
            f"Got lora_request {lora_request} but LoRA is not enabled!"
        )

    if self.tokenizer is not None:
        logger.warning_once(...)
```

它只做两件事：

```text
1. 如果没传 lora_request，直接返回；
2. 如果传了 lora_request 但 engine 没启用 LoRA，报错。
```

另外，当配置了 tokenizer 时会提示：vLLM 已弃用“不同 LoRA 使用不同 tokenizer”的支持，默认使用 base model 的 tokenizer。

它不检查 adapter 文件是否存在，也不加载 adapter。adapter 的实际加载在 Worker 侧发生。

### 4.2 LoRA 对多模态 cache key 的影响

`InputProcessor` 还有一个和多模态相关的 LoRA 逻辑：

```python
def _get_mm_identifier(
    self,
    mm_hash: str,
    lora_request: LoRARequest | None,
) -> str:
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

定义：`vllm/v1/engine/input_processor.py` 的 `InputProcessor._get_mm_identifier`

原因是：

```text
enable_tower_connector_lora=True 时，多模态 encoder / connector 输出会受 LoRA 影响。
同一张图片在不同 LoRA 下可能产生不同 embedding，不能共享同一个 mm cache key。
```

注意 identifier 现在用 `lora_name + lora_path` 的 hash 因子，而不是只拼 `lora_name`。这样同名 adapter 指向不同路径时不会错误复用 encoder cache。

构造 `MultiModalFeatureSpec` 时会使用这个 identifier：

```python
identifier=self._get_mm_identifier(
    base_mm_hash,
    lora_request,
),
mm_hash=base_mm_hash,
```

这说明 LoRARequest 虽然主要是 adapter 选择信息，但在 multimodal + tower connector LoRA 场景，也会影响多模态 cache key。

### 4.3 构造 EngineCoreRequest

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

这里 LoRARequest 第一次进入 V1 engine core 的请求对象。

---

## 5. EngineCoreRequest 中的 lora_request

`EngineCoreRequest` 定义在：`vllm/v1/engine/__init__.py` 的 `EngineCoreRequest`

字段中包含：

```python
class EngineCoreRequest(msgspec.Struct, ...):
    request_id: str
    prompt_token_ids: np.ndarray | None
    mm_features: list[MultiModalFeatureSpec] | None
    sampling_params: SamplingParams | None
    pooling_params: PoolingParams | None
    arrival_time: float
    lora_request: LoRARequest | None
    cache_salt: str | None
    data_parallel_rank: int | None
    ...
```

`EngineCoreRequest` 是跨 Engine 前端和 EngineCore 的轻量请求载体。它保存的是请求已预处理后的信息，包括 token、multimodal features、sampling / pooling 参数、LoRARequest 等。

---

## 6. EngineCore 如何转成 Scheduler Request

EngineCore 里添加请求的位置有两步。

### 6.1 preprocess_add_request()

定义：`vllm/v1/engine/core.py` 的 `EngineCore.preprocess_add_request`

```python
def preprocess_add_request(self, request: EngineCoreRequest) -> tuple[Request, int]:
    ...
    if req.use_structured_output:
        self.structured_output_manager.grammar_init(req)
    return req, request.current_wave
```

这里把 `EngineCoreRequest` 转成 scheduler 使用的 `Request`。

同一步里还会用 `LoRAConfig.validate_prompt_logprobs()` 拒绝“启用 lm_head LoRA 时请求 prompt_logprobs”的组合。

### 6.2 Request.from_engine_core_request()

定义：`vllm/v1/request.py` 的 `Request.from_engine_core_request`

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
    session_id=request.session_id,
    kv_hints=request.kv_hints,
    reasoning_ended=request.reasoning_ended,
    reasoning_parser_kwargs=request.reasoning_parser_kwargs,
    abort_immediately=request.abort_immediately,
    block_hashes=block_hashes,
)
```

这一步是 LoRARequest 从 `EngineCoreRequest` 进入 Scheduler 侧 `Request` 的关键。

### 6.3 Request 保存 lora_request

`Request.__init__()` 中：

```python
self.lora_request = lora_request
```

定义：`vllm/v1/request.py` 的 `Request.__init__`

之后 Scheduler 看到的请求对象就带有：

```python
request.lora_request: LoRARequest | None
```

---

## 7. Scheduler 如何处理 LoRARequest

Scheduler 不执行 LoRA forward，也不加载 LoRA 权重。

它只在两个地方关心 LoRA：

```text
1. 调度约束：本轮 batch 中活跃 LoRA 数不能超过 max_loras；
2. 输出数据：首次调度请求时，把 request.lora_request 放进 NewRequestData。
```

### 7.1 记录 running 请求的 scheduled_loras

在调度 WAITING 请求之前，Scheduler 会收集所有 running 请求（包括本轮未被调度的）用到的 LoRA：

```python
scheduled_loras: set[int] = set()
if self.lora_config:
    scheduled_loras = set(
        req.lora_request.lora_int_id
        for req in self.running
        if req.lora_request and req.lora_request.lora_int_id > 0
    )
    assert len(scheduled_loras) <= self.lora_config.max_loras
```

定义：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler.schedule`

含义：

```text
已经在 running 集合中的请求可能随时加入后续 batch，
它们已经占用了若干 LoRA slot。
```

### 7.2 WAITING 请求会受 max_loras 限制

接纳 WAITING 请求时，如果满足以下条件就跳过该请求：

```python
if (
    self.lora_config
    and request.lora_request
    and (
        len(scheduled_loras) == self.lora_config.max_loras
        and request.lora_request.lora_int_id not in scheduled_loras
    )
):
    # Scheduling would exceed max_loras, skip.
    skip_request(request_queue)
    continue
```

也就是说：

```text
如果请求带 lora_request，且这个 lora_int_id 不在 scheduled_loras，
加入后会让活跃 LoRA 数超过 lora_config.max_loras，
则当前请求不能进入本轮 batch。
```

这一步的目的不是加载 adapter，而是避免 Worker 本轮要同时激活超过配置上限的 LoRA。

请求被调度后，`scheduled_loras.add(request.lora_request.lora_int_id)` 会把它计入本轮。

### 7.3 SchedulerOutput.NewRequestData 携带 lora_request

`NewRequestData` 定义在：`vllm/v1/core/sched/output.py` 的 `NewRequestData`

字段包含：

```python
@dataclass
class NewRequestData:
    req_id: str
    prompt_token_ids: list[int] | None
    mm_features: list[MultiModalFeatureSpec]
    sampling_params: SamplingParams | None
    pooling_params: PoolingParams | None
    block_ids: tuple[list[int], ...]
    num_computed_tokens: int
    lora_request: LoRARequest | None
    prefill_token_ids: list[int]
    prompt_embeds: torch.Tensor | None = None
    prompt_is_token_ids: list[bool] | None = None
    replay_start: int = 0
```

从 `Request` 构造时：

```python
lora_request=request.lora_request,
```

定义：`NewRequestData.from_request`

也就是说，只有 `scheduled_new_reqs` 里会携带完整的 `lora_request`。

已经在 Worker 缓存过的请求后续进入 `scheduled_cached_reqs`，不会每轮重复发送 `LoRARequest`；Worker 会用自己的 `LoraState` 保存它。

---

## 8. SchedulerOutput 到 Worker 的状态缓存

`SchedulerOutput` 进入 Worker / ModelRunner 后，`GPUModelRunner.add_requests()` 会处理 `scheduled_new_reqs`。

定义：`vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.add_requests`

核心代码：

```python
for new_req_data in scheduler_output.scheduled_new_reqs:
    req_id = new_req_data.req_id
    ...
    self.lora_state.add_request(req_id, req_index, new_req_data.lora_request)
```

`LoraState` 定义在：`vllm/v1/worker/gpu/lora_utils.py` 的 `LoraState`

字段包含：

```python
self.lora_ids = np.zeros(max_num_reqs, dtype=np.int32)
self.lora_ids.fill(NO_LORA_ID)
# req_id -> lora_request
self.lora_requests: dict[str, LoRARequest] = {}
```

请求结束时会调用 `GPUModelRunner._remove_request(req_id)`，其中执行 `self.lora_state.remove_request(req_id)`。

因此 Worker 侧有两层 LoRA 状态：

```text
LoraState.lora_requests[req_id]
  保存“这个请求绑定哪个 LoRARequest”。

LoraState.lora_ids[req_index]
  保存“当前 batch 第 req_index 行用哪个 LoRA id”。
```

---

## 9. LoraState 如何维护 LoRA 状态

`LoraState` 初始化时创建 LoRA 相关结构：

```python
self.lora_ids = np.zeros(max_num_reqs, dtype=np.int32)
self.lora_ids.fill(NO_LORA_ID)
self.lora_requests: dict[str, LoRARequest] = {}
```

三个语义分别是：

| 结构 | 含义 |
|---|---|
| `lora_ids[req_index]` | 当前 batch 中某一行请求使用的 LoRA id，0 表示无 LoRA |
| `lora_requests[req_id]` | 请求绑定的完整 `LoRARequest`，用于加载 adapter |
| `get_activate_loras(req_ids)` | 当前 batch 涉及的完整 LoRARequest 集合 |

### 9.1 add_request()

`LoraState.add_request()` 定义在：`vllm/v1/worker/gpu/lora_utils.py`

当请求加入当前执行 batch 时：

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

这一步把请求级对象压缩成 batch 级整数 mapping。

### 9.2 remove_request()

请求离开当前 batch 时，会清理请求级引用：

```python
def remove_request(self, req_id: str) -> None:
    self.lora_requests.pop(req_id, None)
```

注意：这只是从当前 batch 状态中移除 LoRA 引用，不一定意味着 adapter 权重立刻从 LoRA manager 中卸载。是否卸载取决于具体 LoRA manager 的缓存策略。

### 9.3 make_lora_inputs()

真正执行前，`LoraState` 会把每个 request 的 LoRA id 展开到 token 级：

```python
def make_lora_inputs(
    self,
    req_ids: list[str],
    idx_mapping: np.ndarray,
    num_scheduled_tokens: np.ndarray,
    num_logits: np.ndarray,
) -> tuple[tuple[int, ...], tuple[int, ...], set[LoRARequest]]:
    lora_ids = self.lora_ids[idx_mapping]
    # One lm_head id per logits row: 1 + num_drafts rows per request
    # under spec decode.
    prompt_lora_mapping = tuple(lora_ids.repeat(num_logits))
    token_lora_mapping = tuple(lora_ids.repeat(num_scheduled_tokens))
    active_lora_requests: set[LoRARequest] = self.get_activate_loras(req_ids)
    return prompt_lora_mapping, token_lora_mapping, active_lora_requests
```

返回值含义：

| 返回值 | 含义 |
|---|---|
| `prompt_lora_mapping` | 每个 logits / sampled token 使用哪个 LoRA id |
| `token_lora_mapping` | 每个 scheduled input token 使用哪个 LoRA id |
| `active_lora_requests` | 当前 batch 涉及的完整 LoRARequest 集合 |

`0` 表示这段 token 不使用 LoRA。

---

## 10. ModelRunner 何时激活 LoRA

`GPUModelRunner` 在准备输入时构造 `InputBatch`，然后设置当前 batch 的 LoRA。

相关代码：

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

`_set_active_loras()` 来自 `LoRAModelRunnerMixin`。

### 10.1 LoRAModelRunnerMixin._set_active_loras()

定义：`vllm/v1/worker/lora_model_runner_mixin.py` 的 `LoRAModelRunnerMixin._set_active_loras`

```python
def _set_active_loras(
    self,
    prompt_lora_mapping: tuple[int, ...],
    token_lora_mapping: tuple[int, ...],
    lora_requests: set[LoRARequest],
    mapping_type: LoRAMappingType = LoRAMappingType.LANGUAGE,
) -> None:
    self._ensure_lora_enabled()

    lora_mapping = LoRAMapping(
        token_lora_mapping,
        prompt_lora_mapping,
        is_prefill=True,
        type=mapping_type,
    )
    self.lora_manager.set_active_adapters(lora_requests, lora_mapping)
```

这里把 `LoraState` 的 numpy 映射包装成 `LoRAMapping`，交给 LoRA manager。

`mapping_type` 默认是：

```python
LoRAMappingType.LANGUAGE
```

表示语言模型主体的 LoRA mapping。

`is_prefill=True` 是为非 CUDA 平台固定使用 SGMV kernel；CUDA 上 prefill / decode 共用 kernel，该标志通常被忽略。

---

## 11. LoRA manager 如何加载和激活 adapter

ModelRunner 加载模型时，如果启用 LoRA，会把基础模型包装成支持 LoRA 的模型。

`LoRAModelRunnerMixin.load_lora_model()`：

```python
if not supports_lora(model):
    raise ValueError(f"{model.__class__.__name__} does not support LoRA yet.")

self.lora_manager = LRUCacheWorkerLoRAManager(
    vllm_config,
    device,
    model.embedding_modules,
)
return self.lora_manager.create_lora_manager(model, vllm_config)
```

定义：`vllm/v1/worker/lora_model_runner_mixin.py` 的 `LoRAModelRunnerMixin.load_lora_model`

`GPUModelRunner.load_model()` 中调用：

```python
if self.lora_config:
    self.model = self.load_lora_model(
        self.model, self.vllm_config, self.device
    )
```

### 11.1 set_active_adapters()

`WorkerLoRAManager.set_active_adapters()` 定义在：`vllm/lora/worker_manager.py`

```python
def set_active_adapters(self, requests: set[Any], mapping: Any | None) -> None:
    self._apply_adapters(requests)
    if mapping is not None:
        self._adapter_manager.set_adapter_mapping(mapping)
```

它分两步：

```text
1. _apply_adapters(requests)：确保当前 batch 需要的 adapter 已加载 / 激活；
2. set_adapter_mapping(mapping)：把 token 到 LoRA slot 的映射交给底层 LoRA layer。
```

### 11.2 LRUCacheWorkerLoRAManager._apply_adapters()

V1 ModelRunner 使用的是 `LRUCacheWorkerLoRAManager`。

```python
loras_map = {
    lora_request.lora_int_id: lora_request
    for lora_request in lora_requests
    if lora_request
}
if len(loras_map) > self._adapter_manager.lora_slots:
    raise RuntimeError(...)
for lora in loras_map.values():
    self.add_adapter(lora)
```

定义：`vllm/lora/worker_manager.py` 的 `LRUCacheWorkerLoRAManager._apply_adapters`

这里再次检查当前 batch 的活跃 LoRA 数不能超过 GPU LoRA slots。

### 11.3 add_adapter()

```python
with gpu_sync_allowed():
    if (
        lora_request.lora_int_id not in self.list_adapters()
        or lora_request.load_inplace
    ):
        lora = self._load_adapter(lora_request)
        self._adapter_manager.remove_adapter(lora.id)
        if len(self._adapter_manager) + 1 > self._adapter_manager.capacity:
            assert isinstance(self._adapter_manager, LRUCacheLoRAModelManager)
            self._adapter_manager.remove_oldest_adapter()
        loaded = self._adapter_manager.add_adapter(lora)
    else:
        loaded = (
            self._adapter_manager.get_adapter(lora_request.lora_int_id)
            is not None
        )
    self._adapter_manager.activate_adapter(lora_request.lora_int_id)
return loaded
```

定义：`vllm/lora/worker_manager.py` 的 `LRUCacheWorkerLoRAManager.add_adapter`

含义：

```text
- adapter 不在缓存中：从 lora_path 加载；
- load_inplace=True：即使已有同 ID adapter，也重新加载并替换；
- 超过 CPU / manager 容量：按 LRU 淘汰旧 adapter；
- 最后 activate_adapter(lora_int_id)。
```

### 11.4 _load_adapter()

加载权重位置：`vllm/lora/worker_manager.py` 的 `WorkerLoRAManager._load_adapter`

关键步骤：

```text
1. 解析 lora_path 的绝对路径；
2. PEFTHelper.from_local_dir() 读取 adapter 配置；
3. validate_legal() 校验 LoRA 配置是否合法；
4. LoRAModel.from_local_checkpoint() 加载权重；
5. 设置 is_3d_lora_weight 标记，并做 MoE 格式 / classification head 校验。
```

因此，`LoRARequest.lora_path` 真正被使用是在 Worker 侧加载 adapter 时，而不是 Engine / Scheduler 阶段。

---

## 12. 多模态 LoRA 的特殊路径

如果模型支持 tower / connector LoRA，encoder 侧也需要单独设置 LoRA mapping。

`GPUModelRunner.prepare_inputs()` 会在有 scheduled encoder inputs 时调用：

```python
scheduled_encoder_inputs = scheduler_output.scheduled_encoder_inputs
if self.supports_mm_inputs and self.lora_config is not None:
    set_active_mm_loras(
        model=self.model,
        lora_manager=self.lora_manager,
        encoder_cache=self.encoder_cache,
        req_id_to_index=self.req_states.req_id_to_index,
        lora_state=self.lora_state,
        scheduled_encoder_inputs=scheduled_encoder_inputs,
    )
```

`set_active_mm_loras()` 定义在：`vllm/v1/worker/gpu/mm/lora.py`

它先构造 tower mapping：

```python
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

如果模型还有 connector LoRA，会继续设置：

```python
connector_token_mapping = np.repeat(
    np.array(prompt_lora_mapping, dtype=np.int32),
    np.array(connector_token_counts, dtype=np.int32),
)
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

这条路径和语言模型主体的 LoRA mapping 不同：

```text
LANGUAGE mapping：用于主语言模型 token forward；
TOWER mapping：用于 multimodal encoder tower；
CONNECTOR mapping：用于 multimodal connector。
```

这也解释了前面 `InputProcessor._get_mm_identifier()` 为什么在 `enable_tower_connector_lora=True` 时把 LoRA 名称和路径加进 multimodal identifier。

---

## 13. add_lora / remove_lora 控制面和请求流的区别

`LLMEngine` 暴露了 LoRA 管理接口：

```python
def add_lora(self, lora_request: LoRARequest) -> bool:
    """Load a new LoRA adapter into the engine for future requests."""
    self._register_lora(lora_request)
    return self.engine_core.add_lora(lora_request)

def remove_lora(self, lora_id: int) -> bool:
    """Remove an already loaded LoRA adapter."""
    removed = self.engine_core.remove_lora(lora_id)
    if removed:
        self._lora_adapters.pop(lora_id, None)
    return removed
```

异步入口在 `vllm/v1/engine/async_llm.py` 的 `AsyncLLM.add_lora` / `remove_lora` / `list_loras` / `pin_lora`，它们分别转发到 `add_lora_async` / `remove_lora_async` / `list_loras_async` / `pin_lora_async`。

EngineCore 再转给 executor：

```python
def add_lora(self, lora_request: LoRARequest) -> bool:
    return self.model_executor.add_lora(lora_request)

def remove_lora(self, lora_id: int) -> bool:
    return self.model_executor.remove_lora(lora_id)

def list_loras(self) -> set[int]:
    return self.model_executor.list_loras()

def pin_lora(self, lora_id: int) -> bool:
    return self.model_executor.pin_lora(lora_id)
```

定义：`vllm/v1/engine/core.py` 的 `EngineCore.add_lora` 等方法

这条是控制面：

```text
显式加载 / 删除 / pin adapter。
```

请求里的 `lora_request` 是数据面：

```text
声明这个请求要使用哪个 adapter。
```

两者关系：

```text
- 请求可以携带 LoRARequest，Worker 在 set_active_adapters() 时按需加载；
- 也可以先通过 add_lora() 预加载 adapter，再让请求引用同一个 lora_int_id；
- remove_lora() / pin_lora() 影响 adapter manager 的缓存状态，不改变已经排队请求里的 LoRARequest 字段。
```

---

## 14. n > 1 时 LoRARequest 如何处理

`LLMEngine.add_request()` 支持 `SamplingParams.n > 1`。

当 `n == 1` 时，原请求直接进入 EngineCore：

```python
self.output_processor.add_request(request, prompt_text, None, 0)
self.engine_core.add_request(request)
```

当 `n > 1` 时，会 fan out 子请求：

```python
parent_req = ParentRequest(request)
for idx in range(n):
    request_id, child_params = parent_req.get_child_info(idx)
    child_request = request if idx == n - 1 else copy(request)
    child_request.request_id = request_id
    child_request.sampling_params = child_params
    ...
    self.engine_core.add_request(child_request)
```

这里 `copy(request)` 会保留 `lora_request` 引用，因此同一个用户请求 fan out 出来的多个 child request 会使用同一个 LoRARequest。

---

## 15. 一轮执行中 LoRA 的具体状态流

可以把 Worker 侧一轮执行简化为：

```python
# SchedulerOutput 进入 Worker
for new_req_data in scheduler_output.scheduled_new_reqs:
    ...
    self.lora_state.add_request(
        req_id, req_index, new_req_data.lora_request
    )

# 准备模型输入时
if self.lora_config:
    lora_inputs = self.lora_state.make_lora_inputs(
        input_batch.req_ids,
        input_batch.idx_mapping_np,
        input_batch.num_scheduled_tokens,
        np.diff(input_batch.cu_num_logits_np),
    )
    self._set_active_loras(*lora_inputs)

# forward 时 LoRA layer 根据 mapping 选择 adapter
model_forward(...)
```

这个过程说明：

```text
LoRARequest 在请求生命周期内是稳定的；
LoRA mapping 在每个 scheduler step / batch 中重新生成；
adapter 权重是否需要加载由当前 active_lora_requests 和 LoRA manager 缓存状态决定。
```

---

## 16. 容易混淆的点

### 16.1 LoRARequest 不等于 adapter 已加载

`LoRARequest` 只是描述：

```text
这个请求想使用哪个 adapter，以及 adapter 从哪里加载。
```

实际加载发生在：

```text
WorkerLoRAManager._load_adapter()
```

### 16.2 Scheduler 不执行 LoRA

Scheduler 最多做：

```text
- 限制本轮活跃 LoRA 数；
- 把 lora_request 放进 NewRequestData。
```

真正 LoRA 激活在 ModelRunner：

```text
GPUModelRunner.prepare_inputs()
  → LoraState.make_lora_inputs()
  → _set_active_loras()
  → lora_manager.set_active_adapters()
```

### 16.3 scheduled_cached_reqs 不重复带 LoRARequest

`LoRARequest` 只在新请求首次调度时随 `NewRequestData` 发给 Worker。

后续 step 里，Worker 从：

```text
LoraState.lora_requests[req_id]
```

读取缓存的 LoRARequest。

### 16.4 lora_int_id 是执行映射 ID

`LoraState.lora_ids`、`LoRAMapping`、底层 LoRA layer 都使用 `lora_int_id`。

因此：

```text
同一个 adapter 的 lora_int_id 必须全局稳定且唯一。
```

源码注释也说明：

```text
lora_int_id must be globally unique for a given adapter.
This is currently not enforced in vLLM.
```

`LLMEngine._register_lora()` 只在 engine 进程内拦截“同 ID 不同 adapter”的复用，并没有做全局唯一性强制。

### 16.5 lora_name 用于对象去重和多模态 cache key

`LoRARequest.__eq__` / `__hash__` 按 `(lora_name, lora_int_id)` 判断。

在 tower connector LoRA 场景，多模态 identifier 会用：

```text
hash_factors({"lora_name": ..., "lora_path": ...}) + ":" + mm_hash
```

所以 `lora_name` 不只是展示字段。

### 16.6 无 LoRA 请求使用 id 0

`LoraState.add_request()` 中，无 LoRA 请求设置：

```python
self.lora_ids[req_index] = NO_LORA_ID
```

这使同一个 batch 可以混合：

```text
LoRA 请求 + 非 LoRA 请求
```

底层 mapping 通过 0 区分无 LoRA token。

### 16.7 load_inplace 会强制替换同 ID adapter

如果：

```python
lora_request.load_inplace = True
```

`LRUCacheWorkerLoRAManager.add_adapter()` 会重新加载并替换已有同 ID adapter。

这适合 adapter 内容变了但希望复用同一个 `lora_int_id` 的场景。

---

## 17. 总结

`LoRARequest` 的请求链路可以分成三段：

```text
入口段：
  LLMEngine.add_request(lora_request=...)
    → InputProcessor._validate_lora()
    → LLMEngine._register_lora()
    → EngineCoreRequest.lora_request

调度段：
  EngineCore.preprocess_add_request()
    → Request.lora_request
    → Scheduler.schedule()
    → NewRequestData.lora_request

执行段：
  GPUModelRunner.add_requests()
    → LoraState.add_request()
    → LoraState.make_lora_inputs()
    → LoRAMapping
    → WorkerLoRAManager.set_active_adapters()
    → LoRA layer forward
```

最核心的理解是：

```text
LoRARequest 是请求级 adapter 绑定信息；
Scheduler 只把它作为请求属性携带和做 batch 约束；
Worker 才把它变成 token 级 LoRA mapping，并按需加载 / 激活 adapter。
```
