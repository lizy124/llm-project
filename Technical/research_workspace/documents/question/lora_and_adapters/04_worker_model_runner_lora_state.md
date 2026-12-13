# 04. Worker / ModelRunner 如何维护 active LoRA 状态？

源码位置：

- `vllm/v1/worker/gpu_worker.py`
- `vllm/v1/worker/worker_base.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/input_batch.py`
- `vllm/v1/worker/gpu/lora_utils.py`
- `vllm/v1/worker/gpu/mm/lora.py`
- `vllm/v1/worker/lora_model_runner_mixin.py`
- `vllm/lora/request.py`
- `vllm/lora/worker_manager.py`
- `vllm/lora/model_manager.py`
- `vllm/lora/layers/utils.py`
- `vllm/lora/punica_wrapper/`

本文关注：LoRA adapter 已经能被 Worker 侧 manager 加载后，每轮执行前，`Worker / GPUModelRunner / LoraState` 如何知道当前 batch 中每个 request 使用哪个 LoRA，如何把 request 级 `LoRARequest` 翻译成 batch/token 级 `LoRAMapping`，并最终把 active mapping 同步给 LoRA layer / punica wrapper。

它不展开 LoRA checkpoint 如何加载、layer 如何注入、kernel 如何计算 delta；这些分别放在 `03_lora_manager_and_cache.md`、`05_lora_layer_injection.md`、`06_batch_mixed_lora_execution.md`。

---

## 0. 梳理规划

本文按“先定状态边界，再走每轮执行链路，再拆关键数据结构，最后总结特殊场景”的顺序组织。

要回答的问题分成 9 组：

```text
1. active LoRA 状态处在 Worker / ModelRunner 的哪一层？
2. LoRARequest 如何进入 worker 侧 request state？
3. LoraState 保存哪些 LoRA 状态？
4. LoraState.lora_ids / lora_requests 分别是什么？
5. execute_model() 什么时候调用 _set_active_loras()？
6. make_lora_inputs() 如何生成 prompt_lora_mapping 和 token_lora_mapping？
7. LoRAModelRunnerMixin 如何把 mapping 交给 lora_manager？
8. WorkerLoRAManager / LoRAModelManager 如何更新 active adapters 和 punica metadata？
9. request 移除、spec decode、CUDA graph dispatch、multimodal tower LoRA 会怎样影响 LoRA 状态？
```

阅读顺序建议：

```text
lora_and_adapters_overview.md
  → 02_lora_request_and_engine_flow.md
  → 03_lora_manager_and_cache.md
  → 04_worker_model_runner_lora_state.md
  → 06_batch_mixed_lora_execution.md
  → 05_lora_layer_injection.md
```

如果只想抓主线，可以先看第 2、3、4、5、6 节。

---

## 1. 一句话回答

```text
Worker / ModelRunner 维护 active LoRA 状态的核心，是把“每个 request 使用哪个 LoRARequest”
转换成“本轮 flat token batch 中每个 token / 每个 logits 行使用哪个 LoRA id”。

具体做法是：
GPUModelRunner 在 add_requests() 中把 LoRARequest 存入 LoraState；
LoraState 用 lora_ids 记录每个 persistent req_index 的 LoRA id；
execute_model() 在本轮 token 布局确定后，调用 LoraState.make_lora_inputs()；
make_lora_inputs() 生成 prompt_lora_mapping、token_lora_mapping 和 active LoRARequest 集合；
LoRAModelRunnerMixin._set_active_loras() 把这些包装成 LoRAMapping；
WorkerLoRAManager 确保 adapter 已加载并把 mapping 写入 LoRAModelManager / punica wrapper。
```

压缩成一条链路是：

```text
NewRequestData.lora_request
  → LoraState.add_request(req_id, req_index, lora_request)
  → LoraState.lora_ids[req_index] / LoraState.lora_requests[req_id]
  → LoraState.make_lora_inputs(req_ids, idx_mapping, num_scheduled_tokens, num_logits)
  → LoRAMapping(index_mapping, prompt_mapping)
  → lora_manager.set_active_adapters(lora_requests, mapping)
  → LoRAModelManager.set_adapter_mapping(mapping)
  → punica_wrapper.update_metadata(...)
  → LoRA layer forward 使用当前 mapping
```

---

## 2. active LoRA 状态的边界

LoRA 在 Worker / ModelRunner 侧至少有三类状态，不能混在一起。

### 2.1 adapter 资源状态

这是 manager 管的状态：

```text
- 哪些 adapter 已注册；
- 哪些 adapter 已加载到 GPU slot；
- 哪些 adapter 被 pin；
- LoRA 权重在哪些 LoRA-wrapped layer 的 slot 上。
```

主要在：

- `vllm/lora/worker_manager.py`
- `vllm/lora/model_manager.py`

这部分是 `03_lora_manager_and_cache.md` 的重点。

### 2.2 request 级 LoRA 状态

这是每个请求自己的状态：

```text
LoraState.lora_ids[req_index]
LoraState.lora_requests[req_id]
```

它回答：

```text
这个 request 想用哪个 adapter？
```

### 2.3 batch / token 级 active mapping

这是本文重点。

它回答：

```text
本轮 forward 的 flat token batch 中，每个 token 应该使用哪个 LoRA id？
本轮需要输出 logits 的位置，又应该使用哪个 LoRA id？
```

相关对象是：

```text
LoraState.make_lora_inputs() 的返回值
LoRAMapping.index_mapping
LoRAMapping.prompt_mapping
```

一句话区分：

```text
LoRA manager 负责“有哪些 adapter 权重可用”；
LoraState 负责“这一轮哪些 token 使用哪些 adapter”。
```

---

## 3. ModelRunner 初始化 LoRA 能力

`GPUModelRunner` 继承了 `LoRAModelRunnerMixin`。

源码位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner`

```text
class GPUModelRunner(LoRAModelRunnerMixin):
```

初始化时保存配置：

源码位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.__init__`

```text
self.lora_config = vllm_config.lora_config
```

同时创建持久化的 `LoraState`，并在启用 LoRA 时计算 CUDA graph 的 LoRA capture case：

源码位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.__init__`

```text
self.lora_state = LoraState(max_num_reqs=self.max_num_reqs)
self.lora_capture_cases = [0]
if self.lora_config:
    self.lora_capture_cases = get_lora_capture_cases(
        self.lora_config, self.compilation_config
    )
```

`get_lora_capture_cases()` 定义在 `vllm/v1/worker/gpu/lora_utils.py`：

```text
- LoRA 关闭：返回 [0]；
- cudagraph_specialize_lora=True：返回 [0] 加上 get_captured_lora_counts() 的正数项；
- 否则：返回 [0, max_loras + 1]。
```

真正创建 LoRA manager 的位置在模型加载阶段。

源码位置：`vllm/v1/worker/gpu/model_runner.py` 中加载模型的代码块

```text
if self.lora_config:
    self.model = self.load_lora_model(
        self.model, self.vllm_config, self.device
    )
```

`load_lora_model()` 来自 `LoRAModelRunnerMixin`。

源码位置：`vllm/v1/worker/lora_model_runner_mixin.py` 中的 `load_lora_model`

它会：

```text
1. 检查模型是否 supports_lora；
2. 创建 LRUCacheWorkerLoRAManager；
3. 调用 manager.create_lora_manager(model, vllm_config)；
4. 返回被 LoRA manager 包装后的 model。
```

核心代码是：

```text
self.lora_manager = LRUCacheWorkerLoRAManager(
    vllm_config,
    device,
    model.embedding_modules,
)
return self.lora_manager.create_lora_manager(model, vllm_config)
```

这一步完成后，ModelRunner 才具备：

```text
add_lora / remove_lora / pin_lora / list_loras
_set_active_loras
maybe_setup_dummy_loras / maybe_select_dummy_loras
maybe_dummy_run_with_lora / maybe_remove_all_loras
```

如果没有启用 LoRA，调用这些控制接口会触发：

源码位置：`vllm/v1/worker/lora_model_runner_mixin.py` 中的 `_ensure_lora_enabled`

```text
RuntimeError("LoRA is not enabled. Use --enable-lora to enable LoRA.")
```

---

## 4. LoRARequest 如何进入 worker 侧 request state

`LoRARequest` 的核心字段是：

源码位置：`vllm/lora/request.py` 中的 `LoRARequest`

```text
lora_name: str
lora_int_id: int
lora_path: str
```

其中：

```text
lora_int_id 必须 > 0；
adapter_id 属性返回 lora_int_id。
```

Worker 侧首次接收新请求时，`SchedulerOutput.scheduled_new_reqs` 中的 `NewRequestData` 会携带 `lora_request`。

`GPUModelRunner.add_requests()` 先通过 `RequestState.add_request()` 分配 persistent slot，再把 LoRA 状态交给 `LoraState`。

源码位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.add_requests`

核心关系是：

```text
req_index = self.req_states.req_id_to_index[req_id]
...
self.lora_state.add_request(req_id, req_index, new_req_data.lora_request)
```

`LoraState.add_request()` 的定义在：

源码位置：`vllm/v1/worker/gpu/lora_utils.py` 中的 `LoraState.add_request`

```text
if lora_request is not None:
    self.lora_requests[req_id] = lora_request
    self.lora_ids[req_index] = lora_request.lora_int_id
else:
    self.lora_ids[req_index] = NO_LORA_ID
```

这说明：

```text
LoRARequest 首先是 request 级状态，而不是 token 级状态；
它按 req_id 存放在 lora_requests，按 persistent req_index 把 id 放进 lora_ids。
```

---

## 5. LoraState 维护哪些 LoRA 状态

`LoraState` 是 ModelRunner 侧持久化的 LoRA 状态，定义在 `vllm/v1/worker/gpu/lora_utils.py`。

初始化时创建两个结构：

```text
self.lora_ids = np.zeros(max_num_reqs, dtype=np.int32)
self.lora_ids.fill(NO_LORA_ID)
self.lora_requests: dict[str, LoRARequest] = {}
```

其中 `NO_LORA_ID = 0`。

它们各自的含义是：

### 5.1 `lora_ids`

```text
lora_ids[req_index] = lora_id
```

它是 persistent request slot 到 LoRA id 的映射。

约定是：

```text
0：无 LoRA；
>0：LoRARequest.lora_int_id。
```

因为 `LoRARequest.__post_init__()` 要求 `lora_int_id >= 1`，所以 `0` 可以安全地表示 no-LoRA。

注意：它按 `RequestState` 的 persistent slot 对齐，而不是按本轮 batch 行号对齐。本轮 batch 行号与 persistent slot 的对应关系由 `InputBatch.idx_mapping_np` 给出。

### 5.2 `lora_requests`

```text
lora_requests[req_id] = LoRARequest
```

它记录当前仍留在 persistent batch 中的 request 对应的完整 `LoRARequest`。

用途是：

```text
1. get_activate_loras() 根据本轮 batch 的 req_ids 取出 active LoRARequest 集合；
2. set_active_adapters() 时交给 manager，manager 可以据此加载或保留对应 adapter。
```

一句话记忆：

```text
lora_ids 管“这个 persistent slot 用哪个 id”；
lora_requests 管“这个 request 对应哪个 LoRARequest”。
```

---

## 6. add_request() 如何注册 LoRA

当新请求被调度并加入 worker 状态时，`GPUModelRunner.add_requests()` 会调用 `LoraState.add_request()`。

源码位置：`vllm/v1/worker/gpu/lora_utils.py` 中的 `LoraState.add_request`

如果 request 有 LoRA：

```text
self.lora_requests[req_id] = lora_request
self.lora_ids[req_index] = lora_request.lora_int_id
```

如果没有 LoRA：

```text
self.lora_ids[req_index] = NO_LORA_ID
```

这一步完成后，LoraState 只知道：

```text
当前 persistent batch 中每个 req_index 对应哪个 lora_id。
```

它还没有生成本轮 token 级 mapping，因为本轮每个 request schedule 多少 token、需要输出多少 logits 行，要等 `execute_model()` 准备输入时才确定。

---

## 7. request 移除 / batch 重排如何影响 LoRA 状态

### 7.1 `remove_request()`

`GPUModelRunner._remove_request()` 在请求真正离开 worker 状态时调用：

源码位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner._remove_request`

```text
self.lora_state.remove_request(req_id)
```

`LoraState.remove_request()` 只做一件事：

源码位置：`vllm/v1/worker/gpu/lora_utils.py` 中的 `LoraState.remove_request`

```text
self.lora_requests.pop(req_id, None)
```

也就是说：

```text
离开的是 request 级引用；
lora_ids 中该 persistent slot 的值会在槽位被新请求复用时由 add_request() 重写；
adapter 本身的卸载由 manager 决定。
```

### 7.2 batch 重排不需要单独维护 LoRA

`InputBatch` 不持有 LoRA 状态，因此在 add / remove / swap / condense 时不需要像早期实现那样同步搬移 LoRA 数组。

本轮 batch 的 request 顺序由 `InputBatch.idx_mapping_np` 表达：

```text
idx_mapping[row] = persistent req_index
```

`LoraState.make_lora_inputs()` 用 `self.lora_ids[idx_mapping]` 一次取出本轮 batch 行对应的 LoRA id，所以 batch 行序和持久化 slot 的解耦是天然的。

这保证了一个不变量：

```text
本轮 mapping 的第 row 项永远对应当前 batch 第 row 个 request，与 persistent slot 编号无关。
```

---

## 8. execute_model() 什么时候激活 LoRA

LoRA active mapping 不是在 `add_requests()` 里设置，而是在 `execute_model()` 准备完本轮输入之后设置。

源码位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.execute_model`

```text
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

为什么在这里？

因为此时已经确定了本轮执行所需的关键数组：

```text
num_scheduled_tokens：每个 request 本轮 forward 的 token 数；
cu_num_logits_np：每个 request 本轮需要输出 logits 的行数前缀和；
input_batch.req_ids / idx_mapping_np：本轮 batch 顺序及其 persistent slot；
LoraState.lora_ids：每个 persistent slot 对应的 LoRA id。
```

active LoRA mapping 依赖这些信息，所以必须等 `prepare_inputs()` 已经把本轮 batch 展开之后才能生成。

---

## 9. make_lora_inputs() 如何生成 token mapping

签名是：

源码位置：`vllm/v1/worker/gpu/lora_utils.py` 中的 `LoraState.make_lora_inputs`

```text
make_lora_inputs(
    req_ids: list[str],
    idx_mapping: np.ndarray,
    num_scheduled_tokens: np.ndarray,
    num_logits: np.ndarray,
) -> tuple[tuple[int, ...], tuple[int, ...], set[LoRARequest]]
```

它做的事情非常直接：

```text
lora_ids = self.lora_ids[idx_mapping]
prompt_lora_mapping = tuple(lora_ids.repeat(num_logits))
token_lora_mapping = tuple(lora_ids.repeat(num_scheduled_tokens))
active_lora_requests = self.get_activate_loras(req_ids)
```

### 9.1 `token_lora_mapping`

```text
token_lora_mapping: tuple[int, ...]
```

长度是：

```text
sum(num_scheduled_tokens)
```

它描述本轮 forward 的 flat input token batch 中，每个 token 用哪个 LoRA id。

例如：

```text
req0: no LoRA, scheduled 2 tokens
req1: LoRA 7, scheduled 3 tokens
req2: LoRA 9, scheduled 1 token

batch 行对应的 lora_ids = [0, 7, 9]
num_scheduled_tokens = [2, 3, 1]

token_lora_mapping = [0, 0, 7, 7, 7, 9]
```

这和 `prepare_inputs()` 生成的 flat token 顺序一致。

### 9.2 `prompt_lora_mapping`

```text
prompt_lora_mapping: tuple[int, ...]
```

长度是：

```text
sum(num_logits)
```

其中 `num_logits` 就是 `np.diff(input_batch.cu_num_logits_np)`，表示每个 request 本轮需要输出 logits 的行数。

普通非 spec decode 场景下：

```text
num_logits = [1, 1, 1, ...]
```

所以 `prompt_lora_mapping` 通常是一 request 一个 id。

spec decode 场景下，`num_logits` 是：

```text
num_draft_tokens + num_bonus_tokens
```

因此同一个 request 可能在 logits 维度重复多个 LoRA id。

### 9.3 `active_lora_requests`

```text
active_lora_requests = self.get_activate_loras(req_ids)
```

`get_activate_loras()` 遍历本轮 batch 的 `req_ids`，从 `lora_requests` 中取出对应的 `LoRARequest` 并去重成集合。

这个集合交给 manager 后，manager 会确保这些 adapter 已加载并激活到 GPU slot。

---

## 10. LoRAModelRunnerMixin 如何设置 active LoRA

`GPUModelRunner._set_active_loras()` 来自 `LoRAModelRunnerMixin`。

源码位置：`vllm/v1/worker/lora_model_runner_mixin.py` 中的 `_set_active_loras`

接收的是 `make_lora_inputs()` 的三个返回值：

```text
_set_active_loras(
    prompt_lora_mapping,
    token_lora_mapping,
    lora_requests,
    mapping_type=LoRAMappingType.LANGUAGE,
)
```

它会先检查 LoRA 是否启用，然后创建 `LoRAMapping`：

```text
lora_mapping = LoRAMapping(
    token_lora_mapping,
    prompt_lora_mapping,
    is_prefill=True,
    type=mapping_type,
)
self.lora_manager.set_active_adapters(lora_requests, lora_mapping)
```

`is_prefill=True` 的含义见 `06_batch_mixed_lora_execution.md`：非 CUDA 平台据此固定走 SGMV kernel，CUDA 平台上该 flag 通常被忽略。

`LoRAMapping` 定义在：

源码位置：`vllm/lora/layers/utils.py`

```text
class LoRAMappingType(Enum):
    LANGUAGE = 1
    TOWER = 2
    CONNECTOR = 3

@dataclass(slots=True)
class LoRAMapping:
    index_mapping: tuple[int, ...]
    prompt_mapping: tuple[int, ...]
    is_prefill: bool = False
    type: LoRAMappingType = LoRAMappingType.LANGUAGE
```

在语言模型主 forward 中，默认 mapping type 是：

```text
LoRAMappingType.LANGUAGE
```

---

## 11. manager 如何应用 active adapters 和 mapping

`lora_manager.set_active_adapters()` 在 `WorkerLoRAManager` 中实现。

源码位置：`vllm/lora/worker_manager.py` 中的 `WorkerLoRAManager.set_active_adapters`

```text
self._apply_adapters(requests)
if mapping is not None:
    self._adapter_manager.set_adapter_mapping(mapping)
```

这里分两步。

### 11.1 `_apply_adapters()` 确保 adapter 资源就绪

V1 默认使用 `LRUCacheWorkerLoRAManager`，它的 `_apply_adapters()` 会：

源码位置：`vllm/lora/worker_manager.py` 中的 `LRUCacheWorkerLoRAManager._apply_adapters`

```text
1. 从本轮 lora_requests 构造 {lora_int_id: LoRARequest}；
2. 如果 distinct LoRA 数量超过 lora_slots，报错；
3. 对每个请求的 LoRA 调用 add_adapter()。
```

简化逻辑是：

```text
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

`add_adapter()` 会加载 adapter 并调用 `activate_adapter()`；LRU 容量不足时由 `LRUCacheLoRAModelManager.activate_adapter()` 先淘汰最久未用的 active adapter。

基类 `WorkerLoRAManager._apply_adapters()` 的行为不同：它在检查 `adapter_slots` 之后，还会显式移除本轮不再需要的 adapter。

源码位置：`vllm/lora/worker_manager.py` 中的 `WorkerLoRAManager._apply_adapters`

```text
existing_adapters = self.list_adapters()
requested_ids = set(models_map)

for adapter_id in existing_adapters - requested_ids:
    self.remove_adapter(adapter_id)
for adapter_id in requested_ids - existing_adapters:
    self.add_adapter(models_map[adapter_id])
```

无论哪条路径，关键不变量都是：

```text
本轮 mapping 中出现的非 0 LoRA id，必须对应已加载 / 已激活 adapter。
```

### 11.2 `set_adapter_mapping()` 更新 punica metadata

`WorkerLoRAManager` 内部持有 `LoRAModelManager`。

`LoRAModelManager.set_adapter_mapping()` 在 mapping 或 slot 布局变化时才更新。

源码位置：`vllm/lora/model_manager.py` 中的 `LoRAModelManager.set_adapter_mapping`

```text
slot_layout = tuple(self.lora_index_to_id)
if self._last_mapping != mapping or self._last_slot_layout != slot_layout:
    self._set_adapter_mapping(mapping)
    self._last_mapping = mapping
    self._last_slot_layout = slot_layout
```

之所以要比较 `slot_layout`：`add_lora()` 这类带外操作可能触发 LRU 淘汰并重排 slot，而当前 batch 的 mapping 并没有变化。

`_set_adapter_mapping()` 先按 `mapping.type` 选出目标 punica wrapper，再更新 metadata：

源码位置：`vllm/lora/model_manager.py` 中的 `LoRAModelManager._set_adapter_mapping`

```text
punica_wrapper.update_metadata(
    mapping,
    self.lora_index_to_id,
    self.lora_slots + 1,
    self.vocab_size,
)
```

这里传入的几个东西含义是：

```text
mapping：本轮 token / prompt 到 LoRA id 的映射；
lora_index_to_id：GPU LoRA slot index 到 LoRA id 的映射；
lora_slots + 1：包含 no-LoRA / padding 语义的 slot 数；
vocab_size：embedding / logits LoRA 可能需要处理额外 vocab。
```

`punica_wrapper` 后续会被 LoRA-wrapped layer 使用。

---

## 12. LoRA layer 如何看到 active mapping

模型加载 LoRA 时，`LoRAModelManager` 会把目标模块替换成 LoRA wrapper。

在注册 wrapper 时，会调用：

源码位置：`vllm/lora/model_manager.py` 中的 `LoRAModelManager._create_lora_modules`

```text
self.register_module(module_name, new_module)
self._register_packed_modules(module_name, module)
new_module.set_mapping(punica_wrapper)
```

这意味着：

```text
每个 LoRA layer 不直接持有每轮 mapping 的 Python list；
它持有一个 punica wrapper 引用。
```

每轮执行前更新的是 punica wrapper 的 metadata。

forward 时 LoRA layer 通过这个 wrapper 读取当前 batch mapping，计算对应 LoRA delta。

这就是 active LoRA 状态最终生效的位置：

```text
LoraState 生成 mapping；
LoRAModelManager 写入 punica wrapper；
LoRA layer forward 使用 punica wrapper metadata。
```

---

## 13. 一个 batch 示例

假设当前 persistent slots 与请求对应关系是：

```text
req0 -> slot 0: no LoRA
req1 -> slot 1: LoRA A, lora_int_id = 3
req2 -> slot 2: LoRA A, lora_int_id = 3
req3 -> slot 3: LoRA B, lora_int_id = 8
```

`LoraState.add_request()` 后：

```text
lora_ids = [0, 3, 3, 8]

lora_requests = {
  req1: LoRARequest(A),
  req2: LoRARequest(A),
  req3: LoRARequest(B),
}
```

本轮 batch 行序恰好是 `idx_mapping = [0, 1, 2, 3]`，schedule 数是：

```text
num_scheduled_tokens = [1, 4, 2, 1]
num_logits           = [1, 1, 1, 1]
```

那么：

```text
token_lora_mapping = [
  0,
  3, 3, 3, 3,
  3, 3,
  8,
]

prompt_lora_mapping = [0, 3, 3, 8]

active_lora_requests = {LoRARequest(A), LoRARequest(B)}
```

这表示：

```text
- req0 的 token 只走 base model；
- req1 / req2 的 token 使用 LoRA A；
- req3 的 token 使用 LoRA B；
- 同一个 forward 不需要拆成三个模型 forward。
```

---

## 14. 和 speculative decoding 的关系

LoRA token mapping 和 spec decode 的交点在 `cu_num_logits_np`。

在 `prepare_inputs()` 中：

```text
没有 draft token 且每步只采样 1 个 token：
    cu_num_logits_np = np.arange(num_reqs + 1)

否则：
    num_logits = num_draft_tokens_per_req + num_bonus_tokens
    cu_num_logits_np = cumsum(num_logits)
```

源码位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.prepare_inputs`

所以：

```text
token_lora_mapping：跟 num_scheduled_tokens 走，描述 forward 输入 tokens；
prompt_lora_mapping：跟 num_logits 走，描述需要输出 logits 的位置。
```

spec decode 下，一个 request 可能对应多个 logits 行，因此它的 LoRA id 会在 `prompt_lora_mapping` 中重复多次。

---

## 15. 和 CUDA graph dispatch 的关系

LoRA active state 还会影响 CUDA graph 的 batch dispatch。

`execute_model()` 在 dispatch 之前计算 `num_active_loras`：

源码位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.execute_model`

```text
num_active_loras = 0
if self.lora_config:
    req_ids = list(scheduler_output.num_scheduled_tokens.keys())
    num_active_loras = get_num_active_loras_for_dispatch(
        self.lora_config, self.lora_state, req_ids, dummy_run
    )
```

`get_num_active_loras_for_dispatch()` 的定义在 `vllm/v1/worker/gpu/lora_utils.py`：

```text
真实 batch：
  num_active_loras = len(lora_state.get_activate_loras(req_ids))
  如果 batch 中同时存在 no-LoRA 请求，再加 1（kernel 把 no-LoRA 也当成一路）；
dummy run：
  max_loras + 1；
LoRA 关闭：
  0。
```

然后把它交给 CUDA graph dispatch：

```text
batch_desc, dp_sync_state = dispatch_cg_and_sync_dp(
    self.cudagraph_manager,
    ...,
    num_active_loras=num_active_loras,
    ...,
)
```

源码位置：`vllm/v1/worker/gpu/dp_utils.py` 中的 `dispatch_cg_and_sync_dp`

返回的 `BatchExecutionDescriptor` 携带 `num_active_loras`，因此在 eager / piecewise 路径构造 `BatchDescriptor` 时也会带上：

源码位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.execute_model`

```text
batch_descriptor = BatchDescriptor(
    num_tokens=input_batch.num_tokens_after_padding,
    num_active_loras=batch_desc.num_active_loras,
)
```

`BatchDescriptor.num_active_loras` 的语义在 `vllm/forward_context.py` 中定义：本轮 batch 中 distinct active LoRA 数量；开启 `cudagraph_specialize_lora` 时，每个取值单独 capture CUDA graph。

这说明：

```text
LoRA 不只是 forward 内部 delta 计算的状态，
它也会影响这一轮选择哪个 CUDA graph / batch descriptor。
```

---

## 16. 和 multimodal tower / connector LoRA 的关系

本文主线讲的是 language model 的 `LoRAMappingType.LANGUAGE`。

多模态 encoder 还有额外分支。

`execute_model()` 在准备 `inputs_embeds` 之前，如果模型支持多模态且启用了 LoRA，会调用 `set_active_mm_loras()`：

源码位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.execute_model`

```text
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

核心原因是：

```text
encoder batch 的结构按多模态 item 组织，
不是按 language model 的 scheduled token batch 组织，
所以不能复用 LoraState.make_lora_inputs() 生成的 language token mapping。
```

源码位置：`vllm/v1/worker/gpu/mm/lora.py` 中的 `set_active_mm_loras`

它会单独构造并调用：

```text
LoRAMappingType.TOWER
LoRAMappingType.CONNECTOR

lora_manager.set_active_adapters(lora_requests, tower_mapping)
lora_manager.set_active_adapters(lora_requests, connector_mapping)
```

这里仍然复用一个基础事实：

```text
每个 request 的 LoRA id 仍来自 LoraState.lora_ids[req_idx]。
```

只是 token 数量和 batch 维度由 multimodal encoder 的 item / token 数决定，并且只有 `supports_tower_connector_lora()` 为真时才执行。

---

## 17. Worker 控制接口和 active state 的关系

Worker 暴露 LoRA 控制接口。

抽象接口在：

源码位置：`vllm/v1/worker/worker_base.py`

```text
add_lora
remove_lora
pin_lora
list_loras
```

GPU Worker 实现只是转发给 ModelRunner。

源码位置：`vllm/v1/worker/gpu_worker.py`

```text
def add_lora(self, lora_request: LoRARequest) -> bool:
    return self.model_runner.add_lora(lora_request)

def remove_lora(self, lora_id: int) -> bool:
    return self.model_runner.remove_lora(lora_id)

def list_loras(self) -> set[int]:
    return self.model_runner.list_loras()

def pin_lora(self, lora_id: int) -> bool:
    return self.model_runner.pin_lora(lora_id)
```

ModelRunner 侧的实现来自 `LoRAModelRunnerMixin`，直接转给 `lora_manager.add_adapter / remove_adapter / pin_adapter / list_adapters`。

这些接口管理的是 adapter 生命周期。

而每轮 active state 仍由：

```text
LoraState.make_lora_inputs()
  → _set_active_loras()
```

决定。

两者关系是：

```text
控制接口让 adapter 可以存在于 manager/cache 中；
active mapping 决定本轮 forward 实际使用哪些 adapter。
```

---

## 18. warmup / dummy run 中的 LoRA 状态

LoRA 还会参与 warmup 和 CUDA graph capture。

`LoRAModelRunnerMixin` 提供：

```text
maybe_setup_dummy_loras()
maybe_select_dummy_loras()
maybe_dummy_run_with_lora()
maybe_remove_all_loras()
```

源码位置：`vllm/v1/worker/lora_model_runner_mixin.py`

这些函数会创建 dummy `LoRARequest`，并按 `num_active_loras` 构造 dummy mapping。

`maybe_select_dummy_loras()` 的关键约定是：

```text
num_active_loras == 0：
  全 0 mapping，不激活任何 adapter；
0 < num_active_loras <= max_loras：
  循环使用 1..num_active_loras 这些 LoRA id；
num_active_loras > max_loras：
  用 max_loras 个 adapter 加 no-LoRA token，模拟 max_loras + 1 的 capture case。
```

源码位置：`vllm/v1/worker/lora_model_runner_mixin.py` 中的 `maybe_select_dummy_loras`

CUDA graph capture 时，`create_lora_capture_hook()` 会按 `num_active_loras` 分别执行一次 dummy 选择：

源码位置：`vllm/v1/worker/gpu/lora_utils.py` 中的 `create_lora_capture_hook`

```text
with runner.maybe_select_dummy_loras(
    lora_config, num_scheduled, num_active_loras=num_active_loras
):
    pass
```

作用是：

```text
在 warmup / graph capture 阶段模拟不同数量 active LoRA 的 batch，
让后续真实请求可以复用已经准备好的 kernel / graph 路径。
```

GPU Worker warmup 后会清理 dummy LoRA：

源码位置：`vllm/v1/worker/gpu_worker.py` 中的 warmup 流程

```text
self.model_runner.maybe_remove_all_loras(self.model_runner.lora_config)
```

---

## 19. 关键不变量

梳理 Worker / ModelRunner LoRA 状态时，可以抓住这些不变量。

### 19.1 `0` 表示 no-LoRA

```text
LoRARequest.lora_int_id >= 1；
LoraState.lora_ids 中的 0（NO_LORA_ID）表示不使用 LoRA。
```

### 19.2 `lora_ids` 按 persistent req_index 对齐

`LoraState.lora_ids[i]` 对应当前 persistent slot `i` 的 request。本轮 batch 行序由 `idx_mapping` 决定，`make_lora_inputs()` 用 `lora_ids[idx_mapping]` 完成行序换算。

### 19.3 token mapping 只能在本轮 token / logits 数确定后生成

```text
lora_ids 是 request 级；
token_lora_mapping 是本轮 token 级。
```

`token_lora_mapping` 依赖 `num_scheduled_tokens`，`prompt_lora_mapping` 依赖 `num_logits`，所以都在 `execute_model()` 准备输入之后生成。

### 19.4 active_lora_requests 是 batch 当前非 0 LoRA 集合

```text
lora_state.get_activate_loras(input_batch.req_ids)
```

这个集合决定 manager 需要加载 / 激活哪些 adapter。

### 19.5 mapping 或 slot 布局变化才更新 punica metadata

`LoRAModelManager.set_adapter_mapping()` 同时缓存 `_last_mapping` 和 `_last_slot_layout`，避免重复更新相同的 metadata。

### 19.6 active adapter 和 active mapping 是两件事

```text
active adapter：权重是否在 manager / GPU slot 中可用；
active mapping：本轮每个 token 使用哪个 adapter。
```

两者都正确，LoRA forward 才正确。

---

## 20. 常见问题

### 20.1 为什么不能只设置一个全局 active LoRA？

因为同一个 batch 可以混合：

```text
- no-LoRA 请求；
- LoRA A 请求；
- LoRA B 请求；
- 同一个 LoRA 的多个请求；
- prefill / decode / spec decode 不同 token 数。
```

所以必须有 token 级 mapping。

### 20.2 为什么 LoraState 要同时保存 `lora_ids` 和 `lora_requests`？

`lora_ids` 是紧凑的 slot -> id 数组，负责每轮快速展开 token mapping。

`lora_requests` 是 req_id -> `LoRARequest` 的字典，负责在 request 移除时精确摘掉一个 request 的引用，并在每轮取出 active adapter 集合。多个 request 共用同一个 adapter 时，`set` 会自动去重，不会重复加载。

### 20.3 为什么 LRU manager 不显式移除本轮不需要的 adapter？

`LRUCacheWorkerLoRAManager._apply_adapters()` 只负责把本轮需要的 adapter 加入（已存在则 touch），GPU slot 用满时由 `LRUCacheLoRAModelManager.activate_adapter()` 淘汰最久未用的 active adapter。

基类 `WorkerLoRAManager._apply_adapters()` 才会显式 remove 掉本轮不再需要的 adapter。两者区别见第 11.1 节。

### 20.4 `prompt_lora_mapping` 为什么不是 prompt token 的 mapping？

这里名字容易误导。

在当前 V1 代码中，`prompt_lora_mapping` 的长度是 `sum(num_logits)`，用于 logits processor / sampler 相关位置。

`token_lora_mapping` 才是本轮 forward 输入 token 的 mapping，长度是 `sum(num_scheduled_tokens)`。

### 20.5 LoRA id 和 GPU slot index 是一回事吗？

不是。

```text
LoRA id：LoRARequest.lora_int_id，对外稳定标识 adapter；
GPU slot index：LoRAModelManager.lora_index_to_id 中的位置，表示这个 adapter 被放在哪个 LoRA 权重 slot。
```

`punica_wrapper.update_metadata()` 会同时拿到 mapping 和 `lora_index_to_id`，从而把 LoRA id 转成实际 slot。

---

## 21. 一句话总结

Worker / ModelRunner 的 active LoRA 状态维护，本质是一个两阶段翻译过程：

```text
阶段一：请求进入 batch
  LoRARequest
    → LoraState.lora_requests[req_id] / LoraState.lora_ids[req_index]

阶段二：本轮执行前
  lora_ids[idx_mapping] + num_scheduled_tokens + num_logits
    → token_lora_mapping / prompt_lora_mapping / active_lora_requests
    → LoRAMapping
    → lora_manager.set_active_adapters()
    → punica_wrapper metadata
    → LoRA layer forward
```

最核心的主线是：

```text
GPUModelRunner.add_requests()
  → LoraState.add_request()
  → lora_ids / lora_requests
  → GPUModelRunner.execute_model()
  → LoRAModelRunnerMixin._set_active_loras()
  → LoraState.make_lora_inputs()
  → LoRAMapping
  → WorkerLoRAManager.set_active_adapters()
  → LoRAModelManager.set_adapter_mapping()
  → punica_wrapper.update_metadata()
  → LoRA layer 使用当前 batch mapping
```
