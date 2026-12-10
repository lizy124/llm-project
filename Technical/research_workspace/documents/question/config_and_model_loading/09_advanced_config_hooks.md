# 09. 高级能力如何挂到配置和模型加载？

源码位置：

- `vllm/config/vllm.py`
- `vllm/config/lora.py`
- `vllm/config/multimodal.py`
- `vllm/config/speculative.py`
- `vllm/config/compilation.py`
- `vllm/config/kv_transfer.py`
- `vllm/config/aux_output.py`
- `vllm/config/watermarking.py`
- `vllm/config/engram.py`
- `vllm/config/ec_transfer.py`
- `vllm/config/ec_events.py`
- `vllm/config/ec_manager_config.py`
- `vllm/config/logging.py`
- `vllm/config/watchdog_config.py`
- `vllm/config/weight_transfer.py`
- `vllm/engine/arg_utils.py`
- `vllm/model_executor/model_loader/utils.py`
- `vllm/lora/worker_manager.py`
- `vllm/v1/worker/lora_model_runner_mixin.py`
- `vllm/v1/worker/gpu/kv_connector.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/model_states/`
- `vllm/v1/worker/gpu/mm/`
- `vllm/v1/worker/gpu/spec_decode/`
- `vllm/v1/worker/gpu/cudagraph_utils.py`
- `vllm/compilation/`

本问题关注：LoRA、多模态、Speculative Decoding、Compilation / CUDA graph、KV Transfer 等高级能力，如何从用户参数进入对应 Config，再被 `VllmConfig` 汇总、校验、参与编译因子（compile factors），最后在模型实例化、模型加载、输入准备、forward 上下文、采样和 KV cache 生命周期里挂接。

---

## 1. 一句话回答

vLLM 的高级能力通常不是直接散落在模型代码里，而是先被收敛到对应子配置，再挂到 `VllmConfig`，最后由 Worker / ModelRunner 在固定阶段读取这些配置并安装 hook。

主链路是：

```text
用户参数 / Python API
  → LoRAConfig / MultiModalConfig / SpeculativeConfig / CompilationConfig / KVTransferConfig
  → VllmConfig
  → VllmConfig.__post_init__ 校验、补默认值、调用平台与模型配置钩子
  → VllmConfig.compile_factors() 影响编译 / 图缓存 key
  → Worker / GPUModelRunner 初始化
  → 模型加载阶段 hook
  → 输入准备阶段 hook
  → forward / sampling / KV cache 阶段 hook
```

所以可以把高级能力分成三类：

```text
结构型 hook：改变模型结构或包装模型，例如 LoRA、spec draft model、CUDA graph manager；
输入型 hook：改变输入构造，例如 multimodal embeddings、LoRA mapping、draft tokens；
运行时 hook：改变 forward 周边协议，例如 CUDA graph、KV transfer、rejection sampling、encoder cache transfer。
```

---

## 2. 高级配置在 VllmConfig 中的位置

`VllmConfig` 是一个统一的 dataclass，集中持有这些子配置。

与高级能力直接相关的字段：

```python
lora_config: LoRAConfig | None = None
speculative_config: SpeculativeConfig | None = None
compilation_config: CompilationConfig = Field(default_factory=CompilationConfig)
kv_transfer_config: KVTransferConfig | None = None
aux_output_config: AuxOutputConfig = Field(default_factory=AuxOutputConfig)
watermark_config: WatermarkConfig | None = None
engram_config: EngramConfig | None = None
```

另外还有一组较新的能力配置，也在同一层：

```text
attention_config：AttentionConfig，attention backend / 后端选择相关；
kernel_config：KernelConfig，kernel 实现选择；
offload_config：OffloadConfig，权重 offload；
profiler_config：ProfilerConfig，profiler 行为；
logging_config：LoggingConfig，日志级别 / formatter / 是否接管 logging；
kv_events_config：KVEventsConfig，KV cache 事件发布（zmq / null）；
ec_events_config：ECEventsConfig，encoder cache 事件发布；
ec_transfer_config：ECTransferConfig，分布式 encoder cache 传输；
ec_manager_config：EncoderCacheManagerConfig，自定义 encoder cache manager；
weight_transfer_config：WeightTransferConfig，RL 训练场景的权重传输；
watchdog_config：WatchdogConfig，卡住时的堆栈 dump；
diffusion_config：DiffusionConfig，diffusion LLM；
reasoning_config：ReasoningConfig，推理模型相关；
shutdown_timeout：在途请求的关停宽限时间。
```

多模态配置不直接挂在 `VllmConfig` 顶层，而是在 `ModelConfig` 内部：

```text
vllm_config.model_config.multimodal_config
```

这意味着：

```text
LoRA / speculative / compilation / KV transfer / aux output 是运行时全局能力；
Multimodal 更偏模型能力，绑定在 ModelConfig 上。
```

---

## 3. 高级配置如何参与编译因子

`VllmConfig` 不再返回一个字符串 hash，而是由 `VllmConfig.compile_factors()` 返回 `CompileFactors`（字典），按子配置名分组：

```python
factors: CompileFactors = {
    "model": get_factors(self.model_config),
    "cache": get_factors(self.cache_config),
    "parallel": get_factors(self.parallel_config),
    ...
    "lora": get_factors(self.lora_config),
    "speculative": get_factors(self.speculative_config),
    "compilation": get_factors(self.compilation_config),
    "kv_transfer": get_factors(self.kv_transfer_config),
    "ec_transfer": get_factors(self.ec_transfer_config),
    "aux_output": get_factors(self.aux_output_config),
}
```

其中 `get_factors(config_obj)` 对每个子配置调用它自己的 `compile_factors()`，`None` 视为空字典。

多模态有一个特殊点：只有在编译 multimodal encoder 时，`MultiModalConfig.compile_factors()` 才会进入 `VllmConfig` 的编译因子：

```python
if (
    self.model_config is not None
    and self.model_config.multimodal_config is not None
    and self.compilation_config is not None
    and self.compilation_config.compile_mm_encoder
):
    factors["multimodal"] = self.model_config.multimodal_config.compile_factors()
```

含义：

```text
影响计算图结构或编译产物的高级配置，必须进入编译因子；
只影响 IO、调度、connector metadata 的配置，可以不影响计算图因子。
```

例如 `KVTransferConfig.compile_factors()` 明确返回空字典，并在注释里说明该配置不影响编译图。

---

## 4. 高级能力挂接的阶段图

按执行时间线看，高级能力大致挂在这些阶段：

```text
1. 参数解析阶段
   → arg_utils 创建各子 Config

2. VllmConfig __post_init__ 阶段
   → 校验 LoRA / spec / kv transfer / aux output 等组合约束
   → current_platform.apply_config_platform_defaults()
   → try_verify_and_update_config() 调用按 architecture 注册的模型配置钩子
   → current_platform.check_and_update_config()
   → 归一化 cudagraph mode 与 capture sizes
   → 由 cache offloading 派生 KVTransferConfig

3. ModelRunner 初始化阶段
   → init_speculator() 按 speculator_config.speculator_class 创建 speculator
   → LoRA 相关状态（LoraState）与 capture case 准备
   → EncoderCache / EncoderRunner / EC connector 准备
   → KV connector（NO_OP_KV_CONNECTOR 或真实 connector）

4. 模型加载阶段
   → base model load_model()
   → LoRA 包装模型 layer
   → speculator.load_model()
   → aux hidden states 输出层设置
   → stock torch.compile / CUDA graph manager 相关准备

5. execute_model 输入准备阶段
   → _set_active_loras() 设置 active adapter
   → 多模态 encoder 执行并合并 embeddings
   → speculator.propose() 准备 draft tokens
   → kv_connector.pre_forward() 处理 preemption / load

6. forward / sampling 阶段
   → set_forward_context 带入 attention metadata / cudagraph runtime mode
   → kv_connector.finish_forward() / post_forward()
   → rejection sampling
   → LoRA active adapters 影响 LoRA layer forward
```

---

## 5. LoRAConfig：如何挂到模型加载和 batch 执行

源码：`vllm/config/lora.py`、`vllm/v1/worker/lora_model_runner_mixin.py`、`vllm/lora/worker_manager.py`

### 5.1 LoRAConfig 描述什么

`LoRAConfig` 的核心字段包括：

```text
max_lora_rank：最大 LoRA rank；
max_expert_lora_rank：MoE 路由专家 LoRA slot 的 rank 上限，默认等于 max_lora_rank；
max_loras：单个 batch 最多 active LoRA 数；
fully_sharded_loras：是否全分片 LoRA；
max_cpu_loras：CPU 侧缓存 adapter 数；
lora_dtype：LoRA 权重 dtype；
target_modules：限制哪些模块挂 LoRA；
enable_embedding_modules：是否给 input embedding / lm_head 也挂 LoRA；
default_mm_loras：多模态场景按 modality 自动启用 LoRA；
enable_tower_connector_lora：给多模态 tower / connector 启用 LoRA；
specialize_active_lora：按 active LoRA 数 specialization CUDA graph；
enable_mixed_moe_lora_format：2D / 3D MoE LoRA 格式兼容开关；
enable_moe_shared_loras：MoE 专家 adapter 的 shared-outer 布局；
max_lora_cls_labels：LoRA 分类头最大输出维度。
```

### 5.2 LoRAConfig 的校验

默认值填充与基本约束在 `LoRAConfig._validate_lora_config()` 里：

```python
if self.max_cpu_loras is None:
    self.max_cpu_loras = self.max_loras
elif self.max_cpu_loras < self.max_loras:
    raise ValueError(...)
```

模型相关的校验在 `LoRAConfig.verify_with_model_config()` 里，由 `VllmConfig.__post_init__` 调用（还会先调用 `verify_with_parallel_config()`、`verify_with_kernel_config()`、`verify_with_compilation_config()`、`verify_with_speculative_config()`）。

`lora_dtype` 的解析也在这里：

```python
if self.lora_dtype in (None, "auto"):
    self.lora_dtype = model_config.dtype
elif isinstance(self.lora_dtype, str):
    self.lora_dtype = getattr(torch, self.lora_dtype)
```

同一个方法还会校验模型是否实现 `SupportsLoRA`（`model_config.is_lora_supported`，draft runner 除外），并拒绝与不兼容能力的组合（例如 tower/connector LoRA 与 `mm_encoder_tp_mode="data"`）。

### 5.3 LoRA 如何影响编译因子

`LoRAConfig.compile_factors()` 用 `get_compile_factors()` 收集字段，并显式忽略纯运行时字段：

```text
max_cpu_loras
default_mm_loras
specialize_active_lora
max_expert_lora_rank（等于 max_lora_rank 时忽略）
```

`target_modules` 会排序后再进入因子（顺序无语义）。其余参与因子的字段（`max_lora_rank`、`max_loras`、`fully_sharded_loras`、`lora_dtype`、`enable_tower_connector_lora` 等）说明它们会影响计算图或模型 wrapper 结构。

### 5.4 模型加载阶段：LoRA 包装模型

`GPUModelRunner.load_model()` 加载 base model 后，如果 `self.lora_config` 存在，就调用：

```python
if self.lora_config:
    self.model = self.load_lora_model(
        self.model, self.vllm_config, self.device
    )
```

`load_lora_model()` 来自 `LoRAModelRunnerMixin`：

```python
if not supports_lora(model):
    raise ValueError(...)

self.lora_manager = LRUCacheWorkerLoRAManager(
    vllm_config,
    device,
    model.embedding_modules,
)
return self.lora_manager.create_lora_manager(model, vllm_config)
```

这里发生了两件事：

```text
1. 校验模型是否 supports_lora；
2. 创建 WorkerLoRAManager，并把模型中可 LoRA 化的层替换 / 包装成 LoRA layer。
```

### 5.5 WorkerLoRAManager 负责 adapter 生命周期

`WorkerLoRAManager` 保存 `lora_config`、`vocab_size` 等上下文，它的 `create_lora_manager()` 调用模块级 `create_lora_manager(...)` 构造实际 adapter manager：

```python
lora_manager = create_lora_manager(
    model,
    max_num_seqs=self.max_num_seqs,
    max_num_batched_tokens=self.max_num_batched_tokens,
    vocab_size=self.vocab_size,
    lora_config=self.lora_config,
    device=self.device,
    lora_manager_cls=self._manager_cls,
    vllm_config=vllm_config,
)
self._adapter_manager = lora_manager
return lora_manager.model
```

`LRUCacheWorkerLoRAManager` 覆写 `create_lora_manager()`，把 `lora_manager_cls` 换成 `LRUCacheLoRAModelManager`，从而带上 LRU 卸载策略。

加载 adapter 时（`_load_adapter()`）会读取 PEFT 配置并校验 LoRA config：

```python
peft_helper.validate_legal(self.lora_config)
```

### 5.6 执行阶段：每个 batch 设置 active LoRA

在 `execute_model()` 的输入准备分支里，LoRA 打开时会生成 mapping 并设置 active adapter：

```python
if self.lora_config:
    lora_inputs = self.lora_state.make_lora_inputs(
        input_batch.req_ids,
        input_batch.idx_mapping_np,
        input_batch.num_scheduled_tokens,
        np.diff(input_batch.cu_num_logits_np),
    )
    self._set_active_loras(*lora_inputs)
```

`_set_active_loras()` 在 `LoRAModelRunnerMixin` 中把四个参数组装成 `LoRAMapping`（默认 `LoRAMappingType.LANGUAGE`），再调用：

```python
self.lora_manager.set_active_adapters(lora_requests, lora_mapping)
```

因此 LoRA 的执行 hook 是：

```text
请求携带 LoRARequest
  → InputBatch / LoraState 维护 request ↔ token 映射
  → execute_model 生成 prompt / token LoRA mapping
  → lora_manager.set_active_adapters()
  → LoRA layer forward 使用当前 active adapter slots
```

### 5.7 多模态 tower / connector LoRA

多模态的 TOWER / CONNECTOR mapping 由 `vllm/v1/worker/gpu/mm/lora.py` 中的 `set_active_mm_loras()` 构造，分别使用 `LoRAMappingType.TOWER` 和 `LoRAMappingType.CONNECTOR`。

`LoRAMappingType` 定义在 `vllm/lora/layers/utils.py`，adapter manager（`vllm/lora/model_manager.py`）在 `set_active_adapters()` 中按 mapping 类型选择语言模型 / tower / connector 三套映射。

所以 LoRA 在多模态里可能有三套 mapping：

```text
LANGUAGE：语言模型 token；
TOWER：视觉 / 音频 encoder token；
CONNECTOR：encoder 到 language model 的 projector / connector token。
```

---

## 6. MultiModalConfig：如何挂到输入预处理和模型 forward

源码：`vllm/config/multimodal.py`、`vllm/v1/worker/gpu/mm/`、`vllm/v1/worker/gpu/model_states/`

### 6.1 MultiModalConfig 描述什么

`MultiModalConfig` 的核心字段包括：

```text
language_model_only：禁用多模态输入；
limit_per_prompt：每个 prompt 允许多少 image/video/audio，以及每项的预处理选项；
enable_mm_embeds：允许直接传预计算多模态 embeddings；
media_io_kwargs：媒体读取参数；
mm_processor_kwargs：processor 参数覆盖；
mm_processor_cache_gb / mm_processor_cache_type / mm_hasher_algorithm：processor cache；
mm_encoder_only：只跑 encoder，不跑 language model；
mm_encoder_tp_mode：encoder 用 TP 切权重还是切数据；
mm_encoder_attn_backend：encoder attention backend；
mm_encoder_attn_dtype / mm_encoder_fp8_scale_path：ViT encoder FP8 attention；
interleave_mm_strings：string chat template 下交错多模态；
skip_mm_profiling：跳过 MM profiling；
video_pruning_rate / video_pruning_method：视频 token pruning；
mm_tensor_ipc / mm_ipc_gpu_memory_gb：多进程间 MM tensor 传输；
mm_device_do_normalize / mm_processor_device：预处理位置控制。
```

### 6.2 limit_per_prompt 的格式归一化

`limit_per_prompt` 支持老格式：

```text
{"image": 16, "video": 2}
```

也支持带参数格式：

```text
{"video": {"count": 1, "num_frames": 32, "width": 512, "height": 512}}
```

`MultiModalConfig._validate_limit_per_prompt()`（`field_validator`）会把 int / 简单 dict 归一成 `MultiModalDummyOptions` 家族的对象；读取时用 `get_limit_per_prompt(modality)`。

### 6.3 多模态配置如何影响编译因子

`MultiModalConfig.compile_factors()` 收集会影响 encoder 计算图的字段，并把纯输入处理 / 缓存相关字段放进忽略列表（例如 `limit_per_prompt`、`mm_encoder_only`）。

并且只有 `compile_mm_encoder=True` 时，这份因子才进入 `VllmConfig.compile_factors()`（见第 3 节）。

这说明：

```text
普通多模态输入限制、processor cache、media IO 参数影响输入处理；
但不一定改变模型计算图。
```

### 6.4 模型加载后：准备 encoder 与多模态能力

`GPUModelRunner.__init__()` 在第一个 PP rank 上为多模态模型创建 `EncoderCache`，并创建 EC connector：

```python
self.encoder_cache = None
if self.supports_mm_inputs and self.is_first_pp_rank:
    self.encoder_cache = EncoderCache()
self.ec_connector = get_ec_connector(vllm_config, self.encoder_cache)
```

`load_model()` 之后，`init_model_state(vllm_config, model, encoder_cache, device)` 构造出 `model_state`，其中包含 `encoder_runner`（`vllm/v1/worker/gpu/mm/encoder_runner.py` 的 `EncoderRunner`）。多模态剪枝（pruning）的判定在 `vllm/v1/worker/gpu/model_states/mm_pruning.py` 的 `uses_multimodal_pruning()` 中，同时检查 `multimodal_config.is_multimodal_pruning_enabled()` 与模型是否实现 `supports_multimodal_pruning`。

这里不是加载权重，而是在模型加载完成后根据模型接口和配置决定执行路径。

### 6.5 执行阶段：先跑 encoder，再合并 embeddings

多模态输入在 `execute_model()` 的输入准备里通过 `EncoderRunner` 处理：

```text
SchedulerOutput.encoder_input_updates
  → encoder_cache.update_encoder_inputs()
  → EncoderRunner.prepare_mm_inputs()
  → EncoderRunner.execute_mm_encoder()
  → model.embed_multimodal(**mm_kwargs_batch)
  → encoder_cache.encoder_outputs[mm_hash] = output
  → EncoderRunner.gather_mm_embeddings()
  → EncoderRunner.get_inputs_embeds()
  → inputs_embeds 进入模型 forward
```

其中 `execute_mm_encoder()` 会先按 modality 稳定排序并分批，再对每批优先走 encoder CUDA graph manager（`cudagraph_manager.execute`），否则直接调用 `self.model.embed_multimodal(**mm_kwargs_batch)`。

### 6.6 prompt_embeds 是特殊 passthrough modality

`prompt_embeds` 不经过视觉 / 音频 encoder，而由 `model_states` 里的 `PromptEmbedsState` 处理，并把 embedding 合并进 `inputs_embeds`。

这对应 `enable_mm_embeds` / prompt embeddings 类输入：

```text
用户已经提供 embedding；
不需要 image/audio/video encoder；
但仍复用 encoder_cache 与 embedding splice 逻辑。
```

### 6.7 只跑 encoder 的实例

当 `mm_encoder_only=True` 时，`VllmConfig.is_mm_encoder_only` 为真，Worker 会构造 `MMEncoderModelRunner`（`vllm/v1/worker/mm_encoder_model_runner.py`）而不是 `GPUModelRunner`，此时实例只发布 encoder 输出，不跑语言模型。

---

## 7. SpeculativeConfig：如何挂到 draft model 和采样

源码：`vllm/config/speculative.py`、`vllm/v1/worker/gpu/spec_decode/`、`vllm/v1/worker/gpu/model_runner.py`

### 7.1 SpeculativeConfig 描述什么

`SpeculativeConfig` 的主要字段：

```text
num_speculative_tokens：每轮草稿 token 数；
model / subfolder：draft model / eagle head / MTP 权重位置；
method：ngram、draft_model、eagle、eagle3、dflash、dspark、mtp、suffix 等；
custom_method：插件注册的自定义 method（`register_speculative_method`）；
draft_tensor_parallel_size / draft_decode_context_parallel_size：draft 并行度；
quantization / moe_backend / attention_backend / kv_cache_dtype：draft 专用配置；
max_model_len / revision / code_revision：draft 模型配置；
prompt_lookup_min/max：ngram proposer 参数；
suffix_decoding_*：suffix decoding 参数；
draft_model_config / draft_parallel_config：post_init 生成的派生配置；
draft_load_config：draft model 的加载配置；
rejection_sample_method / draft_sample_method：验证采样策略；
num_speculative_tokens_per_batch_size：动态 speculative decoding 的批大小调度；
enable_adaptive_verification / prefill_skip_draft_verification / prefill_context_kv_only：验证预算与 P/D 场景开关。
```

### 7.2 post_init 推断 method

`__post_init__()` 先把自定义 method 拆出来：

```python
if (custom_cls := get_custom_speculator_config_class(self.method)) is not None:
    self.custom_method = self.method
    self.method = custom_cls.base_method
elif self.method is None and self.model in ("ngram", "[ngram]"):
    self.method = "ngram"
elif self.method is None and self.model is None:
    self.method = "draft_model"
```

旧的 MTP method 名会归一成 `mtp`。

之后通过两个注册表完成剩下的事：

```text
get_method_config_class(spec)   → 选 method 对应的 SpeculatorConfig 子类（含 configure()）
get_speculator_config_class(spec) → 结合 checkpoint 再确定最终 speculator 配置类
```

`SpeculatorConfig`（`vllm/v1/worker/gpu/spec_decode/speculator_config.py`）持有 `speculator_class`（qualname）、`num_lookahead_tokens`、`uses_aux_hidden_states`、`hash_factors()` 等；`DraftModelSpeculatorConfig` 负责 draft checkpoint / 量化 / TP 等选项。

### 7.3 ngram / suffix / custom 方法不一定需要 draft model

`method="ngram"`、`suffix` 等方法没有独立的 HF draft checkpoint，`SpeculatorConfig` 的默认实现会把 `num_lookahead_tokens` 设为 0，并把 draft 相关能力退化为空。

suffix decoding 复用 `suffix_decoding_*` 参数，由 suffix speculator 实现，不创建 draft `ModelConfig`。

### 7.4 draft model 路径会构造新的 ModelConfig

`DraftModelSpeculatorConfig.configure()`（及其 `adapt_draft_model_config()` / `draft_hf_overrides()`）会为 `self.model` 创建 draft `ModelConfig`，并把结果写回 `draft_model_config`、`draft_parallel_config`。draft 的 TP / DCP 由 `_verify_and_get_draft_tp()`、`_verify_and_get_draft_dcp()` 校验，EPLB 由 `_verify_draft_eplb_config()`、`_apply_draft_eplb_override()` 处理。

### 7.5 hf_config_override 是模型结构 hook

`SpeculativeConfig.hf_config_override()` 会把某些 target / draft HF config 改写成 MTP / EAGLE 等 vLLM 可识别架构；`compose_draft_hf_overrides()`、`_select_draft_hf_overrides()`、`_apply_composed_hf_override()` 负责把用户覆盖与架构覆盖合并。

这属于配置层直接影响模型类解析的 hook：

```text
原始 HF config
  → hf_config_override
  → architectures / model_type 被改写
  → ModelRegistry 解析到 draft / MTP / EAGLE 模型类
```

### 7.6 ModelRunner 初始化阶段创建 speculator

`GPUModelRunner.__init__()` 中，如果存在 `speculative_config` 且当前是最后一个 PP rank，调用：

```python
self.speculator = init_speculator(
    self.vllm_config, self.device, self.req_states
)
```

`init_speculator()`（`vllm/v1/worker/gpu/spec_decode/__init__.py`）按 `speculator_config.speculator_class` 的 qualname 解析出 `BaseSpeculator` 子类并实例化；如果构造函数接受 `req_states` 就一并传入。

`BaseSpeculator` 的统一接口包括 `propose()`、`capture()`、`init_cudagraph_manager()`、`prepare_watermarking()`、`add_request()`、`on_requests_finished()`、`update_max_model_len()`。

含义：

```text
SpeculativeConfig 不只是采样参数；
它决定实例化哪种 speculator，并决定是否需要 rejection sampler。
```

在 `load_model()` 里，如果 `model_state.custom_sampler()` 没有提供自定义采样组合且存在 `speculative_config`，会创建 `RejectionSampler(self.sampler, self.speculative_config, ...)`。

### 7.7 模型加载阶段加载 drafter

base model 加载完、LoRA 包装后，如果 speculator 是 `DraftModelSpeculator`：

```python
if isinstance(self.speculator, DraftModelSpeculator):
    with self.draft_context(), self.jit_warmup_registry.activate():
        self.speculator.load_model(self.model)
```

`draft_context()` 使用独立的 workspace lane，并让 draft 在最后一个 PP rank 上整段运行。因此 draft model 的加载不是通过主 `LoadConfig` 的普通主模型路径完成，而是在 target model 加载后由 speculator 自己挂接。

如果 `SpeculativeConfig.draft_load_config` 存在，draft 可以使用专用加载配置（`get_draft_load_config()`）。

### 7.8 EAGLE3 / DFlash / DSpark 会改变 target model 输出

`SpeculativeConfig.compile_factors()` 中显式加入：

```python
factors["uses_aux_hidden_states"] = self.uses_aux_hidden_states
factors["speculator"] = normalize_value(self.speculator_config.hash_factors())
```

因为 EAGLE3 / extract_hidden_states 等方法会让 target 额外返回中间 hidden states。

需要 aux hidden states 时，`load_model()` 会设置输出层：

```python
if self.use_aux_hidden_state_outputs:
    set_eagle3_aux_hidden_state_layers(
        self.model, self.speculative_config, self.use_pp
    )
    if self.pp_handler is not None:
        self.pp_handler.configure_aux_hidden_state_relay(self.model)
```

这说明某些 speculative 方法会改变 target model forward 输出内容，所以必须进入编译因子。

### 7.9 执行阶段：准备 draft tokens 与验证

`execute_model()` 在 forward 前调用 `self.speculator.prepare_propose(...)`（draft 路径还会调用 `self.speculator.propose(...)`），得到本轮 draft tokens，再由 `rejection_sampler` 在 `sample_tokens()` 阶段做验证采样。

这会影响：

```text
本轮 forward 要验证多少 target tokens；
logits 应该从哪些 hidden states 上取；
采样阶段如何做 accepted / rejected token 处理。
```

---

## 8. CompilationConfig：如何挂到 torch.compile 和 CUDA graph

源码：`vllm/config/compilation.py`、`vllm/v1/worker/gpu/model_runner.py`、`vllm/v1/worker/gpu/cudagraph_utils.py`、`vllm/compilation/`

### 8.1 CompilationConfig 描述什么

`CompilationConfig` 分三类配置：

```text
Top-level compilation：mode、backend、custom_ops、splitting_ops、compile_mm_encoder；
CUDA graph：cudagraph_mode、cudagraph_capture_sizes、warmups、cudagraph_mm_encoder 等；
Inductor：compile_sizes、inductor_compile_config、inductor_passes、PassConfig。
```

它自带 `compile_factors()`，并在 `mode == NONE` 且未编译 MM encoder 时提供 kernel 侧的简化因子（`VllmConfig.compile_factors()` 里对 `kernel_config` 的这段分支）。

### 8.2 compilation mode

`CompilationMode` 包括：

```text
NONE = 0：纯 eager；
STOCK_TORCH_COMPILE：标准 torch.compile；
DYNAMO_TRACE_ONCE：单次 Dynamo trace；
VLLM_COMPILE：vLLM 自定义 Inductor backend。
```

未显式设置时，`VllmConfig.__post_init__` 按 `optimization_level` 选择：`O0` 用 `NONE`，否则用 `VLLM_COMPILE`。

### 8.3 cudagraph mode

`CUDAGraphMode` 包括 `NONE`、`PIECEWISE`、`FULL`、`FULL_DECODE_ONLY`、`FULL_AND_PIECEWISE`。

关键方法：

```text
has_full_cudagraphs()
has_piecewise_cudagraphs()
requires_piecewise_compilation()
decode_mode()
mixed_mode()
without_piecewise()
max_cudagraph_mode()
```

这些方法会被 ModelRunner 与 cudagraph manager 用来决定 wrapper 和 runtime mode。

### 8.4 cudagraph mode 的归一化

`VllmConfig.__post_init__` 会按平台与模型能力改写 cudagraph mode，例如：

```text
current_platform.support_static_graph_mode() 为假：
    cudagraph_mode = NONE
pooling 模型 + full cudagraphs：
    降级为 PIECEWISE
encoder-decoder 模型 + 非 NONE / FULL_DECODE_ONLY：
    降级为 FULL_DECODE_ONLY
KV connector 声明 requires_piecewise_for_cudagraph(...)：
    降级为 PIECEWISE
model_config.enforce_eager：
    cudagraph_mode = NONE，并清空 capture sizes
```

之后调用 `_set_cudagraph_sizes()` 生成 capture 网格，`_normalize_piecewise_cudagraph_mode()` 处理 breakable cudagraph 相关的模式调整。

### 8.5 __post_init__ 初始化 backend / passes / custom ops

`CompilationConfig.__post_init__()` 做很多归一化，例如补 `inductor_compile_config` 默认项、校验 mode 与 cudagraph mode 组合、校验 `encoder_cudagraph_token_budgets` 全为正数等。

自定义 Inductor passes 会从 qualified name 解析成 callable（`PassConfig.__post_init__()` 与相关解析逻辑）。

custom op 与 pass 有联动：启用 `qk_norm_rope` / `rope_kvcache` 相关 fusion pass 时，`CompilationConfig.uses_rope_kernel()` 返回 True，让 RoPE 保留为 kernel；带 block 量化的权重会在 `VllmConfig.__post_init__` 里通过 `enable_custom_op_by_default("quant_fp8")` 打开 `quant_fp8` custom op。

默认 backend 为空时取 `current_platform.get_compile_backend()`。

### 8.6 init_backend 返回 torch.compile backend

`init_backend()` 会根据 mode 返回不同 backend：

```text
STOCK_TORCH_COMPILE / DYNAMO_TRACE_ONCE：
    返回 torch 内置 backend 名，或 resolve_obj_by_qualname(self.backend)
VLLM_COMPILE：
    返回 VllmBackend(vllm_config, prefix=..., is_encoder=...)
```

这就是配置连接到 `torch.compile` / vLLM backend 的入口。

### 8.7 cudagraph sizes 后处理

`post_init_cudagraph_sizes()` 会展开 `compile_sizes`，把 `"cudagraph_capture_sizes"` 之类的字符串引用解析成具体整数，并排序 `cudagraph_capture_sizes`、与 `max_cudagraph_capture_size` 对齐。

`resolve_cudagraph_mode_and_sizes()` 进一步把 mode 与 sizes 组合成最终 capture 计划。

### 8.8 动态 speculative decoding 与 cudagraph

动态 speculative decoding（`num_speculative_tokens_per_batch_size`）通过 `VllmConfig.uniform_decode_query_len` 与 `VllmConfig.get_decode_cudagraph_query_lens()` 参与 capture 网格规划，并且 `_maybe_disable_dynamic_sd_for_data_parallel()` 会在 MoE + DP 场景下关闭动态 K，避免各 DP rank 选择不同 K 导致死锁。

因此它不是简单地“把 full 降级为 piecewise”，而是通过 cudagraph 网格与调度约束配合实现。

### 8.9 模型加载阶段：应用 compile / cudagraph

`GPUModelRunner.load_model()` 末尾，如果是 stock torch.compile：

```python
if self.compilation_config.mode == CompilationMode.STOCK_TORCH_COMPILE:
    compile_model_with_stock_torch(self.model, self.vllm_config)
```

其余模式由 CUDA graph manager 控制：`ModelCudaGraphManager`（`vllm/v1/worker/gpu/cudagraph_utils.py`）负责 `capture()`、`run_fullgraph()`、`run_pw_graph()`，并在内部使用 `BreakableCUDAGraphWrapper` 等 wrapper。`GPUModelRunner.capture_model()` 负责触发 capture。

所以 compilation hook 主要在两个点生效：

```text
加载后包装模型 / 准备 graph manager；
forward 时通过 set_forward_context 传入 cudagraph runtime mode 与 batch descriptor。
```

### 8.10 forward 阶段：runtime mode 进入上下文

`execute_model()` 在 forward 前调用：

```python
set_forward_context(
    attn_metadata,
    self.vllm_config,
    num_tokens=input_batch.num_tokens_after_padding,
    cudagraph_runtime_mode=batch_desc.cg_mode,
    num_tokens_across_dp=...,
    batch_descriptor=batch_descriptor,
    ubatch_slices=ubatch_slices,
    slot_mapping=slot_mappings_by_layer,
    skip_compiled=skip_compiled,
    is_padding=input_batch.is_padding,
)
```

这让 attention backend、compiled graph、CUDA graph wrapper 能在 forward 时知道当前 batch 的执行形态。

---

## 9. KVTransferConfig：如何挂到 KV cache 生命周期

源码：`vllm/config/kv_transfer.py`、`vllm/v1/worker/gpu/kv_connector.py`、`vllm/v1/worker/gpu/model_runner.py`

### 9.1 KVTransferConfig 描述什么

`KVTransferConfig` 的核心字段：

```text
kv_connector：connector 名称；
engine_id：engine id，默认自动生成；
kv_role：kv_producer / kv_consumer / kv_both；
kv_connector_extra_config：connector 额外参数；
kv_connector_module_path：动态加载 connector 类；
enable_permute_local_kv：HND/NHD KV transfer 实验开关；
kv_load_failure_policy：load 失败时 recompute 还是 fail；
enable_kv_checksum：传输后校验 KV block。
```

buffer 大小 / IP / 端口等参数不再放在顶层字段，而是通过 `kv_connector_extra_config` 与 `get_from_extra_config()` 传给具体 connector。

### 9.2 post_init 校验 connector / role

```python
if self.engine_id is None:
    self.engine_id = str(uuid.uuid4())

if self.kv_role is not None and self.kv_role not in get_args(KVRole):
    raise ValueError(...)

if self.kv_connector is not None and self.kv_role is None:
    raise ValueError("Please specify kv_role when kv_connector is set...")
```

并提供属性：

```python
is_kv_transfer_instance
is_kv_producer
is_kv_consumer
```

### 9.3 Cache offloading 会派生 KVTransferConfig

`VllmConfig._post_init_kv_transfer_config()` 会读取 `cache_config.kv_offloading_size` 与 `cache_config.kv_offloading_backend`。

如果配置了 KV offloading，但没有显式 `KVTransferConfig`，会创建一个：

```python
if self.kv_transfer_config is None:
    self.kv_transfer_config = KVTransferConfig()
```

native offloading：

```python
if envs.VLLM_USE_SIMPLE_KV_OFFLOAD:
    config_connector = "SimpleCPUOffloadConnector"
else:
    config_connector = "OffloadingConnector"
self.kv_transfer_config.kv_connector = config_connector
self.kv_transfer_config.kv_connector_extra_config.update(
    {"cpu_bytes_to_use": kv_offloading_size * (1 << 30)}
)
```

lmcache offloading：

```python
self.kv_transfer_config.kv_connector = "LMCacheMPConnector"
```

最后统一：

```python
self.kv_transfer_config.kv_role = "kv_both"
```

这说明 KVTransferConfig 不一定只来自用户显式参数，也可能由 cache offload 自动派生。

### 9.4 execute_model 前处理 preemptions

`GPUModelRunner.execute_model()` 第一步就交给 KV connector：

```python
self.kv_connector.handle_preemptions(scheduler_output)
```

说明 scheduler 会把 connector metadata 放进 `SchedulerOutput`，Worker 在执行前消费它。

### 9.5 0-token 时也可能要跑 KV connector

如果本轮没有 scheduled tokens：

```python
if scheduler_output.total_num_scheduled_tokens == 0:
    empty_output = self.kv_connector.no_forward(scheduler_output)
    ...
    return self.kv_connector.add_kv_checksums(output)
```

`KVConnector.no_forward()` 会在没有 forward 的情况下仍然执行 connector 生命周期，并返回只带 connector 输出的 `ModelRunnerOutput`。

这说明：

```text
KV transfer 不是模型 forward 的附属品；
它也可能在没有 token 计算时推进 load/save 状态。
```

### 9.6 forward 阶段的 KV connector 生命周期

`execute_model()` 在 forward 前后包了：

```python
self.kv_connector.pre_forward(
    scheduler_output, input_batch, attn_metadata=attn_metadata
)
...
self.kv_connector.finish_forward()
```

`ActiveKVConnector.pre_forward()` 会：

```text
bind_connector_metadata(scheduler_output.kv_connector_metadata)
计算并缓存 load kwargs
sync load 时立即 start_load_kv(get_forward_context(), **load_kwargs)
```

`ActiveKVConnector.post_forward(finished_req_ids, defer_finalize=...)` 会：

```text
若还有 pending load，则 start_load_kv
wait_for_save()（除非 defer_finalize）
get_transfer_results(finished_req_ids)
build_connector_worker_meta()
get_kv_connector_stats()
get_kv_connector_kv_cache_events()
clear_connector_metadata()（除非 defer_finalize）
```

也就是说 KV transfer 的 hook 是围绕 forward context 的：

```text
SchedulerOutput.kv_connector_metadata
  → bind_connector_metadata
  → start_load_kv(forward_context)
  → model forward 期间异步 load/save KV
  → wait_for_save / get_transfer_results / stats / events
  → KVConnectorOutput 放入 ModelRunnerOutput
```

### 9.7 Spec decode 会影响 KV connector finalize 时机

如果启用了 spec config，target forward 之后可能还需要 speculator 保存 KV，所以 finalize 会延后：

```python
defer_kv_finalize = self.speculator is not None
...
kv_connector_output = self.kv_connector.post_forward(
    finished_req_ids, defer_finalize=defer_kv_finalize
)
```

之后由 `KVConnector.finalize_step()` 补上 `wait_for_save()` 与 `clear_connector_metadata()`。

这是高级能力之间交互的典型例子：

```text
Speculative decoding 改变 target/draft forward 顺序；
KV transfer 必须推迟 finalize；
否则 draft model 的 KV save 可能错过 connector metadata。
```

---

## 10. 高级能力之间的组合关系

这些能力不是完全独立的，代码里有不少组合 hook。

### 10.1 LoRA + Multimodal

LoRA 不只挂语言模型，也可以挂多模态 tower / connector。

配置：

```text
LoRAConfig.enable_tower_connector_lora
```

执行 hook：

```text
set_active_mm_loras()
  → TOWER LoRA mapping
  → CONNECTOR LoRA mapping
  → model.embed_multimodal() / connector forward
```

`LoRAConfig.verify_with_model_config()` 会拒绝 `enable_tower_connector_lora` 与 `mm_encoder_tp_mode="data"` 的组合。

### 10.2 Spec Decode + Compilation

spec 相关的 cudagraph 规划通过 `VllmConfig` 的查询长度映射与 `speculator.init_cudagraph_manager(cudagraph_mode)` 协同；draft 的 cudagraph 计划由 speculator 自己管理，target 侧仍走 `ModelCudaGraphManager`。

动态 speculative decoding 在 MoE + DP 场景会被 `_maybe_disable_dynamic_sd_for_data_parallel()` 关闭，避免 DP rank 之间 K 不一致。

### 10.3 Spec Decode + KV Transfer

Spec decode 会推迟 KV connector finalize（见 9.7），并在 `sample_tokens()` 之后由 `finalize_step()` 收尾。

### 10.4 Multimodal + Compilation

`CompilationConfig` 有 multimodal encoder 相关开关：

```text
compile_mm_encoder
cudagraph_mm_encoder
encoder_cudagraph_token_budgets
encoder_cudagraph_max_vision_items_per_batch
encoder_cudagraph_max_frames_per_batch
```

执行时，`EncoderRunner.execute_mm_encoder()` 会在 encoder cudagraph manager 可用时优先走 graph：

```python
cudagraph_output = (
    cg_manager.execute(mm_kwargs_batch)
    if cg_manager is not None
    and cg_manager.is_captured()
    and cg_manager.supports_batch(modality, mm_kwargs_batch)
    else None
)
```

`EncoderRunner.has_cudagraph()` / `capture()` 由 `GPUModelRunner.capture_model()` 驱动。

### 10.5 LoRA + Compilation

LoRA 有 cudagraph warmup / active LoRA specialization 相关逻辑。

`LoRAModelRunnerMixin` 提供 dummy LoRA context：

```text
maybe_setup_dummy_loras()
maybe_select_dummy_loras()
maybe_dummy_run_with_lora()
maybe_remove_all_loras()
```

`GPUModelRunner` 用 `get_lora_capture_cases(lora_config, compilation_config)` 生成需要 capture 的 active LoRA 数量集合（`lora_capture_cases`）。

用途是：

```text
CUDA graph capture / warmup 时模拟 active LoRA；
避免运行时第一次遇到 LoRA batch 才初始化相关 buffer / graph。
```

### 10.6 其他新配置的挂接点

```text
AuxOutputConfig：AuxOutputWorkerConnector（vllm/distributed/aux_output_connector/worker.py），
  ModelRunner 在 begin_step / prepare_output / close 阶段调用；
WatermarkConfig：采样阶段包装 sampler（GPUWatermarkSampler），
  VllmConfig 用 _check_supports_watermarking() 校验兼容性；
EngramConfig：VllmConfig._resolve_and_verify_engram_config() 做解析与校验；
ECEventsConfig / ECTransferConfig / EncoderCacheManagerConfig：
  encoder cache 事件发布、跨实例传输与自定义 manager；
WatchdogConfig：start_watch_dog()（vllm/utils/watch_dog.py）
  在 EngineCoreProc 与 MultiprocExecutor 中启动；
WeightTransferConfig：VllmConfig._verify_direct_reload_compat() 校验
  与 reload 模式的兼容性；
LoggingConfig：EngineArgs.create_logging_config() 后交给 configure_logging_if_needed()。
```

---

## 11. 高级 hook 和模型加载的边界

容易混淆的一点是：不是所有高级能力都在“加载权重”阶段生效。

可以这样分：

```text
LoRA：
  模型加载后包装 layer；adapter 权重按请求动态加载。

Multimodal：
  模型类需要支持多模态；主要在输入准备阶段跑 encoder 并合并 embeddings。

Speculative decoding：
  VllmConfig post_init 生成 speculator 配置；ModelRunner init 创建 speculator；模型加载后加载 drafter；执行阶段做 draft/verify/rejection。

Compilation：
  配置 post_init 决定 backend/pass/graph sizes；加载后接 stock compile 或 graph manager；forward 时通过 context 选择 runtime mode。

KV Transfer：
  配置决定 connector；调度输出携带 metadata；forward 周期里 load/save KV；输出 KVConnectorOutput 回给 Scheduler。
```

如果只看 `model_loader.load_model()`，只能看到 base model 的加载。高级能力通常在它前后插入：

```text
before load_model：VllmConfig post_init 归一化高级配置；
inside load_model：模型类可能接收 vllm_config，并据此构造支持高级能力的模块；
after load_model：LoRA、speculator、stock compile、graph manager 准备；
execute_model：多模态、LoRA mapping、spec decoding、KV transfer 真正参与 batch。
```

---

## 12. 容易疑惑的点

### 12.1 高级 Config 是否一定影响模型结构？

不一定。

```text
LoRAConfig 的 target_modules / max_loras 会影响 LoRA wrapper；
SpeculativeConfig 的 EAGLE3 / DFLASH / DSPARK 会影响 hidden state 输出；
CompilationConfig 会影响 compiled graph；
KVTransferConfig 返回空编译因子，不影响计算图；
MultiModalConfig 只有部分 encoder 相关字段影响 encoder 计算图。
```

### 12.2 LoRA adapter 权重是在主模型加载时一起加载吗？

不是。

主模型加载后只是安装 LoRA manager 和 LoRA wrapper。具体 adapter 通常由请求侧 `LoRARequest` 触发，`WorkerLoRAManager` 动态加载和缓存。

### 12.3 多模态是不是一定走 input_ids？

不是。

多模态 decoder-only 模型通常会把文本 token 和多模态 embedding 统一成 `inputs_embeds`，再进入 forward（`EncoderRunner.get_inputs_embeds()`）。

### 12.4 Speculative decoding 的 draft model 是在哪里加载的？

不是在主模型 `get_model_loader()` 那一步一起加载，而是在 target model 加载后：

```python
if isinstance(self.speculator, DraftModelSpeculator):
    self.speculator.load_model(self.model)
```

### 12.5 CompilationConfig 是不是只控制 torch.compile？

不是。

它同时控制：

```text
torch.compile backend；
vLLM custom Inductor backend；
custom ops；
Inductor passes；
CUDA graph full / piecewise capture；
multimodal encoder compile / cudagraph。
```

### 12.6 KVTransferConfig 为什么编译因子为空？

因为它不改变从 input ids / embeddings 到 hidden states 的计算图。它影响 KV cache 的传输协议、存储位置和 runtime metadata，而不是模型数学结构。

### 12.7 为什么有些 hook 在最后一个 PP rank？

speculator 当前只在最后一个 PP rank 创建：

```python
if self.speculative_config is not None:
    if self.is_last_pp_rank:
        self.speculator = init_speculator(...)
```

因为 draft / rejection / sampling 通常需要最终 hidden states / logits，而这些只在最后一个 PP stage 完整可见。

---

## 13. 总结

高级能力挂到 vLLM 的主链路可以压缩成：

```text
用户参数
  → 子 Config
  → VllmConfig post_init（平台钩子 + 模型配置钩子 + 组合校验）
  → compile_factors / 编译缓存 key
  → ModelRunner 初始化能力对象
  → base model load_model()
  → after-load wrapper / speculator / manager
  → execute_model 输入准备 hook
  → forward context hook
  → sample / connector / output hook
```

如果只记住一句话：

```text
vLLM 的高级能力不是直接塞进模型 forward，而是先通过 Config 变成可校验、可参与编译因子、可分发的运行时协议，再由 ModelRunner 在加载、输入准备、forward 和采样阶段逐点挂接。
```

再压缩成最小心智模型：

```text
LoRA：模型加载后装 wrapper，batch 执行时切 active adapter；
Multimodal：输入阶段跑 EncoderRunner，把多模态输出合进 inputs_embeds；
Spec Decode：配置阶段生成 speculator 配置，运行时创建 speculator 并做验证采样；
Compilation：加载后接 stock compile / graph manager，forward 时按 batch 选择 runtime mode；
KV Transfer：调度输出携带 metadata，forward 周期里异步传 KV 并回传 connector output。
```
