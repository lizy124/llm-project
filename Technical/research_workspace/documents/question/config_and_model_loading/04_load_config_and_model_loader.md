# 04. LoadConfig 如何决定模型加载方式？

源码位置：

- `vllm/config/load.py`
- `vllm/model_executor/model_loader/__init__.py`
- `vllm/model_executor/model_loader/base_loader.py`
- `vllm/model_executor/model_loader/default_loader.py`
- `vllm/model_executor/model_loader/dummy_loader.py`
- `vllm/model_executor/model_loader/sharded_state_loader.py`
- `vllm/model_executor/model_loader/tensorizer_loader.py`
- `vllm/model_executor/model_loader/ipc_weight_cache_loader.py`
- `vllm/model_executor/model_loader/runai_streamer_loader.py`
- `vllm/model_executor/model_loader/modelexpress_loader.py`
- `vllm/model_executor/model_loader/utils.py`
- `vllm/model_executor/model_loader/weight_utils.py`
- `vllm/model_executor/model_loader/reload/`
- `vllm/v1/worker/gpu/model_runner.py`

本问题关注：`LoadConfig` 如何描述“权重从哪里来、用什么格式读、读到什么设备、是否使用特殊加载器”；`get_model_loader()` 如何把 `load_format` 映射成具体 loader；默认 loader 如何查找 safetensors / PyTorch / npcache / Mistral 权重；特殊 loader 如何处理 dummy、sharded state、tensorizer、IPC weight cache、Run:ai Streamer、ModelExpress 等加载路径。

---

## 1. 一句话回答

`LoadConfig` 不直接加载权重，它负责把“加载策略”写进配置；真正执行时，Worker / ModelRunner 通过 `get_model_loader(load_config)` 选择一个 `BaseModelLoader` 子类，再由这个 loader 完成模型实例化、权重文件准备、权重迭代、`model.load_weights()` 和加载后处理。

主链路是：

```text
Worker.load_model()
  → ModelRunner.load_model()
  → get_model_loader(load_config)
  → BaseModelLoader 子类
  → loader.load_model(vllm_config, model_config)
  → loader.create_model()
  → initialize_model()
  → loader.load_weights(model, model_config)
  → model.load_weights(weights_iterator)
  → process_weights_after_loading()
  → model.eval()
```

所以：

```text
LoadConfig 是加载策略；
get_model_loader 是策略分发器；
BaseModelLoader.load_model 是通用加载骨架；
DefaultModelLoader / 特殊 loader 是具体权重读取实现；
模型自己的 load_weights() 是参数名映射和张量落位的最终入口。
```

---

## 2. LoadConfig 关心什么

`LoadConfig` 定义在 `vllm/config/load.py`，由 `@config` 装饰成 pydantic dataclass。

核心字段可以分成几类。

### 2.1 加载格式：load_format

```python
load_format: str | LoadFormats = "auto"
```

它决定最终选择哪个 loader，以及默认 loader 内部应该用哪类权重文件。

当前 `LoadFormats` 类型（定义在 `vllm/model_executor/model_loader/__init__.py`）包括：

```text
auto
hf
dummy
fastsafetensors
instanttensor
ipc_cache
mistral
modelexpress
npcache
pt
runai_streamer
runai_streamer_sharded
safetensors
sharded_state
tensorizer
```

`load_format` 会被 validator 转成小写：

```python
@field_validator("load_format", mode="after")
def _lowercase_load_format(cls, load_format: str) -> str:
    return load_format.lower()
```

方法：`LoadConfig._lowercase_load_format`

所以命令行里写 `SAFETENSORS`、`Safetensors`，最后都会变成 `safetensors`。

### 2.2 权重来源：download_dir / ignore_patterns

```python
download_dir: str | None = None
ignore_patterns: list[str] | str = Field(default_factory=lambda: ["original/**/*"])
```

含义是：

```text
download_dir：远端 Hugging Face / ModelScope 权重下载到哪里；
ignore_patterns：下载或查找时忽略哪些文件，默认跳过 original/**/*。
```

`ignore_patterns` 不为空且不是默认值时，会打印日志：

```python
logger.info(
    "Ignoring the following patterns when downloading weights: %s",
    ignore_patterns,
)
```

方法：`LoadConfig._validate_ignore_patterns`

### 2.3 safetensors 读取策略

相关字段：

```python
safetensors_load_strategy: SafetensorsLoadStrategy | None = None
safetensors_prefetch_num_threads: int = 8
safetensors_prefetch_block_size: int = 16 * 1024 * 1024
```

`safetensors_load_strategy` 的类型是 `Literal["lazy", "eager", "prefetch", "torchao"]`，支持：

```text
None：默认 lazy mmap；如果检测到 NFS 且 checkpoint 能放进可用内存的 90%，可能自动 prefetch；
lazy：明确使用 mmap lazy loading，不做 NFS auto-prefetch；
eager：先整体读入 CPU 内存，适合网络文件系统；
prefetch：先把 checkpoint 读进 OS page cache；
torchao：用于 torchao 量化 safetensors 的重建，需要 torchao >= 0.14.0。
```

这个字段不会在 `LoadConfig` 里执行读取，它会传给 `safetensors_weights_iterator()`。

方法：`DefaultModelLoader._get_weights_iterator`

### 2.4 其他加载行为字段

```python
use_tqdm_on_load: bool = True
release_weight_page_cache: bool = False
shuffle_safetensors_files: bool = False
```

含义是：

```text
use_tqdm_on_load：加载时是否显示 tqdm 进度条；
release_weight_page_cache：所有 worker 加载完后用 posix_fadvise(POSIX_FADV_DONTNEED) 释放本地 checkpoint 的 page cache；
shuffle_safetensors_files：按分布式 rank 随机打乱 safetensors 文件的读取顺序，降低 I/O 争抢。
```

### 2.5 loader 额外配置

```python
model_loader_extra_config: dict | TensorizerConfig = Field(default_factory=dict)
```

它是给具体 loader 的扩展参数，不同 loader 接受的 key 不一样。

例如默认 loader 只接受：

```text
enable_multithread_load
num_threads
enable_weights_track
```

方法：`DefaultModelLoader.__init__`

另外，如果启用 `enable_multithread_load`，当前实现只允许默认 lazy safetensors 策略；当 `safetensors_load_strategy` 不是 `None` 或 `lazy` 时会直接报错，避免用户配置被静默忽略。

`ShardedStateLoader` 只接受：

```text
pattern
```

方法：`ShardedStateLoader.__init__`

`RunaiModelStreamerLoader` 接受：

```text
distributed
concurrency
memory_limit
```

方法：`RunaiModelStreamerLoader.__init__`

`IpcWeightCacheLoader` 接受：

```text
socket_path
socket_dir
fallback
connect_timeout_s
state_timeout_s
```

（另外内部还会读取 `is_draft`。）方法：`IpcWeightCacheLoader.__init__`

`TensorizerLoader` 使用 `tensorizer_config`，并拒绝让用户覆盖 `device`、`dtype`、`mode`。

方法：`TensorizerLoader.__init__`、`validate_config`、`BLACKLISTED_TENSORIZER_ARGS`

### 2.6 加载设备和 PyTorch map_location

```python
device: str | None = None
pt_load_map_location: str | dict[str, str] = "cpu"
```

区别是：

```text
device：模型权重最终加载到哪个 device；默认跟 device_config.device 一致。
pt_load_map_location：torch.load 读取 .pt / .bin 时用的 map_location。
```

在通用加载骨架里，最终加载设备这样确定：

```python
load_device = (
    device_config.device if load_config.device is None else load_config.device
)
target_device = torch.device(load_device)
```

方法：`BaseModelLoader.load_model`

在 PyTorch 权重 iterator 里，`pt_load_map_location` 会传给 `pt_weights_iterator()` 或 `multi_thread_pt_weights_iterator()`。

方法：`DefaultModelLoader._get_weights_iterator`

---

## 3. Worker 侧什么时候使用 LoadConfig

V1 GPU 主路径中，模型加载发生在 `GPUModelRunner.load_model()`。

核心代码：

```python
if model is None and load_dummy_weights:
    self.load_config.load_format = "dummy"
model_loader = get_model_loader(self.vllm_config.load_config)
self.model = model or model_loader.load_model(
    vllm_config=self.vllm_config,
    model_config=self.vllm_config.model_config,
)
```

方法：`vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.load_model`

这说明：

```text
LoadConfig 在 Engine / Worker 初始化阶段已经构造好；
真正模型加载时，ModelRunner 读取 vllm_config.load_config；
如果外部要求 load_dummy_weights，会临时把 load_format 改成 dummy；
然后统一走 get_model_loader()。
```

CPU 侧的 `StandaloneModelRunner.load_model` 也保留了 `load_dummy_weights` 分支。

---

## 4. get_model_loader 如何选择 loader

`get_model_loader_cls()` 负责查表，`get_model_loader()` 负责实例化。

```python
def get_model_loader_cls(load_config: LoadConfig) -> type[BaseModelLoader]:
    load_format = load_config.load_format
    if load_format not in _LOAD_FORMAT_TO_MODEL_LOADER:
        raise ValueError(f"Load format `{load_format}` is not supported")
    return _LOAD_FORMAT_TO_MODEL_LOADER[load_format]


def get_model_loader(load_config: LoadConfig) -> BaseModelLoader:
    return get_model_loader_cls(load_config)(load_config)
```

函数：`get_model_loader_cls`、`get_model_loader`

映射表 `_LOAD_FORMAT_TO_MODEL_LOADER` 是：

```text
auto                   → DefaultModelLoader
hf                     → DefaultModelLoader
safetensors            → DefaultModelLoader
fastsafetensors        → DefaultModelLoader
instanttensor          → DefaultModelLoader
pt                     → DefaultModelLoader
npcache                → DefaultModelLoader
mistral                → DefaultModelLoader
dummy                  → DummyModelLoader
ipc_cache              → IpcWeightCacheLoader（别名 IpcModelLoader）
sharded_state          → ShardedStateLoader
runai_streamer_sharded → ShardedStateLoader
runai_streamer         → RunaiModelStreamerLoader
tensorizer             → TensorizerLoader
modelexpress           → ModelExpressModelLoader
```

所以 `LoadConfig.load_format` 分两层起作用：

```text
第一层：选择 loader 类；
第二层：如果选中 DefaultModelLoader，再决定它内部查什么文件、用什么 iterator。
```

---

## 5. 对外统一入口 get_model()

`get_model()` 是一个便捷入口：

```python
def get_model(*, vllm_config, model_config=None, prefix="", load_config=None):
    loader = get_model_loader(load_config or vllm_config.load_config)
    if model_config is None:
        model_config = vllm_config.model_config
    return loader.load_model(
        vllm_config=vllm_config, model_config=model_config, prefix=prefix
    )
```

函数：`vllm/model_executor/model_loader/__init__.py` 的 `get_model`

它做了三件事：

```text
1. 从 load_config 或 vllm_config.load_config 里取加载策略；
2. 从 vllm_config.model_config 里取模型配置；
3. 调用 loader.load_model()。
```

CPU runner、spec decode draft model、隐藏状态提取等路径会直接用 `get_model()`；GPU 主路径通常显式调用 `get_model_loader()`。

---

## 6. BaseModelLoader.load_model 的通用骨架

`BaseModelLoader` 是所有 loader 的抽象基类。

它要求子类实现：

```python
def download_model(self, model_config: ModelConfig) -> None

def load_weights(self, model: nn.Module, model_config: ModelConfig) -> None
```

方法：`BaseModelLoader.download_model`、`BaseModelLoader.load_weights`

此外还提供若干可覆写的通用能力：

```text
create_model()：initialize_model() + 记录加载信息
get_all_weights()：按 checkpoint 名称迭代权重；基类默认抛 NotImplementedError
reload_model()：用 get_all_weights() 就地重载权重
on_sleep() / on_wake_up()：sleep mode 前后的生命周期钩子
get_external_weight_memory()：外部进程持有的权重显存，默认 0
```

方法：`BaseModelLoader.create_model`、`BaseModelLoader.get_all_weights`、`BaseModelLoader.reload_model`、`BaseModelLoader.on_sleep`、`BaseModelLoader.on_wake_up`、`BaseModelLoader.get_external_weight_memory`

通用 `load_model()` 流程是：

```python
with set_default_torch_dtype(model_config.dtype):
    with target_device:
        model = self.create_model(...)

    if direct_reload_enabled():
        track_loaded_params(model)
    self.load_weights(model, model_config)

    gc.collect()
    torch.accelerator.empty_cache()

    if _has_online_quant(model):
        finalize_layerwise_processing(model, model_config)

    process_weights_after_loading(model, model_config, target_device)

model = model.eval()
bind_model_loader(model, self)
return model
```

方法：`BaseModelLoader.load_model`

`create_model()` 内部是：

```python
model = initialize_model(vllm_config=..., model_config=..., prefix=...)
log_online_quantization(vllm_config)
log_model_inspection(model)
return model
```

方法：`BaseModelLoader.create_model`

可以拆成五步：

```text
1. 设置默认 dtype；
2. 在目标 device 上 instantiate 模型结构；
3. 调用具体 loader 的 load_weights() 读权重；
4. 对在线量化做 layerwise finalize，并调用 process_weights_after_loading() 做加载后处理；
5. 返回 eval() 模型，并把它绑定到当前 loader。
```

注意：

```text
BaseModelLoader 负责“骨架”；
子类 loader 负责“权重来源和读取方式”；
模型类自己的 load_weights() 负责“参数名匹配和张量切片落位”。
```

---

## 7. initialize_model 如何实例化模型

`initialize_model()` 定义在 `vllm/model_executor/model_loader/utils.py`。

主路径：

```python
if model_class is None:
    model_class, _ = get_model_architecture(model_config)

model_class = as_expert_substitution_model(model_class, model_config)

if vllm_config.quant_config is not None:
    configure_quant_config(vllm_config.quant_config, model_class)

with set_current_vllm_config(vllm_config, check_compile=True, prefix=prefix):
    model = model_class(vllm_config=vllm_config, prefix=prefix)
    record_metadata_for_reloading(model)
    return model
```

函数：`initialize_model`

这说明模型类不是由 `LoadConfig` 决定的，而是由 `ModelConfig` / Hugging Face config / registry 决定的。当前实现还保留了 old-style out-of-tree 模型类的兼容分支：如果构造函数不同时接受 `vllm_config` 和 `prefix`，会根据旧参数名尝试组装 kwargs 并打印弃用警告。

模型类解析链路是：

```text
model_config.hf_config.architectures
  → model_config.registry.resolve_model_cls(...)
  → get_model_architecture()
  → convert_model_cls()
  → model_class
```

函数：`_get_model_architecture`、`get_model_architecture`、`convert_model_cls`

如果请求 embedding / classify，会在解析后包装模型类：

```text
convert_type == embed    → as_embedding_model(model_cls)
convert_type == classify → as_seq_cls_model(model_cls)
```

函数：`convert_model_cls`

所以要区分：

```text
ModelConfig 决定加载哪个模型结构；
LoadConfig 决定权重如何读取。
```

---

## 8. DefaultModelLoader 支持哪些 load_format

`DefaultModelLoader` 是最常见 loader。

它处理这些格式：

```text
auto
hf
safetensors
fastsafetensors
instanttensor
pt
npcache
mistral
```

这些格式都走同一个 loader，但在 `_prepare_weights()` 和 `_get_weights_iterator()` 中分支。

---

## 9. DefaultModelLoader 第一阶段：准备权重文件

入口：`DefaultModelLoader._prepare_weights`

返回：

```text
hf_folder：本地权重目录；
hf_weights_files：实际要读的权重文件列表；
use_safetensors：后续是否按 safetensors 读取；
index_file：当前格式对应的 safetensors index 文件名。
```

### 9.1 ModelScope / 本地目录判断

```python
model_name_or_path = (
    maybe_download_from_modelscope(model_name_or_path, revision)
    or model_name_or_path
)
is_local = os.path.isdir(model_name_or_path)
```

含义：

```text
如果 ModelScope 可处理，先尝试 ModelScope；
否则保留原始 model path / HF repo id；
如果是本地目录，直接查本地文件；
如果不是本地目录，后续从 HF 下载。
```

### 9.2 auto 会先判断 Mistral 官方格式

```python
if load_format == "auto":
    load_format = (
        "mistral"
        if len(list_filtered_repo_files(... allow_patterns=["consolidated*.safetensors"])) > 0
        else "hf"
    )
```

也就是说：

```text
auto 不只是 safetensors 优先；
auto 会先看是否存在 consolidated*.safetensors；
如果有，按 Mistral 官方 consolidated 格式处理；
否则按 hf 格式处理。
```

### 9.3 不同格式对应不同 allow_patterns

核心分支：

```text
hf                            → *.safetensors, *.bin
safetensors/fast/instant      → *.safetensors
mistral                       → consolidated*.safetensors，index 为 consolidated.safetensors.index.json
pt                            → *.pt
npcache                       → *.bin
```

如果 `fall_back_to_pt` 为真且当前不是 safetensors 路径，还会追加：

```python
allow_patterns += ["*.pt"]
```

注意当前实现不会给显式 safetensors 格式追加 `.pt`，否则会把 `.pt` 当成 safetensors 打开。

如果 `allow_patterns_overrides` 不为空，则完全使用模型指定的 pattern。

`fall_back_to_pt` 默认来自模型对象：

```python
fall_back_to_pt=getattr(model, "fall_back_to_pt_during_load", True)
```

方法：`DefaultModelLoader.get_all_weights`

所以某些模型可以通过自身属性禁止或允许 fallback 到 `.pt`。

### 9.4 远端下载或本地查找

非本地路径会调用：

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

本地路径则直接使用：

```python
hf_folder = model_name_or_path
```

如果给了 `subfolder`，会在 `hf_folder` 上继续拼接子目录。

### 9.5 按 pattern 找到第一组可用权重

```python
for pattern in allow_patterns:
    hf_weights_files += glob.glob(os.path.join(hf_folder, pattern))
    ...
    if len(hf_weights_files) > 0:
        if pattern.endswith(".safetensors"):
            use_safetensors = True
        break
```

关键点：

```text
不是把所有 pattern 的文件都混在一起读；
而是按 allow_patterns 顺序找，找到第一批非空文件就停止。
```

例如 `hf`：

```text
先找 *.safetensors；
找到了就读 safetensors；
没找到才找 *.bin；
如果 fall_back_to_pt，还可能找 *.pt。
```

当 safetensors 文件在子目录里、而本地缺少 index 时，当前实现会触发 `download_safetensors_index_file_from_hf()`，再用 `get_safetensors_files_in_index()` 从 index 反查文件。

### 9.6 safetensors 去重和 index 过滤

如果使用 safetensors，且没有 `allow_patterns_overrides`：

```python
hf_weights_files = filter_duplicate_safetensors_files(
    hf_weights_files, hf_folder, index_file
)
```

原因是有些模型目录里同时存在：

```text
model-00001-of-000xx.safetensors
model.safetensors.index.json
consolidated.safetensors
```

如果混读，可能重复加载或加载错误，所以需要按 index 文件过滤。

如果不是 safetensors：

```python
hf_weights_files = filter_files_not_needed_for_inference(hf_weights_files)
```

它会过滤掉 optimizer、training state 等推理不需要的文件。最后如果文件列表为空，会抛 `Cannot find any model weights with ...`。

---

## 10. DefaultModelLoader 第二阶段：选择权重 iterator

入口：`DefaultModelLoader._get_weights_iterator`

它会先调用 `_prepare_weights()`，再根据格式返回不同 iterator。中间还会插入两类过滤：

```text
mm_encoder_only：按 language model 前缀跳过纯 LM shard；
is_unused_weight：按模型声明的规则跳过不需要的 safetensors shard。
```

如果启用 `release_weight_page_cache`，还会用 `record_checkpoint_files()` 记下需要释放 page cache 的文件。

### 10.1 npcache

```python
if self.load_config.load_format == "npcache":
    weights_iterator = np_cache_weights_iterator(...)
```

限制：

```text
npcache 当前只支持 *.bin checkpoint。
```

代码中有 `assert use_safetensors is False`。

### 10.2 safetensors / fastsafetensors / instanttensor

如果 `use_safetensors` 为真：

```text
fastsafetensors → fastsafetensors_weights_iterator()
instanttensor   → instanttensor_weights_iterator()
其他            → safetensors_weights_iterator() 或 multi_thread_safetensors_weights_iterator()
```

其中普通 safetensors 会接收：

```text
use_tqdm_on_load
safetensors_load_strategy
local_expert_ids
safetensors_prefetch_num_threads
safetensors_prefetch_block_size
shuffle_safetensors_files
```

`instanttensor` 还会读取当前 `engram_config.cpu_offload`，决定是否把 Engram 权重放在 CPU。

### 10.3 PyTorch bin / pt

如果不是 safetensors：

```text
enable_multithread_load=True  → multi_thread_pt_weights_iterator()
否则                          → pt_weights_iterator()
```

这里会使用：

```text
pt_load_map_location
```

用于 `torch.load()` 的 `map_location`。

### 10.4 权重名前缀

最后统一加 prefix：

```python
return ((source.prefix + name, tensor) for (name, tensor) in weights_iterator)
```

这让 secondary weights 或子模块加载时可以把权重名挂到某个前缀下。

---

## 11. DefaultModelLoader 第三阶段：主权重和 secondary weights

`get_all_weights()` 会先读主权重，再读模型声明的 secondary weights。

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

secondary_weights = getattr(model, "secondary_weights", ())
for source in secondary_weights:
    yield from self._get_weights_iterator(source)
```

方法：`DefaultModelLoader.Source`、`DefaultModelLoader.get_all_weights`

这说明模型实现可以影响 loader 行为：

```text
fall_back_to_pt_during_load：是否允许 fallback 到 .pt；
allow_patterns_overrides：强制只按模型指定 pattern 查权重；
is_unused_checkpoint_weight：声明哪些 checkpoint 权重不需要加载；
secondary_weights：额外加载第二组权重，并可带 prefix。
```

---

## 12. DefaultModelLoader 第四阶段：load_weights

入口：`DefaultModelLoader.load_weights`

核心代码：

```python
if model_config.quantization == "torchao":
    quant_config = get_quant_config(model_config, self.load_config)
    if quant_config.is_checkpoint_torchao_serialized and torchao_version_at_least("0.15.0"):
        self.load_config.safetensors_load_strategy = "torchao"

self._init_ep_weight_filter(model, model_config)
self._init_mm_encoder_only_weight_filter(model, model_config)
loaded_weights = model.load_weights(self.get_all_weights(model_config, model))
```

这里有三个关键点。

### 12.1 torchao 可能改写 safetensors 策略

如果是 torchao checkpoint，并且 `torchao_version_at_least("0.15.0")`，loader 会把：

```text
safetensors_load_strategy = torchao
```

这样底层 safetensors iterator 会按 torchao tensor subclass 方式重建权重。

### 12.2 EP weight filter 会提前跳过非本地 expert 权重

`_init_ep_weight_filter()` 会在这些条件都满足时计算本 rank 需要的 expert ids：

```text
model_config.is_moe
enable_expert_parallel
enable_ep_weight_filter
```

它按 `ep_size = dp_size * pcp_size * tp_size`、`ep_rank = dp_rank * pcp_size * tp_size + pcp_rank * tp_size + tp_rank` 计算 EP 位置。

启用 EPLB 时：

```text
enable_elastic_ep 为真：直接返回，不做过滤；
否则先检查模型的 (num_logical_experts, num_physical_experts) 是否等于 (num_experts, num_experts + num_redundant_experts)；
布局不匹配则放弃过滤；
匹配则用 compute_eplb_local_expert_ids() 计算本 rank 的 expert ids。
```

否则用 `compute_local_expert_ids()`。

结果保存在：

```python
self.local_expert_ids
```

然后传给 `safetensors_weights_iterator()` 或 `instanttensor_weights_iterator()`。

含义是：

```text
MoE + Expert Parallel 下，每个 rank 可以只读取自己负责的 expert 权重，减少 IO 和内存压力。
```

### 12.3 strict 权重检查

加载后会根据 `loaded_weights` 检查哪些参数没有从 checkpoint 初始化：

```python
weights_to_load = {name for name, _ in model.named_parameters()}
weights_not_loaded = weights_to_load - loaded_weights
if weights_not_loaded:
    raise ValueError(...)
```

方法：`DefaultModelLoader.track_weights_loading`

默认只对非量化模型启用：

```python
default_enable_weights_track = (
    model_config.quantization is None and loaded_weights is not None
)
```

也可以用 `model_loader_extra_config.enable_weights_track` 覆盖。

`track_weights_loading()` 还会：

```text
把 StackedColumnParallelLinear 缺失的 shard 补进待加载集合；
对已量化模型，跳过 online quantization 参数、KV-cache 量化参数、空占位参数，以及 _CONFIG_BUILT_PARAMS（如 input_scale_ub）。
```

---

## 13. DummyModelLoader：不读真实权重

`dummy` 格式映射到 `DummyModelLoader`。

它的 `download_model()` 什么都不做：

```python
def download_model(self, model_config):
    pass
```

`load_weights()` 会遍历模型模块：

```python
for layer in model.modules():
    info = get_layerwise_info(layer)
    if info.can_load():
        self._process_online_quant_layer(layer, info)
    else:
        for name, tensor in get_layer_tensors(layer).items():
            if name not in layer._non_persistent_buffers_set:
                initialize_single_dummy_weight(tensor, name=name)
```

方法：`DummyModelLoader.load_weights`、`DummyModelLoader._process_online_quant_layer`

用途：

```text
profile / benchmark / 内存评估；
只需要模型结构和随机参数；
不需要访问真实 checkpoint。
```

注意：`DummyModelLoader.__init__` 会拒绝任何 `model_loader_extra_config`。

如果 `load_dummy_weights=True`，GPU ModelRunner 会直接把 `load_format` 改成 `dummy`。

---

## 14. ShardedStateLoader：每个 TP rank 只读自己的 shard

`sharded_state` 和 `runai_streamer_sharded` 都映射到 `ShardedStateLoader`。

文件名模式有两种：

```python
TP_ONLY_PATTERN = "model-rank-{rank}-part-{part}.safetensors"
PP_AND_TP_PATTERN = "model-pp-{pp_rank}-tp-{tp_rank}-part-{part}.safetensors"
```

当 PP world size > 1 时默认使用 `PP_AND_TP_PATTERN`，否则使用 `TP_ONLY_PATTERN`。

可以通过：

```text
model_loader_extra_config.pattern
```

覆盖。允许的占位符只有 `pp_rank`、`tp_rank`、`rank`、`part`。

方法：`ShardedStateLoader._get_default_pattern`、`ShardedStateLoader._render_default_pattern`

### 14.1 查找本 rank 文件

加载时先准备目录：

```python
model_weights = model_config.model
if model_weights_override := model_config.model_weights:
    model_weights = model_weights_override
local_model_path = self._prepare_weights(model_weights, model_config.revision)
```

`_prepare_weights()` 对 S3 路径或本地目录直接返回，否则按 `*.safetensors` 从 HF 下载。

随后渲染本 rank 的 pattern：

```python
rendered_pattern = ShardedStateLoader._render_default_pattern(self.pattern, part="*")
```

如果是 S3，会用 `s3_glob()`；否则用本地 `glob.glob()`。

找不到就报错：

```text
only pre-sharded checkpoints are currently supported
```

### 14.2 直接 copy 到 state_dict

```python
state_dict = self._filter_subtensors(model.state_dict())
for key, tensor in self.iterate_over_files(filepaths):
    param_data = state_dict[key].data
    ...
    param_data.copy_(tensor)
    state_dict.pop(key)
```

`_filter_subtensors()` 会去掉与其他 tensor 共享存储的子 tensor，避免同一块内存被重复写。

最后如果还有没加载的参数：

```python
if state_dict:
    raise ValueError(f"Missing keys {tuple(state_dict)} in loaded state!")
```

`iterate_over_files()` 在 `load_format == "runai_streamer_sharded"` 时使用 `runai_safetensors_weights_iterator(paths, True)`，否则用 `safetensors.torch.safe_open()` 逐个读。

它和 DefaultModelLoader 的主要差异是：

```text
DefaultModelLoader：读取完整或 HF shard checkpoint，再由模型 load_weights 做 TP 切片/映射；
ShardedStateLoader：checkpoint 已经按 rank 预切好，每个 worker 只读自己的 state dict shard。
```

---

## 15. TensorizerLoader：tensorizer 序列化格式

`tensorizer` 格式映射到 `TensorizerLoader`。

初始化时会从 `model_loader_extra_config` 构造 `TensorizerConfig`：

```python
if isinstance(load_config.model_loader_extra_config, TensorizerConfig):
    self.tensorizer_config = load_config.model_loader_extra_config
else:
    validate_config(load_config.model_loader_extra_config)
    self.tensorizer_config = TensorizerConfig(
        **load_config.model_loader_extra_config["tensorizer_config"]
    )
```

方法：`TensorizerLoader.__init__`

它拒绝用户配置这些字段：

```text
device
dtype
mode
```

常量：`BLACKLISTED_TENSORIZER_ARGS`；校验函数：`validate_config`

原因是这些由 vLLM 自己决定。

### 15.1 TP 下按 rank 改写 URI

```python
if parallel_config.tensor_parallel_size > 1:
    self.tensorizer_config.tensorizer_uri = (
        self.tensorizer_config.tensorizer_uri % get_tensor_model_parallel_rank()
    )
```

方法：`TensorizerLoader.load_model`

也就是说 tensorizer URI 可以包含 rank 占位符。

### 15.2 vLLM tensorized 和普通 tensorizer 路径

`TensorizerLoader.load_model()` 先做 `_verify_config()`，如果是 vLLM tensorized：

```python
model = init_tensorizer_model(tensorizer_config=..., vllm_config=...)
self.load_weights(model, model_config)
return model
```

否则回落到 `BaseModelLoader.load_model()`。

`load_weights()` 内部会调用：

```python
deserialize_tensorizer_model(model, tensorizer_config)
```

否则调用：

```python
model.load_weights(self._get_weights_iterator())
```

其中 `_get_weights_iterator()` 使用 `tensorizer_weights_iterator()`。

---

## 16. IpcWeightCacheLoader：从本地权重缓存 daemon 映射权重

`ipc_cache` 格式映射到 `IpcWeightCacheLoader`（包级别还保留别名 `IpcModelLoader`）。

它的定位不是“从磁盘读权重”，而是：

```text
从本地 preload daemon 把已经后处理好的权重，通过 CUDA IPC / 共享内存映射进新引擎；
模型先在 meta device 上初始化，再装上 daemon 提供的 tensor。
```

使用前需要先用 `vllm preload` 启动 daemon。

### 16.1 状态获取与回退

`load_model()` 先做支持性检查：

```python
check_weight_cache_loader_support(vllm_config, model_config, is_draft=self.is_draft)
```

然后请求缓存状态。如果 daemon 不可用或 fingerprint 不匹配：

```text
fallback=True  → 回退到 DefaultModelLoader，load_format 改成 auto，extra_config 清空；
fallback=False → 直接抛出。
```

方法：`IpcWeightCacheLoader.load_model`、`IpcWeightCacheLoader._fallback_load`、`IpcWeightCacheLoader._fallback_load_config`

如果命中缓存，则用 `build_model_from_processed_weights()` 构建模型：

```text
在 meta device 上 initialize_model()
检查 IPC 量化支持
注册 daemon 提供的参数 / buffer / alias
在 weights_already_processed() 下执行 process_weights_after_loading()
补齐 daemon 未提供的 meta tensor
```

方法：`IpcWeightCacheLoader._build_model`、`build_model_from_processed_weights`

### 16.2 已知限制

```text
不支持独立的 load_weights()，会抛 NotImplementedError；
权重存放在外部分配里，因此不能和 CuMemAllocator 的 sleep mode 权重卸载一起用；
daemon 退出后，已映射的权重会由 CUDA driver 保活到引擎退出，但重启的 daemon 会在同一张卡上持有第二份权重。
```

方法：`IpcWeightCacheLoader.load_weights`、`IpcWeightCacheLoader._wait_for_daemon_exit`

它与 DefaultModelLoader 的关系是：`download_model()` 直接委托给一个 `load_format="auto"` 的 `DefaultModelLoader`。

---

## 17. RunaiModelStreamerLoader：用 Run:ai Streamer 读 safetensors

`runai_streamer` 格式映射到 `RunaiModelStreamerLoader`。

它可以从这些位置读 safetensors：

```text
local FS
S3
GCS
Azure Blob Storage
Hugging Face 下载后的本地缓存
```

### 17.1 extra config

支持：

```text
distributed：是否启用分布式 streamer；
concurrency：写入 RUNAI_STREAMER_CONCURRENCY；
memory_limit：写入 RUNAI_STREAMER_MEMORY_LIMIT。
```

所有值会先校验，再一次性 `os.environ.update()`，避免部分生效。

如果设置了 `AWS_ENDPOINT_URL` 但没设置 `RUNAI_STREAMER_S3_ENDPOINT`，它会补：

```python
os.environ["RUNAI_STREAMER_S3_ENDPOINT"] = aws_endpoint_url
```

### 17.2 权重读取

`_prepare_weights()` 区分对象存储 URI、本地目录和 HF 仓库；远端会用 `download_weights_from_hf()` 只拉 `*.safetensors`，再用 `list_safetensors()` 列出文件。

`_get_weights_iterator()` 会：

```text
读取 model_weights 覆盖值；
按 is_unused_checkpoint_weight 过滤 shard（对象存储用 checkpoint index 辅助）；
分布式时用 all_gather_object 在 world group 内对齐文件选择；
最后交给 runai_safetensors_weights_iterator()。
```

注意分布式 streamer 只在 `in_single_pp_stage()` 为真时启用，避免包含其他 PP stage 的 collective 挂住。

最终加载仍然是：

```python
model.load_weights(self.get_all_weights(model_config, model))
```

方法：`RunaiModelStreamerLoader._prepare_weights`、`RunaiModelStreamerLoader._get_weights_iterator`、`RunaiModelStreamerLoader.get_all_weights`、`RunaiModelStreamerLoader.load_weights`

---

## 18. ModelExpressModelLoader：外部 loader 包装层

`modelexpress` 格式映射到 `ModelExpressModelLoader`。

它本身是薄包装，会动态导入：

```python
_MODELEXPRESS_LOADER_MODULE = "modelexpress.engines.vllm.loader"
module = importlib.import_module(_MODELEXPRESS_LOADER_MODULE)
ModelExpressVllmLoader = module.MxModelLoader
return ModelExpressVllmLoader(load_config)
```

方法：`ModelExpressModelLoader._load_modelexpress_loader`

如果没安装 `modelexpress`，会抛出明确错误：

```text
Install it with `pip install modelexpress`.
```

方法：`_missing_modelexpress_error`

它的 `download_model()`、`load_weights()`、`on_sleep()`、`on_wake_up()`、`reload_model()` 都委托给外部 loader；`load_model()` 调用外部 loader 后执行 `eval()` 并 `bind_model_loader()`。

方法：`ModelExpressModelLoader.download_model`、`load_weights`、`on_sleep`、`on_wake_up`、`reload_model`、`load_model`

---

## 19. 插件如何注册自定义 loader

vLLM 支持通过 `register_model_loader()` 注册自定义加载器。

用法形态：

```python
@register_model_loader("my_loader")
class MyModelLoader(BaseModelLoader):
    ...
```

注册时会检查：

```python
if not issubclass(model_loader_cls, BaseModelLoader):
    raise ValueError("The model loader must be a subclass of `BaseModelLoader`.")
```

方法：`register_model_loader` 内部的 `_wrapper`

如果注册名已经存在，会打印 warning，并覆盖原 loader。

所以 `LoadConfig` 的 docstring 里说 “Other custom values can be supported via plugins”，具体就是通过这里扩展。

---

## 20. 权重真正如何进入模型参数

无论是哪种 loader，最终基本都会走到模型对象的：

```python
model.load_weights(weights_iterator)
```

不同 loader 提供的 iterator 形态可能不同：

```text
DefaultModelLoader：yield (weight_name, tensor)
RunaiModelStreamerLoader：yield (weight_name, tensor)
TensorizerLoader：yield (weight_name, tensor) 或直接 deserialize_tensorizer_model
IpcWeightCacheLoader：不走 load_weights，直接把已后处理 tensor 注册到 meta 模型
ShardedStateLoader：绕过 model.load_weights，直接 copy 到 state_dict
DummyModelLoader：绕过 checkpoint，初始化随机权重
```

这很重要：

```text
LoadConfig / loader 决定“读什么文件、怎么产出 tensor”；
模型实现的 load_weights() 决定“这个 tensor 应该放进哪个 parameter，以及是否需要切片、合并、跳过”。
```

例如 QKV fused 权重、MLP gate/up 投影、TP 分片、量化 scale 等，一般不是在 `LoadConfig` 里处理，而是在模型 `load_weights()` 或量化 loader 的映射逻辑里处理。

---

## 21. 加载后处理做了什么

`BaseModelLoader.load_model()` 在 `self.load_weights()` 后还会做两类后处理。

### 21.1 online quant finalize

```python
if _has_online_quant(model):
    finalize_layerwise_processing(model, model_config)
```

`_has_online_quant()` 会检查模块的 `quant_method.uses_meta_device`。

函数：`_has_online_quant`

### 21.2 process_weights_after_loading

```python
process_weights_after_loading(model, model_config, target_device)
```

函数：`vllm/model_executor/model_loader/utils.py` 的 `process_weights_after_loading`

它会：

```text
1. maybe_retie_word_embeddings()：显式 lm_head 和输入 embedding 完全相同时重新 tie；
2. direct reload 开启时记录 checkpoint layout；
3. 遍历模块，如果 quant_method 是 QuantizeMethodBase，则调用 quant_method.process_weights_after_loading(module)；
   当 quant_method.requires_device_loading 时，先用 device_loading_context() 把 CPU 参数临时搬到 target device；
   如果当前处于 weights_already_processed() 而 quant_method 不支持预处理好权重，直接报错；
4. 调用 finalize_model_weights()，children-first 地调用每个模块自己的 process_weights_after_loading()。
```

函数：`process_weights_after_loading`、`device_loading_context`、`finalize_model_weights`

如果某些参数因为 CPU offload 在 CPU 上，`device_loading_context()` 会临时把它们搬到 target device 做处理，结束后再搬回去；对 deferred attention layer，`finalize_model_weights()` 也会在设备上下文里执行它的 hook。

---

## 22. download_model 和 load_weights 的边界

所有 loader 都有 `download_model()` 和 `load_weights()`，但职责不同。

```text
download_model(model_config)：只确保权重可用，通常用于预下载或缓存准备；
load_weights(model, model_config)：在已有模型结构上真正填充参数。
```

DefaultModelLoader 的 `download_model()` 只是调用 `_prepare_weights()`（`subfolder=None`）：

```python
def download_model(self, model_config):
    self._prepare_weights(
        model_name_or_path=model_config.model,
        subfolder=None,
        revision=model_config.revision,
        fall_back_to_pt=True,
        allow_patterns_overrides=None,
    )
```

Run:ai、tensorizer、sharded loader 也都有对应的预准备逻辑；`IpcWeightCacheLoader.download_model()` 委托给 fallback 的 `DefaultModelLoader`。

这说明：

```text
下载和加载是可分离的；
但常规 Worker load_model 路径通常会直接 load_weights，必要时在其中触发下载。
```

---

## 23. 不同 load_format 的最小心智模型

```text
auto：默认推荐路径；先识别 Mistral consolidated，再按 HF 权重优先 safetensors、fallback bin/pt。

hf：DefaultModelLoader；按 *.safetensors → *.bin → 可选 *.pt 查找。

safetensors：DefaultModelLoader；只查 *.safetensors，并使用 safetensors iterator。

fastsafetensors：DefaultModelLoader；只查 *.safetensors，但使用 fastsafetensors iterator。

instanttensor：DefaultModelLoader；只查 *.safetensors，但使用 InstantTensor iterator。

pt：DefaultModelLoader；查 *.pt，使用 torch.load map_location。

npcache：DefaultModelLoader；查 *.bin，并维护 numpy cache 加速后续加载。

mistral：DefaultModelLoader；查 consolidated*.safetensors，使用 consolidated.safetensors.index.json。

dummy：DummyModelLoader；不读 checkpoint，随机初始化权重。

sharded_state：ShardedStateLoader；每个 TP rank 读取 model-rank-{rank}-part-*.safetensors，有 PP 时读取 model-pp-{pp_rank}-tp-{tp_rank}-part-*.safetensors。

runai_streamer：RunaiModelStreamerLoader；通过 Run:ai Streamer 读 safetensors。

runai_streamer_sharded：ShardedStateLoader；用 Run:ai safetensors iterator 读预分片 checkpoint。

tensorizer：TensorizerLoader；使用 CoreWeave tensorizer 序列化格式。

ipc_cache：IpcWeightCacheLoader；从本地 preload daemon 通过 IPC 映射已后处理权重，失败可回退磁盘加载。

modelexpress：ModelExpressModelLoader；委托给 modelexpress 包提供的 vLLM loader。
```

---

## 24. 容易疑惑的点

### 24.1 LoadConfig 是否决定模型架构？

不决定。

模型架构由 `ModelConfig`、HF config 的 `architectures`、vLLM model registry、`model_impl`、`convert_type` 等决定。

`LoadConfig` 决定的是：

```text
权重文件怎么找；
用哪个 loader；
用哪种 iterator；
加载到哪个 device；
是否启用特殊加载策略。
```

### 24.2 auto 是否总是 safetensors 优先？

大体上是，但更准确地说：

```text
auto 先检查 Mistral consolidated*.safetensors；
如果存在，走 mistral；
否则转成 hf；
hf 再按 *.safetensors → *.bin → 可选 *.pt 查找。
```

方法：`DefaultModelLoader._prepare_weights`

### 24.3 safetensors_load_strategy 是否影响所有格式？

不是。

它只在普通 safetensors iterator 路径里有意义：

```python
safetensors_weights_iterator(..., self.load_config.safetensors_load_strategy, ...)
```

`pt`、`npcache`、`dummy`、`sharded_state`、`ipc_cache` 等路径不使用这个字段。

### 24.4 load_format=safetensors 和 load_format=fastsafetensors 有什么区别？

它们都只查 `*.safetensors`。

区别在 iterator：

```text
safetensors      → safetensors_weights_iterator()
fastsafetensors  → fastsafetensors_weights_iterator()
instanttensor    → instanttensor_weights_iterator()
```

### 24.5 sharded_state 是否能读普通 HF checkpoint？

不能。

`ShardedStateLoader` 明确要求预分片文件：

```text
model-rank-{rank}-part-{part}.safetensors
model-pp-{pp_rank}-tp-{tp_rank}-part-{part}.safetensors
```

找不到本 rank 文件就报错。

### 24.6 为什么有些 loader 不调用 model.load_weights()？

因为权重格式已经和模型 state_dict 一一对应，或根本没有真实 checkpoint。

```text
ShardedStateLoader：直接按 key copy 到 state_dict；
DummyModelLoader：直接初始化 module 参数；
TensorizerLoader：vLLM tensorized 路径可能直接 deserialize 到模型；
IpcWeightCacheLoader：直接把 daemon 的已后处理 tensor 注册到模型。
```

### 24.7 model_loader_extra_config 可以随便传吗？

不能。

每个 loader 都会校验自己支持的 key。比如 DefaultModelLoader 遇到未知 key 会报错：

```python
unexpected_keys = set(extra_config.keys()) - allowed_keys
if unexpected_keys:
    raise ValueError(...)
```

方法：`DefaultModelLoader.__init__`

---

## 25. 总结

`LoadConfig` 到模型权重加载的主链路可以压缩成：

```text
LoadConfig(load_format, download_dir, strategy, extra_config, device, ...)
  → get_model_loader(load_config)
  → 选择 BaseModelLoader 子类
  → BaseModelLoader.load_model()
  → create_model() → initialize_model()，由 ModelConfig 决定模型类
  → loader.load_weights()
  → 准备权重文件 / 权重 iterator
  → model.load_weights() 或 loader 直接写入 state_dict / 注册 tensor
  → finalize_layerwise_processing()
  → process_weights_after_loading()
  → model.eval()
```

如果只记住一句话：

```text
LoadConfig 是权重加载策略的配置入口；它不决定模型长什么样，而是决定用哪个 loader、从哪里找权重、按什么格式读权重，以及读完后如何进入模型参数。
```

再压缩成最小心智模型：

```text
ModelConfig 决定模型结构；
LoadConfig 决定权重加载方式；
get_model_loader 决定 loader 类；
BaseModelLoader 提供通用加载骨架；
具体 loader 负责文件和 iterator；
model.load_weights() 负责参数落位。
```
