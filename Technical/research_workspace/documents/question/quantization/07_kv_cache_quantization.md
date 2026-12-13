# 07. KV cache quantization 如何工作？

源码位置：

- `vllm/config/cache.py`
- `vllm/config/quantization.py`
- `vllm/engine/arg_utils.py`
- `vllm/utils/torch_utils.py`
- `vllm/model_executor/layers/attention/attention.py`
- `vllm/model_executor/layers/quantization/kv_cache.py`
- `vllm/v1/kv_cache_interface.py`
- `vllm/v1/kv_cache_layout.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/utils.py`
- `vllm/distributed/kv_transfer/kv_connector/utils.py`

本问题只关注：KV cache quantization 本身如何表示、分配、保存 scale、计算 page size，以及它和 block table / slot mapping / prefix cache / external KV transfer 的关系。attention backend 如何选择、各 backend 支持哪些量化格式，在 `08_attention_backend_interaction.md` 中展开。

---

## 1. 一句话回答

KV cache quantization 压缩的是推理过程中产生的 **历史 K/V cache**，不是模型权重。

主链路是：

```text
--kv-cache-dtype / checkpoint KV cache metadata
  → CacheConfig.cache_dtype
  → Attention.kv_cache_dtype / kv_cache_torch_dtype
  → KVQuantMode
  → KVCacheSpec / AttentionSpec
  → KVCacheSpec.page_size_bytes
  → Worker 分配 raw KV cache bytes
  → backend customize_spec / KVCacheLayout 生成 view
  → Attention.forward() 写入本轮 K/V
  → 后续 attention 从量化 cache 读取历史 K/V
```

最小边界：

```text
权重量化：
  处理模型静态参数。

KV cache 量化：
  处理 runtime 历史 K/V 的存储格式和 scale。
```

---

## 2. 核心对象

KV cache quantization 里有四个核心对象：

```text
CacheConfig.cache_dtype：
  用户 / 模型解析后的 KV cache 存储格式。

Attention.kv_cache_dtype：
  单个 attention layer 实际使用的 cache dtype 字符串。

KVQuantMode：
  从 kv_cache_dtype 派生出的 kernel 侧枚举。

KVCacheSpec / AttentionSpec：
  KV cache 的内存账本，描述 block_size、dtype、page_size、quant mode。
```

对应关系：

```text
cache_dtype 是配置语义；
kv_cache_dtype 是 layer 语义；
KVQuantMode 是 kernel dispatch 语义；
KVCacheSpec 是内存预算和分组语义。
```

另外，`vllm/config/cache.py` 提供了自定义 dtype 的扩展点：

```text
KVCacheDTypeHandler：
  平台 backend 实现的 Protocol，包含 name、torch_dtype()、quant_mode()。

register_kv_cache_dtype(name)：
  把自定义 dtype 注册进 KV_CACHE_DTYPES 和 STR_DTYPE_TO_TORCH_DTYPE。

get_kv_cache_dtype_handler(name)：
  查询某个 dtype 是否由 handler 提供。
```

`get_kv_quant_mode()` 会优先询问 handler；handler 返回 `KVQuantMode.CUSTOM` 表示 kernel 选择完全由 backend 自己管理。

---

## 3. kv_cache_dtype 从哪里来

### 3.1 EngineArgs / CacheConfig

`EngineArgs` 中相关字段：

```text
kv_cache_dtype
kv_cache_dtype_skip_layers
```

位置：

- `vllm/engine/arg_utils.py` 的 `EngineArgs.kv_cache_dtype`
- `vllm/engine/arg_utils.py` 的 `EngineArgs.kv_cache_dtype_skip_layers`

构造 `CacheConfig` 前会调用：

```python
resolve_kv_cache_dtype_string(self.kv_cache_dtype, model_config)
```

位置：`vllm/engine/arg_utils.py` 的 `EngineArgs.create_engine_config()`

最终进入：

```text
CacheConfig.cache_dtype
```

`CacheConfig.cache_dtype` 由 `_validate_cache_dtype()` 用 `is_known_kv_cache_dtype()` 校验。

### 3.2 CacheDType 支持哪些值

`CacheDType` 是一个 Literal 列表，当前包含：

```text
auto
float16 / bfloat16
fp8 / fp8_e4m3 / fp8_e5m2 / fp8_inc / fp8_ds_mla
nvfp4 / nvfp4_4over6 / nvfp4_ds_mla / mxfp4_mla
int4_per_token_head / int8_per_token_head / fp8_per_token_head
turboquant_k8v4 / turboquant_4bit_nc / turboquant_k3v4_nc / turboquant_3bit_nc
octave_k3v4 / octave_k3v3 / octave_k3v3_compact
ultraquant_4bit
```

位置：`vllm/config/cache.py` 的 `CacheDType`

`KV_CACHE_DTYPES` 是同一列表的可变副本；平台 backend 通过 `register_kv_cache_dtype()` 追加自定义 dtype。

含义分层：

```text
float16 / bfloat16：
  显式非量化 KV cache dtype。

fp8*：
  FP8 KV cache，通常是 per-tensor scale；fp8_ds_mla 是 DS-MLA 的不透明打包格式。

int4 / int8 / fp8_per_token_head：
  每个 token、每个 KV head 动态 scale。

nvfp4*：
  packed FP4 data + FP8 block scales。

turboquant_* / octave_* / ultraquant_4bit：
  backend 专用的压缩 KV cache layout。
```

### 3.3 auto 可能从 checkpoint 元数据推断

当 `kv_cache_dtype == "auto"` 时，`resolve_kv_cache_dtype_string()` 会读取模型 `hf_config.quantization_config`，调用 `get_kv_cache_quant_algo_string()` 解析：

```text
quant_method 以 modelopt 开头：
  读取 kv_cache_scheme 或 kv_cache_quant_algo。
  fp8（8bit float，static）→ fp8；
  4bit float → nvfp4；
  其他 → auto。
```

位置：`vllm/utils/torch_utils.py` 的 `resolve_kv_cache_dtype_string()` / `get_kv_cache_quant_algo_string()`

此外，`Attention.__init__()` 在 `kv_cache_dtype == "auto"` 时还会询问：

```python
quant_config.get_kv_cache_dtype(prefix)
```

因此：

```text
普通模型：
  auto 通常保持模型默认 dtype。

带 KV cache quant metadata 的 checkpoint：
  auto 可能解析成 fp8 / nvfp4 等量化 dtype。
```

---

## 4. Attention 层如何接住 kv_cache_dtype

`Attention.__init__()` 中：

```python
if cache_config is not None:
    kv_cache_dtype = cache_config.cache_dtype
else:
    kv_cache_dtype = "auto"
```

随后如果 `quant_config` 不为空且仍为 `auto`，会用 `quant_config.get_kv_cache_dtype(prefix)` 覆盖。

位置：`vllm/model_executor/layers/attention/attention.py` 的 `Attention.__init__()`

之后保存为：

```text
self.kv_cache_dtype
self.kv_cache_torch_dtype
```

其中 `kv_cache_torch_dtype` 由 `kv_cache_dtype_str_to_dtype()` 得到；`"auto"` 会回落到 `model_config.dtype`。

位置：`vllm/model_executor/layers/attention/attention.py` 的 `Attention.__init__()`

这里要区分：

```text
kv_cache_dtype：
  字符串，用于 KVQuantMode、backend 选择和 kernel 分支。

kv_cache_torch_dtype：
  torch dtype，用于 KVCacheSpec 和 tensor view。
```

---

## 5. checkpoint 的 kv_cache_scheme 如何影响 Attention

如果 `quant_config` 中存在：

```text
kv_cache_scheme
```

且当前 `kv_cache_dtype == "auto"`，Attention 会把它改成：

```text
fp8
```

并把 `cache_config.cache_dtype` 同步写成 `fp8`。

位置：`vllm/model_executor/layers/attention/attention.py` 的 `Attention.__init__()`

同时：

```text
kv_cache_scheme["strategy"] == "attn_head"
  → use_per_head_quant_scales = True
```

这个标志会传入 `get_attn_backend()`。

含义是：

```text
checkpoint 声明 KV cache quant scheme
  → 默认启用 FP8 KV cache
  → 优先使用 checkpoint 中的 KV scale
```

如果用户显式指定 `--kv-cache-dtype bfloat16` 等值，则用户配置优先。

---

## 6. kv_cache_dtype_skip_layers 做什么

`CacheConfig.kv_cache_dtype_skip_layers` 可以让部分层跳过 KV cache 量化。

位置：`vllm/config/cache.py` 的 `CacheConfig.kv_cache_dtype_skip_layers`

支持：

```text
层号："0" / "2" / "4"
attention 类型："sliding_window"
```

如果命中 skip，Attention 会设置：

```text
kv_cache_dtype = "auto"
```

位置：`vllm/model_executor/layers/attention/attention.py` 的 `Attention.__init__()`

结果是：

```text
同一个模型里，不同 attention layer 可能使用不同 KV cache dtype；
这些层会形成不同 KVCacheSpec / cache group / tensor view。
```

TurboQuant 和 UltraQuant 还会自动把边界层加入 skip：

```text
TurboQuantConfig.get_boundary_skip_layers(model_config)
```

位置：`vllm/engine/arg_utils.py` 的 `EngineArgs.create_engine_config()`

---

## 7. KVQuantMode 是什么

定义在：`vllm/v1/kv_cache_interface.py` 的 `KVQuantMode`

```python
class KVQuantMode(IntEnum):
    NONE = 0
    FP8_PER_TENSOR = 1
    INT8_PER_TOKEN_HEAD = 2
    FP8_PER_TOKEN_HEAD = 3
    INT4_PER_TOKEN_HEAD = 4
    NVFP4 = 5
    TURBOQUANT_K8V4 = 6
    TURBOQUANT_4BIT_NC = 7
    TURBOQUANT_K3V4_NC = 8
    TURBOQUANT_3BIT_NC = 9
    NVFP4_DS_MLA = 10
    ULTRAQUANT_4BIT = 11
    OCTAVE_K3V4 = 12
    OCTAVE_K3V3 = 13
    OCTAVE_K3V3_COMPACT = 14
    CUSTOM = 15
```

映射函数：

```python
get_kv_quant_mode(kv_cache_dtype)
```

位置：`vllm/v1/kv_cache_interface.py` 的 `get_kv_quant_mode()`

规则：

```text
注册了 handler              → handler.quant_mode()
int4_per_token_head         → INT4_PER_TOKEN_HEAD
int8_per_token_head         → INT8_PER_TOKEN_HEAD
fp8_per_token_head          → FP8_PER_TOKEN_HEAD
nvfp4_ds_mla                → NVFP4_DS_MLA
其他 nvfp4 前缀             → NVFP4
turboquant_ 前缀            → 按枚举名映射
octave_ 前缀                → 按枚举名映射
ultraquant_4bit             → ULTRAQUANT_4BIT
fp8 前缀                    → FP8_PER_TENSOR
其他                        → NONE
```

枚举还提供属性判断：

```text
is_per_token_head：INT8 / FP8 / INT4 per-token-head
is_nvfp4：NVFP4
is_turboquant：四个 TURBOQUANT 成员
is_octave：三个 OCTAVE 成员
is_ultraquant：ULTRAQUANT_4BIT
```

这说明：

```text
KVQuantMode 不是用户配置；
它是从 kv_cache_dtype 派生出的 backend / kernel 分支标识。
```

---

## 8. KVCacheSpec 如何记录量化格式

`Attention.get_kv_cache_config()` 会把 layer 上的 KV cache 信息变成 spec，并返回 `KVCacheLayerConfig`。

位置：`vllm/model_executor/layers/attention/attention.py` 的 `Attention.get_kv_cache_config()`

关键流程：

```text
quant_mode = get_kv_quant_mode(self.kv_cache_dtype)
spec = AttentionSpec(
    block_size=...,
    num_kv_heads=...,
    head_size=...,
    head_size_v=...,
    dtype=self.kv_cache_torch_dtype,
    kv_quant_mode=quant_mode,
)
kv_cache_spec = self.attn_backend.customize_spec(spec)
```

`AttentionSpec` 关键字段：

```text
block_size
num_kv_heads
head_size / head_size_v
dtype
kv_quant_mode
num_head_slots
state_content_bytes
page_size_padded
tokens_per_state
```

`customize_spec()` 是 backend 调整 packed 布局的钩子；量化格式的特殊布局大多在这里落地（见第 9 节）。

这让 Scheduler / Worker 知道：

```text
这个 layer 的每个 KV page 需要多少 bytes；
哪些 layer 可以共用 cache group；
每个 block 该按什么 dtype / quant mode 解释。
```

---

## 9. page_size_bytes 如何随量化变化

`KVCacheSpec.page_size_bytes` 是 KV cache 内存预算核心，基于：

```text
unpadded_page_size_bytes = num_heads * num_states * state_content_size_bytes
```

位置：`vllm/v1/kv_cache_interface.py` 的 `KVCacheSpec.unpadded_page_size_bytes` / `page_size_bytes`

其中：

```text
num_heads：
  默认等于 num_kv_heads；packed 布局可由 num_head_slots 覆盖。

num_states：
  block_size / tokens_per_state；普通 attention 的 tokens_per_state=1，因此就是 block_size。

state_content_size_bytes：
  每个 (head slot, state) 单元的字节数。
```

普通 attention 下：

```text
state_content_size_bytes = (head_size + head_size_v) * sizeof(dtype)
```

位置：`vllm/v1/kv_cache_interface.py` 的 `AttentionSpec.state_content_size_bytes`

也就是一个 page 同时容纳 K 和 V，但不再使用固定的 leading `2` 维度。

### 9.1 per-token-head scale 的存放

per-token-head 模式下，backend 在 `customize_spec()` 里覆盖 `state_content_bytes`：

```text
TritonAttentionBackend：
  content = (head_size_k + head_size_v) * sizeof(dtype) + 2 * sizeof(float32)
```

其中 `int4_per_token_head` 的 K/V head_size 先除以 2。

位置：`vllm/v1/attention/backends/triton_attn.py` 的 `TritonAttentionBackend.customize_spec()`

含义是：K scale 和 V scale 以 fp32 内联存放在每个 head slot 的内容里，而不是额外单独预算一个页面级数组。

### 9.2 NVFP4 的 packed dim

NVFP4 走 `FlashInferBackend.customize_spec()`：

```text
num_head_slots = 2 * num_kv_heads
state_content_bytes = nvfp4_kv_cache_full_dim(head_size) * sizeof(dtype)
```

位置：`vllm/v1/attention/backends/flashinfer.py` 的 `FlashInferBackend.customize_spec()` / `NVFP4AttentionSpec`

`nvfp4_kv_cache_full_dim()` 定义在 `vllm/utils/torch_utils.py`：

```text
head_size // 2 + head_size // 16
```

含义：

```text
packed FP4 data + FP8 block scales
```

K 和 V 分别占一个 head slot，再由 `NVFP4AttentionSpec.components` 拆成 `k_data` / `k_scale` / `v_data` / `v_scale` 四个分量。

### 9.3 TurboQuant 的 slot size

TurboQuant 走 `TurboQuantAttentionBackend.customize_spec()`：

```text
state_content_bytes = tq.slot_size_aligned
```

位置：`vllm/v1/attention/backends/turboquant_attn.py` 的 `TurboQuantAttentionBackend.customize_spec()`

slot 内是 key_packed + value_fp16 + padding，不是普通 K/V 分离布局。

---

## 10. Worker 如何分配 KV cache

数量预算在 engine 侧完成；Worker 侧入口是 `GPUModelRunner.initialize_kv_cache()`。

位置：`vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.initialize_kv_cache()`

实际分配在 `allocate_kv_cache()`：

```python
raw_size = ...
buf = _allocate_kv_cache_buffer(raw_size, device)
...
views = create_kv_cache_views(buf, spec, num_blocks, layout, tensor, ...)
```

位置：`vllm/v1/worker/utils.py` 的 `allocate_kv_cache()` / `_allocate_kv_cache_buffer()`；`create_kv_cache_views()` 定义在 `vllm/v1/kv_cache_interface.py`

关键点：

```text
KV cache allocation 是 byte-level；
buffer 是 int8 raw tensor；
具体 dtype / shape / stride 由每个 layer 的 KVCacheSpec + KVCacheLayout 创建 view。
```

`_allocate_kv_cache_buffer()` 在 ROCm 上会把大小向上对齐到 4096 字节，其他平台按精确大小分配。

分配后，`map_kv_caches_to_kernel_blocks()` 会按 backend 需要的 kernel block size 再生成一层 view；`bind_kv_caches()` 把 view 绑定到各 attention layer。

位置：

- `vllm/v1/worker/utils.py` 的 `map_kv_caches_to_kernel_blocks()`
- `vllm/v1/worker/gpu/attn_utils.py` 的 `bind_kv_caches()`

这使得 float16、fp8、nvfp4、TurboQuant 等格式都可以复用同一套分配框架。

---

## 11. KV scale 从哪里来

KV scale 由 `BaseKVCacheMethod` 处理。

位置：`vllm/model_executor/layers/quantization/kv_cache.py` 的 `BaseKVCacheMethod`

`create_weights()` 会在 Attention layer 上创建 `KVCacheScaleParameter`：

```text
q_scale
k_scale
v_scale
prob_scale
```

`KVCacheScaleParameter` 初始值为 `-1.0`（无效哨兵），只接受标量（shape `()` 或 `(1,)`）。

加载后 `process_weights_after_loading()` 会把值写回运行时 buffer：

```text
_q_scale / _q_scale_float
_k_scale / _k_scale_float
_v_scale / _v_scale_float
_prob_scale / _prob_scale_float
_k_scale_cpu / _v_scale_cpu
```

### 11.1 checkpoint 有 scale

如果 checkpoint 有 `k_scale` / `v_scale`，直接使用。

如果只有旧式单个 `kv_scale`，加载阶段会映射并在后处理中复制到 K/V。

### 11.2 checkpoint 没有 scale

如果是量化 KV cache 但 checkpoint 没有 scale，默认使用：

```text
1.0
```

并对 fp8 场景 warning 精度风险。

### 11.3 per-token-head 不用 checkpoint scale

如果 `kv_cache_uses_per_token_head_scales(layer.kv_cache_dtype)` 为真：

```text
int4_per_token_head
int8_per_token_head
fp8_per_token_head
```

`_k_scale` / `_v_scale` 会被置为 1.0；真正的 scale 在写 cache kernel 中按 token/head 动态计算。

位置：`vllm/model_executor/layers/quantization/kv_cache.py` 的 `BaseKVCacheMethod.process_weights_after_loading()`

---

## 12. runtime 动态 scale 路径

当前代码中不存在按配置一次性计算整层 KV scale 的开关。

动态 scale 只剩两类：

```text
per-token-head：
  写 cache kernel 内按 (token, head) 计算 scale，并内联写入 page。

query quantization：
  backend 支持 supports_quant_query_input 时，Attention 可用 QuantFP8
  对 query 做静态量化。
```

`Attention.__init__()` 中：

```text
kv_cache_dtype 以 fp8 或 nvfp4 开头
且不以 per_token_head 结尾
且 impl.supports_quant_query_input 为真
  → self.query_quant = QuantFP8(...)
```

位置：`vllm/model_executor/layers/attention/attention.py` 的 `Attention.__init__()`

`Attention.forward()` 在 `query_quant` 非空且 query 尚未是 fp8 时调用：

```python
query, _ = self.query_quant(query, self._q_scale)
```

位置：`vllm/model_executor/layers/attention/attention.py` 的 `Attention.forward()`

---

## 13. 写 cache 和读 cache 的最小语义

KV cache quantization 不改变 block table / slot mapping 的基本含义。

```text
block table：
  request → KV block ids。

slot mapping：
  token → KV cache slot。
```

变化发生在 slot 内部：

```text
float16 / bfloat16：
  slot 存原始 K/V。

fp8：
  slot 存 FP8 K/V，读写时使用 k/v scale。

per-token-head：
  slot 除量化 K/V 外，还内联 token/head 粒度的 fp32 scale。

nvfp4：
  slot 内是 packed fp4 data + fp8 block scales。

TurboQuant：
  slot 是 backend 专用的 key_packed + value_fp16 combined layout。
```

因此：

```text
Scheduler 仍然只分配 block；
Worker 仍然维护 block table / slot mapping；
KV cache quantization 改变的是 block 内 bytes 如何被解释。
```

---

## 14. Prefix cache 和 KV cache quantization 的关系

Prefix cache 复用的是 KV block。

```text
prefix cache 命中
  → Scheduler / KVCacheManager 复用已有 block ids
  → Worker block table 指向这些 blocks
  → Attention 按当前 KV cache dtype / layout 读取这些 blocks
```

边界是：

```text
prefix cache：
  管“哪些 block 可以复用”。

KV cache quantization：
  管“block 里的 K/V bytes 是什么格式”。
```

Prefix cache 不直接决定 scale，也不改变量化格式。

---

## 15. external KV transfer 和量化格式的关系

KV connector 传输的是 KV cache memory region 和 block 相关元数据。

它需要发送方和接收方对以下内容有一致理解：

```text
cache dtype
KVQuantMode
KV cache shape
page size
layout
scale 存放方式
```

KV connector 可以要求特定 cache layout：

```python
connector_cls.get_required_kvcache_layout(vllm_config)
```

位置：`vllm/distributed/kv_transfer/kv_connector/utils.py` 的 `get_kv_connector_cache_layout()`；具体实现在各 connector 类的 `get_required_kvcache_layout()`

layout 解析统一由 `resolve_kv_cache_layout()` 完成；connector 的偏好只有在所有 backend 支持的候选集合内才会被采用，否则会 warning 并退回候选中的第一项。

因此 external KV transfer 的关键不是重新量化，而是：

```text
同一段 KV cache bytes 必须被两端按同一种 spec 解释。
```

---

## 16. sleep / wake_up 与 KV cache

sleep / wake_up 由 `GPUWorker` 和 `SleepModeBackend` 负责。

位置：`vllm/v1/worker/gpu_worker.py` 的 `GPUWorker.sleep()` / `GPUWorker.wake_up()` / `GPUWorker.discard()`

流程要点：

```text
sleep：
  1. 通知 model loader on_sleep(level)；
  2. 有 KV transfer group 时 unregister_kv_caches()；
  3. extensible KV cache 调用 release_physical()；
  4. sleep_mode_backend.suspend(discardable)。

wake_up：
  1. sleep_mode_backend.resume(tags)；
  2. 需要恢复 kv_cache 时 extensible_kv_cache.recommit()；
  3. 有 KV transfer group 时 restore_kv_caches()；
  4. model loader on_wake_up(tags)。
```

当前代码没有唤醒后重置 fp8 KV scale 的步骤；scale 仍然保存在 Attention layer 的 buffer 上。sleep level 2 的 `_discardable_parameters()` 只收集 model parameters，KV scale 是 buffer，不在这个集合里。

---

## 17. 与 attention backend 的边界

本文只说明 backend 是 KV cache quantization 的消费者。

```text
KV cache quantization 提供：
  kv_cache_dtype、KVQuantMode、KVCacheSpec、scale、page size、layout 需求。

attention backend 决定：
  是否支持该 dtype / scale / layout，以及用哪个 kernel 读写。
```

backend 选择和支持矩阵见：`08_attention_backend_interaction.md`。

---

## 18. 与权重量化的边界

```text
权重量化路径：
  QuantizationConfig
    → Linear / MoE quant_method
    → checkpoint weight / scale / zero point
    → GEMM / MoE kernel

KV cache 量化路径：
  CacheConfig.cache_dtype
    → Attention.kv_cache_dtype
    → KVQuantMode / KVCacheSpec
    → KV cache allocation / scale / layout
    → attention cache update / read
```

两者可以同时存在，但不是同一条路径。

交叉点包括：

```text
1. checkpoint 可能携带 kv_cache_scheme / k_scale / v_scale；
2. BaseKVCacheMethod 位于 quantization 目录，但作用对象是 Attention KV cache；
3. 某些 attention backend 会基于 FP8 / NVFP4 KV cache 支持 query quantization。
```

---

## 19. 完整执行链路

```text
1. 用户设置 --kv-cache-dtype，或 checkpoint 提供 KV cache quant metadata
   → EngineArgs 解析
   → CacheConfig.cache_dtype

2. 初始化 Attention layer
   → 保存 kv_cache_dtype / kv_cache_torch_dtype
   → 根据 quant_config.get_kv_cache_dtype / kv_cache_scheme / skip_layers 调整 dtype
   → 初始化 KV scale buffer
   → get_attn_backend(...) 选择 backend

3. 构建 KVCacheSpec
   → get_kv_quant_mode(kv_cache_dtype)
   → AttentionSpec(dtype + kv_quant_mode + block_size + head 信息)
   → backend.customize_spec() 调整 packed 布局
   → page_size_bytes 计算内存预算

4. Worker 初始化 KV cache
   → 按 page_size_bytes 和 block 数分配 raw int8 buffer
   → 按 KVCacheLayout / spec 创建 [B, H, N, C] view
   → 按 kernel block size 生成 kernel view

5. 每轮 forward
   → ModelRunner 准备 block table / slot mapping
   → Attention.forward()
   → unified_kv_cache_update / backend do_kv_cache_update
   → 写本轮 K/V 到 cache
   → 后续 attention 读取历史 KV cache
```

---

## 20. 容易疑惑的点

### 20.1 KV cache quantization 会量化模型权重吗？

不会。它只影响历史 K/V cache 的存储和读取。

### 20.2 还有整层一次性计算动态 scale 的路径吗？

没有。当前代码只保留写 cache 时的 per-token-head 动态 scale。

```text
per-token-head：
  写 cache kernel 内按 (token, head) 动态计算 scale。

旧式 per-layer / per-tensor 动态 scale：
  已不存在，scale 只能来自 checkpoint 或默认 1.0。
```

### 20.3 KV cache layout 和 KVQuantMode 是一回事吗？

不是。

```text
layout：
  KVCacheLayout，描述逻辑 [L, B, H, N, C] 到物理 stride 顺序的映射。

KVQuantMode：
  NONE / FP8_PER_TENSOR / per-token-head / NVFP4 / TurboQuant / Octave / UltraQuant 等，描述 bytes 如何解释。
```

### 20.4 Prefix cache 是否需要知道 scale？

通常不直接关心。Prefix cache 复用 block ids；block 内 bytes 和 scale 由 Attention / backend 按 KVCacheSpec 解释。

### 20.5 为什么 Worker 先分配 int8 raw buffer？

因为 KV cache 可能最终被 view 成 float16、bfloat16、fp8、uint8 packed、NVFP4 packed 或 TurboQuant slot。先按 bytes 分配最灵活。

---

## 21. 总结

KV cache quantization 的最小主线是：

```text
cache_dtype
  → Attention.kv_cache_dtype
  → KVQuantMode
  → KVCacheSpec / AttentionSpec
  → page_size_bytes
  → raw KV cache bytes allocation
  → backend customize_spec / KVCacheLayout view
  → slot_mapping 写入量化 K/V
  → attention 读取量化 K/V + scale
```

一句话总结：

```text
KV cache quantization 是 attention 子系统的内存格式优化；调度仍然按 block 工作，真正变化的是每个 KV page 的 bytes、scale 和 tensor view 如何组织。
```
