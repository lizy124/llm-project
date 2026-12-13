# 07. KV cache layout 和 Attention backend 的关系

源码位置：

- `vllm/v1/kv_cache_interface.py`
- `vllm/v1/kv_cache_layout.py`
- `vllm/v1/core/kv_cache_utils.py`
- `vllm/v1/core/kv_cache_planning.py`
- `vllm/v1/attention/backend.py`
- `vllm/v1/attention/backends/utils.py`
- `vllm/v1/attention/backends/flash_attn.py`
- `vllm/v1/attention/backends/flashinfer.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/attn_utils.py`
- `vllm/v1/worker/utils.py`
- `vllm/v1/worker/gpu/kv_connector.py`
- `vllm/model_executor/layers/attention/attention.py`
- `vllm/model_executor/layers/attention/mla_attention.py`

本文用于梳理 KV cache layout、cache dtype、page size、block size、kernel block size、stride order、KV cache group、KV connector 与 attention backend 的关系。前一篇 `05_slot_mapping_and_block_table.md` 重点讲“token 如何映射到 KV slot”，本文重点讲“KV cache tensor 本身长什么样、由谁决定、如何绑定到 attention layer、backend 如何解释这块内存”。

---

## 1. 本文要回答的问题

```text
KVCacheSpec 描述什么？
KVCacheConfig / KVCacheTensor / KVCacheGroup 分别描述什么？
AttentionBackend 如何定义 KV cache 的 kernel block 要求和 layout 偏好？
KVCacheLayout 的六个取值和 NHD / HND 别名是什么关系？
kernel block size 和 scheduler block size 为什么可能不同？
GPUModelRunner 如何分配、reshape、bind KV cache tensor？
普通 attention、MLA、Mamba 的 KV cache layout 有什么差异？
KV connector 如何受 KV cache layout 影响？
KV sharing fast prefill 和 cross-layer KV sharing 如何影响 KV cache groups？
backend layout 如何影响 slot mapping、metadata 和 forward？
```

---

## 2. 一句话回答

KV cache layout 是 vLLM 中 Scheduler、KV cache manager、ModelRunner、AttentionBackend 和 attention kernel 之间的内存契约。

最小关系是：

```text
KVCacheSpec
  描述每一层 KV cache 的逻辑容量、block_size、page_size_bytes、dtype、head 维度。

KVCacheConfig
  描述每个 worker 实际要分配多少 blocks、多少 raw tensor、哪些 layer 共享 tensor。

AttentionBackend
  通过 get_supported_kernel_block_sizes() / supported_kv_cache_layouts() 描述 kernel 的 block 大小要求和 layout 偏好。

GPUModelRunner
  按 KVCacheTensor.size 分配一份 int8 raw buffer，
  再按 KVCacheLayout / spec reshape 成 per-layer kv_cache，
  最后 bind 到 Attention layer 和 runner.kv_caches。

Attention.forward / backend impl
  forward 时拿到 kv_cache + attn_metadata + slot_mapping，
  按 backend-specific layout 读写 K/V。
```

如果只记住一句话：

```text
Scheduler 分配的是 KV block 编号，layout 决定 KV tensor 在物理内存中的维度顺序，ModelRunner 负责把同一块 raw memory 变成 backend 能读写的 kv_cache view。
```

---

## 3. 先区分三种“layout”

讨论 KV cache layout 时，容易把三件事混在一起。

### 3.1 逻辑 block layout

这是 Scheduler / KVCacheManager 看到的布局：

```text
request
  → logical blocks
  → physical block ids
```

它关注：

```text
这个请求有哪些 blocks；
哪些 block 是 prefix cache 命中的；
哪些 block 是新分配的；
block table 如何保存 request -> block ids。
```

这部分在 `05_slot_mapping_and_block_table.md` 已经展开。

### 3.2 token slot layout

这是 ModelRunner / attention metadata 看到的 token 级布局：

```text
position
  → block_id
  → block_offset
  → slot_id
```

典型公式：

```text
slot_id = block_id * block_size + block_offset
```

它关注：

```text
本轮第 i 个 token 的 K/V 应该写到哪个 KV slot。
```

### 3.3 tensor memory layout

这是本文重点。

它关注：

```text
kv_cache tensor 的 shape 是什么；
K 和 V 是否打包在最后一维；
block 维度放在哪里；
head 维度和 block_size 维度谁更连续；
是否有 num_layers 维度；
MLA 是否是 compressed cache；
Mamba 是否根本不是 K/V pair，而是 state tensors。
```

当前 per-layer KV cache view 统一是 4D：

```text
[B, H, N, C]
```

其中：

```text
B：cache block / page 维度（含 kernel block 拆分）；
H：head slot 维度，默认等于 num_kv_heads，backend 可通过 num_head_slots 改写；
N：一个 page 内的 state 数，默认等于 block_size；
C：每个 (head, state) 的字节内容，标准 attention 包含 K 和 V。
```

在这个逻辑 shape 之外，还有一份全局 `KVCacheLayout` 描述 5D `[L, B, H, N, C]` 的物理维度顺序。

所以：

```text
block table / slot mapping 解决“访问哪一页、哪一个 token slot”；
KV cache layout 解决“这一页在 tensor 内部如何排布”。
```

---

## 4. KVCacheSpec：每层 KV cache 的格式说明

`KVCacheSpec` 定义在：`vllm/v1/kv_cache_interface.py` 中的 `KVCacheSpec`

它是每一层 KV cache 格式的基类。

核心字段：

```text
block_size
  一个 KV block 容纳多少 token。

dcp_sharded
  该 cache 的 token 位置是否在 DCP rank 间切分。

block_stride_alignment
  物理 block 之间的字节对齐要求；MultipleOf(n) 表示按 kernel block 对齐。

tokens_per_state
  一个存储 state 覆盖多少 token；>1 表示多个 token 压缩成一个 state，
  <1 表示一个 token 存储多个 state。

page_size_padded
  实际 page size 大于内容时的字节数。
```

核心属性：

```text
unpadded_page_size_bytes
  = num_heads * num_states * state_content_size_bytes

page_size_bytes
  返回 page_size_padded 或 unpadded_page_size_bytes。

real_page_size_bytes
  unpadded_page_size_bytes 的别名。

num_states
  一个 block 内的 state 数，默认等于 block_size。

uses_slot_mapping
  该 cache 是否需要 worker 计算 per-token slot mapping。

has_layer_views
  通用分配是否要为该 spec 创建 per-layer view。
```

### 4.1 AttentionSpec

普通 attention 的 spec 是 `AttentionSpec`。

位置：`vllm/v1/kv_cache_interface.py` 中的 `AttentionSpec`

关键字段：

```text
num_kv_heads
head_size
head_size_v
dtype
kv_quant_mode
num_head_slots
state_content_bytes
kv_head_major_slots
tokens_per_state（默认 1）
```

默认情况下：

```text
num_heads = num_kv_heads
state_content_size_bytes = (head_size + head_size_v) * dtype_size
num_states = block_size
page_size_bytes = block_size * num_kv_heads * (head_size + head_size_v) * dtype_size
```

也就是说标准 attention 的 K 和 V 被打包在最后一维 `C` 里：

```text
C = head_size（K） + head_size_v（V）
```

如果 backend 通过 `customize_spec()` 设置了 `num_head_slots` / `state_content_bytes`，则：

```text
H = num_head_slots
C = state_content_bytes
```

这用于 NVFP4、per-token-head quant scale 等特殊 packed 格式。

### 4.2 各种 attention 由不同 manager 管理

当前代码不再用 `FullAttentionSpec` / `SlidingWindowSpec` 这类 spec 子类区分策略，而是由 `KVCacheLayerConfig.manager_config` 指定 manager：

```text
FullAttentionManager
RSWAManager
SlidingWindowManager
DFlashSlidingWindowManager
CircularBufferManager
ChunkedLocalAttentionManager
MambaManager
CrossAttentionManager
SinkFullAttentionManager
HiSparse*
```

位置：`vllm/v1/core/single_type_kv_cache_manager.py`

其中 `SlidingWindowManager` 的 admission 上界由 `max_admission_blocks()` 估算，按：

```text
sliding_window - 1 + max_in_flight_tokens
```

并额外考虑窗口不从 block 边界开始时需要的一个 block。

位置：`vllm/v1/core/single_type_kv_cache_manager.py` 中的 `SlidingWindowManager.max_admission_blocks()`

spec 本身仍只描述数据格式；策略由 manager 决定。

### 4.3 MLAAttentionSpec

MLA 的 KV cache 不再是标准 K/V pair。

位置：`vllm/v1/kv_cache_interface.py` 中的 `MLAAttentionSpec`

关键字段：

```text
cache_dtype_str
alignment
model_version
head_size_v = 0
```

它固定：

```text
num_kv_heads = 1
head_size_v = 0
```

MLA 的 page size 由：

```text
num_heads * num_states * state_content_size_bytes
```

决定。普通 fp8 / bf16 MLA 下 `state_content_size_bytes = head_size * dtype_size`；`fp8_ds_mla` / `mxfp4_mla` 等定制格式则通过 `state_content_bytes` 直接给出每 token 的 packed 字节数。

`alignment` 不为空时，`__post_init__()` 会把 `page_size_padded` 向上取整到该对齐。

### 4.4 MambaSpec

Mamba / SSM 不存传统 K/V pair，而是存 state tensors。

`MambaSpec` 继承 `MultiComponentSpec`，字段包括：

```text
shapes
dtypes
mamba_type
tp_replicated
```

位置：`vllm/v1/kv_cache_interface.py` 中的 `MambaSpec`

`split_states()` 会把 page view 拆成多个 `[B, *shape]` 的 state view。

对应实现见 `MambaSpec.split_states()`。

---

## 5. KVCacheGroup、KVCacheTensor 和 KVCacheConfig 描述什么

### 5.1 KVCacheGroup

定义位置：`vllm/v1/kv_cache_interface.py` 中的 `KVCacheGroup`

它表示：

```text
一组共享同一个 KV cache block table 的 model layers。
```

字段：

```text
kv_cache_specs
  这个 group 包含哪些 layer，以及每个 layer 的 spec。

manager_config
  这个 group 使用的 manager 及其参数。

block_size
  这个 group 的 block table 粒度。

dcp_sharded
  该 group 的 token 位置是否在 DCP rank 间切分。

host_resident
  是否使用 HiSparse host pool。

enable_kv_transfer
  是否参与外部 KV transfer。

role
  默认 group 还是 HiSparse indexer。
```

这说明：

```text
KV cache group 是 scheduler / block table 视角的 grouping；
attention group 是 backend / metadata builder 视角的 grouping。
```

两者相关，但不是同一件事。

### 5.2 KVCacheTensor

定义位置：`vllm/v1/kv_cache_interface.py` 中的 `KVCacheTensor`

字段：

```text
size
  所有 tensor 共享的 backing allocation 总字节数。

layers
  L 顺序的 layer name 列表。

layer_stride
  相邻 layer 之间的字节距离。

block_stride
  相邻物理 block 之间的字节距离。

offset
  layers[0] 的 block 0 在 backing allocation 中的字节偏移。

host_resident
  是否位于 HiSparse host pool。
```

注意这里的 tensor 还不是最终形状：

```text
它通常是一段 int8 raw buffer 的描述；
后面会被 ModelRunner view 成 backend 需要的 dtype / shape / stride。
```

不同 KVCacheTensor 可以 alias 同一块 backing allocation，因为不同 cache group 的 block id 同一时刻只属于一个 group。

### 5.3 KVCacheConfig

定义位置：`vllm/v1/kv_cache_interface.py` 中的 `KVCacheConfig`

字段：

```text
num_blocks
  KV cache blocks 数量。

kv_cache_tensors
  worker 应该分配哪些 raw KV cache tensor 描述。

kv_cache_groups
  模型有哪些 KV cache groups。

kv_cache_layout
  engine core 解析出的 KV cache layout 名称。

hash_block_size
  prefix-cache block hash 的 token 粒度。

needs_kv_cache_zeroing
  新分配的 attention blocks 是否需要清零。
```

源码注释强调：

```text
只有一种 attention 的模型通常只有一个 group；
hybrid 模型可能有多个 group。
```

### 5.4 needs_kv_cache_zeroing

`KVCacheConfig.needs_kv_cache_zeroing` 当前由：

```text
has_mamba_layers or has_mixed_precision_kv_cache
```

决定。

位置：`vllm/v1/kv_cache_interface.py` 中的 `KVCacheConfig.__post_init__()`

原因是 stateful cache 和混合精度 layout 对脏数据更敏感。

---

## 6. KVCacheConfig 是如何生成的

入口：`vllm/v1/core/kv_cache_planning.py` 中的 `get_kv_cache_configs()`

`get_kv_cache_configs()` 的核心目标是：

```text
给每个 worker 生成一致可用的 KVCacheConfig。
```

源码注释把过程拆成五步：

```text
1. 合并所有 worker 的 KVCacheSpec；
2. 根据整模型 layer ratio 生成 KV cache groups；
3. 处理 auto-fit max_model_len 和 memory check；
4. 给每个 worker 生成 KVCacheConfig；
5. 把每个 worker 的 num_blocks 调整到所有 worker 的最小值。
```

### 6.1 为什么要合并所有 worker 的 specs

Pipeline parallel 下，不同 worker 可能持有不同层；但 EngineCore / Scheduler 是集中调度的，KV cache config 必须在所有 worker 间对齐。

因此：

```text
不同 PP stage 可以有不同 layer names；
但同一个 layer 在不同 TP ranks 上的 KVCacheSpec 必须一致。
```

### 6.2 get_kv_cache_config_from_groups()

真正把 groups 和 available memory 变成 config 的函数是：

```text
get_kv_cache_config_from_groups(...)
```

位置：`vllm/v1/core/kv_cache_planning.py`

它主要有几种路径：

```text
1. attention-free model：num_blocks = 1，kv_cache_tensors = []（BlockPool 需要 null block）；
2. HiSparse 配置：走 get_hisparse_kv_cache_config()；
3. 普通模型：按 group / spec 生成 KVCacheTensor。
```

普通模型下：

```text
size = bytes_per_block * num_blocks
```

每个 group 内再按 spec 把 layer 分组，逐组生成 `KVCacheTensor(size, layers, layer_stride, block_stride, offset)`。

源码注释给出 group 叠加的两种布局：

```text
block-outer（每个 block 重复同样的 packing）:
group 0: | blk 0 [ A | B  | pad ] | blk 1 [ A | B  | pad ] | ...
group 1: | blk 0 [  C  |    D   ] | blk 1 [  C  |    D   ] | ...

layer-outer（叠加的 layer 必须 block stride 相同）:
group 0: | A [ blk 0 | blk 1 | ... ] | B [ blk 0 | blk 1 | ... ] |
group 1: | C [ blk 0 | blk 1 | ... ] | D [ blk 0 | blk 1 | ... ] |
```

也就是说：

```text
不同 group 的 layer 可以共享同一块 backing allocation；
但它们使用不同 block table；
后续 reshape / metadata 会按各自 group 的 spec 和 layout 解释。
```

---

## 7. scheduler block size、hash block size、kernel block size

这里有三个容易混淆的 block size。

### 7.1 cache_config.block_size / KVCacheSpec.block_size

这是 KV cache manager / scheduler 分配和计算 token 对齐时看到的 block size。

它回答：

```text
一个逻辑 KV block 容纳多少 token。
```

### 7.2 scheduler_block_size

`resolve_kv_cache_block_sizes()` 会解析：

```text
scheduler_block_size
hash_block_size
```

位置：`vllm/v1/core/kv_cache_utils.py` 中的 `resolve_kv_cache_block_sizes()`

单组时：

```text
scheduler_block_size = cache_config.block_size * dcp
```

其中 group 不参与 DCP 切分时 `dcp = 1`。

多组时：

```text
scheduler_block_size = lcm(所有 group 的 block_size)
```

Mamba group 不按 DCP 缩放。

含义是：

```text
Scheduler 需要一个全局 token alignment invariant；
hybrid 多组 block_size 不同时，取 LCM 才能让所有 group 对齐。
```

### 7.3 hash_block_size

`hash_block_size` 是 prefix caching / KV connector block hash 的粒度。

单组时通常等于 scheduler block size。

多组且启用 prefix caching 或 KV connector 时：

```text
hash_block_size = cache_config.prefix_match_unit or gcd(所有 group block_size)
```

但要求：

```text
每个 group 的 block_size 都能被 hash_block_size 整除。
```

### 7.4 kernel_block_size

`kernel_block_size` 是 attention kernel 真正支持或希望使用的 block size。

它由：

```text
prepare_kernel_block_sizes(kv_cache_config, attn_groups)
```

生成。

位置：`vllm/v1/worker/utils.py` 中的 `prepare_kernel_block_sizes()`

源码注释说明：

```text
如果 KV cache manager 对某个 group 使用 block_size 256，
但 attention backend 只支持 block_size 64，
那么 kernel_block_size = 64，
一个 256-token block 会被拆成 4 个 64-token kernel blocks。
```

这就是：

```text
scheduler block size / allocation block size
  和
kernel block size / attention block size
```

可以不同的原因。

### 7.5 backend 为什么只要求 block_size 是 kernel size 的倍数

`AttentionBackend.supports_block_size()` 中有注释：

```text
With hybrid_blocks feature, the framework-level block size only needs to be a multiple of the kernel's requirement.
```

位置：`vllm/v1/attention/backend.py` 中的 `AttentionBackend.supports_block_size()`

所以：

```text
backend 固定要求 64-token kernel block；
框架层 block_size 可以是 64、128、256；
ModelRunner 会在 reshape / block table 层把它展开成 kernel blocks。
```

---

## 8. AttentionBackend 对 KV cache 的契约

`AttentionBackend` 定义在：`vllm/v1/attention/backend.py` 中的 `AttentionBackend`

和 KV cache layout 最相关的是四个方法。

### 8.1 get_supported_kernel_block_sizes()

抽象定义：

```text
get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]
```

它回答：

```text
这个 backend 的 kernel 需要怎样的 block size。
```

例如 FlashAttention 返回 `[MultipleOf(16)]`。

### 8.2 supports_block_size()

位置：`vllm/v1/attention/backend.py` 中的 `AttentionBackend.supports_block_size()`

它把 `MultipleOf(n)` 展开成 base，然后检查：

```text
block_size % supported_size == 0
```

### 8.3 customize_spec()

位置：`vllm/v1/attention/backend.py` 中的 `AttentionBackend.customize_spec()`

它允许 backend 在 layer 构造 spec 之后调整 spec，例如：

```text
num_head_slots
state_content_bytes
page_size_padded
```

用于 NVFP4 / per-token-head quant 等特殊 packed 格式。

### 8.4 supported_kv_cache_layouts()

定义位置：`vllm/v1/attention/backend.py` 中的 `AttentionBackend.supported_kv_cache_layouts()`

它返回：

```text
backend 的 kernel 能消费的 KVCacheLayout 列表，按偏好排序；
返回 None 表示不声明偏好。
```

selector 选出 backend 后，engine core 会汇总所有 worker 的声明，解析出一个全局 layout。

---

## 9. KVCacheLayout 是什么

KV cache layout 类型定义在：`vllm/v1/kv_cache_layout.py` 中的 `KVCacheLayout`

逻辑 shape 统一是：

```text
[L, B, H, N, C]
```

每个枚举值的 value 是一个 stride permutation，表示逻辑轴到物理内存顺序的映射：

```text
LBHNC = (0, 1, 2, 3, 4)  # [L, B, H, N, C]（identity）
LBNHC = (0, 1, 3, 2, 4)  # [L, B, N, H, C]
LHBNC = (0, 2, 1, 3, 4)  # [L, H, B, N, C]
BLHNC = (1, 0, 2, 3, 4)  # [B, L, H, N, C]
BLNHC = (1, 0, 3, 2, 4)  # [B, L, N, H, C]
BHLNC = (1, 2, 0, 3, 4)  # [B, H, L, N, C]
```

per-layer 的 view 是去掉 L 维后的 4D `[B, H, N, C]`。

可以粗略理解为：

```text
LBNHC：block 内 token 维度比 head 维度更靠前（对应旧名 NHD）；
LBHNC：block 内 head 维度比 token 维度更靠前（对应旧名 HND）。
```

### 9.1 旧名 NHD / HND 是别名

位置：`vllm/config/cache.py` 中的 `_LAYOUT_COMPAT_ALIASES`

```text
NHD → LBNHC
HND → LBHNC
```

`VLLM_KV_CACHE_LAYOUT` 环境变量既接受新名字，也接受旧别名。

### 9.2 布局如何解析

`resolve_kv_cache_layout()` 在 engine core 中运行一次：

位置：`vllm/v1/attention/backends/utils.py` 中的 `resolve_kv_cache_layout()`，调用点在 `vllm/v1/engine/core.py`

流程：

```text
1. 每个 worker 上报其 backend 支持的 layout 列表（most preferred first）；
2. 取所有 worker 都支持的候选 layout；
3. 每个 worker 的首选 layout 计票，票数最高者胜出；
4. 混用不同 HNC 形状的 spec 时，候选收窄为 block-compact layout；
5. 显式 VLLM_KV_CACHE_LAYOUT 必须命中候选，否则报错；
6. 结果写入 cache_config.kv_cache_layout，并通过 set_kv_cache_layout RPC
   和 KVCacheConfig.kv_cache_layout 下发到 worker。
```

worker 侧通过：

```text
record_kv_cache_layout(self.cache_config, kv_cache_config.kv_cache_layout)
```

接收。

位置：`vllm/v1/worker/gpu_worker.py`

---

## 10. GPUModelRunner 初始化 KV cache 的主链路

入口：`GPUModelRunner.initialize_kv_cache()`

位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.initialize_kv_cache()`

主流程：

```text
initialize_kv_cache(kv_cache_config)
  → deepcopy(kv_cache_config)
  → 计算每个 group 的 block_table_max_model_len / max_num_blocks_per_group
  → init_attn_backend(kv_cache_config, vllm_config, device, ...)
      → 返回 attn_groups / attn_cg_support / kernel_block_sizes
  → BlockTables(...)
  → initialize_mamba_ssu_backend(...)
  → 创建 ModelCudaGraphManager
  → init_kv_cache(...)
      → allocate_kv_cache(...)
      → bind_kv_caches(...)
  → model_state.initialize_kv_cache(kv_cache_config, block_tables)
  → get_kv_connector(vllm_config, kv_cache_config, kv_caches_dict, ...)
```

这说明 KV cache 初始化不是单纯分配 tensor，而是同时完成：

```text
1. attention backend 分组；
2. kernel block size 准备；
3. metadata builder 创建；
4. BlockTables 维度重建；
5. KV cache raw memory 分配和 reshape；
6. attention layer 的 kv_cache 绑定；
7. KV connector 注册。
```

---

## 11. allocate_kv_cache()：先分配 raw buffer

入口：`vllm/v1/worker/utils.py` 中的 `allocate_kv_cache()`

它的核心逻辑是：

```text
1. 所有 KVCacheTensor 必须共享同一个 backing allocation；
2. 取 tensor.size 作为 raw_size；
3. 用 allocate() 或 _allocate_kv_cache_buffer() 分配 int8 buffer；
4. 对每个 KVCacheTensor：
     - 没有 per-layer view 的 spec 直接复用整块 buf；
     - 否则调用 create_kv_cache_views() 生成 per-layer view。
```

关键点：

```text
1. 初始分配是 int8 raw byte buffer；
2. 多个 layer_name 可以指向同一块 raw tensor；
3. 不同 cache group 的 tensor 可以 alias 同一块 backing allocation；
4. 此时还没有 backend-specific shape；
5. create_kv_cache_views() 才把它 view 成 dtype + shape + stride。
```

源码里还会校验：

```text
KV cache tensors must share one backing allocation.
```

位置：`vllm/v1/worker/utils.py` 中的 `allocate_kv_cache()`

---

## 12. create_kv_cache_views()：把 raw buffer 变成 backend view

入口：`vllm/v1/kv_cache_interface.py` 中的 `create_kv_cache_views()`

这是 KV cache layout 落地的核心函数。

### 12.1 计算 4D 逻辑 shape

```text
compute_layer_kv_cache_shape_bytes(spec, num_blocks, kernel_block_size)
  → (num_blocks * blocks_per_page, num_heads, num_states, state_content_bytes)
```

其中：

```text
blocks_per_page = spec.block_size // kernel_block_size
num_states      = spec.get_num_kernel_states(kernel_block_size)
```

如果 kernel block 更小，则一个 allocation block 拆成多个 kernel blocks，B 维成比例放大。

### 12.2 计算 strides

`compute_layout_strides()` 按全局 `KVCacheLayout.stride_order` 计算 5D `[L, B, H, N, C]` 的字节 stride：

```text
strides = compute_layout_strides(
    spec, num_blocks, num_layers, layout, kernel_block_size,
    fixed_strides=(layer_stride, block_stride, None, None, None),
)
```

位置：`vllm/v1/kv_cache_interface.py` 中的 `compute_layout_strides()`

其中 `layer_stride` / `block_stride` 来自 `KVCacheTensor`，其余维度按 layout 自动推导。

### 12.3 生成 5D view 再按 layer 切

```text
view_5d = torch.as_strided(raw, size=logical_shape, stride=strides, storage_offset=...)
for layer_idx in range(num_layers):
    cache_logical = view_5d[layer_idx]
    if dtype is not None:
        cache_logical = cache_logical.view(dtype)
```

返回的每个 `cache_logical` 就是该层 attention 看到的 4D `[B, H, N, C]` view。

### 12.4 page_size_padded 的处理

`compute_layout_strides()` 在遇到 `page_size_padded` 时，会把 padding 均匀分摊到 page 内的 kernel blocks：

```text
padded_page_size = page_size_padded / blocks_per_page
```

并要求 page 外的维度只能是 L、B 或 singleton。

这说明 padded page layout 不是对所有 backend / layout 都天然适用，必须配合 block-compact 或 block-outermost 的假设。

---

## 13. bind_kv_caches()：把 KV tensor 绑定到 attention layer

KV cache view 生成后，还不能被模型 forward 使用。它必须绑定到：

```text
1. ModelRunner.kv_caches
2. static_forward_context 中每个 Attention layer 的 kv_cache 字段
```

入口：`vllm/v1/worker/gpu/attn_utils.py` 中的 `bind_kv_caches()`

核心逻辑：

```text
for layer_name, target in get_shared_kv_cache_layers(vllm_config).items():
    kv_caches[layer_name] = kv_caches[target]

bindable_caches = map_kv_caches_to_kernel_blocks(
    {name: cache for name, cache in kv_caches.items() if name in forward_context},
    attn_groups,
)
bind_kv_cache_to_layers(bindable_caches, forward_context)
```

位置：`vllm/v1/worker/utils.py` 中的 `bind_kv_cache_to_layers()`

绑定后，attention forward 才能通过：

```text
get_attention_context(layer_name)
  → attn_layer.kv_cache
```

拿到当前层的 KV cache tensor。

---

## 14. 标准 Attention backend 的 KV cache 形状

### 14.1 FlashAttention

FlashAttention 不声明 layout 偏好，走默认偏好列表（`LBNHC` 第一）。

它的 per-layer kv_cache 在 forward 中按：

```text
[B, H, N, 2 * head_size]
```

使用：

```text
key_cache, value_cache = kv_cache.transpose(1, 2).split(head_size, dim=-1)
```

位置：`vllm/v1/attention/backends/flash_attn.py` 中的 `FlashAttentionImpl.forward()`

它通过 `get_supported_kernel_block_sizes()` 要求：

```text
block_size 是 16 的倍数
```

原因是 FlashAttention kernel 对 block size 有对齐要求。

它还声明：

```text
forward_includes_kv_cache_update = False
```

### 14.2 FlashInfer

FlashInfer 显式声明支持的 layout：

```text
supported_kv_cache_layouts()
```

位置：`vllm/v1/attention/backends/flashinfer.py`

在 SM100 / Blackwell（capability.major == 10）上返回：

```text
(LBHNC, BLHNC)
```

其余硬件返回 `get_flashinfer_kv_cache_layouts()`（NHD 可解释的子集）。

forward / plan 时通过：

```text
get_flashinfer_layout_string(layout)
```

把 `LBNHC` 映射为 `"NHD"`，`LBHNC` / `BLHNC` / `BHLNC` 映射为 `"HND"`。

区别是：

```text
KV cache layout 由 backend 声明 + engine core 解析；
FlashInfer.forward_includes_kv_cache_update = False。
```

这意味着：

```text
KV cache layout 由 backend 指定；
KV cache update 可能由 Attention.forward() 在 backend attention 前单独执行。
```

---

## 15. MLA backend 的 KV cache 形状

MLA 的 KV cache 通过 `MLAAttentionSpec` 描述：

```text
num_kv_heads = 1
head_size_v = 0
```

因此 per-layer view 是：

```text
[B, 1, block_size, C]
```

其中 `C` 是 compressed latent + RoPE 部分的字节数。

和标准 attention 不同：

```text
标准 attention：存 K + V，C 里包含 head_size + head_size_v；
MLA：存 compressed latent KV + RoPE 相关部分，不是标准 K/V pair。
```

`MLAAttention.get_kv_cache_config()` 会按 dtype 设置 `state_content_bytes`：

```text
fp8_ds_mla  → get_fp8_ds_mla_row_bytes()
mxfp4_mla   → mxfp4_row_bytes(head_size)
其他        → DS_MLA_STATE_CONTENT_BYTES.get(kv_cache_dtype)
```

位置：`vllm/model_executor/layers/attention/mla_attention.py` 中的 `MLAAttention.get_kv_cache_config()`

MLA common backend 没有声明特殊的 layout 偏好；默认使用 `LBNHC`，即 block 内 token 维度在前。个别 MLA 稀疏 / indexer backend 会自行声明支持的 layout。

MLA 的重点是：

```text
MLA cache 不是 K/V pair；
它的 page size、shape、prefill/decode forward 都不同于标准 attention。
```

---

## 16. Mamba / hybrid attention 的特殊布局

Mamba 不是传统 K/V cache。

在通用分配中，`MambaSpec.has_layer_views` 为 True 时会生成 per-layer page view，但后续由 `MambaSpec.split_states()` 拆成：

```text
[B, *shape]
```

多个 state tensor view。

位置：`vllm/v1/kv_cache_interface.py` 中的 `MambaSpec.split_states()`

Mamba 的 state 初始化由：

```text
initialize_mamba_ssu_backend(vllm_config.mamba_config, kv_cache_config, ...)
```

负责。

位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.initialize_kv_cache()`

如果一个模型同时有 attention 和 Mamba：

```text
它们各自属于不同 KV cache group；
block table 每个 group 一套；
Mamba state 通过 Mamba manager 管理。
```

---

## 17. Cross-layer KV sharing 如何影响 KV cache groups

Cross-layer KV sharing 指某些 attention layer 不单独分配 KV cache，而是复用另一个 layer 的 KV cache。

### 17.1 get_kv_cache_config() 阶段跳过共享层

`Attention.get_kv_cache_config()` 只对需要 KV cache 的 layer 生成 spec；共享层通过：

```text
get_shared_kv_cache_layers(vllm_config)
```

在 `init_attn_backend()` 中被识别。

位置：`vllm/v1/worker/gpu/attn_utils.py` 中的 `get_shared_kv_cache_layers()`

### 17.2 初始化时加入 target group

`init_attn_backend()` 会调用：

```text
add_kv_sharing_layers_to_kv_cache_groups(
    shared_kv_cache_layers, kv_cache_config.kv_cache_groups
)
```

位置：`vllm/v1/worker/utils.py`

它会把共享 layer 加进 target layer 所在的 KV cache group。

### 17.3 bind 后复用目标 kv_cache tensor

`bind_kv_caches()` 中：

```text
kv_caches[layer_name] = kv_caches[target]
```

这说明：

```text
共享层不拥有独立 raw tensor；
但 forward context 中仍然能通过 layer_name 找到 kv_cache；
这个 kv_cache 实际上指向 target layer 的 tensor。
```

### 17.4 kv_sharing_fast_prefill

如果开启 `cache_config.kv_sharing_fast_prefill`，ModelRunner 会创建：

```text
FastPrefillHelper
```

位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.initialize_kv_cache()` 与 `vllm/v1/worker/gpu/attn_utils.py` 中的 `FastPrefillBatchMetadata`

这类路径的目标是：

```text
prefill 阶段只让真正生成 KV cache 的 layer 参与，
共享层在 prefill 中可以复用 metadata。
```

---

## 18. KV connector 如何受 KV cache layout 影响

KV connector 要把 KV cache 在 worker 之间、设备之间或外部存储之间传输。

当前实现通过：

```text
get_kv_connector(vllm_config, kv_cache_config, kv_caches_dict, output_copy_stream)
```

注册每个 layer 的 kv_cache view。

位置：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner.initialize_kv_cache()` 与 `vllm/v1/worker/gpu/kv_connector.py` 中的 `ActiveKVConnector`

connector 直接消费 per-layer `[B, H, N, C]` view，并根据全局 layout 做跨设备 / 跨存储的字节拷贝。

布局相关的事实是：

```text
connector 在多个地方读取
cache_config.get_resolved_kv_cache_layout().is_block_outermost
来判断是否为 block 打包布局；
不同 layout 下，connector 需要不同的寻址 / 拷贝路径。
```

因此：

```text
KV cache layout 不只是 kernel 偏好，也会影响 KV transfer 的实现路径。
```

---

## 19. KV cache layout 如何进入 attention forward

KV cache 初始化完成后，每层 Attention 对象都有：

```text
attn_layer.kv_cache
```

每轮 forward 时，`set_forward_context()` 注入：

```text
attn_metadata
slot_mapping
```

模型内部 `Attention.forward()` 会通过：

```text
get_attention_context(layer_name)
```

拿到：

```text
attn_metadata
attn_layer
kv_cache
layer_slot_mapping
```

位置：`vllm/model_executor/layers/attention/attention.py` 中的 `get_attention_context()`

然后根据 backend 的：

```text
forward_includes_kv_cache_update
```

决定：

```text
backend impl.forward 内更新 KV cache；
或者先 unified_kv_cache_update()，再 attention forward。
```

这就是 KV cache layout 的最终消费点：

```text
backend impl 看到的是自己的 kv_cache shape；
attn_metadata 里有 block_table / slot_mapping / seq_lens；
impl 用这些信息按自身 layout 读写实际 memory。
```

---

## 20. layout、block table、slot mapping 的关系

可以把三者理解成不同层级的地址系统。

```text
block table：
  request row → physical block id。

slot mapping：
  token → flattened slot id。

KV cache tensor layout：
  flattened slot id 对应的 block / offset / head / K/V 在 tensor 中怎么排。
```

例如标准 attention cache（LBNHC 默认）：

```text
kv_cache shape = [num_blocks, num_kv_heads, block_size, 2 * head_size]
slot_id = block_id * block_size + offset
```

backend 可以把 `slot_id` 解释成：

```text
block_id = slot_id // block_size
offset = slot_id % block_size
kv_cache[block_id, :, offset, :head_size]   # key
kv_cache[block_id, :, offset, head_size:]   # value
```

逻辑 shape 不变时，layout 只改变物理 stride。

所以：

```text
slot mapping 不直接关心 LBNHC / LBHNC；
backend kernel 和 kv_cache tensor stride 共同决定物理访问方式。
```

---

## 21. KV cache dtype 和 quantized layout

`AttentionSpec` 的 `dtype` 和 `kv_quant_mode` 会影响 `page_size_bytes`。

普通 fp16 / bf16：

```text
block_size * num_kv_heads * (head_size + head_size_v) * dtype_size
```

量化格式通过 backend 的 `customize_spec()` 设置：

```text
num_head_slots
state_content_bytes
page_size_padded
block_stride_alignment
```

例如：

```text
per-token-head quant scale → num_head_slots / state_content_bytes 调整；
NVFP4                     → 最后一维变成 packed full dim；
fp8_ds_mla / mxfp4_mla    → state_content_bytes 直接给出每 token 字节数。
```

这说明：

```text
KV cache dtype 不只是 tensor dtype；
它可能改变每个 slot 的 packed layout、scale 存储和最后一维 shape。
```

---

## 22. Encoder-only / no-KV layer 如何处理

不是所有 attention layer 都需要 KV cache。

### 22.1 get_kv_cache_config() 会跳过 no-KV layer

`Attention.get_kv_cache_config()` 中：

```text
if self.attn_type in (AttentionType.ENCODER_ONLY, AttentionType.ENCODER):
    return None
```

位置：`vllm/model_executor/layers/attention/attention.py` 中的 `Attention.get_kv_cache_config()`

如果 layer 不需要 KV cache，返回 None，就不会进入 KV cache manager。

### 22.2 encoder-only layer 不进入 KV cache group

`EncoderOnlyAttention` 仍然继承 `Attention`，但：

```text
get_kv_cache_config() → None
builder 强制 causal = False
```

位置：`vllm/model_executor/layers/attention/encoder_only_attention.py`

因此它没有 KV cache spec，也没有对应 KV cache group。

含义是：

```text
某些 layer 需要 metadata / attention group 管线，
但不一定需要独立真实 KV cache allocation。
```

---

## 23. 一个完整例子：普通 FlashAttention KV cache

假设：

```text
backend = FlashAttention
num_blocks = 1000
block_size = 16
num_kv_heads = 8
head_size = 128
dtype = bf16
layout = LBNHC（旧名 NHD）
```

`AttentionSpec.page_size_bytes`：

```text
16 * 8 * (128 + 128) * 2 bytes = 65536 bytes
```

每层 raw tensor 大小约：

```text
1000 * 65536 bytes
```

ModelRunner 分配：

```text
torch.zeros(size, dtype=torch.int8)
```

然后 per-layer view：

```text
(1000, 8, 16, 256)
```

其中最后一维 256 个 bf16 元素包含 128 个 K + 128 个 V。

最终 attention backend 可以按：

```text
kv_cache[block_id, kv_head, offset, :head_size]   # K
kv_cache[block_id, kv_head, offset, head_size:]   # V
```

访问逻辑 KV。

---

## 24. 一个完整例子：FlashInfer Blackwell HND

假设同样是标准 attention，但在 Blackwell 上自动选择 FlashInfer。

FlashInfer：

```text
supported_kv_cache_layouts() → (LBHNC, BLHNC)
```

engine core 解析后记录：

```text
cache_config.kv_cache_layout = "LBHNC"
```

然后逻辑 shape 仍是：

```text
(num_blocks, num_kv_heads, block_size, 2 * head_size)
```

但 stride order 变成：

```text
(0, 1, 2, 3, 4)  # 5D [L, B, H, N, C] identity
```

per-layer 物理顺序变成：

```text
num_blocks, num_kv_heads, block_size, 2 * head_size
```

对比 LBNHC：

```text
num_blocks, block_size, num_kv_heads, 2 * head_size
```

对用户层看起来仍然是同一个 `kv_cache` 逻辑 shape，但 kernel 看到的内存连续性不同。

这就是：

```text
同一个 shape，不同 stride order，可以表示不同物理 layout。
```

---

## 25. 一个完整例子：MLA KV cache

假设 MLA backend：

```text
num_blocks = 1000
block_size = 64
head_size = 576
num_kv_heads = 1
dtype = bf16
```

MLA per-layer view：

```text
(1000, 1, 64, 576)   # 最后一维已按 bf16 view，等于 head_size
```

没有标准 attention 的：

```text
V 维度
多 head 维度
```

因为 MLA cache 存的是 compressed latent + rope 表示。

如果 dtype 是 `fp8_ds_mla`，`state_content_bytes` 会由 `get_fp8_ds_mla_row_bytes()` 给出，最后一维不再是 `head_size * dtype_size`，而是一个 packed blob。

所以不能把 MLA cache 当成普通 K/V cache 来理解。

---

## 26. 容易疑惑的点

### 26.1 KVCacheSpec.page_size_bytes 和 kv_cache view 是不是一回事？

不是。

```text
page_size_bytes：一页 / 一个 block 需要多少字节，用于内存预算和 raw buffer 分配。

kv_cache view：同一块 raw buffer 被 view 成什么 tensor shape / stride，用于 backend kernel 访问。
```

两者必须一致，但职责不同。

### 26.2 KVCacheTensor.layers 是不是等于 KV sharing？

不完全等于。

`layers` 表示这些 layer name 共用同一个 KVCacheTensor 描述；它可能来自 hybrid group memory pool 布局。

Cross-layer KV sharing 还会额外通过：

```text
shared_kv_cache_layers[layer] = target_layer
kv_caches[layer] = kv_caches[target_layer]
```

让两个 layer 指向同一个最终 kv_cache tensor。

### 26.3 block_size 和 kernel_block_size 谁决定 slot_mapping？

逻辑上，Scheduler / KVCacheManager 分配使用 `KVCacheSpec.block_size`。

但当 backend kernel block size 更小时，BlockTables / AttentionGroup 会把 allocation block 展开成多个 kernel blocks，最终传给 kernel 的 block table 和 cache shape 使用 kernel block size。

### 26.4 LBNHC / LBHNC 会改变 slot_id 吗？

通常不会改变 slot_id 的语义。

`slot_id` 仍然表达：

```text
block_id * block_size + offset
```

layout 改变的是 `kv_cache` tensor 的物理 stride，即同一个 block 内 head/token 维度的连续性。

### 26.5 backend selection 会改变 KV cache layout 吗？

会。

backend 可以通过：

```text
supported_kv_cache_layouts()
get_supported_kernel_block_sizes()
customize_spec()
```

影响全局 layout、spec 形状和 kernel block size。

### 26.6 为什么 raw tensor 用 int8 分配？

因为 `KVCacheTensor.size` 是字节数。

先用 int8 分配 raw bytes，后面再按 `kv_cache_spec.dtype` view 成 fp16 / bf16 / fp8 / 其他 dtype，并按 layout / stride 创建视图。

### 26.7 为什么多个 KVCacheTensor 可以共享一块 backing allocation？

因为不同 cache group 的 block id 同一时刻只属于一个 group，地址范围可以重叠。

源码注释：

```text
Tensors whose address ranges overlap alias the same bytes: cache groups overlay each other, which is sound because a block ID is owned by one group at a time.
```

### 26.8 MLA 为什么不能简单复用标准 attention 的 layout？

因为 MLA cache 不是 K/V pair，而是 compressed latent KV + RoPE 相关表示；它的 page size、shape、prefill/decode forward 都不同于标准 attention。

### 26.9 KV cache layout 和 attention metadata 谁先决定？

初始化阶段先确定：

```text
backend 声明 → resolve_kv_cache_layout() → KVCacheConfig.kv_cache_layout
→ create_kv_cache_views() → kv_cache tensor
```

每轮执行再构造：

```text
block_table / slot_mapping / seq_lens → attention metadata
```

metadata 会引用已经存在的 kv_cache layout，但不会重新分配 KV cache。

---

## 27. 调试入口

调试 KV cache layout，建议按这条顺序看：

```text
1. Attention / MLAAttention.get_kv_cache_config()
   看每层生成什么 KVCacheLayerConfig / KVCacheSpec。

2. get_kv_cache_configs()
   看 specs 如何合并成 KV cache groups 和 KVCacheConfig。

3. resolve_kv_cache_block_sizes()
   看 scheduler_block_size / hash_block_size。

4. resolve_kv_cache_layout()
   看全局 layout 如何由 backend 声明汇总出来。

5. GPUModelRunner.initialize_kv_cache()
   看 backend groups、kernel_block_sizes、BlockTables 怎么初始化。

6. prepare_kernel_block_sizes()
   看 allocation block size 和 kernel block size 是否不同。

7. allocate_kv_cache()
   看 raw tensor size 和共享 backing allocation。

8. create_kv_cache_views()
   看 compute_layer_kv_cache_shape_bytes / compute_layout_strides / storage_block_size。

9. bind_kv_caches()
   看每个 layer 的 kv_cache 是否绑定到 Attention 对象。

10. set_forward_context() / get_attention_context()
    看 forward 时 layer 是否取到正确 kv_cache / metadata / slot_mapping。

11. backend impl.forward()
    看 backend 如何解释 kv_cache layout。
```

常用源码位置：

```text
vllm/v1/kv_cache_interface.py 的 KVCacheSpec
vllm/v1/kv_cache_interface.py 的 KVCacheConfig
vllm/v1/kv_cache_interface.py 的 create_kv_cache_views()
vllm/v1/kv_cache_layout.py 的 KVCacheLayout
vllm/v1/core/kv_cache_planning.py 的 get_kv_cache_configs()
vllm/v1/core/kv_cache_utils.py 的 resolve_kv_cache_block_sizes()
vllm/v1/attention/backend.py 的 AttentionBackend
vllm/v1/attention/backends/utils.py 的 resolve_kv_cache_layout()
vllm/v1/worker/utils.py 的 allocate_kv_cache()
vllm/v1/worker/gpu/attn_utils.py 的 init_kv_cache() / bind_kv_caches()
```

---

## 28. 最终可以记成一张表

| 阶段 | 主要函数 / 类 | 核心产物 | 作用 |
|---|---|---|---|
| 层声明 | `Attention.get_kv_cache_config()` / `MLAAttention.get_kv_cache_config()` | `KVCacheLayerConfig` / `KVCacheSpec` | 描述每层 KV cache 格式与 manager |
| group 构造 | `get_global_kv_cache_groups()` | `KVCacheGroup` | 把共享 block table 的层分组 |
| config 生成 | `get_kv_cache_configs()` | `KVCacheConfig` | 决定每个 worker 分配多少 blocks / tensors |
| block size 解析 | `resolve_kv_cache_block_sizes()` | scheduler / hash block size | 决定调度和 block hash 粒度 |
| layout 解析 | `resolve_kv_cache_layout()` | `KVCacheLayout` | 决定逻辑维度到物理内存的映射 |
| backend 协议 | `supported_kv_cache_layouts()` / `get_supported_kernel_block_sizes()` | layout 偏好 / kernel block 要求 | 决定 backend 如何消费 KV tensor |
| kernel block | `prepare_kernel_block_sizes()` | kernel block sizes | 适配 backend kernel block 要求 |
| raw 分配 | `allocate_kv_cache()` | int8 raw buffer | 按字节分配显存 |
| reshape | `create_kv_cache_views()` | per-layer kv_cache view | 把 raw buffer view 成 `[B, H, N, C]` |
| 绑定 | `bind_kv_caches()` | `attn_layer.kv_cache` | 让 attention forward 能取到 KV cache |
| 执行 | `backend impl.forward()` | attention output | 按 layout + metadata 读写 KV cache |
| connector | `get_kv_connector()` | transfer registration | 让 KV connector 能 load/save KV |

---

## 29. 总结

KV cache layout 和 backend 的关系可以压缩成下面这条线：

```text
Attention layer
  → get_kv_cache_config()
  → KVCacheSpec(page_size_bytes, block_size, dtype, head info)
  → get_kv_cache_configs()
  → KVCacheConfig(num_blocks, kv_cache_tensors, kv_cache_groups, kv_cache_layout)
  → GPUModelRunner.initialize_kv_cache()
  → prepare_kernel_block_sizes()
  → allocate_kv_cache()            # raw int8 bytes
  → create_kv_cache_views()
      → compute_layer_kv_cache_shape_bytes()
      → compute_layout_strides()
  → bind_kv_caches()
  → set_forward_context(attn_metadata, slot_mapping)
  → Attention.forward()
  → backend impl.forward(kv_cache, attn_metadata)
```

最小心智模型是：

```text
KVCacheSpec 负责“算容量”；
KVCacheConfig 负责“安排分配”；
KVCacheLayout 负责“声明物理顺序”；
AttentionBackend 负责“声明 kernel block 要求和 layout 偏好”；
GPUModelRunner 负责“把 raw bytes reshape 并绑定到 layer”；
attention metadata 负责“告诉 kernel 本轮读写哪些 block / slot”；
backend impl 负责“按自己的 layout 真正读写 KV cache”。
```

如果只记住一句话：

```text
vLLM 的 KV cache 不是固定形状的大张量，而是一组由 KVCacheSpec 预算、KVCacheConfig 分配、KVCacheLayout 定义物理顺序、ModelRunner reshape/bind、attention metadata 定位读写位置的 backend-specific memory view。
```
