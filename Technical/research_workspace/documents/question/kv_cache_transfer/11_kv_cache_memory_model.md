# 11. KV Cache 的显存模型：VA、物理页与 base_addr

源码位置：

- `vllm/v1/worker/gpu_worker.py`
- `vllm/v1/worker/utils.py`
- `vllm/utils/mem_utils.py`
- `vllm/v1/core/kv_cache_planning.py`
- `vllm/v1/core/kv_cache_config_builder.py`
- `vllm/v1/kv_cache_interface.py`
- `vllm/v1/kv_cache_layout.py`
- `vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py`
- `vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/metadata.py`

本问题关注：vLLM 拉起服务时 GPU/NPU 显存被谁占用；KV cache 的大小如何推导、何时分配；base_addr 从哪里来、是逻辑编号还是真实地址；"连续 VA 段"与"物理页散落"如何同时成立；散落的物理页对 RDMA/HCCL 注册和传输性能有何影响。

---

## 1. 启动时显存被谁占用

```text
模型权重          静态，常驻，TP/PP 切分后每 rank 持有分片
KV cache          动态，占比最大，启动时一次性预分配
激活/临时缓冲      forward 中间张量、logits/sampling buffer
CUDA graph        capture 的静态输入张量 + graph 结构
通信缓冲          NCCL/HCCL buffer、KV transfer staging buffer
框架固定开销       CUDA context / driver 保留区、allocator 碎片保留
```

## 2. KV cache 大小如何推导

源码链路（v1 路径）：

- 预算 = `total_memory × gpu_memory_utilization`，**不是 free × util**：
  `vllm/v1/worker/utils.py` 的 `request_memory()` 用
  `MemorySnapshot.total_memory × CacheConfig.resolved_gpu_memory_utilization` 向上取整；
  启动时物理 free 不足该值则 `raise ValueError`，服务拉不起。
  例外是 `enable_extensible_kv_cache`：此时预算只是上限，超出 free 只是多预留地址空间。
- 手动指定 `CacheConfig.kv_cache_memory_bytes` 时，`GPUWorker.determine_available_memory()`
  跳过内存 profiling，直接按该值预留，只保留一次 `profile_run()` 用于编译。
- profile 阶段：`memory_profiling()`（`vllm/utils/mem_utils.py`）包住 `profile_run()`，
  进出各执行一次 `gc.collect() + torch.accelerator.empty_cache()`。
  `MemoryProfilingResult.non_kv_cache_memory = total_consumed + transient_peak_headroom`，
  其中 `total_consumed` 用前后两次 `device_memory_info()`
  （`torch.accelerator.get_memory_info`）的 free 差测量，
  `transient_peak_headroom` 是 torch 峰值与当前分配之差。
- 最终大小（`GPUWorker.determine_available_memory()`）：

```text
available_kv_cache_memory
  = requested_memory - non_kv_cache_memory - cudagraph_estimate

non_kv_cache_memory
  = 权重 + profile 峰值激活 + 非torch（NCCL 等）
```

`cudagraph_estimate` 来自 `GPUModelRunner.profile_cudagraph_memory()`，由
`VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS` 控制是否计入；部分平台还会补一个
`kv_cache_transient_reserve_bytes()` 下限。

- 块数由 `get_kv_cache_configs()`（`vllm/v1/core/kv_cache_planning.py`）算：
  `num_blocks = available_memory // bytes_per_block`，再取所有 worker 的最小值
  （`min_num_blocks`）并让每个 rank 按该块数重新物化 tensor（`shrink_kv_cache_configs()`
  或 builder 的 `get_kv_cache_config_from_groups()`）。
- `BlockPool` 永久保留一个 null block，容量检查按 `num_blocks - 1` 计
  （`_check_enough_kv_cache_memory()`）。

时序要点：

```text
CUDA context 建立
→ 加载权重
→ memory_profiling（前后 empty_cache）
→ get_kv_cache_configs 算 num_blocks
→ allocate_kv_cache 分配 KV cache backing（默认之后运行期不再 malloc）
→ capture CUDA graphs / sampler warmup
```

- 默认是静态快照：运行期不扩容，耗尽走 preemption。
- `enable_extensible_kv_cache` 是例外：backing 由 `ExtensibleKVCache` 管理，
  warmup 后按实测占用增长（`extend_kv_cache()`），最后用
  `finalize_extensible_kv_cache()` / `shrink_kv_cache_configs()` 定到所有 rank 的最小块数。
- 启动后其他进程释放显存，vLLM 不会感知。
- sleep/wake 机制（`GPUWorker.sleep()` / `GPUWorker.wake_up()`）会显式释放、唤醒重申请。

### 2.1 显存公式与代码依据

单页大小（`KVCacheSpec.page_size_bytes`）：

```text
page_size_bytes = num_heads × num_states × state_content_size_bytes
                  （page_size_padded 存在时取 padding 后的值）
```

一个 group 的一块（`KVCacheGroup.page_size_bytes`）：

```text
group.page_size_bytes = Σ 本 group 每个 layer 的 page_size_bytes
```

每个 block 占用（`_get_kv_cache_bytes_per_block()`）：

```text
layer-outer 布局：bytes_per_block = max over groups ( Σ _get_layer_block_stride(spec) )
block-outer 布局：bytes_per_block = round_up(max(group.page_size_bytes), lcm(对齐))
```

backing 与块数（`get_kv_cache_config_from_groups()`、`get_kv_cache_configs()`）：

```text
size        = bytes_per_block × num_blocks
num_blocks  = available_kv_cache_memory // bytes_per_block
```

tensor 内寻址（`KVCacheTensor` 文档字符串、`allocate_kv_cache()`）：

```text
layer l 的 block b 起始字节 = offset + l × layer_stride + b × block_stride
```

`allocate_kv_cache()` 断言所有 `KVCacheTensor.size` 相同，只分配一块
`torch.zeros(size, dtype=torch.int8)` backing（`_allocate_kv_cache_buffer()`），
再用 `create_kv_cache_views()` 的 `torch.as_strided(..., storage_offset=raw.storage_offset()
+ kv_cache_tensor.offset)` 把每层映射成 `[B, H, N, C]` 视图。

`layer_stride` / `block_stride` 的实际取值来自 `compute_layout_strides()`：
它按 `KVCacheLayout` 的 stride permutation（如 `LBHNC`、`BLHNC`）从内向外累乘，
并把 `KVCacheTensor` 已定的 `layer_stride` / `block_stride` 作为 fixed strides 固定下来。
因此：

```text
layer-outer 布局（L 最外）：layer_stride = page × num_blocks，block_stride = page
block-outer 布局（B 最外）：layer_stride = page，block_stride = 所有层 page 的打包块
```

`KVCacheTensor` 的地址区间允许重叠：不同 cache group 互相 overlay，
因为同一个 block id 在任一时刻只属于一个 group。

## 3. "散落的空闲显存"会不会分给 KV cache

会。只要拉起那一刻物理上 free：

- `init_snapshot.free_memory` 由 `MemorySnapshot.measure()` 调
  `device_memory_info()` 取得，是驱动视角的全局 free，不关心历史碎片；
- profile 前后的 `empty_cache()` 已把进程内临时碎片归还驱动；
- KV cache 大 tensor 走全新大分配（`torch.zeros`），所有 free 物理页可用。

拿不到的只有三种：别的进程占的、context/driver 保留的、
`empty_cache` 时仍被活跃张量持有的。

## 4. base_addr 是什么

**不是逻辑编号，是真实设备地址**，来自 `cache.data_ptr()`：

> 本节起出现的 `pool_worker.py`、`metadata.py`、`set_group_buffers()`、`prepare_value()` 都属于 vllm-ascend 的 ascend_store 实现（`vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/`），不是 vllm 上游代码；vllm 上游只负责 `allocate_kv_cache`、`create_kv_cache_views` 和把 buffer 交给 connector。

- 采集：`pool_worker.py` 的 `register_kv_caches()` → `_register_kv_caches()`
  遍历每层 cache tensor，逐个 `data_ptr()` 追加到 `kv_caches_base_addr`，
  并按 group 写入 `group_kv_caches_base_addr` / `group_block_len` / `group_block_stride`
  （`_infer_cache_group_metadata()`）。
- 注册：`set_group_buffers()`（`metadata.py`）原样接收这些 group 级地址与 stride。
- 使用：`prepare_value()` 纯算术寻址：

```python
addr = base_addr + block_id * block_stride + byte_start
```

一个 base_addr 条目可能对应多个 segment（`group_cache_entry_segments`），
`byte_start` 是该请求 token 区间在 block 内的字节偏移，不是 0。

严格说是设备虚拟地址（VA），由 NPU SMMU 翻译到物理地址；
block_id 才是逻辑的（block table 里的索引）。

## 5. 60 层 = 60 个 base_addr？

账面上是：base_addr 条目数 = 层数 × 每层 cache entry 数。

| 模型/后端                | 每层 entry 数 | 60 层的 base_addr 数 |
|--------------------------|---------------|----------------------|
| MLA/DSV3（单 latent）     | 1             | 60                   |
| DSV4（main + indexer）    | 2             | 120                  |
| MHA K/V 分开后端          | 2             | 120                  |

但 entry 数 ≠ 物理内存块数。这 60/120 个 tensor 经常是同一块大 flat
buffer 的 views：

- vLLM 侧 `allocate_kv_cache()` 只分配一块 backing，各层用 `create_kv_cache_views()`
  做 `as_strided` 视图；比分块传输更细的场景还给单层切出多个 segment。
- ascend_store 侧 `_get_storage_key()` 取 `untyped_storage().data_ptr()` 做 key，
  `_register_kv_caches()` 对同 storage 的地址取 min/max 合并成一个 region，
  注册 MR 时按 storage 而不是按层。

60 个 base_addr 是寻址粒度（layerwise 传输定位"第 N 层的 block M"），
物理上是同一块预分配显存的不同偏移。

## 6. 连续 VA 段 ≠ 连续物理内存

VA 本质上只是编号：相邻地址编号代表"逻辑上相邻的字节"，不承诺物理相邻。
`torch.zeros(size, dtype=torch.int8)` 时发生的事：

```text
第 1 步  向驱动要 size 大小的地址空间
        → VA 无限（64bit），划一段连续编号 [0x100000000, +size)
第 2 步  驱动从 HBM 空闲池找物理页（典型 2MB 一页）
        → 哪有空放哪，不要求相邻
第 3 步  页表记录映射
```

页表形态（示意）：

```text
虚拟地址(编号)                物理位置(HBM)
──────────────────────────────────────────
0x100000000 + 0~2MB     →   物理页 @ 0x5F8000000
0x100000000 + 2~4MB     →   物理页 @ 0x212000000    ← 跳到很远
0x100000000 + 4~6MB     →   物理页 @ 0x5F8200000    ← 跳回来贴着第一页
    ...                            ...
```

左边连续、右边不连续，两句描述同时成立，因为说的是同一块东西的两面。

每个使用者都不需要物理连续：

| 谁在访问            | 怎么找到物理内存              | 关心物理连续吗 |
|---------------------|-------------------------------|----------------|
| NPU 算子            | load/store 走 SMMU 翻页表     | 不关心         |
| base_addr+stride    | 纯 VA 算术                    | 不涉及         |
| RDMA/HCCL DMA       | 注册时驱动替它翻页表生成 SGL   | 不要求         |

60 个 `data_ptr()` 是同一段连续 VA 编号里的 60 个不同起点，
`base_addr + block_id × block_stride + byte_start` 自始至终只在 VA 上做加法。

一个佐证：`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
（CUDA VMM）能 "remap a virtual address range to different physical
pages"（`vllm/config/vllm.py` `_verify_kv_transfer_compat()` 的注释）——
能 remap 恰恰说明 VA 背后的物理页本来就是页粒度映射、可散布的。

心智模型：页表是图书馆索引卡——书架号连续排（VA 连续），
每张卡指向的书在仓库哪个格子由仓库当时哪有空决定（物理散落）。
所有操作只跟卡片打交道，只有搬运工真正去仓库时才按卡片找格子。

## 7. 散页对 RDMA/HCCL 性能的影响

注册时（一次性）：

- `reg_mr` 走页表、pin 页、生成 SGL。物理页越碎 SGL 越长。
- 实际形态是 **2MB 粒度散落**（NPU/GPU 大块分配天然大页背书），
  不是 4K 粒度：几十 GB MR 的 SGL 段数是几千，注册成本在百 ms 量级。
- MR 启动时注册一次、全生命周期复用，不进稳态路径。

传输时（稳态）基本无感：

- PCIe 事务本来就是 TLP 粒度（payload 典型 256B~4KB），
  物理连续不可能"一次搬几十 MB"，散页与连续页在这层无区别。
- RDMA 引擎对 SGL 流水线处理，段开销摊到 MB 级数据块可忽略。
- 2MB 段背书下 IOTLB 条目少、命中率高。

代码里已经在做的对的事：

- `pool_worker.py` `_align_kv_ptrs`：hybrid 场景下把同 storage 的注册区起点
  向下对齐到 `DEVICE_BUFFER_ALIGNMENT`（2MB），补偿层在 tensor 内分布不均导致的偏移。
- `pool_worker.py` `_register_kv_caches()`：同 storage 多层地址 min/max 合并成一个
  region，MR 数量从"层数"降到"storage 数"。
- `sparse_kv_offload_manager.py`：`_CPU_CACHE_ALIGNMENT = 2MB`，
  CPU 侧 pin memory 同样按 2MB 对齐。

真正会差的情况：4K 粒度真散页（大块分配不会出现）、
频繁 reg/dereg、IOTLB 容量小 + 工作集巨大导致 TLB 抖动。

## 8. expandable_segments 为什么被禁止

`vllm/config/vllm.py` 的 `_verify_kv_transfer_compat()`：
配置了任何 KV connector 时显式 `raise ValueError` 拒绝
`expandable_segments:True`（除非启用 cumem allocator，或 sleep mode 自动切到
CuMemAllocator 的 pool）。

原因：VMM 会把 VA remap 到不同物理页，已注册的 MR
（ibv_reg_mr、Mooncake、ascend_store 的 registered_regions）
会指向 stale 物理页，第一次 RDMA 就报
`IBV_WC_REM_ACCESS_ERR` / `NIXL_ERR_REMOTE_DISCONNECT`。

结论：走 RDMA 注册的路径必须放弃动态重映射能力——
对 pinned 内存，地址稳定比碎片治理重要。

---

## 9. 一句话心智模型

```text
KV cache 显存 = 启动时一次大分配的连续 VA 段，
物理页由驱动页表映射、可散落；
block_id 是逻辑索引，base_addr 是 VA，
offset + layer × layer_stride + block_id × block_stride 在 VA 上算术寻址；
RDMA 注册 pin 的是 VA 段背后的物理页，2MB 粒度散落无碍性能。
```
