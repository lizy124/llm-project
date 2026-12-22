# Layerwise 池化查询耗时深入分析与降耗建议

> 分析日期：2026-12-21  
> vLLM-Ascend 基线：`main@5282d54e83addee04e32e88a9b9d6709b18f9804`  
> 本地配套 vLLM 源码：`39f7b0ba2983b422da546a79e728b67e3009d7b6`（只用于解释 Core 的同步调用和 cache-manager 归约）  
> 范围：`AscendStoreConnector` 的普通 layerwise 池化，覆盖 MemCache/GVA 与 Mooncake/block-key；不覆盖 `store_tp_size` 共享池，也不覆盖 `use_layerwise=false` 的 whole-block ZMQ 查询。  
> 方法：逐函数源码走读、调用次数与 key 数量推导、现有 UT 契约核对、Git 历史核对。本次没有连接 NPU 环境，也没有运行真实 MemCache/Mooncake SDK benchmark；本机未执行 UT，所列 UT 均为现有断言的静态证据，不代表本次执行通过；文中不把理论分解写成实测占比。

---

## 0. 结论先行

### 0.1 查询耗时主要由哪些部分组成

一次 layerwise 查询不能只按“一次 lookup RPC”理解。当前 main 的完整元数据路径至少包含以下六类成本：

1. **调度器串行等待**：Core 在 waiting 请求的调度循环内同步调用 `get_num_new_matched_tokens()`；当前 layerwise scheduler 强制 `load_async=False`，后端调用返回前，本请求及同一调度循环中的后续调度工作无法继续。
2. **查询候选集生成**：token 长度对齐、本地 HBM 前缀跳过、hybrid reachability mask、各 group 的 hash 视图、逐 block 构造物理 key、展平 key 列表。物理 key 数随 block 数、group 数、PP stage、head/TP rank，以及部分 state group 的 PCP/DCP shard 数放大。
3. **后端元数据调用**：MemCache 默认每 group 调一次 `batch_get_key_info()`，Mooncake 每 group 调一次 `batch_is_exist()`。这些调用在 group 循环内串行执行；MemCache 默认查询还会同步等待 SSD-only 数据 rewarm 到 DRAM。
4. **Python 结果校验与逻辑归约**：逐 key 校验状态、按 block 要求所有 shard 同时可读、构造 `exists` 集合，再由 coordinator/cache manager 求最长可恢复前缀。复杂 hybrid 可能需要多轮 manager 归约；SWA 低命中路径存在显式的 O(blocks) 扫描。
5. **MemCache worker 的第二次元数据解析与租约获取**：默认模式下，调度器只得到 hit token 数，worker 为真正读取还要对 public key 做 `batch_add_lease + batch_get_key_info`，private/partial key 按请求另查；新变为可读的 key 还可能触发第二轮 lease+info。
6. **可选 scheduler-lease 路径的 step 级准备**：开启 `use_scheduler_lookup` 后，命中探测改为 `exists`，但在 `build_connector_meta()` 仍会同步执行去重后的 `batch_get_key_info + batch_add_lease`。它主要减少 worker 重复准备，不是把同步等待从 scheduler 消除，也不保证总后端调用数单调下降。

### 0.2 能不能进一步降低

**可以，而且有明确的代码空间；但应先拆分计时，再按瓶颈选择方案。当前没有足够证据给出“某项一定降低多少毫秒/百分比”。**

推荐顺序：

| 优先级 | 方向 | 主要降低什么 | 判断 |
|---|---|---|---|
| P0 | 补齐分段计时与调用计数 | 让优化可归因 | 必做；当前现有 Prometheus 指标不覆盖 layerwise lookup |
| P0 | 将同一请求多个 group 的 vLLM→SDK 批量查询合并为一次 | group 间串行固定开销、Python/SDK 调用开销 | 语义可保持，优先级最高；真实网络 RPC 是否合并取决于 SDK |
| P0 | 对现有配置做受控 A/B：MemCache `use_scheduler_lookup`；Mooncake SSD 场景 `enable_ssd_prefetch` | 前者降低 worker 准备；后者避免 exist 查询同步等待 promotion | 都是已有能力，先实测再决定默认策略 |
| P1 | 安全缓存“key 字符串构造结果”，而非缓存命中结果；复用 hash hex 和静态 key 片段 | 长 prompt、多 shard 下的 Python CPU | 不改变池一致性，风险低于命中缓存 |
| P1 | 冷 miss 快速失败；仅 contiguous 路径先做，coordinator 路径不贸然套用 | 低命中率下无效 key 构造、后端 key 扫描 | 需处理多 group 和后端 rewarm/prefetch 副作用 |
| P2 | 有界、可取消、区分 DRAM/SSD 的异步 lookup | scheduler 被 SSD promotion 阻塞的墙钟时间 | 曾合入后回退；只能作为实验开关重新验证，不能直接恢复旧实现 |
| P2 | SDK 支持原子 `lease+key_info`、prefix-probe 或更紧凑的二进制 key/hash 协议 | worker 重复 RPC、lease 竞态重试、key payload 与 pybind 成本 | 收益上限更高，但跨仓改动和兼容性成本最大 |

**不建议首先做跨请求命中结果缓存。** 当前源码明确禁止它的原因仍然成立：正缓存可能在驱逐后虚报命中，负缓存可能遮蔽新保存的 block。

---

## 1. 范围与术语：三个容易混在一起的“查询”

### 1.1 Scheduler 命中查询

入口链路：

```text
vLLM Scheduler.schedule()
  └─ connector.get_num_new_matched_tokens(request, block_aligned_local)
     └─ BaseKVPoolScheduler.get_num_new_matched_tokens()
        └─ LayerwiseKVPoolScheduler._lookup_external_hit_tokens()
           ├─ GVA: _get_layerwise_hit_tokens()
           │   ├─ hybrid: _lookup_layerwise_with_coordinator()
           │   └─ plain : _lookup_layerwise_contiguous()
           └─ block-key: _get_block_key_layerwise_hit_tokens()
               ├─ hybrid: _lookup_layerwise_with_coordinator()
               └─ plain : _lookup_block_key_contiguous()
```

证据位置：

- `vllm/v1/core/sched/scheduler.py:1191-1238`：先求本地 prefix hit，再同步调用 connector；返回 `None` 时请求被跳过，说明 Core 已有支持异步 deferred lookup 的协议点。
- `ascend_store/pool_scheduler.py:295-372`：清理旧 load spec、执行外部查询、构造 `LoadSpec`。
- `ascend_store/layerwise/pool_scheduler.py:73`：`self.load_async = False`，所以当前 main 的 layerwise 查询本身是同步完成，不会因通用 `load_async` 配置自动异步化。
- `ascend_store/layerwise/pool_scheduler.py:292-346`：GVA 与 block-key 的路径分派。

### 1.2 Worker 读取前的地址/session 准备

命中查询只回答“可复用多少 token”，还没有完成真正的数据读取准备：

- MemCache/GVA 在 worker 上执行 `_prepare_load_gvas()`，解析 GVA 并加 read lease。
- Mooncake/block-key 在 worker 上执行 `batch_get_session_start()`，打开后续逐层 GET session。

入口为 `prepare_layerwise_step()` → `process_layer_data()` → `data_plane.prepare_sessions()`，见：

- `layerwise/pool_worker.py:696-753`
- `layerwise/pool_worker.py:1663-1714`
- `layerwise/planes/gva.py:81-91,354-385`
- `layerwise/planes/block_key.py:88-99,123-141`

本文将这部分单列为 **worker preparation**。它发生在 forward 前，可能影响 TTFT，但不应与 scheduler 的 hit lookup 混为一个计时样本。

### 1.3 逐层 GET 不是本文的 lookup

`batch_copy`、`batch_get_into_multi_buffer_ranges`、首层预取、跨层 GET 合并属于数据传输。近期 #27136 的“合并相邻层 GET”和 #26919 的“跨 prefill chunk 避免重复读”都很重要，但它们优化的是 worker 数据传输/session 路径，**不能直接当作 scheduler 查询耗时的下降证据**。

---

## 2. 当前代码调用链的逐步拆解

### 2.1 查询前的边界和对齐处理

`BaseKVPoolScheduler.get_num_new_matched_tokens()` 每次进入先删除旧 `load_spec`，防止 waiting 请求再次查询时沿用旧计划（`pool_scheduler.py:312-325`）。随后：

1. `_lookup_reuse_limit()` 在 bounded/hybrid 路径以 `num_tokens-1` 或 granularity 对齐值限制可复用终点（`pool_scheduler.py:282-293`）。
2. layerwise GVA offload 且要求 aligned state 时，先定位可 replay 的 checkpoint，再查前缀（`layerwise/pool_scheduler.py:315-336`）。
3. EAGLE 下可能把查询终点截到最后一个完整 block 之前。
4. 有 coordinator 时走 reachability-aware 查询；否则走 contiguous 查询。

这些步骤通常只是整数运算和少量对象操作，单次绝对耗时未必大，但它们决定后续实际查询的 token 范围和 block 数，不能从耗时模型中省略。

### 2.2 Contiguous：每个 group 单独构造、查询、折叠

核心代码在 `layerwise/pool_scheduler.py:391-445`：

```python
for group_id, effective_block_size in enumerate(group_block_sizes):
    group_block_hashes = get_block_hashes(...)
    query_start_block = min(skip_tokens // effective_block_size, ...)
    group_block_hashes = group_block_hashes[query_start_block:]
    keys_by_block = [
        self._make_layerwise_hit_check_keys(group_id, block_hash_to_str(bh))
        for bh in group_block_hashes
    ]
    block_hits = self._query_layerwise_block_hits(keys_by_block)
    # 只数从起点开始的连续 hit；但后端查询在此之前已经覆盖全部候选 block
```

关键性质：

- `get_block_hashes()` 对大 block 使用 lazy view，只取末级 chained hash，没有先复制整个 hash 列表，见 `pool_keys.py:82-112`。这部分已经避免了不必要的 hash 展开。
- 非 layerwise-offload 的 GVA contiguous 会跳过 `num_computed_tokens` 对应的本地前缀，避免 rewarm 本地已有数据（`layerwise/pool_scheduler.py:447-478`）。
- layerwise offload 因跨层 buffer 复用可能已驱逐本地早期层，必须把 `skip_tokens` 置 0，重新查询本地已计算前缀；UT `test_layer_reuse_still_queries_locally_computed_prefix` 对此有明确约束。
- 单 group Mooncake block-key contiguous 当前固定从 0 扫描第一 group，不使用 `num_computed_tokens`（`layerwise/pool_scheduler.py:480-500`）。
- 多 group GVA contiguous 最终取各 group hit token 的最小值。
- **先全量查询，再数连续前缀**。首个 block miss 时仍已构造并查询该 group 的全部候选 key；这是冷 miss 场景的明确优化点。

### 2.3 Hybrid coordinator：查询和命中归约是两阶段成本

`_lookup_layerwise_with_coordinator()` 在 `layerwise/pool_scheduler.py:348-389` 中向 coordinator 提供 `query_group_hits()` 回调。每个 group 的处理为：

1. 跳过本地完整 block；
2. 跳过 reachability mask 不允许的 block；
3. 为剩余 block 生成全部物理 key；
4. 调后端查询；
5. 仅将可读 block 的 hash 返回给 coordinator。

`coordinator.find_reachable_hit_tokens()`（`coordinator.py:338-390`）随后：

```text
aligned_len = ceil(token_len / lcm_block_size)
lookup_masks = lookup_mask(aligned_len)
for group in cacheable_groups:
    hits = query_group_hits(...)        # 这里发生真实后端调用
    exists.update((group, hash_bytes))  # Python set 聚合
find_longest_cache_hit(..., ExternalCachedBlockPool(exists))
```

因此 hybrid 查询耗时不是 backend 返回就结束，还包括：

- mask 获取和复制；
- `BlockHash → bytes` 转换及 set 插入；
- manager 对 `exists` 的反复 membership 查询；
- 多 manager 的命中长度仲裁。

`lookup_mask()` 使用容量 32 的 `lru_cache` 缓存 reachability mask 的原始计算（`coordinator.py:36-38,171-174,326-336`），但会向调用方返回 mask copy，避免共享可变对象。mask 缓存只减少 mask 推导，不减少后端 key 查询。

`_find_hit_blocks()` 在单 attention-group 时只调用一次 manager；复杂 hybrid 下进入 `while True`，按当前最短命中长度反复约束其他 manager，直到稳定（`coordinator.py:400-476`）。所以其后端查询次数仍是每 group 一次，但 **CPU 归约可能超过一轮**。

### 2.4 物理 key 展开是主要乘数之一

`LayerwiseKeyBuilder.make_hit_check_keys()`（`backend/layerwise_keys.py:92-103`）的循环顺序为：

```python
for stage in owner_stages_or_all_pp_stages:
    for pcp_rank in required_pcp_shards:
        for dcp_rank in required_dcp_shards:
            for rank in range(num_ranks):
                make_full_key(...)
```

定义：

- `B_g`：group `g` 实际参与查询的 block 数（已扣除本地前缀和 mask）；
- `H_g`：head/TP/KVPP rank 数；
- `S_g`：该 group 拥有的 PP stage 数，未提供 owner map 时为全部 PP stage；
- `P_g`：只有 PCP-sharded state group 为 `pcp_size`，普通 attention 的 PCP replica 共享对象，故为 1；
- `C_g`：需要独立 DCP key 时为 `dcp_size`，否则为 1；
- `D_g`：普通/mixed group 额外追加的 DSpark draft key 数；draft-only group 是特例，只查询 draft key，不再包含普通 target key。

则对普通/mixed group，单请求物理 key 总数为：

```text
K = Σ_g B_g × (H_g × S_g × P_g × C_g + D_g)
```

若某 group 属于 `dspark_draft_only_group_ids`，该 group 应改计 `B_g × D_g`，不能套用普通 group 的加法项。`layerwise/pool_scheduler.py:502-524` 进一步决定 `H_g`：普通 group 为 `tp_size/put_step`，sharded Mamba 或带 speculative state 的 group 为 `tp_size`，KVPP 开启时为 `kvpp_size`，并可能追加 draft keys。

一个仅用于说明量级的演算：若 4 个 group 都有 1024 个候选 block，PP=2、TP=1、PCP=8，其中一个普通 group、三个 PCP-sharded state group，且没有 DCP/DSpark，则：

```text
每逻辑位置 key 数 = 2 × (1 + 3×8) = 50
总 key 数 K       = 1024 × 50 = 51,200
```

这不是某个线上模型的实测值；真实 `B_g` 会因 group block size 和 mask 不同而不同。现有 UT `test_glm53_store.py:431-451` 包含 `pp_size × (1 + 3×state_shards)` 的同类 key 展开断言，`test_layerwise_owner_map.py:70-74` 则约束 owner map 能把只属于一个 PP stage 的 group 从全 stage 展开降为单 stage 展开。

每把 key 都经历字符串生成、列表保存、展平、SDK/pybind 输入转换以及结果校验。因而长 prompt、多 group、多 PP/PCP shard 下，不能只看网络 RTT。

### 2.5 后端调用及结果处理

`_query_layerwise_block_hits()`（`layerwise/pool_scheduler.py:526-554`）先把某 group 的二维 `keys_by_block` 展平，再同步调用后端，最后按 block 折叠：

```python
block_hit = all(readable[offset:offset + len(block_keys)])
```

也就是说，一个逻辑 block 只有在它的全部物理 shard 都满足条件时才命中。

#### MemCache/GVA 默认模式

```text
batch_is_readable(all_keys)
  └─ batch_get_key_info(all_keys)
     └─ DistributedObjectStore.batch_get_key_info(all_keys)
```

- `backend/memcache_backend.py:569-579` 的注释明确：默认 layerwise query 会等待 SSD-to-DRAM rewarm。
- `batch_is_readable()` 在 `memcache_backend.py:623-647` 逐 key 调 `size()`、`gva_list()`、整数转换并判断 `size>0 and any(gva>0)`。
- 后端结果回到 scheduler 后，还会再次做长度、bool 类型和 block 完整性校验。

所以 MemCache 默认查询时间可进一步写为：

```text
T_group = T_sdk_fixed + T_metadata_lookup + T_SSD_rewarm_if_any
          + T_info_object_parse + T_scheduler_validate
```

其中 `T_SSD_rewarm_if_any` 可能是数量级不同的尾延迟来源，但它只在 SSD-only/promotion 场景出现，不能用来解释纯 DRAM 的全部成本。

#### Mooncake/block-key

```text
batch_is_readable(all_keys)
  └─ batch_is_exist(all_keys)
     └─ MooncakeDistributedStore.batch_is_exist(...)
```

见 `backend/mooncake_backend.py:686-713`。`require_aligned_batch_results()` 对原生 `int` 结果已有快速路径，避免不必要的 ABC 检查和转换（`backend/base.py:76-94`），这部分优化已经存在，不应重复立项。

Mooncake 可配置 `enable_ssd_prefetch`：scheduler client 在 setup 时获得 prefetch 能力，`exists()` 传入 `ExistOptions(prefetch_to_memory=True)`。当前用户文档明确说明，此时查询返回存在性而不等待 promotion 完成（`kv_cache_pool_ascend_store.md:172-201`）。这条路径把 SSD 提升改为后台预取，与 MemCache 默认同步 rewarm 的行为不同。

### 2.6 调用次数的精确口径

设某请求有 `G_non_empty` 个实际存在候选 key 的 group：

- 默认 MemCache：`G_non_empty` 次 `batch_get_key_info`。
- Mooncake：`G_non_empty` 次 `batch_is_exist`。
- MemCache `use_scheduler_lookup=true`：命中探测为 `G_non_empty` 次 `exists`。

当前 UT 对这些行为有直接约束：

- `test_partial_group_block_is_still_queried` 观察两次调用的 key 数为 `[3,2]`，证明 group 查询没有合并。
- `test_sparse_swa_storage_still_yields_full_hit` 验证 mask 后只查询 4 个 FA key + 2 个 SWA key，同时说明查询数减少来自正确候选裁剪。
- `test_prefix_lookup_rechecks_after_save_and_eviction` 验证每次重新探测，而不是复用命中缓存。
- `test_hbm_prefix_is_not_queried_and_pool_tail_can_extend_hit` 验证普通非 offload 路径跳过本地前缀。

注意：这里的“次数”是 **vLLM 调 SDK 的次数**。SDK 内部是否把一次 batch 再拆成多个 master/存储节点 RPC，必须在对应 SDK/服务端另加计数，不能从 Python 层直接推断。

---

## 3. MemCache worker 二次查询为什么也不可忽略

### 3.1 默认 worker lookup

`GvaDataPlane._prepare_load_gvas()` 先为每个请求构造 public/private key，再按 step 汇总 public key（`gva.py:354-385,393-456`）。

对 public key，`_lease_load_gvas()` 的顺序为（`gva.py:458-525`）：

```text
new_keys = 本 step 尚未加 lease 的 key
1. batch_add_lease(new_keys)
2. batch_get_key_info(keys)
3. 过滤 size<=0、无有效 GVA、SSD sentinel
4. 对“查询时可读但此前 lease 未就绪”的 pending key：
   再 batch_add_lease(pending)
   再 batch_get_key_info(acquired)
```

第二轮不是无谓重复：第一轮查询可能触发 rewarm，新出现的 GVA 必须在 lease 保护下重新取地址。它既是正确性机制，也是 SSD/并发发布场景的尾延迟来源。

private key（request-scoped partial 或上一 step snapshot）在每个请求的循环中单独调用 `_lease_load_gvas()`。因此：

- public key 可在一个 worker step 内跨请求去重；
- private key 不能按 public 的方式共享；
- 每个 worker rank 都会执行自己的 preparation，调度器只有一次 hit 查询并不代表全系统只发生一次元数据操作。

UT 证据：

- `test_layerwise_load_uses_resident_gva_queried_under_lease`：使用 lease 后新地址，而不是 lease 前旧地址。
- `test_layerwise_load_batches_groups_and_preserves_partial_destinations`：public 与 private 分别调用，合计两次 `batch_get_key_info`。
- `test_ssd_load_rewarms_without_a_lease_and_queries_the_new_pinned_address`：完整约束 add_lease → get_info → 再 add_lease → 再 get_info 的重试序列。

### 3.2 `use_scheduler_lookup=true` 到底改变了什么

该选项目前默认关闭，且只支持 MemCache + GVA + `mp` executor（`layerwise/pool_scheduler.py:87-104`）。

开启后：

```text
Scheduler 每请求命中探测：exists(keys)
Scheduler build_connector_meta：
  对本 step 所有请求的 public keys 去重
  batch_get_key_info(unique_keys)
  batch_add_lease(readable_keys)
  将 key→GVA map 放入 SchedulerGvaReadLease
Worker：
  已在 map 中的 public key 不再 query/lease
  仅查 missing public key 和 private key
所有 worker 完成后：
  scheduler batch_remove_lease
```

对应实现：`layerwise/pool_scheduler.py:114-241,276-285`；worker 复用见 `gva.py:398-456`。

UT `test_scheduler_read_lease_deduplicates_keys_and_waits_for_all_ranks` 明确的调用序列是 `exists → batch_get_key_info → batch_add_lease`，并验证跨请求去重；`test_scheduler_read_lease_uses_worker_lookup_only_for_missing_keys` 验证已命中 public key 在 worker 不再调用 info/lease。

因此应作如下严谨判断：

- **能减少**：worker 每 rank 的 public key 查询和 lease、同 step 多请求重复 public key 准备、forward 前的 worker metadata 时间。
- **不能承诺减少**：scheduler 总后端工作量。它新增了每 group `exists`，并在 step 级仍需 info+lease；SSD rewarm 仍可能在 scheduler 的 `_prepare_scheduler_read_lease()` 内同步发生。
- **必须保留**：query→lease 后再使用地址的生命周期约束、全 worker 完成后释放、TTL 和时钟同步要求。不能把默认 hit lookup 中未加 lease 的 GVA 直接缓存给 worker。

---

## 4. 一个可用于测量的耗时模型

### 4.1 单请求 scheduler lookup

```text
T_lookup(req) =
    T_boundary_and_guard
  + T_hash_views
  + T_reachability_masks
  + Σ_g [T_key_build(g)
         + T_backend_call(g)
         + T_backend_wait(g)
         + T_result_parse(g)
         + T_block_fold(g)]
  + T_exists_set_and_manager_reduce
  + T_load_spec_and_logging
```

其中：

- `T_backend_wait` 是网络、master/存储服务排队、元数据检索以及 MemCache SSD rewarm 的合集；要进一步定位必须依靠 SDK/服务端指标。
- `T_key_build` 和结果处理近似随 `K` 线性增长。
- contiguous 的 manager 归约较简单；hybrid 的最后一项不可忽略，尤其多 manager 收敛和 SWA miss 扫描。
- 所有 group 当前串行，所以是 `Σ_g`，不是 `max_g`。

### 4.2 一个调度 step 的暴露时间

若同一轮对 `N` 个请求同步查询：

```text
T_scheduler_serial ≈ Σ_req T_lookup(req) + T_other_scheduling
```

若开启 scheduler lease，还要加：

```text
T_scheduler_lease = T_step_key_dedup + T_batch_key_info + T_batch_add_lease
```

worker 侧再加：

```text
T_worker_prepare(rank) = T_public_prepare + Σ_req T_private_prepare(req)
                         + T_pending_retry + T_session_open
```

最终 TTFT 还包含请求排队、block 分配、首层 GET、逐层计算等，不能用 `T_lookup` 单独解释全部 TTFT。

### 4.3 “服务耗时”与“scheduler 暴露耗时”必须分开

异步 lookup 或不等待 promotion 的 exist 查询，主要降低的是 **scheduler 暴露耗时**，不一定降低后端完成一次读取准备的真实服务时间。评估时必须同时记录：

1. 单个后端操作的真实 duration；
2. scheduler 被阻塞的 wall time；
3. 请求从到达到 lookup 完成的延迟；
4. TTFT、prefill throughput 和调度循环吞吐。

否则容易把“等待被转移/重叠”误写成“后端查询本身变快”。

---

## 5. 降耗方案的代码级评估

### 5.1 P0：先建立可归因的分段观测

当前 `metrics.py:67-71` 的 `record_operation()` 只接受 `load_get`；`vllm:ascend_store_load_get_duration_seconds` 的说明也是 non-layerwise `Backend.get`（`metrics.py:109-124`）。因此现有指标无法回答本文的耗时拆分问题。

建议先增加低开销、可采样的内部计时，而非一开始就永久增加高基数 Prometheus label：

| 计时点 | 内容 |
|---|---|
| scheduler request 总时长 | `_lookup_external_hit_tokens` 入口/出口，记录 hit/miss、token_len、本地前缀 |
| 每 group key build | 候选 block 数、物理 key 数、生成耗时 |
| 每 group backend | API 类型、key 数、调用耗时；记录是否存在 SSD/promotion 场景 |
| 结果归约 | block fold、coordinator exists 聚合、manager reduce 分开计时 |
| step scheduler lease | unique public key 数、info、add_lease、remove_lease 耗时 |
| worker public/private | 每 rank 的 key 数、调用次数、pending retry 次数和耗时 |
| Core 调度影响 | 同一 `schedule()` 内 lookup 累计时间、被 defer 的请求数 |

建议指标聚合采用 count/sum/histogram 与固定 label（backend、plane、hit/miss、DRAM/SSD），不要把 request_id/key 放入 Prometheus label。详细 key 仅进入采样 debug 日志。

### 5.2 P0：合并同一请求的多 group 批量查询

**目标**：把每请求 `G_non_empty` 次 Python→SDK 调用降为 1 次，同时保持每个逻辑 block 的 shard 完整性和 coordinator 语义。

#### Contiguous 改法

把 `_query_contiguous_group_hits()` 改为两阶段：

1. 逐 group 生成 `keys_by_block`，记录 `(group_id, key_range, query_start_block)`；
2. 将所有 group 的 block-key 列表一次传入 `_query_layerwise_block_hits()`；
3. 按记录范围切回各 group，分别计算连续 hit，最后仍取 min。

key 内容、顺序可以保持不变；仅后端调用边界改变。

#### Coordinator 改法

当前 `find_reachable_hit_tokens()` 的 callback 每 group 立即查询。可新增批量 callback，或先由 scheduler 根据 `lookup_masks` 构造全部 group 的 probe plan，再一次查询，最后把每组命中集合交给 coordinator。需要保持：

- mask 过滤；
- 本地 HBM block 的 lazy 标记；
- 每个 block 必须全部 shard 可读；
- group id 与原 hash 的一一映射；
- `find_longest_cache_hit` 的可恢复边界结果逐 token 不变。

**收益边界**：减少 vLLM 层固定调用成本和 group 间串行等待；如果 SDK 内部仍按 group/节点拆 RPC，则网络收益小于调用次数的表面收益。若单次批量过大导致 SDK 排队或服务端尾延迟，需支持有界分批，并用 key 数与 P99 决定批大小。

### 5.3 P0：优先验证已有配置，而不是立即重写协议

#### MemCache：`use_scheduler_lookup`

适合优先验证的场景：多 worker、多请求共享 public prefix、worker preparation 占比较高。A/B 必须同时测 scheduler 和 worker，不能只看 TTFT。

Git 历史 #23060（commit `60995dfd3`）在其 GLM-5.3、PP2/PCP8/TP1、C24、DRAM 环境中报告：相对 HBM 的吞吐差距由 stock worker lookup 的 8.39% 降为 scheduler lookup 的 3.43%。这是该历史提交的端到端数据，**不是当前 main 的查询分项数据，也不能外推到 SSD 或其他拓扑**。

#### Mooncake SSD：`enable_ssd_prefetch`

当前代码和文档已经支持 exist 时触发后台 SSD→DRAM prefetch，并且查询不等待 promotion。若 profile 显示 Mooncake exist 的 SSD promotion 等待占主导，应先验证该已有路径，而不是自行实现另一套异步查询。

需按文档检查 SDK 的 `ExistOptions`、config-dict setup，以及 standalone holder/Ascend transport 所需配套改动；仅通过本地 Python API 检查不足以证明服务端能力完整。

### 5.4 P1：缓存纯 key 构造，不缓存命中状态

安全且范围明确的优化包括：

1. 请求/step 内复用 `BlockHash.hex()`，避免 scheduler 查询和后续 plan 中重复转换。
2. 在 backend layout 初始化后预计算 `(group, stage, rank, pcp, dcp)` 的静态 key 片段，运行期只拼接变化的 hash。
3. 对相同 `(group, block_hash)` 的 `make_hit_check_keys()` 做纯函数 memoization；相同 prefix 的请求可共享字符串列表的只读表示。
4. 减少二维列表到一维列表的重复复制；但必须保留 block 边界用于 `all(shard_hits)` 折叠。

这里缓存的是确定性的字符串生成结果，不涉及对象是否存在、是否被驱逐，因此不引入命中一致性问题。需要设置容量上限，并以 key snapshot UT 保证逐字节兼容。现有 GVA save 路径已经使用 request/step 范围的 `hash_strings` 复用 hex 结果（`gva.py:104-105,203-214`），说明该思路在当前代码中已有局部先例。

### 5.5 P1：冷 miss 快速失败要按路径区分

#### 单 group contiguous

当前实现先查全部 block，再数前缀。若首 block miss，后续 block 的查询不会影响结果 0。可选方案：

- 首个小 batch miss 即返回；若命中再查剩余范围；
- 或由 SDK 提供“一次调用返回第一个 miss 位置”的 prefix-probe，避免 Python 多次往返。

前者在冷 miss 时减少 key 数量，在高命中时可能多一次 RTT，必须按命中率 A/B；后者收益更稳定但需要 SDK 改造。

#### 多 group contiguous

若某 group 返回的**总 `hit_tokens` 为 0**，最终 `min(hits_per_group)` 必为 0，可跳过后续 group。注意 `_query_contiguous_group_hits()` 会把本地 `query_start_block` 计入总 hit；有本地前缀时，`num_hit_blocks=0` 不等于总 `hit_tokens=0`，不能据此早退。后端查询还可能带 rewarm/prefetch 副作用，跳过会改变后台预热行为；建议做成可配置策略并记录跳过次数，而非无声明改变。

#### Coordinator 路径

不能简单把“某个稀疏 mask block miss”当作整体失败，因为 SWA/checkpoint 的可恢复边界需要 coordinator 统一求值。这里应优先做 group 合批，不做激进早退。

### 5.6 P2：异步 lookup 的价值与回退教训

历史 #25280（commit `32059643a`）曾实现：

- 18 线程池；
- 每线程独立 scheduler client；
- 请求 pending 时向 Core 返回 `None`，让调度器继续处理其他请求；
- 请求结束取消 pending，shutdown 时 drain。

该提交在 GLM-5.3、A3、128 请求、并发 32、约 131K 输入的 SSD 实验中报告：同步 SSD lookup 的 mean TTFT 20.14s，异步为 11.628s，接近 DRAM baseline 11.61s。这个结果有力说明 **SSD promotion 的同步等待可以主导 scheduler 暴露时间**。

但 #26294（commit `cefe2b78f`）随后将其回退：GLM5.3 Flash TP4 pool check 报告吞吐相对 HBM 基线下降 16.34%，超过 15% 限制；回退说明同时明确指出该 check **没有隔离异步 lookup 自身的成本**。所以当前既不能引用旧收益宣称方案可直接合入，也不能把回归全部归因于线程池。

若重新推进，至少需要：

1. 默认关闭的实验开关，DRAM 与 SSD 分开验收；
2. 有界队列和 backpressure，避免高到达率下未来任务无限积压；
3. 快慢路径隔离，避免大量 SSD 任务让 DRAM lookup 排队；
4. 对 `prompt_token_ids/block_hashes/num_computed_tokens` 做不可变快照，避免 worker 线程读取正在变化的 Request；
5. 对 local token、hash 版本和请求代次做校验，丢弃 stale result；
6. running future 无法靠 `Future.cancel()` 停止 SDK 调用，需记录取消延迟和 shutdown drain 时间；
7. 每线程 client 的生命周期、coordinator/mask 的线程安全和后端承载能力单独评审；
8. 与当前 `use_scheduler_lookup` 组合测试，避免异步 hit query 与同步 scheduler lease 叠加后仍在 build metadata 阻塞。

### 5.7 P2：更长期的 SDK/协议优化

如果分段数据表明主要成本在 SDK 内部而非 vLLM Python，可考虑：

- **原子 lease+key_info**：一次调用返回已加 lease 的有效 GVA，减少 worker 两次调用和 pending retry；必须由 SDK 保证地址在 lease 下有效，不能在 vLLM 侧简单合并两个非原子调用。
- **prefix-aware metadata probe**：后端直接返回连续前缀终点，避免把明显位于 miss 后的 key 全部传输和校验；hybrid 仍需表达 group/mask 语义。
- **二进制 hash/key 编码**：降低长字符串、pybind list 和网络 payload 成本；涉及 key 协议版本和滚动升级，不宜作为第一步。
- **跨请求 step 级命中查询**：能最大化去重与合批，但 Core 当前是逐请求同步接口，需要 deferred/batch 调度协议，工程范围明显大于 group 内合批。

---

## 6. 不建议或需要谨慎排除的方向

| 方向 | 判断 | 原因 |
|---|---|---|
| 直接加跨请求正/负命中缓存 | 不建议作为优化起点 | 当前 `layerwise/pool_scheduler.py:406-409` 明确说明驱逐和新保存会使其失真；需要完整 invalidation/epoch 才能谈正确性 |
| 复用默认 hit lookup 返回的 GVA 给 worker | 禁止 | 默认 hit lookup 没有持有 read lease，地址可能在后续被回收或改写 |
| 只测 TTFT 就宣称 lookup 降低 | 不严谨 | TTFT 还受排队、分配、GET、计算影响；异步只转移等待也会改善 TTFT |
| 把 group 合批次数直接等同于网络 RTT 次数 | 不严谨 | SDK 可能内部再分批/分节点，需要 SDK 和服务端计数 |
| 在 coordinator 稀疏路径按首个 miss 早退 | 高风险 | 可恢复边界由多 group、mask 和 manager 联合决定 |
| 重复做已有的 int 结果标准化、跨 chunk GET 去重、相邻层 GET 合并 | 无新增价值 | 分别已由当前 base backend、#26919、#27136 覆盖；且后两者不是 scheduler lookup |
| 未测量就增大异步线程数 | 不建议 | 可能加剧 master/store 排队和 DRAM 快路径的队头阻塞 |

---

## 7. 验证设计

### 7.1 微基准矩阵

同一 commit、同一 SDK/服务配置下分别测：

| 维度 | 建议覆盖 |
|---|---|
| 后端 | MemCache/GVA、Mooncake/block-key |
| 存储介质 | 全 DRAM、部分 SSD-only、高 SSD 压力 |
| 命中形态 | 全 hit、首 block miss、中间 miss、不同 hit prefix 长度 |
| 拓扑 | 单 group/多 group；PP=1/PP>1；普通 attention/PCP-sharded state；必要的 DCP/KVPP |
| 并发 | 低并发与高并发；共享 prefix 与完全独立 prefix |
| 本地前缀 | 无本地 hit、有部分 HBM hit、layerwise offload 必须重查前缀 |
| 配置 | 默认、group 合批、scheduler lookup（MemCache）、SSD prefetch（Mooncake）、异步实验 |

每个样本记录：请求 token 数、每组候选 block 数、物理 key 数、vLLM→SDK 调用次数、各分段 P50/P90/P99、hit token、最终可恢复边界。

### 7.2 正确性门槛

1. 优化前后同一内存 store 的 key 列表逐字节一致，或协议变更时按明确版本隔离。
2. 所有 group、PP owner、PCP/DCP shard、DSpark、EAGLE/MTP、partial/offload 的 hit token 与 baseline 完全一致。
3. 驱逐后不得虚报；保存后不得因负缓存持续 miss。
4. SSD rewarm 后取得的新 GVA 必须处于 lease 保护下；pending retry 和 lease 释放次数对账。
5. 多 worker 完成后 scheduler lease 只释放一次；超时、抢占、请求结束、异步取消都有覆盖。
6. 请求输出正确性和精度检查独立执行，不能用“hit token 相同”替代端到端正确性。

可优先复用并扩展当前 UT：

- `test_pool_scheduler.py`：group 调用次数、mask、HBM 前缀、scheduler lease、重复查询；
- `test_pool_worker.py`：public/private query、lease 后地址、SSD 重试、worker 完成释放；
- `test_layerwise_keys.py`、`test_layerwise_owner_map.py`、`test_memcache_pcp_dcp_cpu.py`：key 快照和拓扑展开；
- `test_glm53_store.py`：多 state shard 的读写闭环。

### 7.3 性能验收口径

至少同时报告：

- scheduler lookup 请求级 P50/P90/P99；
- 每千逻辑 block 的物理 key 数和 SDK 调用数；
- scheduler 每秒可完成的调度循环/请求数；
- worker preparation P50/P90/P99；
- TTFT 与 prefill input TPS，附 HBM baseline 和池化 baseline；
- SDK 服务端 QPS、RPC latency、promotion 时间，确认优化没有仅把瓶颈转移到服务端；
- 多轮固定输入结果与波动，不用单次最优值下结论。

---

## 8. 历史材料复核记录

本分析查看了 `llm-project` 中既有 Layerwise 设计、重构和故障归档。它们适合提供历史背景，但不能直接作为当前 main 的事实来源：

| 材料 | 本次处理 |
|---|---|
| `Proposals/archive/Layerwise-Pooling-Optimization/02_design_proposal.md` | 基线为 2026-08-26 的 `ff998aad1`，其中“layerwise 仅 memcache”等描述已被当前 Mooncake block-key 实现超越；本文没有沿用其当前架构判断。其“lookup 是未被 overlap 的劣化项之一”仅作为问题背景，具体代码结论全部按当前 main 重查。 |
| `Proposals/archive/Layerwise-Pooling-Optimization/baseline/report.md` | 内含历史基线、后续更正和特定旧版模型结论；与当前查询实现无直接对应关系，未用来估计当前耗时。 |
| `Technical/transfer_data/refactor/layerwise/part2/analysis/part2-design.md` | 属旧重构方案，包含当时 open PR 和文件行号；本文只参考其“性能与行为验证分开”的方法，不引用旧行号或工作量估计。 |
| `Proposals/ascend_project/KVPoolLayerwiseSave/archive/*` | 主题是保存正确性和故障，不是 lookup latency；未用作性能证据。 |
| 当前 Git 祖先提交 #23060/#25280/#26294/#26919/#27136 | 用本地 commit message 核对版本、场景与限制；性能数字均标为历史数据，不作为当前 main 实测。当前代码是否仍包含对应功能另行用源码确认。 |

---

## 9. 最终建议

1. **先补观测再定占比**：当前代码没有 layerwise lookup 的完整分段指标，任何“CPU 占多少、网络占多少”的定量排序都必须来自新测量。
2. **第一个代码优化建议做 group 合批**：它是当前源码中确定存在的串行调用点，且可以在保持 key、mask 和命中归约语义的前提下实施。
3. **MemCache 先 A/B `use_scheduler_lookup`，Mooncake SSD 先验证 `enable_ssd_prefetch`**：两者是已有能力，能较快判断瓶颈究竟在 worker preparation 还是 SSD promotion。
4. **长 prompt/多 shard 下做纯 key 构造复用**：它比命中缓存安全，但仍需用分段计时证明收益。
5. **异步 lookup 只解决 scheduler 暴露等待，且必须吸取回退教训**：先固定输入复现 #26294 的吞吐回归，再决定线程模型和默认策略。
6. **不把 layerwise 查询与逐层 GET 混为一谈**：只有拆分 scheduler hit query、scheduler lease、worker prepare、session open、数据 copy，后续优化结论才可追溯、可复现。
