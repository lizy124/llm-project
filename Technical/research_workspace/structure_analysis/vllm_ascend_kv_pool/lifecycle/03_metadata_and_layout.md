# 03 描述与布局：键、地址、任务对象

读完本篇应能回答：

1. 同一个请求为什么要同时维护“哈希块、传输块、物理块”三种长度？
2. 键和地址为什么必须分开传递，各自在哪一侧生成？
3. `SharedBlockData`、`LayerTransferTask`、`LayerRangeReqMeta` 分别解决什么重复劳动？

## 1. 本篇位置

对应主线第 4–6 步：把“恢复哪些 token”翻译成“哪些键、哪些地址、按什么顺序搬”。这一层是错误最多发的地方：命中率异常、地址错位、层错位都在这里产生。

## 2. 三个 token 轴

先把三个长度分开，后面所有字段才有意义。

| 轴 | 来源 | 作用 |
|---|---|---|
| 哈希块 `hash_block_size` | `kv_cache_config.hash_block_size` | 请求哈希的粒度，决定 `block_hashes` 的长度 |
| 传输块 `cache_transfer_granularity` | 各组 block size 与 `lcm_block_size` 的最小公倍数 | 一次 save/load 的加载单位与去重粒度 |
| 物理块 `block_size` | 每组 `spec.block_size`（token-sharded 组再乘 DCP） | 真实 tensor 的索引单位 |

两条强制约束，违反即 `assert`：

- `block_size % hash_block_size == 0`（`BaseKVPoolScheduler.__init__`、`coordinator`、`pool_worker` 多处）；
- `scheduler_block_size % 每组 effective block_size == 0`（`AscendStoreCoordinator.__init__`）。

DCP 只作用于 token-sharded 组：`infer_group_block_sizes` 对非 Mamba 且 `dcp_sharded` 的组乘 `dcp_size`，Mamba 是 head-sharded，不乘。这解释了“为什么 group block size 不一定等于 `cache_config.block_size`”，也解释了为什么不能用一个统一公式套所有组。

## 3. 键：身份，不含地址

整块键由 `PoolKey.to_string` 拼出：

```text
{model}@dcp:{dcp_rank}@head_or_tp_rank:{r}@pp_rank:{p}
        @group:{g}@cache_role:{role}@cache_family:{family}@{chunk_hash}
```

`cache_role` 区分 KV 与 state，`cache_family` 区分压缩家族；这两个字段让“同一个 chunk 哈希下的不同数据”不会互相覆盖。

layerwise 不使用上述字符串，而由 backend 的协议模块生成：

- `LayerwiseKeyBuilder.make_base_key(group_id, block_hash, rank, stage)` 给出基础键；
- `make_full_key` 追加 `@layout:{namespace}`，PCP 分片组追加 `@pcp_size/@pcp_rank`，DCP 追加 `@dcp_size/@dcp_rank`；
- `make_partial_key` 用于请求内尾块：`model@partial@req@group@block@end_token[@ppN]@head`，只用于 GVA 与请求内复用，不参与跨请求命中；
- `make_hit_check_keys` 枚举全部 PP stage × pcp × dcp × rank，供调度侧一次问全。

`namespace` 不是装饰：Mooncake 的 `layerwise_topology_namespace` 把 PP 分区、模型、缓存哈希编进去，`hybrid_layout_id` 再区分混合布局。namespace 不一致时键结构上就不同，结果不是“读错数据”，而是“查不到”。

## 4. 地址：只在 worker 侧存在

`ReqMeta` 里有 `block_ids_by_group`，没有裸地址。地址在 `KVPoolWorker.register_kv_caches` 之后才可用：

1. 每个 KV tensor 登记为 `BufferDescriptor`（`buffer.py`），记录 storage 指针、容量、内存位置；
2. `ChunkedTokenDatabase` 按组记录 `group_kv_caches_base_addr`、`group_block_len`、`group_block_stride`、`group_layer_cache_entry_offsets`；
3. 构造批次时，`LayerBatchBuilder.build_addrs` 把 `(block_id, size)` 展开成 `addr` 数组：`base + block_id * stride + 子段偏移`；
4. 多段寻址（K/V 分离、scale、压缩段）由 `_get_cache_transfer_segments` 给出，合并后写入 `all_buffers/all_sizes/all_offsets`。

这条分工是 I1 的一部分：Scheduler 只传 block id，Worker 才把 id 变成地址。任何“在调度侧算好地址”的改动都会跨进程失效。

## 5. 任务对象：从请求到层

layerwise 一次 step 要处理几十层、每层多个组，如果每层都重算键和块范围，开销会压过传输本身。因此分三层缓存：

| 对象 | 作用域 | 关键字段 | 谁消费 |
|---|---|---|---|
| `SharedBlockData` | 一个请求，跨所有层 | `block_ids_arr`、`block_gvas_arr`、`block_keys`、`save_keys/load_keys` | 各层的 `build_shared` 复用 |
| `LayerTransferTask` | 一层 + 一个组 | `block_ranges`、`group_id`、`layer_idx_in_group`、`write_finish_keys`、`use_key_major_ranges`、`final_group_layer` | send/recv 线程 |
| `LayerRangeReqMeta` | 线程间线格式 | `keys`、`block_ids`、`all_buffers/all_sizes/all_offsets`、`load_keys` | `_handle_range_request` |
| `LayerBatchReqMeta` | 无协议分支的逐层数组 | `addr_array`、`size_array`、`gvas_array`、`load_keys` | 旧式 layerwise 分支 |

两个字段最容易误读：

- `use_key_major_ranges=True` 表示 backend 是 block-key：一个对象聚合 stage 内多层，键在前、层在后，所以同一层的多个段属于同一对象内不同 offset；
- `final_group_layer=True` 表示这是该组最后一层，可以 `batch_commit` 或 `batch_get_end`，而不是等到模型最后一层。组边界与物理层边界不一致（PP、共享层），不能混用。

## 6. 布局决策：谁和谁共用物理 buffer

`LayerwiseCachePlanner.build` 读取 `LayerwiseCacheConfig`，产出 `LayerwiseReuseLayout`：

- `num_shared_buffers`：只允许 `kv_role=kv_producer`，否则 `assert`；它让若干层轮流复用同一块物理空间，减少 HBM 占用；
- `independent_layers`：默认 `[0]`，表示第 0 层不参与轮转；可传 `"all"`；
- `num_prefetch_layers`：默认 `min(shared_buffers 或 stage 层数, 8)`，决定 load 提前量，也决定 attention gate 的窗口；
- 轮转按 block stride 分组：只有 stride 相同、且 spec 允许复用的层才能进同一个 slot。

复用带来一个副作用：被复用的层在 HBM 里已不是原数据，所以 `layerwise_offload` 路径在查询时跳过本地已计算前缀（`skip_tokens=0`），并在保存时使用私有快照键。这是“省显存换更重协议”的典型权衡。

## 7. 不变量

- 键在 Scheduler 与 Worker 两侧必须可独立重建且完全一致；任何并行轴漏进键，表现为命中 0 或跨 rank 读到错误分片。
- 地址只能由注册后的 worker 生成；`ReqMeta` 不带地址。
- `save_end_token` 与 `target_token_len` 必须区分：前者是“本步结束时已可保存到的位置”，后者是“本步计算到的位置”。混用会把未提交的 draft 页标成已保存。
- 传输块是可加载单位，哈希块是查找单位；`num_saved_tokens` 只能按传输块前进。

## 8. 失效模式

| 症状 | 归因 | 该看哪里 |
|---|---|---|
| `block_size must be divisible by hash_block_size` | 配置与模型不匹配 | `BaseKVPoolScheduler.__init__` |
| 命中率随 PP/TP 配置变化 | 键缺少 stage/rank 因子 | `LayerwiseKeyBuilder.make_full_key`、`make_hit_check_keys` |
| 恢复后数值错乱但命中正常 | 地址 stride/offset 错 | `ChunkedTokenDatabase` 的 stride 与 `LayerBatchBuilder.build_addrs` |
| 显存没降 | `independent_layers` 覆盖了全部层，或 spec 不允许复用 | `LayerwiseCacheConfig.parse`、`can_reuse_spec` |
| 最后一层卡住 | `final_group_layer` 未置位，commit 永远等不到 | `process_layer_data` 的组边界处理 |

## 9. 证据入口

- [metadata.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/metadata.py)：`KeyMetadata`、`PoolKey`、`ChunkedTokenDatabase`、`infer_group_block_sizes`、`LoadSpec`、`ReqMeta`
- [layerwise/metadata.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/metadata.py)：`LayerPoolKey`、`LayerRangeReqMeta`、`SharedBlockData`、`LayerTransferTask`
- [backend/layerwise_keys.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/layerwise_keys.py)：`LayerwiseKeyBuilder`
- [layerwise/cache_planner.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/cache_planner.py)：`LayerwiseCachePlanner.build`
- [layerwise/layerwise_cache_layout.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/layerwise_cache_layout.py)：`LayerwiseCacheConfig.parse`
- [buffer.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/buffer.py)：`BufferDescriptor`、`MemoryLocation`

## 10. 自测

1. 为什么 `save_end_token` 与 `target_token_len` 不能合并？
2. DCP 打开时，哪些组的 block size 会翻倍，哪些不会？
3. `final_group_layer` 与“模型最后一层”为什么不是同一件事？
