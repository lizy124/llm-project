# 06 键与身份：为什么同一个前缀会有多个键

读完本篇应能回答：

1. 一个块在池里到底对应几个键，由哪些因子决定？
2. 为什么调度侧查命中要枚举所有 rank 和 PP stage？
3. 哪些 rank 负责写，哪些 rank 只读，重复写会怎样？

## 1. 问题

池是多方共享的：P 实例与 D 实例、不同 TP/PP/DCP/PCP 配置、不同模型或压缩布局都可能访问同一个池。键必须做到两件事：

- **够细**：不同物理内容不能碰撞；
- **可重建**：调度进程不持有 worker 状态，仍能算出同样的键。

这两条决定了键只能由“身份因子 + 块哈希”组成，不能包含任何进程内地址或运行时对象。

## 2. 五类键

| 键族 | 形态 | 使用场景 |
|---|---|---|
| `PoolKey`（整块） | `model@dcp@head_or_tp@pp@group@cache_role@cache_family@hash` | 整块 `put/get` |
| layerwise full key | `base_key@layout:namespace[@pcp_size@pcp_rank][@dcp_size@dcp_rank]` | block-key / GVA 的正式对象 |
| layerwise partial key | `model@partial@req@group@block@end_token[@pp]@head[@shard]` | 请求内尾块，写完才可能转正 |
| HiSparse namespace | `hisparse-ascendstore-v1:<sha256>` | Host 常驻整块对象的前缀 |
| DSpark key | `dspark-prefix-v1@<sha256>@pp{n}@tp{r}@hash` | 草稿模型 companion 对象 |

partial key 的设计意图值得单独说：尾块在写入过程中不能被命中，否则读者会看到还没写完的对象。因此它先用请求坐标命名，提交后才以完整哈希键发布；中断的写入永远不会“恰好”满足一次命中检查。

## 3. 身份因子

| 因子 | 进入键的方式 | 漏掉会怎样 |
|---|---|---|
| 模型身份 | 模型名或配置哈希 | 不同模型互相命中，数值直接错 |
| TP rank / KVPP owner | `rank` 或 `head_or_tp_rank` | 读到别的分片 |
| PP stage | `stage` 或 `pp_rank` | 跨 stage 命中不存在的层 |
| DCP | `@dcp_size/@dcp_rank`（仅 sharded 组） | 上下文分片错位 |
| PCP | `@pcp_size/@pcp_rank`（仅 sharded state 组） | 状态头分片错位 |
| 缓存组 | `group` | 不同组（KV/state/压缩）互相覆盖 |
| cache_role / family | 字段直接拼接 | KV 与 state 混写 |
| 布局命名空间 | `@layout:{namespace}` | 不同 PP 分区/布局共用对象 |
| 块哈希 | 末尾 `chunk_hash` | 前缀错位 |

PP 的 namespace 不是简单拼接：`layerwise_topology_namespace` 把 TP 大小、每 stage 的层区间、模型配置哈希、缓存配置哈希、speculative 配置哈希一起做 sha256，得到 `mooncake_pp_v3:<digest>`。它还会把 `cache_config.block_size` 归一化为“所有组的最小块大小”，因为 EngineCore 启动后会改写 CacheConfig，而 worker 仍持有命令行值；不归一化会让调度与 worker 落在两个 namespace。

PP=1 时 namespace 为空，除非启用 KVPP：`kvpp-tp{tp}-pcp{pcp}` 仍要区分 owner 分片布局。

## 4. 命中检查为什么枚举所有 rank

`LayerwiseKeyBuilder.make_hit_check_keys` 生成的是笛卡尔积：

```text
stage ∈ [0, pp_size)
pcp_rank ∈ [0, pcp_size if 组是 pcp_sharded 否则 1)
dcp_rank ∈ [0, dcp_size if 组是 dcp_sharded 否则 1)
rank ∈ [0, num_ranks)
```

原因：一个逻辑块只有在**所有写入者**都发布后才完整。少一个 rank 的键，恢复出来的块就是部分数据。因此 `_query_layerwise_block_hits` 对每块做 `all(readable)`，任一键缺失即整块不命中。

`num_ranks` 本身也不是常量：单组时用 `tp_size // put_step`，KVPP 时用 `kvpp_size`，sharded Mamba 组用 `tp_size`。算错会多查或漏查，表现为命中率异常而非报错。

## 5. 谁写：owner 与 leader

layerwise 的写入者判定分三层，顺序不能换：

1. **角色**：`is_kv_save_role(kv_role, save_decode_cache)` 为假则完全不写。consumer 只在显式 `save_decode_cache` 时写。
2. **KVPP**：所有 owner 都写，因为各 owner 持有不相交的层分片。
3. **Mamba sharded 组**：每个 rank 写自己的状态分片，不能去重。
4. **PCP 副本**：`dcp_size == 1` 时非 0 的 PCP rank 不写，因为副本内容相同。
5. **其余**：`_is_layerwise_save_leader`。无 DCP 时 `tp_rank % put_step == 0`；有 DCP 时取同 `(dcp_rank, head)` 组内最小 tp_rank。注释解释了原因：DCP 下 `put_step` 组跨越不同分片，简单取模会把非 0 分片全部丢掉。

`put_step = tp_size // num_kv_head`（当 TP 大于 KV head 数时），表示多少个 TP rank 共享同一份 KV。

## 6. 不变量

- 调度侧与 worker 侧必须使用同一套因子；任何“只在 worker 知道的字段”都不能进键。
- 命中检查必须覆盖全部写入者；只查本 rank 的键会高估命中。
- partial key 不得参与跨请求命中；它只在请求内有效。
- namespace 必须由纯配置推导，不能包含 worker 本地层成员信息，否则各 stage 会算出不同 namespace。

## 7. 失效模式

| 症状 | 归因 | 该看哪里 |
|---|---|---|
| 同一前缀在 P 写入、D 查不到 | namespace 或 PP stage 不同 | `layerwise_topology_namespace`、`make_full_key` |
| 命中率随 TP 变化 | `num_ranks` 或 `put_step` 算错 | `_make_layerwise_hit_check_keys` |
| DCP 下只有部分分片可恢复 | 去重规则丢了非 0 分片 | `_is_layerwise_save_leader` |
| state 组串数据 | PCP 后缀缺失或 `cache_role` 未区分 | `_add_shard_coordinates` |
| `Mooncake PP requires contiguous...` | PP 分区不连续/为空/未覆盖全层 | `validate_pp_groups`、`layerwise_topology_namespace` |
| TP mismatch 报错 | prefill/decode TP 不一致且用了 block-key | `LayerwiseKVPoolScheduler.__init__` |

## 8. 证据入口

- [backend/layerwise_keys.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/layerwise_keys.py)：`LayerwiseKeyBuilder.make_full_key`、`make_hit_check_keys`、`make_partial_key`
- [backend/mooncake_layerwise.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_layerwise.py)：`make_block_key`、`layerwise_topology_namespace`、`validate_pp_groups`、`validate_dcp_groups`
- [pool_worker.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py)：`_expand_lookup_keys_by_rank`、`_group_tp_replication_factor`
- [layerwise/pool_worker.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/pool_worker.py)：`_is_layerwise_save_owner`、`_is_layerwise_save_leader`、`_make_layerwise_hit_check_keys`
- [dspark_prefix_cache.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/dspark_prefix_cache.py)：`DSparkPrefixKeys`

## 9. 自测

1. 为什么 PP>1 时 namespace 必须把每 stage 的层区间算进去？
2. DCP 打开后，为什么不能用 `tp_rank % put_step == 0` 判定写入者？
3. partial key 如果直接采用完整哈希键，会引入什么竞态？
