# Layerwise Lookup P0+P1 开发实施方案

> 开发分支：`layerwise_lookup`  
> 基线：vLLM-Ascend `main@5282d54e83addee04e32e88a9b9d6709b18f9804`  
> 方案日期：2026-12-21  
> 前置分析：[layerwise_lookup_latency_analysis.md](layerwise_lookup_latency_analysis.md)  
> 状态：方案已确认，P0+P1 初版代码与 UT 已完成；`git diff --check` 通过，动态 UT/ruff 因本机缺少 Python 工具链未执行。

---

## 1. 目标与范围

本次实现四类能力：

1. **P0 可观测性**：把 layerwise scheduler 查询总耗时、key 构造、后端调用、结果归约、物理 key 数和 SDK 调用数接入现有 connector stats / Prometheus 链路。
2. **P0 多 group 合批**：默认把同一请求所有非空 group 的物理 key 合并成一次 vLLM→SDK 调用，覆盖 contiguous 与 hybrid coordinator 两条路径。
3. **P1 纯 key 构造复用**：在一个 scheduler step 内复用 `(group, block_hash)` 对应的物理 key 字符串，不缓存任何命中状态；key 内容保持逐字节一致。
4. **P1 contiguous fail-fast**：为冷 miss 场景提供显式策略，通过首 block 预检减少无效 key 查询；默认不启用，避免高命中场景多一次 RTT。

明确不做：

- 不修改 vLLM Core 调度接口，不实现跨请求异步/deferred lookup。
- 不增加跨请求命中结果缓存，不改变驱逐、保存后的重新探测语义。
- 不修改 MemCache/Mooncake SDK，不改变 lease、GVA 和 SSD rewarm 协议。
- 不调整逐层 GET、预取深度、跨层 buffer 或 save 逻辑。
- 不默认改变现有配置的性能策略；默认只启用语义保持的合批与纯 key 复用。

---

## 2. 关键设计取舍

### 2.1 合批与 fail-fast 的互斥关系

合批要求一次提交所有 group 的 key；fail-fast 要求先看到首个 group/block 的结果再决定是否继续，两者不能在同一调用序列中同时成立。

因此采用两个明确策略：

| 策略 | 默认 | 适用路径 | 调用形态 |
|---|---|---|---|
| `batch` | 是 | contiguous + coordinator | 每请求一次后端批量调用 |
| `fail_fast` | 否 | 仅 contiguous | 首 block 预检，必要时再查剩余 block；不用于稀疏 coordinator |

配置项拟定为 `kv_connector_extra_config.layerwise_lookup_fail_fast: bool = false`：

- `false`：contiguous 和 coordinator 都走合批。
- `true`：只改变 contiguous；coordinator 仍走合批。
- 非 bool 值启动时报错，避免字符串 `"false"` 被当成真值。

fail-fast 第一阶段只预检首 block。若首 block miss 且当前没有本地前缀（`skip_tokens=0`），该 group 总 hit 必为 0，可直接返回整体 0；若首 block hit，再查询剩余 block。存在本地前缀时不贸然把 `num_hit_blocks=0` 当成整体 0，继续使用普通 contiguous 语义计算边界。

### 2.2 为什么 key 缓存限定为 step 级

物理 key 是 layout 与 block hash 的纯函数，缓存它不会影响池的一致性；但长期保存大量多 shard key 会增加常驻内存。缓存生命周期定为一次 scheduler 查询/元数据构建周期：

- 在 `get_num_new_matched_tokens()` 查询期间复用相同 prefix 的 key。
- `_prepare_scheduler_read_lease()` 也复用同一批 key，避免二次生成。
- `build_connector_meta()` 结束清空；异常路径用 `finally` 清空。
- 缓存 value 使用只读 tuple，向外返回新 list，防止 DSpark 追加或调用方修改污染缓存。
- 不缓存 `readable/exists/key_info` 等后端结果。

---

## 3. 代码结构

### 3.1 `layerwise/pool_scheduler.py`

#### A. 查询计划对象

引入文件内私有数据结构，描述一个 group 的查询计划：

```text
_GroupLookupPlan
  group_id
  block_hashes
  block_ranges / keys_by_block
  query_start_block
  original_block_size
```

它只承载本次查询所需的 key 和映射关系，不进入 connector metadata，不跨 step 保存。

#### B. 拆分“生成”和“执行”

将当前 `_query_contiguous_group_hits()` 的“逐 group 生成后立即查询”拆成：

1. `_build_contiguous_lookup_plans(...)`：完成 lazy hash view、本地前缀跳过和 key 构造。
2. `_query_batched_block_hits(plans)`：展平所有 group 的 block-key 列表，调用一次后端，再按 plan 切分结果。
3. 每个 group 独立计算连续 hit，最终仍取 `min(hits_per_group)`。

key 生成顺序保持为 group 顺序 → block 顺序 → 原物理 shard 顺序，便于快照对比和结果切分。

#### C. Coordinator 合批

保留 `AscendStoreCoordinator.find_reachable_hit_tokens()` 的现有单 group callback 给 worker/non-layerwise 调用方，同时增加可选的批量 callback：

```text
query_groups_hits([
  (group_id, group_block_hashes, lookup_mask), ...
]) -> 每 group 的可读 block hash 集合
```

coordinator 仍负责：

- aligned length 与 lookup mask；
- group 查询输入的顺序；
- `exists` 集合构造；
- `find_longest_cache_hit` 和最终可恢复边界。

scheduler 的批量 callback 只负责 key 构造、一次后端调用和按 group 还原命中，不复制 manager 的边界算法。

#### D. fail-fast

仅在 `layerwise_lookup_fail_fast=true` 且走 contiguous 时：

1. 按现有 mask/本地前缀规则构造首 block 查询。
2. 首 block miss 且 `skip_tokens=0`：直接返回整体 0。
3. 首 block hit：查询剩余 block，拼接连续 hit。
4. 有本地前缀或 block/mask 形状不适合安全早退时，退回普通 contiguous 计算；coordinator 永不进入该分支。

该策略会增加全 hit 请求的 SDK 调用次数，因此默认关闭，并在用户文档中明确适用场景。

#### E. key 复用

新增 step 内私有缓存，命中时避免重复 `.hex()`、多层 rank/stage 循环和字符串生成。现有 `_make_layerwise_hit_check_keys()` 保持为真实 key 构造函数；缓存包装只用于 scheduler 查询及 scheduler lease。

### 3.2 `coordinator.py`

- 定义批量 group query 的输入/返回类型。
- 在 `find_reachable_hit_tokens()` 内支持批量 callback；旧 callback 仍是 worker 路径的实际需要，不是兼容桩。
- 两种 callback 最终构造完全相同的 `exists: set[(group_id, hash_bytes)]`。
- 不改 mask LRU、manager 选择和 hit 收敛循环。

### 3.3 `metrics.py`

扩展现有 `AscendStoreKVConnectorStats`，新增一次 layerwise lookup 的以下数据：

| 数据 | 类型/含义 |
|---|---|
| `lookup_duration_seconds` | 请求级查询总时长样本 |
| `lookup_key_build_duration_seconds` | key 构造总时长样本 |
| `lookup_backend_duration_seconds` | 后端同步调用时长样本 |
| `lookup_reduce_duration_seconds` | block fold/coordinator/manager 归约时长样本 |
| `lookup_backend_calls` | vLLM→SDK 调用次数 |
| `lookup_physical_keys` | 实际提交的物理 key 数 |
| `lookup_hit_requests` / `lookup_miss_requests` | 请求级 hit/miss 计数 |

统计规则：

- 所有耗时使用 `time.perf_counter()`，不用 wall clock。
- 分段耗时允许存在未覆盖的边界/LoadSpec 时间；不强制各分项之和等于总时长。
- 后端失败也记录调用、key 数和耗时。
- fail-fast 预检和剩余查询都计入 backend calls/duration。
- stats 聚合时列表拼接、计数相加；`reduce()` 保持现有字段不变并追加新字段，避免破坏已有 UT 和消费者。

### 3.4 Scheduler stats 导出

- `LayerwiseKVPoolScheduler` 持有 `AscendStoreKVConnectorStats`，记录查询。
- 提供与 worker 相同的 snapshot-and-reset `get_stats()`。
- `AscendStoreConnector.get_kv_connector_stats()`：worker role 保持原行为；scheduler role 返回 scheduler 的 stats。
- vLLM Core 已在 `Scheduler.update_from_output()` 中采集 scheduler connector stats，因此无需改 Core。

### 3.5 `AscendStorePromMetrics`

新增固定 engine label 下的指标：

- `vllm:ascend_store_layerwise_lookup_duration_seconds`（Histogram）
- `vllm:ascend_store_layerwise_lookup_key_build_duration_seconds`（Histogram）
- `vllm:ascend_store_layerwise_lookup_backend_duration_seconds`（Histogram）
- `vllm:ascend_store_layerwise_lookup_reduce_duration_seconds`（Histogram）
- `vllm:ascend_store_layerwise_lookup_backend_calls_total`（Counter）
- `vllm:ascend_store_layerwise_lookup_physical_keys_total`（Counter）
- `vllm:ascend_store_layerwise_lookup_requests_total`（Counter；hit/miss 如现有 label 机制不便于扩展，则拆成 hit/miss 两个 Counter，不引入 request/key 高基数 label）

lookup 的 SSD 尾延迟可能超过现有 non-layerwise GET 的 4 秒最大 bucket，因此为 lookup 定义独立 bucket，覆盖毫秒到数十秒；不修改已有 GET bucket。

### 3.6 配置文档

在 `docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md` 的 connector 参数表补充：

- `layerwise_lookup_fail_fast` 的类型、默认值、适用后端/路径。
- 冷 miss 收益与高命中额外调用的取舍。
- 默认合批不需要新增开关。

---

## 4. 性能与正确性不变量

### 4.1 默认合批必须保持

1. key 字符串逐字节不变，group/block/shard 顺序可解释。
2. 一个逻辑 block 仍需所有物理 shard 可读。
3. 本地 HBM 前缀跳过规则不变；layerwise offload 仍重查必要前缀。
4. coordinator 的 mask、exists 集合、最终 hit token 与 baseline 一致。
5. 每请求默认 vLLM→SDK 调用从 `G_non_empty` 降为 1；空计划仍为 0。
6. 不缓存后端命中状态；保存、驱逐后重新查询行为不变。

后端批量失败时按当前 fail-open/fail-closed 约定处理为 miss；一次合并调用的失败可能影响原本分属不同 group 的 key，这是失败域变化，必须在文档和 UT 中明确，不伪装成完全相同的故障隔离粒度。

### 4.2 fail-fast 必须保持

1. 只用于 contiguous；coordinator 不走首 miss 早退。
2. 首 miss 提前返回 0 的前提必须包含无本地前缀等安全条件。
3. 全 hit、部分 hit、首 miss、中间 miss 的最终 hit token 与默认路径一致。
4. 文档和指标能区分其额外预检调用，不把减少 key 数误写为所有场景都降低延迟。

### 4.3 指标自身约束

- 不把 request_id、req key、token 长度放入 Prometheus label。
- 不改变既有 `load_get` 和 delayed-release 指标语义。
- scheduler/worker stats 聚合不重复计算；snapshot 后 reset 的行为有 UT。
- 计时不依赖 NPU event，也不引入额外同步。

---

## 5. 单元测试计划

### 5.1 Scheduler 合批

在 `tests/ut/distributed/ascend_store/test_pool_scheduler.py` 增加/调整：

1. 两 group contiguous 只调用一次后端，key 顺序和 hit token 正确。
2. 一空一非空 group 只提交非空 key；全空不调用。
3. coordinator 两 group 只调用一次后端，稀疏 SWA mask 命中与 baseline 相同。
4. 缺任一 PP/rank/PCP/DCP shard 时该 block miss。
5. 首 block、中间、尾部 miss 的连续前缀不变。
6. 本地 HBM prefix 和 layerwise offload 的 skip 规则不变。
7. `None`、长度不符、非 bool/非 int 状态仍按 miss 处理。
8. 现有 `test_partial_group_block_is_still_queried` 等旧断言改为验证“调用一次、组内映射正确”，不再把多次调用当成需求。

### 5.2 Key 复用

1. 同 step 两个请求共享 prefix 时，真实 key 构造函数只执行一次。
2. 返回列表被调用方修改后，缓存 tuple 不受污染。
3. `build_connector_meta()` 正常/异常后缓存均清空。
4. 单 group、多 group、PP owner map、DSpark draft-only/mixed 的 key 快照逐字节一致。
5. 相同 hash 但不同 group 不串 key。

### 5.3 fail-fast

1. 开关默认 false，默认全 hit 只需一次合批调用。
2. 开关 true、无本地前缀、首 block miss：只提交首 block key并返回 0。
3. 首 block hit：继续查询剩余 block，最终 hit 与默认路径一致。
4. 有本地前缀时不执行不安全的零命中早退。
5. coordinator 即使开关 true 也保持合批与可恢复边界。
6. 非 bool 配置启动时报错。

### 5.4 Metrics

扩展 `test_metrics.py`：

1. 两个 stats 的样本、调用数、key 数、hit/miss 聚合正确。
2. reset 后 `is_empty()` 为真。
3. `reduce()` 新字段数值正确，既有字段完全不变。
4. Prom metrics observe 后 histogram/counter 读数正确。
5. scheduler connector 能导出 stats，worker connector 路径不回归。
6. 后端失败和 fail-fast 两次调用均完整计数。

---

## 6. 验证顺序与交付物

1. **静态检查**：`git diff --check`、ruff/format（以仓库现有工具可用性为准）。
2. **定向 UT**：scheduler、coordinator、metrics、layerwise keys、worker lease 相关既有用例。
3. **行为对照**：用内存 fake backend 对同一批请求分别运行 baseline 算法与新算法，对比 key 快照、调用序列、hit token。
4. **性能微基准**：若本机无法提供 Python/SDK/NPU 环境，明确标记未执行，不用 mock 时间冒充真实性能收益。
5. **审核材料**：最终 diff、测试命令与结果、未执行项、配置说明、性能验证后续清单。

交付只保留在本地 `layerwise_lookup` 分支；不自动合并、不 push，提交前由用户审核。

---

## 7. 实施拆分

| 批次 | 改动 | 审核重点 |
|---|---|---|
| 1 | stats/Prometheus + scheduler 导出 | 指标语义、聚合/reset、计时开销 |
| 2 | step 级纯 key 复用 | key 快照、生命周期、内存边界 |
| 3 | contiguous + coordinator 合批 | 调用次数、结果映射、命中一致性 |
| 4 | opt-in contiguous fail-fast + 配置文档 | 冷 miss 前提、全 hit 额外调用、开关行为 |
| 5 | UT 与静态检查 | 覆盖范围、未执行项和审核说明 |

按上述顺序实施，每一批都保持可独立审查；若合批或指标设计在 UT 中暴露语义变化，先停下来修正方案，不继续叠加 fail-fast。
