# KV Pool 池化可观测性现状审计与建设方案

> 分析对象：`D:\vllm_work_space\project\code\vllm-ascend`\
> 代码基线：`main` / `origin/main`，提交 `5282d54e83addee04e32e88a9b9d6709b18f9804`\
> 基线提交时间：2026-12-21 09:27:19 +0800\
> 分析日期：2026-12-21\
> 分析方式：静态代码、单元/集成测试、配置与排障文档交叉审计；未修改产品代码，未启动池化服务，未采集运行时指标。

***

## 1. 结论先行

### 1.1 对“现状有没有得到好的监控”的直接回答

**还没有达到“好的生产监控”程度。当前状态可以概括为：局部指标可用、人工排障材料较多，但端到端语义不完整、失败覆盖不均、存储数据分散、自动告警缺位。**

当前已经能够支持：

- 用 external prefix cache 的 token 计数做基本的复用冒烟验证；
- 观察一部分非 layerwise GET 的耗时和传入 key 数；
- 通过可选 `ms_service_metric` 获得部分 PUT 失败 key、load error block、layerwise load dispatch 耗时；
- 分别从 MemCache MetaService、Mooncake Master 获取容量、占用、驱逐、分配失败等后端信息；
- 结合 vLLM、Store、TransferEngine、CANN 日志做人工排障；
- 通过 E2E 测试验证预期命中、隔离性和部分性能回归。

但当前不能可靠回答以下基本问题：

1. **没有命中，究竟是正常 miss、key 被驱逐，还是 lookup 超时、RPC 失败、后端未初始化、返回格式异常？**
2. **指标显示 external hit 后，KV 是否真的全部读取成功并安全恢复？**
3. **SAVE 显示完成，对象是否已经完整发布？失败发生在 exists、alloc、copy、commit 还是 write\_finish？**
4. **TTFT 变慢发生在调度 lookup、队列等待、stream 同步、Store 元数据、网络传输还是本地拷贝？**
5. **“存储高占用”指外部池 DRAM/SSD、本地注册传输区域，还是 SAVE 暂存的 HBM block？**
6. **命中率下降、读取失败、写盘失败、容量耗尽、SAVE 积压时，谁来自动告警，告警后看哪个 dashboard 和 runbook？**

### 1.2 最重要的六个发现

| 编号 | 发现                                                                 | 影响                                 | 优先级 |
| -- | ------------------------------------------------------------------ | ---------------------------------- | --- |
| F1 | 多条 lookup 异常路径被转换成 `0 hit`                                         | miss 与故障混合，命中率可能“看起来只是偏低”，实际服务已经异常 | P0  |
| F2 | `external_prefix_cache_hits` 在调度准入时记录，不等于 GET 成功                   | 不能把 external hit 当作成功复用或正确恢复证明     | P0  |
| F3 | SAVE 完成事件不携带成功状态，且大量 layerwise/Shared/Pool PD 写路径不在 PUT 指标内        | 写失败可能只剩日志，无法形成完整写成功率与告警            | P0  |
| F4 | 两个 `ascend_store_delayed_release_*` Gauge 没有生产写入方                  | 文档所述 HBM 延迟释放监控当前不可依赖              | P0  |
| F5 | 外部池容量指标客观存在，但分布在后端独立端点，vLLM 侧无统一视图，测试也未验证实际占用                      | 容量监控需要人工拼接，容易出现漏采、口径混淆和版本漂移        | P1  |
| F6 | 未发现 KV Pool 专用 PrometheusRule、Alertmanager 规则或现成 Grafana dashboard | 当前主要是“人看日志和指标”，不是完整生产告警闭环          | P1  |

### 1.3 建设目标

目标不是“再增加一批 Counter”，而是建立以下闭环：

> **统一语义 → 全路径结果指标 → 容量与积压 Gauge → 结构化日志串联 → 分层 dashboard/alert → 故障注入验收。**

做到“比较好”的最低标准是：

- 不登录机器、不先翻 DEBUG 日志，就能判断是 **无流量、正常 miss、查询故障、读失败、写失败、容量/驱逐、排队积压还是数据面慢**；
- 指标负责发现和定界，结构化日志负责定位到请求、rank、operation、error code；
- 命中、读取成功、写入成功、容量占用、HBM 暂存是不同指标，不能相互替代；
- TP 多 rank 不重复放大请求数，错误不被折算成普通 miss；
- whole-block、layerwise GVA、block-key、Shared、Pool PD 均有明确覆盖或明确标注“不支持”；
- 关键告警均有故障注入测试和对应 runbook。

***

## 2. 范围、边界与证据等级

### 2.1 范围

本文以 `AscendStoreConnector` 的外部 KV Pool 为主，覆盖：

- scheduler lookup 与命中准入；
- whole-block 同步/异步 GET、SAVE；
- layerwise GVA、Mooncake block-key；
- Shared StoreLayout 与实验性 Pool PD 的观测边界；
- MemCache、Mooncake、Mooncake MemFabric、Yuanrong 后端包装层；
- Store 初始化、buffer 注册、SAVE pin/queue；
- vLLM `/metrics`、可选 `ms_service_metric`、后端管理端点、日志和测试。

P-to-D 的 `kv_p2p` 传输不是外部前缀池的同一条链路。本文只在指标归属容易混淆时提及，不把 `kv:xfer_*` 的 PD 指标直接当成 Pool 命中指标。

### 2.2 证据等级

- **A 级：代码事实。** 有直接实现、调用点或测试作为证据。
- **B 级：文档声明。** 由本仓库文档列出，但生产者是外部 MemCache/Mooncake，未在本次审计中核验其内部实现。
- **C 级：建设建议。** 本文提出的新指标、告警与实施顺序，不代表现状已经具备。

### 2.3 限制

- 未运行真实 MemCache/Mooncake 服务，因此不对当前部署的指标实际取值、性能阈值、版本兼容性作结论。
- 外部后端的容量、驱逐和介质命中指标名称来自本仓库文档，属于 B 级证据；上线前必须对实际部署版本做 scrape contract test。
- 未对上游 vLLM 全量指标体系做独立审计；external hit/query 的语义由本仓库调度器写入值和现有测试/文档交叉确认。
- 本文是分析与建设方案，不包含代码修改，也不把静态审计包装成运行时验证。

***

## 3. 先统一三条业务链和三种“存储”

### 3.1 三条业务链

```text
链路 A：Lookup / 命中准入
Request
  → scheduler 计算本地前缀
  → lookup RPC / backend exists / readability
  → 返回 raw hit tokens
  → 与本地命中仲裁，得到 need_to_allocate
  → 记录 external query/hit token
  → 分配目标 blocks

链路 B：Load / 读取恢复
已准入请求
  → 同步或异步 worker
  → Backend.get 或 layerwise get_start/copy_get/get_end
  → 成功、failed block、failed request 或 unsafe skip
  → scheduler recovery / recompute / fail

链路 C：Save / 写入发布
待保存 KV
  → exists / lease / alloc / put_start
  → copy / put
  → commit / write_finish / revoke
  → 成功发布、已存在、失败待重试或终止
  → SAVE event 完成，释放 source block pin
```

**关键结论：A 的 hit 发生在 B 的实际读取之前；C 的“job/event 完成”也不天然等于“对象发布成功”。这三条链必须分别计量，再通过 request/event ID 关联。**

### 3.2 三种不能混用的“存储占用”

| 类型                     | 所有者                                    | 正确数据源                                     | 不能用什么替代                  |
| ---------------------- | -------------------------------------- | ----------------------------------------- | ------------------------ |
| 外部池 DRAM/SSD 已分配与总容量   | MemCache MetaService / Mooncake Master | 后端全局管理端点                                  | 不能把各 vLLM worker 的指标求和推导 |
| 本地注册的传输内存区域            | 各 worker / TransferEngine / Store      | register/unregister 结果和本地 region/bytes 状态 | 不等于外部池已经写入的数据量           |
| SAVE 未完成而保留的 HBM block | vLLM scheduler / worker                | in-flight SAVE event/block/queue 状态       | 不等于外部 DRAM/SSD 占用        |

当前排障材料已经同时涉及这三类，但缺少统一命名和 dashboard 分区，容易误读。

***

## 4. 现有生产观测能力清单

### 4.1 vLLM connector 标准指标

代码：`vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/metrics.py:36-75,78-142`。

| 指标                                            | 当前含义                                                  | 覆盖与限制                                                                                                          | 判断     |
| --------------------------------------------- | ----------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- | ------ |
| `vllm:ascend_store_load_get_duration_seconds` | 每个 worker 外层非 layerwise receive batch 的组合耗时 Histogram | 同步路径还包含 block-zeroing/stream 等待；HOST/DEVICE 混合异步读取可包含两次原生 GET；失败正常返回也计入；异常抛出不计入；layerwise、Shared、Pool PD 不完整覆盖 | 局部可用   |
| `vllm:ascend_store_load_get_keys_total`       | 外层非 layerwise receive batch 正常返回时记录的完整 `key_list` 长度  | 不是成功 key 数，也不严格等于实际已执行的原生 GET key 数；DEVICE 子批失败时未执行的 HOST key 仍可能计入；无 outcome/backend/mode 维度                  | 不能当成功量 |
| `vllm:ascend_store_delayed_release_requests`  | 设计上表示异步 SAVE 延迟释放的 finished request 数                 | 生产代码没有 `set_delayed_release()` 调用方                                                                             | 当前断链   |
| `vllm:ascend_store_delayed_release_blocks`    | 设计上表示异步 SAVE 持有的 block reference 数                    | 同样没有生产 writer；跨 worker aggregate 还是“后值覆盖前值”                                                                    | 当前断链   |

直接证据：

- `metrics.py:67-75` 定义了唯一的 `record_operation()` 与 `set_delayed_release()` 写入口。
- 生产代码搜索仅发现 `set_delayed_release()` 定义，没有调用方。
- `tests/ut/distributed/ascend_store/test_metrics.py:38-74` 是手工调用 setter 的单测，只能证明注册/更新机制，不证明真实业务接线。
- `pool_worker.py:1807-1814` 先记录开始时间，再执行 `_wait_for_block_zeroing_before_get()` 和 GET，因此 Histogram 不是纯后端调用时长。
- `kv_transfer.py:37-70,1455-1489` 在判断 GET 返回码之前记录时长和完整 key 数；HOST/DEVICE 混合读取会按介质拆成最多两次原生 GET，外层只记录一个样本，且首个子批返回 None 时后续子批不会执行。
- `test_pool_worker.py:2417-2442` 明确锁定：GET 返回 `[1]` 失败时，`load_get_keys == 1` 仍成立。

### 4.2 external prefix cache 通用指标

现有指标：

- `vllm:external_prefix_cache_queries_total`
- `vllm:external_prefix_cache_hits_total`

本仓库写入语义见：

- `vllm_ascend/core/recompute_scheduler.py:660-709`：
  - `queries = request.num_tokens - num_new_local_computed_tokens`；
  - `hits = num_external_computed_tokens`。
- `recompute_scheduler.py:943-958`：在 `update_state_after_alloc()` 后、准入成功时记录，且 queries 为 0 不记录。
- `pool_scheduler.py:323-372`：connector 返回的是 `max(0, num_external_hit_tokens - num_computed_tokens)`，不是原始 lookup 命中长度。
- 同类写入逻辑还存在于 `patch_balance_schedule.py` 和 `dyntra_lb_scheduler.py`。

因此：

```text
现有 external token hit ratio
= Δexternal_prefix_cache_hits_total / Δexternal_prefix_cache_queries_total
```

它是**本地前缀仲裁后、调度准入时的新增外部 token 比例**，不是：

- 有命中的请求数 / 总请求数；
- backend exists 的 key 命中率；
- GET 成功 key 数 / GET 请求 key 数；
- 成功恢复请求数 / 准入加载请求数；
- DRAM 命中率或 SSD 命中率。

`docs/.../kv_cache_pool_troubleshooting.md:480-486` 将该比值称为“Actual external KV pool hit rate”，建议补充上述限定，避免过度解释。

### 4.3 可选 `ms_service_metric` 指标

配置与实现：

- `observability/ms_metrics/config/kvpool_metrics.yaml:5-21`
- `observability/ms_metrics/handlers/kvpool.py:24-40,69-137`
- `observability/ms_metrics/config/kv_transfer_metrics.yaml:20-24,57-58`
- `observability/ms_metrics/handlers/kv_transfer.py:18-29`

| 指标                                            | 已有能力                                                   | 主要边界                                                                                              |
| --------------------------------------------- | ------------------------------------------------------ | ------------------------------------------------------------------------------------------------- |
| `kvpool:put_failure_keys_total{backend}`      | 统计 MemCache/Mooncake/Yuanrong 的 `Backend.put` 返回失败 key | 没有 attempt 总数、PUT 时延和 error code；异常形状可能计 0；不覆盖 MemFabric override 及大量 layerwise/Shared/Pool PD 路径 |
| `kvpool:load_error_blocks_total{mode}`        | 统计 worker drain 出来的 invalid block 数                    | 不是原始失败 key/请求数；集合去重且多 rank 可重复；多 group 返回空集合时无法证明已安全恢复                                            |
| `kvpool:layerwise_load_get_duration_ms{mode}` | GVA/key 两种 layerwise receive dispatch 耗时               | `detail` 级别，默认 `basic` 不开启；包含 previous-save sync 和 attention gate，不是纯 GET                         |
| `kv:xfer_finished_total{connector}`           | 统计 terminal receive                                    | AscendStore 在 worker 侧 hook，TP>1 时按 rank 放大；finished 可包含 failed                                   |
| `kv:xfer_failed_total{connector}`             | 部分 scheduler 路径统计失败 receive                            | 当前 YAML 未给 AscendStore 配置对应 hook                                                                  |
| `kv:remote_kv_waiting_requests{connector}`    | 采样等待远端 KV 的请求集合                                        | 对同步/layerwise 在飞传输覆盖不完整                                                                           |

部署边界：

- `handlers/common.py:50-71` 显示 `ms_service_metric` 是可选依赖，不可用时 recorder 为 `None`，这些路径不产生指标。
- `level.py:59-64` 默认级别为 `basic`，layerwise duration 为 `detail`。

**结论：基础可靠性指标不能只存在于可选组件中；核心成功/失败、积压和就绪状态应进入标准 connector Prom metrics。**

### 4.4 后端容量与存储指标

本仓库排障文档已经列出有价值的数据：

- MemCache MetaService `/metrics`：
  - `memcache_allocated_bytes{medium="dram"}`；
  - `memcache_total_capacity_bytes`；
  - `memcache_segment_fragmentation_bytes`；
  - `memcache_alloc_failures_total`；
  - `memcache_evict_operations_total`；
  - `memcache_get_hits_dram_total` / `memcache_get_hits_ssd_total`。
- Mooncake Master：
  - `/metrics` 的 `master_total_capacity_bytes`；
  - `/metrics/summary` 的 `Mem Storage`、`Eviction: Success/Attempts`、`AllocFail`、`PartialAlloc`、`PutStart/Get/ExistKey` 等。

证据：`docs/source/developer_guide/performance_and_debug/kv_cache_pool_troubleshooting.md:203-217,478-486`，以及 `kv_cache_pool_ascend_store.md:279-291`。

这说明**存储侧不是完全无数据**，问题在于：

1. 数据源独立于 vLLM，部署时可能漏采；
2. MemCache 与 Mooncake 名称、格式、聚合层级不同；
3. vLLM `/metrics` 没有统一的 pool capacity/used/usage/eviction 视图；
4. 测试树未找到对 allocated/capacity/usage 的运行时 scrape 与断言；
5. 外部指标的具体语义和标签需要按部署版本建立契约测试；
6. backend GET hit 不能推出 vLLM token 命中率，也不能单独证明请求恢复成功。

### 4.5 日志与排障工具

现有优势：

- 正命中时有 request ID、raw hit tokens、need-to-load 日志：`pool_scheduler.py:342-348`。
- block-key 有 `hit_blocks/probed_blocks`：`layerwise/pool_scheduler.py:493-499`。
- MemCache/Mooncake GET/PUT 失败日志包含失败数、总数和去重 error code。
- layerwise range 日志包含 operation、TP rank、layer、失败数、部分 request/key error：`layerwise/kv_transfer.py:52-66`。
- `kv_pool_range_debug` 可输出 range/commit 审计事件，但默认应关闭，不能替代常驻指标。
- 排障文档已覆盖 L0-L5 日志来源、环境预检、checksum、CANN profiling、传输错误码等。

不足：

- 许多关键证据只有 DEBUG，例如 lazy store 未初始化、详细 exists 返回、SAVE batch wait。
- 日志不是统一结构，request/event/backend/mode/operation/outcome/error\_code 字段并不总齐全。
- 没有稳定的“每次失败必有一条结构化事件 + 对应 Counter”的契约。
- 日志有 rank 信息，指标又常跨 rank 合并，二者关联维度不足。
- 进程调用 `os._exit(1)` 的 MemFabric 不确定传输路径只能依赖退出前日志和外部进程告警，不能指望退出后继续上报指标。

***

## 5. 关键问题深挖

### 5.1 P0：lookup 故障被折叠成 miss

直接代码证据：

1. `lookup_key.py:100,127-139`：lookup RPC 接收超时为 1000 ms；ZMQError、RESP\_ERR 都返回 `StoreLookupResult(0)`。
2. `lookup_key.py:259-261`：server 捕获处理异常后只返回 RESP\_ERR。
3. `metadata.py:91-94`：`StoreLookupResult` 只有 hit length 和 tail boundaries，没有 status/reason。
4. `memcache_backend.py:559-565`：lazy 未初始化时 exists 返回全 0，只有 DEBUG。
5. `mooncake_backend.py:686-698`：lazy 未初始化或 store 为 None 时 exists 返回全 0。
6. `layerwise/pool_scheduler.py:532-547`：exists/readability 形状非法或异常时按全部 miss 处理。
7. `yuanrong_backend.py:136-147`：exists 异常也按全 0 处理。

由此导致：

- “0 命中”不是单一业务结果，而是多个语义被压缩成一个数值；
- external hit/query 无法区分正常未复用与查询面故障；
- 现有 zero-hit runbook 需要人查多份日志才能分辨；
- 如果把命中率直接接入告警，会产生漏报或误报。

**修复原则：可以为了保持服务可用而降级为 miss，但观测上必须先记录 `outcome=error, reason=...`，再执行降级。降级策略与观测语义必须解耦。**

### 5.2 P0：external hit 不等于读取成功

证据链：

- `pool_scheduler.py:323-372`：先根据 lookup 返回构造 LoadSpec 并返回待加载 token。
- `recompute_scheduler.py:947-958`：准入时即记录 external hit。
- `pool_worker.py:1807-1849`、`kv_transfer.py:1455-1500`：实际 GET 在 worker 后续执行，可能返回 None、非零码或触发 failed receive。
- `test_pool_worker.py:2417-2442`：失败 GET 仍增加 load key 数。

所以下列组合完全可能同时出现：

```text
external_prefix_cache_hits_total 增加
ascend_store_load_get_keys_total 增加
GET 实际部分或全部失败
```

因此现有指标中没有任何一个可以单独命名为“池化读取成功率”或“成功复用率”。

### 5.3 P0：SAVE 完成不等于保存成功

whole-block 发送路径：

- `kv_transfer.py:890-913`：`_handle_request()` 调用 `_handle_stored_request()` 失败后会保留 retry 状态，但其 `finally` 仍完成 job、设置 finished request、增加 completed event。
- `test_kv_transfer.py:1537-1561`： malformed PUT result 后 saved offset 不前进、event 完成、无 fatal error。
- `test_kv_transfer.py:1577-1622`：exists 检查失败时不调用 PUT，但仍完成 SAVE event/request。

这意味着：

- completed event 的正确解释是“本次 SAVE 工作已结束，可以按协议释放 pin”；
- 它不是“对象已完整发布”的 ack；
- 只统计 `Backend.put` 失败会漏掉 exists 失败、元数据异常和未进入 PUT 的分支；
- 如果后续没有新的 block boundary 触发重试，未保存事实可能主要只剩日志。

layerwise 还存在更多独立操作：

- GVA：`batch_alloc`、`batch_copy`、`batch_write_finish`；
- block-key：`batch_put_start`、`batch_copy_put`、`batch_commit`、`batch_revoke`；
- load：`batch_get_start`、`batch_copy_get`、`batch_get_end`；
- Shared：`begin/copy/finish`；
- Pool PD：直接 `backend.get`。

这些路径不能用 whole-block PUT/GET 指标代表。

### 5.4 P0：多 KV group 的错误恢复需要独立强告警

`ascend_store_connector.py:634-646` 明确实现：

- layerwise 且 `num_kv_cache_groups > 1` 时，flat block ID 不能安全上报；
- 记录“可能产生错误输出”的 ERROR；
- 返回空集合。

因此：

- `load_error_blocks_total` 增加不等于 scheduler 已执行恢复；
- 仅看 finished receive 或 invalid block 数不够；
- 必须有 `load_recovery_total{outcome=skipped_unsafe}` 或等价的专用 Counter，并配置高危告警；
- 同时记录 failed request，不能只留下无法唯一标识 group 的 flat block ID。

### 5.5 P0：delayed-release 指标断链且聚合语义不安全

`metrics.py:46-54` 对 delayed-release 的跨 worker aggregate 使用简单覆盖。如果未来直接让多个 worker 上报：

- 结果不是 sum、max 或带时间戳的最新快照；
- 而是依赖聚合顺序的“最后一个值”。

同时，当前 `InFlightSaveBlockTracker`（`in_flight_save_blocks.py:10-76`）维护的是：

- `sending_events`；
- `sending_blocks`；
- expected worker quorum 后释放 block。

正确做法是：

- 在 scheduler 单点导出 `inflight_save_events` 和 `inflight_save_blocks`；
- 明确定义 blocks 为 `sum(len(v) for v in sending_blocks.values())`，即 event 内去重、跨 event 按引用累计；同一物理 block 被多个 event 持有时应计多个待释放引用；
- 该 Gauge 只覆盖 tracker 实际 pin 的 boundary/SWA 源块；无 boundary 且不属于 SWA 的普通 SAVE 在 `retain()` 中直接返回，不能把它解释为全部 SAVE source blocks；
- 不要把 event 数冒充 request 数；
- 现有 delayed-release request/block 若保留，必须按原定义真正接线，否则标记废弃并修正文档。

### 5.6 P1：现有耗时指标无法完整拆解 TTFT

当前缺少独立阶段：

- scheduler lookup RPC/backend exists 时长；
- load queue 等待与端到端 receive 时长；
- SAVE queue 深度、最老任务年龄和 batch wait Histogram；
- 纯 Backend.get/put 时长；
- block-zeroing/stream 同步时长；
- layerwise alloc/start/copy/commit/finish 各操作时长；
- 读写 attempted/succeeded bytes 和有效带宽。

现有 GET Histogram 还有两个混合问题：

1. 同步路径包含 block-zeroing wait，异步路径不包含；
2. 成功和失败返回混合，无法计算“成功读取 P95”。

排障文档 `:516` 用该 GET Histogram 辅助判断 metadata lookup stall，证明力有限。lookup 和 GET 是不同阶段，应分别埋点。

### 5.7 P1：buffer 注册和初始化缺少资源状态指标

代码现状：

- MemCache 普通 device 注册 `memcache_backend.py:522-525` 未检查 `register_buffer` 返回值；Host/HiSparse 路径则检查并 rollback。
- unregister 的非零返回没有完整日志和指标。
- Mooncake/GlobalTE 多数路径 fail-fast，但缺少 registered regions/bytes 时间序列。
- `MooncakeMemFabricBackend` 自己覆写 put/get，当前 `kvpool_metrics.yaml` 只 hook `MooncakeBackend.put`，不能自动覆盖该 override。
- MemFabric 对不确定 DMA 结果直接 `os._exit(1)`，见 `mooncake_memfabric.py:78-105`。

建议先补齐返回码检查，再谈“注册成功”指标；否则监控会把未检查的调用误标为成功。

***

## 6. 覆盖矩阵：哪些是线上指标，哪些只是测试或日志

评级说明：

- **0：没有。**
- **1：只有测试、内部状态或日志，不能稳定做线上时间序列判断。**
- **2：有部分生产指标，但语义/路径/部署覆盖不完整。**
- **3：语义明确、全目标路径覆盖、可告警且有验收。当前没有一项可据本次证据评为完整 3。**

| 能力                         | 当前等级 | 当前依据                                 | 距离目标的主要缺口                                           |
| -------------------------- | ---: | ------------------------------------ | --------------------------------------------------- |
| 准入 token 命中比               |    2 | external hits/queries                | 不是 raw lookup、请求命中率或读取成功率；异常混入 miss                 |
| raw lookup 请求/key 命中       |    1 | INFO/DEBUG 日志、内部返回值                  | 无请求数、key 数、raw hit token、hit/miss/error 指标          |
| lookup 错误率与耗时              |    1 | RPC/backend 日志                       | 无独立 Counter/Histogram，错误常折叠成 miss                   |
| 非 layerwise GET 时延         |    2 | 标准 Histogram                         | 混合同步等待与结果；无 outcome/backend/mode                    |
| GET 成功率                    |    1 | load error block、failed request、后端日志 | 无统一 success/failed key/request Counter              |
| PUT 失败率                    |    2 | 可选 put failure keys                  | 无 attempts 分母，路径不全，无时长/error code                   |
| layerwise SAVE 全阶段         |    1 | 错误日志、内部状态                            | alloc/copy/commit/finish 无统一结果指标                    |
| 端到端 receive 成功率            |    1 | terminal/failed 集合，可选部分指标            | AscendStore finished 按 TP 放大，缺 scheduler 单点成功/失败口径  |
| SAVE 积压与 HBM pin           |    1 | 内部 tracker、DEBUG wait、断链 Gauge       | 无可靠 queue/oldest age/inflight 指标                    |
| 外部池容量/占用/驱逐                |    2 | 后端独立端点和文档                            | 未统一采集、命名、dashboard、告警和运行时契约测试                       |
| 本地注册区域与字节                  |    1 | 初始化日志和内部列表                           | 无 ready/regions/bytes/操作失败指标，部分返回码未检查               |
| 数据正确性风险                    |    1 | ERROR、checksum 开关、E2E 输出比较           | 无 unsafe recovery/integrity failure 常驻 Counter 和强告警 |
| dashboard/alert/runbook 闭环 |    1 | 人工排障文档较完整                            | 未发现 KV Pool 专用告警规则和现成 dashboard                     |

**不建议给现状打一个看似精确的“覆盖率百分比”。不同路径的重要性不同，P0 正确性缺口不能用其他指标数量抵消。**

***

## 7. 测试观测不等于生产监控

### 7.1 现有测试做得好的地方

`tests/e2e/pull_request/kv_pool_watch.py` 已具备较系统的验证思想：

- 对 Counter 做 before/after delta，而不是读累计绝对值；
- R1 冷写、R2 命中、R3 重复命中、R4 disjoint prompt 必须 miss；
- hybrid/spec 场景按精确 token 或下限断言；
- 可清本地 prefix cache，避免本地 HBM hit 混入；
- 可比较 cold/hit 输出，检查错误 KV；
- 性能 wave 中检查 external hit，避免“没有命中但性能看起来很好”的无效 A/B。

SIT 也有真实 `/metrics` 证据：

- `test_kvpp_pool.py` 检查 `ascend_store_load_get_keys_total`；
- `test_kvpp_mooncake_layerwise.py` 检查 external hits 增量。

### 7.2 不能误当线上指标的内容

测试打印的以下字段不是独立 Prometheus 指标：

- `query_hit_rate`；
- `token_hit_rate`；
- `prefix_hit_rate`；
- `prefill_tok_s`；
- 每 wave `external_hits`、throughput、TTFT proxy 等。

尤其 `query_hit_rate` 名字中虽然有 query，其分子/分母仍是 token 计数，不是请求次数。

### 7.3 测试缺口

- 没有证明 delayed-release Gauge 会由真实 SAVE 路径变化；
- 没有完整故障注入验证 lookup error 不进入普通 miss；
- 没有统一验证 GET/PUT 成功与失败 Counter；
- 没有覆盖所有 layerwise 操作失败后的指标；
- 没有验证 TP8 请求级指标不放大；
- 没有实际写入后 allocated bytes/capacity/usage 的后端 scrape 断言；
- 没有验证容量满、驱逐、分配失败与 vLLM 侧 miss/error 的关联；
- 没有 KV Pool 告警规则的Prometheus测试。

***

## 8. 建设原则

### 8.1 先修语义，再增加数量

必须区分：

- lookup hit 与 admitted hit；
- miss 与 error；
- GET attempted 与 GET succeeded；
- SAVE event completed 与 object published；
- external storage used 与 local registered bytes；
- per-rank 操作数与 per-request 端到端结果。

### 8.2 三层指标，避免双重计数

1. **请求/调度层**：一次 lookup、一次 receive、一次 SAVE job 的业务结果；scheduler 聚合后计一次。
2. **Backend 操作层**：每次 SDK 调用的 attempted/succeeded/failed、key、bytes、duration。
3. **详细诊断层**：error code、cache group、memory location、layer 等，按需开启 `detail`。

同一事件不要在 facade、worker、scheduler 三层同时写同一个 Counter。

### 8.3 基础可靠性不依赖可选组件

- 核心成功/失败、就绪、积压、风险恢复指标进入 `AscendStorePromMetrics`。
- `ms_service_metric` 用于 detail 级别分解和特定环境增强。
- 后端全局容量继续由 Master/MetaService 作为 source of truth，不在每个 worker 复制一份“全局占用”。

### 8.4 指标低基数，日志高信息密度

默认标签建议：

- `backend=memcache|mooncake|mooncake_memfabric|yuanrong`
- `mode=whole|gva|block_key|shared|pool_pd`
- `operation=exists|get|put|alloc|copy|commit|...`
- `outcome=success|failure` 或 lookup 的 `hit|miss|error`
- `reason` 使用固定枚举，仅在必要时启用

禁止作为常驻 Prometheus 标签：

- request ID、session ID、完整 key/hash、pointer；
- 任意 tenant 字符串；
- 默认逐 layer ID；
- 无限制的错误文本。

`tp_rank/dp_rank/pp_rank` 可用于实例级 scrape 标签或 detail 诊断，但默认核心 dashboard 应支持按实例/rank 下钻，不能把 rank 求和后误当请求数。

### 8.5 每类指标明确聚合规则

| 类型                               | 正确聚合                                        |
| -------------------------------- | ------------------------------------------- |
| SDK 调用 Counter、key/bytes Counter | 跨 worker 求和                                 |
| 请求级 receive outcome              | scheduler 聚合 worker 结果后，每请求一次               |
| queue depth/inflight blocks      | 单所有者快照；多独立队列用 sum，单逻辑队列用 max，不能 last-writer |
| readiness                        | 全部 worker 才 ready 时用 min；不能用 sum 当布尔值       |
| duration                         | 保留 Histogram，不用跨 rank 平均值代替尾延迟              |
| 外部池全局容量                          | 从 Master/Meta 单点采集，不跨 vLLM worker 求和        |

***

## 9. 建议新增的指标规范

以下为 C 级建设建议。名称可按项目规范微调，但语义、所有者和聚合规则应先固定。

### 9.1 P0：Lookup 与命中语义

| 建议指标                                        | 类型        | 标签                                                        | 精确定义与落点                                                   |
| ------------------------------------------- | --------- | --------------------------------------------------------- | --------------------------------------------------------- |
| `ascend_store_lookup_requests_total`        | Counter   | backend, mode, outcome=hit/miss/error                     | 每次逻辑 lookup 的最终结果；异常降级也先记 error。落在 scheduler lookup 统一出口  |
| `ascend_store_lookup_duration_seconds`      | Histogram | backend, mode, outcome                                    | 逻辑 lookup 总时长，包含 RPC 与 backend probe；与 GET 分开             |
| `ascend_store_lookup_rpc_requests_total`    | Counter   | outcome=ok/timeout/zmq\_error/remote\_error/decode\_error | 只统计 `LookupKeyClient` IPC，不与 backend lookup 混算            |
| `ascend_store_lookup_rpc_duration_seconds`  | Histogram | outcome                                                   | `LookupKeyClient.lookup` 的 IPC 时长                         |
| `ascend_store_lookup_keys_total`            | Counter   | backend, mode, result=hit/miss/error                      | 原生 exists/readability 的有效 key 结果；非法返回与异常记 error           |
| `ascend_store_lookup_raw_hit_tokens`        | Histogram | backend, mode                                             | 每次 lookup 在本地仲裁前返回的 raw hit tokens；用于理解 block 对齐和短 prompt |
| `ascend_store_lookup_admitted_tokens_total` | Counter   | backend, mode                                             | 与现有 external admitted token 对齐，保留兼容口径                     |

建议扩展 `StoreLookupResult` 增加有界的 `status/reason`，或者在上层统一返回带状态的内部结果。不能只靠 `hit_length == 0` 表达全部状态。

派生指标：

```text
lookup_request_hit_ratio
= rate(lookup_requests{outcome="hit"})
  / rate(lookup_requests{outcome=~"hit|miss"})

lookup_error_ratio
= rate(lookup_requests{outcome="error"})
  / rate(lookup_requests)

lookup_key_hit_ratio
= rate(lookup_keys{result="hit"})
  / rate(lookup_keys{result=~"hit|miss"})

admitted_token_hit_ratio（兼容现有）
= Δexternal_prefix_cache_hits_total
  / Δexternal_prefix_cache_queries_total
```

注意：错误应从 hit/miss 命中率分母排除，并单独计算错误率；否则故障会伪装成 miss。

### 9.2 P0：Backend I/O 结果、流量与时长

| 建议指标                               | 类型        | 标签                                                          | 定义                                                               |
| ---------------------------------- | --------- | ----------------------------------------------------------- | ---------------------------------------------------------------- |
| `ascend_store_io_requests_total`   | Counter   | backend, mode, operation, outcome                           | 每次原生 SDK 调用成功/失败；在返回值归一化前记录；标量批接口至少保留 batch outcome              |
| `ascend_store_io_keys_total`       | Counter   | backend, mode, operation, result=attempted/succeeded/failed | 仅在逐 key 结果可判定时记录成功/失败归属；标量批返回不得伪造逐 key 结果                        |
| `ascend_store_io_bytes_total`      | Counter   | backend, mode, operation, result=attempted/succeeded/failed | 按可明确归属的 key/range size 求和；只有完整成功才计 succeeded，不能从标量批返回推断部分 key 成败 |
| `ascend_store_io_duration_seconds` | Histogram | backend, mode, operation, outcome                           | 纯原生操作时长，不包含 scheduler/queue/stream wait                          |

首批 operation 必须覆盖：

- whole：`exists/get/put`；
- GVA：`alloc/copy_get/copy_put/write_finish/add_lease/remove_lease`；
- block-key：`put_start/copy_put/commit/revoke/get_start/copy_get/get_end`；
- Shared 原生操作：`exists/add_lease/get_key_info/alloc/copy/write_finish/remove_lease`；session 的 `begin/finish/abort` 是组合业务操作，应另计 session outcome，不能冒充单次原生 SDK 操作；
- register：`register/unregister`。

若一次 hook 无法区分底层子操作，应直接在后端 wrapper 埋点，不要只在 facade 统计一个模糊“save”。`copy`、部分 `_batch_copy` 和 `get_end` 等标量批接口只记录 batch outcome/duration；无法确认逐 key 归属时，不生成 `io_keys_total{result="succeeded|failed"}`。

派生指标必须按 operation 分开，例如：

```text
whole_read_key_success_ratio
= rate(io_keys{operation="get",result="succeeded"})
  / rate(io_keys{operation="get",result="attempted"})

layerwise_copy_put_action_success_ratio
= rate(io_keys{operation="copy_put",result="succeeded"})
  / rate(io_keys{operation="copy_put",result="attempted"})

whole_effective_read_bytes_per_second
= rate(io_bytes{operation="get",result="succeeded"})
```

多阶段 layerwise 对象不能简单把 `copy_get/copy_put` 的逐层 key-action 与 `commit/write_finish` 的最终 key 数相加后称为“对象成功率”。operation 必须保留，每个原生操作单独计算成功率；端到端对象成功由 SAVE/receive 业务层另算。有效带宽也应按 whole 与实际搬运数据的 copy 操作分别展示，不用 whole-only 公式代表全部路径。

### 9.3 P0：端到端 receive 与 SAVE 业务结果

| 建议指标                                      | 类型        | 标签                                                               | 定义与所有者                                                |
| ----------------------------------------- | --------- | ---------------------------------------------------------------- | ----------------------------------------------------- |
| `ascend_store_receive_requests_total`     | Counter   | outcome=success/failure/cancelled                                | scheduler 看到跨 rank 聚合结果后，每个实际 receive 请求只计一次          |
| `ascend_store_receive_duration_seconds`   | Histogram | mode, outcome                                                    | 从准入/发起加载到 terminal result 的端到端时长                      |
| `ascend_store_load_failed_requests_total` | Counter   | backend, mode, reason                                            | 失败请求数，与 block/key 数分开                                 |
| `ascend_store_load_failed_blocks_total`   | Counter   | backend, mode, reason                                            | 失败 block 数；多 group 不作为唯一恢复依据                          |
| `ascend_store_load_recovery_total`        | Counter   | outcome=invalid\_blocks/failed\_request/skipped\_unsafe          | 是否向 scheduler 安全上报；`skipped_unsafe` 必须独立强告警           |
| `ascend_store_save_attempts_total`        | Counter   | backend, mode, outcome=published/already\_exists/failure/skipped | 每次 SAVE 尝试的业务结果，覆盖未进入 PUT 的失败                         |
| `ascend_store_save_retries_total`         | Counter   | backend, mode, reason                                            | 保留 retry token 或重新入队次数                                |
| `ascend_store_save_jobs_total`            | Counter   | mode, outcome                                                    | 只有协议能表达最终成功/失败后再增加；不能用当前 completed event 冒充 published |

`save_attempts_total` 可以先在现有协议上落地；`save_jobs_total` 需要把“工作结束”和“最终发布结果”分离后再实现。

### 9.4 P0/P1：积压、禁用状态和正确性风险

| 建议指标                                              | 类型        | 标签                      | 定义                                                                                                                                                  |
| ------------------------------------------------- | --------- | ----------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| `ascend_store_inflight_save_events`               | Gauge     | mode                    | scheduler `sending_events` 当前长度                                                                                                                     |
| `ascend_store_inflight_save_blocks`               | Gauge     | mode                    | 当前所有 SAVE event 持有的 block reference 数：event 内去重、跨 event 按引用累计，即 `sum(len(v) for v in sending_blocks.values())`；仅覆盖 tracker 实际 pin 的 boundary/SWA 源块 |
| `ascend_store_save_queue_depth`                   | Gauge     | mode                    | SAVE queue 当前未完成任务数                                                                                                                                 |
| `ascend_store_save_queue_oldest_age_seconds`      | Gauge     | mode                    | enqueue 单调时间戳到当前的最老任务年龄                                                                                                                             |
| `ascend_store_save_batch_wait_duration_seconds`   | Histogram | mode                    | `wait_for_previous_save` 的实际等待，替代仅 DEBUG 日志                                                                                                         |
| `ascend_store_receive_queue_depth`                | Gauge     | mode                    | 等待执行的 receive 工作数                                                                                                                                   |
| `ascend_store_save_disabled`                      | Gauge     | reason（固定枚举）            | 当前禁用状态；状态切换时清理旧 reason 序列                                                                                                                           |
| `ascend_store_save_disabled_transitions_total`    | Counter   | reason                  | enabled→disabled 的次数和原因                                                                                                                             |
| `ascend_store_transfer_thread_fatal_errors_total` | Counter   | thread=send/recv/lookup | 线程 fatal error，进程外仍需配合进程存活告警                                                                                                                        |

其中 `skipped_unsafe`、`save_disabled`、传输线程 fatal error 都是比“命中率下降”更直接的故障信号。

### 9.5 P1：初始化、注册与连接

| 建议指标                                                | 类型        | 标签                          | 定义                                         |
| --------------------------------------------------- | --------- | --------------------------- | ------------------------------------------ |
| `ascend_store_ready`                                | Gauge     | backend                     | 所有必需 worker/store/region 均就绪才为 1，聚合规则为 min |
| `ascend_store_initialization_total`                 | Counter   | backend, outcome, reason    | Store 初始化结果，含 lazy init                    |
| `ascend_store_initialization_duration_seconds`      | Histogram | backend, outcome            | 初始化耗时                                      |
| `ascend_store_register_requests_total`              | Counter   | backend, operation, outcome | register/unregister 调用结果                   |
| `ascend_store_registered_regions`                   | Gauge     | backend, memory\_location   | 当前已注册 region 数，本地资源口径                      |
| `ascend_store_registered_bytes`                     | Gauge     | backend, memory\_location   | 当前已注册字节数，本地资源口径                            |
| `ascend_store_register_duration_seconds`            | Histogram | backend, operation, outcome | 注册操作耗时                                     |
| `ascend_store_transfer_engine_initialization_total` | Counter   | engine, outcome, reason     | TE 初始化与复用失败原因                              |

MemCache 普通 device 注册应先检查返回码；否则 `outcome=success` 没有事实依据。

### 9.6 P1/P2：性能分解

建议增加或拆分：

- `load_block_zeroing_wait_duration_seconds`；
- `load_end_to_end_duration_seconds`；
- `lookup_scheduler_duration_seconds`；
- `save_queue_wait_duration_seconds`；
- `layerwise_dispatch_duration_seconds{mode,outcome}`；
- 纯原生 `io_duration_seconds`；
- attempted/succeeded bytes 与有效带宽；
- 按固定 `cache_group` 的 detail 诊断，仅在 group 数有界且确有排障需要时开启。

现有 `kvpool:layerwise_load_get_duration_ms` 应保留“包含依赖等待的 dispatch”定义，另起纯原生操作指标，不能改名后暗改口径。

***

## 10. 外部池存储监控怎么做才合理

### 10.1 数据源分工

**不要在 connector 内推测全局容量，也不要把每个 worker 看到的全局值重复求和。**

- MemCache：直接 scrape MetaService；
- Mooncake：直接 scrape Master 的 Prometheus endpoint；只有 `/metrics/summary` JSON/文本的字段，需要官方 exporter 或受控转换；
- vLLM：负责 local registered bytes、SAVE HBM pin、I/O 失败和业务命中；
- Prometheus recording rules / dashboard：负责跨后端统一展示。

### 10.2 建议统一后的逻辑视图

可通过 recording rule 或 dashboard 映射形成以下逻辑名称，不要求改动后端原生指标：

| 逻辑指标                                  | 标签                                      | 来源                             |
| ------------------------------------- | --------------------------------------- | ------------------------------ |
| `kvpool:storage_capacity_bytes`       | backend, cluster, pool, medium          | MetaService/Master             |
| `kvpool:storage_used_bytes`           | backend, cluster, pool, medium          | MetaService/Master             |
| `kvpool:storage_usage_ratio`          | 同上                                      | used / capacity                |
| `kvpool:storage_alloc_failures_total` | backend, cluster, pool, medium          | MetaService/Master             |
| `kvpool:storage_evictions_total`      | backend, cluster, pool, medium, outcome | MetaService/Master             |
| `kvpool:storage_fragmentation_bytes`  | backend, cluster, pool, medium          | MemCache，其他后端无数据时明确 N/A        |
| `kvpool:storage_objects`              | backend, cluster, pool, medium          | 后端 keys/objects，需版本契约          |
| `kvpool:storage_tier_hits_total`      | backend, cluster, pool, tier            | 后端原生介质命中，不等于 vLLM admitted hit |

`cluster/pool` 必须来自受控部署标签，不能从任意请求或 tenant 输入生成。

### 10.3 必须同时展示的容量关系

```text
storage_usage_ratio = used_bytes / capacity_bytes
storage_free_bytes = capacity_bytes - used_bytes
eviction_rate = rate(evictions_total)
alloc_failure_rate = rate(alloc_failures_total)
```

单看 usage 不够：

- usage 高但无 alloc failure、命中稳定，可能只是正常高利用；
- usage 不高但 fragmentation 高，也可能分配失败；
- usage 下降但 eviction 激增，可能是异常清池，不是“容量变健康”；
- alloc failure 与 PUT failure、后续 miss 应能在同一时间窗口关联。

### 10.4 存储验收

至少增加：

1. 启动后 capacity 等于配置/注册预期，且只采集一次全局值；
2. 写入已知数量和尺寸的 KV 后，used bytes 增长方向与合理范围正确；
3. 重复写相同 key 不错误放大占用；
4. reset/remove/evict 后占用和对象数符合后端语义；
5. 容量满时 alloc failure、PUT failure、save outcome 能对应；
6. DRAM/SSD 场景分别校验介质标签和 rewarm，不把 tier hit 当请求成功；
7. 后端升级时 scrape contract test 能发现指标改名、标签变化或单位变化。

***

## 11. 日志、Tracing 与指标如何配合

### 11.1 结构化日志事件

建议统一字段：

```text
event=kv_pool_lookup|kv_pool_load|kv_pool_save|kv_pool_register
request_id
save_event_id
backend
mode
operation
outcome
reason / error_code
attempt
key_count
raw_hit_tokens / admitted_tokens
requested_bytes / succeeded_bytes
duration_ms
model / pool_namespace
tp_rank / dp_rank / pp_rank
cache_group（必要时）
layer_id（detail）
```

约束：

- 每次失败只产生一个主错误事件，其他上下文用 debug 补充，避免多层重复刷错；
- Counter 不因日志限流而丢数；
- 默认不打印完整 key 和地址；需要时只输出受控 hash 前缀或开启 range debug；
- 同一 request ID 贯穿 lookup/load/save，SAVE event ID 贯穿 scheduler pin 与 worker ack；
- 多 group 失败日志必须包含 group 和 failed request，不只打印 flat block ID；
- lazy 未初始化、lookup 降级为 miss 至少产生 rate-limited WARNING + 永久 Counter，不能只留 DEBUG。

### 11.2 Tracing 的定位

若部署已有 tracing，可增加三个 span：

- `kv_pool.lookup`：scheduler candidate、raw hit、admitted、lookup outcome；
- `kv_pool.load`：queue wait、backend get/layer 子操作、terminal outcome；
- `kv_pool.save`：exists/alloc/copy/commit/finish、retry、final outcome。

建议错误全采样、正常请求低比例采样。Tracing 用于串链，不替代长期 Counter/Gauge，也不应把每个 layer 都变成默认 span。

***

## 12. Dashboard 与告警设计

### 12.1 四张核心视图

1. **业务总览**
   - 请求量、lookup hit/miss/error；
   - admitted token hit ratio；
   - receive success/failure；
   - SAVE published/already\_exists/failure；
   - TTFT/TPOT 与 pool 阶段耗时联动。
2. **I/O 与故障**
   - 按 backend/mode/operation 的 QPS、P50/P95/P99；
   - attempted/succeeded/failed keys 和 bytes；
   - error code/reason；
   - failed request/block、recovery outcome；
   - thread fatal、save disabled、store ready。
3. **容量与介质**
   - DRAM/SSD capacity、used、free、usage；
   - eviction、alloc failure、fragmentation、objects；
   - DRAM/SSD tier hit；
   - 容量变化与 PUT failure/miss 的时间对齐。
4. **积压与本地资源**
   - SAVE queue depth/oldest age；
   - inflight events/blocks；
   - receive queue；
   - registered regions/bytes；
   - HBM 本地 cache 使用和抢占指标联动。

每个告警必须链接到对应面板和 runbook，runbook 再指向具体后端/CANN 日志。

### 12.2 告警分层

| 告警                                                       | 建议级别            | 原因                               |
| -------------------------------------------------------- | --------------- | -------------------------------- |
| `load_recovery{outcome="skipped_unsafe"}` 增加             | Critical        | 明确存在继续产生错误输出的风险分支                |
| receive failure、save disabled、transfer thread fatal 持续增加 | Critical/High   | 直接影响读取恢复或后续写入                    |
| store not ready、lookup error ratio 高                     | High            | 查询面异常，不应表现成普通 miss               |
| alloc failure、PUT/save failure 持续增加                      | High            | 写入可靠性或容量异常                       |
| SAVE oldest age、inflight blocks 持续增长                     | High            | 可能持有 HBM、诱发抢占和 TPOT 问题           |
| storage usage 高 + eviction/alloc failure 同时出现            | High            | 比单一 usage 阈值更能证明容量风险             |
| storage usage 单阈值                                        | Warning         | 高利用不必然是故障                        |
| admitted token hit ratio 下降                              | Warning/Anomaly | 强依赖流量和 prompt 分布，不宜单独作为 Critical |
| 受控重复 prefix probe 应命中却 miss                              | High            | 有明确预期，比生产自然流量命中率更可靠              |
| GET/PUT P95 或端到端 receive P95 超 SLO                       | Warning/High    | 需按模型、块大小、介质和部署基线设置               |

### 12.3 不建议的告警方式

- `external hit == 0` 直接 Critical：自然流量可能本来就没有可复用前缀；
- `load_get_keys == 0` 直接故障：可能没有命中或没有流量；
- `finished_recving` 增加就当成功：finished 包含 failed；
- usage > 固定值就 Critical：必须结合 alloc/evict 和业务影响；
- 对每个 request/key 建 Prometheus 告警标签：高基数且不适合指标系统；
- 用 worker 进程退出后的自报指标作为唯一存活监控：必须由外部进程/Kubernetes 健康检查补充。

### 12.4 PromQL 示例（仅对建议新指标生效） 

以下不是当前部署可直接运行的现有查询：

```promql
# Lookup 错误率
sum(rate(ascend_store_lookup_requests_total{outcome="error"}[5m]))
/
sum(rate(ascend_store_lookup_requests_total[5m]))

# 正常 hit/miss 中的请求命中率，排除 error
sum(rate(ascend_store_lookup_requests_total{outcome="hit"}[5m]))
/
sum(rate(ascend_store_lookup_requests_total{outcome=~"hit|miss"}[5m]))

# 端到端读取失败率，前提是在 scheduler 单点计数
sum(rate(ascend_store_receive_requests_total{outcome="failure"}[5m]))
/
sum(rate(ascend_store_receive_requests_total{outcome=~"success|failure"}[5m]))

# SAVE 最老任务超过部署设定的排队预算
max(ascend_store_save_queue_oldest_age_seconds) > <queue_budget_seconds>

# 外部池占用
kvpool:storage_used_bytes / kvpool:storage_capacity_bytes

# 明确的不安全恢复风险，任何增量都应关注
increase(ascend_store_load_recovery_total{outcome="skipped_unsafe"}[5m]) > 0
```

***

## 13. 推荐代码落点

| 建设项                         | 推荐落点                                                                         | 原因                                            |
| --------------------------- | ---------------------------------------------------------------------------- | --------------------------------------------- |
| Lookup RPC outcome/duration | `lookup_key.py::LookupKeyClient.lookup`                                      | 能区分 timeout、ZMQ、remote error、decode error     |
| Lookup 逻辑结果                 | `pool_worker.lookup_scheduler`、`layerwise/pool_scheduler`、Shared lookup 统一出口 | 在异常降级前保留原因，覆盖不同 probe 方式                      |
| 原生 I/O 结果                   | MemCache/Mooncake/Yuanrong/MemFabric backend wrappers                        | 在 bool/int 归一化前保留 error code、key、bytes        |
| whole SAVE 业务结果             | `kv_transfer.py::_handle_stored_request/_handle_request`                     | 覆盖 exists 失败、未进入 PUT、malformed result 和 retry |
| layerwise SAVE/LOAD         | `layerwise/kv_transfer.py`、`planes/gva.py`、`planes/block_key.py`             | 覆盖 alloc/start/copy/commit/finish/revoke      |
| Shared/Pool PD              | `shared_io.py`、`shared_transfer.py`、`pd_pool/worker.py`                      | 消除绕开标准 GET/PUT 指标的盲区                          |
| receive 请求结果                | 已跨 TP 聚合的 scheduler `update_connector_output`                                | 避免当前 worker hook 按 rank 放大                    |
| SAVE inflight               | `InFlightSaveBlockTracker.retain/complete` 的 scheduler 所有者                   | 单点 Gauge，避免 last-writer 聚合                    |
| SAVE wait/queue             | send queue enqueue/dequeue、`wait_for_previous_save`                          | 分离队列等待与原生传输                                   |
| 注册资源                        | 各 backend register/unregister、GlobalTE                                       | 记录本地 region/bytes 和操作结果                       |
| 外部容量                        | Prometheus scrape/exporter，而非各 connector worker                              | 保证全局单点、避免重复聚合                                 |

实施时建议新增一个小的内部结果记录层，只负责统一 operation/outcome/key/bytes/duration，不要把业务恢复逻辑重写进 metrics handler。指标记录失败不能影响 KV 传输本身。

***

## 14. 分阶段实施顺序

### 阶段 0：先消除误导

- 修正文档：说明 external hit 是 admitted token，不是读取成功；
- 修正文档：GET Histogram 不是 metadata lookup 的直接证据；
- 对两个 delayed-release Gauge：要么按真实语义接线，要么在接线前明确“当前无效”，不能继续作为健康依据；
- 给 lazy uninitialized、lookup error 降级增加可见状态；
- 给 `skipped_unsafe` 增加专用 Counter 和告警；
- 把核心可靠性指标放进标准 `/metrics`，不依赖可选 ms\_metrics。

### 阶段 1：打通 P0 业务结果链

- lookup hit/miss/error + duration；
- GET/PUT attempted/succeeded/failed + key/bytes/duration；
- receive 请求级 success/failure，scheduler 单点；
- SAVE attempt outcome + retry；
- layerwise/Shared/Pool PD 全操作覆盖；
- SAVE queue/inflight/disabled；
- 统一结构化错误日志。

完成后，才具备基本“发现故障并定界到阶段”的能力。

### 阶段 2：容量、dashboard、alert

- 后端容量指标自动 scrape 和版本契约；
- 统一容量/介质视图；
- 四张 dashboard；
- 告警与 runbook 关联；
- 受控 repeat-prefix 探针，区分自然流量低命中与真实异常。

### 阶段 3：性能与长期 SLO

- lookup、queue、zeroing、原生 I/O、端到端 receive 分阶段耗时；
- 按模型/介质/块大小建立性能基线；
- 错误预算和命中率异常检测；
- 可选 tracing 与故障采样。

***

## 15. 验收标准与故障注入矩阵

### 15.1 指标契约验收

| 场景                                    | 必须观察到的结果                                                            |
| ------------------------------------- | ------------------------------------------------------------------- |
| lookup 正常 miss                        | `outcome=miss` 增加，error 不增加                                         |
| lookup RPC timeout                    | `outcome=error`、RPC timeout 增加；即使业务降级，也不能只表现为 miss                  |
| lazy store 未初始化                       | store ready=0，lookup error/uninitialized 有记录                        |
| external hit 后 GET 部分失败               | admitted hit 可以增加，但 receive failure、failed key/request 必须增加，成功复用率下降 |
| GET 返回 None/长度不符/非零码                  | attempted、failed、duration outcome 正确，不能计 succeeded                  |
| PUT 返回 False/异常                       | save attempt failure 与 io failure 均正确，无双重计数                         |
| exists 失败导致未调用 PUT                    | SAVE failure 仍被记录，证明不是只靠 PUT hook                                   |
| GVA alloc/copy/write\_finish 失败       | 对应 operation 和 failure key/bytes 正确，后续阶段不伪报成功                       |
| block-key start/copy/commit/revoke 失败 | operation、error reason、retry/revoke 可关联                             |
| layerwise multi-group load failure    | failed request 与 skipped\_unsafe 增加，触发高危告警                          |
| SAVE 积压                               | queue depth、oldest age、inflight blocks 增长；恢复后回落                     |
| TP8 单请求完成                             | receive request 只增加 1；原生 worker 操作可按实际调用求和                          |
| worker 无流量                            | Counter 不增长，ready 不因此变 0，不误报“0 命中故障”                                |
| 进程重启                                  | Counter reset 可由 Prometheus 处理；ready/queue Gauge 重建正确               |

### 15.2 容量与告警验收

- 真实 scrape MemCache/Mooncake 当前部署版本，校验指标名、类型、单位和标签；
- 写已知数据验证 used/capacity，不只检查 capacity > 0；
- 容量满和驱逐场景同时观察后端 alloc/evict 与 vLLM SAVE/lookup；
- 用 Prometheus rule test 验证告警分子分母、无流量、重启、部分实例缺失；
- 每条 Critical/High 告警执行一次故障注入，并确认 dashboard/runbook 能继续定位；
- 检查 series 数量和增长，确保 request/key/session 没进入标签。

### 15.3 性能验收

- 同一命中请求能分解 lookup、queue、zeroing、原生 GET、端到端 receive；
- 成功 P95 不被失败快速返回拉低；
- whole 与 layerwise 不混合为一个不可解释的样本；
- bytes 和时长可算出有效带宽，并与 `mfcli/urma_perftest/msprof` 的裸链路数据区分；
- 监控自身开销有基准，默认级别不输出 per-request/per-layer 高基数指标。

***

## 16. 最终建议：做到什么地步才算“比较好”

### 必须完成，不能只停在规划

1. **错误不再伪装成 miss。**
2. **命中率、读取成功率、写入成功率各自有明确口径。**
3. **receive 请求按 scheduler 单点统计，不被 TP 放大。**
4. **SAVE 不再只看 completed event，必须有发布结果和失败原因。**
5. **whole/layerwise/Shared/Pool PD 的观测覆盖有明确清单。**
6. **delayed-release/queue/inflight 是真实接线、能回落的 Gauge。**
7. **容量、占用、驱逐、分配失败自动采集，和 vLLM 指标同屏。**
8. **不安全恢复、读失败、写失败、Store 未就绪、SAVE 积压有告警。**
9. **结构化日志能按 request/event ID 串起 scheduler、worker、backend。**
10. **以上每一项都有故障注入或真实 `/metrics` 端到端验收。**

### 不必做的事情

- 不必把所有 DEBUG 字段变成 Prometheus 标签；
- 不必追求一个“池化总分”或貌似精确的覆盖率；
- 不必在 vLLM 内重建 Master/MetaService 的全局存储实现；
- 不必默认对每个 layer、key、request 全量 tracing；
- 不必用自然流量固定命中率作为所有环境的硬门禁；
- 不必一次完成所有性能细分，但 P0 正确性和可靠性不能延后到“以后优化”。

### 一句话目标状态

> **指标能发现异常并定界到 lookup/load/save/storage/resource，日志能定位到请求/rank/operation/error code，容量和命中率不再被误读，告警和故障注入证明这套观测始终有效。**

***

## 附录 A：核心代码证据索引

以下路径均相对于 `D:\vllm_work_space\project\code\vllm-ascend`。

| 编号  | 文件与行号                                                                                                         | 证明内容                                             |
| --- | ------------------------------------------------------------------------------------------------------------- | ------------------------------------------------ |
| E01 | `vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/metrics.py:17-33,36-75,78-142`                      | 四个标准指标、聚合和写入口                                    |
| E02 | `vllm_ascend/core/recompute_scheduler.py:660-709,943-958`                                                     | external query/hit 的 token 计算与准入记录时机             |
| E03 | `.../ascend_store/pool_scheduler.py:295-372`                                                                  | raw hit 与 need\_to\_allocate 的区别、请求命中日志          |
| E04 | `.../ascend_store/lookup_key.py:88-139,178-268`                                                               | RPC timeout、异常返回 0 hit、server RESP\_ERR          |
| E05 | `.../ascend_store/layerwise/pool_scheduler.py:480-554`                                                        | block-key hit 日志、异常按 miss                        |
| E06 | `.../backend/memcache_backend.py:501-647,649-737,739-795`                                                     | register、exists、GET/PUT 返回与错误日志                  |
| E07 | `.../backend/mooncake_backend.py:643-713,722-848,850-903`                                                     | register、exists、layerwise API、PUT/GET            |
| E08 | `.../ascend_store/pool_worker.py:961-1033,1796-1849`                                                          | stats draining、失败集合、SAVE wait、同步 GET 计时与失败       |
| E09 | `.../ascend_store/kv_transfer.py:860-913,1401-1519`                                                           | SAVE finally 完成协议、异步 GET、failed block            |
| E10 | `tests/ut/distributed/ascend_store/test_kv_transfer.py:1537-1622`                                             | PUT malformed/exists 失败仍完成 SAVE 的测试契约            |
| E11 | `tests/ut/distributed/ascend_store/test_pool_worker.py:2394-2442`                                             | 失败 GET 的 drain-once 和 load\_get\_keys 仍计数        |
| E12 | `vllm_ascend/observability/ms_metrics/config/kvpool_metrics.yaml:1-21`                                        | PUT/load error/layerwise hook 覆盖范围               |
| E13 | `vllm_ascend/observability/ms_metrics/handlers/kvpool.py:1-137`                                               | PUT 失败、load error、layerwise duration 精确定义        |
| E14 | `vllm_ascend/observability/ms_metrics/config/kv_transfer_metrics.yaml:1-58`                                   | AscendStore worker finished hook、无对应 failed hook |
| E15 | `vllm_ascend/observability/ms_metrics/handlers/kv_transfer.py:18-29,47-67`                                    | TP 放大和 waiting 覆盖边界                              |
| E16 | `.../ascend_store/in_flight_save_blocks.py:10-76`                                                             | SAVE event/block 的真实内部状态                         |
| E17 | `.../ascend_store/layerwise/kv_transfer.py:52-118,616-847`                                                    | range debug、copy/commit/write\_finish 失败路径       |
| E18 | `.../ascend_store/layerwise/planes/block_key.py:143-210`                                                      | batch\_put\_start 异常、revoke 与 save key 留空        |
| E19 | `.../ascend_store/ascend_store_connector.py:614-646,699-721`                                                  | receive results、多 group unsafe skip、Prom 注册      |
| E20 | `.../backend/mooncake_memfabric.py:31-114`                                                                    | register、put/get override、不确定 DMA 后退出            |
| E21 | `.../ascend_store/shared_transfer.py:646-699`、`vllm_ascend/distributed/kv_transfer/pd_pool/worker.py:156-204` | Shared/Pool PD 独立读写路径                            |
| E22 | `tests/ut/distributed/ascend_store/test_metrics.py:38-74`                                                     | delayed-release 只有手工造数单测                         |
| E23 | `tests/e2e/pull_request/kv_pool_watch.py:22-169`                                                              | Counter delta、命中率公式和精确 token 断言                  |
| E24 | `docs/source/developer_guide/performance_and_debug/kv_cache_pool_troubleshooting.md:143-217,427-519`          | 现有人工排障、容量指标与性能决策树                                |

## 附录 B：建议首先创建的工程任务

1. **P0-语义修复**：为 lookup 结果增加 outcome/reason，错误降级前先记录。
2. **P0-正确性指标**：增加 receive request outcome、load recovery outcome、SAVE attempt outcome。
3. **P0-I/O 统一埋点**：在 backend wrapper 记录 operation/key/bytes/duration/outcome，覆盖 layerwise。
4. **P0-积压接线**：从 scheduler tracker 和真实 queue 导出 Gauge，处理或废弃断链 delayed-release。
5. **P1-存储采集**：建立 MemCache/Mooncake scrape contract、统一容量视图和容量告警。
6. **P1-告警与 runbook**：先覆盖 unsafe recovery、read/write failure、not ready、SAVE backlog、alloc failure。
7. **P1-回归验收**：补齐故障注入、TP 不放大、真实 `/metrics`、容量占用和 Prometheus rule tests。
8. **P2-性能分解**：拆分 lookup/queue/zeroing/native IO/end-to-end，并接入 tracing。
