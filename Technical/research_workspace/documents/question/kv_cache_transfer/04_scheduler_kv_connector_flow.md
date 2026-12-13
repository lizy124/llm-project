# 04. Scheduler 如何接入 KV Connector？

源码位置：

- `vllm/v1/core/sched/scheduler.py`
- `vllm/v1/core/sched/output.py`
- `vllm/distributed/kv_transfer/kv_connector/factory.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/base.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/mooncake_store/scheduler.py`

本问题关注：Scheduler 侧 KV Connector 在 vLLM V1 中如何接入调度流程。重点回答：Scheduler 什么时候创建 connector，waiting 请求如何查询外部 KV 命中，外部命中如何和本地 prefix cache 命中合并，`allocate_slots()` 后为什么要调用 `update_state_after_alloc()`，`build_connector_meta()` 如何进入 `SchedulerOutput`，以及 Worker 回传的 KV transfer 完成 / 失败状态如何回到 Scheduler。

---

## 0. 梳理规划

本篇按“先定角色，再走 waiting 调度主线，再看 metadata 和回收”的方式梳理 Scheduler 侧 KV Connector。

要回答的问题分成 10 组：

```text
1. KV Connector 是什么层？Scheduler 侧和 Worker 侧为什么分开？
2. Scheduler 什么时候创建 KV Connector？
3. 新请求进入 Scheduler 时 connector 做什么？
4. waiting 请求如何查询本地 prefix cache 和外部 KV cache？
5. get_num_new_matched_tokens() 的返回值是什么意思？
6. external KV hit 如何影响 num_computed_tokens / num_new_tokens？
7. allocate_slots() 后 update_state_after_alloc() 为什么必要？
8. build_connector_meta() 如何写入 SchedulerOutput？
9. Worker 侧 finished_recving / finished_sending / failed_recving 如何回到 Scheduler？
10. 从 KVPool / MooncakeStore 视角看完整链路是什么？
```

阅读顺序建议：

```text
01_kv_cache_manager_role.md
  → 03_prefix_cache_lookup.md
  → 04_scheduler_kv_connector_flow.md
  → 05_external_kv_load_flow.md
  → 06_external_kv_save_flow.md
  → 07_worker_kv_connector_flow.md
  → 08_invalid_blocks_and_recompute.md
```

本篇重点讲 Scheduler 侧，不深入 Worker 侧如何真正 load / save KV；Worker 侧在 `07_worker_kv_connector_flow.md` 细讲。

---

## 1. 一句话回答

Scheduler 侧 KV Connector 负责把 **外部 KV Cache / KVPool 的命中、加载、保存意图** 转成 vLLM Scheduler 能理解的调度状态和 `SchedulerOutput.kv_connector_metadata`。

它负责：

```text
1. 在新请求进入 Scheduler 时记录 connector 侧状态；
2. 在 waiting 请求调度时查询外部 KV cache 命中多少 token；
3. 告诉 Scheduler 这些外部命中 token 是否需要异步加载；
4. 在 KVCacheManager 分配本地 block 后，记录 external KV 应该 load 到哪些 block；
5. 在 schedule() 末尾构造 KVConnectorMetadata，放入 SchedulerOutput；
6. 在请求结束时决定是否需要把本地 KV save 到外部 KV cache；
7. 在 update_from_output() 阶段接收 Worker 侧的 finished_recving / finished_sending / failed_recving / invalid_block_ids。
```

它不负责：

```text
1. 不负责本地 prefix cache 查询，这是 KVCacheManager 的事；
2. 不负责本地 block 分配，这是 KVCacheManager / BlockPool 的事；
3. 不负责真正 GPU KV tensor load / save，这是 Worker 侧 connector 的事；
4. 不负责 token budget、waiting / running 队列、preemption，这是 Scheduler 主逻辑的事；
5. 不负责构造 attention metadata / slot mapping，这是 ModelRunner 的事。
```

可以把它理解成：

```text
Scheduler 侧 connector = 外部 KV 系统在 Scheduler 调度阶段的代理。
```

---

## 2. 一句话总览链路

waiting 请求接入外部 KV 的主线是：

```text
waiting request
  → KVCacheManager.get_computed_blocks()
  → 得到本地 prefix cache hit
  → connector.get_num_new_matched_tokens(request, block_aligned_local_hit)
  → 得到 external hit tokens 和 load_kv_async
  → num_computed_tokens = local_hit + external_hit
  → num_new_tokens = request.num_tokens - num_computed_tokens
  → KVCacheManager.allocate_slots(... num_external_computed_tokens ...)
  → connector.update_state_after_alloc(request, blocks, external_hit)
  → connector.build_connector_meta(scheduler_output)
  → SchedulerOutput.kv_connector_metadata
  → Worker / ModelRunner 执行 KV load / save
  → ModelRunnerOutput.kv_connector_output
  → Scheduler.update_from_output()
```

---

## 3. KV Connector 为什么分 Scheduler 侧和 Worker 侧

`KVConnectorFactory.create_connector()` 的注释说明 v1 connector 明确分成两个角色：

```python
# Scheduler connector:
# - Co-locate with scheduler process
# - Should only be used inside the Scheduler class
# Worker connector:
# - Co-locate with worker process
# - Should only be used inside the forward context & attention layer
# We build separately to enforce strict separation
```

位置：`vllm/distributed/kv_transfer/kv_connector/factory.py` 中的 `KVConnectorFactory.create_connector()`。

角色枚举定义：

```python
class KVConnectorRole(enum.Enum):
    # Connector running in the scheduler process
    SCHEDULER = 0

    # Connector running in the worker process
    WORKER = 1
```

位置：`vllm/distributed/kv_transfer/kv_connector/v1/base.py` 中的 `KVConnectorRole`。

这说明：

```text
Scheduler 侧 connector：参与调度决策，构造 metadata。
Worker 侧 connector：消费 metadata，真正执行 KV load / save。
```

二者通过：

```text
KVConnectorMetadata
```

通信。

---

## 4. KVConnectorMetadata 是什么

抽象定义：

```python
class KVConnectorMetadata(ABC):
    """Abstract Metadata used to communicate
    Scheduler KVConnector -> Worker KVConnector.
    """
```

位置：`vllm/distributed/kv_transfer/kv_connector/v1/base.py` 中的 `KVConnectorMetadata`。

它的作用是：

```text
把 Scheduler 侧 connector 在本轮 schedule() 中整理出的 load / save / preemption / block mapping 信息，传给 Worker 侧 connector。
```

`SchedulerOutput` 中有字段：

```python
# KV Cache Connector metadata.
kv_connector_metadata: KVConnectorMetadata | None = None
```

位置：`vllm/v1/core/sched/output.py` 中的 `SchedulerOutput.kv_connector_metadata`。

所以：

```text
SchedulerOutput 不只告诉 Worker 跑哪些 token，也携带 KV transfer 本轮要做什么。
```

与 connector 一起进入 `SchedulerOutput` 的还有几个配套字段：

```python
# Whether any scheduled request consumes KV that the connector loads
# synchronously during this step (load_async=False).
has_sync_kv_loads: bool = False

# Whether async KV loads or sends are in flight, so workers should poll
# the connector for finished transfers between steps.
has_pending_kv_transfers: bool = False

# KV blocks the workers checksum this step, when KV checksums are enabled.
kv_checksum_scheduled: KVChecksumScheduled | None = None

# Block IDs freshly allocated from the pool during this scheduling step.
new_block_ids_to_zero: list[int] | None = None

# CoW copies to apply after zeroing new blocks and before forward.
kv_cache_block_copies: list[KVCacheBlockCopy] | None = None
```

位置：`vllm/v1/core/sched/output.py` 中 `SchedulerOutput` 的这些字段。

`has_sync_kv_loads` 与 `has_pending_kv_transfers` 的区别很重要：

```text
has_sync_kv_loads：本轮有请求依赖 connector 在本轮 forward 之前同步 load 完成的 KV，
                  Worker 必须在 forward 前启动 load。
has_pending_kv_transfers：还有异步 load / send 在飞，Worker 可以在 step 之间轮询完成状态。
```

---

## 5. Scheduler 初始化时创建 connector

`Scheduler.__init__()` 中：

```python
self.connector = None
self.connector_prefix_cache_stats: PrefixCacheStats | None = None
self.recompute_kv_load_failures = True
self.defer_block_free = False
self.defer_async_loads = False
self.requires_kv_delivery = False
kv_transfer_config = self.vllm_config.kv_transfer_config
if kv_transfer_config is not None:
    assert not self.is_encoder_decoder, (
        "Encoder-decoder models are not currently supported with KV connectors"
    )
    self.connector = KVConnectorFactory.create_connector(
        config=self.vllm_config,
        role=KVConnectorRole.SCHEDULER,
        kv_cache_config=self.kv_cache_config,
    )
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.__init__()`。

几个关键点：

```text
1. 只有配置了 kv_transfer_config 才创建 connector；
2. Scheduler 侧创建 role=KVConnectorRole.SCHEDULER 的 connector；
3. 当前 encoder-decoder 模型不支持 KV connector；
4. connector 使用 vllm_config 和 kv_cache_config 初始化；
5. connector_prefix_cache_stats 只在 collect_stats 打开时才创建。
```

---

## 6. create_connector 如何选具体实现

工厂入口：

```python
KVConnectorFactory.create_connector(
    config,
    role,
    kv_cache_config,
)
```

位置：`vllm/distributed/kv_transfer/kv_connector/factory.py` 中的 `KVConnectorFactory.create_connector()`。

它先拿到配置：

```python
kv_transfer_config = config.kv_transfer_config
if kv_transfer_config is None:
    raise ValueError("kv_transfer_config must be set to create a connector")
connector_cls = cls.get_connector_class(kv_transfer_config)
```

connector 名来自：

```python
connector_name = kv_transfer_config.kv_connector
```

位置：`vllm/distributed/kv_transfer/kv_connector/factory.py` 中的 `KVConnectorFactory.get_connector_class()`。

支持两类加载方式：

```text
1. kv_connector_module_path 指定外部模块路径（优先）；
2. 内置 registry 中注册的 connector 名称。
```

当使用外部模块路径时，工厂会检查 connector 构造函数是否接受 `kv_cache_config` 参数；只支持两参数签名的旧式外部 connector 会被拒绝。

内置注册包括：

```text
ExampleConnector
ExampleHiddenStatesConnector
LMCacheConnectorV1
LMCacheMPConnector
NixlConnector
NixlPullConnector
NixlPushConnector
MultiConnector
HiSparseConnector
MoRIIOConnector
OffloadingConnector
DecodeBenchConnector
PrefillBenchConnector
MooncakeConnector
MooncakeStoreConnector
UMBPStoreConnector
FlexKVConnectorV1
SimpleCPUOffloadConnector
HF3FSKVConnector
```

位置：`vllm/distributed/kv_transfer/kv_connector/factory.py` 末尾的 `KVConnectorFactory.register_connector(...)` 注册块。

其中 `NixlConnector` 会按 `kv_connector_extra_config` 里的 `transfer_mode`（默认 `pull`）被替换成 `NixlPullConnector` 或 `NixlPushConnector`。

因此：

```text
Scheduler 不关心具体是 Mooncake、NIXL、LMCache、Offloading 还是别的 connector；
它只依赖 KVConnectorBase_V1 的统一接口。
```

---

## 7. HMA 检查和 block_pool 绑定

`create_connector()` 还会检查 connector 是否支持 HMA：

```python
hma_enabled = not config.scheduler_config.disable_hybrid_kv_cache_manager
if hma_enabled and not cls.supports_hma_config(kv_transfer_config):
    raise ValueError(...)
```

位置：`vllm/distributed/kv_transfer/kv_connector/factory.py` 中的 `KVConnectorFactory.create_connector()`。

`supports_hma_config()` 对 `MultiConnector` 做了特殊处理：只有所有子 connector 都支持 HMA 时才算支持。

Scheduler 创建 `KVCacheManager` 后，会把它绑给 connector：

```python
# Bind after construction so connectors can access the cache manager.
if self.connector is not None:
    self.connector.bind_kv_cache_manager(self.kv_cache_manager)
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.__init__()`。

`bind_kv_cache_manager()` 默认真实动作是转调 `bind_gpu_block_pool()`：

```python
def bind_kv_cache_manager(self, kv_cache_manager: "KVCacheManager") -> None:
    """Bind the scheduler's cache manager after it has been constructed."""
    self._kv_cache_manager = kv_cache_manager
    self.bind_gpu_block_pool(kv_cache_manager.block_pool)

def bind_gpu_block_pool(self, gpu_block_pool: "BlockPool") -> None:
    """Bind the GPU block pool to the connector for per-GPU block status tracking.
    For example, inc/dec ref counts, or iterate over the prefix cache blocks.
    """
```

位置：`vllm/distributed/kv_transfer/kv_connector/v1/base.py` 中的 `bind_kv_cache_manager()` / `bind_gpu_block_pool()`。

这表示 connector 有时需要观察或维护本地 block 状态，例如：

```text
外部 offloading；
异步 save；
block ref count 保护；
prefix cache block 遍历；
invalid block evict。
```

例外：Offloading connector 覆写 `bind_kv_cache_manager()`，在绑定 block pool 之外还把 `KVCacheManager.get_block_ids` 传给它自己的 scheduler，用于 core block id 校验。

---

## 8. KV load failure policy 和 deferred free

Scheduler 初始化 connector 时还处理几个重要运行策略。

### 8.1 load failure policy

```python
kv_load_failure_policy = kv_transfer_config.kv_load_failure_policy
self.recompute_kv_load_failures = kv_load_failure_policy == "recompute"
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.__init__()`。

`KVTransferConfig.kv_load_failure_policy` 取值为 `"recompute"` 或 `"fail"`，默认是 `"fail"`：

```text
recompute：外部 KV load 失败时回退重算失败部分；
fail      ：直接以错误结束请求。
```

这会在 `08_invalid_blocks_and_recompute.md` 里细讲。

### 8.2 deferred free

```python
multiple_inflight_batches = self.vllm_config.max_concurrent_batches > 1
if multiple_inflight_batches and (
    kv_transfer_config.is_kv_consumer or self.connector.has_unordered_loads
):
    self.defer_block_free = True
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.__init__()`。

源码注释解释：

```text
With overlapping batches (async scheduling or PP), a step may still be writing a freed request's KV blocks.
A connector that receives KV can reallocate and fill those blocks via a load that isn't ordered against that write, so defer freeing them.
```

也就是说：

```text
如果有多个 in-flight batch，并且当前 connector 是 KV consumer 或存在无序 load，
block 不能随便立即复用，否则可能和异步 KV load / forward 写入产生竞态。
```

### 8.3 defer_async_loads

同一分支里还有：

```python
self.defer_async_loads = (
    self.defer_block_free
    and kv_cache_config.hisparse_host_num_blocks is not None
)
```

它只在 HiSparse 布局下为真：已释放的 page 在 pool 复用前仍会被读取，所以 load 到被复用的 page 也必须等在飞的 step 完成。为真时，async load 的 `update_state_after_alloc()` 会被推后到 fence step 完成，走 `deferred_loads` 路径（见第 17 节）。

### 8.4 requires_kv_delivery

```python
self.requires_kv_delivery = self.connector.requires_kv_delivery
```

`KVConnectorBase_V1.requires_kv_delivery` 表示被抢占请求在飞的输出必须被丢弃，因为 preemption 释放 block 会让该请求的 KV hand-off 失去有效 KV。

这会在 `09_deferred_free_and_async_safety.md` 里细讲。

---

## 9. 新请求进入 Scheduler 时通知 connector

新请求入口在 `Scheduler.add_request()`。

当 request id 不存在，是全新请求时：

```python
if request.resumable:
    request.streaming_queue = deque()
if self.connector is not None:
    # Before enqueueing: may_load_async can use what this records.
    self.connector.on_new_request(request)
self._enqueue_waiting_request(request)
self.requests[request.request_id] = request
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.add_request()`。

顺序值得注意：

```text
先 on_new_request()，再 _enqueue_waiting_request()。
因为入队时要用 connector.may_load_async(request) 判断该请求是否可能异步 load，
从而决定它进 waiting 还是 async_kv_waiting 队列。
```

抽象接口：

```python
def on_new_request(self, request: "Request") -> None:
    """Called by the scheduler when a new request is added.

    Connectors can override this to inspect the request and perform
    bookkeeping. The default implementation is a no-op.
    """
```

位置：`vllm/distributed/kv_transfer/kv_connector/v1/base.py` 中的 `KVConnectorBase_V1.on_new_request()`。

这一步的含义是：

```text
Scheduler 把请求放进 waiting 队列后，connector 可以提前读取 request 信息，初始化外部 KV lookup / save / load 所需状态。
```

不是所有 connector 都需要重写它；默认是 no-op。

几个实现的差异可以帮助理解它的边界：

```text
base KVConnectorBase_V1：
  默认 no-op，只定义 hook。

MultiConnector：
  遍历所有子 connector，逐个调用 c.on_new_request(request)。

NIXL scheduler：
  如果 request.kv_transfer_params 中有 do_remote_prefill，并且带有 remote_engine_id、remote_request_id、remote_host、remote_port、tp_size 等字段，
  就把该 remote request 记录到 heartbeat 跟踪表中。

MooncakeStore scheduler：
  若启用 async lookup，可在这一步用 start_lookup_prefetch() 提前发起查询，
  让请求排队期间就完成 lookup。

Offloading scheduler：
  根据 request 创建 req_context / offloading_context，包装成 RequestOffloadState，保存到 _req_status[request_id]。
```

所以 `on_new_request()` 的定位是：

```text
新请求注册 hook；
用于 connector 自己的 per-request bookkeeping；
不分配 KV block；
不执行 KV load / save；
不生成本轮 transfer metadata。
```

后续真正决定命中多少、load 到哪些 block、metadata 里带什么，仍然发生在：

```text
get_num_new_matched_tokens()
KVCacheManager.allocate_slots()
update_state_after_alloc()
build_connector_meta()
```

---

## 10. waiting 阶段：先查本地 prefix cache

KV Connector 的外部命中查询只发生在 waiting 请求的初始调度路径，准确地说是：

```text
request.num_computed_tokens == 0
```

的分支。`num_computed_tokens > 0` 的 waiting 请求（async KV load 完成后被 promote 回来的）走另一个分支，不再查 connector。

Scheduler 通过 `_get_local_prefix_cache_hit()` 查本地 prefix cache：

```python
def _get_local_prefix_cache_hit(
    self, request: Request, max_cache_hit_length: int | None = None
) -> tuple[KVCacheBlocks, int, int, bool]:
    connector = self.connector
    if connector is not None and connector.supports_divergent_local_hybrid_hits:
        return self.kv_cache_manager.get_computed_blocks_for_connector(
            request, max_cache_hit_length
        )

    blocks, num_local, shared_prefix_boundary = (
        self.kv_cache_manager.get_computed_blocks(request, max_cache_hit_length)
    )
    return blocks, num_local, shared_prefix_boundary, False
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler._get_local_prefix_cache_hit()`。

这一步得到：

```text
num_new_local_computed_tokens：vLLM 本地 prefix cache 已经命中的 token 数。
new_computed_blocks：本地 prefix cache 命中的 block。
request.shared_prefix_boundary：共享前缀边界（供 Mamba 检查点等使用）。
hit_diverged：各 KV group 的本地命中是否不一致。
```

之后才进入外部 KV Connector 查询。

为什么先查本地？

```text
因为本地 prefix cache 已经在 GPU block pool 里，通常比外部 KV load 更直接；
外部 connector 只需要返回“本地之外额外命中了多少 token”。
```

---

## 11. waiting 阶段：查询外部 KV cache

如果配置了 connector：

```python
# Present a block-aligned local hit to the connector so
# a strictly longer remote hit can supersede a local
# sub-block tail without racing its copy-on-write.
partial_tail = num_new_local_computed_tokens % self.block_size
block_aligned_local = (
    num_new_local_computed_tokens - partial_tail
)
ext_tokens, load_kv_async = (
    self.connector.get_num_new_matched_tokens(
        request, block_aligned_local
    )
)
if request.skip_reading_external_kv:
    ext_tokens, load_kv_async = 0, False

if ext_tokens is None:
    # The request cannot be scheduled because
    # the KVConnector couldn't determine
    # the number of matched tokens.
    skip_request(request_queue)
    continue
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.schedule()`。

抽象接口定义：

```python
def get_num_new_matched_tokens(
    self,
    request: "Request",
    num_computed_tokens: int,
) -> tuple[int | None, bool]:
```

位置：`vllm/distributed/kv_transfer/kv_connector/v1/base.py` 中的 `KVConnectorBase_V1.get_num_new_matched_tokens()`。

接口注释说明它返回：

```text
1. 外部 KV cache 中，超过 num_computed_tokens 之外还能加载的新 token 数；
2. 是否异步加载 external KV tokens。
```

这里有三个细节值得注意：

```text
1. 传给 connector 的 num_computed_tokens 是 block 对齐后的本地命中数，
   而不是带 sub-block tail 的精确命中数，目的是避免本地尾部 block 的 CoW 与远端 load 竞态；
2. request.skip_reading_external_kv 为真时（例如设置了 prefix_cache_hit_limit），
   Scheduler 直接忽略 connector 结果，只用本地前缀；
3. ext_tokens 为 None 时 Scheduler 用 skip_request() 把请求挪到 deferred_waiting，本轮跳过。
```

---

## 12. get_num_new_matched_tokens 的返回语义

返回类型：

```python
tuple[int | None, bool]
```

### 12.1 返回 `(0, False)`

表示：

```text
外部 KV cache 没有额外命中；
本轮正常走本地 prefill / decode；
```

接口约束明确要求：第一个值为 0 时，第二个值必须是 False。

### 12.2 返回 `(N, False)`，N > 0

表示：

```text
外部 KV cache 额外命中了 N 个 token；
这 N 个 token 可以作为外部已计算 tokens；
KV load 在本轮 forward 路径中同步完成（Worker 在 forward 前发起）；
Scheduler 不把请求放入 WAITING_FOR_REMOTE_KVS。
```

这类请求会正常进入 `running` 和 `scheduled_new_reqs`，同时 Scheduler 会把 `has_sync_kv_loads` 置为 True，让 Worker 知道本轮必须在 forward 前完成 load。

### 12.3 返回 `(N, True)`，N > 0

表示：

```text
外部 KV cache 额外命中了 N 个 token；
这些 KV 会在 scheduler step 之间异步加载；
本轮不做本地 forward；
请求进入 WAITING_FOR_REMOTE_KVS。
```

Scheduler 对这个分支有专门处理：

```python
if load_kv_async:
    # KVTransfer: loading remote KV, do not allocate for new work.
    assert num_external_computed_tokens > 0
    num_new_tokens = 0
```

### 12.4 返回 `(None, bool)`

接口注释说明：

```text
If None, it means that the connector needs more time to determine the number of matched tokens, and the scheduler should query for this request again later.
```

Scheduler 处理方式是 `skip_request(request_queue)`：请求被移出当前队列、记入 `deferred_waiting`，下一轮再问 connector。

也就是：

```text
本轮暂时跳过该请求，下一轮再问 connector。
```

---

## 13. external hit 如何和 local hit 合并

connector 返回后，Scheduler 先把 sub-block tail 的情况处理干净：

```python
if partial_tail and ext_tokens > partial_tail:
    # Remote strictly exceeds the full local hit: drop the
    # sub-block tail so no CoW is needed, and let the load
    # cover it.
    new_computed_blocks = (
        self.kv_cache_manager.truncate_computed_blocks(
            new_computed_blocks, block_aligned_local
        )
    )
    num_new_local_computed_tokens = block_aligned_local
    num_external_computed_tokens = ext_tokens
elif partial_tail:
    # Remote does not exceed the full local hit: keep the
    # local sub-block tail and load nothing external.
    num_external_computed_tokens = 0
    load_kv_async = False
else:
    num_external_computed_tokens = ext_tokens
```

然后合并：

```python
# Total computed tokens (local + external).
num_computed_tokens = (
    num_new_local_computed_tokens + num_external_computed_tokens
)
assert num_computed_tokens <= request.num_tokens
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.schedule()`。

含义是：

```text
Scheduler 把本地 prefix cache 命中和外部 KV cache 命中统一看作“本轮不需要本地 forward 的 token”。
```

例如：

```text
prompt = 10000 tokens
local prefix hit = 3000 tokens
external KV hit beyond local = 5000 tokens
num_computed_tokens = 3000 + 5000 = 8000
num_new_tokens = 10000 - 8000 = 2000
```

注意：

```text
external hit 不是总命中数，而是本地命中之外的新增命中数。
```

有些 connector 内部可能先查到“外部总命中到多少 token”，然后减掉传入的 `num_computed_tokens`，返回新增部分。

---

## 14. connector prefix cache stats

Scheduler 会记录 connector 查询统计：

```python
connector_prefix_cache_queries = (
    request.num_tokens - num_new_local_computed_tokens
)
connector_prefix_cache_hits = num_external_computed_tokens
```

分配成功后，如果启用了 stats 且这次确实查询了 connector：

```python
if (
    self.connector_prefix_cache_stats is not None
    and connector_prefix_cache_queries != 0
    and not defer_load
):
    preempted = request.num_preemptions > 0
    self.connector_prefix_cache_stats.record(
        num_tokens=connector_prefix_cache_queries,
        num_hits=connector_prefix_cache_hits,
        preempted=preempted,
        # The connector knows the tier only after the load
        # plan above exists.
        hits_by_source=(
            self.connector.get_external_cache_hit_sources(
                request, connector_prefix_cache_hits
            )
            if connector_prefix_cache_hits and not preempted
            else None
        ),
    )
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.schedule()`。

这说明 Scheduler 分开统计：

```text
本地 prefix cache hit；
外部 connector prefix cache hit。
```

`hits_by_source` 进一步按缓存层级（例如 CPU offload 层、远端存储层）拆分外部命中数，由 `KVConnectorBase_V1.get_external_cache_hit_sources()` 给出；默认实现把所有外部命中归到 connector 自己的一个 `CacheHitSource` 上。

---

## 15. load_kv_async=True 时为什么本轮 num_new_tokens=0

当 connector 返回 `load_kv_async=True`：

```python
if load_kv_async:
    # KVTransfer: loading remote KV, do not allocate for new work.
    assert num_external_computed_tokens > 0
    num_new_tokens = 0
```

意思是：

```text
本轮只是为外部 KV load 分配本地 block，并发起或安排 load；
不做本地模型 forward。
```

为什么？

因为：

```text
请求后续 token 依赖这些外部 KV；
如果 KV 还没 load 完，不能越过它继续 forward；
所以本轮先进入 WAITING_FOR_REMOTE_KVS，等 Worker 报告 finished_recving 后再恢复调度。
```

此时 `allocate_slots()` 仍会被调用，因为 external KV 需要本地 block 槽位；同时 async load 会关闭 speculative lookahead slots，避免本地和远端 block 数不匹配：

```python
limit_lookahead_tokens = load_kv_async and self.num_lookahead_tokens > 0
effective_lookahead_tokens = (
    0 if limit_lookahead_tokens else self.num_lookahead_tokens
)
```

另外还会把 connector 已经确定为“由 load 写入”的 group 传给 `allocate_slots()`：

```python
skip_zeroing_group_ids=(
    self.connector.get_loaded_kv_cache_group_ids(request)
    if load_kv_async and self.connector is not None
    else ()
),
```

含义是：

```text
这些 group 的 external block 会被异步 load 写入，
不能在同一时刻被清零流程覆盖。
```

---

## 16. async load 时 reserved_blocks 的作用

如果是 async load：

```python
reserved_blocks = 0
if load_kv_async:
    # An async load holds its blocks for the whole transfer with
    # no forward progress and isn't preemptible here. Admit it
    # only if it fits in (free - other in-flight reservations)
    # plus its own spec decode step blocks, to avoid deadlock and
    # predictable preemptions.
    reserved_blocks = (
        self._inflight_prefill_reserved_blocks()
        + self._spec_decode_step_blocks
    )
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.schedule()`。

`_inflight_prefill_reserved_blocks()` 的计算是：

```python
def _inflight_prefill_reserved_blocks(self) -> int:
    """Num blocks in-flight prefills still need to finish (their reservation)."""
    return self._parked_reserved_blocks + sum(
        self._request_remaining_blocks(req) for req in self._inflight_prefills
    )
```

也就是说，停泊中的 async load 用 `_reserve_parked()` 缓存下来的 reservation 计入，正在进行的 prefill chunk 则按需现算。

意思是：

```text
异步 load 会长期占住 block，但本轮不产生 forward 进展；
如果它把剩余 block 全占了，其他 in-flight prefill 可能无法完成；
所以调度 async load 时要为其他正在进行的 prefill 预留 blocks。
```

这也是 `KVCacheManager.allocate_slots()` 中 `reserved_blocks` 参数的来源，内部换算成：

```text
available_blocks = block_pool.get_num_free_blocks() - reserved_blocks
```

---

## 17. allocate_slots 后为什么必须 update_state_after_alloc

分配成功后：

```python
if self.connector is not None:
    if load_kv_async and self.kv_checksum is not None:
        self.kv_checksum.add_recv(
            request, num_computed_tokens, num_external_computed_tokens
        )
    defer_load = (
        load_kv_async
        and self.defer_async_loads
        and self.sched_step_seq > self.processed_step_seq
    )
    if defer_load:
        request.last_sched_seq = self.sched_step_seq
        self.deferred_loads[request_id] = (
            self.sched_step_seq,
            num_external_computed_tokens,
            connector_prefix_cache_queries,
            connector_prefix_cache_hits,
        )
    else:
        self.connector.update_state_after_alloc(
            request,
            self.kv_cache_manager.get_blocks(request_id),
            num_external_computed_tokens,
        )
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.schedule()`。

注意这里有两条路径：

```text
普通路径：分配完立刻 update_state_after_alloc()。
defer_load 路径：只在 HiSparse + defer_block_free 且还有在飞 step 时出现，
              把 (fence_seq, num_external_tokens, queries, hits) 记进 deferred_loads，
              等 _drain_deferred_loads() 在 processed_step_seq 追平 fence 后再调用
              update_state_after_alloc()，避免 load 写进仍可能在飞的 page。
```

抽象接口说明：

```python
def update_state_after_alloc(
    self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
):
    """
    Update KVConnector state after block allocation.
    ...
    """
```

位置：`vllm/distributed/kv_transfer/kv_connector/v1/base.py` 中的 `KVConnectorBase_V1.update_state_after_alloc()`。

它为什么必须在 `allocate_slots()` 后？

因为 `get_num_new_matched_tokens()` 只知道：

```text
外部 KV 命中了多少 token。
```

但不知道：

```text
这些外部 KV 应该 load 到本地哪些 block ids。
```

只有 `KVCacheManager.allocate_slots()` 成功后，才有完整本地 block 布局：

```text
local prefix blocks + external load blocks + new compute blocks + lookahead blocks
```

所以 connector 需要在这一步拿到：

```python
self.kv_cache_manager.get_blocks(request_id)
```

用来生成后续 Worker load / save metadata。

这里要注意一个边界：

```text
KVCacheManager 只是提供 get_blocks() / get_block_ids() 这类查询能力；
它不会直接把 block ids 发给 Worker，也不会直接发给 Worker-side connector。
```

实际传递分两条：

```text
给 Scheduler-side connector：
  Scheduler 在 allocate_slots() 成功后，直接调用
  connector.update_state_after_alloc(request, kv_cache_manager.get_blocks(request_id), external_tokens)。
  这里传的是 KVCacheBlocks，connector 可以从中拿 block ids。

给 Worker / Worker-side connector：
  Scheduler 把 block ids 写进 NewRequestData / CachedRequestData，放入 SchedulerOutput；
  同时 Scheduler-side connector.build_connector_meta() 把 load / save 计划写进 SchedulerOutput.kv_connector_metadata；
  Worker / ModelRunner 消费 SchedulerOutput 后，更新 InputBatch 的 block table，并让 Worker-side connector 消费 kv_connector_metadata。
```

所以更精确的表述是：

```text
KVCacheManager 提供本地 block / block_ids；
Scheduler 把它们交给 SchedulerOutput 和 Scheduler-side connector；
Worker 通过 SchedulerOutput 消费 block ids 和 kv_connector_metadata。
```

不是：

```text
KVCacheManager 直接发给 Worker / KV Connector。
```

---

## 18. update_state_after_alloc 可能被调用两次

抽象接口注释提到：

```text
If get_num_new_matched_tokens previously returned True for a request,
this function may be called twice for that same request - first when blocks
are allocated for the connector tokens to be asynchronously loaded into,
and second when any additional blocks are allocated, after the load/transfer
is complete.
```

对应场景：

```text
第一次：load_kv_async=True，本轮只为 external KV 分配 block，进入 WAITING_FOR_REMOTE_KVS。
第二次：KV load 完成后请求恢复调度，再为后续本地 forward token 分配 blocks。
```

因此 connector 侧必须能处理同一个 request 的多阶段状态。

接口还有一条明确约束，值得单独记住：

```text
Decide whether to load based on `num_external_tokens`, not on whether `blocks` is empty:
`blocks` may be non-empty even when `num_external_tokens == 0`
（例如 MultiConnector 中未被选中的子 connector 同样会收到请求的真实 blocks）。
```

---

## 19. waiting 请求调度成功后的状态分支

`update_state_after_alloc()` 后，Scheduler 处理请求状态。

### 19.1 load_kv_async=True

```python
if load_kv_async:
    # If loading async, allocate memory and put request
    # into the WAITING_FOR_REMOTE_KV state.
    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    self._kv_transfer_req_ids.add(request.request_id)
    num_async_kv_loads += 1
    # Set num_computed_tokens even though KVs are not yet loaded.
    # request.num_computed_tokens will not be used anywhere until
    # the request finished the KV transfer.
    request.num_computed_tokens = num_computed_tokens
    ...
    self._reserve_parked(request)
    self._set_kv_fetch_stage(request, KV_FETCH_IN_PROGRESS)
    skip_request(request_queue)
    continue
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.schedule()`。

含义：

```text
请求暂时不进入 running；
它持有为外部 KV load 分配好的 blocks；
状态变为 WAITING_FOR_REMOTE_KVS；
用 skip_request() 移出当前队列，并在本步末尾由 step_started_kv_loads 路径加回 kv_holding_waiting；
记录 request.num_computed_tokens；
_kv_transfer_req_ids 让它出现在 SchedulerOutput.has_pending_kv_transfers 里，
让 Worker 继续轮询 transfer 完成状态；
等待 Worker 侧 finished_recving 后再恢复。
```

### 19.2 load_kv_async=False

请求会正常进入 running，并进入 `scheduled_new_reqs`：

```python
request = request_queue.pop_request()
self.deferred_waiting.discard(request)
self.running.append(request)
if num_external_computed_tokens > 0:
    # load_kv_async is False here
    has_sync_kv_loads = True
...
scheduled_new_reqs.append(request)
...
request.status = RequestStatus.RUNNING
request.num_computed_tokens = num_computed_tokens
```

含义：

```text
本轮可以继续走模型 forward；
如果有 external KV 命中，对应 load 信息会通过 kv_connector_metadata 交给 Worker，
并把 has_sync_kv_loads 置位，要求 Worker 在 forward 前完成 load。
```

注意：被抢占后重新调度的请求也会走 `scheduled_new_reqs`，因为它被抢占时 blocks 已被释放、Worker 侧状态已丢弃。

---

## 20. build_connector_meta 何时调用

`SchedulerOutput` 先构造出来：

```python
scheduler_output = SchedulerOutput(
    ...
    new_block_ids_to_zero=self._get_new_block_ids_to_zero(),
    has_sync_kv_loads=has_sync_kv_loads,
    has_pending_kv_transfers=bool(self._kv_transfer_req_ids),
    kv_cache_block_copies=pending_kv_cache_block_copies,
    ...
)
```

然后：

```python
# NOTE(Kuntai): this function is designed for multiple purposes:
# 1. Plan the KV cache store
# 2. Wrap up all the KV cache load / save ops into an opaque object
# 3. Clear the internal states of the connector
if self.connector is not None:
    if self.kv_checksum is not None:
        self.kv_checksum.on_scheduled(scheduler_output, self.requests)
    meta = self._build_kv_connector_meta(self.connector, scheduler_output)
    scheduler_output.kv_connector_metadata = meta
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.schedule()`。

`_build_kv_connector_meta()` 很薄：

```python
def _build_kv_connector_meta(
    self, connector: KVConnectorBase_V1, scheduler_output: SchedulerOutput
) -> KVConnectorMetadata:
    return connector.build_connector_meta(scheduler_output)
```

源码注释说明这个函数有三个目的：

```text
1. Plan the KV cache store
2. Wrap up all the KV cache load / save ops into an opaque object
3. Clear the internal states of the connector
```

因此：

```text
build_connector_meta() 是 Scheduler 侧 connector 把本轮内部状态“打包成给 Worker 的 metadata”的收口点。
```

紧接着，两个只给 connector 自己用的字段会被清空，避免发给 Worker：

```python
# Connector-only block state must not be dispatched to workers.
scheduler_output.kv_connector_block_state = None
scheduler_output.kv_checksums_to_send = None
```

---

## 21. build_connector_meta 的约束

抽象接口说明：

```python
def build_connector_meta(
    self, scheduler_output: SchedulerOutput
) -> KVConnectorMetadata:
    """
    Build the connector metadata for this step.

    This function should NOT modify fields in the scheduler_output.
    Also, calling this function will reset the state of the connector.
    """
```

位置：`vllm/distributed/kv_transfer/kv_connector/v1/base.py` 中的 `KVConnectorBase_V1.build_connector_meta()`。

这有两个关键约束：

```text
1. 不应该修改 scheduler_output 的原有调度字段；
2. 调用后 connector 内部本轮临时状态会被清空或消费。
```

接口里还记录了一个例外：

```text
synchronous READ connectors 可以从 new_block_ids_to_zero 中移除它们本轮会完整覆盖的 attention blocks；
但它们必须在本轮使用这些 block 之前完成对应 load，否则要 fail 这个 step，
或者在下一步把这些 block 重新加进 new_block_ids_to_zero。
```

也就是说：

```text
connector 在前面 get_num_new_matched_tokens() / update_state_after_alloc() 积累状态；
build_connector_meta() 把这些状态打包出去，并准备进入下一轮。
```

---

## 22. MooncakeStoreScheduler 的具体例子

`MooncakeStoreScheduler` 是一个很贴近 KVPool / AscendStore 场景的 Scheduler 侧实现。

文件：`vllm/distributed/kv_transfer/kv_connector/v1/mooncake_store/scheduler.py`

### 22.1 查询外部 KV 命中

```python
lookup_result = self.client.lookup(
    request.request_id,
    request.num_tokens,
    request.block_hashes,
    non_block=self.lookup_async,
)
if lookup_result is None:
    # Lookup not ready yet; scheduler will retry on a later step.
    return None, False
num_external_hit_tokens = lookup_result.hit_length

if num_external_hit_tokens < num_computed_tokens:
    need_to_allocate = 0
else:
    need_to_allocate = num_external_hit_tokens - num_computed_tokens

if need_to_allocate <= 0:
    return 0, False
```

它会把 async lookup 尚未完成的状态转成 `(None, False)`，让 Scheduler 后续重试。

真正有新增命中时，会把本次查询计划记进 `load_specs`，并在返回前记录 `can_load=False`：

```python
self.load_specs[request.request_id] = LoadSpec(
    vllm_cached_tokens=num_computed_tokens,
    kvpool_cached_tokens=num_external_hit_tokens,
    can_load=False,
    tail_key_boundaries=lookup_result.tail_key_boundaries,
)

return need_to_allocate, self.load_async
```

`load_async` 来自 connector 的 extra config，默认 True。

### 22.2 分配后记录 block ids

```python
# The lookup is consumed; a reschedule (e.g. after a failed load) must
# not reuse its hit.
self.client.discard(request.request_id)
local_block_ids: tuple[list[int], ...] = ()
if num_external_tokens > 0:
    local_block_ids = blocks.get_block_ids(
        group_ids=self._store_group_ids,
    )

self._unfinished_requests[request.request_id] = (request, local_block_ids)
self._unfinished_request_ids.add(request.request_id)
```

如果 request 有 load spec 且 external tokens 与查询时的差值一致，就标记可以 load：

```python
self.load_specs[request.request_id].can_load = True
```

这说明 `update_state_after_alloc()` 的核心价值是：

```text
拿到本地 block ids，把“外部 KV 命中”转成“外部 KV 应该 load 到这些本地 block”。
```

### 22.3 构造 metadata

```python
meta = MooncakeStoreConnectorMetadata(
    self._unfinished_request_ids,
    preempted_ids,
)
```

`MooncakeStoreConnectorMetadata` 里保存本轮请求级 `ReqMeta`、未完成请求 id 和 preempted 请求 id：

```python
self.requests: list[ReqMeta] = []
self.unfinished_request_ids = unfinished_request_ids
self.preempted_req_ids = preempted_req_ids
```

位置：`vllm/distributed/kv_transfer/kv_connector/v1/mooncake_store/data.py` 中的 `MooncakeStoreConnectorMetadata`。

然后遍历 `scheduler_output.scheduled_new_reqs`，为每个新请求构造 `ReqMeta`：

```python
for request in scheduler_output.scheduled_new_reqs:
    load_spec = self.load_specs.pop(request.req_id, None)
    ...
    request_tracker = RequestTracker(...)
    self._request_trackers[request.req_id] = request_tracker

    req_meta = ReqMeta.from_request_tracker(
        request_tracker,
        ...
        load_spec=load_spec,
        skip_save=is_consumer,
        ...
    )
    if req_meta is not None:
        meta.add_request(req_meta)
```

随后处理 `scheduled_cached_reqs` 中的 decode / chunked 请求，把它们的新 block ids 和 token 累进 `RequestTracker`。

另外，async load 场景下请求不会进入 `scheduled_new_reqs`，但 `update_state_after_alloc()` 已把它放入 `_unfinished_requests` 并保留 `load_spec`；`build_connector_meta()` 末尾会专门处理这些“pending load specs not yet scheduled”的请求，把 load metadata 发给 Worker：

```python
request_ids = [req.req_id for req in scheduler_output.scheduled_new_reqs]
for request_id, (unfinished_req, block_ids) in self._unfinished_requests.items():
    if request_id not in request_ids and request_id not in cached_reqs.req_ids:
        load_spec = self.load_specs.pop(request_id, None)
        if load_spec is None or not load_spec.can_load:
            continue
        num_tokens_to_compute = load_spec.kvpool_cached_tokens
        request_tracker = RequestTracker(...)
        req_meta = ReqMeta.from_request_tracker(...)
```

也就是说：

```text
SchedulerOutput 提供本轮调度了哪些请求、调度了多少 token、block ids 是什么；
connector 自己之前记录 external hit / load specs，以及 async load 的未完成请求；
build_connector_meta() 把两边合并成 Worker 能执行的 metadata。
```

---

## 23. ExampleConnector 的简单例子

`ExampleConnector` 的 scheduler 侧实现也能说明接口语义。

### 23.1 get_num_new_matched_tokens

```python
num_tokens_to_check = num_cached_tokens(...)
...
return num_tokens_to_check - num_computed_tokens, False
```

这里同样做了：

```text
外部命中 token 数 - 本地已计算 token 数 = connector 返回的新增 external tokens。
```

### 23.2 update_state_after_alloc

```python
if num_external_tokens > 0:
    self._requests_need_load[request.request_id] = request
```

### 23.3 build_connector_meta

```python
if new_req.req_id in self._requests_need_load:
    meta.add_request(
        token_ids=token_ids,
        block_ids=new_req.block_ids[0],
        block_size=self._block_size,
        is_store=False,
        mm_hashes=mm_hashes,
    )
```

这里能看出 metadata 至少要告诉 Worker：

```text
token_ids；
block_ids；
block_size；
是 load 还是 store；
多模态 hash 等额外 key。
```

具体字段因 connector 实现不同而不同。

位置：以上三段都在 `vllm/distributed/kv_transfer/kv_connector/v1/example_connector.py` 中的 `ExampleConnector`。

---

## 24. request_finished：请求结束时 connector 如何接入

Scheduler 在 `_free_request()` 中会调用：

```python
connector_delay_free_blocks, kv_xfer_params = self._connector_finished(request)
```

`_connector_finished()` 中：

```python
if self.connector is None:
    return False, None

finished_partial_tails: list[tuple[int, int, int]] = []
kv_transfer_config = self.vllm_config.kv_transfer_config
if kv_transfer_config is not None and kv_transfer_config.is_kv_producer:
    finished_partial_tails = (
        self.kv_cache_manager.finalize_partial_tail_offloads(request)
    )

# Free any out-of-window prefix blocks before we hand the block table to
# the connector, on the processed-token basis (see `allocate_slots`).
self.kv_cache_manager.remove_skipped_blocks(
    request_id=request.request_id,
    processed_computed_tokens=max(
        0, request.num_computed_tokens - request.num_in_flight_tokens
    ),
    num_prompt_tokens=request.num_prompt_tokens,
)

block_ids = self.kv_cache_manager.get_block_ids_for_computed_tokens(
    request_id=request.request_id,
    num_computed_tokens=request.num_computed_tokens,
)
partial_tail_delay = False
if finished_partial_tails:
    partial_tail_delay = self.connector.register_finished_partial_tail(
        request,
        block_ids,
        finished_partial_tails,
    )
```

然后根据 connector 是否支持 HMA：

```python
if not isinstance(self.connector, SupportsHMA):
    assert len(self.kv_cache_config.kv_cache_groups) == 1
    delay_free, kv_xfer_params = self.connector.request_finished(
        request, block_ids[0]
    )
else:
    delay_free, kv_xfer_params = self.connector.request_finished_all_groups(
        request, block_ids
    )
if kv_xfer_params is not None and request.mrope_position_delta is not None:
    kv_xfer_params = {
        **kv_xfer_params,
        MROPE_POSITION_DELTA_KEY: request.mrope_position_delta,
    }
if self.kv_checksum is not None:
    self.kv_checksum.request_finished(request, kv_xfer_params)
return delay_free or partial_tail_delay, kv_xfer_params
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler._connector_finished()`。

含义是：

```text
请求结束后，Scheduler 先把 producer 侧尚未收尾的 partial-tail 源登记给 connector；
再按 processed-token basis 清理 out-of-window prefix blocks；
再按 request.num_computed_tokens 取仍属于已计算 token 的 block ids 交给 connector；
connector 决定是否需要把这些 KV 保存到外部 KV cache；
如果需要异步 save，可能要求延迟释放 blocks；
若请求带 M-RoPE delta，会一并塞进返回的 kv_transfer_params。
```

这个主题会在 `06_external_kv_save_flow.md` 中详细展开。

---

## 25. Worker 侧输出如何回到 Scheduler

Worker / ModelRunner 返回的 `ModelRunnerOutput` 中有：

```text
kv_connector_output
```

Scheduler 在 `update_from_output()` 阶段会处理 connector output。

相关方法：

```python
def _update_from_kv_xfer_finished(self, kv_connector_output: KVConnectorOutput):
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler._update_from_kv_xfer_finished()`。

如果 Scheduler 侧 connector 存在，会先让 connector 更新内部状态：

```python
if self.connector is not None:
    self.connector.update_connector_output(kv_connector_output)
```

抽象接口：

```python
def update_connector_output(self, connector_output: KVConnectorOutput):
    """
    Update KVConnector state from worker-side connectors output.
    """
```

位置：`vllm/distributed/kv_transfer/kv_connector/v1/base.py` 中的 `KVConnectorBase_V1.update_connector_output()`。

这一步让 Scheduler 侧 connector 有机会消费 Worker 侧 connector 输出的 metadata / stats / job 状态。

`KVConnectorOutput` 的关键字段（`vllm/v1/outputs.py`）：

```text
finished_sending          async save / send 完成的请求
finished_recving          async load 完成的请求（失败的也会出现在这里）
failed_recving            load 失败的请求（按 request 标识，兼容 block id 重叠的 hybrid 布局）
invalid_block_ids         load 失败的 block id（只适用于单 KV group 布局）
kv_connector_stats        worker 侧 connector 统计
kv_cache_events           connector 产生的 KV cache events
kv_connector_worker_meta  worker → scheduler 的附加 metadata
mrope_position_deltas     producer 侧新请求的 M-RoPE 位置增量
expected_finished_count   handshake 型 connector（如 NIXL）告知 aggregator 每个请求等待多少完成通知
kv_checksums              本步产生的 KV checksum 记录
```

---

## 26. finished_recving 如何让 WAITING_FOR_REMOTE_KVS 恢复

Worker 侧 connector output 中如果有：

```text
finished_recving
```

Scheduler 处理：

```python
for req_id in kv_connector_output.finished_recving or ():
    logger.debug("Finished recving KV transfer for request %s", req_id)
    assert req_id in self.requests
    self._kv_transfer_req_ids.discard(req_id)
    req = self.requests[req_id]
    if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
        self.finished_recving_kv_req_ids.add(req_id)
        self._set_kv_fetch_stage(req, KV_FETCH_COMPLETED_WAITING)
    else:
        assert RequestStatus.is_finished(req.status)
        self._aborted_kv_loads.discard(req_id)
        self._free_blocks(self.requests[req_id])
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler._update_from_kv_xfer_finished()`。

之后下一轮 schedule 遍历 waiting 队列时，`_handle_blocked_waiting_request()` 负责 promote：

```python
if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
    # Check whether async loading requests are finished.
    request_id = request.request_id
    if request_id not in self.finished_recving_kv_req_ids:
        logger.debug("%s is still in WAITING_FOR_REMOTE_KVS state.", request_id)
        return False
    # Promote request to waiting or preempted.
    self._update_waiting_for_remote_kv(request)
    self._reserve_parked(request)
    if request.num_preemptions:
        request.status = RequestStatus.PREEMPTED
    else:
        request.status = RequestStatus.WAITING
    self._refresh_queued_workload(request)
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler._handle_blocked_waiting_request()`。

`WAITING_FOR_REMOTE_KVS` 属于 blocked waiting status：

```python
return status in (
    RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR,
    RequestStatus.WAITING_FOR_REMOTE_KVS,
    RequestStatus.WAITING_FOR_STREAMING_REQ,
)
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler._is_blocked_waiting_status()`。

这就是异步外部 KV load 的闭环：

```text
schedule() 发起 async load
  → request.status = WAITING_FOR_REMOTE_KVS
  → Worker 完成 load
  → kv_connector_output.finished_recving
  → Scheduler 记录 finished_recving_kv_req_ids
  → 下一轮 promote 回 WAITING / PREEMPTED
  → 继续调度后续 token
```

---

## 27. _update_waiting_for_remote_kv 做什么

当异步 KV load 完成后：

```python
def _update_waiting_for_remote_kv(self, request: Request) -> None:
```

正常成功分支：

```python
# Now that the blocks are ready, actually cache them.
# This will cache the blocks iff caching is enabled.
self.kv_cache_manager.cache_blocks(request, request.num_computed_tokens)
```

之后再决定回退多少 token：

```python
num_replay_tokens = self._mark_prefix_replay(...)
if num_replay_tokens > 0:
    request.num_computed_tokens -= num_replay_tokens
elif request.num_computed_tokens == request.num_tokens:
    request.num_computed_tokens = request.num_tokens - 1
self.finished_recving_kv_req_ids.remove(request.request_id)
```

含义：

```text
1. 现在外部 KV 已经 load 到本地 blocks，可以把这些 blocks 作为已缓存 blocks；
2. 如果启用 SWA bounded replay（prefix_replay_tokens），要把命中尾部的一小段回退重算；
3. 如果 full prompt 都命中，仍要回退最后一个 token，保证后续调度会保留最后 token 的 forward 来产生 next-token logits。
```

如果 load 失败：

```python
load_failed = request.request_id in self.failed_recving_kv_req_ids
if load_failed:
    # Request had KV load failures; num_computed_tokens was already
    # updated in _update_requests_with_invalid_blocks
    if request.num_computed_tokens:
        # Cache any valid computed tokens.
        self.kv_cache_manager.cache_blocks(request, request.num_computed_tokens)
        ...
    else:
        # No valid computed tokens, release allocated blocks.
        self.kv_cache_manager.free(request)

    self.failed_recving_kv_req_ids.remove(request.request_id)
```

位置：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler._update_waiting_for_remote_kv()`。

这部分在 `08_invalid_blocks_and_recompute.md` 里细讲。

---

## 28. finished_sending 如何影响 block 释放

如果 Worker 侧 connector output 中有：

```text
finished_sending
```

Scheduler 处理：

```python
for req_id in kv_connector_output.finished_sending or ():
    logger.debug("Finished sending KV transfer for request %s", req_id)
    assert req_id in self.requests
    self._free_blocks(self.requests[req_id])
```

含义：

```text
请求结束时 connector 可能要求先不要释放 blocks，因为还要异步 save KV 到外部系统；
当 Worker 报告 finished_sending 后，Scheduler 才真正释放这些 blocks。
```

这和请求结束保存 KV 的链路对应，后续在 `06_external_kv_save_flow.md` 细讲。

---

## 29. invalid blocks 和 load failure policy

Worker 侧 connector 可能报告：

```text
invalid_block_ids     load 失败的本地 block id
failed_recving        load 失败的 request id
```

`update_from_output()` 开头按顺序处理：

```python
failed_kv_load_req_ids: set[str] = set()
if kv_connector_output and self.kv_checksum is not None:
    # Adds the loads that fail verification to failed_recving.
    self.kv_checksum.update_from_output(kv_connector_output)
if kv_connector_output and kv_connector_output.failed_recving:
    failed_kv_load_req_ids.update(
        self._handle_failed_recving(kv_connector_output.failed_recving)
    )
if kv_connector_output and kv_connector_output.invalid_block_ids:
    # These blocks contain externally computed tokens that failed to
    # load. Identify affected requests and adjust their computed token
    # count to trigger recomputation of the invalid blocks.
    failed_kv_load_req_ids.update(
        self._handle_invalid_blocks(
            kv_connector_output.invalid_block_ids,
            num_scheduled_tokens,
        )
    )
```

两条路径分工不同：

```text
failed_recving：按 request 报告失败，不依赖 block id 唯一性，适用于 hybrid / 多 pool 布局。
invalid_block_ids：按 block id 报告失败，只在单 KV group 布局下可用；
                   多 group 时 _handle_invalid_blocks() 会直接抛 RuntimeError，
                   要求 connector 改用 KVConnectorTransferResults.failed_recving 报告失败请求。
```

`_handle_failed_recving()` 的逻辑：

```python
for req_id in failed_req_ids:
    request = self.requests.get(req_id)
    if (
        request is not None
        and request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    ):
        affected_req_ids.add(req_id)
        if self.recompute_kv_load_failures:
            request.num_computed_tokens = 0
            self._refresh_queued_workload(request)
            self.failed_recving_kv_req_ids.add(req_id)
return set() if self.recompute_kv_load_failures else affected_req_ids
```

含义：

```text
recompute 策略：把 num_computed_tokens 归零，登记 failed_recving，等 finished_recving 后本地重算；
fail 策略：把这些 request 返回给 update_from_output 主循环，直接以错误结束。
```

`_handle_invalid_blocks()` 同时扫描两处：

```text
kv_holding_waiting 中 status == WAITING_FOR_REMOTE_KVS 的请求（async load，evict_blocks=False）
running 中的请求（sync load，evict_blocks=True）
```

并把受影响请求的 `num_computed_tokens` 回退到第一个失败 block 之前；recompute 策略下再把 async 失败请求记进 `failed_recving_kv_req_ids`：

```python
self.failed_recving_kv_req_ids |= async_failed_req_ids
# Return sync affected IDs to skip in update_from_output
return sync_failed_req_ids
```

这部分在 `08_invalid_blocks_and_recompute.md` 细讲。

---

## 30. Scheduler 侧 connector 的完整时序

把上面的关键点串起来：

```text
Scheduler.__init__()
  → KVConnectorFactory.create_connector(role=SCHEDULER)
  → 创建 KVCacheManager
  → connector.bind_kv_cache_manager(kv_cache_manager)（内部 bind_gpu_block_pool）

Scheduler.add_request()
  → connector.on_new_request(request)
  → _enqueue_waiting_request(request)
      → 可能进 kv_holding_waiting / async_kv_waiting / waiting

Scheduler.schedule() waiting 阶段
  → KVCacheManager.get_computed_blocks(request)
  → connector.get_num_new_matched_tokens(request, block_aligned_local_hit)
  → num_computed_tokens = local_hit + external_hit
  → 如果 load_kv_async: num_new_tokens = 0
  → KVCacheManager.allocate_slots(... external_hit ...)
  → connector.update_state_after_alloc(request, blocks, external_hit)
       （HiSparse + defer 场景先记 deferred_loads，稍后 drain）
  → 请求进入 running（同步命中，has_sync_kv_loads=True）
    或 WAITING_FOR_REMOTE_KVS（异步命中，has_pending_kv_transfers=True）

Scheduler.schedule() 构造输出
  → SchedulerOutput(...)
  → connector.build_connector_meta(scheduler_output)
  → scheduler_output.kv_connector_metadata = meta

Worker / ModelRunner
  → Worker 侧 connector 消费 metadata
  → 有 scheduled tokens 时在 forward 前后执行 KV load / save
  → 无 scheduled tokens 时走 no_forward，只处理 KV transfer
  → 返回 kv_connector_output

Scheduler.update_from_output()
  → kv_checksum.update_from_output(...)
  → failed_recving → _handle_failed_recving()
  → invalid_block_ids → _handle_invalid_blocks()
  → connector.update_connector_output(kv_connector_output)
  → finished_recving → 恢复 WAITING_FOR_REMOTE_KVS
  → finished_sending → 释放延迟释放的 blocks
  → 失败请求 → recompute 或 fail

Request finished
  → _connector_finished(request)
  → connector.request_finished(...) / request_finished_all_groups(...)
  → 可能触发外部 KV save
```

---

## 31. 一个完整例子：外部 KV 部分命中，同步路径

假设：

```text
prompt = 10000 tokens
本地 prefix cache hit = 3000 tokens
外部 KVPool hit beyond local = 5000 tokens
load_kv_async = False
```

调度过程：

```text
1. Scheduler 调 KVCacheManager.get_computed_blocks()
   → local_hit = 3000

2. Scheduler 调 connector.get_num_new_matched_tokens(request, 3000)
   → ext_tokens = 5000
   → load_kv_async = False

3. Scheduler 计算：
   num_computed_tokens = 3000 + 5000 = 8000
   num_new_tokens = 10000 - 8000 = 2000

4. Scheduler 调 KVCacheManager.allocate_slots()
   → 接入 local prefix blocks
   → 为 external 5000 tokens 分配本地 slots
   → 为 new 2000 tokens 分配本地 slots

5. Scheduler 调 connector.update_state_after_alloc()
   → connector 记录 external KV 要 load 到哪些 block ids

6. Scheduler 构造 SchedulerOutput
   → connector.build_connector_meta()
   → SchedulerOutput.kv_connector_metadata
   → has_sync_kv_loads = True

7. Worker 消费 metadata
   → forward 前 load external KV 到已分配的本地 slots
   → forward 剩余 2000 tokens
```

关键点：

```text
本轮 forward token 数是 2000；
但本地 block 布局覆盖 10000 tokens 对应的 KV 状态。
```

---

## 32. 一个完整例子：外部 KV 异步 load

假设：

```text
prompt = 10000 tokens
本地 prefix cache hit = 0
外部 KVPool hit = 8000 tokens
load_kv_async = True
```

调度过程：

```text
1. get_num_new_matched_tokens()
   → ext_tokens = 8000
   → load_kv_async = True

2. Scheduler 设置：
   num_new_tokens = 0

3. KVCacheManager.allocate_slots()
   → 为 external 8000 tokens 分配本地 block slots
   → delay_cache_blocks=True
   → skip_zeroing_group_ids=connector.get_loaded_kv_cache_group_ids(request)

4. connector.update_state_after_alloc()
   → 记录这些 block ids 用于 async load

5. request.status = WAITING_FOR_REMOTE_KVS
   → _kv_transfer_req_ids.add(request_id)
   → skip_request() 放回 deferred_waiting
   → 本轮不 forward

6. build_connector_meta()
   → SchedulerOutput 携带 async load metadata

7. Worker 侧 no_forward / connector 生命周期消费 metadata，启动 async load；后续返回 finished_recving

8. Scheduler 下一轮：
   _handle_blocked_waiting_request()
   → _update_waiting_for_remote_kv()
   → request.status = WAITING
   → 后续继续调度剩余 token
```

关键点：

```text
load_kv_async=True 时，本轮 token budget 不被本地 forward 消耗；
但 KV blocks 会被分配并占用，直到 load 完成或请求释放。
```

---

## 33. 和 KVCacheManager 的边界

`KVCacheManager` 负责：

```text
本地 prefix cache 查询；
本地 block 分配；
external tokens 对应的本地 slots 分配；
block ids / KVCacheBlocks 管理；
cache_blocks / free blocks；
new block ids 的清零 / CoW 记录。
```

Scheduler 侧 connector 负责：

```text
外部 KV 是否命中；
命中多少 token；
是否异步加载；
分配后把 request 和 block ids 记录为 load / save 计划；
build_connector_meta() 给 Worker。
```

边界一句话：

```text
KVCacheManager 管本地 blocks，KV Connector 管外部 KV 协议，Scheduler 把二者串起来。
```

---

## 34. 和 Worker / ModelRunner 的边界

Scheduler 侧 connector 不执行真正的 KV load / save。

它只输出：

```text
SchedulerOutput.kv_connector_metadata
SchedulerOutput.has_sync_kv_loads
SchedulerOutput.has_pending_kv_transfers
SchedulerOutput.kv_checksum_scheduled
SchedulerOutput.new_block_ids_to_zero
SchedulerOutput.kv_cache_block_copies
```

Worker / ModelRunner 侧做：

```text
handle_preemptions(metadata)
bind_connector_metadata(metadata)
start_load_kv(forward_context)
wait_for_layer_load(layer_name)
save_kv_layer(layer_name, kv_layer, attn_metadata)
wait_for_save()
get_transfer_results(finished_req_ids)
get_block_ids_with_load_errors()
build_connector_worker_meta()
clear_connector_metadata()
```

其中 `bind_connector_metadata()` / `clear_connector_metadata()` 是 Worker-side metadata 生命周期入口：前者在每次模型执行前设置 Scheduler 传来的 metadata，后者在模型执行后清空。

这些接口定义在 `KVConnectorBase_V1` 的 Worker-side methods 中，并由 ModelRunner 的 connector 封装在 forward 前后调用：

- 接口：`vllm/distributed/kv_transfer/kv_connector/v1/base.py`
- GPU runner 侧封装：`vllm/v1/worker/gpu/kv_connector.py` 中的 `ActiveKVConnector`
- 调用点：`vllm/v1/worker/gpu/model_runner.py` 中的 `execute_model()`

边界一句话：

```text
Scheduler 侧 connector 负责计划，Worker 侧 connector 负责执行。
```

---

## 35. 容易疑惑的点

### 35.1 connector.get_num_new_matched_tokens 返回的是总命中数吗？

不是。

```text
它应该返回“本地已经 computed 的 token 之外，外部还能新增命中的 token 数”。
```

如果外部系统查到总命中到 8000，本地已经命中 3000，那么返回应该是：

```text
5000
```

### 35.2 ext_tokens is None 是失败吗？

不一定。

```text
None 表示 connector 暂时无法确定命中数，Scheduler 会把请求放回 deferred_waiting，后续再查。
```

真正的 load 失败通常通过 Worker 侧 `failed_recving` / `invalid_block_ids` 回报。

### 35.3 load_kv_async=True 是否表示不分配 block？

不是。

```text
它表示本轮不做本地 forward；
但必须先分配本地 block slots，供外部 KV load 进来。
```

### 35.4 update_state_after_alloc 为什么不能在 allocate_slots 前调用？

因为 allocate 前还不知道本地 block ids。

```text
connector 需要 block ids 才能告诉 Worker：外部 KV 应该 load 到哪里。
```

### 35.5 build_connector_meta 会不会修改 SchedulerOutput？

按照接口约束，不应该修改已有字段。

```text
它只应该根据 scheduler_output 和 connector 内部状态构造 metadata，并清理 connector 本轮状态。
```

### 35.6 KV Connector 是否只用于 load？

不是。

```text
它也可以用于 save / offload / disaggregated prefill-decode / KVPool 存储 / invalid block 上报 / stats / KV checksum。
```

### 35.7 传给 connector 的本地命中为什么是 block 对齐的？

```text
因为本地命中可能停在一个 block 中间（partial tail）。
若远端命中严格超过本地，Scheduler 会丢掉这段 sub-block tail，交给远端 load 覆盖，
避免本地 tail block 的 copy-on-write 与远端写入竞争。
```

### 35.8 为什么 connector 还要有 has_pending_push_work()？

```text
Scheduler.has_requests() 会把它算作“还有活要干”。
否则所有 live request 都结束后 engine loop 就会静默，
Worker 没有机会再收到 metadata、继续推进 push 型 WRITE 或 offload flush。
```

---

## 36. 从“回答问题”的角度总结

如果问：

```text
Scheduler 如何接入 KV Connector？
```

可以回答：

```text
Scheduler 在初始化时根据 kv_transfer_config 创建 role=SCHEDULER 的 KV Connector，并在 KVCacheManager 创建后用 bind_kv_cache_manager() 把 cache manager / block pool 绑定给 connector。新请求进入 Scheduler 时，Scheduler 先调用 connector.on_new_request()，再按请求是否已持有 KV blocks、以及 connector.may_load_async() 的判定，决定把请求放进 waiting、kv_holding_waiting 还是 async_kv_waiting。waiting 请求调度时，Scheduler 先用 KVCacheManager 查询本地 prefix cache 命中，再把 block 对齐后的本地命中数传给 connector.get_num_new_matched_tokens()，查询外部 KV cache 在本地命中之外额外命中了多少 token。Scheduler 把本地命中和外部命中合并为 num_computed_tokens，之后调用 KVCacheManager.allocate_slots() 为本地 prefix、外部 KV 和本轮 forward token 分配 block。分配成功后，Scheduler 调用 connector.update_state_after_alloc()，让 connector 记录 external KV 应该 load 到哪些本地 block。最后 Scheduler 调用 connector.build_connector_meta()，把本轮 KV load / save 计划封装到 SchedulerOutput.kv_connector_metadata，交给 Worker 侧 connector 执行。
```

如果问：

```text
get_num_new_matched_tokens() 返回值怎么理解？
```

可以回答：

```text
它返回两个值：第一个是外部 KV cache 在本地已 computed token 之外额外可用的 token 数；如果是 None，表示 connector 暂时无法确定，Scheduler 本轮跳过该请求。第二个布尔值表示这些外部 KV 是否需要在 scheduler step 之间异步加载；如果为 True，Scheduler 本轮只分配本地 block 并把请求置为 WAITING_FOR_REMOTE_KVS，不做本地 forward；如果为 False 且数量大于 0，则本轮 forward 前由 Worker 同步 load，并把 has_sync_kv_loads 置位。
```

如果问：

```text
update_state_after_alloc() 为什么重要？
```

可以回答：

```text
因为 connector 查询命中时只知道外部 KV 命中了多少 token，但不知道这些 KV 应该 load 到本地哪些 block。只有 KVCacheManager.allocate_slots() 成功后，本地 block ids 才确定。update_state_after_alloc() 正是把 request、block ids 和 external token 数交给 connector，让它能在 build_connector_meta() 中生成 Worker 可执行的 KV load / save metadata。
```

---

## 37. 最关键流程图

```text
Scheduler.__init__()
  ├─ if kv_transfer_config:
  │    └─ KVConnectorFactory.create_connector(role=SCHEDULER)
  ├─ KVCacheManager(...)
  └─ connector.bind_kv_cache_manager(kv_cache_manager)

Scheduler.add_request(request)
  ├─ connector.on_new_request(request)
  ├─ _enqueue_waiting_request(request)
  │    ├─ 持有 KV blocks        → kv_holding_waiting
  │    ├─ 可能异步 load 且有限流 → async_kv_waiting
  │    └─ 其他                → waiting
  └─ requests[request_id] = request

Scheduler.schedule() waiting 阶段
  ├─ KVCacheManager.get_computed_blocks(request)
  │    └─ local_hit_tokens
  │
  ├─ connector.get_num_new_matched_tokens(request, block_aligned_local)
  │    ├─ ext_tokens = None
  │    │    └─ skip_request，下一轮再查
  │    ├─ ext_tokens = 0
  │    │    └─ 无外部命中
  │    └─ ext_tokens > 0
  │         └─ 有外部 KV 命中
  │
  ├─ num_computed_tokens = local_hit_tokens + ext_tokens
  │
  ├─ if load_kv_async:
  │    └─ num_new_tokens = 0
  │  else:
  │    └─ num_new_tokens = request.num_tokens - num_computed_tokens
  │
  ├─ KVCacheManager.allocate_slots(
  │      num_new_computed_tokens=local_hit_tokens,
  │      num_external_computed_tokens=ext_tokens,
  │      delay_cache_blocks=load_kv_async,
  │      skip_zeroing_group_ids=connector 报告的已加载 group,
  │      reserved_blocks=in-flight 预留（仅 async）,
  │  )
  │
  ├─ connector.update_state_after_alloc(request, blocks, ext_tokens)
  │
  ├─ if load_kv_async:
  │    └─ request.status = WAITING_FOR_REMOTE_KVS
  │  else:
  │    └─ request.status = RUNNING，has_sync_kv_loads = True
  │
  └─ SchedulerOutput(...)
       └─ connector.build_connector_meta()
            └─ scheduler_output.kv_connector_metadata

Worker / ModelRunner
  └─ consume kv_connector_metadata
       ├─ load external KV
       ├─ save local KV
       └─ return kv_connector_output

Scheduler.update_from_output()
  ├─ failed_recving / invalid_block_ids → recompute 或 fail
  ├─ connector.update_connector_output(kv_connector_output)
  ├─ finished_recving → promote WAITING_FOR_REMOTE_KVS later
  └─ finished_sending → free delayed blocks
```

---

## 38. 最关键对象关系

```text
KVTransferConfig
  控制是否启用 KV Connector、使用哪个 connector、失败策略、consumer / producer 角色、是否启用 KV checksum 等。

KVConnectorFactory
  根据 KVTransferConfig 创建具体 connector 实现。

KVConnectorRole.SCHEDULER
  Scheduler 进程内 connector，参与调度和 metadata 构造。

KVConnectorRole.WORKER
  Worker 进程内 connector，执行实际 KV load / save。

KVConnectorBase_V1
  Scheduler-side 和 Worker-side connector 的统一抽象接口。

KVConnectorMetadata
  Scheduler connector → Worker connector 的本轮 KV transfer 计划。

KVConnectorTransferResults
  Worker 侧一次快照里的 finished_sending / finished_recving / failed_recving / kv_checksums。

KVConnectorOutput
  Worker connector → Scheduler 的 KV transfer 完成 / 失败状态。

KVCacheManager
  本地 block 分配和 prefix cache 管理。

SchedulerOutput
  携带 num_scheduled_tokens、block ids、kv_connector_metadata、has_sync_kv_loads、has_pending_kv_transfers 等本轮执行计划。
```

---

## 39. 和后续专题的关系

本篇回答的是 Scheduler 侧 KV Connector 如何接入。

后续专题继续拆：

```text
05_external_kv_load_flow.md
  详细解释 load_kv_async、WAITING_FOR_REMOTE_KVS、finished_recving、恢复调度。

06_external_kv_save_flow.md
  详细解释 request_finished、request_finished_all_groups、finished_sending、延迟释放 blocks。

07_worker_kv_connector_flow.md
  详细解释 Worker / ModelRunner 如何消费 kv_connector_metadata 并执行 load / save。

08_invalid_blocks_and_recompute.md
  详细解释 invalid_block_ids、failed_recving、load failure policy、回退重算。

10_kvpool_end_to_end.md
  从 KVPool / MooncakeStore 视角串完整端到端链路。
```

最终最小心智模型：

```text
Scheduler 侧 KV Connector = 外部 KV 系统的调度代理：查命中、记录 block 分配结果、构造 metadata、接收 Worker 完成 / 失败状态；真正的本地 block 管理由 KVCacheManager 完成，真正的 KV 传输由 Worker 侧 connector 完成。
```
