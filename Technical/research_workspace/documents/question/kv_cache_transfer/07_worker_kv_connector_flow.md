# 07. Worker / ModelRunner 如何消费 KV Connector metadata？

源码位置：

- `vllm/distributed/kv_transfer/kv_transfer_state.py`
- `vllm/distributed/kv_transfer/kv_connector/factory.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/base.py`
- `vllm/distributed/kv_transfer/kv_connector/utils.py`
- `vllm/v1/core/sched/output.py`
- `vllm/v1/outputs.py`
- `vllm/v1/worker/gpu_worker.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/kv_connector.py`
- `vllm/v1/worker/cpu/model_runner.py`
- `vllm/v1/worker/cpu/kv_connector.py`
- `vllm/distributed/kv_transfer/kv_checksum/worker.py`
- `vllm/model_executor/layers/attention/kv_transfer_utils.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/example_connector.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/mooncake_store/connector.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/mooncake_store/worker.py`

本文承接 `04_scheduler_kv_connector_flow.md`：Scheduler 侧已经把外部 KV 的 load / save / preemption / block mapping 计划封装进 `SchedulerOutput.kv_connector_metadata`。本篇只看 Worker / ModelRunner 侧如何消费这个 metadata，如何把外部 KV 真正 load 到本地 paged KV cache，如何在 attention 层把本地 KV save 出去，以及如何把完成状态通过 `ModelRunnerOutput.kv_connector_output` 回传给 Scheduler。

---

## 0. 梳理规划

参考 `executor_worker_model_runner` 目录的写法，本篇按“先定 Worker 侧角色，再走 execute_model 主链路，再拆 load / save / output / 聚合”的顺序组织。

要回答的问题分成 12 组：

```text
1. Worker 侧 KV Connector 是哪一层？和 Scheduler 侧 connector 的边界是什么？
2. Worker 什么时候创建 role=WORKER 的 connector？
3. KV cache tensor 如何注册给 Worker connector？
4. SchedulerOutput.kv_connector_metadata 如何进入 GPUModelRunner.execute_model()？
5. ModelRunner 为什么把 KV 生命周期拆成 handle_preemptions() / pre_forward() / finish_forward() / post_forward() / finalize_step() / no_forward()？
6. start_load_kv()、wait_for_layer_load()、save_kv_layer()、wait_for_save() 的时序是什么？
7. 没有 scheduled tokens 时为什么仍然可能执行 KV connector？
8. KVConnectorOutput 里 finished_recving / finished_sending / failed_recving / invalid_block_ids / worker_meta 分别表示什么？
9. 多 worker 输出如何被 KVOutputAggregator 聚合？
10. ExampleConnector 如何展示最小 load / save 逻辑？
11. Mooncake / MooncakeStore 类 connector 在 Worker 侧多了哪些异步线程和外部存储细节？
12. Worker 侧输出如何闭环回 Scheduler？
```

阅读顺序建议：

```text
04_scheduler_kv_connector_flow.md
  → 05_external_kv_load_flow.md
  → 07_worker_kv_connector_flow.md
  → 06_external_kv_save_flow.md
  → 08_invalid_blocks_and_recompute.md
  → 09_deferred_free_and_async_safety.md
```

本篇重点讲 Worker / ModelRunner 侧，不重复展开 Scheduler 如何查询外部命中、如何分配 blocks；这些已经在 `04_scheduler_kv_connector_flow.md` 中梳理。

---

## 1. 一句话回答

Worker / ModelRunner 侧 KV Connector 负责把 `SchedulerOutput.kv_connector_metadata` 变成真实的 KV cache 数据搬运，并把搬运完成、失败、统计和 worker-side metadata 汇总成 `ModelRunnerOutput.kv_connector_output` 返回 Scheduler。

它负责：

```text
1. 在 worker 初始化阶段创建 role=WORKER 的 connector；
2. 在 KV cache 初始化完成后，把本地 paged KV cache tensor 注册给 connector；
3. 每轮 execute_model() 一开始处理 preemption / eviction 相关的异步保存保护；
4. 在模型 forward 前绑定 Scheduler 下发的 kv_connector_metadata，并按需启动 load；
5. 在每个 attention layer 执行前等待该层 KV load 完成；
6. 在每个 attention layer 执行后触发该层 KV save；
7. 在 forward 结束后（或采样 / drafter 结束后）等待必要的 save 完成；
8. 收集 finished_recving / finished_sending / failed_recving / invalid_block_ids / stats / events / worker_meta；
9. 清理本轮 metadata，避免污染下一轮执行。
```

它不负责：

```text
1. 不负责决定外部 KV 命中多少 token；
2. 不负责决定本轮是否 load_kv_async；
3. 不负责本地 block 分配；
4. 不负责 waiting / running / preempted 队列状态迁移；
5. 不负责 Scheduler 中的 recompute / fail 策略决策。
```

一句话记忆：

```text
Scheduler 侧 connector 负责“计划 KV transfer”，Worker 侧 connector 负责“执行 KV transfer”。
```

---

## 2. 一句话总览链路

Worker 侧最小主链路是：

```text
GPUWorker.initialize_from_config(kv_cache_config)
  → ensure_kv_transfer_initialized(vllm_config, kv_cache_config)
  → KVConnectorFactory.create_connector(role=WORKER)
  → GPUModelRunner.initialize_kv_cache(kv_cache_config)
  → get_kv_connector(vllm_config, kv_cache_config, kv_caches_dict, output_copy_stream)
  → ActiveKVConnector.__init__
      → register_kv_caches(kv_caches_dict)
      → set_host_xfer_buffer_ops(copy_kv_blocks)
      → create_kv_checksum_worker(...)

EngineCore.step()
  → Executor.execute_model(scheduler_output)
  → Worker.execute_model(scheduler_output)
  → GPUModelRunner.execute_model(scheduler_output)
  → kv_connector.handle_preemptions(scheduler_output)
  → finish_requests / free_states / add_requests / update_requests
  → prepare_inputs / prepare_attn / model_state.preprocess_state
  → kv_connector.pre_forward(scheduler_output, input_batch, attn_metadata=...)
      → bind_connector_metadata(kv_connector_metadata)
      → 仅在 has_sync_kv_loads 时 start_load_kv(...)
  → model forward
      → attention layer entry: wait_for_layer_load(layer_name)
      → attention layer exit: save_kv_layer(layer_name, kv_cache, attn_metadata)
  → kv_connector.finish_forward()
  → sample_tokens() / pool()
      → kv_connector.post_forward(finished_req_ids, defer_finalize=...)
          → 若 load 尚未启动则 start_load_kv(...)
          → wait_for_save()
          → get_transfer_results(finished_req_ids)
          → get_block_ids_with_load_errors()
          → build_connector_worker_meta() / get_kv_connector_stats() / get_kv_connector_kv_cache_events()
          → clear_connector_metadata()
      → 可选 kv_connector.finalize_step()
  → ModelRunnerOutput(kv_connector_output=...)
  → Scheduler.update_from_output()
```

如果把它压缩成一条链：

```text
kv_connector_metadata
  → Worker connector bind
  → pre_forward 中 start load（sync load 立即启动，async load 可延后到 post_forward）
  → attention layer 中 wait load / save layer
  → post_forward 中收集 output 并清理 metadata
  → kv_connector_output
```

---

## 3. Worker 侧 connector 是什么

`KVConnectorBase_V1` 在注释里把 Worker-side methods 单独列出来。

位置：`vllm/distributed/kv_transfer/kv_connector/v1/base.py` 的 `KVConnectorBase_V1`

Worker 侧核心 load / save 接口包括：

```text
bind_connector_metadata()
clear_connector_metadata()
has_connector_metadata()
register_kv_caches()
on_kv_cache_ready()
unregister_kv_caches()
restore_kv_caches()
set_host_xfer_buffer_ops()
finish_forward()
reset_capture_state()
handle_preemptions()
start_load_kv()
wait_for_layer_load()
save_kv_layer()
wait_for_save()
get_finished()
get_transfer_results()
get_block_ids_with_load_errors()
build_connector_worker_meta()
get_kv_connector_stats()
get_kv_connector_kv_cache_events()
get_handshake_metadata()
shutdown()
```

这些接口围绕一个核心事实展开：

```text
Worker connector 必须能访问本地 KV cache tensor，并且必须嵌入模型 forward / attention layer 的执行时序。
```

这也是为什么 Worker connector 不能只在 Executor 层做普通 RPC：

```text
1. load 的目标是每层 paged KV cache tensor；
2. save 的源也是每层 paged KV cache tensor；
3. async load 需要在 attention layer 使用该层 KV 前同步；
4. async save 需要在 KV block 被覆盖或释放前完成；
5. connector 需要 forward_context 里的 attention metadata、slot mapping、layer 信息。
```

`finish_forward()` 的语义是“模型不再读这一步的 KV”；`handle_preemptions()` 则明确要求“在 request state 更新覆盖这些 block 之前处理”，并说明 model runner 在包括 0-token step 在内的每一步都会调用它。

---

## 4. Worker connector 的创建时机

Worker 侧 connector 不是 Scheduler 创建的那个实例，而是在 Worker 进程内单独创建。

入口在 `GPUWorker.initialize_from_config()`：

```python
if self.cache_config.enable_extensible_kv_cache:
    ...
    # The connector is created in `extend_kv_cache`, once the
    # memory it registers is final.
    self._kv_cache_config = kv_cache_config
else:
    ensure_kv_transfer_initialized(self.vllm_config, kv_cache_config)
    if has_kv_transfer_group():
        mem_pool_context = get_kv_transfer_group().get_mem_pool_context()
        if mem_pool_context is not None:
            allocation_context = mem_pool_context
```

也就是说，默认路径在 `initialize_from_config()` 里初始化 connector；启用 extensible KV cache 时，connector 推迟到 `extend_kv_cache()`（`vllm/v1/worker/extensible_kv_cache.py` 的 `extend_kv_cache`）里创建，因为那时 connector 要注册的显存才最终确定。

`ensure_kv_transfer_initialized()` 的关键逻辑是：

```python
if _KV_CONNECTOR_AGENT is not None:
    return

kv_transfer_config = vllm_config.kv_transfer_config
if kv_transfer_config is not None and kv_transfer_config.is_kv_transfer_instance:
    _sync_engine_id_across_tp(vllm_config)
    _KV_CONNECTOR_AGENT = KVConnectorFactory.create_connector(
        config=vllm_config,
        role=KVConnectorRole.WORKER,
        kv_cache_config=kv_cache_config,
    )
```

位置：`vllm/distributed/kv_transfer/kv_transfer_state.py` 的 `ensure_kv_transfer_initialized`

几个关键点：

```text
1. 没有 kv_transfer_config 或 is_kv_transfer_instance 为 False 时不创建；
2. 创建的是 role=KVConnectorRole.WORKER；
3. 创建前会在 TP / PP 组内同步 engine_id；
4. connector 存在全局 _KV_CONNECTOR_AGENT 中，通过 get_kv_transfer_group() 获取；
5. is_v1_kv_transfer_group() 用于区分 V1 connector 与其他实现。
```

所以 Worker 侧 connector 的定位是：

```text
每个需要参与 KV transfer 的 Worker 进程内，都有一个本地 connector agent。
```

---

## 5. Worker connector 如何拿到本地 KV cache tensor

创建 connector 只拿到了配置和 `kv_cache_config`，还没有拿到真正的 GPU KV cache tensor。

GPU ModelRunner 在 `initialize_kv_cache()` 的末尾构造 `ActiveKVConnector` 时完成注册：

```python
if is_profiling:
    self.kv_connector = NO_OP_KV_CONNECTOR
else:
    self.kv_caches_by_layer = kv_caches_dict
    self.kv_connector = get_kv_connector(
        self.vllm_config,
        self.kv_cache_config,
        kv_caches_dict,
        self.output_copy_stream,
    )
```

位置：`vllm/v1/worker/gpu/model_runner.py` 的 `initialize_kv_cache`

`get_kv_connector()` 在没有 KV transfer group 时返回 `NO_OP_KV_CONNECTOR`，否则返回 `ActiveKVConnector`：

```text
位置：vllm/v1/worker/gpu/kv_connector.py 的 get_kv_connector
```

`ActiveKVConnector.__init__()` 里做三件事：

```python
self.kv_connector = get_kv_transfer_group()
self.kv_connector.register_kv_caches(kv_caches_dict)
self.kv_connector.set_host_xfer_buffer_ops(copy_kv_blocks)
self.kv_checksum_worker = create_kv_checksum_worker(
    vllm_config, kv_cache_config, kv_caches_dict
)
```

也就是说，当前 Worker 侧只注册 `layer_name -> kv_cache tensor` 这一种布局；connector 若需要特殊的 KV cache layout，要在创建时通过 `KVConnectorBase_V1.get_required_kvcache_layout()` 声明（例如 offloading connector、NIXL），由 `vllm/distributed/kv_transfer/kv_connector/utils.py` 在分配 KV cache 前解析。

CPU ModelRunner 侧有一个简化版实现：

```text
vllm/v1/worker/cpu/kv_connector.py 的 ActiveKVConnector
  → register_kv_caches(kv_caches_dict)
  → set_host_xfer_buffer_ops(copy_kv_blocks)
```

它没有 checksum worker、没有 polling、没有 `finalize_step()`，但 `pre_forward()` / `post_forward()` / `no_forward()` 的语义与 GPU 版本一致。

因此 Worker connector 执行 load / save 的前置条件是：

```text
connector 已经知道本地 KV cache tensor 的地址、形状和 layer 映射。
```

---

## 6. KVConnectorMetadata 在 Worker 侧如何进入 execute_model

`SchedulerOutput` 定义了：

```python
kv_connector_metadata: KVConnectorMetadata | None = None
```

位置：`vllm/v1/core/sched/output.py` 的 `SchedulerOutput`

同一处还有两个与 Worker 执行时序直接相关的字段：

```text
has_sync_kv_loads：本轮是否包含必须在 forward 前完成的同步 load；
has_pending_kv_transfers：本轮是否还有未完成的异步 transfer（Worker polling 据此决定是否需要轮询）。
```

Executor / Worker 只是把这个 `SchedulerOutput` 透传给 `GPUModelRunner.execute_model()`。

`execute_model()` 的第一件事就是处理 preemption / evicted blocks：

```python
# Drain transfers that still read pages this step may reuse.
self.kv_connector.handle_preemptions(scheduler_output)
```

位置：`vllm/v1/worker/gpu/model_runner.py` 的 `execute_model`

`ActiveKVConnector.handle_preemptions()` 直接转发给底层 connector：

```python
kv_connector_metadata = scheduler_output.kv_connector_metadata
assert kv_connector_metadata is not None
self.kv_connector.handle_preemptions(kv_connector_metadata)
```

位置：`vllm/v1/worker/gpu/kv_connector.py` 的 `ActiveKVConnector.handle_preemptions`

这一步还没有真正 load KV，而是先处理 preemption / evicted blocks。它必须发生在 request state 更新（`finish_requests` / `free_states` / `add_requests` / `update_requests`）之前，否则旧 block 可能已经被新请求复用。

为什么要在 forward 前先 `handle_preemptions()`？

```text
某些 connector 会异步保存被抢占或即将被覆盖的 blocks。
如果这些 blocks 在保存完成前被新请求复用，就可能把还没保存完的数据覆盖掉。
所以 Worker connector 要在本轮 request state 更新 / forward / load 之前先处理这些 preemption metadata。
```

抽象接口说明：

```python
def handle_preemptions(self, kv_connector_metadata: KVConnectorMetadata):
    """Handle preempted requests or evicted blocks BEFORE they are overwritten.

    The model runner calls this before updating request state, including
    steps with no scheduled tokens. Connectors with asynchronous saves must
    ensure their reads complete before page reuse.
    """
```

位置：`vllm/distributed/kv_transfer/kv_connector/v1/base.py` 的 `KVConnectorBase_V1.handle_preemptions`

---

## 7. execute_model 中 KV connector 的主插入点

`GPUModelRunner.execute_model()` 的主线仍然是执行层常规链路：

```text
kv_connector.handle_preemptions()
update_pp_decode_requests / finish_requests / free_states / add_requests / update_requests
gather_batch_req_state / dispatch_cg_and_sync_dp
prepare_inputs / prepare_attn / model_state.preprocess_state
kv_connector.pre_forward()
model forward
kv_connector.finish_forward()
→ sample_tokens() / pool()
```

KV connector 的 load 起点在模型 forward 之前，两个 cudagraph 分支都显式调用：

```python
if batch_desc.cg_mode == CUDAGraphMode.FULL:
    self.kv_connector.pre_forward(
        scheduler_output, input_batch, attn_metadata=attn_metadata
    )
    model_output = self.cudagraph_manager.run_fullgraph(batch_desc)
else:
    with set_forward_context(...):
        self.kv_connector.pre_forward(
            scheduler_output, input_batch, attn_metadata=attn_metadata
        )
        ...
        model_output = ...
self.kv_connector.finish_forward()
```

位置：`vllm/v1/worker/gpu/model_runner.py` 的 `execute_model`

这说明：

```text
KV connector 的 load / save 生命周期包住整个 model forward。
```

顺序很关键：

```text
1. FULL cudagraph 分支先 pre_forward() 再 replay；
2. 其他分支在 set_forward_context() 内 pre_forward()，这样 start_load_kv() 能拿到 forward context；
3. forward 结束统一 finish_forward()，通知 connector 模型不再读这一步的 KV。
```

---

## 8. pre_forward / post_forward / finalize_step 各做什么

KV 生命周期不再用 context manager 包住 forward，而是由 `ActiveKVConnector` 拆成显式钩子。

### 8.1 pre_forward：绑定 metadata、准备 load

```python
def pre_forward(self, scheduler_output, input_batch=None, attn_metadata=None) -> None:
    if self._disabled:
        return

    self._has_pending_transfers = scheduler_output.has_pending_kv_transfers
    self._model_thread = threading.get_ident()
    self._last_step_time = time.monotonic()
    kv_connector_metadata = scheduler_output.kv_connector_metadata
    assert kv_connector_metadata is not None
    self.kv_connector.bind_connector_metadata(kv_connector_metadata)
    self._pending_load_kwargs = self._build_load_kwargs(
        scheduler_output, input_batch, attn_metadata
    )
    if self.kv_checksum_worker is not None:
        self.kv_checksum_worker.bind(scheduler_output.kv_checksum_scheduled)

    self._has_sync_loads = scheduler_output.has_sync_kv_loads
    if self._has_sync_loads:
        # Leave the loads' failures to this step's post_forward().
        self._polls_paused = True
        # Sync loads need to run before this step's forward.
        self._start_load_kv()
    # Otherwise start the async load after forward to keep submission
    # off the critical path.
```

位置：`vllm/v1/worker/gpu/kv_connector.py` 的 `ActiveKVConnector.pre_forward`

`_build_load_kwargs()` 把本轮的批信息传给 connector：

```python
load_kwargs = dict(
    scheduler_output=scheduler_output,
    request_state_indices=input_batch.idx_mapping,
    request_ids=input_batch.req_ids,
    num_tokens=input_batch.num_tokens,
)
if attn_metadata is not None:
    load_kwargs["attn_metadata"] = attn_metadata
```

若 `input_batch is None`（本轮没有 forward），则返回空 kwargs。

`_start_load_kv()` 优先使用已有 forward context，否则临时构造一个：

```python
if is_forward_context_available():
    self.kv_connector.start_load_kv(get_forward_context(), **load_kwargs)
else:
    with set_forward_context(None, self.vllm_config):
        self.kv_connector.start_load_kv(get_forward_context(), **load_kwargs)
```

这里有一个重要设计：

```text
同步 load（SchedulerOutput.has_sync_kv_loads）必须在 forward 前完成，所以 pre_forward() 里立刻 start_load_kv()；
异步 load 可以推迟到 post_forward() 里再提交，避免 load 提交占住 forward 的关键路径。
```

### 8.2 post_forward：等待 save、收集 output、清理 metadata

```python
def post_forward(self, finished_req_ids, defer_finalize=False) -> KVConnectorOutput | None:
    if self._disabled:
        return None

    if self._pending_load_kwargs is not None:
        self._start_load_kv()

    self._polls_paused = False
    if self._poll_error is not None:
        error, self._poll_error = self._poll_error, None
        raise error
    if not defer_finalize:
        self.kv_connector.wait_for_save()
    transfer_results = self.kv_connector.get_transfer_results(finished_req_ids)
    output = self._build_transfer_output(transfer_results)
    output.kv_connector_worker_meta = self.kv_connector.build_connector_worker_meta()
    ...
    output.kv_connector_stats = self.kv_connector.get_kv_connector_stats()
    output.kv_cache_events = self.kv_connector.get_kv_connector_kv_cache_events()
    ...
    if not defer_finalize:
        self.kv_connector.clear_connector_metadata()
    return output
```

位置：`vllm/v1/worker/gpu/kv_connector.py` 的 `ActiveKVConnector.post_forward`

`_build_transfer_output()` 决定 `KVConnectorOutput` 的核心四个字段：

```python
return KVConnectorOutput(
    finished_sending=results.finished_sending or None,
    finished_recving=results.finished_recving or None,
    failed_recving=results.failed_recving,
    invalid_block_ids=self.kv_connector.get_block_ids_with_load_errors(),
)
```

也就是说，Worker 侧收集顺序是：先取 transfer results（完成 / 失败请求），再取 load 失败 block ids；Scheduler 侧消费顺序相反，会在 `update_from_output()` 早期先处理失败，最后再处理 finished KV transfer。

如果配置了 KV checksum，`post_forward()` 还会把本轮的 checksum 记录挂到 output 上：

```python
pending = self.kv_checksum_worker.post_forward(transfer_results, finished_req_ids)
if pending:
    self._kv_checksums = KVChecksumCopy(pending, current_stream(), self._output_copy_stream)
    output.kv_checksums = [self._kv_checksums.record]
```

### 8.3 finalize_step：spec decode 的延后收尾

```python
def finalize_step(self) -> None:
    if self._disabled:
        return
    self.kv_connector.wait_for_save()
    self.kv_connector.clear_connector_metadata()
```

位置：`vllm/v1/worker/gpu/kv_connector.py` 的 `ActiveKVConnector.finalize_step`

`sample_tokens()` 里的调用条件是“存在 speculator”：

```python
# Collect KV transfer results now; finalize saves after the drafter runs.
defer_kv_finalize = self.speculator is not None
model_runner_output.kv_connector_output = self.kv_connector.post_forward(
    finished_req_ids, defer_finalize=defer_kv_finalize
)
...
if defer_kv_finalize:
    self.kv_connector.finalize_step()
```

位置：`vllm/v1/worker/gpu/model_runner.py` 的 `sample_tokens`

原因是：

```text
target model forward 后，draft model 可能还需要保存自己的 KV cache。
所以 wait_for_save + clear_connector_metadata 不能太早执行。
需要注意：defer 的只是 wait_for_save() 和 clear_connector_metadata()；
finished_recving / finished_sending / failed_recving / invalid_block_ids / stats / events / worker_meta
仍然在 post_forward() 里收集。
```

另外，若 speculator 存在且 `kv_connector.requires_step_completion` 为真，`sample_tokens()` 会让 async output 等主流：

```text
AsyncOutput 的 D2H 拷贝在 drafter 的 KV 写入之前入队，
所以需要 async_output.wait_for_stream(self.main_stream) 才能保证输出与 drafter 写入的顺序。
```

`requires_step_completion` 由底层 connector 的两个属性决定：

```python
self.requires_step_completion = (
    self.kv_connector.requires_kv_delivery
    or self.kv_connector.has_unordered_loads
)
```

### 8.4 polling：在 step 之间提前拿到完成结果

当底层 connector 支持 `supports_transfer_polling`、没有 KV checksum worker、`pipeline_parallel_size == 1` 且不是 pooling runner 时，`ActiveKVConnector` 会开启 polling：

```text
poll()：在模型线程上按 _POLL_INTERVAL_S 间隔调用
        get_transfer_results(set()) + get_block_ids_with_load_errors()，
        把结果放进 _held_results 队列。
next_poll_time()：告诉 engine loop 下一次 poll 时间；
                 没有 pending transfer、被暂停、或空闲超过 _POLL_ACTIVE_WINDOW_S 时返回 None。
transfer_results_taker()：为某个 output 生成“取走 held results”的回调，
                          其 GPU 工作完成后再把结果并入该 output。
```

这样做的意义是：完成信号不必等到下一个 forward step 才上报，同时失败结果会和对应请求的完成信号绑定在一起，Scheduler 不会“先看到 load 完成、后知道 load 失败”。

---

## 9. bind_connector_metadata 的意义

`bind_connector_metadata()` 是 Worker 侧 connector 消费 Scheduler metadata 的入口。

位置：`vllm/distributed/kv_transfer/kv_connector/v1/base.py` 的 `KVConnectorBase_V1.bind_connector_metadata`

接口注释说明：

```text
Set the connector metadata from the scheduler.
This function should be called by the model runner every time
before the model execution. The metadata will be used for runtime
KV cache loading and saving.
```

它只是把 metadata 存到 connector 内部：

```python
self._connector_metadata = connector_metadata
```

真正的使用发生在 connector 实现内部，例如：

```text
start_load_kv() 读取 metadata 中的 load requests；
save_kv_layer() 读取 metadata 中的 store requests；
get_transfer_results() 根据 metadata / 内部 job 状态判断哪些 req 完成或失败；
build_connector_worker_meta() 把本轮 worker 内部状态打包回 Scheduler connector。
```

所以 metadata 的生命周期是：

```text
bind_connector_metadata()
  → start_load_kv() / wait_for_layer_load() / save_kv_layer() 使用
  → get_transfer_results() / build_connector_worker_meta() 生成 output
  → clear_connector_metadata()
```

`has_connector_metadata()` 用于让 attention hook 在没有 metadata 时跳过 KV 相关调用。

---

## 10. start_load_kv：forward 前启动 KV load

抽象接口：

```python
def start_load_kv(self, forward_context: ForwardContext, **kwargs: Any) -> None:
    """Start loading the KV cache from the connector to vLLM's paged
    KV buffer. Loads required by the current forward start before it;
    independent asynchronous loads may start after it is submitted.
    """
```

位置：`vllm/distributed/kv_transfer/kv_connector/v1/base.py` 的 `KVConnectorBase_V1.start_load_kv`

这一步的输入是 `ForwardContext` 加上 ModelRunner 传的 kwargs：

```text
forward_context：
  attention metadata、slot mapping、batch descriptor、静态 attention layers 等；

kwargs：
  scheduler_output；
  request_state_indices（input_batch.idx_mapping）；
  request_ids；
  num_tokens；
  attn_metadata（可选）。
```

Worker connector 可以选择：

```text
同步 load：start_load_kv() 直接把外部 KV 拷到本地 paged KV cache；
异步 load：start_load_kv() 发起后台任务，后续在 wait_for_layer_load(layer_name) 再按层同步；
无 load：如果 metadata 没有 load request，则直接返回。
```

注意：

```text
start_load_kv() 是按 step 调一次；wait_for_layer_load() 是按 attention layer 调多次。
```

---

## 11. attention layer hook：为什么 load / save 在层内触发

attention 层通过 `maybe_transfer_kv_layer` 装饰器接入 KV transfer。

位置：`vllm/model_executor/layers/attention/kv_transfer_utils.py` 的 `maybe_transfer_kv_layer`

装饰器逻辑是：

```python
if not has_kv_transfer_group() or not is_v1_kv_transfer_group():
    return func(*args, **kwargs)

layer_name = _resolve_layer_name(args[layer_name_index])
attn_metadata, _, kv_cache, _ = get_attention_context(layer_name)
connector = get_kv_transfer_group()
if attn_metadata is None or not connector.has_connector_metadata():
    return func(*args, **kwargs)

connector.wait_for_layer_load(layer_name)
result = func(*args, **kwargs)
connector.save_kv_layer(layer_name, kv_cache, attn_metadata)
return result
```

这说明 attention layer 的执行被包成：

```text
进入 attention layer 前：
  wait_for_layer_load(layer_name)

执行 attention：
  读取已有 KV，写入本轮新 KV

退出 attention layer 后：
  save_kv_layer(layer_name, kv_cache, attn_metadata)
```

为什么不是在 model forward 前一次性等完所有层 load？

```text
1. 异步 connector 可以边 forward 前面的计算，边加载后面的层；
2. layer-by-layer pipelining 可以降低等待时间；
3. 某些 connector 只需要保存或加载部分层；
4. attention metadata 和 layer_name 在 attention 层最明确。
```

---

## 12. wait_for_layer_load：保证该层 KV 已经可用

抽象接口：

```python
def wait_for_layer_load(self, layer_name: str) -> None:
    """Block until the KV for a specific layer is loaded into vLLM's
    paged buffer. This is called from within attention layer to ensure
    async copying from start_load_kv is complete.
    """
```

位置：`vllm/distributed/kv_transfer/kv_connector/v1/base.py` 的 `KVConnectorBase_V1.wait_for_layer_load`

语义是：

```text
在 attention 读取该层历史 KV 前，确保 external KV 已经写入本地 paged KV cache 对应 block / slot。
```

这一步对于 external KV load 非常关键：

```text
如果等待过早，会损失异步 overlap；
如果等待过晚，attention 会读到旧数据或未初始化数据；
所以最精确的位置就是 attention layer entry。
```

不少 connector（例如 MooncakeConnector）按请求粒度完成 load，因此 `wait_for_layer_load()` 是 no-op；这时同步点由 `start_load_kv()` / `wait_for_save()` 承担。

---

## 13. save_kv_layer：attention 后保存本层 KV

抽象接口：

```python
def save_kv_layer(
    self,
    layer_name: str,
    kv_layer: torch.Tensor,
    attn_metadata: AttentionMetadata,
    **kwargs,
) -> None:
    """Start saving a layer of KV cache from vLLM's paged buffer
    to the connector. This is called from within attention layer to
    enable async copying during execution.
    """
```

位置：`vllm/distributed/kv_transfer/kv_connector/v1/base.py` 的 `KVConnectorBase_V1.save_kv_layer`

输入里最重要的是：

```text
layer_name：当前 attention layer；
kv_layer：该层本地 paged KV cache tensor；
attn_metadata：包含 slot mapping / block table / query layout 等信息。
```

这一步可以用于：

```text
1. 请求结束后把完整 prompt / generated KV 保存到外部 KVPool；
2. preemption / eviction 前把即将被覆盖的 blocks offload；
3. P/D disaggregation 中 producer 把 KV 推给 consumer；
4. debugging connector 把 KV dump 到磁盘。
```

注意：

```text
save_kv_layer() 通常只是“启动保存”，不一定同步完成。
真正等待所有 save 完成的是 wait_for_save()。
```

---

## 14. wait_for_save：forward 结束时的保存栅栏

抽象接口：

```python
def wait_for_save(self):
    """Submit saves and perform required synchronization.

    Called once per step, including empty steps, after any target and draft
    forwards. Metadata remains bound during this call. Do nothing if there
    is no save work.

    Async saves must retain their source blocks until completion is reported
    to the scheduler. Otherwise, wait for saves to finish before returning.
    """
```

位置：`vllm/distributed/kv_transfer/kv_connector/v1/base.py` 的 `KVConnectorBase_V1.wait_for_save`

默认情况下，`ActiveKVConnector.post_forward()` 在 `defer_finalize=False` 时调用：

```python
if not defer_finalize:
    self.kv_connector.wait_for_save()
```

位置：`vllm/v1/worker/gpu/kv_connector.py` 的 `ActiveKVConnector.post_forward`

它的作用是：

```text
确保本轮由 save_kv_layer() 发起的必要保存已经完成，避免后续 batch 复用 / 覆盖 paged KV blocks 时破坏外部保存数据。
```

spec decode 下 finalization 会延后到 `finalize_step()`（见第 8.3 节）：

```text
post_forward(defer_finalize=True) 只收集 output，不做 wait_for_save / clear_connector_metadata；
等 drafter 跑完再调用 finalize_step()。
```

---

## 15. 没有 scheduled tokens 时为什么仍然要跑 connector

`GPUModelRunner.execute_model()` 中有两个“不跑模型”的分支：

```python
if scheduler_output.total_num_scheduled_tokens == 0:
    # No need to run the model.
    empty_output = self.kv_connector.no_forward(scheduler_output)
    output = self._merge_ec_connector_no_forward(scheduler_output, empty_output)
    return self.kv_connector.add_kv_checksums(output)

...

if batch_desc.num_tokens == 0:
    # All DP ranks have zero tokens to run.
    empty_output = self.kv_connector.no_forward(scheduler_output)
    output = self._merge_ec_connector_no_forward(scheduler_output, empty_output)
    return self.kv_connector.add_kv_checksums(output)
```

位置：`vllm/v1/worker/gpu/model_runner.py` 的 `execute_model`

`ActiveKVConnector.no_forward()` 的逻辑是：

```python
def no_forward(self, scheduler_output: SchedulerOutput) -> ModelRunnerOutput:
    if self._disabled:
        return EMPTY_MODEL_RUNNER_OUTPUT

    self.pre_forward(scheduler_output)
    self.finish_forward()
    finished_req_ids = scheduler_output.finished_req_ids
    kv_connector_output = self.post_forward(finished_req_ids)
    output = ModelRunnerOutput.with_kv_conn_output_only(kv_connector_output)
    if self._polls:
        if output is EMPTY_MODEL_RUNNER_OUTPUT:
            output = copy(output)
        self._take_transfer_results(output)
    return output
```

位置：`vllm/v1/worker/gpu/kv_connector.py` 的 `ActiveKVConnector.no_forward`

也就是说：

```text
no-forward step 仍然走 pre_forward → finish_forward → post_forward 全链路：
绑定 metadata、启动待发的 load、提交 save、收集 transfer results、清理 metadata。
```

这说明：

```text
即使本轮没有模型 forward，也可能需要推进 KV transfer 状态。
```

典型场景：

```text
1. 异步 KV load 正在后台进行，本轮只是轮询 finished_recving；
2. 异步 KV save 正在后台进行，本轮只是轮询 finished_sending；
3. connector 有 stats / events / worker_meta 需要回传；
4. Scheduler 需要一个 ModelRunnerOutput 来推进 WAITING_FOR_REMOTE_KVS 或 deferred free。
```

---

## 16. KVConnectorOutput 是什么

`KVConnectorOutput` 定义在 `vllm/v1/outputs.py`。

字段包括：

```text
finished_sending
finished_recving
kv_connector_stats
kv_cache_events
kv_connector_worker_meta
invalid_block_ids
failed_recving
mrope_position_deltas
expected_finished_count
kv_checksums
```

含义分别是：

```text
finished_sending：
  Worker 侧异步 save / send 已完成的 request ids。

finished_recving：
  Worker 侧异步 load / recv 已完成的 request ids。

kv_connector_stats：
  connector 自定义传输统计。

kv_cache_events：
  KV cache event，例如 block stored 等事件。

kv_connector_worker_meta：
  Worker connector 返回给 Scheduler connector 的自定义 metadata。

invalid_block_ids：
  外部 KV load 失败或不可用的本地 block ids，Scheduler 据此回退 num_computed_tokens 或让请求失败。

failed_recving：
  按请求身份记录的 receive 失败集合；与 invalid_block_ids 不同，它在
  hybrid / multi-pool 布局下也不会因 block id 重叠而歧义。

mrope_position_deltas：
  KV producer 为新请求算出的 M-RoPE position delta，Scheduler 会放进 kv_transfer_params，
  让没有多模态输入的 decode 实例也能正确摆位。

expected_finished_count：
  对 finished_sending / finished_recving 聚合计数的动态配置。

kv_checksums：
  KV checksum worker 为本轮 output 记录的校验信息，Scheduler 侧会据此校验 load 结果。
```

`ModelRunnerOutput` 中直接携带：

```python
kv_connector_output: KVConnectorOutput | None = None
```

所以 Worker connector 的所有状态回传都收敛到：

```text
ModelRunnerOutput.kv_connector_output
```

---

## 17. get_finished / get_transfer_results：finished_recving / finished_sending 从哪里来

基础接口仍然保留 `get_finished()`：

```python
def get_finished(
    self, finished_req_ids: set[str]
) -> tuple[set[str] | None, set[str] | None]:
    """Returns ids of requests that have finished asynchronous transfer,
    tuple of (sending/saving ids, recving/loading ids)."""
```

位置：`vllm/distributed/kv_transfer/kv_connector/v1/base.py` 的 `KVConnectorBase_V1.get_finished`

但 ModelRunner 现在调用的是封装后的 `get_transfer_results()`：

```python
def get_transfer_results(
    self, finished_req_ids: set[str]
) -> KVConnectorTransferResults:
    """Return completed sends, receives, and receive failures together."""
    finished_sending, finished_recving = self.get_finished(finished_req_ids)
    return KVConnectorTransferResults(
        finished_sending=set(finished_sending or ()),
        finished_recving=set(finished_recving or ()),
    )
```

默认实现只做包装；需要表达“按请求失败”的 connector（例如 NIXL）会重写它，把 `failed_recving` 一起返回。

它的输入是：

```text
scheduler_output.finished_req_ids
```

也就是 Scheduler 告诉 Worker：哪些请求在上一轮到这一轮之间已经结束。

Worker connector 可以据此：

```text
1. 检查这些 finished requests 的 async save 是否完成；
2. 检查此前 WAITING_FOR_REMOTE_KVS 的 async load 是否完成或失败；
3. 返回可以让 Scheduler 推进状态的 request ids。
```

`ActiveKVConnector.post_forward()` 会把结果写进 output：

```python
transfer_results = self.kv_connector.get_transfer_results(finished_req_ids)
output = self._build_transfer_output(transfer_results)
```

位置：`vllm/v1/worker/gpu/kv_connector.py` 的 `ActiveKVConnector.post_forward`

---

## 18. invalid_block_ids 如何产生

Worker connector 在 load 外部 KV 时可能发现：

```text
1. 外部 KV 被驱逐；
2. 外部读取失败；
3. 校验失败；
4. 部分 block load 失败；
5. 后端返回 key 不存在或数据不完整。
```

抽象接口：

```python
def get_block_ids_with_load_errors(self) -> set[int]:
    """Get the set of block IDs that failed to load."""
```

位置：`vllm/distributed/kv_transfer/kv_connector/v1/base.py` 的 `KVConnectorBase_V1.get_block_ids_with_load_errors`

接口注释强调：

```text
sync loading：失败应在发现失败的 forward pass 上报；
async loading：失败可在任意 forward pass 上报，但最晚不能晚于该 request 由
               get_transfer_results() 返回的同一 pass；即使失败，请求也必须上报为
               finished receiving。
```

这很重要：

```text
Scheduler 只有收到 invalid_block_ids（或 failed_recving），才能知道哪些 external-computed KV 不可信，
从而触发 recompute 或 fail。
```

需要注意一个限制：`invalid_block_ids` 是扁平的 block id 集合，只有“block id 在全局唯一”（单一 KV cache group）时才能反查到请求。多 KV cache group 时 Scheduler 会直接抛错，要求 connector 改用 `failed_recving` 上报失败请求。NIXL 在 `vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py` 里用 `_report_invalid_block_ids` 收口了这个条件：

```text
只有“不需要 HMA 且 kv_cache_groups 只有一个”时才额外上报 invalid block ids，
否则只通过 failed_recving 上报失败请求。
```

---

## 19. kv_connector_worker_meta 的作用

除了通用字段，connector 还可以返回自定义 worker metadata。

抽象定义：

```python
class KVConnectorWorkerMetadata(ABC):
    """Abstract Metadata used to communicate back
    Worker KVConnector -> Scheduler KVConnector.
    """
```

位置：`vllm/distributed/kv_transfer/kv_connector/v1/base.py` 的 `KVConnectorWorkerMetadata`

它要求实现：

```python
def aggregate(self, other: KVConnectorWorkerMetadata) -> KVConnectorWorkerMetadata
```

Worker 侧通过：

```python
output.kv_connector_worker_meta = self.kv_connector.build_connector_worker_meta()
```

位置：`vllm/v1/worker/gpu/kv_connector.py` 的 `ActiveKVConnector.post_forward`（CPU 版本在 `vllm/v1/worker/cpu/kv_connector.py` 的同名方法）

Scheduler 侧会先调用：

```python
self.connector.update_connector_output(kv_connector_output)
```

位置：`vllm/v1/core/sched/scheduler.py` 的 `Scheduler._update_from_kv_xfer_finished`

所以 `kv_connector_worker_meta` 的作用是：

```text
给具体 connector 一个扩展通道，用于传回通用 finished_sending / finished_recving / invalid_block_ids 无法表达的状态。
```

例如 offloading connector 可以把 completed jobs、flush fences、transfer stats 等信息放进去。

---

## 20. 多 worker 输出如何聚合

多进程 / 多 worker 后端会收到多个 `ModelRunnerOutput`。

KV connector output 的聚合工具是 `KVOutputAggregator`。

位置：`vllm/distributed/kv_transfer/kv_connector/utils.py` 的 `KVOutputAggregator`

它的职责是：

```text
把所有 worker 的 kv_connector_output 聚合成一个给 Scheduler 的 output。
```

初始化时会决定每个 request 需要多少个 worker 都报告完成：

```python
@classmethod
def from_connector(cls, connector, world_size):
    return cls(connector.get_finished_count() or world_size)
```

聚合 finished set 的逻辑是：

```text
每收到一个 worker 报告某 req_id finished，就把 remaining_count 减 1；
只有 remaining_count 变成 0，才把该 req_id 放入最终 finished_sending / finished_recving。
```

聚合内容包括：

```text
finished_sending / finished_recving：按 expected_finished_count 计数聚合；
kv_connector_stats：调用 stats.aggregate()；
kv_connector_worker_meta：调用 worker_meta.aggregate()；
kv_cache_events：合并 events；
kv_checksums：合并所有 worker 的 checksum 记录；
invalid_block_ids：取 union；
failed_recving：先暂存，只有当该请求也出现在 finished_recving 里才上报；
mrope_position_deltas：按 req_id 合并；
expected_finished_count：允许 worker 动态更新。
```

`failed_recving` 的暂存逻辑是：

```python
self._failed_recving_pending |= kv_output.failed_recving
...
failed_recving = self._failed_recving_pending & finished_recving
self._failed_recving_pending -= failed_recving
```

这样 Scheduler 永远在“请求已完成 recv”的同一份聚合输出里看到它的失败标记，不会出现完成先于失败的乱序。

最终输出仍然是一个 `KVConnectorOutput`。

关键点：

```text
Scheduler 看到的是聚合后的 connector output，而不是每个 worker 的原始 output。
```

---

## 21. ExampleConnector 的最小 Worker 侧例子

`ExampleConnector` 是最容易理解的最小实现：它把 KV cache 保存到磁盘，再从磁盘读回。

文件：`vllm/distributed/kv_transfer/kv_connector/v1/example_connector.py`

### 21.1 metadata 结构

`ExampleConnectorMetadata` 里保存 requests：

```python
@dataclass(slots=True)
class ReqMeta:
    # Key tokens: the cached prefix and the lookahead tokens after it
    token_ids: torch.Tensor
    # Slot mappings of the cached prefix
    slot_mapping: torch.Tensor
    # Is store or load
    is_store: bool
    mm_hashes: list[str]
```

`slot_mapping` 由 `ReqMeta.make_meta()` 通过 `block_ids` 和 `block_size` 展开：

```python
block_offsets = torch.arange(0, block_size)
slot_mapping = (
    block_offsets.reshape((1, block_size))
    + block_ids_tensor.reshape((num_blocks, 1)) * block_size
)
slot_mapping = slot_mapping.flatten()[:valid_num_tokens]
```

这说明 Worker connector 最终需要知道的不是抽象 token 命中，而是：

```text
要把哪些 token 对应的 KV 放进哪些物理 slot。
```

### 21.2 start_load_kv：从磁盘注入 KV

`start_load_kv()` 中先取 metadata：

```python
metadata = self._get_connector_metadata()
assert isinstance(metadata, ExampleConnectorMetadata)
```

然后遍历 metadata 中 `is_store=False` 的请求，按层把磁盘上的 KV 注入到对应 slot：

```text
for request in metadata.requests:
    if request.is_store:
        continue
    for layer_name in forward_context.no_compile_layers:
        ...
        inject_kv_into_layer(kv_cache_layer, kv_cache, request.slot_mapping, attn_metadata[layer_name])
```

它展示了 load 的本质：

```text
外部 KV 数据 → 根据 slot_mapping 写入本地 paged KV cache tensor。
```

### 21.3 save_kv_layer：从本地 KV cache 抽取并保存

`save_kv_layer()` 中遍历 `is_store=True` 的请求，用 `extract_kv_from_layer()` 按 slot 抽取本层 KV 后写盘：

```text
kv_cache = extract_kv_from_layer(kv_layer, request.slot_mapping)
tensors = {"kv_cache": kv_cache.detach().cpu()}
safetensors.torch.save_file(tensors, filename)
```

它展示了 save 的本质：

```text
本地 paged KV cache tensor → 根据 slot_mapping 抽取请求 KV → 写到外部存储。
```

### 21.4 ExampleConnector 的局限

ExampleConnector 是 debug 实现：

```text
1. 使用磁盘 safetensors；
2. load / save 基本同步；
3. 没有复杂异步线程；
4. 没有跨 worker handshake；
5. 主要用于说明接口语义。
```

真实 Mooncake / NIXL / LMCache / offloading connector 会把同样的接口映射到 RDMA、共享内存、磁盘 staging、后台线程、远端 KV server 等机制。

---

## 22. Mooncake 系 connector：直连 P/D 与共享 Store

vLLM 里 Mooncake 相关 connector 有两套，容易混淆：

```text
MooncakeConnector：
  路径：vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py
  定位：P/D 直连 KV 传输。Prefill 实例计算 KV，Decode 实例从远端 prefill 拉取 KV，或 Prefill 侧把 KV 推给 Decode 侧。

MooncakeStoreConnector：
  路径：vllm/distributed/kv_transfer/kv_connector/v1/mooncake_store/connector.py
  定位：使用 MooncakeDistributedStore 作为共享 KV pool。producer 和 consumer 分别向 store 写入 / 从 store 读取 KV，支持基于 hash key 的去重和复用。
```

二者都实现统一的 KVConnector 接口，但传输模型不同：

```text
MooncakeConnector：
  更像 P/D 两端直接协调传输；metadata 中记录 reqs_to_recv / reqs_to_send 和本地 block ids；
  Worker 侧注册 KV cache 地址后通过 Mooncake TransferEngine 直接传输。

MooncakeStoreConnector：
  更像外部 KVPool；Scheduler 侧按 block hash 查询 store 命中，
  Worker 侧通过 MooncakeDistributedStore 的 batch put/get 把 KV 写入或读出本地 paged KV cache。
```

MooncakeConnector 的 Scheduler 侧核心动作包括：

```text
get_num_new_matched_tokens()：
  D 侧看到 request.kv_transfer_params.do_remote_prefill 时，返回可从远端 prefill 获取的 prompt token 数，并标记 async load。

update_state_after_alloc()：
  D 侧在本地 block 分配完成后，把 request 和 local_block_ids 放进 recv 列表；
  P 侧 do_remote_decode 时，把 request 放进 send 列表。

build_connector_meta()：
  把 recv / send 计划打包成 MooncakeConnectorMetadata，交给 Worker。

request_finished()：
  P 侧请求结束时，如果需要把 KV 发给 D，可能返回 delay_free_blocks=True，等 finished_sending 后再释放 block。
```

MooncakeConnector 的 Worker 侧核心动作包括：

```text
register_kv_caches()：
  注册每层 KV cache tensor 的地址、block 长度、layer index 和 group index。

start_load_kv()：
  根据 MooncakeConnectorMetadata 启动 recv / send 相关传输。

get_finished() / get_transfer_results()：
  回报哪些 request 的 sending / recving 已经完成。
```

需要注意：`MooncakeConnector.wait_for_layer_load()` 是 no-op，因为它的 KV load 以请求为粒度完成；`save_kv_layer()` 与 `wait_for_save()` 会转发给内部 worker，而 worker 只在 `_layerwise` 模式下才真正按层保存，否则直接返回。

---

## 23. MooncakeStore / KVPool 类 Worker connector 的定位

`MooncakeStoreConnector` 更接近 KVPool 场景。

public connector wrapper 在：`vllm/distributed/kv_transfer/kv_connector/v1/mooncake_store/connector.py`

Worker component 在：`vllm/distributed/kv_transfer/kv_connector/v1/mooncake_store/worker.py`

它包含：

```text
store worker；
transfer threads；
lookup server；
MooncakeDistributedStore integration；
ExternalCachedBlockPool；
ChunkedTokenDatabase；
ReqMeta / PoolKey / KeyMetadata；
RDMA / disk staging 相关配置。
```

和 ExampleConnector 相比，MooncakeStore Worker 侧更复杂，是因为它要处理：

```text
1. 外部 KVPool 的 key / metadata / block chunk 映射；
2. RDMA 或 standalone-store / embedded-store 的传输拓扑；
3. 发送线程和接收线程；
4. 外部缓存 block pool；
5. 磁盘 offload staging buffer；
6. 多 rank / TP / DP / PP 下的地址和 engine id 协调；
7. 异步 load / save 完成状态；
8. load 失败或 external block 不可用时的 invalid block 上报。
```

但无论内部多复杂，对 ModelRunner 暴露的仍然是同一组接口：

```text
bind_connector_metadata()
start_load_kv()
wait_for_layer_load()
save_kv_layer()
wait_for_save()
get_finished() / get_transfer_results()
get_block_ids_with_load_errors()
build_connector_worker_meta()
clear_connector_metadata()
```

需要注意：`wait_for_layer_load()` 与 `save_kv_layer()` 是 no-op（没有 layerwise 支持），而 `start_load_kv()` 和 `wait_for_save()` 会转发给 `MooncakeStoreWorker`：

```text
start_load_kv()：把可 load 的请求放进 store_service.load_queue，由 recv 线程执行；
wait_for_save()：为可 save 的请求记录 CUDA event 后交给 kv_send_thread；
get_finished()：汇总 recv 线程完成集合（store 完成通过 worker_meta 回传）。
```

这就是 vLLM KV Connector 抽象的核心价值：

```text
ModelRunner 不需要知道外部 KVPool 的具体协议，只需要在正确的 forward / attention 时序调用统一接口。
```

---

### 23.1 外部 KV 数据加载的物理路径：直写 GPU 还是经过 host buffer？

Scheduler 侧的 `allocate_slots()` 为 `ext_comp` 区间从 `BlockPool` 分配了空 block，Worker connector 需要把外部 KV 数据写入这些 block 对应的 GPU 显存。不同 connector 的物理路径不同：

#### NIXL 两种模式

`use_host_buffer` 标志决定走哪条路径（`vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py`）：

```python
self.use_host_buffer = False
# ...
self.use_host_buffer = self.kv_buffer_device == "cpu"
```

**模式一：`use_host_buffer = False`（默认）— GPU 直连**

直接注册 GPU KV cache tensor 为 RDMA buffer，走 NVLink/IB 直连 GPU→GPU。

**模式二：`use_host_buffer = True` — 经过 host buffer**

先申请 CPU DRAM 上的 host buffer，数据到达后通过 `sync_recved_kv_to_device()` 做 `h2d` copy（`NixlBaseWorker.sync_recved_kv_to_device`）：

```python
# copy recved kv from host buffer to device
self.copy_blocks(
    self.host_xfer_buffers,   # 源：host buffer (CPU DRAM)
    self.device_kv_caches,    # 目标：device (GPU HBM)
    ...
    "h2d",                    # host-to-device copy
)
```

#### MooncakeStoreConnector — Store DRAM → GPU 直写

Store 池的存储介质是 CPU DRAM，但 load 时通过 RDMA 直接写入 GPU 显存地址，不经过中间 host buffer。

load 路径：`MooncakeStoreWorker.start_load_kv()` 把请求放入 `MooncakeStoreService.load_queue`，recv 线程取到后调用 `MooncakeStoreService.get()`：

```python
results = self.store.batch_get_into_multi_buffers(keys, addrs, sizes)
```

`addrs` 由 `MooncakeStoreWorker` 通过 `store_layout.prepare_values(...)` 基于 KV cache tensor 的 `data_ptr()` 计算，因此 RDMA 目标是 GPU 显存地址，没有额外的 `h2d` copy。

#### CPU Offloading — 显式 GPU ↔ CPU copy

`vllm/v1/kv_offload/cpu/worker.py` 里由 `SingleDirectionOffloadingHandler` 处理单一方向传输：

```python
def __init__(self, cpu_tensors, blocks_per_chunk, layer_refs_per_group,
             device_to_cpu: bool, canonical_layout=False, *, engine):
    """device_to_cpu: if True, transfer from device to CPU; otherwise CPU to device."""
```

即 load / store 各有一个方向，显式做 GPU ↔ CPU 之间的 copy。

#### 对比总结

| Connector | 路径 | 经过 host buffer？ |
|---|---|---|
| **NIXL (默认)** | GPU HBM ↔ GPU HBM (NVLink/IB) | 否 |
| **NIXL (host 模式)** | GPU HBM → host buffer → 远端 | 是，有 h2d copy |
| **Mooncake Store** | Store CPU DRAM → RDMA → GPU HBM 直写 | 否（RDMA 直写 GPU 地址） |
| **CPU Offloading** | GPU HBM ↔ CPU DRAM（`device_to_cpu` 决定方向） | 是 |

---

## 24. load 路径完整时序

以外部 KV 命中并需要 Worker load 为例，完整时序是：

```text
Scheduler.schedule()
  → connector.get_num_new_matched_tokens()
  → KVCacheManager.allocate_slots(... num_external_computed_tokens ...)
  → connector.update_state_after_alloc(request, blocks, external_tokens)
  → connector.build_connector_meta(scheduler_output)
  → scheduler_output.kv_connector_metadata
  → scheduler_output.has_sync_kv_loads / has_pending_kv_transfers

Worker / ModelRunner
  → execute_model(scheduler_output)
  → kv_connector.handle_preemptions(scheduler_output)
  → finish_requests / free_states / add_requests / update_requests
  → prepare_inputs / prepare_attn
  → kv_connector.pre_forward(scheduler_output, input_batch, attn_metadata)
      → bind_connector_metadata(kv_connector_metadata)
      → has_sync_kv_loads 时 start_load_kv(...)
  → model forward
      → each attention layer:
          wait_for_layer_load(layer_name)
          attention forward reads loaded KV
          save_kv_layer(layer_name, kv_cache, attn_metadata)
  → kv_connector.finish_forward()
  → kv_connector.post_forward(finished_req_ids)
      → 若尚未启动 load，则 start_load_kv(...)
      → get_transfer_results() / get_block_ids_with_load_errors()
      → kv_connector_output

Scheduler.update_from_output()
  → 先处理 failed_recving / invalid_block_ids → recompute 或 fail
  → _update_from_kv_xfer_finished(kv_connector_output)
      → connector.update_connector_output(kv_connector_output)
      → finished_recving → 记录到 finished_recving_kv_req_ids
  → 下一轮 schedule() 再 promote WAITING_FOR_REMOTE_KVS
```

这里有两个 load 分支：

```text
同步 load（SchedulerOutput.has_sync_kv_loads=True）：
  pre_forward() 里立刻 start_load_kv()，forward 开始前必须完成；
  失败由本 step 的 post_forward() 上报。

异步 load：
  Scheduler 本轮可能 num_new_tokens=0，请求进入 WAITING_FOR_REMOTE_KVS；
  load 提交可延后到 post_forward()，Worker 推进后台 load，
  之后通过 finished_recving 告诉 Scheduler 可以恢复。
```

---

## 25. save 路径完整时序

以请求结束后需要保存 KV 到外部 KVPool 为例，完整时序是：

```text
Request finished
  → Scheduler._free_request()
  → Scheduler._connector_finished(request)
  → connector.request_finished(...) / request_finished_all_groups(...)
  → 如果需要保存：connector 记录 save 计划，可能要求 delay free blocks
  → 后续 SchedulerOutput.kv_connector_metadata 携带 store metadata

Worker / ModelRunner
  → execute_model(scheduler_output)
  → pre_forward(scheduler_output, ...)
  → bind_connector_metadata(store metadata)
  → start_load_kv(...) 可能 no-op
  → 部分 connector 在 attention layer forward 后通过 save_kv_layer(layer_name, kv_cache, attn_metadata) 保存
  → NIXL push 通过 metadata / no-forward step / writer thread 推进保存
  → MooncakeStore 在 wait_for_save() 里把 store 请求交给 kv_send_thread
  → wait_for_save()
  → get_transfer_results(finished_req_ids)
  → kv_connector_output.finished_sending

Scheduler.update_from_output()
  → finished_sending
  → _free_blocks(request)
```

关键点：

```text
Scheduler 决定“这个请求结束后是否要 save，以及 blocks 是否延迟释放”；
Worker 决定“KV 怎么从 tensor 中取出来并写到外部系统”（可能逐层，也可能由 connector 自己在后台线程中提交）；
Worker 在 post_forward() 中收集 connector output；
Scheduler 等 Worker 报告 finished_sending 后，才真正释放被延迟保护的 blocks。
```

---

## 26. preemption / eviction 路径为什么在 forward 前处理

某些 connector 使用异步 save 或 offload。

如果一个 request 被 preempt，或者某些 blocks 即将被驱逐 / 覆盖，则 connector 可能需要先把这些 blocks 的 KV 保存出去。

Worker 侧入口是 `execute_model()` 第一行的：

```python
self.kv_connector.handle_preemptions(scheduler_output)
```

位置：`vllm/v1/worker/gpu/model_runner.py` 的 `execute_model`

抽象接口注释明确说：

```text
Handle preempted requests or evicted blocks BEFORE they are overwritten.
The model runner calls this before updating request state, including
steps with no scheduled tokens.
```

位置：`vllm/distributed/kv_transfer/kv_connector/v1/base.py` 的 `KVConnectorBase_V1.handle_preemptions`

所以它必须发生在 request state 更新和 forward 之前：

```text
handle_preemptions() 在 finish_requests / free_states / add_requests / update_requests
以及 prepare_inputs / forward 之前。
```

否则可能出现：

```text
1. Scheduler 认为旧 block 还能 offload；
2. Worker 已经把旧 block 复用于新请求；
3. connector save 出去的是新请求的数据；
4. 后续 external KV 命中读回错误内容。
```

这也是 deferred free / async safety 需要单独专题的原因。

---

## 27. Pipeline Parallel / sample_tokens 下的 KV connector output

`execute_model()` 不一定直接返回最终 `ModelRunnerOutput`。

常见生成模型路径中：

```text
execute_model()
  → 完成 forward / logits
  → self.execute_model_state = ExecuteModelState(...)
  → return None

sample_tokens()
  → 消费 execute_model_state
  → 采样 / bookkeeping / drafter
  → kv_connector.post_forward(finished_req_ids, defer_finalize=...)
  → ModelRunnerOutput(kv_connector_output=...)
```

PP 非最后一 rank 在 `sample_tokens()` 中只回传 connector output：

```python
# Post-step KV connector related operations.
kv_connector_output = self.kv_connector.post_forward(finished_req_ids)
# The first PP rank holds the encoder cache, so pass its EC output on.
output = ModelRunnerOutput.with_kv_conn_output_only(kv_connector_output)
output = ModelRunnerOutput.with_ec_conn_output(output, ec_connector_output)
return self.kv_connector.add_kv_checksums(output)
```

位置：`vllm/v1/worker/gpu/model_runner.py` 的 `sample_tokens`

pooling runner 的 `pool()` 同样在计算完 output 之前调用 `post_forward(finished_req_ids)`。

这说明：

```text
KV connector output 的生命周期不完全等同于 sampled token output；
它在 sample_tokens() / pool() 阶段才生成，因为 save 的收尾要等 drafter / sampling 结束。
```

---

## 28. Worker connector 和 attention metadata / slot mapping 的关系

Worker connector 的核心问题不是“请求命中了多少 token”，而是：

```text
这些 token 的 KV 在本地 paged KV cache 中对应哪些物理位置。
```

这个物理位置由 Scheduler 分配 blocks，ModelRunner 构造 slot mapping。

在 ExampleConnector 中：

```text
slot_mapping = block_offsets + block_ids * block_size
```

在 attention hook 中：

```python
attn_metadata, _, kv_cache, _ = get_attention_context(layer_name)
```

位置：`vllm/model_executor/layers/attention/kv_transfer_utils.py` 的 `maybe_transfer_kv_layer`

所以 Worker connector 同时依赖两类信息：

```text
Scheduler metadata：
  哪些 request 需要 load / save，相关 block ids / tokens / keys 是什么。

Forward context / attention metadata：
  当前 forward 中每层 KV cache tensor、slot mapping、attention backend 布局是什么。
```

缺少前者，不知道要搬哪些 KV；缺少后者，不知道怎么把 KV 正确写入 / 读出本地 tensor。

---

## 29. Worker connector 和 KV cache layout 的关系

普通 KV cache layout 下，connector 看到的是：

```text
layer_name -> kv_cache tensor
```

注册入口：

```python
register_kv_caches(kv_caches)
```

位置：`vllm/distributed/kv_transfer/kv_connector/v1/base.py` 的 `KVConnectorBase_V1.register_kv_caches`

必须从语义上理解注册时机：connector 只有在 KV cache 真正分配完成、tensor 地址稳定后才能看到有效地址。因此 GPU Worker 在 extensible KV cache 场景下会把 connector 的创建推迟到 `extend_kv_cache()`；`worker_base` 侧还会在 KV cache 准备完毕后调用 `on_kv_cache_ready()`，让 connector 做延迟初始化（如注册内存、建立连接）。

`restore_kv_caches()` 用于把 connector 侧记录的地址与 sleep mode 等场景下的 KV cache remap 对齐；`unregister_kv_caches()` 在关闭 / 重建时清理。

connector 对布局的要求通过类方法声明：

```python
@classmethod
def get_required_kvcache_layout(cls, vllm_config: VllmConfig) -> str | None
```

例如 offloading connector、NIXL 会返回自己需要的 layout，`vllm/distributed/kv_transfer/kv_connector/utils.py` 在分配 KV cache 前读取它。

---

## 30. Worker 侧 shutdown

Worker 关闭时会清理 KV connector。

`GPUWorker.shutdown()` 中：

```python
# has_kv_transfer_group can be None during interpreter shutdown.
if ensure_kv_transfer_shutdown is not None:
    ensure_kv_transfer_shutdown()
```

位置：`vllm/v1/worker/gpu_worker.py` 的 `shutdown`

`ensure_kv_transfer_shutdown()` 做：

```python
if _KV_CONNECTOR_AGENT is not None:
    _KV_CONNECTOR_AGENT.shutdown()
    _KV_CONNECTOR_AGENT = None
```

位置：`vllm/distributed/kv_transfer/kv_transfer_state.py` 的 `ensure_kv_transfer_shutdown`

作用是：

```text
1. 等待或终止 connector 内部后台传输；
2. 释放外部连接 / RDMA / staging buffer / thread；
3. 清空全局 connector agent；
4. 避免 worker 进程退出时留下未完成资源。
```

另外，`ActiveKVConnector.set_disabled(True/False)` 会在 sleep mode / 权重重载等场景暂时把全局 `_KV_CONNECTOR_AGENT` 置空或恢复，确保 attention layer hook 不被调用。

---

## 31. 一个完整例子：同步 external KV load + 本轮 forward

假设：

```text
prompt = 10000 tokens
local prefix hit = 3000 tokens
external KV hit beyond local = 5000 tokens
load_kv_async = False
本轮需要本地 forward 剩余 2000 tokens
```

Scheduler 侧已经完成：

```text
1. 分配 local prefix blocks；
2. 为 external 5000 tokens 分配本地 blocks；
3. 为 new 2000 tokens 分配本地 blocks；
4. 构造 kv_connector_metadata，并把 has_sync_kv_loads 置为 True。
```

Worker 侧执行：

```text
1. execute_model() 收到 SchedulerOutput；
2. handle_preemptions(scheduler_output)；
3. finish_requests / add_requests / update_requests 把请求加入 input_batch；
4. prepare_inputs / prepare_attn 生成 positions / slot mapping / attention metadata；
5. pre_forward()：bind_connector_metadata()，因为 has_sync_kv_loads 立即 start_load_kv(...)；
6. 模型 forward 开始；
7. attention layer entry 调 wait_for_layer_load(layer_name)，确保该层前 8000 tokens 的 KV 已在本地 slots；
8. attention forward 只计算剩余 2000 tokens，并把新 KV 写入 blocks；
9. attention layer exit 调 save_kv_layer()，如 metadata 要求 store 则保存；
10. forward 结束调 finish_forward()；
11. sample_tokens() 里 post_forward()：wait_for_save()，返回 kv_connector_output。
```

关键点：

```text
Worker forward 不重新计算 external hit 的 5000 tokens；
但 attention 必须能在本地 paged KV cache 中读到这些 token 的 KV。
```

---

## 32. 一个完整例子：异步 external KV load，无本轮 forward

假设：

```text
prompt = 10000 tokens
external KV hit = 8000 tokens
load_kv_async = True
Scheduler 本轮 num_new_tokens = 0
request.status = WAITING_FOR_REMOTE_KVS
```

Worker 侧可能经历：

```text
1. execute_model() 收到 scheduler_output；
2. handle_preemptions(scheduler_output)；
3. finish_requests / add_requests / update_requests；
4. scheduler_output.total_num_scheduled_tokens = 0；
5. 调用 kv_connector.no_forward(scheduler_output)；
6. no_forward() 内部：pre_forward() → finish_forward() → post_forward(finished_req_ids)；
7. pre_forward() 绑定 metadata，若 has_sync_kv_loads 则立刻启动 load（异步 load 通常在 post_forward 中提交）；
8. 不执行模型 forward；
9. post_forward() 调用 get_transfer_results()，若 load 完成则返回 finished_recving；
10. 若 load 失败，返回 failed_recving / invalid_block_ids；
11. ModelRunnerOutput.with_kv_conn_output_only(kv_connector_output) 回 Scheduler。
```

Scheduler 收到后：

```text
finished_recving：
  下一轮把 WAITING_FOR_REMOTE_KVS 恢复为 WAITING / PREEMPTED。

failed_recving / invalid_block_ids：
  根据 kv_load_failure_policy 选择 recompute 或 fail。
```

关键点：

```text
异步 load 的推进不依赖本轮有模型 forward。
```

---

## 33. 一个完整例子：请求结束后异步 save

假设：

```text
request 已完成；
Scheduler connector.request_finished() 决定需要保存 KV 到外部 KVPool；
connector 返回 delay free blocks。
```

Worker 侧后续某轮收到 store metadata：

```text
1. pre_forward() 绑定 metadata；
2. model forward；
3. 对逐层 connector，attention layer exit 调 save_kv_layer()；
4. 对 MooncakeStore 这类 connector，wait_for_save() 里把 store 请求交给发送线程；
5. connector 后台保存 KV；
6. wait_for_save() 根据 connector 策略等待必要保存完成；
7. get_transfer_results(finished_req_ids) 返回 finished_sending；
8. Scheduler 收到 finished_sending 后真正 free blocks。
```

如果 connector 把保存状态放在 `kv_connector_worker_meta` 而不是 `finished_sending`，Scheduler 侧 connector 会在 `update_connector_output()` 中消费这些自定义状态（MooncakeStore 的 block 释放就走这条路径）。

---

## 34. Worker 侧和 Scheduler 侧的边界

Scheduler 侧 connector 负责：

```text
外部命中查询；
load_kv_async 决策；
分配后记录 block ids；
build_connector_meta()；
request_finished() / request_finished_all_groups()；
update_connector_output()；
根据 Worker output 更新 connector 内部状态。
```

Worker 侧 connector 负责：

```text
注册本地 KV cache tensor；
绑定本轮 metadata；
启动 load；
在 attention layer 前等待 load；
在 attention layer 后保存 KV；
等待 save；
报告 finished / failed / invalid / stats / worker_meta；
关闭后台资源。
```

Scheduler 主逻辑负责：

```text
waiting / running / preempted 状态迁移；
KVCacheManager block 分配和释放；
WAITING_FOR_REMOTE_KVS 恢复；
invalid blocks / failed recving 的 recompute / fail；
deferred free。
```

边界一句话：

```text
Scheduler 决定“哪些 KV 应该搬、搬到哪些 blocks、何时恢复请求”；Worker 负责“把这些 KV 真实搬进 / 搬出本地 tensor”。
```

---

## 35. 容易疑惑的点

### 35.1 Worker connector 会重新查询外部命中吗？

通常不会。

```text
外部命中查询属于 Scheduler 侧 get_num_new_matched_tokens()。
Worker 侧只消费 Scheduler 已经封装好的 metadata。
```

### 35.2 start_load_kv 一定会同步完成 load 吗？

不一定。

```text
它可以同步完成，也可以只发起异步任务。
如果异步，attention layer 会在 wait_for_layer_load(layer_name) 精确等待当前层；
或者由 connector 自己在请求粒度上同步（此时 wait_for_layer_load 是 no-op）。
```

### 35.3 save_kv_layer 一定表示请求已经结束吗？

不一定。

```text
它只是 attention layer 退出时的 hook。
具体是否保存当前层 KV，取决于 connector metadata 中是否有 store / offload / preemption 计划。
```

### 35.4 为什么 no-forward 还要返回 ModelRunnerOutput？

因为：

```text
异步 KV transfer 的完成状态也需要通过 ModelRunnerOutput.kv_connector_output 回 Scheduler。
即使没有 sampled tokens，也可能有 finished_recving / finished_sending / failed_recving / invalid_block_ids。
```

### 35.5 invalid_block_ids 是 request id 吗？

不是。

```text
invalid_block_ids 是本地 block ids，只有在单一 KV cache group 下才能反查到请求。
按请求表达的失败走 failed_recving。
```

### 35.6 kv_connector_worker_meta 和 finished_recving / finished_sending 重复吗？

不完全重复。

```text
finished_recving / finished_sending 是通用完成信号；
kv_connector_worker_meta 是 connector 自定义扩展通道，用于传更复杂的状态（例如 store job 完成、flush fence）。
```

### 35.7 Worker connector metadata 什么时候清理？

在 `post_forward()`（或 `finalize_step()`）里：

```text
wait_for_save → collect output → clear_connector_metadata
```

spec decode 设置 `defer_finalize=True` 时，`post_forward()` 只收集 output，`wait_for_save()` 和 `clear_connector_metadata()` 延后到 `finalize_step()`。

---

## 36. 从“回答问题”的角度总结

如果问：

```text
Worker / ModelRunner 如何消费 KV Connector metadata？
```

可以回答：

```text
Worker 侧在 initialize_from_config() 中根据 kv_transfer_config 创建 role=WORKER 的 connector，并在 ModelRunner 初始化 KV cache 后由 ActiveKVConnector 把本地 paged KV cache tensors 注册给 connector。每轮 execute_model() 一开始先用 kv_connector_metadata 处理 preemption，然后在模型 forward 之前调用 pre_forward()（绑定 metadata、按需启动同步 load），forward 之后调用 finish_forward()，最后在 sample_tokens() / pool() 中调用 post_forward()（提交异步 load、wait_for_save()、收集 get_transfer_results() / get_block_ids_with_load_errors() / worker_meta，并清理 metadata）。模型 forward 期间，每个 attention layer 会通过 maybe_transfer_kv_layer 在进入时调用 wait_for_layer_load(layer_name)，退出时调用 save_kv_layer(layer_name, kv_cache, attn_metadata)。最终形成的 KVConnectorOutput 通过 ModelRunnerOutput.kv_connector_output 返回 Scheduler。
```

如果问：

```text
Worker 侧 KV load / save 发生在哪里？
```

可以回答：

```text
load 的启动点是 connector 绑定 metadata 后调用 start_load_kv()：同步 load 在 ActiveKVConnector.pre_forward() 中立即启动，异步 load 可以延后到 post_forward()。每层真正使用前在 attention layer entry 的 wait_for_layer_load(layer_name) 同步（按请求粒度完成的 connector 这里是 no-op）。save 的触发点在 attention layer exit 的 save_kv_layer(layer_name, kv_cache, attn_metadata)，最终由 post_forward() / finalize_step() 中的 wait_for_save() 做必要栅栏。
```

如果问：

```text
ModelRunnerOutput.kv_connector_output 包含什么？
```

可以回答：

```text
它包含 Worker connector 本轮向 Scheduler 汇报的状态：finished_recving 表示异步 load 完成的请求，finished_sending 表示异步 save / send 完成的请求，failed_recving 表示按请求身份上报的接收失败，invalid_block_ids 表示 load 失败的本地 blocks，kv_connector_stats / kv_cache_events 用于统计和事件，kv_connector_worker_meta 用于 connector 自定义状态，mrope_position_deltas 用于 M-RoPE 位置校正，expected_finished_count 用于多 worker 完成计数聚合，kv_checksums 用于 KV 校验。
```

---

## 37. 最关键流程图

```text
Worker 初始化
  ├─ GPUWorker.initialize_from_config(kv_cache_config)
  │    └─ ensure_kv_transfer_initialized(vllm_config, kv_cache_config)
  │         └─ KVConnectorFactory.create_connector(role=WORKER)
  │    （extensible KV cache 时推迟到 extend_kv_cache()）
  │
  └─ GPUModelRunner.initialize_kv_cache(kv_cache_config)
       ├─ initialize_kv_cache_tensors(...) / bind_kv_cache(...)
       └─ get_kv_connector(...) → ActiveKVConnector
            ├─ register_kv_caches(kv_caches_dict)
            ├─ set_host_xfer_buffer_ops(copy_kv_blocks)
            └─ create_kv_checksum_worker(...)

每轮执行
  ├─ GPUModelRunner.execute_model(scheduler_output)
  │    ├─ kv_connector.handle_preemptions(scheduler_output)
  │    ├─ finish_requests / free_states / add_requests / update_requests
  │    ├─ total_num_scheduled_tokens == 0 → kv_connector.no_forward()
  │    ├─ DP 后 batch_desc.num_tokens == 0 → kv_connector.no_forward()
  │    └─ kv_connector.pre_forward(scheduler_output, input_batch, attn_metadata)
  │         ├─ bind_connector_metadata(kv_connector_metadata)
  │         └─ has_sync_kv_loads → start_load_kv(forward_context, ...)
  ├─ model forward
  │    └─ each attention layer: wait_for_layer_load → attention forward → save_kv_layer
  ├─ kv_connector.finish_forward()
  └─ sample_tokens() / pool()
       ├─ kv_connector.post_forward(finished_req_ids, defer_finalize=...)
       │    ├─ 未启动的 load → start_load_kv(...)
       │    ├─ wait_for_save()
       │    ├─ get_transfer_results(finished_req_ids)
       │    ├─ get_block_ids_with_load_errors()
       │    ├─ get_kv_connector_stats() / get_kv_connector_kv_cache_events()
       │    ├─ build_connector_worker_meta()
       │    └─ clear_connector_metadata()
       └─ 可选 kv_connector.finalize_step()

输出回收
  ├─ ModelRunnerOutput.kv_connector_output
  ├─ KVOutputAggregator.aggregate()  # 多 worker 时
  └─ Scheduler.update_from_output()
       ├─ failed_recving / invalid_block_ids → recompute 或 fail
       └─ _update_from_kv_xfer_finished(kv_connector_output)
            ├─ connector.update_connector_output(kv_connector_output)
            ├─ finished_recving → 记录到 finished_recving_kv_req_ids，下一轮 schedule() 恢复 WAITING_FOR_REMOTE_KVS
            └─ finished_sending → 释放延迟 blocks
```

---

## 38. 最关键对象关系

```text
KVTransferConfig
  控制当前 worker 是否是 KV transfer instance，以及使用哪个 connector。

_KV_CONNECTOR_AGENT
  Worker 进程内全局 connector agent，通过 get_kv_transfer_group() 访问。

KVConnectorRole.WORKER
  Worker 侧 connector 角色，区别于 Scheduler 侧 role=SCHEDULER。

KVConnectorMetadata
  Scheduler connector → Worker connector 的本轮 KV transfer 计划。

ForwardContext
  ModelRunner 在 forward 前设置的上下文，提供 attention metadata、slot mapping、batch descriptor 等执行信息。

AttentionMetadata
  attention backend 所需元数据，也是 save_kv_layer() 抽取 KV 的关键输入。

KV cache tensors
  Worker 本地真实 paged KV cache，connector load / save 的目标和来源。

KVConnectorOutput
  Worker connector → Scheduler 的通用输出容器。

KVConnectorWorkerMetadata
  Worker connector → Scheduler connector 的自定义扩展 metadata。

KVOutputAggregator
  多 worker 场景下聚合每个 worker 的 KVConnectorOutput。

ModelRunnerOutput
  执行层回传 Scheduler 的结果容器，携带 kv_connector_output。

ActiveKVConnector / NO_OP_KV_CONNECTOR
  GPU / CPU ModelRunner 持有的薄封装：把 handle_preemptions / pre_forward / finish_forward /
  post_forward / finalize_step / no_forward / poll 映射到全局 connector agent。
```

---

## 39. 和其他专题的关系

本篇回答的是 Worker / ModelRunner 侧如何消费 KV connector metadata。

相关专题分工：

```text
04_scheduler_kv_connector_flow.md
  讲 Scheduler 侧如何查询外部命中、分配 blocks、构造 metadata。

05_external_kv_load_flow.md
  讲 external KV load、WAITING_FOR_REMOTE_KVS、finished_recving 和恢复调度。

06_external_kv_save_flow.md
  讲 request_finished、save KV、finished_sending 和延迟释放。

08_invalid_blocks_and_recompute.md
  讲 invalid_block_ids / failed_recving、load failure policy、recompute / fail。

09_deferred_free_and_async_safety.md
  讲 async scheduling / PP 下为什么要 deferred free 防止 block 复用竞态。

10_kvpool_end_to_end.md
  从 KVPool / MooncakeStore 角度串联 Scheduler 和 Worker 的端到端链路。
```

最终最小心智模型：

```text
SchedulerOutput.kv_connector_metadata 是“计划”；Worker connector 绑定它后，在 forward 前启动 load，在 attention layer 边界等待 load 和触发 save，在 post_forward() 中把完成 / 失败 / 统计状态打包成 ModelRunnerOutput.kv_connector_output；Scheduler 再用这个 output 恢复等待请求、释放延迟 blocks 或触发重算。
```
