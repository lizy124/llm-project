# 09. Attention 和 KV Connector hook 如何衔接？

源码位置：

- `vllm/model_executor/layers/attention/kv_transfer_utils.py`
- `vllm/model_executor/layers/attention/attention.py`
- `vllm/model_executor/layers/attention/mla_attention.py`
- `vllm/forward_context.py`
- `vllm/v1/worker/gpu/kv_connector.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/distributed/kv_transfer/kv_transfer_state.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/base.py`
- `vllm/v1/outputs.py`
- `vllm/v1/core/sched/output.py`

本文用于梳理 KV Connector 为什么挂在 attention layer 边界，`pre_forward()` / `finish_forward()` / `post_forward()` / `finalize_step()` / `no_forward()` 如何与 `GPUModelRunner.execute_model()`、`set_forward_context()`、`unified_attention_with_output()` 和 backend attention forward 配合，以及 `start_load_kv()` / `wait_for_layer_load()` / `save_kv_layer()` / `wait_for_save()` 的实际调用时机。

---

## 1. 本文要回答的问题

```text
KV Connector 在 vLLM V1 中解决什么问题？
KVConnector 与 ActiveKVConnector 分别是什么？
KV connector metadata 如何从 SchedulerOutput 进入 worker-side connector？
pre_forward() 在 model forward 前做什么？
start_load_kv() 什么时候调用？同步 load 和异步 load 为什么时机不同？
wait_for_layer_load() 为什么挂在 attention layer entry？
save_kv_layer() 为什么挂在 attention layer exit？
maybe_transfer_kv_layer 装饰器做了什么？
post_forward() 如何收集 KVConnectorOutput？
no_forward / 0-token step 如何推进 KV connector？
spec decode 下为什么 defer_finalize？
KVConnectorOutput 如何回传 Scheduler？
KV connector 如何影响 CUDA graph 和 attention forward？
```

---

## 2. 一句话回答

KV Connector hook 分两层挂进执行链路：

```text
1. ModelRunner 级别
   KVConnector / ActiveKVConnector 包住整个 execute step：
   handle_preemptions → pre_forward → finish_forward → post_forward → finalize_step。

2. Attention layer 级别
   maybe_transfer_kv_layer 包住 unified_attention_with_output()：
   每层 attention 入口 wait_for_layer_load(layer_name)，
   每层 attention 结束后 save_kv_layer(layer_name, kv_cache, attn_metadata)。
```

它挂在 attention layer 边界的原因是：

```text
进入 attention 前，必须保证当前层需要读取的远端 KV 已经加载到本地 paged KV buffer；
退出 attention 后，当前层新写入或可导出的 KV 已经在本层 kv_cache tensor 中，可以立即启动异步 save。
```

最小链路是：

```text
SchedulerOutput.kv_connector_metadata
  → GPUModelRunner.execute_model()
  → kv_connector.handle_preemptions(scheduler_output)
  → gather_batch_req_state / dispatch_cg_and_sync_dp
  → prepare_inputs / prepare_attn
  → set_forward_context(...)
  → kv_connector.pre_forward(scheduler_output, input_batch, attn_metadata)
      → bind_connector_metadata(...)
      → 如果 has_sync_kv_loads：start_load_kv(get_forward_context(), **load_kwargs)
      → 否则延后到 post_forward 提交异步 load
  → model forward
      → Attention.forward()
      → unified_attention_with_output()
          → maybe_transfer_kv_layer wrapper
              → wait_for_layer_load(layer_name)
              → backend impl.forward(...)
              → save_kv_layer(layer_name, kv_cache, attn_metadata)
  → kv_connector.finish_forward()
  → sample_tokens()
  → kv_connector.post_forward(finished_req_ids, defer_finalize=...)
      → 未提交的 start_load_kv
      → wait_for_save()
      → get_transfer_results(...) / get_block_ids_with_load_errors()
      → stats / events / worker_meta / mrope deltas / kv checksums
      → clear_connector_metadata()
  → ModelRunnerOutput.kv_connector_output
  → Scheduler update_connector_output(...)
```

如果只记住一句话：

```text
ModelRunner 级 hook 管 connector 的“每步生命周期”，attention layer 级 hook 管 connector 的“每层 KV 同步点”。
```

---

## 3. 先区分几类 KV Connector 概念

### 3.1 KV transfer group

全局 KV connector agent 存在于：`vllm/distributed/kv_transfer/kv_transfer_state.py`

关键函数：

```text
get_kv_transfer_group()
has_kv_transfer_group()
is_v1_kv_transfer_group(connector=None)
ensure_kv_transfer_initialized(...)
ensure_kv_transfer_shutdown()
```

`ensure_kv_transfer_initialized()` 会在配置了 `kv_transfer_config` 且当前实例是 KV transfer instance 时创建 connector：

```text
KVConnectorFactory.create_connector(
  config=vllm_config,
  role=KVConnectorRole.WORKER,
  kv_cache_config=kv_cache_config,
)
```

所以 worker 侧执行链路中看到的：

```text
get_kv_transfer_group()
```

就是当前 worker 进程的 KV connector agent。

### 3.2 KVConnector / ActiveKVConnector

ModelRunner 不直接调用 `KVConnectorBase_V1`，而是通过 `vllm/v1/worker/gpu/kv_connector.py` 中的包装层：

```text
KVConnector
  ModelRunner 使用的接口基类，所有方法默认 no-op。

ActiveKVConnector
  真正持有 get_kv_transfer_group() 的实现。

NO_OP_KV_CONNECTOR
  没有 KV transfer group 时使用的实例。

get_kv_connector(vllm_config, kv_cache_config, kv_caches_dict, output_copy_stream)
  有 KV transfer group 时返回 ActiveKVConnector，否则返回 NO_OP_KV_CONNECTOR。
```

`KVConnector` 的接口是：

```text
handle_preemptions(scheduler_output)
pre_forward(scheduler_output, input_batch=None, attn_metadata=None)
finish_forward()
post_forward(finished_req_ids, defer_finalize=False)
finalize_step()
no_forward(scheduler_output)
record_mrope_position_delta(req_id, delta)
add_kv_checksums(output)
transfer_results_taker()
next_poll_time()
poll()
set_disabled(disabled)
reset_capture_state()
```

### 3.3 KVConnectorBase_V1

V1 connector 抽象定义在：`vllm/distributed/kv_transfer/kv_connector/v1/base.py`

Worker-side 接口：

```text
bind_connector_metadata()
clear_connector_metadata()
has_connector_metadata()
register_kv_caches()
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
get_kv_connector_stats()
get_kv_connector_kv_cache_events()
build_connector_worker_meta()
```

Scheduler-side 接口：

```text
get_num_new_matched_tokens()
update_state_after_alloc()
build_connector_meta()
update_connector_output()
request_finished()
take_events()
```

本文重点是 worker-side 接口如何和 attention forward 接上。

### 3.4 KVConnectorMetadata 和 KVConnectorOutput

`KVConnectorMetadata` 是 Scheduler 侧构造、Worker 侧消费的 metadata。

它会通过：

```text
SchedulerOutput.kv_connector_metadata
```

传到 worker。

`KVConnectorOutput` 是 Worker 侧回传 Scheduler 的结果，定义在 `vllm/v1/outputs.py`：

```text
finished_sending
finished_recving
failed_recving
invalid_block_ids
kv_connector_stats
kv_cache_events
kv_connector_worker_meta
mrope_position_deltas
expected_finished_count
kv_checksums
```

它最终挂在：

```text
ModelRunnerOutput.kv_connector_output
```

`SchedulerOutput` 中与本流程相关的字段是：

```text
kv_connector_metadata
has_sync_kv_loads
has_pending_kv_transfers
kv_checksum_scheduled
kv_connector_block_state
kv_checksums_to_send
```

---

## 4. KV connector 生命周期总览

一次有 forward 的 step 中，worker-side KV connector 生命周期是：

```text
GPUModelRunner.execute_model()
  │
  ├─ kv_connector.handle_preemptions(scheduler_output)
  │
  ├─ 更新 request state / block table
  │
  ├─ gather_batch_req_state / dispatch_cg_and_sync_dp
  │
  ├─ prepare_inputs / prepare_attn
  │
  ├─ FULL graph 路径：
  │    kv_connector.pre_forward(...)
  │    cudagraph_manager.run_fullgraph(batch_desc)
  │
  ├─ PIECEWISE / eager 路径：
  │    with set_forward_context(...):
  │         kv_connector.pre_forward(...)
  │         model forward
  │             └─ attention layer 内部：
  │                  ├─ wait_for_layer_load(layer_name)
  │                  ├─ backend attention forward
  │                  └─ save_kv_layer(layer_name, kv_cache, attn_metadata)
  │
  ├─ kv_connector.finish_forward()
  │
  └─ sample_tokens()
       └─ kv_connector.post_forward(finished_req_ids, defer_finalize=...)
            ├─ 未提交的 start_load_kv
            ├─ wait_for_save（未 defer）
            ├─ get_transfer_results / get_block_ids_with_load_errors
            ├─ stats / events / worker_meta / mrope / kv_checksums
            └─ clear_connector_metadata（未 defer）
```

这个生命周期横跨三层：

```text
SchedulerOutput：携带 connector metadata；
ModelRunner：绑定 metadata、启动 load、收集 output；
Attention layer：逐层等待 load、逐层触发 save。
```

---

## 5. KV cache 初始化时把真实 KV tensor 注册给 connector

KV connector 要能 load/save KV，首先要知道本 worker 上每层 KV cache tensor 在哪里。

`GPUModelRunner.initialize_kv_cache()` 在创建 KV cache tensor 后调用：

```text
self.kv_connector = get_kv_connector(
    self.vllm_config,
    self.kv_cache_config,
    kv_caches_dict,
    self.output_copy_stream,
)
```

`ActiveKVConnector.__init__()` 完成：

```text
1. self.kv_connector.register_kv_caches(kv_caches_dict)
   connector 获得 layer_name → kv_cache tensor 的映射。

2. self.kv_connector.set_host_xfer_buffer_ops(copy_kv_blocks)
   connector 获得 host/device block copy 的平台操作。

3. create_kv_checksum_worker(...)
   按需创建 KV checksum worker。
```

profiling 路径不创建真实 connector：

```text
if is_profiling:
    self.kv_connector = NO_OP_KV_CONNECTOR
```

### 5.1 KV cache layout 由 connector 声明

当前 connector 不再通过“跨层统一 KV tensor”注册。它只声明对 layout 的要求：

```text
KVConnectorBase_V1.get_required_kvcache_layout(vllm_config) -> str | None
```

返回值可以是 `HND`、`NHD` 等；ModelRunner / KV cache 分配按该要求选择 layout。

---

## 6. execute_model 开头：先处理 preemption / eviction

`GPUModelRunner.execute_model()` 的第一行 connector 操作是：

```text
self.kv_connector.handle_preemptions(scheduler_output)
```

`ActiveKVConnector.handle_preemptions()` 做：

```text
if self._disabled:
    return
kv_connector_metadata = scheduler_output.kv_connector_metadata
assert kv_connector_metadata is not None
self.kv_connector.handle_preemptions(kv_connector_metadata)
```

接口说明：

```text
Handle preempted requests or evicted blocks BEFORE they are overwritten.
The model runner calls this before updating request state, including
steps with no scheduled tokens.
Connectors with asynchronous saves must ensure their reads complete before page reuse.
```

因此这一步必须在：

```text
update_requests / free_states
prepare_inputs / prepare_attn
attention forward
```

之前发生。

---

## 7. pre_forward() / finish_forward() 包住 model forward

`ActiveKVConnector.pre_forward()` 做四件事：

```text
1. 记录本轮是否有 pending transfers、当前线程、step 时间。
2. bind_connector_metadata(scheduler_output.kv_connector_metadata)。
3. 构造并缓存 start_load_kv 的 kwargs。
4. 如果 scheduler_output.has_sync_kv_loads：立即 _start_load_kv()。
```

`_build_load_kwargs()` 的内容是：

```text
scheduler_output=scheduler_output
request_state_indices=input_batch.idx_mapping
request_ids=input_batch.req_ids
num_tokens=input_batch.num_tokens
attn_metadata=attn_metadata        # 非 None 时
```

如果本轮没有 forward（`input_batch is None`），kwargs 为空。

### 7.1 同步 load 与异步 load 的时机差异

```text
同步 load（has_sync_kv_loads=True）
  → pre_forward() 内立即 start_load_kv()，必须在本轮 forward 前完成。

异步 load（has_sync_kv_loads=False）
  → 不在 pre_forward() 提交，而是留到 post_forward() 里提交，
    把提交开销移出 forward 的关键路径。
```

所以不能简单理解为“start_load_kv 永远在 model forward 前调用”。

### 7.2 _start_load_kv() 使用 ForwardContext

```text
if is_forward_context_available():
    self.kv_connector.start_load_kv(get_forward_context(), **load_kwargs)
else:
    with set_forward_context(None, self.vllm_config):
        self.kv_connector.start_load_kv(get_forward_context(), **load_kwargs)
```

connector 从 `ForwardContext` 看到：

```text
attn_metadata
slot_mapping
batch_descriptor
ubatch_slices
cudagraph_runtime_mode
no_compile_layers
is_padding
```

从而按当前 forward 的真实 attention layout 启动 KV load。

### 7.3 finish_forward()

```text
self.kv_connector.finish_forward()
```

接口说明：

```text
Notify the connector that the model no longer reads this step's KV.
```

它在 model forward 结束后调用，标记本 step 的读取阶段结束。

---

## 8. post_forward() 收集 KVConnectorOutput

`ActiveKVConnector.post_forward(finished_req_ids, defer_finalize=False)` 做：

```text
1. 如果 pre_forward 期间没有提交 load：_start_load_kv()。
2. 清除 polls_paused；如果 poll 期间有异常，在这里抛出。
3. 如果未 defer：kv_connector.wait_for_save()。
4. transfer_results = kv_connector.get_transfer_results(finished_req_ids)。
5. 构造 KVConnectorOutput：
     finished_sending / finished_recving / failed_recving / invalid_block_ids。
6. output.kv_connector_worker_meta = build_connector_worker_meta()。
7. 如果启用 polling：结果先挂起，返回空 KVConnectorOutput。
8. 填充 kv_connector_stats / kv_cache_events / mrope_position_deltas。
9. 如果启用了 KV checksum worker：post_forward 并记录 kv_checksums。
10. 如果未 defer：kv_connector.clear_connector_metadata()。
```

这说明 `KVConnectorOutput` 在 forward 之后、sample 阶段被填充。

`ActiveKVConnector.finalize_step()` 则只做：

```text
kv_connector.wait_for_save()
kv_connector.clear_connector_metadata()
```

用于 spec decode 延迟收尾。

### 8.1 polling

`ActiveKVConnector` 支持在 engine idle 或异步调度期间轮询传输结果：

```text
next_poll_time()
poll()
transfer_results_taker()
```

条件包括：

```text
kv_connector.supports_transfer_polling
没有 kv_checksum_worker
pipeline_parallel_size == 1
model_config.runner_type != "pooling"
```

轮询得到的结果不会立刻回传，而是挂在 `_held_results`，由后续输出通过 `transfer_results_taker()` 取走。

---

## 9. maybe_transfer_kv_layer 挂在 attention layer 边界

文件：`vllm/model_executor/layers/attention/kv_transfer_utils.py`

核心装饰器：

```text
maybe_transfer_kv_layer(func)
```

它被用于：

```python
@eager_break_during_capture
@maybe_transfer_kv_layer
def unified_attention_with_output(...):
    ...
```

以及 MLA 路径：

```python
@eager_break_during_capture
@maybe_transfer_kv_layer
def unified_mla_attention_with_output(...):
    ...
```

也就是说，所有走统一 attention op 的标准 backend（包括 MLA）都会经过这个 hook。

### 9.1 装饰器什么时候 no-op

进入 wrapper 后先判断：

```text
if not has_kv_transfer_group() or not is_v1_kv_transfer_group():
    return func(*args, **kwargs)
```

所以它只对 V1 KV connector 生效。

随后它解析 `layer_name`，并调用：

```text
attn_metadata, _, kv_cache, _ = get_attention_context(layer_name)
connector = get_kv_transfer_group()
```

如果：

```text
attn_metadata is None
或 connector.has_connector_metadata() 为 False
```

也会直接执行原函数。

这保证 profile / dummy run / no metadata 场景不会误触发 KV transfer。

### 9.2 attention entry：wait_for_layer_load(layer_name)

如果 connector 可用且 metadata 已绑定：

```text
connector.wait_for_layer_load(layer_name)
```

它发生在真正 attention forward 之前。

为什么是 attention entry？

```text
attention kernel 会读取当前层历史 KV；
如果这些 KV 来自远端或外部 cache，必须在 kernel 读取前确保已经加载到本地 paged KV buffer；
layer_name 可以让 connector 只等待当前层，而不是等待所有层。
```

这给了 connector 做流水线的空间：

```text
第 i 层 attention 等第 i 层 KV；
第 i+1 层 KV 可以仍在异步加载；
模型计算和 KV transfer 有机会重叠。
```

### 9.3 attention exit：save_kv_layer(layer_name, kv_cache, attn_metadata)

attention 执行后：

```text
connector.save_kv_layer(layer_name, kv_cache, attn_metadata)
```

为什么是 attention exit？

```text
当前层 attention forward 已经完成当前 token 的 KV cache update；
kv_cache tensor 中有这一层最新可保存的 KV；
attn_metadata 告诉 connector 本轮哪些 request / token / block 是有效的；
此时可以启动异步 save，而不用等整个模型 forward 结束。
```

这同样支持 layer-by-layer save pipelining。

---

## 10. unified_attention_with_output 是 hook 的挂载点

`unified_attention_with_output()` 的主逻辑是：

```text
1. 解析 layer_name；
2. 调 get_attention_context(layer_name)；
3. 得到 attn_metadata、self、kv_cache、slot_mapping；
4. 调 self.impl.forward(self, query, key, value, kv_cache, attn_metadata,
                        output=output, output_scale=..., output_block_scale=...)。
```

它注册为 custom op：

```text
op_name="unified_attention_with_output"
mutates_args=["output", "output_block_scale"]
```

因为这里同时具备三类信息：

```text
layer_name：知道当前是哪一层；
kv_cache：当前层真实 paged KV buffer；
attn_metadata：本轮有效 request / block / slot / seq lens 信息。
```

所以这是 connector hook 的理想位置。

如果 hook 挂得更早，例如模型 forward 外层：

```text
只能看到整轮 batch，不知道当前 attention layer 的 precise execution point。
```

如果 hook 挂得更晚，例如 backend kernel 内部：

```text
需要每个 backend 都实现 connector 逻辑，无法统一。
```

挂在 `unified_attention_with_output()` 的好处是：

```text
对上统一所有 attention layer；
对下不侵入 backend impl；
还能精确围住每层 attention kernel。
```

---

## 11. connector metadata 如何进入 ForwardContext

严格说，connector metadata 本身不存进 `ForwardContext`。

流程是：

```text
SchedulerOutput.kv_connector_metadata
  → kv_connector.bind_connector_metadata(...)
  → connector 内部保存 metadata
```

`ForwardContext` 保存的是 attention 执行所需的 batch runtime 信息：

```text
attn_metadata
slot_mapping
batch_descriptor
ubatch_slices
cudagraph_runtime_mode
no_compile_layers
is_padding
skip_compiled
```

connector 通过 `start_load_kv(get_forward_context(), **load_kwargs)` 读取这些 runtime 信息。

所以更准确的关系是：

```text
connector metadata 进入 connector；
attention metadata 进入 ForwardContext；
connector 在 start_load_kv() 中同时使用两者。
```

### 11.1 has_connector_metadata()

attention hook 中会检查：

```text
connector.has_connector_metadata()
```

它对应 connector 内部 metadata 是否已绑定。

这保证只有在 `pre_forward()` 已经 bind metadata 的 forward 作用域内，layer hook 才真正执行 load/save。

---

## 12. no-forward / 0-token step 如何处理

如果本轮没有 scheduled tokens：

```text
if scheduler_output.total_num_scheduled_tokens == 0:
    empty_output = self.kv_connector.no_forward(scheduler_output)
    output = self._merge_ec_connector_no_forward(scheduler_output, empty_output)
    return self.kv_connector.add_kv_checksums(output)
```

`ActiveKVConnector.no_forward()` 做：

```text
if self._disabled:
    return EMPTY_MODEL_RUNNER_OUTPUT

self.pre_forward(scheduler_output)
self.finish_forward()
kv_connector_output = self.post_forward(scheduler_output.finished_req_ids)
output = ModelRunnerOutput.with_kv_conn_output_only(kv_connector_output)
if self._polls:
    self._take_transfer_results(output)
return output
```

这条路径的意义是：

```text
即使本轮没有 token 需要模型计算，connector 仍然可以推进异步 load / recv / finished 状态；
Scheduler 仍然需要知道 finished_recving、invalid_block_ids、worker_meta 等信息。
```

这里 `pre_forward()` 拿不到 `input_batch`，因此 `start_load_kv` 的 kwargs 为空，只推进 connector 自身状态。

---

## 13. spec decode 下为什么 defer finalize

在 `GPUModelRunner.sample_tokens()` 中：

```text
defer_kv_finalize = self.speculator is not None
model_runner_output.kv_connector_output = self.kv_connector.post_forward(
    finished_req_ids, defer_finalize=defer_kv_finalize
)
```

如果 `defer_finalize=True`，`post_forward()` 退出时不会：

```text
wait_for_save()
clear_connector_metadata()
```

原因写在代码注释里：

```text
Collect KV transfer results now; finalize saves after the drafter runs.
```

也就是说：

```text
target model forward 后，draft model 可能还要继续使用同一 connector metadata 保存自己的 KV；
如果此时清掉 metadata，draft model 的 KV save/load 就失去上下文；
所以 finalize 延后到 drafter 运行之后。
```

最终在 drafter 结束后：

```text
if defer_kv_finalize:
    self.kv_connector.finalize_step()
```

`finalize_step()` 执行：

```text
kv_connector.wait_for_save()
kv_connector.clear_connector_metadata()
```

此外，如果 `self.kv_connector.requires_step_completion` 为 True（connector 有 delivery 或 unordered loads），sample 阶段会等待主 stream，确保 draft KV 写入完成后输出才被取走。

---

## 14. KVConnectorOutput 如何回到 Scheduler

`post_forward()` 会填充 `KVConnectorOutput`。

字段来源：

```text
finished_sending, finished_recving, failed_recving
  ← kv_connector.get_transfer_results(finished_req_ids)

invalid_block_ids
  ← kv_connector.get_block_ids_with_load_errors()

kv_connector_stats
  ← kv_connector.get_kv_connector_stats()

kv_cache_events
  ← kv_connector.get_kv_connector_kv_cache_events()

kv_connector_worker_meta
  ← kv_connector.build_connector_worker_meta()

mrope_position_deltas
  ← record_mrope_position_delta() 累积的值

kv_checksums
  ← kv_checksum_worker.post_forward(...)
```

随后在 `sample_tokens()` 中：

```text
model_runner_output.kv_connector_output = self.kv_connector.post_forward(
    finished_req_ids, defer_finalize=defer_kv_finalize
)
```

如果是 no-forward 路径，则直接：

```text
ModelRunnerOutput.with_kv_conn_output_only(kv_connector_output)
```

### 14.1 finished_sending / finished_recving / failed_recving

这三个字段用于告诉 Scheduler：

```text
哪些请求的异步 send/save 已完成；
哪些请求的异步 recv/load 已完成；
哪些请求的异步 recv/load 失败。
```

Scheduler 侧 connector 可以用它更新等待状态，例如：

```text
WAITING_FOR_REMOTE_KVS → 可以继续调度；
异步 saving 完成 → block 可以真正释放或状态可以收尾。
```

### 14.2 invalid_block_ids

`invalid_block_ids` 表示外部计算或外部加载的 KV block 出现 load error。

语义：

```text
引用这些 block 的请求应被重新调度为本地 recompute，
不能继续相信这些外部 KV。
```

它需要和 `get_transfer_results()` 配合：

```text
即使 load 失败，请求也必须通过 finished_recving 通知完成这次异步加载流程；
失败的 block ids 最迟要在同一 pass 出现在 invalid_block_ids。
```

### 14.3 stats / events / worker_meta

这些字段用于：

```text
kv_connector_stats：connector 性能 / 传输统计；
kv_cache_events：KV cache 事件；
kv_connector_worker_meta：worker → scheduler 的 connector 自定义元信息。
```

`KVConnectorWorkerMetadata` 支持跨 worker 聚合：

```text
aggregate(other)
```

---

## 15. attention hook 和 backend KV update 的关系

attention hook 包在 `unified_attention_with_output()` 外层。

标准 attention path：

```text
Attention.forward()
  → optional unified_kv_cache_update()
  → unified_attention_with_output()
      → maybe_transfer_kv_layer
          → wait_for_layer_load()
          → impl.forward()
          → save_kv_layer()
```

这里要注意两种 KV update 模式。

### 15.1 backend forward 内更新 KV cache

抽象基类默认：

```text
forward_includes_kv_cache_update=True
```

此时 KV 写入发生在：

```text
impl.forward()
```

`save_kv_layer()` 在 `impl.forward()` 之后调用，因此能看到更新后的 KV cache。

例如 `HPC_ATTN` 仍保持 `True`。

### 15.2 separate KV update backend

多数 V1 backend 显式覆盖为 `False`：

```text
FlashAttention / FlashInfer / FlashInferTS / Triton / FlexAttention /
CPUAttention / ROCm attention / TurboQuant / B12X / XPU attention
```

此时 `Attention.forward()` 会先调用：

```text
unified_kv_cache_update(key, value, layer_name)
```

再调用 `unified_attention_with_output()`。

因此 hook 顺序变成：

```text
unified_kv_cache_update()
  → KV 已写入 paged buffer
unified_attention_with_output()
  → wait_for_layer_load()
  → impl.forward()
  → save_kv_layer()
```

这看起来像是先写 KV，再 wait load。

为什么仍然合理？

```text
unified_kv_cache_update 写的是本轮当前 token 的 K/V；
wait_for_layer_load 等的是 connector 需要加载到本地的远端 / 外部历史 KV；
attention kernel 执行前，两者都必须就位。
```

同时 `kv_cache_dummy_dep` 会保证编译器不把 attention forward 重排到 KV update 前面：

```text
kv_cache_dummy_dep 不被使用，但作为数据依赖，
确保 torch.compile 保持 KV cache update 在 attention forward 之前。
```

### 15.3 use_direct_call

`Attention.forward()` 根据平台选择调用方式：

```text
self.use_direct_call = not current_platform.opaque_attention_op()
```

- 直接调用：`unified_kv_cache_update(...)` / `unified_attention_with_output(...)`
- custom op 调用：`torch.ops.vllm.unified_kv_cache_update(...)` / `torch.ops.vllm.unified_attention_with_output(...)`

两条路径传入的依赖关系一致。

---

## 16. 为什么 hook 不直接放进 backend impl

如果把 connector hook 写进每个 backend impl，会出现几个问题：

```text
1. 每个 backend 都要重复实现 connector wait/save；
2. FlashAttention / FlashInfer / Triton / MLA / CPU / wrapper backend 容易行为不一致；
3. KV connector 逻辑会侵入 kernel backend；
4. 新 backend 必须理解外部 KV transfer 细节；
5. cross attention / encoder-only / chunked local 等 wrapper 更难统一。
```

挂在 `unified_attention_with_output()` 的好处是：

```text
1. 所有标准 attention backend 统一经过；
2. 能拿到 layer_name、kv_cache、attn_metadata；
3. 不需要修改 backend impl；
4. 可以精确包住每层 attention 执行边界；
5. 可以利用 ForwardContext 中统一的 layer registry。
```

一句话：

```text
unified_attention_with_output 是 attention backend 的统一门面，也是 KV connector layer hook 的最佳挂载点。
```

---

## 17. CUDA graph / compile 对 KV connector hook 的影响

KV connector 的 layer-by-layer load/save 是 Python / runtime 侧同步点，不适合被完整捕获进 full CUDA graph。

`KVConnectorBase_V1` 提供：

```text
requires_piecewise_for_cudagraph(extra_config)
```

接口说明：

```text
Connectors that use asynchronous layer-by-layer operations
(wait_for_layer_load/save_kv_layer) should override this method
to return True when those operations are enabled.
These operations cannot be captured in CUDA graphs and will be skipped during replay,
causing data races.
PIECEWISE mode allows Python code to execute between graph pieces,
ensuring proper synchronization.
```

`VllmConfig` 初始化时会检查 connector class：

```text
connector_cls.requires_piecewise_for_cudagraph(
    self.kv_transfer_config.kv_connector_extra_config
)
```

为 True 时会 warning，提示该 connector 需要 PIECEWISE CUDA graph。

`unified_attention_with_output()` 上还有：

```text
@eager_break_during_capture
```

这也体现了 attention 边界是 compile / graph 的特殊边界。

---

## 18. KV connector 和 KV cache layout 的关系

KV connector 不只是运行时 hook，也会影响 KV cache layout。

### 18.1 connector 可以要求特定 KV cache layout

`KVConnectorBase_V1` 提供：

```text
get_required_kvcache_layout(vllm_config)
```

返回值例如：

```text
HND
NHD
None（不要求）
```

这类要求通常与外部 KV 传输的数据布局有关：

```text
外部系统希望 HND 或 NHD；
connector 需要更容易按 block / layer / head 维度 copy；
attention backend 也必须能解释对应 layout。
```

当前 connector 不为跨层统一 KV tensor 单独注册入口；KV cache 按 layer 注册，layout 由 `get_required_kvcache_layout()` 约束。

---

## 19. async load / WAITING_FOR_REMOTE_KVS 的执行含义

Scheduler-side connector 可能通过：

```text
get_num_new_matched_tokens(request, num_computed_tokens)
```

告诉 Scheduler：

```text
外部 KV cache 中有多少 token 可复用；
这些 token 是否会异步加载。
```

如果返回 async load，Scheduler 可能让请求进入类似：
`WAITING_FOR_REMOTE_KVS` 的等待状态，并通过后续 `SchedulerOutput.kv_connector_metadata` 通知 worker 继续推进 load。

Worker 侧对应逻辑是：

```text
有 token：
  同步 load → pre_forward 内 start_load_kv
  异步 load → post_forward 提交 start_load_kv
  正常 forward + layer wait/save
无 token：
  kv_connector.no_forward()，只推进 connector output
load 完成：finished_recving 回传 Scheduler
load 失败：failed_recving / invalid_block_ids 回传 Scheduler，触发 recompute
```

所以 KV connector 不是普通“forward 后处理”，它会参与调度状态机。

---

## 20. 与 attention metadata 的关系

`save_kv_layer(layer_name, kv_cache, attn_metadata)` 接收的是 backend-specific `AttentionMetadata`。

这很重要，因为 connector 保存 KV 时需要知道：

```text
本轮哪些 request 有效；
每个 request 的 seq lens / query lens；
block table 和 slot mapping 如何解释；
哪些 token 是 prefill / decode / spec decode；
哪些 padded token 不应保存；
DCP / cross attention 等特殊路径如何影响 KV 范围。
```

不同 backend 的 metadata 结构不同，但 connector 接口统一拿到：

```text
AttentionMetadata
```

具体 connector 可以根据自己支持的 backend / metadata 类型解释它。

### 20.1 attn_metadata is None 时跳过

`maybe_transfer_kv_layer` 中：

```text
if attn_metadata is None or not connector.has_connector_metadata():
    return func(*args, **kwargs)
```

这避免了 profile run / dummy run / no metadata path 中误触发 KV load/save。

---

## 21. 一个完整例子：远端 KV load + 普通 decode

假设：

```text
请求命中外部 KV cache；
Scheduler 已经分配本地 blocks 用于接收远端 KV；
本轮需要执行 decode；
connector 支持异步 layer-by-layer load；
本轮没有 sync loads。
```

链路：

```text
1. Scheduler 构造 SchedulerOutput.kv_connector_metadata。

2. GPUModelRunner.execute_model() 开头：
   kv_connector.handle_preemptions(scheduler_output)。

3. ModelRunner 更新 request state，准备 input / block table / slot mapping。

4. dispatch_cg_and_sync_dp 选择执行形态。

5. prepare_inputs / prepare_attn 构造 attn_metadata。

6. set_forward_context(attn_metadata, ...)。

7. kv_connector.pre_forward(scheduler_output, input_batch, attn_metadata)：
   bind_connector_metadata(...)；
   本轮是 async load，暂不 start_load_kv。

8. model forward 到第 i 层 attention：
   unified_attention_with_output(...)
   → maybe_transfer_kv_layer
   → wait_for_layer_load(layer_i)

9. 第 i 层 backend impl.forward：
   读取本地 paged KV，其中包含已 load 的远端 KV；
   计算 attention output。

10. 第 i 层 attention exit：
    save_kv_layer(layer_i, kv_cache, attn_metadata)
    启动本层 KV save / export。

11. 所有层 forward 后：
    kv_connector.finish_forward()。

12. sample_tokens() 中 post_forward：
    提交延迟的 start_load_kv；
    wait_for_save()；
    get_transfer_results / get_block_ids_with_load_errors；
    clear_connector_metadata()。

13. ModelRunnerOutput.kv_connector_output 回到 Scheduler。
```

---

## 22. 一个完整例子：0-token async load 推进

假设某些请求正在等待外部 KV 异步 load，本轮没有 token 需要模型 forward。

链路：

```text
1. GPUModelRunner.execute_model()
   scheduler_output.total_num_scheduled_tokens == 0。

2. kv_connector.no_forward(scheduler_output)。

3. no_forward 内部：
   pre_forward(scheduler_output)（input_batch=None，load kwargs 为空）
   finish_forward()
   post_forward(finished_req_ids)
   ModelRunnerOutput.with_kv_conn_output_only(...)

4. 如果启用 polling，把 held results 挂到输出。

5. Scheduler 收到 finished_recving / invalid_block_ids / stats。
```

这说明：

```text
KV connector 可以让 engine 在没有模型 token 的 step 中仍然推进外部 KV 状态。
```

---

## 23. 一个完整例子：spec decode defer finalize

假设启用了 speculative decoding。

链路：

```text
1. target model forward：
   kv_connector.pre_forward(...)
   ...
   kv_connector.finish_forward()

2. sample_tokens()：
   defer_kv_finalize = self.speculator is not None
   post_forward(finished_req_ids, defer_finalize=True)
   → 收集 KVConnectorOutput；
   → 不 wait_for_save；
   → 不 clear_connector_metadata。

3. draft model / proposer 继续运行，可能也触发 KV save。

4. drafter 结束后：
   kv_connector.finalize_step()
     → wait_for_save()
     → clear_connector_metadata()
```

这样保证：

```text
target model 和 draft model 的 KV connector 操作共享同一轮 connector metadata 生命周期，
不会在 draft model 运行前过早清理 metadata。
```

---

## 24. 容易疑惑的点

### 24.1 KV connector metadata 是放在 ForwardContext 里吗？

不是。

```text
KVConnectorMetadata 绑定到 connector 自己内部；
ForwardContext 保存 attention metadata / slot mapping / batch runtime；
connector.start_load_kv(get_forward_context(), **load_kwargs) 同时利用两者。
```

### 24.2 start_load_kv 一定在 model forward 前调用吗？

不一定。

```text
同步 load：pre_forward 内、forward 前调用；
异步 load：post_forward 内、forward 后提交。
```

### 24.3 为什么 wait_for_layer_load 不在 model forward 前一次性等待？

因为一次性等待会损失流水线机会。

```text
layer-by-layer wait 可以让后续层 KV load 与前面层计算重叠。
```

### 24.4 save_kv_layer 保存的是哪个 KV？

它拿到的是当前 attention layer 的 `kv_cache` tensor 和当前层 `attn_metadata`。

connector 根据 metadata 判断应该保存哪些 request / block / token 范围。

### 24.5 no-forward step 为什么还需要 connector？

因为异步 KV load / recv / send 的状态可能仍在推进，Scheduler 需要收到 `finished_recving`、`finished_sending`、`failed_recving` 或 `invalid_block_ids`。

### 24.6 KV connector hook 会影响所有 backend 吗？

只要 backend 走标准 `unified_attention_with_output()` 或 `unified_mla_attention_with_output()`，就会经过 `maybe_transfer_kv_layer`。

如果某个特殊路径绕过统一入口，就需要自己保证 KV connector 语义。

### 24.7 attn_metadata 为 None 时为什么不 hook？

profile / dummy run 中可能没有真实 metadata，也不应该触发真实 KV transfer。

### 24.8 connector 为什么要知道 attention metadata？

因为 KV cache tensor 只是物理内存，metadata 才说明本轮哪些 slot / block / request 是有效 KV。

### 24.9 full CUDA graph 为什么可能和 connector 冲突？

因为 layer-by-layer `wait_for_layer_load()` / `save_kv_layer()` 是 Python runtime 同步点，如果被 full graph replay 跳过，就可能出现数据 race。

这类 connector 应通过 `requires_piecewise_for_cudagraph()` 要求 PIECEWISE 模式。

### 24.10 set_disabled() 做了什么？

```text
kv_transfer_state._KV_CONNECTOR_AGENT = None if disabled else self.kv_connector
```

把全局 agent 置空后，attention layer 内的 `maybe_transfer_kv_layer` 会直接 no-op，从而在不需要 transfer 的阶段停掉 layer hook。

---

## 25. 最终可以记成一张表

| 阶段 | 主要函数 / 类 | 核心输入 | 核心输出 | 作用 |
|---|---|---|---|---|
| connector 初始化 | `ensure_kv_transfer_initialized()` | `kv_transfer_config`、`kv_cache_config` | worker-side connector | 创建全局 KV transfer group |
| 包装层 | `get_kv_connector()` | vllm_config、kv_caches_dict | `ActiveKVConnector` 或 no-op | 给 ModelRunner 统一接口 |
| KV tensor 注册 | `register_kv_caches()` | `kv_caches_dict` | connector 内部 KV 引用 | 让 connector 知道每层 KV buffer |
| preemption 处理 | `handle_preemptions()` | `scheduler_output` | connector 内部状态 | block 覆盖前处理 evicted/preempted KV |
| 绑定 metadata | `bind_connector_metadata()` | `SchedulerOutput.kv_connector_metadata` | connector 内部 metadata | 设置本轮 connector 指令 |
| forward 前 | `pre_forward()` | scheduler_output、input_batch、attn_metadata | 绑定 metadata、同步 load | 同步 load 必须在 forward 前完成 |
| 启动 load | `start_load_kv()` | `ForwardContext` + load kwargs | 异步 load work | 同步在 pre_forward，异步在 post_forward |
| 层入口等待 | `wait_for_layer_load()` | `layer_name` | 当前层 KV ready | attention kernel 读 KV 前同步 |
| attention 执行 | `impl.forward()` | Q/K/V、KV cache、metadata | attention output | 真实读写 paged KV 并计算 attention |
| 层退出保存 | `save_kv_layer()` | `layer_name`、`kv_cache`、`attn_metadata` | 异步 save work | 当前层 KV 可导出时启动保存 |
| forward 结束 | `finish_forward()` | 无 | 标记读取阶段结束 | 告诉 connector 本 step 不再读 KV |
| 输出收集 | `post_forward()` | finished req ids、defer flag | `KVConnectorOutput` | 回传 finished / failed / invalid / stats |
| 延迟收尾 | `finalize_step()` | 无 | 完成 save 并清 metadata | spec decode 下等 drafter 结束 |
| 清理 metadata | `clear_connector_metadata()` | connector state | None | 结束本轮 connector 生命周期 |

---

## 26. 总结

Attention 和 KV Connector 的衔接可以压缩成下面这条线：

```text
Scheduler builds KVConnectorMetadata
  → ModelRunner handle_preemptions
  → ModelRunner pre_forward binds metadata
  → 同步 load 在 forward 前启动，异步 load 在 post_forward 启动
  → attention layer waits for current layer KV before kernel
  → backend attention forward reads/writes paged KV cache
  → attention layer starts saving current layer KV after kernel
  → ModelRunner finish_forward + post_forward
  → Scheduler consumes finished / failed / invalid / stats / worker_meta
```

职责边界是：

```text
Scheduler-side connector：决定外部 KV 命中、构造 metadata、消费 worker output；
ModelRunner 侧 KVConnector/ActiveKVConnector：管理每个 execute step 的 connector 生命周期；
attention hook：提供每层 load/save 同步点；
backend impl：仍然只负责解释 metadata、读写 KV cache、执行 attention kernel。
```

如果只记住最小心智模型：

```text
KV Connector 不直接替代 attention backend；它通过 ModelRunner 级生命周期 hook 和 attention layer 级 wait/save hook，把外部 KV 的异步 load/save 精确插入到每层 attention 读写 paged KV cache 的边界上。
```
