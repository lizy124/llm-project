# 04 执行：load 与 save 在层粒度上如何推进

读完本篇应能回答：

1. 为什么 layerwise 的任务必须在 `bind_connector_metadata` 时就排好，而不是等 `start_load_kv`？
2. 一个 save 什么时候算“发布”，为什么不能按方法返回判断？
3. 预取窗口、attention gate、复用等待三者是什么关系？

## 1. 本篇位置

对应主线第 5–7 步。查询已经给出可加载长度，metadata 已经描述范围，本篇解释 worker 如何在不打断 attention 的前提下把数据搬完。

参与者：

| 组件 | 入口 | 职责 |
|---|---|---|
| Connector Worker | `prepare_layerwise_step` | 每个 step 的预排与状态复位 |
| 数据面 | `LayerwiseDataPlane.prepare_sessions/finish_sessions` | 开/关本 step 的池会话 |
| send 线程 | `KVCacheStoreLayerSendingThread` | 逐层 PUT 与最终 commit |
| recv 线程 | `KVCacheStoreLayerRecvingThread` | 逐层 GET 与完成上报 |
| attention 侧 | `wait_for_layer_load`、`save_kv_layer` | 在正确时机等待与入队 |

## 2. 触发：bind 时预排

`AscendStoreConnector.bind_connector_metadata` 在 layerwise 下调用 `prepare_layerwise_step`。注释给出了强制性理由：save-only 的 step 里，Core 可能在 target forward 之后才调 `start_load_kv`，此时 target 的层钩子已经把 `current_layer` 推进过 MTP 的起点；若在 `start_load_kv` 里复位状态，MTP 会从错误的层开始。

`prepare_layerwise_step` 的动作顺序：

1. `wait_for_previous_save()`：上一步的 save 没排空前不进入新 step，防止同一块被两步同时写；
2. 计算每个请求的 `store_masks`（可达性掩码），`finally` 里对 `layerwise_offload` 做 TP/PCP barrier——即使本 rank 计算失败，也要让其他 rank 通过发布栅栏；
3. 复位 `current_layer`、`_dflash_save_pending`、`next_layer_to_submit`、attention gate；
4. `process_layer_data(requests, store_masks=...)`：
   - `_data_plane.prepare_sessions(requests)` 打开 GET 会话、发起 PUT start；
   - 逐层生成 save 任务（`_process_save_for_layer_batch`），再统一构建 `SharedBlockData`；
   - 逐层生成 load 任务（`_process_load_for_layer_batch`），再统一构建共享数据；
   - `layerwise_offload` 下检查混合组错误。

`LayerwiseDataPlane` 只有两个方法，但实现差异很大：block-key 的 `prepare_sessions` 会按单组 / hybrid / offload 三种情况分派；GVA 的实现会分配 GVA、加 lease。

## 3. 执行：load 侧

`start_load_kv` 在 layerwise 下是空操作，真正的提交发生在层钩子：

- 每进入一层，`wait_for_layer_load` 先 `reset_attention_load_gate()`，再按 `next_layer_to_submit` 把 `current_layer + num_prefetch_layers` 窗口内的层批量投给 recv 线程；
- 非当前层的任务会挂 `AttentionLoadGate`：recv 线程开始该层拷贝前先等 gate；gate 在 attention 进入当前层时由 `record_attention_load_kv` 记录，等待上限 10 秒；
- 复用布局下，`LayerLoadTask.wait_for_save_layers` 指定“读之前必须等哪个源层的 save 完成”，因为两者共用同一块物理 buffer；
- `compute_boundary` 是 NPU stream 事件，保证拷贝不与当前层计算抢同一段 cache；
- 失败时 recv 线程置 `_load_abort_event`、标记坏块、终止后续读取；`wait_for_layer_load` 每层检查 `raise_if_failed`，把异常抛到 forward 路径，由 Core 的失败恢复机制处理。

KVPP 场景额外提供 `wait_for_layer_load_ready`：只等层数据就绪，不推进 attention 钩子，供 KVPP 广播前使用。

## 4. 执行：save 侧

`save_kv_layer` 只做一件事：`_submit_layer_save(layer_id)`。

- 先 `sync_save_events[layer_id].record()`，把“本层计算写完 cache”这件事记进 stream；
- 把该层的 `LayerTransferTask` 入 send 队列；
- 队列按层顺序消费，`_handle_range_layer_tasks` 对每层：
  1. `build_addrs` 生成 `LayerRangeReqMeta`；
  2. `_handle_range_request` 先 `sync_save_events[layer_id].synchronize()`，再 `batch_copy_put` 逐段写入；
  3. 只有 `final_group_layer` 或模型最后一层才 `batch_commit`，其余层只写 offset；
  4. 失败键立刻 `batch_revoke`，整步失败则 revoke 本步所有已 start 的键；
  5. `finally` 里置 `layer_save_finished_events[layer_id]`，即使没有任务也要置位，否则等待方永远阻塞。

这解释了 I2：写对象和发布对象是两步。commit 之前对象对其他进程不可见，因此“写了一半”不会污染命中；commit 之后 Mooncake 拒绝重写同一键，重复 save 会得到 `MMC_UNMATCHED_KEY` 一类的失败，而不是静默覆盖。

GVA 路径没有 commit：它在 `batch_copy_put` 之后调用 `batch_write_finish`，`results=0` 即发布；失败时清空 `write_finish_keys`，让未发布对象随 lease 过期被回收，而不是删除共享键。

## 5. 执行：offload 与 attention 边界

`_drain_attention_transfers` 是“在 attention 边界如何处理队列”的策略点：

- **recv 队列不清**：本 rank 需要的每一次读，已经在 `wait_for_layer_load` 前完成；剩下的都是为后续层做的预取，清空等于把预取作废；
- **send 队列只限 backlog**：Mooncake 的 `send_fence_backlog()` 返回 8，允许写线程落后计算 8 层；超过才等待；
- step 收尾时 `full=True` 才把两个队列都排空。

这条策略是性能与可见性的折中：commit 前对象不可读，所以“写线程落后”不会让读者看到半成品；但落后太多会挤占内存与队列，因此用 backlog 限制。

## 6. 不变量

- 本步的 save 必须在下一步 bind 之前排空（`wait_for_previous_save`），否则同一 block id 可能被两步写入不同对象。
- 层任务按提交顺序消费；commit 只发生在组/模型边界，且只发生一次。
- 任何等待点都必须能感知线程异常：`raise_if_failed` 在每层等待与队列排空时调用。
- 复用层的读必须晚于源层的写完成（`wait_for_save_layers` + `sync_save_events`），否则读到的是新层数据。

## 7. 失效模式

| 症状 | 归因 | 该看哪里 |
|---|---|---|
| 某层 attention 卡住约 10 秒 | load gate 超时 | `AttentionLoadGate.wait`、recv 线程是否卡住 |
| 最后一层不结束 | `final_group_layer` 没置位或 commit 失败 | `_handle_range_layer_tasks`、`process_layer_data` |
| 日志出现 `Layerwise batch_get_start failed` | 会话打开失败，后续层无对象可读 | `prepare_sessions`、backend `batch_get_start` |
| 保存成功但别人查不到 | 只 `batch_copy_put` 未 `batch_commit` | `_handle_range_request` 的 commit 分支 |
| 复用层数值串层 | 读早于源层 save 完成 | `_wait_for_reuse_saves`、`prefetch_layer_map` |
| 显存暴涨 | send 线程 backlog 过大或 `num_prefetch_layers` 过大 | `send_fence_backlog`、`LayerwiseCacheConfig` |

## 8. 证据入口

- [ascend_store_connector.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/ascend_store_connector.py)：`bind_connector_metadata`、`start_load_kv`、`wait_for_layer_load`、`save_kv_layer`
- [layerwise/pool_worker.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/pool_worker.py)：`prepare_layerwise_step`、`process_layer_data`、`_submit_ready_layer_loads`、`wait_for_layer_load`、`_drain_attention_transfers`
- [layerwise/kv_transfer.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/kv_transfer.py)：`KVCacheStoreLayerSendingThread._handle_range_layer_tasks`、`KVCacheStoreLayerRecvingThread._handle_range_layer_task`
- [layerwise/planes/base.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/planes/base.py)：`LayerwiseDataPlane`
- [layerwise/planes/block_key.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/planes/block_key.py)：`prepare_sessions`
- [attention_fence.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/attention_fence.py)：`AttentionLoadGate`、`attention_transfer_window`

## 9. 自测

1. 为什么 layerwise 的 `start_load_kv` 是空操作？
2. commit 之前读者为什么看不到半成品？如果 backend 不支持这个语义会怎样？
3. `send_fence_backlog=8` 调大与调小分别牺牲什么？
