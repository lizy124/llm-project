# 05 回收与安全：谁保证块不会被提前覆盖

读完本篇应能回答：

1. `request_finished` 返回 `False` 是什么意思，块由谁保护？
2. 为什么释放块要“倒序”，并且要等所有 worker 上报？
3. 取消的 load 为什么必须同时报“完成”和“失败”？

## 1. 本篇位置

对应主线第 8–10 步。前面三篇解决“怎么搬”，本篇解决“什么时候可以安全地让别人覆盖这些块”。池化最常见的数据损坏不是传输错误，而是生命周期错位。

## 2. 请求结束时，connector 不拖延 Core

`BaseKVPoolScheduler.request_finished` / `request_finished_all_groups` 都返回 `(False, None)`。含义是：**不要让 Core 因为外部保存而延迟释放请求**。Core 会立即回收请求级资源，块级安全改由下面的账本承担。

这条选择避免了一个死锁型问题：如果 connector 要求 Core 等保存完成，而保存又在等 worker 线程，worker 线程又依赖下一次调度推进，请求就会互相等待。返回 `False` 后，责任边界清晰：Core 管请求，connector 管块。

## 3. 保存源块：InFlightSaveBlockTracker

整块保存是异步批量写，写的时候源块还在 Core 的 block 表里。如果 Core 这时把块分给新请求，写的可能是别人的数据。`InFlightSaveBlockTracker` 的做法是“引用 + 事件”：

1. `retain(req_meta, block_pool)`：
   - 收集需要保活的块：`boundary_puts` 显式指定的边界源块，加上 SWA 组仍在使用中的块；
   - 断言块号 `> 0`（null block 不能作为保存源）；
   - 生成全局唯一 `event_id`，`block_pool.touch` 增加引用；
   - 记录 `sending_blocks[event_id]` 与计数 0。
2. `complete(completed_events, block_pool)`：
   - 每个 worker 在 `get_finished` 时上报自己完成的 event 计数；
   - 累计达到 `expected_worker_count`（world size）才释放；
   - `free_blocks(reversed(block_ids))`：先释放尾部。共享前缀的尾部块最不可能被立即复用，倒序让前缀块最后进入驱逐队列，降低“刚保存的前缀立刻被淘汰”的概率。

两个细节：

- 已经带 `event_id` 的 `ReqMeta` 不会二次 pin（`assert` 保证），因为 finish-time handoff 的源块在请求清理前就已经固定，下一步才发出；
- boundary-only 任务（`token_len_chunk == 0`）只 pin 显式边界块，不读普通块表，避免把整段 prompt 块都拖住。

## 4. 完成上报：send 与 recv 不对称

`BaseKVPoolWorker.get_finished` 的行为因路径而异：

- **整块 send**：清空完成请求、丢弃 preempted 请求，但不把请求放进 `done_sending`。原因写在注释里：批量保存的 pin 由 per-event 的 worker 确认释放，不由请求级完成释放。Core 因此不会等“保存完成”才回收请求。
- **layerwise send**：`delete_finished_stored_request` 清理计数，完成信号在最终层由 `set_finished_request` 给出。
- **recv**：只有 `load_async and not use_layerwise` 才按请求返回 `done_recving`；layerwise 的 load 完成由层钩子保证，不依赖请求级回报。
- **取消的 load**：`meta.cancelled_load_req_ids` 同时加入 `done_recving` 和 `failed`。这不是矛盾：Core 需要一个终态来结束等待，而失败标记让 HiSparse 不把已导入的 Host 页当作有效数据发布。

失败请求还会进入 `_failed_requests` / `_invalid_block_ids`，由 `get_failed_requests`、`get_block_ids_with_load_errors` 交给 Core 做块级重算。

## 5. 会话与租约：两层兜底

- **block-key session**：`LayerwiseSessionTracker` 管理跨 chunk 的 put owner。`release_for_retry` 保留 entries 以便重试，`release_terminal` 删除 entries 与 put owner；未 commit 的对象由 `batch_revoke` 或后端过期清理。
- **GVA lease**：读对象时 `batch_add_lease`，TTL 为 5 分钟。正常路径在 `get_finished` 或 `shutdown` 里 `batch_remove_lease`；如果进程异常，后端按 TTL 回收。日志会明确写出 “backend TTL will reclaim leases”，表示这是兜底而非正常路径。

## 6. Attention fence：不是生命周期，但决定可见时序

`AttentionLoadGate` 管的是“未来层的预取何时可以开始”。`attention_transfer_window` 在进入 attention 时 `record` 一次，并只执行一次 `on_attention_enter` 回调。它不保护块，但决定了 load 与 compute 的相对顺序；把 gate 当成块保护会写出错误的恢复逻辑。

## 7. 关闭顺序

`AscendStoreConnector.shutdown` 的顺序是：

1. 关闭 scheduler 侧 lookup 客户端；
2. 关闭 backend 的 scheduler 实例；
3. 关闭 `LookupKeyServer`（若存在）；
4. 关闭 worker（停线程、清 lease、释放后端）；
5. 调用上游 `shutdown`。

`KVPoolWorker.shutdown` 内部先停 send/recv 线程再关 backend，避免线程仍在使用已关闭的连接。

## 8. 不变量

- 一个块只要还被任何未完成的 save 引用，就不能被 Core 复用；引用计数由 `BlockPool.touch` 承担。
- 释放必须等所有 worker 上报，不能按单 rank 完成就释放。
- 取消的请求必须有终态；取消的 load 必须标记失败。
- 会话未结束的对象不可读；未 commit 的写入不能通过删除共享键来“清理”，只能 revoke 或等过期。

## 9. 失效模式

| 症状 | 归因 | 该看哪里 |
|---|---|---|
| 新请求读到旧前缀的错数据 | 源块保存未完成就被复用 | `InFlightSaveBlockTracker.retain/complete` |
| 池里出现半截对象 | commit 前对象被读者看到 | [04](04_execution.md) 的 publication |
| 请求一直等 load 完成 | 取消路径没有终态 | `get_finished` 的 `cancelled_load_req_ids` |
| lease 泄漏告警 | `batch_remove_lease` 未调用，靠 TTL 回收 | `get_finished`、`shutdown` |
| HiSparse 页面被错误发布 | 取消 load 只报完成未报失败 | `failed.update(cancelled_load_req_ids)` |
| reset 被拒绝 | 仍有在途保存或加载 | `reset_store` 的前置检查 |

## 10. 证据入口

- [pool_scheduler.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py)：`request_finished`、`retain_blocks_for_save`、`update_connector_output`
- [in_flight_save_blocks.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/in_flight_save_blocks.py)：`retain`、`complete`
- [pool_worker.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py)：`get_finished`、`shutdown`
- [layerwise/pool_worker.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/pool_worker.py)：`get_finished`、`_release_layerwise_requests_terminal`
- [backend/session_tracker.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/session_tracker.py)：`release_for_retry`、`release_terminal`
- [ascend_store_connector.py](../../../../../../code/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/ascend_store_connector.py)：`shutdown`

## 11. 自测

1. 为什么 `request_finished` 返回 `False` 反而更安全？
2. 释放块时倒序的作用是什么？如果正序会怎样？
3. 取消的 load 为什么不能只报完成？
