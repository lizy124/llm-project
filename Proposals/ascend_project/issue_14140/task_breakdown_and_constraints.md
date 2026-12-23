# Issue #14140：MLA 读侧去重任务拆解与关键约束分析

> 日期：2026-12-23  
> Issue：[vllm-ascend#14140](https://github.com/vllm-project/vllm-ascend/issues/14140)  
> 对照实现：[PR #19786](https://github.com/vllm-project/vllm-ascend/pull/19786)，仅作为已有尝试，不作为既定解法  
> 源码基线：vllm-ascend `main@03315a71d32fb907319d6d330d5d217fc09376f7`  
> 配套 vLLM：该基线的 [vllm-main-verified.commit](https://github.com/vllm-project/vllm-ascend/blob/03315a71d32fb907319d6d330d5d217fc09376f7/.github/vllm-main-verified.commit) 指向 `f990bbe307ffeeecf9cdcde976cbbed038ed6cf1`；实施时重新读取并锁定，不能只升级其中一个仓库

## 0. 结论摘要

本任务不是“把每个 rank 的 key 列表切小”，而是新增一条完整的跨 rank 读数据面：

```text
池对象/key
  -> 确定唯一的远端读取责任
  -> backend GET 到负责 rank 的本地内存
  -> 将非连续 KV payload 组织为可通信的数据
  -> TP 组内分发
  -> 回写每个 rank 自己的 KV cache 地址
  -> 建立设备/stream 完成顺序
  -> 保留原有失败、失效 block 和请求完成语义
```

核心结论如下：

1. **MLA 的重复发生在 worker 数据 GET，不在 lookup。** 普通 MLA、非 KVPP、固定 PP/DCP/group 时，各 TP rank 构造相同的全量 key 集合，并分别读入自己的 KV cache；当前循环移位只改变提交顺序，不减少 key 数或读字节数。
2. **只让 follower 跳过 GET 会产生错误。** 当前 backend GET 只写调用 rank 的本地地址，没有跨 TP 多目的地语义；必须同时实现分发和本地回写。
3. **已确认的本质目标是消除重复池读，不限制分发方法。** 单 leader + broadcast、对称分片 + `all_gather` 以及其他数据面都可考虑。对称分片虽然每 rank 仍调用 GET，但可以使每个 key 只被读取一次；方案优劣必须落到具体操作序列和端到端实测，不能按方案名称预判。
4. **底层拷贝与同步是一等工作。** 原路径由 backend 直接写最终 cache；去重后新增打包、通信、回写、staging 内存和 stream 依赖。MLA 单块数据小，少量 kernel/HCCL 固定开销就可能抵消池 I/O 收益。
5. **不预设一定新增算子。** 先验证现有 strided copy、批量拷贝和 HCCL 是否满足正确性与性能；只有现有实现成为已测瓶颈或无法表达目标布局时，才进入自定义融合拷贝/通信算子工作。
6. **同步、异步、layerwise、shared-pool 是不同路径。** “不支持时保持原行为”只能证明无回归，不能宣称这些路径已经获得去重收益。
7. **PR #19786 不能直接照抄。** 它提供了对称分片、集体失败状态和 stride 回写等有价值经验，但范围、配置方式、真机覆盖和性能结果均需独立复核，并需适配当前 main。

---

## 1. 原始需求与验收口径

### 1.1 Issue 明确要求

| 项目 | 原始要求 | 本文解释 |
| --- | --- | --- |
| 目标 | MLA 读侧去重；Issue 原文以“仅一个 rank 取数再分发”描述目标 | 后续已明确：不限制 leader、对称分片或其他方法。每个逻辑数据单元只读一次，所有需要该数据的 rank 最终本地可见 |
| 入口 | worker 侧 `start_load_kv` | 不能只改 scheduler lookup 或写侧 PUT |
| 模型 | MLA，例如 GLM-5.2 | 非 MLA 不要求获得去重收益，但必须无回归 |
| 分发 | broadcast / scatter / 其他，由开发者选择 | 可以选择集合通信或其他数据面，但必须证明端到端语义与收益 |
| 正确性 | 各 rank 与去重前逐字节一致 | 主验收是本地 KV payload 逐字节一致，不能只比较最终生成文本 |
| TP mismatch | 不破坏去重逻辑 | 至少保证现有专用 mismatch 路径不被错误进入、不出现集合通信分叉；是否要在 mismatch 内实现去重需单独确认 |
| 性能 | TP=2/4/8；GET 调用次数和端到端延迟；16K/64K | 必须同时报告调用、key、字节和端到端数据，不能用流量下降替代延迟收益 |
| 交付 | PR、设计说明、风险、回退、单测、性能数据 | CPU UT 与真实 NPU 多卡证据缺一不可 |

### 1.2 已确认结论与仍需对齐的范围问题

先固定已经确认的结论；其余事项不能由实现者静默假定：

1. **去重方法已经明确不受限。** 2026-12-23 已确认：本质是完成去重读取，leader、对称分片和其他方法均可考虑。评价重点是正确性、具体操作实现和性能，不再把“是否单 leader”作为方案准入条件。
2. **TP mismatch 的验收是“安全绕过”还是“也完成去重”。** 当前 mismatch 仅对非 MLA、非 hybrid 且满足 head 整除条件的场景启用，MLA 本身不进入 `_load_kv_tp_mismatch()`。
3. **异步和 layerwise 是否属于性能验收路径。** 若属于，必须增加独立工作包；若不属于，也必须有显式 guard 和无回归测试。
4. **支持哪些后端和传输介质。** Mooncake、MemCache、Yuanrong、shared-pool，以及 host/device 池的 GET、内存注册和返回语义不能混为一项验证。
5. **默认开启还是 opt-in。** 若短序列或低 TP 存在退化，不能仅凭长序列收益默认全量开启。

---

## 2. 当前源码事实与完整数据流

### 2.1 Scheduler/lookup 到 worker

1. 上游 scheduler 在本地 prefix lookup 后调用 connector `get_num_new_matched_tokens()`，再依据外部命中长度分配 block，并调用 `update_state_after_alloc()`。
2. AscendStore lookup 经 `KVPoolScheduler`、`LookupKeyClient/Server` 到 worker；结果主要包含命中长度和 tail 边界，不包含 worker 最终的 key/address 读计划。
3. `build_connector_meta()` 将 `LoadSpec`、block hashes、各 group 的 block IDs 等放入 `ReqMeta`。worker 在读取时重新生成 key 和本地目的地址。
4. 上游在 forward 前调用同步 `start_load_kv()`；异步模式则通过 connector 生命周期收集完成结果。
5. [ascend_store_connector.py](https://github.com/vllm-project/vllm-ascend/blob/03315a71d32fb907319d6d330d5d217fc09376f7/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/ascend_store_connector.py) 将调用转发给 [pool_worker.py](https://github.com/vllm-project/vllm-ascend/blob/03315a71d32fb907319d6d330d5d217fc09376f7/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py) 的 `KVPoolWorker.start_load_kv()`。

**约束：** 如果 leader 和 ownership 能由拓扑及绝对 block index 确定性计算，可以不改 scheduler metadata；如果依赖 lookup 的逐 key 状态或 scheduler 指定 leader，则必须扩展 metadata，改动范围会明显扩大。

### 2.2 MLA/key 与 `put_step` 的真实语义

[pool_worker.py](https://github.com/vllm-project/vllm-ascend/blob/03315a71d32fb907319d6d330d5d217fc09376f7/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py) 初始化时：

- MLA 将 `num_kv_head` 视为 1。
- 当 KV head 数小于 TP 时，`put_step = tp_size // num_kv_head`；典型无 DCP MLA 因而有 `put_step == tp_size`。
- 普通 attention 的 key rank 坐标为 `tp_rank // put_step`。

[kv_transfer.py](https://github.com/vllm-project/vllm-ascend/blob/03315a71d32fb907319d6d330d5d217fc09376f7/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/kv_transfer.py) 的写侧语义是：

- `put_step` 表示具有相同 KV/key 的 replica 数量，不是把一个 block 的 payload 切成多少份。
- 无 DCP 时，在 PCP × `put_step` 个 writer 间按**绝对逻辑 block index**分配写所有权。
- 这样同 key 的 replica 不重复写同一个 block，但每个 writer 写的仍是该 block 的完整 MLA payload。
- DCP、align-state、KVPP 有独立规则，不能直接套用无 DCP MLA 公式。

因此：

- 不能写成物理 `block_id % put_step`；物理 block ID 是分配结果，不保证连续或从 0 开始。
- 若读侧声称与写侧 ownership 对齐，就必须使用绝对逻辑 block/chunk index，不能在本地前缀过滤、load mask 或不同 saved frontier 之后重新编号。
- 如果只将读侧分片视为一种新分配方式，则可以使用其他确定性划分，但必须单独证明全组一致、全覆盖、无重叠，不能再宣称它复用了写侧 ownership。

### 2.3 普通同步 GET

[pool_worker.py](https://github.com/vllm-project/vllm-ascend/blob/03315a71d32fb907319d6d330d5d217fc09376f7/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py) 的 `start_load_kv()` 当前执行：

1. 逐请求检查 `LoadSpec.can_load`。
2. 处理本地 HBM 命中、远端命中、load mask、tail 边界和各 cache group。
3. `process_token_key_strings_with_block_ids()` 生成 key 和逻辑 block 信息。
4. `prepare_value()` 通过 [token_database.py](https://github.com/vllm-project/vllm-ascend/blob/03315a71d32fb907319d6d330d5d217fc09376f7/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/token_database.py) 生成**本 rank 本地 cache** 的地址和每段大小。
5. 对 key/address/size/block ID 做 rank 相关的循环移位。
6. 等待 block zeroing 与当前 stream 的必要同步。
7. 调用 `m_store.get(key_list, addr_list, size_list)`，由 backend 直接写最终 cache。
8. 按 backend、partial-hit、多 group 等规则处理失败、invalid block 和请求状态。

[backend/base.py](https://github.com/vllm-project/vllm-ascend/blob/03315a71d32fb907319d6d330d5d217fc09376f7/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/base.py) 的 GET 契约是“一组 key 读入一组本地 multi-buffer 地址，返回每 key 状态”。它没有跨 rank 分发语义。

### 2.4 普通异步 GET

`load_async=True` 时，同步入口只把 `ReqMeta` 放入 `KVCacheStoreRecvingThread`。接收线程再次生成 key/address，再调用同一个同步形态的 backend GET。

这意味着：

- 同步与异步存在两份读计划构造，不能只改一处。
- “异步”包含 Python 接收线程、请求队列、完成集合和失败传播，不是简单把同一个函数改为 async。
- 在接收线程中增加 HCCL 后，必须保证所有 rank 的请求顺序、集合通信顺序、buffer 生命周期和失败退出一致；否则可能跨请求错配或挂死。

### 2.5 Layerwise 与 shared-pool 分支

- `store_tp_size` 存在时，`KVPoolWorker.start_load_kv()` 直接进入 [shared_transfer.py](https://github.com/vllm-project/vllm-ascend/blob/03315a71d32fb907319d6d330d5d217fc09376f7/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/shared_transfer.py) 的 `SharedPoolTransfer.start_load()`，使用 `MemcacheStoreLayoutIO`，不经过传统 bulk GET。其 MLA layout 在 [shared_layout.py](https://github.com/vllm-project/vllm-ascend/blob/03315a71d32fb907319d6d330d5d217fc09376f7/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/shared_layout.py) 中明确为全复制、`store_tp=1` 的单 Store 对象；`writer_rank` 只过滤写入，读取仍为每 rank 建 session。因此 shared-pool 同样存在重复读，但必须在 `SharedPoolTransfer` 上单独实现，不能复用传统 bulk 改动后宣称已覆盖。
- [layerwise/pool_worker.py](https://github.com/vllm-project/vllm-ascend/blob/03315a71d32fb907319d6d330d5d217fc09376f7/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/pool_worker.py) 覆写的 `start_load_kv()` 是 intentional no-op；实际工作在 metadata bind 时由 `prepare_layerwise_step()` 准备，在逐层 hook 和接收线程中提交/执行。它还包含首层/滚动 prefetch、相邻层合并、事件等待和 rank barrier。只修改普通 worker 的 `start_load_kv()` 不会覆盖该路径，新增通信也不能破坏这些提交顺序。
- 这两条路径不能因函数名相同就视为已经覆盖。初版可以显式回退，但最终设计说明必须列出“已去重”和“仅无回归”的精确矩阵。

### 2.6 TP mismatch 的实际边界

[cache_config.py](https://github.com/vllm-project/vllm-ascend/blob/03315a71d32fb907319d6d330d5d217fc09376f7/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/cache_config.py) 的 `infer_tp_mismatch_info()` 只有在以下条件同时成立时启用：

- P/D TP 不同；
- 非 MLA；
- 非 hybrid；
- head 数不少于 effective TP 且可整除。

因此，MLA read dedup 不应进入 `_load_kv_tp_mismatch()`。该函数为非 MLA 展开 sub-key 和 strided head 目的地址，具有独立语义。验收应至少覆盖：

1. MLA 配置不错误进入 mismatch 专用读取。
2. 非 MLA mismatch 仍走原路径，且不会因全局 `use_mla`/`put_step` 判断或新集合通信发生分叉。
3. 如果未来支持非 MLA replica 去重，需另行处理 mismatch 的 producer/consumer key 映射，不属于本次 MLA 最小实现。

---

## 3. 正确性不变量与性能账目

### 3.1 正确性不变量

设：

- `r`：TP rank；
- `i`：请求内绝对逻辑 block/chunk index；
- `s`：该 block 的一个物理传输段；
- `K[i]`：池对象 key；
- `A[r,i,s]`：rank `r` 本地目的地址；
- `D_ref[r,i,s]`：原全量 GET 成功后该地址上的字节。

去重完成后必须满足：

```text
对于所有需要恢复的 r、i、s：
cache_after[A[r,i,s] : A[r,i,s] + size(i,s)] == D_ref[r,i,s]
```

同时满足：

1. 在成功的去重路径上，每个 `K[i]` 只由规定的 owner 读取一次；不重读、不漏读。失败回退是独立的新一轮原路径读取，不计入健康路径流量。
2. 通信中的顺序只影响内部交换格式，不改变池对象格式；所有 rank 对 segment 顺序和长度有一致解释。
3. 目标范围之外的 guard bytes、其他 block、其他 group 和其他层不被覆盖。
4. 任一关键步骤失败时，没有 rank 把半恢复 cache 当作成功结果交给 attention。
5. 所有参与 rank 最终得到一致的请求成功/失败结论，并保留原 invalid-block、lease、finished/failed 通知语义。

### 3.2 必须区分的四类 I/O 指标

设单 rank 原需恢复总字节数为 `S`，TP 为 `N`：

| 指标 | 原路径 | 单 leader + 分发 | 对称分片 + all-gather |
| --- | ---: | ---: | ---: |
| 组内池读逻辑字节 | `N × S` | `S` | `S` |
| 每请求/group 的 backend GET 调用 | 每 rank 都有 | 仅 leader 有 | 每 rank 仍有 |
| 每 rank GET key 数 | 全量 | leader 全量，其余 0 | 约 `1/N`，余数分片不严格相等 |
| 组内逻辑分发的数据量 | 0 | 约 `(N-1) × S` | 约 `(N-1) × S` |
| 新增本地打包/回写 | 0 | 存在 | 存在 |

表中通信量是逻辑账目，不等于特定 HCCL 算法的实际链路字节。实际流量需用 HCCL/设备指标或受控微基准验证。

**结论：** “总池读字节降为 `1/N`”不能推出“GET 调用次数降为 `1/N`”，也不能推出端到端延迟一定下降。

### 3.3 临界路径成本模型

原路径每个 rank 并发执行全量 GET，并直接写最终 cache。新路径至少增加：

```text
T_new = T_pool_read_reduced
      + T_pack
      + T_collective
      + T_writeback
      + T_metadata/status
      + T_synchronization
```

- **Leader 方案：** 远端全量 GET 仍在单 rank 临界路径上；收益主要来自消除池并发竞争和总流量，而不是缩短一次全量对象读取本身。
- **对称分片：** 每 rank 的池读长度下降，但小批量 GET 可能降低 backend 效率，同时所有 rank 都承担打包、通信和回写。
- **小前缀：** 固定集合通信、地址计划、kernel launch 和 host/device 同步占主导。
- **长前缀：** 池带宽、HCCL 带宽、NPU 本地拷贝带宽及三者能否 overlap 决定收益。

所有性能报告统一使用 `delta_ms = baseline_ms - new_ms`，正数表示改善，避免正负号歧义。

---

## 4. 关键约束分析

### 4.1 去重资格必须按数据复制关系判断

`put_step == tp_size` 是典型 MLA 的必要代理条件，但不能替代完整约束：

- 当前 TP 通信组内必须确实需要相同的完整逻辑 KV。
- key namespace 中的 DCP、PP、group、cache role/family 等维度必须一致或明确隔离。
- KVPP、DCP、PCP、align-state、shared-cache、hybrid 多 group 要逐项证明，不满足时走原路径。
- 通信组必须是对应的 TP replica 组，不能误用包含 DCP/PCP/PP 的更大通信组。
- 非 MLA 的 `put_step < tp_size` 也存在同 head replica 重复读，但不同 head shard 不能合并；本次只需保证非 MLA 无回归，泛化应另立任务。

### 4.2 各 rank 必须对集合通信有一致控制流

新增 broadcast/all-gather 后，以下本地差异都可能造成挂死或错配：

- 某 rank 的 `LoadSpec` 不可读或 key 列表为空；
- 某 rank 的本地 prefix 命中长度、load mask 或 tail 边界不同；
- 某 rank 地址解析、计划校验或 backend GET 提前失败；
- block 数小于 TP，出现空分片；
- 多 group 中仅部分 rank 进入某 group；
- 异步队列中请求顺序不同，或一个接收线程异常退出。

实现必须先把“是否进入、请求/group 标识、块数、段数、字节数、交换格式”形成全组一致契约。任何预期内的本地失败都不能直接 `return` 而跳过其他 rank 已进入的集合通信。

### 4.3 KV 物理布局不是一整段连续内存

[cache_layout.py](https://github.com/vllm-project/vllm-ascend/blob/03315a71d32fb907319d6d330d5d217fc09376f7/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/cache_layout.py) 的 `GroupBufferLayout` 给出了 base address、block length、block stride 和 segment 的描述模型，但当前仓内没有生产调用方。活动读链路使用 [token_database.py](https://github.com/vllm-project/vllm-ascend/blob/03315a71d32fb907319d6d330d5d217fc09376f7/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/token_database.py) 中的同类地址逻辑；实施时不能只改 `cache_layout.py`。一个 key 可跨多层和多个 cache component。

需要处理：

- 物理 block ID 非连续；scheduler 逻辑 block 与 kernel physical page 可能不同。
- MLA latent/rope、不同层、不同 backing storage 之间存在边界或 gap。
- full block 与 partial block 的段范围不同；零长段、tail 和 load mask 不能写越界。
- 相邻 component 可能被 backend 合并成物理页描述，padding 不属于池 payload。
- 通信交换可以选择 segment-major 等内部格式，但不得无意改变池对象既有格式；若改池格式，读者/写者版本兼容和 cache namespace 将成为额外的大改动。

### 4.4 裸地址到 tensor/view 的映射必须安全

现有读计划主要暴露裸地址，而 torch/HCCL 操作需要 tensor。实现需要：

1. 在 cache 注册时保留可靠的 storage/region 元数据，避免热路径反复扫描和重建 view。
2. 校验 `[addr, addr+size)` 或整个 stride span 位于同一合法 storage 内。
3. 正确处理 byte offset、`storage_offset`、dtype 宽度、非连续 tensor 和空 tensor。
4. 不能跨 storage 使用 `as_strided`，不能假定地址差永远等于固定 stride。
5. 普通注册的 `scale == 1`/连续物理页快路径没有单独证明任意未知非连续 view 都可按 `numel()` 安全展平；新增 staging/scatter 必须补充等效的页内连续性校验，不能扩大原路径适用假设。
6. copy plan 缓存至少由 layout、实际 block IDs、segment 表和分片规则共同决定；不能只按 block 数缓存地址计划。

现有 [shared_layout.py](https://github.com/vllm-project/vllm-ascend/blob/03315a71d32fb907319d6d330d5d217fc09376f7/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/shared_layout.py) 的 `_mla_components()` 已在校验 N1D shape/stride 后使用 `as_strided` 表达 scheduler block 与 kernel page 的关系，可作为布局校验参考；但它属于 shared-pool 的已注册 view，不能直接替代传统 bulk 路径的裸地址边界检查。

地址无法安全解析时应按设计回退原读路径，且回退不能造成集合通信分叉。

### 4.5 Staging buffer 与 backend 内存注册

当前 GET 直接写已注册 KV cache。若改为先 GET 到连续 staging：

- 需要确认 Mooncake/MemCache 对该 buffer 的注册、设备属性和对齐要求。
- 新分配 NPU buffer 不必然已注册到池数据面。
- host/device 混合读取的 memory location 语义必须保留。
- 若 staging 不可注册，只能先 GET 到原 cache 再打包，或扩展 backend/注册流程；这两种方案成本不同。

所有方案必须报告额外 HBM/Host 内存。leader 方案的连续 buffer 接近 `S`；all-gather 还需要接收完整逻辑数据的空间。buffer 复用必须受并发请求和异步未完成操作约束，不能覆盖仍在使用的数据。

### 4.6 通信形状、变长和空分片

- `all_gather_into_tensor` 要求可匹配的输入/输出形状；`N` 不整除 block 数时各 shard 长度可能不同。
- 可采用 padding + 长度表，但 padding 不能写入 cache，且要控制无效通信和脏数据。
- 若依赖本地推导长度，必须证明所有 rank 的 size table 一致；否则需交换长度/计划指纹。
- 长度或状态的 `.item()`/D2H 读取会引入同步，不能每个 rank、每个 segment 各做一次。
- 空分片 rank 仍必须参加相应集合通信。
- broadcast 同样需要所有 rank 预先知道接收形状和有效字节范围。

### 4.7 NPU stream、HCCL 与 attention 的完成顺序

正确顺序至少为：

```text
block zeroing / 前序 cache 操作
  -> leader 或本地 shard GET 完成
  -> pack 完成
  -> HCCL 分发完成
  -> 本地回写完成
  -> attention 可读 / 请求完成通知
```

约束：

- `async_op=False` 或“函数已返回”不能未经验证就当作所有设备工作已经完成。
- 需要明确 current stream、backend 拷贝 stream、HCCL stream 之间的 event/wait 关系。
- 不应以全设备 `torch.npu.synchronize()` 作为最终热路径方案；它可能串行化无关工作并掩盖真实成本。
- 设备 tensor 的 `.item()` 会产生 D2H 同步；状态归约和长度读取需要纳入性能测量。
- 异步和 layerwise 下还要保证集合通信序列、prefetch 深度和 buffer 复用不冲突。

### 4.8 失败、回退与完成通知

需要覆盖 `None`、状态列表过短/错位、部分 key 非零、backend 抛异常、地址计划失败、集合通信失败和回写失败。

推荐把过程拆成：

1. **本地计划预检：** 尽量在进入集合通信前排除确定性布局错误。
2. **全组参与的数据/状态交换：** 本地 GET 失败也必须按协议参加。
3. **全组一致结论：** 所有 rank 一起提交成功或进入原全量读/失败路径。
4. **原语义收尾：** 保留 invalid block、失败请求、lease 释放和 finished/failed 通知。

回退全量读可能覆盖已经写入的部分 shard，这是可接受的恢复手段，但必须重新执行完整状态检查，不能因第一次部分成功而跳过失败记录。HCCL 自身致命失败或进程退出无法保证优雅回退，应明确列为服务级异常，而不是宣称“任何失败都能恢复”。

### 4.9 配置与回退开关受仓库规则约束

当前贡献规则原则上禁止新增环境变量。若需要用户可配置的开关，应优先使用 typed additional config，说明现有 connector 配置为何不能覆盖，并补类型校验和文档。

因此不能照搬 PR #19786 新增的 `VLLM_ASCEND_KV_POOL_READ_DEDUP*` 环境变量。回退应满足：

- 关闭后精确进入原 GET、错误处理和统计路径；
- 不依赖各 rank 动态独立切换；
- 不需要改变池内已有数据格式；
- 能通过日志/指标确认实际走了 dedup、原路径或 collective fallback。

---

## 5. 候选方案与选择门槛

### 5.1 方案 A：单 leader GET + broadcast（任务书的直接实现）

```text
所有 rank 构造一致读计划
  -> leader 对所有 key 执行 GET，写入自己的 cache
  -> leader 按约定格式打包
  -> TP broadcast
  -> 每个非 leader 回写自己的 cache；leader 保留已读数据
  -> 全组完成/失败一致
```

优点：

- 严格满足“仅一个 rank 取数”。
- GET 调用数、key 数和池读字节都可直接达到任务书预期。
- 读结果来源单一，失败归因和逐字节对拍较直观。

代价：

- 全量 GET、全量打包集中在 leader，其他 rank 等待。
- 非 leader 要回写全量数据；新增本地拷贝可能很大。
- 固定 rank 0 容易形成热点；可按请求或层轮转 leader，但必须保持全组一致。

### 5.2 方案 B：对称 block 分片 GET + all-gather

优点：

- 总池读字节同样降为约 `1/N`。
- 池读和打包负载分散到所有 rank；池是共享瓶颈时可能优于单 leader。
- 每 rank 只需回写其他 rank 的 shard，而非 leader 方案的非 leader 全量回写。

代价：

- 每 rank GET 调用次数不减少，小 shard 可能增加固定开销并降低 backend 批量效率；这是需要测量和优化的成本，不是方案准入问题。
- 变长 shard、padding、状态和空分片处理复杂。
- 仍需要完整接收缓冲、打包和 strided 回写。

### 5.3 方案 C：backend/数据面直接支持多目的地或跨 rank 拉取

可能形式包括：一次池读写多个已注册 rank 地址、rank 间 RMA/P2P 拉取，或自定义通信与回写融合。

优点是有机会消除中间打包和一次本地回写；缺点是需要处理跨进程地址注册、内存可见性、传输层能力、错误协议和后端适配，改动面最大。

**定位：** 只有在 A/B 的真实 profile 证明打包或回写是无法通过现有算子解决的主要瓶颈后，才进入该方案。不能作为第一版默认假设。

### 5.4 建议的决策方式

1. 先建立共用的读计划、正确性对拍、指标和回退框架，不预设 A 或 B 优先。
2. A、B 以同等候选身份做可运行原型，在相同环境和负载下比较真实临界路径，而不是只比较池流量。
3. 用统一微基准测出 pack、collective、writeback、sync 和 backend 小批量效率；同一算法至少比较两种关键操作序列，避免把某个实现的缺点误判为算法缺点。
4. 根据 TP、序列长度、backend、物理布局和实测交叉点选择方案；必要时可按受支持场景选择不同策略，但必须有清晰且可验证的边界。
5. 不为尚未证明的收益引入永久双路径和复杂自动调参；实验开关在方案收敛后清理或转为受控配置。

---

## 6. 底层拷贝与算子工作拆解

### 6.1 先验证现有能力

| 能力 | 需要验证的内容 | 不能假定的事项 |
| --- | --- | --- |
| 连续 `copy_` | pack 到连续 send、连续接收到连续 staging | host 时间不等于设备完成时间 |
| strided view + `copy_` | 等间距 block/segment 的批量回写 | NPU 上一定高效、支持所有 span/alignment |
| 批量 tensor copy | 非等间距或多 storage 段减少 launch 数 | 私有/可选 API 在所有 torch_npu 版本均可用 |
| CANN batch memcpy | 地址列表、方向和批大小是否匹配 | 可直接用于任意 D2D 地址、无需注册或无对齐限制 |
| HCCL broadcast/all-gather | 真实数据时间、stream 语义、不同 TP/消息大小 | enqueue 耗时就是通信耗时 |
| 现有 `as_strided` 布局辅助 | 是否可复用已验证的 cache view 构造 | 可以跨 backing storage 或忽略 gap |
| backend multi-buffer/range GET | 复用远端对象到本 rank 多个非连续目的地址的既有能力 | 不能因此假定具备跨 rank 分发能力；当前没有该语义 |

### 6.2 何时才需要新增/修改算子

满足以下至少一项，并且有 profile 证据时，进入自定义算子设计。profile 不等完整方案开发后才做，而是在原型阶段通过微基准尽早识别拷贝和 launch 瓶颈：

1. 非连续回写占端到端主要成本，现有 strided/batch copy 已无法达到目标。
2. 大量小拷贝的 launch 固定开销是主因，需要按 copy plan 融合成一次或少量 kernel。
3. 目标布局不能被现有 view 安全表达，但可用明确 descriptor 表达。
4. 通信输出可直接写最终非连续 cache 的能力确实必要，且 HCCL/backend 接口允许扩展。

### 6.3 若需要融合拷贝算子，最小接口语义

输入应包含连续源 buffer、目标 storage/view、每段有效字节、block/segment stride 和数量；输出是原 KV cache 的就地更新。要求：

- 以 byte 或明确 dtype 为单位，禁止越界和跨 storage；
- 支持空段、余数 shard、非对齐地址和多 cache component；
- 在指定 stream 上执行，不隐式全设备同步；
- 有 CPU 参考实现、NPU 逐字节测试和 guard-byte 越界测试；
- 有独立 operator benchmark，再接入端到端 benchmark；
- 若采用 Triton/TileLang，还需处理 JIT 特化、预热、兼容设备和对应注册/测试要求。

“HCCL + 回写”的跨通信融合不是普通本地拷贝 kernel，不能直接假设用 Triton/TileLang 就能完成。

### 6.4 同名算法也必须按具体操作序列评估

“对称分片 + all-gather”只描述逻辑数据流，并不唯一决定性能。以下实现差异都必须进入原型和 profile：

| 设计点 | 需要比较的实现选择 | 主要影响 |
| --- | --- | --- |
| shard 划分 | 绝对 index stride、连续 block 区间、按 pool 放置感知的划分 | 各 rank 字节均衡、backend key 局部性、目的地址规则性 |
| pack 顺序 | block-major、segment-major、physical-page-major | 源/目的连续性、copy 次数、交换格式复杂度 |
| pack 算子 | 逐段 `copy_`、strided view、批量 copy、融合 kernel | kernel launch 数、D2D 带宽、地址校验成本 |
| 回写算子 | 逐 block、逐 segment、等间距 strided copy、非规则 batch/fused copy | 小拷贝开销、HCCL 接收数据到最终 cache 的成本 |
| 通信组织 | 单消息/多消息、padding、对齐、按 group 或 layer 合并 | HCCL 固定开销、有效带宽、额外流量 |
| 流水方式 | 串行 pack→gather→writeback、按 chunk 分层流水 | 池读、HCCL 和本地拷贝能否 overlap |
| buffer | 每次分配、按请求复用、按 worker 有界复用 | 分配开销、HBM 峰值、碎片和并发安全 |
| 同步 | 全设备同步、`.item()`、event/stream wait、延迟状态读取 | host 阻塞、设备空泡和正确性 |

每个候选实现必须能列出下面的执行清单，并据实测量：

```text
阶段 | 输入/输出布局 | 算子或 API | 调用数 | 有效字节 | stream/event | 完成等待
GET  | pool → 本地目的地址 | backend GET | ... | ... | ... | ...
pack | cache → send buffer | ... | ... | ... | ... | ...
通信 | send → receive | HCCL ... | ... | ... | ... | ...
回写 | receive → cache | ... | ... | ... | ... | ...
```

没有这份清单，就不能把两个实现的性能差异简单归因于“leader 不如对称分片”或“all-gather 没有收益”。同样，也不能仅凭减少 kernel 数量推断更快；必须同时验证每次 kernel 的实际效率、启动开销和同步成本。

---

## 7. 端到端任务拆解

### P0：冻结基线并补齐测量

- 锁定 vllm 与 vllm-ascend 配对 commit、CANN/torch_npu、模型、backend、传输介质和硬件。
- 固化原路径 GET 次数、key 数、segment 数、实际读字节、`start_load_kv` 耗时和端到端延迟。
- 扩展现有 [metrics.py](https://github.com/vllm-project/vllm-ascend/blob/03315a71d32fb907319d6d330d5d217fc09376f7/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/metrics.py) 的统计：当前已有 GET 耗时/key 数，但缺少 pack、exchange、writeback、sync、pool bytes 和 fallback 分类。
- 所有计时区分 host enqueue 与设备完成；不在指标 label 中引入 request ID 等高基数字段。

### P1：建立统一、可校验的读计划

- 从现有 key/address/size 构造中导出逻辑 index、group、segment、owner 和本地 destination 的对应关系。
- 明确绝对逻辑 index 与物理 block ID 的区别。
- 对同步与异步复用同一计划构造，避免两份逻辑漂移。
- 对 TP 组资格、布局、shape、空计划和 rank 一致性做预检。
- 默认不改 scheduler/lookup；只有确定性信息不足时才扩展 metadata。

### P2：候选原型 A——leader GET + broadcast

- 确定 leader 选择及是否轮转。
- leader 复用原 backend GET 和已注册 cache 地址。
- 实现 pack、广播、非 leader 回写和 leader 本地保留。
- 建立 stream/event 依赖及全组状态协议。
- 保留原失败、invalid block 和请求完成语义。

### P3：完成底层数据面优化

- 将地址到 view 的解析和 copy plan 构造移出可复用热路径。
- 实现有界 buffer 复用和余数/空 shard 处理。
- 对连续、等间距 stride、非规则地址分别选择已验证的批量实现。
- 采集分段 profile，决定是否需要自定义算子；不以算子数量减少本身作为收益证据。

### P4：候选原型 B——对称分片 GET + all-gather

- 在相同计划、指标和测试下实现 shard GET + all-gather，与 A 同等参与选择。
- 同时记录 GET 调用不变、key/bytes 下降的事实。
- 与 leader 比较 TP=2/4/8、16K/64K 及小前缀固定开销。
- 至少比较 stride/连续区间分片、不同 pack 顺序和不同回写算子组合，避免只验证一种具体操作实现。

### P5：处理各执行路径

| 路径 | 最小必做 | 若纳入去重收益范围，还需完成 |
| --- | --- | --- |
| 同步 non-layerwise | 完整实现与真机验证 | 本任务主路径 |
| `load_async=True` | 显式 guard，原队列/完成/失败语义不变 | 全组队列顺序、通信序列、buffer 生命周期、异步失败传播 |
| layerwise | 显式 guard，prefetch/barrier 不回归 | 每层 owner、prefetch 与 HCCL overlap、逐层 buffer 和事件 |
| shared-pool | 不误进传统 bulk dedup | 在 `SharedPoolTransfer`/`MemcacheStoreLayoutIO` 上单独设计 |
| TP mismatch | 非 MLA 专用路径不进入 MLA dedup | 只有需求明确要求时才扩展 sub-key 跨 TP 去重 |
| 非 MLA | 原读路径和性能无回归 | GQA replica 泛化另立任务 |

### P6：配置、回退和可观测性

- 决定默认策略和配置入口，遵守 additional-config 规则。
- 增加 dedup attempted/succeeded/fallback、每 rank GET 调用/key/bytes、分发和回写耗时。
- 日志能定位 leader/shard、group、块数和失败类别，但不逐 key 打印热路径日志。
- 验证关闭开关后与原路径行为一致。

### P7：测试、性能与交付

- 先完成 CPU 计划/状态 UT，再完成真实 NPU 集合通信和拷贝测试。
- 完成 Issue 指定 TP/长度/端到端矩阵，并记录所有负收益。
- 设计说明包含动机、数据流、布局、错误协议、风险、回退和实测边界。
- PR 前执行格式/lint、相关 UT 和对应 NPU E2E；新增 PR E2E 文件时同步 CI 元数据。

---

## 8. 测试与验证矩阵

### 8.1 CPU 单元测试

优先扩展 [tests/ut/distributed/ascend_store/](https://github.com/vllm-project/vllm-ascend/tree/03315a71d32fb907319d6d330d5d217fc09376f7/tests/ut/distributed/ascend_store) 现有测试，不复制已有覆盖。

| 类别 | 必测行为 |
| --- | --- |
| ownership | 绝对逻辑 index、本地前缀过滤后不漂移、余数 block、物理 block ID 不连续 |
| 字节映射 | 多层、多 component、partial、零长段、gap、不同 size 的逐字节一致性 |
| 边界 | block 数为 0、1、小于 TP、等于 TP、不能整除 TP；空 shard 仍参与协议 |
| 状态 | `None`、短结果、部分非零、backend raise、单 rank 失败的全组一致处理 |
| guard | 非 MLA、DCP/PCP/KVPP、TP mismatch、async、layerwise、shared-pool 不误进 |
| buffer | 复用不污染有效字节、padding 不回写、容量增长有界、并发生命周期不重叠 |
| 兼容性 | 原 invalid-block、finished/failed、partial-hit 和多 group 语义保持 |

CPU fake collective 只能验证计划和字节映射，不能证明真实 HCCL/NPU 正确性。

### 8.2 NPU/HCCL 与算子测试

- TP=2/4/8 的真实 broadcast/all-gather，覆盖空 shard 和不等长消息。
- 对 pack、strided copy、批量 copy 和回写做逐字节对拍及 guard-byte 检查。
- 验证 current/backend/HCCL stream 的依赖，不通过额外全设备同步“碰巧通过”。
- 注入单 rank GET 失败、空列表和异常，确认无挂死、无部分成功通知。
- 多请求连续执行，检查集合通信顺序和 buffer 复用。
- 覆盖目标 dtype、对齐方式和 16K/64K 对应的真实消息规模。
- 记录 NPU 型号、卡数、TP/CP/PCP/DCP/PP、CANN、torch_npu 和拓扑。

### 8.3 端到端功能矩阵

| 维度 | 最小集合 |
| --- | --- |
| 模型 | 至少一个真实 MLA 配置；一个非 MLA 回归；一个小型 MLA 可用于高频 TP 矩阵 |
| TP | 2、4、8 |
| 序列 | 16K、64K；另加小前缀和不能整除 TP 的长度用于边界分析 |
| 路径 | 同步主路径；async/layerwise/shared-pool 至少做无回归；若宣称支持则做完整收益验证 |
| 后端 | 目标 backend 全量验证；其他 backend 明确标注已测、仅 guard 或未测 |
| 拓扑 | 普通 MLA；TP mismatch 非 MLA 回归；DCP/PCP/KVPP 按 guard 逐项验证 |
| 结果 | KV payload 逐字节一致、请求状态一致、模型输出作为次级检查、无损坏 block |

### 8.4 性能运行规则

1. 先写池再测读，确认每 rank 的外部 hit token/block 数符合预期；命中为 0 的运行无效。
2. 关闭或清理本地 prefix cache，避免本地 HBM 命中抢占外部池读取。
3. baseline 与新实现使用相同 prompt、block size、模型、backend、并发和输出长度。
4. 预热后逐波记录；既往池化性能测试中首波不稳定，应丢弃预热波并报告正式波次的 p50/p90 或均值及方差。
5. 每点同时给出：
   - 每 rank 与组内 GET 调用数、key 数、segment 数、池读字节；
   - pack、GET、HCCL、writeback、sync 的设备侧耗时；
   - `start_load_kv` 总耗时、端到端请求延迟和吞吐；
   - dedup 成功/fallback 次数、额外 HBM/Host 占用。
6. 16K/64K 之外保留小前缀，防止只展示有利档；负收益也必须报告。
7. 对称分片若使每 rank GET 调用数不变，应在结果中明确写出，不能用 key 数下降替代调用数验收。

---

## 9. 对 PR #19786 的独立审查结论

### 9.1 可借鉴内容

- 用确定性 shard + `all_gather` 降低总池读量的实验思路。
- 将本地失败状态随交换载荷传播，避免一个 rank 提前回退、其余 rank 永久等待。
- 识别非连续回写可能成为真正瓶颈，并尝试 segment 级 stride copy。
- 使用有界长度缓存、buffer 复用、余数 shard 和逐字节对拍等工程实践。
- 自报告了 TP=2/4/8、16K/64K 和失败注入数据，可作为设计实验的参考。

### 9.2 不能直接视为完成方案的原因

1. **方法本身可接受，但不代表该类方案的最优实现。** 对称分片符合已经确认的去重目标；仍需审查它的分片方式、pack 顺序、HCCL 消息组织、strided 回写、同步和 buffer 管理，不能用现有数据否定其他实现细节，也不能用算法名称证明性能。
2. **覆盖范围：** PR 自己说明仅覆盖 `load_async=False` 且非 layerwise 的同步路径；TP mismatch、非 MLA、部分 device 后端和吞吐仍需补证据。
3. **性能不是普遍正收益：** 其自报结果随 TP、长度和本地池带宽变化，不能据此默认全场景开启，也不能外推到其他 backend/硬件。
4. **测试层级有限：** 新 UT 主要是 CPU tensor 与模拟 collective，不能证明真实 NPU stride copy、HCCL stream、异步顺序和多请求稳定性。
5. **热路径同步需复核：** 实现中包含设备同步及状态 `.item()` 等开销，必须以当前 main 和设备 profile 重新评估，而非沿用作者分项结论。
6. **配置不合当前规则：** 新增环境变量的方式与当前仓库“优先 typed additional config、原则上禁止新环境变量”的规则冲突。
7. **基线已变化：** 当前 main 已包含 shared-layout、shared-pool、layerwise 和错误处理演进，需要重新适配，不能直接套用旧 diff。

以上不是对 PR 正确性的最终否定，而是说明它只能提供候选设计与实验线索，不能替代本任务自己的端到端设计和验收。

---

## 10. 风险与决策门

| 风险 | 后果 | 进入下一阶段的条件 |
| --- | --- | --- |
| 把 follower 跳过 GET 当作去重 | follower cache 未恢复 | 已有完整分发和本地回写设计 |
| 各 rank 集合通信控制流不一致 | 挂死、跨请求错配 | 有计划一致性、空分片和失败协议测试 |
| 物理地址/stride 假设错误 | 越界或静默写错 KV | storage 边界、guard byte、非连续 block 测试通过 |
| stream 依赖不完整 | attention 读到旧值或半包数据 | NPU 真机事件/压力测试通过 |
| 只看池流量 | 端到端反而退化 | 分段 profile 与端到端数据共同支持方案 |
| staging 未注册或无限增长 | GET 失败、OOM、内存碎片 | 后端注册验证和有界生命周期证明 |
| 用 CPU UT 代替 NPU 验证 | 真实 HCCL/算子问题漏检 | TP=2/4/8 真机证据齐备 |
| 默认开启退化路径 | 小前缀/低 TP 回归 | 默认策略经完整矩阵和维护者确认 |
| 改动池对象格式 | 新旧读写不兼容 | 默认禁止；若必须改，另做版本与 namespace 设计 |

---

## 11. 完成定义（DoD）

只有以下项目全部有可追溯证据，才能宣称任务完成：

- [ ] 已记录去重方法不受限这一范围结论，并明确最终选择、TP mismatch、async/layerwise 的覆盖口径。
- [ ] 远端读取责任、TP 分发、本地回写、stream 完成和错误协议形成同一份设计。
- [ ] MLA 各 rank KV payload 与原路径逐字节一致，且目标外内存未被修改。
- [ ] TP mismatch 与非 MLA 无回归；所有不支持路径有明确 guard，而非隐式行为变化。
- [ ] 同步主路径在真实 NPU TP=2/4/8 下通过；宣称支持的其他路径也有对应真机证据。
- [ ] GET 调用、key、segment、池读字节分别统计，没有混用指标。
- [ ] 16K/64K 的端到端延迟和分段成本已报告，小前缀与负收益未隐藏。
- [ ] 是否新增算子由 profile 决定；若有算子，独立准确性和性能测试齐备。
- [ ] 失败注入无挂死、无半恢复成功，invalid-block/finished/failed 语义保持。
- [ ] 有受控回退方式、可观测性和额外内存说明，配置方式符合当前仓库规则。
- [ ] PR、设计说明、单测、E2E/性能日志、风险与回退路径完整，并能追溯到具体 commit 和运行记录。
