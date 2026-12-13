# 05. Data Parallel 如何做请求级并行？

源码位置：

- `vllm/config/parallel.py`
- `vllm/config/vllm.py`
- `vllm/distributed/parallel_state.py`
- `vllm/forward_context.py`
- `vllm/v1/engine/async_llm.py`
- `vllm/v1/engine/input_processor.py`
- `vllm/v1/engine/core_client.py`
- `vllm/v1/engine/core.py`
- `vllm/v1/engine/coordinator.py`
- `vllm/v1/engine/utils.py`
- `vllm/v1/executor/`
- `vllm/v1/worker/gpu/dp_utils.py`
- `vllm/v1/worker/dp_utils.py`
- `vllm/v1/worker/gpu_worker.py`
- `vllm/v1/worker/gpu/model_runner.py`

本问题关注：Data Parallel 在 vLLM V1 中如何把请求分给不同 DP replica；每个 DP replica 内部如何继续使用 TP / PP / PCP / DCP / EP；EngineCore、Executor、Worker、DP coordinator 如何协同；以及 DP 下 SchedulerOutput、KV cache、batch padding、cudagraph、load balancing、MoE wave coordination 分别在哪里处理。

---

## 1. 一句话回答

Data Parallel 是请求级并行：

```text
多个模型 replica 同时存在；
不同请求 / batch 被分发到不同 replica；
每个 replica 内部可以再使用 TP / PP / EP / CP 完成单个请求的模型计算。
```

在 vLLM V1 里可以把 DP 分成两层理解：

```text
请求路由层：
  前端 / EngineCoreClient 选择某个 DP engine，把请求发给它。

模型执行层：
  每个 DP engine 内部有自己的 Scheduler、Executor、Worker、KV cache、InputBatch。
```

一句话记忆：

```text
DP 是“不同请求给不同模型副本跑”；TP / PP / CP 是“一个副本内部怎么一起跑一次 forward”。
```

---

## 2. 本文要回答的问题

```text
DP replica 如何定义？
DP 和 TP / PP / EP / CP 的边界是什么？
Scheduler 是全局调度还是每个 DP rank 独立调度？
请求如何被路由到某个 DP rank？
internal LB / external LB / hybrid LB 有什么区别？
MoE DP 为什么还需要 wave coordination 和 dummy batch？
DP 下 KV cache 是否 replica-local？
SchedulerOutput / ModelRunnerOutput 在 DP 下如何归属？
GPUModelRunner 为什么还要跨 DP 同步 batch descriptor 和 padding？
```

---

## 3. 最小主链路

DP 请求执行链路可以压缩成：

```text
AsyncLLM.add_request(..., data_parallel_rank=None/指定值)
  → InputProcessor.process_inputs()
      → EngineCoreRequest(data_parallel_rank=...)
  → EngineCoreClient
      → DPAsyncMPClient / DPLBAsyncMPClient
      → 选择目标 DP engine
  → 目标 EngineCoreProc / DPEngineCoreProc
      → 本 replica 的 Scheduler.schedule()
      → 本 replica 的 Executor.execute_model(SchedulerOutput)
      → 本 replica 的 Worker / GPUModelRunner
      → 本 replica 的 KV cache / InputBatch / attention metadata
      → ModelRunnerOutput
  → Scheduler.update_from_output()
  → EngineCoreOutputs
  → OutputProcessor
  → 用户输出
```

这里最重要的是：

```text
SchedulerOutput 是 replica-local 的；
KV cache 是 replica-local 的；
InputBatch 是 replica-local 的；
ModelRunnerOutput 也回到生成它的那个 EngineCore。
```

DP 不是把一个 SchedulerOutput 切成多份给多个 replica，而是每个 DP replica 自己有独立调度器。

---

## 4. DP 和其他并行的边界

### 4.1 TP / PP / CP 是副本内部并行

`ParallelConfig.world_size` 在 `__post_init__()` 中计算为：

```text
world_size = pipeline_parallel_size * tensor_parallel_size * prefill_context_parallel_size
```

external_launcher 下还会再乘 `data_parallel_size`。

也就是说，普通部署中 `world_size` 的语义是单个 DP replica 内部的 `PP × TP × PCP` worker 数。

### 4.2 DP 把这个副本复制多份

`world_size_across_dp` 才把 DP 算进去：

```text
world_size_across_dp = world_size * data_parallel_size
```

因此：

```text
一个 DP replica 内部：TP × PP × PCP
所有 replica 加起来：DP × TP × PP × PCP
```

如果一个请求进入某个 DP replica，那么这个请求的一次 forward 仍然可能由该 replica 内部的 TP / PP / CP ranks 合作完成。

### 4.3 parallel_state 中的 rank 布局

`initialize_model_parallel()` 的注释给了全局 rank 维度顺序：

```text
ExternalDP x DP x PP x PCP x TP
```

它构造的主要 group 是：

| group | 维度含义 |
|---|---|
| TP | tensor parallel group |
| ETP | engram tensor parallel group，默认复用 TP |
| PP | pipeline parallel group |
| PCP | prefill context parallel group |
| DCP | decode context parallel group，PCP=1 时复用 TP 维度 |
| DP | data parallel group |
| EP | expert parallel group，MoE 时组合 DP / PCP / TP |
| EPLB | expert parallel load balancing 专用 group |

DP group 的构造在 `initialize_model_parallel()` 中：

```text
all_ranks.transpose(1, 4)
  → reshape(-1, data_parallel_size)
  → 每个 group 横跨 DP 维度
```

这表示：

```text
同一个 TP/PP/PCP 坐标上的不同 DP rank 会组成一个 DP group。
```

elastic EP 下 DP / EP group 用 `_init_stateless_group()` 创建，便于动态扩缩。

### 4.4 EP 和 DP 的关系

`ParallelConfig.data_parallel_size` 的字段说明里明确提到：

```text
MoE layers will be sharded according to the product of
the tensor, prefill-context, and data parallel sizes.
```

所以对 MoE 模型，DP 不只是“多份完全独立副本”这么简单：

```text
MoE expert parallel 会把 expert 维度和 DP / PCP / TP 维度组合起来，
这会带来跨 DP rank 的 collective 约束。
```

这也是为什么 MoE DP 要启用 `DPEngineCoreProc` 和 wave coordination。

---

## 5. DP 相关配置

核心配置集中在 `ParallelConfig`。

### 5.1 data_parallel_size

```text
data_parallel_size：DP replica 总数。
```

如果是 `data_parallel_size = 4`，可以理解为系统中有 4 个 DP engine，每个 engine 有自己的 Scheduler / KV cache / Worker 组。

### 5.2 data_parallel_size_local

```text
data_parallel_size_local：当前进程 / 当前节点本地管理的 DP engine 数。
```

它还有一个特殊值：

```text
0 表示 engine-args 层用它作为 sentinel，说明 DP 是外部指定的。
```

### 5.3 data_parallel_rank / data_parallel_rank_local

```text
data_parallel_rank：当前 DP rank 的全局编号。
data_parallel_rank_local：当前 DP rank 在本地进程 / 节点内的编号，SPMD 模式下才设置。
```

`data_parallel_rank` 会影响：

```text
- EngineCore identity；
- DP process group 初始化；
- GPU local rank 偏移；
- ZMQ handshake；
- 请求路由；
- MoE DP wave 协调。
```

`data_parallel_index` 在 `run_engine_core()` 中先设为传入的 `dp_rank`，即使 dense 模型后来把 `data_parallel_size` 重置为 1，它仍保留原始 DP engine 语义。

### 5.4 data_parallel_backend

```text
data_parallel_backend = "mp" | "ray"
```

它控制 DP EngineCore 的启动方式：

```text
mp：本地 / 多进程启动 CoreEngineProcManager；
ray：通过 CoreEngineActorManager 启动 Ray actor。
```

注意它和 `distributed_executor_backend` 不是一个概念：

```text
data_parallel_backend：DP engine 怎么启动；
distributed_executor_backend：单个 engine 内部 worker/executor 怎么分布式执行。
```

### 5.5 data_parallel_external_lb

```text
data_parallel_external_lb：外部负载均衡模式。
```

典型语义是：

```text
每个 vLLM 实例 / pod 只管理本地 DP rank；
跨 rank 的请求分流由外部 LB 做。
```

该模式只支持在线 MoE 部署；dense 模型应使用多个独立 vLLM 实例，而不是 `--data-parallel-*` 参数。显式给 `vllm serve` 传 `--data-parallel-rank` 时也会隐式进入 external LB。

### 5.6 data_parallel_hybrid_lb

```text
data_parallel_hybrid_lb：混合负载均衡模式。
```

语义是：

```text
节点内：vLLM 自己在本地 DP ranks 之间做 LB；
节点间：外部 LB 负责分流。
```

### 5.7 local_engines_only

`local_engines_only` 是一个派生属性：

```text
local_engines_only = data_parallel_external_lb or data_parallel_hybrid_lb
```

它决定 client 管理范围：

```text
纯 internal LB：client 管理 local + remote EngineCores；
external / hybrid LB：client 只管理本地 EngineCores。
```

### 5.8 offline SPMD 环境变量路径

如果不是通过 engine args 显式指定 DP，`__post_init__()` 会从环境变量读取：

```text
VLLM_DP_SIZE
VLLM_DP_RANK
VLLM_DP_RANK_LOCAL
VLLM_DP_MASTER_IP
VLLM_DP_MASTER_PORT
```

并且源码里限制：

```text
Offline data parallel mode is not supported/useful for dense models.
```

---

## 6. EngineCore 是如何按 DP 拆分的

### 6.1 每个 DP rank 对应一个 EngineCore 进程 / actor

`launch_core_engines()` 根据 DP 配置启动 engine。

它会读取：

```text
dp_size = data_parallel_size
local_engine_count = data_parallel_size_local
local_start_index = data_parallel_rank_local
dp_rank = data_parallel_rank
local_engines_only = external/hybrid LB
```

然后决定：

```text
- 是否启动 DPCoordinator；
- 是否用 Ray actor；
- 当前前端需要和哪些 EngineCore handshake；
- 本地启动哪些 EngineCoreProc。
```

`DPCoordinator` 的启动条件是：

```text
vllm_config.needs_dp_coordinator
and not offline_mode
and dp_rank == 0
```

`needs_dp_coordinator` 对 MoE DP>1 始终为真（即使 external LB，也需要 wave coordination）；对 dense 模型只在 internal / hybrid LB 下为真。

### 6.2 CoreEngineProcManager 启动本地 DP engines

`CoreEngineProcManager` 会为每个本地 DP rank 启动一个子进程。

核心启动参数是：

```text
EngineCoreProc.run_engine_core(
    dp_rank=global_index,
    local_dp_rank=local_index,
)
```

这意味着：

```text
DP rank 是 EngineCore 级别的身份；
EngineCore 内部再创建自己的 Executor / Worker。
```

### 6.3 EngineCoreProc.run_engine_core 如何选择普通 EngineCore 还是 DPEngineCoreProc

核心逻辑是：

```text
data_parallel = data_parallel_size > 1 or dp_rank > 0
parallel_config.data_parallel_index = dp_rank

if data_parallel and model_config.is_moe:
    parallel_config.data_parallel_rank = dp_rank
    engine_core = DPEngineCoreProc(...)
else:
    # Non-MoE DP ranks are completely independent, so treat like DP=1.
    parallel_config.reconfigure_for_independent_dp_rank()
    engine_core = EngineCoreProc(..., engine_index=dp_rank)
```

`reconfigure_for_independent_dp_rank()` 会把：

```text
data_parallel_size = 1
data_parallel_size_local = 1
data_parallel_rank = 0
```

但保留 `nnodes_within_dp` / `node_rank_within_dp`，并保留 `data_parallel_index` 作为原始 DP engine 编号。

这点非常关键。

对 dense 模型来说，DP 更像：

```text
多个独立 EngineCoreProc + 前端请求分流。
```

对 MoE 模型来说，DP 更像：

```text
多个 DPEngineCoreProc + DP process group + wave coordination + dummy step。
```

原因是 MoE / EP 可能存在跨 DP rank 的 collective，不能让某些 DP rank 独自停下来。

---

## 7. 请求如何路由到 DP rank

### 7.1 AsyncLLM.add_request 支持显式 data_parallel_rank

`AsyncLLM.add_request()` 有参数：

```text
data_parallel_rank: int | None = None
```

它会继续传给 `InputProcessor.process_inputs()`。

### 7.2 EngineCoreRequest 会保存 data_parallel_rank

`InputProcessor.process_inputs()` 会校验这个 rank 是否在可管理范围内。

```text
num_ranks = data_parallel_size_local if local_engines_only else data_parallel_size

if data_parallel_rank is not None and not 0 <= data_parallel_rank < num_ranks:
    raise ValueError
```

然后写入请求：

```text
EngineCoreRequest(..., data_parallel_rank=data_parallel_rank)
```

所以：

```text
请求可以显式指定要去哪个 DP rank；
如果不指定，则由 vLLM 的 client LB 选择。
```

### 7.3 make_async_mp_client 如何选择 DP client

`EngineCoreClient.make_async_mp_client()` 会根据 DP 配置选择 client。

```text
if data_parallel_size > 1:
    if data_parallel_external_lb:
        return DPAsyncMPClient(...)
    return DPLBAsyncMPClient(...)
```

含义是：

| 模式 | client 类型 | 路由方式 |
|---|---|---|
| external LB | `DPAsyncMPClient` | 每个 DP rank 一个 client，只面向外部 LB 分到的本地 rank |
| internal / hybrid LB | `DPLBAsyncMPClient` | vLLM 根据各 engine 负载选择 rank |
| DP=1 | `AsyncMPClient` | 单 engine |

### 7.4 DPLBAsyncMPClient 的内部负载均衡策略

`DPLBAsyncMPClient.get_core_engine_for_request()` 会先处理请求亲和性。

```text
if request 已有 in-flight engine:
    复用该 engine（streaming input session affinity）
elif request.data_parallel_rank 不为空:
    使用指定 engine
elif late-interaction pooling 指定了 engine:
    使用指定 engine
else:
    根据 lb_engines 选择 score 最小的 engine
```

评分公式是：

```text
score = max(client_count * inflight, waiting + running)
if waiting:
    score += waiting * 6.0 * max(0.0, kv_cache_usage - 0.5)
```

也就是说：

```text
coordinator 的 waiting + running 快照和本 client 的精确 in-flight 计数取较大值；
KV cache 使用率超过 50% 后，waiting 队列会被额外惩罚；
扫描起点从 client_index 轮转，减少空闲时的固定偏置。
```

选择后还会本地把 waiting count 增加，减少 stats 更新间隔内的倾斜：

```text
current_counts[eng_index][0] += client_count
```

### 7.5 请求发送前会带 current_wave

DP client 在发送请求前会写入：

```text
request.current_wave = self.current_wave
request.client_index = self.client_index
chosen_engine = self.get_core_engine_for_request(request)
```

`request.current_wave` 让被选中的 engine 能判断是否要唤醒其他 paused engine。

engine 收到新请求后如果发现当前不在 running，会自己设置 `engines_running = True`，并向 coordinator 发送：

```text
EngineCoreOutputs(start_wave=self.current_wave)
```

这部分只在 MoE / coordinated DP 场景里特别重要。

---

## 8. Scheduler 是全局调度还是 replica-local 调度

结论：

```text
Scheduler 是每个 EngineCore replica-local 的。
```

`EngineCore.__init__()` 中每个 EngineCore 都会创建自己的：

```text
self.model_executor = executor_class(vllm_config)
kv_cache_config = self._initialize_kv_caches(vllm_config)
self.scheduler = Scheduler(...)
```

这意味着每个 DP rank 有自己的：

```text
- Scheduler
- KV cache manager
- block pool
- prefix cache 状态
- request table
- running / waiting queues
```

`DPCoordinator` 不做真正调度。它只维护：

```text
- 每个 engine 的 waiting / running / kv_cache_usage；
- 当前 request wave；
- engines 是否 running；
- START_DP_WAVE 广播；
- elastic EP 的扩缩容通知。
```

所以不能把 DP 理解成“一个全局 Scheduler 把一个 batch 切给多个 replica”。更准确是：

```text
前端把请求分给某个 EngineCore；
该 EngineCore 自己调度自己的请求。
```

---

## 9. SchedulerOutput / ModelRunnerOutput 在 DP 下的归属

### 9.1 SchedulerOutput 是本 DP rank 的本轮计划

`EngineCore.step()` 的主链路没有因为 DP 改变基本结构：

```text
scheduler_output = self.scheduler.schedule(self._should_throttle_prefills())
future = self.model_executor.execute_model(scheduler_output, non_block=True)
model_output = self._wait_for_output(future)
if model_output is None:
    model_output = self.model_executor.sample_tokens(grammar_output)
engine_core_outputs = self.scheduler.update_from_output(
    scheduler_output, model_output
)
```

这个 `scheduler_output` 只包含当前 EngineCore 所拥有请求的执行计划。

`DPEngineCoreProc` 会覆盖 `_should_throttle_prefills()`，按 `step_counter` 和 `prefill_schedule_interval` 对齐各 DP rank 的 prefill 节奏。

### 9.2 Executor 不负责跨 DP 分发请求

`Executor.execute_model()` 仍然是把一个 `SchedulerOutput` 发给该 EngineCore 内部的 worker ranks。

也就是说：

```text
DP 请求分发发生在 EngineCoreClient → EngineCore 之前；
Executor 处理的是一个 replica 内部的 TP / PP worker 分发。
```

### 9.3 ModelRunnerOutput 回到对应 Scheduler

`GPUModelRunner` 返回的 `ModelRunnerOutput` 会回到同一个 EngineCore 的 Scheduler：

```text
本 replica SchedulerOutput
  → 本 replica Executor / Worker / ModelRunner
  → 本 replica ModelRunnerOutput
  → 本 replica Scheduler.update_from_output()
```

不会出现一个 DP rank 的 `ModelRunnerOutput` 被另一个 DP rank 的 Scheduler 消费。

---

## 10. DPCoordinator 做什么

### 10.1 coordinator 的职责

`DPCoordinator` 的 docstring 已经说明了几个核心职责。

```text
1. 收集每个 DP engine 的 waiting / running queue lengths（以及 KV cache 使用率）；
2. 发布这些 stats 给 frontends，用于 load balancing；
3. 维护 DP request wave 和 engines running 状态；
4. 广播 START_DP_WAVE，让 paused engines 重新进入 running 状态；
5. 处理 elastic EP 的 SCALE_ELASTIC_EP 扩缩容通知。
```

### 10.2 coordinator 何时启动

`launch_core_engines()` 中：

```text
run_coordinator = (
    vllm_config.needs_dp_coordinator
    and not offline_mode
    and dp_rank == 0
)
```

启动时传入：

```text
enable_wave_coordination=vllm_config.model_config.is_moe
```

即 dense 模型的 coordinator 只做 stats 发布，不做 wave coordination；MoE 模型还需要 wave coordination。

启动后会把 coordinator 的 socket 地址写回：

```text
addresses.coordinator_input
addresses.coordinator_output
addresses.frontend_stats_publish_address
```

### 10.3 internal / hybrid LB 才发布 request stats

`EngineCoreProc.__init__()` 里：

```text
internal_dp_balancing = has_coordinator and not data_parallel_external_lb
publish_dp_lb_stats = internal_dp_balancing
```

也就是说：

```text
internal LB：发布 stats；
hybrid LB：发布本地相关 stats；
external LB：不依赖 vLLM 内部 stats 做跨 rank 分流，但 coordinator 仍负责 wave。
```

### 10.4 coordinator 如何发布 stats

`DPEngineCoreProc._maybe_publish_request_counts()` 会从 Scheduler 读取：

```text
counts = self.scheduler.get_request_counts()
stats = SchedulerStats(
    *counts,
    kv_cache_usage=...,
    step_counter=self.step_counter,
    current_wave=self.current_wave,
)
```

然后发给 coordinator。

Coordinator 收到后更新对应 engine 的：

```text
request_counts = [waiting, running, kv_cache_usage]
```

再定期发布给前端：

```text
(engine_req_counts_list, current_wave, engines_running)
```

发布间隔是 `stats_update_interval_ms`（默认 100ms）；stats 没变化时每 5 秒发布一次。wave coordination 开启时，还会等待至少 50ms，让同一 step 的各 rank stats 到齐。

---

## 11. MoE DP 的 wave coordination

### 11.1 为什么 MoE DP 需要 wave

对 dense 模型，每个 DP engine 可以基本独立地跑。

但对 MoE / expert parallel，DP 维度可能参与 expert sharding 和 all-to-all collective。源码里也写明：

```text
Non-MoE DP ranks are completely independent, so treat like DP=1.
```

反过来说明：

```text
MoE DP ranks 不能完全独立停止 / 前进。
```

如果某些 DP rank 没请求、另一些 DP rank 正在跑 MoE collective，就可能出现 collective 不匹配或 hang。因此 vLLM 用 wave 协调所有 DP ranks 的 running / paused 状态。

### 11.2 DPEngineCoreProc 初始化 DP group

`DPEngineCoreProc._init_data_parallel()` 会创建 stateless DP process group：

```text
dp_group, dp_store = parallel_config.stateless_init_dp_group(return_store=True)
self.dp_group = dp_group
self.dp_store = dp_store
```

`ParallelConfig.stateless_init_dp_group()` 使用 gloo，因为 engine process 可能没有 CUDA device。

### 11.3 run_busy_loop 的 DP 特殊逻辑

普通 `EngineCoreProc.run_busy_loop()` 做的是：

```text
process input queue
process engine step
```

`DPEngineCoreProc.run_busy_loop()` 多了几件事。

核心流程：

```text
1. 处理输入队列；
2. 发布 request counts；
3. 执行本地 engine step；
4. 再发布 request counts；
5. 如果本 rank 没执行模型但全局仍在 running，执行 dummy batch；
6. 周期性 all-reduce 判断所有 DP rank 是否都结束；
7. 如果全局结束，发送 wave_complete 并进入 paused。
```

### 11.4 dummy batch 的作用

如果某个 rank 本轮没有 ready request，但其他 DP rank 还在跑，源码会执行：

```text
self.execute_dummy_batch()
```

语义是：

```text
让空闲 DP rank 也进入必要的模型执行 / collective 节奏，
避免 MoE / EP 的跨 rank collective 不匹配。
```

如果本 rank 没有本地未完成请求且 `engines_running` 也为 False，则直接 continue，不执行 dummy batch；睡眠中的 executor 也不执行。

### 11.5 全局 unfinished 状态同步

`DPEngineCoreProc._has_global_unfinished_reqs()` 按 `dp_sync_interval`（默认 16）做一次 DP all-reduce，且 step 1 一定同步。

底层调用：

```text
ParallelConfig.sync_dp_state(
    dp_group,
    has_unfinished=local_unfinished,
    pending_pause=self.pending_pause,
    scheduler_state=self.scheduler.collect_dp_state(),
)
```

`sync_dp_state()` 用一个 2 元（可选追加 scheduler state）tensor 做 SUM all-reduce：

```text
[0] = 本 rank 是否还有 unfinished work
[1] = 本 rank 是否 pending_pause
其余 = 各 rank 的 scheduler state（可选）
```

得到：

```text
has_unfinished_global = 任意 rank 还有工作，或 pause 还没达成共识
pause_consensus = 所有 rank 都 pending_pause
scheduler_states = 各 rank 的 scheduler state
```

`pause_consensus` 成立时会设置 `ignore_start_dp_wave = True`，并清除 `pending_pause`，让 stale 的 START_DP_WAVE 不能把 engine 重新唤醒。

`resume_scheduler()` 还会调用 `ParallelConfig.has_unfinished_dp()`，用 MAX all-reduce 做一次恢复屏障。

### 11.6 START_DP_WAVE 如何唤醒 engines

如果 engines 已经 paused，某个 engine 收到第一个新请求时，如果 scheduler 处于 UNPAUSED，会在 `add_request()` 中：

```text
self.engines_running = True
self.output_queue.put_nowait((-1, EngineCoreOutputs(start_wave=self.current_wave)))
```

Coordinator 收到 `start_wave` 后广播：

```text
EngineCoreRequestType.START_DP_WAVE
```

请求内容为：

```text
(new_wave, exclude_eng_index)
```

`DPEngineCoreProc._handle_client_request()` 接到后：

```text
if not ignore_start_dp_wave:
    当 new_wave >= current_wave 且不是被排除的 engine:
        self.current_wave = new_wave
        self.engines_running = True
```

如果已经达成 pause consensus，`ignore_start_dp_wave=True`，直接丢弃 stale wave。

这就是 DP wave 的完整闭环。

---

## 12. Worker / GPUModelRunner 中的 DP 同步

### 12.1 EngineCore wave 同步不等于 batch descriptor 同步

MoE DP 的 wave coordination 解决的是：

```text
不同 DP rank 是否一起处于 running 状态。
```

但模型执行时还需要解决另一个问题：

```text
不同 DP rank 本轮 token 数不同，cudagraph / ubatching / DBO 如何保持一致？
```

这由 `vllm/v1/worker/gpu/dp_utils.py` 的 `dispatch_cg_and_sync_dp()` / `sync_cudagraph_and_dp_padding()` 处理。

### 12.2 dispatch_cg_and_sync_dp 的入口

`GPUModelRunner.execute_model()` 中：

```text
batch_desc, dp_sync_state = dispatch_cg_and_sync_dp(
    self.cudagraph_manager,
    num_reqs,
    num_toks,
    uniform_tok_count,
    self.dp_size,
    self.dp_rank,
    max_query_len=max_query_len,
    need_eager=is_profile or skip_compiled,
    num_active_loras=num_active_loras,
    parallel_config=self.parallel_config,
    allow_ubatching=...,
    uniform_decode=...,
    allow_skip_drafts=scheduler_output.skip_drafts,
)
```

它发生在：

```text
本地 batch token 数已知；
本地 cudagraph dispatch 已经初步决定；
真正构建 attention metadata 和 forward 前。
```

如果传入了之前同一 batch 的 `dp_sync_state`，可以复用已有协议，不再做 collective。

### 12.3 all-reduce 交换哪些信息

`sync_cudagraph_and_dp_padding()` 构造一个形状为 `[7, dp_size]` 的 CPU int32 tensor。

每个 rank 写入自己的列：

```text
row 0：num_tokens
row 1：desired cudagraph_mode
row 2：uniform_token_count（0 表示 None）
row 3：max_query_len（-1 表示 None）
row 4：是否允许 ubatching
row 5：num_reqs
row 6：是否允许 skip drafts
```

然后对 DP group 的 CPU group 做 SUM all-reduce；如果处于 standalone / `skip_dp_coordination()` 上下文，则只复制本 rank 的列。

### 12.4 同步后的决策

`DPSyncState` 包含：

```text
num_tokens_across_dp
uniform_token_count
max_query_len
eager
num_reqs
skip_drafts
```

规则是：

```text
1. 所有 rank 都没有 token → 返回 num_tokens=0，不做 forward；
2. uniform token count 必须所有 rank 一致，否则置 None；
3. max_query_len 所有 rank 都给定时取最大值；
4. ubatching 必须所有 DP ranks 都同意，且通过 ubatch threshold；
5. cudagraph_mode 取所有 rank 的最小值；
6. 如果 synced_cg_mode != NONE，所有 DP ranks pad 到同一个 token 数；
7. 否则保留各 rank 自己的 token 数，走 eager。
```

### 12.5 num_tokens_across_dp 是什么

`num_tokens_across_dp` 是一个长度为 `dp_size` 的 tensor：

```text
[num_tokens_rank0, num_tokens_rank1, ..., num_tokens_rankN]
```

如果需要 DP padding，它里面每个值都是全局约定的 token 数；如果走 eager，则是各 rank 自己的 token 数。

`GPUModelRunner` 把 `dp_sync_state.num_tokens_across_dp` 写入 forward context。

### 12.6 为什么 forward context 还要带 num_tokens_across_dp

`set_forward_context()` 会收到：

```text
num_tokens=input_batch.num_tokens_after_padding
num_tokens_across_dp=dp_sync_state and dp_sync_state.num_tokens_across_dp
```

这个字段用于构造 `DPMetadata`，给后续 compiled / ubatch / MoE EP 路径使用，确保不同 DP rank 对 batch 形状和 token 对齐有一致视图。

如果调用方没有显式传入 `num_tokens_across_dp`，`forward_context` 会调用 `vllm/v1/worker/dp_utils.py` 的 `coordinate_batch_across_dp()`，只做 token 数同步，不做 padding / microbatching。

### 12.7 0-token 时不会进入 DP 同步

`GPUModelRunner.execute_model()` 中，如果 `scheduler_output.total_num_scheduled_tokens == 0`，会直接返回 empty output，不调用 `dispatch_cg_and_sync_dp()`。

如果所有 DP rank 都返回 0 token，`dispatch_cg_and_sync_dp()` 也会返回 `num_tokens=0` 的 descriptor，各 rank 一起跳过 forward。

---

## 13. DP 下 GPU / rank 如何落到设备

### 13.1 GPUWorker 会按 DP local rank 偏移 local_rank

`GPUWorker.init_device()` 中调用：

```text
self.local_rank = parallel_config.get_local_gpu_index(self.local_rank)
```

`ParallelConfig.get_local_gpu_index()` 在以下条件成立时做偏移：

```text
distributed_executor_backend not in ("ray", "external_launcher")
and data_parallel_backend != "ray"
and nnodes_within_dp == 1
```

偏移量是：

```text
local_rank + dp_local_rank * world_size
```

这表示单机多 DP 时，设备布局大致是：

```text
DP0 使用 local ranks: 0..TP*PP*PCP-1
DP1 使用 local ranks: TP*PP*PCP..2*TP*PP*PCP-1
DP2 使用 local ranks: 2*TP*PP*PCP..3*TP*PP*PCP-1
```

### 13.2 CoreEngineProcManager 也会按 DP rank 设置物理 GPU 映射

`CoreEngineProcManager` 启动进程前，会在需要时调用：

```text
set_assigned_physical_gpu_ids_for_dp_rank(
    vllm_config, local_dp_rank, user_assigned_gpu_ids
)
```

触发条件是：

```text
is_dp and (not (cuda_alike or xpu) or parallel_config.use_ray)
```

它的作用是：

```text
为当前 DP shard 设置 logical GPU → physical GPU 的映射，
让 topology / NIC affinity / P2P 检查使用正确设备集合。
```

---

## 14. DP 下 KV cache 如何处理

### 14.1 KV cache 是 replica-local 的

每个 EngineCore 初始化时都会调用 `_initialize_kv_caches()`。

它会从本 EngineCore 的 model executor 收集 KV cache specs，并构造本地 scheduler 用的 `KVCacheConfig`。

所以默认情况：

```text
DP rank 0 的 KV cache 和 block pool 只服务 rank 0 的请求；
DP rank 1 的 KV cache 和 block pool 只服务 rank 1 的请求。
```

### 14.2 prefix cache 也是 replica-local 的

因为 prefix cache 依赖 scheduler 的 block pool / block hash / cached blocks，而这些都在本 EngineCore 的 scheduler 内部，所以 prefix cache 命中通常也只在当前 replica 内发生。

请求如果被分到不同 DP rank：

```text
即使 prompt 相同，也不会天然共享已缓存 KV。
```

除非启用 KV connector / KV transfer 这类额外机制。

### 14.3 KV connector 下 engine_id 会追加 DP 后缀

`EngineCoreProc.run_engine_core()` 中，如果是 DP 且有 `kv_transfer_config`，会改写 engine_id：

```text
engine_id = f"{engine_id}_dp{dp_rank}"
```

这里用的是全局 `dp_rank`，避免不同 DP rank 的 KV transfer 身份冲突。

---

## 15. DP 和 Executor / Worker 的关系

### 15.1 每个 EngineCore 都有自己的 Executor

`EngineCore.__init__()` 中：

```text
self.model_executor = executor_class(vllm_config)
```

所以 DP 并不是一个 Executor 管理所有 replica 的请求；而是：

```text
每个 DP EngineCore 内部都有自己的 Executor。
```

### 15.2 Executor 仍然负责 replica 内部分发

对某个 DP rank 来说，`Executor.execute_model()` 的职责仍然是：

```text
把当前 SchedulerOutput 分发给本 replica 内部的 workers。
```

如果该 replica 内部有 TP / PP：

```text
Executor → WorkerWrapper → Worker → GPUModelRunner
```

这条链路和非 DP 基本一致。

### 15.3 DP 请求分发发生在 Executor 之前

可以把边界记成：

```text
EngineCoreClient：决定请求去哪个 DP replica；
Scheduler：在该 replica 内决定本轮跑哪些 token；
Executor：在该 replica 内把 SchedulerOutput 发给 worker；
Worker / ModelRunner：执行本轮 forward / sampling。
```

---

## 16. internal LB / external LB / hybrid LB 对比

| 模式 | 配置 | client 管理范围 | 请求分流者 | stats / coordinator |
|---|---|---|---|---|
| internal LB | `data_parallel_size > 1`，未启用 external/hybrid | 通常管理全部 DP engines | vLLM `DPLBAsyncMPClient` | 使用 coordinator stats |
| external LB | `data_parallel_external_lb=True` | 只管理本地 engine | 外部 LB | coordinator 主要用于 wave，不发布跨 rank LB stats |
| hybrid LB | `data_parallel_hybrid_lb=True` | 管理本地 engines | 节点内 vLLM，节点间外部 LB | 本地/协调 stats |
| offline SPMD | 环境变量指定 DP rank | 每个进程一个 local engine | 用户 / 启动脚本 | 通常无在线 coordinator |

### 16.1 internal LB

前端看到所有 DP engines，根据 coordinator 发布的 waiting / running / KV cache 使用率选择 rank。

评分：

```text
score = max(client_count * inflight, waiting + running)
if waiting:
    score += waiting * 6.0 * max(0.0, kv_cache_usage - 0.5)
```

### 16.2 external LB

外部系统先把请求打到某个 vLLM 实例 / pod，这个实例只把请求发给自己负责的 DP rank。

源码上 `make_async_mp_client()` 会选择 `DPAsyncMPClient`，而不是 `DPLBAsyncMPClient`。

### 16.3 hybrid LB

hybrid 模式下，外部 LB 只负责节点间流量，节点内多个本地 DP engines 仍可由 vLLM 选择。

`local_engines_only` 会让 client 只管理本地 DP engines。

---

## 17. 启动握手和 DP 配置校验

### 17.1 EngineHandshakeMetadata

EngineCore 启动时会通过 ZMQ handshake 收到：

```text
EngineHandshakeMetadata(
    addresses=EngineZmqAddresses(...),
    parallel_config={...},
)
```

DP coordinated 场景会下发：

```text
data_parallel_master_ip
data_parallel_master_port
_data_parallel_master_port_list
_coord_store_port
data_parallel_size
```

local_engines_only 且 `data_parallel_rank > 0` 的 engine 不会收到这份 payload。

### 17.2 READY 阶段会校验 parallel_config hash

`EngineCoreProc._perform_handshakes()` 在 READY 消息里带上：

```text
parallel_config_hash = hash_config(vllm_config.parallel_config)
```

只有 `data_parallel_size > 1` 时才带这个字段。

`wait_for_engine_startup()` 对 coordinated DP 会校验所有 worker hash 一致。

目的：

```text
避免不同 DP workers 使用会影响 collective 通信结构的不同配置，
否则可能在 MoE / EP collective 中 hang。
```

### 17.3 compile_factors 会忽略 rank / port 等运行时差异

`ParallelConfig.compile_factors()` 会排除：

```text
data_parallel_rank
data_parallel_rank_local
data_parallel_size_local
data_parallel_index
data_parallel_backend
data_parallel_external_lb
data_parallel_hybrid_lb
data_parallel_master_ip / port
rank / node_rank / worker_cls / placement_group 等
```

保留的是会影响计算图或 collective 语义的配置，例如 `enable_eplb`、`eplb_config`、`all2all_backend`。

---

## 18. 几个容易混淆的点

### 18.1 DP 下是不是只有一个全局 Scheduler？

不是。

```text
每个 DP EngineCore 都有自己的 Scheduler。
```

DPCoordinator 只做 stats / wave，不做 token 调度。

### 18.2 data_parallel_rank 是请求路由 rank 还是 torch rank？

两者相关但不是一回事。

```text
data_parallel_rank：DP replica 编号；
torch distributed rank：会按 DP rank、TP/PP rank 组合成全局 rank。
```

`init_distributed_environment()` 会在 DP 场景把 rank 偏移：

```text
rank = data_parallel_rank * world_size + rank
world_size = world_size_across_dp
```

backend 不是 external_launcher，且 `nnodes > 1` 或 `data_parallel_size > 1` 时才做这个调整；elastic EP 使用 stateless group，不走这条偏移。

### 18.3 data_parallel_index 和 data_parallel_rank 有什么区别？

`data_parallel_index` 在 `__post_init__()` 末尾默认等于 `data_parallel_rank`。

但 dense DP 下，`run_engine_core()` 会调用 `reconfigure_for_independent_dp_rank()` 把 `data_parallel_size` 和 `data_parallel_rank` 重置成单 replica 视角，同时保留 `data_parallel_index` 表示原始 DP engine index。

所以：

```text
data_parallel_rank：参与 DP process group / MoE coordinated DP 的 rank；
data_parallel_index：保留这个 EngineCore 原本属于哪个 DP engine 的语义索引。
```

### 18.4 DP 下 KV cache 会自动跨 replica 共享吗？

不会。

默认是：

```text
每个 replica 自己维护 KV cache 和 prefix cache。
```

跨 replica 共享需要 KV connector / KV transfer 等额外机制，而且还要处理每个 DP rank 的 engine identity。

### 18.5 DP 和 Ray / mp 是什么关系？

`data_parallel_backend` 决定 DP engine 的启动方式：

```text
mp：CoreEngineProcManager 启动进程；
ray：CoreEngineActorManager 启动 Ray actors。
```

`distributed_executor_backend` 决定单个 replica 内部 executor / worker 怎么启动。

这两个配置处在不同层级。

### 18.6 num_tokens_across_dp 是全局 batch 吗？

不是。

它不是把所有 DP rank 的 token 拼成一个 batch，而是：

```text
每个 DP rank 本轮要跑多少 token 的向量。
```

主要用于：

```text
- cudagraph mode 对齐；
- DP padding；
- ubatching / DBO 一致性；
- forward context 中的 DP-aware compiled 路径。
```

### 18.7 为什么有时候没有请求也要 dummy batch？

MoE / EP collective 需要 DP ranks 以一致节奏进入某些通信路径。

所以某个 rank 没有本地请求时，只要全局 wave 还没结束，就可能需要 dummy batch 维持同步。

---

## 19. 最终可以记成一张表

| 层级 | DP 下做什么 | 关键对象 |
|---|---|---|
| 配置层 | 定义 DP size/rank/backend/LB 模式 | `ParallelConfig` |
| 前端层 | 接收请求，可指定 `data_parallel_rank` | `AsyncLLM.add_request()` |
| 输入处理 | 校验 DP rank 并写入请求 | `InputProcessor.process_inputs()` |
| Client 路由 | 选择目标 DP engine | `DPAsyncMPClient` / `DPLBAsyncMPClient` |
| Coordinator | 发布 queue stats、维护 wave、广播 START_DP_WAVE | `DPCoordinator` |
| EngineCore | 每个 DP rank 独立 Scheduler / Executor / KV cache | `EngineCoreProc` / `DPEngineCoreProc` |
| Scheduler | replica-local 调度 | `Scheduler.schedule()` |
| Executor | replica 内 worker 分发 | `Executor.execute_model()` |
| Worker | 设备初始化和 local rank 偏移 | `GPUWorker.init_device()` |
| ModelRunner | DP batch descriptor / cudagraph / ubatch 同步 | `dispatch_cg_and_sync_dp()` |
| distributed groups | 构造 TP/DCP/ETP/PCP/PP/DP/EP/EPLB groups | `initialize_model_parallel()` |

---

## 20. 主链路复盘

可以把 vLLM V1 的 DP 记成这条链：

```text
ParallelConfig
  → data_parallel_size / rank / backend / LB mode
  → world_size_across_dp = DP × TP × PP × PCP

launch_core_engines()
  → 可选启动 DPCoordinator
  → 为每个本地 DP rank 启动 EngineCoreProc / DPEngineCoreProc
  → handshake 下发 DP 地址 / 端口 / size

AsyncLLM.add_request()
  → InputProcessor 写入 request.data_parallel_rank
  → DPLBAsyncMPClient 根据指定 rank / 亲和性 / stats 选择 EngineCore
  → 请求进入对应 DP replica

每个 DP replica 内部
  → Scheduler.schedule()
  → Executor.execute_model(SchedulerOutput)
  → Worker / GPUModelRunner
  → replica-local KV cache / InputBatch / attention metadata
  → ModelRunnerOutput
  → Scheduler.update_from_output()

MoE coordinated DP 额外有
  → DPEngineCoreProc
  → stateless DP group
  → request wave
  → dummy batch
  → sync_dp_state all-reduce

GPUModelRunner 额外有
  → dispatch_cg_and_sync_dp()
  → 同步 cudagraph / ubatch / token padding
  → num_tokens_across_dp 写入 forward context
```

---

## 21. 一句话总结

Data Parallel 在 vLLM 中本质是“多个 EngineCore replica 的请求级扩展”：

```text
前端负责把请求路由到某个 DP replica；
每个 replica 独立调度、独立维护 KV cache、独立执行 SchedulerOutput；
TP / PP / CP / EP 是 replica 内部的模型并行；
MoE DP 由于跨 DP collective，需要额外的 coordinator、wave 和 dummy batch；
GPUModelRunner 还要用 dispatch_cg_and_sync_dp 对齐 cudagraph / ubatching / padding。
```

如果只记住一句话：

```text
DP 不是切分一次 forward，而是复制执行系统；请求先选 replica，进入 replica 后再走普通 EngineCore → Scheduler → Executor → Worker → ModelRunner 链路。
```
