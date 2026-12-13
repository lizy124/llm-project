# 10. vLLM 并行体系用到哪些通信原语？

源码位置：

- `vllm/distributed/communication_op.py`
- `vllm/distributed/parallel_state.py`
- `vllm/distributed/device_communicators/`
- `vllm/distributed/device_communicators/base_device_communicator.py`
- `vllm/distributed/device_communicators/cuda_communicator.py`
- `vllm/distributed/device_communicators/all2all.py`
- `vllm/distributed/pp_transport/`
- `vllm/distributed/weight_transfer/`
- `vllm/v1/executor/abstract.py`
- `vllm/v1/executor/multiproc_executor.py`
- `vllm/v1/worker/gpu_worker.py`
- `vllm/v1/worker/dp_utils.py`
- `vllm/v1/worker/gpu/dp_utils.py`
- `vllm/v1/worker/cp_utils.py`
- `vllm/v1/worker/gpu/cp_utils.py`
- `vllm/v1/worker/gpu/block_table.py`
- `vllm/v1/worker/gpu/pp_utils.py`
- `vllm/v1/attention/ops/dcp.py`
- `vllm/v1/attention/ops/merge_attn_states.py`
- `vllm/v1/attention/backends/flash_attn.py`
- `vllm/model_executor/layers/fused_moe/`

本问题关注：vLLM 并行体系中常见通信原语分别解决什么问题，all-reduce / all-gather / reduce-scatter / all-to-all / broadcast / send-recv / barrier / collective_rpc 在哪些并行策略中出现，以及 NCCL、custom allreduce、Ray、multiprocessing、MoE all-to-all、DCP LSE merge 分别处在哪一层。

---

## 1. 一句话回答

通信原语是并行切分后的数据对齐手段。

可以把 vLLM 里的通信分成两大类：

```text
控制面通信：
  Executor.collective_rpc()
  负责把 Python 控制命令发给 Worker，例如 init_device、load_model、execute_model、sample_tokens。

数据面通信：
  torch / NCCL / PyNccl / custom allreduce / all-to-all / send-recv
  负责在 forward 中交换 tensor，例如 TP all-reduce、PP intermediate_tensors、MoE token dispatch、DCP LSE merge。
```

需要避免的误解：

```text
all-reduce 不是 TP；
all-to-all 不是 EP；
send / recv 不是 PP。

并行策略定义“切什么”；通信原语负责“切完后怎么交换”。
```

---

## 2. 本文要回答的问题

```text
vLLM 中通信分哪几层？
communication_op.py 和 parallel_state.py 分别负责什么？
GroupCoordinator 如何封装 process group 和 device communicator？
all-reduce / all-gather / reduce-scatter / gather / broadcast 如何调用？
custom allreduce、PyNccl、torch.distributed fallback 如何选择？
PP stage 之间如何传 intermediate_tensors？
MoE EP 的 all-to-all 为什么会包装成 dispatch / combine？
DCP attention 为什么不是普通 reduce，而需要 LSE merge？
DP synchronization 为什么用小 tensor all-reduce？
Executor.collective_rpc 和 torch collective 有什么区别？
```

---

## 3. 先给结论：vLLM 通信栈分 5 层

### 3.1 Executor 控制面 RPC

这层负责：

```text
把 Python 方法名 / callable / args / kwargs 发给 Worker；
收集 Worker 返回的 Python 结果；
用于初始化、加载模型、执行一轮模型、profile、sleep、wake_up、shutdown 等控制命令。
```

入口：`vllm/v1/executor/abstract.py` 中 `Executor.collective_rpc`。

源码注释明确说：

```text
It is recommended to use this API to only pass control messages,
and set up data-plane communication to pass data.
```

也就是说：

```text
collective_rpc 是控制面，不是模型 forward 中的 tensor collective。
```

### 3.2 parallel_state.py 的 GroupCoordinator

`GroupCoordinator` 是 vLLM 对 process group 的核心封装。

位置：`vllm/distributed/parallel_state.py` 的 `GroupCoordinator`。

它负责：

```text
保存 group ranks；
记录 global rank / local rank / rank_in_group；
管理 cpu_group / device_group；
持有 device_communicator；
提供 all_reduce / all_gather / reduce_scatter / gather / broadcast / send / recv / tensor_dict send-recv 等方法。
```

### 3.3 communication_op.py 的 TP 快捷函数

`communication_op.py` 很薄，只是把常见 tensor parallel 通信转发到 TP group。

```text
tensor_model_parallel_all_reduce
  → get_tp_group().all_reduce

tensor_model_parallel_all_gather
  → get_tp_group().all_gather

tensor_model_parallel_reduce_scatter
  → get_tp_group().reduce_scatter

tensor_model_parallel_gather
  → get_tp_group().gather

broadcast_tensor_dict
  → get_tp_group().broadcast_tensor_dict
```

所以：

```text
communication_op.py 不是完整通信层；
它主要是 TP 场景的便捷 API。
```

### 3.4 device_communicator 层

`GroupCoordinator` 不直接知道 CUDA / ROCm / XPU 的所有高性能通信细节。

真正设备侧通信由：

```text
DeviceCommunicatorBase
CudaCommunicator
XpuCommunicator
CpuCommunicator
custom allreduce
QuickReduce
FlashInfer all-reduce / PCIe IPC all-reduce
AITER custom all-reduce
symmetric memory communicator
PyNccl
All2AllManager
```

等实现。

Base 定义位置：`vllm/distributed/device_communicators/base_device_communicator.py` 的 `DeviceCommunicatorBase`。

CUDA 实现位置：`vllm/distributed/device_communicators/cuda_communicator.py` 的 `CudaCommunicator`。

### 3.5 专用通信语义层

除了普通 collective，vLLM 还有一些“带语义”的通信：

```text
PP intermediate_tensors send / recv：
  传的是 pipeline stage 之间的中间激活，由 PPTransport 抽象承载。

PP sampled token broadcast：
  传的是 last PP stage 的采样结果，由 PPHandler 用 PP 广播通道回传。

MoE dispatch / combine：
  传的是按 expert 路由后的 token。

DCP LSE merge：
  传的是 partial attention output + softmax LSE。

DP synchronization：
  传的是 token 数、padding、ubatch、cudagraph mode 等调度执行状态。
```

这些不能只用“某个 all-reduce”简单解释，必须结合并行策略和数据语义看。

另外，`vllm/distributed/weight_transfer/` 提供权重传输 engine（例如 NCCL、IPC、in-process 等后端），服务于模型权重更新，不属于 forward 热路径中的 tensor collective。

---

## 4. 通信原语矩阵

| 通信原语 | vLLM 入口 | 典型用途 | 相关并行 |
|---|---|---|---|
| `all-reduce` | `GroupCoordinator.all_reduce()` | 聚合 partial hidden states、DP 状态同步 | TP / DP |
| `all-gather` | `GroupCoordinator.all_gather()` | 汇总 tensor 分片、DCP query / LSE | TP / CP |
| `all-gatherv` | `GroupCoordinator.all_gatherv()` | 不等长 token batch 汇总 | EP / DP-MoE |
| `reduce-scatter` | `GroupCoordinator.reduce_scatter()` | reduce 后按 rank 保持分片 | TP / CP |
| `reduce-scatterv` | `GroupCoordinator.reduce_scatterv()` | 不等长 combine | EP / DP-MoE |
| `gather` | `GroupCoordinator.gather()` | 收集到指定 rank | TP / logits 等场景 |
| `broadcast` | `broadcast_object/tensor_dict` | 同步对象、metadata、tensor dict | 初始化 / TP / PP |
| `send / recv` | `GroupCoordinator.send/recv` | 点对点 tensor 传输 | PP |
| `isend / irecv tensor_dict` | `isend_tensor_dict/irecv_tensor_dict` | pipeline intermediate_tensors 的 NCCL 承载 | PP |
| `all-to-all` | `dist.all_to_all_single` 或 All2AllManager | token dispatch / DCP A2A | EP / CP |
| `barrier` | `GroupCoordinator.barrier()` | 阶段同步 | 初始化 / teardown |
| `collective_rpc` | `Executor.collective_rpc()` | 控制面 Worker 方法调用 | Executor / Worker |

---

## 5. GroupCoordinator 如何封装通信

### 5.1 基本状态

`GroupCoordinator` 保存这些关键状态：

```text
rank：
  当前进程 global rank。

ranks：
  当前 group 中所有 global ranks。

world_size：
  当前 group 大小。

local_rank：
  节点内设备编号，用于分配 device。

rank_in_group：
  当前进程在这个 group 内的位置。

cpu_group：
  CPU 通信用 process group，gloo backend。

device_group：
  GPU / XPU / 设备通信用 process group。

device_communicator：
  设备侧高性能通信实现。

mq_broadcaster：
  可选的共享内存广播器；TP 和 DCP group 在创建时会启用。
```

### 5.2 all_reduce

入口：`GroupCoordinator.all_reduce()`。

逻辑：

```text
如果 group world_size == 1：
  直接返回 input。

否则：
  如果 use_custom_op_call：
    torch.ops.vllm.all_reduce(input, group_name=unique_name)
  否则：
    self._all_reduce_out_place(input)
      → device_communicator.all_reduce(input)
```

这里用 `group_name` 是为了让 torch custom op 能在 Dynamo / torch.compile 下工作：

```text
custom op 不直接接收 GroupCoordinator 对象；
只传 group_name，再从注册表里找 group。
```

`_all_reduce_out_place()` 对 TP group 还有一条 all-reduce-overlap 路径：在 DBO / microbatch 场景中，TP all-reduce 通过 `vllm/v1/worker/ubatching.py` 的 `dbo_switch_to_comm_sync` / `dbo_yield_and_switch_from_comm_to_compute` 切到通信流，与另一个 microbatch 的计算重叠。

### 5.3 all_gather / reduce_scatter

入口：

```text
GroupCoordinator.all_gather
GroupCoordinator.reduce_scatter
GroupCoordinator.all_gatherv
GroupCoordinator.reduce_scatterv
GroupCoordinator.reduce_scatterv_into_output
```

它们和 all_reduce 类似：

```text
all_gather / reduce_scatter 优先走 torch.ops.vllm 自定义 op；
否则走 device_communicator。

all_gatherv / reduce_scatterv 直接走 device_communicator；
DeviceCommunicatorBase 默认抛 NotImplementedError，CUDA communicator 提供实现。
```

`DeviceCommunicatorBase.all_gather()` 使用 concat-style all-gather，而不是 stack-style all-gather，原因注释写明：

```text
stack-style all-gather has compatibility issues with torch.compile。
```

### 5.4 broadcast / tensor_dict broadcast

入口：

```text
broadcast
broadcast_object
broadcast_object_list
broadcast_tensor_dict
```

`broadcast()` 直接调用 `torch.distributed.broadcast`，使用 `device_group`。

`broadcast_object()` 如果启用了 `mq_broadcaster`，走共享内存消息队列；否则用 `cpu_group` 做 `broadcast_object_list`。

`broadcast_tensor_dict()` 会把 dict 拆成：

```text
metadata_list：
  非 tensor 值，或 tensor 的 device / dtype / shape metadata。

tensor_list：
  真正需要广播的 tensor。
```

拆分由模块级函数 `_split_tensor_dict()` 完成。

这样可以先广播 metadata（TP group 可用共享内存消息队列，否则用 CPU group），再用 CPU / device group 广播 tensor 数据；`numel() == 0` 的 tensor 会跳过。

### 5.5 send / recv / tensor_dict send-recv

入口：

```text
send_object / recv_object / isend_object
send_tensor_dict / recv_tensor_dict
isend_tensor_dict / irecv_tensor_dict
send / recv
```

`send_tensor_dict()` 本质是调用 `isend_tensor_dict()` 后等待全部 handle。

`isend_tensor_dict()` 有一个重要优化：

```text
all_gather_group：
  如果提供，sender 可以只发送 group 中自己负责的 slice；
  receiver 再通过 all-gather 重建完整 tensor。
```

源码注释明确说这个 group 通常是 tensor-parallel group。

默认规则是：tensor 元素数能被 `all_gather_group.world_size` 整除时启用该优化；调用方可以用 `all_gather_tensors` 按 key 覆盖，例如 sequence parallel 下 residual 并不在 TP group 内完全复制，需要显式关闭。

`isend_tensor_dict()` 还会把 handle 和被发送的源 tensor 放进 `_pending_isends` FIFO 自保留，避免 fire-and-forget 调用方丢掉 handle 后缓冲区被提前释放；下一次发送时通过 `_reap_completed_isends()` 惰性回收。

`irecv_tensor_dict()` 返回：

```text
tensor_dict
handles
postprocess
```

`recv_tensor_dict()` 负责等待 handle 并执行 postprocess。PP 的 `NcclTransport` 正是用这三个返回值构造 `AsyncIntermediateTensors`。

---

## 6. CUDA communicator 如何选择 all-reduce 后端

CUDA 通信实现入口：`vllm/distributed/device_communicators/cuda_communicator.py` 的 `CudaCommunicator`。

### 6.1 TP 专用后端只用于 TP group

初始化时判断：

```text
if unique_name.split(":")[0] != "tp":
  use_custom_allreduce = False
  use_torch_symm_mem = False
  use_flashinfer_allreduce = False
  use_flashinfer_pcie_ipc_allreduce = False
  use_aiter_allreduce = False
else:
  use_custom_allreduce = _ENABLE_CUSTOM_ALL_REDUCE
  use_torch_symm_mem = envs.VLLM_ALLREDUCE_USE_SYMM_MEM
  use_flashinfer_allreduce = envs.VLLM_ALLREDUCE_USE_FLASHINFER（batch invariant 时关闭）
  use_flashinfer_pcie_ipc_allreduce = envs.VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC（batch invariant 时关闭）
  use_aiter_allreduce = custom allreduce 可用、非 batch invariant、ROCm AITER 可用
```

含义：

```text
custom allreduce / symmetric memory / flashinfer allreduce / PCIe IPC / AITER 主要服务 TP all-reduce；
ETP 等其他 group 不会启用这些 TP 专用优化。
```

### 6.2 all-reduce dispatch 顺序

`CudaCommunicator.all_reduce()` 的顺序是：

```text
1. NCCL symmetric memory all-reduce（且本次不走 FlashInfer all-reduce）
2. QuickAllReduce（ROCm，作为 custom allreduce 的补充）
3. FlashInfer PCIe IPC all-reduce
4. FlashInfer all-reduce
5. AITER custom all-reduce（ROCm）
6. CustomAllreduce
7. batch-invariant all-reduce（ROCm 浮点）
8. Symmetric memory communicator
9. PyNccl
10. torch.distributed.all_reduce fallback
```

每一层都有 size / dtype / 可用性 gate，当前后端拒绝该输入时就继续往下走。

这说明：

```text
用户看到的 get_tp_group().all_reduce() 不是一个固定实现；
它会根据 group、平台、环境变量、world size、tensor dtype/size 动态选择后端。
```

### 6.3 reduce_scatter / reduce_scatterv

CUDA 的 reduce-scatter 主要走 PyNccl：

```text
reduce_scatter：
  优先 PyNccl；
  PyNccl 不可用时回退基类 torch.distributed；
  ROCm batch invariant 与 symmetric memory 各有专门分支。

reduce_scatterv / reduce_scatterv_into_output：
  要求 PyNccl 可用；
  支持每个 rank 不同大小的输出。
```

`reduce_scatterv` 支持不等长输出，MoE combine / DP-MoE 场景会用到这种形式。

### 6.4 send / recv

CUDA communicator 的 raw tensor send / recv：

```text
send / recv
```

优先使用 PyNccl communicator，如果不可用则回退 torch.distributed send/recv。

---

## 7. TP 通信用在哪里

TP 通信的轻量入口在 `communication_op.py`：

```text
tensor_model_parallel_all_reduce()
tensor_model_parallel_all_gather()
tensor_model_parallel_reduce_scatter()
tensor_model_parallel_gather()
```

典型语义：

```text
ColumnParallelLinear：
  常见是输出分片继续往下传；只有 gather_output=True 时才 all-gather。

RowParallelLinear：
  每个 TP rank 计算 partial output，之后通过 tensor_model_parallel_all_reduce 聚合。

Vocab / logits：
  LogitsProcessor 用 tensor_model_parallel_all_gather 或 tensor_model_parallel_gather 汇总 vocab shard。
```

所以 TP 通信最常见的是：

```text
partial tensor
  → TP group all-reduce / all-gather / reduce-scatter
  → 对齐到后续 layer 所需的形态
```

---

## 8. PP 的 send / recv：传 intermediate_tensors

Pipeline parallel 的通信不是 all-reduce，而是 stage 间点对点传中间激活。

当前代码把这条通道抽象成 `PPTransport`，定义在 `vllm/distributed/pp_transport/__init__.py`：

```text
PPTransport
  send(tensors, pp_group)
  recv(pp_group)
  wait_sends()

NcclTransport：
  基于 PP group 的 isend_tensor_dict / irecv_tensor_dict。

CopyEngineTransport：
  用 copy engine 传输，可在 VLLM_PP_TRANSPORT=copy_engine 时选择。
```

`vllm/v1/worker/gpu_worker.py` 的 `Worker` 在 `load_model()` 之后创建 transport：

```text
create_pp_transport(
  vllm_config,
  model_runner.intermediate_tensors,
  model_runner.pp_handler,
)
```

PP=1 时返回 None。

### 8.1 非 first PP rank 接收上游 tensor

`Worker.execute_model()` 中：

```text
if forward_pass and not get_pp_group().is_first_rank:
  intermediate_tensors = self._pp_transport.recv(get_pp_group())
```

`NcclTransport.recv()` 调用：

```text
pp_group.irecv_tensor_dict(
  all_gather_group=get_tp_group(),
  all_gather_tensors=self.recv_all_gather,
)
```

并返回 `AsyncIntermediateTensors`，说明接收可以和后续执行做一定重叠；访问 `.tensors` 或调用 `wait_for_comm()` 时才真正等待。

### 8.2 非 last PP rank 发送下游 tensor

同一方法中：

```text
if not get_pp_group().is_last_rank:
  self._pp_transport.send(output.tensors, get_pp_group())
```

`NcclTransport.send()` 调用：

```text
pp_group.isend_tensor_dict(
  tensors,
  all_gather_group=get_tp_group(),
  all_gather_tensors=self.send_all_gather,
)
```

这条路径说明：

```text
PP 通信传的是 IntermediateTensors.tensors；
不是控制面 RPC；
也不是 TP all-reduce；
而是 PP group 上的 tensor_dict isend / irecv（或 copy engine 等价通道）。
```

### 8.3 sequence parallel 与 all_gather_tensors

哪些 intermediate tensor 是 sequence parallel 的，由模型声明决定：`PPHandler.allocate_intermediate_tensors()` 比较每个 tensor 的行数和 `max_num_tokens`，行数不等于 `max_num_tokens` 的 tensor 被标记为 sequence parallel，并断言它们都等于 `cdiv(max_num_tokens, tp_size)`。

`NcclTransport` 据此构造 `send_all_gather` / `recv_all_gather`，决定每个 tensor 是否走 all-gather 优化。

这说明 PP send/recv 会和 TP / SP tensor 布局联动。

### 8.4 PP sampled token 广播

last PP stage 采样后，`PPHandler.broadcast()` 通过 PP 广播通道把 sampled token ids 发给非 last ranks；非 last ranks 在 `sample_tokens()` 阶段调用 `PPHandler.receive()`，并在 `pp_size` 步之后通过 `get_prev_sampled_outputs()` 消费。

广播通道由 `PPHandler` 管理：若 PP transport（copy engine）提供 broadcast，则用 transport 的 `broadcasts`；否则使用 PP `device_group` 的 sibling group（`make_sibling_device_group("pp_broadcast")`）上的 `NcclBroadcast`，避免和 stage 间 hidden-state p2p 在同一通信队列上串行。

---

## 9. EP / MoE 的 all-to-all：dispatch / combine

MoE 通信不能只说“all-to-all”，因为它有明确 token 路由语义。

### 9.1 MoE modular kernel 的通信阶段

`modular_kernel.py` 中把 fused MoE 拆成：

```text
[Router]
  → [Quantize-Dispatch]
  → [Permute-Experts-Unpermute]
  → [Combine]
```

其中：

```text
Quantize-Dispatch：
  负责把 token 发到持有目标 expert 的 rank。

Combine：
  负责把 expert 输出合并回 token 原路径。
```

### 9.2 All2AllManagerBase

MoE all-to-all 抽象在 `vllm/distributed/device_communicators/base_device_communicator.py` 的 `All2AllManagerBase`。

关键接口：

```text
dispatch_router_logits(hidden_states, router_logits, ...)
dispatch(hidden_states, topk_weights, topk_ids, ...)
combine(hidden_states, ...)
allocate_combine_input(...)
combine_into_output(...)
```

GroupCoordinator 也暴露了对应方法：

```text
dispatch_router_logits
dispatch
combine
allocate_combine_input
combine_into_output
```

这些最终转给 `device_communicator`，由它再委托给 `all2all_manager`。

### 9.3 all2all backend 选择

CUDA communicator 初始化 all2all manager 的位置是 `CudaCommunicator.__init__`。

支持的 backend 包括：

```text
allgather_reducescatter（naive 会映射到这里）
DeepEP high throughput / low latency / v2
MoRI
NIXL EP
MoonEP / Mooncake EP
FlashInfer NVLink two-sided / one-sided
passthrough
```

对应配置字段是：

```text
parallel_config.all2all_backend
```

默认值是 `"auto"`，由 `_resolve_all2all_backend()` 解析成具体 backend。

### 9.4 AgRsAll2AllManager：用 all-gather + reduce-scatter 模拟 all-to-all

`AgRsAll2AllManager` 位置：`vllm/distributed/device_communicators/all2all.py`。

它的语义是：

```text
dispatch / dispatch_router_logits：
  all_gatherv hidden_states / router_logits / topk 信息。

combine：
  reduce_scatterv hidden_states。
```

通信 group 不是固定 EP group，而由 `_get_comm_group()` 选择：

```text
is_sequence_parallel → EP group
否则 dp_world_size > 1 → DP group
否则 → PCP group
```

其中 DP + PCP + TP>1 的 EP 组合要求 sequence-parallel MoE 输入，函数内有断言。

为什么需要 `v` 版本？

```text
不同 DP rank / EP rank 上 token 数可能不同；
MoE token routing 后每个 rank 的 token chunk 大小可能不一致；
所以需要 all_gatherv / reduce_scatterv 处理不等长 batch。
```

### 9.5 prepare_finalize 如何拿到 all2all manager

`all2all_utils.py` 中：

```text
get_ep_all2all_manager()
  → get_ep_group().device_communicator.all2all_manager
```

`maybe_make_prepare_finalize()` 会根据 MoE parallel config 和 all2all backend 创建对应 prepare/finalize 对象。

这说明 MoE forward 不直接到处调用 dist.all_to_all，而是通过：

```text
MoE config
  → all2all manager
  → prepare/finalize
  → dispatch / combine
```

统一组织。

---

## 10. CP / DCP 通信：attention LSE merge 不是普通 reduce

Context Parallel / Decode Context Parallel 的通信语义和 TP 不一样。

TP 的 all-reduce 常常是：

```text
partial output 相加。
```

但 attention 的 partial output 不能直接相加，因为 softmax 分母被切分了。

所以 DCP / CP 需要：

```text
partial attention output
partial softmax LSE
```

再用 LSE 进行数值正确的 merge。

### 10.1 CP 兼容性检查

`vllm/v1/worker/cp_utils.py` 的 `check_attention_cp_compatibility()` 会在 `pcp_size * dcp_size > 1` 时检查：

```text
如果 pcp_size > 1：
  attention backend 必须 supports_pcp()。

如果 dcp_size > 1：
  attention impl 必须 need_to_return_lse_for_decode。

另外：
  MTP + cp_kv_cache_interleave_size > 1 需要 impl 支持；
  稀疏 MLA PCP + CUDA graph 有单独的约束。
```

### 10.2 FlashAttention DCP 路径

`vllm/v1/attention/backends/flash_attn.py` 的 `_forward_with_dcp()` 中，关键通信锚点是：

```text
query_across_dcp = get_dcp_group().all_gather(query, dim=1)
```

然后 FA 返回：

```text
context_attn_out
context_lse
```

再调用：

```text
self.dcp_combine(context_attn_out, context_lse, get_dcp_group(), return_lse=True)
```

`dcp_combine` 在 backend 初始化时选择：

```text
dcp_a2a_lse_reduce（dcp_comm_backend == "a2a"）
cp_lse_ag_out_rs（默认 ag_rs）
```

最后把 context attention 和 query attention 用：

```text
merge_attn_states(...)
```

合并。

### 10.3 ag_rs 路径：all-gather LSE + reduce-scatter output

`cp_lse_ag_out_rs()` 位置：`vllm/v1/attention/ops/dcp.py`。

逻辑：

```text
1. mask 掉空 shard 的 LSE；
2. cp_group.all_gather(cp_attn_lse, dim=0)；
3. correct_attn_out(...) 用 LSE 修正 partial output；
4. cp_group.reduce_scatter(out, dim=1)；
5. 如果 return_lse，再取本 rank 对应 head 的 LSE slice。
```

这就是 DCP 默认 `ag_rs` 通信后端的语义。

同一文件还提供 `cp_lse_ag_out_ar()`，用 all-reduce 代替 reduce-scatter。

### 10.4 a2a 路径：pack output + LSE 后 all-to-all

`dcp_a2a_lse_reduce()` 位置：`vllm/v1/attention/ops/dcp.py`。

逻辑：

```text
1. 把 partial output 和 LSE pack 到同一 dtype 的 send_buffer；
2. dist.all_to_all_single(recv_buffer, send_buffer, group=cp_group.device_group)；
3. Triton kernel unpack 并用 LSE 权重合并。
```

### 10.5 prefix/suffix attention merge

`merge_attn_states()` 位置：`vllm/v1/attention/ops/merge_attn_states.py`。

它用于把：

```text
prefix attention output + prefix LSE
suffix attention output + suffix LSE
```

合成一个 output。源码注释说明它使用 log-sum-exp (LSE) rescaling method。

参数还允许：

```text
output_lse：写出合并后的 LSE；
prefill_tokens_with_context：只对真正有 prefix context 的 token 做加权合并，其余直接拷贝 suffix output。
```

所以：

```text
attention partial state merge 是“带 softmax 语义的 merge”，不是普通 all-reduce。
```

---

## 11. DP synchronization：小 tensor all-reduce

DP 同步不一定是在传模型 hidden states，也可能是在同步执行决策。

### 11.1 GPU runner：dispatch_cg_and_sync_dp

`vllm/v1/worker/gpu/dp_utils.py` 的 `dispatch_cg_and_sync_dp()` 会调用 `sync_cudagraph_and_dp_padding()`，用一个小 tensor 协调：

```text
tensor shape = [7, dp_size]，int32 CPU tensor

第 0 行：num_tokens
第 1 行：希望的 cudagraph mode
第 2 行：uniform_token_count（0 表示 None）
第 3 行：max_query_len（-1 表示 None）
第 4 行：是否允许 ubatching
第 5 行：num_reqs
第 6 行：是否允许 skip drafts
```

然后：

```text
get_dp_group().cpu_all_reduce_(tensor)
```

各 rank 按约定取一致结论：

```text
cudagraph mode 取 min；
uniform token count 必须全部相同，否则视为 None；
max query len 在全部设置时取 max；
ubatching / skip drafts 要求所有 rank 同意；
num_reqs 取 max；
需要 padding 时所有 rank pad 到最大 token 数。
```

结论写进 `DPSyncState`，供后续调用复用，避免重复做 DP collective。

这不是 TP 那种 hidden states all-reduce，而是：

```text
DP ranks 之间同步 batch execution metadata。
```

### 11.2 CPU runner / forward context：coordinate_batch_across_dp

`vllm/v1/worker/dp_utils.py` 的 `coordinate_batch_across_dp()` 是另一条路径，使用 `[4, dp_size]` tensor：

```text
第 0 行：orig_num_tokens_per_ubatch
第 1 行：padded_num_tokens_per_ubatch
第 2 行：should_ubatch
第 3 行：cudagraph_mode
```

它被 CPU standalone runner 和 `forward_context.py` 使用。

设备与 group 由 `_get_device_and_group()` 选择：默认用 DP group 的 device 和 device_group；如果 `parallel_config.disable_nccl_for_dp_synchronization`，则改用 CPU tensor + DP cpu_group，避免 GPU → CPU 同步点影响 async scheduling。

### 11.3 ParallelConfig 上的 DP helper

`ParallelConfig` 还提供：

```text
has_unfinished_dp(...)：CPU int32 MAX all-reduce
sync_dp_state(...)：CPU all-reduce，SUM 判断未完成 / pause 共识，并可附带 scheduler state
sync_kv_cache_memory_size(...)：CPU int64 MIN all-reduce
```

它们都只在 DP group 上交换标量 / 小张量，不涉及模型激活。

---

## 12. Executor collective_rpc：控制面，不是 tensor collective

### 12.1 抽象定义

`Executor.collective_rpc()` 定义在：`vllm/v1/executor/abstract.py`。

它支持：

```text
method 是字符串：
  表示调用 Worker 上同名方法。

method 是 callable：
  callable 会序列化后发给 Worker 执行。

timeout：
  等待上限。

non_block=True：
  返回 Future。
```

抽象注释说返回每个 worker 的结果列表。

### 12.2 Multiproc 实现

Multiproc 实现在：`vllm/v1/executor/multiproc_executor.py` 的 `MultiprocExecutor.collective_rpc()`。

核心逻辑：

```text
1. 把 method / args / kwargs / output_rank 放进 rpc_broadcast_mq。
2. Worker 进程从 message queue 收到任务并执行。
3. Executor 从 response_mqs 收集结果。
4. unique_reply_rank 指定时，只取一个 rank 的结果。
5. kv_output_aggregator / ec_output_aggregator 指定时，对 KV / EC transfer 输出做聚合。
```

`execute_model()` / `sample_tokens()` 都通过 `collective_rpc` 下发，并传入 `unique_reply_rank=self.output_rank`。

### 12.3 和 torch collective 的区别

```text
collective_rpc：
  控制面；
  传 Python 方法 / 参数 / 返回值；
  用于让 Worker 执行某个动作；
  backend 可以是 multiprocessing message queue、Ray actor RPC、单进程直接调用。

torch collective / GroupCoordinator：
  数据面；
  传 tensor；
  用于模型 forward 中的分布式计算；
  backend 是 NCCL / Gloo / PyNccl / custom communicator 等。
```

典型对比：

```text
Executor.execute_model()
  → collective_rpc("execute_model", args=(scheduler_output,))
  → 控制 Worker 开始执行。

RowParallelLinear forward
  → get_tp_group().all_reduce(hidden_states)
  → TP ranks 间聚合 tensor。
```

---

## 13. barrier 和生命周期同步

`GroupCoordinator.barrier()` 位置：`vllm/distributed/parallel_state.py`。

注意它使用的是：

```text
cpu_group
```

源码注释解释了原因：

```text
不要用 NCCL device_group 做 barrier；
NCCL barrier 内部是 broadcast GPU tensor，容易弄乱当前 device。
```

所以：

```text
barrier 更偏生命周期 / 阶段同步，
不是 forward 热路径中的核心算子。
```

`GroupCoordinator.cpu_all_reduce_()` 也是小 CPU tensor 的 SUM all-reduce，用于 DP 状态同步这类 host 侧协调。

---

## 14. 按并行策略总结通信

### 14.1 TP

```text
主要 group：
  TP group

主要通信：
  all-reduce
  all-gather
  reduce-scatter
  gather

典型用途：
  linear partial output 聚合；
  tensor shard 汇总；
  logits / vocab 分片处理。
```

### 14.2 PP

```text
主要 group：
  PP group

主要通信：
  PPTransport 上的 intermediate tensor send / recv
  （NCCL 承载时是 isend_tensor_dict / irecv_tensor_dict）
  PP 广播通道上的 sampled token broadcast

典型用途：
  pipeline stage 之间传 intermediate_tensors；
  last stage 把 sampled token 回传前面 stages。
```

### 14.3 DP

```text
主要 group：
  DP group

主要通信：
  DP sync 小 tensor CPU all-reduce；
  MoE + EP 场景下可能参与 expert sharding / token dispatch。

相关控制面：
  Executor.collective_rpc 会把 execute_model 分发给本 replica 内 worker，但它不是 DP group 的 tensor collective。

典型用途：
  多 replica 执行协调；
  DP padding / ubatch / cudagraph mode 对齐。
```

### 14.4 EP

```text
主要 group：
  EP group（AgRs 在非 sequence-parallel 时也可能用 DP / PCP group）

主要通信：
  dispatch_router_logits
  dispatch
  combine
  all-to-all 或 all-gather + reduce-scatter

典型用途：
  MoE token routing；
  expert output combine。
```

### 14.5 CP / DCP / PCP

```text
主要 group：
  DCP group
  PCP group

主要通信：
  query all-gather；
  LSE all-gather；
  output reduce-scatter / all-reduce；
  a2a pack/unpack combine；
  merge_attn_states。

典型用途：
  长上下文 attention partial state 合并。
```

---

## 15. 源码阅读路线

如果要系统读源码，建议按这个顺序：

```text
1. vllm/distributed/parallel_state.py
   先看 GroupCoordinator，以及 all_reduce / all_gather / send_tensor_dict 等统一接口。

2. vllm/distributed/communication_op.py
   看 TP 快捷通信 API。

3. vllm/distributed/device_communicators/base_device_communicator.py
   看设备通信器抽象，以及 All2AllManagerBase。

4. vllm/distributed/device_communicators/cuda_communicator.py
   看 CUDA all-reduce 后端选择、reduce_scatter、send/recv、all2all manager 初始化。

5. vllm/distributed/pp_transport/
   看 PPTransport / NcclTransport / CopyEngineTransport。

6. vllm/v1/worker/gpu_worker.py 和 vllm/v1/worker/gpu/pp_utils.py
   看 PP intermediate_tensors 的 recv / send 和 sampled token broadcast。

7. vllm/distributed/device_communicators/all2all.py
   看 MoE allgather + reducescatter 和 DeepEP / MoRI / NIXL / FlashInfer 等 all2all manager。

8. vllm/model_executor/layers/fused_moe/modular_kernel.py
   看 MoE forward 为什么拆成 Router / Dispatch / Experts / Combine。

9. vllm/model_executor/layers/fused_moe/all2all_utils.py
   看 MoE prepare/finalize 如何绑定 all2all manager。

10. vllm/v1/attention/ops/dcp.py
    看 CP 的 ag_rs / a2a LSE merge。

11. vllm/v1/attention/ops/merge_attn_states.py
    看 attention partial state merge。

12. vllm/v1/worker/gpu/dp_utils.py 和 vllm/v1/worker/dp_utils.py
    看 DP 同步 batch execution metadata。

13. vllm/v1/executor/abstract.py 和 multiproc_executor.py
    看 collective_rpc 控制面。
```

---

## 16. 本篇结论

```text
1. vLLM 的通信不是单一 torch.distributed 调用，而是一套分层通信栈：
   Executor 控制面 RPC、GroupCoordinator、device communicator、专用 MoE / CP / PP 语义通信。

2. communication_op.py 主要是 TP 快捷封装；真正的 group 管理和通信分发在 parallel_state.py 的 GroupCoordinator。

3. CUDA all-reduce 会按 NCCL symmetric memory、QuickAllReduce、FlashInfer PCIe IPC、FlashInfer、AITER、CustomAllreduce、batch-invariant、SymmMem、PyNccl、torch fallback 的顺序动态选择。

4. PP 通信由 PPTransport 承载，NCCL 路径内部是 stage 间 tensor_dict send/recv，传的是 intermediate_tensors，并会和 TP all-gather 优化联动；还有 copy engine 可选。

5. MoE EP 通信不是普通 tensor all-reduce，而是 router → dispatch → expert compute → combine 的 token-level all-to-all 语义。

6. DCP / CP attention 通信不能简单相加 partial output，必须携带 softmax LSE，并通过 LSE merge 保证数值正确。

7. DP 相关链路既有控制面请求路由，也有小 tensor all-reduce 同步 padding、ubatch、cudagraph mode 等执行状态。

8. collective_rpc 是控制面，torch collective / GroupCoordinator 是数据面；混淆这两层会导致对 vLLM 并行执行链路的理解错误。
```
