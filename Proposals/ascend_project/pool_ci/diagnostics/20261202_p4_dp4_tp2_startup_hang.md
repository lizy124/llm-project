# debug-p4-dp4-tp2-startup-hang

## 现象

195.121.12.28 容器 `pr22953-dsv41`，DeepSeek-V4.1-Flash、DP4×TP2、DSpark5：

- P4 Memcache Pool 腿两轮（`p4_memcache_full_mesh_run1.log` / `run2.log`）均在
  `Encoder cache will be initialized ...`（TP0 rank）后停滞，约 600s 后
  `TimeoutError: Timed out waiting for data parallel worker 0 to start`。
- 无 Pool 对照腿（`p4_ctrl_probe_run1.log` / `run2.log`）在同一位置复现，
  说明不是 Memcache 数据面问题。
- TP1 rank 最后日志停在 `dspark_head Initial profiling/warmup`；从未出现
  `[backbone] Starting torch.compile`，也未分配 KV cache。
- P2（DP8×TP1）同一模型可正常启动，差异集中在 TP2/EP8 组网。

## 假设（可证伪）

| ID | 假设 | 观察点 |
|---|---|---|
| H1 | encoder profiling 在 TP0 等待 TP1/HCCL 集合通信，TP1 未到达形成死锁 | py-spy 栈中 TP0 位于 encoder/collective；TP1 位于另一侧 collective 或 barrier |
| H2 | backbone 编译前卡在 TP HCCL communicator 初始化（CCU_SCHED 等环境） | 栈中出现 HCCL/CCL init、`Initialize` 等 |
| H3 | DSpark + TP2 的 draft 路径死锁（dspark 编译完成后进入下一阶段时阻塞） | 栈中位于 dspark/speculator 相关代码 |
| H4 | 显存/内存 profiling 卡住（4 image items、0.9 利用率、TP2 分片） | 栈中位于 memory profiling / allocator，NPU HBM 不再变化 |
| H5 | 基础设施偶发 | 已三轮同点复现，倾向排除 |

## 证据采集

- 环境：`D:\vllm_work_space\project`（记录文件），容器 `/vllm-workspace/vllm-ascend`
- 探针：`/tmp/p4_ctrl_probe.py`（无 Pool，沿用 P4 用例 `_leg(False, ...)`）
- 日志：宿主机 `/home/pr22953-dsv41/logs/p4_ctrl_probe_run2.log`
- 工具：容器内 `py-spy 0.4.4`，对 8 个 `VLLM::Worker_DP*` 和 EngineCore 抓栈

## 已确认证据（2026-12-03 02:26 / 02:34）

Python 栈（`p4_stacks_20261203_022221.txt`）：

- 8 个 `VLLM::Worker_DP*` 的 MainThread 全部位于：
  `DeepseekV41ViT.forward (vllm_ascend/models/deepseek_v41/vision.py:105)`
  → `EncoderRunner.profile_encoder_cache` → `NPUWorker.determine_available_memory`。
- 4 个 `VLLM::EngineCore_DP*` 位于 `Executor.determine_available_memory` 的
  `collective_rpc` 等待，说明 EngineCore 在等 worker 返回 profiling 结果。
- vision.py:105 是 `cos = cos.to(device=x.device)`。

native 栈（`p4_native_20261203_023104.txt`，`py-spy dump --native`）：

```text
read (libc.so.6)
eventfd_read (libc.so.6)
0xffff... (libtorch_npu.so)
0xffff... (libtorch_npu.so)
DeepseekV41ViT.forward (vision.py:105)
```

- TP0（`DP0_TP0_EP0`）和 TP1（`DP0_TP1_EP1`）完全一致，均阻塞在
  `libtorch_npu` 的 eventfd 等待，不是 rank 间 collective 错位。
- 停滞时每卡 HBM 约 53 GB / 96 GB，仍有充足余量，不属于显存耗尽。
- 容器环境 `TASK_QUEUE_ENABLE=1`（torch_npu 异步任务队列开启）。

## 假设状态

| ID | 结论 | 依据 |
|---|---|---|
| H1 TP0/TP1 collective 错位 | REJECTED | 8 个 rank 都在同一个本地 `cos.to(device)`，不在通信调用 |
| H2 HCCL communicator 初始化卡住 | REJECTED（当前阶段） | 栈中无 HCCL/init 帧 |
| H3 DSpark 路径死锁 | REJECTED（当前阶段） | 栈在 vision encoder profiling |
| H4 显存/内存 profiling 卡住 | PARTIAL | 确实在 profile_run，但 HBM 充足，阻塞点是 H2D 同步 |
| H6 torch_npu 任务队列完成事件不返回 | TESTING | native 栈为 libtorch_npu `eventfd_read`；用 `TASK_QUEUE_ENABLE=0` 复测 |

## 当前状态

正在用 `TASK_QUEUE_ENABLE=0` 复跑无 Pool 对照腿，判断是否由 torch_npu 异步任务队列触发。
