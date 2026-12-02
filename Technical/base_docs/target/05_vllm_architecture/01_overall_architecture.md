# vLLM 整体架构

> 来源：`vLLM整体架构&多进程管理&进程间通信介绍` p1-p10

## 1. 四类进程

| 进程 | 主要组成 | 职责 |
|---|---|---|
| `vllm serve` | Api_server、AsyncLLM | 监听请求、请求处理、流式返回 |
| `VLLM_DP_Coordinator` | publish/output 通道 | DP wave 管理、负载信息分发 |
| `EngineCore_DP{global_index}` | Scheduler、Executor | 调度、推理下发 |
| `VllmWorker-{rank}` | Worker、ModelRunner | 单卡模型执行 |

## 2. 模块职责

### vllm serve
- **Api_server**：监听端口、协议解析、流式返回；不同接口处理流程代码独立
- **AsyncLLM**：
  - `InputProcessor`：事件触发式，请求到达时处理
  - `OutputProcessor`：协程循环监听 EngineCore 返回，后处理后写入异步队列
  - `DPAsyncMPClient`：与 EngineCore 通信

### EngineCore
- `Scheduler`：请求调度
- `Executor`：拉起 Worker、下发执行
- 三线程模型：
  | 线程 | 职责 |
  |---|---|
  | `process_input_sockets` | 监听外部通信，写入 `input_queue` |
  | `process_output_sockets` | 从 `output_queue` 读取，发送给 CoreClient / DPCoordinator |
  | `busy_loop`（主线程） | 推理主循环：处理 input_queue、执行推理、写 output_queue；`step_fn` 完成调度与下发 |

### VllmWorker
- `Worker`：设备管理
- `ModelRunner`：模型前向、KV Cache 管理

## 3. 请求链路

```
用户请求
  → Api_server
  → AsyncLLM.InputProcessor（事件触发）
  → CoreClient.input_socket(ROUTER)
  → EngineCore.input_queue
  → busy_loop / step_fn（Scheduler + Executor）
  → ModelRunner 执行
  → output_queue
  → process_output_sockets
  → CoreClient.output_socket(PULL)
  → AsyncLLM.OutputProcessor
  → 流式返回
```

## 4. DP 场景下的角色

| 角色 | 数量 | 说明 |
|---|---|---|
| Api_server | 默认 = DP 数（可调） | 多进程监听同一端口，由 Linux 内核做负载均衡 |
| DPCoordinator | 1 | 收集所有 EngineCore 负载，分发给所有 CoreClient |
| EngineCore | = DP 数 | 每个 DP 一个 |
| Worker | = TP × PP × ... | 每个 rank 一个 |

> 注意：Api_server 与 EngineCore 不是一一对应，所有 CoreClient 均可向所有 EngineCore 发送请求。

## 5. 设计要点

1. **CoreClient 具备独立拉起完整后端的能力**，用于与 offline 模式代码复用；
2. **请求处理与推理执行完全解耦**，通过 socket + 异步队列；
3. **OutputProcessor 是协程循环**，不是事件回调，保证输出顺序；
4. **busy_loop 是推理后端核心**，`step_fn` 内完成调度与下发。

## 6. 相关文件

- 部署模式与 IPC：[02_multi_process_deployment_and_ipc.md](02_multi_process_deployment_and_ipc.md)
- 推理方案中的位置：[../04_inference_solutions/02_large_ep_and_pd_disaggregation.md](../04_inference_solutions/02_large_ep_and_pd_disaggregation.md)
