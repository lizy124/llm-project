# vLLM 多进程部署与 IPC

> 来源：`vLLM整体架构&多进程管理&进程间通信介绍` p3-p9/p11-p12

## 1. 七种部署模式

示例统一为：双节点，DP4 / PP2 / TP2 / EP16。

### 模式 1：单节点多 DP（默认）

```bash
vllm serve -dp 4 -pp 2 -tp 2 --enable-expert-parallel
```

- 分别拉起 api_server、DPCoordinator、EngineCore
- 默认 api_server 数 = DP 数
- 多个 api_server 监听**同一端口**，Linux 内核做进程间负载均衡

### 模式 2：单节点多 DP + 指定 api_server 数

```bash
vllm serve -dp 4 -pp 2 -tp 2 --enable-expert-parallel --api-server-count 1
```

- 主进程直接拉起 Server 和 AsyncLLM
- CoreClient 内部拉起 DPCoordinator 和 EngineCore 子进程

### 模式 3：多节点多 DP（headless）

```bash
# 主节点
vllm serve -dp 4 --data-parallel-size-local 2 -pp 2 -tp 2 --enable-expert-parallel
# 从节点
vllm serve -dp 4 --data-parallel-size-local 2 --data-parallel-start-rank 2 \
  -pp 2 -tp 2 --enable-expert-parallel --headless
```

- 主节点拉起全部 api_server + DPCoordinator + 本节点 EngineCore
- 从节点 `--headless`，只起本节点 EngineCore

### 模式 4：多节点多 DP + hybrid_lb

```bash
# 主节点和从节点都加 --data-parallel-hybrid-lb
```

- 主节点起 api_server + DPCoordinator + EngineCore
- 从节点起 api_server + EngineCore
- CoreClient / EngineCore 只与节点内对端通信
- DPCoordinator 与全局 CoreClient/EngineCore 通信
- 每节点对外暴露一个端口；节点间负载均衡需上层管理

### 模式 5：多节点多 DP + external_lb

```bash
# 每个 DP 一个 vllm serve，独立端口
vllm serve -dp 4 --data-parallel-size-local 1 -pp 2 -tp 2 \
  --enable-expert-parallel --data-parallel-external-lb
```

- 每个 DP 独立监听端口
- `dp_rank=0` 的实例负责拉起 DPCoordinator
- 所有负载均衡由上层管理

### 模式 6：多节点多 DP + multi_port_external_lb

```bash
--data-parallel-multi-port-external-lb
```

- 每节点只起一个主进程
- 额外提供 **supervisor server**，管理节点内所有 api server
- supervisor 只提供就绪探针和健康检查
- `--port` 为节点内第一个端口，其余端口依次 +1
- `dp_rank=0` 起 DPCoordinator

### 模式 7：DP 跨机（--nnodes）

```bash
# node0
vllm serve -dp 2 --data-parallel-size-local 1 -pp 4 -tp 2 \
  --enable-expert-parallel --nnodes 4 --node-rank 0
# node1-3 加 --headless --node-rank N
```

- 主节点拉起全部 api_server + DPCoordinator
- 所有从节点 `--headless`
- DP 内非主节点只拉起 Executor（用于拉起 worker）

## 2. 模式选择建议

| 场景 | 推荐模式 |
|---|---|
| 单机多 DP | 模式 1（默认）或模式 2（减少 api_server） |
| 多机多 DP，内网互通 | 模式 3（headless） |
| 需要节点级独立入口 | 模式 4（hybrid_lb） |
| 已有外部负载均衡器 | 模式 5（external_lb） |
| 希望每节点单进程管理 | 模式 6（multi_port_external_lb） |
| DP 跨机（单 DP 跨节点） | 模式 7（--nnodes） |

## 3. IPC socket 拓扑

### CoreClient

| socket | 类型 | 作用 |
|---|---|---|
| `input_socket` | ROUTER | 向 EngineCore 发送 ADD / ABORT / UTILITY |
| `output_socket` | PULL | 接收推理输出与报错，位于 output_queue_task |
| `first_req_send_socket` | PAIR | 进程内通知新 wave / 弹性 EP 扩缩容 |
| `first_req_rcv_socket` | PAIR | 进程内接收，位于 stats_update_task |
| `socket` | XSUB | 与 DPCoordinator 互发 wave / 负载信息 |

### EngineCore

| 线程 / socket | 类型 | 作用 |
|---|---|---|
| `process_input_sockets` → `input_sockets` | DEALER | 与 CoreClient 数量相等，收 ADD/ABORT/UTILITY |
| `process_input_sockets` → `coord_socket` | XSUB | 向 DPCoordinator 订阅，收 READY / START_DP_WAVE |
| `process_output_sockets` → `output_sockets` | PUSH | 向 CoreClient 发推理输出与报错 |
| `process_output_sockets` → `coord_socket` | PUSH | 向 DPCoordinator 发 wave 与负载 |

### DPCoordinator

| socket | 类型 | 作用 |
|---|---|---|
| `publish_front` | XPUB | 收 CoreClient 信息，回发 EngineCore 的 wave 与负载 |
| `output_back` | PULL | 收 EngineCore 的 wave 与负载 |
| `publish_back` | XPUB | 收 EngineCore 订阅，下发 START_DP_WAVE |

## 4. 通信模型总结

```
CoreClient (ROUTER) ──► EngineCore (DEALER)     请求下发
EngineCore (PUSH)   ──► CoreClient (PULL)       结果回传
CoreClient (XSUB) ◄──► DPCoordinator (XPUB)     负载/wave
EngineCore (XSUB/PUSH) ◄──► DPCoordinator       订阅/上报
```

- 请求与结果走**两条独立通道**，避免相互阻塞
- DPCoordinator 只做信息汇聚与 wave 控制，不参与数据面
- 节点内通信与跨节点通信在 hybrid_lb 下分离

## 5. 常见问题定位提示

| 现象 | 可能原因 |
|---|---|
| 多 api_server 请求分布不均 | 依赖内核负载均衡，非严格轮询 |
| DP worker 长时间未 ready | EngineCore 未完成初始化 / wave 未下发 |
| hybrid_lb 下跨节点请求异常 | 节点间负载均衡需上层实现，vLLM 不做 |
| external_lb 下端口冲突 | 每个 DP 独立端口，需自行规划 |
| multi_port 端口占用 | `--port` 起依次 +1，需预留连续端口段 |

## 6. 相关文件

- 整体架构：[01_overall_architecture.md](01_overall_architecture.md)
- PD 分离中的部署形态：[../04_inference_solutions/02_large_ep_and_pd_disaggregation.md](../04_inference_solutions/02_large_ep_and_pd_disaggregation.md)
