# 05 vLLM 架构

本目录回答：**vLLM 有哪些进程**、**怎么部署**、**进程间怎么通信**。

| 文档 | 内容 |
|---|---|
| [01_overall_architecture.md](01_overall_architecture.md) | 四类进程、模块职责、请求链路、EngineCore 三线程 |
| [02_multi_process_deployment_and_ipc.md](02_multi_process_deployment_and_ipc.md) | 7 种 DP 部署模式、socket 拓扑、问题定位提示 |

## 关键结论

1. **四类进程**：vllm serve / DPCoordinator / EngineCore / Worker，职责严格分层；
2. **Api_server 数默认等于 DP 数**，多进程监听同一端口，由内核做负载均衡；
3. **请求与结果走独立通道**（ROUTER/PULL），DPCoordinator 只做信息汇聚；
4. **7 种部署模式**覆盖单机、多机、external_lb、multi_port、跨机 DP；
5. 池化场景关注点：EngineCore 初始化（hybm/memcache）是否完成、DP worker 是否 ready、wave 是否正常下发。

## 与其他目录的关系

- 上层的 PD 分离 / 大 EP 部署形态：[../04_inference_solutions/02_large_ep_and_pd_disaggregation.md](../04_inference_solutions/02_large_ep_and_pd_disaggregation.md)
- KV 池化在引擎中的位置：[../04_inference_solutions/03_kv_cache_multi_tier_pooling.md](../04_inference_solutions/03_kv_cache_multi_tier_pooling.md)
