#!/usr/bin/env bash
# GLM-5.3-Flash TP8 单进程 + mooncake 池 + PEER2PEER，运行在 28 容器 pd28-norootinfo 内。
# 对齐 2026-12-04 N14 矩阵配置：enable_prefix_caching=False，use_layerwise=False。
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_HOST_IP=195.121.12.28
export HCCL_IF_IP=195.121.12.28
export GLOO_SOCKET_IFNAME=enp161s0f0
export TP_SOCKET_IFNAME=enp161s0f0
export HCCL_SOCKET_IFNAME=enp161s0f0
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export HCCL_CONNECT_TIMEOUT=1200
export HCCL_EXEC_TIMEOUT=3600
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.link_priority":"PEER2PEER"}'
export MOONCAKE_MASTER=127.0.0.1:50051
export MOONCAKE_CONFIG_PATH=/home/dsv41-pd/glm_peer_1208/mooncake.json

exec vllm serve /home/weight/GLM-5.3-Flash-w8a8-mxfp8 \
  --host 195.121.12.28 \
  --port 8000 \
  --served-model-name glm \
  --tensor-parallel-size 8 \
  --trust-remote-code \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.85 \
  --quantization ascend \
  --enforce-eager \
  --no-enable-prefix-caching \
  --disable-log-stats \
  --kv-transfer-config '{"kv_connector":"AscendStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"1","use_layerwise":false}}'
