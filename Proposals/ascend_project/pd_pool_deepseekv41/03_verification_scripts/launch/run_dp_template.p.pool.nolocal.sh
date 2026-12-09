#!/usr/bin/env bash
# DSV4.1-Flash P 模板（28）：PD 直传 + mooncake 池。
# 由 launch_online_dp.py 调用：$1 devices, $2 api port, $3 dp size, $4 dp rank, $5 dp address, $6 dp rpc port, $7 tp size
nic_name="enp161s0f0"
local_ip="195.121.12.28"
MODEL_PATH="/home/weight/DeepSeek-V4.1-Flash-1017"

export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_HOST_IP="$local_ip"
export HCCL_IF_IP="$local_ip"
export GLOO_SOCKET_IFNAME="$nic_name"
export TP_SOCKET_IFNAME="$nic_name"
export HCCL_SOCKET_IFNAME="$nic_name"
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export HCCL_BUFFSIZE=1024
export HCCL_CONNECT_TIMEOUT=1200
export HCCL_EXEC_TIMEOUT=3600
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ASCEND_RT_VISIBLE_DEVICES="$1"
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["uboe:device"]}'
export MOONCAKE_MASTER=195.121.10.26:30050
export MOONCAKE_CONFIG_PATH=/home/dsv41-pd/pd_26_28/mooncake.json

exec vllm serve "$MODEL_PATH" \
  --host "$local_ip" \
  --port "$2" \
  --served-model-name dsv41 \
  --data-parallel-size "$3" \
  --data-parallel-size-local 1 \
  --data-parallel-rank "$4" \
  --data-parallel-address "$5" \
  --data-parallel-rpc-port "$6" \
  --tensor-parallel-size "$7" \
  --enable-expert-parallel \
  --max-model-len 1048576 \
  --max-num-batched-tokens 5120 \
  --max-num-seqs 16 \
  --gpu-memory-utilization 0.90 \
  --block-size 128 \
  --quantization deepseek_v4_fp8 \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
  --tokenizer-mode deepseek_v41 \
  --tool-call-parser deepseek_v41 \
  --reasoning-parser deepseek_v41 \
  --enable-auto-tool-choice \
  --trust-remote-code \
  --no-enable-prefix-caching \
  --swa-bounded-replay \
  --enforce-eager \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":true}' \
  --additional-config '{"multistream_engram_overlap": false,"multistream_overlap_shared_expert": true}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeHybridConnector","kv_role":"kv_producer","kv_port":26010,"kv_connector_extra_config":{"prefill":{"dp_size":8,"tp_size":1},"decode":{"dp_size":8,"tp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"mooncake","use_layerwise":false}}]}}'
