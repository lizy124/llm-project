#!/bin/bash
# 启动 Qwen3.8 TP8 服务并挂 profiler。
# 用法:
#   HOST_IP=195.121.10.26 RUN_DIR=/home/dsv41-pd/profile_runs/xxx bash start_vllm.sh
set -euo pipefail

HOST_IP=${HOST_IP:?请设置 HOST_IP}
RUN_DIR=${RUN_DIR:?请设置 RUN_DIR}
MODEL=${MODEL:-/home/weight/Qwen3.8-27B-w8a8-mxfp8}
PORT=${PORT:-8000}
SERVED_NAME=${SERVED_NAME:-qwen38}

source /usr/local/Ascend/ascend-toolkit/set_env.sh
mkdir -p "$RUN_DIR/raw" "$RUN_DIR/logs" "$RUN_DIR/conf"
cd /home/dsv41-pd

export MMC_LOCAL_CONFIG_PATH=$RUN_DIR/conf/mmc-local.conf
export LD_LIBRARY_PATH=/usr/local/python3.12.13/lib/python3.12/site-packages/memfabric_hybrid/lib:/usr/local/python3.12.13/lib/python3.12/site-packages/memcache_hybrid/lib:$LD_LIBRARY_PATH
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["uboe:device"]}'
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

exec vllm serve "$MODEL" \
  --host "$HOST_IP" \
  --port "$PORT" \
  --served-model-name "$SERVED_NAME" \
  --tensor-parallel-size 8 \
  --quantization ascend \
  --max-model-len 4096 \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.85 \
  --trust-remote-code \
  --enforce-eager \
  --no-enable-prefix-caching \
  --kv-transfer-config '{"kv_connector":"AscendStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":false}}' \
  --profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$RUN_DIR/raw\",\"torch_profiler_with_stack\":true}" \
  > "$RUN_DIR/logs/service.log" 2>&1
