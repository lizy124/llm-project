#!/bin/bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONHASHSEED=0
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export HCCL_BUFFSIZE=1600
export HCCL_CONNECT_TIMEOUT=1200
export HCCL_EXEC_TIMEOUT=2040
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TEST_MF_TRANSPORT_FULL_MESH=1
export MMC_LOCAL_CONFIG_PATH=/mnt/share/tmp_validation/pool_r181_20261126/mmc-local.conf
echo $$ > /mnt/share/tmp_validation/pool_r181_20261126/serve8.sh.pid
echo "start=$(date '+%F %T') full_mesh=$TEST_MF_TRANSPORT_FULL_MESH dp=8 tp=1" > /mnt/share/tmp_validation/pool_r181_20261126/serve8.log
exec vllm serve /mnt/share/weight/Qwen3.8-27B-w8a8   --served-model-name qwen38-27b-w8a8-pool   --data-parallel-size 8   --tensor-parallel-size 1   --max-model-len 18048   --max-num-batched-tokens 4096   --block-size 128   --gpu-memory-utilization 0.9   --quantization ascend   --enable-prefix-caching   --trust-remote-code   --host 0.0.0.0   --port 18002   --kv-transfer-config '{"kv_connector":"AscendStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"1","use_layerwise":false,"load_async":false}}' >> /mnt/share/tmp_validation/pool_r181_20261126/serve8.log 2>&1
