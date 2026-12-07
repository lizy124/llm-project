#!/bin/bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
RUN=/home/dsv41-pd/profile_runs/20261207_qwen38_27
cd /home/dsv41-pd || exit 1
export MMC_LOCAL_CONFIG_PATH=$RUN/conf/mmc-local.conf
export LD_LIBRARY_PATH=/usr/local/python3.12.13/lib/python3.12/site-packages/memfabric_hybrid/lib:/usr/local/python3.12.13/lib/python3.12/site-packages/memcache_hybrid/lib:$LD_LIBRARY_PATH
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["uboe:device"]}'
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

exec vllm serve /home/weight/Qwen3.8-27B-w8a8-mxfp8 \
  --host 195.121.11.27 \
  --port 8000 \
  --served-model-name qwen38 \
  --tensor-parallel-size 8 \
  --quantization ascend \
  --max-model-len 4096 \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.85 \
  --trust-remote-code \
  --enforce-eager \
  --no-enable-prefix-caching \
  --kv-transfer-config '{"kv_connector":"AscendStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":false}}' \
  --profiler-config '{"profiler":"torch","torch_profiler_dir":"/home/dsv41-pd/profile_runs/20261207_qwen38_27/raw","torch_profiler_with_stack":true}' \
  > $RUN/logs/service.log 2>&1
