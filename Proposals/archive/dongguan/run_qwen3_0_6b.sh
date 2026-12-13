#!/bin/bash
# 启动 Qwen3-0.6B 的 OpenAI 兼容服务（Ascend NPU 单卡）

set -o pipefail

#### 可修改项 ####
export PORT=8000
export ASCEND_RT_VISIBLE_DEVICES=0

MODEL_PATH=${MODEL_PATH:-/workspace/user_id/weight/Qwen3-0.6B}
SERVED_NAME=${SERVED_NAME:-qwen3-0.6b}
LOG_FILE=${LOG_FILE:-/workspace/server_qwen3_0.6b.log}
##################

export HCCL_OP_EXPANSION_MODE="AIV"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

if [ ! -f "${MODEL_PATH}/config.json" ]; then
  echo "模型目录不完整，缺少 ${MODEL_PATH}/config.json" >&2
  exit 1
fi

vllm serve "${MODEL_PATH}" \
  --served-model-name "${SERVED_NAME}" \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --tensor-parallel-size 1 \
  --max-model-len 8192 \
  --max-num-seqs 64 \
  --gpu-memory-utilization 0.9 \
  2>&1 | tee "${LOG_FILE}"
