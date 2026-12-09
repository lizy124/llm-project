#!/usr/bin/env bash
# PD 负载均衡 proxy，运行在 26 容器 pd26-norootinfo 内；8 个 P 在 28，8 个 D 在 26。
exec python3 /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
  --host 0.0.0.0 \
  --port 8200 \
  --prefiller-hosts 195.121.12.28 195.121.12.28 195.121.12.28 195.121.12.28 195.121.12.28 195.121.12.28 195.121.12.28 195.121.12.28 \
  --prefiller-ports 7100 7101 7102 7103 7104 7105 7106 7107 \
  --decoder-hosts 195.121.10.26 195.121.10.26 195.121.10.26 195.121.10.26 195.121.10.26 195.121.10.26 195.121.10.26 195.121.10.26 \
  --decoder-ports 7100 7101 7102 7103 7104 7105 7106 7107
