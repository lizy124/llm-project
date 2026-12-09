#!/usr/bin/env bash
# 26（D）拉起 8 个 DP decode 引擎，运行在容器 pd26-norootinfo 内。
cd /home/dsv41-pd/pd_26_28 || exit 1
exec python3 launch_online_dp.py \
  --dp-size 8 \
  --tp-size 1 \
  --dp-size-local 8 \
  --dp-rank-start 0 \
  --dp-address 195.121.10.26 \
  --dp-rpc-port 12321 \
  --vllm-start-port 7100
