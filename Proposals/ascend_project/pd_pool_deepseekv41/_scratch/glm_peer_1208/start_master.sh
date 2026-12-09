#!/usr/bin/env bash
# GLM-5.3-Flash TP8 单进程 + mooncake + PEER2PEER，运行在 28 容器 pd28-norootinfo 内。
cd /home/dsv41-pd/glm_peer_1208 || exit 1
exec /usr/local/python3.12.13/lib/python3.12/site-packages/mooncake/mooncake_master \
  --port 50051 \
  --metrics_port 50052 \
  --eviction_high_watermark_ratio 0.8 \
  --eviction_ratio 0.05 \
  --default_kv_lease_ttl 120000
