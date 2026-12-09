#!/usr/bin/env bash
# mooncake master，运行在 26 容器 pd26-norootinfo 内；工作目录 /home/dsv41-pd/pd_26_28。
cd /home/dsv41-pd/pd_26_28 || exit 1
exec /usr/local/python3.12.13/lib/python3.12/site-packages/mooncake/mooncake_master \
  --port 30050 \
  --metrics_port 30052 \
  --eviction_high_watermark_ratio 0.8 \
  --eviction_ratio 0.05 \
  --default_kv_lease_ttl 900000
