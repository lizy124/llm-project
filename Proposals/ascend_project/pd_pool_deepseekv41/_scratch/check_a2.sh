#!/bin/bash
date '+%T'
echo "--- P metrics (timeout 10s) ---"
for i in 7100 7101 7102 7103 7104 7105 7106 7107; do
  echo -n "P$i "
  curl -s -m 10 "http://195.121.12.28:$i/metrics" \
    | grep -E '^vllm:(ascend_store_load_get_keys_total|external_prefix_cache_queries_total|external_prefix_cache_hits_total|num_requests_running)' \
    | sed -E 's/\{[^}]*\}//' | tr '\n' ' '
  echo
done
echo "--- master put/get/key ---"
curl -s -m 5 "http://195.121.10.26:30052/metrics" \
  | grep -E '^master_(put|get|batch_put|batch_get|key_count|evicted)' | head -30
echo "--- proxy ---"
curl -s -m 5 "http://195.121.10.26:8200/healthcheck"
echo
