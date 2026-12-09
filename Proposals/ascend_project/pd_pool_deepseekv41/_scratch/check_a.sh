#!/bin/bash
date '+%T'
for i in 7100 7101 7102 7103 7104 7105 7106 7107; do
  echo -n "P$i "
  curl -s -m 3 "http://195.121.12.28:$i/metrics" \
    | grep -E '^vllm:(ascend_store_load_get_keys_total|external_prefix_cache_hits_total|num_requests_running)' \
    | tr '\n' ' '
  echo
done
echo -n "D proto "
for i in 7100 7101 7102 7103 7104 7105 7106 7107; do
  echo -n "D$i="
  curl -s -m 3 "http://195.121.10.26:$i/metrics" \
    | grep -E '^vllm:external_prefix_cache_hits_total' | awk '{print $2}'
done
echo -n "master "
curl -s -m 3 "http://195.121.10.26:30052/metrics" | grep -E '^master_key_count'
echo -n "proxy "
curl -s -m 3 "http://195.121.10.26:8200/healthcheck"
echo
