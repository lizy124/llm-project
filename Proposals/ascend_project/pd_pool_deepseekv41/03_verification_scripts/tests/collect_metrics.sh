#!/bin/bash
# 指标快照：8 P @28 + 8 D @26 + master @26，仅保留与池命中/缓存相关的行。
# 用法：collect_metrics.sh <输出文件>
out="${1:?usage: collect_metrics.sh <out_file>}"
: > "$out"
for i in $(seq 7100 7107); do
  echo "===== P 195.121.12.28:$i =====" >> "$out"
  curl -s -m 5 "http://195.121.12.28:$i/metrics" | grep -E 'external_prefix_cache|ascend_store|prefix_cache_(queries|hits)_total|num_requests_(running|waiting)' >> "$out"
done
for i in $(seq 7100 7107); do
  echo "===== D 195.121.10.26:$i =====" >> "$out"
  curl -s -m 5 "http://195.121.10.26:$i/metrics" | grep -E 'external_prefix_cache|ascend_store|prefix_cache_(queries|hits)_total|num_requests_(running|waiting)' >> "$out"
done
echo "===== master 195.121.10.26:30052 =====" >> "$out"
curl -s -m 5 "http://195.121.10.26:30052/metrics" | grep -iE 'key|evict|segment|lease' >> "$out"
