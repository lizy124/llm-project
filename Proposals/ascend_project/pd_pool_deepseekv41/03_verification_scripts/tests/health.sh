#!/bin/bash
# DSV4.1 26/28 健康检查：8 P @28 + 8 D @26 + proxy @26 + master 指标端口。
# 运行位置：26 宿主（只需 curl）。
p=0; d=0
for i in $(seq 7100 7107); do
  c=$(curl -s -o /dev/null -w '%{http_code}' -m 3 "http://195.121.12.28:$i/health")
  echo -n "P 195.121.12.28:$i=$c "
  [ "$c" = "200" ] && p=$((p+1))
done
echo
for i in $(seq 7100 7107); do
  c=$(curl -s -o /dev/null -w '%{http_code}' -m 3 "http://195.121.10.26:$i/health")
  echo -n "D 195.121.10.26:$i=$c "
  [ "$c" = "200" ] && d=$((d+1))
done
echo
echo "healthy=$((p+d))/16 (P=$p/8 D=$d/8)"
echo -n "proxy healthcheck: "; curl -s -m 3 "http://195.121.10.26:8200/healthcheck"; echo
echo -n "master metrics: "; curl -s -o /dev/null -w '%{http_code}\n' -m 3 "http://195.121.10.26:30052/metrics"
