#!/bin/bash
echo "=== P launcher: pool-related lines ==="
docker exec pd28-norootinfo bash -lc "grep -iE 'putend|putrevoke|transfer_fail|ascend_store|save|store' /home/dsv41-pd/pd_26_28/launcher_p.log | tail -40"
echo "=== proxy log tail ==="
docker exec pd26-norootinfo bash -lc "tail -15 /home/dsv41-pd/pd_26_28/proxy.log"
echo "=== P process state ==="
docker exec pd28-norootinfo bash -lc "ps -eo pid,pcpu,stat,args | grep -E 'vllm serve' | grep -v grep | awk '{print \$1, \$2, \$3, \$NF}'"
