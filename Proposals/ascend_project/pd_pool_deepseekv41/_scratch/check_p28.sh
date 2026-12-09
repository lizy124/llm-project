#!/bin/bash
echo "=== launcher_p.log tail ==="
docker exec pd28-norootinfo bash -lc "tail -80 /home/dsv41-pd/pd_26_28/launcher_p.log"
echo "=== error lines ==="
docker exec pd28-norootinfo bash -lc "grep -nE 'Traceback|RuntimeError|Error|OOM|Killed|abort|SIG|exited|FAILED' /home/dsv41-pd/pd_26_28/launcher_p.log | tail -60"
echo "=== vllm processes ==="
docker exec pd28-norootinfo bash -lc "ps -eo pid,ppid,etime,args | grep 'vllm serve' | grep -v grep | awk '{print \$1, \$2, \$3, \$4}'"
