#!/bin/bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export TEST_MF_TRANSPORT_FULL_MESH=1
export MF_HYBM_ENABLE_4K_PAGE=1
R=$1
LOG=/tmp/gate_$R.log
echo "----- rank_size=$R start=$(date +%H:%M:%S) ulimit_l=$(ulimit -l) -----"
start=$(date +%s)
timeout -k 10 120 mfcli benchmark --protocol device_urma --device 0 --local-rank-size $R --copysize 2097152 --copy-count 10 read > $LOG 2>&1
rc=$?
echo "rank_size=$R rc=$rc elapsed=$(( $(date +%s) - start ))s"
echo "--- anomalies (first 8) ---"
grep -n -m 8 -E 'ERROR|Assert|process exited|create bm handle failed|OpenEndpoint|InitTransManager' $LOG | cut -c1-220
echo "--- tail 2 ---"
tail -2 $LOG | cut -c1-220
pkill -9 -f mfcli 2>/dev/null
sleep 2
