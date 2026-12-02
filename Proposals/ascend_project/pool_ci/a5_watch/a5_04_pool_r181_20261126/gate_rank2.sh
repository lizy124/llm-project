#!/bin/bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export TEST_MF_TRANSPORT_FULL_MESH=1
export MF_HYBM_ENABLE_4K_PAGE=1
N=$1
LOG=/tmp/gate2_$N.log
echo "----- rank_size=$N run2 start=$(date +%H:%M:%S) -----"
start=$(date +%s)
timeout -k 10 120 mfcli benchmark --protocol device_urma --device 0 --local-rank-size $N --copysize 2097152 --copy-count 10 read > $LOG 2>&1
rc=$?
echo "rank_size=$N rc=$rc elapsed=$(( $(date +%s) - start ))s"
echo "--- result lines ---"
grep -E 'GB/s|WrongBytes|bandwidth|per-rank|Total' $LOG | tail -8 | cut -c1-200
echo "--- first process-exited ---"
grep -m 3 -E 'process exited with code' $LOG | cut -c1-200
echo "--- first errors ---"
grep -m 5 -E 'ERROR' $LOG | cut -c1-200
pkill -9 -f mfcli 2>/dev/null
sleep 2
