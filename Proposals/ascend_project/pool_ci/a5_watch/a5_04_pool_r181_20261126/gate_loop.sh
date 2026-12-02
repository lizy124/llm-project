#!/bin/bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export TEST_MF_TRANSPORT_FULL_MESH=1
export MF_HYBM_ENABLE_4K_PAGE=1
N=$1
I=$2
LOG=/tmp/gate_loop_${N}_${I}.log
start=$(date +%s)
timeout -k 10 120 mfcli benchmark --protocol device_urma --device 0 --local-rank-size $N --copysize 2097152 --copy-count 10 read > $LOG 2>&1
rc=$?
elapsed=$(( $(date +%s) - start ))
table=$(grep -c 'BW(GB/s)' $LOG)
exited=$(grep -m1 -o 'rank [0-9]*: process exited with code -[0-9]*' $LOG | head -1)
echo "N=$N iter=$I rc=$rc elapsed=${elapsed}s table=$table ${exited}"
pkill -9 -f mfcli 2>/dev/null
sleep 2
