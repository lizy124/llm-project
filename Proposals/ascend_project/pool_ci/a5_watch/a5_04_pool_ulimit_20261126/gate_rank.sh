#!/bin/bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export TEST_MF_TRANSPORT_FULL_MESH=1
export MF_HYBM_ENABLE_4K_PAGE=1
R=$1
echo "ulimit_l=$(ulimit -l) rank_size=$R"
start=$(date +%s)
timeout 130 mfcli benchmark --protocol device_urma --device 0 --local-rank-size $R --copysize 2097152 --copy-count 10 read >/tmp/gate_$R.log 2>&1
rc=$?
echo "rank_size=$R rc=$rc elapsed=$(( $(date +%s) - start ))s"
grep -E 'rank [0-9]+: process exited|create bm handle failed|bandwidth|throughput|ERROR' /tmp/gate_$R.log | tail -6
