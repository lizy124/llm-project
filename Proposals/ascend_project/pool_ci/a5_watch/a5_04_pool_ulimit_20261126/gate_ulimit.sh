#!/bin/bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export TEST_MF_TRANSPORT_FULL_MESH=1
export MF_HYBM_ENABLE_4K_PAGE=1
echo "ulimit_l=$(ulimit -l) full_mesh=$TEST_MF_TRANSPORT_FULL_MESH"
start=$(date +%s)
timeout 130 mfcli benchmark --protocol device_urma --device 0 --local-rank-size 8 --copysize 2097152 --copy-count 10 read
rc=$?
echo "gate_rc=$rc elapsed=$(( $(date +%s) - start ))s"
