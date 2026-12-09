#!/bin/bash
# 27 单机：切换 ASCEND_GLOBAL_RESOURCE_CONFIG 并重启 8 个 rank。
# 用法：switch_proto_27.sh <uboe|peer>
set -u
MODE="${1:?usage: switch_proto_27.sh <uboe|peer>}"
D=/home/dsv41-pd/mc_single_1208
cd "$D" || exit 1

if [ ! -f run_dp_template.sh.uboe.bak ]; then
  cp run_dp_template.sh run_dp_template.sh.uboe.bak
fi

cp run_dp_template.sh.uboe.bak run_dp_template.sh
if [ "$MODE" = "peer" ]; then
  python3 - "$D/run_dp_template.sh" <<'PY'
import sys
p = sys.argv[1]
s = open(p).read()
old = '{"comm_resource_config.protocol_desc":["uboe:device"]}'
new = '{"comm_resource_config.link_priority":"PEER2PEER"}'
if old not in s:
    raise SystemExit("uboe config not found")
open(p, "w").write(s.replace(old, new))
PY
  LOG=launcher_peer.log
else
  LOG=launcher_uboe.log
fi

grep 'ASCEND_GLOBAL_RESOURCE_CONFIG' run_dp_template.sh
docker exec dsv41-mc-27 bash -lc "pkill -9 -f '[l]aunch_online_dp' ; pkill -9 -f '[v]llm' ; pkill -9 -f '[V]LLM::' ; true"
sleep 20
docker exec -d dsv41-mc-27 bash -lc "cd $D && nohup bash start.sh > logs/$LOG 2>&1"
echo "switched=$MODE log=$LOG"
