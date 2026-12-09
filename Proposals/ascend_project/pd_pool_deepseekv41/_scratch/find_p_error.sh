#!/bin/bash
LOG=/home/dsv41-pd/pd_26_28/launcher_p.log
N=$(docker exec pd28-norootinfo bash -lc "grep -n 'Engine core initialization failed' $LOG | head -1 | cut -d: -f1")
echo "first_failure_line=$N"
if [ -z "$N" ]; then
  docker exec pd28-norootinfo bash -lc "tail -150 $LOG"
  exit 0
fi
START=$((N-160)); [ "$START" -lt 1 ] && START=1
docker exec pd28-norootinfo bash -lc "sed -n '${START},$((N+5))p' $LOG"
