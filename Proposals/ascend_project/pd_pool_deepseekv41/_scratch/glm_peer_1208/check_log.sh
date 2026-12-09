#!/bin/bash
LOG=/home/dsv41-pd/glm_peer_1208/serve.log
echo -n "TRANSFER_FAIL="; docker exec pd28-norootinfo bash -lc "grep -c TRANSFER_FAIL $LOG || true"
echo -n "HixlCSClientConnect="; docker exec pd28-norootinfo bash -lc "grep -c HixlCSClientConnect $LOG || true"
echo -n "Failed_to_put="; docker exec pd28-norootinfo bash -lc "grep -c 'Failed to put' $LOG || true"
docker exec pd28-norootinfo bash -lc "grep -m 2 GlobalResourceConfig $LOG | cut -c1-220"
docker exec pd28-norootinfo bash -lc "tail -3 $LOG"
