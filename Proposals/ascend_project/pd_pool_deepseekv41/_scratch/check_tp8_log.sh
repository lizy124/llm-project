#!/bin/bash
LOG=/home/dsv41-pd/tp8_1208_27/serve.log
docker exec dsv41-mc-27 bash -lc "grep -nE 'Traceback|Error|ERROR|RuntimeError|ValueError|OSError|AssertionError|HCCL|EE[0-9]{4}|No available|out of memory' $LOG | tail -40"
echo "=== tail ==="
docker exec dsv41-mc-27 bash -lc "tail -25 $LOG"
