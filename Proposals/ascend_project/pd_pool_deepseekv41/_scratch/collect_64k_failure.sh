#!/bin/bash
DIR=/home/dsv41-pd/pd_26_28/runs/20261208_dsv41_pool_perf_64k_failed_01/raw
mkdir -p "$DIR"
docker exec pd28-norootinfo bash -lc "grep -nE 'EE1002|Transfer timeout|Connection (reset|closed)|EngineDeadError|EngineCore encountered|EngineDead' /home/dsv41-pd/pd_26_28/launcher_p.log | tail -150" > "$DIR/p_errors.txt"
docker exec pd28-norootinfo bash -lc "tail -120 /home/dsv41-pd/pd_26_28/launcher_p.log" > "$DIR/p_tail.txt"
wc -l "$DIR/p_errors.txt" "$DIR/p_tail.txt"
