#!/bin/bash
RUN=/home/dsv41-pd/profile_runs/20261207_qwen38_27
cd $RUN || exit 1
LOG=logs/profile_window.log
echo "T0=$(date '+%F %T')" > "$LOG"
code=$(curl -s -o raw/start_profile.json -w '%{http_code}' --noproxy '*' --max-time 120 -X POST http://195.121.11.27:8000/start_profile)
echo "start_http=$code start_time=$(date '+%F %T')" >> "$LOG"
if [ "$code" != "200" ]; then
  echo "start failed, abort" >> "$LOG"
  exit 1
fi
sleep 5
code=$(curl -s -o raw/stop_profile.json -w '%{http_code}' --noproxy '*' --max-time 300 -X POST http://195.121.11.27:8000/stop_profile)
echo "stop_http=$code stop_time=$(date '+%F %T')" >> "$LOG"
echo "after_stop=$(date '+%F %T')" >> "$LOG"
