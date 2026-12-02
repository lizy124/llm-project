#!/bin/bash
pkill -9 -f 'vllm serve'
sleep 2
for p in $(ps -eo pid,args | grep -E 'EngineCore|vllm' | grep -v grep | awk '{print $1}'); do
  kill -9 "$p" 2>/dev/null
done
sleep 2
