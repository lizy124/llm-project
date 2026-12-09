#!/bin/bash
# 停止 27 上 mc_single_1208 的 8 个 DP rank（不杀 master）。
docker exec dsv41-mc-27 bash -lc "pkill -9 -f '[l]aunch_online_dp' ; pkill -9 -f '[v]llm' ; pkill -9 -f '[V]LLM::' ; true"
sleep 15
echo -n "vllm_procs="; docker exec dsv41-mc-27 pgrep -fc vllm || true
echo -n "ports_71xx="; ss -lntp | grep -c ':71' || true
