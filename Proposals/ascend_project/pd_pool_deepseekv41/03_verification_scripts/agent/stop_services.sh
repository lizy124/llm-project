#!/bin/bash
# 停止服务（26/28 通用，避免 pkill 自匹配）。运行位置：对应宿主机。
# 用法：stop_services.sh <container> <p|d|proxy|master|all>
set -u
CT="${1:?usage: stop_services.sh <container> <p|d|proxy|master|all>}"
ROLE="${2:?usage: stop_services.sh <container> <p|d|proxy|master|all>}"

kill_all() {
  # 方括号写法避免 pkill 匹配到自身命令行
  docker exec "$CT" bash -lc "pkill -9 -f '[l]aunch_online_dp' ; pkill -9 -f '[v]llm serve' ; pkill -9 -f '[V]LLM::' ; true"
}
kill_proxy() {
  docker exec "$CT" bash -lc "pkill -9 -f '[l]oad_balance_proxy' ; true"
}
kill_master() {
  docker exec "$CT" bash -lc "pkill -9 -f '[m]ooncake_master' ; true"
}

case "$ROLE" in
  p|d) kill_all ;;
  proxy) kill_proxy ;;
  master) kill_master ;;
  all) kill_proxy; kill_all; kill_master ;;
  *) echo "unknown role: $ROLE" >&2; exit 1 ;;
esac

echo "stopped $ROLE on $CT"
