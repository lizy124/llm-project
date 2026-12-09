#!/bin/bash
# 创建 no-rootinfo 容器（26/28 通用）。运行位置：对应宿主机。
# 用法：deploy_container.sh <container_name>
# 说明：不映射 rootinfo / hixlep / route.conf；只挂 /etc/hccn.conf 与只读 hccn_tool shim。
set -e
NAME="${1:?usage: deploy_container.sh <container_name>}"
IMG="swr.cn-north-12.myhuaweicloud.com/base_image/ascend-ci/vllm-ascend:nightly-ci-main-a5-cann9.3.0_20261125184600-20261126-r190"

if docker inspect "$NAME" >/dev/null 2>&1; then
  echo "container already exists: $NAME" >&2
  exit 1
fi

docker run -d --name "$NAME" --privileged --network host --ipc host --shm-size 100G \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/sbin:/usr/local/sbin \
  -v /var/log/npu:/usr/slog \
  -v /mnt:/mnt \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/bin/urma_admin:/usr/bin/urma_admin \
  -v /tmp:/tmp -v /home:/home -v /data:/data \
  -v /etc/hccn.conf:/etc/hccn.conf \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware \
  -v /root/pd1p1d/hccn_tool_shim:/usr/local/Ascend/driver/tools/hccn_tool:ro \
  "$IMG" tail -f /dev/null

echo "created: $NAME"
docker exec "$NAME" bash -lc '/usr/local/Ascend/driver/tools/hccn_tool -g -ip -i 0 -d bond0'
