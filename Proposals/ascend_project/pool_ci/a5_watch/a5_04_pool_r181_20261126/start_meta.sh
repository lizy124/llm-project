#!/bin/bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export MMC_META_CONFIG_PATH=/mnt/share/tmp_validation/pool_r181_20261126/mmc-meta.conf
exec python3 -c 'from memcache_hybrid import MetaService; MetaService.main()' > /mnt/share/tmp_validation/pool_r181_20261126/mmc-meta.log 2>&1
