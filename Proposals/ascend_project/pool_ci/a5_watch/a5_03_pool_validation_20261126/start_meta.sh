#!/bin/bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export MMC_META_CONFIG_PATH=/mnt/share/tmp_validation/pool_validation_a5_03/mmc-meta.conf
echo $$ > /mnt/share/tmp_validation/pool_validation_a5_03/mmc-meta.pid
exec python3 -c 'from memcache_hybrid import MetaService; MetaService.main()' > /mnt/share/tmp_validation/pool_validation_a5_03/mmc-meta.log 2>&1
