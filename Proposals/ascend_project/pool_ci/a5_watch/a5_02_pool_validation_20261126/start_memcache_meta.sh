#!/bin/bash
set +e
source /usr/local/Ascend/ascend-toolkit/set_env.sh
D=/mnt/share/tmp_validation/pool_validation_20261126
export MMC_META_CONFIG_PATH=$D/mmc-meta.conf
echo $$ > $D/mmc-meta.pid
exec python3 -c 'from memcache_hybrid import MetaService; MetaService.main()' > $D/mmc-meta.log 2>&1
