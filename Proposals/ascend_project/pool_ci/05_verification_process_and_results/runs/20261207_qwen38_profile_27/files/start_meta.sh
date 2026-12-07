#!/bin/bash
RUN=/home/dsv41-pd/profile_runs/20261207_qwen38_27
export LD_LIBRARY_PATH=/usr/local/python3.12.13/lib/python3.12/site-packages/memfabric_hybrid/lib:/usr/local/python3.12.13/lib/python3.12/site-packages/memcache_hybrid/lib:$LD_LIBRARY_PATH
export MMC_META_CONFIG_PATH=$RUN/conf/meta.conf
exec python3 -c 'from memcache_hybrid import MetaService; MetaService.main()' > $RUN/logs/meta.log 2>&1
