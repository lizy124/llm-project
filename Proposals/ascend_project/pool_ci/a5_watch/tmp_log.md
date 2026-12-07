0s
13m 48s
Run . /usr/local/Ascend/ascend-toolkit/set_env.sh
Run '/home/runner/k8s/index.js'
(node:7358) [DEP0040] DeprecationWarning: The `punycode` module is deprecated. Please use a userland alternative instead.
(Use `node --trace-deprecation ...` to show where the warning was created)
(node:7358) [DEP0169] DeprecationWarning: `url.parse()` behavior is not standardized and prone to errors that have security implications. Use the WHATWG URL API instead. CVEs are not issued for `url.parse()` vulnerabilities.
(node:7358) [DEP0005] DeprecationWarning: Buffer() is deprecated due to security and usability issues. Please use the Buffer.alloc(), Buffer.allocUnsafe(), or Buffer.from() methods instead.
=== TEST INFO ===
  Device: a5
  NPU count: 8
  Coverage: false
  Continue after failure: false
  Targets:
    - tests/e2e/pull_request/four_card_a5/pool/test_deepseek_v4_1_pool_mooncake.py
====================
Using vLLM cache root: /__w/_temp/vllm-cache-a5-8card.e1hdp5
Using Torch extensions directory: /__w/_temp/torch-extensions-a5-8card.ZGixqA
Installing CannBot DSL ops for A5
Looking in indexes: https://pypi.org/simple, https://mirrors.huaweicloud.com/ascend/repos/pypi, https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly
Collecting cannbotdsl===0.8.2
  Downloading cannbotdsl-0.8.2-cp312-cp312-linux_aarch64.whl (8.6 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 8.6/8.6 MB 85.0 MB/s  0:00:00
Collecting cannbot-arena-net-ops===0.3.0
  Downloading cannbot_arena_net_ops-0.3.0-cp312-cp312-linux_aarch64.whl (34.9 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 34.9/34.9 MB 88.6 MB/s  0:00:00
Requirement already satisfied: torch in /usr/local/python3.12.13/lib/python3.12/site-packages (from cannbot-arena-net-ops===0.3.0) (2.13.0+cpu)
Requirement already satisfied: pytest in /usr/local/python3.12.13/lib/python3.12/site-packages (from cannbot-arena-net-ops===0.3.0) (8.4.2)
Requirement already satisfied: iniconfig>=1 in /usr/local/python3.12.13/lib/python3.12/site-packages (from pytest->cannbot-arena-net-ops===0.3.0) (2.3.1)
Requirement already satisfied: packaging>=20 in /usr/local/python3.12.13/lib/python3.12/site-packages (from pytest->cannbot-arena-net-ops===0.3.0) (26.4)
Requirement already satisfied: pluggy<2,>=1.5 in /usr/local/python3.12.13/lib/python3.12/site-packages (from pytest->cannbot-arena-net-ops===0.3.0) (1.7.0)
Requirement already satisfied: pygments>=2.7.2 in /usr/local/python3.12.13/lib/python3.12/site-packages (from pytest->cannbot-arena-net-ops===0.3.0) (2.21.0)
Requirement already satisfied: filelock in /usr/local/python3.12.13/lib/python3.12/site-packages (from torch->cannbot-arena-net-ops===0.3.0) (4.3.3)
Requirement already satisfied: typing-extensions>=4.10.0 in /usr/local/python3.12.13/lib/python3.12/site-packages (from torch->cannbot-arena-net-ops===0.3.0) (4.16.0)
Requirement already satisfied: setuptools>=77.0.3 in /usr/local/python3.12.13/lib/python3.12/site-packages (from torch->cannbot-arena-net-ops===0.3.0) (80.10.2)
Requirement already satisfied: sympy>=1.13.3 in /usr/local/python3.12.13/lib/python3.12/site-packages (from torch->cannbot-arena-net-ops===0.3.0) (1.14.0)
Requirement already satisfied: networkx>=2.5.1 in /usr/local/python3.12.13/lib/python3.12/site-packages (from torch->cannbot-arena-net-ops===0.3.0) (3.7)
Requirement already satisfied: jinja2 in /usr/local/python3.12.13/lib/python3.12/site-packages (from torch->cannbot-arena-net-ops===0.3.0) (3.1.6)
Requirement already satisfied: fsspec>=0.8.5 in /usr/local/python3.12.13/lib/python3.12/site-packages (from torch->cannbot-arena-net-ops===0.3.0) (2026.9.0)
Requirement already satisfied: mpmath<1.4,>=1.1.0 in /usr/local/python3.12.13/lib/python3.12/site-packages (from sympy>=1.13.3->torch->cannbot-arena-net-ops===0.3.0) (1.3.0)
Requirement already satisfied: MarkupSafe>=2.0 in /usr/local/python3.12.13/lib/python3.12/site-packages (from jinja2->torch->cannbot-arena-net-ops===0.3.0) (3.0.4)
Installing collected packages: cannbotdsl, cannbot-arena-net-ops

Successfully installed cannbot-arena-net-ops-0.3.0 cannbotdsl-0.8.2
WARNING: Running pip as the 'root' user can result in broken permissions and conflicting behaviour with the system package manager, possibly rendering your system unusable. It is recommended to use a virtual environment instead: https://pip.pypa.io/warnings/venv. Use the --root-user-action option if you know what you are doing and want to suppress this warning.
tests/e2e/pull_request/four_card_a5/pool/test_deepseek_v4_1_pool_mooncake.py
  === Running target: tests/e2e/pull_request/four_card_a5/pool/test_deepseek_v4_1_pool_mooncake.py ===
  [2026-12-06 09:18:43] [INFO] Registered 23 NPU Triton kernel overrides
  ============================= test session starts ==============================
  platform linux -- Python 3.12.13, pytest-8.4.2, pluggy-1.7.0 -- /usr/local/python3.12.13/bin/python
  cachedir: .pytest_cache
  rootdir: /__w/vllm-ascend/vllm-ascend
  configfile: pyproject.toml
  plugins: mock-3.17.0, asyncio-1.5.0, cov-7.1.0, slipcover-1.1.0, platformdirs-4.14.9, xdist-3.6.1, anyio-4.16.0
  asyncio: mode=Mode.STRICT, debug=False, asyncio_default_fixture_loop_scope=None, asyncio_default_test_loop_scope=function
  collecting ... collected 1 item
  
  tests/e2e/pull_request/four_card_a5/pool/test_deepseek_v4_1_pool_mooncake.py::test_deepseek_v4_1_flash_dp4_tp2_dspark_pool_watch /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:13: FutureWarning: triton.language.extra.cann.extension.atan2 is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.atan2 instead.
    @_deprecated(replacement="triton.language.extra.cann.libdevice.atan2")
  /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:35: FutureWarning: triton.language.extra.cann.extension.isfinited is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.isfinited instead.
    @_deprecated(replacement="triton.language.extra.cann.libdevice.isfinited")
  /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:49: FutureWarning: triton.language.extra.cann.extension.finitef is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.finitef instead.
    @_deprecated(replacement="triton.language.extra.cann.libdevice.finitef")
  /usr/local/python3.12.13/lib/python3.12/site-packages/vllm/triton_utils/dispatcher.py:207: FutureWarning: `torch.distributed.reduce_op` is deprecated, please use `torch.distributed.ReduceOp` instead
    instance_dict = vars(value)
  [2026-12-06 09:18:57] [INFO] Registered 23 NPU Triton kernel overrides
  check_npu_memory_worker: npu free memory decreased target value.
  2026-12-06 09:19:03,582 - modelscope - INFO - Target directory already exists, skipping creation.
  [transformers] You are using a model of type `deepseek_v41` to instantiate a model of type ``. This may be expected if you are loading a checkpoint that shares a subset of the architecture (e.g., loading a `sam2_video` checkpoint into `Sam2Model`), but is otherwise not supported and can yield errors. Please verify that the checkpoint is compatible with the model you are instantiating.
  [2026-12-06 09:19:03] [WARNING] You are using a model of type `deepseek_v41` to instantiate a model of type ``. This may be expected if you are loading a checkpoint that shares a subset of the architecture (e.g., loading a `sam2_video` checkpoint into `Sam2Model`), but is otherwise not supported and can yield errors. Please verify that the checkpoint is compatible with the model you are instantiating.
  Downloading Model from https://www.modelscope.cn to directory: /root/.cache/modelscope/hub/models/deepseek-ai/DeepSeek-V4.1-Flash-1017
  Starting mooncake KV pool: mooncake_master --port 49483 --metrics_port 50999 --eviction_high_watermark_ratio 0.9 --eviction_ratio 0.1 --default_kv_lease_ttl 11000
  KV pool service log: /tmp/vllm_ascend_single_node_kv_pool/dsv4_1_dp4_tp2_dspark_mooncake_a/mooncake.log
  mooncake KV pool is ready
  [kv_pool_leg] dsv4_1_dp4_tp2_dspark_mooncake_a pool=True mem_available=1470GiB mem_total=1505GiB shm_total=512GiB shm_free=512GiB cgroup_limit=1099511627776 cgroup_usage=9160806400 pool_devices=['/dev/uburma', '/dev/ummu']
  [dp_runner] per-rank engine logs: /tmp/vllm_dp_runner/20261206-091905-35686
  /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:13: FutureWarning: triton.language.extra.cann.extension.atan2 is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.atan2 instead.
    @_deprecated(replacement="triton.language.extra.cann.libdevice.atan2")
  /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:35: FutureWarning: triton.language.extra.cann.extension.isfinited is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.isfinited instead.
    @_deprecated(replacement="triton.language.extra.cann.libdevice.isfinited")
  /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:49: FutureWarning: triton.language.extra.cann.extension.finitef is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.finitef instead.
    @_deprecated(replacement="triton.language.extra.cann.libdevice.finitef")
  /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:13: FutureWarning: triton.language.extra.cann.extension.atan2 is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.atan2 instead.
    @_deprecated(replacement="triton.language.extra.cann.libdevice.atan2")
  /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:35: FutureWarning: triton.language.extra.cann.extension.isfinited is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.isfinited instead.
    @_deprecated(replacement="triton.language.extra.cann.libdevice.isfinited")
  /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:13: FutureWarning: triton.language.extra.cann.extension.atan2 is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.atan2 instead.
    @_deprecated(replacement="triton.language.extra.cann.libdevice.atan2")
  /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:13: FutureWarning: triton.language.extra.cann.extension.atan2 is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.atan2 instead.
    @_deprecated(replacement="triton.language.extra.cann.libdevice.atan2")
  /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:49: FutureWarning: triton.language.extra.cann.extension.finitef is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.finitef instead.
    @_deprecated(replacement="triton.language.extra.cann.libdevice.finitef")
  /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:35: FutureWarning: triton.language.extra.cann.extension.isfinited is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.isfinited instead.
    @_deprecated(replacement="triton.language.extra.cann.libdevice.isfinited")
  /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:35: FutureWarning: triton.language.extra.cann.extension.isfinited is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.isfinited instead.
    @_deprecated(replacement="triton.language.extra.cann.libdevice.isfinited")
  /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:49: FutureWarning: triton.language.extra.cann.extension.finitef is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.finitef instead.
    @_deprecated(replacement="triton.language.extra.cann.libdevice.finitef")
  /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:49: FutureWarning: triton.language.extra.cann.extension.finitef is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.finitef instead.
    @_deprecated(replacement="triton.language.extra.cann.libdevice.finitef")
  /usr/local/python3.12.13/lib/python3.12/site-packages/vllm/triton_utils/dispatcher.py:207: FutureWarning: `torch.distributed.reduce_op` is deprecated, please use `torch.distributed.ReduceOp` instead
    instance_dict = vars(value)
  /usr/local/python3.12.13/lib/python3.12/site-packages/vllm/triton_utils/dispatcher.py:207: FutureWarning: `torch.distributed.reduce_op` is deprecated, please use `torch.distributed.ReduceOp` instead
    instance_dict = vars(value)
  /usr/local/python3.12.13/lib/python3.12/site-packages/vllm/triton_utils/dispatcher.py:207: FutureWarning: `torch.distributed.reduce_op` is deprecated, please use `torch.distributed.ReduceOp` instead
    instance_dict = vars(value)
  /usr/local/python3.12.13/lib/python3.12/site-packages/vllm/triton_utils/dispatcher.py:207: FutureWarning: `torch.distributed.reduce_op` is deprecated, please use `torch.distributed.ReduceOp` instead
    instance_dict = vars(value)
  [2026-12-06 09:19:19] [INFO] Registered 23 NPU Triton kernel overrides
  [2026-12-06 09:19:19] [INFO] Registered 23 NPU Triton kernel overrides
  [2026-12-06 09:19:19] [INFO] Registered 23 NPU Triton kernel overrides
  [2026-12-06 09:19:19] [INFO] Registered 23 NPU Triton kernel overrides
  [dp0] [2026-12-06 09:19:19] [INFO] Registered model loader `<class 'vllm_ascend.model_loader.bigtensorloader.bigtensorloader.BigTensorLoader'>` with load format `bigtensorloader`
  [dp0] [2026-12-06 09:19:19] [INFO] Registered model loader `<class 'vllm_ascend.model_loader.netloader.netloader.ModelNetLoaderElastic'>` with load format `netloader`
  [dp0] [2026-12-06 09:19:19] [INFO] Registered model loader `<class 'vllm_ascend.model_loader.rfork.rfork_loader.RForkModelLoader'>` with load format `rfork`
  [dp0] 2026-12-06 09:19:20,053 - modelscope - WARNING - We can not confirm the cached file is for revision: master
  [dp0] [2026-12-06 09:19:20] [INFO] HF_HUB_OFFLINE is True, replace model_id [deepseek-ai/DeepSeek-V4.1-Flash-1017] to model_path [/root/.cache/modelscope/hub/models/deepseek-ai/DeepSeek-V4___1-Flash-1017]
  [dp1] [2026-12-06 09:19:19] [INFO] Registered model loader `<class 'vllm_ascend.model_loader.bigtensorloader.bigtensorloader.BigTensorLoader'>` with load format `bigtensorloader`
  [dp1] [2026-12-06 09:19:19] [INFO] Registered model loader `<class 'vllm_ascend.model_loader.netloader.netloader.ModelNetLoaderElastic'>` with load format `netloader`
  [dp1] [2026-12-06 09:19:19] [INFO] Registered model loader `<class 'vllm_ascend.model_loader.rfork.rfork_loader.RForkModelLoader'>` with load format `rfork`
  [dp1] 2026-12-06 09:19:19,905 - modelscope - WARNING - We can not confirm the cached file is for revision: master
  [dp1] [2026-12-06 09:19:19] [INFO] HF_HUB_OFFLINE is True, replace model_id [deepseek-ai/DeepSeek-V4.1-Flash-1017] to model_path [/root/.cache/modelscope/hub/models/deepseek-ai/DeepSeek-V4___1-Flash-1017]
  [dp2] [2026-12-06 09:19:19] [INFO] Registered model loader `<class 'vllm_ascend.model_loader.bigtensorloader.bigtensorloader.BigTensorLoader'>` with load format `bigtensorloader`
  [dp2] [2026-12-06 09:19:19] [INFO] Registered model loader `<class 'vllm_ascend.model_loader.netloader.netloader.ModelNetLoaderElastic'>` with load format `netloader`
  [dp2] [2026-12-06 09:19:19] [INFO] Registered model loader `<class 'vllm_ascend.model_loader.rfork.rfork_loader.RForkModelLoader'>` with load format `rfork`
  [dp2] 2026-12-06 09:19:19,952 - modelscope - WARNING - We can not confirm the cached file is for revision: master
  [dp2] [2026-12-06 09:19:19] [INFO] HF_HUB_OFFLINE is True, replace model_id [deepseek-ai/DeepSeek-V4.1-Flash-1017] to model_path [/root/.cache/modelscope/hub/models/deepseek-ai/DeepSeek-V4___1-Flash-1017]
  [dp3] [2026-12-06 09:19:19] [INFO] Registered model loader `<class 'vllm_ascend.model_loader.bigtensorloader.bigtensorloader.BigTensorLoader'>` with load format `bigtensorloader`
  [dp3] [2026-12-06 09:19:19] [INFO] Registered model loader `<class 'vllm_ascend.model_loader.netloader.netloader.ModelNetLoaderElastic'>` with load format `netloader`
  [dp3] [2026-12-06 09:19:19] [INFO] Registered model loader `<class 'vllm_ascend.model_loader.rfork.rfork_loader.RForkModelLoader'>` with load format `rfork`
  [dp3] 2026-12-06 09:19:20,002 - modelscope - WARNING - We can not confirm the cached file is for revision: master
  [dp3] [2026-12-06 09:19:20] [INFO] HF_HUB_OFFLINE is True, replace model_id [deepseek-ai/DeepSeek-V4.1-Flash-1017] to model_path [/root/.cache/modelscope/hub/models/deepseek-ai/DeepSeek-V4___1-Flash-1017]
  [dp0] INFO 12-06 09:20:02 [logger.py:158] [vllm-ascend] - [ascend_log] applied level=INFO debug=[] modules={}
  [dp0] /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:13: FutureWarning: triton.language.extra.cann.extension.atan2 is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.atan2 instead.
  [dp0]   @_deprecated(replacement="triton.language.extra.cann.libdevice.atan2")
  [dp0] /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:35: FutureWarning: triton.language.extra.cann.extension.isfinited is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.isfinited instead.
  [dp0]   @_deprecated(replacement="triton.language.extra.cann.libdevice.isfinited")
  [dp0] /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:49: FutureWarning: triton.language.extra.cann.extension.finitef is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.finitef instead.
  [dp0]   @_deprecated(replacement="triton.language.extra.cann.libdevice.finitef")
  [dp1] INFO 12-06 09:20:02 [logger.py:158] [vllm-ascend] - [ascend_log] applied level=INFO debug=[] modules={}
  [dp1] /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:13: FutureWarning: triton.language.extra.cann.extension.atan2 is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.atan2 instead.
  [dp1]   @_deprecated(replacement="triton.language.extra.cann.libdevice.atan2")
  [dp1] /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:35: FutureWarning: triton.language.extra.cann.extension.isfinited is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.isfinited instead.
  [dp1]   @_deprecated(replacement="triton.language.extra.cann.libdevice.isfinited")
  [dp1] /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:49: FutureWarning: triton.language.extra.cann.extension.finitef is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.finitef instead.
  [dp1]   @_deprecated(replacement="triton.language.extra.cann.libdevice.finitef")
  [dp2] INFO 12-06 09:20:02 [logger.py:158] [vllm-ascend] - [ascend_log] applied level=INFO debug=[] modules={}
  [dp2] /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:13: FutureWarning: triton.language.extra.cann.extension.atan2 is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.atan2 instead.
  [dp2]   @_deprecated(replacement="triton.language.extra.cann.libdevice.atan2")
  [dp2] /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:35: FutureWarning: triton.language.extra.cann.extension.isfinited is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.isfinited instead.
  [dp2]   @_deprecated(replacement="triton.language.extra.cann.libdevice.isfinited")
  [dp2] /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:49: FutureWarning: triton.language.extra.cann.extension.finitef is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.finitef instead.
  [dp2]   @_deprecated(replacement="triton.language.extra.cann.libdevice.finitef")
  [dp3] INFO 12-06 09:20:02 [logger.py:158] [vllm-ascend] - [ascend_log] applied level=INFO debug=[] modules={}
  [dp3] /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:13: FutureWarning: triton.language.extra.cann.extension.atan2 is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.atan2 instead.
  [dp3]   @_deprecated(replacement="triton.language.extra.cann.libdevice.atan2")
  [dp3] /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:35: FutureWarning: triton.language.extra.cann.extension.isfinited is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.isfinited instead.
  [dp3]   @_deprecated(replacement="triton.language.extra.cann.libdevice.isfinited")
  [dp3] /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:49: FutureWarning: triton.language.extra.cann.extension.finitef is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.finitef instead.
  [dp3]   @_deprecated(replacement="triton.language.extra.cann.libdevice.finitef")
  [dp0] INFO 12-06 09:20:13 [logger.py:158] [vllm-ascend] - [ascend_log] applied level=INFO debug=[] modules={}
  [dp1] INFO 12-06 09:20:13 [logger.py:158] [vllm-ascend] - [ascend_log] applied level=INFO debug=[] modules={}
  [dp2] INFO 12-06 09:20:13 [logger.py:158] [vllm-ascend] - [ascend_log] applied level=INFO debug=[] modules={}
  [dp3] INFO 12-06 09:20:13 [logger.py:158] [vllm-ascend] - [ascend_log] applied level=INFO debug=[] modules={}
  [dp0] /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:13: FutureWarning: triton.language.extra.cann.extension.atan2 is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.atan2 instead.
  [dp0]   @_deprecated(replacement="triton.language.extra.cann.libdevice.atan2")
  [dp0] /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:35: FutureWarning: triton.language.extra.cann.extension.isfinited is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.isfinited instead.
  [dp0]   @_deprecated(replacement="triton.language.extra.cann.libdevice.isfinited")
  [dp0] /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:49: FutureWarning: triton.language.extra.cann.extension.finitef is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.finitef instead.
  [dp0]   @_deprecated(replacement="triton.language.extra.cann.libdevice.finitef")
  [dp0] /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:13: FutureWarning: triton.language.extra.cann.extension.atan2 is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.atan2 instead.
  [dp0]   @_deprecated(replacement="triton.language.extra.cann.libdevice.atan2")
  [dp0] /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:35: FutureWarning: triton.language.extra.cann.extension.isfinited is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.isfinited instead.
  [dp0]   @_deprecated(replacement="triton.language.extra.cann.libdevice.isfinited")
  [dp0] /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:49: FutureWarning: triton.language.extra.cann.extension.finitef is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.finitef instead.
  [dp0]   @_deprecated(replacement="triton.language.extra.cann.libdevice.finitef")
  [dp1] /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:13: FutureWarning: triton.language.extra.cann.extension.atan2 is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.atan2 instead.
  [dp1]   @_deprecated(replacement="triton.language.extra.cann.libdevice.atan2")
  [dp1] /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:35: FutureWarning: triton.language.extra.cann.extension.isfinited is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.isfinited instead.
  [dp1]   @_deprecated(replacement="triton.language.extra.cann.libdevice.isfinited")
  [dp1] /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:49: FutureWarning: triton.language.extra.cann.extension.finitef is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.finitef instead.
  [dp1]   @_deprecated(replacement="triton.language.extra.cann.libdevice.finitef")
  [dp1] /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:13: FutureWarning: triton.language.extra.cann.extension.atan2 is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.atan2 instead.
  [dp1]   @_deprecated(replacement="triton.language.extra.cann.libdevice.atan2")
  [dp1] /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:35: FutureWarning: triton.language.extra.cann.extension.isfinited is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.isfinited instead.
  [dp1]   @_deprecated(replacement="triton.language.extra.cann.libdevice.isfinited")
  [dp1] /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:49: FutureWarning: triton.language.extra.cann.extension.finitef is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.finitef instead.
  [dp1]   @_deprecated(replacement="triton.language.extra.cann.libdevice.finitef")
  [dp2] /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:13: FutureWarning: triton.language.extra.cann.extension.atan2 is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.atan2 instead.
  [dp2]   @_deprecated(replacement="triton.language.extra.cann.libdevice.atan2")
  [dp2] /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:35: FutureWarning: triton.language.extra.cann.extension.isfinited is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.isfinited instead.
  [dp2]   @_deprecated(replacement="triton.language.extra.cann.libdevice.isfinited")
  [dp2] /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:49: FutureWarning: triton.language.extra.cann.extension.finitef is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.finitef instead.
  [dp2]   @_deprecated(replacement="triton.language.extra.cann.libdevice.finitef")
  [dp2] /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:13: FutureWarning: triton.language.extra.cann.extension.atan2 is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.atan2 instead.
  [dp2]   @_deprecated(replacement="triton.language.extra.cann.libdevice.atan2")
  [dp2] /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:35: FutureWarning: triton.language.extra.cann.extension.isfinited is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.isfinited instead.
  [dp2]   @_deprecated(replacement="triton.language.extra.cann.libdevice.isfinited")
  [dp2] /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:49: FutureWarning: triton.language.extra.cann.extension.finitef is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.finitef instead.
  [dp2]   @_deprecated(replacement="triton.language.extra.cann.libdevice.finitef")
  [dp3] /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:13: FutureWarning: triton.language.extra.cann.extension.atan2 is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.atan2 instead.
  [dp3]   @_deprecated(replacement="triton.language.extra.cann.libdevice.atan2")
  [dp3] /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:35: FutureWarning: triton.language.extra.cann.extension.isfinited is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.isfinited instead.
  [dp3]   @_deprecated(replacement="triton.language.extra.cann.libdevice.isfinited")
  [dp3] /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:49: FutureWarning: triton.language.extra.cann.extension.finitef is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.finitef instead.
  [dp3]   @_deprecated(replacement="triton.language.extra.cann.libdevice.finitef")
  [dp3] /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:13: FutureWarning: triton.language.extra.cann.extension.atan2 is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.atan2 instead.
  [dp3]   @_deprecated(replacement="triton.language.extra.cann.libdevice.atan2")
  [dp3] /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:35: FutureWarning: triton.language.extra.cann.extension.isfinited is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.isfinited instead.
  [dp3]   @_deprecated(replacement="triton.language.extra.cann.libdevice.isfinited")
  [dp3] /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:49: FutureWarning: triton.language.extra.cann.extension.finitef is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.finitef instead.
  [dp3]   @_deprecated(replacement="triton.language.extra.cann.libdevice.finitef")
  [dp0] /usr/local/python3.12.13/lib/python3.12/site-packages/vllm/triton_utils/dispatcher.py:207: FutureWarning: `torch.distributed.reduce_op` is deprecated, please use `torch.distributed.ReduceOp` instead
  [dp0]   instance_dict = vars(value)
  [dp0] /usr/local/python3.12.13/lib/python3.12/site-packages/vllm/triton_utils/dispatcher.py:207: FutureWarning: `torch.distributed.reduce_op` is deprecated, please use `torch.distributed.ReduceOp` instead
  [dp0]   instance_dict = vars(value)
  [dp0] [W1206 09:20:28.347471313 OptionRegister.cpp:88] Warning: Current device only support allow_internal_format=False, the requested value True is invalid and has been reverted to False. (function operator())
  [dp0] [W1206 09:20:28.363339099 OptionRegister.cpp:88] Warning: Current device only support allow_internal_format=False, the requested value True is invalid and has been reverted to False. (function operator())
  [dp0] INFO 12-06 09:20:28 [logger.py:158] [vllm-ascend] - [ascend_log] applied level=INFO debug=[] modules={}
  [dp0] INFO 12-06 09:20:28 [logger.py:158] [vllm-ascend] - [ascend_log] applied level=INFO debug=[] modules={}
  [dp0] INFO 12-06 09:20:32 [queue.py:78] [vllm-ascend] [observability] - [runtime_guard] action worker started name=runtime-guard-actions maxsize=64
  [dp0] INFO 12-06 09:20:32 [bus_worker.py:109] [vllm-ascend] [observability] - [runtime_guard] bus worker started name=runtime-guard-bus
  [dp0] INFO 12-06 09:20:32 [config.py:732] [vllm-ascend] [observability] - [runtime_config] worker leader persisted path=/__w/vllm-ascend/vllm-ascend/runtime/config/runtime_config.json explicit_path=False (overwrote)
  [dp0] INFO 12-06 09:20:32 [queue.py:78] [vllm-ascend] [observability] - [runtime_guard] action worker started name=runtime-guard-actions maxsize=64
  [dp0] INFO 12-06 09:20:32 [bus_worker.py:109] [vllm-ascend] [observability] - [runtime_guard] bus worker started name=runtime-guard-bus
  [dp1] /usr/local/python3.12.13/lib/python3.12/site-packages/vllm/triton_utils/dispatcher.py:207: FutureWarning: `torch.distributed.reduce_op` is deprecated, please use `torch.distributed.ReduceOp` instead
  [dp1]   instance_dict = vars(value)
  [dp1] /usr/local/python3.12.13/lib/python3.12/site-packages/vllm/triton_utils/dispatcher.py:207: FutureWarning: `torch.distributed.reduce_op` is deprecated, please use `torch.distributed.ReduceOp` instead
  [dp1]   instance_dict = vars(value)
  [dp1] [W1206 09:20:28.578590982 OptionRegister.cpp:88] Warning: Current device only support allow_internal_format=False, the requested value True is invalid and has been reverted to False. (function operator())
  [dp1] INFO 12-06 09:20:29 [logger.py:158] [vllm-ascend] - [ascend_log] applied level=INFO debug=[] modules={}
  [dp1] [W1206 09:20:29.015660116 OptionRegister.cpp:88] Warning: Current device only support allow_internal_format=False, the requested value True is invalid and has been reverted to False. (function operator())
  [dp1] INFO 12-06 09:20:29 [logger.py:158] [vllm-ascend] - [ascend_log] applied level=INFO debug=[] modules={}
  [dp1] INFO 12-06 09:20:32 [queue.py:78] [vllm-ascend] [observability] - [runtime_guard] action worker started name=runtime-guard-actions maxsize=64
  [dp1] INFO 12-06 09:20:32 [bus_worker.py:109] [vllm-ascend] [observability] - [runtime_guard] bus worker started name=runtime-guard-bus
  [dp1] INFO 12-06 09:20:32 [config.py:732] [vllm-ascend] [observability] - [runtime_config] worker leader persisted path=/__w/vllm-ascend/vllm-ascend/runtime/config/runtime_config.json explicit_path=False (overwrote)
  [dp1] INFO 12-06 09:20:32 [queue.py:78] [vllm-ascend] [observability] - [runtime_guard] action worker started name=runtime-guard-actions maxsize=64
  [dp1] INFO 12-06 09:20:32 [bus_worker.py:109] [vllm-ascend] [observability] - [runtime_guard] bus worker started name=runtime-guard-bus
  [dp2] /usr/local/python3.12.13/lib/python3.12/site-packages/vllm/triton_utils/dispatcher.py:207: FutureWarning: `torch.distributed.reduce_op` is deprecated, please use `torch.distributed.ReduceOp` instead
  [dp2]   instance_dict = vars(value)
  [dp2] /usr/local/python3.12.13/lib/python3.12/site-packages/vllm/triton_utils/dispatcher.py:207: FutureWarning: `torch.distributed.reduce_op` is deprecated, please use `torch.distributed.ReduceOp` instead
  [dp2]   instance_dict = vars(value)
  [dp2] [W1206 09:20:28.579005014 OptionRegister.cpp:88] Warning: Current device only support allow_internal_format=False, the requested value True is invalid and has been reverted to False. (function operator())
  [dp2] INFO 12-06 09:20:29 [logger.py:158] [vllm-ascend] - [ascend_log] applied level=INFO debug=[] modules={}
  [dp2] [W1206 09:20:29.191039072 OptionRegister.cpp:88] Warning: Current device only support allow_internal_format=False, the requested value True is invalid and has been reverted to False. (function operator())
  [dp2] INFO 12-06 09:20:29 [logger.py:158] [vllm-ascend] - [ascend_log] applied level=INFO debug=[] modules={}
  [dp2] INFO 12-06 09:20:32 [config.py:732] [vllm-ascend] [observability] - [runtime_config] worker leader persisted path=/__w/vllm-ascend/vllm-ascend/runtime/config/runtime_config.json explicit_path=False (overwrote)
  [dp2] INFO 12-06 09:20:32 [queue.py:78] [vllm-ascend] [observability] - [runtime_guard] action worker started name=runtime-guard-actions maxsize=64
  [dp2] INFO 12-06 09:20:32 [bus_worker.py:109] [vllm-ascend] [observability] - [runtime_guard] bus worker started name=runtime-guard-bus
  [dp2] INFO 12-06 09:20:32 [queue.py:78] [vllm-ascend] [observability] - [runtime_guard] action worker started name=runtime-guard-actions maxsize=64
  [dp2] INFO 12-06 09:20:32 [bus_worker.py:109] [vllm-ascend] [observability] - [runtime_guard] bus worker started name=runtime-guard-bus
  [dp3] /usr/local/python3.12.13/lib/python3.12/site-packages/vllm/triton_utils/dispatcher.py:207: FutureWarning: `torch.distributed.reduce_op` is deprecated, please use `torch.distributed.ReduceOp` instead
  [dp3]   instance_dict = vars(value)
  [dp3] /usr/local/python3.12.13/lib/python3.12/site-packages/vllm/triton_utils/dispatcher.py:207: FutureWarning: `torch.distributed.reduce_op` is deprecated, please use `torch.distributed.ReduceOp` instead
  [dp3]   instance_dict = vars(value)
  [dp3] [W1206 09:20:28.353286237 OptionRegister.cpp:88] Warning: Current device only support allow_internal_format=False, the requested value True is invalid and has been reverted to False. (function operator())
  [dp3] INFO 12-06 09:20:28 [logger.py:158] [vllm-ascend] - [ascend_log] applied level=INFO debug=[] modules={}
  [dp3] [W1206 09:20:28.584977799 OptionRegister.cpp:88] Warning: Current device only support allow_internal_format=False, the requested value True is invalid and has been reverted to False. (function operator())
  [dp3] INFO 12-06 09:20:29 [logger.py:158] [vllm-ascend] - [ascend_log] applied level=INFO debug=[] modules={}
  [dp3] INFO 12-06 09:20:32 [config.py:732] [vllm-ascend] [observability] - [runtime_config] worker leader persisted path=/__w/vllm-ascend/vllm-ascend/runtime/config/runtime_config.json explicit_path=False (overwrote)
  [dp3] INFO 12-06 09:20:32 [queue.py:78] [vllm-ascend] [observability] - [runtime_guard] action worker started name=runtime-guard-actions maxsize=64
  [dp3] INFO 12-06 09:20:32 [bus_worker.py:109] [vllm-ascend] [observability] - [runtime_guard] bus worker started name=runtime-guard-bus
  [dp3] INFO 12-06 09:20:32 [queue.py:78] [vllm-ascend] [observability] - [runtime_guard] action worker started name=runtime-guard-actions maxsize=64
  [dp3] INFO 12-06 09:20:32 [bus_worker.py:109] [vllm-ascend] [observability] - [runtime_guard] bus worker started name=runtime-guard-bus
  [dp0] [transformers] You are using a model of type `deepseek_v41` to instantiate a model of type ``. This may be expected if you are loading a checkpoint that shares a subset of the architecture (e.g., loading a `sam2_video` checkpoint into `Sam2Model`), but is otherwise not supported and can yield errors. Please verify that the checkpoint is compatible with the model you are instantiating.
  [dp0] 2026-12-06 09:22:14,702 - WARNING - You are using a model of type `deepseek_v41` to instantiate a model of type ``. This may be expected if you are loading a checkpoint that shares a subset of the architecture (e.g., loading a `sam2_video` checkpoint into `Sam2Model`), but is otherwise not supported and can yield errors. Please verify that the checkpoint is compatible with the model you are instantiating.
  [dp1] [transformers] You are using a model of type `deepseek_v41` to instantiate a model of type ``. This may be expected if you are loading a checkpoint that shares a subset of the architecture (e.g., loading a `sam2_video` checkpoint into `Sam2Model`), but is otherwise not supported and can yield errors. Please verify that the checkpoint is compatible with the model you are instantiating.
  [dp1] 2026-12-06 09:22:14,651 - WARNING - You are using a model of type `deepseek_v41` to instantiate a model of type ``. This may be expected if you are loading a checkpoint that shares a subset of the architecture (e.g., loading a `sam2_video` checkpoint into `Sam2Model`), but is otherwise not supported and can yield errors. Please verify that the checkpoint is compatible with the model you are instantiating.
  [dp2] [transformers] You are using a model of type `deepseek_v41` to instantiate a model of type ``. This may be expected if you are loading a checkpoint that shares a subset of the architecture (e.g., loading a `sam2_video` checkpoint into `Sam2Model`), but is otherwise not supported and can yield errors. Please verify that the checkpoint is compatible with the model you are instantiating.
  [dp2] 2026-12-06 09:22:14,652 - WARNING - You are using a model of type `deepseek_v41` to instantiate a model of type ``. This may be expected if you are loading a checkpoint that shares a subset of the architecture (e.g., loading a `sam2_video` checkpoint into `Sam2Model`), but is otherwise not supported and can yield errors. Please verify that the checkpoint is compatible with the model you are instantiating.
  [dp3] [transformers] You are using a model of type `deepseek_v41` to instantiate a model of type ``. This may be expected if you are loading a checkpoint that shares a subset of the architecture (e.g., loading a `sam2_video` checkpoint into `Sam2Model`), but is otherwise not supported and can yield errors. Please verify that the checkpoint is compatible with the model you are instantiating.
  [dp3] 2026-12-06 09:22:14,652 - WARNING - You are using a model of type `deepseek_v41` to instantiate a model of type ``. This may be expected if you are loading a checkpoint that shares a subset of the architecture (e.g., loading a `sam2_video` checkpoint into `Sam2Model`), but is otherwise not supported and can yield errors. Please verify that the checkpoint is compatible with the model you are instantiating.
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:   0% Completed | 0/48 [00:00<?, ?it/s]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:   2% Completed | 1/48 [00:02<01:44,  2.23s/it]
  [dp0] [transformers] You are using a model of type `deepseek_v41` to instantiate a model of type ``. This may be expected if you are loading a checkpoint that shares a subset of the architecture (e.g., loading a `sam2_video` checkpoint into `Sam2Model`), but is otherwise not supported and can yield errors. Please verify that the checkpoint is compatible with the model you are instantiating.
  [dp0] 2026-12-06 09:22:22,461 - WARNING - You are using a model of type `deepseek_v41` to instantiate a model of type ``. This may be expected if you are loading a checkpoint that shares a subset of the architecture (e.g., loading a `sam2_video` checkpoint into `Sam2Model`), but is otherwise not supported and can yield errors. Please verify that the checkpoint is compatible with the model you are instantiating.
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:   4% Completed | 2/48 [00:08<03:32,  4.62s/it]
  [dp1] [transformers] You are using a model of type `deepseek_v41` to instantiate a model of type ``. This may be expected if you are loading a checkpoint that shares a subset of the architecture (e.g., loading a `sam2_video` checkpoint into `Sam2Model`), but is otherwise not supported and can yield errors. Please verify that the checkpoint is compatible with the model you are instantiating.
  [dp1] 2026-12-06 09:22:22,460 - WARNING - You are using a model of type `deepseek_v41` to instantiate a model of type ``. This may be expected if you are loading a checkpoint that shares a subset of the architecture (e.g., loading a `sam2_video` checkpoint into `Sam2Model`), but is otherwise not supported and can yield errors. Please verify that the checkpoint is compatible with the model you are instantiating.
  [dp2] [transformers] You are using a model of type `deepseek_v41` to instantiate a model of type ``. This may be expected if you are loading a checkpoint that shares a subset of the architecture (e.g., loading a `sam2_video` checkpoint into `Sam2Model`), but is otherwise not supported and can yield errors. Please verify that the checkpoint is compatible with the model you are instantiating.
  [dp2] 2026-12-06 09:22:22,460 - WARNING - You are using a model of type `deepseek_v41` to instantiate a model of type ``. This may be expected if you are loading a checkpoint that shares a subset of the architecture (e.g., loading a `sam2_video` checkpoint into `Sam2Model`), but is otherwise not supported and can yield errors. Please verify that the checkpoint is compatible with the model you are instantiating.
  [dp3] [transformers] You are using a model of type `deepseek_v41` to instantiate a model of type ``. This may be expected if you are loading a checkpoint that shares a subset of the architecture (e.g., loading a `sam2_video` checkpoint into `Sam2Model`), but is otherwise not supported and can yield errors. Please verify that the checkpoint is compatible with the model you are instantiating.
  [dp3] 2026-12-06 09:22:22,459 - WARNING - You are using a model of type `deepseek_v41` to instantiate a model of type ``. This may be expected if you are loading a checkpoint that shares a subset of the architecture (e.g., loading a `sam2_video` checkpoint into `Sam2Model`), but is otherwise not supported and can yield errors. Please verify that the checkpoint is compatible with the model you are instantiating.
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:   6% Completed | 3/48 [00:13<03:42,  4.94s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:   8% Completed | 4/48 [00:20<04:13,  5.77s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  10% Completed | 5/48 [00:26<03:58,  5.55s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  12% Completed | 6/48 [00:30<03:35,  5.12s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  15% Completed | 7/48 [00:32<02:49,  4.13s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  17% Completed | 8/48 [00:34<02:19,  3.50s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  19% Completed | 9/48 [00:36<01:53,  2.91s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  21% Completed | 10/48 [00:37<01:37,  2.57s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  23% Completed | 11/48 [00:40<01:29,  2.42s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  25% Completed | 12/48 [00:40<01:07,  1.88s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  27% Completed | 13/48 [00:41<00:57,  1.65s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  29% Completed | 14/48 [00:42<00:45,  1.33s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  31% Completed | 15/48 [00:43<00:40,  1.21s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  33% Completed | 16/48 [00:43<00:32,  1.03s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  35% Completed | 17/48 [00:45<00:37,  1.22s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  38% Completed | 18/48 [00:46<00:32,  1.08s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  40% Completed | 19/48 [00:48<00:36,  1.26s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  42% Completed | 20/48 [00:48<00:30,  1.09s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  44% Completed | 21/48 [00:50<00:34,  1.28s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  46% Completed | 22/48 [00:51<00:31,  1.21s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  48% Completed | 23/48 [00:53<00:38,  1.53s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  50% Completed | 24/48 [00:54<00:30,  1.29s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  52% Completed | 25/48 [00:56<00:32,  1.43s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  54% Completed | 26/48 [00:57<00:28,  1.32s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  56% Completed | 27/48 [00:59<00:33,  1.61s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  58% Completed | 28/48 [01:00<00:30,  1.51s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  60% Completed | 29/48 [01:03<00:34,  1.82s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  62% Completed | 30/48 [01:04<00:27,  1.55s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  65% Completed | 31/48 [01:06<00:29,  1.71s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  67% Completed | 32/48 [01:07<00:24,  1.55s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  69% Completed | 33/48 [01:09<00:25,  1.69s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  71% Completed | 34/48 [01:11<00:22,  1.62s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  73% Completed | 35/48 [01:13<00:23,  1.80s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  75% Completed | 36/48 [01:15<00:21,  1.76s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  77% Completed | 37/48 [01:17<00:22,  2.04s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  79% Completed | 38/48 [01:19<00:18,  1.83s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  81% Completed | 39/48 [01:21<00:17,  1.91s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  83% Completed | 40/48 [01:23<00:16,  2.01s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  85% Completed | 41/48 [01:25<00:15,  2.15s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  88% Completed | 42/48 [01:27<00:12,  2.09s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  90% Completed | 43/48 [01:29<00:09,  1.91s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  94% Completed | 45/48 [01:29<00:03,  1.18s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  96% Completed | 46/48 [01:30<00:01,  1.03it/s]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  98% Completed | 47/48 [02:00<00:08,  8.53s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards: 100% Completed | 48/48 [02:11<00:00,  9.40s/it]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards: 100% Completed | 48/48 [02:11<00:00,  2.75s/it]
  [dp0] 
  [dp0] /__w/vllm-ascend/vllm-ascend/vllm_ascend/quantization/methods/w8a8/w8a8_mxfp8.py:886: UserWarning: Cannot create tensor with internal format while allow_internal_format=False, tensor will be created with base format. (Triggered internally at ../torch_npu/csrc/aten/common/TensorFactories.cpp:406.)
  [dp0]   layer.weight_scale.data = layer.weight_scale.data.view(torch.int32) >> 23 & 0xFF
  [dp0] INFO 12-06 09:24:30 [config.py:641] [vllm-ascend] [observability] - [runtime_config] bootstrap defaults (+ overlay) path=/__w/vllm-ascend/vllm-ascend/runtime/config/runtime_config.json will_persist=False (overwrites existing file when persisting)
  [dp0] INFO 12-06 09:24:30 [config.py:548] [vllm-ascend] [observability] - [runtime_config] path=/__w/vllm-ascend/vllm-ascend/runtime/config/runtime_config.json explicit_path=False report_dir=/__w/vllm-ascend/vllm-ascend/runtime/report hot_reload=False persisted=False
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:   0% Completed | 0/48 [00:00<?, ?it/s]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:   4% Completed | 2/48 [00:01<00:24,  1.86it/s]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:   6% Completed | 3/48 [00:01<00:16,  2.78it/s]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:   8% Completed | 4/48 [00:01<00:12,  3.64it/s]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  10% Completed | 5/48 [00:01<00:09,  4.51it/s]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  15% Completed | 7/48 [00:01<00:07,  5.85it/s]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  17% Completed | 8/48 [00:01<00:06,  5.91it/s]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  19% Completed | 9/48 [00:02<00:06,  5.94it/s]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  23% Completed | 11/48 [00:02<00:04,  7.67it/s]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  27% Completed | 13/48 [00:02<00:03,  8.98it/s]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  31% Completed | 15/48 [00:02<00:03, 10.01it/s]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  35% Completed | 17/48 [00:02<00:02, 10.73it/s]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  40% Completed | 19/48 [00:02<00:02, 11.30it/s]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  44% Completed | 21/48 [00:02<00:02, 11.79it/s]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  48% Completed | 23/48 [00:03<00:02, 11.64it/s]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  52% Completed | 25/48 [00:03<00:01, 12.07it/s]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  56% Completed | 27/48 [00:03<00:01, 12.49it/s]
  [dp0] /__w/vllm-ascend/vllm-ascend/vllm_ascend/quantization/methods/w8a8/w8a8_mxfp8.py:886: UserWarning: Cannot create tensor with internal format while allow_internal_format=False, tensor will be created with base format. (Triggered internally at ../torch_npu/csrc/aten/common/TensorFactories.cpp:406.)
  [dp0]   layer.weight_scale.data = layer.weight_scale.data.view(torch.int32) >> 23 & 0xFF
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  60% Completed | 29/48 [00:03<00:01, 11.33it/s]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  65% Completed | 31/48 [00:03<00:01, 11.60it/s]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  69% Completed | 33/48 [00:03<00:01, 11.90it/s]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  73% Completed | 35/48 [00:04<00:01, 12.04it/s]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  77% Completed | 37/48 [00:04<00:00, 12.18it/s]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  81% Completed | 39/48 [00:04<00:00, 12.33it/s]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  85% Completed | 41/48 [00:04<00:00, 12.45it/s]
  [dp0] INFO 12-06 09:24:35 [config.py:641] [vllm-ascend] [observability] - [runtime_config] bootstrap defaults (+ overlay) path=/__w/vllm-ascend/vllm-ascend/runtime/config/runtime_config.json will_persist=False (overwrites existing file when persisting)
  [dp0] INFO 12-06 09:24:35 [config.py:548] [vllm-ascend] [observability] - [runtime_config] path=/__w/vllm-ascend/vllm-ascend/runtime/config/runtime_config.json explicit_path=False report_dir=/__w/vllm-ascend/vllm-ascend/runtime/report hot_reload=False persisted=False
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  90% Completed | 43/48 [00:05<00:00,  7.70it/s]
  [dp1] /__w/vllm-ascend/vllm-ascend/vllm_ascend/quantization/methods/w8a8/w8a8_mxfp8.py:886: UserWarning: Cannot create tensor with internal format while allow_internal_format=False, tensor will be created with base format. (Triggered internally at ../torch_npu/csrc/aten/common/TensorFactories.cpp:406.)
  [dp1]   layer.weight_scale.data = layer.weight_scale.data.view(torch.int32) >> 23 & 0xFF
  [dp1] INFO 12-06 09:24:30 [config.py:641] [vllm-ascend] [observability] - [runtime_config] bootstrap defaults (+ overlay) path=/__w/vllm-ascend/vllm-ascend/runtime/config/runtime_config.json will_persist=False (overwrites existing file when persisting)
  [dp1] INFO 12-06 09:24:30 [config.py:548] [vllm-ascend] [observability] - [runtime_config] path=/__w/vllm-ascend/vllm-ascend/runtime/config/runtime_config.json explicit_path=False report_dir=/__w/vllm-ascend/vllm-ascend/runtime/report hot_reload=False persisted=False
  [dp1] /__w/vllm-ascend/vllm-ascend/vllm_ascend/quantization/methods/w8a8/w8a8_mxfp8.py:886: UserWarning: Cannot create tensor with internal format while allow_internal_format=False, tensor will be created with base format. (Triggered internally at ../torch_npu/csrc/aten/common/TensorFactories.cpp:406.)
  [dp1]   layer.weight_scale.data = layer.weight_scale.data.view(torch.int32) >> 23 & 0xFF
  [dp1] INFO 12-06 09:24:35 [config.py:641] [vllm-ascend] [observability] - [runtime_config] bootstrap defaults (+ overlay) path=/__w/vllm-ascend/vllm-ascend/runtime/config/runtime_config.json will_persist=False (overwrites existing file when persisting)
  [dp1] INFO 12-06 09:24:35 [config.py:548] [vllm-ascend] [observability] - [runtime_config] path=/__w/vllm-ascend/vllm-ascend/runtime/config/runtime_config.json explicit_path=False report_dir=/__w/vllm-ascend/vllm-ascend/runtime/report hot_reload=False persisted=False
  [dp2] /__w/vllm-ascend/vllm-ascend/vllm_ascend/quantization/methods/w8a8/w8a8_mxfp8.py:886: UserWarning: Cannot create tensor with internal format while allow_internal_format=False, tensor will be created with base format. (Triggered internally at ../torch_npu/csrc/aten/common/TensorFactories.cpp:406.)
  [dp2]   layer.weight_scale.data = layer.weight_scale.data.view(torch.int32) >> 23 & 0xFF
  [dp2] INFO 12-06 09:24:30 [config.py:641] [vllm-ascend] [observability] - [runtime_config] bootstrap defaults (+ overlay) path=/__w/vllm-ascend/vllm-ascend/runtime/config/runtime_config.json will_persist=False (overwrites existing file when persisting)
  [dp2] INFO 12-06 09:24:30 [config.py:548] [vllm-ascend] [observability] - [runtime_config] path=/__w/vllm-ascend/vllm-ascend/runtime/config/runtime_config.json explicit_path=False report_dir=/__w/vllm-ascend/vllm-ascend/runtime/report hot_reload=False persisted=False
  [dp2] /__w/vllm-ascend/vllm-ascend/vllm_ascend/quantization/methods/w8a8/w8a8_mxfp8.py:886: UserWarning: Cannot create tensor with internal format while allow_internal_format=False, tensor will be created with base format. (Triggered internally at ../torch_npu/csrc/aten/common/TensorFactories.cpp:406.)
  [dp2]   layer.weight_scale.data = layer.weight_scale.data.view(torch.int32) >> 23 & 0xFF
  [dp2] INFO 12-06 09:24:35 [config.py:641] [vllm-ascend] [observability] - [runtime_config] bootstrap defaults (+ overlay) path=/__w/vllm-ascend/vllm-ascend/runtime/config/runtime_config.json will_persist=False (overwrites existing file when persisting)
  [dp2] INFO 12-06 09:24:35 [config.py:548] [vllm-ascend] [observability] - [runtime_config] path=/__w/vllm-ascend/vllm-ascend/runtime/config/runtime_config.json explicit_path=False report_dir=/__w/vllm-ascend/vllm-ascend/runtime/report hot_reload=False persisted=False
  [dp3] /__w/vllm-ascend/vllm-ascend/vllm_ascend/quantization/methods/w8a8/w8a8_mxfp8.py:886: UserWarning: Cannot create tensor with internal format while allow_internal_format=False, tensor will be created with base format. (Triggered internally at ../torch_npu/csrc/aten/common/TensorFactories.cpp:406.)
  [dp3]   layer.weight_scale.data = layer.weight_scale.data.view(torch.int32) >> 23 & 0xFF
  [dp3] INFO 12-06 09:24:30 [config.py:641] [vllm-ascend] [observability] - [runtime_config] bootstrap defaults (+ overlay) path=/__w/vllm-ascend/vllm-ascend/runtime/config/runtime_config.json will_persist=False (overwrites existing file when persisting)
  [dp3] INFO 12-06 09:24:30 [config.py:548] [vllm-ascend] [observability] - [runtime_config] path=/__w/vllm-ascend/vllm-ascend/runtime/config/runtime_config.json explicit_path=False report_dir=/__w/vllm-ascend/vllm-ascend/runtime/report hot_reload=False persisted=False
  [dp3] /__w/vllm-ascend/vllm-ascend/vllm_ascend/quantization/methods/w8a8/w8a8_mxfp8.py:886: UserWarning: Cannot create tensor with internal format while allow_internal_format=False, tensor will be created with base format. (Triggered internally at ../torch_npu/csrc/aten/common/TensorFactories.cpp:406.)
  [dp3]   layer.weight_scale.data = layer.weight_scale.data.view(torch.int32) >> 23 & 0xFF
  [dp3] INFO 12-06 09:24:35 [config.py:641] [vllm-ascend] [observability] - [runtime_config] bootstrap defaults (+ overlay) path=/__w/vllm-ascend/vllm-ascend/runtime/config/runtime_config.json will_persist=False (overwrites existing file when persisting)
  [dp3] INFO 12-06 09:24:35 [config.py:548] [vllm-ascend] [observability] - [runtime_config] path=/__w/vllm-ascend/vllm-ascend/runtime/config/runtime_config.json explicit_path=False report_dir=/__w/vllm-ascend/vllm-ascend/runtime/report hot_reload=False persisted=False
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  92% Completed | 44/48 [00:05<00:00,  4.76it/s]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  94% Completed | 45/48 [00:06<00:00,  3.32it/s]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards:  96% Completed | 46/48 [00:07<00:00,  2.37it/s]
  [dp0] 
  [dp0] Loading safetensors checkpoint shards: 100% Completed | 48/48 [00:07<00:00,  6.68it/s]
  [dp0] 
  [dp0] /usr/local/python3.12.13/lib/python3.12/site-packages/torch/distributed/c10d_logger.py:83: FutureWarning: `torch.distributed.all_gather_into_tensor` is deprecated. Please use `torch.distributed.all_gather_single` instead.
  [dp0]   return func(*args, **kwargs)
  [dp0] /usr/local/python3.12.13/lib/python3.12/site-packages/torch/distributed/c10d_logger.py:83: FutureWarning: `torch.distributed.all_gather_into_tensor` is deprecated. Please use `torch.distributed.all_gather_single` instead.
  [dp0]   return func(*args, **kwargs)
  [dp0] /usr/local/python3.12.13/lib/python3.12/site-packages/torch/distributed/c10d_logger.py:83: FutureWarning: `torch.distributed.all_gather_into_tensor` is deprecated. Please use `torch.distributed.all_gather_single` instead.
  [dp0]   return func(*args, **kwargs)
  [dp0] /usr/local/python3.12.13/lib/python3.12/site-packages/torch/distributed/c10d_logger.py:83: FutureWarning: `torch.distributed.all_gather_into_tensor` is deprecated. Please use `torch.distributed.all_gather_single` instead.
  [dp0]   return func(*args, **kwargs)
  [dp1] /usr/local/python3.12.13/lib/python3.12/site-packages/torch/distributed/c10d_logger.py:83: FutureWarning: `torch.distributed.all_gather_into_tensor` is deprecated. Please use `torch.distributed.all_gather_single` instead.
  [dp1]   return func(*args, **kwargs)
  [dp1] /usr/local/python3.12.13/lib/python3.12/site-packages/torch/distributed/c10d_logger.py:83: FutureWarning: `torch.distributed.all_gather_into_tensor` is deprecated. Please use `torch.distributed.all_gather_single` instead.
  [dp1]   return func(*args, **kwargs)
  [dp1] /usr/local/python3.12.13/lib/python3.12/site-packages/torch/distributed/c10d_logger.py:83: FutureWarning: `torch.distributed.all_gather_into_tensor` is deprecated. Please use `torch.distributed.all_gather_single` instead.
  [dp1]   return func(*args, **kwargs)
  [dp1] /usr/local/python3.12.13/lib/python3.12/site-packages/torch/distributed/c10d_logger.py:83: FutureWarning: `torch.distributed.all_gather_into_tensor` is deprecated. Please use `torch.distributed.all_gather_single` instead.
  [dp1]   return func(*args, **kwargs)
  [dp2] /usr/local/python3.12.13/lib/python3.12/site-packages/torch/distributed/c10d_logger.py:83: FutureWarning: `torch.distributed.all_gather_into_tensor` is deprecated. Please use `torch.distributed.all_gather_single` instead.
  [dp2]   return func(*args, **kwargs)
  [dp2] /usr/local/python3.12.13/lib/python3.12/site-packages/torch/distributed/c10d_logger.py:83: FutureWarning: `torch.distributed.all_gather_into_tensor` is deprecated. Please use `torch.distributed.all_gather_single` instead.
  [dp2]   return func(*args, **kwargs)
  [dp2] /usr/local/python3.12.13/lib/python3.12/site-packages/torch/distributed/c10d_logger.py:83: FutureWarning: `torch.distributed.all_gather_into_tensor` is deprecated. Please use `torch.distributed.all_gather_single` instead.
  [dp2]   return func(*args, **kwargs)
  [dp2] /usr/local/python3.12.13/lib/python3.12/site-packages/torch/distributed/c10d_logger.py:83: FutureWarning: `torch.distributed.all_gather_into_tensor` is deprecated. Please use `torch.distributed.all_gather_single` instead.
  [dp2]   return func(*args, **kwargs)
  [dp3] /usr/local/python3.12.13/lib/python3.12/site-packages/torch/distributed/c10d_logger.py:83: FutureWarning: `torch.distributed.all_gather_into_tensor` is deprecated. Please use `torch.distributed.all_gather_single` instead.
  [dp3]   return func(*args, **kwargs)
  [dp3] /usr/local/python3.12.13/lib/python3.12/site-packages/torch/distributed/c10d_logger.py:83: FutureWarning: `torch.distributed.all_gather_into_tensor` is deprecated. Please use `torch.distributed.all_gather_single` instead.
  [dp3]   return func(*args, **kwargs)
  [dp3] /usr/local/python3.12.13/lib/python3.12/site-packages/torch/distributed/c10d_logger.py:83: FutureWarning: `torch.distributed.all_gather_into_tensor` is deprecated. Please use `torch.distributed.all_gather_single` instead.
  [dp3]   return func(*args, **kwargs)
  [dp3] /usr/local/python3.12.13/lib/python3.12/site-packages/torch/distributed/c10d_logger.py:83: FutureWarning: `torch.distributed.all_gather_into_tensor` is deprecated. Please use `torch.distributed.all_gather_single` instead.
  [dp3]   return func(*args, **kwargs)
  [dp0] /usr/local/python3.12.13/lib/python3.12/site-packages/torch/distributed/c10d_logger.py:83: FutureWarning: `torch.distributed.all_gather_into_tensor` is deprecated. Please use `torch.distributed.all_gather_single` instead.
  [dp0]   return func(*args, **kwargs)
  [dp0] /usr/local/python3.12.13/lib/python3.12/site-packages/torch/distributed/c10d_logger.py:83: FutureWarning: `torch.distributed.all_gather_into_tensor` is deprecated. Please use `torch.distributed.all_gather_single` instead.
  [dp0]   return func(*args, **kwargs)
  [dp0] /usr/local/python3.12.13/lib/python3.12/site-packages/torch/distributed/c10d_logger.py:83: FutureWarning: `torch.distributed.all_gather_into_tensor` is deprecated. Please use `torch.distributed.all_gather_single` instead.
  [dp0]   return func(*args, **kwargs)
  [dp0] /usr/local/python3.12.13/lib/python3.12/site-packages/torch/distributed/c10d_logger.py:83: FutureWarning: `torch.distributed.all_gather_into_tensor` is deprecated. Please use `torch.distributed.all_gather_single` instead.
  [dp0]   return func(*args, **kwargs)
  [dp1] /usr/local/python3.12.13/lib/python3.12/site-packages/torch/distributed/c10d_logger.py:83: FutureWarning: `torch.distributed.all_gather_into_tensor` is deprecated. Please use `torch.distributed.all_gather_single` instead.
  [dp1]   return func(*args, **kwargs)
  [dp1] /usr/local/python3.12.13/lib/python3.12/site-packages/torch/distributed/c10d_logger.py:83: FutureWarning: `torch.distributed.all_gather_into_tensor` is deprecated. Please use `torch.distributed.all_gather_single` instead.
  [dp1]   return func(*args, **kwargs)
  [dp1] /usr/local/python3.12.13/lib/python3.12/site-packages/torch/distributed/c10d_logger.py:83: FutureWarning: `torch.distributed.all_gather_into_tensor` is deprecated. Please use `torch.distributed.all_gather_single` instead.
  [dp1]   return func(*args, **kwargs)
  [dp1] /usr/local/python3.12.13/lib/python3.12/site-packages/torch/distributed/c10d_logger.py:83: FutureWarning: `torch.distributed.all_gather_into_tensor` is deprecated. Please use `torch.distributed.all_gather_single` instead.
  [dp1]   return func(*args, **kwargs)
  [dp2] /usr/local/python3.12.13/lib/python3.12/site-packages/torch/distributed/c10d_logger.py:83: FutureWarning: `torch.distributed.all_gather_into_tensor` is deprecated. Please use `torch.distributed.all_gather_single` instead.
  [dp2]   return func(*args, **kwargs)
  [dp2] /usr/local/python3.12.13/lib/python3.12/site-packages/torch/distributed/c10d_logger.py:83: FutureWarning: `torch.distributed.all_gather_into_tensor` is deprecated. Please use `torch.distributed.all_gather_single` instead.
  [dp2]   return func(*args, **kwargs)
  [dp2] /usr/local/python3.12.13/lib/python3.12/site-packages/torch/distributed/c10d_logger.py:83: FutureWarning: `torch.distributed.all_gather_into_tensor` is deprecated. Please use `torch.distributed.all_gather_single` instead.
  [dp2]   return func(*args, **kwargs)
  [dp2] /usr/local/python3.12.13/lib/python3.12/site-packages/torch/distributed/c10d_logger.py:83: FutureWarning: `torch.distributed.all_gather_into_tensor` is deprecated. Please use `torch.distributed.all_gather_single` instead.
  [dp2]   return func(*args, **kwargs)
  [dp3] /usr/local/python3.12.13/lib/python3.12/site-packages/torch/distributed/c10d_logger.py:83: FutureWarning: `torch.distributed.all_gather_into_tensor` is deprecated. Please use `torch.distributed.all_gather_single` instead.
  [dp3]   return func(*args, **kwargs)
  [dp3] /usr/local/python3.12.13/lib/python3.12/site-packages/torch/distributed/c10d_logger.py:83: FutureWarning: `torch.distributed.all_gather_into_tensor` is deprecated. Please use `torch.distributed.all_gather_single` instead.
  [dp3]   return func(*args, **kwargs)
  [dp3] /usr/local/python3.12.13/lib/python3.12/site-packages/torch/distributed/c10d_logger.py:83: FutureWarning: `torch.distributed.all_gather_into_tensor` is deprecated. Please use `torch.distributed.all_gather_single` instead.
  [dp3]   return func(*args, **kwargs)
  [dp3] /usr/local/python3.12.13/lib/python3.12/site-packages/torch/distributed/c10d_logger.py:83: FutureWarning: `torch.distributed.all_gather_into_tensor` is deprecated. Please use `torch.distributed.all_gather_single` instead.
  [dp3]   return func(*args, **kwargs)
  [dp0] WARNING: Logging before InitGoogleLogging() is written to STDERR
  [dp0] I1206 09:25:28.616266 38767 client_metric.cpp:83] Client metrics enabled (default enabled)
  [dp0] I1206 09:25:28.616304 38767 client_metric.cpp:84] Client bandwidth summary enabled via MC_STORE_CLIENT_METRIC_BANDWIDTH
  [dp0] WARNING: Logging before InitGoogleLogging() is written to STDERR
  [dp0] I1206 09:25:28.616632 38766 client_metric.cpp:83] Client metrics enabled (default enabled)
  [dp0] I1206 09:25:28.616657 38766 client_metric.cpp:84] Client bandwidth summary enabled via MC_STORE_CLIENT_METRIC_BANDWIDTH
  [dp0] I1206 09:25:28.622550 38766 client_service.cpp:480] client_id=9893102296960222545-6670092723447363719
  [dp0] I1206 09:25:28.622571 38766 client_service.cpp:482] client_id=9893102296960222545-6670092723447363719, host_id=10.0.4.9
  [dp0] I1206 09:25:28.622573 38766 client_service.cpp:494] Client metrics enabled but reporting disabled (interval=0)
  [dp0] I1206 09:25:28.623055 38767 client_service.cpp:480] client_id=10396108592355217390-9383154630636614039
  [dp0] I1206 09:25:28.623073 38767 client_service.cpp:482] client_id=10396108592355217390-9383154630636614039, host_id=10.0.4.9
  [dp0] I1206 09:25:28.623076 38767 client_service.cpp:494] Client metrics enabled but reporting disabled (interval=0)
  [dp0] I1206 09:25:28.623852 38766 client_service.cpp:1301] Storage root directory is not set. persisting data is disabled.
  [dp0] I1206 09:25:28.623893 38766 transfer_engine_impl.cpp:1212] Metrics reporting is disabled (set MC_TE_METRIC=1 to enable)
  [dp0] I1206 09:25:28.623911 38766 transfer_engine_impl.cpp:143] Transfer Engine parseHostNameWithPortAscend. server_name: 10.0.4.9 port: 13795 devicePhyId: -1
  [dp0] I1206 09:25:28.623950 38766 transfer_engine_impl.cpp:209] Transfer Engine RPC using P2P handshake, listening on 10.0.4.9:15533
  [dp0] I1206 09:25:28.624033 38766 ascend_direct_transport.cpp:120] install AscendDirectTransport for: 10.0.4.9:15533
  [dp0] I1206 09:25:28.624070 38766 utils.cpp:188] [AscendTE] resolved MC_ASCEND_GLOBAL_RESOURCE_CONFIG/ASCEND_GLOBAL_RESOURCE_CONFIG (protocol_desc): {"comm_resource_config.link_priority":"PEER2PEER"}
  [dp0] I1206 09:25:28.624090 38766 ascend_direct_transport.cpp:219] [AscendTE] init local segment, te is created for store=true, roce_mode=false, use_fabric_mem=false, hccs_device_protocol=false
  [dp0] I1206 09:25:28.624117 38766 utils.cpp:212] Find available between 20000 and 20099
  [dp0] I1206 09:25:28.624166 38766 transfer_executor_base.cpp:233] AutoConnect enabled by capability probe
  [dp0] I1206 09:25:28.624395 38767 client_service.cpp:1301] Storage root directory is not set. persisting data is disabled.
  [dp0] I1206 09:25:28.624452 38767 transfer_engine_impl.cpp:1212] Metrics reporting is disabled (set MC_TE_METRIC=1 to enable)
  [dp0] I1206 09:25:28.624471 38767 transfer_engine_impl.cpp:143] Transfer Engine parseHostNameWithPortAscend. server_name: 10.0.4.9 port: 12802 devicePhyId: -1
  [dp0] I1206 09:25:28.624518 38767 transfer_engine_impl.cpp:209] Transfer Engine RPC using P2P handshake, listening on 10.0.4.9:15841
  [dp0] I1206 09:25:28.624603 38767 ascend_direct_transport.cpp:120] install AscendDirectTransport for: 10.0.4.9:15841
  [dp0] I1206 09:25:28.624643 38767 utils.cpp:188] [AscendTE] resolved MC_ASCEND_GLOBAL_RESOURCE_CONFIG/ASCEND_GLOBAL_RESOURCE_CONFIG (protocol_desc): {"comm_resource_config.link_priority":"PEER2PEER"}
  [dp0] I1206 09:25:28.624665 38767 ascend_direct_transport.cpp:219] [AscendTE] init local segment, te is created for store=true, roce_mode=false, use_fabric_mem=false, hccs_device_protocol=false
  [dp0] I1206 09:25:28.624683 38767 utils.cpp:212] Find available between 20100 and 20199
  [dp0] I1206 09:25:28.624742 38767 transfer_executor_base.cpp:233] AutoConnect enabled by capability probe
  [dp0] I1206 09:25:28.633358 38766 transfer_executor_base.cpp:310] Set LocalCommRes to:{"version":"1.3"}
  [dp0] I1206 09:25:28.633396 38766 transfer_executor_base.cpp:348] [AscendTE] init adxl, te is created for store=true, GlobalResourceConfig: {"comm_resource_config.link_priority":"PEER2PEER"}
  [dp0] I1206 09:25:28.633800 38767 transfer_executor_base.cpp:310] Set LocalCommRes to:{"version":"1.3"}
  [dp0] I1206 09:25:28.633833 38767 transfer_executor_base.cpp:348] [AscendTE] init adxl, te is created for store=true, GlobalResourceConfig: {"comm_resource_config.link_priority":"PEER2PEER"}
  [dp1] WARNING: Logging before InitGoogleLogging() is written to STDERR
  [dp1] I1206 09:25:28.990612 38778 client_metric.cpp:83] Client metrics enabled (default enabled)
  [dp1] I1206 09:25:28.990658 38778 client_metric.cpp:84] Client bandwidth summary enabled via MC_STORE_CLIENT_METRIC_BANDWIDTH
  [dp1] I1206 09:25:28.996095 38778 client_service.cpp:480] client_id=16593727184606697401-15131978898248930219
  [dp1] I1206 09:25:28.996112 38778 client_service.cpp:482] client_id=16593727184606697401-15131978898248930219, host_id=10.0.4.9
  [dp1] I1206 09:25:28.996114 38778 client_service.cpp:494] Client metrics enabled but reporting disabled (interval=0)
  [dp1] I1206 09:25:28.997535 38778 client_service.cpp:1301] Storage root directory is not set. persisting data is disabled.
  [dp1] I1206 09:25:28.997586 38778 transfer_engine_impl.cpp:1212] Metrics reporting is disabled (set MC_TE_METRIC=1 to enable)
  [dp1] I1206 09:25:28.997611 38778 transfer_engine_impl.cpp:143] Transfer Engine parseHostNameWithPortAscend. server_name: 10.0.4.9 port: 14242 devicePhyId: -1
  [dp1] I1206 09:25:28.997669 38778 transfer_engine_impl.cpp:209] Transfer Engine RPC using P2P handshake, listening on 10.0.4.9:15544
  [dp1] I1206 09:25:28.997757 38778 ascend_direct_transport.cpp:120] install AscendDirectTransport for: 10.0.4.9:15544
  [dp1] I1206 09:25:28.997807 38778 utils.cpp:188] [AscendTE] resolved MC_ASCEND_GLOBAL_RESOURCE_CONFIG/ASCEND_GLOBAL_RESOURCE_CONFIG (protocol_desc): {"comm_resource_config.link_priority":"PEER2PEER"}
  [dp1] I1206 09:25:28.997828 38778 ascend_direct_transport.cpp:219] [AscendTE] init local segment, te is created for store=true, roce_mode=false, use_fabric_mem=false, hccs_device_protocol=false
  [dp1] I1206 09:25:28.997853 38778 utils.cpp:212] Find available between 20200 and 20299
  [dp1] I1206 09:25:28.997922 38778 transfer_executor_base.cpp:233] AutoConnect enabled by capability probe
  [dp1] WARNING: Logging before InitGoogleLogging() is written to STDERR
  [dp1] I1206 09:25:29.001849 38780 client_metric.cpp:83] Client metrics enabled (default enabled)
  [dp1] I1206 09:25:29.001888 38780 client_metric.cpp:84] Client bandwidth summary enabled via MC_STORE_CLIENT_METRIC_BANDWIDTH
  [dp1] I1206 09:25:29.006843 38778 transfer_executor_base.cpp:310] Set LocalCommRes to:{"version":"1.3"}
  [dp1] I1206 09:25:29.006888 38778 transfer_executor_base.cpp:348] [AscendTE] init adxl, te is created for store=true, GlobalResourceConfig: {"comm_resource_config.link_priority":"PEER2PEER"}
  [dp1] I1206 09:25:29.066753 38780 client_service.cpp:480] client_id=7155251206512894351-10339376473373620101
  [dp1] I1206 09:25:29.066771 38780 client_service.cpp:482] client_id=7155251206512894351-10339376473373620101, host_id=10.0.4.9
  [dp1] I1206 09:25:29.066773 38780 client_service.cpp:494] Client metrics enabled but reporting disabled (interval=0)
  [dp1] I1206 09:25:29.068127 38780 client_service.cpp:1301] Storage root directory is not set. persisting data is disabled.
  [dp1] I1206 09:25:29.068189 38780 transfer_engine_impl.cpp:1212] Metrics reporting is disabled (set MC_TE_METRIC=1 to enable)
  [dp1] I1206 09:25:29.068212 38780 transfer_engine_impl.cpp:143] Transfer Engine parseHostNameWithPortAscend. server_name: 10.0.4.9 port: 12471 devicePhyId: -1
  [dp1] I1206 09:25:29.068254 38780 transfer_engine_impl.cpp:209] Transfer Engine RPC using P2P handshake, listening on 10.0.4.9:16081
  [dp1] I1206 09:25:29.068356 38780 ascend_direct_transport.cpp:120] install AscendDirectTransport for: 10.0.4.9:16081
  [dp1] I1206 09:25:29.068400 38780 utils.cpp:188] [AscendTE] resolved MC_ASCEND_GLOBAL_RESOURCE_CONFIG/ASCEND_GLOBAL_RESOURCE_CONFIG (protocol_desc): {"comm_resource_config.link_priority":"PEER2PEER"}
  [dp1] I1206 09:25:29.068421 38780 ascend_direct_transport.cpp:219] [AscendTE] init local segment, te is created for store=true, roce_mode=false, use_fabric_mem=false, hccs_device_protocol=false
  [dp1] I1206 09:25:29.068451 38780 utils.cpp:212] Find available between 20300 and 20399
  [dp1] I1206 09:25:29.068513 38780 transfer_executor_base.cpp:233] AutoConnect enabled by capability probe
  [dp1] I1206 09:25:29.155395 38780 transfer_executor_base.cpp:310] Set LocalCommRes to:{"version":"1.3"}
  [dp1] I1206 09:25:29.155460 38780 transfer_executor_base.cpp:348] [AscendTE] init adxl, te is created for store=true, GlobalResourceConfig: {"comm_resource_config.link_priority":"PEER2PEER"}
  [dp2] WARNING: Logging before InitGoogleLogging() is written to STDERR
  [dp2] I1206 09:25:28.616123 38781 client_metric.cpp:83] Client metrics enabled (default enabled)
  [dp2] I1206 09:25:28.616164 38781 client_metric.cpp:84] Client bandwidth summary enabled via MC_STORE_CLIENT_METRIC_BANDWIDTH
  [dp2] WARNING: Logging before InitGoogleLogging() is written to STDERR
  [dp2] I1206 09:25:28.616225 38779 client_metric.cpp:83] Client metrics enabled (default enabled)
  [dp2] I1206 09:25:28.616261 38779 client_metric.cpp:84] Client bandwidth summary enabled via MC_STORE_CLIENT_METRIC_BANDWIDTH
  [dp2] I1206 09:25:28.623268 38779 client_service.cpp:480] client_id=813117945212011018-11572217092311444396
  [dp2] I1206 09:25:28.623291 38779 client_service.cpp:482] client_id=813117945212011018-11572217092311444396, host_id=10.0.4.9
  [dp2] I1206 09:25:28.623294 38779 client_service.cpp:494] Client metrics enabled but reporting disabled (interval=0)
  [dp2] I1206 09:25:28.623803 38781 client_service.cpp:480] client_id=11333069586148585135-14189572718627033487
  [dp2] I1206 09:25:28.623821 38781 client_service.cpp:482] client_id=11333069586148585135-14189572718627033487, host_id=10.0.4.9
  [dp2] I1206 09:25:28.623823 38781 client_service.cpp:494] Client metrics enabled but reporting disabled (interval=0)
  [dp2] I1206 09:25:28.624692 38779 client_service.cpp:1301] Storage root directory is not set. persisting data is disabled.
  [dp2] I1206 09:25:28.624732 38779 transfer_engine_impl.cpp:1212] Metrics reporting is disabled (set MC_TE_METRIC=1 to enable)
  [dp2] I1206 09:25:28.624751 38779 transfer_engine_impl.cpp:143] Transfer Engine parseHostNameWithPortAscend. server_name: 10.0.4.9 port: 13555 devicePhyId: -1
  [dp2] I1206 09:25:28.624787 38779 transfer_engine_impl.cpp:209] Transfer Engine RPC using P2P handshake, listening on 10.0.4.9:16324
  [dp2] I1206 09:25:28.624891 38779 ascend_direct_transport.cpp:120] install AscendDirectTransport for: 10.0.4.9:16324
  [dp2] I1206 09:25:28.624929 38779 utils.cpp:188] [AscendTE] resolved MC_ASCEND_GLOBAL_RESOURCE_CONFIG/ASCEND_GLOBAL_RESOURCE_CONFIG (protocol_desc): {"comm_resource_config.link_priority":"PEER2PEER"}
  [dp2] I1206 09:25:28.624949 38779 ascend_direct_transport.cpp:219] [AscendTE] init local segment, te is created for store=true, roce_mode=false, use_fabric_mem=false, hccs_device_protocol=false
  [dp2] I1206 09:25:28.624972 38779 utils.cpp:212] Find available between 20400 and 20499
  [dp2] I1206 09:25:28.625020 38779 transfer_executor_base.cpp:233] AutoConnect enabled by capability probe
  [dp2] I1206 09:25:28.625617 38781 client_service.cpp:1301] Storage root directory is not set. persisting data is disabled.
  [dp2] I1206 09:25:28.625676 38781 transfer_engine_impl.cpp:1212] Metrics reporting is disabled (set MC_TE_METRIC=1 to enable)
  [dp2] I1206 09:25:28.625706 38781 transfer_engine_impl.cpp:143] Transfer Engine parseHostNameWithPortAscend. server_name: 10.0.4.9 port: 12487 devicePhyId: -1
  [dp2] I1206 09:25:28.625767 38781 transfer_engine_impl.cpp:209] Transfer Engine RPC using P2P handshake, listening on 10.0.4.9:15528
  [dp2] I1206 09:25:28.625867 38781 ascend_direct_transport.cpp:120] install AscendDirectTransport for: 10.0.4.9:15528
  [dp2] I1206 09:25:28.625924 38781 utils.cpp:188] [AscendTE] resolved MC_ASCEND_GLOBAL_RESOURCE_CONFIG/ASCEND_GLOBAL_RESOURCE_CONFIG (protocol_desc): {"comm_resource_config.link_priority":"PEER2PEER"}
  [dp2] I1206 09:25:28.625946 38781 ascend_direct_transport.cpp:219] [AscendTE] init local segment, te is created for store=true, roce_mode=false, use_fabric_mem=false, hccs_device_protocol=false
  [dp2] I1206 09:25:28.625975 38781 utils.cpp:212] Find available between 20500 and 20599
  [dp2] I1206 09:25:28.626060 38781 transfer_executor_base.cpp:233] AutoConnect enabled by capability probe
  [dp2] I1206 09:25:28.634156 38781 transfer_executor_base.cpp:310] Set LocalCommRes to:{"version":"1.3"}
  [dp2] I1206 09:25:28.634205 38781 transfer_executor_base.cpp:348] [AscendTE] init adxl, te is created for store=true, GlobalResourceConfig: {"comm_resource_config.link_priority":"PEER2PEER"}
  [dp2] I1206 09:25:28.638465 38779 transfer_executor_base.cpp:310] Set LocalCommRes to:{"version":"1.3"}
  [dp2] I1206 09:25:28.638506 38779 transfer_executor_base.cpp:348] [AscendTE] init adxl, te is created for store=true, GlobalResourceConfig: {"comm_resource_config.link_priority":"PEER2PEER"}
  [dp3] WARNING: Logging before InitGoogleLogging() is written to STDERR
  [dp3] I1206 09:25:28.617079 38769 client_metric.cpp:83] Client metrics enabled (default enabled)
  [dp3] I1206 09:25:28.617115 38769 client_metric.cpp:84] Client bandwidth summary enabled via MC_STORE_CLIENT_METRIC_BANDWIDTH
  [dp3] WARNING: Logging before InitGoogleLogging() is written to STDERR
  [dp3] I1206 09:25:28.617820 38768 client_metric.cpp:83] Client metrics enabled (default enabled)
  [dp3] I1206 09:25:28.617843 38768 client_metric.cpp:84] Client bandwidth summary enabled via MC_STORE_CLIENT_METRIC_BANDWIDTH
  [dp3] I1206 09:25:28.620411 38769 client_service.cpp:480] client_id=10974630340150188653-8262163092671756215
  [dp3] I1206 09:25:28.620427 38769 client_service.cpp:482] client_id=10974630340150188653-8262163092671756215, host_id=10.0.4.9
  [dp3] I1206 09:25:28.620429 38769 client_service.cpp:494] Client metrics enabled but reporting disabled (interval=0)
  [dp3] I1206 09:25:28.622253 38769 client_service.cpp:1301] Storage root directory is not set. persisting data is disabled.
  [dp3] I1206 09:25:28.622300 38769 transfer_engine_impl.cpp:1212] Metrics reporting is disabled (set MC_TE_METRIC=1 to enable)
  [dp3] I1206 09:25:28.622318 38769 transfer_engine_impl.cpp:143] Transfer Engine parseHostNameWithPortAscend. server_name: 10.0.4.9 port: 12386 devicePhyId: -1
  [dp3] I1206 09:25:28.622359 38769 transfer_engine_impl.cpp:209] Transfer Engine RPC using P2P handshake, listening on 10.0.4.9:15837
  [dp3] I1206 09:25:28.622435 38769 ascend_direct_transport.cpp:120] install AscendDirectTransport for: 10.0.4.9:15837
  [dp3] I1206 09:25:28.622473 38769 utils.cpp:188] [AscendTE] resolved MC_ASCEND_GLOBAL_RESOURCE_CONFIG/ASCEND_GLOBAL_RESOURCE_CONFIG (protocol_desc): {"comm_resource_config.link_priority":"PEER2PEER"}
  [dp3] I1206 09:25:28.622493 38769 ascend_direct_transport.cpp:219] [AscendTE] init local segment, te is created for store=true, roce_mode=false, use_fabric_mem=false, hccs_device_protocol=false
  [dp3] I1206 09:25:28.622520 38769 utils.cpp:212] Find available between 20600 and 20699
  [dp3] I1206 09:25:28.622566 38769 transfer_executor_base.cpp:233] AutoConnect enabled by capability probe
  [dp3] I1206 09:25:28.623605 38768 client_service.cpp:480] client_id=17891028414717782155-5107096679417917108
  [dp3] I1206 09:25:28.623625 38768 client_service.cpp:482] client_id=17891028414717782155-5107096679417917108, host_id=10.0.4.9
  [dp3] I1206 09:25:28.623628 38768 client_service.cpp:494] Client metrics enabled but reporting disabled (interval=0)
  [dp3] I1206 09:25:28.624958 38768 client_service.cpp:1301] Storage root directory is not set. persisting data is disabled.
  [dp3] I1206 09:25:28.625010 38768 transfer_engine_impl.cpp:1212] Metrics reporting is disabled (set MC_TE_METRIC=1 to enable)
  [dp3] I1206 09:25:28.625027 38768 transfer_engine_impl.cpp:143] Transfer Engine parseHostNameWithPortAscend. server_name: 10.0.4.9 port: 12919 devicePhyId: -1
  [dp3] I1206 09:25:28.625067 38768 transfer_engine_impl.cpp:209] Transfer Engine RPC using P2P handshake, listening on 10.0.4.9:15617
  [dp3] I1206 09:25:28.625160 38768 ascend_direct_transport.cpp:120] install AscendDirectTransport for: 10.0.4.9:15617
  [dp3] I1206 09:25:28.625198 38768 utils.cpp:188] [AscendTE] resolved MC_ASCEND_GLOBAL_RESOURCE_CONFIG/ASCEND_GLOBAL_RESOURCE_CONFIG (protocol_desc): {"comm_resource_config.link_priority":"PEER2PEER"}
  [dp3] I1206 09:25:28.625217 38768 ascend_direct_transport.cpp:219] [AscendTE] init local segment, te is created for store=true, roce_mode=false, use_fabric_mem=false, hccs_device_protocol=false
  [dp3] I1206 09:25:28.625238 38768 utils.cpp:212] Find available between 20700 and 20799
  [dp3] I1206 09:25:28.625298 38768 transfer_executor_base.cpp:233] AutoConnect enabled by capability probe
  [dp3] I1206 09:25:28.633575 38769 transfer_executor_base.cpp:310] Set LocalCommRes to:{"version":"1.3"}
  [dp3] I1206 09:25:28.633630 38769 transfer_executor_base.cpp:348] [AscendTE] init adxl, te is created for store=true, GlobalResourceConfig: {"comm_resource_config.link_priority":"PEER2PEER"}
  [dp3] I1206 09:25:28.634222 38768 transfer_executor_base.cpp:310] Set LocalCommRes to:{"version":"1.3"}
  [dp3] I1206 09:25:28.634254 38768 transfer_executor_base.cpp:348] [AscendTE] init adxl, te is created for store=true, GlobalResourceConfig: {"comm_resource_config.link_priority":"PEER2PEER"}
  [dp0] I1206 09:25:37.627485 38767 transfer_executor_base.cpp:407] Success to initialize adxl engine:10.0.4.9:20101, pid:38767
  [dp0] I1206 09:25:37.628001 38767 ascend_affinity.cpp:381] [affinity] set success, numa=3, cpus=288-383
  [dp0] I1206 09:25:37.628991 38767 ascend_direct_transport.cpp:171] AscendDirectTransport: dispatcher=DefaultSliceDispatcher, agent_mode=0, roce_mode=0, local_devices=1
  [dp0] I1206 09:25:37.629009 38767 client_service.cpp:1051] Transfer engine auto discovery is disabled for protocol: ascend
  [dp0] W1206 09:25:37.629016 38767 transfer_engine_impl.cpp:572] Transport ascend already installed
  [dp0] I1206 09:25:37.629554 38767 transfer_task.cpp:1105] MC_STORE_MEMCPY not set, auto-detected: non-TCP transport available, memcpy disabled
  [dp0] I1206 09:25:37.629568 38767 real_client.cpp:1182] Successfully created client on port 12802 after 1 attempt(s)
  [dp0] I1206 09:25:37.629572 38767 real_client.cpp:1256] Local buffer size is 0, skip registering local memory
  [dp0] I1206 09:25:37.629704 53242 ascend_allocator.cpp:262] Ascend SoC: Ascend950DT_9582
  [dp0] I1206 09:25:38.766984 53242 ascend_allocator.cpp:592] aclrtMallocHost suc, addr: 0x10000a400000
  [dp0] I1206 09:25:38.767072 38767 real_client.cpp:1486] Mounting segment: 2147483648 bytes, 2147483648 of 2147483648
  [dp0] I1206 09:25:38.915216 38767 transfer_executor_base.cpp:704] TransferExecutor register mem addr:0x10000a400000, length:2147483648, mem type:host, local_only:0, engine index:0
  [dp0] I1206 09:25:40.273298 38767 transfer_executor_base.cpp:704] TransferExecutor register mem addr:0x402528c00000, length:37654999040, mem type:device, local_only:1, engine index:0
  [dp0] I1206 09:25:43.889619 38766 transfer_executor_base.cpp:407] Success to initialize adxl engine:10.0.4.9:20068, pid:38766
  [dp0] I1206 09:25:43.890276 38766 ascend_affinity.cpp:381] [affinity] set success, numa=3, cpus=288-383
  [dp0] I1206 09:25:43.891300 38766 ascend_direct_transport.cpp:171] AscendDirectTransport: dispatcher=DefaultSliceDispatcher, agent_mode=0, roce_mode=0, local_devices=1
  [dp0] I1206 09:25:43.891333 38766 client_service.cpp:1051] Transfer engine auto discovery is disabled for protocol: ascend
  [dp0] W1206 09:25:43.891340 38766 transfer_engine_impl.cpp:572] Transport ascend already installed
  [dp0] I1206 09:25:43.891907 38766 transfer_task.cpp:1105] MC_STORE_MEMCPY not set, auto-detected: non-TCP transport available, memcpy disabled
  [dp0] I1206 09:25:43.891929 38766 real_client.cpp:1182] Successfully created client on port 13795 after 1 attempt(s)
  [dp0] I1206 09:25:43.891933 38766 real_client.cpp:1256] Local buffer size is 0, skip registering local memory
  [dp0] I1206 09:25:43.892031 54450 ascend_allocator.cpp:262] Ascend SoC: Ascend950DT_9582
  [dp0] I1206 09:25:44.004285 54450 ascend_allocator.cpp:592] aclrtMallocHost suc, addr: 0x100010800000
  [dp0] I1206 09:25:44.004338 38766 real_client.cpp:1486] Mounting segment: 2147483648 bytes, 2147483648 of 2147483648
  [dp0] I1206 09:25:44.136559 38766 transfer_executor_base.cpp:704] TransferExecutor register mem addr:0x100010800000, length:2147483648, mem type:host, local_only:0, engine index:0
  [dp0] I1206 09:25:45.347479 38766 transfer_executor_base.cpp:704] TransferExecutor register mem addr:0x402528c00000, length:37654999040, mem type:device, local_only:1, engine index:0
  [dp0] 
  [dp0] JIT kernel warmup (17 compile keys):   0%|          | 0/2 [00:00<?, ?kernel/s]
  [dp0] JIT kernel warmup (17 compile keys): 100%|██████████| 2/2 [00:00<00:00, 38.10kernel/s, QuantizeIndexerQueryKernel (1 keys)]
  [dp1] I1206 09:25:40.042128 38780 transfer_executor_base.cpp:407] Success to initialize adxl engine:10.0.4.9:20317, pid:38780
  [dp1] I1206 09:25:40.042884 38780 ascend_affinity.cpp:381] [affinity] set success, numa=3, cpus=288-383
  [dp1] I1206 09:25:40.043972 38780 ascend_direct_transport.cpp:171] AscendDirectTransport: dispatcher=DefaultSliceDispatcher, agent_mode=0, roce_mode=0, local_devices=1
  [dp1] I1206 09:25:40.044003 38780 client_service.cpp:1051] Transfer engine auto discovery is disabled for protocol: ascend
  [dp1] W1206 09:25:40.044011 38780 transfer_engine_impl.cpp:572] Transport ascend already installed
  [dp1] I1206 09:25:40.044490 38780 transfer_task.cpp:1105] MC_STORE_MEMCPY not set, auto-detected: non-TCP transport available, memcpy disabled
  [dp1] I1206 09:25:40.044505 38780 real_client.cpp:1182] Successfully created client on port 12471 after 1 attempt(s)
  [dp1] I1206 09:25:40.044517 38780 real_client.cpp:1256] Local buffer size is 0, skip registering local memory
  [dp1] I1206 09:25:40.045085 53354 ascend_allocator.cpp:262] Ascend SoC: Ascend950DT_9582
  [dp1] I1206 09:25:41.935509 53354 ascend_allocator.cpp:592] aclrtMallocHost suc, addr: 0x10000a400000
  [dp1] I1206 09:25:41.935586 38780 real_client.cpp:1486] Mounting segment: 2147483648 bytes, 2147483648 of 2147483648
  [dp1] I1206 09:25:42.127202 38780 transfer_executor_base.cpp:704] TransferExecutor register mem addr:0x10000a400000, length:2147483648, mem type:host, local_only:0, engine index:0
  [dp1] I1206 09:25:43.481842 38780 transfer_executor_base.cpp:704] TransferExecutor register mem addr:0x402528c00000, length:37672124416, mem type:device, local_only:1, engine index:0
  [dp2] I1206 09:25:38.253345 38781 transfer_executor_base.cpp:407] Success to initialize adxl engine:10.0.4.9:20596, pid:38781
  [dp2] I1206 09:25:38.253953 38781 ascend_affinity.cpp:381] [affinity] set success, numa=1, cpus=96-191
  [dp2] I1206 09:25:38.254930 38781 ascend_direct_transport.cpp:171] AscendDirectTransport: dispatcher=DefaultSliceDispatcher, agent_mode=0, roce_mode=0, local_devices=1
  [dp2] I1206 09:25:38.254961 38781 client_service.cpp:1051] Transfer engine auto discovery is disabled for protocol: ascend
  [dp2] W1206 09:25:38.254968 38781 transfer_engine_impl.cpp:572] Transport ascend already installed
  [dp2] I1206 09:25:38.255523 38781 transfer_task.cpp:1105] MC_STORE_MEMCPY not set, auto-detected: non-TCP transport available, memcpy disabled
  [dp2] I1206 09:25:38.255544 38781 real_client.cpp:1182] Successfully created client on port 12487 after 1 attempt(s)
  [dp2] I1206 09:25:38.255558 38781 real_client.cpp:1256] Local buffer size is 0, skip registering local memory
  [dp2] I1206 09:25:38.255645 53277 ascend_allocator.cpp:262] Ascend SoC: Ascend950DT_9582
  [dp2] I1206 09:25:38.415031 53277 ascend_allocator.cpp:592] aclrtMallocHost suc, addr: 0x10000a400000
  [dp2] I1206 09:25:38.415087 38781 real_client.cpp:1486] Mounting segment: 2147483648 bytes, 2147483648 of 2147483648
  [dp2] I1206 09:25:38.692422 38781 transfer_executor_base.cpp:704] TransferExecutor register mem addr:0x10000a400000, length:2147483648, mem type:host, local_only:0, engine index:0
  [dp2] I1206 09:25:39.946379 38779 transfer_executor_base.cpp:407] Success to initialize adxl engine:10.0.4.9:20442, pid:38779
  [dp2] I1206 09:25:39.947048 38779 ascend_affinity.cpp:381] [affinity] set success, numa=1, cpus=96-191
  [dp2] I1206 09:25:39.948069 38779 ascend_direct_transport.cpp:171] AscendDirectTransport: dispatcher=DefaultSliceDispatcher, agent_mode=0, roce_mode=0, local_devices=1
  [dp2] I1206 09:25:39.948102 38779 client_service.cpp:1051] Transfer engine auto discovery is disabled for protocol: ascend
  [dp2] W1206 09:25:39.948109 38779 transfer_engine_impl.cpp:572] Transport ascend already installed
  [dp2] I1206 09:25:39.948597 38779 transfer_task.cpp:1105] MC_STORE_MEMCPY not set, auto-detected: non-TCP transport available, memcpy disabled
  [dp2] I1206 09:25:39.948608 38779 real_client.cpp:1182] Successfully created client on port 13555 after 1 attempt(s)
  [dp2] I1206 09:25:39.948612 38779 real_client.cpp:1256] Local buffer size is 0, skip registering local memory
  [dp2] I1206 09:25:39.948748 53318 ascend_allocator.cpp:262] Ascend SoC: Ascend950DT_9582
  [dp2] I1206 09:25:39.986840 38781 transfer_executor_base.cpp:704] TransferExecutor register mem addr:0x402528c00000, length:37674438656, mem type:device, local_only:1, engine index:0
  [dp2] I1206 09:25:40.285602 53318 ascend_allocator.cpp:592] aclrtMallocHost suc, addr: 0x100010800000
  [dp2] I1206 09:25:40.285691 38779 real_client.cpp:1486] Mounting segment: 2147483648 bytes, 2147483648 of 2147483648
  [dp2] I1206 09:25:40.395468 38779 transfer_executor_base.cpp:704] TransferExecutor register mem addr:0x100010800000, length:2147483648, mem type:host, local_only:0, engine index:0
  [dp2] I1206 09:25:41.707552 38779 transfer_executor_base.cpp:704] TransferExecutor register mem addr:0x402528c00000, length:37674438656, mem type:device, local_only:1, engine index:0
  [dp3] I1206 09:25:44.130949 38768 transfer_executor_base.cpp:407] Success to initialize adxl engine:10.0.4.9:20737, pid:38768
  [dp3] I1206 09:25:44.131632 38768 ascend_affinity.cpp:381] [affinity] set success, numa=1, cpus=96-191
  [dp3] I1206 09:25:44.132614 38768 ascend_direct_transport.cpp:171] AscendDirectTransport: dispatcher=DefaultSliceDispatcher, agent_mode=0, roce_mode=0, local_devices=1
  [dp3] I1206 09:25:44.132640 38768 client_service.cpp:1051] Transfer engine auto discovery is disabled for protocol: ascend
  [dp3] W1206 09:25:44.132647 38768 transfer_engine_impl.cpp:572] Transport ascend already installed
  [dp3] I1206 09:25:44.133143 38768 transfer_task.cpp:1105] MC_STORE_MEMCPY not set, auto-detected: non-TCP transport available, memcpy disabled
  [dp3] I1206 09:25:44.133163 38768 real_client.cpp:1182] Successfully created client on port 12919 after 1 attempt(s)
  [dp3] I1206 09:25:44.133174 38768 real_client.cpp:1256] Local buffer size is 0, skip registering local memory
  [dp3] I1206 09:25:44.133342 54656 ascend_allocator.cpp:262] Ascend SoC: Ascend950DT_9582
  [dp3] I1206 09:25:44.289033 54656 ascend_allocator.cpp:592] aclrtMallocHost suc, addr: 0x10000a400000
  [dp3] I1206 09:25:44.289113 38768 real_client.cpp:1486] Mounting segment: 2147483648 bytes, 2147483648 of 2147483648
  [dp3] I1206 09:25:44.437803 38768 transfer_executor_base.cpp:704] TransferExecutor register mem addr:0x10000a400000, length:2147483648, mem type:host, local_only:0, engine index:0
  [dp3] I1206 09:25:44.730053 38769 transfer_executor_base.cpp:407] Success to initialize adxl engine:10.0.4.9:20677, pid:38769
  [dp3] I1206 09:25:44.730715 38769 ascend_affinity.cpp:381] [affinity] set success, numa=1, cpus=96-191
  [dp3] I1206 09:25:44.731725 38769 ascend_direct_transport.cpp:171] AscendDirectTransport: dispatcher=DefaultSliceDispatcher, agent_mode=0, roce_mode=0, local_devices=1
  [dp3] I1206 09:25:44.731750 38769 client_service.cpp:1051] Transfer engine auto discovery is disabled for protocol: ascend
  [dp3] W1206 09:25:44.731756 38769 transfer_engine_impl.cpp:572] Transport ascend already installed
  [dp3] I1206 09:25:44.732263 38769 transfer_task.cpp:1105] MC_STORE_MEMCPY not set, auto-detected: non-TCP transport available, memcpy disabled
  [dp3] I1206 09:25:44.732283 38769 real_client.cpp:1182] Successfully created client on port 12386 after 1 attempt(s)
  [dp3] I1206 09:25:44.732287 38769 real_client.cpp:1256] Local buffer size is 0, skip registering local memory
  [dp3] I1206 09:25:44.732434 55012 ascend_allocator.cpp:262] Ascend SoC: Ascend950DT_9582
  [dp3] I1206 09:25:45.665926 55012 ascend_allocator.cpp:592] aclrtMallocHost suc, addr: 0x100010800000
  [dp3] I1206 09:25:45.666018 38769 real_client.cpp:1486] Mounting segment: 2147483648 bytes, 2147483648 of 2147483648
  [dp3] I1206 09:25:45.733735 38768 transfer_executor_base.cpp:704] TransferExecutor register mem addr:0x402528c00000, length:37669810176, mem type:device, local_only:1, engine index:0
  [dp3] I1206 09:25:45.806571 38769 transfer_executor_base.cpp:704] TransferExecutor register mem addr:0x100010800000, length:2147483648, mem type:host, local_only:0, engine index:0
  [dp0] 
  [dp0] Capturing CUDA graphs (FULL):   0%|          | 0/41 [00:00<?, ?it/s]
  [dp0] Capturing CUDA graphs (FULL):   0%|          | 0/41 [00:06<?, ?it/s]
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223] WorkerProc hit an exception.
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223] Traceback (most recent call last):
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/executor/multiproc_executor.py", line 1211, in _execute_worker_rpc
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     output = func(*args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/worker.py", line 1124, in compile_or_warm_up_model
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     npugraph_memory_bytes = self.model_runner.capture_model()
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return func(*args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/model_runner.py", line 848, in capture_model
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return super().capture_model(profile_only=profile_only)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return func(*args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/model_runner.py", line 1171, in capture_model
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     self.cudagraph_manager.capture(
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/aclgraph_utils.py", line 226, in capture
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return super().capture(
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 847, in capture
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     super().capture(create_forward_fn, progress_bar_desc)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/patch/worker/patch_v2_static_kernel.py", line 39, in capture_with_static_kernels
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return capture(self, create_forward_fn, *args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return func(*args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 502, in capture
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     forward_fn(CUDAGraphMode.NONE)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 836, in forward_fn
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     model_output = model(**model_inputs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                    ^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1789, in _call_impl
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return forward_call(*args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/aclgraph_utils.py", line 273, in forward
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.original_model(*args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1884, in _call_impl
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return inner()
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1832, in inner
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     result = forward_call(*args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/vl_model.py", line 320, in forward
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.language_model(
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1789, in _call_impl
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return forward_call(*args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/model.py", line 2277, in forward
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.model(
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/decorators.py", line 551, in __call__
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.aot_compiled_fn(self, *args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_dynamo/aot_compile.py", line 244, in __call__
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.fn(*args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/model.py", line 1955, in forward
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     def forward(
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/caching.py", line 250, in __call__
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.optimized_call(*args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "<string>", line 5, in execution_fn
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/piecewise_backend.py", line 379, in __call__
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return range_entry.runnable(*args)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/aot_autograd.py", line 1277, in forward
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return compiled_fn(full_args)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/runtime_wrappers.py", line 1141, in runtime_wrapper
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     result = _codegen_runtime_wrapper(
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/subclass_codegen.py:codegen(runtime_wrapper_orchestration)", line 8, in _runtime_wrapper
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/utils.py", line 93, in g
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return f(*args)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/dynamo/npugraph_ex/npu_fx_compiler.py", line 607, in __call__
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     gm_result = self.run_kernel(*args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "<string>", line 1054, in kernel
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/dynamo/npugraph_ex/_acl_concrete_graph/acl_graph.py", line 1107, in __call__
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.fx_run_eagerly(*args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/dynamo/npugraph_ex/_acl_concrete_graph/acl_graph.py", line 1177, in fx_run_eagerly
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.fx_forward(*args, **kwargs)  # pylint: disable=not-callable
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "<string>", line 43, in forward
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_ops.py", line 875, in __call__
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._op(*args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/breakable_cudagraph.py", line 111, in wrapper
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return fn(*args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 82, in dsa_v41_forward
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     attn.v41_impl.forward(attn, None, hidden_states, output)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 855, in forward
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     attention_output = self._forward_attention(attn, q, metadata, compressed_indices)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 737, in _forward_attention
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return backend.qsmla(
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py", line 272, in qsmla
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     output, _ = ops.mixed_quant_sparse_flash_mla(
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_ops.py", line 875, in __call__
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._op(*args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/ops/packaged_attention.py", line 595, in _mixed_quant_sparse_flash_mla_impl
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     dsl_attention(
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/ops/mixed_quant_sparse_flash_mla.py", line 3503, in mixed_quant_sparse_flash_mla
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     _validate_inputs(
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/ops/mixed_quant_sparse_flash_mla.py", line 2949, in _validate_inputs
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     raise ValueError(
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223] ValueError: N1 must be 64 (the only supported query-head count), got 32
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223] Traceback (most recent call last):
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/executor/multiproc_executor.py", line 1211, in _execute_worker_rpc
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     output = func(*args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/worker.py", line 1124, in compile_or_warm_up_model
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     npugraph_memory_bytes = self.model_runner.capture_model()
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return func(*args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/model_runner.py", line 848, in capture_model
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return super().capture_model(profile_only=profile_only)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return func(*args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/model_runner.py", line 1171, in capture_model
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     self.cudagraph_manager.capture(
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/aclgraph_utils.py", line 226, in capture
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return super().capture(
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 847, in capture
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     super().capture(create_forward_fn, progress_bar_desc)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/patch/worker/patch_v2_static_kernel.py", line 39, in capture_with_static_kernels
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return capture(self, create_forward_fn, *args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return func(*args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 502, in capture
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     forward_fn(CUDAGraphMode.NONE)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 836, in forward_fn
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     model_output = model(**model_inputs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                    ^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1789, in _call_impl
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return forward_call(*args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/aclgraph_utils.py", line 273, in forward
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.original_model(*args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1884, in _call_impl
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return inner()
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1832, in inner
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     result = forward_call(*args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/vl_model.py", line 320, in forward
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.language_model(
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1789, in _call_impl
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return forward_call(*args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/model.py", line 2277, in forward
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.model(
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/decorators.py", line 551, in __call__
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.aot_compiled_fn(self, *args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_dynamo/aot_compile.py", line 244, in __call__
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.fn(*args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/model.py", line 1955, in forward
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     def forward(
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/caching.py", line 250, in __call__
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.optimized_call(*args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "<string>", line 5, in execution_fn
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/piecewise_backend.py", line 379, in __call__
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return range_entry.runnable(*args)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/aot_autograd.py", line 1277, in forward
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return compiled_fn(full_args)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/runtime_wrappers.py", line 1141, in runtime_wrapper
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     result = _codegen_runtime_wrapper(
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/subclass_codegen.py:codegen(runtime_wrapper_orchestration)", line 8, in _runtime_wrapper
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/utils.py", line 93, in g
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return f(*args)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/dynamo/npugraph_ex/npu_fx_compiler.py", line 607, in __call__
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     gm_result = self.run_kernel(*args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "<string>", line 1054, in kernel
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/dynamo/npugraph_ex/_acl_concrete_graph/acl_graph.py", line 1107, in __call__
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.fx_run_eagerly(*args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/dynamo/npugraph_ex/_acl_concrete_graph/acl_graph.py", line 1177, in fx_run_eagerly
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.fx_forward(*args, **kwargs)  # pylint: disable=not-callable
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "<string>", line 43, in forward
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_ops.py", line 875, in __call__
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._op(*args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/breakable_cudagraph.py", line 111, in wrapper
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return fn(*args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 82, in dsa_v41_forward
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     attn.v41_impl.forward(attn, None, hidden_states, output)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 855, in forward
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     attention_output = self._forward_attention(attn, q, metadata, compressed_indices)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 737, in _forward_attention
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return backend.qsmla(
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py", line 272, in qsmla
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     output, _ = ops.mixed_quant_sparse_flash_mla(
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_ops.py", line 875, in __call__
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._op(*args, **kwargs)
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/ops/packaged_attention.py", line 595, in _mixed_quant_sparse_flash_mla_impl
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     dsl_attention(
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/ops/mixed_quant_sparse_flash_mla.py", line 3503, in mixed_quant_sparse_flash_mla
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     _validate_inputs(
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/ops/mixed_quant_sparse_flash_mla.py", line 2949, in _validate_inputs
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     raise ValueError(
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223] ValueError: N1 must be 64 (the only supported query-head count), got 32
  [dp0] (Worker_DP0_TP1_EP1 pid=38767) ERROR 12-06 09:25:52 [multiproc_executor.py:1223] 
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223] WorkerProc hit an exception.
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223] Traceback (most recent call last):
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/executor/multiproc_executor.py", line 1211, in _execute_worker_rpc
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     output = func(*args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/worker.py", line 1124, in compile_or_warm_up_model
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     npugraph_memory_bytes = self.model_runner.capture_model()
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return func(*args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/model_runner.py", line 848, in capture_model
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return super().capture_model(profile_only=profile_only)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return func(*args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/model_runner.py", line 1171, in capture_model
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     self.cudagraph_manager.capture(
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/aclgraph_utils.py", line 226, in capture
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return super().capture(
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 847, in capture
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     super().capture(create_forward_fn, progress_bar_desc)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/patch/worker/patch_v2_static_kernel.py", line 39, in capture_with_static_kernels
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return capture(self, create_forward_fn, *args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return func(*args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 502, in capture
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     forward_fn(CUDAGraphMode.NONE)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 836, in forward_fn
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     model_output = model(**model_inputs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                    ^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1789, in _call_impl
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return forward_call(*args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/aclgraph_utils.py", line 273, in forward
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.original_model(*args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1884, in _call_impl
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return inner()
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1832, in inner
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     result = forward_call(*args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/vl_model.py", line 320, in forward
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.language_model(
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1789, in _call_impl
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return forward_call(*args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/model.py", line 2277, in forward
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.model(
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/decorators.py", line 551, in __call__
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.aot_compiled_fn(self, *args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_dynamo/aot_compile.py", line 244, in __call__
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.fn(*args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/model.py", line 1955, in forward
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     def forward(
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/caching.py", line 250, in __call__
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.optimized_call(*args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "<string>", line 5, in execution_fn
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/piecewise_backend.py", line 379, in __call__
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return range_entry.runnable(*args)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/aot_autograd.py", line 1277, in forward
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return compiled_fn(full_args)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/runtime_wrappers.py", line 1141, in runtime_wrapper
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     result = _codegen_runtime_wrapper(
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/subclass_codegen.py:codegen(runtime_wrapper_orchestration)", line 8, in _runtime_wrapper
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/utils.py", line 93, in g
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return f(*args)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/dynamo/npugraph_ex/npu_fx_compiler.py", line 607, in __call__
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     gm_result = self.run_kernel(*args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "<string>", line 1054, in kernel
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/dynamo/npugraph_ex/_acl_concrete_graph/acl_graph.py", line 1107, in __call__
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.fx_run_eagerly(*args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/dynamo/npugraph_ex/_acl_concrete_graph/acl_graph.py", line 1177, in fx_run_eagerly
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.fx_forward(*args, **kwargs)  # pylint: disable=not-callable
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "<string>", line 43, in forward
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_ops.py", line 875, in __call__
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._op(*args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/breakable_cudagraph.py", line 111, in wrapper
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return fn(*args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 82, in dsa_v41_forward
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     attn.v41_impl.forward(attn, None, hidden_states, output)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 855, in forward
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     attention_output = self._forward_attention(attn, q, metadata, compressed_indices)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 737, in _forward_attention
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return backend.qsmla(
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py", line 272, in qsmla
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     output, _ = ops.mixed_quant_sparse_flash_mla(
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_ops.py", line 875, in __call__
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._op(*args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/ops/packaged_attention.py", line 595, in _mixed_quant_sparse_flash_mla_impl
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     dsl_attention(
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/ops/mixed_quant_sparse_flash_mla.py", line 3503, in mixed_quant_sparse_flash_mla
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     _validate_inputs(
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/ops/mixed_quant_sparse_flash_mla.py", line 2949, in _validate_inputs
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     raise ValueError(
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223] ValueError: N1 must be 64 (the only supported query-head count), got 32
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223] Traceback (most recent call last):
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/executor/multiproc_executor.py", line 1211, in _execute_worker_rpc
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     output = func(*args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/worker.py", line 1124, in compile_or_warm_up_model
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     npugraph_memory_bytes = self.model_runner.capture_model()
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return func(*args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/model_runner.py", line 848, in capture_model
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return super().capture_model(profile_only=profile_only)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return func(*args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/model_runner.py", line 1171, in capture_model
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     self.cudagraph_manager.capture(
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/aclgraph_utils.py", line 226, in capture
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return super().capture(
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 847, in capture
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     super().capture(create_forward_fn, progress_bar_desc)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/patch/worker/patch_v2_static_kernel.py", line 39, in capture_with_static_kernels
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return capture(self, create_forward_fn, *args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return func(*args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 502, in capture
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     forward_fn(CUDAGraphMode.NONE)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 836, in forward_fn
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     model_output = model(**model_inputs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                    ^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1789, in _call_impl
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return forward_call(*args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/aclgraph_utils.py", line 273, in forward
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.original_model(*args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1884, in _call_impl
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return inner()
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1832, in inner
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     result = forward_call(*args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/vl_model.py", line 320, in forward
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.language_model(
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1789, in _call_impl
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return forward_call(*args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/model.py", line 2277, in forward
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.model(
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/decorators.py", line 551, in __call__
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.aot_compiled_fn(self, *args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_dynamo/aot_compile.py", line 244, in __call__
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.fn(*args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/model.py", line 1955, in forward
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     def forward(
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/caching.py", line 250, in __call__
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.optimized_call(*args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "<string>", line 5, in execution_fn
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/piecewise_backend.py", line 379, in __call__
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return range_entry.runnable(*args)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/aot_autograd.py", line 1277, in forward
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return compiled_fn(full_args)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/runtime_wrappers.py", line 1141, in runtime_wrapper
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     result = _codegen_runtime_wrapper(
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/subclass_codegen.py:codegen(runtime_wrapper_orchestration)", line 8, in _runtime_wrapper
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/utils.py", line 93, in g
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return f(*args)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/dynamo/npugraph_ex/npu_fx_compiler.py", line 607, in __call__
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     gm_result = self.run_kernel(*args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "<string>", line 1054, in kernel
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/dynamo/npugraph_ex/_acl_concrete_graph/acl_graph.py", line 1107, in __call__
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.fx_run_eagerly(*args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/dynamo/npugraph_ex/_acl_concrete_graph/acl_graph.py", line 1177, in fx_run_eagerly
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.fx_forward(*args, **kwargs)  # pylint: disable=not-callable
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "<string>", line 43, in forward
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_ops.py", line 875, in __call__
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._op(*args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/breakable_cudagraph.py", line 111, in wrapper
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return fn(*args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 82, in dsa_v41_forward
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     attn.v41_impl.forward(attn, None, hidden_states, output)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 855, in forward
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     attention_output = self._forward_attention(attn, q, metadata, compressed_indices)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 737, in _forward_attention
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return backend.qsmla(
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py", line 272, in qsmla
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     output, _ = ops.mixed_quant_sparse_flash_mla(
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_ops.py", line 875, in __call__
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._op(*args, **kwargs)
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/ops/packaged_attention.py", line 595, in _mixed_quant_sparse_flash_mla_impl
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     dsl_attention(
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/ops/mixed_quant_sparse_flash_mla.py", line 3503, in mixed_quant_sparse_flash_mla
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     _validate_inputs(
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/ops/mixed_quant_sparse_flash_mla.py", line 2949, in _validate_inputs
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     raise ValueError(
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223] ValueError: N1 must be 64 (the only supported query-head count), got 32
  [dp0] (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223] 
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757] EngineCore failed to start.
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757] Traceback (most recent call last):
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/engine/core.py", line 1722, in run_engine_core
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]     engine_core = DPEngineCoreProc(*args, **kwargs)
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/engine/core.py", line 2598, in __init__
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]     super().__init__(
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/tracing/otel.py", line 175, in sync_wrapper
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]     return func(*args, **kwargs)
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]            ^^^^^^^^^^^^^^^^^^^^^
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/engine/core.py", line 1399, in __init__
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]     super().__init__(
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/engine/core.py", line 177, in __init__
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]     kv_cache_config = self._initialize_kv_caches(vllm_config)
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]                       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/tracing/otel.py", line 175, in sync_wrapper
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]     return func(*args, **kwargs)
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]            ^^^^^^^^^^^^^^^^^^^^^
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/engine/core.py", line 407, in _initialize_kv_caches
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]     compilation_times = self.model_executor.compile_or_warm_up_model()
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]                         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/executor/abstract.py", line 136, in compile_or_warm_up_model
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]     compilation_times: list[CompilationTimes] = self.collective_rpc(
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]                                                 ^^^^^^^^^^^^^^^^^^^^
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/executor/multiproc_executor.py", line 590, in collective_rpc
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]     return future if non_block else future.result()
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]                                     ^^^^^^^^^^^^^^^
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/executor/multiproc_executor.py", line 121, in result
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]     return super().result()
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]            ^^^^^^^^^^^^^^^^
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/concurrent/futures/_base.py", line 449, in result
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]     return self.__get_result()
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]            ^^^^^^^^^^^^^^^^^^^
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/concurrent/futures/_base.py", line 401, in __get_result
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]     raise self._exception
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/executor/multiproc_executor.py", line 141, in _wait_for_response
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]     response = self.aggregate(self.get_response())
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]                               ^^^^^^^^^^^^^^^^^^^
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/executor/multiproc_executor.py", line 549, in get_response
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]     raise RuntimeError(
  [dp0] (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757] RuntimeError: Worker failed with error 'N1 must be 64 (the only supported query-head count), got 32', please check the stack trace above for the root cause
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223] WorkerProc hit an exception.
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223] Traceback (most recent call last):
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/executor/multiproc_executor.py", line 1211, in _execute_worker_rpc
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     output = func(*args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/worker.py", line 1124, in compile_or_warm_up_model
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     npugraph_memory_bytes = self.model_runner.capture_model()
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return func(*args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/model_runner.py", line 848, in capture_model
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return super().capture_model(profile_only=profile_only)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return func(*args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/model_runner.py", line 1171, in capture_model
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     self.cudagraph_manager.capture(
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/aclgraph_utils.py", line 226, in capture
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return super().capture(
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 847, in capture
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     super().capture(create_forward_fn, progress_bar_desc)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/patch/worker/patch_v2_static_kernel.py", line 39, in capture_with_static_kernels
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return capture(self, create_forward_fn, *args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return func(*args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 502, in capture
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     forward_fn(CUDAGraphMode.NONE)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 836, in forward_fn
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     model_output = model(**model_inputs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                    ^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1789, in _call_impl
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return forward_call(*args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/aclgraph_utils.py", line 273, in forward
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.original_model(*args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1884, in _call_impl
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return inner()
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1832, in inner
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     result = forward_call(*args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/vl_model.py", line 320, in forward
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.language_model(
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1789, in _call_impl
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return forward_call(*args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/model.py", line 2277, in forward
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.model(
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/decorators.py", line 551, in __call__
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.aot_compiled_fn(self, *args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_dynamo/aot_compile.py", line 244, in __call__
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.fn(*args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/model.py", line 1955, in forward
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     def forward(
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/caching.py", line 250, in __call__
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.optimized_call(*args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "<string>", line 5, in execution_fn
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/piecewise_backend.py", line 379, in __call__
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return range_entry.runnable(*args)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/aot_autograd.py", line 1277, in forward
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return compiled_fn(full_args)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/runtime_wrappers.py", line 1141, in runtime_wrapper
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     result = _codegen_runtime_wrapper(
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/subclass_codegen.py:codegen(runtime_wrapper_orchestration)", line 8, in _runtime_wrapper
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/utils.py", line 93, in g
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return f(*args)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/dynamo/npugraph_ex/npu_fx_compiler.py", line 607, in __call__
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     gm_result = self.run_kernel(*args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "<string>", line 1054, in kernel
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/dynamo/npugraph_ex/_acl_concrete_graph/acl_graph.py", line 1107, in __call__
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.fx_run_eagerly(*args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/dynamo/npugraph_ex/_acl_concrete_graph/acl_graph.py", line 1177, in fx_run_eagerly
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.fx_forward(*args, **kwargs)  # pylint: disable=not-callable
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "<string>", line 43, in forward
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_ops.py", line 875, in __call__
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._op(*args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/breakable_cudagraph.py", line 111, in wrapper
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return fn(*args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 82, in dsa_v41_forward
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     attn.v41_impl.forward(attn, None, hidden_states, output)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 855, in forward
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     attention_output = self._forward_attention(attn, q, metadata, compressed_indices)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 737, in _forward_attention
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return backend.qsmla(
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py", line 272, in qsmla
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     output, _ = ops.mixed_quant_sparse_flash_mla(
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_ops.py", line 875, in __call__
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._op(*args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/ops/packaged_attention.py", line 595, in _mixed_quant_sparse_flash_mla_impl
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     dsl_attention(
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/ops/mixed_quant_sparse_flash_mla.py", line 3503, in mixed_quant_sparse_flash_mla
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     _validate_inputs(
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/ops/mixed_quant_sparse_flash_mla.py", line 2949, in _validate_inputs
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     raise ValueError(
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223] ValueError: N1 must be 64 (the only supported query-head count), got 32
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223] Traceback (most recent call last):
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/executor/multiproc_executor.py", line 1211, in _execute_worker_rpc
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     output = func(*args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/worker.py", line 1124, in compile_or_warm_up_model
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     npugraph_memory_bytes = self.model_runner.capture_model()
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return func(*args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/model_runner.py", line 848, in capture_model
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return super().capture_model(profile_only=profile_only)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return func(*args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/model_runner.py", line 1171, in capture_model
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     self.cudagraph_manager.capture(
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/aclgraph_utils.py", line 226, in capture
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return super().capture(
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 847, in capture
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     super().capture(create_forward_fn, progress_bar_desc)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/patch/worker/patch_v2_static_kernel.py", line 39, in capture_with_static_kernels
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return capture(self, create_forward_fn, *args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return func(*args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 502, in capture
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     forward_fn(CUDAGraphMode.NONE)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 836, in forward_fn
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     model_output = model(**model_inputs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                    ^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1789, in _call_impl
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return forward_call(*args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/aclgraph_utils.py", line 273, in forward
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.original_model(*args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1884, in _call_impl
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return inner()
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1832, in inner
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     result = forward_call(*args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/vl_model.py", line 320, in forward
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.language_model(
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1789, in _call_impl
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return forward_call(*args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/model.py", line 2277, in forward
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.model(
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/decorators.py", line 551, in __call__
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.aot_compiled_fn(self, *args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_dynamo/aot_compile.py", line 244, in __call__
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.fn(*args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/model.py", line 1955, in forward
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     def forward(
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/caching.py", line 250, in __call__
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.optimized_call(*args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "<string>", line 5, in execution_fn
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/piecewise_backend.py", line 379, in __call__
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return range_entry.runnable(*args)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/aot_autograd.py", line 1277, in forward
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return compiled_fn(full_args)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/runtime_wrappers.py", line 1141, in runtime_wrapper
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     result = _codegen_runtime_wrapper(
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/subclass_codegen.py:codegen(runtime_wrapper_orchestration)", line 8, in _runtime_wrapper
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/utils.py", line 93, in g
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return f(*args)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/dynamo/npugraph_ex/npu_fx_compiler.py", line 607, in __call__
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     gm_result = self.run_kernel(*args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "<string>", line 1054, in kernel
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/dynamo/npugraph_ex/_acl_concrete_graph/acl_graph.py", line 1107, in __call__
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.fx_run_eagerly(*args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/dynamo/npugraph_ex/_acl_concrete_graph/acl_graph.py", line 1177, in fx_run_eagerly
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.fx_forward(*args, **kwargs)  # pylint: disable=not-callable
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "<string>", line 43, in forward
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_ops.py", line 875, in __call__
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._op(*args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/breakable_cudagraph.py", line 111, in wrapper
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return fn(*args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 82, in dsa_v41_forward
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     attn.v41_impl.forward(attn, None, hidden_states, output)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 855, in forward
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     attention_output = self._forward_attention(attn, q, metadata, compressed_indices)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 737, in _forward_attention
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return backend.qsmla(
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py", line 272, in qsmla
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     output, _ = ops.mixed_quant_sparse_flash_mla(
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_ops.py", line 875, in __call__
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._op(*args, **kwargs)
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/ops/packaged_attention.py", line 595, in _mixed_quant_sparse_flash_mla_impl
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     dsl_attention(
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/ops/mixed_quant_sparse_flash_mla.py", line 3503, in mixed_quant_sparse_flash_mla
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     _validate_inputs(
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/ops/mixed_quant_sparse_flash_mla.py", line 2949, in _validate_inputs
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     raise ValueError(
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223] ValueError: N1 must be 64 (the only supported query-head count), got 32
  [dp2] (Worker_DP2_TP0_EP4 pid=38779) ERROR 12-06 09:25:52 [multiproc_executor.py:1223] 
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757] EngineCore failed to start.
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757] Traceback (most recent call last):
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/engine/core.py", line 1722, in run_engine_core
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757]     engine_core = DPEngineCoreProc(*args, **kwargs)
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757]                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/engine/core.py", line 2598, in __init__
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757]     super().__init__(
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/tracing/otel.py", line 175, in sync_wrapper
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757]     return func(*args, **kwargs)
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757]            ^^^^^^^^^^^^^^^^^^^^^
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/engine/core.py", line 1399, in __init__
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757]     super().__init__(
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/engine/core.py", line 177, in __init__
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757]     kv_cache_config = self._initialize_kv_caches(vllm_config)
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757]                       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/tracing/otel.py", line 175, in sync_wrapper
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757]     return func(*args, **kwargs)
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757]            ^^^^^^^^^^^^^^^^^^^^^
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/engine/core.py", line 407, in _initialize_kv_caches
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757]     compilation_times = self.model_executor.compile_or_warm_up_model()
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757]                         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/executor/abstract.py", line 136, in compile_or_warm_up_model
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757]     compilation_times: list[CompilationTimes] = self.collective_rpc(
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757]                                                 ^^^^^^^^^^^^^^^^^^^^
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/executor/multiproc_executor.py", line 590, in collective_rpc
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757]     return future if non_block else future.result()
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757]                                     ^^^^^^^^^^^^^^^
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/executor/multiproc_executor.py", line 121, in result
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757]     return super().result()
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757]            ^^^^^^^^^^^^^^^^
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/concurrent/futures/_base.py", line 449, in result
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757]     return self.__get_result()
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757]            ^^^^^^^^^^^^^^^^^^^
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/concurrent/futures/_base.py", line 401, in __get_result
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757]     raise self._exception
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/executor/multiproc_executor.py", line 141, in _wait_for_response
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757]     response = self.aggregate(self.get_response())
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757]                               ^^^^^^^^^^^^^^^^^^^
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/executor/multiproc_executor.py", line 549, in get_response
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757]     raise RuntimeError(
  [dp2] (EngineCore_DP2 pid=38080) ERROR 12-06 09:25:52 [core.py:1757] RuntimeError: Worker failed with error 'N1 must be 64 (the only supported query-head count), got 32', please check the stack trace above for the root cause
  [dp3] I1206 09:25:47.074679 38769 transfer_executor_base.cpp:704] TransferExecutor register mem addr:0x402528c00000, length:37669810176, mem type:device, local_only:1, engine index:0
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223] WorkerProc hit an exception.
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223] Traceback (most recent call last):
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/executor/multiproc_executor.py", line 1211, in _execute_worker_rpc
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     output = func(*args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/worker.py", line 1124, in compile_or_warm_up_model
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     npugraph_memory_bytes = self.model_runner.capture_model()
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return func(*args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/model_runner.py", line 848, in capture_model
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return super().capture_model(profile_only=profile_only)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return func(*args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/model_runner.py", line 1171, in capture_model
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     self.cudagraph_manager.capture(
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/aclgraph_utils.py", line 226, in capture
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return super().capture(
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 847, in capture
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     super().capture(create_forward_fn, progress_bar_desc)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/patch/worker/patch_v2_static_kernel.py", line 39, in capture_with_static_kernels
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return capture(self, create_forward_fn, *args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return func(*args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 502, in capture
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     forward_fn(CUDAGraphMode.NONE)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 836, in forward_fn
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     model_output = model(**model_inputs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                    ^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1789, in _call_impl
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return forward_call(*args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/aclgraph_utils.py", line 273, in forward
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.original_model(*args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1884, in _call_impl
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return inner()
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1832, in inner
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     result = forward_call(*args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/vl_model.py", line 320, in forward
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.language_model(
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1789, in _call_impl
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return forward_call(*args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/model.py", line 2277, in forward
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.model(
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/decorators.py", line 551, in __call__
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.aot_compiled_fn(self, *args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_dynamo/aot_compile.py", line 244, in __call__
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.fn(*args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/model.py", line 1955, in forward
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     def forward(
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/caching.py", line 250, in __call__
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.optimized_call(*args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "<string>", line 5, in execution_fn
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/piecewise_backend.py", line 379, in __call__
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return range_entry.runnable(*args)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/aot_autograd.py", line 1277, in forward
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return compiled_fn(full_args)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/runtime_wrappers.py", line 1141, in runtime_wrapper
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     result = _codegen_runtime_wrapper(
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/subclass_codegen.py:codegen(runtime_wrapper_orchestration)", line 8, in _runtime_wrapper
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/utils.py", line 93, in g
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return f(*args)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/dynamo/npugraph_ex/npu_fx_compiler.py", line 607, in __call__
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     gm_result = self.run_kernel(*args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "<string>", line 1054, in kernel
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/dynamo/npugraph_ex/_acl_concrete_graph/acl_graph.py", line 1107, in __call__
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.fx_run_eagerly(*args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/dynamo/npugraph_ex/_acl_concrete_graph/acl_graph.py", line 1177, in fx_run_eagerly
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.fx_forward(*args, **kwargs)  # pylint: disable=not-callable
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "<string>", line 43, in forward
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_ops.py", line 875, in __call__
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._op(*args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/breakable_cudagraph.py", line 111, in wrapper
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return fn(*args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 82, in dsa_v41_forward
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     attn.v41_impl.forward(attn, None, hidden_states, output)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 855, in forward
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     attention_output = self._forward_attention(attn, q, metadata, compressed_indices)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 737, in _forward_attention
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return backend.qsmla(
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py", line 272, in qsmla
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     output, _ = ops.mixed_quant_sparse_flash_mla(
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_ops.py", line 875, in __call__
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._op(*args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/ops/packaged_attention.py", line 595, in _mixed_quant_sparse_flash_mla_impl
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     dsl_attention(
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/ops/mixed_quant_sparse_flash_mla.py", line 3503, in mixed_quant_sparse_flash_mla
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     _validate_inputs(
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/ops/mixed_quant_sparse_flash_mla.py", line 2949, in _validate_inputs
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     raise ValueError(
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223] ValueError: N1 must be 64 (the only supported query-head count), got 32
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223] Traceback (most recent call last):
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/executor/multiproc_executor.py", line 1211, in _execute_worker_rpc
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     output = func(*args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/worker.py", line 1124, in compile_or_warm_up_model
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     npugraph_memory_bytes = self.model_runner.capture_model()
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return func(*args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/model_runner.py", line 848, in capture_model
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return super().capture_model(profile_only=profile_only)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return func(*args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/model_runner.py", line 1171, in capture_model
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     self.cudagraph_manager.capture(
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/aclgraph_utils.py", line 226, in capture
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return super().capture(
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 847, in capture
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     super().capture(create_forward_fn, progress_bar_desc)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/patch/worker/patch_v2_static_kernel.py", line 39, in capture_with_static_kernels
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return capture(self, create_forward_fn, *args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return func(*args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 502, in capture
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     forward_fn(CUDAGraphMode.NONE)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 836, in forward_fn
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     model_output = model(**model_inputs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                    ^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1789, in _call_impl
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return forward_call(*args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/aclgraph_utils.py", line 273, in forward
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.original_model(*args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1884, in _call_impl
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return inner()
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1832, in inner
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     result = forward_call(*args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/vl_model.py", line 320, in forward
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.language_model(
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1789, in _call_impl
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return forward_call(*args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/model.py", line 2277, in forward
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.model(
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/decorators.py", line 551, in __call__
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.aot_compiled_fn(self, *args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_dynamo/aot_compile.py", line 244, in __call__
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.fn(*args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/model.py", line 1955, in forward
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     def forward(
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/caching.py", line 250, in __call__
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.optimized_call(*args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "<string>", line 5, in execution_fn
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/piecewise_backend.py", line 379, in __call__
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return range_entry.runnable(*args)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/aot_autograd.py", line 1277, in forward
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return compiled_fn(full_args)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/runtime_wrappers.py", line 1141, in runtime_wrapper
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     result = _codegen_runtime_wrapper(
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/subclass_codegen.py:codegen(runtime_wrapper_orchestration)", line 8, in _runtime_wrapper
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/utils.py", line 93, in g
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return f(*args)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/dynamo/npugraph_ex/npu_fx_compiler.py", line 607, in __call__
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     gm_result = self.run_kernel(*args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "<string>", line 1054, in kernel
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/dynamo/npugraph_ex/_acl_concrete_graph/acl_graph.py", line 1107, in __call__
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.fx_run_eagerly(*args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/dynamo/npugraph_ex/_acl_concrete_graph/acl_graph.py", line 1177, in fx_run_eagerly
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.fx_forward(*args, **kwargs)  # pylint: disable=not-callable
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "<string>", line 43, in forward
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_ops.py", line 875, in __call__
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._op(*args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/breakable_cudagraph.py", line 111, in wrapper
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return fn(*args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 82, in dsa_v41_forward
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     attn.v41_impl.forward(attn, None, hidden_states, output)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 855, in forward
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     attention_output = self._forward_attention(attn, q, metadata, compressed_indices)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 737, in _forward_attention
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return backend.qsmla(
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py", line 272, in qsmla
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     output, _ = ops.mixed_quant_sparse_flash_mla(
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_ops.py", line 875, in __call__
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._op(*args, **kwargs)
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/ops/packaged_attention.py", line 595, in _mixed_quant_sparse_flash_mla_impl
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     dsl_attention(
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/ops/mixed_quant_sparse_flash_mla.py", line 3503, in mixed_quant_sparse_flash_mla
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     _validate_inputs(
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/ops/mixed_quant_sparse_flash_mla.py", line 2949, in _validate_inputs
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     raise ValueError(
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223] ValueError: N1 must be 64 (the only supported query-head count), got 32
  [dp3] (Worker_DP3_TP1_EP7 pid=38768) ERROR 12-06 09:25:52 [multiproc_executor.py:1223] 
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223] WorkerProc hit an exception.
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223] Traceback (most recent call last):
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/executor/multiproc_executor.py", line 1211, in _execute_worker_rpc
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     output = func(*args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/worker.py", line 1124, in compile_or_warm_up_model
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     npugraph_memory_bytes = self.model_runner.capture_model()
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return func(*args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/model_runner.py", line 848, in capture_model
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return super().capture_model(profile_only=profile_only)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return func(*args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/model_runner.py", line 1171, in capture_model
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     self.cudagraph_manager.capture(
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/aclgraph_utils.py", line 226, in capture
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return super().capture(
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 847, in capture
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     super().capture(create_forward_fn, progress_bar_desc)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/patch/worker/patch_v2_static_kernel.py", line 39, in capture_with_static_kernels
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return capture(self, create_forward_fn, *args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return func(*args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 502, in capture
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     forward_fn(CUDAGraphMode.NONE)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 836, in forward_fn
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     model_output = model(**model_inputs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                    ^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1789, in _call_impl
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return forward_call(*args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/aclgraph_utils.py", line 273, in forward
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.original_model(*args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1884, in _call_impl
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return inner()
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1832, in inner
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     result = forward_call(*args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/vl_model.py", line 320, in forward
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.language_model(
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1789, in _call_impl
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return forward_call(*args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/model.py", line 2277, in forward
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.model(
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/decorators.py", line 551, in __call__
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.aot_compiled_fn(self, *args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_dynamo/aot_compile.py", line 244, in __call__
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.fn(*args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/model.py", line 1955, in forward
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     def forward(
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/caching.py", line 250, in __call__
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.optimized_call(*args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "<string>", line 5, in execution_fn
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/piecewise_backend.py", line 379, in __call__
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return range_entry.runnable(*args)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/aot_autograd.py", line 1277, in forward
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return compiled_fn(full_args)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/runtime_wrappers.py", line 1141, in runtime_wrapper
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     result = _codegen_runtime_wrapper(
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/subclass_codegen.py:codegen(runtime_wrapper_orchestration)", line 8, in _runtime_wrapper
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/utils.py", line 93, in g
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return f(*args)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/dynamo/npugraph_ex/npu_fx_compiler.py", line 607, in __call__
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     gm_result = self.run_kernel(*args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "<string>", line 1054, in kernel
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/dynamo/npugraph_ex/_acl_concrete_graph/acl_graph.py", line 1107, in __call__
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.fx_run_eagerly(*args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/dynamo/npugraph_ex/_acl_concrete_graph/acl_graph.py", line 1177, in fx_run_eagerly
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.fx_forward(*args, **kwargs)  # pylint: disable=not-callable
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "<string>", line 43, in forward
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_ops.py", line 875, in __call__
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._op(*args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/breakable_cudagraph.py", line 111, in wrapper
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return fn(*args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 82, in dsa_v41_forward
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     attn.v41_impl.forward(attn, None, hidden_states, output)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 855, in forward
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     attention_output = self._forward_attention(attn, q, metadata, compressed_indices)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 737, in _forward_attention
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return backend.qsmla(
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py", line 272, in qsmla
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     output, _ = ops.mixed_quant_sparse_flash_mla(
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_ops.py", line 875, in __call__
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._op(*args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/ops/packaged_attention.py", line 595, in _mixed_quant_sparse_flash_mla_impl
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     dsl_attention(
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/ops/mixed_quant_sparse_flash_mla.py", line 3503, in mixed_quant_sparse_flash_mla
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     _validate_inputs(
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/ops/mixed_quant_sparse_flash_mla.py", line 2949, in _validate_inputs
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     raise ValueError(
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223] ValueError: N1 must be 64 (the only supported query-head count), got 32
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223] Traceback (most recent call last):
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/executor/multiproc_executor.py", line 1211, in _execute_worker_rpc
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     output = func(*args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/worker.py", line 1124, in compile_or_warm_up_model
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     npugraph_memory_bytes = self.model_runner.capture_model()
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return func(*args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/model_runner.py", line 848, in capture_model
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return super().capture_model(profile_only=profile_only)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return func(*args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/model_runner.py", line 1171, in capture_model
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     self.cudagraph_manager.capture(
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/aclgraph_utils.py", line 226, in capture
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return super().capture(
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 847, in capture
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     super().capture(create_forward_fn, progress_bar_desc)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/patch/worker/patch_v2_static_kernel.py", line 39, in capture_with_static_kernels
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return capture(self, create_forward_fn, *args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return func(*args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 502, in capture
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     forward_fn(CUDAGraphMode.NONE)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 836, in forward_fn
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     model_output = model(**model_inputs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                    ^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1789, in _call_impl
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return forward_call(*args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/aclgraph_utils.py", line 273, in forward
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.original_model(*args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1884, in _call_impl
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return inner()
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1832, in inner
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     result = forward_call(*args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/vl_model.py", line 320, in forward
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.language_model(
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1789, in _call_impl
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return forward_call(*args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/model.py", line 2277, in forward
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.model(
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/decorators.py", line 551, in __call__
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.aot_compiled_fn(self, *args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_dynamo/aot_compile.py", line 244, in __call__
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.fn(*args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/model.py", line 1955, in forward
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     def forward(
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/caching.py", line 250, in __call__
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.optimized_call(*args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "<string>", line 5, in execution_fn
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/piecewise_backend.py", line 379, in __call__
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return range_entry.runnable(*args)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/aot_autograd.py", line 1277, in forward
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return compiled_fn(full_args)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/runtime_wrappers.py", line 1141, in runtime_wrapper
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     result = _codegen_runtime_wrapper(
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/subclass_codegen.py:codegen(runtime_wrapper_orchestration)", line 8, in _runtime_wrapper
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/utils.py", line 93, in g
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return f(*args)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/dynamo/npugraph_ex/npu_fx_compiler.py", line 607, in __call__
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     gm_result = self.run_kernel(*args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "<string>", line 1054, in kernel
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/dynamo/npugraph_ex/_acl_concrete_graph/acl_graph.py", line 1107, in __call__
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.fx_run_eagerly(*args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/dynamo/npugraph_ex/_acl_concrete_graph/acl_graph.py", line 1177, in fx_run_eagerly
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.fx_forward(*args, **kwargs)  # pylint: disable=not-callable
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "<string>", line 43, in forward
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_ops.py", line 875, in __call__
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._op(*args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/breakable_cudagraph.py", line 111, in wrapper
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return fn(*args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 82, in dsa_v41_forward
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     attn.v41_impl.forward(attn, None, hidden_states, output)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 855, in forward
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     attention_output = self._forward_attention(attn, q, metadata, compressed_indices)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 737, in _forward_attention
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return backend.qsmla(
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py", line 272, in qsmla
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     output, _ = ops.mixed_quant_sparse_flash_mla(
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_ops.py", line 875, in __call__
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._op(*args, **kwargs)
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/ops/packaged_attention.py", line 595, in _mixed_quant_sparse_flash_mla_impl
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     dsl_attention(
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/ops/mixed_quant_sparse_flash_mla.py", line 3503, in mixed_quant_sparse_flash_mla
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     _validate_inputs(
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/ops/mixed_quant_sparse_flash_mla.py", line 2949, in _validate_inputs
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     raise ValueError(
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223] ValueError: N1 must be 64 (the only supported query-head count), got 32
  [dp3] (Worker_DP3_TP0_EP6 pid=38769) ERROR 12-06 09:25:52 [multiproc_executor.py:1223] 
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757] EngineCore failed to start.
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757] Traceback (most recent call last):
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/engine/core.py", line 1722, in run_engine_core
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757]     engine_core = DPEngineCoreProc(*args, **kwargs)
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757]                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/engine/core.py", line 2598, in __init__
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757]     super().__init__(
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/tracing/otel.py", line 175, in sync_wrapper
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757]     return func(*args, **kwargs)
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757]            ^^^^^^^^^^^^^^^^^^^^^
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/engine/core.py", line 1399, in __init__
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757]     super().__init__(
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/engine/core.py", line 177, in __init__
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757]     kv_cache_config = self._initialize_kv_caches(vllm_config)
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757]                       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/tracing/otel.py", line 175, in sync_wrapper
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757]     return func(*args, **kwargs)
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757]            ^^^^^^^^^^^^^^^^^^^^^
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/engine/core.py", line 407, in _initialize_kv_caches
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757]     compilation_times = self.model_executor.compile_or_warm_up_model()
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757]                         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/executor/abstract.py", line 136, in compile_or_warm_up_model
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757]     compilation_times: list[CompilationTimes] = self.collective_rpc(
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757]                                                 ^^^^^^^^^^^^^^^^^^^^
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/executor/multiproc_executor.py", line 590, in collective_rpc
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757]     return future if non_block else future.result()
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757]                                     ^^^^^^^^^^^^^^^
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/executor/multiproc_executor.py", line 121, in result
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757]     return super().result()
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757]            ^^^^^^^^^^^^^^^^
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/concurrent/futures/_base.py", line 449, in result
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757]     return self.__get_result()
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757]            ^^^^^^^^^^^^^^^^^^^
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/concurrent/futures/_base.py", line 401, in __get_result
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757]     raise self._exception
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/executor/multiproc_executor.py", line 141, in _wait_for_response
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757]     response = self.aggregate(self.get_response())
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757]                               ^^^^^^^^^^^^^^^^^^^
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/executor/multiproc_executor.py", line 549, in get_response
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757]     raise RuntimeError(
  [dp3] (EngineCore_DP3 pid=37457) ERROR 12-06 09:25:52 [core.py:1757] RuntimeError: Worker failed with error 'N1 must be 64 (the only supported query-head count), got 32', please check the stack trace above for the root cause
  [dp0] malloc(): unsorted double linked list corrupted
  [dp0] malloc(): unsorted double linked list corrupted
  [dp1] I1206 09:26:07.658989 38778 transfer_executor_base.cpp:407] Success to initialize adxl engine:10.0.4.9:20247, pid:38778
  [dp1] I1206 09:26:07.659617 38778 ascend_affinity.cpp:381] [affinity] set success, numa=3, cpus=288-383
  [dp1] I1206 09:26:07.660712 38778 ascend_direct_transport.cpp:171] AscendDirectTransport: dispatcher=DefaultSliceDispatcher, agent_mode=0, roce_mode=0, local_devices=1
  [dp1] I1206 09:26:07.660735 38778 client_service.cpp:1051] Transfer engine auto discovery is disabled for protocol: ascend
  [dp1] W1206 09:26:07.660744 38778 transfer_engine_impl.cpp:572] Transport ascend already installed
  [dp1] I1206 09:26:07.661265 38778 transfer_task.cpp:1105] MC_STORE_MEMCPY not set, auto-detected: non-TCP transport available, memcpy disabled
  [dp1] I1206 09:26:07.661278 38778 real_client.cpp:1182] Successfully created client on port 14242 after 1 attempt(s)
  [dp1] I1206 09:26:07.661283 38778 real_client.cpp:1256] Local buffer size is 0, skip registering local memory
  [dp1] I1206 09:26:07.661437 56239 ascend_allocator.cpp:262] Ascend SoC: Ascend950DT_9582
  [dp1] I1206 09:26:07.684049 56239 ascend_allocator.cpp:592] aclrtMallocHost suc, addr: 0x100010800000
  [dp1] I1206 09:26:07.684120 38778 real_client.cpp:1486] Mounting segment: 2147483648 bytes, 2147483648 of 2147483648
  [dp1] I1206 09:26:07.753240 38778 transfer_executor_base.cpp:704] TransferExecutor register mem addr:0x100010800000, length:2147483648, mem type:host, local_only:0, engine index:0
  [dp1] I1206 09:26:09.074390 38778 transfer_executor_base.cpp:704] TransferExecutor register mem addr:0x402528c00000, length:37672124416, mem type:device, local_only:1, engine index:0
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223] WorkerProc hit an exception.
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223] Traceback (most recent call last):
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/executor/multiproc_executor.py", line 1211, in _execute_worker_rpc
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     output = func(*args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/worker.py", line 1124, in compile_or_warm_up_model
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     npugraph_memory_bytes = self.model_runner.capture_model()
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]                             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return func(*args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/model_runner.py", line 848, in capture_model
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return super().capture_model(profile_only=profile_only)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return func(*args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/model_runner.py", line 1171, in capture_model
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     self.cudagraph_manager.capture(
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/aclgraph_utils.py", line 226, in capture
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return super().capture(
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 847, in capture
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     super().capture(create_forward_fn, progress_bar_desc)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/patch/worker/patch_v2_static_kernel.py", line 39, in capture_with_static_kernels
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return capture(self, create_forward_fn, *args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return func(*args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 502, in capture
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     forward_fn(CUDAGraphMode.NONE)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 836, in forward_fn
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     model_output = model(**model_inputs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]                    ^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1789, in _call_impl
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return forward_call(*args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/aclgraph_utils.py", line 273, in forward
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return self.original_model(*args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1884, in _call_impl
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return inner()
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1832, in inner
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     result = forward_call(*args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/vl_model.py", line 320, in forward
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return self.language_model(
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1789, in _call_impl
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return forward_call(*args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/model.py", line 2277, in forward
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return self.model(
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/decorators.py", line 551, in __call__
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return self.aot_compiled_fn(self, *args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_dynamo/aot_compile.py", line 244, in __call__
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return self.fn(*args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/model.py", line 1955, in forward
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     def forward(
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/caching.py", line 250, in __call__
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return self.optimized_call(*args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "<string>", line 5, in execution_fn
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/piecewise_backend.py", line 379, in __call__
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return range_entry.runnable(*args)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/aot_autograd.py", line 1277, in forward
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return compiled_fn(full_args)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/runtime_wrappers.py", line 1141, in runtime_wrapper
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     result = _codegen_runtime_wrapper(
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/subclass_codegen.py:codegen(runtime_wrapper_orchestration)", line 8, in _runtime_wrapper
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/utils.py", line 93, in g
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return f(*args)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/dynamo/npugraph_ex/npu_fx_compiler.py", line 607, in __call__
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     gm_result = self.run_kernel(*args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "<string>", line 1054, in kernel
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/dynamo/npugraph_ex/_acl_concrete_graph/acl_graph.py", line 1107, in __call__
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return self.fx_run_eagerly(*args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/dynamo/npugraph_ex/_acl_concrete_graph/acl_graph.py", line 1177, in fx_run_eagerly
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return self.fx_forward(*args, **kwargs)  # pylint: disable=not-callable
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "<string>", line 43, in forward
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_ops.py", line 875, in __call__
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return self._op(*args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/breakable_cudagraph.py", line 111, in wrapper
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return fn(*args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 82, in dsa_v41_forward
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     attn.v41_impl.forward(attn, None, hidden_states, output)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 855, in forward
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     attention_output = self._forward_attention(attn, q, metadata, compressed_indices)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]                        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 737, in _forward_attention
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return backend.qsmla(
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py", line 272, in qsmla
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     output, _ = ops.mixed_quant_sparse_flash_mla(
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_ops.py", line 875, in __call__
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return self._op(*args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/ops/packaged_attention.py", line 595, in _mixed_quant_sparse_flash_mla_impl
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     dsl_attention(
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/ops/mixed_quant_sparse_flash_mla.py", line 3503, in mixed_quant_sparse_flash_mla
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     _validate_inputs(
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/ops/mixed_quant_sparse_flash_mla.py", line 2949, in _validate_inputs
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     raise ValueError(
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223] ValueError: N1 must be 64 (the only supported query-head count), got 32
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223] Traceback (most recent call last):
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/executor/multiproc_executor.py", line 1211, in _execute_worker_rpc
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     output = func(*args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/worker.py", line 1124, in compile_or_warm_up_model
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     npugraph_memory_bytes = self.model_runner.capture_model()
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]                             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return func(*args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/model_runner.py", line 848, in capture_model
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return super().capture_model(profile_only=profile_only)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return func(*args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/model_runner.py", line 1171, in capture_model
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     self.cudagraph_manager.capture(
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/aclgraph_utils.py", line 226, in capture
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return super().capture(
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 847, in capture
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     super().capture(create_forward_fn, progress_bar_desc)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/patch/worker/patch_v2_static_kernel.py", line 39, in capture_with_static_kernels
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return capture(self, create_forward_fn, *args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return func(*args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 502, in capture
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     forward_fn(CUDAGraphMode.NONE)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 836, in forward_fn
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     model_output = model(**model_inputs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]                    ^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1789, in _call_impl
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return forward_call(*args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/aclgraph_utils.py", line 273, in forward
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return self.original_model(*args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1884, in _call_impl
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return inner()
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1832, in inner
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     result = forward_call(*args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/vl_model.py", line 320, in forward
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return self.language_model(
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1789, in _call_impl
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return forward_call(*args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/model.py", line 2277, in forward
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return self.model(
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/decorators.py", line 551, in __call__
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return self.aot_compiled_fn(self, *args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_dynamo/aot_compile.py", line 244, in __call__
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return self.fn(*args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/model.py", line 1955, in forward
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     def forward(
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/caching.py", line 250, in __call__
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return self.optimized_call(*args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "<string>", line 5, in execution_fn
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/piecewise_backend.py", line 379, in __call__
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return range_entry.runnable(*args)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/aot_autograd.py", line 1277, in forward
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return compiled_fn(full_args)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/runtime_wrappers.py", line 1141, in runtime_wrapper
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     result = _codegen_runtime_wrapper(
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/subclass_codegen.py:codegen(runtime_wrapper_orchestration)", line 8, in _runtime_wrapper
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/utils.py", line 93, in g
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return f(*args)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/dynamo/npugraph_ex/npu_fx_compiler.py", line 607, in __call__
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     gm_result = self.run_kernel(*args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "<string>", line 1054, in kernel
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/dynamo/npugraph_ex/_acl_concrete_graph/acl_graph.py", line 1107, in __call__
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return self.fx_run_eagerly(*args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/dynamo/npugraph_ex/_acl_concrete_graph/acl_graph.py", line 1177, in fx_run_eagerly
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return self.fx_forward(*args, **kwargs)  # pylint: disable=not-callable
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "<string>", line 43, in forward
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_ops.py", line 875, in __call__
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return self._op(*args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/breakable_cudagraph.py", line 111, in wrapper
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return fn(*args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 82, in dsa_v41_forward
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     attn.v41_impl.forward(attn, None, hidden_states, output)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 855, in forward
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     attention_output = self._forward_attention(attn, q, metadata, compressed_indices)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]                        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 737, in _forward_attention
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return backend.qsmla(
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py", line 272, in qsmla
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     output, _ = ops.mixed_quant_sparse_flash_mla(
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_ops.py", line 875, in __call__
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     return self._op(*args, **kwargs)
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/ops/packaged_attention.py", line 595, in _mixed_quant_sparse_flash_mla_impl
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     dsl_attention(
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/ops/mixed_quant_sparse_flash_mla.py", line 3503, in mixed_quant_sparse_flash_mla
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     _validate_inputs(
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/ops/mixed_quant_sparse_flash_mla.py", line 2949, in _validate_inputs
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223]     raise ValueError(
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223] ValueError: N1 must be 64 (the only supported query-head count), got 32
  [dp1] (Worker_DP1_TP0_EP2 pid=38778) ERROR 12-06 09:26:10 [multiproc_executor.py:1223] 
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757] EngineCore failed to start.
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757] Traceback (most recent call last):
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/engine/core.py", line 1722, in run_engine_core
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757]     engine_core = DPEngineCoreProc(*args, **kwargs)
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757]                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/engine/core.py", line 2598, in __init__
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757]     super().__init__(
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/tracing/otel.py", line 175, in sync_wrapper
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757]     return func(*args, **kwargs)
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757]            ^^^^^^^^^^^^^^^^^^^^^
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/engine/core.py", line 1399, in __init__
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757]     super().__init__(
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/engine/core.py", line 177, in __init__
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757]     kv_cache_config = self._initialize_kv_caches(vllm_config)
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757]                       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/tracing/otel.py", line 175, in sync_wrapper
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757]     return func(*args, **kwargs)
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757]            ^^^^^^^^^^^^^^^^^^^^^
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/engine/core.py", line 407, in _initialize_kv_caches
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757]     compilation_times = self.model_executor.compile_or_warm_up_model()
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757]                         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/executor/abstract.py", line 136, in compile_or_warm_up_model
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757]     compilation_times: list[CompilationTimes] = self.collective_rpc(
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757]                                                 ^^^^^^^^^^^^^^^^^^^^
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/executor/multiproc_executor.py", line 590, in collective_rpc
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757]     return future if non_block else future.result()
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757]                                     ^^^^^^^^^^^^^^^
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/executor/multiproc_executor.py", line 121, in result
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757]     return super().result()
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757]            ^^^^^^^^^^^^^^^^
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/concurrent/futures/_base.py", line 449, in result
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757]     return self.__get_result()
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757]            ^^^^^^^^^^^^^^^^^^^
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/concurrent/futures/_base.py", line 401, in __get_result
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757]     raise self._exception
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/executor/multiproc_executor.py", line 141, in _wait_for_response
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757]     response = self.aggregate(self.get_response())
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757]                               ^^^^^^^^^^^^^^^^^^^
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/executor/multiproc_executor.py", line 549, in get_response
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757]     raise RuntimeError(
  [dp1] (EngineCore_DP1 pid=37458) ERROR 12-06 09:26:10 [core.py:1757] RuntimeError: Worker failed with error 'N1 must be 64 (the only supported query-head count), got 32', please check the stack trace above for the root cause
  [dp2] malloc(): unsorted double linked list corrupted
  [dp2] malloc(): unsorted double linked list corrupted
  [dp3] malloc(): unsorted double linked list corrupted
  [dp3] malloc(): unsorted double linked list corrupted
  [dp1] malloc(): unsorted double linked list corrupted
  [dp1] malloc(): unsorted double linked list corrupted
  [dp0] engine log tail (/tmp/vllm_dp_runner/20261206-091905-35686/rank-0.log):
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "<string>", line 43, in forward
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_ops.py", line 875, in __call__
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._op(*args, **kwargs)
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/breakable_cudagraph.py", line 111, in wrapper
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return fn(*args, **kwargs)
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 82, in dsa_v41_forward
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     attn.v41_impl.forward(attn, None, hidden_states, output)
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 855, in forward
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     attention_output = self._forward_attention(attn, q, metadata, compressed_indices)
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 737, in _forward_attention
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return backend.qsmla(
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py", line 272, in qsmla
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     output, _ = ops.mixed_quant_sparse_flash_mla(
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_ops.py", line 875, in __call__
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._op(*args, **kwargs)
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/ops/packaged_attention.py", line 595, in _mixed_quant_sparse_flash_mla_impl
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     dsl_attention(
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/ops/mixed_quant_sparse_flash_mla.py", line 3503, in mixed_quant_sparse_flash_mla
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     _validate_inputs(
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/ops/mixed_quant_sparse_flash_mla.py", line 2949, in _validate_inputs
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     raise ValueError(
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223] ValueError: N1 must be 64 (the only supported query-head count), got 32
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223] Traceback (most recent call last):
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/executor/multiproc_executor.py", line 1211, in _execute_worker_rpc
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     output = func(*args, **kwargs)
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/worker.py", line 1124, in compile_or_warm_up_model
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     npugraph_memory_bytes = self.model_runner.capture_model()
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return func(*args, **kwargs)
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/model_runner.py", line 848, in capture_model
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return super().capture_model(profile_only=profile_only)
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return func(*args, **kwargs)
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/model_runner.py", line 1171, in capture_model
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     self.cudagraph_manager.capture(
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/aclgraph_utils.py", line 226, in capture
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return super().capture(
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 847, in capture
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     super().capture(create_forward_fn, progress_bar_desc)
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/patch/worker/patch_v2_static_kernel.py", line 39, in capture_with_static_kernels
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return capture(self, create_forward_fn, *args, **kwargs)
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return func(*args, **kwargs)
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 502, in capture
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     forward_fn(CUDAGraphMode.NONE)
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 836, in forward_fn
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     model_output = model(**model_inputs)
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                    ^^^^^^^^^^^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1789, in _call_impl
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return forward_call(*args, **kwargs)
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/aclgraph_utils.py", line 273, in forward
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.original_model(*args, **kwargs)
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1884, in _call_impl
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return inner()
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1832, in inner
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     result = forward_call(*args, **kwargs)
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/vl_model.py", line 320, in forward
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.language_model(
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1789, in _call_impl
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return forward_call(*args, **kwargs)
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/model.py", line 2277, in forward
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.model(
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/decorators.py", line 551, in __call__
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.aot_compiled_fn(self, *args, **kwargs)
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_dynamo/aot_compile.py", line 244, in __call__
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.fn(*args, **kwargs)
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/model.py", line 1955, in forward
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     def forward(
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/caching.py", line 250, in __call__
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.optimized_call(*args, **kwargs)
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "<string>", line 5, in execution_fn
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/piecewise_backend.py", line 379, in __call__
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return range_entry.runnable(*args)
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/aot_autograd.py", line 1277, in forward
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return compiled_fn(full_args)
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/runtime_wrappers.py", line 1141, in runtime_wrapper
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     result = _codegen_runtime_wrapper(
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/subclass_codegen.py:codegen(runtime_wrapper_orchestration)", line 8, in _runtime_wrapper
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/utils.py", line 93, in g
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return f(*args)
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/dynamo/npugraph_ex/npu_fx_compiler.py", line 607, in __call__
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     gm_result = self.run_kernel(*args, **kwargs)
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "<string>", line 1054, in kernel
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/dynamo/npugraph_ex/_acl_concrete_graph/acl_graph.py", line 1107, in __call__
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.fx_run_eagerly(*args, **kwargs)
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/dynamo/npugraph_ex/_acl_concrete_graph/acl_graph.py", line 1177, in fx_run_eagerly
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self.fx_forward(*args, **kwargs)  # pylint: disable=not-callable
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "<string>", line 43, in forward
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_ops.py", line 875, in __call__
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._op(*args, **kwargs)
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/compilation/breakable_cudagraph.py", line 111, in wrapper
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return fn(*args, **kwargs)
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 82, in dsa_v41_forward
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     attn.v41_impl.forward(attn, None, hidden_states, output)
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 855, in forward
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     attention_output = self._forward_attention(attn, q, metadata, compressed_indices)
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/attention/dsa_v41.py", line 737, in _forward_attention
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return backend.qsmla(
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py", line 272, in qsmla
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     output, _ = ops.mixed_quant_sparse_flash_mla(
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_ops.py", line 875, in __call__
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     return self._op(*args, **kwargs)
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/__w/vllm-ascend/vllm-ascend/vllm_ascend/ops/packaged_attention.py", line 595, in _mixed_quant_sparse_flash_mla_impl
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     dsl_attention(
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/ops/mixed_quant_sparse_flash_mla.py", line 3503, in mixed_quant_sparse_flash_mla
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     _validate_inputs(
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/ops/mixed_quant_sparse_flash_mla.py", line 2949, in _validate_inputs
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223]     raise ValueError(
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223] ValueError: N1 must be 64 (the only supported query-head count), got 32
      (Worker_DP0_TP0_EP0 pid=38766) ERROR 12-06 09:25:52 [multiproc_executor.py:1223] 
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757] EngineCore failed to start.
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757] Traceback (most recent call last):
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/engine/core.py", line 1722, in run_engine_core
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]     engine_core = DPEngineCoreProc(*args, **kwargs)
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/engine/core.py", line 2598, in __init__
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]     super().__init__(
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/tracing/otel.py", line 175, in sync_wrapper
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]     return func(*args, **kwargs)
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]            ^^^^^^^^^^^^^^^^^^^^^
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/engine/core.py", line 1399, in __init__
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]     super().__init__(
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/engine/core.py", line 177, in __init__
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]     kv_cache_config = self._initialize_kv_caches(vllm_config)
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]                       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/tracing/otel.py", line 175, in sync_wrapper
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]     return func(*args, **kwargs)
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]            ^^^^^^^^^^^^^^^^^^^^^
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/engine/core.py", line 407, in _initialize_kv_caches
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]     compilation_times = self.model_executor.compile_or_warm_up_model()
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]                         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/executor/abstract.py", line 136, in compile_or_warm_up_model
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]     compilation_times: list[CompilationTimes] = self.collective_rpc(
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]                                                 ^^^^^^^^^^^^^^^^^^^^
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/executor/multiproc_executor.py", line 590, in collective_rpc
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]     return future if non_block else future.result()
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]                                     ^^^^^^^^^^^^^^^
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/executor/multiproc_executor.py", line 121, in result
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]     return super().result()
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]            ^^^^^^^^^^^^^^^^
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/concurrent/futures/_base.py", line 449, in result
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]     return self.__get_result()
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]            ^^^^^^^^^^^^^^^^^^^
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/concurrent/futures/_base.py", line 401, in __get_result
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]     raise self._exception
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/executor/multiproc_executor.py", line 141, in _wait_for_response
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]     response = self.aggregate(self.get_response())
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]                               ^^^^^^^^^^^^^^^^^^^
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/vllm/v1/executor/multiproc_executor.py", line 549, in get_response
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757]     raise RuntimeError(
      (EngineCore_DP0 pid=37996) ERROR 12-06 09:25:52 [core.py:1757] RuntimeError: Worker failed with error 'N1 must be 64 (the only supported query-head count), got 32', please check the stack trace above for the root cause
      malloc(): unsorted double linked list corrupted
      malloc(): unsorted double linked list corrupted
  [dp_runner] stopping data parallel worker pid=36448
  [dp_runner] stopping data parallel worker pid=36449
  [dp_runner] stopping data parallel worker pid=36450
  [dp_runner] stopping data parallel worker pid=36451
  [kv_pool_ab] case=dsv4_1_dp4_tp2_dspark_mooncake leg=A acc=0 hit_tokens=0 local_hit_tokens=0 throughput=0.0 delta_throughput=+0.0000 verdict=FAIL label=ENV_BLOCKED
  [kv_pool_ab] case=dsv4_1_dp4_tp2_dspark_mooncake leg=B acc=0 hit_tokens=0 local_hit_tokens=0 throughput=0.0 delta_throughput=+0.0000 verdict=FAIL label=ENV_BLOCKED
  FAILED[INFO] Model cache cleared
  
  
  =================================== FAILURES ===================================
  ______________ test_deepseek_v4_1_flash_dp4_tp2_dspark_pool_watch ______________
  
      @pytest.mark.e2e_model(MODEL)
      @pytest.mark.e2e_coverage(
          arch="moe",
          feature="prefix_caching,dspark",
          parallel="DP,TP,EP",
          deploy="pd_mix",
          hardware="A5",
          quantization="FP8",
          graph_mode="full_decode_only",
      )
      @patch.dict(
          os.environ,
          {
              "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
              "PYTHONHASHSEED": "0",
              # The single-node 950DT pod has no usable out-of-frame CLOS plane, so
              # select the in-board full-mesh path for the Mooncake store.
              "ASCEND_GLOBAL_RESOURCE_CONFIG": '{"comm_resource_config.link_priority":"PEER2PEER"}',
              "ASCEND_LOCAL_COMM_RES": '{"version":"1.3"}',
              # DP4 x TP2 settings mirrored from PR #22258's known-good A5 config.
              "HCCL_OP_EXPANSION_MODE": "CCU_SCHED",
              "HCCL_BUFFSIZE": "1600",
              "HCCL_CONNECT_TIMEOUT": "1200",
              "HCCL_EXEC_TIMEOUT": "2040",
              "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3000",
              "OMP_PROC_BIND": "false",
              "OMP_NUM_THREADS": "10",
              "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
          },
      )
      @wait_until_npu_memory_free(target_free_percentage=0.8)
      def test_deepseek_v4_1_flash_dp4_tp2_dspark_pool_watch() -> None:
          tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
          prompt_ids = build_pool_accuracy_prompt(tokenizer, POOL_PROMPT_TOKENS, POOL_MAX_MODEL_LEN)
      
          def _accuracy(runner) -> None:
              sampling = SamplingParams(temperature=0.0, max_tokens=16)
              outputs = runner.generate(["Hello, my name is"], sampling)
              assert outputs and outputs[0][1] and outputs[0][1][0].strip()
      
          def _hit(runner) -> dict:
              return run_pool_hit_sequence(
                  runner,
                  block_size=128,
                  prompt_tokens=POOL_PROMPT_TOKENS,
                  prompt_ids=prompt_ids,
                  replicas=DATA_PARALLEL_SIZE,
                  lcm_block_size=POOL_LCM_BLOCK_SIZE,
                  # Only the exact token-identity comparison is disabled (DSpark's
                  # speculative verify can shift tokens). The long-prefix semantic
                  # guard stays on: answer_secret asserts R1/R2/R3 all answer 8.
                  check_output=False,
                  answer_secret=POOL_SECRET,
                  tag="P4",
              )
      
  >       run_pool_ab(
              case_name=CASE_NAME,
              build_leg=_leg,
              accuracy=_accuracy,
              hit=_hit,
              prompt_tokens=POOL_PROMPT_TOKENS,
              prompt_ids=prompt_ids,
              perf_prompt_tokens=POOL_PERF_PROMPT_TOKENS,
              replicas=DATA_PARALLEL_SIZE,
              token_identity=False,
              # Build the pool leg first so a pool-side failure surfaces without
              # paying for the control leg.
              pool_first=True,
          )
  
  tests/e2e/pull_request/four_card_a5/pool/test_deepseek_v4_1_pool_mooncake.py:190: 
  _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 
  
  case_name = 'dsv4_1_dp4_tp2_dspark_mooncake'
  build_leg = <function _leg at 0xfffb54828400>
  accuracy = <function test_deepseek_v4_1_flash_dp4_tp2_dspark_pool_watch.<locals>._accuracy at 0xfffb548289a0>
  hit = <function test_deepseek_v4_1_flash_dp4_tp2_dspark_pool_watch.<locals>._hit at 0xfffb5482a160>
  
      def run_pool_ab(
          case_name: str,
          build_leg: Callable[[bool, str], Any],
          accuracy: Callable[[Any], Sequence[float] | None],
          hit: Callable[[Any], dict[str, Any]] | None = None,
          *,
          prompt_tokens: int = POOL_PROMPT_TOKENS,
          prompt_ids: list[int] | None = None,
          perf_prompt_tokens: int | None = None,
          perf_shared_tokens: int | None = None,
          perf_seed_block_tokens: int = 0,
          max_tokens: int = POOL_MAX_TOKENS,
          token_identity: bool = True,
          replicas: int = 1,
          perf_reset_local: bool = False,
          perf_seed_concurrency: bool = False,
          perf_assert_equal_hits: bool = False,
          gate: bool = True,
          pool_first: bool = False,
          acceptance_ratio: float | None = None,
          trim_perf_waves: bool = False,
      ) -> PoolABReport:
          perf_tokens = perf_prompt_tokens or prompt_tokens
          perf_probe: dict[str, dict[str, int]] = {}
          blocked = _preflight_probe()
          if blocked is not None:
              empty = LegResult(False, 0.0, [], 0.0, _env_fingerprint())
              report = PoolABReport(case_name, empty, empty, "FAIL", "ENV_BLOCKED")
              report.emit()
              raise AssertionError(f"ENV_BLOCKED: {blocked}")
      
          def _run(use_pool: bool, leg: str) -> LegOutcome:
              phase = "build"
              try:
                  with build_leg(use_pool, f"{case_name}_{leg}") as runner:
                      phase = "accuracy"
                      rates = accuracy(runner)
                      phase = "hit"
                      if use_pool:
                          summary = hit(runner) if hit is not None else {}
                          outputs = summary.get("hit_outputs", [])
                          hits = float(summary.get("r3", 0.0))
                          local_hits = 0.0
                      else:
                          outputs, local_hits = _control_hit_outputs(runner, prompt_tokens, max_tokens, prompt_ids, replicas)
                          # B leg records local-hit output, not pool hits.
                          hits = 0.0
                      phase = "perf"
                      probe: dict[str, int] = {}
                      throughput = _collect_perf(
                          runner,
                          perf_tokens,
                          reset_local_cache=perf_reset_local and use_pool,
                          seed_concurrency=perf_seed_concurrency,
                          shared_tokens=perf_shared_tokens,
                          seed_block_tokens=perf_seed_block_tokens,
                          probe_hits=probe if perf_assert_equal_hits else None,
                          pool_leg=use_pool,
                          trim_waves=trim_perf_waves,
                      )
                      perf_probe[leg] = probe
                      if perf_assert_equal_hits:
                          print(f"[kv_pool_perf] leg={leg} hit={probe.get('hits', -1)}", flush=True)
                      result = LegResult(
                          True,
                          hits,
                          outputs,
                          throughput,
                          _env_fingerprint(),
                          local_hit_tokens=local_hits,
                          acceptance=list(rates) if rates else [],
                      )
                      return LegOutcome(result=result)
              except AssertionError as exc:
                  # An assertion while starting the leg is an environment problem;
                  # later assertions belong to the accuracy/hit phase.
                  return LegOutcome(error=str(exc), phase=phase, env=phase == "build")
              except Exception as exc:
                  # Engine/store failures are ENV_BLOCKED, not pool assertions.
                  return LegOutcome(error=f"{type(exc).__name__}: {exc}", phase=phase, env=True)
      
          if pool_first:
              # Diagnostic order: surface a pool-leg hang without waiting for the
              # control leg first.
              a = _run(True, "a")
              if a.error is None:
                  time.sleep(AB_LEG_GAP_SECONDS)
                  b = _run(False, "b")
              else:
                  b = LegOutcome(error="skipped: pool leg failed", phase="skipped")
          else:
              b = _run(False, "b")
              if b.error is None:
                  # Wait for the B leg to release workers and device memory.
                  time.sleep(AB_LEG_GAP_SECONDS)
                  a = _run(True, "a")
              else:
                  # Control group failed: skip the pool leg.
                  a = LegOutcome(error="skipped: control leg failed", phase="skipped")
          empty = LegResult(False, 0.0, [], 0.0, _env_fingerprint())
          a_result = a.result or empty
          b_result = b.result or empty
          token_diff = (
              token_identity and a.result is not None and b.result is not None and a_result.outputs != b_result.outputs
          )
          perf_invalid = (
              perf_assert_equal_hits
              and "hits" in perf_probe.get("a", {})
              and "hits" in perf_probe.get("b", {})
              and perf_probe["a"]["hits"] != perf_probe["b"]["hits"]
          )
          if perf_invalid:
              print(
                  f"[kv_pool_perf] hit mismatch A={perf_probe['a']['hits']} "
                  f"B={perf_probe['b']['hits']}; the A/B throughput is not comparable",
                  flush=True,
              )
          perf_bad = (not perf_invalid) and (
              a.result is not None
              and b.result is not None
              and a_result.throughput < b_result.throughput * AB_THROUGHPUT_LIMIT
          )
          if token_diff:
              _report_token_diff(a_result, b_result)
          acc_bad = False
          if (
              acceptance_ratio is not None
              and a.result is not None
              and b.result is not None
              and a_result.acceptance
              and b_result.acceptance
          ):
              pairs = list(zip(a_result.acceptance, b_result.acceptance))
              acc_bad = any(a_val < b_val * acceptance_ratio for a_val, b_val in pairs)
              print(
                  f"[kv_pool_acceptance_ab] a={a_result.acceptance} b={b_result.acceptance} "
                  f"ratio={acceptance_ratio} bad={int(acc_bad)}",
                  flush=True,
              )
          label = _classify(a, b, token_diff, perf_bad, acc_bad, perf_invalid)
          report = PoolABReport(case_name, a_result, b_result, "PASS" if label == "PASS" else "FAIL", label)
          report.emit()
          if gate and label != "PASS":
              if perf_invalid and label == "TEST_DEFECT":
                  raise AssertionError(
                      f"[{case_name}] TEST_DEFECT: perf hit mismatch "
                      f"A={perf_probe['a']['hits']} B={perf_probe['b']['hits']}; "
                      "the A/B throughput is not comparable"
                  )
              a_text = "skipped" if a.phase == "skipped" else (a.error or "ok")
  >           raise AssertionError(f"[{case_name}] {label}: A={a_text}; B={b.error or 'ok'}")
  E           AssertionError: [dsv4_1_dp4_tp2_dspark_mooncake] ENV_BLOCKED: A=TimeoutError: Timed out waiting for data parallel worker 0 to start; B=skipped: pool leg failed
  
  tests/e2e/pull_request/kv_pool_watch.py:997: AssertionError
  ------------------------------ Captured log call -------------------------------
  WARNING  transformers.configuration_utils:configuration_utils.py:755 You are using a model of type `deepseek_v41` to instantiate a model of type ``. This may be expected if you are loading a checkpoint that shares a subset of the architecture (e.g., loading a `sam2_video` checkpoint into `Sam2Model`), but is otherwise not supported and can yield errors. Please verify that the checkpoint is compatible with the model you are instantiating.
  =============================== warnings summary ===============================
  ../../../usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:13
    /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:13: FutureWarning: triton.language.extra.cann.extension.atan2 is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.atan2 instead.
      @_deprecated(replacement="triton.language.extra.cann.libdevice.atan2")
  
  ../../../usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:35
    /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:35: FutureWarning: triton.language.extra.cann.extension.isfinited is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.isfinited instead.
      @_deprecated(replacement="triton.language.extra.cann.libdevice.isfinited")
  
  ../../../usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:49
    /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:49: FutureWarning: triton.language.extra.cann.extension.finitef is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.finitef instead.
      @_deprecated(replacement="triton.language.extra.cann.libdevice.finitef")
  
  ../../../usr/local/python3.12.13/lib/python3.12/site-packages/torch/jit/_script.py:365: 14 warnings
    /usr/local/python3.12.13/lib/python3.12/site-packages/torch/jit/_script.py:365: DeprecationWarning: `torch.jit.script_method` is deprecated. Please switch to `torch.compile` or `torch.export`.
      warnings.warn(
  
  ../../../usr/local/python3.12.13/lib/python3.12/site-packages/fla_npu/__init__.py:296
    /usr/local/python3.12.13/lib/python3.12/site-packages/fla_npu/__init__.py:296: RuntimeWarning: fla_npu: normalized package-local ASCEND_CUSTOM_OPP_PATH entries to overlay-first vendor order and removed legacy OPP-root/op_api-lib entries.
      _normalize_custom_opp_path(vendor_dirs)
  
  ../../../usr/local/python3.12.13/lib/python3.12/site-packages/vllm/triton_utils/dispatcher.py:207
    /usr/local/python3.12.13/lib/python3.12/site-packages/vllm/triton_utils/dispatcher.py:207: FutureWarning: `torch.distributed.reduce_op` is deprecated, please use `torch.distributed.ReduceOp` instead
      instance_dict = vars(value)
  
  -- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
  =========================== short test summary info ============================
  FAILED tests/e2e/pull_request/four_card_a5/pool/test_deepseek_v4_1_pool_mooncake.py::test_deepseek_v4_1_flash_dp4_tp2_dspark_pool_watch - AssertionError: [dsv4_1_dp4_tp2_dspark_mooncake] ENV_BLOCKED: A=TimeoutError: Timed out waiting for data parallel worker 0 to start; B=skipped: pool leg failed
  ================== 1 failed, 19 warnings in 776.32s (0:12:56) ==================
  /usr/local/python3.12.13/lib/python3.12/multiprocessing/resource_tracker.py:279: UserWarning: resource_tracker: There appear to be 12 leaked shared_memory objects to clean up at shutdown
    warnings.warn('resource_tracker: There appear to be %d '
  Cleaning up processes left by pytest (process group 35686)
=== TEST SUMMARY ===
  FAILED: tests/e2e/pull_request/four_card_a5/pool/test_deepseek_v4_1_pool_mooncake.py
    log: /__w/_temp/selected-tests-a5-8card/1-e2e_pull_request_four_card_a5_pool_test_deepseek_v4_1_pool_mooncake.log
=== FAILED TEST LOGS ===
tests/e2e/pull_request/four_card_a5/pool/test_deepseek_v4_1_pool_mooncake.py failure log
Error: Error: failed to run script step:
  ✗ exit code: 1
  → your script exited with a non-zero code; please check your script for errors
------------------------------------------------------------
Last output:
      @_deprecated(replacement="triton.language.extra.cann.libdevice.isfinited")
  ../../../usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:49
    /usr/local/python3.12.13/lib/python3.12/site-packages/triton/language/extra/cann/extension/math_ops.py:49: FutureWarning: triton.language.extra.cann.extension.finitef is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.finitef instead.
      @_deprecated(replacement="triton.language.extra.cann.libdevice.finitef")
  ../../../usr/local/python3.12.13/lib/python3.12/site-packages/torch/jit/_script.py:365: 14 warnings
    /usr/local/python3.12.13/lib/python3.12/site-packages/torch/jit/_script.py:365: DeprecationWarning: `torch.jit.script_method` is deprecated. Please switch to `torch.compile` or `torch.export`.
      warnings.warn(
  ../../../usr/local/python3.12.13/lib/python3.12/site-packages/fla_npu/__init__.py:296
    /usr/local/python3.12.13/lib/python3.12/site-packages/fla_npu/__init__.py:296: RuntimeWarning: fla_npu: normalized package-local ASCEND_CUSTOM_OPP_PATH entries to overlay-first vendor order and removed legacy OPP-root/op_api-lib entries.
      _normalize_custom_opp_path(vendor_dirs)
  ../../../usr/local/python3.12.13/lib/python3.12/site-packages/vllm/triton_utils/dispatcher.py:207
    /usr/local/python3.12.13/lib/python3.12/site-packages/vllm/triton_utils/dispatcher.py:207: FutureWarning: `torch.distributed.reduce_op` is deprecated, please use `torch.distributed.ReduceOp` instead
      instance_dict = vars(value)
  -- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
  =========================== short test summary info ============================
  FAILED tests/e2e/pull_request/four_card_a5/pool/test_deepseek_v4_1_pool_mooncake.py::test_deepseek_v4_1_flash_dp4_tp2_dspark_pool_watch - AssertionError: [dsv4_1_dp4_tp2_dspark_mooncake] ENV_BLOCKED: A=TimeoutError: Timed out waiting for data parallel worker 0 to start; B=skipped: pool leg failed
  ================== 1 failed, 19 warnings in 776.32s (0:12:56) ==================
  /usr/local/python3.12.13/lib/python3.12/multiprocessing/resource_tracker.py:279: UserWarning: resource_tracker: There appear to be 12 leaked shared_memory objects to clean up at shutdown
    warnings.warn('resource_tracker: There appear to be %d '
  ::endgroup::
Error: Process completed with exit code 1.
Error: Executing the custom container implementation failed. Please contact your self hosted runner administrator.
0s
0s
0s
0s
0s
0s
0s
0s
0s
43s
5s
6s
0s
