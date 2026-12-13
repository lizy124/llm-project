# 环境与操作要点

## 1. 运行环境

| 项 | 值 |
| --- | --- |
| 宿主终端 | Ascend950PR 开发容器，提示符 `root@025029b1bcc5:/workspace` |
| 容器判定 | `[ -e /.dockerenv ]` 或 `/proc/1/cgroup` 含 docker/kubepods/containerd/lxc 关键字 |
| NPU | `npu-smi info`：Ascend950PR，HBM 131072 MB，npu-smi 25.7.rc1.10，单卡 ID 0 |
| 权重目录 | `/workspace/user_id/weight` |

用户通过 VS Code Remote-SSH 连接容器操作；助手本地 Shell 与容器不互通，由助手给出命令、用户在容器内执行后回贴输出。

## 2. SSH 登录（VS Code Remote-SSH）

用途：本地 VS Code 通过 Remote-SSH 插件经跳板机连接远端容器。

平台生成的连接命令形如：

```bash
ssh -J <跳板用户>@113.47.8.48:2234 root@<目标机 IP>
```

- 跳板用户形如 `jt_<票据>`，票据为一次性、有效期短；失效后所有通道返回 `platform authorization denied`，需回平台重新生成
- 目标机 IP 由平台分配，并非固定值（例如 `179.64.56.233`）
- 跳板为自研 Go SSH 网关，仅允许 `direct-tcpip` 转发，目标机不可直连

VS Code 配置（`Remote-SSH: Open SSH Configuration File`）：

```sshconfig
Host ascend-container
    HostName <目标机 IP>
    User root
    Port 22
    ProxyJump <跳板用户>@113.47.8.48:2234
```

连接成功后打开容器内工作目录（如 `/workspace/user_id`）。

注意：票据等同于凭据，不要写入文档或提交到仓库。

## 3. 权重获取

### 3.1 优先检查本地已有权重

容器挂载了共享目录，先确认是否已有模型，避免重复下载：

```bash
ls /workspace/shared_assets/models/Qwen/Qwen3-0.6B
```

若输出包含 `config.json`、`model.safetensors`、`tokenizer.json`，说明权重已存在，直接建立软链接供启动脚本使用：

```bash
mkdir -p /workspace/user_id/weight
ln -sfn /workspace/shared_assets/models/Qwen/Qwen3-0.6B /workspace/user_id/weight/Qwen3-0.6B
ls -l /workspace/user_id/weight/Qwen3-0.6B
```

共享目录只读，不要向其中写入。

### 3.2 没有权重时再下载

`modelscope download` CLI 子命令不可用，使用 Python 接口：

```bash
python -c "from modelscope import snapshot_download; snapshot_download('Qwen/Qwen3-0.6B', local_dir='/workspace/user_id/weight/Qwen3-0.6B')"
```

ModelScope 不通时改用 HuggingFace 镜像：

```bash
pip install -U "huggingface_hub[cli]" -q
export HF_ENDPOINT=https://hf-mirror.com
hf download Qwen/Qwen3-0.6B --local-dir /workspace/user_id/weight/Qwen3-0.6B
```

校验：

```bash
du -sh /workspace/user_id/weight/Qwen3-0.6B
ls -lh /workspace/user_id/weight/Qwen3-0.6B
```

预期约 1.5 GB，文件包含 `config.json`、`generation_config.json`、`model.safetensors`、`tokenizer.json`、`tokenizer_config.json`、`vocab.json`、`merges.txt`；出现 `model.safetensors.index.json` 表示权重为多分片。

`Qwen/Qwen3-0.6B` 为 Instruct 版，预训练底座为 `Qwen/Qwen3-0.6B-Base`。

## 4. 脚本部署与服务启动

本地脚本 `D:\lzy\project\kv_pool\dongguan\run_qwen3_0_6b.sh`，容器内目标路径 `/workspace/user_id/scripts/run_qwen3_0_6b.sh`。本地与容器不互通，采用 heredoc 写入：

```bash
mkdir -p /workspace/user_id/scripts
cat > /workspace/user_id/scripts/run_qwen3_0_6b.sh <<'EOF'
#!/bin/bash
# 启动 Qwen3-0.6B 的 OpenAI 兼容服务（Ascend NPU 单卡）

set -o pipefail

#### 可修改项 ####
export PORT=8000
export ASCEND_RT_VISIBLE_DEVICES=0

MODEL_PATH=${MODEL_PATH:-/workspace/user_id/weight/Qwen3-0.6B}
SERVED_NAME=${SERVED_NAME:-qwen3-0.6b}
LOG_FILE=${LOG_FILE:-/workspace/server_qwen3_0.6b.log}
##################

export HCCL_OP_EXPANSION_MODE="AIV"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

if [ ! -f "${MODEL_PATH}/config.json" ]; then
  echo "模型目录不完整，缺少 ${MODEL_PATH}/config.json" >&2
  exit 1
fi

vllm serve "${MODEL_PATH}" \
  --served-model-name "${SERVED_NAME}" \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --tensor-parallel-size 1 \
  --max-model-len 8192 \
  --max-num-seqs 64 \
  --gpu-memory-utilization 0.9 \
  2>&1 | tee "${LOG_FILE}"
EOF
chmod +x /workspace/user_id/scripts/run_qwen3_0_6b.sh
```

- `EOF` 需单独一行且顶格
- 用带引号的 `'EOF'`，脚本内 `${...}` 不会被提前展开
- 文件保持 LF 行尾

脚本参数：

| 参数 | 值 |
| --- | --- |
| `PORT` | 8000 |
| `ASCEND_RT_VISIBLE_DEVICES` | 0 |
| `MODEL_PATH` | `/workspace/user_id/weight/Qwen3-0.6B` |
| `SERVED_NAME` | `qwen3-0.6b` |
| `--host` | `0.0.0.0`（仅容器内自测可改 `127.0.0.1`） |
| `LOG_FILE` | `/workspace/server_qwen3_0.6b.log` |

校验与启动：

```bash
bash -n /workspace/user_id/scripts/run_qwen3_0_6b.sh && echo "语法OK"
cd /workspace/user_id/scripts && ./run_qwen3_0_6b.sh
```

服务就绪标志：日志出现 `Application startup complete`。接口验证：

```bash
curl -s http://127.0.0.1:8000/v1/models
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3-0.6b","messages":[{"role":"user","content":"你好"}],"max_tokens":128}'
```

## 5. 请求脚本

本地 `D:\lzy\project\kv_pool\dongguan\request_qwen3_0_6b.sh`，容器内 `/workspace/user_id/scripts/request_qwen3_0_6b.sh`，写入方式与第 4 节一致：

```bash
cat > /workspace/user_id/scripts/request_qwen3_0_6b.sh <<'EOF'
#!/bin/bash
# 向本机 Qwen3-0.6B 服务发送一次 chat 请求

export PORT=${PORT:-8000}

curl -sS "http://127.0.0.1:${PORT}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
      "model": "qwen3-0.6b",
      "messages": [
          {"role": "user", "content": "Give me a short introduction to large language models."}
      ],
      "temperature": 0.6,
      "top_p": 0.95,
      "top_k": 20,
      "max_completion_tokens": 1024
  }'

echo
EOF
chmod +x /workspace/user_id/scripts/request_qwen3_0_6b.sh
```

使用要点：

- `model` 必须与启动脚本的 `--served-model-name` 一致（`qwen3-0.6b`）
- 默认请求 `127.0.0.1:8000`，端口不同时用 `PORT=xxxx` 覆盖
- 运行：`bash /workspace/user_id/scripts/request_qwen3_0_6b.sh`

## 6. AISBench 安装

本地 `D:\lzy\project\kv_pool\dongguan\install_ais_bench.sh`，容器内 `/workspace/user_id/scripts/install_ais_bench.sh`：

```bash
mkdir -p /workspace/user_id/scripts
cat > /workspace/user_id/scripts/install_ais_bench.sh <<'EOF'
#!/bin/bash
# AISBench 安装（Ascend 容器实测流程：venv + /workspace 缓存）

set -e

CODE_DIR=${CODE_DIR:-/workspace/user_id/code}
VENV_DIR=${VENV_DIR:-/workspace/user_id/venvs/aisbench}
PIP_CACHE_DIR=${PIP_CACHE_DIR:-/workspace/user_id/.pip-cache}
TMPDIR=${TMPDIR:-/workspace/user_id/tmp}
PIP_INDEX=${PIP_INDEX:-https://repo.huaweicloud.com/repository/pypi/simple}
PIP_HOST=${PIP_HOST:-repo.huaweicloud.com}

# 0. 版本要求：Python 3.10 / 3.11 / 3.12；pip3 指向 3.12，这里统一用 3.10
/usr/bin/python3 -V

# 1. 取代码（国内优先 gitee 镜像，github 主仓）
mkdir -p "$CODE_DIR"
cd "$CODE_DIR"
if [ ! -d benchmark ]; then
    git clone https://gitee.com/aisbench/benchmark.git
    # 或 git clone https://github.com/AISBench/benchmark.git
fi

# 2. venv 放 /workspace（根分区仅 5G，装不下 torch 的 CUDA 依赖）
# 精简镜像缺 ensurepip，venv 会创建失败，先补 python3.10-venv
if ! /usr/bin/python3 -c "import ensurepip" >/dev/null 2>&1; then
    apt-get update
    apt-get install -y python3.10-venv
fi
if [ ! -x "$VENV_DIR/bin/pip" ]; then
    rm -rf "$VENV_DIR"
    /usr/bin/python3 -m venv "$VENV_DIR"
fi
source "$VENV_DIR/bin/activate"

# 新容器默认直连 PyPI 很慢（files.pythonhosted.org 超时），固定走镜像
export PIP_INDEX_URL="$PIP_INDEX"
export PIP_TRUSTED_HOST="$PIP_HOST"
export PIP_DEFAULT_TIMEOUT=60
export PIP_RETRIES=10
export PIP_CACHE_DIR TMPDIR
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"

# 3. 安装本体与依赖（setuptools 需 >=64 支持 PEP 660，且 <81 保留 pkg_resources）
pip install -U pip wheel
pip install "setuptools>=64,<81"
cd "$CODE_DIR/benchmark"
pip install "pandas==1.5.3" "numpy==1.26.4"
pip install -e . --use-pep517 --no-build-isolation
pip install -r requirements/api.txt
# pip install -r requirements/extra.txt   # 需要 extra 能力时再装

# 4. 验证（发行包名 ais_bench_benchmark，导入名 ais_bench）
python -c "import ais_bench; print(ais_bench.__file__)"
ais_bench --help

echo "安装完成，使用前先激活环境：source $VENV_DIR/bin/activate"
EOF
chmod +x /workspace/user_id/scripts/install_ais_bench.sh
```

脚本包含克隆、venv 创建、依赖安装与验证，可重复执行。

已遇到的问题：

- 容器根分区仅 5G，torch 及 CUDA 依赖约 5G，必须把 venv 和缓存放到 `/workspace`
- 系统 `/usr/bin/python3` 为 3.10.12，`pip3` 绑定的是 3.12.16，两者不要混用；3.10 精简镜像无 ensurepip，需装 `python3.10-venv`
- 新建容器没有 pip.conf 时，pip 22 直连 `files.pythonhosted.org`（约 4 kB/s）会超时，脚本内固定 `PIP_INDEX_URL` 并设置 `PIP_DEFAULT_TIMEOUT`、`PIP_RETRIES`
- pandas<2.0.0 没有 cp312 的 wheel，只能用 3.10 安装
- setuptools 低于 64 不支持 PEP 660，`pip install -e` 会报缺少 `build_editable`；venv 自带的 59.6.0 会满足 `setuptools<81` 但导致该错误，必须用 `setuptools>=64,<81`
- setuptools 81 起移除 `pkg_resources`，运行 `ais_bench` 会报 `ModuleNotFoundError: No module named 'pkg_resources'`，因此上限需 `<81`
- 长脚本通过终端 heredoc 粘贴可能被截断或串行，建议用 VS Code Remote-SSH 直接编辑容器内文件，或粘贴后先 `bash -n` 校验
- pip.conf 中的 index-url 若被反引号包裹，会表现为 `from versions: none`
- 脚本内有 `cd benchmark/`，需在 `benchmark` 的上级目录执行

## 7. 数据集下载

数据集目录 `/workspace/user_id/datasets`，使用 ModelScope（数据集下载 CLI 可用，模型下载 CLI 不可用）：

```bash
mkdir -p /workspace/user_id/datasets
cd /workspace/user_id/datasets

modelscope download --dataset vllm-ascend/GSM8K-in2048-bs8000-qwen3
modelscope download --dataset vllm-ascend/gsm8k-lite

# 默认落盘在 /root/.cache/modelscope/hub/datasets，根分区仅 5G，需立即移到 /workspace
mv /root/.cache/modelscope/hub/datasets/vllm-ascend/GSM8K-in2048-bs8000-qwen3 .
mv /root/.cache/modelscope/hub/datasets/vllm-ascend/gsm8k-lite .
```

数据集内容：

| 数据集 | 文件 |
| --- | --- |
| GSM8K-in2048-bs8000-qwen3 | `train.jsonl`、`test.jsonl`、`GSM8K-in2048-bs8000.jsonl`（约 60.9 MB） |
| gsm8k-lite | `train.jsonl`、`test.jsonl`、`gsm8k-lite.jsonl`（约 17.6 KB） |

最终目录：

```bash
ls /workspace/user_id/datasets
# GSM8K-in2048-bs8000-qwen3  gsm8k-lite
```

注意：下载路径默认在 `/root/.cache`，若不移动会占用根分区（仅 5G）；数据集可用 `modelscope download --dataset`，模型仍需用第 3 节的 `snapshot_download` Python 接口。

## 8. AISBench 精度评估（Qwen3-0.6B）

### 8.1 准备数据集

`gsm8k-lite` 用于精度测试，`GSM8K-in2048-bs8000-qwen3` 用于性能测试：

```bash
cd /workspace/user_id/code/benchmark/ais_bench/datasets
mkdir -p gsm8k
cp /workspace/user_id/datasets/gsm8k-lite/* gsm8k/
```

### 8.2 修改模型配置

配置文件：`/workspace/user_id/code/benchmark/ais_bench/benchmark/configs/models/vllm_api/vllm_api_general_chat.py`

| 参数 | 值 |
| --- | --- |
| `path` | `/workspace/user_id/weight/Qwen3-0.6B` |
| `model` | `qwen3-0.6b`（与 `--served-model-name` 一致） |
| `host_ip` | `127.0.0.1` |
| `host_port` | `8000` |
| `max_out_len` | `1024` |
| `batch_size` | `16` |

采样参数与模型 `generation_config.json` 保持一致：

```python
generation_kwargs=dict(
    temperature=0.6,
    top_k=20,
    top_p=0.95,
    ignore_eos=False,
)
```

### 8.3 执行精度评估

```bash
source /workspace/user_id/venvs/aisbench/bin/activate
export WORKING_DIR=/workspace/user_id/result
mkdir -p "$WORKING_DIR"
cd "$WORKING_DIR"
ais_bench --models vllm_api_general_chat \
  --datasets gsm8k_gen_0_shot_cot_chat_prompt.py \
  --dump-eval-details --merge-ds
```

不要在其他目录下运行，尤其 `/workspace/shared_assets` 为只读，`ais_bench` 创建 `outputs` 会报 `OSError: [Errno 30] Read-only file system`。

结果写入 `$WORKING_DIR/outputs/default/<timestamp>/summary/`。Qwen3-0.6B 在 gsm8k-lite 上实测 `accuracy 43.75`，仅用于验证链路。

前提：服务已启动，`curl -s http://127.0.0.1:8000/v1/models` 返回 `qwen3-0.6b`。

## 9. AISBench 性能评估（Qwen3-0.6B）

### 9.1 准备定长数据集

性能测试读取 `ais_bench/datasets/gsm8k/test.jsonl`，用 2048 长度的定长数据集覆盖：

```bash
mkdir -p /workspace/user_id/code/benchmark/ais_bench/datasets/gsm8k
cp /workspace/user_id/datasets/GSM8K-in2048-bs8000-qwen3/GSM8K-in2048-bs8000.jsonl \
   /workspace/user_id/code/benchmark/ais_bench/datasets/gsm8k/test.jsonl

# 缺少 train.jsonl 会校验报错，内容不会被读取，直接复制一份
cp /workspace/user_id/code/benchmark/ais_bench/datasets/gsm8k/test.jsonl \
   /workspace/user_id/code/benchmark/ais_bench/datasets/gsm8k/train.jsonl
```

### 9.2 修改模型配置

配置文件：`/workspace/user_id/code/benchmark/ais_bench/benchmark/configs/models/vllm_api/vllm_api_stream_chat.py`（性能测试必须用 stream_chat）

| 参数 | 值 |
| --- | --- |
| `path` | `/workspace/user_id/weight/Qwen3-0.6B` |
| `model` | `qwen3-0.6b` |
| `host_ip` | `127.0.0.1` |
| `host_port` | `8000` |
| `max_out_len` | `1024` |
| `batch_size` | `16` |
| `generation_kwargs` | `temperature=0.6`、`ignore_eos=True` |

`ignore_eos=True` 用于忽略结束符，保证生成到 `max_out_len`；精度测试的配置（`vllm_api_general_chat.py`）保持 `ignore_eos=False`。

### 9.3 执行性能评估

```bash
source /workspace/user_id/venvs/aisbench/bin/activate
mkdir -p /workspace/user_id/result_per
export WORKING_DIR=/workspace/user_id/result_per
cd "$WORKING_DIR"
ais_bench --models vllm_api_stream_chat \
  --datasets gsm8k_gen_0_shot_cot_str_perf.py \
  --summarizer default_perf \
  --mode perf --num-prompts 64 --debug
```

### 9.4 实测结果

条件：Qwen3-0.6B、单卡、`--max-num-seqs 64`、`--max-model-len 8192`、并发 16、64 条请求、输入约 2056 token、输出 1024 token。

| 指标 | 数值 |
| --- | --- |
| E2EL（平均 / P99） | 7515.5 ms / 7703.2 ms |
| TTFT（平均 / P99） | 89.0 ms / 262.4 ms |
| TPOT（平均） | 7.26 ms |
| Output Token Throughput | 2177.2 token/s |
| Total Token Throughput | 6547.9 token/s |
| Request Throughput | 2.13 req/s |
| 失败请求 | 0 |

结果文件在 `$WORKING_DIR/outputs/default/<timestamp>/performances/vllm-api-stream-chat/`，含 `*_plot.html`、`*_rps_distribution_plot_with_actual_rps.html` 与 h5 明细。
