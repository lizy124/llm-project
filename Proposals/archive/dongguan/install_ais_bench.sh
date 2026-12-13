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
