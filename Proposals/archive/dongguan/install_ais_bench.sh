#!/bin/bash
set -e

CODE_DIR=${CODE_DIR:-/workspace/user_id/code}
VENV_DIR=${VENV_DIR:-/workspace/user_id/venvs/aisbench}
PIP_CACHE_DIR=${PIP_CACHE_DIR:-/workspace/user_id/.pip-cache}
TMPDIR=${TMPDIR:-/workspace/user_id/tmp}
PIP_INDEX=${PIP_INDEX:-https://repo.huaweicloud.com/repository/pypi/simple}
PIP_HOST=${PIP_HOST:-repo.huaweicloud.com}

/usr/bin/python3 -V

mkdir -p "$CODE_DIR"
cd "$CODE_DIR"
if [ ! -d benchmark ]; then
    git clone https://gitee.com/aisbench/benchmark.git
fi

if ! /usr/bin/python3 -c "import ensurepip" >/dev/null 2>&1; then
    apt-get update
    apt-get install -y python3.10-venv
fi

if [ ! -x "$VENV_DIR/bin/pip" ]; then
    rm -rf "$VENV_DIR"
    /usr/bin/python3 -m venv "$VENV_DIR"
fi
source "$VENV_DIR/bin/activate"

export PIP_INDEX_URL="$PIP_INDEX"
export PIP_TRUSTED_HOST="$PIP_HOST"
export PIP_DEFAULT_TIMEOUT=60
export PIP_RETRIES=10
export PIP_CACHE_DIR
export TMPDIR
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"

pip install -U pip wheel
pip install "setuptools>=64,<81"
cd "$CODE_DIR/benchmark"
pip install "pandas==1.5.3" "numpy==1.26.4"
pip install -e . --use-pep517 --no-build-isolation
pip install -r requirements/api.txt

python -c "import ais_bench; print(ais_bench.__file__)"
ais_bench --help

echo "安装完成，使用前先激活环境：source $VENV_DIR/bin/activate"
