#!/bin/bash
# set -euo pipefail

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'  # No Color

log_info() { echo -e "${GREEN}[INFO]${NC} $1"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
log_error() { echo -e "${RED}[ERROR]${NC} $1"; }

readonly TX_TORCH_MLIR=$(cd "$(dirname "${BASH_SOURCE[0]}" )" && pwd )/..
readonly PROXY="http://192.168.100.225:8889"

log_info "${TX_TORCH_MLIR}"

# 1. 安装依赖
log_info "pip install build-requirements.txt"
pip uninstall torch torchdistx torchvision torch_xla -y

pip install -r ${TX_TORCH_MLIR}/build-requirements.txt \
    --proxy=${PROXY} \
    -i https://pypi.tuna.tsinghua.edu.cn/simple \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    --trusted-host pypi.tuna.tsinghua.edu.cn

# 2. 构建工程（build_torch_mlir 自动检测并编译后端源码 LLVM）
log_info "source scripts/regression.sh"
cd ${TX_TORCH_MLIR} || { log_error "Failed to cd into ${TX_TORCH_MLIR}"; exit 1; }
source scripts/regression.sh || { log_error "Failed to source regression.sh"; exit 1; }
log_info "${_TX81_BACKEND}"
log_info "build_torch_mlir... "
build_torch_mlir
if [ $? -ne 0 ]; then
    log_error "Error: build_torch_mlir 失败"
    exit 1
fi

# 3. 运行测试
cd ${TX_TORCH_MLIR}/tests/python/layer || { log_error "Failed to cd into tests/python/layer"; exit 1; }
python test_frame.py --op all --tx8be_root "${_TX81_BACKEND}/compiler/mlir_hlo/tx8be-mlir" --seed 0
if [ $? -ne 0 ]; then
    log_error "Error: test all op 失败"
    exit 1
fi
log_info "environments is ok! and op test is ok!"
exit 0
