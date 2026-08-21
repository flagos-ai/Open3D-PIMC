#!/bin/bash
set -e

PROXY="http://192.168.100.225:12345"
PYPI_MIRROR="https://pypi.tuna.tsinghua.edu.cn/simple"

echo "=========================================="
echo "  代码格式化环境安装脚本"
echo "=========================================="
echo ""

# 检查 pip 是否可用
if ! command -v pip &> /dev/null; then
    echo "[错误] pip 未找到，请先安装 Python pip"
    exit 1
fi

# 检查 clang-format 是否可用
if ! command -v clang-format &> /dev/null; then
    echo "[警告] 系统未安装 clang-format，C++/C 格式化将不可用"
    echo "  可通过 apt install clang-format 安装"
fi

# ---- 1. 安装工具 ----
echo "[1/3] 安装 pre-commit 框架..."
pip install pre-commit \
    --proxy="$PROXY" \
    -i "$PYPI_MIRROR"

echo "[2/3] 安装 black（Python 格式化器）..."
pip install black \
    --proxy="$PROXY" \
    -i "$PYPI_MIRROR"

# ---- 2. 清理旧的 clean filter 配置（如果存在） ----
if git config filter.fmt-c.clean &>/dev/null; then
    git config --unset filter.fmt-c.clean
    echo "  ✓ 已移除旧的 fmt-c clean filter"
fi
if git config filter.fmt-py.clean &>/dev/null; then
    git config --unset filter.fmt-py.clean
    echo "  ✓ 已移除旧的 fmt-py clean filter"
fi

# ---- 3. 注册 pre-commit hooks ----
echo "[3/3] 注册 pre-commit hooks..."
pre-commit install

# ---- 完成 ----
echo ""
echo "=========================================="
echo "  安装完成！"
echo "=========================================="
echo ""
echo "代码格式化机制（git commit 时触发）："
echo "  C++/C  → clang-format（LLVM 风格）— 仅格式化已暂存文件"
echo "  Python → black（PEP 8）— 仅格式化已暂存文件"
echo "  check-merge-conflict → 检测 <<<<<<< / >>>>>>> 冲突"
echo ""
echo "工作流程："
echo "  git add file.cpp       → 原样暂存（不会自动格式化）"
echo "  git commit -m \"msg\"  → pre-commit 格式化后再提交"
echo ""
echo "注意：clean filter（git add 时格式化）已弃用，改用 pre-commit（commit 时格式化）"
echo "  原因：clean filter 格式化后暂存区与工作区不一致，易产生混淆"
echo ""
echo "其他命令："
echo "  pre-commit run format-staged  手动格式化已暂存文件"
echo "  git commit --no-verify        跳过 pre-commit 检查"
