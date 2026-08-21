#!/bin/bash
# 格式化已暂存（即将被 commit）的文件，并将格式化结果重新暂存。
# 只格式化 staged 文件，不碰工作区其他修改过的文件。
# 作为 pre-commit hook 使用。

set -e

# black 可能不在 hook 环境的 PATH 里（conda env 未激活），
# 从 pre-commit hook 安装时写入的 INSTALL_PYTHON 动态读取解释器，保证 hook 总能找到工具
if command -v black >/dev/null 2>&1; then
  BLACK=(black)
else
  INSTALL_PYTHON=$(grep '^INSTALL_PYTHON=' .git/hooks/pre-commit 2>/dev/null | cut -d= -f2)
  if [ -n "$INSTALL_PYTHON" ] && [ -x "$INSTALL_PYTHON" ]; then
    BLACK=("$INSTALL_PYTHON" -m black)
  else
    echo "error: black not found (PATH and .git/hooks/pre-commit)" >&2
    exit 1
  fi
fi

# 获取已暂存且本次被提交的文件列表（排除 externals/ 和 build/）
STAGED_FILES=$(git diff --cached --name-only --diff-filter=ACM --line-prefix=)

if [ -z "$STAGED_FILES" ]; then
    exit 0
fi

HAS_CHANGES=0

# ---- C++ 文件：clang-format ----
CXX_FILES=$(echo "$STAGED_FILES" | grep -E '\.(c|cpp|cxx|cc|h|hh|hpp|hxx)$' \
    | grep -v '^externals/' | grep -v '^build/' || true)

if [ -n "$CXX_FILES" ]; then
    echo "$CXX_FILES" | tr '\n' '\0' | xargs -0 clang-format -i --style=file
    # pre-commit 框架会自动重新暂存修改的文件（通过 $PRE_COMMIT 变量检测）
    if [ -z "$PRE_COMMIT" ]; then
        echo "$CXX_FILES" | tr '\n' '\0' | xargs -0 git add
    fi
    HAS_CHANGES=1
fi

# ---- Python 文件：black ----
PY_FILES=$(echo "$STAGED_FILES" | grep -E '\.py$' \
    | grep -v '^externals/' | grep -v '^build/' || true)

if [ -n "$PY_FILES" ]; then
    echo "$PY_FILES" | tr '\n' '\0' | xargs -0 "${BLACK[@]}" --safe --quiet
    # pre-commit 框架会自动重新暂存修改的文件
    if [ -z "$PRE_COMMIT" ]; then
        echo "$PY_FILES" | tr '\n' '\0' | xargs -0 git add
    fi
    HAS_CHANGES=1
fi

if [ "$HAS_CHANGES" -eq 1 ]; then
    echo "✓ 已格式化并重新暂存本次提交的文件"
fi
