#!/bin/bash
# regression_front.sh -- 纯前端编译入口，不依赖 tx8be-mlir 后端
# 用法: source scripts/regression_front.sh && build_torch_mlir_front

TORCH_MLIR_PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/..
echo "$TORCH_MLIR_PROJECT_ROOT"

# LLVM/MLIR 使用 externals 下预编译好的 build
export LLVM_DIR="${TORCH_MLIR_PROJECT_ROOT}/externals/llvm_build/build"
export MLIR_DIR="${LLVM_DIR}/lib/cmake/mlir"

#export LLVM_DIR=/login_home/yinle/workspace/llvm-a66376b0-ubuntu-x64
#export MLIR_DIR

echo "LLVM_DIR=$LLVM_DIR"
echo "MLIR_DIR=$MLIR_DIR"

export PYTHONPATH=${TORCH_MLIR_PROJECT_ROOT}/build/python_packages/torch_mlir:${PYTHONPATH}

function build_torch_mlir_front()
{
    pushd ${TORCH_MLIR_PROJECT_ROOT}
        if [ $? -ne 0 ]; then
            echo "Error: 进入目录失败"
            return 1
        fi

        # --- ccache: 加速重复编译 ---
        _ccache_args=()
        if command -v ccache &> /dev/null; then
            export CCACHE_DIR="${CCACHE_DIR:-${TORCH_MLIR_PROJECT_ROOT}/build/.ccache}"
            export CCACHE_MAXSIZE="${CCACHE_MAXSIZE:-10G}"
            export CCACHE_SLOPPINESS="${CCACHE_SLOPPINESS:-pch_defines,time_macros,file_macro}"
            _ccache_args+=("-DCMAKE_C_COMPILER_LAUNCHER=ccache")
            _ccache_args+=("-DCMAKE_CXX_COMPILER_LAUNCHER=ccache")
            echo "ccache: enabled (DIR=${CCACHE_DIR}, MAXSIZE=${CCACHE_MAXSIZE})"
        else
            echo "ccache: not found (install with: sudo apt install ccache)" 1>&2
        fi

        # build 目录已存在时增量编译，首次时创建
        mkdir -p build
        cd build

        if [ $? -ne 0 ]; then
            echo "Error: 创建构建目录失败"
            return 1
        fi

        export pybind11_DIR=$(pybind11-config --cmakedir)
        export nanobind_DIR=$(python -m nanobind --cmake_dir)

        # 查找 llvm-lit
        # _llvm_lit="${LLVM_DIR}/bin/llvm-lit"
        # _cmake_extra=()
        # if [ -f "${_llvm_lit}" ] && [ -x "${_llvm_lit}" ]; then
        #     # llvm-lit 是 cmake 生成的脚本，shebang 可能硬编码了
        #     # /usr/bin/python3.10 等固定路径；若该解释器不存在，则修正为
        #     # /usr/bin/env python3，使其跟随当前 PATH 中的 python3。
        #     if [[ $(head -1 "${_llvm_lit}") =~ ^#!/usr/bin/python[0-9.]+$ ]]; then
        #         sed -i '1s|^#!/usr/bin/python[0-9.]*$|#!/usr/bin/env python3|' "${_llvm_lit}"
        #     fi
        #     _cmake_extra+=("-DLLVM_EXTERNAL_LIT=${_llvm_lit}")
        # else
        #     echo "WARN: llvm-lit 未找到，跳过 LLVM_EXTERNAL_LIT（check-torch-mlir 可能失败）" 1>&2
        # fi
        # unset _llvm_lit

        cmake -G Ninja .. \
            -DMLIR_ENABLE_ASSERTIONS=ON \
            -DPython_EXECUTABLE=$(which python3) \
            -DLLVM_ENABLE_PROJECTS=mlir \
            -DTORCH_MLIR_BUILD_FRONTEND_ONLY=ON \
            "${_ccache_args[@]}" \
            "${_cmake_extra[@]}"

        if [ $? -ne 0 ]; then
            echo "Error: CMake配置失败"
            return 1
        fi

        ninja TorchMLIRTorchDialect
        if [ $? -ne 0 ]; then
            echo "Error: 构建 TorchMLIRTorchDialect 失败"
            return 1
        fi

        ninja TorchMLIRTorchUtils
        ninja TorchMLIRTorchConversionDialect
        ninja MLIRShapeInferenceOpInterface
        ninja TX8MLIRTx8beDialect
        ninja TorchMLIRInitAll
        ninja TorchMLIRCAPI
        ninja TorchMLIRConversionPasses
        ninja TorchMLIRPythonModules
        ninja torch-mlir-opt
        # ninja check-torch-mlir

        if [ $? -ne 0 ]; then
            echo "Error: build_torch_mlir_front 失败"
            return 1
        fi

        cd ..
        export PYTHONPATH=$(cd build && pwd)/python_packages/torch_mlir

        return 0
    popd
}
