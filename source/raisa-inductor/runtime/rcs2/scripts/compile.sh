#!/bin/bash
MODEL_PATH=${1}
if [ ! -d "$MODEL_PATH" ]; then
    echo "$MODEL_PATH is invalid!"
    exit -1
fi

# Only override toolchain if not already set (e.g., by deb install profile)
# Resolve: system path -> env var -> relative fallback
if [ -z "$RCS_DEVICE_TOOLCHAIN" ]; then
    if command -v riscv64-unknown-linux-musl-clang &> /dev/null; then
        # Toolchain is in system PATH, derive op lib root from compiler location
        LLVM_TOOLCHAIN_PATH=$(dirname "$(dirname "$(which riscv64-unknown-linux-musl-clang)")")
    elif [ -n "$LLVM_TOOLCHAIN_INSTALL_DIR" ] && [ -d "$LLVM_TOOLCHAIN_INSTALL_DIR" ]; then
        LLVM_TOOLCHAIN_PATH="$LLVM_TOOLCHAIN_INSTALL_DIR"
    else
        LLVM_TOOLCHAIN_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/../../../../../compiler/tx82-oplib/extern/tx82-toolchain-linux
    fi
    export RCS_DEVICE_TOOLCHAIN=${LLVM_TOOLCHAIN_PATH}
fi

# Resolve SDK: system path -> env var -> derive from toolchain -> relative fallback
# kernel.cmake uses RCS_DEVICE_SDK for include/, lib/, and librcs2_oplib.so
if [ -z "$RCS_DEVICE_SDK" ]; then
    if ldconfig -p 2>/dev/null | grep -q librcs2_oplib; then
        # SDK installed system-wide (deb), derive root from .so location
        SDK_LIB=$(ldconfig -p 2>/dev/null | grep librcs2_oplib.so | head -1 | awk '{print $NF}')
        RCS_DEVICE_SDK=$(dirname "$(dirname "$SDK_LIB")")
    elif [ -n "$TX82_OPLIB_INSTALL_DIR" ] && [ -d "$TX82_OPLIB_INSTALL_DIR" ]; then
        RCS_DEVICE_SDK="$TX82_OPLIB_INSTALL_DIR/"
    else
        # toolchain: tx82-oplib/extern/tx82-toolchain-linux -> SDK: tx82-oplib/release/cmodel
        TX82_OPLIB=$(dirname "$(dirname "$LLVM_TOOLCHAIN_PATH")")
        RCS_DEVICE_SDK=$TX82_OPLIB/release/cmodel
    fi
    export RCS_DEVICE_SDK
fi

if [ ! -d "$RCS_DEVICE_TOOLCHAIN" ]; then
    echo "$RCS_DEVICE_TOOLCHAIN is invalid!"
    exit -2
fi
if [ ! -d "$RCS_DEVICE_SDK" ]; then
    echo "$RCS_DEVICE_SDK is invalid!"
    exit -3
fi
ROOT_PATH=`realpath $(dirname ${BASH_SOURCE[0]})`
CMAKE_FILE=$ROOT_PATH/kernel.cmake
cp $CMAKE_FILE $MODEL_PATH/CMakeLists.txt
cp $ROOT_PATH/stream.inc $MODEL_PATH/../
cmake -S $MODEL_PATH -B $MODEL_PATH/build
cmake --build $MODEL_PATH/build || { echo "elf build failed with ${MODEL_PATH}"; exit 1; }
rm -r $MODEL_PATH/build
rm -r $MODEL_PATH/CMakeLists.txt
rm $MODEL_PATH/../stream.inc
