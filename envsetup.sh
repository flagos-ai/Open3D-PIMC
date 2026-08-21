#/bin/bash

CURRENT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# used for raisa-inductor
export LLVM_TOOLCHAIN_INSTALL_DIR=${CURRENT_DIR}/third_party/llvm-toolchain/
export TX82_OPLIB_INSTALL_DIR=${CURRENT_DIR}/third_party/cmodel/
export TX8BE_MLIR_INSTALL_DIR=${CURRENT_DIR}/third_party/tx8be-mlir/codegen_tool/


export LD_LIBRARY_PATH=${LD_LIBRARY_PATH}:${CURRENT_DIR}/third_party/cmodel/lib/

export SPIKE_LOG_LEVEL=3
