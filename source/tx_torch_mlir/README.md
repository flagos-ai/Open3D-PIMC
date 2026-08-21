# TX_Torch_MLIR

The TX_Torch_MLIR project aims to provide compiler support from the [PyTorch](https://pytorch.org) ecosystem to the MLIR ecosystem.

## Requirements

Install dependencies from `build-requirements.txt`:

```
pip install -r build-requirements.txt
```

## Quick Build

Obtain LLVM 21.1.0.

Build LLVM first, and place the build output at `externals/llvm_build/build`.

LLVM CMake configuration:

```
cmake -G Ninja ../llvm \
    -DLLVM_ENABLE_PROJECTS="llvm;mlir;clang;clang-tools-extra" \
    -DMLIR_ENABLE_BINDINGS_PYTHON=ON  \
    -DLLVM_TARGETS_TO_BUILD="host" \
    -DCMAKE_BUILD_TYPE=${BUILD_FLAG} \
    -DPython3_EXECUTABLE=$(which python3) \
    -DLLVM_ENABLE_ABI_BREAKING_CHECKS=OFF \
    -DLLVM_ENBALE_THREADS=1 \
    -DLLVM_ENABLE_ASSERTIONS=OFF \
    -DLLVM_ENABLE_RTTI=ON \
    -DLLVM_ENABLE_EH=ON
```

```shell
# 0. Build
source scripts/regression_front.sh
build_torch_mlir_front

# 1. Incremental build (ninja is faster for subsequent builds)
cd build && ninja
```

## Pipeline

```shell
./build/bin/torch-mlir-opt --mlir-print-ir-before-all --torch-to-tx8be-backend-pipeline ./test/Conversion/basic.mlir
```

## Build Wheel

```shell
TORCH_MLIR_PYTHON_PACKAGE_VERSION=0.0.1 python setup.py bdist_wheel
pip install dist/tx_torch_mlir-0.0.1-cp310-cp310-linux_x86_64.whl
```
