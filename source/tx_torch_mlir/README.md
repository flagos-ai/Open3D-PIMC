# TX_Torch_MLIR

The TX_Torch_MLIR project aims to provide tx8 compiler support from the [PyTorch](https://pytorch.org) ecosystem to the MLIR ecosystem.

## 环境要求

安装build-requirements.txt
pip install -r build-requirements.txt

## 快速构建
获取llvm版本 21.1.0

需要先构建llvm，将构建结果放到路径externals/llvm_build/build

llvm编译配置如下：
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

```shell
# 0. 编译
source scripts/regression_front.sh
build_torch_mlir_front

# 1. 增量编译（二次构建用 ninja 更快）
cd build && ninja
```

## pipeline
```shell
./build/bin/torch-mlir-opt --mlir-print-ir-before-all --torch-to-tx8be-backend-pipeline ./test/Conversion/basic.mlir
```
## build wheel
```shell
TORCH_MLIR_PYTHON_PACKAGE_VERSION=0.0.1 python setup.py bdist_wheel
pip install dist/tx_torch_mlir-0.0.1-cp310-cp310-linux_x86_64.whl
```
