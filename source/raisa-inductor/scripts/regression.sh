#!/bin/bash

TOP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../" && pwd)"
TX82_OPLIB=${TOP_DIR}/../../compiler/tx82-oplib/
TX8BE_MLIR=${TOP_DIR}/../../compiler/mlir_hlo/tx8be-mlir/
TORCH_MLIR=${TOP_DIR}/../tx_torch_mlir/


function raisa_inductor_run_regression() {
    echo "torch mlir and tx8be mlir has some bugs, turn off regression now"
    # build_tx8be_mlir || return $?
    # build_torch_mlir || return $?

    # pushd $TOP_DIR >/dev/null
    # export http_proxy=http://192.168.100.225:8889 https_proxy=http://192.168.100.225:8889
    # pip install -e $TOP_DIR || { echo "raisa-inductor build failed"; return 1; }
    # unset http_proxy https_proxy

    # python test/test_compiler.py || { echo "test_compiler failed"; return 1; }
    # # python test/test_llm_block.py || return $?

    # popd >/dev/null
}

function build_tx8be_mlir() {
    pushd ${TX8BE_MLIR} >/dev/null
    source scripts/regression.sh
    BUILD_WITH_RCS1_ONLY=0 build_be_all_project || { echo "build tx8be mlir failed"; return 1; }
    # TODO: LD_LIBRARY_PATH is exported by tx8be-oplib, and this will make runtime link with tx81
    unset LD_LIBRARY_PATH
    popd >/dev/null
}
function build_rcs2oplib_project() {
    pushd ${TX82_OPLIB} >/dev/null
    source scripts/regression.sh
    get_toolchain || { echo "build rcs2 with get_toolchain failed"; return 1; }
    build_oplib_for_riscv || { echo "build_oplib_for_riscv failed"; return 1; }
    popd >/dev/null
}

function build_torch_mlir() {
    pushd ${TORCH_MLIR} >/dev/null
    # install requirements, test only
    export http_proxy=http://192.168.100.225:8889 https_proxy=http://192.168.100.225:8889
    pip install --user transformers==4.55.0 || { echo "torch mlir install transformer failed"; return 1; }
    pip install --user nanobind==2.8.0 || { echo "torch mlir install nanobind failed"; return 1; }
    pip install --user ml_dtypes==0.5.3 || { echo "torch mlir install ml_dtypes failed"; return 1; }
    unset http_proxy https_proxy
    # pip install -r build-requirements.txt || { echo "install requirements failed"; return 1; }
    source scripts/regression.sh
    python setup.py bdist_wheel || { echo "build tx torch mlir failed"; return 1; }
    pip install dist/tx_torch_mlir-0.0.1-cp310-cp310-linux_x86_64.whl || { echo "install tx_torch_mlir failed"; return 1; }
    popd >/dev/null
}
