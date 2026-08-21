# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Also available under a BSD-style license. See LICENSE.

# Script for generating the torch-mlir wheel.
# ```
# $ python setup.py bdist_wheel
# ```
# Environment variables you are probably interested in:
#
#   TORCH_MLIR_PYTHON_PACKAGE_VERSION:
#       specify the version of torch-mlir, for example, this can be "20220330.357"
#       for a snapshot release on 2022-03-30 with build number 357.
#
#   TORCH_MLIR_ENABLE_LTC:
#       enables the Lazy Tensor Core Backend
#
#   LLVM_INSTALL_DIR:
#       build the project *out-of-tree* using the built LLVM install
#
#   CMAKE_BUILD_TYPE:
#       specify the build type: DEBUG/RelWithDebInfo/Release
#
#   TORCH_MLIR_CMAKE_BUILD_DIR:
#       specify the cmake build directory
#
#   TORCH_MLIR_CMAKE_ALREADY_BUILT:
#       the `TORCH_MLIR_CMAKE_BUILD_DIR` directory has already been compiled,
#       and the CMake compilation process will not be executed again.
#       On CIs, it is often advantageous to re-use/control the CMake build directory.
#
#   MAX_JOBS:
#       maximum number of compile jobs we should use to compile your code
#
# It is recommended to build with Ninja and ccache. To do so, set environment
# variables by prefixing to above invocations:
# ```
# CMAKE_GENERATOR=Ninja CMAKE_C_COMPILER_LAUNCHER=ccache CMAKE_CXX_COMPILER_LAUNCHER=ccache
# ```
#
# Implementation notes:
# The contents of the wheel is just the contents of the `python_packages`
# directory that our CMake build produces. We go through quite a bit of effort
# on the CMake side to organize that directory already, so we avoid duplicating
# that here, and just package up its contents.
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import multiprocessing

from distutils.command.build import build as _build
from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext
from setuptools.command.build_py import build_py

if "develop" in sys.argv:
    print("Warning: The setup.py script is only used for building the wheel package.")
    print(
        "For initializing the development environment,"
        "please use the cmake commands introduced in the docs/development.md."
    )
    sys.exit(1)


def _check_env_flag(name: str, default=None) -> bool:
    return str(os.getenv(name, default)).upper() in ["ON", "1", "YES", "TRUE", "Y"]


PACKAGE_VERSION = os.getenv("TORCH_MLIR_PYTHON_PACKAGE_VERSION", "0.0.1")

# If true, not enable LTC build by default
TORCH_MLIR_ENABLE_LTC = _check_env_flag("TORCH_MLIR_ENABLE_LTC", False)
TORCH_MLIR_ENABLE_ONLY_MLIR_PYTHON_BINDINGS = _check_env_flag(
    "TORCH_MLIR_ENABLE_ONLY_MLIR_PYTHON_BINDINGS", True
)
LLVM_INSTALL_DIR = os.getenv("LLVM_INSTALL_DIR", None)
LLVM_DIR = os.getenv("LLVM_DIR", None)
SRC_DIR = pathlib.Path(__file__).parent.absolute()
CMAKE_BUILD_TYPE = os.getenv("CMAKE_BUILD_TYPE", "Release")

TORCH_MLIR_CMAKE_ALREADY_BUILT = _check_env_flag(
    "TORCH_MLIR_CMAKE_ALREADY_BUILT", False
)
TORCH_MLIR_CMAKE_BUILD_DIR = os.getenv("TORCH_MLIR_CMAKE_BUILD_DIR")
MAX_JOBS = os.getenv("MAX_JOBS", str(multiprocessing.cpu_count()))


# Build phase discovery is unreliable. Just tell it what phases to run.
class CustomBuild(_build):
    def initialize_options(self):
        _build.initialize_options(self)
        # Make setuptools not steal the build directory name,
        # because the mlir c++ developers are quite
        # used to having build/ be for cmake
        self.build_base = "setup_build"

    def run(self):
        self.run_command("build_py")
        self.run_command("build_ext")
        self.run_command("build_scripts")


class CMakeBuild(build_py):
    def cmake_build(self, cmake_build_dir):
        # 使用预编译 LLVM（由 LLVM_DIR 或 LLVM_INSTALL_DIR 环境变量指定）
        llvm_dir = LLVM_DIR or LLVM_INSTALL_DIR
        if not llvm_dir:
            print("Error: LLVM_DIR 或 LLVM_INSTALL_DIR 环境变量必须设置")
            print(
                "       请先 source scripts/regression.sh，或设置 LLVM_DIR 指向后端预编译 LLVM"
            )
            sys.exit(1)

        os.makedirs(cmake_build_dir, exist_ok=True)

        # Set up pybind11 and nanobind directories if available
        pybind11_dir = ""
        nanobind_dir = ""
        try:
            pybind11_dir = subprocess.check_output(
                ["pybind11-config", "--cmakedir"], text=True
            ).strip()
            os.environ["pybind11_DIR"] = pybind11_dir
        except (subprocess.CalledProcessError, FileNotFoundError):
            print("Warning: pybind11-config not found")

        try:
            nanobind_dir = subprocess.check_output(
                [sys.executable, "-m", "nanobind", "--cmake_dir"], text=True
            ).strip()
            os.environ["nanobind_DIR"] = nanobind_dir
        except (subprocess.CalledProcessError, FileNotFoundError):
            print("Warning: nanobind not found")

        torch_mlir_build_args = [
            f"cmake",
            f"-G",
            f"Ninja",
            f"..",
            f"-DMLIR_ENABLE_ASSERTIONS=ON",
            f"-DLLVM_ENABLE_PROJECTS=mlir",
            f"-DLLVM_DIR={llvm_dir}",
        ]
        if pybind11_dir:
            torch_mlir_build_args.append(f"-Dpybind11_DIR={pybind11_dir}")
        if nanobind_dir:
            torch_mlir_build_args.append(f"-Dnanobind_DIR={nanobind_dir}")
        try:
            subprocess.check_call(torch_mlir_build_args, cwd=cmake_build_dir)
        except subprocess.CalledProcessError as e:
            print("CMake configuration failed with\n", e)
            print("debug by follow cmake command:")
            sys.exit(e.returncode)

        # Build specific targets
        torch_mlir_targets = [
            "TorchMLIRTorchDialect",
            "TorchMLIRTorchUtils",
            "TorchMLIRTorchConversionDialect",
            "MLIRShapeInferenceOpInterface",
            "TX8MLIRTx8beDialect",
            "TorchMLIRInitAll",
            "TorchMLIRCAPI",
            # "TorchMLIRTorchPassIncGen
            "TorchMLIRConversionPasses",
            "TorchMLIRPythonModules",
            # "tx8be-build-test",
            # "torch-mlir-capi-torch-test
            "torch-mlir-opt",
            # "check-torch-mlir",
        ]

        for target in torch_mlir_targets:
            print(f"Building {target}...")
            cmake_build_args = [
                f"ninja",
                f"{target}",
            ]
            try:
                subprocess.check_call(cmake_build_args, cwd=cmake_build_dir)
            except subprocess.CalledProcessError as e:
                print(f"Building {target} failed with\n", e)
                print("debug by follow cmake command:")
                sys.exit(e.returncode)

        print(f"cmake config: {' '.join(torch_mlir_build_args)}")
        print(f"cmake workspace: {cmake_build_dir}")

    def run(self):
        target_dir = self.build_lib
        cmake_build_dir = str(SRC_DIR / "build")
        print(f"{target_dir=}")
        print(f"{cmake_build_dir=}")

        self.cmake_build(cmake_build_dir)

        python_package_dir = str(SRC_DIR / "build" / "python_packages" / "torch_mlir")
        if os.path.exists(target_dir):
            shutil.rmtree(target_dir, ignore_errors=False, onerror=None)

        shutil.copytree(python_package_dir, target_dir, symlinks=False)

        # get commit id and write it into _version.py
        try:
            commit = subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
                cwd=os.path.dirname(__file__),
            ).stdout.strip()
        except Exception:
            commit = "unknown"
        # write into build_lib, and do not change source code
        version_path = os.path.join(self.build_lib, "torch_mlir", "_version.py")
        with open(version_path, "w") as f:
            f.write(f'__commit__ = "{commit}"\n')

        # Update PYTHONPATH for testing
        os.environ["PYTHONPATH"] = f"{target_dir}:{os.environ.get('PYTHONPATH', '')}"
        print(f"Updated PYTHONPATH: {os.environ['PYTHONPATH']}")


class CMakeExtension(Extension):
    def __init__(self, name, sourcedir=""):
        Extension.__init__(self, name, sources=[])
        self.sourcedir = os.path.abspath(sourcedir)


class NoopBuildExtension(build_ext):
    def build_extension(self, ext):
        pass


with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()


# Requires and extension modules depend on whether building PyTorch
# extensions.
INSTALL_REQUIRES = [
    "numpy",
    "packaging",
]
EXT_MODULES = [
    CMakeExtension("torch_mlir._mlir_libs._torchMlir"),
]
NAME = "tx-torch-mlir"

setup(
    name=NAME,
    version=f"{PACKAGE_VERSION}",
    author="TX_TORCH_MLIR Team ",
    description="First-class interop between PyTorch and MLIR",
    long_description=long_description,
    long_description_content_type="text/markdown",
    include_package_data=True,
    cmdclass={
        "build": CustomBuild,
        "built_ext": NoopBuildExtension,
        "build_py": CMakeBuild,
    },
    ext_modules=EXT_MODULES,
    python_requires=">=3.8",
    install_requires=INSTALL_REQUIRES,
    extras_require={
        "onnx": [
            "onnx>=1.15.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "torch-mlir-opt = torch_mlir.tools.opt.__main__:main",
        ],
    },
    zip_safe=False,
)
