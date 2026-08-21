# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import glob
import os
import shutil
import subprocess
from pathlib import Path

from setuptools import setup, find_packages
from setuptools.command.build_py import build_py


class BuildPy(build_py):
    """build_py that compiles C++ runtime via CMake and copies .so into the wheel."""

    def run(self):
        super().run()
        src_dir = Path(__file__).parent / "runtime" / "rcs2"
        build_dir = src_dir / "build"
        subprocess.run(f"rm -r {build_dir}", shell=True)

        try:
            subprocess.check_call(
                [
                    "cmake",
                    f"-S{src_dir}",
                    f"-B{build_dir}",
                    "-DUSING_CMODEL=ON",
                ]
            )
        except subprocess.CalledProcessError as e:
            print(f"build rcs2 runtime failed {e.returncode}")
            print(f"{e.stderr}")

        try:
            subprocess.check_call(
                [
                    "cmake",
                    "--build",
                    str(build_dir),
                    "-j",
                    str(os.cpu_count() or 2),
                ]
            )
        except subprocess.CalledProcessError as e:
            print(f"build rcs2 runtime failed {e.returncode}")
            print(f"{e.stderr}")

        # Copy compiled .so from cmake build dir into the wheel's runtime package
        pkg_runtime_dir = os.path.join(self.build_lib, "raisa_inductor", "runtime")
        os.makedirs(pkg_runtime_dir, exist_ok=True)

        for so_file in glob.glob(str(build_dir / "*.so")):
            shutil.copy2(so_file, pkg_runtime_dir)

        # generate version infos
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
        version_path = os.path.join(self.build_lib, "raisa_inductor", "_version.py")
        with open(version_path, "w") as f:
            f.write(f'__commit__ = "{commit}"\n')


setup(
    name="raisa-inductor",
    version="0.1.0",
    description="Raisa inductor for torch customer compiler's backend",
    packages=find_packages(include=["raisa_inductor", "raisa_inductor.*"])
        + ["raisa_inductor.runtime"],
    package_dir={
        "raisa_inductor": "raisa_inductor",
        "raisa_inductor.runtime": "runtime/rcs2",
    },
    package_data={
        "raisa_inductor.runtime": [
            "scripts/*",
        ],
    },
    python_requires=">=3.8",
    install_requires=[
        "torch==2.12.0",
    ],
    cmdclass={
        "build_py": BuildPy,
    },
    entry_points={
        "torch_dynamo_backends": [
            "raisa_backend = raisa_inductor.compiler:raisa_inductor",
        ]
    },
)
