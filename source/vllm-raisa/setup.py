# Copyright (c) 2026 TsingMicro Technologies Co., Ltd. All rights reserved.
# This file is a part of the vllm-raisa project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

import os
import sys
import logging
from setuptools import find_packages, setup
from setuptools.command.build_ext import build_ext
from setuptools.command.install import install
#from setuptools_scm import get_version

ROOT_DIR = os.path.dirname(__file__)
logger = logging.getLogger(__name__)


class cmake_build_ext(build_ext):

    def build_extensions(self) -> None:
        return

    def run(self):
        # First, run the standard build_ext command to compile the extensions
        super().run()


class custom_install(install):

    def run(self):
        self.run_command("build_ext")
        install.run(self)

VERSION = "0.20.2"

ext_modules = []


def get_path(*filepath) -> str:
    return os.path.join(ROOT_DIR, *filepath)


#def read_readme() -> str:
#    """Read the README file if present."""
#    p = get_path("README.md")
#    if os.path.isfile(p):
#        with open(get_path("README.md"), encoding="utf-8") as f:
#            return f.read()
#    else:
#        return ""

cmdclass = {"build_ext": cmake_build_ext, "install": custom_install}

setup(
    name="vllm_raisa",
    # Follow:
    # https://packaging.python.org/en/latest/specifications/version-specifiers
    version=VERSION,
    author="vLLM-Raisa team",
    license="Apache 2.0",
    description=("vLLM Raisa backend plugin"),
    #long_description=read_readme(),
    #long_description_content_type="text/markdown",
    classifiers=[
        "Programming Language :: Python :: 3.10",
        "License :: OSI Approved :: Apache Software License",
        "Intended Audience :: Developers",
        "Intended Audience :: Information Technology",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Information Analysis",
    ],
    packages=find_packages(),
    python_requires="~=3.10",
    #install_requires=get_requirements(),
    ext_modules=ext_modules,
    cmdclass=cmdclass,
    extras_require={},
    entry_points={
        "vllm.platform_plugins": ["raisa = vllm_raisa:register"],
        "vllm.general_plugins":
        ["raisa_enhanced_model = vllm_raisa:register_model"],
    },
)
