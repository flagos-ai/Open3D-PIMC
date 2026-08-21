# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""raisa_inductor.runtime - compiled C++ runtime for rcs2."""
import os
import sys

_runtime_dir = os.path.dirname(os.path.abspath(__file__))

# Find the directory containing the compiled .so files.
# In a whl install, they are in _runtime_dir itself.
# In editable/develop mode, they are in runtime/rcs2/build/ (the CMake output dir).
_so_dir = _runtime_dir
if not os.path.exists(os.path.join(_runtime_dir, "libruntime.so")):
    _dev_dir = os.path.realpath(
        os.path.join(_runtime_dir, "..", "..", "runtime", "rcs2", "build")
    )
    if os.path.exists(os.path.join(_dev_dir, "libruntime.so")):
        _so_dir = _dev_dir

# Preload libruntime.so so txruntime can find it at import time
_libruntime = os.path.join(_so_dir, "libruntime.so")
if os.path.exists(_libruntime):
    import ctypes

    ctypes.CDLL(_libruntime, mode=ctypes.RTLD_GLOBAL)

# Add so_dir to sys.path so `import txruntime` works
if _so_dir not in sys.path:
    sys.path.insert(0, _so_dir)

# Re-export as a package attribute so `from raisa_inductor.runtime import txruntime` works
import txruntime  # noqa: E402


def get_runtime_dir() -> str:
    """Return the absolute path to the rcs2 runtime root directory.

    This directory contains compile.sh and other runtime scripts.
    """
    # Scripts may be symlinked from runtime/rcs2/scripts/
    scripts_dir = os.path.join(_runtime_dir, "scripts")
    if os.path.islink(scripts_dir):
        return os.path.realpath(scripts_dir + "/..")
    # In whl install, scripts/ is a real directory inside _runtime_dir
    return _runtime_dir
