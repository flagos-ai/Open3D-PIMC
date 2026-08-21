# Modifications Copyright (c) 2026 TsingMicro  Technologies Co., Ltd. 
# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Also available under a BSD-style license. See LICENSE.
from enum import Enum
from io import StringIO
import os
import sys
import tempfile
import time
from typing import Union, List

import torch
from .passmanager import PassManager
from .ir import StringAttr

# Same gate that fx.py uses for its [FX_PROGRESS] timings. Setting
# TORCH_MLIR_FX_PROGRESS=1 enables per-step wall-clock prints in the
# lowering pipeline below, so callers can see which stage dominates.
_FX_PROGRESS_ENABLED = os.getenv("TORCH_MLIR_FX_PROGRESS", "1") == "1"


# TORCH_MLIR_FX_PROGRESS=1 时，在关键步骤打印当前进程内存和 swap 用量。
# 读取 /proc/self/status，不依赖外部包。
def _mem_info() -> str:
    """Return a compact memory-usage string for the current process.

    Format: "VSZ=12.3G RSS=5.2G SWAP=1.1G"
    Returns empty string if /proc is not available or the env var is off.
    """
    if not _FX_PROGRESS_ENABLED:
        return ""
    try:
        with open("/proc/self/status") as f:
            data = f.read()
    except (IOError, OSError):
        return ""

    def _kb_to_gib(label: str, line_prefix: str) -> str:
        """Extract '12345678 kB' and format as 'LABEL=11.8G'."""
        for line in data.splitlines():
            if line.startswith(line_prefix):
                parts = line.split()
                if len(parts) >= 2 and parts[-1] == "kB":
                    kib = int(parts[-2])
                    gib = kib / (1024 * 1024)
                    return f"{label}={gib:.1f}G"
        return ""

    parts = [
        _kb_to_gib("VSZ", "VmSize:"),
        _kb_to_gib("RSS", "VmRSS:"),
        _kb_to_gib("SWAP", "VmSwap:"),
    ]
    return " | " + " ".join(p for p in parts if p)


# TORCH_MLIR_REPRO_DEBUG=1 restores the pre-pipeline IR snapshot: the repro
# report then captures the module *before* in-place lowering mutates it, at
# the cost of an always-on serialization. Default is the fast path that only
# serializes when a pass actually fails.
_REPRO_DEBUG_ENABLED = os.getenv("TORCH_MLIR_REPRO_DEBUG", "0") == "1"

_FX_SAVE_MLIR_WHEN_COMPILE_IN_MEMORY = (
    os.getenv("TORCH_MLIR_SAVE_MLIR_WHEN_COMPILE_IN_MEMORY", "0") == "1"
)


# Limit (in elements) above which dense attrs get elided in the repro dump.
# Default 10 keeps weights from blowing up the .mlir file. Override with
# TORCH_MLIR_REPRO_LARGE_ELEMENTS_LIMIT to capture comm_region_id / shapes
# that the elided dump would otherwise lose. Set to a negative value to
# disable elision entirely.
def _resolve_large_elements_limit() -> int:
    raw = os.getenv("TORCH_MLIR_REPRO_LARGE_ELEMENTS_LIMIT")
    if raw is None:
        return 10
    try:
        value = int(raw)
    except ValueError:
        return 10
    return value if value >= 0 else 2**31 - 1


_REPRO_LARGE_ELEMENTS_LIMIT = _resolve_large_elements_limit()


class TensorPlaceholder:
    """A class that represents a formal parameter of a given shape and dtype.

    This class can be constructed explicitly from a shape and dtype:
    ```python
    placeholder = TensorPlaceholder([3, 4], torch.float32)
    ```

    This class can also be constructed from a `torch.Tensor` which is already
    known to be a valid input to the function. In this case, a set of
    dynamic axes are allowed to be specified.
    ```python
    placeholder = TensorPlaceholder.like(torch.ones(3, 4), dynamic_axes=[1])
    # Equivalent to `TensorPlaceholder([3, -1], torch.float32)`
    ```
    """

    def __init__(self, shape: List[int], dtype: torch.dtype):
        """Create a tensor with shape `shape` and dtype `dtype`.

        Args:
            shape: The shape of the tensor. A size of `-1` indicates that the
            dimension has an unknown size.
            dtype: The dtype of the tensor.
        """
        self.shape = shape
        self.dtype = dtype

    @staticmethod
    def like(tensor: torch.Tensor, dynamic_axes: List[int] = None):
        """Create a tensor placeholder that is like the given tensor.

        Args:
            tensor: The tensor to create a placeholder for.
            dynamic_axes: A list of dynamic axes. If specified, the compiled
            module will allow those axes to be any size at runtime.
        """
        if dynamic_axes is None:
            dynamic_axes = []
        shape = []
        for i, dim in enumerate(tensor.shape):
            if i in dynamic_axes:
                shape.append(-1)
            else:
                shape.append(dim)
        return TensorPlaceholder(shape, tensor.dtype)


def get_module_name_for_debug_dump(module):
    """Gets a name suitable for a debug dump.

    The name is not guaranteed to be unique.
    """
    if not "torch.debug_module_name" in module.operation.attributes:
        return "UnnammedModule"
    return StringAttr(module.operation.attributes["torch.debug_module_name"]).value


class TorchMlirCompilerError(Exception):
    pass


def run_pipeline_with_repro_report(
    module, pipeline: str, description: str, enable_ir_printing: bool = False
):
    """Runs `pipeline` on `module`, with a nice repro report if it fails."""
    module_name = get_module_name_for_debug_dump(module)
    original_stderr = sys.stderr
    asm_for_error_report = None
    try:
        sys.stderr = StringIO()
        if _REPRO_DEBUG_ENABLED:
            # Snapshot the untouched input IR before the pipeline lowers it
            # in place, so the repro command reproduces the exact failure.
            asm_for_error_report = module.operation.get_asm(
                large_elements_limit=_REPRO_LARGE_ELEMENTS_LIMIT,
                enable_debug_info=True,
            )
        # Lower module in place to make it ready for compiler backends.
        with module.context as ctx:
            # TODO(#3506): Passes can emit errors but not signal failure,
            # which causes a native assert.
            ctx.emit_error_diagnostics = True
            pm = PassManager.parse(pipeline)
            if enable_ir_printing:
                ctx.enable_multithreading(False)
                pm.enable_ir_printing()
            pm.run(module.operation)
    except Exception as e:
        # Only serialize the module for error reporting if something failed.
        if asm_for_error_report is None:
            asm_for_error_report = module.operation.get_asm(
                large_elements_limit=_REPRO_LARGE_ELEMENTS_LIMIT,
                enable_debug_info=True,
            )
        filename = os.path.join(tempfile.gettempdir(), module_name + ".mlir")
        with open(filename, "w") as f:
            f.write(asm_for_error_report)
        debug_options = "-mlir-print-ir-after-all -mlir-disable-threading"
        # Put something descriptive here even if description is empty.
        description = description or f"{module_name} compile"

        message = f"""\
            {description} failed with the following diagnostics:
            {sys.stderr.getvalue()}

            python exception: {e}

            For Torch-MLIR developers, the error can be reproduced with:
            $ torch-mlir-opt -pass-pipeline='{pipeline}' {filename}
            Add '{debug_options}' to get the IR dump for debugging purpose.
            """
        trimmed_message = "\n".join([m.lstrip() for m in message.split("\n")])
        raise TorchMlirCompilerError(trimmed_message) from None
    finally:
        sys.stderr = original_stderr


class OutputType(Enum):

    # Output torch dialect in backend form. When converting from TorchDynamo,
    # this comes after some decomposition and reduce op variants passes are
    # applied to the raw torch dialect. When converting from TorchScript, this
    # comes after some cleanup passes which attempt to de-alias, decompose and infer shapes.
    # These should be roughly the same level of abstraction since those
    # steps are done within PyTorch itself when coming directly from Dynamo/FX.
    TORCH = "torch"

    # The output type contains a mix of `linalg`-on-tensors ops, `scf`, and
    # `arith` ops (and also `math` and `tm_tensor`). It can be thought of
    # as taking the `TORCH` output type and lowering it so that tensor
    # computations are done with `linalg`-on-tensors ops.
    # LINALG_ON_TENSORS = "linalg-on-tensors"

    # This output type consists of `tosa` dialect ops. It can be thought of
    # as taking the `TORCH` output type and lowering it to TOSA.
    # TOSA = "tosa"

    # This output type consists of `stablehlo` dialect ops. It can be thought of
    # as taking the `TORCH` output type and lowering it to StableHLO.
    # STABLEHLO = "stablehlo"

    # Raw output of the JIT IR importer in the TorchScript frontend or that of
    # the FX IR importer in the TorchDynamo frontend. This is not expected to be useful
    # for end-users, but can be convenient for development or reporting bugs.
    RAW = "raw"

    TX8BE = "tx8be"

    @staticmethod
    def get(spec: Union[str, "OutputType"]) -> "OutputType":
        """Gets an OutputType from allowed way to specify one.

        Args:
          spec: An OutputType instance or the case-insensitive name of one of the
            enum values.
        Returns:
          An OutputType instance.
        """
        if isinstance(spec, OutputType):
            return spec
        spec = spec.upper().replace("-", "_")
        if spec not in OutputType.__members__:
            raise ValueError(
                f"For output_type= argument, expected one of: "
                f"{', '.join(OutputType.__members__.keys())}"
            )
        return OutputType[spec]


def _export_bc_file(module, filename):
    t0 = time.perf_counter()
    if str(filename).endswith(".bc"):
        module.operation.write_bytecode(filename, desired_version=1)
    else:
        binary_data = module.operation.get_asm(binary=True)
        with open(filename, "wb") as f:
            f.write(binary_data)
    t1 = time.perf_counter()

    print(f"[EXPORT] write bc start time : {t0:.4f}s")
    print(f"[EXPORT] write bc end time : {t1:.4f}s")
    print(f"[EXPORT] write bc cost  : {t1 - t0:.4f}s")


def lower_mlir_module(
    verbose,
    output_type,
    module,
    enable_ir_printing,
    tensor_parallel,
    chip_mesh,
    *,
    compile_in_memory: bool = False,
    compile_options: str = "",
    compile_fast_codegen: Union[int, str] = 1,
    compile_input_bins=None,
    compile_output_bins=None,
    output_file: str = "",
):
    t_enter = time.perf_counter() if _FX_PROGRESS_ENABLED else None
    if _FX_PROGRESS_ENABLED:
        print(
            f"[FX_PROGRESS] lower_mlir_module start output_type={output_type}"
            f"{_mem_info()}"
        )

    if verbose:
        print("\n====================")
        print("Torch Backend IR")
        print(module)

    if output_type == OutputType.TORCH:
        if _FX_PROGRESS_ENABLED:
            print(
                f"[FX_PROGRESS] lower_mlir_module done (TORCH passthrough): "
                f"{time.perf_counter() - t_enter:.3f}s{_mem_info()}"
            )
        return module

    if output_type == OutputType.TX8BE:
        option_string = (
            "{"
            + "tensor-parallel-size={}".format(tensor_parallel)
            + " mesh-chip-x={}".format(chip_mesh[0])
            + " mesh-chip-y={}".format(chip_mesh[1])
            + "}"
        )
        t_pipe = time.perf_counter() if _FX_PROGRESS_ENABLED else None
        if _FX_PROGRESS_ENABLED:
            print("[FX_PROGRESS] torch-to-tx8be-backend-pipeline start")
        run_pipeline_with_repro_report(
            module,
            f"builtin.module(torch-to-tx8be-backend-pipeline{option_string})",
            "Lowering Torch Backend IR -> TX8BE Backend IR",
            enable_ir_printing=enable_ir_printing,
        )
        if _FX_PROGRESS_ENABLED:
            print(
                f"[FX_PROGRESS] torch-to-tx8be-backend-pipeline done: "
                f"{time.perf_counter() - t_pipe:.3f}s{_mem_info()}"
            )
        if verbose:
            print("\n====================")
            print("TX8BE Backend IR")
            print(module)

        if _FX_SAVE_MLIR_WHEN_COMPILE_IN_MEMORY:
            _export_bc_file(module, output_file)

        if compile_in_memory:
            if _FX_PROGRESS_ENABLED:
                print(
                    f"[FX_PROGRESS] lower_mlir_module done (TX8BE, in-memory): "
                    f"{time.perf_counter() - t_enter:.3f}s{_mem_info()}"
                )
            return module
        if _FX_PROGRESS_ENABLED:
            print(
                f"[FX_PROGRESS] lower_mlir_module done (TX8BE, no in-proc): "
                f"{time.perf_counter() - t_enter:.3f}s{_mem_info()}"
            )
        return module

    raise Exception(f"Unknown OutputType: {output_type}")
