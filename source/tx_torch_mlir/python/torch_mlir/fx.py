# Modifications Copyright (c) 2026 TsingMicro  Technologies Co., Ltd. 
# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Also available under a BSD-style license. See LICENSE.

from typing import List, Optional, Union, Dict, Tuple, Any, Callable
from packaging import version

import re
import warnings
import time
import os
import gc
import ctypes

_FX_PROGRESS_ENABLED = os.getenv("TORCH_MLIR_FX_PROGRESS", "1") == "1"
_FX_NO_DECOMPOSITIONS = os.getenv("TORCH_MLIR_NO_DECOMPOSITIONS", "1") == "1"

# 将 glibc 已释放的页归还 OS，使 VSZ 反映真实内存占用
try:
    _malloc_trim = ctypes.CDLL("libc.so.6").malloc_trim
except OSError:
    _malloc_trim = None


def _maybe_trim() -> None:
    if _malloc_trim is not None:
        _malloc_trim(0)


# 多组 compile_options 分隔符，串行在同一 module 上调用多次 compile_in_memory
# ``|`` 两边空格可选，均视为分隔符
_COMPILE_OPTIONS_GROUP_SEPARATOR_RE = re.compile(r"\s*\|\s*\|\s*")


def _parse_fast_codegen_list(value) -> List[int]:
    """Parse compile_fast_codegen into a list of ints.

    Supports::

        int  → [int]
        str "1" → [1]
        str "1,2,4" → [1, 2, 4]
    """
    if isinstance(value, int):
        return [value]
    return [int(v.strip()) for v in str(value).split(",") if v.strip()]


def _compile_lowered_in_memory(
    module,
    *,
    fx_importer,
    context,
    compile_options,
    compile_fast_codegen,
    compile_input_bins,
    compile_output_bins,
    t_total_start,
):
    """对已 lowering 的 module 执行 tx8be 进程内编译。

    ``compile_options`` 支持以 `` || `` 分隔的多组配置，串行生成多份 codegen::

        "--codegen_path=./cg1--chip_num=4 || --codegen_path=./cg2--chip_num=8"

    调用方必须在调用前已释放 ExportedProgram 和原始 nn.Module / ExportedProgram
    引用，确保 codegen 期间不持有 PyTorch 侧的权重数据。
    """
    from torch_mlir._mlir_libs import _tx8beCompile

    opts_stripped = (compile_options or "").strip()

    groups = [
        g.strip()
        for g in _COMPILE_OPTIONS_GROUP_SEPARATOR_RE.split(opts_stripped)
        if g.strip()
    ]
    if not groups:
        groups = [compile_options or ""]

    if _FX_PROGRESS_ENABLED and len(groups) > 1:
        print(f"[FX_PROGRESS] multi-group compile: {len(groups)} groups{_mem_info()}")

    fcg_list = _parse_fast_codegen_list(compile_fast_codegen)

    results = []
    for i, group_opts in enumerate(groups):
        fcg = fcg_list[min(i, len(fcg_list) - 1)]
        label = f"group {i + 1}/{len(groups)} " if len(groups) > 1 else ""
        if _FX_PROGRESS_ENABLED:
            t0 = time.perf_counter()
            print(
                f"[FX_PROGRESS] in-proc compile {label}start "
                f"(fast_codegen={fcg}, "
                f"options='{group_opts}'){_mem_info()}"
            )
        rc = _tx8beCompile.compile_in_memory(
            module,
            options=group_opts,
            fast_codegen=fcg,
            input_bins=list(compile_input_bins or []),
            output_bins=list(compile_output_bins or []),
        )
        results.append(rc)
        if _FX_PROGRESS_ENABLED:
            print(
                f"[FX_PROGRESS] in-proc compile {label}done: "
                f"{time.perf_counter() - t0:.3f}s "
                f"(rc={rc}){_mem_info()}"
            )
        # 多组时每组编译结束后回收物理内存，避免 VSZ 持续累加
        if len(groups) > 1 and i < len(groups) - 1:
            gc.collect()
            _maybe_trim()

    del module, fx_importer, context
    gc.collect()
    _maybe_trim()
    return 0 if all(r == 0 for r in results) else -1


import torch
import torch.export
import torch.nn as nn
from torch.export import ExportedProgram

from .extras.fx_importer import FxImporter, FxImporterHooks
from . import ir
from .dialects import torch as torch_d
from .extras.fx_decomp_util import get_decomposition_table
from .compiler_utils import (
    OutputType,
    run_pipeline_with_repro_report,
    lower_mlir_module,
    _mem_info,
)


def _module_lowering(
    verbose,
    enable_ir_printing,
    output_type,
    torch_mod,
    tensor_parallel,
    chip_mesh,
    extra_library_file_name=None,
    backend_legal_ops=None,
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
            f"[FX_PROGRESS] _module_lowering start output_type={output_type}"
            f"{_mem_info()}"
        )

    if verbose:
        print("\n====================")
        print("TorchFX IR")
        print(torch_mod)

    backend_legal_op_arg_str = ""
    if backend_legal_ops is not None:
        if not len(backend_legal_ops) == 0:
            backend_legal_op_arg_str = "backend-legal-ops=" + ",".join(
                backend_legal_ops
            )

    if extra_library_file_name is None:
        extra_library_file_name = ""
    option_string = (
        "{"
        + " decompose-complex-ops=1"
        + backend_legal_op_arg_str
        + " extra-library="
        + extra_library_file_name
        + " tensor-parallel-size={}".format(tensor_parallel)
        + "}"
    )

    t_pipe = time.perf_counter() if _FX_PROGRESS_ENABLED else None
    if _FX_PROGRESS_ENABLED:
        print(
            f"[FX_PROGRESS] torchdynamo-export-to-torch-backend-pipeline start"
            f"{_mem_info()}"
        )
    _dump_path = os.environ.get("TORCH_MLIR_DUMP_PRE_PIPELINE_PATH")
    if _dump_path:
        with open(_dump_path, "w") as _f:
            _f.write(str(torch_mod))
        print(f"[FX_PROGRESS] dumped pre-pipeline IR to {_dump_path}")
    run_pipeline_with_repro_report(
        torch_mod,
        f"builtin.module(torchdynamo-export-to-torch-backend-pipeline{option_string})",
        "Lowering TorchFX IR -> Torch Backend IR",
        enable_ir_printing=enable_ir_printing
        or bool(os.environ.get("TORCH_MLIR_PRINT_IR_AFTER_ALL")),
    )
    if _FX_PROGRESS_ENABLED:
        print(
            f"[FX_PROGRESS] torchdynamo-export-to-torch-backend-pipeline done: "
            f"{time.perf_counter() - t_pipe:.3f}s{_mem_info()}"
        )

    t_lmm = time.perf_counter() if _FX_PROGRESS_ENABLED else None
    if _FX_PROGRESS_ENABLED:
        print(f"[FX_PROGRESS] lower_mlir_module call start{_mem_info()}")
    result = lower_mlir_module(
        verbose,
        output_type,
        torch_mod,
        enable_ir_printing,
        tensor_parallel,
        chip_mesh,
        compile_in_memory=compile_in_memory,
        compile_options=compile_options,
        compile_fast_codegen=compile_fast_codegen,
        compile_input_bins=compile_input_bins,
        compile_output_bins=compile_output_bins,
        output_file=output_file,
    )
    if _FX_PROGRESS_ENABLED:
        mem = _mem_info()
        print(
            f"[FX_PROGRESS] lower_mlir_module call done: "
            f"{time.perf_counter() - t_lmm:.3f}s{mem}"
        )
        print(
            f"[FX_PROGRESS] _module_lowering done: "
            f"{time.perf_counter() - t_enter:.3f}s{mem}"
        )
    return result


def export_and_import(
    f: Union[nn.Module, ExportedProgram],
    *args,
    output_type: Union[str, OutputType] = OutputType.RAW,
    fx_importer: Optional[FxImporter] = None,
    dynamic_shapes: Optional[Union[Dict[str, Any], Tuple[Any]]] = None,
    strict: bool = False,
    experimental_support_mutation: bool = False,
    import_symbolic_shape_expressions: bool = False,
    hooks: Optional[FxImporterHooks] = None,
    decomposition_table: Optional[Dict[torch._ops.OperatorBase, Callable]] = None,
    func_name: str = "main",
    enable_graph_printing: bool = False,
    verbose: bool = False,
    enable_ir_printing: bool = False,
    backend_legal_ops: Optional[list[str]] = None,
    tensor_parallel: int = 1,
    chip_mesh: tuple = (1, 1),
    compile_in_memory: bool = False,
    compile_options: str = "",
    compile_fast_codegen: Union[int, str] = 1,
    compile_input_bins=None,
    compile_output_bins=None,
    output_file: str = "",
    **kwargs,
):
    t_total_start = time.perf_counter() if _FX_PROGRESS_ENABLED else None
    if _FX_PROGRESS_ENABLED:
        print(
            f"[FX_PROGRESS] export_and_import start func={func_name}" f"{_mem_info()}"
        )
    context = ir.Context()
    torch_d.register_dialect(context)

    if fx_importer is None:
        fx_importer = FxImporter(context=context, hooks=hooks)
    if isinstance(f, ExportedProgram):
        prog = f
    else:
        t0 = time.perf_counter() if _FX_PROGRESS_ENABLED else None
        # PyTorch 2.1 及更低版本不支持 torch.export 的 dynamic_shapes 参数
        if version.Version(torch.__version__) >= version.Version("2.2.0"):
            if _FX_NO_DECOMPOSITIONS:
                with torch.no_grad():
                    prog = torch.export.export(
                        f, args, kwargs, dynamic_shapes=dynamic_shapes, strict=strict
                    )
            else:
                prog = torch.export.export(
                    f, args, kwargs, dynamic_shapes=dynamic_shapes, strict=strict
                )
        else:
            if _FX_NO_DECOMPOSITIONS:
                with torch.no_grad():
                    prog = torch.export.export(f, args, kwargs)
            else:
                prog = torch.export.export(f, args, kwargs)
        if _FX_PROGRESS_ENABLED:
            print(
                f"[FX_PROGRESS] torch.export.export done: "
                f"{time.perf_counter()-t0:.3f}s{_mem_info()}"
            )
    if not _FX_NO_DECOMPOSITIONS:
        if decomposition_table is None:
            decomposition_table = get_decomposition_table()
        if decomposition_table:
            t0 = time.perf_counter() if _FX_PROGRESS_ENABLED else None
            if _FX_PROGRESS_ENABLED:
                print(f"[FX_PROGRESS] run_decompositions start{_mem_info()}")
            prog = prog.run_decompositions(decomposition_table)
            if _FX_PROGRESS_ENABLED:
                print(
                    f"[FX_PROGRESS] run_decompositions done: "
                    f"{time.perf_counter()-t0:.3f}s{_mem_info()}"
                )
    if enable_graph_printing:
        prog.graph_module.print_readable()
    if experimental_support_mutation:
        if torch.__version__ < "2.3.0.dev20240207":
            warnings.warn("Mutable program import only supported on PyTorch 2.3+")
        t0 = time.perf_counter() if _FX_PROGRESS_ENABLED else None
        if _FX_PROGRESS_ENABLED:
            print(f"[FX_PROGRESS] import_program start{_mem_info()}")
        fx_importer.import_program(
            prog,
            func_name=func_name,
            import_symbolic_shape_expressions=import_symbolic_shape_expressions,
        )
        if _FX_PROGRESS_ENABLED:
            print(
                f"[FX_PROGRESS] import_program done: "
                f"{time.perf_counter()-t0:.3f}s{_mem_info()}"
            )
    else:
        t0 = time.perf_counter() if _FX_PROGRESS_ENABLED else None
        if _FX_PROGRESS_ENABLED:
            print(f"[FX_PROGRESS] import_frozen_program start{_mem_info()}")
        fx_importer.import_frozen_program(
            prog,
            func_name=func_name,
            import_symbolic_shape_expressions=import_symbolic_shape_expressions,
        )
        if _FX_PROGRESS_ENABLED:
            print(
                f"[FX_PROGRESS] import_frozen_program done: "
                f"{time.perf_counter()-t0:.3f}s{_mem_info()}"
            )

    # 权重已在 MLIR module 中，立即释放 PyTorch 侧的 ExportedProgram，
    # 避免 lowering pipeline 期间 PyTorch + MLIR 权重共存
    del prog
    if isinstance(f, ExportedProgram):
        f = None  # prog 与 f 是同一对象，需同时释放
    gc.collect()
    _maybe_trim()
    if _FX_PROGRESS_ENABLED:
        print(
            f"[FX_PROGRESS] ExportedProgram freed: "
            f"{time.perf_counter()-t_total_start:.3f}s{_mem_info()}"
        )
    t0 = time.perf_counter() if _FX_PROGRESS_ENABLED else None
    if _FX_PROGRESS_ENABLED:
        print(
            f"[FX_PROGRESS] lowering start output_type={output_type}" f"{_mem_info()}"
        )
    res = _module_lowering(
        verbose,
        enable_ir_printing,
        OutputType.get(output_type),
        fx_importer.module,
        tensor_parallel,
        chip_mesh,
        backend_legal_ops=backend_legal_ops,
        compile_in_memory=compile_in_memory,
        compile_options=compile_options,
        compile_fast_codegen=compile_fast_codegen,
        compile_input_bins=compile_input_bins,
        compile_output_bins=compile_output_bins,
        output_file=output_file,
    )

    if compile_in_memory:
        if _FX_PROGRESS_ENABLED:
            print(f"[FX_PROGRESS] lowering done: {time.perf_counter()-t0:.3f}s")
            print(
                f"[FX_PROGRESS] export_and_import done: "
                f"{time.perf_counter()-t_total_start:.3f}s{_mem_info()}"
            )

        return _compile_lowered_in_memory(
            res,
            fx_importer=fx_importer,
            context=context,
            compile_options=compile_options,
            compile_fast_codegen=compile_fast_codegen,
            compile_input_bins=compile_input_bins,
            compile_output_bins=compile_output_bins,
            t_total_start=t_total_start,
        )

    if _FX_PROGRESS_ENABLED:
        mem = _mem_info()
        print(f"[FX_PROGRESS] lowering done: {time.perf_counter()-t0:.3f}s{mem}")
        print(
            f"[FX_PROGRESS] export_and_import done: "
            f"{time.perf_counter()-t_total_start:.3f}s{mem}"
        )
    return res


def stateless_fx_import(
    gm: torch.fx.GraphModule,
    output_type: Union[str, OutputType] = OutputType.RAW,
    fx_importer: Optional[FxImporter] = None,
    hooks: Optional[FxImporterHooks] = None,
    model_name: str = "main",
    enable_graph_printing: bool = False,
    verbose: bool = False,
    enable_ir_printing: bool = False,
    backend_legal_ops: Optional[list[str]] = None,
    tensor_parallel: int = 1,
    chip_mesh: tuple = (1, 1),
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
            f"[FX_PROGRESS] stateless_fx_import start model={model_name}"
            f"{_mem_info()}"
        )
    if enable_graph_printing:
        gm.print_readable()
    context = ir.Context()
    torch_d.register_dialect(context)
    if fx_importer is None:
        fx_importer = FxImporter(context=context, hooks=hooks)
    fx_importer.import_stateless_graph(gm.graph, func_name=model_name)
    result = _module_lowering(
        verbose,
        enable_ir_printing,
        OutputType.get(output_type),
        fx_importer.module,
        tensor_parallel,
        chip_mesh,
        backend_legal_ops=backend_legal_ops,
        compile_in_memory=compile_in_memory,
        compile_options=compile_options,
        compile_fast_codegen=compile_fast_codegen,
        compile_input_bins=compile_input_bins,
        compile_output_bins=compile_output_bins,
        output_file=output_file,
    )
    if _FX_PROGRESS_ENABLED:
        print(
            f"[FX_PROGRESS] stateless_fx_import done: "
            f"{time.perf_counter() - t_enter:.3f}s{_mem_info()}"
        )
    return result
