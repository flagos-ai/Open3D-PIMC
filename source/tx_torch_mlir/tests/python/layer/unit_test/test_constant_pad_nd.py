
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
    TYPE_CHECKING,
    Union,
    Iterable,
)
import operator
import re
import sympy
import math
from types import NoneType
from dataclasses import dataclass
from types import BuiltinMethodType, BuiltinFunctionType

import torch
from torch import nn
from torch.nn.parameter import Parameter

import torch.fx as torch_fx
from torch.fx import GraphModule, symbolic_trace
from torch.fx.passes.shape_prop import TensorMetadata
from torch.export.graph_signature import InputSpec as TypingInputSpec
from torch import (
    dtype as TorchDtype,
    FunctionSchema,
)

from torch.fx.node import (
    Argument as NodeArgument,
)

import numpy as np
import os
from torch_mlir import fx


from torch_mlir import ir 
from torch_mlir.dialects import torch as torch_d
from torch_mlir.extras.fx_importer import FxImporter

from torch_mlir.compiler_utils import (
    OutputType,
    run_pipeline_with_repro_report,
    lower_mlir_module,
)


class TestConstantPadNd(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input_) -> torch.Tensor:
        output = torch.nn.functional.pad(input_, (0, 0, 0, 2))
        return output

if __name__ == "__main__":

    input_ = torch.randn((1, 8, 4, 128), dtype=torch.float16)
    neg = TestConstantPadNd().eval()
    output_tensor = neg.forward(input_)
    
    print(input_)
    print(output_tensor)

    os.makedirs('test_constant_pad_nd', exist_ok=True)
    os.makedirs('test_constant_pad_nd/ref_data', exist_ok=True)

    np.array(input_).tofile("test_constant_pad_nd/ref_data/in0.bin")
    np.array(output_tensor).tofile("test_constant_pad_nd/ref_data/out0_ref.bin")
    
    traced = symbolic_trace(neg)

    prog = torch.export.export(
        traced, 
        (torch.randn([1, 8, 4, 128], dtype=torch.float16),), 
        strict=False
    )

    print("=" * 20 + "exported_program" + "=" * 20)
    print(prog)

    module = fx.export_and_import(
        prog,
        # output_type=OutputType.TORCH,
        output_type=OutputType.TX8BE,
        enable_ir_printing=True,
        verbose=True,
    )

    print(module)

    def export_bc_file(module, filename):

        binary_data = module.operation.get_asm(binary=True)

        with open(filename, "wb") as f:
            f.write(binary_data)

    export_bc_file(module, "test_constant_pad_nd/test_constant_pad_nd.mlir")

