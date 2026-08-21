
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
# from torch.fx import (
#     Graph,
#     GraphModule,
#     Node,
# )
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


class TestIndex(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input, indices) -> torch.Tensor:
        return input[indices]


if __name__ == "__main__":

    input_tensor = torch.randn((100, 100, 64), dtype=torch.float16)
    indicesTensor =  torch.randint(low=0, high=100, size=(2,), dtype=torch.int64)
    index = TestIndex()
    output_tensor = index.forward(input_tensor, indicesTensor)
    
    print(input_tensor)
    print(output_tensor.shape)

    os.makedirs('test_index', exist_ok=True)
    os.makedirs('test_index/ref_data', exist_ok=True)

    np.array(input_tensor.cpu()).tofile("test_index/ref_data/in0.bin")
    np.array(indicesTensor.cpu()).tofile("test_index/ref_data/in1.bin")
    np.array(output_tensor.cpu()).tofile("test_index/ref_data/out0_ref.bin")
    
    traced = symbolic_trace(index)

    prog = torch.export.export(
        traced, 
        (input_tensor, indicesTensor), 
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

    export_bc_file(module, "test_index/test_index.mlir")

