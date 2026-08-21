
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


class TestCat(nn.Module):
    def __init__(self,dim=0):
        super().__init__()
        self.dim = dim

    def forward(self, input_1,input_2) -> torch.Tensor:
        output = torch.cat((input_1,input_2), self.dim)
        return output


if __name__ == "__main__":

    input_tensor1 = torch.randn((2, 3), dtype=torch.float16)
    input_tensor2 = torch.randn((2, 3), dtype=torch.float16)
    cat = TestCat(-1).eval()
    output_tensor = cat.forward(input_tensor1,input_tensor2)
    
    print(input_tensor1)
    print(output_tensor)

    os.makedirs('test_cat', exist_ok=True)
    os.makedirs('test_cat/ref_data', exist_ok=True)

    np.array(input_tensor1).tofile("test_cat/ref_data/in0.bin")
    np.array(input_tensor2).tofile("test_cat/ref_data/in1.bin")
    np.array(output_tensor).tofile("test_cat/ref_data/out0_ref.bin")
    
    traced = symbolic_trace(cat)

    prog = torch.export.export(
        traced, 
        (torch.randn([2, 3], dtype=torch.float16),torch.randn([2, 3], dtype=torch.float16)), 
        strict=False
    )

    print("=" * 20 + "exported_program" + "=" * 20)
    print(prog)

    module = fx.export_and_import(
        prog,
        output_type=OutputType.TX8BE,
        enable_ir_printing=True,
        verbose=True,
    )

    print(module)

    def export_bc_file(module, filename):

        binary_data = module.operation.get_asm(binary=True)

        with open(filename, "wb") as f:
            f.write(binary_data)

    export_bc_file(module, "test_cat/test_cat.mlir")

