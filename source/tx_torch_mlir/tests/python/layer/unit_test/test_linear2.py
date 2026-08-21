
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

def default_unquantized_gemm(layer: torch.nn.Module,
                             x: torch.Tensor,
                             weight: torch.Tensor,
                             bias: Optional[torch.Tensor] = None):

    return torch.nn.functional.linear(x, weight, bias)


class TestLinear(nn.Module):

    def __init__(
        self,
        input_size: int,
        output_size: int):
        super().__init__()
        self.create_weights(self, input_size, output_size, torch.bfloat16)

    def create_weights(self,
                       layer: torch.nn.Module,
                       input_size: int,
                       output_size: int,
                       params_dtype: torch.dtype):

        self.weight = Parameter(torch.randn(output_size, input_size, dtype=params_dtype),
                                requires_grad=False)
        layer.register_parameter("weight", self.weight)

        # self.bias = Parameter(torch.ones(output_size, dtype=params_dtype),
        #                       requires_grad=False)
        # layer.register_parameter("bias", self.bias)

        self.bias = None

    def forward(self, input_) -> torch.Tensor:

        output = default_unquantized_gemm(self, input_.to(torch.float32), self.weight.to(torch.float32), self.bias)
        return output


import multiprocessing

def export_in_subprocess(model_trace):
    try:
        module = fx.export_and_import(
            model_trace,
            output_type=OutputType.TX8BE,
            enable_ir_printing=True,
            verbose=True,
        )
        export_bc_file(module, "test_linear/test_linear.mlir")
        print("=" * 20 + "exported_success" + "=" * 20)
    except Exception as e:
        print("=" * 20 + "exported_fail" + "=" * 20)


def export_bc_file(module, filename):

    binary_data = module.operation.get_asm(binary=True)

    with open(filename, "wb") as f:
        f.write(binary_data)


if __name__ == "__main__":

    input_tensor = torch.randn((1, 2, 16), dtype=torch.bfloat16)
    linear = TestLinear(16, 32).eval()
    output_tensor = linear.forward(input_tensor)
    
    print(input_tensor)
    print(output_tensor)

    os.makedirs('test_linear', exist_ok=True)
    os.makedirs('test_linear/ref_data', exist_ok=True)

    np.array(input_tensor.detach().cpu().view(torch.uint16).numpy()).tofile("test_linear/ref_data/in0.bin")
    np.array(output_tensor.detach().cpu().view(torch.uint16).numpy()).tofile("test_linear/ref_data/out0_ref.bin")

    traced = symbolic_trace(linear)

    prog = torch.export.export(
        traced, 
        (torch.randn([1, 2, 16], dtype=torch.bfloat16), ), 
        strict=False
    )

    print("=" * 20 + "exported_program" + "=" * 20)
    print(prog)

    export_in_subprocess(prog)
   
    # cmodel vaild example
    # cp -r test_linear/ ./toolchain/compiler/mlir_hlo/tx8be-mlir/external/tx8-model-zoo/tx8be-model/torch/inference
    # run_model_test torch inference test_linear --option=\"--codegen_path=test_linear--debug_mode=1\" > ci_2_sglang.log 2>&1
