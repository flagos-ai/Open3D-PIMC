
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


def default_unquantized_multensor(layer: torch.nn.Module,
                             input1: torch.Tensor,
                             input2: torch.Tensor
                             ):

    return torch.mul(input1, input2)


class TestMulTensor(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input1, input2) -> torch.Tensor:
        output = default_unquantized_multensor(self, input1, input2)
        return output


if __name__ == "__main__":

    input_tensor1 = torch.randn((1, 2, 1, 4), dtype=torch.float16)
    input_tensor2 = torch.randn((1, 2, 4, 1), dtype=torch.float16)
    mul_tensor = TestMulTensor().eval()
    output_tensor = mul_tensor.forward(input_tensor1, input_tensor2)
    
    print(input_tensor1)
    print(input_tensor2)
    print(output_tensor)

    os.makedirs('test_multensor', exist_ok=True)
    os.makedirs('test_multensor/ref_data', exist_ok=True)

    np.array(input_tensor1).tofile("test_multensor/ref_data/in0.bin")
    np.array(input_tensor2).tofile("test_multensor/ref_data/in1.bin")
    np.array(output_tensor).tofile("test_multensor/ref_data/out0_ref.bin")
    
    traced = symbolic_trace(mul_tensor)

    prog = torch.export.export(
        traced, 
        (torch.randn([1, 2, 1, 4], dtype=torch.float16), torch.randn([1, 2, 4, 1], dtype=torch.float16)), 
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

    export_bc_file(module, "test_multensor/test_multensor.mlir")

    # cmodel vaild example
    # cp -r test_linear/ ./toolchain/compiler/mlir_hlo/tx8be-mlir/external/tx8-model-zoo/tx8be-model/torch/inference
    # run_model_test torch inference test_linear --option=\"--codegen_path=test_linear--debug_mode=1\" > ci_2_sglang.log 2>&1
