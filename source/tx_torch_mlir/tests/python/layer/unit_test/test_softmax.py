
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


def default_unquantized_softmax(layer: torch.nn.Module,
                             x: torch.Tensor,
                             dim: int):

    return torch.nn.functional.softmax(x, dim)


class TestSoftmax(nn.Module):
    def __init__(
        self,
        dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, input_) -> torch.Tensor:
        output = default_unquantized_softmax(self, input_, self.dim)
        return output


if __name__ == "__main__":

    input_tensor = torch.randn((128, 1024), dtype=torch.float16)
    softmax = TestSoftmax(1).eval()
    output_tensor = softmax.forward(input_tensor)
    
    print(input_tensor)
    print(output_tensor)

    os.makedirs('test_softmax', exist_ok=True)
    os.makedirs('test_softmax/ref_data', exist_ok=True)

    np.array(input_tensor).tofile("test_softmax/ref_data/in0.bin")
    np.array(output_tensor).tofile("test_softmax/ref_data/out0_ref.bin")
    
    traced = symbolic_trace(softmax)

    prog = torch.export.export(
        traced, 
        (torch.randn([128, 1024], dtype=torch.float16), ), 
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

    export_bc_file(module, "test_softmax/test_softmax.mlir")

    # cmodel vaild example
    # cp -r test_linear/ ./toolchain/compiler/mlir_hlo/tx8be-mlir/external/tx8-model-zoo/tx8be-model/torch/inference
    # run_model_test torch inference test_linear --option=\"--codegen_path=test_linear--debug_mode=1\" > ci_2_sglang.log 2>&1
