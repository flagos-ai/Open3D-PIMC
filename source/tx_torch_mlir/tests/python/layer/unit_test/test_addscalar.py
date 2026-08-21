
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

class TestAddScalar(nn.Module):
    def __init__(self, scalar: float = 2.5):
        super().__init__()
        self.scalar = scalar

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        output = torch.ops.aten.add.Scalar(input_tensor, self.scalar)
        return output


if __name__ == "__main__":

    input_tensor1 = torch.randn((2, 3), dtype=torch.float16)
    scalar = 2.5
    add_scalar = TestAddScalar(scalar).eval()
    output_tensor = add_scalar.forward(input_tensor1)
    
    print(input_tensor1)
    # print(scalar)
    print(output_tensor)

    os.makedirs('test_addscalar', exist_ok=True)
    os.makedirs('test_addscalar/ref_data', exist_ok=True)

    np.array(input_tensor1).tofile("test_addscalar/ref_data/in0.bin")
    np.array(output_tensor).tofile("test_addscalar/ref_data/out0_ref.bin")
    
    traced = symbolic_trace(add_scalar)

    prog = torch.export.export(
        traced, 
        (torch.randn([2, 3], dtype=torch.float16),), 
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

    export_bc_file(module, "test_addscalar/test_addscalar.mlir")

    # cmodel vaild example
    # cp -r test_linear/ ./toolchain/compiler/mlir_hlo/tx8be-mlir/external/tx8-model-zoo/tx8be-model/torch/inference
    # run_model_test torch inference test_linear --option=\"--codegen_path=test_linear--debug_mode=1\" > ci_2_sglang.log 2>&1
