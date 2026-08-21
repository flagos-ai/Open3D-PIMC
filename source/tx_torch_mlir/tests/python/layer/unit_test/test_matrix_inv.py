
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

import torch_mlir.layer.tx_ops
from torch.nn.init import trunc_normal_

class TestMatrixInv(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, input_) -> torch.Tensor:

        output = torch.ops.rpu.matrix_inv_op(input_)

        return output


if __name__ == "__main__":

    head_num=32
    seq_len=64
    # head_dim=452

    input_tensor  = torch.empty((1, head_num, seq_len, seq_len), dtype=torch.float16)
    trunc_normal_(input_tensor, mean=0, std=1, a=-0.1, b=0.1)

    os.makedirs('test_matrix_inv', exist_ok=True)
    os.makedirs('test_matrix_inv/ref_data', exist_ok=True)
    np.array(input_tensor).tofile("test_matrix_inv/ref_data/in0.bin")

    matrix_inv = TestMatrixInv().eval()
    output_tensor = matrix_inv.forward(input_tensor)
    
    print(output_tensor)

    np.array(output_tensor).tofile("test_matrix_inv/ref_data/out0_ref.bin")
    
    traced = symbolic_trace(matrix_inv)

    prog = torch.export.export(
        traced, 
        (torch.randn([1, head_num, seq_len, seq_len], dtype=torch.float16), ), 
        strict=False
    )

    print("=" * 20 + "exported_program" + "=" * 20)
    print(prog)

    def export_in_subprocess(prog):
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

        export_bc_file(module, "test_matrix_inv/test_matrix_inv.mlir")
    export_in_subprocess(prog)

    # cmodel vaild example
    # cp -r test_silu/ ./toolchain/compiler/mlir_hlo/tx8be-mlir/external/tx8-model-zoo/tx8be-model/torch/inference
    # run_model_test torch inference test_silu --option=\"--codegen_path=test_silu--debug_mode=1\" > ci_2_sglang.log 2>&1
