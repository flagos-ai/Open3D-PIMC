import sys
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
from torch.library import Library, impl, register_fake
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

import torch_mlir.layer.tx_ops

class TestCombineExpert(nn.Module):

    def __init__(
        self,
        seq_len: int,
        expert_select_num: int):
        super().__init__()
        self.create_weights(self, seq_len, expert_select_num, torch.float16)
        self.expert_select_num = expert_select_num

    def create_weights(self,
                       layer: torch.nn.Module,
                       seq_len: int,
                       expert_select_num: int,
                       params_dtype: torch.dtype):
        self.exp_weight = Parameter(torch.randn((1, seq_len, expert_select_num), dtype=params_dtype),
                                requires_grad=False)
        layer.register_parameter("exp_weight", self.exp_weight)

    def forward(self, input_) -> torch.Tensor:
        output = torch.ops.rpu.combine_expert_op(input_, self.exp_weight, self.expert_select_num)

        return output


if __name__ == "__main__":
    seq_len = 2
    exp_num = 8
    hidden_size = 16
    
    input_tensor = torch.randn((1, seq_len*exp_num, hidden_size), dtype=torch.float32)
    combine_expert = TestCombineExpert(seq_len, exp_num).eval()
    output_tensor = combine_expert.forward(input_tensor)

    os.makedirs('test_combine_expert', exist_ok=True)
    os.makedirs('test_combine_expert/ref_data', exist_ok=True)

    input_tensor.numpy().tofile("test_combine_expert/ref_data/in0.bin")
    output_tensor.numpy().tofile("test_combine_expert/ref_data/out0_ref.bin")

    traced = symbolic_trace(combine_expert)

    prog = torch.export.export(
        traced, 
        (input_tensor, ), 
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

    export_bc_file(module, "test_combine_expert/test_combine_expert.mlir")


