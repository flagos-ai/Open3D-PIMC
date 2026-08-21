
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

class TestRMSNorm(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6):
        super().__init__()
        self.create_weights(self, hidden_size, torch.float16)
        self.variance_epsilon = eps

    def create_weights(self,
                       layer: torch.nn.Module,
                       hidden_size: int,
                       params_dtype: torch.dtype):
        self.weight = Parameter(torch.ones(hidden_size, dtype=params_dtype),
                                requires_grad=False)
        layer.register_parameter("weight", self.weight)

    def forward(self, input_) -> torch.Tensor:
        output = torch.ops.rpu.rms_norm_op(input_, self.weight, self.variance_epsilon)

        return output


if __name__ == "__main__":

    head_num = 8
    head_dim = 128
    seq_len = 40
    eps = 1e-6
    input_tensor = torch.randn((head_num, seq_len, head_dim), dtype=torch.float16)
    rms_norm = TestRMSNorm(head_dim, eps).eval()
    output_tensor = rms_norm.forward(input_tensor)

    print(input_tensor)
    print(output_tensor)

    os.makedirs('test_rms_norm', exist_ok=True)
    os.makedirs('test_rms_norm/ref_data', exist_ok=True)

    np.array(input_tensor).tofile("test_rms_norm/ref_data/in0.bin")
    np.array(output_tensor).tofile("test_rms_norm/ref_data/out0_ref.bin")

    traced = symbolic_trace(rms_norm)

    prog = torch.export.export(
        traced, 
        (torch.randn([head_num, seq_len, head_dim], dtype=torch.float16), ), 
        strict=False
    )

    print("=" * 20 + "exported_program" + "=" * 20)
    print(prog)

    def export_in_subprocess(prog):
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

        export_bc_file(module, "test_rms_norm/test_rms_norm.mlir")
    export_in_subprocess(prog)
    # cmodel vaild example
    # cp -r test_rms_norm/ /login_home/zhangzhao/codes/tx81/compiler/mlir_hlo/tx8be-mlir/external/tx8-model-zoo/tx8be-model/torch/inference
    # run_model_test torch inference test_rms_norm --option=\"--codegen_path=test_rms_norm--debug_mode=1\" > ci_2_sglang.log 2>&1
