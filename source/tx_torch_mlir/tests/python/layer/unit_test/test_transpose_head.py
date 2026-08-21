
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

import multiprocessing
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

class TestTransposeHead(nn.Module):

    def __init__(
        self,
        head_dim: int
    ):
        super().__init__()
        self.head_dim = head_dim

    def forward(self, 
                input_: torch.Tensor, 
                ) -> torch.Tensor:
        output = torch.ops.rpu.transpose_head_op(input_, self.head_dim)
        return output

def export_in_subprocess(model_trace, queue):
    try:
        module = fx.export_and_import(
            model_trace,
            output_type=OutputType.TX8BE,
            enable_ir_printing=True,
            verbose=True,
        )
        export_bc_file(module, "test_transpose_head/test_transpose_head.mlir")
        queue.put("success")
    except Exception as e:
        queue.put(("error", str(e)))

def export_bc_file(module, filename):

    binary_data = module.operation.get_asm(binary=True)

    with open(filename, "wb") as f:
        f.write(binary_data)

if __name__ == "__main__":

    head_dim = 128
    head_num = 32
    seq_len = 409

    input_tensor = torch.randn((seq_len, head_num * head_dim), dtype=torch.float16)
    transpose_head = TestTransposeHead(head_dim).eval()
    output_tensor = transpose_head.forward(input_tensor)

    # print(input_tensor)
    # print(output_tensor)

    os.makedirs('test_transpose_head', exist_ok=True)
    os.makedirs('test_transpose_head/ref_data', exist_ok=True)

    np.array(input_tensor).tofile("test_transpose_head/ref_data/in0.bin")
    np.array(output_tensor).tofile("test_transpose_head/ref_data/out0_ref.bin")

    prog = torch.export.export(
        transpose_head, 
        (torch.randn([seq_len, head_num * head_dim], dtype=torch.float16), ), 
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

    export_bc_file(module, "test_transpose_head/test_transpose_head.mlir")

    # cmodel vaild example
    # cp -r test_transpose_head/ /login_home/zhangzhao/codes/tx81/compiler/mlir_hlo/tx8be-mlir/external/tx8-model-zoo/tx8be-model/torch/inference
    # run_model_test torch inference test_transpose_head --option=\"--codegen_path=test_transpose_head--debug_mode=1\" > ci_2_sglang.log 2>&1
