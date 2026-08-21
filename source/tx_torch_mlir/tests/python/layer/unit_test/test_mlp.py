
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
import torch.nn.functional as F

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
from transformers.activations import ACT2FN
import torch_mlir.layer.tx_ops

class Qwen3MLP(nn.Module):

    def __init__(
        self, 
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        tp_size = 1, 
        ) -> None:
        super().__init__()
        self.tp_size = tp_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[hidden_act]

    def forward(self, x):
        if self.tp_size > 1:
            slice = self.intermediate_size // self.tp_size
            gate_proj_slices = torch.ops.rpu.split_op(self.gate_proj.weight, slice, dim=0)
            up_proj_slices = torch.ops.rpu.split_op(self.up_proj.weight, slice, dim=0)
            down_proj_slices = torch.ops.rpu.split_op(self.down_proj.weight, slice, dim=1)

            gate_proj = [F.linear(x, gate_proj_slices[i]) for i in range(self.tp_size)]
            up_proj = [F.linear(x, up_proj_slices[i]) for i in range(self.tp_size)]

            intermediate_states = [self.act_fn(gate_proj[i]) * up_proj[i] for i in range(self.tp_size)]
            down_proj = [F.linear(intermediate_states[i], down_proj_slices[i]) for i in range(self.tp_size)]
            
            down_proj = torch.ops.rpu.reduce_sum_op(down_proj, self.tp_size)
            down_proj += x
            return down_proj
        else:
            down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
            down_proj += x
            return down_proj


if __name__ == "__main__":
    tp_size = 4
    hidden_size = 512
    intermediate_size = 4096
    input_tensor = torch.randn((2, 512, hidden_size), dtype=torch.float16)
    mlp = Qwen3MLP(hidden_size=hidden_size, intermediate_size=intermediate_size, hidden_act='silu', tp_size=tp_size).eval()
    # 将模型权重转为float16，与输入保持一致
    mlp = mlp.half()
    output_tensor = mlp.forward(input_tensor)

    # print(input_tensor)
    # print(output_tensor)

    os.makedirs('test_mlp', exist_ok=True)
    os.makedirs('test_mlp/ref_data', exist_ok=True)

    # np.array(input_tensor).tofile("test_mlp/ref_data/in0.bin")
    # np.array(output_tensor).tofile("test_mlp/ref_data/out0_ref.bin")
    input_tensor.numpy().tofile("test_mlp/ref_data/in0.bin")
    output_tensor.numpy().tofile("test_mlp/ref_data/out0_ref.bin")
    
    traced = symbolic_trace(mlp)

    prog = torch.export.export(
        traced, 
        (input_tensor, ), 
        strict=False
    )

    print("=" * 20 + "exported_program" + "=" * 20)
    print(prog)

    module = fx.export_and_import(
        prog,
        output_type=OutputType.TX8BE,
        enable_ir_printing=False,
        verbose=True,
        tensor_parallel=tp_size,
        chip_mesh=(2, 2)
    )

    print(module)

    def export_bc_file(module, filename):

        binary_data = module.operation.get_asm(binary=True)

        with open(filename, "wb") as f:
            f.write(binary_data)

    export_bc_file(module, "test_mlp/test_mlp.mlir")

    # cmodel vaild example
    # cp -r test_mlp/ ./toolchain/compiler/mlir_hlo/tx8be-mlir/external/tx8-model-zoo/tx8be-model/torch/inference
    # run_model_test torch inference test_mlp --option=\"--codegen_path=test_mlp--debug_mode=1\" > ci_2_sglang.log 2>&1
