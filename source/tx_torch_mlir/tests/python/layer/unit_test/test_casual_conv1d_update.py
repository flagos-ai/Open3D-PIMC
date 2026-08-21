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


class TestCasualConv1dUpdateV2(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, hidden_states, conv_states, weight, q_lens, current_indices, pre_indices) -> tuple[torch.Tensor, torch.Tensor]:
        res0, res1 = torch.ops.rpu.causal_conv1d_update(
            hidden_states, conv_states, weight, q_lens,
            current_indices, pre_indices,
        )
        return res0, res1


if __name__ == "__main__":
    # page_num=4, head_num=8, block_size=64, head_dim=16, conv_dim=128
    hidden_states = torch.randn([1, 5, 128], dtype=torch.bfloat16)
    conv_states = torch.randn([4, 8, 64, 16], dtype=torch.bfloat16)
    weight = torch.randn([128, 1, 4, 1], dtype=torch.bfloat16)
    q_lens = torch.tensor([5], dtype=torch.int64).unsqueeze(0)
    current_indices = torch.tensor([0], dtype=torch.int64).unsqueeze(0)
    pre_indices = torch.tensor([-1], dtype=torch.int64).unsqueeze(0)

    os.makedirs('test_casual_conv1d_update', exist_ok=True)
    os.makedirs('test_casual_conv1d_update/ref_data', exist_ok=True)

    # 保存二进制参考数据
    np.array(hidden_states.detach().cpu().view(torch.uint16).numpy()).tofile("test_casual_conv1d_update/ref_data/in0.bin")
    np.array(conv_states.detach().cpu().view(torch.uint16).numpy()).tofile("test_casual_conv1d_update/ref_data/in1.bin")
    np.array(weight.detach().cpu().view(torch.uint16).numpy()).tofile("test_casual_conv1d_update/ref_data/in2.bin")
    np.array(q_lens.cpu()).tofile("test_casual_conv1d_update/ref_data/in3.bin")
    np.array(current_indices.cpu()).tofile("test_casual_conv1d_update/ref_data/in4.bin")
    np.array(pre_indices.cpu()).tofile("test_casual_conv1d_update/ref_data/in5.bin")

    # 初始化模型并进行推理
    model = TestCasualConv1dUpdateV2().eval()
    res0, res1 = model.forward(hidden_states, conv_states, weight, q_lens, current_indices, pre_indices)

    # 打印输入输出信息
    print("\n输出张量:")
    print(res0.shape, res0.dtype)
    print(res1.shape, res1.dtype)

    # 保存参考输出数据
    np.array(res0.detach().cpu().view(torch.uint16).numpy()).tofile("test_casual_conv1d_update/ref_data/out0_ref.bin")
    np.array(res1.detach().cpu().view(torch.uint16).numpy()).tofile("test_casual_conv1d_update/ref_data/out1_ref.bin")

    # 导出程序
    prog = torch.export.export(
        model,
        (hidden_states, conv_states, weight, q_lens, current_indices, pre_indices),
        strict=False
    )

    print("=" * 20 + "exported_program" + "=" * 20)
    print(prog)

    # 转换为MLIR模块
    module = fx.export_and_import(
        prog,
        # output_type=OutputType.TORCH,
        output_type=OutputType.TX8BE,
        enable_ir_printing=True,
        verbose=True,
    )

    print(module)

    # 导出MLIR字节码文件
    def export_bc_file(module, filename):
        binary_data = module.operation.get_asm(binary=True)
        with open(filename, "wb") as f:
            f.write(binary_data)

    export_bc_file(module, "test_casual_conv1d_update/test_casual_conv1d_update.mlir")
