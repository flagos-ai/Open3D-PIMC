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

class TestDsv4RotaryPosOp(nn.Module):
    def __init__(self, rope_head_dim: int):
        super().__init__()
        self.rope_head_dim = rope_head_dim
        
    def forward(self, input_tensor: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        output = torch.ops.rpu.dsv4_interleaved_rope_op(input_tensor, cos, sin, self.rope_head_dim)
        return output

if __name__ == "__main__":
    batch_size = 1
    head_num = 8
    nope_head_dim = 448
    rope_head_dim = 64
    seq_len = 4

    # 创建输入张量
    input_tensor = torch.randn((batch_size, seq_len, nope_head_dim + rope_head_dim), dtype=torch.bfloat16)

    # 创建cos和sin位置编码张量
    cos = torch.randn((seq_len, rope_head_dim // 2), dtype=torch.float32)
    sin = torch.randn((seq_len, rope_head_dim // 2), dtype=torch.float32)

    # 保存二进制参考数据
    np.array(input_tensor.cpu()).tofile("test_dsv4_rotary_pos/ref_data/in0.bin")
    np.array(cos.cpu()).tofile("test_dsv4_rotary_pos/ref_data/in1.bin")
    np.array(sin.cpu()).tofile("test_dsv4_rotary_pos/ref_data/in2.bin")

    # 初始化模型并进行推理
    rotary_pos = TestDsv4RotaryPosOp(rope_head_dim).eval()
    output_tensor = rotary_pos.forward(input_tensor, cos, sin)

    # 打印输入输出信息
    print("输入张量形状:", input_tensor.shape)
    print("cos张量形状:", cos.shape)
    print("sin张量形状:", sin.shape)
    print("输出张量形状:", output_tensor.shape)
    print("\n输入张量:")
    print(input_tensor)
    print("\n输出张量:")
    print(output_tensor.dtype)

    # 创建测试目录并保存参考数据
    os.makedirs('test_dsv4_rotary_pos', exist_ok=True)
    os.makedirs('test_dsv4_rotary_pos/ref_data', exist_ok=True)

   
    np.array(output_tensor.cpu()).tofile("test_dsv4_rotary_pos/ref_data/out0_ref.bin")

    # 使用torch.fx进行符号追踪
    traced = symbolic_trace(rotary_pos)

    # 导出程序
    prog = torch.export.export(
        traced,
        (torch.randn([batch_size, seq_len, nope_head_dim + rope_head_dim], dtype=torch.bfloat16),
        torch.randn([seq_len, rope_head_dim // 2], dtype=torch.float32),
        torch.randn([seq_len, rope_head_dim // 2], dtype=torch.float32)),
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

    export_bc_file(module, "test_dsv4_rotary_pos/test_dsv4_rotary_pos.mlir")
