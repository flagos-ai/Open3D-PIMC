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


class TestSlice(nn.Module):
    def __init__(self, dim: int, start: int, end: Optional[int] = None, step: int = 1):
        super().__init__()
        self.dim = dim
        self.start = start
        self.end = end
        self.step = step

    def forward(self, input_) -> torch.Tensor:
        # 直接使用切片语法
        if self.dim == 0:
            return input_[self.start:self.end:self.step, ...]
        elif self.dim == 1:
            return input_[:, self.start:self.end:self.step, ...]
        elif self.dim == 2:
            return input_[:, :, self.start:, ...]
        elif self.dim == 3:
            return input_[:, :, :, self.start:self.end:self.step, ...]
        else:
            # 对于更高维度，使用 torch.narrow
            if self.end is None:
                self.end = input_.shape[self.dim]
            return torch.narrow(input_, self.dim, self.start, (self.end - self.start + self.step - 1) // self.step)


if __name__ == "__main__":

    # 创建测试张量
    input_tensor = torch.randn((1, 1, 6144, 256), dtype=torch.float16)
    
    # 实例化测试类并执行 forward 方法
    slice_op = TestSlice(dim=3, start=-4, end=256, step=1).eval()
    output_tensor = slice_op.forward(input_tensor)
    
    print("Input shape:", input_tensor.shape)
    print("Output shape:", output_tensor.shape)
    print("Input tensor:", input_tensor)
    print("Output tensor:", output_tensor)

    # 创建输出目录
    os.makedirs('test_slice', exist_ok=True)
    os.makedirs('test_slice/ref_data', exist_ok=True)

    # 保存输入和输出张量
    np.array(input_tensor).tofile("test_slice/ref_data/in0.bin")
    np.array(output_tensor).tofile("test_slice/ref_data/out0_ref.bin")
    
    # 跟踪模型
    traced = symbolic_trace(slice_op)

    # 导出模型
    prog = torch.export.export(
        traced, 
        (torch.randn([1, 1, 6144, 256], dtype=torch.float16), ), 
        strict=False
    )

    print("=" * 20 + "exported_program" + "=" * 20)
    print(prog)

    # 导入为 MLIR 模块
    module = fx.export_and_import(
        prog,
        output_type=OutputType.TX8BE,
        # output_type=OutputType.TORCH,
        enable_ir_printing=True,
        verbose=True,
    )

    print(module)

    # 保存 MLIR 模块为二进制文件
    def export_bc_file(module, filename):
        binary_data = module.operation.get_asm(binary=True)
        with open(filename, "wb") as f:
            f.write(binary_data)

    export_bc_file(module, "test_slice/test_slice.mlir")
