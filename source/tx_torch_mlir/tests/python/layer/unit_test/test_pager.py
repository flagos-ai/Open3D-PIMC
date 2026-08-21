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
import random

class TestPagerOp(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input_tensor: torch.Tensor, page_info: torch.Tensor) -> torch.Tensor:
        output = torch.ops.rpu.pager_op(input_tensor, page_info, None)
        return output
    
    # 不支持None 作为入参， 如果需要传入end_indices 可以用这个出图， 调用同理
    # def forward(self, input_tensor: torch.Tensor, page_info: torch.Tensor, end_indices: torch.Tensor) -> torch.Tensor:
    #     output = torch.ops.rpu.pager_op(input_tensor, page_info, end_indices)
    #     return output


if __name__ == "__main__":

    input_tensor = torch.randn(16, 32, 128, 128)
    page_info = torch.arange(0, 3, dtype=torch.int64).reshape((3,1))
    # end_indices = torch.full((16,1), 8192)
    end_indices = None
    pager = TestPagerOp().eval()
    input = ()
    if end_indices is None:
        output_tensor = pager.forward(input_tensor, page_info)
        input += (input_tensor, page_info)
    else:
        output_tensor = pager.forward(input_tensor, page_info, end_indices)
        input += (input_tensor, page_info, end_indices)
    # 创建测试目录并保存参考数据
    os.makedirs('test_pager2', exist_ok=True)
    os.makedirs('test_pager2/ref_data', exist_ok=True)

    # 保存二进制参考数据
    np.array(input_tensor.cpu()).tofile("test_pager2/ref_data/in0.bin")
    np.array(page_info.cpu()).tofile("test_pager2/ref_data/in1.bin")
    if end_indices is not None:
        np.array(end_indices.cpu()).tofile("test_pager2/ref_data/in2.bin")
    np.array(output_tensor.cpu()).tofile("test_pager2/ref_data/out0_ref.bin")

    # 使用torch.fx进行符号追踪
    traced = symbolic_trace(pager)

    # 导出程序  
    prog = torch.export.export(
        traced,
        # (input_tensor, page_info, end_indices),
        input,
        strict=False
    )

    print("=" * 20 + "exported_program" + "=" * 20)
    print(prog)

    # # 转换为MLIR模块
    module = fx.export_and_import(
        prog,
        # output_type=OutputType.TX8BE,
        output_type=OutputType.TORCH,
        enable_ir_printing=True,
        verbose=True,
    )

    # print(module)

    # 导出MLIR字节码文件
    def export_bc_file(module, filename):
        binary_data = module.operation.get_asm(binary=True)
        with open(filename, "wb") as f:
            f.write(binary_data)

    export_bc_file(module, "test_pager2/test_pager.mlir")
