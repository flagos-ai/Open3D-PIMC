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

class TestGatherCacheOp(nn.Module):
    def __init__(self, axis : int = 0):
        super().__init__()
        self.axis = axis
        
    def forward(self, input_tensor: torch.Tensor, indices_tensor: torch.Tensor) -> torch.Tensor:
        print(f"input_tensor.shape: {input_tensor.shape}")
        output = torch.ops.rpu.gather_cache_op(input_tensor, indices_tensor, self.axis)
        return output

def compress_shape(input_shape, axis):
    """
    压缩指定维度的形状
    :param input_shape: 输入形状元组
    :param axis: 需要压缩的维度索引
    :return: 压缩后的形状元组
    """
    if axis < 0 or axis >= len(input_shape):
        raise ValueError("维度索引超出范围")
    
    # 使用切片去掉指定维度
    return input_shape[:axis] + input_shape[axis+1:]

    # print(compress_shape(shape, 0))  # 输出: (4, 5)

if __name__ == "__main__":

    input_tensor = torch.randn(3, 5)
    axis = 0
    # input_tensor = torch.randn(1,128,32)
    # axis = 1
    # 后端非tensor格式类型的输入不支持，所以转成常量
    # axis = random.randint(0, 2)
    # indices_shape = compress_shape(input_tensor.shape, axis)
    indices_shape = [4]
    indices_tensor = torch.randint(0, input_tensor.shape[axis], indices_shape)
    print(indices_tensor)
    # 初始化模型并进行推理
    gather_cache = TestGatherCacheOp(axis).eval()
    output_tensor = gather_cache.forward(input_tensor, indices_tensor)

    # 创建测试目录并保存参考数据
    os.makedirs('test_gather_cache', exist_ok=True)
    os.makedirs('test_gather_cache/ref_data', exist_ok=True)

    # 保存二进制参考数据
    np.array(input_tensor.cpu()).tofile("test_gather_cache/ref_data/in0.bin")
    np.array(indices_tensor.cpu()).tofile("test_gather_cache/ref_data/in1.bin")
    np.array(axis).tofile("test_gather_cache/ref_data/in2.bin")
    np.array(output_tensor.cpu()).tofile("test_gather_cache/ref_data/out0_ref.bin")

    # 使用torch.fx进行符号追踪
    traced = symbolic_trace(gather_cache)

    # 导出程序
    prog = torch.export.export(
        traced,
        (input_tensor,
        indices_tensor),
        strict=False
    )

    print("=" * 20 + "exported_program" + "=" * 20)
    print(prog)

    # 转换为MLIR模块
    module = fx.export_and_import(
        prog,
        output_type=OutputType.TORCH,
        enable_ir_printing=True,
        verbose=True,
    )

    print(module)

    # 导出MLIR字节码文件
    def export_bc_file(module, filename):
        binary_data = module.operation.get_asm(binary=True)
        with open(filename, "wb") as f:
            f.write(binary_data)

    export_bc_file(module, "test_gather_cache/test_gather_cache.mlir")
