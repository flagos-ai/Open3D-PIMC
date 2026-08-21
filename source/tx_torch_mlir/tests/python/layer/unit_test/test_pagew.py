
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

class TestPagew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, inputs) -> torch.Tensor:
        input = inputs[0]
        indices = inputs[1]
        update = inputs[2]
        output = torch.ops.rpu.pagew_op(input, indices, update)
        return output
    
if __name__ == "__main__":

    data = torch.randn(16, 32, 128, 128)
    indices = torch.arange(0, 16, dtype=torch.int64).reshape((16,1))
    updates = torch.randn(16, 32, 128, 128)     # 新值
    pagew = TestPagew().eval()
    output_tensor = pagew.forward([data, indices, updates])
    # 打印输入输出信息
    print("输入张量形状:", data.shape)
    print("indices张量形状:", indices.shape)
    print("updates张量形状:", updates.shape)
    print("输出张量形状:", output_tensor.shape)

    os.makedirs('test_pagew_recurrent', exist_ok=True)
    os.makedirs('test_pagew_recurrent/ref_data', exist_ok=True)

    np.array(data).tofile("test_pagew_recurrent/ref_data/in0.bin")
    np.array(indices).tofile("test_pagew_recurrent/ref_data/in1.bin")
    np.array(updates).tofile("test_pagew_recurrent/ref_data/in2.bin")
    np.array(output_tensor).tofile("test_pagew_recurrent/ref_data/out0_ref.bin")
    
    traced = symbolic_trace(pagew)

    prog = torch.export.export(
        traced, 
        ([data, indices, updates],),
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

    export_bc_file(module, "test_pagew_recurrent/test_pagew_recurrent.mlir")

