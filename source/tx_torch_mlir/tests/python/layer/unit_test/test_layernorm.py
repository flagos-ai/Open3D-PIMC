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

class TestLayerNorm(nn.Module):

    def __init__(
        self,
        normalized_shape: Union[int, List[int], torch.Size],
        dtype : torch.dtype = torch.float16):
        super().__init__()

        self.layer_norm = nn.LayerNorm(normalized_shape, dtype=dtype)

    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        return self.layer_norm(input_)

if __name__ == "__main__":

    head_num = 8
    head_dim = 128
    seq_len = 40
    input_tensor = torch.randn((head_num, seq_len, head_dim), dtype=torch.float16)
    layer_norm = TestLayerNorm(head_dim).eval()
    #  layer_norm = TestLayerNorm((seq_len, head_dim, )).eval()
    output_tensor = layer_norm.forward(input_tensor)

    print(input_tensor)
    print(output_tensor)

    os.makedirs('test_layer_norm', exist_ok=True)
    os.makedirs('test_layer_norm/ref_data', exist_ok=True)

    np.array(input_tensor).tofile("test_layer_norm/ref_data/in0.bin")
    np.array(output_tensor).tofile("test_layer_norm/ref_data/out0_ref.bin")

    traced = symbolic_trace(layer_norm)

    prog = torch.export.export(
        traced, 
        (torch.randn([head_num, seq_len, head_dim], dtype=torch.float16), ), 
        strict=False
    )

    print("=" * 20 + "exported_program" + "=" * 20)
    print(prog)

    module = fx.export_and_import(
        prog,
        #output_type=OutputType.TORCH,
        output_type=OutputType.TX8BE,
        enable_ir_printing=True,
        verbose=True,
    )

    print(module)

    def export_bc_file(module, filename):
        binary_data = module.operation.get_asm(binary=True)
        with open(filename, "wb") as f:
            f.write(binary_data)
            print(f"write {filename} successfully!")

    export_bc_file(module, "test_layer_norm/test_layer_norm.mlir")

