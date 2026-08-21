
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

class TestWindow(nn.Module):
    def __init__(self, image_size, seq_len):
        super().__init__()
        self.patch_size = 14
        self.window_size = 112
        self.spatial_merge_size = 2
        self.spatial_merge_unit = 4
        self.vit_merger_window_size = self.window_size // self.spatial_merge_size // self.patch_size
        self.image_w = image_size[1]
        self.image_h = image_size[0]
        self.window_index_size = 1 * (math.ceil(float(self.image_h)/self.patch_size) // self.spatial_merge_size) * (math.ceil(float(self.image_w)/self.patch_size) // self.spatial_merge_size)
        self.seq_len = seq_len

    def forward(self, hidden_state, grid_thw) -> torch.Tensor:
        # output = input_.view(self.shape)
        outputs = torch.ops.rpu.get_window_index_and_mask2D_op(
            grid_thw, self.vit_merger_window_size, self.spatial_merge_size, self.spatial_merge_unit, 
            hidden_state, self.seq_len, self.window_index_size)

        return outputs

if __name__ == "__main__":

    image_size = [14 * 2, 14 * 6]
    # image_w = 1932
    # image_h = 1092
    seq_len = int(image_size[0]/14) * int(image_size[1]/14)
    hidden_dim = 1280
    grid_thw_data = torch.tensor([[1, int(image_size[0]/14), int(image_size[1]/14)]], dtype=torch.int)
    hidden_states = torch.randn((1), dtype=torch.float16)

    model = TestWindow(image_size, seq_len)
    window_index, attention_mask, full_window_mask = model.forward(hidden_states, grid_thw_data)

    os.makedirs('test_window', exist_ok=True)
    os.makedirs('test_window/ref_data', exist_ok=True)


    hidden_states.numpy().tofile("test_window/ref_data/in0.bin")
    grid_thw_data.numpy().tofile("test_window/ref_data/in1.bin")
    window_index.numpy().tofile("test_window/ref_data/out0_ref.bin")

    # print(window_index.dtype)
    # print(window_index.numpy().dtype)

    attention_mask.numpy().tofile("test_window/ref_data/out1_ref.bin")
    full_window_mask.numpy().tofile("test_window/ref_data/out2_ref.bin")

    prog = torch.export.export(
        model, 
        (torch.randn((1), dtype=torch.float16),
         torch.zeros((1, 3), dtype=torch.int)), 
        strict=False
    )

    print("=" * 20 + "exported_program" + "=" * 20)
    print(prog)

    module = fx.export_and_import(
        prog,
        output_type=OutputType.TX8BE,
        enable_ir_printing=True,
        verbose=True,
    )

    print(module)

    def export_bc_file(module, filename):

        binary_data = module.operation.get_asm(binary=True)

        with open(filename, "wb") as f:
            f.write(binary_data)

    export_bc_file(module, "test_window/test_window.mlir")

    # cmodel vaild example
    # cp -r test_linear/ ./toolchain/compiler/mlir_hlo/tx8be-mlir/external/tx8-model-zoo/tx8be-model/torch/inference
    # run_model_test torch inference test_linear --option=\"--codegen_path=test_linear--debug_mode=1\" > ci_2_sglang.log 2>&1
