
import numpy as np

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

import torch.nn.functional as F
import numpy as np
import os

from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm as GemmaRMSNorm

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

import argparse

class TestReshape(nn.Module):
    def __init__(self, target_shape):
        self.target_shape = target_shape
        super().__init__()

    def forward(self, input_) -> torch.Tensor:
        output = torch.ops.rpu.reshape_op(input_, self.target_shape, 1)
        return output

if __name__ == "__main__":
    
    head_dim = 64
    seq_len = 1536
    input_tensor = torch.randn((seq_len, head_dim), dtype=torch.float16)

    target_shape = [3, -1, head_dim]
    reshape = TestReshape(target_shape).eval()
    output_tensor = reshape.forward(input_tensor)


    os.makedirs('test_reshape', exist_ok=True)
    os.makedirs('test_reshape/ref_data', exist_ok=True)

    np.array(input_tensor).tofile("test_reshape/ref_data/in0.bin")
    np.array(output_tensor).tofile("test_reshape/ref_data/out0_ref.bin")

    traced = symbolic_trace(reshape)
    
    prog = torch.export.export(
        traced, 
        (torch.ones((seq_len, head_dim), dtype=torch.float16),), 
        strict=False
    )

    print("=" * 20 + "exported_program" + "=" * 20)
    print(f"prog : {prog}" )

    def export_in_subprocess(prog):
        module = fx.export_and_import(
            prog,
            # output_type=OutputType.TORCH,
            output_type=OutputType.TX8BE,
            enable_ir_printing=True,
            verbose=True,
        )

        print(f"module : {module}")

        def export_bc_file(module, filename):

            binary_data = module.operation.get_asm(binary=True)

            with open(filename, "wb") as f:
                f.write(binary_data)

        export_bc_file(module, "test_reshape/test_reshape.mlir")

    export_in_subprocess(prog)
    # cmodel vaild example
    # cp -r test_reshape/ /login_home/zhangzhao/codes/tx81/compiler/mlir_hlo/tx8be-mlir/external/tx8-model-zoo/tx8be-model/torch/inference
    # run_model_test torch inference test_reshape --option=\"--codegen_path=test_reshape--debug_mode=1\" > ci_2_sglang.log 2>&1
