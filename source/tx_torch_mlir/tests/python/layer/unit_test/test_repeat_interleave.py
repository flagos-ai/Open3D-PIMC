
import numpy as np

import torch
from torch import nn
from torch.library import Library, impl, register_fake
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

def repeat_interleave_with_cat(x, repeats=2, dim=2):
    batch_size, sequence_length, _, head_dim = x.shape
    x_l = [x for i in range(repeats)]
    x = torch.cat(x_l, dim+1)
    return x.reshape(batch_size, sequence_length, -1, head_dim)

class TestRepeat(nn.Module):
    def __init__(self, repeats, dim):
        super().__init__()
        self.repeats = repeats
        self.dim = dim

    def forward(self, input) -> torch.Tensor:
        output = repeat_interleave_with_cat(input, self.repeats, self.dim) # torch.ops.rpu.repeat_interleave_op(input, self.repeats, self.dim)
        return output

if __name__ == "__main__":

    head_dim = 7168
    seq_len = 20
    input_tensor = torch.randn((1, seq_len, 1, head_dim), dtype=torch.float16)

    op = TestRepeat(64, 2).eval()
    output_tensor = op.forward(input_tensor)

    os.makedirs('test_repeat', exist_ok=True)
    os.makedirs('test_repeat/ref_data', exist_ok=True)

    np.array(input_tensor).tofile("test_repeat/ref_data/in0.bin")
    np.array(output_tensor).tofile("test_repeat/ref_data/out0_ref.bin")

    traced = symbolic_trace(op)

    prog = torch.export.export(
        traced, 
        (torch.ones((1, seq_len, 1, head_dim), dtype=torch.float16),), 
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

        export_bc_file(module, "test_repeat/test_repeat.mlir")

    export_in_subprocess(prog)
    # cmodel vaild example
    # cp -r test_repeat/ /login_home/zhangzhao/codes/tx81/compiler/mlir_hlo/tx8be-mlir/external/tx8-model-zoo/tx8be-model/torch/inference
    # run_model_test torch inference test_repeat --option=\"--codegen_path=test_repeat--debug_mode=1\" > ci_2_sglang.log 2>&1
