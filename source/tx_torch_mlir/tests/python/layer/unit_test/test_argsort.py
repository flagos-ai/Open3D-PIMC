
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

def export_bc_file(module, filename):

    binary_data = module.operation.get_asm(binary=True)

    with open(filename, "wb") as f:
        f.write(binary_data)

def export_in_subprocess(model_trace):
    try:
        module = fx.export_and_import(
            model_trace,
            output_type=OutputType.TX8BE,
            enable_ir_printing=True,
            verbose=True,
        )
        export_bc_file(module, "test_argsort/test_argsort.mlir")
        print("=" * 20 + "exported_success" + "=" * 20)
    except Exception as e:
        print("=" * 20 + "exported_fail" + "=" * 20)

class TestArgsort(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, input_) -> torch.Tensor:

        output = torch.argsort(input_, dim=-1, descending=False, stable=True)
        return output


if __name__ == "__main__":

    # arr = np.arange(2048, dtype=np.uint16)
    # np.random.shuffle(arr)
    # input_tensor = torch.from_numpy(arr.astype(np.float16))

    input_tensor = torch.randn((2691), dtype=torch.float16)
    model = TestArgsort().eval()
    output_tensor = model.forward(input_tensor)
    
    print(input_tensor.shape)
    print(input_tensor)
    print(output_tensor)

    os.makedirs('test_argsort', exist_ok=True)
    os.makedirs('test_argsort/ref_data', exist_ok=True)

    np.array(input_tensor).tofile("test_argsort/ref_data/in0.bin")
    np.array(output_tensor).tofile("test_argsort/ref_data/out0_ref.bin")
    
    prog = torch.export.export(
        model, 
        (torch.randn([2691], dtype=torch.float16), ), 
        strict=False
    )

    print("=" * 20 + "exported_program" + "=" * 20)
    print(prog)

    export_in_subprocess(prog)

    # cmodel vaild example
    # cp -r test_argsort/ ./toolchain/compiler/mlir_hlo/tx8be-mlir/external/tx8-model-zoo/tx8be-model/torch/inference
    # run_model_test torch inference test_argsort --option=\"--codegen_path=test_argsort--debug_mode=1\" > ci_2_sglang.log 2>&1
