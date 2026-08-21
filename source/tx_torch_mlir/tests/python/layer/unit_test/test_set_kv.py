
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

class TestSetPagedKV(nn.Module):

    def __init__(
        self,
        ):
        super().__init__()

    def forward(self, kv_cache, kv_states, cache_loc, q_lens) -> torch.Tensor:
        output = torch.ops.rpu.set_paged_kv_op(kv_cache, kv_states, cache_loc, q_lens)
        return output


if __name__ == "__main__":

    kv_head_num = 8
    max_q_len = 4096
    block_size = 256
    block_num = max_q_len // block_size
    head_dim = 128
    batch_num = 1

    kv_cache = torch.zeros((block_num, kv_head_num, block_size, head_dim), dtype=torch.float16)
    kv_states = torch.randn((1, kv_head_num, max_q_len, head_dim), dtype=torch.float16)
    cache_loc = torch.arange(0,  max_q_len, 1, dtype=torch.int64).unsqueeze(0)
    q_lens = torch.tensor([batch_num], dtype=torch.int64).unsqueeze(0)
    # q_lens = None
    set_paged_kv = TestSetPagedKV().eval()
    output_tensor = set_paged_kv.forward(kv_cache, kv_states, cache_loc, q_lens)

    os.makedirs('test_set_paged_kv', exist_ok=True)
    os.makedirs('test_set_paged_kv/ref_data', exist_ok=True)

    np.array(kv_cache).tofile("test_set_paged_kv/ref_data/in0.bin")
    np.array(kv_states).tofile("test_set_paged_kv/ref_data/in1.bin")
    np.array(cache_loc).tofile("test_set_paged_kv/ref_data/in2.bin")
    np.array(q_lens).tofile("test_set_paged_kv/ref_data/in3.bin")
    np.array(output_tensor).tofile("test_set_paged_kv/ref_data/out0_ref.bin")

    traced = symbolic_trace(set_paged_kv)

    prog = torch.export.export(
        traced, 
        (kv_cache, kv_states, cache_loc, q_lens), 
        strict=False
    )

    print("=" * 20 + "exported_program" + "=" * 20)
    print(prog)

    module = fx.export_and_import(
        prog,
        output_type=OutputType.TORCH,
        enable_ir_printing=True,
        verbose=True,
    )

    print(module)

    def export_bc_file(module, filename):

        binary_data = module.operation.get_asm(binary=True)

        with open(filename, "wb") as f:
            f.write(binary_data)

    export_bc_file(module, "test_set_paged_kv/test_set_paged_kv.mlir")

    # cmodel vaild example
    # cp -r test_set_kv/ ./toolchain/compiler/mlir_hlo/tx8be-mlir/external/tx8-model-zoo/tx8be-model/torch/inference
    # run_model_test torch inference test_set_kv --option=\"--codegen_path=test_set_kv--debug_mode=1\" > ci_2_sglang.log 2>&1
