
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

class TestPagedAttention(nn.Module):

    def __init__(
        self,
        head_dim
        ):
        super().__init__()
        self.scale_value = 1 / math.sqrt(head_dim)

    def forward(self, query_states, key_states, value_states, block_tables,
                seq_start_pos, q_lens) -> torch.Tensor:

        output = torch.ops.rpu.paged_attention_op(query_states, key_states, value_states, block_tables, seq_start_pos, q_lens, self.scale_value)
        return output


if __name__ == "__main__":

    # head_num = 8
    # head_dim = 128
    # max_q_len = 2
    # block_size = 256
    # block_num = max_q_len // block_size
    # kv_head_num = 8
    # batch_num = 2

    # query_states = torch.zeros((1, head_num, max_q_len, head_dim), dtype=torch.float16)    # [1, num_attention_heads, q_len, head_dim]
    # key_states = torch.zeros((block_num + 1, kv_head_num, block_size, head_dim), dtype=torch.float16)      # [num_blocks, num_heads, block_size, head_dim]
    # value_states = torch.zeros((block_num + 1, kv_head_num, block_size, head_dim), dtype=torch.float16)      # [num_blocks, num_heads, block_size, head_dim]
    # block_tables = torch.ones([1, block_num], dtype=torch.int64)    # [batch_num, max_num_blocks_per_seq]
    # seq_start_pos = torch.ones([1, 1], dtype=torch.int64)   # [batch_num, 1]
    # q_lens = torch.ones([1, 1], dtype=torch.int64)          # [batch_num, 1]

    num_attention_heads = 32
    kv_head_num = 8
    head_dim = 128
    q_len = 2
    block_size = 256
    num_blocks = 129
    batch_num=2
    q_lens=torch.tensor([[1], [1]],dtype=torch.int64)
    seq_start_pos=torch.tensor([[2], [3]],dtype=torch.int64)
    block_tables=torch.tensor([
        [1, 0, 0, 0, 0, 0, 0, 0],
        [3, 6, 0, 0, 0, 0, 0, 0],
    ], dtype=torch.int64)


    q_shape = [1, num_attention_heads, q_len, head_dim]
    k_shape = [num_blocks, kv_head_num, block_size, head_dim]
    v_shape = [num_blocks, kv_head_num, block_size, head_dim]
    oshape = [q_len, num_attention_heads * head_dim]
    query_states = torch.tensor(np.random.uniform(-1.0, 1.0, size=q_shape)).half()
    key_states = torch.tensor(np.random.uniform(-1.0, 1.0, size=k_shape)).half()
    value_states = torch.tensor(np.random.uniform(-1.0, 1.0, size=v_shape)).half()
    # query_states = torch.rand(q_shape, dtype=torch.float16)
    # key_states = torch.rand(k_shape, dtype=torch.float16)
    # value_states = torch.rand(v_shape, dtype=torch.float16)

    test_paged_attention = TestPagedAttention(head_dim).eval()
    output_tensor = test_paged_attention.forward(query_states, key_states, value_states, block_tables, seq_start_pos, q_lens)

    os.makedirs('test_paged_attention', exist_ok=True)
    os.makedirs('test_paged_attention/ref_data', exist_ok=True)

    np.array(query_states).tofile("test_paged_attention/ref_data/in0.bin")
    np.array(key_states).tofile("test_paged_attention/ref_data/in1.bin")
    np.array(value_states).tofile("test_paged_attention/ref_data/in2.bin")
    np.array(block_tables).tofile("test_paged_attention/ref_data/in3.bin")
    np.array(seq_start_pos).tofile("test_paged_attention/ref_data/in4.bin")
    np.array(q_lens).tofile("test_paged_attention/ref_data/in5.bin")
    np.array(output_tensor).tofile("test_paged_attention/ref_data/out0_ref.bin")

    traced = symbolic_trace(test_paged_attention)

    prog = torch.export.export(
        traced,
        (query_states, key_states, value_states, block_tables, seq_start_pos, q_lens),
        strict=False
    )

    print("=" * 20 + "exported_program" + "=" * 20)
    print(prog)

    module = fx.export_and_import(
        prog,
        # output_type=OutputType.TX8BE,
        output_type=OutputType.TORCH,
        enable_ir_printing=False,
        verbose=False,
    )

    print(module)

    def export_bc_file(module, filename):

        binary_data = module.operation.get_asm(binary=True)

        with open(filename, "wb") as f:
            f.write(binary_data)
            print(f"write {filename} successfully!")

    export_bc_file(module, "test_paged_attention/test_paged_attention.mlir")

    # cmodel vaild example
    # cp -r test_rms_norm/ ./toolchain/compiler/mlir_hlo/tx8be-mlir/external/tx8-model-zoo/tx8be-model/torch/inference
    # run_model_test torch inference test_paged_attention --option=\"--codegen_path=test_paged_attention--debug_mode=1\" > ci_2_sglang.log 2>&1
