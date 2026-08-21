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

class TestPagedSparseAttention(nn.Module):

    def __init__(
        self,
        head_dim=512,
        window_size = 128,
        comprss_ratio = 0,
        ):
        super().__init__()
        self.window_size = window_size
        self.comprss_ratio = comprss_ratio
        self.scale_value = head_dim ** -0.5

    def forward(self, q_states, kv_states, block_tables, context_lens, q_lens, attn_sink, 
                sparese_cache=None, sparse_block_tables=None, sparse_context_lens=None
                ) -> torch.Tensor:
        if self.comprss_ratio == 0:
            output = torch.ops.rpu.paged_sparse_attention_op(q_states, kv_states, block_tables, context_lens,
                                                            q_lens, attn_sink, self.scale_value, self.window_size)
        else:
            output = torch.ops.rpu.paged_sparse_attention_op(q_states, kv_states, block_tables, context_lens,
                                                         q_lens, attn_sink, self.scale_value, self.window_size,
                                                         sparese_cache, sparse_block_tables, sparse_context_lens, self.comprss_ratio)
        # print(output)
        return output


if __name__ == "__main__":
    torch.manual_seed(100)
    head_num = 64
    head_dim = 512
    seq_len = 64
    block_size = 64
    sp_block_size = 4
    block_num = 33
    compress_ratio = 4
    os.makedirs('test_paged_sparse_attention', exist_ok=True)
    os.makedirs('test_paged_sparse_attention/ref_data', exist_ok=True)
    q = torch.rand((1, head_num, seq_len, head_dim), dtype=torch.bfloat16) * 2 - 1
    kv = torch.rand((block_num, 64, head_dim), dtype=torch.bfloat16) * 2 - 1
    attn_sink = torch.rand((head_num), dtype=torch.float32) * 2 - 1
    block_tables = torch.zeros((1, block_num), dtype=torch.int64)
    block_tables[0, 0] = 1
    context_lens = torch.zeros([1, 1], dtype=torch.int64)
    context_lens[0, 0] = seq_len
    q_lens = torch.zeros([1, 1], dtype=torch.int64)
    q_lens[0, 0] = seq_len
    sparse_kv = torch.rand((block_num, sp_block_size, head_dim), dtype=torch.bfloat16) * 2 - 1
    sparse_block_tables = torch.zeros((1, block_num), dtype=torch.int64)
    for i in range(seq_len//compress_ratio):
        sparse_block_tables[0, i] = i+1
    sparse_context_lens = context_lens//compress_ratio

    test_paged_sparse_attention = TestPagedSparseAttention(head_dim, comprss_ratio=compress_ratio).eval()
    if compress_ratio == 0:
        output_tensor = test_paged_sparse_attention.forward(
            q, kv, block_tables, context_lens, q_lens, attn_sink)
    else:
        output_tensor = test_paged_sparse_attention.forward(
            q, kv, block_tables, context_lens, q_lens, attn_sink, sparse_kv, sparse_block_tables, sparse_context_lens)

    q.view(torch.uint16).numpy().tofile("test_paged_sparse_attention/ref_data/in0.bin")
    kv.view(torch.uint16).numpy().tofile("test_paged_sparse_attention/ref_data/in1.bin")
    block_tables.numpy().tofile("test_paged_sparse_attention/ref_data/in2.bin")
    context_lens.numpy().tofile("test_paged_sparse_attention/ref_data/in3.bin")
    q_lens.numpy().tofile("test_paged_sparse_attention/ref_data/in4.bin")
    attn_sink.numpy().tofile("test_paged_sparse_attention/ref_data/in5.bin")
    if compress_ratio > 0:
        sparse_kv.view(torch.uint16).numpy().tofile("test_paged_sparse_attention/ref_data/in6.bin")
        sparse_block_tables.numpy().tofile("test_paged_sparse_attention/ref_data/in7.bin")
        sparse_context_lens.numpy().tofile("test_paged_sparse_attention/ref_data/in8.bin")

    output_tensor.view(torch.uint16).numpy().tofile("test_paged_sparse_attention/ref_data/out0_ref.bin")    
    traced = symbolic_trace(test_paged_sparse_attention)
    if compress_ratio == 0:
        prog = torch.export.export(
            traced,
            (q, kv, block_tables, context_lens, q_lens, attn_sink),
            strict=False
        )
    else:
        prog = torch.export.export(
            traced,
            (q, kv, block_tables, context_lens, q_lens, attn_sink, sparse_kv, sparse_block_tables, sparse_context_lens),
            strict=False
        )

    print("=" * 20 + "exported_program" + "=" * 20)
    print(prog)

    module = fx.export_and_import(
        prog,
        output_type=OutputType.TX8BE,
        enable_ir_printing=False,
        verbose=True,
    )
    print(module)
    def export_bc_file(module, filename):

        binary_data = module.operation.get_asm(binary=True)

        with open(filename, "wb") as f:
            f.write(binary_data)
            print(f"write {filename} successfully!")

    export_bc_file(module, "test_paged_sparse_attention/test_paged_sparse_attention.mlir")
