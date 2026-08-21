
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

class TestPagedMLASparseAttention(nn.Module):

    def __init__(
        self,
        head_dim
        ):
        super().__init__()
        self.scale_value = 1 / math.sqrt(head_dim)

    def forward(self, qrope_states, qnope_states, krope_states, kv_states, 
                    block_tables, context_lens, q_lens, topk_indices) -> torch.Tensor:
        
        output = torch.ops.rpu.paged_mla_sparse_attention_op(qrope_states, qnope_states, krope_states, kv_states, 
                       block_tables, context_lens, q_lens, self.scale_value, topk_indices)
        return output


if __name__ == "__main__":

    head_num = 128
    qrope_dim = 64
    qnope_dim = 512
    
    head_dim = 128
    
    max_q_len = 4096
    block_size = 256
    block_num = max_q_len // block_size
    batch_num = 1
    
    qrope_states = torch.zeros((1, head_num, max_q_len, qrope_dim), dtype=torch.float16)       # [1, num_attention_heads, q_len, head_dim_0]
    qnope_states = torch.zeros((1, head_num, max_q_len, qnope_dim), dtype=torch.float16)       # [1, num_attention_heads, q_len, head_dim_1]
    krope_states = torch.zeros((block_num + 1, block_size, qrope_dim), dtype=torch.float16)    # [num_blocks, block_size, head_dim_1]
    kv_states = torch.zeros((block_num + 1, block_size, qnope_dim), dtype=torch.float16)       # [num_blocks, block_size, head_dim_0]
    block_tables = torch.ones((1, block_num), dtype=torch.int64)                               # [batch_num, max_num_blocks_per_seq]
    context_lens = torch.ones([1, 1], dtype=torch.int64)                                       # [batch_num, 1]
    q_lens = torch.ones([1, 1], dtype=torch.int64)                                             # [batch_num, 1]
    topk_indices = torch.zeros((max_q_len, min(2048, 1)), dtype=torch.int64)                   # [q_len, min(2048, q len item)]


    test_paged_mla_sparse_attention = TestPagedMLASparseAttention(head_dim).eval()
    output_tensor = test_paged_mla_sparse_attention.forward(qrope_states, qnope_states, krope_states, kv_states, block_tables, context_lens, q_lens, topk_indices)

    traced = symbolic_trace(test_paged_mla_sparse_attention)

    prog = torch.export.export(
        traced, 
        (qrope_states, qnope_states, krope_states, kv_states, block_tables, context_lens, q_lens, topk_indices), 
        strict=False
    )

    print("=" * 20 + "exported_program" + "=" * 20)
    print(prog)

    module = fx.export_and_import(
        prog,
        output_type=OutputType.TX8BE,  #TX8BE, TORCH
        enable_ir_printing=True,
        verbose=True,
    )

    print(module)
