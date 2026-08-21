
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
import torch.nn.functional as F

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

class TestPagedAttnScoreTopK(nn.Module):

    def __init__(
        self, 
        hidden_size: int,
        n_heads: int,
        index_topk: int,
        softmax_scale: float,
        tp_size = 1, 
        ) -> None:
        super().__init__()
        self.tp_size = tp_size
        self.hidden_size = hidden_size
        self.n_heads = n_heads
        self.index_topk = index_topk
        self.softmax_scale = softmax_scale
        # self.weights_proj = nn.Linear(self.hidden_size, self.n_heads, bias=False)

    def forward(self, q_states, k_cached, scores_weights, block_tables, context_lens, q_lens):
        topk_indices = torch.ops.rpu.paged_attn_score_topk_op(q_states, k_cached, scores_weights, block_tables, context_lens, q_lens, self.index_topk, self.softmax_scale)
        return topk_indices
    
def bfloat16_to_bytes(tensor, ref_data_dir_name):
    import ctypes

    tensor = tensor.contiguous()
    storage = tensor.storage()
    ptr = storage.data_ptr()
    num_elements = storage.size()
    element_size = 2
    byte_data = (ctypes.c_ubyte * (num_elements * element_size)).from_address(ptr)
    with open(f"{ref_data_dir_name}", "wb") as f:
        f.write(np.array(byte_data).tobytes())
        # return np.array(byte_data).tobytes()
    
    
if __name__ == "__main__":
    tp_size = 1
    hidden_size = 128 #6144
    intermediate_size = 256 #12288
    index_topk = 2048
    head_dim = 64
    index_n_heads = 32
    single_block_num = 32
    block_size = 128
    q_len =  [1] # [12, 1, 1, 5] #[12, 1, 1, 5]
    batch_num = len(q_len)
    context_len =  [30] #[0, 150, 50, 0]  # [0, 150, 50, 0] [30]
    hidden_states = torch.randn((1, sum(q_len), hidden_size), dtype=torch.bfloat16) # B S hidden_size
    q_states = torch.randn((1, sum(q_len), index_n_heads, head_dim), dtype=torch.bfloat16) # [B, S, H, D]
    k_cached  = torch.randn((batch_num * single_block_num, block_size, head_dim), dtype=torch.bfloat16)      #  [block_num, block_size, D]  # [B, T, D]
    scores_weights = torch.randn((1, sum(q_len), index_n_heads), dtype=torch.bfloat16)      # # [B, S, H]
    attention_mask = torch.randn((1, sum(q_len), block_size), dtype=torch.bfloat16)      # [B, S, T]
    block_tables = torch.full((batch_num, single_block_num), -1, dtype=torch.int64)                               # [batch_num, max_num_blocks_per_seq]
    global_block_index = 1
    num_blocks_per_seq = [math.ceil(l / block_size) for l in [x + y for x, y in zip(q_len, context_len)]]
    for i, num_blocks in enumerate(num_blocks_per_seq):
        for j in range(num_blocks):
            block_tables[i, j] = global_block_index
            global_block_index += 1

    context_lens = torch.tensor([[x + y for x, y in zip(q_len, context_len)]], dtype=torch.int64).reshape(-1,1)                                       # [batch_num, 1]
    q_lens = torch.tensor(q_len, dtype=torch.int64).reshape(-1, 1)                                          # [batch_num, 1]

    softmax_scale = float(head_dim **-0.5)
    score_topk = TestPagedAttnScoreTopK(hidden_size = hidden_size, n_heads=index_n_heads, index_topk=index_topk, softmax_scale=softmax_scale).eval()
    # 将模型权重转为float16，与输入保持一致
    # score_topk = score_topk.half()
    output_tensor = score_topk.forward(q_states, k_cached, scores_weights, block_tables, context_lens, q_lens)

    os.makedirs('test_paged_attn_score_topk', exist_ok=True)
    os.makedirs('test_paged_attn_score_topk/ref_data', exist_ok=True)

    bfloat16_to_bytes(q_states, "test_paged_attn_score_topk/ref_data/in_q_states.bin")
    bfloat16_to_bytes(k_cached, "test_paged_attn_score_topk/ref_data/in_k_cached.bin")
    bfloat16_to_bytes(scores_weights, "test_paged_attn_score_topk/ref_data/in_scores_weights.bin")
    bfloat16_to_bytes(block_tables, "test_paged_attn_score_topk/ref_data/in_block_tables.bin")
    bfloat16_to_bytes(context_lens, "test_paged_attn_score_topk/ref_data/in_context_lens.bin")
    bfloat16_to_bytes(q_lens, "test_paged_attn_score_topk/ref_data/in_q_lens.bin")
    bfloat16_to_bytes(output_tensor, "test_paged_attn_score_topk/ref_data/out0_topk_indices_ref.bin")
    
    # q_states.numpy().tofile("test_paged_attn_score_topk/ref_data/in_q_states.bin")
    # k_cached.numpy().tofile("test_paged_attn_score_topk/ref_data/in_k_cached.bin")
    # scores_weights.numpy().tofile("test_paged_attn_score_topk/ref_data/in_scores_weights.bin")
    # attention_mask.numpy().tofile("test_paged_attn_score_topk/ref_data/in_attention_mask.bin")
    # block_tables.numpy().tofile("test_paged_attn_score_topk/ref_data/in_block_tables.bin")
    # context_lens.numpy().tofile("test_paged_attn_score_topk/ref_data/in_context_lens.bin")
    # q_lens.numpy().tofile("test_paged_attn_score_topk/ref_data/in_q_lens.bin")
    # output_tensor.numpy().tofile("test_paged_attn_score_topk/ref_data/out0_topk_indices_ref.bin")
    
    traced = symbolic_trace(score_topk)

    prog = torch.export.export(
        traced, 
        (q_states, k_cached, scores_weights, block_tables, context_lens, q_lens,), 
        strict=False
    )

    print("=" * 20 + "exported_program" + "=" * 20)
    print(prog)

    module = fx.export_and_import(
        prog,
        output_type=OutputType.TX8BE,
        enable_ir_printing=True,
        verbose=True,
        tensor_parallel=tp_size,
        chip_mesh=(1, 1)
    )

    print(module)

    def export_bc_file(module, filename):

        binary_data = module.operation.get_asm(binary=True)

        with open(filename, "wb") as f:
            f.write(binary_data)

    export_bc_file(module, "test_paged_attn_score_topk/test_paged_attn_score_topk.mlir")

    # cmodel vaild example
    # cp -r test_mlp/ ./toolchain/compiler/mlir_hlo/tx8be-mlir/external/tx8-model-zoo/tx8be-model/torch/inference
    # run_model_test torch inference test_mlp --option=\"--codegen_path=test_mlp--debug_mode=1\" > ci_2_sglang.log 2>&1
