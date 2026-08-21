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
from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import GlmMoeDsaConfig
from torch_mlir.common.tx_glm_indexer import TxGlmMoeDsaIndexer

def save_data(tensor, filepath):
    tensor = tensor.cpu().contiguous()
    with open(filepath, "wb") as f:
        f.write(tensor.view(torch.uint8).numpy().tobytes())

if __name__ == "__main__":
    config = GlmMoeDsaConfig()
    layer_idx = 0
    model = TxGlmMoeDsaIndexer(config, layer_idx)
    model.eval()
    
    hidden_size = config.hidden_size
    q_lora_rank = config.q_lora_rank
    block_size = 256

    #  q_len =  [12] 
    #  generated_tokens =  [2500] 
    q_len = [12, 12, 12] 
    generated_tokens =  [2500, 2500, 2500]
    batch_num = len(q_len)
    single_block_num = 32
    hidden_states = torch.randn((1, sum(q_len), hidden_size), dtype=torch.bfloat16) # B S hidden_size
    q_resid = torch.randn(1, sum(q_len), q_lora_rank, dtype=torch.bfloat16)
    cos = torch.randn(1, sum(q_len), config.qk_rope_head_dim, dtype=torch.bfloat16)
    sin = torch.randn(1, sum(q_len), config.qk_rope_head_dim, dtype=torch.bfloat16)
    position_embeddings = (cos, sin)
    cached_keys  = torch.zeros((batch_num * single_block_num, block_size, config.index_head_dim), dtype=torch.bfloat16)      #  [block_num, block_size, D]
    block_tables = torch.full((batch_num, single_block_num), -1, dtype=torch.int64)                               # [batch_num, max_num_blocks_per_seq]
    global_block_index = 1
    
    for i in range(batch_num):
        if generated_tokens[i] == 0:
            continue

        num_blocks_per_context = math.ceil(generated_tokens[i] / block_size) 
        for j in range(num_blocks_per_context):
            block_tables[i, j] = global_block_index
            global_block_index += 1

        used_blocks = block_tables[i, :num_blocks_per_context].tolist()
        slot_tokens = generated_tokens[i]
        for block_idx, used_blocks in enumerate(used_blocks):
            tokens_in_block = min(block_size, slot_tokens)
            block_data = torch.randn((tokens_in_block, config.index_head_dim), dtype=torch.bfloat16)

            cached_keys[used_blocks, :tokens_in_block, :] = block_data
            slot_tokens -= tokens_in_block
    
    cache_loc = []
    for i in range(batch_num):
        if generated_tokens[i] == 0:
            start_pos = global_block_index * block_size
            positions = [start_pos + j for j in range(q_len[i])]
            cache_loc.extend(positions)
            global_block_index += math.ceil(q_len[i] / block_size);
        else:
            valid_blocks = [b for b in block_tables[i] if b != -1]
            if valid_blocks:
                last_block = valid_blocks[-1]
                offset = generated_tokens[i] % block_size
                start_pos = last_block * block_size + offset
                positions = [start_pos + j for j in range(q_len[i])]
                cache_loc.extend(positions)

    cache_loc = torch.tensor(cache_loc, dtype=torch.int64).unsqueeze(0) 
    context_lens = torch.tensor([[x + y for x, y in zip(q_len, generated_tokens)]], dtype=torch.int64).reshape(-1,1)     
    q_lens = torch.tensor(q_len, dtype=torch.int64).reshape(-1, 1)                                          # [batch_num, 1]
    softmax_scale = float(config.index_head_dim **-0.5)

    test_indexer_page = TxGlmMoeDsaIndexer(config, layer_idx)
    output_tensor = test_indexer_page.forward(hidden_states=hidden_states, q_resid=q_resid, position_embeddings=position_embeddings, cached_keys=cached_keys, cache_loc=cache_loc, q_lens=q_lens, block_tables=block_tables, context_lens=context_lens)
    
    os.makedirs('test_indexer_page', exist_ok=True)
    os.makedirs('test_indexer_page/ref_data', exist_ok=True)
    save_data(hidden_states, "test_indexer_page/ref_data/hidden_states.bin")
    save_data(q_resid, "test_indexer_page/ref_data/q_resid.bin")
    save_data(cos, "test_indexer_page/ref_data/cos.bin")
    save_data(sin, "test_indexer_page/ref_data/sin.bin")
    save_data(cached_keys, "test_indexer_page/ref_data/cached_keys.bin")
    save_data(cache_loc, "test_indexer_page/ref_data/cache_loc.bin")
    save_data(q_lens, "test_indexer_page/ref_data/q_lens.bin")
    save_data(block_tables, "test_indexer_page/ref_data/block_tables.bin")
    save_data(output_tensor, "test_indexer_page/ref_data/out0_ref.bin")

    traced = symbolic_trace(test_indexer_page)
    prog = torch.export.export(
        traced,
        (hidden_states, q_resid, position_embeddings, cached_keys, cache_loc, q_lens, block_tables, context_lens),
        strict=False
    )
    print("=" * 20 + "exported_program" + "=" * 20)
    print(prog)
    module = fx.export_and_import(
        prog,
        output_type=OutputType.TX8BE,
        #  output_type=OutputType.TORCH,
        enable_ir_printing=False,
        verbose=False,
    )
    print(module)
    def export_bc_file(module, filename):
        binary_data = module.operation.get_asm(binary=True)
        with open(filename, "wb") as f:
            f.write(binary_data)
            print(f"write {filename} successfully!")
    export_bc_file(module, "test_indexer_page/test_indexer_page.mlir")


