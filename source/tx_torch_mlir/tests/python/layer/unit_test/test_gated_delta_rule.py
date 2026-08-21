from dataclasses import dataclass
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
import torch
from torch import nn
from torch.fx import symbolic_trace

import numpy as np
import os
from torch_mlir import fx

from torch_mlir.compiler_utils import (
    OutputType,
)
import torch_mlir.layer.tx_ops

class TestGatedDeltaRuleV2(nn.Module):
    def __init__(
        self,
        head_k_dim
    ):
        super().__init__()
        self.scale = 1 / (head_k_dim ** 0.5)

    def forward(self,
        query: torch.Tensor,             # [1, q_len, key_heads, head_k_dim]
        key: torch.Tensor,               # [1, q_len, key_heads, head_k_dim]
        value: torch.Tensor,             # [1, q_len, value_heads, head_v_dim]
        g: torch.Tensor,                 # [1, q_len, value_heads]
        beta: torch.Tensor,              # [1, q_len, value_heads]
        recurrent_state: torch.Tensor,   # [page_num, head_num, block_size, head_dim] (prefix holds [value_heads, head_k_dim, head_v_dim] state)
        q_lens: torch.Tensor,            # [batch_num, 1]
        pre_state_indices: torch.Tensor, # [batch_num, 1]  read slot; -1 => no prior state (use zeros)
        cur_state_indices: torch.Tensor, # [batch_num, 1]  write slot
        mask_g: torch.Tensor,            # [chunk_size, chunk_size]
        mask_chunk: torch.Tensor,        # [chunk_size, chunk_size]
        eye: torch.Tensor,               # [chunk_size, chunk_size]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        core_attn_out, recurrent_state = torch.ops.rpu.gated_delta_rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
            recurrent_states=recurrent_state,
            scale=self.scale,
            q_lens=q_lens,
            pre_state_indices=pre_state_indices,
            cur_state_indices=cur_state_indices,
            mask_g=mask_g,
            mask_chunk=mask_chunk,
            eye=eye,
        )
        return core_attn_out, recurrent_state

def export_bc_file(module, filename):
    binary_data = module.operation.get_asm(binary=True)
    try:
        with open(filename, "wb") as f:
            f.write(binary_data)
    except Exception as e:
        print(f"失败：{e}，错误码：{getattr(e, 'errno', -1)}")

def export_in_subprocess(model_trace, tp, output_file):
    tp_mesh = {1: (1, 1), 2: (1, 2), 4: (2, 2), 8: (2, 4), 16: (2, 8)}
    try:
        module = fx.export_and_import(
            model_trace,
            # output_type=OutputType.TORCH,
            output_type=OutputType.TX8BE,
            enable_ir_printing=False,
            verbose=False,
            tensor_parallel=tp,
            chip_mesh=tp_mesh[tp]
        )
        export_bc_file(module, output_file)
        print("=" * 20 + "exported_success" + "=" * 20)
    except Exception as e:
        print("=" * 20 + "exported_fail" + "=" * 20)

def save_tensor_to_bin(tensor: torch.Tensor,
                       name: str):
    if tensor.dtype != torch.bfloat16:
        tensor.detach().cpu().numpy().tofile(f"{name}.bin")
    else:
        with open (f"{name}.bin", 'wb') as f:
            f.write(tensor.detach().cpu().contiguous().view(torch.uint16).numpy().tobytes())

if __name__ == "__main__":

    tp_size = 8
    q_len = 1
    key_heads = 16 // tp_size
    head_k_dim = 128
    value_heads = 32 // tp_size
    head_v_dim = 128
    page_num = 16
    batch_num = q_len
    chunk_size = 512

    # v2 recurrent_states page layout: [page_num, head_num, block_size, head_dim].
    # the linear-attn state occupies the leading value_heads*head_k_dim*head_v_dim elements of each page,
    # so per-page numel (head_num*block_size*head_dim) must be >= value_heads*head_k_dim*head_v_dim.
    head_num = 8
    block_size = 128
    head_dim = 128
    assert head_num * block_size * head_dim >= value_heads * head_k_dim * head_v_dim

    query = torch.randn((1, q_len, key_heads, head_k_dim), dtype=torch.bfloat16)
    key = torch.randn((1, q_len, key_heads, head_k_dim), dtype=torch.bfloat16)
    value = torch.randn((1, q_len, value_heads, head_v_dim), dtype=torch.bfloat16)
    g = torch.randn((1, q_len, value_heads), dtype=torch.bfloat16)
    beta = torch.randn((1, q_len, value_heads), dtype=torch.bfloat16)
    recurrent_state = torch.randn((page_num, head_num, block_size, head_dim), dtype=torch.bfloat16)
    q_lens = torch.tensor([[1] for _ in range(batch_num)], dtype=torch.int64)
    # read slot (pre) and write slot (cur); here read & write the same slot (decode continuation)
    pre_state_indices = torch.arange(batch_num, dtype=torch.int32).unsqueeze(-1)
    cur_state_indices = torch.arange(batch_num, dtype=torch.int32).unsqueeze(-1)
    mask_g = torch.ones(chunk_size, chunk_size, dtype=torch.bfloat16).tril()
    mask_chunk = torch.ones(chunk_size, chunk_size, dtype=torch.bfloat16).tril(diagonal=-1)
    eye = torch.eye(chunk_size, chunk_size, dtype=torch.bfloat16)

    if q_len == 1:
        root_dir = "./temp/test_gated_delta_rule/"
    else:
        root_dir = f"./temp/test_gated_delta_rule/batch{q_len}"
    os.makedirs(root_dir, exist_ok=True)
    os.makedirs(f'{root_dir}/ref_data', exist_ok=True)

    input_list = [
        query,
        key,
        value,
        g,
        beta,
        recurrent_state,
        q_lens,
        pre_state_indices,
        cur_state_indices,
        mask_g,
        mask_chunk,
        eye,
    ]

    for i, item in enumerate(input_list):
        print(f"input{i}, shape: {item.shape}")
        save_tensor_to_bin(item, f"{root_dir}/ref_data/in{i}")

    print(f"before: {recurrent_state.data_ptr()}")

    gated_delta_rule = TestGatedDeltaRuleV2(head_k_dim).eval()
    core_attn_out, recurrent_state = gated_delta_rule.forward(
        query,
        key,
        value,
        g=g,
        beta=beta,
        recurrent_state=recurrent_state,
        q_lens=q_lens,
        pre_state_indices=pre_state_indices,
        cur_state_indices=cur_state_indices,
        mask_g=mask_g,
        mask_chunk=mask_chunk,
        eye=eye,
    )

    print(f"after: {recurrent_state.data_ptr()}")

    save_tensor_to_bin(core_attn_out, f"{root_dir}/ref_data/out0_ref")
    save_tensor_to_bin(recurrent_state, f"{root_dir}/ref_data/out1_ref")

    prog = torch.export.export(
        gated_delta_rule,
        tuple(input_list),
        strict=False
    )

    print("=" * 20 + "exported_program" + "=" * 20)
    print(prog)

    export_in_subprocess(prog, 1, f"{root_dir}/test_gated_delta_rule.mlir")
