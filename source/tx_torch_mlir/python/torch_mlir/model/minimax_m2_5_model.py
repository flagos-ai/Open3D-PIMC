# Modifications Copyright (c) 2026 TsingMicro  Technologies Co., Ltd. 
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Copyright 2024 DeepSeek-AI and the HuggingFace Inc. team.
# Copyright 2023 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from collections.abc import Iterable
from itertools import islice
import logging
import re
from typing import Any, List, Optional, Union, Set, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from transformers import MiniMaxM2Config
from transformers.integrations import use_kernel_forward_from_hub

from torch_mlir.common.base_config import QuantizationConfig
from torch_mlir.common.utils import (
    WeightLoader,
    add_prefix,
    default_weight_loader,
    extract_layer_index,
    get_layer_id,
    make_layers,
)
from torch_mlir.common.dumper import dump_output
from torch_mlir.model.tx8_quant import TXQuantConfig, TxLinear, dtype_map
import torch_mlir.layer.tx_ops

logger = logging.getLogger(__name__)

import numpy as np
import torch
_SAVE_COUNTER = 0
def save_tensor_to_npy_with_counter(tensor: torch.Tensor, file_path: str, max_save_times: int = 10):
    global _SAVE_COUNTER
    if _SAVE_COUNTER >= max_save_times:
        return
    _SAVE_COUNTER += 1
    print(f"[save {_SAVE_COUNTER}] tensor shape: {tensor.shape}")
    tensor = tensor.detach().cpu().contiguous()
    if tensor.dtype == torch.bfloat16:
        np_array = tensor.to(torch.float32).numpy()
    else:
        np_array = tensor.numpy()
    save_path = f"{file_path}_{_SAVE_COUNTER}.npy"
    np.save(save_path, np_array)
    print(f"[Saved {_SAVE_COUNTER}] {save_path}")

@use_kernel_forward_from_hub("RMSNorm")
class TxMiniMaxM2RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if residual is not None:
            residual = hidden_states + residual

            return (
                torch.ops.rpu.rms_norm_op(residual, self.weight, self.variance_epsilon),
                residual,
            )
        else:
            return torch.ops.rpu.rms_norm_op(
                hidden_states, self.weight, self.variance_epsilon
            )

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"

class TxMiniMaxM2RotaryEmbedding(nn.Module):
    def __init__(self, config: MiniMaxM2Config, device=None):
        super().__init__()
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings
        self.rotary_dim = getattr(config, "rotary_dim", 64)
        self.cos = nn.Parameter(
            torch.ones([self.original_max_seq_len, self.rotary_dim])
        )
        self.sin = nn.Parameter(
            torch.ones([self.original_max_seq_len, self.rotary_dim])
        )

    def forward(self):
        return self.cos, self.sin


def calc_rope_weight(config: MiniMaxM2Config, device=None):
    max_position_embeddings = config.max_position_embeddings
    rotary_dim = getattr(config, "rotary_dim", 64)
    base = getattr(config, "rope_theta", 10000)
    inv_freq = 1.0 / (
        base
        ** (
            torch.arange(0, rotary_dim, 2, dtype=torch.float, device=device)
            / rotary_dim
        )
    )
    t = torch.arange(max_position_embeddings, dtype=torch.float, device=device)
    freqs = torch.einsum("i,j->ij", t, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


class TxMiniMaxM2Experts(nn.Module):
    def __init__(self, config: MiniMaxM2Config, tp_size: int, quant_config: Optional[QuantizationConfig] = None,):
        super().__init__()
        self.num_experts = config.num_local_experts
        self.top_k = config.num_experts_per_tok
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.tp_size = tp_size

        self.slice_size = self.intermediate_size // self.tp_size
        if quant_config is not None:
            self.down_slice = self.slice_size // quant_config.group_size

        self._is_quant = quant_config is not None

        if self._is_quant:
            E = self.num_experts
            H = self.hidden_size
            I = self.intermediate_size
            c = 32 // quant_config.weight_width
            g = quant_config.group_size
            fdtype = dtype_map[quant_config.fdtype]

            self.w_slice = I // self.tp_size
            self.down_slice = self.w_slice // g

            # W8A8 gate/up weights [E, I, H] (cout, cin) for F.linear
            self.packed_gate_weights = nn.Parameter(
                torch.empty(E, I, H, dtype=torch.int8), requires_grad=False)
            self.packed_up_weights = nn.Parameter(
                torch.empty(E, I, H, dtype=torch.int8), requires_grad=False)
            self.packed_gate_scales = nn.Parameter(
                torch.zeros(E, I, dtype=torch.bfloat16), requires_grad=False)
            self.packed_up_scales = nn.Parameter(
                torch.zeros(E, I, dtype=torch.bfloat16), requires_grad=False)

            # W8A16 down weights, zeros, scales
            self.packed_down_weights = nn.Parameter(
                torch.empty(E, I, H // c, dtype=torch.int32), requires_grad=False)
            self.packed_down_zeros = nn.Parameter(
                torch.empty(E, I // g, H // c, dtype=torch.int32), requires_grad=False)
            self.packed_down_scales = nn.Parameter(
                torch.empty(E, I // g, H, dtype=fdtype), requires_grad=False)

            # Shared input scale (loaded from expert 0's up_proj.input_scale)
            self.in_scales = nn.Parameter(
                torch.ones(1, dtype=fdtype), requires_grad=False)
            self.in_zeros = torch.tensor(0)
            self.packed_up_zeros = None
            self.packed_gate_zeros = None
        else:
            self.up_proj = nn.Parameter(
                torch.empty(self.num_experts, self.intermediate_size, self.hidden_size)
            )
            self.gate_proj = nn.Parameter(
                torch.empty(self.num_experts, self.intermediate_size, self.hidden_size)
            )
            self.down_proj = nn.Parameter(
                torch.empty(self.num_experts, self.hidden_size, self.intermediate_size)
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        if hidden_states.dim() == 2:
            hidden_states = hidden_states.unsqueeze(0)
            top_k_index = top_k_index.unsqueeze(0)
            top_k_weights = top_k_weights.unsqueeze(0)
            should_squeeze = True
        else:
            should_squeeze = False

        if self.tp_size > 1:
            if self._is_quant:
                packed_up_weights=torch.ops.rpu.split_op(self.packed_up_weights, self.w_slice, dim=1)
                packed_gate_weights=torch.ops.rpu.split_op(self.packed_gate_weights, self.w_slice, dim=1)
                packed_gate_scales=torch.ops.rpu.split_op(self.packed_gate_scales, self.w_slice, dim=1)
                packed_up_scales=torch.ops.rpu.split_op(self.packed_up_scales, self.w_slice, dim=1)

                packed_down_weights=torch.ops.rpu.split_op(self.packed_down_weights, self.w_slice, dim=1)
                packed_down_zeros=torch.ops.rpu.split_op(self.packed_down_zeros, self.down_slice, dim=1)
                packed_down_scales=torch.ops.rpu.split_op(self.packed_down_scales, self.down_slice, dim=1)

                routed_parts = []
                for tp_rank in range(self.tp_size):
                    expert_out = torch.ops.rpu.expert_mlp_quant_op(
                        hidden_states,
                        top_k_index,
                        self.in_zeros,
                        self.in_scales,
                        packed_up_weights[tp_rank],
                        packed_up_scales[tp_rank],
                        packed_gate_weights[tp_rank],
                        packed_gate_scales[tp_rank],
                        packed_down_weights[tp_rank],
                        packed_down_zeros[tp_rank],
                        packed_down_scales[tp_rank],
                        self.num_experts,
                        self.top_k,
                        self.packed_up_zeros,
                        self.packed_gate_zeros,
                    )
                    routed = torch.ops.rpu.combine_expert_op(expert_out, top_k_weights, self.top_k)
                    routed_parts.append(routed)
            else:
                routed_parts = []
                up = torch.ops.rpu.split_op(self.up_proj, self.slice_size, dim=1)
                gate = torch.ops.rpu.split_op(self.gate_proj, self.slice_size, dim=1)
                down = torch.ops.rpu.split_op(self.down_proj, self.slice_size, dim=2)
                for tp_rank in range(self.tp_size):
                    expert_out = torch.ops.rpu.expert_mlp_op(
                        hidden_states,
                        top_k_index,
                        up[tp_rank],
                        gate[tp_rank],
                        down[tp_rank],
                        self.num_experts,
                        self.top_k,
                    )
                    routed = torch.ops.rpu.combine_expert_op(
                        expert_out, top_k_weights, self.top_k
                    )
                    routed_parts.append(routed)

            output = torch.ops.rpu.reduce_sum_op(routed_parts, self.tp_size)
            return output.squeeze(0) if should_squeeze else output

        else:
            if self._is_quant:
                expert_out = torch.ops.rpu.expert_mlp_quant_op(
                    hidden_states,
                    top_k_index,
                    self.in_zeros,
                    self.in_scales,
                    self.packed_up_weights,
                    self.packed_up_scales,
                    self.packed_gate_weights,
                    self.packed_gate_scales,
                    self.packed_down_weights,
                    self.packed_down_zeros,
                    self.packed_down_scales,
                    self.num_experts,
                    self.top_k,
                    self.packed_up_zeros,
                    self.packed_gate_zeros,
                )
            else:
                expert_out = torch.ops.rpu.expert_mlp_op(
                    hidden_states,
                    top_k_index,
                    self.up_proj,
                    self.gate_proj,
                    self.down_proj,
                    self.num_experts,
                    self.top_k,
                )
        output = torch.ops.rpu.combine_expert_op(expert_out, top_k_weights, self.top_k)
        return output.squeeze(0) if should_squeeze else output


class TxMiniMaxM2TopKRouter(nn.Module):
    def __init__(self, config: MiniMaxM2Config):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_local_experts
        self.hidden_dim = config.hidden_size
        self.weight = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim))

    def forward(
        self,
        hidden_states: torch.Tensor,
        e_score_correction_bias: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        router_logits = F.linear(hidden_states.to(self.weight.dtype), self.weight)
        routing_weights = torch.sigmoid(router_logits)
        top_k_weights, top_k_index = torch.ops.rpu.fused_topk_op(
            routing_weights, self.top_k, e_score_correction_bias
        )
        return router_logits, top_k_weights, top_k_index


class MiniMaxM2SparseMoeBlock(nn.Module):

    _EXPERT_STACKED_PARAMS_MAPPING_QUANT = {
        "gate_proj.weight":       ("packed_gate_weights", True),
        "gate_proj.output_scale": ("packed_gate_scales", True),
        "up_proj.weight":         ("packed_up_weights", True),
        "up_proj.output_scale":   ("packed_up_scales", True),
        "up_proj.input_scale":    ("in_scales", False),
        "down_proj.qweight":      ("packed_down_weights", True),
        "down_proj.qzeros":       ("packed_down_zeros", True),
        "down_proj.scales":       ("packed_down_scales", True),
    }

    def __init__(
        self,
        config: MiniMaxM2Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        tp_size: int = 1,
    ):
        super().__init__()
        self.tp_size = tp_size
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_local_experts
        self.hidden_size = config.hidden_size
        self.gate = TxMiniMaxM2TopKRouter(config)
        self.experts = TxMiniMaxM2Experts(config, tp_size = self.tp_size, quant_config=quant_config)
        self.e_score_correction_bias = nn.Parameter(
            torch.empty(self.num_experts, dtype=torch.bfloat16), requires_grad=False
        )

    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)
        router_logits, top_k_weights, top_k_index = self.gate(
            hidden_states, self.e_score_correction_bias
        )
        hidden_states = self.experts(hidden_states, top_k_index, top_k_weights)
        hidden_states = hidden_states.reshape(batch_size, sequence_length, hidden_dim)
        return hidden_states, router_logits


class MiniMaxM2Attention(nn.Module):
    def __init__(
        self,
        config: MiniMaxM2Config,
        layer_id: int = 0,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        tp_size: int = 1,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.layer_id = layer_id
        self.tp_size = tp_size
        self.total_num_heads = config.num_attention_heads
        self.total_num_kv_heads = config.num_key_value_heads
        self.head_dim = getattr(
            config, "head_dim", config.hidden_size // config.num_attention_heads
        )
        self.rotary_dim = getattr(config, "rotary_dim", 64)
        self.use_qk_norm = getattr(config, "use_qk_norm", False)
        self.scaling = self.head_dim**-0.5
        assert self.total_num_heads % self.tp_size == 0
        if self.total_num_kv_heads >= self.tp_size:
            assert self.total_num_kv_heads % self.tp_size == 0
        else:
            assert self.tp_size % self.total_num_kv_heads == 0
        self.num_heads = self.total_num_heads // self.tp_size
        self.num_kv_heads = max(1, self.total_num_kv_heads // self.tp_size)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim

        self.q_proj = TxLinear(
            self.hidden_size,
            self.total_num_heads * self.head_dim,
            bias=False,
            quant_config=quant_config,
            pretraining_tp=self.tp_size,
            tp_dim=0,
            prefix=add_prefix("q_proj", prefix),
        )
        self.k_proj = TxLinear(
            self.hidden_size,
            self.total_num_kv_heads * self.head_dim,
            bias=False,
            quant_config=quant_config,
            pretraining_tp=self.tp_size,
            tp_dim=0,
            prefix=add_prefix("k_proj", prefix),
        )
        self.v_proj = TxLinear(
            self.hidden_size,
            self.total_num_kv_heads * self.head_dim,
            bias=False,
            quant_config=quant_config,
            pretraining_tp=self.tp_size,
            tp_dim=0,
            prefix=add_prefix("v_proj", prefix),
        )
        self.o_proj = TxLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            pretraining_tp=self.tp_size,
            tp_dim=1,
            prefix=add_prefix("o_proj", prefix),
        )
        self.q_slicing = (self.total_num_heads * self.head_dim) // self.tp_size
        self.kv_slicing = (self.total_num_kv_heads * self.head_dim) // self.tp_size

        if self.use_qk_norm:
            self.q_norm = TxMiniMaxM2RMSNorm(
                self.total_num_heads * self.head_dim, eps=config.rms_norm_eps
            )
            self.k_norm = TxMiniMaxM2RMSNorm(
                self.total_num_kv_heads * self.head_dim, eps=config.rms_norm_eps
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        q_lens: torch.Tensor,
        cache_loc: torch.Tensor,
        k_buffer: List[torch.Tensor],
        v_buffer: List[torch.Tensor],
    ) -> torch.Tensor:
        cos, sin = position_embeddings
        if self.tp_size > 1:
            q_args = self.q_proj.get_slice_args(slice_size=self.q_slicing)
            k_args = self.k_proj.get_slice_args(slice_size=self.kv_slicing)
            v_args = self.v_proj.get_slice_args(slice_size=self.kv_slicing)                    
            q = [self.q_proj(hidden_states, **q_args[i]) for i in range(self.tp_size)]
            k = [self.k_proj(hidden_states, **k_args[i]) for i in range(self.tp_size)]
            v = [self.v_proj(hidden_states, **v_args[i]) for i in range(self.tp_size)]            
            if self.use_qk_norm:
                q_full = torch.ops.rpu.all_gather_op(q, dim=2)
                k_full = torch.ops.rpu.all_gather_op(k, dim=2)
                q_full = self.q_norm(q_full)
                k_full = self.k_norm(k_full)
            q = []
            k = []            
            for i in range(self.tp_size):
                q.append(torch.ops.rpu.tp_shared_slice_op(q_full, [0,0,self.q_slicing*i], [q_full.shape[0],q_full.shape[1],self.q_slicing*(i+1)], 1, 2))
                k.append(torch.ops.rpu.tp_shared_slice_op(k_full, [0,0,self.kv_slicing*i], [k_full.shape[0],k_full.shape[1],self.kv_slicing*(i+1)], 1, 2))            
            q = [
                torch.ops.rpu.transpose_head_op(q[i], self.head_dim)
                for i in range(self.tp_size)
            ]
            k = [
                torch.ops.rpu.transpose_head_op(k[i], self.head_dim)
                for i in range(self.tp_size)
            ]
            v = [
                torch.ops.rpu.transpose_head_op(v[i], self.head_dim)
                for i in range(self.tp_size)
            ]

            q = [torch.cat([torch.ops.rpu.apply_rotary_pos_op(
                    q[i][..., 0:self.rotary_dim], cos, sin),
                    q[i][..., self.rotary_dim:self.head_dim]], dim=3)
                    for i in range(self.tp_size)]

            k = [torch.cat([torch.ops.rpu.apply_rotary_pos_op(
                        k[i][..., 0:self.rotary_dim], cos, sin), 
                        k[i][..., self.rotary_dim:self.head_dim]], dim=3)
                        for i in range(self.tp_size)]

            for tp_rank in range(self.tp_size):
                torch.ops.rpu.set_paged_kv_op(
                    k_buffer[tp_rank], k[tp_rank], cache_loc, q_lens
                )
                torch.ops.rpu.set_paged_kv_op(
                    v_buffer[tp_rank], v[tp_rank], cache_loc, q_lens
                )

            attn_output = [
                torch.ops.rpu.paged_attention_op(
                    q[i],
                    k_buffer[i],
                    v_buffer[i],
                    block_tables,
                    seq_lens,
                    q_lens,
                    self.scaling,
                )
                for i in range(self.tp_size)
            ]
            o_args = self.o_proj.get_slice_args(slice_size=self.q_slicing)
            attn_output = [
                self.o_proj(attn_output[i], **o_args[i]) for i in range(self.tp_size)
            ]
            return torch.ops.rpu.reduce_sum_op(attn_output, self.tp_size)

        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = torch.ops.rpu.transpose_head_op(q, self.head_dim)
        k = torch.ops.rpu.transpose_head_op(k, self.head_dim)
        v = torch.ops.rpu.transpose_head_op(v, self.head_dim)

        q = torch.cat([torch.ops.rpu.apply_rotary_pos_op(
                    q[..., 0:self.rotary_dim], cos, sin), 
                    q[..., self.rotary_dim:self.head_dim]], dim=3) 
        
        k = torch.cat([torch.ops.rpu.apply_rotary_pos_op(
                    k[..., 0:self.rotary_dim], cos, sin), 
                    k[..., self.rotary_dim:self.head_dim]], dim=3)

        torch.ops.rpu.set_paged_kv_op(k_buffer[0], k, cache_loc, q_lens)
        torch.ops.rpu.set_paged_kv_op(v_buffer[0], v, cache_loc, q_lens)

        attn_output = torch.ops.rpu.paged_attention_op(
            q,
            k_buffer[0],
            v_buffer[0],
            block_tables,
            seq_lens,
            q_lens,
            self.scaling,
        )
        return self.o_proj(attn_output)


class MiniMaxM2DecoderLayer(nn.Module):
    def __init__(
        self,
        config: MiniMaxM2Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        tp_size: int = 1,
    ) -> None:
        super().__init__()
        self.layer_id = extract_layer_index(prefix)
        self.tp_size = tp_size
        self.hidden_size = config.hidden_size
        self.self_attn = MiniMaxM2Attention(
            config=config,
            layer_id=self.layer_id,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
            tp_size=self.tp_size,
        )
        self.block_sparse_moe = MiniMaxM2SparseMoeBlock(
            config=config,
            quant_config=quant_config,
            prefix=f"{prefix}.block_sparse_moe",
            tp_size = self.tp_size,
        )
        self.input_layernorm = TxMiniMaxM2RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = TxMiniMaxM2RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        q_lens: torch.Tensor,
        cache_loc: torch.Tensor,
        k_buffer: List[torch.Tensor],
        v_buffer: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            block_tables=block_tables,
            seq_lens=seq_lens,
            q_lens=q_lens,
            cache_loc=cache_loc,
            k_buffer=k_buffer,
            v_buffer=v_buffer,
        )

        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states, _ = self.block_sparse_moe(hidden_states)
        return hidden_states, residual


class MiniMaxM2Model(nn.Module):
    def __init__(
        self,
        config: MiniMaxM2Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        num_kv_head_replicas: int = 1,
        tp_size: int = 1,
    ):
        super().__init__()
        self.config = config
        self.quant_config = quant_config
        self.tp_size = tp_size
        self.vocab_size = config.vocab_size
        self.padding_idx = config.pad_token_id
        self.num_heads = config.num_attention_heads
        self.num_kv_head_replicas = num_kv_head_replicas
        self.num_kv_head_original = config.num_key_value_heads // num_kv_head_replicas
        self.hidden_size = config.hidden_size
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, self.padding_idx
        )
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: MiniMaxM2DecoderLayer(
                config=config,
                quant_config=quant_config,
                prefix=prefix,
                tp_size=self.tp_size,
            ),
            prefix=f"{prefix}.layers",
        )
        self.norm = TxMiniMaxM2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = TxMiniMaxM2RotaryEmbedding(config=config)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        q_lens: torch.Tensor,
        cache_loc: torch.Tensor,
        k_buffer: List[List[torch.Tensor]],
        v_buffer: List[List[torch.Tensor]],
    ) -> torch.Tensor:
        hidden_states = self.embed_input_ids(input_ids)
        residual = None
        cos, sin = self.rotary_emb.forward()
        cos = torch.ops.rpu.gather_cache_op(cos, positions, 0)
        sin = torch.ops.rpu.gather_cache_op(sin, positions, 0)
        position_embeddings = (cos, sin)

        for layer_idx, layer in enumerate(
            islice(self.layers, self.start_layer, self.end_layer),
            start=self.start_layer
        ):
            hidden_states, residual = layer(
                position_embeddings=position_embeddings,
                hidden_states=hidden_states,
                residual=residual,
                block_tables=block_tables,
                seq_lens=seq_lens,
                q_lens=q_lens,
                cache_loc=cache_loc,
                k_buffer=k_buffer[layer_idx],
                v_buffer=v_buffer[layer_idx],
            )

        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states

    def _load_expert_weight(
        self,
        name: str,
        loaded_weight: torch.Tensor,
        params_dict: dict,
        loaded_params: set[str],
    ) -> bool:
        match = re.match(
            r"^(.*\.block_sparse_moe)\.experts\.(\d+)\.(w[123])\.weight$",
            name,
        )
        if match is None:
            return False

        block_prefix, expert_idx, weight_name = match.groups()
        expert_idx = int(expert_idx)

        if weight_name == "w1":
            target_name = f"{block_prefix}.experts.gate_proj"
        elif weight_name == "w3":
            target_name = f"{block_prefix}.experts.up_proj"
        else:
            target_name = f"{block_prefix}.experts.down_proj"

        if target_name not in params_dict:
            return False

        param = params_dict[target_name]
        # Quant checkpoint stores gate/up as (cin, cout), parameter is (cout, cin) for F.linear
        if self.quant_config is not None and weight_name in ("w1", "w3") and getattr(
            self.quant_config, "w8a8_cin_cout_format", True
        ):
            param.data[expert_idx].copy_(loaded_weight.t().contiguous().to(param.dtype))
        else:
            param.data[expert_idx].copy_(loaded_weight.to(param.dtype))
        loaded_params.add(target_name)
        return True

    def load_weights(
        self,
        weights: Iterable[Tuple[str, torch.Tensor]],
        params_dict: dict = None,
    ) -> Set[str]:
        if params_dict is None:
            params_dict = dict(self.named_parameters(remove_duplicate=False))
        loaded_params: set[str] = set()

        cos, sin = calc_rope_weight(config=self.config)
        for key_suffix, target in [("cos", cos), ("sin", sin)]:
            full_key1 = f"model.rotary_emb.{key_suffix}"
            full_key2 = f"rotary_emb.{key_suffix}"
            if full_key1 in params_dict:
                default_weight_loader(
                    params_dict[full_key1], target.to(params_dict[full_key1].dtype)
                )
                loaded_params.add(full_key1)
            elif full_key2 in params_dict:
                default_weight_loader(
                    params_dict[full_key2], target.to(params_dict[full_key2].dtype)
                )
                loaded_params.add(full_key2)

        for name, loaded_weight in weights:
            layer_id = get_layer_id(name)
            if layer_id is not None and (
                layer_id < self.start_layer or layer_id >= self.end_layer
            ):
                continue

            if "rotary_emb.inv_freq" in name or name.endswith("weight_scale_inv"):
                continue

            if self.num_kv_head_replicas > 1 and ("k_proj" in name or "v_proj" in name):
                if "weight" in name and self.quant_config is None:
                    split_weight = loaded_weight.view(
                        self.num_kv_head_original, -1, self.hidden_size
                    )
                    loaded_weight = split_weight.repeat(
                        1, self.num_kv_head_replicas, 1
                    ).reshape(-1, self.hidden_size)

                if name.endswith("weight") and self.quant_config is not None:
                    split_weight = loaded_weight.view(
                        self.hidden_size, self.num_kv_head_original, -1
                    )
                    loaded_weight = split_weight.repeat(
                        1, 1, self.num_kv_head_replicas
                    ).reshape(self.hidden_size, -1)

                if "output_scale" in name or "weight_scale" in name or "zp_sum" in name:
                    loaded_weight=loaded_weight.repeat(self.num_kv_head_replicas)

            if self.num_kv_head_replicas > 1 and ("k_norm" in name):
                if "weight" in name:
                    split_weight = loaded_weight.view(
                        self.num_kv_head_original, -1
                    )
                    loaded_weight = split_weight.repeat(
                        1, self.num_kv_head_replicas
                    ).reshape(-1)

            if self._load_expert_weight(
                name, loaded_weight, params_dict, loaded_params
            ):
                continue

            if self.quant_config is not None:
                expert_match = re.match(r'(.+\.block_sparse_moe\.experts)\.(\d+)\.(.+)', name)
                if expert_match:
                    experts_prefix = expert_match.group(1)
                    expert_id = int(expert_match.group(2))
                    suffix = expert_match.group(3)
                    if "w1" in suffix:
                        suffix = suffix.replace("w1", "gate_proj")
                    if "w3" in suffix:
                        suffix = suffix.replace("w3", "up_proj")
                    if "w2" in suffix:
                        suffix = suffix.replace("w2", "down_proj")

                    mapping = MiniMaxM2SparseMoeBlock._EXPERT_STACKED_PARAMS_MAPPING_QUANT
                    if suffix in mapping:
                        param_attr, per_expert = mapping[suffix]
                        full_param_name = f"{experts_prefix}.{param_attr}"
                        if full_param_name in params_dict:
                            param = params_dict[full_param_name]
                            if per_expert:
                                param.data[expert_id].copy_(loaded_weight)
                            else:
                                if expert_id == 0:
                                    param.data.copy_(loaded_weight)
                            loaded_params.add(full_param_name)
                        continue
                    else:
                        # Skip unused expert params (weight_scale, zp_sum, zero_point, etc.)
                        loaded_params.add(name)
                        continue
            if name in params_dict:
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight.to(param.dtype))
                loaded_params.add(name)
            else:
                logger.warning(f"Parameter {name} not found in params_dict")

        return loaded_params


class MiniMaxM2Graph(nn.Module):
    def __init__(
        self,
        config: MiniMaxM2Config,
        model_path: str,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        load_weights: bool = True,
        tp_size: int = 1,
    ) -> None:
        super().__init__()
        self.config = config
        self.model_path = model_path

        if getattr(config, "quantization_config", {}):
            hf_quant_config = getattr(config, "quantization_config")
            if hf_quant_config.get("quant_method") == "txquant":
                quant_config = TXQuantConfig.from_config(hf_quant_config)

        self.vocab_size = config.vocab_size
        self.tp_size = tp_size
        if config.num_key_value_heads >= self.tp_size:
            assert config.num_key_value_heads % self.tp_size == 0
            self.num_kv_head_replicas = 1
        else:
            assert self.tp_size % config.num_key_value_heads == 0
            self.num_kv_head_replicas = self.tp_size // config.num_key_value_heads
            config.num_key_value_heads = self.tp_size

        self.model = MiniMaxM2Model(
            config,
            quant_config=quant_config,
            prefix=add_prefix("model", prefix),
            num_kv_head_replicas=self.num_kv_head_replicas,
            tp_size=self.tp_size,
        )
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        if load_weights:
            self.weight_loader = WeightLoader(
                self.config,
                self.model_path,
                self.model.start_layer,
                self.model.end_layer,
            )
            self.load_weights_and_postprocess()

    def load_weights_and_postprocess(self):
        params_dict = dict(self.named_parameters(remove_duplicate=False))
        weights_iterator = self.weight_loader.get_weights_iterator()
        self.model.load_weights(weights_iterator, params_dict)
        for _, module in self.named_modules():
            quant_method = getattr(module, "quant_method", None)
            if quant_method is not None:
                quant_method.process_weights_after_loading(module)

    @dump_output
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        q_lens: torch.Tensor,
        cache_loc: torch.Tensor,
        k_buffer: List[List[torch.Tensor]],
        v_buffer: List[List[torch.Tensor]],
        last_index: torch.Tensor,
    ) -> Tuple[
        torch.Tensor, torch.Tensor, List[List[torch.Tensor]], List[List[torch.Tensor]]
    ]:
        hidden_states = self.model(
            input_ids,
            positions,
            block_tables,
            seq_lens,
            q_lens,
            cache_loc,
            k_buffer,
            v_buffer,
        )

        # # 此代码用于第一golden对比使用
        # pruned_states = torch.ops.rpu.gather_cache_op(hidden_states, last_index, 1)
        # if self.tp_size > 1:
        #     slice = self.vocab_size // self.tp_size
        #     lm_head_slices = torch.ops.rpu.split_op(self.lm_head.weight, slice, dim=0)
        #     lm_head_proj = [F.linear(pruned_states, lm_head_slices[i]).squeeze(0)
        #                     for i in range(self.tp_size)]
        #     logits = torch.ops.rpu.all_gather_op(lm_head_proj, 1)
        # else:
        #     logits = self.lm_head(pruned_states).squeeze(0)
        # token_id = torch.argmax(logits, dim=1, keepdim=True)

        # return logits, token_id, k_buffer, v_buffer

        
        if self.tp_size > 1:
            slice_size = self.vocab_size // self.tp_size
            lm_head_slices = torch.ops.rpu.split_op(
                self.lm_head.weight, slice_size, dim=0
            )
            lm_head_proj = [
                F.linear(hidden_states, lm_head_slices[i]).squeeze(0)
                for i in range(self.tp_size)
            ]
            logits = torch.ops.rpu.all_gather_op(lm_head_proj, 1)
        else:
            logits = self.lm_head(hidden_states).squeeze(0)
        pruned_states = torch.ops.rpu.gather_cache_op(logits, last_index, 0)
        token_id = torch.argmax(pruned_states, dim=1, keepdim=True)
        return logits, token_id, k_buffer, v_buffer


class MiniMaxM2ForCausalLM(nn.Module):
    def __init__(
        self,
        config: MiniMaxM2Config,
        model_path: str,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        load_weights: bool = True,
        torch_dtype: Optional[torch.dtype] = None,
        tp_size: int = 1,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.config = config
        self.device = device
        self.model_path = model_path
        self.need_malloc_kv = True
        self.tp_size = tp_size
        self.cache_dtype = (
            torch_dtype
            if torch_dtype is not None
            else (torch.bfloat16 if str(device).startswith("cuda") else torch.bfloat16)
        )
        self.model = MiniMaxM2Graph(
            config,
            model_path,
            load_weights=load_weights,
            tp_size=self.tp_size,
            **kwargs,
        ).to(self.device)

    def _build_block_tables(
        self,
        batch_size: int,
        seq_lens: torch.Tensor,
        block_size: int,
        num_blocks: int,
        device,
    ):
        needed_blocks = (seq_lens + block_size - 1) // block_size
        block_tables = torch.zeros(
            (batch_size, num_blocks), dtype=torch.int64, device=device
        )
        for batch_idx in range(batch_size):
            block_num = int(needed_blocks[batch_idx].item())
            if block_num == 0:
                continue
            if block_num > num_blocks:
                raise ValueError(
                    f"seq_len={int(seq_lens[batch_idx].item())} requires {block_num} blocks but max_num_blocks={num_blocks}"
                )
            block_tables[batch_idx, :block_num] = torch.arange(
                1, block_num + 1, dtype=torch.int64, device=device
            )
        return block_tables

    def _allocate_kv_cache(self, num_blocks: int, block_size: int):
        num_layers = self.config.num_hidden_layers
        tp_size = self.tp_size
        num_kv_heads = self.model.model.layers[
            self.model.model.start_layer
        ].self_attn.num_kv_heads
        head_dim = getattr(
            self.config,
            "head_dim",
            self.config.hidden_size // self.config.num_attention_heads,
        )
        self.k_buffer = [
            [
                torch.zeros(
                    num_blocks + 1,
                    num_kv_heads,
                    block_size,
                    head_dim,
                    dtype=self.cache_dtype,
                    device=self.device,
                )
                for _ in range(tp_size)
            ]
            for _ in range(num_layers)
        ]
        self.v_buffer = [
            [
                torch.zeros(
                    num_blocks + 1,
                    num_kv_heads,
                    block_size,
                    head_dim,
                    dtype=self.cache_dtype,
                    device=self.device,
                )
                for _ in range(tp_size)
            ]
            for _ in range(num_layers)
        ]
        self.need_malloc_kv = False

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 10,
        **_: Any,
    ) -> torch.Tensor:
        batch_size, seq_len = input_ids.shape
        assert (
            batch_size == 1
        ), "MiniMaxM2ForCausalLM currently only supports batch_size=1"
        block_size = 512
        num_blocks = 32
        if self.need_malloc_kv:
            self._allocate_kv_cache(num_blocks, block_size)

        seq_lens = torch.tensor([seq_len], dtype=torch.int64, device=self.device)
        block_tables = self._build_block_tables(
            batch_size=batch_size,
            seq_lens=seq_lens,
            block_size=block_size,
            num_blocks=num_blocks,
            device=self.device,
        )
        current_ids = input_ids.clone().to(self.device)

        # # 此代码用于第一golden对比使用
        # from rcsprobe.pytorch import PrecisionDebugger
        # debugger = PrecisionDebugger(dump_path="/login_home/wanggangqiang/minimax", model=self.model)

        for step in range(max_new_tokens):
            # # 此代码用于第一golden对比使用
            # debugger.start()
            is_prefill = (step == 0)

            if is_prefill:
                curr_input_ids = current_ids # [1, seq_len]
                q_len = curr_input_ids.shape[1]
                total_seq_len = q_len
                positions = torch.arange(q_len, dtype=torch.long, device=self.device).unsqueeze(1) # [q_len, 1]
                cache_loc = torch.arange(q_len, dtype=torch.long, device=self.device).unsqueeze(0) + block_size # [1, q_len]
                model_input_ids = curr_input_ids.view(1, -1)
            else:
                curr_input_ids = current_ids[:, -1:] # [1, 1]
                q_len = 1
                total_seq_len = current_ids.shape[1]
                positions = torch.tensor([[total_seq_len - 1]], dtype=torch.long, device=self.device) # [1, 1]
                cache_loc = torch.tensor([[total_seq_len - 1]], dtype=torch.long, device=self.device) + block_size # [1, 1]
                model_input_ids = curr_input_ids.view(1, -1)

            seq_lens = torch.tensor([[total_seq_len]], dtype=torch.int32, device=self.device) # [1, 1]
            q_lens = torch.tensor([[q_len]], dtype=torch.int32, device=self.device) # [1, 1]
            last_index = torch.tensor([q_len - 1], dtype=torch.long, device=self.device) # [1]

            logits, token_id, _, _ = self.model(
                input_ids=model_input_ids,
                positions=positions,
                block_tables=block_tables,
                seq_lens=seq_lens,
                q_lens=q_lens,
                cache_loc=cache_loc,
                k_buffer=self.k_buffer,
                v_buffer=self.v_buffer,
                last_index=last_index
            )

            current_ids = torch.cat([current_ids, token_id], dim=1)
            # # 此代码用于第一golden对比使用
            # debugger.stop()
            # debugger.step()

        return current_ids


