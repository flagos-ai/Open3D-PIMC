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
"""Inference-only DeepSeek V3 model compatible with HuggingFace weights."""
from collections.abc import Iterable
from itertools import islice
from typing import Optional, Union, Tuple, List, Set, Generator, Dict, Any

import os
import logging
import math
import torch
import torch.nn.functional as F
from torch import nn

from transformers import DeepseekV3Config
from transformers.activations import ACT2FN
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
from transformers.integrations import use_kernel_forward_from_hub

from torch_mlir.common.utils import extract_layer_index, get_layer_id, add_prefix, make_layers, default_weight_loader, WeightLoader
from torch_mlir.common.base_config import QuantizationConfig
from torch_mlir.common.dumper import dump_output
from torch_mlir.model.tx8_quant import TXQuantConfig, TxLinear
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
class TxDeepseekV3RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps: float = 1e-6) -> None:
        """
        TxDeepseekV3RMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor,
                residual: Optional[torch.Tensor] = None,
                ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if residual is not None:
            residual = hidden_states + residual

            return torch.ops.rpu.rms_norm_op(residual, self.weight, self.variance_epsilon), residual
        else:
            return torch.ops.rpu.rms_norm_op(hidden_states, self.weight, self.variance_epsilon)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"



class TxDeepseekV3RotaryEmbedding(nn.Module):
    def __init__(self, config: DeepseekV3Config, device=None):
        super().__init__()
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings
        # For DeepSeek V3, head_dim might not be directly available
        # We use qk_rope_head_dim for rotary embedding
        head_dim = getattr(config, "qk_rope_head_dim", 64)
        self.cos = nn.Parameter(torch.ones([self.original_max_seq_len, head_dim]))
        self.sin = nn.Parameter(torch.ones([self.original_max_seq_len, head_dim]))

    def forward(self):
        return self.cos, self.sin


def _yarn_find_correction_dim(num_rotations, dim, base=10000, max_position_embeddings=2048):
    return (dim * math.log(max_position_embeddings / (num_rotations * 2 * math.pi))) / (2 * math.log(base))

def _yarn_find_correction_range(beta_fast, beta_slow, dim, base=10000, max_position_embeddings=2048):
    # floor/ceil + clamp 到 [0, dim-1]
    low = math.floor(_yarn_find_correction_dim(beta_fast, dim, base, max_position_embeddings))
    high = math.ceil(_yarn_find_correction_dim(beta_slow, dim, base, max_position_embeddings))
    return max(low, 0), min(high, dim - 1)

def _yarn_linear_ramp_mask(min_v, max_v, dim, dtype, device):
    if min_v == max_v:
        max_v += 0.001
    linear_func = (torch.arange(dim, dtype=dtype, device=device) - min_v) / (max_v - min_v)
    return torch.clamp(linear_func, 0, 1)

def _yarn_get_mscale(scale=1.0, mscale=1.0):
    if scale <= 1.0:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0

def compute_default_rope_parameters(config: DeepseekV3Config, device=None):
    # rope_theta / base
    if hasattr(config, "rope_scaling") and isinstance(config.rope_scaling, dict):
        base = config.rope_scaling.get("rope_theta", getattr(config, "rope_theta", 10000))
    else:
        base = getattr(config, "rope_theta", 10000)

    dim = getattr(
        config,
        "qk_rope_head_dim",
        getattr(config, "head_dim", config.hidden_size // config.num_attention_heads),
    )

    attention_factor = 1.0

    inv_freq = 1.0 / (
        base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
    )
    return inv_freq, attention_factor

def calc_rope_weight(config: DeepseekV3Config, device=None):
    head_dim = config.qk_rope_head_dim
    base = config.rope_theta
    max_position_embeddings = config.max_position_embeddings

    # rope scaling defaults
    rope_type = "default"
    factor = 1.0
    mscale = 1.0
    mscale_all_dim = 0.0
    original_seq_len = 4096

    if hasattr(config, "rope_scaling") and config.rope_scaling:
        if isinstance(config.rope_scaling, dict):
            rope_type = config.rope_scaling.get("rope_type", config.rope_scaling.get("type", "default"))
            factor = config.rope_scaling.get("factor", 1.0)
            mscale = config.rope_scaling.get("mscale", 1.0)
            mscale_all_dim = config.rope_scaling.get("mscale_all_dim", 0.0)
            original_seq_len = config.rope_scaling.get("original_max_position_embeddings", 4096)

    factor = getattr(config, "rope_factor", factor)

    if rope_type in ("yarn", "deepseek_yarn"):
        beta_fast = getattr(config, "beta_fast", 32)
        beta_slow = getattr(config, "beta_slow", 1)

        mscale_coeff = _yarn_get_mscale(factor, mscale) / _yarn_get_mscale(factor, mscale_all_dim)

        low, high = _yarn_find_correction_range(
            beta_fast, beta_slow, head_dim, base, original_seq_len
        )

        inv_freq_mask = 1.0 - _yarn_linear_ramp_mask(
            low, high, head_dim // 2, dtype=torch.float32, device=device
        ).to(torch.float32)

        freq_extra = 1.0 / (
            base ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
        )
        freq_inter = 1.0 / (
            factor * base ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
        )

        inv_freq = freq_inter * (1.0 - inv_freq_mask) + freq_extra * inv_freq_mask

        t = torch.arange(max_position_embeddings, device=device, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)  # [seqlen, head_dim//2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [seqlen, head_dim]

        cos = emb.cos() * mscale_coeff
        sin = emb.sin() * mscale_coeff
        return cos, sin
    else:
        # Default RoPE logic (Llama style)
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
        position_ids = torch.arange(max_position_embeddings, device=device, dtype=inv_freq.dtype)
        position_ids = position_ids[None, :]
        inv_freq_expanded = inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        position_ids_expanded = position_ids[:, None, :].float()
        freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)[0]
        return emb.cos(), emb.sin()



class TxDeepseekV3MLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        tp_size: int = 1,
    ) -> None:
        super().__init__()
        self.tp_size = tp_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.gate_proj = TxLinear(
            self.hidden_size, self.intermediate_size, bias=False, quant_config=quant_config,
            pretraining_tp=self.tp_size, tp_dim=0, prefix=add_prefix("gate_proj", prefix)
        )
        self.up_proj = TxLinear(
            self.hidden_size, self.intermediate_size, bias=False, quant_config=quant_config,
            pretraining_tp=self.tp_size, tp_dim=0, prefix=add_prefix("up_proj", prefix)
        )
        self.down_proj = TxLinear(
            self.intermediate_size, self.hidden_size, bias=False, quant_config=quant_config,
            pretraining_tp=self.tp_size, tp_dim=1, prefix=add_prefix("down_proj", prefix)
        )
        self.act_fn = ACT2FN[hidden_act]

    def forward(self, x):
        if self.tp_size > 1:
            gate_args = self.gate_proj.get_slice_args()
            up_args = self.up_proj.get_slice_args()
            down_args = self.down_proj.get_slice_args()

            gate_proj = [self.gate_proj(x, **args) for args in gate_args]
            up_proj = [self.up_proj(x, **args) for args in up_args]
            intermediate_states = [self.act_fn(g) * u for g, u in zip(gate_proj, up_proj)]
            down_proj = [self.down_proj(inter, **args) for inter, args in zip(intermediate_states, down_args)]
            return down_proj
        else:
            down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
            return down_proj



class DeepseekV3TopkRouter(nn.Module):
    def __init__(self, config: DeepseekV3Config,
                 quant_config: Optional[QuantizationConfig] = None,
                 prefix: str = "",
                 tp_size: int = 1):
        super().__init__()
        self.config = config
        self.n_routed_experts = config.n_routed_experts

        self.weight = nn.Parameter(torch.empty((self.n_routed_experts, config.hidden_size)))
        self.e_score_correction_bias = nn.Parameter(torch.empty((config.n_routed_experts), dtype= torch.float32))

    def forward(self, hidden_states):
        hidden_states = hidden_states.view(-1, self.config.hidden_size)

        router_logits = F.linear(hidden_states, self.weight)
        return router_logits


class DeepseekV3MoE(nn.Module):
    def __init__(self, config: DeepseekV3Config,
                 quant_config: Optional[QuantizationConfig] = None,
                 prefix: str = "",
                 tp_size: int = 1):
        super().__init__()
        self.config = config
        self.tp_size = tp_size
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.moe_intermediate_size

        self.n_routed_experts = config.n_routed_experts
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.top_k = config.num_experts_per_tok
        self.scaling_factor = config.routed_scaling_factor if config.norm_topk_prob else 1.0

        self.gate = DeepseekV3TopkRouter(config, prefix=add_prefix(f"gate", prefix))

        self.experts = nn.ModuleDict()
        for i in range(self.n_routed_experts):
            self.experts[str(i)] = nn.ModuleDict({
                "gate_proj": TxLinear(self.hidden_size, self.intermediate_size, bias=False,
                                     quant_config=quant_config, pretraining_tp=self.tp_size, tp_dim=0,
                                     prefix=add_prefix(f"experts.{i}.gate_proj", prefix)),
                "up_proj": TxLinear(self.hidden_size, self.intermediate_size, bias=False,
                                   quant_config=quant_config, pretraining_tp=self.tp_size, tp_dim=0,
                                   prefix=add_prefix(f"experts.{i}.up_proj", prefix)),
                "down_proj": TxLinear(self.intermediate_size, self.hidden_size, bias=False,
                                     quant_config=quant_config, pretraining_tp=self.tp_size, tp_dim=1,
                                     prefix=add_prefix(f"experts.{i}.down_proj", prefix)),
            })

        self.shared_experts = TxDeepseekV3MLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size * config.n_shared_experts,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            prefix=add_prefix("shared_experts", prefix),
            tp_size=tp_size,
        )
        self.w_slice = self.intermediate_size // self.tp_size
        if quant_config is not None:
            self.down_slice = self.w_slice // quant_config.group_size

        self._is_quant = quant_config is not None

        if self._is_quant:
            self.packed_up_weights = None
            self.packed_gate_weights = None
            self.packed_down_weights = None
            self.packed_up_zeros = None
            self.packed_gate_zeros = None
            self.packed_down_zeros = None
            self.packed_up_scales = None
            self.packed_gate_scales = None
            self.packed_down_scales = None
        else:
            self.packed_up = None
            self.packed_gate = None
            self.packed_down = None

    def _init_packed_expert_weights(self):
        up_weights = []
        gate_weights = []
        down_weights = []
        for i in range(self.n_routed_experts):
            expert = self.experts[str(i)]
            up_weights.append(expert["up_proj"].weight)
            gate_weights.append(expert["gate_proj"].weight)
            down_weights.append(expert["down_proj"].weight)

        packed_up = torch.stack(up_weights, dim=0)
        packed_gate = torch.stack(gate_weights, dim=0)
        packed_down = torch.stack(down_weights, dim=0)

        self.packed_up = nn.Parameter(packed_up, requires_grad=False)
        self.packed_gate = nn.Parameter(packed_gate, requires_grad=False)
        self.packed_down = nn.Parameter(packed_down, requires_grad=False)

    def _init_pack_expert_quant_weights(self):
        """
        Pack expert weights for expert_mlp_quant_op (non-TP).

        packed_up   : [E, I, H] int8
        packed_gate : [E, I, H] int8
        packed_down : [E, H, I] int32 (packed)

        Sets
        ----
        self.packed_up
        self.packed_gate
        self.packed_down
        self.in_zeros
        self.in_scales
        """

        up_weights = []
        gate_weights = []
        down_weights = []

        down_zeros = []

        up_scales = []
        gate_scales = []
        down_scales = []

        for i in range(self.n_routed_experts):
            expert = self.experts[str(i)]

            up = expert["up_proj"]
            gate = expert["gate_proj"]
            down = expert["down_proj"]

            # W8A8
            up_weights.append(up.weight)
            up_scales.append(up.output_scale)

            # W8A8
            gate_weights.append(gate.weight)
            gate_scales.append(gate.output_scale)

            # W8A16 (packed int32)
            down_weights.append(down.qweight)
            down_zeros.append(down.qzeros)
            down_scales.append(down.scales)

        packed_up_weights = torch.stack(up_weights, dim=0)
        packed_gate_weights = torch.stack(gate_weights, dim=0)
        packed_down_weights = torch.stack(down_weights, dim=0)

        packed_down_zeros = torch.stack(down_zeros, dim=0)

        packed_up_scales = torch.stack(up_scales, dim=0)
        packed_gate_scales = torch.stack(gate_scales, dim=0)
        packed_down_scales = torch.stack(down_scales, dim=0)

        self.packed_up_weights = nn.Parameter(packed_up_weights, requires_grad=False)
        self.packed_gate_weights = nn.Parameter(packed_gate_weights, requires_grad=False)
        self.packed_down_weights = nn.Parameter(packed_down_weights, requires_grad=False)

        self.packed_up_zeros = None
        self.packed_gate_zeros = None
        self.packed_down_zeros = nn.Parameter(packed_down_zeros, requires_grad=False)

        self.packed_up_scales = nn.Parameter(packed_up_scales, requires_grad=False)
        self.packed_gate_scales = nn.Parameter(packed_gate_scales, requires_grad=False)
        self.packed_down_scales = nn.Parameter(packed_down_scales, requires_grad=False)

        first_up = self.experts["0"]["up_proj"]
        self.in_zeros = torch.tensor(0)
        self.in_scales = first_up.input_scale.clone()

    def forward(self, hidden_states: torch.Tensor):
        orig_shape = hidden_states.shape
        batch_size = hidden_states.shape[0]
        hidden_states_flat = hidden_states.view(batch_size, -1, self.hidden_size)

        router_logits = self.gate(hidden_states_flat).sigmoid().unsqueeze(0)
        topk_weights, topk_indices = torch.ops.rpu.gate_topk_op(
            router_logits,
            self.gate.e_score_correction_bias,
            self.n_group,
            self.topk_group,
            self.top_k,
            self.scaling_factor,
        )

        if self.tp_size > 1:
            routed_parts = []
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
                        hidden_states_flat,
                        topk_indices,
                        self.in_zeros,
                        self.in_scales,
                        packed_up_weights[tp_rank],
                        packed_up_scales[tp_rank],
                        packed_gate_weights[tp_rank],
                        packed_gate_scales[tp_rank],
                        packed_down_weights[tp_rank],
                        packed_down_zeros[tp_rank],
                        packed_down_scales[tp_rank],
                        self.n_routed_experts,
                        self.top_k,
                        self.packed_up_zeros,
                        self.packed_gate_zeros,
                    )
                    routed = torch.ops.rpu.combine_expert_op(expert_out, topk_weights, self.top_k)
                    routed_parts.append(routed)
            else:
                packed_up=torch.ops.rpu.split_op(self.packed_up, self.w_slice, dim=1)
                packed_gate=torch.ops.rpu.split_op(self.packed_gate, self.w_slice, dim=1)
                packed_down=torch.ops.rpu.split_op(self.packed_down, self.w_slice, dim=2)
                for tp_rank in range(self.tp_size):
                    expert_out = torch.ops.rpu.expert_mlp_op(
                        hidden_states_flat,
                        topk_indices,
                        packed_up[tp_rank],
                        packed_gate[tp_rank],
                        packed_down[tp_rank],
                        self.n_routed_experts,
                        self.top_k,
                    )
                    routed = torch.ops.rpu.combine_expert_op(expert_out, topk_weights, self.top_k)
                    routed_parts.append(routed)

            shared_expert_output = self.shared_experts(hidden_states)
            expert_output = [routed_parts[i] + shared_expert_output[i] for i in range(self.tp_size)]
            return expert_output

        else:
            if self._is_quant:
                expert_out = torch.ops.rpu.expert_mlp_quant_op(
                    hidden_states_flat,
                    topk_indices,
                    self.in_zeros,
                    self.in_scales,
                    self.packed_up_weights,
                    self.packed_up_scales,
                    self.packed_gate_weights,
                    self.packed_gate_scales,
                    self.packed_down_weights,
                    self.packed_down_zeros,
                    self.packed_down_scales,
                    self.n_routed_experts,
                    self.top_k,
                    self.packed_up_zeros,
                    self.packed_gate_zeros,
                )
            else:
                expert_out = torch.ops.rpu.expert_mlp_op(
                    hidden_states_flat, topk_indices, self.packed_up, self.packed_gate, self.packed_down, self.n_routed_experts, self.top_k
                )
            routed_output = torch.ops.rpu.combine_expert_op(expert_out, topk_weights, self.top_k)
            routed_output = routed_output.view(*orig_shape)
            return routed_output + self.shared_experts(hidden_states)

def pre_reorder(x: torch.Tensor) -> torch.Tensor:
    """
    Applies slice change to x.
    [a, b, c, d]->[a, c, b, d]

    Args:
        x (torch.Tensor): Input tensor with positional embeddings to be applied.

    Returns:
        torch.Tensor: Tensor with slice change.
    """
    b, h, s, d = x.shape
    x = x.view(b, h, s, d // 2, 2).transpose(4, 3).reshape(b, h, s, d)
    return x

def post_reorder(x: torch.Tensor) -> torch.Tensor:
    """
    Applies slice change to x.
    [a, c, b, d]->[a, b, c, d]

    Args:
        x (torch.Tensor): Input tensor with positional embeddings to be applied.

    Returns:
        torch.Tensor: Tensor with slice change.
    """
    shape = x.shape
    last_dim = shape[-1]
    half = last_dim // 2

    x1, x2 = torch.split(x, half, dim=-1)
    result = torch.stack([x1, x2], dim=-1).reshape(shape)
    return result

class DeepseekV3Attention(nn.Module):
    def __init__(
        self,
        config: DeepseekV3Config,
        layer_idx: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        tp_size: int = 1,
    ):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.tp_size = tp_size
        self.hidden_size = config.hidden_size

        self.num_heads = getattr(config, "original_num_attention_heads", config.num_attention_heads)
        self.total_num_kv_heads = config.num_key_value_heads

        self.q_lora_rank = config.q_lora_rank
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.kv_lora_rank = config.kv_lora_rank
        self.v_head_dim = config.v_head_dim
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_head_dim = getattr(config, "qk_head_dim", self.qk_nope_head_dim + self.qk_rope_head_dim)

        if self.total_num_kv_heads >= tp_size:
            assert self.total_num_kv_heads % tp_size == 0
        else:
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)

        self.scaling = 1 / math.sqrt(self.qk_head_dim)
        if self.config.rope_scaling is not None:
            mscale_all_dim = self.config.rope_scaling.get("mscale_all_dim", 0)
            scaling_factor = self.config.rope_scaling["factor"]
            if mscale_all_dim:
                mscale = _yarn_get_mscale(scaling_factor, mscale_all_dim)
                self.scaling = self.scaling * mscale * mscale

        self.is_causal = True

        if self.q_lora_rank is None:
            self.q_proj = TxLinear(
                config.hidden_size,
                self.num_heads * self.qk_head_dim,
                bias=False,
                quant_config=quant_config,
                pretraining_tp=self.tp_size,
                tp_dim=0,
                prefix=add_prefix("q_proj", prefix),
            )
        else:
            self.q_a_proj = TxLinear(
                config.hidden_size,
                config.q_lora_rank,
                bias=False,
                quant_config=quant_config,
                pretraining_tp=1,
                tp_dim=0,
                prefix=add_prefix("q_a_proj", prefix),
            )
            self.q_a_layernorm = TxDeepseekV3RMSNorm(config.q_lora_rank, eps=config.rms_norm_eps)
            self.q_b_proj = TxLinear(
                config.q_lora_rank,
                self.num_heads * self.qk_head_dim,
                bias=False,
                quant_config=quant_config,
                pretraining_tp=self.tp_size,
                tp_dim=0,
                prefix=add_prefix("q_b_proj", prefix),
            )

        self.kv_a_proj_with_mqa = TxLinear(
            config.hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=False,
            quant_config=quant_config,
            pretraining_tp=1,
            tp_dim=0,
            prefix=add_prefix("kv_a_proj_with_mqa", prefix),
        )
        self.kv_a_layernorm = TxDeepseekV3RMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps)

        kv_b_proj_prefix = add_prefix("kv_b_proj", prefix)
        self.kv_b_quantized = (
            quant_config is not None
            and hasattr(quant_config, "qlinear4_layers")
            and kv_b_proj_prefix in quant_config.qlinear4_layers
        )

        self.o_proj = TxLinear(
            self.num_heads * self.v_head_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            pretraining_tp=self.tp_size,
            tp_dim=1,
            prefix=add_prefix("o_proj", prefix),
        )

        if self.kv_b_quantized:
            self.wkv_b1 = TxLinear(
                self.qk_nope_head_dim,
                self.kv_lora_rank,
                bias=False,
                quant_config=quant_config,
                pretraining_tp=self.tp_size,
                tp_dim=1,
                prefix=kv_b_proj_prefix,
                num_heads=self.num_heads,
                has_batch = True,
                weight_transposed = True
            )
            self.wkv_b2 = TxLinear(
                self.kv_lora_rank,
                self.v_head_dim,
                bias=False,
                quant_config=quant_config,
                pretraining_tp=self.tp_size,
                tp_dim=1,
                prefix=kv_b_proj_prefix,
                num_heads=self.num_heads,
                has_batch = True
            )
        else:
            self.wkv_b1 = TxLinear(
                self.qk_nope_head_dim,
                self.kv_lora_rank,
                bias=False,
                quant_config=quant_config,
                pretraining_tp=self.tp_size,
                tp_dim=1,
                prefix=add_prefix("wkv_b1", prefix),
                num_heads=self.num_heads,
                has_batch = True
            )
            self.wkv_b2 = TxLinear(
                self.kv_lora_rank,
                self.v_head_dim,
                bias=False,
                quant_config=quant_config,
                pretraining_tp=self.tp_size,
                tp_dim=1,
                prefix=add_prefix("wkv_b2", prefix),
                num_heads=self.num_heads,
                has_batch = True
            )

        self.wkv_b1_slicing = self.num_heads // self.tp_size
        self.wkv_b2_slicing = self.num_heads // self.tp_size
        self.q_slicing = (self.num_heads * self.qk_head_dim) // self.tp_size
        self.o_input_slicing = (self.num_heads * self.v_head_dim) // self.tp_size

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        q_lens: torch.Tensor,
        cache_loc: torch.Tensor,
        k_buffer: List[List[torch.Tensor]],
        v_buffer: List[List[torch.Tensor]],
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        if hidden_states.dim() == 2:
            hidden_states = hidden_states.view(1, orig_shape[0], -1)
        batch_size, seqlen, _ = hidden_states.shape
        cos, sin = position_embeddings

        if self.tp_size > 1:
            q_down = self.q_a_proj(hidden_states)
            q_down = self.q_a_layernorm(q_down)

            q_b_args = self.q_b_proj.get_slice_args(slice_size=self.q_slicing)
            q_multihead = [self.q_b_proj(q_down, **q_b_args[i]) for i in range(self.tp_size)]

            q = [q_multihead[i].view(batch_size, seqlen, -1, self.qk_head_dim) for i in range(self.tp_size)]
            q_nope = [q[i][..., :self.qk_nope_head_dim] for i in range(self.tp_size)]
            q_rope = [q[i][..., self.qk_nope_head_dim:].permute(0, 2, 1, 3) for i in range(self.tp_size)]

            q_rope = [torch.ops.rpu.apply_rotary_pos_op(q_rope[i], cos, sin) for i in range(self.tp_size)]

            kv_combine = self.kv_a_proj_with_mqa(hidden_states)
            kv = self.kv_a_layernorm(kv_combine[..., :self.kv_lora_rank])
            k_rope = kv_combine[..., self.kv_lora_rank:].unsqueeze(1)
            k_rope = torch.ops.rpu.apply_rotary_pos_op(k_rope, cos, sin).squeeze(1)

            wkv_b1_args = self.wkv_b1.get_slice_args(slice_size=self.wkv_b1_slicing)
            q_nope = [self.wkv_b1(q_nope[i].permute(0, 2, 1, 3), **wkv_b1_args[i]) for i in range(self.tp_size)]

            torch.ops.rpu.set_paged_kv_op(k_buffer[0][self.layer_idx], k_rope, cache_loc, q_lens)
            torch.ops.rpu.set_paged_kv_op(v_buffer[0][self.layer_idx], kv,     cache_loc, q_lens)

            attn_output = [torch.ops.rpu.paged_mla_attention_op(
                q_rope[i],
                q_nope[i],
                k_buffer[0][self.layer_idx],
                v_buffer[0][self.layer_idx],
                block_tables,
                seq_lens,
                q_lens,
                self.scaling,
            ) for i in range(self.tp_size)]

            wkv_b2_args = self.wkv_b2.get_slice_args(slice_size=self.wkv_b2_slicing)
            attn_output = [self.wkv_b2(attn_output[i], **wkv_b2_args[i]).permute(0, 2, 1, 3).reshape(
                batch_size, seqlen,  -1
            ) for i in range(self.tp_size)]

            o_args = self.o_proj.get_slice_args(slice_size=self.o_input_slicing)
            out_parts = [self.o_proj(attn_output[i], **o_args[i]) for i in range(self.tp_size)]
            output = torch.ops.rpu.reduce_sum_op(out_parts, self.tp_size)

            if len(orig_shape) == 2:
                output = output.view(-1, self.hidden_size)
            return output
        else:
            q_down = self.q_a_proj(hidden_states)
            q_down = self.q_a_layernorm(q_down)

            q_multihead = self.q_b_proj(q_down)

            q = q_multihead.view(batch_size, seqlen, self.num_heads, self.qk_head_dim)
            q_nope = q[..., :self.qk_nope_head_dim]
            q_rope = q[..., self.qk_nope_head_dim:].permute(0, 2, 1, 3)

            q_rope = torch.ops.rpu.apply_rotary_pos_op(q_rope, cos, sin)

            kv_combine = self.kv_a_proj_with_mqa(hidden_states)
            kv = self.kv_a_layernorm(kv_combine[..., :self.kv_lora_rank])
            k_rope = kv_combine[..., self.kv_lora_rank:].unsqueeze(1)
            k_rope = torch.ops.rpu.apply_rotary_pos_op(k_rope, cos, sin).squeeze(1)

            #save_tensor_to_npy_once(q_rope.permute(0, 2, 1, 3).reshape(seqlen, -1, self.qk_rope_head_dim), "/login_home/wanggangqiang/compare/q_rope")
            #save_tensor_to_npy_once(k_rope.permute(1, 0, 2), "/login_home/wanggangqiang/compare/k_rope")

            q_nope = self.wkv_b1(q_nope.permute(0, 2, 1, 3))

            torch.ops.rpu.set_paged_kv_op(k_buffer[0][self.layer_idx], k_rope, cache_loc, q_lens)
            torch.ops.rpu.set_paged_kv_op(v_buffer[0][self.layer_idx], kv, cache_loc, q_lens)

            attn_output = torch.ops.rpu.paged_mla_attention_op(
                q_rope,
                q_nope,
                k_buffer[0][self.layer_idx],
                v_buffer[0][self.layer_idx],
                block_tables,
                seq_lens,
                q_lens,
                self.scaling,
            )

            attn_output = self.wkv_b2(attn_output).permute(0, 2, 1, 3).reshape(batch_size, seqlen, self.num_heads * self.v_head_dim)

            output = self.o_proj(attn_output)

            if len(orig_shape) == 2:
                output = output.view(-1, self.hidden_size)
            return output

class DeepseekV3DecoderLayer(nn.Module):
    def __init__(
        self,
        config: DeepseekV3Config,
        layer_idx: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.tp_size = getattr(config, "pretraining_tp", 1)

        self.self_attn = DeepseekV3Attention(
            config=config,
            layer_idx=layer_idx,
            quant_config=quant_config,
            prefix=add_prefix("self_attn", prefix),
            tp_size=self.tp_size,
        )

        # Use MoE or dense MLP based on layer index
        if layer_idx >= config.first_k_dense_replace and config.first_k_dense_replace < config.num_hidden_layers:
            self.mlp = DeepseekV3MoE(
                config=config,
                quant_config=quant_config,
                prefix=add_prefix("mlp", prefix),
                tp_size=self.tp_size,
            )
        else:
            self.mlp = TxDeepseekV3MLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=add_prefix("mlp", prefix),
                tp_size=self.tp_size,
            )

        self.input_layernorm = TxDeepseekV3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = TxDeepseekV3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        q_lens: torch.Tensor,
        cache_loc: torch.Tensor,
        k_buffer: List[List[torch.Tensor]],
        v_buffer: List[List[torch.Tensor]],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Self Attention
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            block_tables=block_tables,
            seq_lens=seq_lens,
            q_lens=q_lens,
            cache_loc=cache_loc,
            k_buffer=k_buffer,
            v_buffer=v_buffer,
        )

        # Fully Connected
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        if self.tp_size > 1:
            hidden_states = torch.ops.rpu.reduce_sum_op(hidden_states, self.tp_size)
        return hidden_states, residual



class DeepseekV3Model(nn.Module):
    def __init__(
        self,
        config: DeepseekV3Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        decoder_layer_type: type[nn.Module] = DeepseekV3DecoderLayer,
    ) -> None:
        super().__init__()
        self.config = config
        self.quant_config = quant_config
        self.vocab_size = config.vocab_size
        self.padding_idx = config.pad_token_id
        self.prefix = prefix  # Store prefix for use in load_weights

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)

        # Use the provided decoder layer type or default to DeepseekV3DecoderLayer
        decoder_layer_type = decoder_layer_type or DeepseekV3DecoderLayer
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: decoder_layer_type(
                config=config,
                layer_idx=extract_layer_index(prefix),
                quant_config=quant_config,
                prefix=prefix,
            ),
            prefix=add_prefix("layers", prefix),
        )

        self.norm = TxDeepseekV3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = TxDeepseekV3RotaryEmbedding(config=config)
        # For EAGLE3 support
        self.layers_to_capture = []

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,    # [1, cum_q_lens]
        positions: torch.Tensor,    # [cum_q_lens, 1]
        block_tables: torch.Tensor, # [batch_num, block_num]
        seq_lens: torch.Tensor,     # [batch_num, 1]
        q_lens: torch.Tensor,       # [batch_num, 1]
        cache_loc: torch.Tensor,    # [1, cum_q_lens]
        k_buffer: List[List[torch.Tensor]],
        v_buffer: List[List[torch.Tensor]],
    ) -> torch.Tensor:
        hidden_states = self.embed_input_ids(input_ids)
        residual = None

        cos, sin = self.rotary_emb.forward()
        cos = torch.ops.rpu.gather_cache_op(cos, positions, 0)
        sin = torch.ops.rpu.gather_cache_op(sin, positions, 0)
        position_embeddings = (cos, sin)
        logger.info(f"forward ==> start_layer: {self.start_layer} end_layer: {self.end_layer}")
        for i in range(self.start_layer, self.end_layer):
            layer = self.layers[i]

            hidden_states, residual = layer(
                positions,
                hidden_states,
                residual,
                position_embeddings,
                block_tables,
                seq_lens,
                q_lens,
                cache_loc,
                k_buffer,
                v_buffer,
            )

        if residual is None:
            hidden_states = self.norm(hidden_states)
        else:
            hidden_states, _ = self.norm(hidden_states, residual)

        return hidden_states

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]],
                     params_dict: dict = None) -> Set[str]:
        # Include both parameters and buffers
        if params_dict is None:
            params_dict = dict(self.named_parameters(remove_duplicate=False))
        loaded_params: set[str] = set()

        cos, sin = calc_rope_weight(config=self.config)
        for key_suffix, target in [("cos", cos), ("sin", sin)]:
            full_key1 = f"model.rotary_emb.{key_suffix}"
            full_key2 = f"rotary_emb.{key_suffix}"

            if full_key1 in params_dict:
                default_weight_loader(params_dict[full_key1], target)
                loaded_params.add(full_key1)
            elif full_key2 in params_dict:
                default_weight_loader(params_dict[full_key2], target)
                loaded_params.add(full_key2)

        logger.info(f"load weights ==> start_layer : {self.start_layer} end_layer : {self.end_layer}")

        for name, loaded_weight in weights:
            layer_id = get_layer_id(name)
            if (
                layer_id is not None
                and (
                    layer_id < self.start_layer
                    or layer_id >= self.end_layer
                )
            ):
                continue

            if "rotary_emb.inv_freq" in name:
                continue

            # -------------------------
            # MLA 权重重排：q_b / kv_a
            # 目标：把 rope 维度从 [0,1,2,3,...] 变成 [0,2,4,..., 1,3,5,...]
            # -------------------------
            enable_mla_reorder = self.quant_config is None
            if enable_mla_reorder:
                if "q_b_proj.weight" in name:
                    original_num_heads = getattr(
                        self.config, "original_num_attention_heads", self.config.num_attention_heads
                    )
                    qk_head_dim = getattr(self.config, "qk_head_dim", self.config.qk_nope_head_dim + self.config.qk_rope_head_dim)  # = qk_nope + qk_rope, e.g. 192
                    qk_nope_head_dim = self.config.qk_nope_head_dim    # e.g. 128
                    qk_rope_head_dim = self.config.qk_rope_head_dim    # e.g. 64

                    expected_rows = original_num_heads * qk_head_dim
                    if loaded_weight.shape[0] != expected_rows:
                        raise RuntimeError(
                            f"q_b_proj.weight rows mismatch: got {loaded_weight.shape[0]}, "
                            f"expected {expected_rows} (=H {original_num_heads} * head_dim {qk_head_dim}) "
                            f"for param {name}"
                        )

                    new_order = []
                    for i in range(original_num_heads):
                        # 1) 先取每个 head 的 nope 部分 [0..127]
                        new_order += torch.arange(
                            i * qk_head_dim,
                            i * qk_head_dim + qk_nope_head_dim
                        ).tolist()

                        # 2) 再取 rope 偶数位：128 + (0,2,4,...)
                        for b in range(
                            i * qk_head_dim + qk_nope_head_dim,
                            i * qk_head_dim + qk_nope_head_dim + qk_rope_head_dim,
                            2
                        ):
                            new_order += [b]

                        # 3) 再取 rope 奇数位：128 + (1,3,5,...)
                        for b in range(
                            i * qk_head_dim + qk_nope_head_dim + 1,
                            i * qk_head_dim + qk_nope_head_dim + qk_rope_head_dim,
                            2
                        ):
                            new_order += [b]
                    # 按行重排（out_features 维）
                    loaded_weight = loaded_weight[new_order, :]
                    #logger.info(f"Loaded {"q_b_proj.weight"} from {name}")

                elif "kv_a_proj_with_mqa.weight" in name:
                    kv_lora_rank = self.config.kv_lora_rank            # e.g. 128
                    qk_rope_head_dim = self.config.qk_rope_head_dim    # e.g. 64

                    expected_rows = kv_lora_rank + qk_rope_head_dim
                    if loaded_weight.shape[0] != expected_rows:
                        raise RuntimeError(
                            f"kv_a_proj_with_mqa.weight rows mismatch: got {loaded_weight.shape[0]}, "
                            f"expected {expected_rows} (=rank {kv_lora_rank} + rope {qk_rope_head_dim}) "
                            f"for param {name}"
                        )

                    new_order = []
                    # 1) 先取 lora rank 部分 [0..kv_lora_rank-1]
                    new_order += torch.arange(kv_lora_rank).tolist()

                    # 2) rope 偶数位：rank + (0,2,4,...)
                    for b in range(kv_lora_rank, kv_lora_rank + qk_rope_head_dim, 2):
                        new_order.append(b)

                    # 3) rope 奇数位：rank + (1,3,5,...)
                    for b in range(kv_lora_rank + 1, kv_lora_rank + qk_rope_head_dim, 2):
                        new_order.append(b)

                    loaded_weight = loaded_weight[new_order, :]
                    #logger.info(f"Loaded {"kv_a_proj_with_mqa.weight"} from {name}")

            if "kv_b_proj." in name and name.split(".")[-1] in ("qweight", "qzeros", "scales"):
                attr = name.split(".")[-1]
                original_num_heads = getattr(self.config, 'original_num_attention_heads',
                                             self.config.num_attention_heads)
                qk_nope_head_dim = self.config.qk_nope_head_dim
                v_head_dim = self.config.v_head_dim

                # Split along output dimension (dim 1) per head
                # Unified formula handles packed (qweight/qzeros) and unpacked (scales)
                per_head = loaded_weight.shape[1] // original_num_heads
                split_point = qk_nope_head_dim * per_head // (qk_nope_head_dim + v_head_dim)
                reshaped = loaded_weight.reshape(loaded_weight.shape[0], original_num_heads, per_head)
                # Reshape to 4D [1, num_heads, dim0, per_head_dim] to match per-head quantized param shapes
                wkv_b1_data = reshaped[:, :, :split_point].permute(1, 0, 2).unsqueeze(0).contiguous()
                wkv_b2_data = reshaped[:, :, split_point:].permute(1, 0, 2).unsqueeze(0).contiguous()

                wkv_b1_name = name.replace("kv_b_proj", "wkv_b1")
                wkv_b2_name = name.replace("kv_b_proj", "wkv_b2")

                default_weight_loader(params_dict[wkv_b1_name], wkv_b1_data)
                loaded_params.add(wkv_b1_name)

                default_weight_loader(params_dict[wkv_b2_name], wkv_b2_data)
                loaded_params.add(wkv_b2_name)
                continue

            # Handle kv_b_proj decomposition into wkv_b1 and wkv_b2
            if "kv_b_proj.weight" in name:
                # kv_b_proj shape: [num_heads * (qk_nope_head_dim + v_head_dim), kv_lora_rank]
                original_num_heads = getattr(self.config, 'original_num_attention_heads',
                                             self.config.num_attention_heads)
                qk_nope_head_dim = self.config.qk_nope_head_dim
                v_head_dim = self.config.v_head_dim
                kv_lora_rank = self.config.kv_lora_rank

                # Reshape: [1, num_heads, qk_nope_head_dim + v_head_dim, kv_lora_rank]
                loaded_weight_reshaped = loaded_weight.view(
                    1, original_num_heads, qk_nope_head_dim + v_head_dim, kv_lora_rank
                )

                # Split k_nope and v parts per head
                v_per_head = loaded_weight_reshaped[:, :, qk_nope_head_dim:, :]
                k_nope_per_head = loaded_weight_reshaped[:, :, :qk_nope_head_dim, :]

                # wkv_b1.weight: [1, num_heads, kv_lora_rank, qk_nope_head_dim] (4D, [1, H, out, in])
                wkv_b1_weight = k_nope_per_head.transpose(2, 3).contiguous()
                # wkv_b2.weight: [1, num_heads, v_head_dim, kv_lora_rank] (4D, [1, H, out, in])
                wkv_b2_weight = v_per_head.contiguous()
                # Load wkv_b1
                wkv_b1_name = name.replace("kv_b_proj.weight", "wkv_b1.weight")
                if wkv_b1_name in params_dict:
                    weight_loader = getattr(params_dict[wkv_b1_name], "weight_loader",
                                          default_weight_loader)
                    weight_loader(params_dict[wkv_b1_name], wkv_b1_weight.transpose(-2, -1))
                    loaded_params.add(wkv_b1_name)
                    #logger.info(f"Loaded {wkv_b1_name} from {name}")

                # Load wkv_b2
                wkv_b2_name = name.replace("kv_b_proj.weight", "wkv_b2.weight")
                if wkv_b2_name in params_dict:
                    weight_loader = getattr(params_dict[wkv_b2_name], "weight_loader",
                                          default_weight_loader)
                    weight_loader(params_dict[wkv_b2_name], wkv_b2_weight.transpose(-2, -1))
                    loaded_params.add(wkv_b2_name)
                    #logger.info(f"Loaded {wkv_b2_name} from {name}")

                # Track the original kv_b_proj weight as loaded (since we decomposed it)
                loaded_params.add(name)
                continue

            if (self.quant_config is not None and
                (scale_name := self.quant_config.get_cache_scale(name))):
                # Loading kv cache quantization scales
                param = params_dict[scale_name]
                weight_loader = getattr(param, "weight_loader",
                                        default_weight_loader)
                loaded_weight = (loaded_weight if loaded_weight.dim() == 0 else
                                 loaded_weight[0])
                weight_loader(param, loaded_weight)
                loaded_params.add(scale_name)
                continue

            param = params_dict[name]
            weight_loader = getattr(param, "weight_loader",
                                    default_weight_loader)
            weight_loader(param, loaded_weight)
            loaded_params.add(name)

        return loaded_params
class DeepseekV3Graph(nn.Module):
    def __init__(
        self,
        config: DeepseekV3Config,
        model_path: str,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        load_weights: bool = True,
        num_layers: Optional[int] = None,
    ) -> None:
        super().__init__()

        self.config = config
        self.model_path = model_path

        # Override number of layers if specified
        if num_layers is not None:
            self.config.num_hidden_layers = num_layers

        if getattr(config, "quantization_config", {}):
            hf_quant_config = getattr(config, "quantization_config")
            if hf_quant_config.get("quant_method") == "txquant":
                quant_config = TXQuantConfig.from_config(hf_quant_config)

        self.model = DeepseekV3Model(
            config, quant_config=quant_config, prefix=add_prefix("model", prefix),
        )
        self.vocab_size = config.vocab_size
        self.tp_size = getattr(config, "pretraining_tp", 1)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if load_weights:
            self.weight_loader = WeightLoader(self.config, self.model_path,
                                          self.model.start_layer, self.model.end_layer)
            self.load_weights_and_postprocess()

    def load_weights_and_postprocess(self):
        params_dict = dict(self.named_parameters())
        weights_iterator = self.weight_loader.get_weights_iterator()

        def filter_weights(iterator):
            for name, weight in iterator:
                if name == "lm_head.weight":
                    if "lm_head.weight" in params_dict:
                        weight_loader = getattr(params_dict["lm_head.weight"], "weight_loader", default_weight_loader)
                        weight_loader(params_dict["lm_head.weight"], weight)
                else:
                    yield name, weight

        self.model.load_weights(filter_weights(weights_iterator), params_dict)

        for _, module in self.named_modules():
            quant_method = getattr(module, "quant_method", None)
            if quant_method is not None:
                quant_method.process_weights_after_loading(module)

        for _, module in self.named_modules():
            if isinstance(module, DeepseekV3MoE):
                if module._is_quant:
                    module._init_pack_expert_quant_weights()
                else:
                    module._init_packed_expert_weights()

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
    ) -> Tuple[torch.Tensor, torch.Tensor, List[List[torch.Tensor]], List[List[torch.Tensor]]]:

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

        # Decode mode or extend mode without return_logprob.
        """Get logits from hidden_states.
        If sampled_logits_only is True, it means hidden_states only contain the
        last position (e.g., extend without input logprobs). The caller should
        guarantee the given hidden_states follow this constraint.
        """
        if self.tp_size > 1:
            slice = self.vocab_size // self.tp_size
            lm_head_slices = torch.ops.rpu.split_op(self.lm_head.weight, slice, dim=0)
            lm_head_proj = [F.linear(hidden_states, lm_head_slices[i]).squeeze(0)
                            for i in range(self.tp_size)]
            logits = torch.ops.rpu.all_gather_op(lm_head_proj, 1)
        else:
            logits = self.lm_head(hidden_states).squeeze(0)
        pruned_states = torch.ops.rpu.gather_cache_op(logits, last_index, 0)
        token_id = torch.argmax(pruned_states, dim=1, keepdim=True)

        return logits, token_id, k_buffer, v_buffer


class DeepseekV3ForCausalLM(nn.Module):
    """
    A high-level wrapper for DeepseekV3Graph to support generation with transformers-like interface.
    Manages KV cache buffers and input preparation internally.
    """
    def __init__(self, config: DeepseekV3Config, model_path: str, device="cuda" if torch.cuda.is_available() else "cpu", load_weights=True):
        super().__init__()
        self.config = config
        self.device = device

        self.need_malloc_kv = True
        # Ensure config has necessary attributes for cache allocation
        if not hasattr(self.config, "qk_rope_head_dim"):
            self.config.qk_rope_head_dim = 64
        if not hasattr(self.config, "v_head_dim"):
            self.config.v_head_dim = 128
        if not hasattr(self.config, "kv_lora_rank"):
            self.config.kv_lora_rank = 512

        self.model = DeepseekV3Graph(
            config,
            model_path,
            load_weights=load_weights,
            num_layers=config.num_hidden_layers
        ).to(self.device)

    def _build_block_tables(self, batch_size: int, seq_lens: torch.Tensor, block_size: int, num_blocks: int, device):
        assert seq_lens.dim() == 1, f"seq_lens should be [batch_size], but got {seq_lens.shape}"
        assert seq_lens.numel() == batch_size

        needed_blocks = (seq_lens + block_size - 1) // block_size

        block_tables = torch.zeros(
            (batch_size, num_blocks),
            dtype=torch.int64,
            device=device,
        )

        for b in range(batch_size):

            n = int(needed_blocks[b].item())

            if n == 0:
                continue

            if n > block_size:
                raise ValueError(
                    f"seq_len={int(seq_lens[b].item())} requires {n} blocks "
                    f"but max_num_blocks={block_size}"
                )

            block_tables[b, :n] = torch.arange(
                1, n + 1,
                dtype=torch.int64,
                device=device
            )

        return block_tables

    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 10) -> torch.Tensor:
        """
        Simple greedy generation loop.
        Args:
            input_ids: [batch_size, seq_len] (currently supports batch_size=1)
            max_new_tokens: number of tokens to generate
        Returns:
            input_ids extended with generated tokens
        """
        batch_size, seq_len = input_ids.shape
        assert batch_size == 1, "DeepseekV3ForCausalLM currently only supports batch_size=1"

        # 1. Setup Buffers
        block_size = 512
        num_blocks = 32
        if (self.need_malloc_kv):
            # Allocate KV buffers (Paged Attention)
            # K buffer: [num_blocks, block_size, qk_rope_head_dim]
            # V buffer: [num_blocks, block_size, kv_lora_rank]

            self.k_buffer = [
                [torch.zeros(num_blocks + 1, block_size, self.config.qk_rope_head_dim, dtype=torch.bfloat16, device=self.device)
                for _ in range(self.config.num_hidden_layers)]
            ]

            self.v_buffer = [
                [torch.zeros(num_blocks + 1, block_size, self.config.kv_lora_rank, dtype=torch.bfloat16, device=self.device)
                for _ in range(self.config.num_hidden_layers)]
            ]
            self.need_malloc_kv = False

        # Block tables: simple linear mapping
        seq_lens = torch.tensor([seq_len], dtype=torch.int64, device=self.device)

        block_tables = self._build_block_tables(
            batch_size=batch_size,
            seq_lens=seq_lens,
            block_size=block_size,
            num_blocks=num_blocks,
            device=self.device,
        )
        current_ids = input_ids.clone().to(self.device)

        # 2. Generation Loop
        for i in range(max_new_tokens):
            is_prefill = (i == 0)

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

        return current_ids
