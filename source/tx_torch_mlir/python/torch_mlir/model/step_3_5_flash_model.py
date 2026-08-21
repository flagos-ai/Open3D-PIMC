# Modifications Copyright (c) 2026 TsingMicro  Technologies Co., Ltd. 
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Copyright 2024 The Qwen team.
# Copyright 2023 The vLLM team.
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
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
import copy
from collections.abc import Iterable
from typing import Any, Optional, Set, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN

import torch_mlir.layer.tx_ops as _tx_ops
from torch_mlir.common.utils import WeightLoader, default_weight_loader, get_layer_id

_ = _tx_ops


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    rotary_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
    k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
    return torch.cat([q_embed, q_pass], dim=-1), torch.cat([k_embed, k_pass], dim=-1)


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, seq_len, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, n_rep, seq_len, head_dim
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, seq_len, head_dim)


def make_causal_mask(seq_len: int, device, dtype: torch.dtype) -> torch.Tensor:
    mask = torch.full((seq_len, seq_len), torch.finfo(dtype).min, device=device, dtype=dtype)
    cond = torch.arange(seq_len, device=device)
    for i in range(seq_len):
        mask[i].masked_fill_(cond <= i, 0)
    return mask.unsqueeze(0).unsqueeze(0)


def make_sliding_mask(
    seq_len: int, sliding_window: int, device, dtype: torch.dtype
) -> torch.Tensor:
    mask = torch.full((seq_len, seq_len), torch.finfo(dtype).min, device=device, dtype=dtype)
    cond = torch.arange(seq_len, device=device)
    for i in range(seq_len):
        allowed = (cond <= i) & (cond >= max(0, i - sliding_window + 1))
        mask[i].masked_fill_(allowed, 0)
    return mask.unsqueeze(0).unsqueeze(0)


class Step3p5RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.ops.rpu.rms_norm_op(
            x, self.weight, self.variance_epsilon, 1.0
        )


class Step3p5RotaryEmbedding(nn.Module):
    def __init__(self, config: Any, layer_idx: int) -> None:
        super().__init__()
        cfg = copy.deepcopy(config)
        self.head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
        partial_rotary_factors = getattr(cfg, "partial_rotary_factors", None)
        partial_rotary_factor = (
            partial_rotary_factors[layer_idx] if partial_rotary_factors is not None else 1.0
        )
        self.rotary_dim = max(2, int(self.head_dim * partial_rotary_factor))
        if self.rotary_dim % 2 == 1:
            self.rotary_dim -= 1
        rope_theta = getattr(cfg, "rope_theta", 10000.0)
        self.base = rope_theta[layer_idx] if isinstance(rope_theta, list) else rope_theta
        self.attention_scaling = 1.0

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        inv_freq = 1.0 / (
            self.base
            ** (
                torch.arange(0, self.rotary_dim, 2, dtype=torch.float32, device=x.device)
                / self.rotary_dim
            )
        )
        inv_freq_expanded = inv_freq[None, :, None].expand(position_ids.shape[0], -1, 1)
        position_ids_expanded = position_ids[:, None, :].float().to(x.device)
        freqs = (inv_freq_expanded @ position_ids_expanded).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos() * self.attention_scaling
        sin = emb.sin() * self.attention_scaling
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


class Step3p5MLP(nn.Module):
    def __init__(
        self, config: Any, intermediate_size: int, swiglu_limit: Optional[float], tp_size: int = 1
    ) -> None:
        super().__init__()
        self.tp_size = tp_size
        self.hidden_size = config.hidden_size
        self.intermediate_size = intermediate_size
        assert self.intermediate_size % self.tp_size == 0
        self.slice_size = self.intermediate_size // self.tp_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN["silu"]
        self.limit = swiglu_limit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.tp_size > 1:
            up_slices = torch.ops.rpu.split_op(self.up_proj.weight, self.slice_size, 0)
            gate_slices = torch.ops.rpu.split_op(
                self.gate_proj.weight, self.slice_size, 0
            )
            down_slices = torch.ops.rpu.split_op(
                self.down_proj.weight, self.slice_size, 1
            )
            out_parts = []
            for tp_rank in range(self.tp_size):
                up = F.linear(x, up_slices[tp_rank])
                gate = self.act_fn(F.linear(x, gate_slices[tp_rank]))
                if self.limit is not None:
                    gate = gate.clamp(max=self.limit)
                    up = up.clamp(min=-self.limit, max=self.limit)
                out_parts.append(F.linear(gate * up, down_slices[tp_rank]))
            return torch.ops.rpu.reduce_sum_op(out_parts, self.tp_size)
        up = self.up_proj(x)
        gate = self.act_fn(self.gate_proj(x))
        if self.limit is not None:
            gate = gate.clamp(max=self.limit)
            up = up.clamp(min=-self.limit, max=self.limit)
        return self.down_proj(gate * up)


class MoELinear(nn.Module):
    def __init__(self, num_experts: int, in_features: int, out_features: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_experts, out_features, in_features))

    def forward(self, x: torch.Tensor, expert_id: int) -> torch.Tensor:
        return F.linear(x.float(), self.weight[expert_id].float())


class Step3p5MoEMLP(nn.Module):
    def __init__(self, config: Any, swiglu_limit: Optional[float], tp_size: int = 1) -> None:
        super().__init__()
        self.tp_size = tp_size
        self.num_experts = config.moe_num_experts
        self.top_k = config.moe_top_k
        self.hidden_size = config.hidden_size
        self.moe_intermediate_size = config.moe_intermediate_size
        assert self.moe_intermediate_size % self.tp_size == 0
        self.slice_size = self.moe_intermediate_size // self.tp_size
        self.need_fp32_gate = getattr(config, "need_fp32_gate", False)
        self.use_moe_router_bias = getattr(config, "use_moe_router_bias", False)
        self.routed_scaling_factor = getattr(config, "moe_router_scaling_factor", 1.0)
        self.gate = nn.Linear(self.hidden_size, self.num_experts, bias=False)
        self.router_bias = nn.Parameter(
            torch.zeros(self.num_experts, dtype=torch.float32), requires_grad=False
        )
        self.act_fn = ACT2FN["silu"]
        self.limit = swiglu_limit
        self.up_proj = MoELinear(self.num_experts, self.hidden_size, self.moe_intermediate_size)
        self.gate_proj = MoELinear(self.num_experts, self.hidden_size, self.moe_intermediate_size)
        self.down_proj = MoELinear(self.num_experts, self.moe_intermediate_size, self.hidden_size)

    def router_bias_func(
        self, gating_output: torch.Tensor, topk: int, renormalize: bool
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        gate_prob = torch.sigmoid(gating_output.float())
        gate_prob_with_bias = gate_prob + self.router_bias.unsqueeze(0)
        _, indices = torch.topk(gate_prob_with_bias, k=topk, dim=1)
        topk_prob = torch.gather(gate_prob, 1, indices)
        expert_topk_weight = topk_prob
        if renormalize:
            expert_topk_weight = expert_topk_weight / (
                torch.sum(expert_topk_weight, dim=-1, keepdim=True) + 1e-20
            )
        return expert_topk_weight, indices

    def sigmoid_routing_function(
        self, gating_output: torch.Tensor, topk: int, renormalize: bool
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        gating_output = gating_output.float()
        gate_prob = torch.sigmoid(gating_output)
        gate_prob = gate_prob / gate_prob.sum(dim=-1, keepdim=True)
        topk_prob, indices = torch.topk(gate_prob, k=topk, dim=1)
        expert_topk_weight = topk_prob
        if renormalize:
            expert_topk_weight = expert_topk_weight / torch.sum(
                expert_topk_weight, dim=-1, keepdim=True
            )
        return expert_topk_weight, indices

    def get_expert_output(self, inputs: torch.Tensor, expert_id: int) -> torch.Tensor:
        up = self.up_proj(inputs, expert_id)
        gate = self.act_fn(self.gate_proj(inputs, expert_id))
        if self.limit is not None:
            gate = gate.clamp(max=self.limit)
            up = up.clamp(min=-self.limit, max=self.limit)
        return self.down_proj(gate * up, expert_id)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hidden_states_flat = hidden_states.view(-1, hidden_dim)
        if self.need_fp32_gate:
            router_logits = F.linear(
                hidden_states_flat.to(torch.float32), self.gate.weight.to(torch.float32)
            )
        else:
            router_logits = self.gate(hidden_states_flat)

        if self.use_moe_router_bias:
            routing_weights, selected_experts = self.router_bias_func(
                router_logits, self.top_k, renormalize=True
            )
        else:
            routing_weights, selected_experts = self.sigmoid_routing_function(
                router_logits, self.top_k, renormalize=True
            )
        routing_weights = routing_weights * self.routed_scaling_factor
        routing_weights_3d = routing_weights.view(batch_size, sequence_length, self.top_k)
        selected_experts_3d = selected_experts.view(batch_size, sequence_length, self.top_k)

        if self.limit is None and self.tp_size > 1:
            up_slices = torch.ops.rpu.split_op(self.up_proj.weight, self.slice_size, 1)
            gate_slices = torch.ops.rpu.split_op(
                self.gate_proj.weight, self.slice_size, 1
            )
            down_slices = torch.ops.rpu.split_op(
                self.down_proj.weight, self.slice_size, 2
            )
            routed_parts = []
            for tp_rank in range(self.tp_size):
                expert_out = torch.ops.rpu.expert_mlp_op(
                    hidden_states,
                    selected_experts_3d,
                    up_slices[tp_rank],
                    gate_slices[tp_rank],
                    down_slices[tp_rank],
                    self.num_experts,
                    self.top_k,
                )
                routed_parts.append(
                    torch.ops.rpu.combine_expert_op(
                        expert_out, routing_weights_3d, self.top_k
                    )
                )
            return torch.ops.rpu.reduce_sum_op(routed_parts, self.tp_size)

        if self.limit is None:
            expert_out = torch.ops.rpu.expert_mlp_op(
                hidden_states,
                selected_experts_3d,
                self.up_proj.weight,
                self.gate_proj.weight,
                self.down_proj.weight,
                self.num_experts,
                self.top_k,
            )
            return torch.ops.rpu.combine_expert_op(
                expert_out, routing_weights_3d, self.top_k
            )

        selected_experts = selected_experts.view(-1, self.top_k).long()
        routing_weights = routing_weights.view(-1, self.top_k)
        final_hidden_states = torch.zeros(
            (batch_size * sequence_length, hidden_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        expert_mask = torch.nn.functional.one_hot(
            selected_experts, num_classes=self.num_experts
        ).permute(2, 1, 0)
        for expert_idx in range(self.num_experts):
            idx, top_x = torch.where(expert_mask[expert_idx])
            if top_x.numel() == 0:
                continue
            current_state = hidden_states_flat[None, top_x].reshape(-1, hidden_dim)
            current_hidden_states = self.get_expert_output(
                current_state, expert_idx
            ) * routing_weights[top_x, idx, None]
            final_hidden_states.index_add_(
                0, top_x, current_hidden_states.to(hidden_states.dtype)
            )
        return final_hidden_states.reshape(batch_size, sequence_length, hidden_dim)


class Step3p5Attention(nn.Module):
    def __init__(self, config: Any, layer_idx: int, tp_size: int = 1) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.tp_size = tp_size
        layer_types = getattr(config, "layer_types", [])
        layer_type = layer_types[layer_idx] if layer_types else "full_attention"
        self.attention_type = layer_type
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_attention_groups
        if layer_type == "sliding_attention":
            other = config.attention_other_setting
            self.num_attention_heads = other["num_attention_heads"]
            self.num_key_value_heads = other["num_attention_groups"]
            self.sliding_window = config.sliding_window
        else:
            self.sliding_window = None
        self.head_dim = getattr(config, "head_dim", config.hidden_size // self.num_attention_heads)
        self.num_key_value_groups = self.num_attention_heads // self.num_key_value_heads
        self.q_size = self.num_attention_heads * self.head_dim
        self.kv_size = self.num_key_value_heads * self.head_dim
        assert self.q_size % self.tp_size == 0
        assert self.kv_size % self.tp_size == 0
        self.q_slicing = self.q_size // self.tp_size
        self.kv_slicing = self.kv_size // self.tp_size
        self.local_num_attention_heads = self.q_slicing // self.head_dim
        self.local_num_key_value_heads = self.kv_slicing // self.head_dim
        assert self.local_num_attention_heads > 0
        assert self.local_num_key_value_heads > 0
        assert self.local_num_attention_heads % self.local_num_key_value_heads == 0
        self.local_num_key_value_groups = (
            self.local_num_attention_heads // self.local_num_key_value_heads
        )
        self.scaling = self.head_dim**-0.5
        self.q_proj = nn.Linear(config.hidden_size, self.q_size, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.kv_size, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.kv_size, bias=False)
        self.o_proj = nn.Linear(self.q_size, config.hidden_size, bias=False)
        self.q_norm = Step3p5RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Step3p5RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.use_head_wise_attn_gate = getattr(config, "use_head_wise_attn_gate", False)
        if self.use_head_wise_attn_gate:
            self.g_proj = nn.Linear(config.hidden_size, self.num_attention_heads, bias=False)
        self.rotary_emb = Step3p5RotaryEmbedding(config, layer_idx)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        input_shape = hidden_states.shape[:-1]
        if self.tp_size > 1:
            q_slices = torch.ops.rpu.split_op(self.q_proj.weight, self.q_slicing, 0)
            k_slices = torch.ops.rpu.split_op(self.k_proj.weight, self.kv_slicing, 0)
            v_slices = torch.ops.rpu.split_op(self.v_proj.weight, self.kv_slicing, 0)
            o_slices = torch.ops.rpu.split_op(self.o_proj.weight, self.q_slicing, 1)
            gate_slices = None
            if self.use_head_wise_attn_gate:
                gate_slices = torch.ops.rpu.split_op(
                    self.g_proj.weight, self.local_num_attention_heads, 0
                )
            cos, sin = self.rotary_emb(hidden_states, position_ids)
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)
            rotary_dim = self.rotary_emb.rotary_dim
            out_parts = []
            for tp_rank in range(self.tp_size):
                query_states = torch.ops.rpu.transpose_head_op(
                    F.linear(hidden_states, q_slices[tp_rank]), self.head_dim
                )
                key_states = torch.ops.rpu.transpose_head_op(
                    F.linear(hidden_states, k_slices[tp_rank]), self.head_dim
                )
                value_states = torch.ops.rpu.transpose_head_op(
                    F.linear(hidden_states, v_slices[tp_rank]), self.head_dim
                )
                query_states = self.q_norm(query_states)
                key_states = self.k_norm(key_states)
                query_states = torch.cat(
                    [
                        torch.ops.rpu.apply_rotary_pos_op(
                            query_states[..., :rotary_dim], cos, sin
                        ),
                        query_states[..., rotary_dim:],
                    ],
                    dim=-1,
                )
                key_states = torch.cat(
                    [
                        torch.ops.rpu.apply_rotary_pos_op(
                            key_states[..., :rotary_dim], cos, sin
                        ),
                        key_states[..., rotary_dim:],
                    ],
                    dim=-1,
                )
                if self.attention_type == "full_attention":
                    key_states = repeat_kv(
                        key_states, self.local_num_key_value_groups
                    )
                    value_states = repeat_kv(
                        value_states, self.local_num_key_value_groups
                    )
                    attn_weights = torch.matmul(
                        query_states, key_states.transpose(2, 3)
                    ) * self.scaling
                    if attention_mask is not None:
                        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
                        attn_weights = attn_weights + causal_mask
                    attn_output = torch.matmul(
                        nn.functional.softmax(attn_weights, dim=-1), value_states
                    )
                    attn_output = (
                        attn_output.transpose(1, 2)
                        .contiguous()
                        .reshape(*input_shape, self.q_slicing)
                    )
                else:
                    key_states = repeat_kv(
                        key_states, self.local_num_key_value_groups
                    )
                    value_states = repeat_kv(
                        value_states, self.local_num_key_value_groups
                    )
                    attn_weights = torch.matmul(
                        query_states, key_states.transpose(2, 3)
                    ) * self.scaling
                    attn_weights = nn.functional.softmax(
                        attn_weights + attention_mask, dim=-1
                    )
                    attn_output = torch.matmul(attn_weights, value_states)
                    attn_output = (
                        attn_output.transpose(1, 2)
                        .contiguous()
                        .reshape(*input_shape, self.q_slicing)
                    )

                if self.use_head_wise_attn_gate:
                    gate_states = F.linear(hidden_states, gate_slices[tp_rank])
                    attn_output = (
                        attn_output.view(
                            *attn_output.shape[:-1],
                            self.local_num_attention_heads,
                            self.head_dim,
                        )
                        * gate_states.unsqueeze(-1).sigmoid()
                    ).view(*attn_output.shape)
                out_parts.append(F.linear(attn_output, o_slices[tp_rank]))
            return torch.ops.rpu.reduce_sum_op(out_parts, self.tp_size)

        query_states = torch.ops.rpu.transpose_head_op(
            self.q_proj(hidden_states), self.head_dim
        )
        key_states = torch.ops.rpu.transpose_head_op(
            self.k_proj(hidden_states), self.head_dim
        )
        value_states = torch.ops.rpu.transpose_head_op(
            self.v_proj(hidden_states), self.head_dim
        )
        query_states = self.q_norm(query_states)
        key_states = self.k_norm(key_states)
        if self.use_head_wise_attn_gate:
            gate_states = self.g_proj(hidden_states)
        cos, sin = self.rotary_emb(hidden_states, position_ids)
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        rotary_dim = self.rotary_emb.rotary_dim
        query_states = torch.cat(
            [
                torch.ops.rpu.apply_rotary_pos_op(
                    query_states[..., :rotary_dim], cos, sin
                ),
                query_states[..., rotary_dim:],
            ],
            dim=-1,
        )
        key_states = torch.cat(
            [
                torch.ops.rpu.apply_rotary_pos_op(
                    key_states[..., :rotary_dim], cos, sin
                ),
                key_states[..., rotary_dim:],
            ],
            dim=-1,
        )

        if self.attention_type == "full_attention":
            key_states = repeat_kv(key_states, self.num_key_value_groups)
            value_states = repeat_kv(value_states, self.num_key_value_groups)
            attn_weights = torch.matmul(
                query_states, key_states.transpose(2, 3)
            ) * self.scaling
            if attention_mask is not None:
                causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
                attn_weights = attn_weights + causal_mask
            attn_output = torch.matmul(
                nn.functional.softmax(attn_weights, dim=-1), value_states
            )
            attn_output = (
                attn_output.transpose(1, 2).contiguous().reshape(*input_shape, -1)
            )
        else:
            key_states = repeat_kv(key_states, self.num_key_value_groups)
            value_states = repeat_kv(value_states, self.num_key_value_groups)
            attn_weights = torch.matmul(
                query_states, key_states.transpose(2, 3)
            ) * self.scaling
            attn_weights = nn.functional.softmax(attn_weights + attention_mask, dim=-1)
            attn_output = torch.matmul(attn_weights, value_states)
            attn_output = (
                attn_output.transpose(1, 2).contiguous().reshape(*input_shape, -1)
            )

        if self.use_head_wise_attn_gate:
            attn_output = (
                attn_output.view(*attn_output.shape[:-1], self.num_attention_heads, self.head_dim)
                * gate_states.unsqueeze(-1).sigmoid()
            ).view(*attn_output.shape)
        return self.o_proj(attn_output)


class Step3p5DecoderLayer(nn.Module):
    def __init__(self, config: Any, layer_idx: int, tp_size: int = 1) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.tp_size = tp_size
        self.self_attn = Step3p5Attention(config, layer_idx, tp_size=self.tp_size)
        self.attention_type = config.layer_types[layer_idx]
        moe_layers_enum = getattr(config, "moe_layers_enum", None)
        if moe_layers_enum is not None and moe_layers_enum.strip():
            moe_layers_idx = [int(i) for i in moe_layers_enum.strip().split(",")]
        else:
            moe_layers_idx = [i for i in range(1, config.num_hidden_layers)]
        self.use_moe = layer_idx in moe_layers_idx
        swiglu_limits_shared = getattr(config, "swiglu_limits_shared", None)
        swiglu_limits = getattr(config, "swiglu_limits", None)
        shared_limit = (
            swiglu_limits_shared[layer_idx]
            if swiglu_limits_shared and swiglu_limits_shared[layer_idx]
            else None
        )
        moe_limit = (
            swiglu_limits[layer_idx] if swiglu_limits and swiglu_limits[layer_idx] else None
        )
        if self.use_moe:
            self.moe = Step3p5MoEMLP(config, moe_limit, tp_size=self.tp_size)
            self.share_expert = Step3p5MLP(
                config, config.share_expert_dim, shared_limit, tp_size=self.tp_size
            )
        else:
            self.mlp = Step3p5MLP(
                config, config.intermediate_size, shared_limit, tp_size=self.tp_size
            )
        self.input_layernorm = Step3p5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Step3p5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, position_ids, attention_mask)
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        if self.use_moe:
            hidden_states = self.moe(hidden_states) + self.share_expert(hidden_states)
        else:
            hidden_states = self.mlp(hidden_states)
        return residual + hidden_states


class Step3p5Model(nn.Module):
    def __init__(self, config: Any, tp_size: int = 1) -> None:
        super().__init__()
        self.config = config
        self.tp_size = tp_size
        self.start_layer = 0
        self.end_layer = config.num_hidden_layers
        self.padding_idx = getattr(config, "pad_token_id", 0)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [
                Step3p5DecoderLayer(config, layer_idx, tp_size=self.tp_size)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = Step3p5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def _get_position_ids(self, positions: torch.Tensor) -> torch.Tensor:
        if positions.dim() == 2 and positions.shape[1] == 1:
            return positions.transpose(0, 1).contiguous()
        if positions.dim() == 2:
            return positions
        return positions.unsqueeze(0)

    def _build_attention_mask(
        self, attention_type: str, seq_len: int, device, dtype: torch.dtype
    ) -> torch.Tensor:
        if attention_type == "sliding_attention":
            return make_sliding_mask(seq_len, self.config.sliding_window, device, dtype)
        return make_causal_mask(seq_len, device, dtype)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        position_ids = self._get_position_ids(positions)
        seq_len = hidden_states.shape[1]
        for layer in self.layers:
            attention_mask = self._build_attention_mask(
                layer.attention_type, seq_len, hidden_states.device, hidden_states.dtype
            )
            hidden_states = layer(hidden_states, position_ids, attention_mask)
        return self.norm(hidden_states)

    def load_weights(
        self, weights: Iterable[Tuple[str, torch.Tensor]], params_dict: Optional[dict] = None
    ) -> Set[str]:
        if params_dict is None:
            params_dict = dict(self.named_parameters(remove_duplicate=False))
        loaded_params: Set[str] = set()
        for name, loaded_weight in weights:
            layer_id = get_layer_id(name)
            if layer_id is not None and (layer_id < self.start_layer or layer_id >= self.end_layer):
                continue
            if name in params_dict:
                default_weight_loader(params_dict[name], loaded_weight.to(params_dict[name].dtype))
                loaded_params.add(name)
        return loaded_params


class Step3p5Graph(nn.Module):
    def __init__(
        self, config: Any, model_path: str, load_weights: bool = True, tp_size: int = 1
    ) -> None:
        super().__init__()
        self.config = config
        self.model_path = model_path
        self.vocab_size = config.vocab_size
        self.tp_size = tp_size
        assert self.vocab_size % self.tp_size == 0
        self.model = Step3p5Model(config, tp_size=self.tp_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if load_weights:
            self.weight_loader = WeightLoader(
                self.config, self.model_path, self.model.start_layer, self.model.end_layer
            )
            self.load_weights()

    def load_weights(self) -> None:
        params_dict = dict(self.named_parameters(remove_duplicate=False))
        weights_iterator = self.weight_loader.get_weights_iterator()
        self.model.load_weights(weights_iterator, params_dict)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        q_lens: torch.Tensor,
        cache_loc: torch.Tensor,
        k_buffer: list[list[torch.Tensor]],
        v_buffer: list[list[torch.Tensor]],
        last_index: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, list[list[torch.Tensor]], list[list[torch.Tensor]]]:
        _ = block_tables
        _ = seq_lens
        _ = q_lens
        _ = cache_loc
        hidden_states = self.model(input_ids, positions)
        if self.tp_size > 1:
            slice_size = self.vocab_size // self.tp_size
            lm_head_slices = torch.ops.rpu.split_op(self.lm_head.weight, slice_size, 0)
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


class Step3p5ForCausalLM(nn.Module):
    def __init__(
        self,
        config: Any,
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
        self.tp_size = tp_size
        self.cache_dtype = (
            torch_dtype
            if torch_dtype is not None
            else (torch.bfloat16 if str(device).startswith("cuda") else torch.float32)
        )
        self.model = Step3p5Graph(
            config,
            model_path,
            load_weights=load_weights,
            tp_size=self.tp_size,
            **kwargs,
        ).to(self.device)

    def _dummy_cache(self) -> Tuple[list[list[torch.Tensor]], list[list[torch.Tensor]]]:
        k_buffer = [[torch.zeros(1, dtype=self.cache_dtype, device=self.device)]]
        v_buffer = [[torch.zeros(1, dtype=self.cache_dtype, device=self.device)]]
        return k_buffer, v_buffer

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 10,
        use_cache: bool = False,
        **_: Any,
    ) -> torch.Tensor:
        _ = use_cache
        current_ids = input_ids.clone().to(self.device)
        for _ in range(max_new_tokens):
            seq_len = current_ids.shape[1]
            positions = torch.arange(seq_len, dtype=torch.long, device=self.device).unsqueeze(1)
            seq_lens = torch.tensor([[seq_len]], dtype=torch.int64, device=self.device)
            q_lens = torch.tensor([[seq_len]], dtype=torch.int64, device=self.device)
            cache_loc = torch.arange(seq_len, dtype=torch.long, device=self.device).unsqueeze(0)
            block_tables = torch.zeros((1, 1), dtype=torch.int64, device=self.device)
            last_index = torch.tensor([seq_len - 1], dtype=torch.long, device=self.device)
            k_buffer, v_buffer = self._dummy_cache()
            _, token_id, _, _ = self.model(
                current_ids,
                positions,
                block_tables,
                seq_lens,
                q_lens,
                cache_loc,
                k_buffer,
                v_buffer,
                last_index,
            )
            current_ids = torch.cat([current_ids, token_id], dim=1)
        return current_ids
