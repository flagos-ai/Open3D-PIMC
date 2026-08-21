# Modifications Copyright (c) 2026 TsingMicro  Technologies Co., Ltd. 
# SPDX-License-Identifier: Apache-2.0
# coding=utf-8
# Copyright 2025 Antgroup and The HuggingFace Inc. team. All rights reserved.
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
"""PyTorch BailingMoE model."""

import math
import warnings
from typing import List, Optional, Tuple, Union

import itertools
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, Optional, Tuple, List, Set

import torch
import torch.nn.functional as F
from torch import nn

from transformers.activations import ACT2FN
from transformers import PretrainedConfig
from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_attn_mask_utils import (
    AttentionMaskConverter,
    _prepare_4d_attention_mask,
    _prepare_4d_causal_attention_mask,
    _prepare_4d_causal_attention_mask_for_sdpa,
)
from transformers.modeling_outputs import MoeModelOutputWithPast
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers.modeling_utils import PreTrainedModel
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS, is_torch_greater_or_equal_than_1_13
from transformers.utils import (
    add_start_docstrings,
    add_start_docstrings_to_model_forward,
    is_flash_attn_2_available,
    is_flash_attn_greater_or_equal_2_10,
    logging,
    replace_return_docstrings,
)
from transformers.utils.import_utils import is_torch_fx_available
from torch_mlir.common.utils import extract_layer_index, get_layer_id, add_prefix, make_layers, default_weight_loader, WeightLoader, get_model_dtype
# from .configuration_bailing_moe_v2 import BailingMoeV2Config
from transformers.generation.utils import GenerationMixin
from dataclasses import dataclass
from transformers.utils import ModelOutput
from torch_mlir.model.tx8_quant import TXQuantConfig, TxLinear
from torch_mlir.common.base_config import QuantizationConfig
from torch_mlir.common.dumper import dump_output
from transformers.integrations import use_kernel_forward_from_hub


logger = logging.get_logger(__name__)

@use_kernel_forward_from_hub("RMSNorm")
class BailingMoeV2RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self,
                hidden_states: torch.Tensor,
                residual: Optional[torch.Tensor] = None,
                ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if residual is not None:
            residual = hidden_states + residual

            return torch.ops.rpu.rms_norm_op(residual, self.weight, self.variance_epsilon), residual
        else:
            return torch.ops.rpu.rms_norm_op(hidden_states, self.weight, self.variance_epsilon)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"

class BailingMoeV2RotaryEmbedding(nn.Module):
    def __init__(self, config: PretrainedConfig, device=None):
        super().__init__()
        head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)

        self.partial_rotary_factor = getattr(config, "partial_rotary_factor", 1.0)
        rotary_dim = getattr(config, "rotary_dim", head_dim)
        if self.partial_rotary_factor < 1.0:
            rotary_dim = int(rotary_dim * self.partial_rotary_factor)

        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings
        self.cos = nn.Parameter(torch.ones([self.original_max_seq_len, rotary_dim]))
        self.sin = nn.Parameter(torch.ones([self.original_max_seq_len, rotary_dim]))

    def forward(self):
        return self.cos, self.sin


def _compute_default_rope_parameters(
    config: Optional[PretrainedConfig] = None,
    device: Optional["torch.device"] = None,
    seq_len: Optional[int] = None,
) -> tuple["torch.Tensor", float]:
    base = config.rope_theta
    partial_rotary_factor = getattr(config, "partial_rotary_factor", 1.0)
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    dim = int(head_dim * partial_rotary_factor)

    attention_factor = 1.0  # Unused in this type of RoPE

    # Compute the inverse frequencies
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim))
    return inv_freq, attention_factor

def calc_rope_weight(config: PretrainedConfig, device=None):
    # BC: "rope_type" was originally "type"
    if hasattr(config, "rope_scaling") and isinstance(config.rope_scaling, dict):
        rope_type = config.rope_scaling.get("rope_type", config.rope_scaling.get("type"))
    else:
        rope_type = "default"
    max_seq_len_cached = config.max_position_embeddings
    original_max_seq_len = config.max_position_embeddings

    if rope_type in ROPE_INIT_FUNCTIONS:
        rope_init_fn = ROPE_INIT_FUNCTIONS[rope_type]
    elif rope_type == "default":
        rope_init_fn = _compute_default_rope_parameters

    inv_freq, attention_scaling = rope_init_fn(config, device)
    original_inv_freq = inv_freq

    position_ids = torch.arange(max_seq_len_cached, device=device, dtype=inv_freq.dtype)
    position_ids = position_ids[None, :]

    inv_freq_expanded = inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
    position_ids_expanded = position_ids[:, None, :].float()

    freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
    emb = torch.cat((freqs, freqs), dim=-1)[0]
    return emb.cos() * attention_scaling, emb.sin() * attention_scaling


class BailingMoeV2MLP(nn.Module):
    def __init__(
            self,
            config: PretrainedConfig,
            intermediate_size: int,
            quant_config: Optional[QuantizationConfig] = None,
            prefix: str = "",
            tp_size: int = 1,
        ):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = intermediate_size
        self.tp_size=tp_size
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
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        if self.tp_size > 1:
            gate_args = self.gate_proj.get_slice_args()
            up_args = self.up_proj.get_slice_args()
            down_args = self.down_proj.get_slice_args()

            gate_proj = [self.gate_proj(x, **args) for args in gate_args]
            up_proj = [self.up_proj(x, **args) for args in up_args]
            intermediate = [self.act_fn(g) * u for g, u in zip(gate_proj, up_proj)]
            down_proj = [self.down_proj(inter, **args) for inter, args in zip(intermediate, down_args)]
            return torch.ops.rpu.reduce_sum_op(down_proj, self.tp_size)
        else:
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class BailingMoeV2Gate(nn.Module):
    def __init__(
            self,
            config: PretrainedConfig,

        ):
        super().__init__()
        self.config = config
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_experts

        self.n_group = config.n_group
        self.topk_group = config.topk_group

        # topk selection algorithm
        self.gating_dim = config.hidden_size
        self.weight = nn.Parameter(torch.empty((self.num_experts, self.gating_dim)))
        self.routed_scaling_factor = config.routed_scaling_factor

        self.expert_bias = nn.Parameter(
            torch.zeros((self.num_experts,), dtype=torch.float32),
            requires_grad=False,
        )

    def forward(self, hidden_states):
        # compute gating score
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        router_logits = F.linear(hidden_states, self.weight)
        return router_logits


class BailingMoeV2SparseMoeBlock(nn.Module):
    def __init__(
            self,
            config: PretrainedConfig,
            quant_config: Optional[QuantizationConfig] = None,
            prefix: str = "",
            tp_size: int = 1
        ):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_experts = config.num_experts
        self.num_experts_per_tok = config.num_experts_per_tok
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.top_k = config.num_experts_per_tok
        self.scaling_factor = config.routed_scaling_factor
        self.tp_size = tp_size
        self.quant_config = quant_config
        self.prefix = prefix

        self._setup_experts()
        self.gate = BailingMoeV2Gate(config)
        if config.num_shared_experts is not None:
            self.shared_experts = BailingMoeV2MLP(
                config=config,
                intermediate_size=config.moe_intermediate_size * config.num_shared_experts,
                quant_config=quant_config,
                prefix=add_prefix("shared_experts", prefix),
                tp_size=tp_size,
            )
        else:
            self.shared_experts = None

        self.packed_up = None
        self.packed_gate = None
        self.packed_down = None
        self.w_slice = config.moe_intermediate_size // tp_size

    def _setup_experts(self):
        self.experts = nn.ModuleList(
            [
                BailingMoeV2MLP(
                    config=self.config,
                    intermediate_size=self.config.moe_intermediate_size,
                    quant_config=self.quant_config,
                    prefix=add_prefix(f"experts.{i}", self.prefix),
                    tp_size=self.tp_size
                    )
                for i in range(self.config.num_experts)
            ]
        )


    def _init_packed_expert_weights(self, free_original_experts: bool = True):
        if self.packed_gate is not None and self.packed_up is not None and self.packed_down is not None:
            return

        if not hasattr(self, "experts") or self.experts is None:
            return

        gate_weights = []
        up_weights = []
        down_weights = []

        for expert in self.experts:
            gate_weights.append(expert.gate_proj.weight.detach())
            up_weights.append(expert.up_proj.weight.detach())
            down_weights.append(expert.down_proj.weight.detach())

        self.packed_gate = nn.Parameter(torch.stack(gate_weights, dim=0).contiguous(), requires_grad=False)
        self.packed_up = nn.Parameter(torch.stack(up_weights, dim=0).contiguous(), requires_grad=False)
        self.packed_down = nn.Parameter(torch.stack(down_weights, dim=0).contiguous(), requires_grad=False)

        del gate_weights
        del up_weights
        del down_weights

        if free_original_experts:
            del self.experts
            self.experts = None

    def forward(self, hidden_states):
        identity = hidden_states
        orig_shape = hidden_states.shape
        batch_size, seq_len, hidden_size = hidden_states.shape
        hidden_states_3d = hidden_states.view(batch_size, seq_len, hidden_size)
        router_logits = self.gate(hidden_states_3d)
        router_scores = torch.sigmoid(router_logits)
        router_scores = router_scores.view(batch_size, seq_len, self.num_experts)

        topk_weights, topk_indices = torch.ops.rpu.gate_topk_op(
            router_scores,
            self.gate.expert_bias,
            self.n_group,
            self.topk_group,
            self.top_k,
            self.scaling_factor,
        )

        if self.tp_size > 1:
            packed_up = torch.ops.rpu.split_op(self.packed_up, self.w_slice, dim=1)
            packed_gate = torch.ops.rpu.split_op(self.packed_gate, self.w_slice, dim=1)
            packed_down = torch.ops.rpu.split_op(self.packed_down, self.w_slice, dim=2)

            routed_parts = []
            for i in range(self.tp_size):
                expert_out = torch.ops.rpu.expert_mlp_op(
                    hidden_states_3d,
                    topk_indices,
                    packed_up[i],
                    packed_gate[i],
                    packed_down[i],
                    self.num_experts,
                    self.top_k,
                )
                routed = torch.ops.rpu.combine_expert_op(
                    expert_out,
                    topk_weights,
                    self.top_k,
                )
                routed_parts.append(routed.view(*orig_shape))

            routed_output = torch.ops.rpu.reduce_sum_op(routed_parts, self.tp_size)

            if self.shared_experts is not None:
                shared_output = self.shared_experts(identity)
                routed_output = routed_output + shared_output
        else:
            expert_out = torch.ops.rpu.expert_mlp_op(
                hidden_states_3d,
                topk_indices,
                self.packed_up,
                self.packed_gate,
                self.packed_down,
                self.num_experts,
                self.top_k,
            )

            routed_output = torch.ops.rpu.combine_expert_op(
                expert_out,
                topk_weights,
                self.top_k,
            )
            routed_output = routed_output.view(*orig_shape)
            if self.shared_experts is not None:
                shared_output = self.shared_experts(identity)
                routed_output = routed_output + shared_output
        return routed_output


class BailingMoeV2Attention(nn.Module):

    def __init__(
            self,
            config: PretrainedConfig,
            layer_idx: Optional[int] = 0,
            quant_config: Optional[QuantizationConfig] = None,
            prefix: str = "",
            tp_size: int = 1,
            num_kv_head_replicas: int = 1,
            ):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        if layer_idx is None:
            logger.warning_once(
                f"Instantiating {self.__class__.__name__} without passing `layer_idx` is not recommended and will "
                "to errors during the forward call, if caching is used. Please make sure to provide a `layer_idx` "
                "when creating this class."
            )

        self.attention_dropout = config.attention_dropout
        self.hidden_size = config.hidden_size
        self.tp_size = tp_size
        self.num_kv_head_replicas = num_kv_head_replicas
        self.total_num_heads = config.num_attention_heads
        self.total_num_key_value_heads = config.num_key_value_heads
        self.head_dim = config.head_dim or self.hidden_size // self.total_num_heads
        self.partial_rotary_factor = getattr(config, "partial_rotary_factor", 1.0)
        rotary_dim = getattr(config, "rotary_dim", self.head_dim)
        if self.partial_rotary_factor < 1.0:
            self.rotary_dim = int(rotary_dim * self.partial_rotary_factor)

        # Local (per-rank) head counts
        self.num_heads = self.total_num_heads // tp_size
        self.total_q_dim = self.total_num_heads * self.head_dim
        self.total_kv_dim = self.total_num_key_value_heads * self.head_dim

        if self.total_num_key_value_heads >= tp_size:
            assert self.total_num_key_value_heads % tp_size == 0, (
                f"num_key_value_heads {self.total_num_key_value_heads} must be divisible by tp_size {tp_size}"
            )
            self.num_key_value_heads = self.total_num_key_value_heads // tp_size
            self.kv_pretraining_tp = tp_size
        else:
            # kv_heads < tp_size: split KV projection into total_kv parts,
            # each rank gets 1 KV head via modulo assignment (rank i uses head i % total_kv)
            assert tp_size % self.total_num_key_value_heads == 0, (
                f"tp_size {tp_size} must be divisible by num_key_value_heads {self.total_num_key_value_heads}"
            )
            self.num_key_value_heads = 1
            self.kv_pretraining_tp = self.total_num_key_value_heads

        self.num_key_value_groups = self.total_num_heads // self.total_num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        self.rope_theta = config.rope_theta
        self.is_causal = True

        # 显式切片大小（同 Qwen3.5 风格）
        self.q_slicing = self.total_q_dim // self.tp_size
        self.kv_slicing = self.total_kv_dim // self.kv_pretraining_tp
        self.o_slicing = self.total_q_dim // self.tp_size

        # Separate Q, K, V projections (replaces fused QKV)
        # Q: column-parallel, split heads across TP ranks
        self.q_proj = TxLinear(
            self.hidden_size, self.total_q_dim,
            bias=config.use_qkv_bias, quant_config=quant_config,
            pretraining_tp=tp_size, tp_dim=0,
            prefix=add_prefix("q_proj", prefix),
        )
        # K: either split across ranks (kv_heads >= tp) or split into total_kv parts (kv_heads < tp)
        self.k_proj = TxLinear(
            self.hidden_size, self.total_kv_dim,
            bias=config.use_qkv_bias, quant_config=quant_config,
            pretraining_tp=self.kv_pretraining_tp, tp_dim=0,
            prefix=add_prefix("k_proj", prefix),
        )
        # V: same as K
        self.v_proj = TxLinear(
            self.hidden_size, self.total_kv_dim,
            bias=config.use_qkv_bias, quant_config=quant_config,
            pretraining_tp=self.kv_pretraining_tp, tp_dim=0,
            prefix=add_prefix("v_proj", prefix),
        )

        if self.config.use_qk_norm:
            self.query_layernorm = BailingMoeV2RMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.key_layernorm = BailingMoeV2RMSNorm(self.head_dim, eps=config.rms_norm_eps)

        # Dense uses TOTAL input dim; tp_dim=1 splits input across TP ranks
        self.dense = TxLinear(
            self.total_q_dim,
            self.hidden_size,
            bias=config.use_bias,
            quant_config=quant_config,
            pretraining_tp=tp_size,
            tp_dim=1,
            prefix=add_prefix("dense", prefix),
        )


    def forward(
        self,
        hidden_states: torch.Tensor,
        output_attentions: bool = False,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # necessary, but kept here for BC
        block_tables: Optional[torch.Tensor] = None,
        seq_lens: Optional[torch.Tensor] = None,
        q_lens: Optional[torch.Tensor] = None,
        cache_loc: Optional[torch.Tensor] = None,
        k_buffer: Optional[List[List[torch.Tensor]]] = None,
        v_buffer: Optional[List[List[torch.Tensor]]] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:

        if self.tp_size > 1:
            q_args = self.q_proj.get_slice_args(slice_size=self.q_slicing)
            k_args = self.k_proj.get_slice_args(slice_size=self.kv_slicing)
            v_args = self.v_proj.get_slice_args(slice_size=self.kv_slicing)
            dense_args = self.dense.get_slice_args(slice_size=self.o_slicing)

            attn_parts = []
            for i in range(self.tp_size):
                # Q: split per TP rank
                q = self.q_proj(hidden_states, **q_args[i])
                q = torch.ops.rpu.transpose_head_op(q, self.head_dim)

                # K/V: assign via modulo when kv_heads < tp_size
                kv_idx = i if self.kv_pretraining_tp == self.tp_size else (i % self.total_num_key_value_heads)
                k = self.k_proj(hidden_states, **k_args[kv_idx])
                k = torch.ops.rpu.transpose_head_op(k, self.head_dim)
                v = self.v_proj(hidden_states, **v_args[kv_idx])
                v = torch.ops.rpu.transpose_head_op(v, self.head_dim)

                if self.config.use_qk_norm:
                    q = self.query_layernorm(q)
                    k = self.key_layernorm(k)
                cos, sin = position_embeddings
                q = torch.cat([torch.ops.rpu.apply_rotary_pos_op(q[..., :self.rotary_dim],
                    cos, sin), q[..., self.rotary_dim:]], dim=-1)
                k = torch.cat([torch.ops.rpu.apply_rotary_pos_op(k[..., :self.rotary_dim],
                    cos, sin), k[..., self.rotary_dim:]], dim=-1)

                torch.ops.rpu.set_paged_kv_op(k_buffer[self.layer_idx][i], k, cache_loc, q_lens)
                torch.ops.rpu.set_paged_kv_op(v_buffer[self.layer_idx][i], v, cache_loc, q_lens)

                attn_output = torch.ops.rpu.paged_attention_op(
                    q,
                    k_buffer[self.layer_idx][i],
                    v_buffer[self.layer_idx][i],
                    block_tables,
                    seq_lens,
                    q_lens,
                    1.0 / math.sqrt(self.head_dim),
                )

                attn_parts.append(self.dense(attn_output, **dense_args[i]))

            attn_output = torch.ops.rpu.reduce_sum_op(attn_parts, self.tp_size)
        else:
            q = self.q_proj(hidden_states)
            q = torch.ops.rpu.transpose_head_op(q, self.head_dim)
            k = self.k_proj(hidden_states)
            k = torch.ops.rpu.transpose_head_op(k, self.head_dim)
            v = self.v_proj(hidden_states)
            v = torch.ops.rpu.transpose_head_op(v, self.head_dim)

            if self.config.use_qk_norm:
                q = self.query_layernorm(q)
                k = self.key_layernorm(k)
            cos, sin = position_embeddings
            q = torch.cat([torch.ops.rpu.apply_rotary_pos_op(q[..., :self.rotary_dim],
                cos, sin), q[..., self.rotary_dim:]], dim=-1)
            k = torch.cat([torch.ops.rpu.apply_rotary_pos_op(k[..., :self.rotary_dim],
                cos, sin), k[..., self.rotary_dim:]], dim=-1)

            torch.ops.rpu.set_paged_kv_op(k_buffer[self.layer_idx][0], k, cache_loc, q_lens)
            torch.ops.rpu.set_paged_kv_op(v_buffer[self.layer_idx][0], v, cache_loc, q_lens)

            attn_output = torch.ops.rpu.paged_attention_op(
                q,
                k_buffer[self.layer_idx][0],
                v_buffer[self.layer_idx][0],
                block_tables,
                seq_lens,
                q_lens,
                1.0 / math.sqrt(self.head_dim),
            )

            attn_output = self.dense(attn_output)

        return attn_output


class BailingMoeV2DecoderLayer(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        layer_idx: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        tp_size: int = 1,
        num_kv_head_replicas: int = 1,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.tp_size = tp_size
        self.attention = BailingMoeV2Attention(
            config=config,
            layer_idx=layer_idx,
            quant_config=quant_config,
            prefix=add_prefix("attention", prefix),
            tp_size=tp_size,
            num_kv_head_replicas=num_kv_head_replicas,
            )

        self.mlp = (
            BailingMoeV2SparseMoeBlock(
                config=config,
                quant_config=quant_config,
                prefix=add_prefix("mlp", prefix),
                tp_size=tp_size,
                )
            if (config.num_experts is not None and layer_idx >= config.first_k_dense_replace)
            else BailingMoeV2MLP(
                config=config,
                quant_config=quant_config,
                intermediate_size=config.intermediate_size,
                prefix=add_prefix("mlp", prefix),
                tp_size=tp_size,
                )
        )
        self.input_layernorm = BailingMoeV2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = BailingMoeV2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)


    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        block_tables: Optional[torch.Tensor] = None,
        seq_lens: Optional[torch.Tensor] = None,
        q_lens: Optional[torch.Tensor] = None,
        cache_loc: Optional[torch.Tensor] = None,
        k_buffer: Optional[List[List[torch.Tensor]]] = None,
        v_buffer: Optional[List[List[torch.Tensor]]] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # necessary, but kept here for BC
        **kwargs,
    ):
        # Self Attention
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        hidden_states = self.attention(
            hidden_states=hidden_states,
            position_ids=position_ids,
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
        return hidden_states, residual

class BailingMoeV2Model(nn.Module):
    def __init__(
            self,
            config: PretrainedConfig,
            quant_config: Optional[QuantizationConfig] = None,
            prefix: str = "",
            tp_size: int = 1,
            num_kv_head_replicas: int = 1,
    ) -> None:
        super().__init__()
        self.config = config
        self.prefix = prefix
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.hidden_size = config.hidden_size
        self.num_hidden_layers = config.num_hidden_layers
        self.start_layer = 0
        self.end_layer = config.num_hidden_layers
        self.gradient_checkpointing = False
        self.tp_size = tp_size
        self.num_kv_head_replicas = num_kv_head_replicas
        self.num_kv_head_original = config.num_key_value_heads // max(num_kv_head_replicas, 1)

        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)

        # self.layers = nn.ModuleList( [
        #         BailingMoeV2DecoderLayer(
        #             config,
        #             layer_idx,
        #             quant_config=quant_config,
        #             prefix=add_prefix(f"layers.{layer_idx}", prefix),
        #             tp_size=tp_size,
        #         )
        #         for layer_idx in range(config.num_hidden_layers)
        #     ]
        # )
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: BailingMoeV2DecoderLayer(
                config=config,
                layer_idx=extract_layer_index(prefix),
                quant_config=quant_config,
                prefix=prefix,
                tp_size=tp_size,
                num_kv_head_replicas=num_kv_head_replicas,
            ),
            prefix=add_prefix("layers", prefix),
        )
        self.norm = BailingMoeV2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = BailingMoeV2RotaryEmbedding(
            config=config,
        )



    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.word_embeddings(input_ids)

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        position_ids: Optional[torch.LongTensor] = None,
        block_tables: Optional[torch.Tensor] = None,
        seq_lens: Optional[torch.Tensor] = None,
        q_lens: Optional[torch.Tensor] = None,
        cache_loc: Optional[torch.Tensor] = None,
        k_buffer: Optional[List[List[torch.Tensor]]] = None,
        v_buffer: Optional[List[List[torch.Tensor]]] = None,
        **kwargs,
    ):
        hidden_states = self.embed_input_ids(input_ids)
        residual = None
        batch_size, seq_length, _ = hidden_states.shape
        cos, sin = self.rotary_emb.forward()
        cos = torch.ops.rpu.gather_cache_op(cos, position_ids, 0,)
        sin = torch.ops.rpu.gather_cache_op(sin, position_ids, 0,)
        position_embeddings = (cos, sin)
        for layer_idx in range(self.start_layer, self.end_layer):
            decoder_layer = self.layers[layer_idx]
            hidden_states, residual = decoder_layer(
                hidden_states,
                residual=residual,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
                block_tables=block_tables,
                seq_lens=seq_lens,
                q_lens=q_lens,
                cache_loc=cache_loc,
                k_buffer=k_buffer,
                v_buffer=v_buffer,
            )

        if residual is None:
            hidden_states = self.norm(hidden_states)
        else:
            hidden_states, _ = self.norm(hidden_states, residual)

        return hidden_states


    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]],
                    params_dict: dict = None) -> Set[str]:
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

        head_dim = (self.config.head_dim or
                    self.config.hidden_size // self.config.num_attention_heads)
        q_dim = self.config.num_attention_heads * head_dim
        # Use original (un-replicated) kv head count for fused QKV split
        k_dim = self.num_kv_head_original * head_dim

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
            # Handle fused query_key_value → split into q_proj, k_proj, v_proj
            if 'query_key_value' in name:
                q_name = name.replace('query_key_value', 'q_proj')
                k_name = name.replace('query_key_value', 'k_proj')
                v_name = name.replace('query_key_value', 'v_proj')

                q_part = loaded_weight[:q_dim]
                k_part = loaded_weight[q_dim:q_dim + k_dim]
                v_part = loaded_weight[q_dim + k_dim:]

                # Apply KV repetition when kv_heads < tp_size
                if self.num_kv_head_replicas > 1:
                    k_part = k_part.view(
                        self.num_kv_head_original, -1, self.hidden_size
                    ).repeat(1, self.num_kv_head_replicas, 1).reshape(-1, self.hidden_size)
                    v_part = v_part.view(
                        self.num_kv_head_original, -1, self.hidden_size
                    ).repeat(1, self.num_kv_head_replicas, 1).reshape(-1, self.hidden_size)

                for pname, part in [(q_name, q_part), (k_name, k_part), (v_name, v_part)]:
                    param = params_dict[pname]
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, part)
                    loaded_params.add(pname)
                continue

            # Handle KV weight repetition when kv_heads < tp_size
            # (for individual k_proj/v_proj from checkpoint, not fused)
            if self.num_kv_head_replicas > 1 and ("k_proj" in name or "v_proj" in name):
                if "weight" in name:
                    loaded_weight = loaded_weight.view(
                        self.num_kv_head_original, -1, self.hidden_size
                    ).repeat(1, self.num_kv_head_replicas, 1).reshape(-1, self.hidden_size)
                elif "bias" in name:
                    loaded_weight = loaded_weight.view(
                        self.num_kv_head_original, -1
                    ).repeat(1, self.num_kv_head_replicas).reshape(-1)

            param = params_dict[name]
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            weight_loader(param, loaded_weight)
            loaded_params.add(name)

        return loaded_params

class BailingMoeV2Graph(nn.Module):
    def __init__(
            self,
            config: PretrainedConfig,
            model_path: str,
            quant_config: Optional[QuantizationConfig] = None,
            prefix: str = "",
            load_weights: bool = True,
            num_layers: Optional[int] = None,
            tp_size: int = 1,
    ) -> None:
        super().__init__()

        self.config = config
        self.model_path = model_path
        self.prefix = prefix
        self.vocab_size = config.vocab_size
        self.tp_size = tp_size

        if num_layers is not None:
            self.config.num_hidden_layers = num_layers

        if getattr(config, "quantization_config", {}):
            hf_quant_config = getattr(config, "quantization_config")
            if hf_quant_config.get("quant_method") == "txquant":
                quant_config = TXQuantConfig.from_config(hf_quant_config)

        # Handle KV head replication when num_key_value_heads < tp_size
        if config.num_key_value_heads >= self.tp_size:
            assert config.num_key_value_heads % self.tp_size == 0, (
                f"num_key_value_heads {config.num_key_value_heads} must be divisible by tp_size {self.tp_size}"
            )
            self.num_kv_head_replicas = 1
        else:
            assert self.tp_size % config.num_key_value_heads == 0, (
                f"tp_size {self.tp_size} must be divisible by num_key_value_heads {config.num_key_value_heads}"
            )
            self.num_kv_head_replicas = self.tp_size // config.num_key_value_heads
            config.num_key_value_heads = self.tp_size

        self.model = BailingMoeV2Model(
            config,
            quant_config=quant_config,
            prefix=add_prefix("model", prefix),
            tp_size=self.tp_size,
            num_kv_head_replicas=self.num_kv_head_replicas,
        )

        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        if load_weights:
            self.weight_loader = WeightLoader(
                self.config,
                self.model_path,
                self.model.start_layer,
                self.model.end_layer)
            self.load_weights_and_postprocess()

    def load_weights_and_postprocess(self):
        params_dict = dict(self.named_parameters(remove_duplicate=False))

        weights_iterator = self.weight_loader.get_weights_iterator()

        self.model.load_weights(weights_iterator, params_dict)

        for _, module in self.named_modules():
            if isinstance(module, BailingMoeV2SparseMoeBlock):
                module._init_packed_expert_weights()

    @dump_output
    def forward(
            self,
            input_ids: torch.Tensor,
            position_ids: torch.Tensor,
            block_tables: torch.Tensor, # [batch_num, block_num]
            seq_lens: torch.Tensor, # [batch_num, 1]
            q_lens: torch.Tensor,  # [batch_num, 1]
            cache_loc: torch.Tensor, # [1, cum_q_lens]
            k_buffer: list,
            v_buffer: list,
            last_index: torch.Tensor = None,
        ) -> Tuple[torch.Tensor, torch.Tensor, List[List[torch.Tensor]], List[List[torch.Tensor]]]:

            hidden_states = self.model(
                input_ids=input_ids,
                position_ids=position_ids,
                block_tables=block_tables,
                seq_lens=seq_lens,
                q_lens=q_lens,
                cache_loc=cache_loc,
                k_buffer=k_buffer,
                v_buffer=v_buffer,
            )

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


class BailingMoeV2ForCausalLM(nn.Module):
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(
            self,
            config: PretrainedConfig,
            model_path: str = None,
            device: str = "cuda" if torch.cuda.is_available() else "cpu",
            tp_size: int = 1,
            load_weights: bool =True,
            num_layers: int = None,
            **kwargs: Any,
    ):
        super().__init__()
        self.config = config
        self.device = torch.device(device)
        self.tp_size = getattr(config, "pretraining_tp", tp_size)
        self.need_malloc_kv = True
        self.head_dim = getattr(
            config,
            "head_dim",
            config.hidden_size // config.num_attention_heads,
        )

        self.num_layers = (
            num_layers
            if num_layers is not None
            else config.num_hidden_layers
        )
        self.num_key_value_heads = config.num_key_value_heads
        # Ensure model weights and KV buffers use the correct dtype (e.g. bf16)
        # matching the export graph, regardless of caller's default dtype.
        torch.set_default_dtype(get_model_dtype(config))
        self.model = BailingMoeV2Graph(
            config=config,
            model_path=model_path,
            load_weights=load_weights,
            num_layers=self.num_layers,
            tp_size=self.tp_size,
            **kwargs,
        ).to(self.device)

        self.model.eval()

    def _build_block_tables(
        self,
        batch_size: int,
        seq_lens: torch.Tensor,
        block_size: int,
        num_blocks: int,
        device,
    ) -> torch.Tensor:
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

            if n > num_blocks:
                raise ValueError(
                    f"seq_len={int(seq_lens[b].item())} requires {n} blocks "
                    f"but max_num_blocks={num_blocks}"
                )

            block_tables[b, :n] = torch.arange(
                1, n + 1,
                dtype=torch.int64,
                device=device
            )

        return block_tables

    def _alloc_kv_buffers(
        self,
        num_blocks: int,
        block_size: int,
        dtype: torch.dtype = torch.bfloat16,
    ):
        total_num_kv_heads = self.config.num_key_value_heads
        assert total_num_kv_heads >= self.tp_size, "num_key_value_heads must be >= tp_size after config adjustment"
        assert total_num_kv_heads % self.tp_size == 0, "num_key_value_heads must be divisible by tp_size"
        num_kv_heads = total_num_kv_heads // self.tp_size

        k_buffer: List[List[torch.Tensor]] = []
        v_buffer: List[List[torch.Tensor]] = []

        for _ in range(self.num_layers):
            k_layer: List[torch.Tensor] = []
            v_layer: List[torch.Tensor] = []

            for _ in range(self.tp_size):
                k_layer.append(
                    torch.zeros(
                        num_blocks + 1,
                        num_kv_heads,
                        block_size,
                        self.head_dim,
                        dtype=dtype,
                        device=self.device,
                    )
                )

                v_layer.append(
                    torch.zeros(
                        num_blocks + 1,
                        num_kv_heads,
                        block_size,
                        self.head_dim,
                        dtype=dtype,
                        device=self.device,
                    )
                )
            k_buffer.append(k_layer)
            v_buffer.append(v_layer)
        return k_buffer, v_buffer


    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 10,
        position_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:

        input_ids = input_ids.to(self.device)
        batch_size, seq_len = input_ids.shape
        assert batch_size == 1, "BailingMoeV2ForCausalLM.generate currently only supports batch_size=1"
        model_dtype = self.model.model.word_embeddings.weight.dtype
        block_size = 512
        max_total_len = seq_len + max_new_tokens
        min_num_blocks = (max_total_len + block_size - 1) // block_size + 1

        num_blocks = max(32, int(min_num_blocks))

        if self.need_malloc_kv:
            self.k_buffer, self.v_buffer = self._alloc_kv_buffers(
                num_blocks=num_blocks,
                block_size=block_size,
                dtype=model_dtype,
            )
            self.need_malloc_kv = False
        seq_lens_1d = torch.tensor(
            [max_total_len],
            dtype=torch.int64,
            device=self.device,
        )
        block_tables = self._build_block_tables(
            batch_size=batch_size,
            seq_lens=seq_lens_1d,
            block_size=block_size,
            num_blocks=num_blocks,
            device=self.device,
        )

        current_ids = input_ids.clone()
        for i in range(max_new_tokens):
            is_prefill = i == 0

            if is_prefill:
                curr_input_ids = current_ids
                q_len = curr_input_ids.shape[1]
                total_seq_len = q_len
                if position_ids is not None:
                    pos_ids = position_ids.to(self.device)
                else:
                    pos_ids = torch.arange(
                        q_len,
                        dtype=torch.long,
                        device=self.device,
                    ).unsqueeze(1)

                cache_loc = torch.arange(
                    q_len,
                    dtype=torch.long,
                    device=self.device,
                ).unsqueeze(0) + block_size

                model_input_ids = curr_input_ids.view(1, -1)

            else:
                curr_input_ids = current_ids[:, -1:]
                q_len = 1
                total_seq_len = current_ids.shape[1]
                if position_ids is not None:
                    last_pos = position_ids[:, -1:].to(self.device) + i
                    pos_ids = last_pos.view(1, 1)
                else:
                    pos_ids = torch.tensor(
                        [[total_seq_len - 1]],
                        dtype=torch.long,
                        device=self.device,
                    )
                cache_loc = torch.tensor(
                    [[total_seq_len - 1]],
                    dtype=torch.long,
                    device=self.device,
                ) + block_size
                model_input_ids = curr_input_ids.view(1, -1)
            seq_lens = torch.tensor(
                [[total_seq_len]],
                dtype=torch.int64,
                device=self.device,
            )

            q_lens = torch.tensor(
                [[q_len]],
                dtype=torch.int64,
                device=self.device,
            )

            last_index = torch.tensor(
                [q_len - 1],
                dtype=torch.long,
                device=self.device,
            )


            logits, token_id, self.k_buffer, self.v_buffer = self.model(
                input_ids=model_input_ids,
                position_ids=pos_ids,
                block_tables=block_tables,
                seq_lens=seq_lens,
                q_lens=q_lens,
                cache_loc=cache_loc,
                k_buffer=self.k_buffer,
                v_buffer=self.v_buffer,
                last_index=last_index,
            )
            token_id = token_id.view(batch_size, 1).to(current_ids.dtype)
            current_ids = torch.cat([current_ids, token_id], dim=1)
        return current_ids

