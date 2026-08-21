# Modifications Copyright (c) 2026 TsingMicro  Technologies Co., Ltd. 
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Adapted from
# https://github.com/huggingface/transformers/blob/v4.28.0/src/transformers/models/qwen2/modeling_qwen2.py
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
"""Inference-only Qwen2 model compatible with HuggingFace weights."""
from collections.abc import Iterable
from itertools import islice
from typing import Optional, Union, Tuple, List, Set

import logging
import torch
import torch.nn.functional as F
from torch import nn

from transformers import Qwen2Config, PretrainedConfig
from transformers.activations import ACT2FN
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
from transformers.integrations import use_kernel_forward_from_hub
from transformers.modeling_layers import GradientCheckpointingLayer

from torch_mlir.common.utils import (extract_layer_index, get_layer_id, 
                                     add_prefix, make_layers, 
                                     default_weight_loader, WeightLoader)
from torch_mlir.common.base_config import QuantizationConfig
from torch_mlir.model.tx8_quant import TXQuantConfig, TxLinear
import torch_mlir.layer.tx_ops
import math

logger = logging.getLogger(__name__)

@use_kernel_forward_from_hub("RMSNorm")
class TxRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps: float = 1e-6) -> None:
        """
        TxRMSNorm is equivalent to T5LayerNorm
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

class TxQwenMLP(nn.Module):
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

            gate_proj = [self.gate_proj(x, **gate_args[i]) for i in range(self.tp_size)]
            up_proj = [self.up_proj(x, **up_args[i]) for i in range(self.tp_size)]
            intermediate_states = [self.act_fn(gate_proj[i]) * up_proj[i] for i in range(self.tp_size)]
            down_proj = [self.down_proj(intermediate_states[i], **down_args[i]) for i in range(self.tp_size)]
            down_proj = torch.ops.rpu.reduce_sum_op(down_proj, self.tp_size)
            return down_proj
        else:
            down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
            return down_proj

class TxQwenRotaryEmbedding(nn.Module):
    def __init__(self, config: Qwen2Config, device=None):
        super().__init__()
        head_dim = config.hidden_size // config.num_attention_heads
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings
        self.cos = nn.Parameter(torch.ones([self.original_max_seq_len, head_dim]))
        self.sin = nn.Parameter(torch.ones([self.original_max_seq_len, head_dim]))

    def forward(self):
        return self.cos, self.sin

class TxMRopeSectionOp(nn.Module):
    def __init__(self, mrope_section):
        super().__init__()
        self.mrope_section = mrope_section

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        output = torch.ops.rpu.mrope_section_op(input_tensor, self.mrope_section)
        return output

def calc_rope_weight(config: PretrainedConfig, device=None):
    # BC: "rope_type" was originally "type"
    if hasattr(config, "rope_scaling") and isinstance(config.rope_scaling, dict):
        rope_type = config.rope_scaling.get("rope_type", config.rope_scaling.get("type"))
    else:
        rope_type = "default"
    max_seq_len_cached = config.max_position_embeddings
    original_max_seq_len = config.max_position_embeddings

    rope_init_fn = ROPE_INIT_FUNCTIONS[rope_type]

    inv_freq, attention_scaling = rope_init_fn(config, device)
    original_inv_freq = inv_freq

    position_ids = torch.arange(max_seq_len_cached, device=device, dtype=inv_freq.dtype)
    position_ids = position_ids[None, :]

    inv_freq_expanded = inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
    position_ids_expanded = position_ids[:, None, :].float()

    freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
    emb = torch.cat((freqs, freqs), dim=-1)[0]
    return emb.cos() * attention_scaling, emb.sin() * attention_scaling

class Qwen2Attention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        layer_id: int = 0,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        tp_size: int = 1,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.layer_id = layer_id
        self.tp_size = tp_size
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        if self.total_num_kv_heads >= tp_size:
            # Number of KV heads is greater than TP size, so we partition
            # the KV heads across multiple tensor parallel GPUs.
            assert self.total_num_kv_heads % tp_size == 0
        else:
            # Number of KV heads is less than TP size, so we replicate
            # the KV heads across multiple tensor parallel GPUs.
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5

        self.q_proj = TxLinear(
            self.hidden_size, self.total_num_heads * self.head_dim, bias=True, quant_config=quant_config,
            pretraining_tp=self.tp_size, tp_dim=0, prefix=add_prefix("q_proj", prefix)
        )
        self.k_proj = TxLinear(
            self.hidden_size, self.total_num_kv_heads * self.head_dim, bias=True, quant_config=quant_config,
            pretraining_tp=self.tp_size, tp_dim=0, prefix=add_prefix("k_proj", prefix)
        )
        self.v_proj = TxLinear(
            self.hidden_size, self.total_num_kv_heads * self.head_dim, bias=True, quant_config=quant_config,
            pretraining_tp=self.tp_size, tp_dim=0, prefix=add_prefix("v_proj", prefix)
        )
        self.o_proj = TxLinear(
            self.total_num_heads * self.head_dim, self.hidden_size, bias=False, quant_config=quant_config,
            pretraining_tp=self.tp_size, tp_dim=1, prefix=add_prefix("o_proj", prefix)
        )

        self.q_slicing = (self.total_num_heads * self.head_dim) // self.tp_size
        self.kv_slicing = (self.total_num_kv_heads * self.head_dim) // self.tp_size

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        q_lens: torch.Tensor,
        cache_loc: torch.Tensor,
        k_buffer: List[List[torch.Tensor]],
        v_buffer: List[List[torch.Tensor]],
    ) -> torch.Tensor:
        if self.tp_size > 1:
            q_args = self.q_proj.get_slice_args(slice_size=self.q_slicing)
            k_args = self.k_proj.get_slice_args(slice_size=self.kv_slicing)
            v_args = self.v_proj.get_slice_args(slice_size=self.kv_slicing)

            q = [self.q_proj(hidden_states, **q_args[i])
                        for i in range(self.tp_size)]
            k = [self.k_proj(hidden_states, **k_args[i])
                        for i in range(self.tp_size)]
            v = [self.v_proj(hidden_states, **v_args[i])
                        for i in range(self.tp_size)]

            q = [torch.ops.rpu.transpose_head_op(q[i], self.head_dim)
                        for i in range(self.tp_size)]
            k = [torch.ops.rpu.transpose_head_op(k[i], self.head_dim)
                        for i in range(self.tp_size)]
            v = [torch.ops.rpu.transpose_head_op(v[i], self.head_dim)
                        for i in range(self.tp_size)]

            cos, sin = position_embeddings
            q = [torch.ops.rpu.apply_rotary_pos_op(q[i], cos, sin)
                        for i in range(self.tp_size)]
            k = [torch.ops.rpu.apply_rotary_pos_op(k[i], cos, sin)
                        for i in range(self.tp_size)]

            for tp_rank in range(self.tp_size):
                torch.ops.rpu.set_paged_kv_op(k_buffer[tp_rank][self.layer_id],
                                              k[tp_rank],
                                              cache_loc,
                                              q_lens)
                torch.ops.rpu.set_paged_kv_op(v_buffer[tp_rank][self.layer_id],
                                              v[tp_rank],
                                              cache_loc,
                                              q_lens)

            attn_output = [torch.ops.rpu.paged_attention_op(
                           q[i],
                           k_buffer[i][self.layer_id],
                           v_buffer[i][self.layer_id],
                           block_tables,
                           seq_lens,
                           q_lens,
                           self.scaling) for i in range(self.tp_size)]

            o_args = self.o_proj.get_slice_args(slice_size=self.q_slicing)

            attn_output = [self.o_proj(attn_output[i], **o_args[i])
                           for i in range(self.tp_size)]

            output = torch.ops.rpu.reduce_sum_op(attn_output, self.tp_size)
            return output
        else:
            q = self.q_proj(hidden_states)
            k = self.k_proj(hidden_states)
            v = self.v_proj(hidden_states)

            q = torch.ops.rpu.transpose_head_op(q, self.head_dim)
            k = torch.ops.rpu.transpose_head_op(k, self.head_dim)
            v = torch.ops.rpu.transpose_head_op(v, self.head_dim)

            cos, sin = position_embeddings
            q = torch.ops.rpu.apply_rotary_pos_op(q, cos, sin)
            k = torch.ops.rpu.apply_rotary_pos_op(k, cos, sin)

            torch.ops.rpu.set_paged_kv_op(k_buffer[0][self.layer_id],
                                        k,
                                        cache_loc,
                                        q_lens)

            torch.ops.rpu.set_paged_kv_op(v_buffer[0][self.layer_id],
                                        v,
                                        cache_loc,
                                        q_lens)

            attn_output = torch.ops.rpu.paged_attention_op(q,
                                        k_buffer[0][self.layer_id],
                                        v_buffer[0][self.layer_id],
                                        block_tables,
                                        seq_lens,
                                        q_lens,
                                        self.scaling)

            output = self.o_proj(attn_output)
            return output

class Qwen2DecoderLayer(nn.Module):
    def __init__(
        self,
        config: Qwen2Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.layer_id = extract_layer_index(prefix)
        self.tp_size = getattr(config, "pretraining_tp", 1)
        self.hidden_size = config.hidden_size

        # By default, Qwen2 uses causal attention as it is a decoder-only model.
        # You can override the HF config with `is_causal=False` to enable
        # bidirectional attention, which is used in some embedding models
        # (e.g. Alibaba-NLP/gte-Qwen2-7B-instruct)

        self.self_attn = Qwen2Attention(
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            layer_id=self.layer_id,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
            tp_size=self.tp_size,
        )
        self.mlp = TxQwenMLP(
            hidden_size=self.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
            tp_size=self.tp_size,
        )
        self.input_layernorm = TxRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = TxRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        position_embeddings: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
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
            position_embeddings=position_embeddings,
            hidden_states=hidden_states,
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

class Qwen2Model(nn.Module):
    def __init__(
        self,
        config: Qwen2Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        decoder_layer_type: type[nn.Module] = Qwen2DecoderLayer,
        num_kv_head_replicas: int = 1,
    ):
        super().__init__()
        self.config = config
        self.quant_config = quant_config
        self.vocab_size = config.vocab_size
        self.padding_idx = config.pad_token_id
        self.num_kv_head_replicas = num_kv_head_replicas
        self.num_kv_head_original = config.num_key_value_heads // num_kv_head_replicas
        self.hidden_size = config.hidden_size
        self.rope_scaling = config.rope_scaling
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)

        # Use the provided decoder layer type or default to Qwen2DecoderLayer
        decoder_layer_type = decoder_layer_type or Qwen2DecoderLayer
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: decoder_layer_type(
                config=config,
                quant_config=quant_config,
                prefix=prefix
            ),
            prefix=f"{prefix}.layers",
        )

        self.norm = TxRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = TxQwenRotaryEmbedding(config=config)
        mrope_section = self.rope_scaling["mrope_section"] * 2
        self.mrope_section = TxMRopeSectionOp(mrope_section)
        self.head_dim = config.hidden_size // config.num_attention_heads
        
    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_embd: torch.Tensor,   # [1, sum_q_lens, hidden_size]
        positions: torch.Tensor,    # [3, sum_q_lens]
        block_tables: torch.Tensor, # [batch_num, block_num]
        seq_lens: torch.Tensor,     # [batch_num, 1]
        q_lens: torch.Tensor,       # [batch_num, 1]
        cache_loc: torch.Tensor,    # [1, sum_q_lens]
        k_buffer: List[List[torch.Tensor]],
        v_buffer: List[List[torch.Tensor]],
    ) -> torch.Tensor:
        # hidden_states = self.embed_input_ids(input_ids)
        hidden_states = input_embd
        residual = None

        cos, sin = self.rotary_emb.forward()
        positions_flat = positions.flatten()  
        cos = torch.ops.rpu.gather_cache_op(cos, positions_flat, 0).reshape(3, -1, self.head_dim)
        sin = torch.ops.rpu.gather_cache_op(sin, positions_flat, 0).reshape(3, -1, self.head_dim)
        cos = self.mrope_section(cos)
        sin = self.mrope_section(sin)
        position_embeddings=(cos, sin)

        for idx, layer in enumerate(
                islice(self.layers, self.start_layer, self.end_layer)):

            hidden_states, residual = layer(
                position_embeddings=position_embeddings,
                hidden_states=hidden_states,
                residual=residual,
                block_tables=block_tables,
                seq_lens=seq_lens,
                q_lens=q_lens,
                cache_loc=cache_loc,
                k_buffer=k_buffer,
                v_buffer=v_buffer,
            )

        hidden_states, _ = self.norm(hidden_states, residual)
        # hidden_states = hidden_states.squeeze(0)
        return hidden_states

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]],
                     params_dict: dict = None) -> Set[str]:
        if params_dict is None:
            params_dict = dict(self.named_parameters(remove_duplicate=False))
        loaded_params: set[str] = set()

        cos, sin = calc_rope_weight(config=self.config)
        if "model.rotary_emb.cos" in params_dict.keys():
            default_weight_loader(params_dict["model.rotary_emb.cos"], cos)
            loaded_params.add("model.rotary_emb.cos")
        elif "rotary_emb.cos" in params_dict.keys():
            default_weight_loader(params_dict["rotary_emb.cos"], cos)
            loaded_params.add("rotary_emb.cos")

        if "model.rotary_emb.sin" in params_dict.keys():
            default_weight_loader(params_dict["model.rotary_emb.sin"], sin)
            loaded_params.add("model.rotary_emb.sin")
        elif "rotary_emb.sin" in params_dict.keys():
            default_weight_loader(params_dict["rotary_emb.sin"], sin)
            loaded_params.add("rotary_emb.sin")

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

            if ((self.num_kv_head_replicas > 1) and ("k_proj" in name or "v_proj" in name)):
                if ("weight" in name):
                    split_weight = loaded_weight.view(self.num_kv_head_original, -1, self.hidden_size)
                    loaded_weight = split_weight.repeat(1, self.num_kv_head_replicas, 1).reshape(-1, self.hidden_size)
                elif ("bias" in name):
                    split_weight = loaded_weight.view(self.num_kv_head_original, -1)
                    loaded_weight = split_weight.repeat(1, self.num_kv_head_replicas).reshape(-1)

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

            if name in params_dict.keys():
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader",
                                        default_weight_loader)
                weight_loader(param, loaded_weight)
                loaded_params.add(name)
            else:
                pass
                # logger.warning(f"Parameter {name} not found in params_dict")

        return loaded_params

# only used for trace fx graph of qwen2
class Qwen2_5_TextModel_Graph(nn.Module):
    def __init__(
        self,
        config,
        model_path: str,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()

        self.config = config
        self.model_path = model_path

        if getattr(config, "quantization_config", {}):
            hf_quant_config = getattr(config, "quantization_config")
            if hf_quant_config.get("quant_method") == "txquant":
                quant_config = TXQuantConfig.from_config(hf_quant_config)

        self.vocab_size = config.vocab_size
        self.tp_size = getattr(config, "pretraining_tp", 1)
        if config.num_key_value_heads >= self.tp_size:
            # Number of KV heads is greater than TP size, so we partition
            # the KV heads across multiple tensor parallel GPUs.
            assert config.num_key_value_heads % self.tp_size == 0
            self.num_kv_head_replicas = 1
        else:
            # Number of KV heads is less than TP size, so we replicate
            # the KV heads across multiple tensor parallel GPUs.
            assert self.tp_size % config.num_key_value_heads == 0
            self.num_kv_head_replicas = self.tp_size // config.num_key_value_heads
            config.num_key_value_heads = self.tp_size

        self.model = Qwen2Model(
            config, quant_config=quant_config, 
            prefix=add_prefix("model", prefix),
            num_kv_head_replicas=self.num_kv_head_replicas
        )
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        self.weight_loader = WeightLoader(self.config, self.model_path,
                                          self.model.start_layer, self.model.end_layer)
        self.load_weights_and_postprocess()

    def load_weights_and_postprocess(self):
        params_dict = dict(self.named_parameters())
        weights_iterator = self.weight_loader.get_weights_iterator()
        self.model.load_weights(weights_iterator, params_dict)
        for _, module in self.named_modules():
            quant_method = getattr(module, "quant_method", None)
            if quant_method is not None:
                quant_method.process_weights_after_loading(module)

    def forward(
        self,
        input_embd: torch.Tensor,
        positions: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        q_lens: torch.Tensor,
        cache_loc: torch.Tensor,
        k_buffer: List[List[torch.Tensor]],
        v_buffer: List[List[torch.Tensor]],
        last_index: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, 
               List[List[torch.Tensor]], 
               List[List[torch.Tensor]]]:

        hidden_states = self.model(
            input_embd,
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
        pruned_states = torch.ops.rpu.gather_cache_op(hidden_states, last_index, 1)
        if self.tp_size > 1:
            slice = self.vocab_size // self.tp_size
            lm_head_slices = torch.ops.rpu.split_op(self.lm_head.weight, slice, dim=0)
            lm_head_proj = [F.linear(pruned_states, lm_head_slices[i]).squeeze(0)
                            for i in range(self.tp_size)]
            logits = torch.ops.rpu.all_gather_op(lm_head_proj, 1)
        else:
            logits = self.lm_head(pruned_states).squeeze(0)
        token_id = torch.argmax(logits, dim=1, keepdim=True)

        return logits, token_id, k_buffer, v_buffer

class Qwen2_5_Embedding_Graph(nn.Module):
    def __init__(self,         
        config,
        model_path: str,
        prefix: str = "",):
        super().__init__()
        self.config = config
        self.model_path = model_path
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.weight_loader = WeightLoader(self.config, self.model_path, 
                                          0, 1)
        weights_iterator = self.weight_loader.get_weights_iterator()
        self._load_embedding(weights_iterator)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def _load_embedding(self, weights_iter):
        target_key = "embed_tokens" 
        for name, weight in weights_iter:
            if target_key in name:
                assert weight.shape == (self.config.vocab_size, self.config.hidden_size)
                self.embed_tokens.weight.data.copy_(weight)
                return
        raise RuntimeError(
                f"Cannot match any embed_tokens weights"
        )
    
class Qwen2_5_ViT_Graph(nn.Module):
    def __init__(
        self,
        config,
        model_path: str,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()

        self.visual = Qwen2_5_VisionTransformer(
            config.vision_config,
            norm_eps=getattr(config, "rms_norm_eps", 1e-6),
            quant_config=quant_config,
            prefix=add_prefix("visual", prefix),
        )
        self.weight_loader = WeightLoader(config, model_path, 
                                    self.visual.start_depth, self.visual.end_depth)
        self.load_weights_and_postprocess()

    def load_weights_and_postprocess(self):
        params_dict = dict(self.named_parameters())
        weights_iterator = self.weight_loader.get_weights_iterator()
        self.visual.load_weights(weights_iterator, params_dict)
        for _, module in self.named_modules():
            quant_method = getattr(module, "quant_method", None)
            if quant_method is not None:
                quant_method.process_weights_after_loading(module)

    def forward(
        self,
        hidden_states: torch.Tensor,
        grid_thw: torch.Tensor,
        rotary_pos_emb: torch.Tensor,
        **kwargs
    ) -> torch.Tensor:
        image_embeds = self.visual(
            hidden_states,
            grid_thw,
            rotary_pos_emb
        )
        return image_embeds

class Qwen2_5_VisionTransformer(nn.Module):
    def __init__(
        self,
        config,
        norm_eps: float = 1e-6,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_size = config.patch_size
        self.fullatt_block_indexes = config.fullatt_block_indexes
        self.window_size = config.window_size
        self.spatial_merge_unit = self.spatial_merge_size * self.spatial_merge_size

        self.patch_embed = Qwen2_5_VisionPatchEmbed(
            patch_size=config.patch_size,
            temporal_patch_size=config.temporal_patch_size,
            in_channels=config.in_channels,
            embed_dim=config.hidden_size,
        )
        head_dim = config.hidden_size // config.num_heads
        self.rotary_pos_emb = Qwen2_5_VisionRotaryEmbedding(head_dim // 2)

        self.blocks = nn.ModuleList([Qwen2_5_VLVisionBlock(config) for _ in range(config.depth)])
        self.merger = Qwen2_5_VLPatchMerger(
            config,
            dim=config.out_hidden_size,
            context_dim=config.hidden_size,
            spatial_merge_size=config.spatial_merge_size,
        )
        self.gradient_checkpointing = False
        ### window_index -> 1080*1920
        self.window_index_size = 1 * (math.ceil(float(1080)/self.patch_size) // self.spatial_merge_size) * (math.ceil(float(1920)/self.patch_size) // self.spatial_merge_size)
        self.start_depth = 0
        self.end_depth = config.depth

    def rot_pos_emb(self, grid_thw):
        pos_ids = []
        for t, h, w in grid_thw:
            hpos_ids = torch.arange(h).unsqueeze(1).expand(-1, w)
            hpos_ids = hpos_ids.reshape(
                h // self.spatial_merge_size,
                self.spatial_merge_size,
                w // self.spatial_merge_size,
                self.spatial_merge_size,
            )
            hpos_ids = hpos_ids.permute(0, 2, 1, 3)
            hpos_ids = hpos_ids.flatten()

            wpos_ids = torch.arange(w).unsqueeze(0).expand(h, -1)
            wpos_ids = wpos_ids.reshape(
                h // self.spatial_merge_size,
                self.spatial_merge_size,
                w // self.spatial_merge_size,
                self.spatial_merge_size,
            )
            wpos_ids = wpos_ids.permute(0, 2, 1, 3)
            wpos_ids = wpos_ids.flatten()
            pos_ids.append(torch.stack([hpos_ids, wpos_ids], dim=-1).repeat(t, 1))
        pos_ids = torch.cat(pos_ids, dim=0)
        max_grid_size = grid_thw[:, 1:].max()
        rotary_pos_emb_full = self.rotary_pos_emb(max_grid_size)
        rotary_pos_emb = rotary_pos_emb_full[pos_ids].flatten(1)
        return rotary_pos_emb
    
    def forward(
            self, 
            hidden_states: torch.Tensor, 
            grid_thw: torch.Tensor, 
            rotary_pos_emb: torch.Tensor, 
            **kwargs
        ) -> torch.Tensor:
        """
        Args:
            hidden_states (`torch.Tensor` of shape `(seq_len, hidden_size)`):
                The final hidden states of the model.
            grid_thw (`torch.Tensor` of shape `(num_images_or_videos, 3)`):
                The temporal, height and width of feature shape of each image in LLM.

        Returns:
            `torch.Tensor`: hidden_states.
        """
        hidden_states = self.patch_embed(hidden_states)
        #rotary_pos_emb = self.rot_pos_emb(grid_thw)
        vit_merger_window_size = self.window_size // self.spatial_merge_size // self.patch_size
        seq_len, hidden_dim = hidden_states.size()
        window_index, attention_mask, full_window_mask = torch.ops.rpu.get_window_index_and_mask2D_op(
            grid_thw, vit_merger_window_size, self.spatial_merge_size, self.spatial_merge_unit, 
            hidden_states, seq_len, self.window_index_size)

        hidden_states = hidden_states.reshape(-1, self.spatial_merge_unit * hidden_dim)
        hidden_states = hidden_states[window_index, :]
        hidden_states = hidden_states.reshape(-1, hidden_dim)

        _, rope_dim = rotary_pos_emb.size()
        rotary_pos_emb = rotary_pos_emb.reshape(-1, self.spatial_merge_unit * rope_dim)
        rotary_pos_emb = rotary_pos_emb[window_index, :]
        rotary_pos_emb = rotary_pos_emb.reshape(-1, rope_dim)

        emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        position_embeddings = (emb.cos().unsqueeze(dim=1), emb.sin().unsqueeze(dim=1))

        for layer_num, blk in enumerate(self.blocks):
            if layer_num in self.fullatt_block_indexes:
                attention_mask_now = full_window_mask
            else:
                attention_mask_now = attention_mask

            hidden_states = blk(
                hidden_states,
                attention_mask_now,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        hidden_states = self.merger(hidden_states)

        reverse_indices = torch.argsort(window_index)
        hidden_states = hidden_states[reverse_indices, :]

        return hidden_states
    
    @property
    def dtype(self) -> torch.dtype:
        return self.patch_embed.proj.weight.dtype
    
    def load_weights(self, weights: Iterable[Tuple[str,torch.Tensor]],
                        params_dict: dict = None) -> Set[str]:
        if params_dict is None:
            params_dict = dict(self.named_parameters(remove_duplicate=False))
        loaded_params: set[str] = set()
        for name, loaded_weight in weights:
            if name in params_dict.keys():
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader",
                                        default_weight_loader)
                weight_loader(param, loaded_weight)
                loaded_params.add(name)
            else:
                pass
                # logger.warning(f"Parameter {name} not found in params_dict")
        return loaded_params

class Qwen2_5_VisionPatchEmbed(nn.Module):
    def __init__(
        self,
        patch_size: int = 14,
        temporal_patch_size: int = 2,
        in_channels: int = 3,
        embed_dim: int = 1152,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.in_channels = in_channels
        self.embed_dim = embed_dim

        kernel_size = [temporal_patch_size, patch_size, patch_size]
        self.proj = nn.Conv3d(in_channels, embed_dim, kernel_size=kernel_size, stride=kernel_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        target_dtype = self.proj.weight.dtype
        hidden_states = hidden_states.view(
            -1, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size
        )
        hidden_states = self.proj(hidden_states.to(dtype=target_dtype)).view(-1, self.embed_dim)
        return hidden_states
    
class Qwen2_5_VisionRotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor  # fix linting for `register_buffer`

    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seqlen: int) -> torch.Tensor:
        seq = torch.arange(seqlen, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(seq, self.inv_freq)
        return freqs
    
class Qwen2_5_VLVisionBlock(GradientCheckpointingLayer):
    def __init__(self, config, attn_implementation: str = "sdpa") -> None:
        super().__init__()
        self.norm1 = TxQwen2RMSNorm(config.hidden_size, eps=1e-6)
        self.norm2 = TxQwen2RMSNorm(config.hidden_size, eps=1e-6)
        self.attn = Qwen2_5_VLVisionAttention(config=config)
        self.mlp = Qwen2_5_VLMLP(config, bias=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states),
            attention_mask,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states

class TxQwen2RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps: float = 1e-6) -> None:
        """
        TxQwen2RMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return torch.ops.rpu.rms_norm_op(hidden_states, self.weight, self.variance_epsilon)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"

class Qwen2_5_VLVisionAttention(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.pretraining_tp = config.pretraining_tp
        self.dim = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = self.dim // self.num_heads
        self.num_key_value_groups = 1  # needed for eager attention
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=True)
        self.proj = nn.Linear(self.dim, self.dim)
        self.scaling = self.head_dim**-0.5
        self.config = config
        self.attention_dropout = 0.0
        self.is_causal = False
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]],
        **kwargs,
    ) -> torch.Tensor:
        if self.pretraining_tp > 1:
            slice =  (self.num_heads * 3 * self.head_dim) // self.pretraining_tp
            qkv_slices = torch.ops.rpu.split_op(self.qkv.weight, slice, dim=0)
            qkv_bias_slices = torch.ops.rpu.split_op(self.qkv.bias, slice, dim=0)

            seq_length = hidden_states.shape[0]
            qkv_states = [F.linear(hidden_states, qkv_slices[i], qkv_bias_slices[i]).reshape(seq_length, -1, 3, self.head_dim).permute(2, 0, 1, 3).unbind(0) for i in range(self.pretraining_tp)]

            cos, sin = position_embeddings

            query_states = [torch.ops.rpu.apply_rotary_pos_op(qkv_states[i][0], cos, sin) for i in range(self.pretraining_tp)]
            key_states = [torch.ops.rpu.apply_rotary_pos_op(qkv_states[i][1], cos, sin) for i in range(self.pretraining_tp)]
            
            query_states = [query_states[i].transpose(0, 1) for i in range(self.pretraining_tp)]
            key_states = [key_states[i].transpose(0, 1) for i in range(self.pretraining_tp)]
            value_states = [qkv_states[i][2].transpose(0, 1) for i in range(self.pretraining_tp)]

            attn_weights = [torch.matmul(query_states[i], key_states[i].transpose(1, 2)) * self.scaling for i in range(self.pretraining_tp)]
            attn_weights = [attn_weights[i] + attention_mask for i in range(self.pretraining_tp)]
            attn_weights = [nn.functional.softmax(attn_weights[i], dim=-1, dtype=query_states[i].dtype) for i in range(self.pretraining_tp)]
            attn_output = [torch.matmul(attn_weights[i], value_states[i]) for i in range(self.pretraining_tp)]
            attn_output = [attn_output[i].transpose(0, 1) for i in range(self.pretraining_tp)]
            attn_output = [attn_output[i].reshape(seq_length, -1) for i in range(self.pretraining_tp)]

            proj_slices = torch.ops.rpu.split_op(self.proj.weight, (self.num_heads * self.head_dim) // self.pretraining_tp, dim=1)

            attn_output = [F.linear(attn_output[i], proj_slices[i]) for i in range(self.pretraining_tp)]
            attn_output = torch.ops.rpu.reduce_sum_op(attn_output, self.pretraining_tp)

        else:
            seq_length = hidden_states.shape[0]
            query_states, key_states, value_states = (
                self.qkv(hidden_states).reshape(seq_length, self.num_heads, 3, -1).permute(2, 0, 1, 3).unbind(0)
            )
            cos, sin = position_embeddings
            query_states = torch.ops.rpu.apply_rotary_pos_op(query_states, cos, sin)
            key_states = torch.ops.rpu.apply_rotary_pos_op(key_states, cos, sin)

            query_states = query_states.transpose(0, 1)
            key_states = key_states.transpose(0, 1)
            value_states = value_states.transpose(0, 1)

            attn_weights = torch.matmul(query_states, key_states.transpose(1, 2)) * self.scaling
            attn_weights = attn_weights + attention_mask
            attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=query_states.dtype)
            attn_output = torch.matmul(attn_weights, value_states)
            attn_output = attn_output.transpose(0, 1)
            attn_output = attn_output.reshape(seq_length, -1)
            attn_output = self.proj(attn_output)
        return attn_output

class Qwen2_5_VLMLP(nn.Module):
    def __init__(self, config, bias: bool = False):
        super().__init__()
        self.pretraining_tp = config.pretraining_tp
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=bias)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=bias)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=bias)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_state):
        if self.pretraining_tp > 1:
            slice = self.intermediate_size // self.pretraining_tp
            gate_proj_slices = torch.ops.rpu.split_op(self.gate_proj.weight, slice, dim=0)
            gate_bias_slices = torch.ops.rpu.split_op(self.gate_proj.bias, slice, dim=0)
            up_proj_slices = torch.ops.rpu.split_op(self.up_proj.weight, slice, dim=0)
            up_bias_slices = torch.ops.rpu.split_op(self.up_proj.bias, slice, dim=0)
            down_proj_slices = torch.ops.rpu.split_op(self.down_proj.weight, slice, dim=1)

            gate_proj = [F.linear(hidden_state, gate_proj_slices[i], gate_bias_slices[i]) for i in range(self.pretraining_tp)]
            up_proj = [F.linear(hidden_state, up_proj_slices[i], up_bias_slices[i]) for i in range(self.pretraining_tp)]

            intermediate_states = [self.act_fn(gate_proj[i]) * up_proj[i] for i in range(self.pretraining_tp)]
            down_proj = [F.linear(intermediate_states[i], down_proj_slices[i], self.down_proj.bias) for i in range(self.pretraining_tp)]
            
            down_proj = torch.ops.rpu.reduce_sum_op(down_proj, self.pretraining_tp)
        else:
            down_proj = self.down_proj(self.act_fn(self.gate_proj(hidden_state)) * self.up_proj(hidden_state))
        return down_proj
    

class Qwen2_5_VLPatchMerger(nn.Module):
    def __init__(self, config, dim: int, context_dim: int, spatial_merge_size: int = 2) -> None:
        super().__init__()
        self.pretraining_tp = config.pretraining_tp
        self.hidden_size = context_dim * (spatial_merge_size**2)
        self.ln_q = TxQwen2RMSNorm(context_dim, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.GELU(),
            nn.Linear(self.hidden_size, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pretraining_tp > 1:
            x = self.ln_q(x).view(-1, self.hidden_size)
            slice = self.hidden_size // self.pretraining_tp
            up_proj_slices = torch.ops.rpu.split_op(self.mlp[0].weight, slice, dim=0)
            up_bias_slices = torch.ops.rpu.split_op(self.mlp[0].bias, slice, dim=0)
            down_proj_slices = torch.ops.rpu.split_op(self.mlp[2].weight, slice, dim=1)
            up_proj = [F.linear(x, up_proj_slices[i], bias = up_bias_slices[i]) for i in range(self.pretraining_tp)]
            intermediate_states = [nn.GELU()(up_proj[i]) for i in range(self.pretraining_tp)]
            down_proj = [F.linear(intermediate_states[i], down_proj_slices[i], bias = self.mlp[2].bias) for i in range(self.pretraining_tp)]
            
            down_proj = torch.ops.rpu.reduce_sum_op(down_proj, self.pretraining_tp)
        else:
            down_proj = self.mlp(self.ln_q(x).view(-1, self.hidden_size))
        return down_proj