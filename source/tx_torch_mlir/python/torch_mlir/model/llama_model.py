# Modifications Copyright (c) 2026 TsingMicro  Technologies Co., Ltd. 
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Adapted from
# https://github.com/huggingface/transformers/blob/v4.28.0/src/transformers/models/llama/modeling_llama.py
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
"""Inference-only LLaMA model compatible with HuggingFace weights."""
from collections.abc import Iterable
from itertools import islice
from typing import Any, Optional, Union
import math
import os
import logging

import torch
from torch import nn
from transformers import LlamaConfig
from torch_mlir.common.base_config import QuantizationConfig

import torch.nn.functional as F
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
from torch_mlir.common.utils import extract_layer_index, get_layer_id, add_prefix, make_layers, default_weight_loader, WeightLoader
from typing import Optional, Union, Tuple, List, Set, Generator, Dict, Any
from transformers.integrations import use_kernel_forward_from_hub
from torch_mlir.model.tx8_quant import TXQuantConfig, TxLinear
from transformers.activations import ACT2FN

from torch_mlir.model.qwen2_model import (TxRMSNorm, TxQwenMLP, 
                                          TxQwenRotaryEmbedding, 
                                          calc_rope_weight)

logger = logging.getLogger(__name__)

class TxLlamaMLP(TxQwenMLP):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: Optional[QuantizationConfig] = None,
        bias: bool = False,
        prefix: str = "",
        reduce_results: bool = True,
        disable_tp: bool = False,
        tp_size: int = 1,
    ) -> None:
        super().__init__(hidden_size=hidden_size, intermediate_size=intermediate_size, 
                         hidden_act=hidden_act, quant_config=quant_config, 
                         prefix=prefix, tp_size=tp_size)
        self.gate_proj = TxLinear(
            self.hidden_size, self.intermediate_size, bias=bias, quant_config=quant_config,
            pretraining_tp=self.tp_size, tp_dim=0, prefix=add_prefix("gate_proj", prefix)
        )
        self.up_proj = TxLinear(
            self.hidden_size, self.intermediate_size, bias=bias, quant_config=quant_config,
            pretraining_tp=self.tp_size, tp_dim=0, prefix=add_prefix("up_proj", prefix)
        )
        self.down_proj = TxLinear(
            self.intermediate_size, self.hidden_size, bias=bias, quant_config=quant_config,
            pretraining_tp=self.tp_size, tp_dim=1, prefix=add_prefix("down_proj", prefix)
        )


class TxLlamaRotaryEmbedding(TxQwenRotaryEmbedding):
    def __init__(self, config: LlamaConfig, device=None):
        super().__init__(config=config, device=device)
        

class TxLlamaAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        layer_id: int = 0,
        rope_theta: float = 1000000,
        rope_scaling: Optional[Dict[str, Any]] = None,
        head_dim: Optional[int] = None,
        max_position_embeddings: int = 32768,
        quant_config: Optional[QuantizationConfig] = None,
        rms_norm_eps: float = None,
        attention_bias: bool = False,
        prefix: str = "",
        tp_size: int = 1,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.layer_id = layer_id
        self.tp_size = tp_size
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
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
        self.head_dim = head_dim or hidden_size // self.total_num_heads
        self.scaling = 1 / math.sqrt(self.head_dim)
        self.rope_theta = rope_theta
        self.max_position_embeddings = max_position_embeddings

        self.q_proj = TxLinear(
            self.hidden_size, num_heads * self.head_dim, bias=attention_bias, quant_config=quant_config,
            pretraining_tp=self.tp_size, tp_dim=0, prefix=add_prefix("q_proj", prefix)
        )
        self.k_proj = TxLinear(
            self.hidden_size, num_kv_heads * self.head_dim, bias=attention_bias, quant_config=quant_config,
            pretraining_tp=self.tp_size, tp_dim=0, prefix=add_prefix("k_proj", prefix)
        )
        self.v_proj = TxLinear(
            self.hidden_size, num_kv_heads * self.head_dim, bias=attention_bias, quant_config=quant_config,
            pretraining_tp=self.tp_size, tp_dim=0, prefix=add_prefix("v_proj", prefix)
        )
        self.o_proj = TxLinear(
            num_heads * self.head_dim, self.hidden_size, bias=attention_bias, quant_config=quant_config,
            pretraining_tp=self.tp_size, tp_dim=1, prefix=add_prefix("o_proj", prefix)
        )

        self.q_slicing = (self.total_num_heads * self.head_dim) // self.tp_size
        self.kv_slicing = (self.total_num_kv_heads * self.head_dim) // self.tp_size

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch. Tensor, torch.Tensor],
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

            q_states = [self.q_proj(hidden_states, **q_args[i])
                        for i in range(self.tp_size)]
            k_states = [self.k_proj(hidden_states, **k_args[i])
                        for i in range(self.tp_size)]
            v_states = [self.v_proj(hidden_states, **v_args[i])
                        for i in range(self.tp_size)]

            q_states = [torch.ops.rpu.transpose_head_op(q_states[i], self.head_dim)
                        for i in range(self.tp_size)]
            k_states = [torch.ops.rpu.transpose_head_op(k_states[i], self.head_dim)
                        for i in range(self.tp_size)]
            v_states = [torch.ops.rpu.transpose_head_op(v_states[i], self.head_dim)
                        for i in range(self.tp_size)]

            cos, sin = position_embeddings
            q_states = [torch.ops.rpu.apply_rotary_pos_op(q_states[i], cos, sin)
                        for i in range(self.tp_size)]
            k_states = [torch.ops.rpu.apply_rotary_pos_op(k_states[i], cos, sin)
                        for i in range(self.tp_size)]

            for tp_rank in range(self.tp_size):
                torch.ops.rpu.set_paged_kv_op(k_buffer[tp_rank][self.layer_id],
                                              k_states[tp_rank],
                                              cache_loc,
                                              q_lens)
                torch.ops.rpu.set_paged_kv_op(v_buffer[tp_rank][self.layer_id],
                                              v_states[tp_rank],
                                              cache_loc,
                                              q_lens)

            attn_output = [torch.ops.rpu.paged_attention_op(
                           q_states[i],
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
            q_states = self.q_proj(hidden_states)
            k_states = self.k_proj(hidden_states)
            v_states = self.v_proj(hidden_states)

            q_states = torch.ops.rpu.transpose_head_op(q_states, self.head_dim)
            k_states = torch.ops.rpu.transpose_head_op(k_states, self.head_dim)
            v_states = torch.ops.rpu.transpose_head_op(v_states, self.head_dim)

            cos, sin = position_embeddings
            #[1, head_num, seq_len, head_dim]
            q_states = torch.ops.rpu.apply_rotary_pos_op(q_states, cos, sin)
            #[1, kv_head_num, seq_len, head_dim]
            k_states = torch.ops.rpu.apply_rotary_pos_op(k_states, cos, sin)

            torch.ops.rpu.set_paged_kv_op(k_buffer[0][self.layer_id],
                                          k_states,
                                          cache_loc,
                                          q_lens)

            torch.ops.rpu.set_paged_kv_op(v_buffer[0][self.layer_id],
                                          v_states,
                                          cache_loc,
                                          q_lens)

            attn_output = torch.ops.rpu.paged_attention_op(q_states,
                                    k_buffer[0][self.layer_id],
                                    v_buffer[0][self.layer_id],
                                    block_tables,
                                    seq_lens,
                                    q_lens,
                                    self.scaling)

            output = self.o_proj(attn_output)
            return output

class LlamaDecoderLayer(nn.Module):

    def __init__(self,
                 config: LlamaConfig,
                 quant_config: Optional[QuantizationConfig] = None,
                 prefix: str = "") -> None:
        super().__init__()

        self.hidden_size = config.hidden_size
        rope_theta = getattr(config, "rope_theta", 10000)
        rope_scaling = getattr(config, "rope_scaling", None)
        if rope_scaling is not None and getattr(
                config, "original_max_position_embeddings", None):
            rope_scaling["original_max_position_embeddings"] = (
                config.original_max_position_embeddings)
        max_position_embeddings = getattr(config, "max_position_embeddings",
                                          8192)
        # Support abacusai/Smaug-72B-v0.1 with attention_bias
        # Support internlm/internlm-7b with bias
        attention_bias = getattr(config, "attention_bias", False) or getattr(
            config, "bias", False)
        bias_o_proj = attention_bias
        # support internlm/internlm3-8b with qkv_bias
        if hasattr(config, 'qkv_bias'):
            attention_bias = config.qkv_bias

        # By default, Llama uses causal attention as it is a decoder-only model.
        # You can override the HF config with `is_causal=False` to enable
        # bidirectional attention, which is used in some embedding models
        # (e.g. parasail-ai/GritLM-7B-vllm)

        self.layer_id = extract_layer_index(prefix)
        self.tp_size = getattr(config, "pretraining_tp", 1)
        head_dim = getattr(config, "head_dim", None)
        self.self_attn = TxLlamaAttention(
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            layer_id=self.layer_id,
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            head_dim=head_dim,
            max_position_embeddings=max_position_embeddings,
            quant_config=quant_config,
            rms_norm_eps=config.rms_norm_eps,
            attention_bias=config.attention_bias,
            prefix=add_prefix("self_attn", prefix),
            tp_size=self.tp_size,
        )
        self.mlp = TxLlamaMLP(
            hidden_size=self.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            bias=getattr(config, "mlp_bias", False),
            prefix=add_prefix("mlp", prefix),
            tp_size=self.tp_size,
        )
        self.input_layernorm = TxRMSNorm(config.hidden_size,
                                       eps=config.rms_norm_eps)
        self.post_attention_layernorm = TxRMSNorm(config.hidden_size,
                                                eps=config.rms_norm_eps)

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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Self Attention
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(
                hidden_states, residual)
        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            block_tables=block_tables,
            seq_lens=seq_lens,
            q_lens=q_lens,
            cache_loc=cache_loc,
            k_buffer=k_buffer,
            v_buffer=v_buffer,)

        # Fully Connected
        hidden_states, residual = self.post_attention_layernorm(
            hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class LlamaModel(nn.Module):

    def __init__(self,
                 *,
                 config: LlamaConfig,
                 quant_config: Optional[QuantizationConfig] = None,
                 prefix: str = "",
                 layer_type: type[nn.Module] = LlamaDecoderLayer,
                 num_kv_head_replicas: int = 1,):
        super().__init__()

        self.config = config
        self.quant_config = quant_config
        self.org_vocab_size = config.vocab_size
        self.padding_idx = config.pad_token_id
        self.num_kv_head_replicas = num_kv_head_replicas
        self.num_kv_head_original = config.num_key_value_heads // num_kv_head_replicas

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: layer_type(prefix=prefix, config=config, quant_config=quant_config),
            prefix=add_prefix("layers", prefix),
        )
        self.norm = TxRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        
        self.rotary_emb = TxLlamaRotaryEmbedding(config=config)


    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: Optional[torch.Tensor],
        positions: torch.Tensor,
        block_tables: torch.Tensor, # [batch_num, block_num]
        seq_lens: torch.Tensor,     # [batch_num, 1]
        q_lens: torch.Tensor,       # [batch_num, 1]
        cache_loc: torch.Tensor,    # [1, cum_q_lens]
        k_buffer: List[List[torch.Tensor]],
        v_buffer: List[List[torch.Tensor]]
    ) -> torch.Tensor:
        hidden_states = self.get_input_embeddings(input_ids)
        residual = None

        cos, sin = self.rotary_emb.forward()
        cos = torch.ops.rpu.gather_cache_op(cos, positions, 0)
        sin = torch.ops.rpu.gather_cache_op(sin, positions, 0)
        position_embeddings=(cos, sin)

        for idx, layer in enumerate(
                islice(self.layers, self.start_layer, self.end_layer)):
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

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]], 
                     params_dict: dict = None) -> set[str]:
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            # (".qkv_proj", ".q_proj", "q"),
            # (".qkv_proj", ".k_proj", "k"),
            # (".qkv_proj", ".v_proj", "v"),
            # (".gate_up_proj", ".gate_proj", 0),
            # (".gate_up_proj", ".up_proj", 1),
        ]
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

            if ("rotary_emb.cos_cached" in name
                    or "rotary_emb.sin_cached" in name):
                # Models trained using ColossalAI may include these tensors in
                # the checkpoint. Skip them.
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
            


                # if is_pp_missing_parameter(name, self):
                #     continue
            if name in params_dict.keys():
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader",
                                        default_weight_loader)
                weight_loader(param, loaded_weight)
                loaded_params.add(name)
            else:
                logger.warning(f"Parameter {name} not found in params_dict")
        return loaded_params

# only used for trace fx graph of llama3
class LlamaGraph(nn.Module):
    def __init__(
        self,
        config: LlamaConfig,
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

        self.model = LlamaModel(
            config=config, quant_config=quant_config, prefix=add_prefix("model", prefix),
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
            lm_head_proj = [F.linear(hidden_states, lm_head_slices[i]).squeeze(0) for i in range(self.tp_size)]
            logits = torch.ops.rpu.all_gather_op(lm_head_proj, 1)
        else:
            logits = self.lm_head(hidden_states).squeeze(0)
        pruned_states = torch.ops.rpu.gather_cache_op(logits, last_index, 0)
        token_id = torch.argmax(pruned_states, dim=1, keepdim=True)

        return logits, token_id, k_buffer, v_buffer