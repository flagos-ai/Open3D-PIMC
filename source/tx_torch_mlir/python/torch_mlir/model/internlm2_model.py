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
from functools import partial
from itertools import islice
from typing import Any, List, Optional, Tuple, Union
import logging

import torch
from torch import nn

import torch.nn.functional as F
from transformers import PretrainedConfig
from torch_mlir.common.base_config import QuantizationConfig
from torch_mlir.common.utils import (extract_layer_index, get_layer_id, 
                                     add_prefix, make_layers, 
                                     default_weight_loader, WeightLoader)
from torch_mlir.model.tx8_quant import TXQuantConfig, TxLinear
from .qwen2_model import (TxRMSNorm, TxQwenMLP, Qwen2Attention, 
                           TxQwenRotaryEmbedding, calc_rope_weight)
# from .configuration_internlm2 import InternLM2Config 

logger = logging.getLogger(__name__)

class TxInternLM2MLP(TxQwenMLP):
    pass

class TxInternLM2RotaryEmbedding(TxQwenRotaryEmbedding):
    def __init__(self, config: PretrainedConfig, device=None):
        super().__init__(config=config, device=device)

class TxInternLM2Attention(Qwen2Attention):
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
        super().__init__(hidden_size=hidden_size, 
                         num_heads=num_heads, 
                         num_kv_heads=num_kv_heads, 
                         layer_id=layer_id, 
                         quant_config=quant_config, 
                         prefix=prefix, 
                         tp_size=tp_size)
        self.q_proj = TxLinear(
            self.hidden_size, self.total_num_heads * self.head_dim, bias=False, quant_config=quant_config,
            pretraining_tp=self.tp_size, tp_dim=0, prefix=add_prefix("q_proj", prefix)
        )
        self.k_proj = TxLinear(
            self.hidden_size, self.total_num_kv_heads * self.head_dim, bias=False, quant_config=quant_config,
            pretraining_tp=self.tp_size, tp_dim=0, prefix=add_prefix("k_proj", prefix)
        )
        self.v_proj = TxLinear(
            self.hidden_size, self.total_num_kv_heads * self.head_dim, bias=False, quant_config=quant_config,
            pretraining_tp=self.tp_size, tp_dim=0, prefix=add_prefix("v_proj", prefix)
        )


class InternLMDecoderLayer(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.layer_id = extract_layer_index(prefix)
        self.tp_size = getattr(config, "pretraining_tp", 1)
        self.hidden_size = config.hidden_size
        rope_theta = getattr(config, "rope_theta", 10000)
        rope_scaling = getattr(config, "rope_scaling", None)
        max_position_embeddings = getattr(config, "max_position_embeddings",
                                          8192)
        
        self.attention = TxInternLM2Attention(
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            layer_id=self.layer_id,
            quant_config=quant_config,
            prefix=f"{prefix}.attention",
            tp_size=self.tp_size,
        )

        self.feed_forward = TxInternLM2MLP(
            hidden_size=self.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            prefix=f"{prefix}.feed_forward"
        )
        self.attention_norm = TxRMSNorm(config.hidden_size,
                                      eps=config.rms_norm_eps)
        self.ffn_norm = TxRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Self Attention
        if residual is None:
            residual = hidden_states
            hidden_states = self.attention_norm(hidden_states)
        else:
            hidden_states, residual = self.attention_norm(
                hidden_states, residual)
        
        hidden_states = self.attention(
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
        hidden_states, residual = self.ffn_norm(hidden_states, residual)
        hidden_states = self.feed_forward(hidden_states)
        return hidden_states, residual


class InternLM2Model(nn.Module):

    def __init__(
            self,
            config: PretrainedConfig,
            quant_config: Optional[QuantizationConfig] = None,
            prefix: str = "",
            layer_type: type[InternLMDecoderLayer] = InternLMDecoderLayer,
            num_kv_head_replicas: int = 1):
        super().__init__()

        self.config = config
        self.quant_config = quant_config

        self.config = config
        self.vocab_size = config.vocab_size
        self.padding_idx = config.pad_token_id
        
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: layer_type(
                config=self.config, quant_config=self.quant_config, prefix=prefix),
            prefix=f"{prefix}.layers")
        self.norm = TxRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = TxInternLM2RotaryEmbedding(config=config)


    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.tok_embeddings(input_ids)

    def forward(
        self,
        input_ids: Optional[torch.Tensor],
        positions: torch.Tensor,
        block_tables: torch.Tensor, # [batch_num, block_num]
        seq_lens: torch.Tensor,     # [batch_num, 1]
        q_lens: torch.Tensor,       # [batch_num, 1]
        cache_loc: torch.Tensor,    # [1, cum_q_lens]
        k_buffer: List[List[torch.Tensor]],
        v_buffer: List[List[torch.Tensor]],
    ) -> torch.Tensor:
        
        hidden_states = self.get_input_embeddings(input_ids)
        residual = None

        cos, sin = self.rotary_emb.forward()
        cos = torch.ops.rpu.gather_cache_op(cos, positions, 0)
        sin = torch.ops.rpu.gather_cache_op(sin, positions, 0)
        position_embeddings=(cos, sin)
        
        for layer in islice(self.layers, self.start_layer, self.end_layer):
            hidden_states, residual = layer(
                hidden_states=hidden_states,
                residual=residual,
                position_embeddings=position_embeddings,
                block_tables=block_tables,
                seq_lens=seq_lens,
                q_lens=q_lens,
                cache_loc=cache_loc,
                k_buffer=k_buffer,
                v_buffer=v_buffer,)
        

        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states
    
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]],
                    params_dict: dict = None) -> set[str]:
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("gate_up_proj", "w1", 0),
            ("gate_up_proj", "w3", 1),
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

        head_dim = self.config.hidden_size // self.config.num_attention_heads
        num_attention_heads = self.config.num_attention_heads
        kv_heads = self.config.num_key_value_heads
        tx_paramas_mapping = [
            # (weight_name, {txmodel_name, (offset, size)})
            ("w1", {"gate_proj" : (0,-1)}),
            ("w2", {"down_proj" : (0,-1)}),
            ("w3", {"up_proj" : (0,-1)}),
            ("wo", {"o_proj" : (0,-1)}),
            ("wqkv", {"q_proj" : (0, num_attention_heads // kv_heads), 
                "k_proj" : (num_attention_heads // kv_heads, 1), 
                "v_proj":(num_attention_heads // kv_heads + 1, 1)})
        ]
        # print(f"=====param params_dict keys={params_dict.keys()}", flush=True)

        for name, loaded_weight in weights:
            # print(f"=======loading weight: {name}, weight shape: {loaded_weight.shape}", flush=True)
            for (weight_name, param_mappings) in tx_paramas_mapping:
                if weight_name not in name:
                    continue
                for param_name, (offset, size) in param_mappings.items():
                    name_temp = name.replace(weight_name, param_name)
                    if name_temp in params_dict.keys():
                        param = params_dict[name_temp]
                        weight_loader = getattr(param, "weight_loader",
                                                default_weight_loader)
                        if size == -1: 
                            weight_loader(param, loaded_weight[offset:, ...])
                        else:
                            loaded_weight_tmp = loaded_weight.reshape(kv_heads, -1, head_dim, self.config.hidden_size)[:, offset:offset+size, ...]
                            weight_loader(param, loaded_weight_tmp.reshape(-1, self.config.hidden_size))
                        loaded_params.add(name_temp)  
                    else:
                        logger.warning(f"Parameter {name} not found in params_dict")
                break
            else:
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue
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
class InternLM2Graph(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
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

        self.model = InternLM2Model(
            config=config, quant_config=quant_config, prefix=add_prefix("model", prefix),
            num_kv_head_replicas=self.num_kv_head_replicas
        )

        self.output = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if self.config.tie_word_embeddings:
            self.output.weight = self.model.tok_embeddings.weight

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
        pruned_states = torch.ops.rpu.gather_cache_op(hidden_states, last_index, 1)
        if self.tp_size > 1:
            slice = self.vocab_size // self.tp_size
            lm_head_slices = torch.ops.rpu.split_op(self.output.weight, slice, dim=0)
            lm_head_proj = [F.linear(pruned_states, lm_head_slices[i]).squeeze(0) for i in range(self.tp_size)]
            logits = torch.ops.rpu.all_gather_op(lm_head_proj, 1)
        else:
            logits = self.output(pruned_states).squeeze(0)
        token_id = torch.argmax(logits, dim=1, keepdim=True)

        return logits, token_id, k_buffer, v_buffer
    