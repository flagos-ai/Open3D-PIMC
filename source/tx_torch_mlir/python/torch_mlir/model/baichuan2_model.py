# Modifications Copyright (c) 2026 TsingMicro  Technologies Co., Ltd. 
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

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
"""Inference-only BaiChuan model compatible with HuggingFace weights."""
import math
from collections.abc import Iterable
from itertools import islice
from typing import Optional, Union, Tuple, List, Set
import torch.nn.functional as F

import os
import logging
import torch
from torch import nn

from transformers import PretrainedConfig
from transformers.activations import ACT2FN
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
from transformers.integrations import use_kernel_forward_from_hub

from torch_mlir.common.utils import extract_layer_index, get_layer_id, add_prefix, make_layers, default_weight_loader
from torch_mlir.common.base_config import QuantizationConfig
from torch_mlir.model.tx8_quant import TXQuantConfig, TxLinear
import torch_mlir.layer.tx_ops
from torch_mlir.common.dumper import dump_output

import numpy as np

@use_kernel_forward_from_hub("RMSNorm")
class TxBaiChuan2RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps: float = 1e-6) -> None:
        """
        TxBaiChuan2RMSNorm is equivalent to T5LayerNorm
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

class TxBaiChuan2RotaryEmbedding(nn.Module):
    def __init__(self, config: PretrainedConfig, device=None):
        super().__init__()
        head_dim = config.hidden_size // config.num_attention_heads
        max_position_embeddings = getattr(config, "max_position_embeddings", 8192)
        self.max_seq_len_cached = max_position_embeddings
        self.original_max_seq_len = max_position_embeddings
        self.cos = nn.Parameter(torch.ones([self.original_max_seq_len, head_dim]))
        self.sin = nn.Parameter(torch.ones([self.original_max_seq_len, head_dim]))

    def forward(self):
        return self.cos, self.sin

class TxBaiChuan2MLP(nn.Module):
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

class BaiChuan2Attention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        layer_id: int = 0,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        tp_size: int = 1,
        position_embedding: str = "",
        rope_theta: float = 10000,
        max_position_embeddings: int = 8192,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.layer_id = layer_id
        self.tp_size = tp_size
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.total_num_kv_heads = num_kv_heads
        self.position_embedding = position_embedding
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
        self.scaling = self.head_dim**-0.5
        self.rope_theta = rope_theta
        self.max_position_embeddings = max_position_embeddings
        assert self.position_embedding == "ALIBI"
        self.mask_mode = 1
        
        self.q_proj = TxLinear(
            self.hidden_size, num_heads * self.head_dim, bias=False, quant_config=quant_config,
            pretraining_tp=self.tp_size, tp_dim=0, prefix=add_prefix("q_proj", prefix)
        )
        self.k_proj = TxLinear(
            self.hidden_size, num_kv_heads * self.head_dim, bias=False, quant_config=quant_config,
            pretraining_tp=self.tp_size, tp_dim=0, prefix=add_prefix("k_proj", prefix)
        )
        self.v_proj = TxLinear(
            self.hidden_size, num_kv_heads * self.head_dim, bias=False, quant_config=quant_config,
            pretraining_tp=self.tp_size, tp_dim=0, prefix=add_prefix("v_proj", prefix)
        )
        self.o_proj = TxLinear(
            num_heads * self.head_dim, self.hidden_size, bias=False, quant_config=quant_config,
            pretraining_tp=self.tp_size, tp_dim=1, prefix=add_prefix("o_proj", prefix)
        )

        self.q_slicing = (self.total_num_heads * self.head_dim) // self.tp_size
        self.kv_slicing = (self.total_num_kv_heads * self.head_dim) // self.tp_size
    
    @dump_output
    def forward(
        self,
        hidden_states: torch.Tensor,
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

            for tp_rank in range(self.tp_size):
                torch.ops.rpu.set_paged_kv_op(k_buffer[tp_rank][self.layer_id],
                                              k[tp_rank],
                                              cache_loc,
                                              q_lens)
                torch.ops.rpu.set_paged_kv_op(v_buffer[tp_rank][self.layer_id],
                                              v[tp_rank],
                                              cache_loc,
                                              q_lens)
            attn_output = []
            for i in range(self.tp_size):
                mask_idx = self.mask_mode | (i << 8) | (self.tp_size << 16)
                output = torch.ops.rpu.paged_attention_op(
                           q[i],
                           k_buffer[i][self.layer_id],
                           v_buffer[i][self.layer_id],
                           block_tables,
                           seq_lens,
                           q_lens,
                           self.scaling,
                           mask_idx)
                attn_output.append(output)
                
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
                                        self.scaling,
                                        self.mask_mode | (self.tp_size << 16))

            output = self.o_proj(attn_output)
            return output

class BaiChuan2DecoderLayer(nn.Module):

    def __init__(self,
                 config: PretrainedConfig,
                 position_embedding: str = "",
                 quant_config: Optional[QuantizationConfig] = None,
                 prefix: str = ""):
        super().__init__()
        self.layer_id = extract_layer_index(prefix)
        self.tp_size = getattr(config, "pretraining_tp", 1)
        self.hidden_size = config.hidden_size
        rope_theta = getattr(config, "rope_theta", 10000)
        max_position_embeddings = getattr(config, "max_position_embeddings", 8192)
        self.self_attn = BaiChuan2Attention(
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=(config.num_key_value_heads if hasattr(config, 'num_key_value_heads') else config.num_attention_heads),
            layer_id=self.layer_id,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
            tp_size=self.tp_size,
            position_embedding=position_embedding,
            rope_theta=rope_theta,
            max_position_embeddings=max_position_embeddings,
        )
        self.mlp = TxBaiChuan2MLP(
            hidden_size=self.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
            tp_size=self.tp_size,
        )
        self.input_layernorm = TxBaiChuan2RMSNorm(config.hidden_size,
                                       eps=config.rms_norm_eps)
        self.post_attention_layernorm = TxBaiChuan2RMSNorm(config.hidden_size,
                                                eps=config.rms_norm_eps)
    def forward(
        self,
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

class BaiChuan2Model(nn.Module):

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        decoder_layer_type: type[nn.Module] = BaiChuan2DecoderLayer,
        position_embedding: str = "ALIBI",
    ) -> None:
        super().__init__()

        self.config = config
        self.quant_config = quant_config
        self.vocab_size = config.vocab_size
        self.padding_idx = config.pad_token_id

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)

        decoder_layer_type = decoder_layer_type or BaiChuan2DecoderLayer
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: decoder_layer_type(config=config,
                                                position_embedding=position_embedding,
                                                quant_config=quant_config,
                                                prefix=prefix),
            prefix=f"{prefix}.layers",
        )
        self.norm = TxBaiChuan2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
   
    @dump_output
    def forward(
        self,
        input_ids: torch.Tensor,    # [1, cum_q_lens]
        block_tables: torch.Tensor, # [batch_num, block_num]
        seq_lens: torch.Tensor,     # [batch_num, 1]
        q_lens: torch.Tensor,       # [batch_num, 1]
        cache_loc: torch.Tensor,    # [1, cum_q_lens]
        k_buffer: List[List[torch.Tensor]],
        v_buffer: List[List[torch.Tensor]],
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        residual = None

        for idx, layer in enumerate(
                islice(self.layers, self.start_layer, self.end_layer)):
            hidden_states, residual = layer(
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
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]], params_dict = None) -> set[str]:
        if params_dict is None:
            params_dict = dict(self.named_parameters(remove_duplicate=False))
        # print(f"{params_dict=}")
        loaded_params: set[str] = set()
   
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
            
            if "W_pack" in name:
                import re
                layer_match = re.search(r'layers\.(\d+)', name)
                if layer_match:
                    layer_idx = layer_match.group(1)
                    q_weight, k_weight, v_weight = loaded_weight.chunk(chunks=3, dim=0)
                    mprefix = ''
                    if name.startswith('model.'):
                        mprefix = 'model.'
                    q_name = f"{mprefix}layers.{layer_idx}.self_attn.q_proj.weight"
                    k_name = f"{mprefix}layers.{layer_idx}.self_attn.k_proj.weight"
                    v_name = f"{mprefix}layers.{layer_idx}.self_attn.v_proj.weight"

                    if q_name in params_dict.keys():
                        param = params_dict[q_name]
                        weight_loader = getattr(param, "weight_loader", default_weight_loader)
                        weight_loader(param, q_weight)
                        if name.startswith('model.'):
                            loaded_params.add(f"model.{q_name}")
                        else:
                            loaded_params.add(q_name)

                    if k_name in params_dict.keys():
                        param = params_dict[k_name]
                        weight_loader = getattr(param, "weight_loader", default_weight_loader)
                        weight_loader(param, k_weight)
                        if name.startswith('model.'):
                            loaded_params.add(f'model.{k_name}')
                        else:
                            loaded_params.add(k_name)

                    if v_name in params_dict.keys():
                        param = params_dict[v_name]
                        weight_loader = getattr(param, "weight_loader", default_weight_loader)
                        weight_loader(param, v_weight)
                        if name.startswith('model.'):
                            loaded_params.add(f'model.{v_name}')
                        else:
                            loaded_params.add(v_name)
            
            if name in params_dict.keys():
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader",
                                            default_weight_loader)
                weight_loader(param, loaded_weight)
                loaded_params.add(name)

        print(f"{loaded_params=}")
        return loaded_params

class WeightLoader():
    def __init__(
        self,
        config: PretrainedConfig,
        model_path: str,
        start_layer: int,
        end_layer: int,
    ) -> None:
        self.config = config
        self.model_path = model_path
        self.start_layer = start_layer
        self.end_layer = end_layer

    def safetensors_weights_iterator(
        self,
        hf_weights_files: List[str],
        disable_mmap: bool = False,
    ) -> Iterable[Tuple[str, torch.Tensor], None, None]:
        from tqdm.auto import tqdm
        import safetensors.torch

        # explicitly use pure text format, with a newline at the end
        # this makes it impossible to see the animation in the progress bar
        # but will avoid messing up with ray or multiprocessing, which wraps
        # each line of output with some prefix.
        _BAR_FORMAT = "{desc}: {percentage:3.0f}% Completed | {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]\n"  # noqa: E501

        """Iterate over the weights in the model safetensor files.

        If is_all_weights_sharded is True, it uses more optimize read by reading an
        entire file instead of reading each tensor one by one.
        """
        enable_tqdm = (
            not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
        )
        for st_file in tqdm(
            hf_weights_files,
            desc="Loading safetensors checkpoint shards",
            disable=not enable_tqdm,
            bar_format=_BAR_FORMAT,
        ):
            if st_file.endswith('.safetensors'):
                if disable_mmap:
                    with open(st_file, "rb") as f:
                        result = safetensors.torch.load(f.read())
                        for name, param in result.items():
                            yield name, param
                else:
                    with safetensors.safe_open(st_file, framework="pt", device="cpu") as f:
                        for name in f.keys():
                            yield name, f.get_tensor(name)
            elif st_file.endswith('.bin'):
                result = torch.load(st_file, map_location="cpu")
                for name, param in result.items():
                    if isinstance(param, torch.Tensor):
                        yield name, param
                    else:
                        print(f"err: non-tensor {name}, type={type(param)}")


    # For models like Mistral-7B-v0.3, there are both sharded
    # safetensors files and a consolidated safetensors file.
    # Passing both of these to the weight loader functionality breaks.
    # So, we use the index_file to
    # look up which safetensors files should be used.
    def filter_duplicate_safetensors_files(
        self,
        hf_weights_files: List[str],
        hf_folder: str,
        index_file: str
    ) -> List[str]:
        import json
        # model.safetensors.index.json is a mapping from keys in the
        # torch state_dict to safetensors file holding that weight.
        index_file_name = os.path.join(hf_folder, index_file)
        if not os.path.isfile(index_file_name):
            return hf_weights_files

        # Iterate through the weight_map (weight_name: safetensors files)
        # to identify weights that we should use.
        with open(index_file_name) as f:
            weight_map = json.load(f)["weight_map"]
        weight_files_in_index = set()
        for weight_name in weight_map:
            weight_files_in_index.add(os.path.join(hf_folder, weight_map[weight_name]))
        # Filter out any fields that are not found in the index file.
        hf_weights_files = [f for f in hf_weights_files if f in weight_files_in_index]
        return hf_weights_files

    def prepare_weights(
        self,
        model_name_or_path: str,
    ) -> Tuple[str, List[str], bool]:
        from transformers.utils import SAFE_WEIGHTS_INDEX_NAME
        import glob

        index_file = SAFE_WEIGHTS_INDEX_NAME
        allow_patterns = ["*.safetensors", "*.bin"]

        hf_folder = model_name_or_path
        hf_weights_files: List[str] = []
        for pattern in allow_patterns:
            hf_weights_files += glob.glob(os.path.join(hf_folder, pattern))
            if len(hf_weights_files) > 0:
                break

        # For models like Mistral-7B-Instruct-v0.3
        # there are both sharded safetensors files and a consolidated
        # safetensors file. Using both breaks.
        # Here, we download the `model.safetensors.index.json` and filter
        # any files not found in the index.
        hf_weights_files = self.filter_duplicate_safetensors_files(
            hf_weights_files, hf_folder, index_file
        )

        if len(hf_weights_files) == 0:
            raise RuntimeError(
                f"Cannot find any model weights with `{model_name_or_path}`"
            )

        return hf_weights_files

    def get_weights_iterator(
        self
    ) -> Iterable[Tuple[str, torch.Tensor], None, None]:
        """Get an iterator for the model weights based on the load format."""
        hf_weights_files = self.prepare_weights(self.model_path)

        weights_iterator = self.safetensors_weights_iterator(
            hf_weights_files, disable_mmap=False
        )

        # Apply the prefix.
        return weights_iterator

# only used for trace fx graph of baichuan2
class BaiChuan2Graph(nn.Module):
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

        self.model = BaiChuan2Model(
            config, quant_config=quant_config, prefix=add_prefix("model", prefix),
        )
        self.vocab_size = config.vocab_size
        self.tp_size = getattr(config, "pretraining_tp", 1)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        self.weight_loader = WeightLoader(self.config, self.model_path,
                                          self.model.start_layer, self.model.end_layer)
        self.load_weights_and_postprocess()

    def load_weights_and_postprocess(self):
        weights_iterator = self.weight_loader.get_weights_iterator()
        params_dict = dict(self.named_parameters())
        self.model.load_weights(weights_iterator, params_dict)
        print(f"weights_iterator={weights_iterator}")
        for _, module in self.named_modules():
            quant_method = getattr(module, "quant_method", None)
            if quant_method is not None:
                quant_method.process_weights_after_loading(module)

    def forward(
        self,
        input_ids: torch.Tensor,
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
            lm_head_proj = [F.linear(pruned_states, lm_head_slices[i]).squeeze(0) for i in range(self.tp_size)]
            logits = torch.ops.rpu.all_gather_op(lm_head_proj, 1)
        else:
            logits = self.lm_head(pruned_states).squeeze(0)
        token_id = torch.argmax(logits, dim=1, keepdim=True)

        return logits, token_id, k_buffer, v_buffer
