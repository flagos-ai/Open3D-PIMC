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
"""Inference-only Qwen3 model compatible with HuggingFace weights."""

from collections.abc import Iterable
from typing import Optional, Tuple, List, Set, Union

import logging
import math
import torch
import torch.nn.functional as F
from torch import nn

from transformers import Qwen3Config

from torch_mlir.common.utils import (
    extract_layer_index,
    get_layer_id,
    add_prefix,
    make_layers,
    default_weight_loader,
    WeightLoader,
)
from torch_mlir.common.base_config import QuantizationConfig
from torch_mlir.common.dumper import dump_output
from torch_mlir.model.tx8_quant import TXQuantConfig, TxLinear
from torch_mlir.model.qwen2_model import (
    TxRMSNorm,
    TxQwenMLP,
    TxQwenRotaryEmbedding,
    calc_rope_weight,
)

import torch_mlir.layer.tx_ops

logger = logging.getLogger(__name__)


class Qwen3Attention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        layer_id: int = 0,
        head_dim: Optional[int] = None,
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
            assert self.total_num_kv_heads % tp_size == 0
        else:
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = head_dim or hidden_size // self.total_num_heads
        self.scaling = 1 / math.sqrt(self.head_dim)

        self.q_norm = TxRMSNorm(self.head_dim, eps=rms_norm_eps)
        self.k_norm = TxRMSNorm(self.head_dim, eps=rms_norm_eps)

        self.q_proj = TxLinear(
            self.hidden_size,
            num_heads * self.head_dim,
            bias=attention_bias,
            quant_config=quant_config,
            pretraining_tp=self.tp_size,
            tp_dim=0,
            prefix=add_prefix("q_proj", prefix),
        )
        self.k_proj = TxLinear(
            self.hidden_size,
            num_kv_heads * self.head_dim,
            bias=attention_bias,
            quant_config=quant_config,
            pretraining_tp=self.tp_size,
            tp_dim=0,
            prefix=add_prefix("k_proj", prefix),
        )
        self.v_proj = TxLinear(
            self.hidden_size,
            num_kv_heads * self.head_dim,
            bias=attention_bias,
            quant_config=quant_config,
            pretraining_tp=self.tp_size,
            tp_dim=0,
            prefix=add_prefix("v_proj", prefix),
        )
        self.o_proj = TxLinear(
            num_heads * self.head_dim,
            self.hidden_size,
            bias=attention_bias,
            quant_config=quant_config,
            pretraining_tp=self.tp_size,
            tp_dim=1,
            prefix=add_prefix("o_proj", prefix),
        )

        self.q_slicing = (self.total_num_heads * self.head_dim) // self.tp_size
        self.kv_slicing = (self.total_num_kv_heads * self.head_dim) // self.tp_size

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
        if self.tp_size > 1:
            q_args = self.q_proj.get_slice_args(slice_size=self.q_slicing)
            k_args = self.k_proj.get_slice_args(slice_size=self.kv_slicing)
            v_args = self.v_proj.get_slice_args(slice_size=self.kv_slicing)

            q_states = [
                self.q_proj(hidden_states, **q_args[i]) for i in range(self.tp_size)
            ]
            k_states = [
                self.k_proj(hidden_states, **k_args[i]) for i in range(self.tp_size)
            ]
            v_states = [
                self.v_proj(hidden_states, **v_args[i]) for i in range(self.tp_size)
            ]

            q_states = [
                torch.ops.rpu.transpose_head_op(q_states[i], self.head_dim)
                for i in range(self.tp_size)
            ]
            k_states = [
                torch.ops.rpu.transpose_head_op(k_states[i], self.head_dim)
                for i in range(self.tp_size)
            ]
            v_states = [
                torch.ops.rpu.transpose_head_op(v_states[i], self.head_dim)
                for i in range(self.tp_size)
            ]

            q_states = [self.q_norm(q_states[i]) for i in range(self.tp_size)]
            k_states = [self.k_norm(k_states[i]) for i in range(self.tp_size)]

            cos, sin = position_embeddings
            q_states = [
                torch.ops.rpu.apply_rotary_pos_op(q_states[i], cos, sin)
                for i in range(self.tp_size)
            ]
            k_states = [
                torch.ops.rpu.apply_rotary_pos_op(k_states[i], cos, sin)
                for i in range(self.tp_size)
            ]

            for tp_rank in range(self.tp_size):
                torch.ops.rpu.set_paged_kv_op(
                    k_buffer[tp_rank][self.layer_id],
                    k_states[tp_rank],
                    cache_loc,
                    q_lens,
                )
                torch.ops.rpu.set_paged_kv_op(
                    v_buffer[tp_rank][self.layer_id],
                    v_states[tp_rank],
                    cache_loc,
                    q_lens,
                )

            attn_output = [
                torch.ops.rpu.paged_attention_op(
                    q_states[i],
                    k_buffer[i][self.layer_id],
                    v_buffer[i][self.layer_id],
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

            output = torch.ops.rpu.reduce_sum_op(attn_output, self.tp_size)
            return output
        else:
            q_states = self.q_proj(hidden_states)
            k_states = self.k_proj(hidden_states)
            v_states = self.v_proj(hidden_states)

            q_states = torch.ops.rpu.transpose_head_op(q_states, self.head_dim)
            k_states = torch.ops.rpu.transpose_head_op(k_states, self.head_dim)
            v_states = torch.ops.rpu.transpose_head_op(v_states, self.head_dim)

            q_states = self.q_norm(q_states)
            k_states = self.k_norm(k_states)

            cos, sin = position_embeddings
            q_states = torch.ops.rpu.apply_rotary_pos_op(q_states, cos, sin)
            k_states = torch.ops.rpu.apply_rotary_pos_op(k_states, cos, sin)

            torch.ops.rpu.set_paged_kv_op(
                k_buffer[0][self.layer_id], k_states, cache_loc, q_lens
            )

            torch.ops.rpu.set_paged_kv_op(
                v_buffer[0][self.layer_id], v_states, cache_loc, q_lens
            )

            attn_output = torch.ops.rpu.paged_attention_op(
                q_states,
                k_buffer[0][self.layer_id],
                v_buffer[0][self.layer_id],
                block_tables,
                seq_lens,
                q_lens,
                self.scaling,
            )

            output = self.o_proj(attn_output)
            return output


class Qwen3DecoderLayer(nn.Module):
    def __init__(
        self,
        config: Qwen3Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        tp_size: int = 1,
    ) -> None:
        super().__init__()
        self.layer_id = extract_layer_index(prefix)
        self.hidden_size = config.hidden_size
        head_dim = getattr(config, "head_dim", None)
        self.tp_size = tp_size
        self.self_attn = Qwen3Attention(
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            layer_id=self.layer_id,
            head_dim=head_dim,
            quant_config=quant_config,
            rms_norm_eps=config.rms_norm_eps,
            attention_bias=config.attention_bias,
            prefix=add_prefix("self_attn", prefix),
            tp_size=self.tp_size,
        )
        self.mlp = TxQwenMLP(
            hidden_size=self.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            prefix=add_prefix("mlp", prefix),
            tp_size=self.tp_size,
        )
        self.input_layernorm = TxRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = TxRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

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

        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class Qwen3Model(nn.Module):
    def __init__(
        self,
        config: Qwen3Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        decoder_layer_type: type[nn.Module] = Qwen3DecoderLayer,
        num_kv_head_replicas: int = 1,
        tp_size: int = 1,
    ) -> None:
        super().__init__()
        self.config = config
        self.quant_config = quant_config
        self.vocab_size = config.vocab_size
        self.padding_idx = config.pad_token_id
        self.num_kv_head_replicas = num_kv_head_replicas
        self.num_kv_head_original = config.num_key_value_heads // num_kv_head_replicas
        self.hidden_size = config.hidden_size

        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, self.padding_idx
        )

        decoder_layer_type = decoder_layer_type or Qwen3DecoderLayer
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: decoder_layer_type(
                config=config,
                quant_config=quant_config,
                prefix=prefix,
                tp_size=tp_size,
            ),
            prefix=add_prefix("layers", prefix),
        )

        self.norm = TxRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = TxQwenRotaryEmbedding(config=config)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,  # [1, cum_q_lens]
        positions: torch.Tensor,  # [cum_q_lens, 1]
        block_tables: torch.Tensor,  # [batch_num, block_num]
        seq_lens: torch.Tensor,  # [batch_num, 1]
        q_lens: torch.Tensor,  # [batch_num, 1]
        cache_loc: torch.Tensor,  # [1, cum_q_lens]
        k_buffer: List[List[torch.Tensor]],
        v_buffer: List[List[torch.Tensor]],
    ) -> torch.Tensor:
        hidden_states = self.embed_input_ids(input_ids)
        residual = None

        cos, sin = self.rotary_emb.forward()
        cos = torch.ops.rpu.gather_cache_op(cos, positions, 0)
        sin = torch.ops.rpu.gather_cache_op(sin, positions, 0)
        position_embeddings = (cos, sin)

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

    def load_weights(
        self, weights: Iterable[Tuple[str, torch.Tensor]], params_dict: dict = None
    ) -> Set[str]:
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

        for name, loaded_weight in weights:
            layer_id = get_layer_id(name)
            if layer_id is not None and (
                layer_id < self.start_layer or layer_id >= self.end_layer
            ):
                continue

            if "rotary_emb.inv_freq" in name:
                continue

            if (self.num_kv_head_replicas > 1) and (
                "k_proj" in name or "v_proj" in name
            ):
                if "weight" in name:
                    split_weight = loaded_weight.view(
                        self.num_kv_head_original, -1, self.hidden_size
                    )
                    loaded_weight = split_weight.repeat(
                        1, self.num_kv_head_replicas, 1
                    ).reshape(-1, self.hidden_size)
                elif "bias" in name:
                    split_weight = loaded_weight.view(self.num_kv_head_original, -1)
                    loaded_weight = split_weight.repeat(
                        1, self.num_kv_head_replicas
                    ).reshape(-1)

            if self.quant_config is not None and (
                scale_name := self.quant_config.get_cache_scale(name)
            ):
                param = params_dict[scale_name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                loaded_weight = (
                    loaded_weight if loaded_weight.dim() == 0 else loaded_weight[0]
                )
                weight_loader(param, loaded_weight)
                loaded_params.add(scale_name)
                continue

            if name in params_dict.keys():
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
                loaded_params.add(name)
            elif "model." + name in params_dict.keys():
                # Embedding model checkpoints omit the "model." prefix.
                alt_name = "model." + name
                param = params_dict[alt_name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
                loaded_params.add(alt_name)
            else:
                logger.warning(f"Parameter {name} not found in params_dict")

        return loaded_params


class Qwen3Graph(nn.Module):
    def __init__(
        self,
        config: Qwen3Config,
        model_path: str,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        tp_size: int = 1,
        is_embedding: bool = False,
        is_reranker: bool = False,
    ) -> None:
        super().__init__()

        self.config = config
        self.model_path = model_path
        self.tp_size = tp_size
        self.is_embedding = is_embedding
        self.is_reranker = is_reranker

        if getattr(config, "quantization_config", {}):
            hf_quant_config = getattr(config, "quantization_config")
            if hf_quant_config.get("quant_method") == "txquant":
                quant_config = TXQuantConfig.from_config(hf_quant_config)

        self.vocab_size = config.vocab_size
        if config.num_key_value_heads >= self.tp_size:
            assert config.num_key_value_heads % self.tp_size == 0
            self.num_kv_head_replicas = 1
        else:
            assert self.tp_size % config.num_key_value_heads == 0
            self.num_kv_head_replicas = self.tp_size // config.num_key_value_heads
            config.num_key_value_heads = self.tp_size

        self.model = Qwen3Model(
            config,
            quant_config=quant_config,
            prefix=add_prefix("model", prefix),
            num_kv_head_replicas=self.num_kv_head_replicas,
            tp_size=tp_size,
        )
        if not is_embedding:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        self.weight_loader = WeightLoader(
            self.config, self.model_path, self.model.start_layer, self.model.end_layer
        )
        self.load_weights_and_postprocess()

    def load_weights_and_postprocess(self):
        params_dict = dict(self.named_parameters())
        weights_iterator = self.weight_loader.get_weights_iterator()
        self.model.load_weights(weights_iterator, params_dict)

        for _, module in self.named_modules():
            quant_method = getattr(module, "quant_method", None)
            if quant_method is not None:
                quant_method.process_weights_after_loading(module)
        self.to(torch.bfloat16)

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
    ) -> Union[
        Tuple[torch.Tensor, List[List[torch.Tensor]], List[List[torch.Tensor]]],
        Tuple[
            torch.Tensor,
            torch.Tensor,
            List[List[torch.Tensor]],
            List[List[torch.Tensor]],
        ],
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

        if self.is_embedding:
            # Embedding mode: return hidden states directly, no lm_head projection.
            return hidden_states, k_buffer, v_buffer

        if self.is_reranker:
            # Reranker mode: project all tokens via lm_head (full vocab),
            # return per-token logits.  Downstream pooling (e.g. last token)
            # is done outside the graph.
            if self.tp_size > 1:
                slice = self.vocab_size // self.tp_size
                lm_head_slices = torch.ops.rpu.split_op(
                    self.lm_head.weight, slice, dim=0
                )
                lm_head_proj = [
                    F.linear(hidden_states, lm_head_slices[i])
                    for i in range(self.tp_size)
                ]
                logits = torch.ops.rpu.all_gather_op(lm_head_proj, 1)
            else:
                logits = F.linear(hidden_states, self.lm_head.weight)
            return logits, k_buffer, v_buffer

        # Causal LM mode: project hidden_states to logits via lm_head.
        pruned_states = torch.ops.rpu.gather_cache_op(hidden_states, last_index, 1)
        if self.tp_size > 1:
            slice = self.vocab_size // self.tp_size
            lm_head_slices = torch.ops.rpu.split_op(self.lm_head.weight, slice, dim=0)
            lm_head_proj = [
                F.linear(pruned_states, lm_head_slices[i]).squeeze(0)
                for i in range(self.tp_size)
            ]
            logits = torch.ops.rpu.all_gather_op(lm_head_proj, 1)
        else:
            logits = self.lm_head(pruned_states).squeeze(0)
        token_id = torch.argmax(logits, dim=1, keepdim=True)

        return logits, token_id, k_buffer, v_buffer


class Qwen3ForCausalLM(nn.Module):
    """
    A high-level wrapper for Qwen3Graph to support generation with transformers-like interface.
    Manages KV cache buffers and input preparation internally.

    Args:
        model_path: path to the pretrained model directory.
        device: target device.
        tp_size: tensor-parallel size.
        layer_num: if > 0, override config.num_hidden_layers (for debugging).
        is_embedding: if True, use embedding mode (no lm_head, output hidden states).
        is_reranker: if True, use reranker mode (score_head instead of lm_head).
        block_size: KV cache block size (default: 32).
        block_num: number of KV cache blocks (default: 256).
    """

    def __init__(
        self,
        model_path: str,
        device="cuda" if torch.cuda.is_available() else "cpu",
        tp_size: int = 1,
        layer_num: int = -1,
        is_embedding: bool = False,
        is_reranker: bool = False,
        block_size: int = 256,
        block_num: int = 32,
    ):
        super().__init__()
        self.device = device
        self.tp_size = tp_size
        self.is_embedding = is_embedding
        self.is_reranker = is_reranker
        self.block_size = block_size
        self.num_blocks = block_num
        self.need_malloc_kv = True

        config = Qwen3Config.from_pretrained(model_path)
        if layer_num > 0:
            config.num_hidden_layers = layer_num
        self.config = config

        self.head_dim = getattr(config, "head_dim", None) or (
            config.hidden_size // config.num_attention_heads
        )
        self.num_kv_heads = config.num_key_value_heads

        self.model = Qwen3Graph(
            config,
            model_path,
            tp_size=tp_size,
            is_embedding=is_embedding,
            is_reranker=is_reranker,
        ).to(self.device)

    def _build_block_tables(
        self,
        batch_size: int,
        seq_lens: torch.Tensor,
        block_size: int,
        num_blocks: int,
        device,
    ):
        assert (
            seq_lens.dim() == 1
        ), f"seq_lens should be [batch_size], but got {seq_lens.shape}"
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
                1, n + 1, dtype=torch.int64, device=device
            )

        return block_tables

    def _alloc_kv_buffers(
        self, num_blocks: int, block_size: int, dtype: torch.dtype = torch.bfloat16
    ):
        """Allocate paged K/V buffers for every attention layer.
        Buffer shape per tensor: [num_blocks + 1, num_kv_heads_per_tp, block_size, head_dim]
        Returns k_buffer and v_buffer, each a list-of-lists shaped [tp_size][num_layers]
        matching the indexing pattern k_buffer[tp_rank][layer_id] used in attention forward.
        """
        num_kv_heads_per_tp = max(1, self.num_kv_heads // self.tp_size)
        num_layers = self.config.num_hidden_layers

        k_buffer: List[List[torch.Tensor]] = []
        v_buffer: List[List[torch.Tensor]] = []

        for _ in range(self.tp_size):
            k_tp = [
                torch.zeros(
                    num_blocks + 1,
                    num_kv_heads_per_tp,
                    block_size,
                    self.head_dim,
                    dtype=dtype,
                    device=self.device,
                )
                for _ in range(num_layers)
            ]
            v_tp = [
                torch.zeros(
                    num_blocks + 1,
                    num_kv_heads_per_tp,
                    block_size,
                    self.head_dim,
                    dtype=dtype,
                    device=self.device,
                )
                for _ in range(num_layers)
            ]
            k_buffer.append(k_tp)
            v_buffer.append(v_tp)

        return k_buffer, v_buffer

    def generate(
        self, input_ids: torch.Tensor, max_new_tokens: int = 10
    ) -> torch.Tensor:
        """
        Simple greedy generation loop.
        Args:
            input_ids: [batch_size, seq_len] (currently supports batch_size=1)
            max_new_tokens: number of tokens to generate
        Returns:
            input_ids extended with generated tokens
        """
        batch_size, seq_len = input_ids.shape
        assert batch_size == 1, "Qwen3ForCausalLM currently only supports batch_size=1"

        model_dtype = torch.bfloat16

        # 1. Setup Buffers
        block_size = self.block_size
        num_blocks = self.num_blocks

        if self.need_malloc_kv:
            self.k_buffer, self.v_buffer = self._alloc_kv_buffers(
                num_blocks, block_size, dtype=model_dtype
            )
            self.need_malloc_kv = False

        current_ids = input_ids.clone().to(self.device)

        # 2. Generation Loop
        for i in range(max_new_tokens):
            is_prefill = i == 0
            if is_prefill:
                curr_input_ids = current_ids  # [1, seq_len]
                q_len = curr_input_ids.shape[1]
                total_seq_len = q_len
                positions = torch.arange(
                    q_len, dtype=torch.long, device=self.device
                ).unsqueeze(
                    1
                )  # [q_len, 1]
                cache_loc = (
                    torch.arange(q_len, dtype=torch.long, device=self.device).unsqueeze(
                        0
                    )
                    + block_size
                )  # [1, q_len]
                model_input_ids = curr_input_ids.view(1, -1)
            else:
                curr_input_ids = current_ids[:, -1:]  # [1, 1]
                q_len = 1
                total_seq_len = current_ids.shape[1]
                positions = torch.tensor(
                    [[total_seq_len - 1]], dtype=torch.long, device=self.device
                )  # [1, 1]
                cache_loc = (
                    torch.tensor(
                        [[total_seq_len - 1]], dtype=torch.long, device=self.device
                    )
                    + block_size
                )  # [1, 1]
                model_input_ids = curr_input_ids.view(1, -1)

            seq_lens = torch.tensor(
                [total_seq_len], dtype=torch.int64, device=self.device
            )  # [batch_size]
            block_tables = self._build_block_tables(
                batch_size=batch_size,
                seq_lens=seq_lens,
                block_size=block_size,
                num_blocks=num_blocks,
                device=self.device,
            )

            seq_lens = seq_lens.unsqueeze(1)  # [batch_size, 1]
            q_lens = torch.tensor(
                [[q_len]], dtype=torch.int64, device=self.device
            )  # [batch_size, 1]
            last_index = torch.tensor(
                [q_len - 1], dtype=torch.long, device=self.device
            )  # [batch_size]

            logits, token_id, _, _ = self.model(
                input_ids=model_input_ids,
                positions=positions,
                block_tables=block_tables,
                seq_lens=seq_lens,
                q_lens=q_lens,
                cache_loc=cache_loc,
                k_buffer=self.k_buffer,
                v_buffer=self.v_buffer,
                last_index=last_index,
            )

            current_ids = torch.cat([current_ids, token_id], dim=1)

        return current_ids

    def encode(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Single forward pass for embedding models.

        Returns the hidden states of the last layer (no lm_head projection).
        The caller should apply pooling (e.g. mean, last-token) as needed.

        Args:
            input_ids: [batch_size, seq_len]
        Returns:
            hidden_states: [batch_size, seq_len, hidden_size]
        """
        batch_size, seq_len = input_ids.shape
        block_size = self.block_size
        num_blocks = self.num_blocks

        if self.need_malloc_kv:
            self.k_buffer, self.v_buffer = self._alloc_kv_buffers(
                num_blocks, block_size, dtype=torch.bfloat16
            )
            self.need_malloc_kv = False

        input_ids = input_ids.to(self.device)
        q_len = seq_len
        positions = torch.arange(q_len, dtype=torch.long, device=self.device).unsqueeze(
            1
        )
        cache_loc = (
            torch.arange(q_len, dtype=torch.long, device=self.device).unsqueeze(0)
            + block_size
        )

        seq_lens_1d = torch.tensor([seq_len], dtype=torch.int64, device=self.device)
        block_tables = self._build_block_tables(
            batch_size=batch_size,
            seq_lens=seq_lens_1d,
            block_size=block_size,
            num_blocks=num_blocks,
            device=self.device,
        )
        seq_lens = seq_lens_1d.unsqueeze(1)
        q_lens = torch.tensor([[q_len]], dtype=torch.int64, device=self.device)
        last_index = torch.tensor([q_len - 1], dtype=torch.long, device=self.device)

        hidden_states, _, _ = self.model(
            input_ids=input_ids,
            positions=positions,
            block_tables=block_tables,
            seq_lens=seq_lens,
            q_lens=q_lens,
            cache_loc=cache_loc,
            k_buffer=self.k_buffer,
            v_buffer=self.v_buffer,
            last_index=last_index,
        )
        return hidden_states

    def score(
        self,
        input_ids: torch.Tensor,
        score_token_id: int = None,
        return_hidden_states: bool = False,
    ) -> torch.Tensor:
        """Single forward pass for reranker models, returns relevance logits.

        Args:
            input_ids: [batch_size, seq_len]
            score_token_id: optional token id to extract specific logit.
                            If None, returns sigmoid of logit at index 1.
            return_hidden_states: if True, returns (score, hidden_states) tuple.
        Returns:
            scalar relevance score as a float32 tensor, or (score, hidden_states) tuple.
        """
        batch_size, seq_len = input_ids.shape
        block_size = self.block_size
        num_blocks = self.num_blocks

        if self.need_malloc_kv:
            self.k_buffer, self.v_buffer = self._alloc_kv_buffers(
                num_blocks, block_size, dtype=torch.bfloat16
            )
            self.need_malloc_kv = False

        input_ids = input_ids.to(self.device)
        q_len = seq_len
        positions = torch.arange(q_len, dtype=torch.long, device=self.device).unsqueeze(
            1
        )
        cache_loc = (
            torch.arange(q_len, dtype=torch.long, device=self.device).unsqueeze(0)
            + block_size
        )

        seq_lens_1d = torch.tensor([seq_len], dtype=torch.int64, device=self.device)
        block_tables = self._build_block_tables(
            batch_size=batch_size,
            seq_lens=seq_lens_1d,
            block_size=block_size,
            num_blocks=num_blocks,
            device=self.device,
        )
        seq_lens = seq_lens_1d.unsqueeze(1)
        q_lens = torch.tensor([[q_len]], dtype=torch.int64, device=self.device)
        last_index = torch.tensor([q_len - 1], dtype=torch.long, device=self.device)

        # Qwen3Graph.forward with is_reranker returns per-token logits
        # [batch, seq_len, vocab_size].  Pool the last token outside the graph.
        logits, _, _, _ = self.model(
            input_ids=input_ids,
            positions=positions,
            block_tables=block_tables,
            seq_lens=seq_lens,
            q_lens=q_lens,
            cache_loc=cache_loc,
            k_buffer=self.k_buffer,
            v_buffer=self.v_buffer,
            last_index=last_index,
        )
        # logits: [1, seq_len, vocab_size]
        last_logits = logits[:, -1, :]  # [1, vocab_size]

        if score_token_id is not None:
            score = last_logits[0, score_token_id].float()
        else:
            score = torch.sigmoid(last_logits[0, 1]).float()

        if return_hidden_states:
            hidden = self.model.model(
                input_ids=input_ids,
                positions=positions,
                block_tables=block_tables,
                seq_lens=seq_lens,
                q_lens=q_lens,
                cache_loc=cache_loc,
                k_buffer=self.k_buffer,
                v_buffer=self.v_buffer,
            )
            return score, hidden
        return score
