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
from typing import Optional, Union

import torch
from torch import nn
from transformers import PretrainedConfig

from vllm.attention.layer import Attention
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import (get_pp_group, get_tensor_model_parallel_rank,
                              get_tensor_model_parallel_world_size)
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (MergedColumnParallelLinear,
                                               QKVParallelLinear,
                                               RowParallelLinear)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead, VocabParallelEmbedding)
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader, row_parallel_weight_loader)
from vllm.sequence import IntermediateTensors
#  from vllm.transformers_utils.config import is_interleaved

from vllm.model_executor.models.interfaces import SupportsLoRA, SupportsPP, SupportsQuant
from vllm.model_executor.models.utils import (AutoWeightsLoader, is_pp_missing_parameter,
                    make_empty_intermediate_tensors_factory, make_layers,
                    maybe_prefix)
from torch_mlir.model.baichuan2_model import BaiChuan2Model

class BaiChuanBaseForCausalLM(nn.Module, SupportsLoRA, SupportsPP,
                              SupportsQuant):
    packed_modules_mapping = {
        "W_pack": ["W_pack"],
        "gate_up_proj": [
            "gate_proj",
            "up_proj",
        ],
    }

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        position_embedding: str = "",
    ):
        super().__init__()
        config = vllm_config.model_config.hf_config.get_text_config()
        #  if is_interleaved(vllm_config.model_config.hf_text_config):
            #  assert config.max_window_layers == config.num_hidden_layers, (
                #  "Sliding window for some but all layers is not supported. "
                #  "This model uses sliding window but `max_window_layers` = {} "
                #  "is less than `num_hidden_layers` = {}. Please open an issue "
                #  "to discuss this feature.".format(
                    #  config.max_window_layers,
                    #  config.num_hidden_layers,
                #  ))

        quant_config = vllm_config.quant_config
        lora_config = vllm_config.lora_config

        self.config = config
        self.quant_config = quant_config
        self.lora_config = lora_config

        tp_size = getattr(config, "pretraining_tp", 1)
        self.total_num_kv_heads = config.num_key_value_heads if hasattr(config, 'num_key_value_heads') else config.num_attention_heads
        if self.total_num_kv_heads >= tp_size:
            # Number of KV heads is greater than TP size, so we partition
            # the KV heads across multiple tensor parallel GPUs.
            assert self.total_num_kv_heads % tp_size == 0
        else:
            # Number of KV heads is less than TP size, so we replicate
            # the KV heads across multiple tensor parallel GPUs.
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.layer_num = config.num_hidden_layers
        self.hidden_size = config.hidden_size
        self.vocab_size = config.vocab_size
        self.tp_size = tp_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        
        # just init for using metadata and kv cache
        attn_lst = []
        for i in range(self.layer_num):
            attn_lst.append(Attention(
                self.num_heads,
                self.head_dim,
                self.head_dim**-0.5,
                num_kv_heads=self.total_num_kv_heads,
                prefix=f"model.layers.{i}.self_attn.attn",
            )
        )
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        print(f"{position_embedding=}")
        self.model = BaiChuan2Model(config=config,
                                    quant_config=quant_config,
                                    prefix=maybe_prefix(prefix, "model"),
                                    position_embedding=position_embedding)
        self.logits_processor = LogitsProcessor(config.vocab_size,
                                                logits_as_input=True)
        self.lm_head.weight.weight_loader = self.lm_head_weight_loader

        # For whether malloc in forward
        self.need_malloc_kv = True

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: Optional[IntermediateTensors] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, IntermediateTensors]:
        #  hidden_states = self.model(input_ids, positions, intermediate_tensors,
                                   #  inputs_embeds)
        forward_context: ForwardContext = get_forward_context()

        if (forward_context.attn_metadata is not None):
            attn_metadata = forward_context.attn_metadata["model.layers.0.self_attn.attn"]
            seq_lens = attn_metadata.seq_lens.unsqueeze(-1).to(torch.int64)
            block_table = attn_metadata.block_table.to(torch.int64)
            query_start_loc = attn_metadata.query_start_loc
            slot_mapping = attn_metadata.slot_mapping.unsqueeze(0).to(torch.int64)
            positions = positions.unsqueeze(-1).to(torch.int64)
            input_ids = input_ids.reshape(1, -1).to(torch.int64)
            last_index = query_start_loc[1:]
            #  print(f"{last_index=}")

            batch_num = block_table.shape[0]
            q_lens = torch.zeros((batch_num, 1), dtype=torch.int64, device=seq_lens.device)
            for i in range(0, query_start_loc.shape[0]-1):
                q_lens[i, 0] = query_start_loc[i+1] - query_start_loc[i]

            if (self.need_malloc_kv):
                self.k_buffer = [
                    [ # paged k cache:[num_blocks, kv_head_num, block_size, head_dim]
                        forward_context.no_compile_layers[f'model.layers.{layer_id}.self_attn.attn'].
                        kv_cache[forward_context.virtual_engine][0].transpose(1, 2)
                        [:, start_head : start_head+self.num_kv_heads, :, :]
                        for layer_id in range(self.layer_num)
                    ] for start_head in range(0, self.total_num_kv_heads, self.num_kv_heads)
                ]
                self.v_buffer = [
                    [ # paged v cache:[num_blocks, kv_head_num, block_size, head_dim]
                        forward_context.no_compile_layers[f'model.layers.{layer_id}.self_attn.attn'].
                        kv_cache[forward_context.virtual_engine][1].transpose(1, 2)
                        [:, start_head : start_head+self.num_kv_heads, :, :]
                        for layer_id in range(self.layer_num)
                    ] for start_head in range(0, self.total_num_kv_heads, self.num_kv_heads)
                ]
                self.need_malloc_kv = False

            hidden_states = self.model(input_ids,
                                       block_table,
                                       seq_lens,
                                       q_lens,
                                       slot_mapping,
                                       self.k_buffer,
                                       self.v_buffer).squeeze(0)
        else: # for dummy run
            hidden_states = torch.zeros((input_ids.shape[0], self.hidden_size),
                                         dtype=self.lm_head.weight.dtype,
                                         device=self.lm_head.weight.device)

        return hidden_states

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        if hasattr(self.lm_head, "weight"):
            if self.tp_size > 1:
                slice = self.vocab_size // self.tp_size
                lm_head_slices = torch.ops.rpu.split_op(self.lm_head.weight, slice, dim=0)
                lm_head_proj = [F.linear(hidden_states, lm_head_slices[i]) for i in range(self.tp_size)]
                logits = torch.ops.rpu.all_gather_op(lm_head_proj, 1)
            else:
                logits = self.lm_head(hidden_states)

        return logits

    def load_weights(self, weights: Iterable[tuple[str,
                                                   torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(
            self,
            skip_prefixes=(["lm_head."]
                           if self.config.tie_word_embeddings else None),
        )
        return loader.load_weights(weights)

    def lm_head_weight_loader(self, param: nn.Parameter,
                              loaded_weight: torch.Tensor):
        # Unlike Baichuan, Baichuan2 normalizes the head weights.
        # Refer to:
        # https://huggingface.co/baichuan-inc/Baichuan2-7B-Chat/blob/84603cde5ebffb6084e476cfaeceaf0b8b91fe54/modeling_baichuan.py#L508
        # Distinguish between Baichuan and Baichuan2 by checking the
        # vocab size. This is suggested by
        # https://github.com/vllm-project/vllm/pull/1022#discussion_r1325652704
        is_baichuan2 = self.config.vocab_size == 125696
        if is_baichuan2:
            loaded_weight = torch.nn.functional.normalize(loaded_weight)
        if self.tp_size > 1:
            row_parallel_weight_loader(param, loaded_weight)
        else:
            default_weight_loader(param, loaded_weight)


class BaichuanForCausalLM(BaiChuanBaseForCausalLM):
    """Baichuan 13B and Baichuan2 13B.
    NOTE: the class name has a lower case 'c'.
    """

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        config = vllm_config.model_config.hf_config
        # baichuan 13b, baichuan2 13b
        super().__init__(vllm_config=vllm_config,
                         prefix=prefix,
                         position_embedding="ALIBI")

