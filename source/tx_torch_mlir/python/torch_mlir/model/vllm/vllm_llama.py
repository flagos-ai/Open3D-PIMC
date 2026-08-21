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
from collections.abc import Iterable
from typing import Optional, Union, Tuple, Set
from torch import nn
import torch
import torch.nn.functional as F
from vllm.attention.layer import Attention
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.config import VllmConfig
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.config import is_interleaved
from vllm.model_executor.models.interfaces import SupportsEagle3, SupportsLoRA, SupportsPP
from vllm.model_executor.models.utils import AutoWeightsLoader, maybe_prefix
from torch_mlir.model.llama_model import LlamaModel


class LlamaForCausalLM(nn.Module, SupportsLoRA, SupportsPP, SupportsEagle3):
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"]
    }

    # LoRA specific attributes
    embedding_modules = {
        "embed_tokens": "input_embeddings",
        "lm_head": "output_embeddings"
    }
    embedding_padding_modules = ["lm_head"]

    # Mistral/Llama models can also be loaded with --load-format mistral
    # from consolidated.safetensors checkpoints
    mistral_mapping = {
        "layers": "model.layers",
        "attention": "self_attn",
        "qscale_act": "input_scale",
        "qscale_weight": "weight_scale",
        "kv_fake_quantizer.qscale_act": "kv_scale",
        "q_fake_quantizer.qscale_act": "attn.q_scale",
        "k_fake_quantizer.qscale_act": "k_scale",
        "v_fake_quantizer.qscale_act": "v_scale",
        "wq": "q_proj",
        "wk": "k_proj",
        "wv": "v_proj",
        "wo": "o_proj",
        "attention_norm": "input_layernorm",
        "feed_forward": "mlp",
        "w1": "gate_proj",
        "w2": "down_proj",
        "w3": "up_proj",
        "ffn_norm": "post_attention_layernorm",
        "tok_embeddings": "model.embed_tokens",
        "output": "lm_head",
        "norm": "model.norm",
    }

    def __init__(self,
                 *,
                 vllm_config: VllmConfig,
                 prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config.get_text_config()
        quant_config = vllm_config.quant_config
        lora_config = vllm_config.lora_config
        self.config = config
        self.quant_config = quant_config
        self.lora_config = lora_config
        
        tp_size = getattr(config, "pretraining_tp", 1)
        self.total_num_kv_heads = config.num_key_value_heads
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
        self.head_dim = config.head_dim
        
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

        self.model = LlamaModel(config=config,
                                quant_config=quant_config,
                                prefix=maybe_prefix(prefix, "model"))

        # print(f"===model = {self.model}")

        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.logits_processor = LogitsProcessor(config.vocab_size,
                                                logits_as_input=True)
        
        self.need_malloc_kv = True

        # self.make_empty_intermediate_tensors = (
        #     self.model.make_empty_intermediate_tensors)

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self.model.aux_hidden_state_layers = layers

    def get_eagle3_aux_hidden_state_layers(self) -> tuple[int, ...]:
        num_layers = len(self.model.layers)
        return (2, num_layers // 2, num_layers - 3)

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.get_input_embeddings(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: Optional[IntermediateTensors] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, IntermediateTensors]:
        from vllm.forward_context import ForwardContext, get_forward_context
        forward_context: ForwardContext = get_forward_context()
        # import traceback
        # traceback.print_stack()
        # print(f"=====LlamaForCausalLM forward, input_ids={input_ids}, positions={positions}, forward_context.attn_metadata={forward_context.attn_metadata}")

        if (forward_context.attn_metadata is not None):
            attn_metadata = forward_context.attn_metadata["model.layers.0.self_attn.attn"]
            seq_lens = attn_metadata.seq_lens.unsqueeze(-1).to(torch.int64)
            block_table = attn_metadata.block_table.to(torch.int64)
            query_start_loc = attn_metadata.query_start_loc
            slot_mapping = attn_metadata.slot_mapping.unsqueeze(0).to(torch.int64)
            positions = positions.unsqueeze(-1).to(torch.int64)
            input_ids = input_ids.reshape(1, -1)
            last_index = query_start_loc[1:]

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
                                       positions,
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
        return loader.load_weights(
            self.maybe_remap_mistral(name, loaded_weight)
            for name, loaded_weight in weights)

    # This function is used to remap the mistral format as
    # used by Mistral and Llama <=2
    def maybe_remap_mistral(
        self,
        name: str,
        loaded_weight: torch.Tensor,
    ) -> tuple[str, torch.Tensor]:

        def permute(w: torch.Tensor, n_heads: int, attn_out: int):
            attn_in = self.config.head_dim * n_heads

            return w.view(n_heads, attn_in // n_heads // 2, 2,
                          attn_out).transpose(1, 2).reshape(attn_in, attn_out)

        mapping = self.mistral_mapping
        modules = name.split(".")

        # rotary embeds should be sliced
        # If using quantized model in mistral format,
        # quantization scales (qscale_weight) also need to be sliced
        if "wk" in modules and modules[-1] == "weight":
            loaded_weight = permute(loaded_weight,
                                    self.config.num_key_value_heads,
                                    self.config.hidden_size)
        elif "wk" in modules and modules[
                -1] == "qscale_weight" and loaded_weight.numel() > 1:
            loaded_weight = permute(loaded_weight,
                                    self.config.num_key_value_heads, 1)
        elif "wq" in modules and modules[-1] == "weight":
            loaded_weight = permute(loaded_weight,
                                    self.config.num_attention_heads,
                                    self.config.hidden_size)
        elif "wq" in modules and modules[
                -1] == "qscale_weight" and loaded_weight.numel() > 1:
            loaded_weight = permute(loaded_weight,
                                    self.config.num_attention_heads, 1)

        num_modules = len(modules)
        for i in range(num_modules):
            item = modules[i]
            next_item = modules[i + 1] if i < num_modules - 1 else None

            combined_item = (f"{item}.{next_item}"
                             if next_item is not None else None)

            if combined_item in mapping:
                name = name.replace(combined_item, mapping[combined_item])
            elif item in mapping and mapping[item] not in name:
                name = name.replace(item, mapping[item])

        return name, loaded_weight