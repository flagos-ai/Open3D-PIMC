# Modifications Copyright (c) 2026 TsingMicro  Technologies Co., Ltd. 
# SPDX-License-Identifier: Apache-2.0
# coding=utf-8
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
from typing import Callable, Optional, Union

import math
import torch
from torch import nn
import torch.nn.functional as F

# from transformers.activations import ACT2FN
# from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast, SequenceClassifierOutputWithPast
# from transformers.modeling_utils import PreTrainedModel
# #from transformers.utils import add_start_docstrings, add_start_docstrings_to_model_forward, logging, replace_return_docstrings
# from transformers.models.llama.configuration_llama import LlamaConfig


from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache
from transformers.generation import GenerationMixin
from transformers.integrations import use_kernel_forward_from_hub
from transformers.masking_utils import create_causal_mask
from transformers.modeling_layers import (
    GenericForQuestionAnswering,
    GenericForSequenceClassification,
    GenericForTokenClassification,
    GradientCheckpointingLayer,
)
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
)
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs, auto_docstring, can_return_tuple, logging
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import check_model_inputs
from transformers.models.llama.configuration_llama import LlamaConfig

import torch_mlir.layer.tx_ops
#from ops import _attention_forward, _scatter_update, _gather_cache


logger = logging.get_logger(__name__)


@use_kernel_forward_from_hub("RMSNorm")
class LlamaRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        """
        LlamaRMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        return torch.ops.rpu.rms_norm_op(hidden_states, self.weight, self.variance_epsilon)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class LlamaRotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor  # fix linting for `register_buffer`

    def __init__(self, config: LlamaConfig, device=None):
        super().__init__()
        # BC: "rope_type" was originally "type"
        if hasattr(config, "rope_scaling") and isinstance(config.rope_scaling, dict):
            self.rope_type = config.rope_scaling.get("rope_type", config.rope_scaling.get("type"))
        else:
            self.rope_type = "default"
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.config = config
        self.rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]

        inv_freq, self.attention_scaling = self.rope_init_fn(self.config, device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.original_inv_freq = self.inv_freq

        self._set_cos_sin_cache(device=self.inv_freq.device, dtype=self.inv_freq.dtype)

    def _set_cos_sin_cache(self, device, dtype):
        position_ids = torch.arange(self.max_seq_len_cached, device=device, dtype=self.inv_freq.dtype)
        position_ids = position_ids[None, :]

        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        position_ids_expanded = position_ids[:, None, :].float()

        freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos() * self.attention_scaling, persistent=False)
        self.register_buffer("sin_cached", emb.sin() * self.attention_scaling, persistent=False)

    def forward(self):
        return self.cos_cached, self.sin_cached


class LlamaMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        #self.config = config
        self.pretraining_tp = config.pretraining_tp
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=config.mlp_bias)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=config.mlp_bias)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=config.mlp_bias)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):

        if self.pretraining_tp > 1:
            slice = self.intermediate_size // self.pretraining_tp
            gate_proj_slices = self.gate_proj.weight.split(slice, dim=0)
            up_proj_slices = self.up_proj.weight.split(slice, dim=0)
            down_proj_slices = self.down_proj.weight.split(slice, dim=1)

            gate_proj = [F.linear(x, gate_proj_slices[i]) for i in range(self.pretraining_tp)]
            up_proj = [F.linear(x, up_proj_slices[i]) for i in range(self.pretraining_tp)]

            intermediate_states = [self.act_fn(gate_proj[i]) * up_proj[i] for i in range(self.pretraining_tp)]
            down_proj = [F.linear(intermediate_states[i], down_proj_slices[i]) for i in range(self.pretraining_tp)]
            #down_proj = sum(down_proj)
            down_proj = torch.ops.rpu.reduce_sum_op(down_proj, self.pretraining_tp)
        else:
            down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj


class LlamaAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: LlamaConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.pretraining_tp = config.pretraining_tp
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.num_heads = config.num_attention_heads
        self.scale_value = 1 / math.sqrt(self.head_dim)
        self.num_key_value_heads = config.num_key_value_heads

        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )

    #@deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        position_ids: torch.Tensor,
        start_pos: int,
        cache_position: torch.LongTensor = None,
        past_key_value_tensors: tuple[list[torch.Tensor]] = None,
        #**kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:

        if self.pretraining_tp > 1:
            key_value_slicing = (self.num_key_value_heads * self.head_dim) // self.pretraining_tp
            query_slices = self.q_proj.weight.split((self.num_heads * self.head_dim) // self.pretraining_tp, dim=0)
            key_slices = self.k_proj.weight.split(key_value_slicing, dim=0)
            value_slices = self.v_proj.weight.split(key_value_slicing, dim=0)

            query_states = [F.linear(hidden_states, query_slices[i]) for i in range(self.pretraining_tp)]
            key_states = [F.linear(hidden_states, key_slices[i]) for i in range(self.pretraining_tp)]
            value_states = [F.linear(hidden_states, value_slices[i]) for i in range(self.pretraining_tp)]

            query_states = [torch.ops.rpu.transpose_head_op(query_states[i], self.head_dim) for i in range(self.pretraining_tp)]
            key_states = [torch.ops.rpu.transpose_head_op(key_states[i], self.head_dim) for i in range(self.pretraining_tp)]
            value_states = [torch.ops.rpu.transpose_head_op(value_states[i], self.head_dim) for i in range(self.pretraining_tp)]

            cos, sin = position_embeddings

            query_states = [torch.ops.rpu.apply_rotary_pos_op(query_states[i], cos, sin) for i in range(self.pretraining_tp)]
            key_states = [torch.ops.rpu.apply_rotary_pos_op(key_states[i], cos, sin) for i in range(self.pretraining_tp)]

            # key_states = [torch.ops.rpu.scatter_update_op(past_key_value_tensors[0][i], cache_position, key_states[i], 2) for i in range(self.pretraining_tp)]
            # value_states = [torch.ops.rpu.scatter_update_op(past_key_value_tensors[1][i], cache_position, value_states[i], 2) for i in range(self.pretraining_tp)]

            for i in range(self.pretraining_tp):
                torch.ops.rpu.scatter_update_op(past_key_value_tensors[0][i], cache_position, key_states[i], 2)

            for i in range(self.pretraining_tp):
                torch.ops.rpu.scatter_update_op(past_key_value_tensors[1][i], cache_position, value_states[i], 2)

            attn_output = [torch.ops.rpu.attention_forward_op(
                query_states[i],
                past_key_value_tensors[0][i],
                past_key_value_tensors[1][i],
                start_pos,
                self.scale_value) for i in range(self.pretraining_tp)]

            o_proj_slices = self.o_proj.weight.split(self.hidden_size // self.pretraining_tp, dim=1)

            attn_output = [F.linear(attn_output[i], o_proj_slices[i]) for i in range(self.pretraining_tp)]

            attn_output = torch.ops.rpu.reduce_sum_op(attn_output, self.pretraining_tp)
        else:
            query_states = self.q_proj(hidden_states)
            key_states = self.k_proj(hidden_states)
            value_states = self.v_proj(hidden_states)

            query_states = torch.ops.rpu.transpose_head_op(query_states, self.head_dim)
            key_states = torch.ops.rpu.transpose_head_op(key_states, self.head_dim)
            value_states = torch.ops.rpu.transpose_head_op(value_states, self.head_dim)

            cos, sin = position_embeddings

            query_states = torch.ops.rpu.apply_rotary_pos_op(query_states, cos, sin)
            key_states = torch.ops.rpu.apply_rotary_pos_op(key_states, cos, sin)

            torch.ops.rpu.scatter_update_op(past_key_value_tensors[0][0], cache_position, key_states, 2)
            torch.ops.rpu.scatter_update_op(past_key_value_tensors[1][0], cache_position, value_states, 2)

            attn_output = torch.ops.rpu.attention_forward_op(
                query_states,
                past_key_value_tensors[0][0],
                past_key_value_tensors[1][0],
                start_pos,
                self.scale_value)

            attn_output = self.o_proj(attn_output)
        return attn_output


class LlamaDecoderLayer(nn.Module):
    def __init__(self, config: LlamaConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size

        self.self_attn = LlamaAttention(config=config, layer_idx=layer_idx)

        self.mlp = LlamaMLP(config)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    #@deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.LongTensor,
        start_pos: int,
        past_key_value_tensors: tuple[list[torch.Tensor]] = None,
        cache_position: torch.LongTensor = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] = None,  # necessary, but kept here for BC
        #**kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        # Self Attention
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            position_ids=position_ids,
            past_key_value_tensors=past_key_value_tensors,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            start_pos=start_pos,
            #**kwargs,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


@auto_docstring
class LlamaPreTrainedModel(PreTrainedModel):
    config: LlamaConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["LlamaDecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True

    _can_compile_fullgraph = True
    _supports_attention_backend = True
    _can_record_outputs = {
        "hidden_states": LlamaDecoderLayer,
        "attentions": LlamaAttention,
    }


#@auto_docstring
class LlamaModel(LlamaPreTrainedModel):
    def __init__(self, config: LlamaConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [LlamaDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = LlamaRotaryEmbedding(config=config)
        self.gradient_checkpointing = False

        # Initialize weights and apply final processing
        self.post_init()

    #@check_model_inputs
    #@auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor,
        position_ids: torch.LongTensor,
        start_pos: int,
        past_key_value_tensors: list[tuple[list[torch.Tensor]]] = None,
        cache_position: torch.LongTensor = None,
        #**kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        if (input_ids is None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        elif input_ids is not None:
            batch_size, seq_length = input_ids.shape

        inputs_embeds: torch.Tensor = self.embed_tokens(input_ids)

        # if position_ids is None:
        #     position_ids = cache_position.unsqueeze(0)

        hidden_states = inputs_embeds
        cos, sin = self.rotary_emb.forward()

        cos = torch.ops.rpu.gather_cache_op(cos, position_ids, 1)
        sin = torch.ops.rpu.gather_cache_op(sin, position_ids, 1)

        for idx, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):

            layer_outputs = decoder_layer(
                hidden_states,
                position_ids=position_ids,
                cache_position=cache_position,
                position_embeddings=(cos, sin),
                past_key_value_tensors=past_key_value_tensors[idx],
                start_pos=start_pos,
                #**kwargs,
            )
            hidden_states = layer_outputs

        hidden_states = self.norm(hidden_states)
        
        return hidden_states


@auto_docstring
class LlamaForCausalLM(LlamaPreTrainedModel, GenerationMixin):
    _tied_weights_keys = ["lm_head.weight"]
    _tp_plan = {"lm_head": "colwise_rep"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}

    def __init__(self, config):
        super().__init__(config)
        self.model = LlamaModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.pretraining_tp = self.config.pretraining_tp
        self.num_layers = config.num_hidden_layers

        # Initialize weights and apply final processing
        self.post_init()

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        #**kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutputWithPast:
        r"""
        Example:

        ```python
        >>> from transformers import AutoTokenizer, LlamaForCausalLM

        >>> model = LlamaForCausalLM.from_pretrained("meta-llama/Llama-2-7b-hf")
        >>> tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")

        >>> prompt = "Hey, are you conscious? Can you talk to me?"
        >>> inputs = tokenizer(prompt, return_tensors="pt")

        >>> # Generate
        >>> generate_ids = model.generate(inputs.input_ids, max_length=30)
        >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        "Hey, are you conscious? Can you talk to me?\nI'm not conscious, but I can talk to you."
        ```"""
        
        past_key_value_tensors = []
        past_seen_tokens = 0
        if past_key_values is not None:
            for idx in range(self.num_layers):
            
                past_seen_tokens = past_key_values.get_seq_length()
                key_states = [torch.zeros(input_ids.shape[0], 
                                         self.config.num_key_value_heads // self.pretraining_tp, 
                                         self.config.max_position_embeddings, 
                                         self.config.hidden_size // self.config.num_attention_heads) for i in range(self.pretraining_tp)]
                value_states = [torch.zeros(input_ids.shape[0], 
                                           self.config.num_key_value_heads // self.pretraining_tp, 
                                           self.config.max_position_embeddings, 
                                           self.config.hidden_size // self.config.num_attention_heads) for i in range(self.pretraining_tp)]
                
                if past_seen_tokens > 0 and len(past_key_values.layers) > idx:
                    past_length = past_key_values.layers[idx].keys.shape[2]
                    heads_dim = self.config.num_key_value_heads // self.pretraining_tp
                    for tp in range(self.pretraining_tp):
                        key_states[tp][:, :, :past_length, :] = past_key_values.layers[idx].keys[:, (heads_dim * tp) : (heads_dim * tp + heads_dim), :, :]
                        value_states[tp][:, :, :past_length, :] = past_key_values.layers[idx].values[:, (heads_dim * tp) : (heads_dim * tp + heads_dim), :, :]
                
                past_key_value_tensors.append((key_states, value_states))

        hidden_states = self.model(
            input_ids=input_ids,
            position_ids=position_ids,
            past_key_value_tensors=past_key_value_tensors,
            cache_position=cache_position,
            start_pos=past_seen_tokens,
        )

        if past_key_values is not None:
            for idx in range(self.num_layers):
                key_states = []
                value_states = []
                for tp in range(self.pretraining_tp):
                    key_states.append(torch.ops.rpu.gather_cache_op(past_key_value_tensors[idx][0][tp], cache_position, 2))
                    value_states.append(torch.ops.rpu.gather_cache_op(past_key_value_tensors[idx][1][tp], cache_position, 2))

                cache_kwargs = {"cache_position": cache_position}
                past_key_values.update(torch.cat(key_states, dim=1), torch.cat(value_states, dim=1), idx, cache_kwargs)

        #hidden_states = outputs.last_hidden_state
        # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=past_key_values,
            hidden_states=hidden_states,
            attentions=None,
        )


class LlamaForSequenceClassification(GenericForSequenceClassification, LlamaPreTrainedModel): ...


class LlamaForQuestionAnswering(GenericForQuestionAnswering, LlamaPreTrainedModel):
    base_model_prefix = "transformer"  # For BC, where `transformer` was used instead of `model`


class LlamaForTokenClassification(GenericForTokenClassification, LlamaPreTrainedModel): ...


__all__ = [
    "LlamaForCausalLM",
    "LlamaModel",
    "LlamaPreTrainedModel",
    "LlamaForSequenceClassification",
    "LlamaForQuestionAnswering",
    "LlamaForTokenClassification",
]
