# Modifications Copyright (c) 2026 TsingMicro  Technologies Co., Ltd. 
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from
# https://github.com/zai-org/ChatGLM2-6B
"""Inference-only ChatGLM model compatible with THUDM weights."""
import json
from collections.abc import Iterable
from itertools import islice
from typing import Optional, Union, Tuple, List, Set

import torch
from torch import nn
import torch.nn.functional as F

from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
from transformers import PretrainedConfig

from torch_mlir.common.utils import (extract_layer_index, get_layer_id,
                                     add_prefix, make_layers,
                                     default_weight_loader, WeightLoader)
from torch_mlir.common.base_config import QuantizationConfig
from torch_mlir.model.tx8_quant import TXQuantConfig, TxLinear
from torch_mlir.model.llama_model import TxLlamaMLP
from torch_mlir.model.qwen2_model import TxRMSNorm

import logging
logger = logging.getLogger(__name__)

class TxGlmRotaryEmbedding(nn.Module):
    def __init__(self, config: PretrainedConfig, rotary_dim, device=None):
        super().__init__()
        self.config = config
        self.rotary_dim = rotary_dim
        max_position_embeddings = getattr(config, "seq_length", 8192)
        self.max_seq_len_cached = max_position_embeddings
        self.original_max_seq_len = max_position_embeddings
        self.cos = nn.Parameter(torch.ones([self.original_max_seq_len, rotary_dim]))
        self.sin = nn.Parameter(torch.ones([self.original_max_seq_len, rotary_dim]))

    def forward(self):
        return self.cos, self.sin

    def calc_rope_weight(self, device=None):
        base = self.config.rope_ratio * 10000
        inv_freq = 1.0 / (base**(torch.arange(
            0, self.rotary_dim, 2, dtype=torch.float) / self.rotary_dim))
        attention_scaling = 1.0
        original_inv_freq = inv_freq

        position_ids = torch.arange(self.max_seq_len_cached, device=device, dtype=inv_freq.dtype)
        position_ids = position_ids[None, :]

        inv_freq_expanded = inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        position_ids_expanded = position_ids[:, None, :].float()

        freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)[0]
        return emb.cos() * attention_scaling, emb.sin() * attention_scaling



class GLMAttention(nn.Module):

    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        tp_size: int = 1,
        layer_id: int = 0,
    ):
        super().__init__()
        self.tp_size = tp_size
        self.layer_id = layer_id
        self.hidden_size = config.hidden_size
        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % tp_size == 0
        self.multi_query_attention = config.multi_query_attention
        self.total_num_kv_heads = (config.multi_query_group_num
                                   if config.multi_query_attention else
                                   config.num_attention_heads)
        if self.total_num_kv_heads >= tp_size:
            # Number of KV heads is greater than TP size, so we partition
            # the KV heads across multiple tensor parallel GPUs.
            assert self.total_num_kv_heads % tp_size == 0
        else:
            # Number of KV heads is less than TP size, so we replicate
            # the KV heads across multiple tensor parallel GPUs.
            assert tp_size % self.total_num_kv_heads == 0
        self.head_dim = config.hidden_size // self.total_num_heads
        self.scaling = self.head_dim**-0.5

        self.num_heads = self.total_num_heads
        self.num_kv_heads = self.total_num_kv_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.q_slicing = (self.total_num_heads * self.head_dim) // self.tp_size
        self.kv_slicing = (self.total_num_kv_heads * self.head_dim) // self.tp_size

        self.q_proj = TxLinear(
            self.hidden_size, self.q_size,
            bias=config.add_bias_linear or config.add_qkv_bias,
            quant_config=quant_config,
            pretraining_tp=self.tp_size, tp_dim=0,
            prefix=add_prefix("q_proj", prefix)
        )
        self.k_proj = TxLinear(
            self.hidden_size, self.kv_size,
            bias=config.add_bias_linear or config.add_qkv_bias,
            quant_config=quant_config,
            pretraining_tp=self.tp_size, tp_dim=0,
            prefix=add_prefix("k_proj", prefix)
        )
        self.v_proj = TxLinear(
            self.hidden_size, self.kv_size,
            bias=config.add_bias_linear or config.add_qkv_bias,
            quant_config=quant_config,
            pretraining_tp=self.tp_size, tp_dim=0,
            prefix=add_prefix("v_proj", prefix)
        )
        self.o_proj = TxLinear(
            self.total_num_heads * self.head_dim, self.hidden_size,
            bias=config.add_bias_linear,
            quant_config=quant_config,
            pretraining_tp=self.tp_size, tp_dim=1,
            prefix=add_prefix("o_proj", prefix)
        )


        # https://huggingface.co/zai-org/chatglm3-6b-32k/blob/e210410255278dd9d74463cf396ba559c0ef801c/modeling_chatglm.py#L141
        self.rope_ratio = getattr(config, "rope_ratio", 1.0)
        self.max_positions = getattr(config, "seq_length", 8192)
        # NOTE: zai-org/cogagent-9b-20241220 uses original_rope=False,
        # which is equivalent to is_neox_style=True
        self.is_neox_style = not config.original_rope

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


class GLMMLP(TxLlamaMLP):
    pass


class GLMBlock(nn.Module):
    """A single transformer layer.

    Transformer layer takes input with size [s, b, h] and returns an
    output of the same size.
    """

    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        tp_size: int = 1,
        prefix: str = "",
    ):
        super().__init__()

        self.layer_id = extract_layer_index(prefix)
        self.tp_size = tp_size
        self.hidden_size = config.hidden_size

        self.apply_residual_connection_post_layernorm = (
            config.apply_residual_connection_post_layernorm)

        self.fp32_residual_connection = config.fp32_residual_connection

        # Layernorm on the input data.
        self.input_layernorm = TxRMSNorm(config.hidden_size,
                                         eps=config.layernorm_epsilon)

        # Self attention.
        self.self_attention = GLMAttention(config,
                                           quant_config,
                                           prefix=f"{prefix}.self_attention",
                                           tp_size=self.tp_size,
                                           layer_id=self.layer_id)
        self.hidden_dropout = config.hidden_dropout

        # Layernorm on the attention output
        self.post_attention_layernorm = TxRMSNorm(
            config.hidden_size, eps=config.layernorm_epsilon)

        # MLP
        self.mlp = GLMMLP(
            hidden_size=self.hidden_size,
            intermediate_size=config.ffn_hidden_size,
            hidden_act="silu",
            quant_config=quant_config,
            bias=config.add_bias_linear,
            prefix=add_prefix("mlp", prefix),
            tp_size=self.tp_size,
        )

    def forward(
        self,
        position_embeddings: torch.Tensor,
        hidden_states: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        q_lens: torch.Tensor,
        cache_loc: torch.Tensor,
        k_buffer: List[List[torch.Tensor]],
        v_buffer: List[List[torch.Tensor]],
    ) -> torch.Tensor:
        # hidden_states: [num_tokens, h]
        # Layer norm at the beginning of the transformer layer.
        layernorm_output = self.input_layernorm(hidden_states)
        # Self attention.
        attention_output = self.self_attention(
            position_embeddings=position_embeddings,
            hidden_states=hidden_states,
            block_tables=block_tables,
            seq_lens=seq_lens,
            q_lens=q_lens,
            cache_loc=cache_loc,
            k_buffer=k_buffer,
            v_buffer=v_buffer)

        # Residual connection.
        if self.apply_residual_connection_post_layernorm:
            residual = layernorm_output
        else:
            residual = hidden_states

        layernorm_input = residual + attention_output

        # Layer norm post the self attention.
        layernorm_output = self.post_attention_layernorm(layernorm_input)

        # Second residual connection.
        if self.apply_residual_connection_post_layernorm:
            residual = layernorm_output
        else:
            residual = layernorm_input

        output = self.mlp(layernorm_output) + residual

        return output


class GLMTransformer(nn.Module):
    """Transformer class."""

    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        tp_size: int = 1,
        prefix: str = "",
    ):
        super().__init__()
        self.post_layer_norm = config.post_layer_norm

        # Number of layers.
        self.num_hidden_layers = config.num_hidden_layers

        # Transformer layers.
        self.start_layer, self.end_layer, self.layers = make_layers(
            self.num_hidden_layers,
            lambda prefix: GLMBlock(
                config, quant_config, tp_size=tp_size, prefix=prefix),
            prefix=f"{prefix}.layers",
        )

        if self.post_layer_norm:
            # Final layer norm before output.
            self.final_layernorm = TxRMSNorm(
                config.hidden_size, eps=config.layernorm_epsilon)

        head_dim = getattr(config, "head_dim",
                           config.hidden_size // config.num_attention_heads)
        self.rotary_emb = TxGlmRotaryEmbedding(config=config, rotary_dim=head_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor, # [sum_q_lens, 1]
        block_tables: torch.Tensor, # [batch_num, block_num]
        seq_lens: torch.Tensor,     # [batch_num, 1]
        q_lens: torch.Tensor,       # [batch_num, 1]
        cache_loc: torch.Tensor,    # [1, sum_q_lens]
        k_buffer: List[List[torch.Tensor]],
        v_buffer: List[List[torch.Tensor]],
    ) -> torch.Tensor:

        cos, sin = self.rotary_emb.forward()
        cos = torch.ops.rpu.gather_cache_op(cos, position_ids, 0)
        sin = torch.ops.rpu.gather_cache_op(sin, position_ids, 0)
        position_embeddings = (cos, sin)

        for layer in islice(self.layers, self.start_layer, self.end_layer):
            hidden_states = layer(
                position_embeddings=position_embeddings,
                hidden_states=hidden_states,
                block_tables=block_tables,
                seq_lens=seq_lens,
                q_lens=q_lens,
                cache_loc=cache_loc,
                k_buffer=k_buffer,
                v_buffer=v_buffer,
            )

        # Final layer norm.
        if self.post_layer_norm:
            hidden_states = self.final_layernorm(hidden_states)

        return hidden_states


#@support_torch_compile
class ChatGLMModel(nn.Module):
    def __init__(self, config,
                 quant_config: Optional[QuantizationConfig] = None,
                 tp_size=1, prefix: str = "",
                 num_kv_head_replicas: int = 1):
        super().__init__()

        self.config = config
        self.quant_config = quant_config

        self.embedding = nn.Embedding(config.padded_vocab_size,
                                      config.hidden_size,
                                      config.pad_token_id)

        self.num_hidden_layers = config.num_hidden_layers
        self.multi_query_group_num = config.multi_query_group_num
        self.kv_channels = config.kv_channels
        self.num_kv_head_replicas = num_kv_head_replicas
        self.num_kv_head_original = config.multi_query_group_num // num_kv_head_replicas
        self.encoder = GLMTransformer(config,
                                      quant_config,
                                      tp_size=tp_size,
                                      prefix=f"{prefix}.encoder")

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,    # [1, sum_q_lens]
        positions: torch.Tensor,    # [sum_q_lens, 1]
        block_tables: torch.Tensor, # [batch_num, block_num]
        seq_lens: torch.Tensor,     # [batch_num, 1]
        q_lens: torch.Tensor,       # [batch_num, 1]
        cache_loc: torch.Tensor,    # [1, sum_q_lens]
        k_buffer: List[List[torch.Tensor]],
        v_buffer: List[List[torch.Tensor]],
    ) -> torch.Tensor:

        hidden_states = self.get_input_embeddings(input_ids)

        # Run encoder.
        hidden_states = self.encoder(
            hidden_states=hidden_states,
            position_ids=positions,
            block_tables=block_tables,
            seq_lens=seq_lens,
            q_lens=q_lens,
            cache_loc=cache_loc,
            k_buffer=k_buffer,
            v_buffer=v_buffer,
        )

        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]],
                     params_dict = None) -> set[str]:
        params_mapping = [
            # (param_key,                weight_key,             is_shard, shard_id)
            ("embedding",                "",                               False, 0),
            ("final_layernorm",          "",                               False, 0),
            ("input_layernorm",          "",                               False, 0),
            ("post_attention_layernorm", "",                               False, 0),
            ("self_attention.q_proj",    "self_attention.query_key_value", True,  0),
            ("self_attention.k_proj",    "self_attention.query_key_value", True,  1),
            ("self_attention.v_proj",    "self_attention.query_key_value", True,  2),
            ("self_attention.o_proj",    "self_attention.dense",           False, 0),
            ("mlp.gate_proj",            "mlp.dense_h_to_4h",              True,  0),
            ("mlp.up_proj",              "mlp.dense_h_to_4h",              True,  1),
            ("mlp.down_proj",            "mlp.dense_4h_to_h",              False, 0),
            ("lm_head",                  "output_layer",                   False, 0),
        ]
        if params_dict is None:
            params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()

        cos, sin = self.encoder.rotary_emb.calc_rope_weight()
        for p_name in params_dict.keys():
            if "rotary_emb.cos" in p_name:
                default_weight_loader(params_dict[p_name], cos)
                loaded_params.add(p_name)
            elif "rotary_emb.sin" in p_name:
                default_weight_loader(params_dict[p_name], sin)
                loaded_params.add(p_name)

        for name, loaded_weight in weights:
            if "inv_freq" in name:
                continue

            layer_id = get_layer_id(name)
            if (
                layer_id is not None
                and (
                    layer_id < self.encoder.start_layer
                    or layer_id >= self.encoder.end_layer
                )
            ):
                continue

            #print(f"{name}:{loaded_weight.shape}", flush=True)
            shard = []
            for (param_key, weight_key, is_shard, shard_id) in params_mapping:
                if weight_key == "":
                    weight_key = param_key
                if weight_key not in name:
                    continue
                for p_name in params_dict.keys():
                    if (((("." + str(layer_id) + "." + param_key) in p_name) or
                         (layer_id is None and param_key in p_name))
                        and p_name[p_name.rfind("."):-1] == name[name.rfind("."):-1]):
                        #print(f"{p_name}:{params_dict[p_name].shape}", flush=True)
                        shard.append((p_name, is_shard, shard_id))

            sharded_dim = 0
            for p_name, is_shard, shard_id in shard:
                w = loaded_weight
                if is_shard:
                    dims = [1, 1]
                    i = 0
                    shard_axis = 0
                    p_shape = params_dict[p_name].shape
                    for axis in range(len(p_shape)):
                        if p_shape[axis] != loaded_weight.shape[axis]:
                            shard_axis = axis
                            i = 1
                        else:
                            dims[i] *= p_shape[axis]
                    w = loaded_weight.view(dims[0], -1, dims[1])
                    w = w[:, sharded_dim:sharded_dim+p_shape[shard_axis], :].view(p_shape)
                    sharded_dim += p_shape[shard_axis]

                if ((self.num_kv_head_replicas > 1) and ("k_proj" in p_name or "v_proj" in p_name)):
                    if ("weight" in p_name):
                        split_weight = w.view(self.num_kv_head_original, -1, self.hidden_size)
                        w = split_weight.repeat(1, self.num_kv_head_replicas, 1).reshape(-1, self.hidden_size)
                    elif ("bias" in p_name):
                        split_weight = w.view(self.num_kv_head_original, -1)
                        w = split_weight.repeat(1, self.num_kv_head_replicas).reshape(-1)

                if (self.quant_config is not None and
                    (scale_name := self.quant_config.get_cache_scale(p_name))):
                    # Loading kv cache quantization scales
                    param = params_dict[scale_name]
                    weight_loader = getattr(param, "weight_loader",
                                            default_weight_loader)
                    w = (w if w.dim() == 0 else w[0])
                    weight_loader(param, w)
                    loaded_params.add(scale_name)
                    continue

                param = params_dict[p_name]
                weight_loader = getattr(param, "weight_loader",
                                        default_weight_loader)
                #print(f"load:{w.shape} to {param.shape} {p_name}")
                weight_loader(param, w)
                loaded_params.add(p_name)

        #print(f"loaded_params:\n{loaded_params}")
        #for p_name in params_dict.keys():
        #    print(f"{p_name}:{params_dict[p_name].shape}")
        if loaded_params != set(params_dict.keys()):
            print(f"Error: some params has not loaded:\
                  {set(params_dict.keys()) - (set(params_dict.keys()) & loaded_params)}")
        return loaded_params

# only used for captrue fx graph of chatglm
class ChatGLMGraph(nn.Module):
    def __init__(
        self,
        config,
        model_path: str,
        tp_size: int = 1,
        prefix: str = "",
    ) -> None:
        super().__init__()

        self.config = config
        self.model_path = model_path

        quant_config = None
        if getattr(config, "quantization_config", {}):
            hf_quant_config = getattr(config, "quantization_config")
            if hf_quant_config.get("quant_method") == "txquant":
                quant_config = TXQuantConfig.from_config(hf_quant_config)

        self.vocab_size = config.vocab_size
        self.tp_size = tp_size
        if config.multi_query_group_num >= self.tp_size:
            # Number of KV heads is greater than TP size, so we partition
            # the KV heads across multiple tensor parallel GPUs.
            assert config.multi_query_group_num % self.tp_size == 0
            self.num_kv_head_replicas = 1
        else:
            # Number of KV heads is less than TP size, so we replicate
            # the KV heads across multiple tensor parallel GPUs.
            assert self.tp_size % config.multi_query_group_num == 0
            self.num_kv_head_replicas = self.tp_size // config.multi_query_group_num
            config.multi_query_group_num = self.tp_size

        self.model = ChatGLMModel(
            config, quant_config=quant_config,
            tp_size=self.tp_size,
            prefix=add_prefix("model", prefix),
            num_kv_head_replicas=self.num_kv_head_replicas
        )
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        self.weight_loader = WeightLoader(self.config, self.model_path,
                                          self.model.encoder.start_layer,
                                          self.model.encoder.end_layer)
        self.load_weights_and_postprocess()

    def load_weights_and_postprocess(self):
        weights_iterator = self.weight_loader.get_weights_iterator()
        params_dict = dict(self.named_parameters())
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
    ) -> Tuple[torch.Tensor, torch.Tensor,
               List[List[torch.Tensor]],
               List[List[torch.Tensor]]]:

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
            lm_head_slices = torch.ops.rpu.split_op(self.lm_head.weight, slice, dim=0)
            lm_head_proj = [F.linear(pruned_states, lm_head_slices[i]).squeeze(0)
                            for i in range(self.tp_size)]
            logits = torch.ops.rpu.all_gather_op(lm_head_proj, 1)
        else:
            logits = self.lm_head(pruned_states).squeeze(0)
        token_id = torch.argmax(logits, dim=1, keepdim=True)

        return logits, token_id, k_buffer, v_buffer


