# Modifications Copyright (c) 2026 TsingMicro  Technologies Co., Ltd. 
# SPDX-License-Identifier: Apache-2.0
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
import logging
from typing import Optional, Iterable, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from transformers import Qwen2Config
from sglang.srt.server_args import get_global_server_args
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from torch_mlir.model.qwen2_model import Qwen2Model, calc_rope_weight
from torch_mlir.common.utils import add_prefix, get_layer_id, default_weight_loader
from torch_mlir.common.base_config import QuantizationConfig

logger = logging.getLogger(__name__)


class Qwen2ForCausalLM(nn.Module):
    def __init__(
        self,
        config: Qwen2Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if get_global_server_args().page_size:
            self.page_size = get_global_server_args().page_size
        else:
            self.page_size = 256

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
            self.num_kv_head_original = config.num_key_value_heads
            self.num_kv_head_replicas = self.tp_size // config.num_key_value_heads
            config.num_key_value_heads = self.tp_size

        self.total_num_kv_heads = config.num_key_value_heads
        self.kv_head_num = max(1, self.total_num_kv_heads // self.tp_size)

        self.layer_num = config.num_hidden_layers
        # self.device = "cuda" # "cpu" if using cpu

        self.config = config
        self.quant_config = quant_config
        self.model = Qwen2Model(
            config,
            quant_config=quant_config,
            prefix=add_prefix("model", prefix),
            num_kv_head_replicas=self.num_kv_head_replicas
        )
        self.num_heads = config.num_attention_heads
        self.hidden_size = config.hidden_size
        self.head_dim = self.hidden_size // self.num_heads
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # For EAGLE3 support
        self.capture_aux_hidden_states = False

        # For whether malloc in forward
        self.need_malloc_kv = True

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
        get_embedding: bool = False,
    ) -> torch.Tensor:
        input_ids = input_ids.reshape(1, -1)
        positions = positions.unsqueeze(-1)

        if self.need_malloc_kv:
            self.k_buffer = [
                [  # paged k cache:[num_blocks, total_kv_head_num, block_size, head_dim]
                    forward_batch.token_to_kv_pool.get_kv_buffer(layer_id)[0].view(
                        -1, self.total_num_kv_heads, self.page_size, self.head_dim
                    )[:, start_head : start_head + self.kv_head_num, :, :]
                    for layer_id in range(self.layer_num)
                ]
                for start_head in range(0, self.total_num_kv_heads, self.kv_head_num)
            ]
            self.v_buffer = [
                [  # paged v cache:[num_blocks, total_kv_head_num, block_size, head_dim]
                    forward_batch.token_to_kv_pool.get_kv_buffer(layer_id)[1].view(
                        -1, self.total_num_kv_heads, self.page_size, self.head_dim
                    )[:, start_head : start_head + self.kv_head_num, :, :]
                    for layer_id in range(self.layer_num)
                ]
                for start_head in range(0, self.total_num_kv_heads, self.kv_head_num)
            ]
            self.need_malloc_kv = False

        seq_lens = forward_batch.seq_lens.unsqueeze(-1)
        batch_size = forward_batch.batch_size

        # generate block tables
        max_seq_len_k = forward_batch.seq_lens_cpu.max().item()
        block_tables = forward_batch.req_to_token_pool.req_to_token[
            forward_batch.req_pool_indices, :max_seq_len_k
        ].to(torch.int64)
        if self.page_size > 1:
            strided_indices = torch.arange(
                0,
                block_tables.shape[1],
                self.page_size,
            )
            block_tables = block_tables[:, strided_indices] // self.page_size

        # generate q_start & q_len infos
        if forward_batch.forward_mode.is_decode_or_idle():
            self.cu_seqlens_q = torch.arange(0, batch_size + 1, dtype=torch.int64)
        elif forward_batch.forward_mode.is_extend_or_draft_extend_or_mixed():
            if any(forward_batch.extend_prefix_lens_cpu):
                self.cu_seqlens_q = torch.nn.functional.pad(
                    torch.cumsum(
                        forward_batch.extend_seq_lens, dim=0, dtype=torch.int64
                    ),
                    (1, 0),
                )
            else:
                self.cu_seqlens_q = torch.nn.functional.pad(
                    torch.cumsum(forward_batch.seq_lens, dim=0, dtype=torch.int64),
                    (1, 0),
                )

        q_lens = torch.zeros(
            (self.cu_seqlens_q.shape[0] - 1, 1),
            dtype=torch.int64,
            device=seq_lens.device,
        )
        for i in range(0, self.cu_seqlens_q.shape[0] - 1):
            q_lens[i, 0] = self.cu_seqlens_q[i + 1] - self.cu_seqlens_q[i]

        # generate kv save loc infos
        cache_loc = forward_batch.out_cache_loc.unsqueeze(0)

        hidden_states = self.model(
            input_ids,
            positions,
            block_tables,
            seq_lens,
            q_lens,
            cache_loc,
            self.k_buffer,
            self.v_buffer,
        )

        """Get logits from hidden_states.
        If sampled_logits_only is True, it means hidden_states only contain the
        last position (e.g., extend without input logprobs). The caller should
        guarantee the given hidden_states follow this constraint.
        """
        if forward_batch.extend_seq_lens is None:  # decode or idle
            last_index = torch.arange(0, batch_size, 1, dtype=torch.int64)
        else:
            last_index = torch.cumsum(forward_batch.extend_seq_lens, dim=0) - 1

        pruned_states = torch.ops.rpu.gather_cache_op(hidden_states, last_index, 1)

        # Compute logits for both input and sampled tokens.
        if hasattr(self.lm_head, "weight"):
            if self.tp_size > 1:
                slice = self.vocab_size // self.tp_size
                lm_head_slices = torch.ops.rpu.split_op(
                    self.lm_head.weight, slice, dim=0
                )
                lm_head_proj = [
                    F.linear(pruned_states, lm_head_slices[i]).squeeze(0)
                    for i in range(self.tp_size)
                ]
                logits = torch.ops.rpu.all_gather_op(lm_head_proj, 1)
            else:
                logits = self.lm_head(pruned_states).squeeze(0)

        # Decode mode or extend mode without return_logprob.
        return LogitsProcessorOutput(
            next_token_logits=logits,
        )

    @property
    def start_layer(self):
        return self.model.start_layer

    @property
    def end_layer(self):
        return self.model.end_layer

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            # ("qkv_proj", "q_proj", "q"),
            # ("qkv_proj", "k_proj", "k"),
            # ("qkv_proj", "v_proj", "v"),
            # ("gate_up_proj", "gate_proj", 0),
            # ("gate_up_proj", "up_proj", 1),
        ]

        params_dict = dict(self.named_parameters())

        cos, sin = calc_rope_weight(config=self.config)
        default_weight_loader(params_dict["model.rotary_emb.cos"], cos)
        default_weight_loader(params_dict["model.rotary_emb.sin"], sin)

        for name, loaded_weight in weights:
            if ((self.num_kv_head_replicas > 1) and ("k_proj" in name or "v_proj" in name)):
                if ("weight" in name):
                    split_weight = loaded_weight.view(self.num_kv_head_original, -1, self.hidden_size)
                    loaded_weight = split_weight.repeat(1, self.num_kv_head_replicas, 1).reshape(-1, self.hidden_size)
                elif ("bias" in name):
                    split_weight = loaded_weight.view(self.num_kv_head_original, -1)
                    loaded_weight = split_weight.repeat(1, self.num_kv_head_replicas).reshape(-1)

            if "Embedding" in self.config.name_or_path:
                name = add_prefix(name, "model")
            layer_id = get_layer_id(name)
            if (
                layer_id is not None
                and hasattr(self.model, "start_layer")
                and (
                    layer_id < self.model.start_layer
                    or layer_id >= self.model.end_layer
                )
            ):
                continue

            if "rotary_emb.inv_freq" in name or "projector" in name:
                continue
            if "rotary_emb.cos_cached" in name or "rotary_emb.sin_cached" in name:
                # Models trained using ColossalAI may include these tensors in
                # the checkpoint. Skip them.
                continue
            if self.config.tie_word_embeddings and "lm_head.weight" in name:
                continue
            if name.startswith("model.vision_tower") and name not in params_dict:
                continue
            # if "scale" in name:
            #     name = maybe_remap_kv_scale_name(name, params_dict)
            #     if name is None:
            #         continue
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue
                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue

                if name in params_dict.keys():
                    param = params_dict[name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)
                else:
                    logger.warning(f"Parameter {name} not found in params_dict")
