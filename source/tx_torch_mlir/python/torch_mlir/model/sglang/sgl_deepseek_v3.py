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
from transformers import DeepseekV3Config
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from torch_mlir.model.deepseek_v3_model import DeepseekV3Model, calc_rope_weight
from torch_mlir.common.utils import add_prefix, get_layer_id, default_weight_loader
from torch_mlir.common.base_config import QuantizationConfig

logger = logging.getLogger(__name__)


class DeepseekV3ForCausalLM(nn.Module):
    def __init__(
        self,
        config: DeepseekV3Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        page_size: int = None,  # Will be inferred from KV buffer
    ) -> None:
        super().__init__()
        self.page_size = page_size  # Will be set dynamically on first forward

        self.tp_size = getattr(config, "pretraining_tp", 1)
        self.layer_num = config.num_hidden_layers

        # DeepSeek V3 uses MLA (Multi-head Latent Attention)
        # Cache dimensions are different from standard attention
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.kv_lora_rank = config.kv_lora_rank

        self.config = config
        self.quant_config = quant_config
        self.model = DeepseekV3Model(
            config,
            quant_config=quant_config,
            prefix=add_prefix("model", prefix),
        )
        self.num_heads = config.num_attention_heads
        self.hidden_size = config.hidden_size
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # For EAGLE3 support
        self.capture_aux_hidden_states = False

        # For whether malloc in forward
        self.need_malloc_kv = True

    def get_kv_spec(self):
        """
        Return KV cache specification for DeepSeek V3 MLA architecture.

        MLA uses two different dimensions for K and V cache:
        - K cache (qk_rope): stores position-encoded components [qk_rope_head_dim]
        - V cache (kv_lora): stores compressed latent components [kv_lora_rank]

        This is different from standard attention where K and V have the same head_dim.
        """
        return [
            (self.qk_rope_head_dim, 1),  # K cache: (head_dim, num_kv_heads)
            (self.kv_lora_rank, 1),       # V cache: (head_dim, num_kv_heads)
        ]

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
            # Infer page_size from KV buffer shape if not set
            if self.page_size is None:
                # Get the first KV buffer to check its actual shape
                kv_buffers = forward_batch.token_to_kv_pool.get_kv_buffer(0)
                buffer_0_shape = kv_buffers[0].shape
                buffer_1_shape = kv_buffers[1].shape

                logger.info(f"KV buffer[0] (qk_rope) shape: {buffer_0_shape}, size: {kv_buffers[0].numel()}")
                logger.info(f"KV buffer[1] (kv_lora) shape: {buffer_1_shape}, size: {kv_buffers[1].numel()}")
                logger.info(f"Expected dimensions - qk_rope_head_dim: {self.qk_rope_head_dim}, kv_lora_rank: {self.kv_lora_rank}")

                # Try to get page_size from forward_batch or token_to_kv_pool
                if hasattr(forward_batch.token_to_kv_pool, 'page_size'):
                    self.page_size = forward_batch.token_to_kv_pool.page_size
                    logger.info(f"Got page_size from token_to_kv_pool: {self.page_size}")
                elif hasattr(forward_batch.token_to_kv_pool, 'block_size'):
                    self.page_size = forward_batch.token_to_kv_pool.block_size
                    logger.info(f"Got page_size from token_to_kv_pool.block_size: {self.page_size}")
                elif len(buffer_0_shape) >= 2:
                    # Infer from shape
                    if len(buffer_0_shape) == 3:
                        self.page_size = buffer_0_shape[1]  # [num_blocks, page_size, head_dim]
                    else:
                        self.page_size = 1
                    logger.info(f"Inferred page_size from buffer shape: {self.page_size}")
                else:
                    self.page_size = 1
                    logger.warning(f"Could not infer page_size, using default=1")

            # Check actual buffer dimensions
            sample_buffer_0 = forward_batch.token_to_kv_pool.get_kv_buffer(0)[0]
            sample_buffer_1 = forward_batch.token_to_kv_pool.get_kv_buffer(0)[1]

            # DeepSeek V3 MLA cache structure:
            # K cache stores position encoding: qk_rope_head_dim = 64
            # V cache stores compressed KV: kv_lora_rank = 512

            # SGLang may have allocated buffer[0] with wrong dimension (e.g., 576 = 64 + 512)
            # We need to extract the correct portion
            buffer_0_last_dim = sample_buffer_0.shape[-1]
            buffer_1_last_dim = sample_buffer_1.shape[-1]

            if buffer_0_last_dim == self.qk_rope_head_dim and buffer_1_last_dim == self.kv_lora_rank:
                # Buffers have correct dimensions
                logger.info(f"KV buffers have correct dimensions, using them directly")
                extract_k_from_buffer_0 = False
            elif buffer_0_last_dim == (self.qk_rope_head_dim + self.kv_lora_rank):
                # Buffer[0] contains both qk_rope and kv_lora, need to extract
                logger.warning(f"Buffer[0] has combined dimension {buffer_0_last_dim}, extracting qk_rope part (first {self.qk_rope_head_dim} dims)")
                extract_k_from_buffer_0 = True
            else:
                logger.error(f"Unexpected buffer dimensions: buffer[0]={buffer_0_last_dim}, buffer[1]={buffer_1_last_dim}")
                logger.error(f"Expected: buffer[0]={self.qk_rope_head_dim}, buffer[1]={self.kv_lora_rank}")
                raise ValueError(f"KV buffer dimensions mismatch")

            if len(sample_buffer_0.shape) == 3:
                logger.info("KV buffers are 3D")
                if extract_k_from_buffer_0:
                    # combined: last_dim = qk_rope_head_dim + kv_lora_rank
                    k_per_layer = [
                        forward_batch.token_to_kv_pool
                        .get_kv_buffer(layer_id)[0]
                        .narrow(-1, 0, self.qk_rope_head_dim)
                        for layer_id in range(self.layer_num)
                    ]
                    v_per_layer = [
                        forward_batch.token_to_kv_pool
                        .get_kv_buffer(layer_id)[0]
                        .narrow(-1, self.qk_rope_head_dim, self.kv_lora_rank)
                        for layer_id in range(self.layer_num)
                    ]
                else:
                    k_per_layer = [
                        forward_batch.token_to_kv_pool.get_kv_buffer(layer_id)[0]
                        for layer_id in range(self.layer_num)
                    ]
                    v_per_layer = [
                        forward_batch.token_to_kv_pool.get_kv_buffer(layer_id)[1]
                        for layer_id in range(self.layer_num)
                    ]

                self.k_buffer = [k_per_layer]
                self.v_buffer = [v_per_layer]

            else:
                logger.error(f"Unexpected buffer shape rank: {len(sample_buffer_0.shape)}")
                raise ValueError(f"KV buffer must be 3D, got shape {sample_buffer_0.shape}")

            logger.info(f"K buffer[0][0] shape: {self.k_buffer[0][0].shape}")
            logger.info(f"V buffer[0][0] shape: {self.v_buffer[0][0].shape}")

            self.need_malloc_kv = False

        seq_lens = forward_batch.seq_lens.unsqueeze(-1)
        batch_size = forward_batch.batch_size

        # Generate block tables
        max_seq_len_k = forward_batch.seq_lens_cpu.max().item()
        block_tables = forward_batch.req_to_token_pool.req_to_token[
            forward_batch.req_pool_indices, :max_seq_len_k
        ].to(torch.int64)
        if self.page_size > 1:
            strided_indices = torch.arange(
                0,
                block_tables.shape[1],
                self.page_size,
                device=block_tables.device,
            )
            block_tables = block_tables[:, strided_indices] // self.page_size

        # Generate q_start & q_len infos
        if forward_batch.forward_mode.is_decode_or_idle():
            self.cu_seqlens_q = torch.arange(0, batch_size + 1, dtype=torch.int64, device=seq_lens.device)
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

        # Generate q_lens from cu_seqlens_q using vectorized operation
        # q_lens[i] = cu_seqlens_q[i+1] - cu_seqlens_q[i]
        q_lens = (self.cu_seqlens_q[1:] - self.cu_seqlens_q[:-1]).unsqueeze(-1)

        # Generate kv save loc infos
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

        # Get logits for last token in each sequence
        if not get_embedding:
            last_index = self.cu_seqlens_q[1:] - 1
            last_hidden = torch.ops.rpu.gather_cache_op(hidden_states, last_index, 1)
            logits = self.lm_head(last_hidden).squeeze(0)
            return LogitsProcessorOutput(
                next_token_logits=logits,
            )
        else:
            return hidden_states

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        # Convert to list to allow multiple iterations
        weights_list = list(weights)

         # Get all parameters of DeepseekV3ForCausalLM (includes lm_head)
        params_dict = dict(self.named_parameters())

        # Load weights into the model (DeepseekV3Model)
        loaded_params = self.model.load_weights(weights_list, params_dict)

        # Load remaining parameters (e.g., lm_head) that weren't loaded by model.load_weights
        for name, loaded_weight in weights_list:
            # Skip if already loaded by model.load_weights
            if name in loaded_params:
                continue

            # Handle tie_word_embeddings case
            if self.config.tie_word_embeddings and "lm_head.weight" in name:
                # Share weights with embedding
                continue

            # Load parameter if it exists in this model
            if name in params_dict.keys():
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                try:
                    weight_loader(param, loaded_weight)
                    loaded_params.add(name)
                    # logger.info(f"Loaded parameter: {name}")
                except Exception as e:
                    logger.error(f"Error loading weight for parameter '{name}': {e}")
                    raise
