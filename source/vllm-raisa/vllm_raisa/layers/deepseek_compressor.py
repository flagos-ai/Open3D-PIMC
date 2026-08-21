# Copyright (c) 2026 TsingMicro Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# This project includes works from the vLLM project.
# vLLM
# Copyright 2023 The vLLM team.
# Copyright 2025 The vLLM team.
# Copyright contributors to the vLLM project
# This product is published at
# https://github.com/vllm-project/vllm
"""
PyTorch reference implementation of the DeepSeek V4 compressor forward
(sparse attention path: head_dim=512, nope=448 FP8 UE8M0 + rope=64 bf16).

Prefill: the sliding window is sliced directly from the kv/score GEMM output
tensors (no state_cache round-trip). The state_cache write still happens
so that subsequent decode steps can access past positions.

Decode: the window extends backward into positions from previous steps, so we
gather from the paged state_cache.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.deepseek_compressor import (
    CompressorStateCache,
    DeepseekCompressor,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import MergedColumnParallelLinear
from vllm.platforms import current_platform


def _quantize_and_write_cache(
    self,
    normed_rotated: torch.Tensor,  # [head_dim] fp32
    kv_cache: torch.Tensor,        # [num_blocks, kv_block_size, ...]
    kv_block_idx: int,
    kv_pos_in_block: int,
) -> None:
    """FP8 UE8M0 quantize nope + write rope + scales to KV cache."""
    normed_rotated = normed_rotated.to(torch.bfloat16)
    nope = normed_rotated[:self.nope_head_dim]
    rope = normed_rotated[self.nope_head_dim:]

    kv_quant, kv_scale = torch.ops.raisa.n3d_act_quant(
        nope, block_size=self._quant_block, round_scale=True, inplace=False,
    )

    kv_cache_flat = kv_cache.view(-1)
    block_stride = kv_cache.stride(0)
    block_size = kv_cache.shape[1]

    token_base = kv_block_idx * block_stride + kv_pos_in_block * self._token_stride
    kv_cache_flat[token_base:token_base + self.nope_head_dim] = kv_quant.view(torch.uint8)
    kv_cache_flat[token_base + self.nope_head_dim:
                  token_base + self.nope_head_dim + self.rope_head_dim * 2] = \
        rope.view(torch.int16).view(torch.uint8)

    scale_base = (kv_block_idx * block_stride
                  + block_size * self._token_stride
                  + kv_pos_in_block * self._scale_dim)
    kv_cache_flat[scale_base:scale_base + self._scale_dim] = kv_scale.view(torch.uint8)


class RaisaDeepseekCompressor(DeepseekCompressor):

    def __init__(
        self,
        vllm_config: VllmConfig,
        compress_ratio: int,
        hidden_size: int,
        head_dim: int,
        rotate: bool = False,
        prefix: str = "",
        k_cache_prefix: str = "",
        use_fp4_cache: bool = False,
    ):
        super().__init__()
        self.compress_ratio = compress_ratio
        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.rotate = rotate
        self.prefix = prefix
        self.k_cache_prefix = k_cache_prefix
        self.use_fp4_cache = use_fp4_cache

        config = vllm_config.model_config.hf_config
        self.rope_head_dim = config.qk_rope_head_dim
        self.nope_head_dim = self.head_dim - self.rope_head_dim
        self.rms_norm_eps = config.rms_norm_eps
        self.device = current_platform.device_type
        self.max_num_reqs = vllm_config.scheduler_config.max_num_seqs
        self.max_model_len = vllm_config.model_config.max_model_len

        self.overlap = compress_ratio == 4
        self.coff = 1 + self.overlap

        state_dtype = torch.float32
        self.ape = nn.Parameter(
            torch.ops.raisa.n3d_empty(
                (compress_ratio, self.coff * self.head_dim),
                dtype=state_dtype,
                shard_layout=2,#ape shape is [compress_ratio, head_dim], may other layout?
            ),
            requires_grad=False,
        )

        self.fused_wkv_wgate = MergedColumnParallelLinear(
            self.hidden_size,
            [self.coff * self.head_dim, self.coff * self.head_dim],
            bias=False,
            return_bias=False,
            quant_config=None,
            disable_tp=True,
            prefix=f"{prefix}.fused_wkv_wgate",
        )
        self.norm = RMSNorm(self.head_dim, self.rms_norm_eps)

        self.state_cache = CompressorStateCache(
            state_dim=2 * self.coff * self.head_dim,
            dtype=state_dtype,
            compress_ratio=compress_ratio,
            prefix=f"{prefix}.state_cache",
        )

        self._static_forward_context = (
            vllm_config.compilation_config.static_forward_context
        )

        if self.head_dim != 512:
            raise NotImplementedError(
                f"RaisaDeepseekCompressor only supports head_dim=512 "
                f"(sparse_attn path), got head_dim={self.head_dim}"
            )
        self._quant_block = 64
        self._token_stride = self.nope_head_dim + self.rope_head_dim * 2
        self._scale_dim = self.nope_head_dim // 64 + 1

    def forward(
        self,
        kv_score: torch.Tensor,  # [num_tokens, 2 * coff * head_dim] bf16
        positions: torch.Tensor,  # [num_tokens]
        rotary_emb: nn.Module,
    ) -> None:
        attn_metadata = get_forward_context().attn_metadata
        if not isinstance(attn_metadata, dict):
            return

        compress_ratio = self.compress_ratio
        overlap = self.overlap
        coff = self.coff
        rms_norm_eps = self.rms_norm_eps
        state_width = coff * self.head_dim

        # Step 0: split fused GEMM output
        kv, score = kv_score.split([state_width, state_width], dim=-1)

        state_metadata = attn_metadata[self.state_cache.prefix]
        token_to_req_indices = state_metadata.token_to_req_indices
        slot_mapping = state_metadata.slot_mapping
        block_table = state_metadata.block_table
        block_size = state_metadata.block_size
        state_cache = self.state_cache.kv_cache

        # Step 1: save partial states into state_cache
        valid_mask = slot_mapping >= 0
        valid_indices = valid_mask.nonzero(as_tuple=False).squeeze(-1)
        if valid_indices.numel() > 0:
            valid_slots = slot_mapping[valid_indices]
            blk_idx = valid_slots // block_size
            pos_in_blk = valid_slots % block_size

            kv_valid = kv[valid_indices].to(torch.float32)
            score_valid = score[valid_indices].to(torch.float32)
            ape_add = self.ape[positions[valid_indices] % compress_ratio]

            state_cache[blk_idx, pos_in_blk, :state_width] = kv_valid
            state_cache[blk_idx, pos_in_blk, state_width:] = score_valid + ape_add

        # Step 2: compress boundary tokens
        boundary_mask = ((positions + 1) % compress_ratio == 0) & valid_mask
        boundary_indices = boundary_mask.nonzero(as_tuple=False).squeeze(-1)
        if boundary_indices.numel() == 0:
            return

        # per-request start: token_to_req_indices changes at each boundary
        boundaries = token_to_req_indices[1:] != token_to_req_indices[:-1]
        req_start_idx = torch.cat([
            torch.zeros(1, dtype=torch.int32, device=positions.device),
            boundaries.nonzero(as_tuple=False).squeeze(-1) + 1,
        ])
        req_first_pos = positions[req_start_idx]

        k_cache_metadata = attn_metadata[self.k_cache_prefix]
        kv_slot_mapping = k_cache_metadata.slot_mapping
        kv_cache = self._static_forward_context[self.k_cache_prefix].kv_cache
        window_size = (1 + int(overlap)) * compress_ratio

        # precompute per-boundary-token values
        kv_blk_b = kv_slot_mapping[boundary_indices] // kv_cache.shape[1]
        kv_pos_b = kv_slot_mapping[boundary_indices] % kv_cache.shape[1]
        pos_b = positions[boundary_indices]
        compressed_pos_b = (pos_b // compress_ratio) * compress_ratio
        req_idx_b = token_to_req_indices[boundary_indices]

        kv_f32 = kv.to(torch.float32)
        score_f32 = score.to(torch.float32)

        for b_idx in range(boundary_indices.shape[0]):
            position = pos_b[b_idx].item()
            req_idx = req_idx_b[b_idx].item()
            cp = compressed_pos_b[b_idx].item()
            kv_blk = kv_blk_b[b_idx].item()
            kv_pos = kv_pos_b[b_idx].item()

            # 2a. sliding window
            start = max(position - window_size + 1, 0)
            window_positions = torch.arange(start, position + 1,
                                            dtype=torch.int32, device=positions.device)

            # 2b. gather rows
            req_start = req_start_idx[req_idx].item()
            req_first = req_first_pos[req_idx].item()
            if start >= req_first:
                # prefill: slice directly from GEMM output
                batch_indices = req_start + (window_positions - req_first)
                kv_rows = kv_f32[batch_indices]
                score_rows = score_f32[batch_indices]
                score_rows = score_rows + self.ape[window_positions % compress_ratio]
            else:
                # decode: paged gather from state_cache
                win_blk_nums = block_table[req_idx, window_positions // block_size]
                win_blk_offs = window_positions % block_size
                rows = state_cache[win_blk_nums, win_blk_offs]
                kv_rows = rows[:, :state_width]
                score_rows = rows[:, state_width:]

            # 2c. slice head_dim views
            if overlap:
                kv_window = torch.cat([
                    kv_rows[:compress_ratio, :self.head_dim],
                    kv_rows[compress_ratio:, self.head_dim:2 * self.head_dim],
                ])
                score_window = torch.cat([
                    score_rows[:compress_ratio, state_width:state_width + self.head_dim],
                    score_rows[compress_ratio:, state_width + self.head_dim:state_width + 2 * self.head_dim],
                ])
            else:
                kv_window = kv_rows[:, :self.head_dim]
                score_window = score_rows[:, state_width:state_width + self.head_dim]

            # 2d. softmax compress
            compressed_kv = (kv_window * torch.softmax(score_window, dim=0)).sum(dim=0)

            # 2e. RMSNorm
            normed = F.rms_norm(
                compressed_kv.unsqueeze(0), [self.head_dim], self.norm.weight, rms_norm_eps,
            ).squeeze(0)

            # 2f. GPT-J RoPE on last rope_head_dim elements
            normed_rotated, _ = rotary_emb(
                torch.tensor([cp], device=normed.device),
                normed.unsqueeze(0), None,
            )
            normed_rotated = normed_rotated.squeeze(0)

            # 2g. FP8 quant + write to KV cache
            _quantize_and_write_cache(self, normed_rotated, kv_cache, kv_blk, kv_pos)
