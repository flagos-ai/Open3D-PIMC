# Copyright (c) 2026 TsingMicro Technologies Co., Ltd. All rights reserved.
# This project includes works from the vLLM project.
# vLLM
# Copyright 2023 The vLLM team.
# Copyright 2025 The vLLM team.
# Copyright contributors to the vLLM project
# This product is published at
# https://github.com/vllm-project/vllm
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""
TXDA-specific fallback implementations for compute kernels.
Internal computation uses CPU (numpy); tensor parameters stay on TXDA device.
"""

from collections.abc import Callable

import numpy as np
import torch


class _FuncWrapper:
    """Wraps a function so it can be called with the triton-like
    grid syntax: kernel[grid](*args)."""

    def __init__(self, func: Callable) -> None:
        self.func = func

    def __getitem__(self, *args, **kwargs) -> Callable:
        return self.func


def _compute_slot_mapping_kernel_impl(
    num_tokens: int,
    max_num_tokens: int,
    query_start_loc: torch.Tensor,  # [num_reqs + 1], int32
    positions: torch.Tensor,  # [num_tokens], int64
    block_table: torch.Tensor,  # [max_num_reqs, max_num_blocks_per_req], int32
    block_table_stride: int,  # max_num_blocks_per_req
    block_size: int,
    slot_mapping: torch.Tensor,  # [max_num_tokens], int64
    TOTAL_CP_WORLD_SIZE: int,
    TOTAL_CP_RANK: int,
    CP_KV_CACHE_INTERLEAVE_SIZE: int,
    PAD_ID: int,
    BLOCK_SIZE: int,
) -> None:
    assert TOTAL_CP_WORLD_SIZE == 1, "Context Parallelism is not supported on TXDA."
    if num_tokens == 0:
        return

    # Pull TXDA tensors to CPU, compute with numpy, write result back.
    # Same logic as tx8-master / main:
    #   slot = block_table[req_idx, pos // block_size] * block_size + pos % block_size

    qsl = query_start_loc.cpu().numpy()
    num_reqs = qsl.shape[0] - 1
    # e.g. qsl=[0, 3, 5] → req_indices=[0, 0, 0, 1, 1]
    req_indices = np.repeat(np.arange(num_reqs, dtype=np.int32),
                            np.diff(qsl[:num_reqs + 1]))

    pos = positions.cpu().numpy()[:num_tokens]
    bt = block_table.cpu().numpy()

    block_table_indices = req_indices * block_table_stride + pos // block_size
    block_numbers = bt.ravel()[block_table_indices]
    block_offsets = pos % block_size

    result = block_numbers * block_size + block_offsets
    slot_mapping[:num_tokens] = torch.from_numpy(result).to(slot_mapping.device)


compute_slot_mapping_kernel = _FuncWrapper(_compute_slot_mapping_kernel_impl)


def _compute_prefill_metadata_kernel_impl(
    prefill_gather_lens,  # output [num_prefills], int32
    seq_lens,             # [num_reqs]
    query_start_loc,      # [num_reqs + 1]
    num_prefills,
    num_decodes,
    window_size,
    BLOCK_SIZE: int = 0,  # triton constexpr, ignored
) -> None:
    """CPU/numpy port of sparse_swa._compute_prefill_metadata_kernel.

    gather_len = query_len + min(prefix_len, window_size - 1)
    """
    if num_prefills == 0:
        return
    sl = seq_lens.cpu().numpy()[num_decodes:num_decodes + num_prefills]
    qsl = query_start_loc.cpu().numpy()[
        num_decodes:num_decodes + num_prefills + 1]
    query_len = qsl[1:] - qsl[:-1]
    prefix_len = sl - query_len
    gather_len = query_len + np.minimum(prefix_len, window_size - 1)
    prefill_gather_lens.copy_(
        torch.from_numpy(gather_len.astype(np.int32)).to(
            prefill_gather_lens.device))


compute_prefill_metadata_kernel = _FuncWrapper(
    _compute_prefill_metadata_kernel_impl)


def _compute_swa_indices_and_lens_kernel_impl(
    swa_indices,          # [num_decode_tokens, window_size]
    swa_indices_stride,   # row stride (in elements)
    swa_lens,             # [num_decode_tokens]
    window_size,
    query_start_loc,      # [num_reqs + 1]
    seq_lens,             # [num_reqs]
    token_to_req_indices,  # [num_tokens]
    is_valid_token,       # [num_tokens], bool
    block_table,          # [num_reqs, max_blocks_per_req]
    block_table_stride,   # max_blocks_per_req
    block_size,
    TRITON_BLOCK_SIZE: int = 0,  # ignored
) -> None:
    """CPU/numpy port of sparse_swa._compute_swa_indices_and_lens_kernel.

    NOTE: currently exercised only on the decode path; prefill-only steps
    (num_decode_tokens == 0) skip this entirely via the builder.
    """
    num_tokens = is_valid_token.shape[0]
    if num_tokens == 0:
        return
    ivt = is_valid_token.cpu().numpy()
    t2r = token_to_req_indices.cpu().numpy()
    qsl = query_start_loc.cpu().numpy()
    sl = seq_lens.cpu().numpy()
    bt = block_table.cpu().numpy()
    swa_lens_cpu = swa_lens.cpu().numpy()
    swa_idx_cpu = swa_indices.cpu().numpy()

    for token_idx in range(num_tokens):
        if not ivt[token_idx]:
            swa_lens_cpu[token_idx] = 0
            continue
        req_idx = t2r[token_idx]
        query_start = qsl[req_idx]
        query_end = qsl[req_idx + 1]
        query_len = query_end - query_start
        seq_len = sl[req_idx]
        prefix_len = seq_len - query_len

        pos = prefix_len + token_idx - query_start
        start_pos = max(pos - window_size + 1, 0)
        end_pos = pos + 1
        swa_len = end_pos - start_pos
        swa_lens_cpu[token_idx] = swa_len

        for i in range(window_size):
            if i >= swa_len:
                swa_idx_cpu[token_idx, i] = -1
                continue
            pos_offset = start_pos + i
            block_number = bt[req_idx, pos_offset // block_size]
            block_offset = pos_offset % block_size
            swa_idx_cpu[token_idx, i] = block_number * block_size + block_offset

    swa_lens.copy_(torch.from_numpy(swa_lens_cpu).to(swa_lens.device))
    swa_indices.copy_(torch.from_numpy(swa_idx_cpu).to(swa_indices.device))


compute_swa_indices_and_lens_kernel = _FuncWrapper(
    _compute_swa_indices_and_lens_kernel_impl)
