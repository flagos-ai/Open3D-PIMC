# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Custom operator definitions for raisa-inductor.

Ops that already exist in ``torch_mlir.layer.tx_ops`` are NOT redefined
here — import the module to register them.  Only ops that are missing
from ``tx_ops`` or have different signatures are defined locally.
"""

import torch
import torch_mlir.layer.tx_ops  # noqa: F401  — registers rpu::{rms_norm,split,reduce_sum,all_gather,apply_rotary_pos,gather_cache}_op


# ---------------------------------------------------------------------------
# my_ops::paged_attention  (not in tx_ops)
# ---------------------------------------------------------------------------

@torch.library.custom_op("my_ops::paged_attention", mutates_args=())
def paged_attention(
    x: torch.Tensor,
    KCache: torch.Tensor,
    VCache: torch.Tensor,
    block_table: torch.Tensor,
    context_length: torch.Tensor,
    q_head: int,
    kv_head: int,
    head_dim: int,
) -> torch.Tensor:
    batch = context_length.size(0)
    qkv = x.view(batch, -1, q_head + 2 * kv_head, head_dim)
    qkv = qkv.transpose(1, 2)

    query, key, value = qkv.split(
        [q_head, kv_head, kv_head], dim=1
    )

    key = key.transpose(2, 3)
    key = key.repeat_interleave(q_head // kv_head, dim=1)
    value = value.repeat_interleave(q_head // kv_head, dim=1)
    score = query @ key
    score = score.softmax(dim=-1)
    P = score @ value

    return P.view(-1, q_head * head_dim)


@paged_attention.register_fake
def _paged_attention_fake(
    x: torch.Tensor,
    KCache: torch.Tensor,
    VCache: torch.Tensor,
    block_table: torch.Tensor,
    context_length: torch.Tensor,
    q_head: int,
    kv_head: int,
    head_dim: int,
) -> torch.Tensor:
    return x.new_empty(x.size(0), q_head * head_dim)