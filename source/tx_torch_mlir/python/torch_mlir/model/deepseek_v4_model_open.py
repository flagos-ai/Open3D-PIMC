# Modifications Copyright (c) 2026 TsingMicro  Technologies Co., Ltd. 
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Copyright 2024 DeepSeek-AI and the HuggingFace Inc. team.
# Copyright 2023 The vLLM team.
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
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
import json
import math
import os
import sys
from types import SimpleNamespace
from typing import Any, Iterable, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from torch_mlir.common.dumper import dump_output
from torch_mlir.common.utils import WeightLoader, default_weight_loader, get_layer_id
import torch_mlir.layer.tx_ops

@contextmanager
def set_dtype(dtype: torch.dtype):
    prev = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(prev)


@dataclass
class ModelArgs:
    # Default matches upstream inference/model.py ModelArgs (generate.py non-interactive path).
    max_batch_size: int = 4
    max_seq_len: int = 4096
    vocab_size: int = 129280
    dim: int = 256
    moe_inter_dim: int = 128
    n_layers: int = 1
    n_hash_layers: int = 0
    n_mtp_layers: int = 0
    n_heads: int = 8
    n_routed_experts: int = 8
    n_shared_experts: int = 1
    n_activated_experts: int = 2
    score_func: str = "sqrtsoftplus"
    route_scale: float = 1.0
    swiglu_limit: float = 0.0
    q_lora_rank: int = 64
    head_dim: int = 32
    rope_head_dim: int = 32
    norm_eps: float = 1e-6
    o_groups: int = 4
    o_lora_rank: int = 64
    window_size: int = 128
    compress_ratios: tuple[int, ...] = (0,)
    compress_rope_theta: float = 10000.0
    original_seq_len: int = 0
    rope_theta: float = 10000.0
    rope_factor: float = 1.0
    beta_fast: int = 32
    beta_slow: int = 1
    index_n_heads: int = 8
    index_head_dim: int = 32
    index_topk: int = 64
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6


class ParallelEmbedding(nn.Module):
    def __init__(self, vocab_size: int, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(vocab_size, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.embedding(x, self.weight)


class Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = False, dtype=None):
        super().__init__()
        weight_dtype = dtype or torch.get_default_dtype()
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=weight_dtype))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=weight_dtype))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight.to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))


class ColumnParallelLinear(Linear):
    pass


class RowParallelLinear(Linear):
    pass


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        var = x.square().mean(-1, keepdim=True)
        x = x * torch.rsqrt(var + self.eps)
        return (self.weight * x).to(dtype)


def linear(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    return F.linear(x, weight.to(x.dtype), None if bias is None else bias.to(x.dtype))


def act_quant(
    x: torch.Tensor,
    block_size: int = 128,
    scale_fmt: Optional[str] = None,
    scale_dtype: torch.dtype = torch.float32,
    inplace: bool = False,
) -> None:
    """Upstream inference/kernel.py acts as no-op when TileLang quant paths are commented out."""
    del x, block_size, scale_fmt, scale_dtype, inplace


@lru_cache(2)
def precompute_freqs_cis(dim, seqlen, original_seq_len, base, factor, beta_fast, beta_slow) -> torch.Tensor:
    """Same numerics as upstream inference/model.py."""

    def find_correction_dim(num_rotations, dim, base, max_seq_len):
        return dim * math.log(max_seq_len / (num_rotations * 2 * math.pi)) / (2 * math.log(base))

    def find_correction_range(low_rot, high_rot, dim, base, max_seq_len):
        low = math.floor(find_correction_dim(low_rot, dim, base, max_seq_len))
        high = math.ceil(find_correction_dim(high_rot, dim, base, max_seq_len))
        return max(low, 0), min(high, dim - 1)

    def linear_ramp_factor(min, max, dim):
        if min == max:
            max += 0.001
        linear_func = (torch.arange(dim, dtype=torch.float32) - min) / (max - min)
        ramp_func = torch.clamp(linear_func, 0, 1)
        return ramp_func

    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original_seq_len > 0:
        low, high = find_correction_range(beta_fast, beta_slow, dim, base, original_seq_len)
        smooth = 1 - linear_ramp_factor(low, high, dim // 2)
        freqs = freqs / factor * (1 - smooth) + freqs * smooth

    t = torch.arange(seqlen)
    freqs = torch.outer(t, freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    return freqs_cis


def apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """Same implementation as upstream inference/model.py (in-place friendly)."""
    y = x
    x = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    if inverse:
        freqs_cis = freqs_cis.conj()
    if x.ndim == 3:
        freqs_cis = freqs_cis.view(1, x.size(1), x.size(-1))
    else:
        freqs_cis = freqs_cis.view(1, x.size(1), 1, x.size(-1))
    x = torch.view_as_real(x * freqs_cis).flatten(-2)
    y.copy_(x)
    return y


def rotate_activation(x: torch.Tensor) -> torch.Tensor:
    return x
    # n = x.size(-1)
    # if n <= 0 or (n & (n - 1)) != 0:
    #     return x
    # y = x.float()
    # h = 1
    # while h < n:
    #     y = y.view(*y.shape[:-1], -1, 2 * h)
    #     a = y[..., :h]
    #     b = y[..., h : 2 * h]
    #     y = torch.cat([a + b, a - b], dim=-1)
    #     h *= 2
    # return (y / math.sqrt(n)).to(x.dtype)


@lru_cache(1)
def get_window_topk_idxs(window_size: int, bsz: int, seqlen: int, start_pos: int):
    if start_pos >= window_size - 1:
        start_pos %= window_size
        matrix = torch.cat(
            [torch.arange(start_pos + 1, window_size), torch.arange(0, start_pos + 1)],
            dim=0,
        )
    elif start_pos > 0:
        matrix = F.pad(
            torch.arange(start_pos + 1),
            (0, window_size - start_pos - 1),
            value=-1,
        )
    else:
        base = torch.arange(seqlen).unsqueeze(1)
        matrix = (base - window_size + 1).clamp(0) + torch.arange(min(seqlen, window_size))
        matrix = torch.where(matrix > base, -1, matrix)
    return matrix.unsqueeze(0).expand(bsz, -1, -1)


@lru_cache(2)
def get_compress_topk_idxs(ratio: int, bsz: int, seqlen: int, start_pos: int, offset: int):
    if start_pos > 0:
        matrix = torch.arange(0, (start_pos + 1) // ratio) + offset
    else:
        matrix = torch.arange(seqlen // ratio).repeat(seqlen, 1)
        mask = matrix >= torch.arange(1, seqlen + 1).unsqueeze(1) // ratio
        matrix = torch.where(mask, -1, matrix + offset)
    return matrix.unsqueeze(0).expand(bsz, -1, -1)


def sparse_attn_eager_cpu(
    q: torch.Tensor,
    kv: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    """Same numerics as upstream inference/model.py sparse_attn_eager_cpu (used by generate.py)."""
    device = q.device
    assert device.type == "cpu", "sparse_attn_eager_cpu is intended for CPU"

    b, m, h, d = q.shape
    _, n, d_kv = kv.shape
    assert d == d_kv

    topk = topk_idxs.shape[-1]

    q_fp32 = q.float()
    kv_fp32 = kv.float()
    attn_sink_fp32 = attn_sink.float()

    out = torch.empty((b, m, h, d), dtype=torch.float32, device=device)

    for bi in range(b):
        for mi in range(m):
            idx = topk_idxs[bi, mi].long()

            valid = idx >= 0

            safe_idx = idx.clamp(min=0)
            gathered_kv = kv_fp32[bi, safe_idx, :]
            gathered_kv = torch.where(
                valid[:, None],
                gathered_kv,
                torch.zeros_like(gathered_kv),
            )

            scores = torch.matmul(q_fp32[bi, mi], gathered_kv.t()) * softmax_scale
            scores = torch.where(
                valid[None, :],
                scores,
                torch.full_like(scores, float("-inf")),
            )

            scores_with_sink = torch.cat(
                [scores, attn_sink_fp32[:h, None]],
                dim=1,
            )

            probs_with_sink = torch.softmax(scores_with_sink, dim=1)

            probs = probs_with_sink[:, :topk]

            out[bi, mi] = torch.matmul(probs, gathered_kv)

    return out.to(q.dtype)


def sparse_attn_eager(
    q: torch.Tensor,
    kv: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    """Upstream inference/model.py sparse_attn_eager."""
    dev = q.device
    b, s, h, d = q.size()

    if h < 16:
        q_pad = torch.cat([q, q.new_zeros(b, s, 16 - h, d)], dim=2)
        sink_pad = torch.cat([attn_sink, attn_sink.new_zeros(16 - h)])
    else:
        q_pad = q
        sink_pad = attn_sink

    o = sparse_attn_eager_cpu(
        q_pad.cpu(),
        kv.cpu(),
        sink_pad.cpu(),
        topk_idxs.cpu(),
        softmax_scale,
    )

    if h < 16:
        o = o[:, :, :h, :].contiguous()

    return o.to(device=dev)


def _hc_split_sinkhorn(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
):
    pre = torch.sigmoid(mixes[..., :hc_mult] * hc_scale[0] + hc_base[:hc_mult]) + eps
    post = 2.0 * torch.sigmoid(
        mixes[..., hc_mult : 2 * hc_mult] * hc_scale[1] + hc_base[hc_mult : 2 * hc_mult]
    )
    comb = mixes[..., 2 * hc_mult :] * hc_scale[2] + hc_base[2 * hc_mult :]
    comb = comb.view(*mixes.shape[:-1], hc_mult, hc_mult)
    comb = torch.softmax(comb, dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(max(sinkhorn_iters - 1, 0)):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


class Compressor(nn.Module):
    def __init__(self, args: ModelArgs, compress_ratio: int = 4, head_dim: int = 512, rotate: bool = False):
        super().__init__()
        self.dim = args.dim
        self.compress_ratio = compress_ratio
        self.head_dim = head_dim
        self.rope_head_dim = args.rope_head_dim
        self.nope_head_dim = head_dim - args.rope_head_dim
        self.overlap = compress_ratio == 4
        self.rotate = rotate
        coff = 1 + self.overlap
        self.ape = nn.Parameter(torch.empty(compress_ratio, coff * self.head_dim, dtype=torch.float32))
        self.wkv = Linear(args.dim, coff * head_dim, dtype=torch.float32)
        self.wgate = Linear(args.dim, coff * head_dim, dtype=torch.float32)
        self.norm = RMSNorm(head_dim, args.norm_eps)
        self.kv_cache = None
        self.freqs_cis = None
        self.register_buffer(
            "kv_state",
            torch.zeros(
                args.max_batch_size,
                coff * compress_ratio,
                coff * head_dim,
                dtype=torch.float32,
            ),
            persistent=False,
        )
        self.register_buffer(
            "score_state",
            torch.full(
                (args.max_batch_size, coff * compress_ratio, coff * head_dim),
                float("-inf"),
                dtype=torch.float32,
            ),
            persistent=False,
        )

    def reset_state(self):
        self.kv_state.zero_()
        self.score_state.fill_(float("-inf"))

    def overlap_transform(self, tensor: torch.Tensor, value=0):
        bsz, seqlen, _, _ = tensor.size()
        ratio, d = self.compress_ratio, self.head_dim
        new_tensor = tensor.new_full((bsz, seqlen, 2 * ratio, d), value)
        new_tensor[:, :, ratio:] = tensor[:, :, :, d:]
        new_tensor[:, 1:, :ratio] = tensor[:, :-1, :, :d]
        return new_tensor

    def forward(self, x: torch.Tensor, start_pos: int):
        assert self.kv_cache is not None
        bsz, seqlen, _ = x.size()
        ratio, overlap, d, rd = (
            self.compress_ratio,
            self.overlap,
            self.head_dim,
            self.rope_head_dim,
        )
        dtype = x.dtype
        x_fp32 = x.float()
        kv = self.wkv(x_fp32)
        score = self.wgate(x_fp32)
        if start_pos == 0:
            should_compress = seqlen >= ratio
            remainder = seqlen % ratio
            cutoff = seqlen - remainder
            offset = ratio if overlap else 0
            if overlap and cutoff >= ratio:
                self.kv_state[:bsz, :ratio] = kv[:, cutoff - ratio : cutoff]
                self.score_state[:bsz, :ratio] = score[:, cutoff - ratio : cutoff] + self.ape
            if remainder > 0:
                kv, self.kv_state[:bsz, offset : offset + remainder] = kv.split(
                    [cutoff, remainder], dim=1
                )
                self.score_state[:bsz, offset : offset + remainder] = (
                    score[:, cutoff:] + self.ape[:remainder]
                )
                score = score[:, :cutoff]
            if cutoff == 0:
                return None
            kv = kv.unflatten(1, (-1, ratio))
            score = score.unflatten(1, (-1, ratio)) + self.ape
            if overlap:
                kv = self.overlap_transform(kv, 0)
                score = self.overlap_transform(score, float("-inf"))
            kv = (kv * score.softmax(dim=2)).sum(dim=2)
        else:
            should_compress = (start_pos + 1) % ratio == 0
            score = score + self.ape[start_pos % ratio]
            if overlap:
                self.kv_state[:bsz, ratio + start_pos % ratio] = kv.squeeze(1)
                self.score_state[:bsz, ratio + start_pos % ratio] = score.squeeze(1)
                if should_compress:
                    kv_state = torch.cat(
                        [self.kv_state[:bsz, :ratio, :d], self.kv_state[:bsz, ratio:, d:]],
                        dim=1,
                    )
                    score_state = torch.cat(
                        [self.score_state[:bsz, :ratio, :d], self.score_state[:bsz, ratio:, d:]],
                        dim=1,
                    )
                    kv = (kv_state * score_state.softmax(dim=1)).sum(dim=1, keepdim=True)
                    self.kv_state[:bsz, :ratio] = self.kv_state[:bsz, ratio:]
                    self.score_state[:bsz, :ratio] = self.score_state[:bsz, ratio:]
            else:
                self.kv_state[:bsz, start_pos % ratio] = kv.squeeze(1)
                self.score_state[:bsz, start_pos % ratio] = score.squeeze(1)
                if should_compress:
                    kv = (
                        self.kv_state[:bsz] * self.score_state[:bsz].softmax(dim=1)
                    ).sum(dim=1, keepdim=True)
        if not should_compress:
            return None
        kv = self.norm(kv.to(dtype))
        if start_pos == 0:
            freqs_cis = self.freqs_cis[:cutoff:ratio]
        else:
            freqs_cis = self.freqs_cis[start_pos + 1 - ratio].unsqueeze(0)
        apply_rotary_emb(kv[..., -rd:], freqs_cis)
        if self.rotate:
            kv = rotate_activation(kv)
        if start_pos == 0:
            self.kv_cache[:bsz, : seqlen // ratio] = kv
        else:
            self.kv_cache[:bsz, start_pos // ratio] = kv.squeeze(1)
        return kv


class Indexer(nn.Module):
    def __init__(self, args: ModelArgs, compress_ratio: int = 4):
        super().__init__()
        self.dim = args.dim
        self.compress_ratio = compress_ratio
        self.n_heads = args.index_n_heads
        self.head_dim = args.index_head_dim
        self.rope_head_dim = args.rope_head_dim
        self.q_lora_rank = args.q_lora_rank
        self.index_topk = args.index_topk
        self.wq_b = ColumnParallelLinear(self.q_lora_rank, self.n_heads * self.head_dim)
        self.weights_proj = Linear(args.dim, args.index_n_heads, dtype=torch.bfloat16)
        self.softmax_scale = self.head_dim ** -0.5
        self.compressor = Compressor(args, compress_ratio, self.head_dim, True)
        self.register_buffer(
            "kv_cache",
            torch.zeros(args.max_batch_size, max(args.max_seq_len // compress_ratio, 1), self.head_dim),
            persistent=False,
        )
        self.freqs_cis = None

    def reset_state(self):
        self.kv_cache.zero_()
        self.compressor.reset_state()

    def forward(self, x: torch.Tensor, qr: torch.Tensor, start_pos: int, offset: int):
        bsz, seqlen, _ = x.size()
        freqs_cis = self.freqs_cis[start_pos : start_pos + seqlen]
        ratio = self.compress_ratio
        rd = self.rope_head_dim
        end_pos = start_pos + seqlen
        if self.compressor.kv_cache is not self.kv_cache:
            self.compressor.kv_cache = self.kv_cache
            self.compressor.freqs_cis = self.freqs_cis
        q = self.wq_b(qr)
        q = q.unflatten(-1, (self.n_heads, self.head_dim))
        apply_rotary_emb(q[..., -rd:], freqs_cis)
        q = rotate_activation(q)
        self.compressor(x, start_pos)
        weights = self.weights_proj(x) * (self.softmax_scale * self.n_heads ** -0.5)
        index_score = torch.einsum(
            "bshd,btd->bsht", q.float(), self.kv_cache[:bsz, : max(end_pos // ratio, 1)].float()
        )
        index_score = (index_score.relu_() * weights.unsqueeze(-1).float()).sum(dim=2)
        if start_pos == 0:
            mask = torch.arange(seqlen // ratio).repeat(seqlen, 1) >= torch.arange(
                1, seqlen + 1
            ).unsqueeze(1) // ratio
            index_score += torch.where(mask, float("-inf"), 0)
        topk_idxs = index_score.topk(min(self.index_topk, max(end_pos // ratio, 1)), dim=-1)[1]
        if start_pos == 0:
            mask = topk_idxs >= torch.arange(1, seqlen + 1).unsqueeze(1) // ratio
            topk_idxs = torch.where(mask, -1, topk_idxs + offset)
        else:
            topk_idxs += offset
        return topk_idxs


class Attention(nn.Module):
    def __init__(self, layer_id: int, args: ModelArgs):
        super().__init__()
        self.layer_id = layer_id
        self.dim = args.dim
        self.n_heads = args.n_heads
        self.n_local_heads = self.n_heads
        self.head_dim = args.head_dim
        self.rope_head_dim = args.rope_head_dim
        self.nope_head_dim = args.head_dim - args.rope_head_dim
        self.n_groups = args.o_groups
        self.n_local_groups = self.n_groups
        self.o_groups = args.o_groups
        self.o_lora_rank = args.o_lora_rank
        self.q_lora_rank = args.q_lora_rank
        self.window_size = args.window_size
        self.compress_ratio = args.compress_ratios[layer_id] if layer_id < len(args.compress_ratios) else 0
        self.eps = args.norm_eps
        self.softmax_scale = self.head_dim**-0.5

        self.attn_sink = nn.Parameter(torch.zeros(self.n_heads, dtype=torch.float32))
        self.wq_a = Linear(args.dim, self.q_lora_rank)
        self.q_norm = RMSNorm(self.q_lora_rank, args.norm_eps)
        self.wq_b = ColumnParallelLinear(self.q_lora_rank, self.n_heads * self.head_dim)
        self.wkv = Linear(args.dim, self.head_dim)
        self.kv_norm = RMSNorm(self.head_dim, args.norm_eps)
        self.wo_a = ColumnParallelLinear(self.n_heads * self.head_dim // self.o_groups, self.o_groups * self.o_lora_rank)
        self.wo_b = RowParallelLinear(self.o_groups * self.o_lora_rank, args.dim)

        if self.compress_ratio > 0:
            self.compressor = Compressor(args, self.compress_ratio, self.head_dim)
            self.indexer = None #Indexer(args, self.compress_ratio) if self.compress_ratio == 4 else None
        else:
            self.compressor = None
            self.indexer = None

        freqs_cis = precompute_freqs_cis(
            self.rope_head_dim,
            args.max_seq_len,
            args.original_seq_len if self.compress_ratio > 0 else 0,
            args.compress_rope_theta if self.compress_ratio > 0 else args.rope_theta,
            args.rope_factor,
            args.beta_fast,
            args.beta_slow,
        )
        self.register_buffer("freqs_cis", freqs_cis, persistent=False)
        self.register_buffer(
            "window_cache",
            torch.zeros(args.max_batch_size, self.window_size, self.head_dim),
            persistent=False,
        )
        compressed_slots = max(args.max_seq_len // self.compress_ratio, 1) if self.compress_ratio else 1
        self.register_buffer(
            "compressed_cache",
            torch.zeros(args.max_batch_size, compressed_slots, self.head_dim),
            persistent=False,
        )
        self.external_window_cache = None
        self.external_compressed_cache = None

    def bind_external_cache(
        self,
        win_cache: Optional[torch.Tensor],
        cmp_cache: Optional[torch.Tensor],
        kv_state: Optional[torch.Tensor] = None,
        score_state: Optional[torch.Tensor] = None,
    ):
        # This attention block only consumes the SWA window cache and the CSA compressed cache.
        # kv_state/score_state are accepted (reserved for HCA) so the binding signature matches
        # the 4-cache contract used by callers, but they are intentionally unused here.
        del kv_state, score_state
        self.external_window_cache = win_cache
        self.external_compressed_cache = cmp_cache

    def reset_state(self):
        self.window_cache.zero_()
        self.compressed_cache.zero_()
        if self.compressor is not None:
            self.compressor.reset_state()
        if self.indexer is not None:
            self.indexer.reset_state()

    def _get_window_cache(self) -> torch.Tensor:
        if self.external_window_cache is not None and self.external_window_cache.numel() > 0:
            return self.external_window_cache
        return self.window_cache

    def _get_compressed_cache(self) -> torch.Tensor:
        if self.external_compressed_cache is not None and self.external_compressed_cache.numel() > 0:
            return self.external_compressed_cache
        return self.compressed_cache

    def forward(self, x: torch.Tensor, start_pos: int):
        bsz, seqlen, _ = x.size()
        freqs_cis = self.freqs_cis[start_pos:start_pos + seqlen]
        win = self.window_size
        ratio = self.compress_ratio
        rd = self.rope_head_dim
        window_cache = self._get_window_cache()
        compressed_cache = self._get_compressed_cache()
        if self.compress_ratio and self.compressor.kv_cache is not compressed_cache:
            self.compressor.kv_cache = compressed_cache
            self.compressor.freqs_cis = self.freqs_cis
            if self.indexer is not None:
                self.indexer.freqs_cis = self.freqs_cis

        qr = q = self.q_norm(self.wq_a(x))
        q = self.wq_b(q).unflatten(-1, (self.n_local_heads, self.head_dim))
        q *= torch.rsqrt(q.square().mean(-1, keepdim=True) + self.eps)
        apply_rotary_emb(q[..., -self.rope_head_dim :], freqs_cis)

        # Match inference/model.py: separate wkv then kv_norm (fused kv_norm(wkv(x)) rounds differently in bf16).
        kv = self.wkv(x)
        kv = self.kv_norm(kv)
        apply_rotary_emb(kv[..., -rd:], freqs_cis)
        # FP8/QAT hook in upstream Attention (kernel.py stub is a no-op for bf16 generate.py).
        act_quant(kv[..., :-rd], 64, None, torch.float32, True)
        topk_idxs = get_window_topk_idxs(win, bsz, seqlen, start_pos).to(x.device)
        if self.compress_ratio:
            offset = kv.size(1) if start_pos == 0 else win
            if self.indexer is not None:
                compress_topk_idxs = self.indexer(x, qr, start_pos, offset).to(x.device)
            else:
                compress_topk_idxs = get_compress_topk_idxs(
                    ratio, bsz, seqlen, start_pos, offset
                ).to(x.device)
            topk_idxs = torch.cat([topk_idxs, compress_topk_idxs], dim=-1)
        topk_idxs = topk_idxs.int()

        if start_pos == 0:
            if seqlen <= win:
                window_cache[:bsz, :seqlen] = kv
            else:
                cutoff = seqlen % win
                window_cache[:bsz, cutoff:win], window_cache[:bsz, :cutoff] = kv[:, -win:].split(
                    [win - cutoff, cutoff], dim=1
                )
            if self.compress_ratio:
                if (kv_compress := self.compressor(x, start_pos)) is not None:
                    kv_for_attn = torch.cat([kv, kv_compress], dim=1)
                else:
                    kv_for_attn = kv
            else:
                kv_for_attn = kv
            o = sparse_attn_eager(q, kv_for_attn, self.attn_sink, topk_idxs, self.softmax_scale)
        else:
            window_cache[:bsz, start_pos % win] = kv.squeeze(1)
            if self.compress_ratio:
                self.compressor(x, start_pos)
                compress_valid = max((start_pos + seqlen) // ratio, 0)
                kv_for_attn = torch.cat(
                    [window_cache[:bsz], compressed_cache[:bsz, :compress_valid]],
                    dim=1,
                )
            else:
                kv_for_attn = window_cache[:bsz]
            o = sparse_attn_eager(q, kv_for_attn, self.attn_sink, topk_idxs, self.softmax_scale)
        apply_rotary_emb(o[..., -rd:], freqs_cis, True)

        o = o.view(bsz, seqlen, self.n_local_groups, -1)
        wo_a = self.wo_a.weight.view(self.n_local_groups, self.o_lora_rank, -1)
        o = torch.einsum("bsgd,grd->bsgr", o, wo_a)
        return self.wo_b(o.flatten(2))


class Gate(nn.Module):
    def __init__(self, layer_id: int, args: ModelArgs):
        super().__init__()
        self.topk = args.n_activated_experts
        self.score_func = args.score_func
        self.route_scale = args.route_scale
        self.hash = layer_id < args.n_hash_layers
        self.weight = nn.Parameter(torch.empty(args.n_routed_experts, args.dim))
        if self.hash:
            self.tid2eid = nn.Parameter(
                torch.empty(args.vocab_size, args.n_activated_experts, dtype=torch.int32),
                requires_grad=False,
            )
            self.bias = None
        else:
            self.bias = nn.Parameter(torch.empty(args.n_routed_experts, dtype=torch.float32))

    def forward(self, x: torch.Tensor, input_ids: Optional[torch.Tensor] = None):
        scores = linear(x.float(), self.weight.float())
        if self.score_func == "softmax":
            scores = scores.softmax(dim=-1)
        elif self.score_func == "sigmoid":
            scores = scores.sigmoid()
        else:
            scores = F.softplus(scores).sqrt()
        original_scores = scores
        # Bias shifts scores for expert selection (topk) but does not affect routing weights.
        if self.bias is not None:
            scores = scores + self.bias
        if self.hash:
            indices = self.tid2eid[input_ids]  # type: ignore[index]
        else:
            indices = scores.topk(self.topk, dim=-1)[1]
        weights = original_scores.gather(1, indices)
        if self.score_func != "softmax":
            weights /= weights.sum(dim=-1, keepdim=True)
        weights *= self.route_scale
        return weights, indices


class Expert(nn.Module):
    def __init__(self, dim: int, inter_dim: int, swiglu_limit: float = 0.0):
        super().__init__()
        self.w1 = Linear(dim, inter_dim)
        self.w2 = Linear(inter_dim, dim)
        self.w3 = Linear(dim, inter_dim)
        self.swiglu_limit = swiglu_limit

    def forward(self, x: torch.Tensor, weights: Optional[torch.Tensor] = None):
        dtype = x.dtype
        gate = self.w1(x).float()
        up = self.w3(x).float()
        if self.swiglu_limit > 0:
            up = torch.clamp(up, min=-self.swiglu_limit, max=self.swiglu_limit)
            gate = torch.clamp(gate, max=self.swiglu_limit)
        x = F.silu(gate) * up
        if weights is not None:
            x = weights * x
        return self.w2(x.to(dtype))


class MoE(nn.Module):
    def __init__(self, layer_id: int, args: ModelArgs):
        super().__init__()
        self.dim = args.dim
        self.n_routed_experts = args.n_routed_experts
        self.gate = Gate(layer_id, args)
        self.experts = nn.ModuleList(
            [Expert(args.dim, args.moe_inter_dim, args.swiglu_limit) for _ in range(self.n_routed_experts)]
        )
        self.shared_experts = Expert(args.dim, args.moe_inter_dim)

    def forward(self, x: torch.Tensor, input_ids: torch.Tensor):
        shape = x.size()
        x = x.view(-1, self.dim)
        weights, indices = self.gate(x, input_ids.flatten())
        # Match upstream MoE.forward: zeros_like layout for FP32 accumulation.
        y = torch.zeros_like(x, dtype=torch.float32)
        counts = torch.bincount(indices.flatten(), minlength=self.n_routed_experts).tolist()
        for i in range(self.n_routed_experts):
            if counts[i] == 0:
                continue
            expert = self.experts[i]
            idx, top = torch.where(indices == i)
            y[idx] += expert(x[idx], weights[idx, top, None])
        y += self.shared_experts(x)
        return y.type_as(x).view(shape)


class Block(nn.Module):
    def __init__(self, layer_id: int, args: ModelArgs):
        super().__init__()
        self.norm_eps = args.norm_eps
        self.attn = Attention(layer_id, args)
        self.ffn = MoE(layer_id, args)
        self.attn_norm = RMSNorm(args.dim, args.norm_eps)
        self.ffn_norm = RMSNorm(args.dim, args.norm_eps)
        self.hc_mult = args.hc_mult
        self.hc_sinkhorn_iters = args.hc_sinkhorn_iters
        self.hc_eps = args.hc_eps
        mix_hc = (2 + self.hc_mult) * self.hc_mult
        hc_dim = self.hc_mult * args.dim
        with set_dtype(torch.float32):
            self.hc_attn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim))
            self.hc_ffn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim))
            self.hc_attn_base = nn.Parameter(torch.zeros(mix_hc))
            self.hc_ffn_base = nn.Parameter(torch.zeros(mix_hc))
            self.hc_attn_scale = nn.Parameter(torch.ones(3))
            self.hc_ffn_scale = nn.Parameter(torch.ones(3))

    def hc_pre(self, x: torch.Tensor, hc_fn: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor):
        shape, dtype = x.size(), x.dtype
        x_flat = x.flatten(2).float()
        rsqrt = torch.rsqrt(x_flat.square().mean(-1, keepdim=True) + self.norm_eps)
        mixes = F.linear(x_flat, hc_fn) * rsqrt
        pre, post, comb = _hc_split_sinkhorn(mixes, hc_scale, hc_base, self.hc_mult, self.hc_sinkhorn_iters, self.hc_eps)
        y = torch.sum(pre.unsqueeze(-1) * x_flat.view(shape), dim=2)
        return y.to(dtype), post, comb

    def hc_post(self, x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor):
        y = post.unsqueeze(-1) * x.unsqueeze(-2) + torch.sum(comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2)
        return y.type_as(x)

    def forward(self, x: torch.Tensor, start_pos: int, input_ids: torch.Tensor):
        residual = x
        x, post, comb = self.hc_pre(x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base)
        x = self.attn_norm(x)
        x = self.attn(x, start_pos)
        x = self.hc_post(x, residual, post, comb)

        residual = x
        x, post, comb = self.hc_pre(x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base)
        x = self.ffn_norm(x)
        x = self.ffn(x, input_ids)
        x = self.hc_post(x, residual, post, comb)
        return x


class ParallelHead(nn.Module):
    def __init__(self, vocab_size: int, dim: int, norm_eps: float = 1e-6, hc_eps: float = 1e-6):
        super().__init__()
        self.norm_eps = norm_eps
        self.hc_eps = hc_eps
        self.weight = nn.Parameter(torch.empty(vocab_size, dim, dtype=torch.float32))

    def hc_head(self, x: torch.Tensor, hc_fn: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor):
        shape, dtype = x.size(), x.dtype
        x_flat = x.flatten(2).float()
        rsqrt = torch.rsqrt(x_flat.square().mean(-1, keepdim=True) + self.norm_eps)
        mixes = F.linear(x_flat, hc_fn) * rsqrt
        pre = torch.sigmoid(mixes * hc_scale + hc_base) + self.hc_eps
        return torch.sum(pre.unsqueeze(-1) * x_flat.view(shape), dim=2).to(dtype)

    def forward(self, x: torch.Tensor, hc_fn: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor, norm: RMSNorm):
        x = self.hc_head(x, hc_fn, hc_scale, hc_base)
        return F.linear(norm(x)[:, -1].float(), self.weight)


class Transformer(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.max_seq_len = args.max_seq_len
        self.hc_mult = args.hc_mult
        self.start_layer = 0
        self.end_layer = args.n_layers
        self.embed = ParallelEmbedding(args.vocab_size, args.dim)
        self.layers = nn.ModuleList([Block(layer_id, args) for layer_id in range(args.n_layers)])
        self.norm = RMSNorm(args.dim, args.norm_eps)
        self.head = ParallelHead(args.vocab_size, args.dim, args.norm_eps, args.hc_eps)
        hc_dim = self.hc_mult * args.dim
        with set_dtype(torch.float32):
            self.hc_head_fn = nn.Parameter(torch.empty(self.hc_mult, hc_dim))
            self.hc_head_base = nn.Parameter(torch.zeros(self.hc_mult))
            self.hc_head_scale = nn.Parameter(torch.ones(1))

    def forward_features(
        self,
        input_ids: torch.Tensor,
        start_pos: int = 0,
        win_cache: Optional[List[List[torch.Tensor]]] = None,
        cmp_cache: Optional[List[List[torch.Tensor]]] = None,
        kv_state: Optional[List[List[torch.Tensor]]] = None,
        score_state: Optional[List[List[torch.Tensor]]] = None,
    ) -> torch.Tensor:
        h = self.embed(input_ids)
        h = h.unsqueeze(2).repeat(1, 1, self.hc_mult, 1)
        for layer_idx, layer in enumerate(self.layers):
            if win_cache is not None and cmp_cache is not None:
                def _at(buf, idx):
                    return buf[idx][0] if buf is not None and idx < len(buf) and buf[idx] else None
                layer.attn.bind_external_cache(
                    _at(win_cache, layer_idx),
                    _at(cmp_cache, layer_idx),
                    _at(kv_state, layer_idx),
                    _at(score_state, layer_idx),
                )
            else:
                layer.attn.bind_external_cache(None, None, None, None)
            h = layer(h, start_pos, input_ids)
        return h

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        start_pos: int = 0,
        win_cache: Optional[List[List[torch.Tensor]]] = None,
        cmp_cache: Optional[List[List[torch.Tensor]]] = None,
        kv_state: Optional[List[List[torch.Tensor]]] = None,
        score_state: Optional[List[List[torch.Tensor]]] = None,
    ) -> torch.Tensor:
        h = self.forward_features(input_ids, start_pos, win_cache, cmp_cache, kv_state, score_state)
        h = self.head.hc_head(h, self.hc_head_fn, self.hc_head_scale, self.hc_head_base)
        return self.norm(h)

    def forward(self, input_ids: torch.Tensor, start_pos: int = 0):
        hidden_states = self.forward_hidden(input_ids, start_pos)
        return F.linear(hidden_states[:, -1].float(), self.head.weight)

    def reset_state(self):
        for layer in self.layers:
            layer.attn.bind_external_cache(None, None, None, None)
            layer.attn.reset_state()

    def load_weights(
        self,
        weights: Iterable[Tuple[str, torch.Tensor]],
        params_dict: Optional[dict] = None,
    ) -> set[str]:
        if params_dict is None:
            params_dict = dict(self.named_parameters(remove_duplicate=False))
        loaded_params: set[str] = set()

        for name, loaded_weight in weights:
            layer_id = get_layer_id(name)
            if (
                layer_id is not None
                and (layer_id < self.start_layer or layer_id >= self.end_layer)
            ):
                continue

            if name.endswith(".scale"):
                continue

            if name in params_dict:
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight.to(param.dtype))
                loaded_params.add(name)

        return loaded_params


def load_model_config_for_open_infer(model_path: str, hf_config: Any) -> Any:
    """Prefer ``inference/config.json`` (same schema as upstream inference/generate.py).

    HF repo-root ``config.json`` uses different field names; constructing ModelArgs only from
    that file can silently diverge from reference inference hyperparameters (rope/compression/etc.).
    """
    inf_path = os.path.join(model_path, "inference", "config.json")
    root_path = os.path.join(model_path, "config.json")
    hf_ns = hf_config
    if hf_ns is None and os.path.isfile(root_path):
        with open(root_path) as f:
            hf_ns = SimpleNamespace(**json.load(f))
    if not os.path.isfile(inf_path):
        return hf_ns

    with open(inf_path) as f:
        inv = json.load(f)

    rope_scaling = {
        "factor": inv["rope_factor"],
        "beta_fast": inv["beta_fast"],
        "beta_slow": inv["beta_slow"],
        "original_max_position_embeddings": inv["original_seq_len"],
    }

    merged = SimpleNamespace(
        vocab_size=inv["vocab_size"],
        hidden_size=inv["dim"],
        moe_intermediate_size=inv["moe_inter_dim"],
        num_hidden_layers=inv["n_layers"],
        num_hash_layers=inv["n_hash_layers"],
        num_nextn_predict_layers=(
            getattr(hf_ns, "num_nextn_predict_layers", 0) if hf_ns is not None else 0
        ),
        num_attention_heads=inv["n_heads"],
        num_key_value_heads=(
            getattr(hf_ns, "num_key_value_heads", 1) if hf_ns is not None else 1
        ),
        n_routed_experts=inv["n_routed_experts"],
        n_shared_experts=inv["n_shared_experts"],
        num_experts_per_tok=inv["n_activated_experts"],
        scoring_func=inv["score_func"],
        routed_scaling_factor=inv["route_scale"],
        swiglu_limit=inv["swiglu_limit"],
        q_lora_rank=inv["q_lora_rank"],
        head_dim=inv["head_dim"],
        qk_rope_head_dim=inv["rope_head_dim"],
        rms_norm_eps=(
            getattr(hf_ns, "rms_norm_eps", 1e-6) if hf_ns is not None else 1e-6
        ),
        o_groups=inv["o_groups"],
        o_lora_rank=inv["o_lora_rank"],
        sliding_window=inv["window_size"],
        compress_ratios=list(inv["compress_ratios"]),
        compress_rope_theta=inv["compress_rope_theta"],
        rope_theta=inv["rope_theta"],
        rope_scaling=rope_scaling,
        index_n_heads=inv["index_n_heads"],
        index_head_dim=inv["index_head_dim"],
        index_topk=inv["index_topk"],
        hc_mult=inv["hc_mult"],
        hc_sinkhorn_iters=inv["hc_sinkhorn_iters"],
        hc_eps=getattr(hf_ns, "hc_eps", 1e-6) if hf_ns is not None else inv.get(
            "hc_eps", 1e-6
        ),
        dtype=inv.get("dtype", getattr(hf_ns, "torch_dtype", "bfloat16")),
        eos_token_id=getattr(hf_ns, "eos_token_id", 1) if hf_ns is not None else 1,
        bos_token_id=getattr(hf_ns, "bos_token_id", 0) if hf_ns is not None else 0,
        model_type=(
            getattr(hf_ns, "model_type", "deepseek_v4") if hf_ns is not None else "deepseek_v4"
        ),
        torch_dtype=(
            getattr(hf_ns, "torch_dtype", None) if hf_ns is not None else None
        ),
    )
    return merged


def _build_model_args(
    config,
    num_layers: Optional[int],
    max_seq_len: int,
    max_batch_size: int,
    load_weights: bool,
    tp_size: int = 1,
) -> ModelArgs:
    del tp_size
    if load_weights:
        n_layers = min(num_layers or config.num_hidden_layers, config.num_hidden_layers)
        compress_ratios = tuple(getattr(config, "compress_ratios", [0] * n_layers)[:n_layers])
        return ModelArgs(
            max_batch_size=max_batch_size,
            max_seq_len=max_seq_len,
            vocab_size=config.vocab_size,
            dim=config.hidden_size,
            moe_inter_dim=config.moe_intermediate_size,
            n_layers=n_layers,
            n_hash_layers=getattr(config, "num_hash_layers", 0),
            n_mtp_layers=getattr(config, "num_nextn_predict_layers", 0),
            n_heads=config.num_attention_heads,
            n_routed_experts=config.n_routed_experts,
            n_shared_experts=config.n_shared_experts,
            n_activated_experts=config.num_experts_per_tok,
            score_func=getattr(config, "scoring_func", "sqrtsoftplus"),
            route_scale=getattr(config, "routed_scaling_factor", 1.0),
            swiglu_limit=getattr(config, "swiglu_limit", 0.0),
            q_lora_rank=config.q_lora_rank,
            head_dim=config.head_dim,
            rope_head_dim=config.qk_rope_head_dim,
            norm_eps=config.rms_norm_eps,
            o_groups=config.o_groups,
            o_lora_rank=config.o_lora_rank,
            window_size=getattr(config, "sliding_window", 128),
            compress_ratios=compress_ratios,
            compress_rope_theta=getattr(config, "compress_rope_theta", config.rope_theta),
            original_seq_len=getattr(config.rope_scaling, "original_max_position_embeddings", 0)
            if not isinstance(config.rope_scaling, dict)
            else config.rope_scaling.get("original_max_position_embeddings", 0),
            rope_theta=config.rope_theta,
            rope_factor=(config.rope_scaling.get("factor", 1.0) if isinstance(config.rope_scaling, dict) else 1.0),
            beta_fast=(config.rope_scaling.get("beta_fast", 32) if isinstance(config.rope_scaling, dict) else 32),
            beta_slow=(config.rope_scaling.get("beta_slow", 1) if isinstance(config.rope_scaling, dict) else 1),
            index_n_heads=config.index_n_heads,
            index_head_dim=config.index_head_dim,
            index_topk=config.index_topk,
            hc_mult=config.hc_mult,
            hc_sinkhorn_iters=config.hc_sinkhorn_iters,
            hc_eps=config.hc_eps,
        )

    n_layers = min(num_layers or 1, 1)
    return ModelArgs(
        max_batch_size=max_batch_size,
        max_seq_len=max_seq_len,
        vocab_size=config.vocab_size,
        dim=256,
        moe_inter_dim=128,
        n_layers=n_layers,
        n_hash_layers=0,
        n_mtp_layers=0,
        n_heads=8,
        n_routed_experts=8,
        n_shared_experts=1,
        n_activated_experts=2,
        score_func="sqrtsoftplus",
        route_scale=1.0,
        swiglu_limit=0.0,
        q_lora_rank=64,
        head_dim=32,
        rope_head_dim=32,
        norm_eps=1e-6,
        o_groups=4,
        o_lora_rank=64,
        window_size=128,
        compress_ratios=(0,) * n_layers,
        compress_rope_theta=10000.0,
        original_seq_len=0,
        rope_theta=10000.0,
        rope_factor=1.0,
        beta_fast=32,
        beta_slow=1,
        index_n_heads=8,
        index_head_dim=32,
        index_topk=64,
        hc_mult=4,
        hc_sinkhorn_iters=20,
        hc_eps=1e-6,
    )


def _resolve_start_pos(positions: torch.Tensor) -> int:
    if positions.numel() == 0:
        return 0
    return int(positions.reshape(-1)[0].item())


def _gather_last_tokens(logits: torch.Tensor, last_index: torch.Tensor) -> torch.Tensor:
    if hasattr(torch.ops, "rpu") and hasattr(torch.ops.rpu, "gather_cache_op"):
        return torch.ops.rpu.gather_cache_op(logits, last_index, 0)
    return logits.index_select(0, last_index.view(-1).long())


class DeepseekV4Graph(nn.Module):
    def __init__(
        self,
        config,
        model_path: str,
        prefix: str = "",
        load_weights: bool = True,
        torch_dtype: torch.dtype = torch.bfloat16,
        num_layers: Optional[int] = None,
        max_seq_len: int = 4096,
        max_batch_size: int = 1,
        tp_size: int = 1,
    ) -> None:
        del prefix
        super().__init__()
        self.config = config
        self.model_path = model_path
        self.torch_dtype = torch_dtype
        self.vocab_size = config.vocab_size
        self.tp_size = tp_size
        self.args = _build_model_args(
            config,
            num_layers,
            max_seq_len,
            max_batch_size,
            load_weights,
            tp_size,
        )
        self.model = Transformer(self.args)
        self.lm_head = nn.Linear(self.args.dim, self.vocab_size, bias=False)
        if load_weights:
            self.weight_loader = WeightLoader(
                self.config,
                self.model_path,
                self.model.start_layer,
                self.model.end_layer,
            )
            self.load_weights_and_postprocess()

    def load_weights_and_postprocess(self):
        model_params = dict(self.model.named_parameters(remove_duplicate=False))
        weights_iterator = self.weight_loader.get_weights_iterator()

        def filter_weights(iterator):
            for name, weight in iterator:
                if name == "head.weight":
                    default_weight_loader(
                        self.model.head.weight, weight.to(self.model.head.weight.dtype)
                    )
                    default_weight_loader(
                        self.lm_head.weight, weight.to(self.lm_head.weight.dtype)
                    )
                    continue
                yield name, weight

        self.model.load_weights(filter_weights(weights_iterator), model_params)

    @dump_output
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        q_lens: torch.Tensor,
        cache_loc: torch.Tensor,
        win_cache: List[List[torch.Tensor]],
        cmp_cache: List[List[torch.Tensor]],
        kv_state: List[List[torch.Tensor]],
        score_state: List[List[torch.Tensor]],
        last_index: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        List[List[torch.Tensor]],
        List[List[torch.Tensor]],
        List[List[torch.Tensor]],
        List[List[torch.Tensor]],
    ]:
        del block_tables, seq_lens, q_lens, cache_loc
        start_pos = _resolve_start_pos(positions)
        # External KV tensors change accumulation order vs upstream Transformer buffers and can
        # flip argmax on near-tied logits. Match upstream numerics when tp_size==1.
        if self.tp_size > 1:
            hw, hc, hkv, hs = win_cache, cmp_cache, kv_state, score_state
        else:
            hw = hc = hkv = hs = None
        hidden_states = self.model.forward_hidden(
            input_ids,
            start_pos,
            win_cache=hw,
            cmp_cache=hc,
            kv_state=hkv,
            score_state=hs,
        )

        if self.tp_size > 1:
            slice_size = self.vocab_size // self.tp_size
            lm_head_slices = torch.ops.rpu.split_op(
                self.lm_head.weight, slice_size, dim=0
            )
            hs_f = hidden_states.float()
            lm_head_proj = [
                F.linear(hs_f, lm_head_slices[i].float()).squeeze(0)
                for i in range(self.tp_size)
            ]
            logits = torch.ops.rpu.all_gather_op(lm_head_proj, 1)
        else:
            # Match upstream ParallelHead.get_logits: FP32 logits from FP32 lm_head weights.
            logits = F.linear(
                hidden_states.float(),
                self.lm_head.weight.float(),
                bias=None,
            ).squeeze(0)
        pruned_states = _gather_last_tokens(logits, last_index)
        token_id = torch.argmax(pruned_states, dim=1, keepdim=True)
        if self.tp_size > 1:
            return logits, token_id, win_cache, cmp_cache, kv_state, score_state
        return logits, token_id, None, None, None, None


class DeepseekV4ForCausalLM(nn.Module):
    def __init__(
        self,
        config,
        model_path: str,
        device="cuda" if torch.cuda.is_available() else "cpu",
        load_weights: bool = True,
        torch_dtype: torch.dtype = torch.bfloat16,
        num_layers: Optional[int] = None,
        max_seq_len: int = 4096,
        # Match inference/generate.py defaults: interactive forces 1, but --prompt keeps ModelArgs.max_batch_size=4.
        max_batch_size: int = 4,
        tp_size: int = 1,
    ):
        super().__init__()
        config = load_model_config_for_open_infer(model_path, config)
        self.config = config
        self.model_path = model_path
        self.device = device
        self.torch_dtype = torch_dtype
        self.tp_size = tp_size
        self.need_malloc_kv = tp_size > 1
        self.args = _build_model_args(
            config, num_layers, max_seq_len, max_batch_size, load_weights, tp_size
        )
        self.cache_dtype = torch_dtype
        self.win_cache: Optional[List[List[torch.Tensor]]] = None
        self.cmp_cache: Optional[List[List[torch.Tensor]]] = None
        self.kv_state: Optional[List[List[torch.Tensor]]] = None
        self.score_state: Optional[List[List[torch.Tensor]]] = None
        self.model = DeepseekV4Graph(
            config,
            model_path,
            load_weights=load_weights,
            torch_dtype=torch_dtype,
            num_layers=num_layers,
            max_seq_len=max_seq_len,
            max_batch_size=max_batch_size,
            tp_size=tp_size,
        ).to(device)
        self.eos_token_id = getattr(config, "eos_token_id", 1)
        self._prompt_tokenizer = None
        self._encode_messages = None
        self._prompt_setup_attempted = False

    def _ensure_prompt_encoder(self):
        if self._prompt_setup_attempted:
            return self._prompt_tokenizer, self._encode_messages
        self._prompt_setup_attempted = True
        try:
            from transformers import AutoTokenizer

            encoding_dir = os.path.join(self.model_path, "encoding")
            if os.path.isdir(encoding_dir) and encoding_dir not in sys.path:
                sys.path.insert(0, encoding_dir)
            from encoding_dsv4 import encode_messages

            self._prompt_tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                trust_remote_code=True,
            )
            self._encode_messages = encode_messages
        except Exception:
            self._prompt_tokenizer = None
            self._encode_messages = None
        return self._prompt_tokenizer, self._encode_messages

    def _normalize_chat_prompt(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.ndim != 2 or input_ids.size(0) != 1:
            return input_ids.to(self.device)

        tokenizer, encode_messages = self._ensure_prompt_encoder()
        if tokenizer is None or encode_messages is None:
            return input_ids.to(self.device)

        raw_text = tokenizer.decode(input_ids[0].tolist(), skip_special_tokens=False)
        chat_markers = (
            "<｜User｜>",
            "<｜Assistant｜>",
            "<｜latest_reminder｜>",
        )
        if any(marker in raw_text for marker in chat_markers):
            return input_ids.to(self.device)

        raw_text = (
            raw_text.replace("<｜begin▁of▁sentence｜>", "")
            .replace("<｜end▁of▁sentence｜>", "")
            .strip()
        )
        if not raw_text:
            return input_ids.to(self.device)

        prompt_text = encode_messages(
            [{"role": "user", "content": raw_text}],
            thinking_mode="chat",
        )
        prompt_tokens = tokenizer.encode(prompt_text)
        return torch.tensor(
            [prompt_tokens],
            dtype=input_ids.dtype,
            device=self.device,
        )

    def _build_block_tables(
        self,
        batch_size: int,
        seq_lens: torch.Tensor,
        block_size: int,
        num_blocks: int,
        device,
    ) -> torch.Tensor:
        needed_blocks = (seq_lens + block_size - 1) // block_size
        block_tables = torch.zeros((batch_size, num_blocks), dtype=torch.int64, device=device)
        for batch_idx in range(batch_size):
            block_num = int(needed_blocks[batch_idx].item())
            if block_num == 0:
                continue
            block_num = min(block_num, num_blocks)
            block_tables[batch_idx, :block_num] = torch.arange(
                1, block_num + 1, dtype=torch.int64, device=device
            )
        return block_tables

    def _allocate_kv_cache(self, num_blocks: int, block_size: int):
        del num_blocks, block_size
        self.win_cache = []
        self.cmp_cache = []
        self.kv_state = []
        self.score_state = []
        for layer in self.model.model.layers:
            attn = layer.attn
            window_cache = torch.zeros(
                self.args.max_batch_size,
                attn.window_size,
                attn.head_dim,
                dtype=self.cache_dtype,
                device=self.device,
            )
            if attn.compress_ratio > 0:
                compressed_slots = max(self.args.max_seq_len // attn.compress_ratio, 1)
                compressed_cache = torch.zeros(
                    self.args.max_batch_size,
                    compressed_slots,
                    attn.head_dim,
                    dtype=self.cache_dtype,
                    device=self.device,
                )
            else:
                compressed_cache = torch.empty(0, dtype=self.cache_dtype, device=self.device)
            self.win_cache.append([window_cache])
            self.cmp_cache.append([compressed_cache])
            # kv_state / score_state are reserved for HCA; allocate 1-element placeholders
            # so the nested-list contract is preserved without committing to a real shape yet.
            self.kv_state.append([torch.zeros(1, dtype=self.cache_dtype, device=self.device)])
            self.score_state.append([torch.zeros(1, dtype=self.cache_dtype, device=self.device)])
        self.need_malloc_kv = False

    def _reset_runtime_state(self):
        if self.win_cache is not None:
            assert self.cmp_cache is not None
            for layer_idx, layer in enumerate(self.model.model.layers):
                self.win_cache[layer_idx][0].zero_()
                if self.cmp_cache[layer_idx][0].numel() > 0:
                    self.cmp_cache[layer_idx][0].zero_()
                if self.kv_state is not None and self.kv_state[layer_idx][0].numel() > 0:
                    self.kv_state[layer_idx][0].zero_()
                if self.score_state is not None and self.score_state[layer_idx][0].numel() > 0:
                    self.score_state[layer_idx][0].zero_()
                layer.attn.reset_state()
            return
        for layer in self.model.model.layers:
            layer.attn.bind_external_cache(None, None, None, None)
            layer.attn.reset_state()

    def _prepare_graph_inputs(
        self,
        input_ids: torch.Tensor,
        start_pos: int,
    ) -> dict[str, Any]:
        batch_size, q_len = input_ids.shape
        assert batch_size == 1, "DeepseekV4ForCausalLM graph mode currently only supports batch_size=1"

        block_size = 512
        total_seq_len = start_pos + q_len
        num_blocks = max(32, (max(total_seq_len, 1) + block_size - 1) // block_size + 1)
        if self.need_malloc_kv:
            self._allocate_kv_cache(num_blocks, block_size)

        seq_lens_1d = torch.tensor([total_seq_len], dtype=torch.int64, device=self.device)
        block_tables = self._build_block_tables(
            batch_size=batch_size,
            seq_lens=seq_lens_1d,
            block_size=block_size,
            num_blocks=num_blocks,
            device=self.device,
        )
        positions = (
            torch.arange(start_pos, start_pos + q_len, dtype=torch.long, device=self.device)
            .unsqueeze(1)
        )
        cache_loc = (
            torch.arange(start_pos, start_pos + q_len, dtype=torch.long, device=self.device)
            .unsqueeze(0)
            + block_size
        )
        seq_lens = torch.tensor([[total_seq_len]], dtype=torch.int32, device=self.device)
        q_lens = torch.tensor([[q_len]], dtype=torch.int32, device=self.device)
        last_index = torch.tensor([q_len - 1], dtype=torch.long, device=self.device)
        return {
            "input_ids": input_ids,
            "positions": positions,
            "block_tables": block_tables,
            "seq_lens": seq_lens,
            "q_lens": q_lens,
            "cache_loc": cache_loc,
            "win_cache": self.win_cache,
            "cmp_cache": self.cmp_cache,
            "kv_state": self.kv_state,
            "score_state": self.score_state,
            "last_index": last_index,
        }

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor,
        start_pos: int = 0,
        positions: Optional[torch.Tensor] = None,
        block_tables: Optional[torch.Tensor] = None,
        seq_lens: Optional[torch.Tensor] = None,
        q_lens: Optional[torch.Tensor] = None,
        cache_loc: Optional[torch.Tensor] = None,
        win_cache: Optional[List[List[torch.Tensor]]] = None,
        cmp_cache: Optional[List[List[torch.Tensor]]] = None,
        kv_state: Optional[List[List[torch.Tensor]]] = None,
        score_state: Optional[List[List[torch.Tensor]]] = None,
        last_index: Optional[torch.Tensor] = None,
    ):
        if any(
            item is None
            for item in [positions, block_tables, seq_lens, q_lens, cache_loc, last_index]
        ):
            graph_inputs = self._prepare_graph_inputs(input_ids.to(self.device), start_pos)
        else:
            if self.need_malloc_kv:
                self._allocate_kv_cache(num_blocks=32, block_size=512)
            graph_inputs = {
                "input_ids": input_ids.to(self.device),
                "positions": positions,
                "block_tables": block_tables,
                "seq_lens": seq_lens,
                "q_lens": q_lens,
                "cache_loc": cache_loc,
                "win_cache": self.win_cache if win_cache is None else win_cache,
                "cmp_cache": self.cmp_cache if cmp_cache is None else cmp_cache,
                "kv_state": self.kv_state if kv_state is None else kv_state,
                "score_state": self.score_state if score_state is None else score_state,
                "last_index": last_index,
            }
        return self.model(**graph_inputs)

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 10,
        use_cache: bool = True,
        do_sample: bool = False,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        del use_cache
        original_input_ids = input_ids.clone().to(self.device)
        normalized = self._normalize_chat_prompt(input_ids).clone().to(self.device)
        batch_size = normalized.size(0)
        assert batch_size == 1, "generate currently mirrors upstream batch_size=1 scheduling only"

        prompt_lens = [normalized.size(1)]
        max_seq_len = self.model.model.max_seq_len
        total_len = min(max_seq_len, max_new_tokens + max(prompt_lens))

        if self.need_malloc_kv:
            self._allocate_kv_cache(num_blocks=32, block_size=512)
        self._reset_runtime_state()

        # Same padded workspace + prev_pos=cur_pos scheduling as inference/generate.py
        scratch = torch.full((batch_size, total_len), -1, dtype=torch.long, device=self.device)
        scratch[:, : prompt_lens[0]] = normalized
        prev_pos = 0
        prompt_mask = scratch != -1
        finished = torch.zeros(batch_size, dtype=torch.bool, device=self.device)
        completion_ids: List[int] = []

        for cur_pos in range(min(prompt_lens), total_len):
            logits, _, _, _, _, _ = self.forward(scratch[:, prev_pos:cur_pos], prev_pos)
            row = logits[-1:, :]  # [batch, vocab], matches upstream Transformer logits layout
            if do_sample and temperature > 0:
                probs = torch.softmax(
                    row.float() / max(temperature, 1e-5),
                    dim=-1,
                    dtype=torch.float32,
                )
                nt = torch.multinomial(probs, num_samples=1).squeeze(-1)
            else:
                nt = row.argmax(dim=-1)
            nt = torch.where(prompt_mask[:, cur_pos], scratch[:, cur_pos], nt.long())
            scratch[:, cur_pos] = nt
            if cur_pos >= prompt_lens[0]:
                completion_ids.append(int(nt.squeeze(-1).item()))
            finished |= torch.logical_and(
                ~prompt_mask[:, cur_pos],
                nt == self.eos_token_id,
            )
            prev_pos = cur_pos
            if finished.all():
                break

        if scratch.ndim != 2 or scratch.size(0) != 1:
            return scratch

        completion = torch.tensor([completion_ids], dtype=torch.long, device=self.device)
        eos_matches = (completion[0] == self.eos_token_id).nonzero(as_tuple=False)
        if eos_matches.numel() > 0:
            completion = completion[:, : int(eos_matches[0].item())]
        eos_token = torch.tensor(
            [[self.eos_token_id]],
            dtype=scratch.dtype,
            device=scratch.device,
        )
        completion = torch.cat([completion, eos_token], dim=1)
        return torch.cat([original_input_ids, completion], dim=1)
