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
import math
import os
import re
import sys
from typing import Any, Iterable, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn

from torch_mlir.common.dumper import dump_output
from torch_mlir.common.utils import (
    WeightLoader,
    default_weight_loader,
    get_layer_id,
    add_prefix,
)
from torch_mlir.common.base_config import QuantizationConfig
from torch_mlir.model.tx8_quant import (
    TXQuantConfig,
    TXFP8QuantConfig,
    TxLinear,
    TXLinearFP8Method,
    dtype_map,
)
import torch_mlir.layer.tx_ops
from torch_mlir.layer.tx_fp8_ops import _cast_e2m1fn_to_bf16


@contextmanager
def set_dtype(dtype: torch.dtype):
    prev = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(prev)


@dataclass
class DeepseekV4Config:
    max_position_embeddings: int = 1048576
    max_batch_size: int = 1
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
    qk_rope_head_dim: int = 32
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
    tp_size: int = 1
    quant_config: Optional[QuantizationConfig] = None
    use_mhc_tp: bool = False
    use_eps_float32: bool = False
    use_non_interleaved_rope: bool = False
    # 是否把 Attention 里的 wq_a 与 wkv 融合成单个 fused_wqa_wkv linear。
    # 默认关闭——只有显式打开且当前为 unquant 路径时才生效。
    use_fused_wqa_wkv: bool = False
    use_moe_flot32: bool = True
    use_lm_head_float32: bool = True

    use_fused_hc_pre: bool = True
    use_fused_hc_post: bool = True

    use_attn_infer: bool = False


class ParallelEmbedding(nn.Module):
    def __init__(self, vocab_size: int, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(vocab_size, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.embedding(x, self.weight)


class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
        self.variance_epsilon = eps

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if residual is not None:
            residual = hidden_states + residual

            return (
                torch.ops.rpu.rms_norm_op(residual, self.weight, self.variance_epsilon),
                residual,
            )
        else:
            return torch.ops.rpu.rms_norm_op(
                hidden_states, self.weight, self.variance_epsilon
            )

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class Compressor(nn.Module):
    def __init__(
        self,
        args: "DeepseekV4Config",
        compress_ratio: int,
        head_dim: int,
        state_block_size: int,
        rope_head_dim: int,
    ):
        super().__init__()
        self.tp_size = args.tp_size
        self.compress_ratio = compress_ratio
        self.head_dim = head_dim
        self.rope_head_dim = rope_head_dim
        self.overlap = 1 if compress_ratio == 4 else 0
        self.coff = 1 + self.overlap
        self.state_block_size = state_block_size
        self.output_dim = self.coff * head_dim
        self.output_slice = self.output_dim // self.tp_size

        # wkv 与 wgate 融合为单 Linear，内存布局即 [wkv ; wgate]。
        # TP 时直接沿 dim=0 把这块大权重等分 tp_size 份，每份 (2*output_slice, dim)。
        # 当 tp_size 为偶数时：rank 0..tp/2-1 算 wkv 的各分片，rank tp/2..tp-1 算
        # wgate 的各分片，all_gather 后顺序刚好是 [wkv 整, wgate 整] = [kv, score]，
        # 再用一次 split_op 即可拿到 kv 和 score 两块。
        # 当 tp_size == 1 时该布局退化为 [wkv ; wgate]，一次 linear + 一次 split。
        assert (
            self.tp_size == 1 or self.tp_size % 2 == 0
        ), f"fused_wkv_wgate requires tp_size==1 or even tp_size, got {self.tp_size}"
        self.fused_wkv_wgate = nn.Parameter(
            torch.empty(2 * self.output_dim, args.dim, dtype=torch.get_default_dtype())
        )

        def _fused_weight_loader(param, loaded_weight, shard_id):
            # shard_id=0 -> wkv 写到 rows [0 : output_dim]
            # shard_id=1 -> wgate 写到 rows [output_dim : 2*output_dim]
            assert loaded_weight.shape == (self.output_dim, args.dim), (
                f"fused_wkv_wgate shard {shard_id} expects "
                f"{(self.output_dim, args.dim)}, got {tuple(loaded_weight.shape)}"
            )
            start = shard_id * self.output_dim
            end = start + self.output_dim
            param.data[start:end].copy_(loaded_weight.to(param.dtype))

        self.fused_wkv_wgate.weight_loader = _fused_weight_loader

        self.norm = RMSNorm(head_dim, args.norm_eps)
        self.ape = nn.Parameter(
            torch.empty(compress_ratio, self.coff * head_dim, dtype=torch.float32)
        )

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        cos_cache: torch.Tensor,
        sin_cache: torch.Tensor,
        # kv_state: torch.Tensor,
        # score_state: torch.Tensor,
        state_cache: torch.Tensor,
        cmp_cache: torch.Tensor,
        state_cache_loc: torch.Tensor,
        state_block_tables: torch.Tensor,
        compressor_cache_loc: torch.Tensor,
        q_lens: torch.Tensor,
    ) -> None:
        if self.tp_size > 1:
            # fused_wkv_wgate 是 [wkv ; wgate] 简单拼接，沿 dim=0 等分 tp_size 份
            # 后做 gemm，all_gather 把所有 rank 的输出沿最后一维拼回来，恰好就是
            # [kv 整, score 整]，再一次 split_op 取出 kv 与 score。
            # 要求 tp_size 为偶数（已在 __init__ 里 assert）。
            weight_parts = torch.ops.rpu.split_op(
                self.fused_wkv_wgate, 2 * self.output_slice, dim=0
            )
            kv_score_parts = [
                F.linear(x.float(), weight_parts[i].to(torch.float32))
                for i in range(self.tp_size)
            ]
            state = torch.ops.rpu.all_gather_op(kv_score_parts, 2)
            # kv, score = torch.split(kv_score, self.output_dim, dim=2)
            # kv = kv_score[:,:,:self.output_dim]
            # score = kv_score[:,:,self.output_dim:]
        else:
            # 单卡：fused 布局即 [wkv ; wgate]，一次 linear 后沿输出维一拆为二。
            state = F.linear(x.float(), self.fused_wkv_wgate.to(torch.float32))
            # kv, score = torch.split(kv_score, self.output_dim, dim=2)
            # kv = kv_score[:,:,:self.output_dim]
            # score = kv_score[:,:,self.output_dim:]
        if self.overlap:
            state = F.pad(state, (0, self.head_dim * 2 * 2))
        else:
            state = F.pad(state, (0, self.head_dim * 2))
        # set_paged_kv_op 内部把 cache 按 state 的 fp32 dtype 重解释并 reshape
        # 成 [N, compress_ratio, big_dim]，返回这个 view 给 kv_compressor_op 直接用。
        state_cache = torch.ops.rpu.set_paged_kv_op(
            state_cache, state, state_cache_loc, q_lens
        )
        # torch.ops.rpu.set_paged_kv_op(
        #     kv_state, kv, state_cache_loc, q_lens
        # )
        # torch.ops.rpu.set_paged_kv_op(
        #     score_state, score, state_cache_loc, q_lens
        # )

        torch.ops.rpu.kv_compressor_op(
            state_cache,
            state_block_tables,
            self.ape,
            cmp_cache,
            compressor_cache_loc,
            self.norm.weight,
            self.norm.variance_epsilon,
            positions,
            cos_cache,
            sin_cache,
            q_lens,
            self.rope_head_dim,
            self.compress_ratio,
            self.overlap,
        )


def precompute_freqs_cis(
    dim, seqlen, original_seq_len, base, factor, beta_fast, beta_slow
) -> torch.Tensor:
    def find_correction_dim(num_rotations, dim, base, max_seq_len):
        return (
            dim
            * math.log(max_seq_len / (num_rotations * 2 * math.pi))
            / (2 * math.log(base))
        )

    def find_correction_range(low_rot, high_rot, dim, base, max_seq_len):
        low = math.floor(find_correction_dim(low_rot, dim, base, max_seq_len))
        high = math.ceil(find_correction_dim(high_rot, dim, base, max_seq_len))
        return max(low, 0), min(high, dim - 1)

    def linear_ramp_factor(min_val, max_val, dim):
        if min_val == max_val:
            max_val += 0.001
        linear_func = (torch.arange(dim, dtype=torch.float32) - min_val) / (
            max_val - min_val
        )
        return torch.clamp(linear_func, 0, 1)

    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original_seq_len > 0:
        low, high = find_correction_range(
            beta_fast, beta_slow, dim, base, original_seq_len
        )
        smooth = 1 - linear_ramp_factor(low, high, dim // 2)
        freqs = freqs / factor * (1 - smooth) + freqs * smooth
    t = torch.arange(seqlen, dtype=torch.float32)
    freqs = torch.outer(t, freqs)
    return torch.cat((freqs, freqs), dim=-1)


class DeepseekV4RotaryEmbedding(nn.Module):

    def __init__(self, args: "DeepseekV4Config"):
        super().__init__()
        seqlen = args.max_position_embeddings
        half = args.qk_rope_head_dim // 2
        self.cos_swa = nn.Parameter(torch.ones(seqlen, half, dtype=torch.float32))
        self.sin_swa = nn.Parameter(torch.ones(seqlen, half, dtype=torch.float32))
        self.cos_csa = nn.Parameter(torch.ones(seqlen, half, dtype=torch.float32))
        self.sin_csa = nn.Parameter(torch.ones(seqlen, half, dtype=torch.float32))
        self.compressor_cos = nn.Parameter(
            torch.ones(seqlen, half, dtype=torch.float32)
        )
        self.compressor_sin = nn.Parameter(
            torch.ones(seqlen, half, dtype=torch.float32)
        )

    def forward(self):
        return (
            self.cos_swa,
            self.sin_swa,
            self.cos_csa,
            self.sin_csa,
            self.compressor_cos,
            self.compressor_sin,
        )


def calc_rope_weights(
    args: "DeepseekV4Config",
) -> Tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:

    def _doubled(
        base: float, original_seq_len: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        freqs = precompute_freqs_cis(
            dim=args.qk_rope_head_dim,
            seqlen=args.max_position_embeddings,
            original_seq_len=original_seq_len,
            base=base,
            factor=args.rope_factor,
            beta_fast=args.beta_fast,
            beta_slow=args.beta_slow,
        )
        half = args.qk_rope_head_dim // 2
        return freqs[:, :half].cos(), freqs[:, :half].sin()

    cos_swa, sin_swa = _doubled(args.rope_theta, 0)
    cos_csa, sin_csa = _doubled(args.compress_rope_theta, args.original_seq_len)
    compressor_cos = cos_csa
    compressor_sin = sin_csa
    return cos_swa, sin_swa, cos_csa, sin_csa, compressor_cos, compressor_sin


def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    orig_dtype = x.dtype
    x = x.float()

    b, s, h, d = x.shape

    # interleave -> half-half
    # [x0, y0, x1, y1, ...] -> [x0, x1, ..., y0, y1, ...]
    x_half = x.reshape(b, s, h, d // 2, 2)
    x_half = x_half.transpose(3, 4)
    x_half = x_half.reshape(b, s, h, d)

    cos = cos.reshape(1, s, 1, d)
    sin = sin.reshape(1, s, 1, d)

    y_half = torch.ops.rpu.apply_rotary_pos_op(x_half, cos, sin)

    # half-half -> interleave
    # [x0', x1', ..., y0', y1', ...] -> [x0', y0', x1', y1', ...]
    y = y_half.reshape(b, s, h, 2, d // 2)
    y = y.transpose(3, 4)
    y = y.reshape(b, s, h, d)

    return y.to(orig_dtype)


def rotate_activation(x: torch.Tensor) -> torch.Tensor:
    return x  # only FP8 quant apply randomized Hadamard rotation to spread information across dims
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


class Indexer(nn.Module):
    def __init__(self, args: DeepseekV4Config, compress_ratio: int = 4):
        super().__init__()
        self.dim = args.dim
        self.compress_ratio = compress_ratio
        self.n_heads = args.index_n_heads
        self.head_dim = args.index_head_dim
        self.rope_head_dim = args.qk_rope_head_dim
        self.q_lora_rank = args.q_lora_rank
        self.index_topk = args.index_topk
        self.wq_b = nn.Linear(
            self.q_lora_rank, self.n_heads * self.head_dim, bias=False
        )
        self.weights_proj = nn.Linear(
            args.dim, args.index_n_heads, bias=False, dtype=torch.bfloat16
        )
        self.softmax_scale = self.head_dim**-0.5
        self.half = self.rope_head_dim // 2
        if compress_ratio == 4:
            self.kv_compressor_overlap = 1
            self.kv_compressor_state_block_size = 4
            self.compressor = Compressor(
                args,
                compress_ratio,
                self.head_dim,
                self.kv_compressor_state_block_size,
                self.rope_head_dim,
            )

    def forward(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        cos_cache: torch.Tensor,
        sin_cache: torch.Tensor,
        # kv_state: torch.Tensor,
        # score_state: torch.Tensor,
        state_cache: torch.Tensor,
        cmp_cache: torch.Tensor,
        state_cache_loc: torch.Tensor,
        state_block_tables: torch.Tensor,
        compressor_cache_loc: torch.Tensor,
        sparse_block_tables: torch.Tensor,
        q_lens: torch.Tensor,
    ) -> torch.Tensor:
        ratio = self.compress_ratio
        rd = self.rope_head_dim

        q = self.wq_b(qr)
        q = q.unflatten(-1, (self.n_heads, self.head_dim))

        rope_cos, rope_sin = position_embeddings
        _q_rope_input = q[..., -rd:]
        q_rope = apply_rotary_emb(_q_rope_input, rope_cos, rope_sin)
        q = torch.cat([q[..., :rd], q_rope], dim=-1)
        # q[..., -rd:] = apply_rotary_emb(q[..., -rd:], rope_cos, rope_sin)

        # q = torch.ops.rpu.transpose_head_op(self.wq_b(qr), self.head_dim)
        # q = torch.ops.rpu.dsv4_interleaved_rope_op(
        #             q, rope_cos[..., :self.half], rope_sin[..., :self.half], rd
        #         )

        q = rotate_activation(q)
        self.compressor(
            x,
            positions,
            cos_cache,
            sin_cache,
            state_cache,
            cmp_cache,
            state_cache_loc,
            state_block_tables,
            compressor_cache_loc,
            q_lens,
        )
        weights = self.weights_proj(x) * (self.n_heads**-0.5)

        start_pos = positions.view(-1)[0]
        topk_indices = torch.ops.rpu.paged_attn_score_topk_op(
            q,
            cmp_cache,
            scores_weights=weights,
            block_tables=sparse_block_tables,
            context_lens=start_pos,
            q_lens=q_lens,
            index_topk=self.index_topk,
            softmax_scale=self.softmax_scale,
            compress_ratio=ratio,
        )

        return topk_indices


class Attention(nn.Module):
    def __init__(
        self,
        layer_id: int,
        args: DeepseekV4Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.layer_id = layer_id
        self.compress_ratio = (
            int(args.compress_ratios[layer_id])
            if layer_id < len(args.compress_ratios)
            else 0
        )
        self.tp_size = args.tp_size
        self.n_heads = args.n_heads
        if self.n_heads % self.tp_size != 0:
            raise ValueError(
                f"Attention tp_size={self.tp_size} must divide n_heads={self.n_heads}"
            )
        self.n_local_heads = self.n_heads // self.tp_size
        self.head_dim = args.head_dim
        self.qk_rope_head_dim = args.qk_rope_head_dim
        self.nope_head_dim = args.head_dim - args.qk_rope_head_dim
        self.n_groups = args.o_groups
        self.n_local_groups = self.n_groups
        self.o_groups = args.o_groups
        self.o_lora_rank = args.o_lora_rank
        self.total_wo_rank = self.o_groups * self.o_lora_rank
        if self.total_wo_rank % self.tp_size != 0:
            raise ValueError(
                f"Attention tp_size={self.tp_size} must divide total wo rank={self.total_wo_rank}"
            )
        self.q_lora_rank = args.q_lora_rank
        self.eps = args.norm_eps
        self.use_non_interleaved_rope = args.use_non_interleaved_rope
        # q_ones_weight is loaded as a constant ones weight by Transformer.load_weights
        self.q_ones_weight = nn.Parameter(
            torch.ones(self.head_dim, dtype=torch.float32),
            requires_grad=False,
        )
        self.softmax_scale = self.head_dim**-0.5
        self.q_slicing = self.n_local_heads * self.head_dim
        self.wo_a_input_slicing = self.n_heads * self.head_dim // self.tp_size

        self.tp_repeats = max(1, self.tp_size // self.o_groups)
        self.wo_b_input_slicing = self.total_wo_rank * self.tp_repeats // self.tp_size
        self.wo_b_slice_ranges = [
            (i * self.wo_b_input_slicing, (i + 1) * self.wo_b_input_slicing)
            for i in range(self.tp_size)
        ]

        self.group_input_dim = self.n_heads * self.head_dim // self.o_groups
        self.q_slice_ranges = [
            (i * self.q_slicing, (i + 1) * self.q_slicing) for i in range(self.tp_size)
        ]

        self.kv_cache_dim = self.head_dim
        self.half = self.qk_rope_head_dim // 2

        # wq_a 和 wkv 都吃同一份输入 x、无 TP 切分，且仅 q_a / kv 两个分支共享同一
        # 输入，故可合并成单个 fused linear：fused_wqa_wkv 行序为 [wq_a ; wkv]。
        # 默认关闭（args.use_fused_wqa_wkv = False），打开后仅在 unquant 路径生效
        # （quant 路径保留 TxLinear 以维持其量化 metadata）。
        self.fused_wqa_wkv_enabled = (
            getattr(args, "use_fused_wqa_wkv", False) and quant_config is None
        )
        if self.fused_wqa_wkv_enabled:
            self.fused_wqa_wkv = nn.Parameter(
                torch.empty(
                    self.q_lora_rank + self.head_dim,
                    args.dim,
                    dtype=torch.get_default_dtype(),
                )
            )

            def _fused_wqa_wkv_loader(param, loaded_weight, shard_id):
                # shard_id=0 -> wq_a:  rows [0 : q_lora_rank]
                # shard_id=1 -> wkv :  rows [q_lora_rank : q_lora_rank + head_dim]
                if shard_id == 0:
                    assert loaded_weight.shape == (self.q_lora_rank, args.dim), (
                        f"fused_wqa_wkv wq_a shard expects "
                        f"{(self.q_lora_rank, args.dim)}, got "
                        f"{tuple(loaded_weight.shape)}"
                    )
                    param.data[: self.q_lora_rank].copy_(loaded_weight.to(param.dtype))
                else:
                    assert loaded_weight.shape == (self.head_dim, args.dim), (
                        f"fused_wqa_wkv wkv shard expects "
                        f"{(self.head_dim, args.dim)}, got "
                        f"{tuple(loaded_weight.shape)}"
                    )
                    param.data[self.q_lora_rank :].copy_(loaded_weight.to(param.dtype))

            self.fused_wqa_wkv.weight_loader = _fused_wqa_wkv_loader
        else:
            self.wq_a = TxLinear(
                args.dim,
                self.q_lora_rank,
                bias=False,
                quant_config=quant_config,
                pretraining_tp=1,
                tp_dim=0,
                prefix=add_prefix("wq_a", prefix),
            )
            self.wkv = TxLinear(
                args.dim,
                self.head_dim,
                bias=False,
                quant_config=quant_config,
                pretraining_tp=1,
                tp_dim=0,
                prefix=add_prefix("wkv", prefix),
            )
        self.wq_b = TxLinear(
            self.q_lora_rank,
            self.n_heads * self.head_dim,
            bias=False,
            quant_config=quant_config,
            pretraining_tp=self.tp_size,
            tp_dim=0,
            prefix=add_prefix("wq_b", prefix),
        )
        self.wo_a = TxLinear(
            self.n_heads * self.head_dim,
            self.o_lora_rank,
            bias=False,
            quant_config=quant_config,
            pretraining_tp=self.tp_size,
            tp_dim=1,
            prefix=add_prefix("wo_a", prefix),
        )
        self.wo_b = TxLinear(
            self.o_groups * self.o_lora_rank * self.tp_repeats,
            args.dim,
            bias=False,
            quant_config=quant_config,
            pretraining_tp=self.tp_size,
            tp_dim=1,
            prefix=add_prefix("wo_b", prefix),
        )

        self.q_norm = RMSNorm(self.q_lora_rank, args.norm_eps)
        self.kv_norm = RMSNorm(self.head_dim, args.norm_eps)
        self.window_size = args.window_size
        self.attn_sink = nn.Parameter(torch.zeros(self.n_heads, dtype=torch.float32))
        self.index_topk = args.index_topk

        if self.compress_ratio in (4, 128):
            if self.compress_ratio == 4:
                self.kv_compressor_overlap = 1
                self.kv_compressor_state_block_size = 4
                if self.index_topk > 0:
                    # use indexer only compress_ratio is 4
                    self.indexer = Indexer(
                        args=args, compress_ratio=self.compress_ratio
                    )
                    print(
                        f"Indexer module initialized with indexer topk: {self.index_topk}, compression ratio: {self.compress_ratio}"
                    )
                else:
                    print("Indexer module is not enabled (index_topk <= 0)")
            else:
                self.kv_compressor_overlap = 0
                self.kv_compressor_state_block_size = 8
            self.compressor = Compressor(
                args,
                self.compress_ratio,
                self.head_dim,
                self.kv_compressor_state_block_size,
                self.qk_rope_head_dim,
            )

    def forward(
        self,
        x: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        positions: torch.Tensor,
        compressor_cos_cache: torch.Tensor,
        compressor_sin_cache: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        q_lens: torch.Tensor,
        cache_loc: torch.Tensor,
        win_cache: torch.Tensor,
        cmp_cache: torch.Tensor,
        # kv_state: torch.Tensor,
        # score_state: torch.Tensor,
        state_cache: torch.Tensor,
        state_cache_loc: torch.Tensor,
        state_block_tables: torch.Tensor,
        sparse_block_tables: torch.Tensor,
        sparse_context_lens: torch.Tensor,
        compressor_cache_loc: torch.Tensor,
        indexer_state_cache: torch.Tensor,
        indexer_cmp_cache: Optional[torch.Tensor] = None,
        # indexer_kv_state: Optional[torch.Tensor] = None,
        # indexer_score_state: Optional[torch.Tensor] = None,
    ):
        bsz, seqlen, _ = x.size()
        cos_half, sin_half, sin_neg = position_embeddings
        if self.fused_wqa_wkv_enabled:
            # 单次 linear 同时算 q_a 和 kv，再用 slice 拆出来；q_a / kv 各自归一化。
            qa_kv = F.linear(x, self.fused_wqa_wkv.to(x.dtype))
            q_down = self.q_norm(qa_kv[:, :, : self.q_lora_rank])
            kv = self.kv_norm(qa_kv[:, :, self.q_lora_rank :])
        else:
            kv = self.kv_norm(self.wkv(x))
            q_down = self.q_norm(self.wq_a(x))
        kv = torch.ops.rpu.dsv4_interleaved_rope_op(
            kv, cos_half, sin_half, self.qk_rope_head_dim, self.use_non_interleaved_rope
        )
        kv_states = kv.to(win_cache.dtype)

        torch.ops.rpu.set_paged_kv_op(win_cache, kv_states, cache_loc, q_lens)
        attn_kv_cache = win_cache
        attn_block_tables = block_tables

        if self.compress_ratio != 0:
            self.compressor(
                x,
                positions,
                compressor_cos_cache,
                compressor_sin_cache,
                state_cache,
                cmp_cache,
                state_cache_loc,
                state_block_tables,
                compressor_cache_loc,
                q_lens,
            )

        if self.compress_ratio != 0:
            sparse_block_tables_local = sparse_block_tables
            sparse_kv_cache = cmp_cache
            sparse_context_lens_local = sparse_context_lens
            sparse_compress_radio = self.compress_ratio
        else:
            sparse_block_tables_local = None
            sparse_kv_cache = None
            sparse_context_lens_local = None
            sparse_compress_radio = None
            sparse_context_lens = None

        # q_down is needed for both indexer and main Q path; compute once here

        topk_indices = None
        if self.compress_ratio == 4 and hasattr(self, "indexer"):
            topk_indices = self.indexer(
                x,
                q_down,
                positions,
                position_embeddings,
                compressor_cos_cache,
                compressor_sin_cache,
                indexer_state_cache,
                indexer_cmp_cache,
                state_cache_loc,
                state_block_tables,
                compressor_cache_loc,
                sparse_block_tables_local,
                q_lens,
            )

        if self.tp_size > 1:
            wq_b_args = self.wq_b.get_slice_args(slice_size=self.q_slicing)
            q_parts = [
                torch.ops.rpu.transpose_head_op(
                    self.wq_b(q_down, **wq_b_args[i]),
                    self.head_dim,
                )
                for i in range(self.tp_size)
            ]
            q_parts = [
                torch.ops.rpu.rms_norm_op(q_part, self.q_ones_weight, self.eps)
                for q_part in q_parts
            ]
            o_parts = []
            wo_a_args = self.wo_a.get_slice_args(slice_size=self.wo_a_input_slicing)
            wo_b_args = self.wo_b.get_slice_args(slice_size=self.wo_b_input_slicing)

            for tp_rank in range(self.tp_size):
                q_part = q_parts[tp_rank]
                q_part = torch.ops.rpu.dsv4_interleaved_rope_op(
                    q_part,
                    cos_half,
                    sin_half,
                    self.qk_rope_head_dim,
                    self.use_non_interleaved_rope,
                )
                q_full = q_part.to(attn_kv_cache.dtype)

                o_local = torch.ops.rpu.paged_sparse_attention_op(
                    q_full,
                    attn_kv_cache,
                    attn_block_tables,
                    seq_lens,
                    q_lens,
                    self.attn_sink,
                    self.softmax_scale,
                    self.window_size,
                    sparse_kv_cache,
                    sparse_block_tables_local,
                    sparse_context_lens_local,
                    sparse_compress_radio,
                    self.index_topk,
                    topk_indices,
                )

                o_local = torch.ops.rpu.dsv4_interleaved_rope_op(
                    o_local,
                    cos_half,
                    sin_neg,
                    self.qk_rope_head_dim,
                    self.use_non_interleaved_rope,
                )
                o_local = o_local.transpose(1, 2).reshape(bsz, seqlen, -1)
                o_a = self.wo_a(o_local, **wo_a_args[tp_rank])

                o_b = self.wo_b(o_a, **wo_b_args[tp_rank])
                o_parts.append(o_b)

            out = torch.ops.rpu.reduce_sum_op(o_parts, self.tp_size)
            return out

        q = torch.ops.rpu.transpose_head_op(self.wq_b(q_down), self.head_dim)
        q = torch.ops.rpu.rms_norm_op(q, self.q_ones_weight, self.eps)
        q = torch.ops.rpu.dsv4_interleaved_rope_op(
            q, cos_half, sin_half, self.qk_rope_head_dim, self.use_non_interleaved_rope
        )
        q_full = q.to(attn_kv_cache.dtype)

        o = torch.ops.rpu.paged_sparse_attention_op(
            q_full,
            attn_kv_cache,
            attn_block_tables,
            seq_lens,
            q_lens,
            self.attn_sink,
            self.softmax_scale,
            self.window_size,
            sparse_kv_cache,
            sparse_block_tables_local,
            sparse_context_lens_local,
            sparse_compress_radio,
            self.index_topk,
            topk_indices,
        )
        o = torch.ops.rpu.dsv4_interleaved_rope_op(
            o, cos_half, sin_neg, self.qk_rope_head_dim, self.use_non_interleaved_rope
        )
        o = o.transpose(1, 2).reshape(bsz, seqlen, self.o_groups, self.group_input_dim)
        if getattr(self.wo_a, "weight_scale_inv", None) is not None:
            # wo_a 是分组投影：把 weight/scale 组织成 batched [G, N, K] 直接走 grouped fp8
            # gemm（a=[B,S,G,gid] x b=[G,N,gid] -> [B,S,G,N]），避免按组 python 循环 + stack。
            # process_weights_after_loading 之后 weight_scale_inv 是 [N, K/32]（每行 32 组的
            # MXFP8 scale），按 o_groups 均分最后一维得到每组的 [N, gid/32]。group_size 传完整
            # 的 group_size[0]（=128），与 apply() 一致，由 real_apply 内部再 // broadcast_num。
            qm = self.wo_a.quant_method
            w_b = self.wo_a.weight.view(
                self.o_lora_rank, self.o_groups, self.group_input_dim
            ).transpose(
                0, 1
            )  # [G, N, gid]
            s_b = self.wo_a.weight_scale_inv.view(
                self.o_lora_rank, self.o_groups, self.group_input_dim // 32
            ).transpose(
                0, 1
            )  # [G, N, gid/32]
            o = qm.real_apply(
                o,
                w_b,
                s_b,
                group_size=qm.group_size[0],
                broadcast_num=qm.broadcast_num,
                scale_dtype=torch.float8_e8m0fnu if qm.is_scale_e8m0 else None,
                out_dtype=qm.out_dtype,
            )  # [B, S, G, N]
        else:
            wo_a_weight = (
                self.wo_a.weight.to(o.dtype)
                .view(self.o_lora_rank, self.o_groups, self.group_input_dim)
                .permute(1, 2, 0)
                .unsqueeze(0)
                .unsqueeze(0)
            )
            o = torch.matmul(o.unsqueeze(-2), wo_a_weight).squeeze(-2)
        out = self.wo_b(o.flatten(2))
        return out.float()


class Gate(nn.Module):
    def __init__(
        self,
        layer_id: int,
        args: DeepseekV4Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.topk = args.n_activated_experts
        self.route_scale = args.route_scale
        self.hash = layer_id < args.n_hash_layers
        self.weight = nn.Parameter(torch.empty(args.n_routed_experts, args.dim))
        if self.hash:
            self.tid2eid = nn.Parameter(
                torch.zeros(
                    args.vocab_size, args.n_activated_experts, dtype=torch.int32
                ),
                requires_grad=False,
            )
            self.bias = None
        else:
            self.bias = nn.Parameter(
                torch.zeros(args.n_routed_experts, dtype=torch.float32)
            )

    def forward(self, x: torch.Tensor, input_ids: Optional[torch.Tensor] = None):
        scores = F.linear(x.float(), self.weight.float())
        scores = F.softplus(scores).sqrt()
        original_scores = scores

        if self.hash and input_ids is not None:
            topk_weights, indices = torch.ops.rpu.fused_topk_op(
                router_logits=original_scores, tid2eid=self.tid2eid, input_ids=input_ids
            )
            return topk_weights * self.route_scale, indices
        else:
            topk_weights, indices = torch.ops.rpu.fused_topk_op(
                original_scores,
                self.topk,
                self.bias,
            )
            return topk_weights * self.route_scale, indices


class Expert(nn.Module):
    def __init__(
        self,
        dim: int,
        inter_dim: int,
        args: DeepseekV4Config,
        quant_config: Optional[QuantizationConfig] = None,
        tp_size: int = 1,
        prefix: str = "",
    ):
        super().__init__()
        self.tp_size = tp_size
        self.w1 = TxLinear(
            dim,
            inter_dim,
            bias=False,
            quant_config=quant_config,
            pretraining_tp=self.tp_size,
            tp_dim=0,
            prefix=add_prefix("w1", prefix),
        )
        self.w2 = TxLinear(
            inter_dim,
            dim,
            bias=False,
            quant_config=quant_config,
            pretraining_tp=self.tp_size,
            tp_dim=1,
            prefix=add_prefix("w2", prefix),
        )
        self.w3 = TxLinear(
            dim,
            inter_dim,
            bias=False,
            quant_config=quant_config,
            pretraining_tp=self.tp_size,
            tp_dim=0,
            prefix=add_prefix("w3", prefix),
        )
        self.topk = args.n_activated_experts

    def forward(self, x: torch.Tensor):
        if self.tp_size > 1:
            w1_args = self.w1.get_slice_args()
            w3_args = self.w3.get_slice_args()
            w2_args = self.w2.get_slice_args()
            gates = [self.w1(x, **w1_args[i]).float() for i in range(self.tp_size)]
            ups = [self.w3(x, **w3_args[i]).float() for i in range(self.tp_size)]
            mids = [
                (F.silu(gates[i]) * ups[i]).to(x.dtype) for i in range(self.tp_size)
            ]
            return [self.w2(mids[i], **w2_args[i]) for i in range(self.tp_size)]
        gate = self.w1(x).float()
        up = self.w3(x).float()
        y = (F.silu(gate) * up).to(x.dtype)
        return self.w2(y)


class PackedExperts(nn.Module):

    # Mapping from (ckpt_suffix) -> (stacked_param_name, per_expert: bool)
    _EXPERT_STACKED_PARAMS_MAPPING_QUANT = {
        "w1.weight": ("packed_gate_weights", True),
        "w1.output_scale": ("packed_gate_scales", True),
        "w3.weight": ("packed_up_weights", True),
        "w3.output_scale": ("packed_up_scales", True),
        "w3.input_scale": ("in_scales", False),
        "w2.qweight": ("packed_down_weights", True),
        "w2.qzeros": ("packed_down_zeros", True),
        "w2.scales": ("packed_down_scales", True),
    }

    _EXPERT_STACKED_PARAMS_MAPPING_FLOAT = {
        "w1.weight": ("gate_proj", True),
        "w3.weight": ("up_proj", True),
        "w2.weight": ("down_proj", True),
    }

    # FP8 (W4A8): packed FP4 weights (int8) with per-block float8_e8m0fnu scales.
    # Weight shape: [E, I, H//2] (gate/up) or [E, H, I//2] (down); scale shape:
    # [E, I, H//32] or [E, H, I//32] accordingly.
    _EXPERT_STACKED_PARAMS_MAPPING_FP8 = {
        "w1.weight": ("gate_proj", True),
        "w1.scale": ("gate_proj_scale_inv", True),
        "w3.weight": ("up_proj", True),
        "w3.scale": ("up_proj_scale_inv", True),
        "w2.weight": ("down_proj", True),
        "w2.scale": ("down_proj_scale_inv", True),
    }

    def __init__(
        self,
        args: DeepseekV4Config,
        quant_config: Optional[QuantizationConfig] = None,
        tp_size: int = 1,
        num_experts: Optional[int] = None,
        top_k: Optional[int] = None,
    ):
        super().__init__()
        self.num_experts = (
            num_experts if num_experts is not None else args.n_routed_experts
        )
        self.top_k = top_k if top_k is not None else args.n_activated_experts
        self.hidden_size = args.dim
        self.intermediate_size = args.moe_inter_dim
        self.tp_size = tp_size
        self.slice_size = self.intermediate_size // self.tp_size
        self.swiglu_limit = args.swiglu_limit
        self.quant_config = quant_config
        self._is_quant = quant_config is not None
        self.is_fp8 = quant_config.__class__.__name__ == "TXFP8QuantConfig"
        self.use_moe_flot32 = args.use_moe_flot32
        self.high_precision = 1 if self.use_moe_flot32 else 0

        if self._is_quant and not self.is_fp8:
            E = self.num_experts
            H = self.hidden_size
            I = self.intermediate_size
            c = 32 // quant_config.weight_width
            g = quant_config.group_size
            fdtype = dtype_map[quant_config.fdtype]

            self.w_slice = I // self.tp_size
            self.down_slice = self.w_slice // g
            self.slice_size = self.w_slice

            # W8A8 gate/up weights [E, I, H] (cout, cin) for F.linear
            self.packed_gate_weights = nn.Parameter(
                torch.empty(E, I, H, dtype=torch.int8), requires_grad=False
            )
            self.packed_up_weights = nn.Parameter(
                torch.empty(E, I, H, dtype=torch.int8), requires_grad=False
            )
            self.packed_gate_scales = nn.Parameter(
                torch.zeros(E, I, dtype=torch.bfloat16), requires_grad=False
            )
            self.packed_up_scales = nn.Parameter(
                torch.zeros(E, I, dtype=torch.bfloat16), requires_grad=False
            )

            # W8A16 down weights, zeros, scales
            self.packed_down_weights = nn.Parameter(
                torch.empty(E, I, H // c, dtype=torch.int32), requires_grad=False
            )
            self.packed_down_zeros = nn.Parameter(
                torch.empty(E, I // g, H // c, dtype=torch.int32), requires_grad=False
            )
            self.packed_down_scales = nn.Parameter(
                torch.empty(E, I // g, H, dtype=fdtype), requires_grad=False
            )

            # Shared input scale (loaded from expert 0's up_proj.input_scale)
            self.in_scales = nn.Parameter(
                torch.ones(1, dtype=fdtype), requires_grad=False
            )
            self.in_zeros = torch.tensor(0)
            self.packed_up_zeros = None
            self.packed_gate_zeros = None
        else:
            if not self.is_fp8:
                self.slice_size = self.intermediate_size // self.tp_size
                self.gate_proj = nn.Parameter(
                    torch.empty(
                        self.num_experts, self.intermediate_size, self.hidden_size
                    )
                )
                self.up_proj = nn.Parameter(
                    torch.empty(
                        self.num_experts, self.intermediate_size, self.hidden_size
                    )
                )
                self.down_proj = nn.Parameter(
                    torch.empty(
                        self.num_experts, self.hidden_size, self.intermediate_size
                    )
                )
            else:
                self.group_size = quant_config.group_size
                self.is_scale_e8m0 = getattr(quant_config, "is_scale_e8m0", False)
                self.need_post_process = False  # True
                self.scale_dtype = (
                    torch.float8_e8m0fnu if self.is_scale_e8m0 else torch.float32
                )
                self.gate_proj = nn.Parameter(
                    torch.empty(
                        self.num_experts,
                        self.intermediate_size,
                        self.hidden_size // 2,
                        dtype=torch.int8,
                    ),
                    requires_grad=False,
                )
                self.gate_proj_scale_inv = nn.Parameter(
                    torch.empty(
                        self.num_experts,
                        self.intermediate_size,
                        self.hidden_size // 32,
                        dtype=torch.float8_e8m0fnu,
                    ),
                    requires_grad=False,
                )
                self.up_proj = nn.Parameter(
                    torch.empty(
                        self.num_experts,
                        self.intermediate_size,
                        self.hidden_size // 2,
                        dtype=torch.int8,
                    ),
                    requires_grad=False,
                )
                self.up_proj_scale_inv = nn.Parameter(
                    torch.empty(
                        self.num_experts,
                        self.intermediate_size,
                        self.hidden_size // 32,
                        dtype=torch.float8_e8m0fnu,
                    ),
                    requires_grad=False,
                )
                self.down_proj = nn.Parameter(
                    torch.empty(
                        self.num_experts,
                        self.hidden_size,
                        self.intermediate_size // 2,
                        dtype=torch.int8,
                    ),
                    requires_grad=False,
                )
                self.down_proj_scale_inv = nn.Parameter(
                    torch.empty(
                        self.num_experts,
                        self.hidden_size,
                        self.intermediate_size // 32,
                        dtype=torch.float8_e8m0fnu,
                    ),
                    requires_grad=False,
                )

    # def process_weights_after_loading(self):
    #     for w, w_s in [
    #         (self.gate_proj, self.gate_proj_scale_inv),
    #         (self.up_proj, self.up_proj_scale_inv),
    #         (self.down_proj, self.down_proj_scale_inv),
    #     ]:
    #         w_t = []
    #         n_s_t = []
    #         for i in range(self.num_experts):
    #             de_w = _cast_e2m1fn_to_bf16(w.data[i], w_s.data[i])
    #             n_w, n_s = torch.ops.rpu.act_quant_b_op(
    #                 de_w,
    #                 block_size=self.group_size[0],
    #                 broadcast_num=self.group_size[0] // 32,
    #                 scale_dtype=torch.float8_e8m0fnu,
    #             )
    #             with torch.no_grad():
    #                 # w.data[i] = n_w
    #                 w_t.append(n_w.unsqueeze(0))
    #                 n_s_t.append(n_s.unsqueeze(0))
    #         w_s.data = torch.cat(n_s_t, dim=0)
    #         w.data = torch.cat(w_t, dim=0)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:

        if self.tp_size > 1:
            if self._is_quant and not self.is_fp8:
                packed_up_weights = torch.ops.rpu.split_op(
                    self.packed_up_weights, self.w_slice, dim=1
                )
                packed_gate_weights = torch.ops.rpu.split_op(
                    self.packed_gate_weights, self.w_slice, dim=1
                )
                packed_gate_scales = torch.ops.rpu.split_op(
                    self.packed_gate_scales, self.w_slice, dim=1
                )
                packed_up_scales = torch.ops.rpu.split_op(
                    self.packed_up_scales, self.w_slice, dim=1
                )

                packed_down_weights = torch.ops.rpu.split_op(
                    self.packed_down_weights, self.w_slice, dim=1
                )
                packed_down_zeros = torch.ops.rpu.split_op(
                    self.packed_down_zeros, self.down_slice, dim=1
                )
                packed_down_scales = torch.ops.rpu.split_op(
                    self.packed_down_scales, self.down_slice, dim=1
                )

                routed_parts = []
                for tp_rank in range(self.tp_size):
                    expert_out = torch.ops.rpu.expert_mlp_quant_op(
                        hidden_states,
                        top_k_index,
                        self.in_zeros,
                        self.in_scales,
                        packed_up_weights[tp_rank],
                        packed_up_scales[tp_rank],
                        packed_gate_weights[tp_rank],
                        packed_gate_scales[tp_rank],
                        packed_down_weights[tp_rank],
                        packed_down_zeros[tp_rank],
                        packed_down_scales[tp_rank],
                        self.num_experts,
                        self.top_k,
                        self.packed_up_zeros,
                        self.packed_gate_zeros,
                    )
                    if self.num_experts == 1:
                        routed_parts.append(expert_out)
                    else:
                        routed = torch.ops.rpu.combine_expert_op(
                            expert_out, top_k_weights.to(torch.bfloat16), self.top_k
                        )
                        routed_parts.append(routed)
                if self.num_experts == 1:
                    return routed_parts
                return [
                    routed.reshape(routed.shape[1], self.hidden_size)
                    for routed in routed_parts
                ]
            elif self.is_fp8:
                # FP4 packed 路由专家沿中间维 I 做 TP 切分。gate/up 权重是 [E, I, H//2]，
                # I 在 dim=1 且未打包 → 步长 slice_size；其 scale [E, I, H//32] 的 I 同样
                # 未打包 → 步长 slice_size。down 权重是 [E, H, I//2]，I 在 dim=2 且按 2 个/
                # 字节打包 → 步长 slice_size//2；其 scale [E, H, I//32] 每 32 元素一块 →
                # 步长 slice_size//32。
                up = torch.ops.rpu.split_op(self.up_proj, self.slice_size, dim=1)
                up_scales = torch.ops.rpu.split_op(
                    self.up_proj_scale_inv, self.slice_size, dim=1
                )
                gate = torch.ops.rpu.split_op(self.gate_proj, self.slice_size, dim=1)
                gate_scales = torch.ops.rpu.split_op(
                    self.gate_proj_scale_inv, self.slice_size, dim=1
                )
                down = torch.ops.rpu.split_op(
                    self.down_proj, self.slice_size // 2, dim=2
                )
                down_scales = torch.ops.rpu.split_op(
                    self.down_proj_scale_inv, self.slice_size // 32, dim=2
                )
                routed_parts = []
                for tp_rank in range(self.tp_size):
                    expert_out = torch.ops.rpu.expert_mlp_w4a8_fp8_fp4_op(
                        hidden_states,
                        top_k_index,
                        up[tp_rank],
                        up_scales[tp_rank],
                        gate[tp_rank],
                        gate_scales[tp_rank],
                        down[tp_rank],
                        down_scales[tp_rank],
                        self.num_experts,
                        self.top_k,
                        self.swiglu_limit,
                        self.high_precision,
                        block_size=32,
                        scale_dtype=self.scale_dtype,
                    )
                    if self.num_experts == 1:
                        routed_parts.append(expert_out)
                    else:
                        routed = torch.ops.rpu.combine_expert_op(
                            expert_out, top_k_weights, self.top_k
                        )
                        routed_parts.append(routed)
                return routed_parts
            else:
                routed_parts = []
                up = torch.ops.rpu.split_op(self.up_proj, self.slice_size, dim=1)
                gate = torch.ops.rpu.split_op(self.gate_proj, self.slice_size, dim=1)
                down = torch.ops.rpu.split_op(self.down_proj, self.slice_size, dim=2)
                for tp_rank in range(self.tp_size):
                    expert_out = torch.ops.rpu.expert_mlp_op(
                        hidden_states,
                        top_k_index,
                        up[tp_rank],
                        gate[tp_rank],
                        down[tp_rank],
                        self.num_experts,
                        self.top_k,
                        self.swiglu_limit,
                        self.high_precision,
                    )
                    if self.num_experts == 1:
                        routed_parts.append(expert_out)
                    else:
                        routed = torch.ops.rpu.combine_expert_op(
                            expert_out, top_k_weights.to(torch.bfloat16), self.top_k
                        )
                        routed_parts.append(routed)
                return routed_parts

        if self._is_quant and not self.is_fp8:
            expert_out = torch.ops.rpu.expert_mlp_quant_op(
                hidden_states,
                top_k_index,
                self.in_zeros,
                self.in_scales,
                self.packed_up_weights,
                self.packed_up_scales,
                self.packed_gate_weights,
                self.packed_gate_scales,
                self.packed_down_weights,
                self.packed_down_zeros,
                self.packed_down_scales,
                self.num_experts,
                self.top_k,
                self.packed_up_zeros,
                self.packed_gate_zeros,
            )
        else:
            if not self.is_fp8:
                expert_out = torch.ops.rpu.expert_mlp_op(
                    hidden_states,
                    top_k_index,
                    self.up_proj,
                    self.gate_proj,
                    self.down_proj,
                    self.num_experts,
                    self.top_k,
                    self.swiglu_limit,
                    self.high_precision,
                )
            else:
                expert_out = torch.ops.rpu.expert_mlp_w4a8_fp8_fp4_op(
                    hidden_states,
                    top_k_index,
                    self.up_proj,
                    self.up_proj_scale_inv,
                    self.gate_proj,
                    self.gate_proj_scale_inv,
                    self.down_proj,
                    self.down_proj_scale_inv,
                    self.num_experts,
                    self.top_k,
                    self.swiglu_limit,
                    self.high_precision,
                    block_size=32,
                    scale_dtype=self.scale_dtype,
                )
        if self.num_experts == 1:
            return expert_out
        output = torch.ops.rpu.combine_expert_op(expert_out, top_k_weights, self.top_k)
        return output


class MoE(nn.Module):
    def __init__(
        self,
        layer_id: int,
        args: DeepseekV4Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        shared_expert_use_packed_experts: bool = False,
    ):
        super().__init__()
        self.dim = args.dim
        self.tp_size = args.tp_size
        self.use_moe_flot32 = args.use_moe_flot32
        self.n_routed_experts = args.n_routed_experts
        self.gate = Gate(
            layer_id, args, quant_config=quant_config, prefix=add_prefix("gate", prefix)
        )
        self.hash = layer_id < args.n_hash_layers
        self.experts = PackedExperts(
            args,
            quant_config=quant_config,
            tp_size=self.tp_size,
        )
        self.is_quant = quant_config is not None
        if self.is_quant and shared_expert_use_packed_experts:
            self.shared_experts = PackedExperts(
                args,
                quant_config=quant_config,
                tp_size=self.tp_size,
                num_experts=1,
                top_k=1,
            )
            self.shared_indices = nn.Parameter(
                torch.zeros(1, 1, 1, dtype=torch.int32),
                requires_grad=False,
            )
            self.shared_weights_buf = nn.Parameter(
                torch.ones(1, 1, 1, dtype=torch.float32),
                requires_grad=False,
            )
        else:
            self.shared_experts = Expert(
                args.dim,
                args.moe_inter_dim,
                args,
                quant_config=quant_config,
                tp_size=self.tp_size,
                prefix=add_prefix("shared_experts", prefix),
            )

    def forward(self, x: torch.Tensor, input_ids: Optional[torch.Tensor] = None):
        weights, indices = self.gate(x, input_ids)
        if isinstance(self.shared_experts, PackedExperts):
            shared_indices = self.shared_indices.expand(
                weights.shape[0], weights.shape[1], 1
            )
            shared_weights = self.shared_weights_buf.expand(
                weights.shape[0], weights.shape[1], 1
            )
            if self.tp_size > 1:
                routed_parts = self.experts(x, indices, weights)
                shared_parts = self.shared_experts(x, shared_indices, shared_weights)
                out_parts = [
                    routed_parts[i] + shared_parts[i] for i in range(self.tp_size)
                ]
                return torch.ops.rpu.reduce_sum_op(out_parts, self.tp_size)
            return self.experts(x, indices, weights) + self.shared_experts(
                x, shared_indices, shared_weights
            )
        if self.tp_size > 1:
            routed_parts = self.experts(x, indices, weights)
            shared_parts = self.shared_experts(x)
            out_parts = [routed_parts[i] + shared_parts[i] for i in range(self.tp_size)]
            return torch.ops.rpu.reduce_sum_op(out_parts, self.tp_size)
        routed = self.experts(x, indices, weights)
        return routed + self.shared_experts(x)


class Block(nn.Module):
    def __init__(
        self,
        layer_id: int,
        args: DeepseekV4Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        shared_expert_use_packed_experts: bool = False,
    ):
        super().__init__()
        self.attn = Attention(
            layer_id, args, quant_config=quant_config, prefix=add_prefix("attn", prefix)
        )
        self.ffn = MoE(
            layer_id,
            args,
            quant_config=quant_config,
            prefix=add_prefix("ffn", prefix),
            shared_expert_use_packed_experts=shared_expert_use_packed_experts,
        )
        self.attn_norm = RMSNorm(args.dim, args.norm_eps)
        self.ffn_norm = RMSNorm(args.dim, args.norm_eps)
        self.tp_size = args.tp_size
        self.use_mhc_tp = args.use_mhc_tp
        self.hc_mult = args.hc_mult
        self.hc_sinkhorn_iters = args.hc_sinkhorn_iters
        self.hc_eps = args.norm_eps
        self.norm_eps = args.norm_eps
        mix_hc = (2 + self.hc_mult) * self.hc_mult
        hc_dim = self.hc_mult * args.dim
        self.hc_slice = hc_dim // self.tp_size
        self.hc_slice_ranges = [
            (i * self.hc_slice, (i + 1) * self.hc_slice) for i in range(self.tp_size)
        ]
        with set_dtype(torch.bfloat16):
            self.hc_attn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim))
            self.hc_ffn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim))
        with set_dtype(torch.float32):
            self.hc_attn_base = nn.Parameter(torch.zeros(mix_hc))
            self.hc_ffn_base = nn.Parameter(torch.zeros(mix_hc))
            self.hc_attn_scale = nn.Parameter(torch.ones(3))
            self.hc_ffn_scale = nn.Parameter(torch.ones(3))
        # hc_ones_weight is loaded as a constant ones weight by Transformer.load_weights
        self.hc_ones_weight = nn.Parameter(
            torch.ones(hc_dim, dtype=torch.float32),
            requires_grad=False,
        )
        self.dim = args.dim
        self.hc_dim = hc_dim
        self.use_fused_hc_pre = args.use_fused_hc_pre
        self.use_fused_hc_post = args.use_fused_hc_post
        self.use_attn_infer = args.use_attn_infer

    def hc_pre(
        self,
        x: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
    ):
        if self.use_fused_hc_pre:
            x_float = x if x.dtype == torch.float32 else x.float()
            return torch.ops.rpu.hc_pre_op(
                x_float,
                hc_fn,
                hc_scale,
                hc_base,
                None,
                self.norm_eps,
                self.hc_mult,
                self.hc_sinkhorn_iters,
                self.hc_eps,
            )
        shape, dtype = x.size(), x.dtype
        x_flat = x.flatten(2)
        x_bf16 = x_flat if x_flat.dtype == torch.bfloat16 else x_flat.to(torch.bfloat16)
        x_norm = torch.ops.rpu.rms_norm_op(x_bf16, self.hc_ones_weight, self.norm_eps)
        if self.use_mhc_tp and self.tp_size > 1:
            x_norm_parts = [
                torch.ops.rpu.tp_shared_slice_op(
                    x_norm,
                    [0, 0, self.hc_slice_ranges[i][0]],
                    [x_flat.shape[0], x_flat.shape[1], self.hc_slice_ranges[i][1]],
                    1,
                    2,
                )
                for i in range(self.tp_size)
            ]
            hc_fn_parts = torch.ops.rpu.split_op(hc_fn, self.hc_slice, dim=1)
            mixes_parts = [
                F.linear(x_norm_parts[i].float(), hc_fn_parts[i].float())
                for i in range(self.tp_size)
            ]
            mixes = torch.ops.rpu.reduce_sum_op(mixes_parts, self.tp_size)
        else:
            mixes = F.linear(x_norm.float(), hc_fn.float())
        pre, post, comb = torch.ops.rpu.hc_split_sinkhorn(
            mixes, hc_scale, hc_base, self.hc_mult, self.hc_sinkhorn_iters, self.hc_eps
        )
        y = torch.matmul(
            pre.unsqueeze(2).to(torch.bfloat16), x_bf16.view(shape)
        ).squeeze(2)
        return y, post, comb

    def hc_post(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ):
        if self.use_fused_hc_post:
            return torch.ops.rpu.hc_post_op(x, residual, post, comb)
        if x.dim() == 2:
            x = x.unsqueeze(0)
        x = torch.ops.rpu.repeat_interleave_op(x.unsqueeze(-2), self.hc_mult, dim=2)
        residual = (
            residual
            if residual.dtype == torch.bfloat16
            else residual.to(torch.bfloat16)
        )
        comb = comb if comb.dtype == torch.bfloat16 else comb.to(torch.bfloat16)
        hc = torch.matmul(comb.transpose(-1, -2).float(), residual.float())
        y = x * post.unsqueeze(-1) + hc
        return y

    def forward(
        self,
        x: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        positions: torch.Tensor,
        compressor_cos_cache: torch.Tensor,
        compressor_sin_cache: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        q_lens: torch.Tensor,
        cache_loc: torch.Tensor,
        input_ids: torch.Tensor,
        win_cache: torch.Tensor,
        cmp_cache: torch.Tensor,
        # kv_state: torch.Tensor,
        # score_state: torch.Tensor,
        state_cache: torch.Tensor,
        state_cache_loc: torch.Tensor,
        state_block_tables: torch.Tensor,
        sparse_block_tables: torch.Tensor,
        sparse_context_lens: torch.Tensor,
        compressor_cache_loc: torch.Tensor,
        indexer_state_cache: torch.Tensor,
        indexer_cmp_cache: Optional[torch.Tensor] = None,
    ):
        residual = x
        x, post, comb = self.hc_pre(
            x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base
        )
        x = self.attn_norm(x)
        x = self.attn(
            x,
            position_embeddings,
            positions,
            compressor_cos_cache,
            compressor_sin_cache,
            block_tables,
            seq_lens,
            q_lens,
            cache_loc,
            win_cache,
            cmp_cache,
            state_cache,
            state_cache_loc,
            state_block_tables,
            sparse_block_tables,
            sparse_context_lens,
            compressor_cache_loc,
            indexer_state_cache,
            indexer_cmp_cache,
        )
        x = self.hc_post(x, residual, post, comb)

        residual = x
        x, post, comb = self.hc_pre(
            x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base
        )
        x = self.ffn_norm(x)
        x = self.ffn(x, input_ids)
        x = self.hc_post(x, residual, post, comb)
        return x


class ParallelHead(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        dim: int,
        norm_eps: float = 1e-6,
        hc_eps: float = 1e-6,
        tp_size: int = 1,
        use_mhc_tp: bool = False,
        hc_mult: int = 1,
    ):
        super().__init__()
        self.norm_eps = norm_eps
        self.hc_eps = hc_eps
        self.tp_size = tp_size
        self.use_mhc_tp = use_mhc_tp
        self.weight = nn.Parameter(torch.empty(vocab_size, dim, dtype=torch.float32))
        # hc_ones_weight is loaded as a constant ones weight by Transformer.load_weights
        self.hc_ones_weight = nn.Parameter(
            torch.ones(hc_mult * dim, dtype=torch.float32),
            requires_grad=False,
        )
        self.dim = dim
        self.hc_mult = hc_mult

    def hc_head(
        self,
        x: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
    ):
        shape = x.size()
        x_flat = x.flatten(2)
        x_bf16 = x_flat if x_flat.dtype == torch.bfloat16 else x_flat.to(torch.bfloat16)
        x_norm = torch.ops.rpu.rms_norm_op(x_bf16, self.hc_ones_weight, self.norm_eps)
        if self.use_mhc_tp and self.tp_size > 1:
            hc_slice = hc_fn.shape[1] // self.tp_size
            x_norm_parts = [
                torch.ops.rpu.tp_shared_slice_op(
                    x_norm,
                    [0, 0, i * hc_slice],
                    [x_flat.shape[0], x_flat.shape[1], (i + 1) * hc_slice],
                    1,
                    2,
                )
                for i in range(self.tp_size)
            ]
            hc_fn_parts = torch.ops.rpu.split_op(hc_fn, hc_slice, dim=1)
            mixes_parts = [
                F.linear(x_norm_parts[i].float(), hc_fn_parts[i].float())
                for i in range(self.tp_size)
            ]
            mixes = torch.ops.rpu.reduce_sum_op(mixes_parts, self.tp_size)
        else:
            mixes = F.linear(x_norm.float(), hc_fn.float())
        pre = torch.sigmoid(mixes * hc_scale + hc_base) + self.hc_eps
        return torch.matmul(
            pre.unsqueeze(2).to(torch.bfloat16), x_bf16.view(shape)
        ).squeeze(2)


class Transformer(nn.Module):
    def __init__(
        self,
        config: DeepseekV4Config,
        target_layer: Optional[int] = None,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        shared_expert_use_packed_experts: bool = False,
    ):
        super().__init__()
        args = config
        self.config = config
        self.hc_mult = args.hc_mult
        self.target_layer = target_layer
        self.embed = ParallelEmbedding(args.vocab_size, args.dim)
        if target_layer is None:
            self.start_layer = 0
            self.end_layer = args.n_layers
            self.layers = nn.ModuleList(
                [
                    Block(
                        layer_id,
                        args,
                        quant_config=quant_config,
                        prefix=add_prefix(f"layers.{layer_id}", prefix),
                        shared_expert_use_packed_experts=shared_expert_use_packed_experts,
                    )
                    for layer_id in range(args.n_layers)
                ]
            )
        else:
            self.start_layer = target_layer
            self.end_layer = target_layer + 1
            self.layers = nn.ModuleList(
                [
                    Block(
                        layer_id,
                        args,
                        quant_config=quant_config,
                        prefix=add_prefix(f"layers.{layer_id}", prefix),
                        shared_expert_use_packed_experts=shared_expert_use_packed_experts,
                    )
                    for layer_id in range(self.start_layer, self.end_layer)
                ]
            )
        self.rotary_emb = DeepseekV4RotaryEmbedding(args=config)
        self.norm = RMSNorm(args.dim, args.norm_eps)
        self.head = ParallelHead(
            args.vocab_size,
            args.dim,
            args.norm_eps,
            args.hc_eps,
            args.tp_size,
            args.use_mhc_tp,
            args.hc_mult,
        )
        hc_dim = self.hc_mult * args.dim
        with set_dtype(torch.bfloat16):
            self.hc_head_fn = nn.Parameter(torch.empty(self.hc_mult, hc_dim))
        with set_dtype(torch.float32):
            self.hc_head_base = nn.Parameter(torch.zeros(self.hc_mult))
            self.hc_head_scale = nn.Parameter(torch.ones(1))

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_tables: List[torch.Tensor],
        seq_lens: torch.Tensor,
        q_lens: torch.Tensor,
        cache_loc: List[torch.Tensor],
        largest_cache: List[torch.Tensor],
        middle_cache: List[torch.Tensor],
        small_cache: List[torch.Tensor],
        state_cache_loc: List[torch.Tensor],
        c4a_state_block_tables: torch.Tensor,
        c128a_state_block_tables: torch.Tensor,
        sparse_block_tables: torch.Tensor,
        sparse_context_lens: List[torch.Tensor],
        c4a_cache_loc: torch.Tensor,
        c128a_cache_loc: torch.Tensor,
        indexer_cmp_cache: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        # share_cache 物理布局：偶数层共用一份 largest_cache slot 作为 SWA win_cache；
        # c4a / c128a 层把同一块 largest_cache slot 当作 state_cache（cr==4 用
        # largest_cache[csa_index] 作为 cmp_cache，cr==128 用 small_cache[hca_index]
        # 作为 cmp_cache）。Indexer 自己的 state_cache 走 middle_cache，不跟主 attention 共享。
        h = self.embed(input_ids)
        h = torch.ops.rpu.repeat_interleave_op(h.unsqueeze(2), self.hc_mult, dim=2)

        (
            rope_cos_swa,
            rope_sin_swa,
            rope_cos_csa,
            rope_sin_csa,
            compressor_cos_cache,
            compressor_sin_cache,
        ) = self.rotary_emb()
        swa_cos = torch.ops.rpu.gather_cache_op(rope_cos_swa, positions, 0)
        swa_sin = torch.ops.rpu.gather_cache_op(rope_sin_swa, positions, 0)
        swa_sin_neg = -swa_sin

        csa_cos = torch.ops.rpu.gather_cache_op(rope_cos_csa, positions, 0)
        csa_sin = torch.ops.rpu.gather_cache_op(rope_sin_csa, positions, 0)
        csa_sin_neg = -csa_sin

        compress_index = 0
        csa_index = 0
        hca_index = 0
        for layer_idx, layer in enumerate(self.layers):
            # print(f"compress_index {compress_index} csa_index {csa_index} hca_index {hca_index}")
            cr = layer.attn.compress_ratio
            if cr == 0:
                position_embeddings = (swa_cos, swa_sin, swa_sin_neg)
            else:
                position_embeddings = (csa_cos, csa_sin, csa_sin_neg)
            has_indexer = cr == 4 and hasattr(layer.attn, "indexer")
            h = layer(
                h,
                position_embeddings,
                positions,
                compressor_cos_cache,
                compressor_sin_cache,
                block_tables[layer_idx % 2],
                seq_lens,
                q_lens,
                cache_loc[layer_idx % 2],
                input_ids,
                # win_cache: shared largest_cache slot (one per pair of layers)
                largest_cache[layer_idx // 2],
                # cmp_cache
                (
                    None
                    if cr == 0
                    else largest_cache[csa_index] if cr == 4 else small_cache[hca_index]
                ),
                # state_cache (= state_cache for compressor)
                None if cr == 0 else largest_cache[compress_index // 2],
                # state_cache_loc
                None if cr == 0 else state_cache_loc[compress_index % 2],
                # state_block_tables
                (
                    None
                    if cr == 0
                    else c4a_state_block_tables if cr == 4 else c128a_state_block_tables
                ),
                # sparse_block_tables
                None if cr == 0 else sparse_block_tables,
                # sparse_context_lens
                (
                    None
                    if cr == 0
                    else sparse_context_lens[0] if cr == 4 else sparse_context_lens[1]
                ),
                # compressor_cache_loc
                (None if cr == 0 else c4a_cache_loc if cr == 4 else c128a_cache_loc),
                # indexer_state_cache (Indexer state cache slot; None for non-indexer layers)
                middle_cache[layer_idx] if has_indexer else None,
                # indexer_cmp_cache
                (
                    indexer_cmp_cache[layer_idx]
                    if has_indexer and indexer_cmp_cache is not None
                    else None
                ),
            )
            if cr > 0:
                compress_index += 1
                if cr == 4:
                    csa_index += 1
                elif cr == 128:
                    hca_index += 1
        h = self.head.hc_head(h, self.hc_head_fn, self.hc_head_scale, self.hc_head_base)
        return self.norm(h)

    def load_weights(
        self,
        weights: Iterable[Tuple[str, torch.Tensor]],
        params_dict: Optional[dict] = None,
    ) -> set[str]:
        if params_dict is None:
            params_dict = dict(self.named_parameters(remove_duplicate=False))
        loaded_params: set[str] = set()
        rope_tensors = calc_rope_weights(self.config)
        rope_keys = (
            "cos_swa",
            "sin_swa",
            "cos_csa",
            "sin_csa",
            "compressor_cos",
            "compressor_sin",
        )
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            # fused_wkv_wgate 是 nn.Parameter（无 .weight 后缀），所以这里把源
            # 权重的 ".weight" 一起替换掉。
            # attn.compressor.* 和 attn.indexer.compressor.* 都用同一个 Compressor
            # 类，各自有自己的 fused_wkv_wgate，分别映射。
            ("attn.compressor.fused_wkv_wgate", "attn.compressor.wkv.weight", 0),
            ("attn.compressor.fused_wkv_wgate", "attn.compressor.wgate.weight", 1),
            (
                "attn.indexer.compressor.fused_wkv_wgate",
                "attn.indexer.compressor.wkv.weight",
                0,
            ),
            (
                "attn.indexer.compressor.fused_wkv_wgate",
                "attn.indexer.compressor.wgate.weight",
                1,
            ),
            # Attention.wq_a + Attention.wkv 融合为 fused_wqa_wkv（仅 unquant 路径）。
            # 注意：weight_name 用 "attn.wq_a.weight" 不会误捕 wq_b（前缀更长）；
            # "attn.wkv.weight" 也不会误捕 compressor / indexer.compressor 下的 wkv
            # （那些前缀是 attn.compressor / attn.indexer.compressor）。
            ("attn.fused_wqa_wkv", "attn.wq_a.weight", 0),
            ("attn.fused_wqa_wkv", "attn.wkv.weight", 1),
        ]
        for key, tensor in zip(rope_keys, rope_tensors):
            for full_key in (f"rotary_emb.{key}", f"model.rotary_emb.{key}"):
                if full_key in params_dict:
                    param = params_dict[full_key]
                    default_weight_loader(param, tensor.to(param.dtype))
                    loaded_params.add(full_key)
                    break

        # Load constant ones weights for Attention.q_ones_weight and Block.hc_ones_weight.
        # These are placeholder Parameters in __init__ and are filled with ones here,
        # mirroring how rotary_emb loads its cos/sin tables from a runtime computation.
        for layer in self.layers:
            attn = layer.attn
            layer_id = attn.layer_id
            q_ones_key = f"layers.{layer_id}.attn.q_ones_weight"
            if q_ones_key in params_dict:
                default_weight_loader(
                    params_dict[q_ones_key],
                    torch.ones(attn.head_dim, dtype=torch.float32),
                )
                loaded_params.add(q_ones_key)
            hc_ones_key = f"layers.{layer_id}.hc_ones_weight"
            if hc_ones_key in params_dict:
                default_weight_loader(
                    params_dict[hc_ones_key],
                    torch.ones(layer.hc_dim, dtype=torch.float32),
                )
                loaded_params.add(hc_ones_key)
            shared_indices_key = f"layers.{layer_id}.ffn.shared_indices"
            if shared_indices_key in params_dict:
                default_weight_loader(
                    params_dict[shared_indices_key],
                    torch.zeros(1, 1, 1, dtype=torch.int32),
                )
                loaded_params.add(shared_indices_key)
            shared_weights_key = f"layers.{layer_id}.ffn.shared_weights_buf"
            if shared_weights_key in params_dict:
                default_weight_loader(
                    params_dict[shared_weights_key],
                    torch.ones(1, 1, 1, dtype=torch.float32),
                )
                loaded_params.add(shared_weights_key)

        # Load constant ones weight for ParallelHead.hc_ones_weight (head module).
        head_hc_tensor = torch.ones(
            self.head.hc_mult * self.head.dim, dtype=torch.float32
        )
        for full_key in (f"head.hc_ones_weight", f"model.head.hc_ones_weight"):
            if full_key in params_dict:
                default_weight_loader(params_dict[full_key], head_hc_tensor)
                loaded_params.add(full_key)
                break

        for name, loaded_weight in weights:
            layer_id = get_layer_id(name)
            if layer_id is not None and (
                layer_id < self.start_layer or layer_id >= self.end_layer
            ):
                continue

            if layer_id is not None and self.start_layer != 0:
                name = name.replace(f"layers.{layer_id}.", "layers.0.", 1)

            # FP8 量化模型的 scale 键（suffix .scale）需要特殊处理：
            # - expert / shared_expert 的 .scale 交给 _load_expert_weight 处理
            # - attention / 其他 Linear 的 .scale 映射到 weight_scale_inv 参数
            # 非 FP8 模型不会出现 .scale 后缀的 safetensor key，直接跳过。
            if name.endswith(".scale"):
                if self._load_expert_weight(
                    name,
                    loaded_weight,
                    params_dict,
                    loaded_params,
                ):
                    continue
                # 非 expert 的 FP8 scale：.scale 映射到 .weight_scale_inv。
                # TxLinear 通过 TXLinearFP8Method.create_weights 将 scale
                # 参数注册为 weight_scale_inv（e.g. wq_a.weight_scale_inv）。
                # 使用 copy_ 替代 mmap 引用，避免与 safetensors 内部 mmap
                # 共享存储导致的数据竞争。
                scale_inv_name = name.replace(".scale", ".weight_scale_inv")
                if scale_inv_name in params_dict:
                    param = params_dict[scale_inv_name]
                    # wo_a.scale 在 safetensor 里的布局与 wo_a.weight 一致：
                    # [o_groups * o_lora_rank // block, dim // block]，
                    # 需要 reshape + transpose 到模型布局：
                    # [o_lora_rank // block, o_groups * dim // block]。
                    if scale_inv_name.endswith("wo_a.weight_scale_inv"):
                        o_groups = self.config.o_groups
                        o_lora_rank = self.config.o_lora_rank
                        dim = self.config.dim
                        loaded_weight = (
                            loaded_weight.view(torch.uint8)
                            .reshape(o_groups, o_lora_rank // 128, dim // 128)
                            .transpose(0, 1)
                            .contiguous()
                            .reshape(o_lora_rank // 128, o_groups * dim // 128)
                            .view(param.dtype)
                        )
                    param.data.copy_(loaded_weight.to(param.dtype))
                    loaded_params.add(scale_inv_name)
                continue

            if self._load_expert_weight(
                name,
                loaded_weight,
                params_dict,
                loaded_params,
            ):
                continue

            # 权重重排：use_non_interleaved_rope=True 时将 rope 部分从 interleaved 转为 half-half
            # if self.config.use_non_interleaved_rope:
            #     nope_head_dim = self.config.head_dim - self.config.qk_rope_head_dim
            #     qk_rope_head_dim = self.config.qk_rope_head_dim
            #     head_dim = self.config.head_dim
            #     if re.match(r"^layers\.\d+\.attn\.wq_b\.weight$", name):
            #         n_heads = self.config.n_heads
            #         new_order = []
            #         for i in range(n_heads):
            #             base = i * head_dim
            #             new_order += list(range(base, base + nope_head_dim))
            #             for k in range(0, qk_rope_head_dim, 2):
            #                 new_order += [base + nope_head_dim + k]
            #             for k in range(0, qk_rope_head_dim, 2):
            #                 new_order += [base + nope_head_dim + k + 1]
            #         loaded_weight = loaded_weight[new_order, :]
            #     elif re.match(r"^layers\.\d+\.attn\.wkv\.weight$", name):
            #         new_order = list(range(nope_head_dim))
            #         for k in range(0, qk_rope_head_dim, 2):
            #             new_order += [nope_head_dim + k]
            #         for k in range(0, qk_rope_head_dim, 2):
            #             new_order += [nope_head_dim + k + 1]
            #         loaded_weight = loaded_weight[new_order, :]
            #     elif re.match(r"^layers\.\d+\.attn\.kv_norm\.weight$", name):
            #         new_order = list(range(nope_head_dim))
            #         for k in range(0, qk_rope_head_dim, 2):
            #             new_order += [nope_head_dim + k]
            #         for k in range(0, qk_rope_head_dim, 2):
            #             new_order += [nope_head_dim + k + 1]
            #         loaded_weight = loaded_weight[new_order]
            #     elif re.match(r"^layers\.\d+\.attn\.wo_a\.weight$", name):
            #         n_groups = self.config.o_groups
            #         n_heads_per_group = self.config.n_heads // n_groups
            #         new_col_order = []
            #         for h in range(n_heads_per_group):
            #             base = h * head_dim
            #             new_col_order += list(range(base, base + nope_head_dim))
            #             for k in range(0, qk_rope_head_dim, 2):
            #                 new_col_order += [base + nope_head_dim + k]
            #             for k in range(0, qk_rope_head_dim, 2):
            #                 new_col_order += [base + nope_head_dim + k + 1]
            #         loaded_weight = loaded_weight[:, new_col_order]

            # 尝试 stacked mapping（多个原始权重拼成一个 fused 参数）。
            # 仅当 fused 目标实际存在于模型里才采用 fused 路径；否则落到下面的默
            # 认路径——这样兼容两种场景：
            #   1) fused 开关关：原始 wq_a / wkv 还是独立的 TxLinear，必须走默认
            #      路径用 name 本身加载。
            #   2) fused 开关开但 checkpoint 带了模型用不到的子模块权重（例如
            #      indexer 关闭时 checkpoint 仍存在 attn.indexer.compressor.*）：
            #      默认路径里 `name in params_dict` 也判 False，静默跳过。
            matched_stacked = False
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                stacked_name = name.replace(weight_name, param_name)
                if stacked_name not in params_dict:
                    continue
                param = params_dict[stacked_name]
                param.weight_loader(param, loaded_weight, shard_id)
                loaded_params.add(stacked_name)
                matched_stacked = True
                break

            if matched_stacked:
                continue

            if name in params_dict:
                param = params_dict[name]
                # print(f"{name} {param.shape}")
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                if name.endswith("wo_a.weight"):
                    dim = self.config.dim
                    o_groups = self.config.o_groups
                    o_lora_rank = self.config.o_lora_rank
                    loaded_weight = (
                        loaded_weight.to(param.dtype)
                        .reshape(o_groups, o_lora_rank, dim)
                        .transpose(0, 1)
                        .reshape(o_lora_rank, -1)
                    )
                    weight_loader(param, loaded_weight.reshape(*param.size()))
                elif name.endswith("wo_b.weight"):
                    tp_repeats = max(1, self.config.tp_size // self.config.o_groups)
                    loaded_weight = loaded_weight.to(param.dtype)
                    if tp_repeats > 1:
                        if (
                            loaded_weight.dtype == torch.int8
                            and self.config.quant_config is not None
                            and getattr(
                                self.config.quant_config, "w8a8_cin_cout_format", True
                            )
                        ):
                            loaded_weight = (
                                loaded_weight.view(
                                    self.config.o_groups, -1, self.config.dim
                                )
                                .repeat(1, tp_repeats, 1)
                                .reshape(-1, self.config.dim)
                            )
                        else:
                            loaded_weight = (
                                loaded_weight.view(
                                    self.config.dim, self.config.o_groups, -1
                                )
                                .repeat(1, 1, tp_repeats)
                                .reshape(self.config.dim, -1)
                            )
                    weight_loader(param, loaded_weight.to(param.dtype))
                else:
                    weight_loader(param, loaded_weight.to(param.dtype))

                loaded_params.add(name)

        return loaded_params

    def _load_expert_weight(
        self,
        name: str,
        loaded_weight: torch.Tensor,
        params_dict: dict,
        loaded_params: set[str],
    ) -> bool:
        match = re.match(
            r"^(.*\.ffn)\.experts\.(\d+)\.(w[123])\.(\S+)$",
            name,
        )
        if match is not None:
            block_prefix, expert_idx, weight_name, suffix = match.groups()
            expert_idx = int(expert_idx)
            target_prefix = f"{block_prefix}.experts"
        else:
            match = re.match(
                r"^(.*\.ffn)\.shared_experts\.(w[123])\.(\S+)$",
                name,
            )
            if match is None:
                return False
            block_prefix, weight_name, suffix = match.groups()
            expert_idx = 0
            target_prefix = f"{block_prefix}.shared_experts"

        is_quant = self.config.quant_config is not None
        # FP8 使用独立的参数名映射（gate_proj / up_proj / down_proj + 对应 _scale_inv），
        # 与 W8A8 的 packed_gate_weights / packed_up_weights / packed_down_weights 不同。
        is_fp8 = (
            is_quant
            and self.config.quant_config.__class__.__name__ == "TXFP8QuantConfig"
        )
        if is_fp8:
            mapping = PackedExperts._EXPERT_STACKED_PARAMS_MAPPING_FP8
        elif is_quant:
            mapping = PackedExperts._EXPERT_STACKED_PARAMS_MAPPING_QUANT
        else:
            mapping = PackedExperts._EXPERT_STACKED_PARAMS_MAPPING_FLOAT

        map_key = f"{weight_name}.{suffix}"
        if map_key not in mapping:
            return False

        param_attr, per_expert = mapping[map_key]
        target_name = f"{target_prefix}.{param_attr}"

        if target_name not in params_dict:
            return False

        param = params_dict[target_name]
        if per_expert:
            # Quant checkpoint stores gate/up weights as (cin, cout), parameter is (cout, cin) for F.linear
            if (
                self.config.quant_config is not None
                and map_key in ("w1.weight", "w3.weight")
                and getattr(self.config.quant_config, "w8a8_cin_cout_format", True)
            ):
                param.data[expert_idx].copy_(
                    loaded_weight.t().contiguous().to(param.dtype)
                )
            else:
                param.data[expert_idx].copy_(loaded_weight.to(param.dtype))
        else:
            if expert_idx == 0:
                param.data.copy_(loaded_weight.to(param.dtype))
        loaded_params.add(target_name)
        return True


def _build_model_config(
    config,
    num_layers: Optional[int],
    max_seq_len: int,
    max_batch_size: int,
    load_weights: bool,
    tp_size: int,
    target_layer: Optional[int] = None,
    quant_config: Optional[QuantizationConfig] = None,
) -> DeepseekV4Config:
    resolved_tp_size = max(1, int(tp_size))
    if load_weights:
        if target_layer is not None:
            n_layers = 1
            raw_ratios = list(
                getattr(config, "compress_ratios", [0] * (target_layer + 1))
            )
            if len(raw_ratios) <= target_layer:
                raw_ratios = raw_ratios + [0] * (target_layer + 1 - len(raw_ratios))
            compress_ratios = tuple(raw_ratios)
        else:
            n_layers = min(
                num_layers or config.num_hidden_layers, config.num_hidden_layers
            )
            compress_ratios = tuple(
                getattr(config, "compress_ratios", [0] * n_layers)[:n_layers]
            )
        return DeepseekV4Config(
            max_position_embeddings=getattr(
                config, "max_position_embeddings", max_seq_len
            ),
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
            qk_rope_head_dim=config.qk_rope_head_dim,
            norm_eps=config.rms_norm_eps,
            o_groups=config.o_groups,
            o_lora_rank=config.o_lora_rank,
            window_size=getattr(config, "sliding_window", 128),
            compress_ratios=compress_ratios,
            compress_rope_theta=getattr(
                config, "compress_rope_theta", config.rope_theta
            ),
            original_seq_len=(
                getattr(config.rope_scaling, "original_max_position_embeddings", 0)
                if not isinstance(config.rope_scaling, dict)
                else config.rope_scaling.get("original_max_position_embeddings", 0)
            ),
            rope_theta=config.rope_theta,
            rope_factor=(
                config.rope_scaling.get("factor", 1.0)
                if isinstance(config.rope_scaling, dict)
                else 1.0
            ),
            beta_fast=(
                config.rope_scaling.get("beta_fast", 32)
                if isinstance(config.rope_scaling, dict)
                else 32
            ),
            beta_slow=(
                config.rope_scaling.get("beta_slow", 1)
                if isinstance(config.rope_scaling, dict)
                else 1
            ),
            index_n_heads=config.index_n_heads,
            index_head_dim=config.index_head_dim,
            index_topk=config.index_topk,
            hc_mult=config.hc_mult,
            hc_sinkhorn_iters=config.hc_sinkhorn_iters,
            hc_eps=config.hc_eps,
            tp_size=resolved_tp_size,
            quant_config=quant_config,
            use_non_interleaved_rope=getattr(config, "use_non_interleaved_rope", False),
        )

    n_layers = min(num_layers or 1, 1)
    return DeepseekV4Config(
        max_position_embeddings=1048576,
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
        qk_rope_head_dim=32,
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
        tp_size=resolved_tp_size,
        quant_config=quant_config,
        use_non_interleaved_rope=getattr(config, "use_non_interleaved_rope", False),
    )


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
        target_layer: Optional[int] = None,
        quant_config: Optional[QuantizationConfig] = None,
        shared_expert_use_packed_experts: bool = False,
    ) -> None:
        del prefix
        super().__init__()
        self.config = config
        self.model_path = model_path
        self.torch_dtype = torch_dtype
        self.vocab_size = config.vocab_size
        self.index_topk = config.index_topk
        self.tp_size = max(1, int(tp_size))
        self.target_layer = target_layer

        self.is_fp8 = False
        if quant_config is None and getattr(config, "quantization_config", {}):
            hf_quant_config = getattr(config, "quantization_config")
            if hf_quant_config.get("quant_method") == "txquant":
                quant_config = TXQuantConfig.from_config(hf_quant_config)
            elif hf_quant_config.get("quant_method") == "fp8":
                quant_config = TXFP8QuantConfig.from_config(hf_quant_config)
                self.is_fp8 = True

        self.args = _build_model_config(
            config,
            num_layers,
            max_seq_len,
            max_batch_size,
            load_weights,
            self.tp_size,
            target_layer=target_layer,
            quant_config=quant_config,
        )
        self.tp_size = self.args.tp_size
        self.use_lm_head_float32 = self.args.use_lm_head_float32
        self.model = Transformer(
            self.args,
            target_layer=target_layer,
            quant_config=quant_config,
            prefix=add_prefix("model", ""),
            shared_expert_use_packed_experts=shared_expert_use_packed_experts,
        )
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

        loaded_params = self.model.load_weights(
            filter_weights(weights_iterator), model_params
        )

        for _, module in self.named_modules():
            quant_method = getattr(module, "quant_method", None)
            if quant_method is not None and not self.is_fp8:
                quant_method.process_weights_after_loading(module)
            elif isinstance(quant_method, TXLinearFP8Method):
                # and getattr(quant_method.quant_config, "need_post_process", False
                # ):
                quant_method.process_weights_after_loading(module)
            # elif (
            #     self.is_fp8
            #     and isinstance(module, PackedExperts)
            #     and module.need_post_process
            # ):
            #     module.process_weights_after_loading()

    @dump_output
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_tables: List[torch.Tensor],
        seq_lens: torch.Tensor,
        q_lens: torch.Tensor,
        cache_loc: List[torch.Tensor],
        largest_cache: List[torch.Tensor],
        middle_cache: List[torch.Tensor],
        small_cache: List[torch.Tensor],
        state_cache_loc: List[torch.Tensor],
        c4a_state_block_tables: torch.Tensor,
        c128a_state_block_tables: torch.Tensor,
        sparse_block_tables: torch.Tensor,
        sparse_context_lens: List[torch.Tensor],
        c4a_cache_loc: torch.Tensor,
        c128a_cache_loc: torch.Tensor,
        last_index: torch.Tensor,
        indexer_cmp_cache: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        List[torch.Tensor],
        List[torch.Tensor],
        List[torch.Tensor],
    ]:
        hidden_states = self.model(
            input_ids,
            positions,
            block_tables,
            seq_lens,
            q_lens,
            cache_loc,
            largest_cache,
            middle_cache,
            small_cache,
            state_cache_loc,
            c4a_state_block_tables,
            c128a_state_block_tables,
            sparse_block_tables,
            sparse_context_lens,
            c4a_cache_loc,
            c128a_cache_loc,
            indexer_cmp_cache=indexer_cmp_cache,
        )

        # if self.tp_size > 1:
        #     slice = self.vocab_size // self.tp_size
        #     lm_head_slices = torch.ops.rpu.split_op(self.lm_head.weight, slice, dim=0)
        #     lm_head_proj = [F.linear(hidden_states.float(), lm_head_slices[i].float()).squeeze(0)
        #                     for i in range(self.tp_size)]
        #     logits = torch.ops.rpu.all_gather_op(lm_head_proj, 1)
        # else:
        #     logits = F.linear(
        #         hidden_states.float(),
        #         self.lm_head.weight.float(),
        #         bias=None,
        #     ).squeeze(0)
        # pruned_states = torch.ops.rpu.gather_cache_op(logits, last_index, 0)
        # if pruned_states.dim() == 1:
        #     pruned_states = pruned_states.unsqueeze(0)
        # token_id = torch.argmax(pruned_states, dim=1, keepdim=True)

        pruned_states = torch.ops.rpu.gather_cache_op(hidden_states, last_index, 1)
        if self.tp_size > 1:
            slice = self.vocab_size // self.tp_size
            lm_head_slices = torch.ops.rpu.split_op(self.lm_head.weight, slice, dim=0)
            if self.use_lm_head_float32:
                lm_head_proj = [
                    F.linear(pruned_states.float(), lm_head_slices[i].float()).reshape(
                        pruned_states.shape[1], slice
                    )
                    for i in range(self.tp_size)
                ]
            else:
                lm_head_proj = [
                    F.linear(pruned_states, lm_head_slices[i]).reshape(
                        pruned_states.shape[1], slice
                    )
                    for i in range(self.tp_size)
                ]
            logits = torch.ops.rpu.all_gather_op(lm_head_proj, 1)
        else:
            logits = F.linear(
                pruned_states.float(),
                self.lm_head.weight.float(),
                bias=None,
            ).reshape(pruned_states.shape[1], self.vocab_size)
        token_id = torch.argmax(logits, dim=1, keepdim=True)
        if self.index_topk <= 0:
            return logits, token_id, largest_cache, middle_cache, small_cache

        return (
            logits,
            token_id,
            largest_cache,
            middle_cache,
            small_cache,
            indexer_cmp_cache,
        )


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
        max_batch_size: int = 1,
        tp_size: int = 1,
        target_layer: Optional[int] = None,
        quant_config: Optional[QuantizationConfig] = None,
        shared_expert_use_packed_experts: bool = False,
    ):
        super().__init__()
        self.config = config
        self.model_path = model_path
        self.device = device
        self.torch_dtype = torch_dtype
        self.tp_size = max(1, int(tp_size))
        self.target_layer = target_layer
        self.need_malloc_kv = True
        if quant_config is None and getattr(config, "quantization_config", {}):
            hf_quant_config = getattr(config, "quantization_config")
            if hf_quant_config.get("quant_method") == "txquant":
                quant_config = TXQuantConfig.from_config(hf_quant_config)
        self.args = _build_model_config(
            config,
            num_layers,
            max_seq_len,
            max_batch_size,
            load_weights,
            self.tp_size,
            target_layer=target_layer,
            quant_config=quant_config,
        )
        self.max_seq_len = max_seq_len
        self.tp_size = self.args.tp_size
        self.cache_dtype = torch_dtype
        self.model = DeepseekV4Graph(
            config,
            model_path,
            load_weights=load_weights,
            torch_dtype=torch_dtype,
            num_layers=num_layers,
            max_seq_len=max_seq_len,
            max_batch_size=max_batch_size,
            tp_size=self.tp_size,
            target_layer=target_layer,
            quant_config=quant_config,
            shared_expert_use_packed_experts=shared_expert_use_packed_experts,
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

    def _normalize_chat_prompt(
        self, input_ids: torch.Tensor, actual_lens: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if actual_lens is not None:
            return input_ids.to(self.device), actual_lens.to(self.device)

        if input_ids.ndim != 2:
            return input_ids.to(self.device), torch.tensor(
                [input_ids.size(-1)], dtype=torch.long, device=self.device
            )

        batch_size = input_ids.size(0)
        tokenizer, encode_messages = self._ensure_prompt_encoder()

        def _normalize_one(ids: torch.Tensor):
            if tokenizer is None or encode_messages is None:
                return ids.tolist()
            raw_text = tokenizer.decode(ids.tolist(), skip_special_tokens=False)
            chat_markers = (
                "<｜User｜>",
                "<｜Assistant｜>",
                "<｜latest_reminder｜>",
            )
            if any(marker in raw_text for marker in chat_markers):
                return ids.tolist()
            raw_text = (
                raw_text.replace("<｜begin▁of▁sentence｜>", "")
                .replace("<｜end▁of▁sentence｜>", "")
                .strip()
            )
            if not raw_text:
                return ids.tolist()
            prompt_text = encode_messages(
                [{"role": "user", "content": raw_text}],
                thinking_mode="chat",
            )
            return tokenizer.encode(prompt_text)

        all_tokens = [_normalize_one(input_ids[i]) for i in range(batch_size)]
        actual_lens = torch.tensor(
            [len(t) for t in all_tokens], dtype=torch.long, device=self.device
        )

        max_len = max(len(t) for t in all_tokens)
        pad_token_id = (
            tokenizer.pad_token_id
            if tokenizer is not None and tokenizer.pad_token_id is not None
            else 0
        )
        padded = [t + [pad_token_id] * (max_len - len(t)) for t in all_tokens]

        return (
            torch.tensor(padded, dtype=input_ids.dtype, device=self.device),
            actual_lens,
        )

    def _allocate_kv_cache(self, num_blocks: int, block_size: int):

        block_size = 64
        chunk_size = 2048
        num_blocks = max(chunk_size // block_size, num_blocks)
        sparse_block_num = chunk_size // 256
        compress_ratios = self.args.compress_ratios
        c4a_block_num = chunk_size // 4
        c128a_block_num = chunk_size // 8

        largest_list = []
        small_list = []
        layers = self.model.model.layers
        for layer_idx in range(self.args.n_layers):
            if layer_idx % 2 == 0:
                largest_list.append(
                    torch.zeros(
                        (
                            sparse_block_num
                            + num_blocks
                            + num_blocks
                            + c4a_block_num
                            + c128a_block_num,
                            block_size,
                            self.args.head_dim,
                        ),
                        dtype=self.cache_dtype,
                        device=self.device,
                    )
                )
            cr = (
                int(compress_ratios[layer_idx])
                if layer_idx < len(compress_ratios)
                else 0
            )
            if cr == 128:
                small_list.append(
                    torch.zeros(
                        (sparse_block_num, int(256 / cr), self.args.head_dim),
                        dtype=self.cache_dtype,
                        device=self.device,
                    )
                )

        # Indexer 的 state_cache（middle_cache）和 cmp_cache（indexer_cmp_cache）：
        # 未启用 indexer 时（index_topk<=0，任何层都不会构造 attn.indexer），两份 cache
        # 在 forward 里都不会被访问；此时 middle_cache=[] / indexer_cmp_cache=None，
        # 与 export 侧保持一致，避免 dump 出多余的占位 tensor 与 graph 输入对不上。
        has_any_indexer = any(
            hasattr(layers[i].attn, "indexer") for i in range(self.args.n_layers)
        )
        middle_list = []
        indexer_cmp_list = None
        if has_any_indexer:
            indexer_cmp_list = []
            for layer_idx in range(self.args.n_layers):
                cr = (
                    int(compress_ratios[layer_idx])
                    if layer_idx < len(compress_ratios)
                    else 0
                )
                if cr == 4 and hasattr(layers[layer_idx].attn, "indexer"):
                    indexer_d = layers[layer_idx].attn.indexer.head_dim
                    middle_list.append(
                        torch.zeros(
                            (c4a_block_num + 1, 4, 2 * indexer_d),
                            dtype=torch.float32,
                            device=self.device,
                        )
                    )
                    indexer_cmp_list.append(
                        torch.zeros(
                            (sparse_block_num + 1, 64, indexer_d),
                            dtype=self.cache_dtype,
                            device=self.device,
                        )
                    )
                else:
                    middle_list.append(
                        torch.zeros(1, dtype=torch.float32, device=self.device)
                    )
                    indexer_cmp_list.append(
                        torch.zeros(1, dtype=self.cache_dtype, device=self.device)
                    )

        self.small_cache = small_list
        self.largest_cache = largest_list
        self.middle_cache = middle_list
        self.indexer_cmp_cache = indexer_cmp_list
        self.need_malloc_kv = False

    def _reset_runtime_state(self) -> None:
        for attr in (
            "largest_cache",
            "middle_cache",
            "small_cache",
            "indexer_cmp_cache",
        ):
            buf = getattr(self, attr, None)
            if buf is None:
                continue
            for t in buf:
                t.zero_()

    def _build_block_tables(
        self,
        batch_size: int,
        seq_lens: torch.Tensor,
        block_size: int,
        num_blocks: int,
        device,
        start_block: int = 1,
    ) -> torch.Tensor:
        # share_cache 单 batch（batch_size=1）原样：row 0 = [start_block, start_block + needed)。
        # 多 batch（concat）时多 seq 共用同一份 largest_cache 大缓冲，按 seq 顺序累加 block id：
        #   row i 对应 [cumsum_i, cumsum_i + needed_i)，不做 max_blocks_per_batch 等分。
        needed_blocks = (seq_lens + block_size - 1) // block_size
        block_tables = torch.zeros(
            (batch_size, num_blocks), dtype=torch.int32, device=device
        )
        cumsum = start_block
        for batch_idx in range(batch_size):
            block_num = int(needed_blocks[batch_idx].item())
            if block_num == 0:
                continue
            block_num = min(block_num, num_blocks)
            block_tables[batch_idx, :block_num] = torch.arange(
                cumsum, cumsum + block_num, dtype=torch.int32, device=device
            )
            cumsum += block_num
        # print(f"block_tables {block_tables} {block_tables.shape}")
        return block_tables

    def _prepare_graph_inputs(
        self,
        input_ids: torch.Tensor,
        start_pos: int,
        actual_lens: Optional[torch.Tensor] = None,
    ) -> dict[str, Any]:
        # concat 模式：input_ids = [1, sum(actual_lens)]，多 seq 复用同一份 block_tables/largest_cache，
        # cache_loc 用全局 token 位置避免冲突。
        concat_mode = (
            actual_lens is not None
            and input_ids.shape[0] == 1
            and actual_lens.shape[0] > 1
        )
        if concat_mode:
            return self._prepare_graph_inputs_concat(input_ids, start_pos, actual_lens)

        batch_size, q_len = input_ids.shape
        assert (
            batch_size == 1
        ), "DeepseekV4ForCausalLM graph mode currently only supports batch_size=1"

        block_size = 64
        chunk_size = 2048
        total_seq_len = start_pos + q_len
        num_blocks = chunk_size // block_size
        sparse_block_num = chunk_size // 256
        c4a_block_num = chunk_size // 4
        c128a_block_num = chunk_size // 8
        if self.need_malloc_kv:
            self._allocate_kv_cache(num_blocks, block_size)

        seq_lens_1d = torch.tensor(
            [total_seq_len], dtype=torch.int64, device=self.device
        )

        # layer2.attn / layer3.attn
        sparse_block_tables = self._build_block_tables(
            batch_size=batch_size,
            seq_lens=seq_lens_1d,
            block_size=256,
            num_blocks=sparse_block_num,
            device=self.device,
            start_block=1,
        )
        # layer2.attn
        sparse_slot_c4a = torch.full((total_seq_len,), -1, dtype=torch.int64)
        slot_temp = sparse_block_tables[0, 0] * 64
        for i in range(total_seq_len):
            if ((i + 1) % 4) == 0:
                sparse_slot_c4a[i] = slot_temp
                slot_temp = slot_temp + 1
        sparse_slot_c4a = sparse_slot_c4a[start_pos:total_seq_len].unsqueeze(0)
        # print(f"sparse_slot_c4a {sparse_slot_c4a} {sparse_slot_c4a.shape}")
        # layer3.attn
        sparse_slot_c128a = torch.full((total_seq_len,), -1, dtype=torch.int64)
        slot_temp = sparse_block_tables[0, 0] * 2
        for i in range(total_seq_len):
            if ((i + 1) % 128) == 0:
                sparse_slot_c128a[i] = slot_temp
                slot_temp = slot_temp + 1
        sparse_slot_c128a = sparse_slot_c128a[start_pos:total_seq_len].unsqueeze(0)
        # print(f"sparse_slot_c128a {sparse_slot_c128a} {sparse_slot_c128a.shape}")
        # layer0.swa_cache
        block_tables_0 = self._build_block_tables(
            batch_size=batch_size,
            seq_lens=seq_lens_1d,
            block_size=block_size,
            num_blocks=num_blocks,
            device=self.device,
            start_block=sparse_block_num,
        )
        swa_slot_0 = block_tables_0 * block_size + torch.arange(
            block_size, dtype=torch.int64
        ).unsqueeze(1)
        swa_slot_0 = swa_slot_0.transpose(0, 1).flatten()
        swa_slot_0 = swa_slot_0[start_pos:total_seq_len].unsqueeze(0)
        # print(f"swa_slot_0 {swa_slot_0} {swa_slot_0.shape}")
        # layer1.swa_cache
        block_tables_1 = self._build_block_tables(
            batch_size=batch_size,
            seq_lens=seq_lens_1d,
            block_size=block_size,
            num_blocks=num_blocks,
            device=self.device,
            start_block=sparse_block_num + num_blocks,
        )
        swa_slot_1 = block_tables_1 * block_size + torch.arange(
            block_size, dtype=torch.int64
        ).unsqueeze(1)
        swa_slot_1 = swa_slot_1.transpose(0, 1).flatten()
        swa_slot_1 = swa_slot_1[start_pos:total_seq_len].unsqueeze(0)
        # print(f"swa_slot_1 {swa_slot_1} {swa_slot_1.shape}")
        # layer2.state_cache
        state_block_table_c4a = self._build_block_tables(
            batch_size=batch_size,
            seq_lens=seq_lens_1d,
            block_size=4,
            num_blocks=c4a_block_num,
            device=self.device,
            start_block=sparse_block_num + num_blocks + num_blocks,
        )
        state_slot_c4a = state_block_table_c4a * 4 + torch.arange(
            4, dtype=torch.int64
        ).unsqueeze(1)
        state_slot_c4a = state_slot_c4a.transpose(0, 1).flatten()
        state_slot_c4a = state_slot_c4a[start_pos:total_seq_len].unsqueeze(0)
        # print(f"state_slot_c4a {state_slot_c4a} {state_slot_c4a.shape}")
        # layer3.state_cache
        state_block_table_c128a = self._build_block_tables(
            batch_size=batch_size,
            seq_lens=seq_lens_1d,
            block_size=8,
            num_blocks=c128a_block_num,
            device=self.device,
            start_block=sparse_block_num + num_blocks + num_blocks + c4a_block_num,
        )
        state_slot_c128a = state_block_table_c128a * 8 + torch.arange(
            8, dtype=torch.int64
        ).unsqueeze(1)
        state_slot_c128a = state_slot_c128a.transpose(0, 1).flatten()
        state_slot_c128a = state_slot_c128a[start_pos:total_seq_len].unsqueeze(0)
        # print(f"state_slot_c128a {state_slot_c128a} {state_slot_c128a.shape}")
        positions = torch.arange(
            start_pos, start_pos + q_len, dtype=torch.long, device=self.device
        ).unsqueeze(1)

        seq_lens = torch.tensor(
            [[total_seq_len]], dtype=torch.int32, device=self.device
        )
        q_lens = torch.tensor([[q_len]], dtype=torch.int32, device=self.device)
        last_index = torch.tensor([q_len - 1], dtype=torch.long, device=self.device)

        return {
            "input_ids": input_ids,
            "positions": positions,
            "block_tables": [
                block_tables_0,
                block_tables_1,
            ],  # layer0 DeepseekSparseSWAMetadata block_table and layer1 DeepseekSparseSWAMetadata block_table
            "seq_lens": seq_lens,
            "q_lens": q_lens,
            "cache_loc": [
                swa_slot_0,
                swa_slot_1,
            ],  # layer0 DeepseekSparseSWAMetadata slot_mapping and layer1 DeepseekSparseSWAMetadata slot_mapping
            "largest_cache": self.largest_cache,
            "middle_cache": self.middle_cache,
            "small_cache": self.small_cache,  # only for c128a
            "state_cache_loc": [
                state_slot_c4a,
                state_slot_c128a,
            ],  # layer2 CompressorMetadata slot_mapping and layer3 CompressorMetadata slot_mapping
            "c4a_state_block_tables": state_block_table_c4a,  # layer2 CompressorMetadata block_table
            "c128a_state_block_tables": state_block_table_c128a,  # layer3 CompressorMetadata block_table
            "sparse_block_tables": sparse_block_tables,  # layer2/3 FlashMLASparseMetadata block_table
            # sparse_context_lens 用 int64 与 export 侧（in14）对齐；
            # seq_lens 本身是 int32，// 后要显式 cast，否则图输入 dtype 会错位。
            "sparse_context_lens": [
                (seq_lens // 4).to(torch.int32),
                (seq_lens // 128).to(torch.int32),
            ],
            "c4a_cache_loc": sparse_slot_c4a,  # layer2 FlashMLASparseMetadata slot_mapping
            "c128a_cache_loc": sparse_slot_c128a,  # layer3 FlashMLASparseMetadata slot_mapping
            "last_index": last_index,
            "indexer_cmp_cache": self.indexer_cmp_cache,
        }

    def _prepare_graph_inputs_concat(
        self,
        input_ids: torch.Tensor,
        start_pos: int,
        actual_lens: torch.Tensor,
    ) -> dict[str, Any]:
        # concat prefill：input_ids = [1, sum(actual_lens)]；q_len 等于平铺 token 数。
        # decode 步：input_ids = [1, num_seqs]，每个 seq 一个新 token。
        # 多 seq 在 largest_cache 各分区里依靠 _build_block_tables 的累加 start_block 不冲突。
        num_seqs = actual_lens.shape[0]
        q_len = input_ids.shape[1]
        is_decode = q_len == num_seqs

        block_size = 64
        chunk_size = 2048
        num_blocks = chunk_size // block_size
        sparse_block_num = chunk_size // 256
        c4a_block_num = chunk_size // 4
        c128a_block_num = chunk_size // 8
        if self.need_malloc_kv:
            self._allocate_kv_cache(num_blocks, block_size)

        total_seq_lens = actual_lens.to(torch.int64)

        sparse_block_tables = self._build_block_tables(
            batch_size=num_seqs,
            seq_lens=total_seq_lens,
            block_size=256,
            num_blocks=sparse_block_num,
            device=self.device,
            start_block=1,
        )
        block_tables_0 = self._build_block_tables(
            batch_size=num_seqs,
            seq_lens=total_seq_lens,
            block_size=block_size,
            num_blocks=num_blocks,
            device=self.device,
            start_block=sparse_block_num,
        )
        block_tables_1 = self._build_block_tables(
            batch_size=num_seqs,
            seq_lens=total_seq_lens,
            block_size=block_size,
            num_blocks=num_blocks,
            device=self.device,
            start_block=sparse_block_num + num_blocks,
        )
        state_block_table_c4a = self._build_block_tables(
            batch_size=num_seqs,
            seq_lens=total_seq_lens,
            block_size=4,
            num_blocks=c4a_block_num,
            device=self.device,
            start_block=sparse_block_num + num_blocks + num_blocks,
        )
        state_block_table_c128a = self._build_block_tables(
            batch_size=num_seqs,
            seq_lens=total_seq_lens,
            block_size=8,
            num_blocks=c128a_block_num,
            device=self.device,
            start_block=sparse_block_num + num_blocks + num_blocks + c4a_block_num,
        )

        # positions / q_lens
        if is_decode:
            positions = (actual_lens - 1).unsqueeze(1)
            q_lens_1d = torch.ones(num_seqs, dtype=torch.int64, device=self.device)
        else:
            positions_parts = [
                torch.arange(
                    0, int(actual_lens[i].item()), dtype=torch.long, device=self.device
                )
                for i in range(num_seqs)
            ]
            positions = torch.cat(positions_parts).unsqueeze(1)
            q_lens_1d = actual_lens.clone()

        # cache_loc: 用 block_tables[i] 把每个 seq 的 token 映射到自己累加得到的物理块上
        def _seq_slot(block_tables: torch.Tensor, bs: int) -> torch.Tensor:
            parts = []
            for i in range(num_seqs):
                if is_decode:
                    pos_i = torch.tensor(
                        [int(actual_lens[i].item()) - 1],
                        dtype=torch.long,
                        device=self.device,
                    )
                else:
                    pos_i = torch.arange(
                        0,
                        int(actual_lens[i].item()),
                        dtype=torch.long,
                        device=self.device,
                    )
                logical = pos_i // bs
                offset = pos_i % bs
                physical = block_tables[i][logical].to(torch.int64)
                parts.append(physical * bs + offset)
            return torch.cat(parts).unsqueeze(0)

        def _sparse_slot(
            block_tables: torch.Tensor, compress_ratio: int
        ) -> torch.Tensor:
            # 每个 seq 的 (pos+1)%cr==0 才落格；slot 基址用 block_tables[i, 0] * (256/cr) 累加。
            slots_per_block = 256 // compress_ratio
            parts = []
            for i in range(num_seqs):
                if is_decode:
                    pos_i = torch.tensor(
                        [int(actual_lens[i].item()) - 1],
                        dtype=torch.long,
                        device=self.device,
                    )
                else:
                    pos_i = torch.arange(
                        0,
                        int(actual_lens[i].item()),
                        dtype=torch.long,
                        device=self.device,
                    )
                base = int(block_tables[i, 0].item()) * slots_per_block
                should = (pos_i + 1) % compress_ratio == 0
                comp_idx = pos_i // compress_ratio
                parts.append(
                    torch.where(
                        should,
                        (comp_idx + base).to(torch.int64),
                        torch.full_like(pos_i, -1, dtype=torch.int64),
                    )
                )
            return torch.cat(parts).unsqueeze(0)

        swa_slot_0 = _seq_slot(block_tables_0, block_size)
        swa_slot_1 = _seq_slot(block_tables_1, block_size)
        state_slot_c4a = _seq_slot(state_block_table_c4a, 4)
        state_slot_c128a = _seq_slot(state_block_table_c128a, 8)
        sparse_slot_c4a = _sparse_slot(sparse_block_tables, 4)
        sparse_slot_c128a = _sparse_slot(sparse_block_tables, 128)

        q_lens = q_lens_1d.unsqueeze(1).to(torch.int32)
        seq_lens = total_seq_lens.unsqueeze(1).to(torch.int32)

        if start_pos == 0:
            last_index = (torch.cumsum(actual_lens, dim=0) - 1).to(torch.long)
        else:
            last_index = torch.arange(num_seqs, dtype=torch.long, device=self.device)

        return {
            "input_ids": input_ids,
            "positions": positions,
            "block_tables": [block_tables_0, block_tables_1],
            "seq_lens": seq_lens,
            "q_lens": q_lens,
            "cache_loc": [swa_slot_0, swa_slot_1],
            "largest_cache": self.largest_cache,
            "middle_cache": self.middle_cache,
            "small_cache": self.small_cache,
            "state_cache_loc": [state_slot_c4a, state_slot_c128a],
            "c4a_state_block_tables": state_block_table_c4a,
            "c128a_state_block_tables": state_block_table_c128a,
            "sparse_block_tables": sparse_block_tables,
            "sparse_context_lens": [
                (seq_lens // 4).to(torch.int32),
                (seq_lens // 128).to(torch.int32),
            ],
            "c4a_cache_loc": sparse_slot_c4a,
            "c128a_cache_loc": sparse_slot_c128a,
            "last_index": last_index,
            "indexer_cmp_cache": self.indexer_cmp_cache,
        }

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor,
        start_pos: int = 0,
        positions: Optional[torch.Tensor] = None,
        block_tables: Optional[List[torch.Tensor]] = None,
        seq_lens: Optional[torch.Tensor] = None,
        q_lens: Optional[torch.Tensor] = None,
        cache_loc: Optional[List[torch.Tensor]] = None,
        largest_cache: Optional[List[torch.Tensor]] = None,
        middle_cache: Optional[List[torch.Tensor]] = None,
        small_cache: Optional[List[torch.Tensor]] = None,
        state_cache_loc: Optional[List[torch.Tensor]] = None,
        c4a_state_block_tables: Optional[torch.Tensor] = None,
        c128a_state_block_tables: Optional[torch.Tensor] = None,
        sparse_block_tables: Optional[torch.Tensor] = None,
        sparse_context_lens: Optional[List[torch.Tensor]] = None,
        c4a_cache_loc: Optional[torch.Tensor] = None,
        c128a_cache_loc: Optional[torch.Tensor] = None,
        last_index: Optional[torch.Tensor] = None,
        actual_lens: Optional[torch.Tensor] = None,
        indexer_cmp_cache: Optional[List[torch.Tensor]] = None,
    ):
        if any(
            item is None
            for item in [
                positions,
                block_tables,
                seq_lens,
                q_lens,
                cache_loc,
                last_index,
            ]
        ):
            graph_inputs = self._prepare_graph_inputs(
                input_ids.to(self.device),
                start_pos,
                actual_lens=actual_lens,
            )
        else:
            if self.need_malloc_kv:
                self._allocate_kv_cache(num_blocks=32, block_size=64)
            graph_inputs = {
                "input_ids": input_ids.to(self.device),
                "positions": positions,
                "block_tables": block_tables,
                "seq_lens": seq_lens,
                "q_lens": q_lens,
                "cache_loc": cache_loc,
                "largest_cache": largest_cache,
                "middle_cache": middle_cache,
                "small_cache": small_cache,
                "state_cache_loc": state_cache_loc,
                "c4a_state_block_tables": c4a_state_block_tables,
                "c128a_state_block_tables": c128a_state_block_tables,
                "sparse_block_tables": sparse_block_tables,
                "sparse_context_lens": sparse_context_lens,
                "c4a_cache_loc": c4a_cache_loc,
                "c128a_cache_loc": c128a_cache_loc,
                "last_index": last_index,
                "indexer_cmp_cache": indexer_cmp_cache,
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
        actual_lens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        del use_cache
        original_input_ids = input_ids.clone().to(self.device)
        tokens, actual_lens = self._normalize_chat_prompt(
            input_ids, actual_lens=actual_lens
        )
        tokens = tokens.clone().to(self.device)
        actual_lens = actual_lens.to(self.device)

        concat_mode = actual_lens.shape[0] > 1 and tokens.shape[0] == 1
        num_seqs = actual_lens.shape[0] if concat_mode else tokens.shape[0]
        prompt_len = tokens.size(1)
        if self.need_malloc_kv:
            self._allocate_kv_cache(num_blocks=32, block_size=64)
        prev_pos = 0
        finished = torch.zeros(num_seqs, dtype=torch.bool, device=self.device)
        for _step in range(max_new_tokens):
            if concat_mode:
                if prev_pos == 0:
                    step_input = tokens
                    step_start_pos = 0
                else:
                    step_input = tokens[:, -num_seqs:]
                    step_start_pos = 1
            else:
                step_input = tokens[:, prev_pos:]
                step_start_pos = prev_pos

            outputs = self.forward(
                step_input,
                step_start_pos,
                actual_lens=actual_lens,
            )
            # forward 在没有 indexer 时返回 5 个值，启用 indexer 时返回 6 个；最后一个是 indexer_cmp_cache。
            (
                logits,
                next_token,
                self.largest_cache,
                self.middle_cache,
                self.small_cache,
            ) = outputs[:5]
            if len(outputs) > 5:
                self.indexer_cmp_cache = outputs[5]

            if do_sample and temperature > 0:
                probs = torch.softmax(
                    logits.float() / max(temperature, 1e-5),
                    dim=-1,
                    dtype=torch.float32,
                )
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = next_token.to(self.device)

            if concat_mode:
                tokens = torch.cat([tokens, next_token.reshape(1, -1)], dim=1)
            else:
                tokens = torch.cat([tokens, next_token], dim=1)
            # print(f"tokens:{tokens}")
            prev_pos = tokens.size(1) - num_seqs if concat_mode else tokens.size(1) - 1
            actual_lens = actual_lens + 1
            nt_flat = next_token.reshape(-1)
            for i in range(num_seqs):
                if nt_flat[i] == self.eos_token_id:
                    finished[i] = True
            if finished.all():
                break

        if not concat_mode and num_seqs == 1:
            completion = tokens[:, prompt_len:]
            eos_matches = (completion[0] == self.eos_token_id).nonzero(as_tuple=False)
            if eos_matches.numel() > 0:
                completion = completion[:, : int(eos_matches[0].item())]
            eos_token = torch.tensor(
                [[self.eos_token_id]],
                dtype=tokens.dtype,
                device=tokens.device,
            )
            completion = torch.cat([completion, eos_token], dim=1)
            return torch.cat([original_input_ids, completion], dim=1)

        return tokens
