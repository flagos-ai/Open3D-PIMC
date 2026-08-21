# Copyright (c) 2026 TsingMicro Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# This project includes works from the vLLM project.
# vLLM
# Copyright 2023 The vLLM team.
# Copyright 2025 The vLLM team.
# Copyright contributors to the vLLM project
# This product is published at
# https://github.com/vllm-project/vllm
from typing import Optional

import torch
from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding
from vllm.model_executor.layers.rotary_embedding.deepseek_scaling_rope import (
    DeepseekV4ScalingRotaryEmbedding,
)
from vllm_raisa.dumper import dump_output

class RaisaRoPE(RotaryEmbedding):
    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float,
        is_neox_style: bool,
        dtype: torch.dtype,
        init_cache: bool = True,
    ) -> None:
        super().__init__(
            head_size=head_size,
            rotary_dim=rotary_dim,
            max_position_embeddings=max_position_embeddings,
            base=base,
            is_neox_style=is_neox_style,
            dtype=dtype,
            init_cache=init_cache,
        )
        # TODO: we need load cache at runtime
        self.cos_sin_cache = self.cos_sin_cache.to("raisa")

    def get_cos_sin(self, query, positions) -> tuple[torch.Tensor, torch.Tensor]:
        # cos_sin_cache = [max_positions, rope_dim] => [seqlen, rope_dim]
        # cos = sin = [seqlen, rope_dim//2]
        # cos_sin_cache = self.cos_sin_cache.to(query.dtype).index_select(0, positions)
        cos_sin_cache = torch.ops.rpu.gather_cache_op(self.cos_sin_cache.to(query.dtype), positions, 0)
        return cos_sin_cache[..., :self.rotary_dim//2], cos_sin_cache[..., self.rotary_dim//2:]
        # TODO: verify torch chunk can work?
        # return cos_sin_cache.chunk(2, dim=-1)

    def forward(
        self,
        x: torch.Tensor, # [seqlen, head, head_dim]
        cos: torch.Tensor, # [seqlen, head_dim]
        sin: torch.Tensor, # [seqlen, head_dim]
    ) -> torch.Tensor:
        return torch.ops.rpu.apply_rotary_pos_op(x, cos, sin)


# Register CustomRotaryEmbedding to RAISA
@RotaryEmbedding.register_oot
class RaisaRotaryEmbedding(RotaryEmbedding):

    def forward_txda_n3d(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        self._match_cos_sin_cache_dtype(query)
        if torch.ops.raisa.is_g3d(self.cos_sin_cache):
            self.cos_sin_cache = self.cos_sin_cache.n3d(sdim=1, shard_layout=2)
        torch.ops.raisa.n3d_rope(query, self.cos_sin_cache, positions, key)
        return query, key

    @dump_output
    def forward_oot(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if 'raisa' in str(query.device) and torch.ops.raisa.is_n3d(query):
            return self.forward_txda_n3d(positions, query, key)
        return self.forward_native(positions, query, key)

@DeepseekV4ScalingRotaryEmbedding.register_oot
class RaisaDeepseekV4ScalingRotaryEmbedding(DeepseekV4ScalingRotaryEmbedding):

    def _compute_cos_sin_cache(self) -> torch.Tensor:
        # 在 CPU 上预计算 cos/sin, 避免 raisa einsum 崩。
        # 复刻上游逻辑, 仅把 device 固定为 cpu。
        inv_freq = self._compute_inv_freq(self.scaling_factor)
        t = torch.arange(
            self.max_position_embeddings * self.scaling_factor,
            device="cpu",
            dtype=torch.float32,
        )
        freqs = torch.einsum("i,j -> ij", t, inv_freq)
        cos = freqs.cos() * self.mscale
        sin = freqs.sin() * self.mscale
        cache = torch.cat((cos, sin), dim=-1)
        return cache

    def forward_txda_n3d(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: Optional[torch.Tensor] = None,
        offsets: Optional[torch.Tensor] = None,
        inverse: bool = False,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        self._match_cos_sin_cache_dtype(query)
        if torch.ops.raisa.is_g3d(self.cos_sin_cache):
            self.cos_sin_cache = self.cos_sin_cache.n3d(sdim=1, shard_layout=2)
        torch.ops.raisa.n3d_deepseek_v4_rope(
            query, self.cos_sin_cache, positions, key, True, 
            offsets[0].item() if offsets is not None else 0, 
            inverse)


    @dump_output
    def forward_oot(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: Optional[torch.Tensor] = None,
        offsets: Optional[torch.Tensor] = None,
        inverse: bool = False,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if 'raisa' in str(query.device) and torch.ops.raisa.is_n3d(query):
            return self.forward_txda_n3d(positions, query, key, offsets, inverse)
        else:
            return self.forward_native(positions, query, key, offsets, inverse)

