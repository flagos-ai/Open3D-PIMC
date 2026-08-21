# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import torch
import torch.nn as nn
from torch_mlir.common.base_config import QuantizationConfig
from typing import Optional
import torch_mlir.layer.tx_ops
import numpy as np 

def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> torch.Tensor:
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)

    x_rotated = (x * cos) + (rotate_half(x) * sin)
    return x_rotated

def apply_rotary_pos_emb_interleave(
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor, 
        unsqueeze_dim: int = 1,
        quant_config: Optional[QuantizationConfig] = None,) -> torch.Tensor:
    
    if x.dim() == 4: # q
        if quant_config is None:
            b, s, h, d = x.shape
            x = x.view(b, s, h, d // 2, 2).transpose(4, 3).reshape(b, s, h, d)
        x_rotated = (x * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(x) * sin.unsqueeze(unsqueeze_dim))
    elif x.dim() == 3: # k
        if quant_config is None:
            b, s, d = x.shape
            x = x.view(b, s, d // 2, 2).transpose(3, 2).reshape(b, s, d)
        x_rotated = (x * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(x) * sin.unsqueeze(unsqueeze_dim))
    else:
        raise ValueError(f"Unsupported input dimension: {x.dim()}. Expected 3 or 4")

    return x_rotated

class TxGlmMoeDsaIndexer(nn.Module):
    def __init__(self, config: "GlmMoeDsaConfig", layer_idx: int, quant_config: Optional[QuantizationConfig] = None,):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx

        self.quant_config = quant_config
        self.hidden_size: int = config.hidden_size # 6144
        self.n_heads: int = config.index_n_heads # 32
        self.head_dim: int = config.index_head_dim # 128
        self.qk_rope_head_dim: int = config.qk_rope_head_dim # 64
        self.index_topk: int = config.index_topk # 2048
        self.q_lora_rank: int = config.q_lora_rank # 2048

        self.wq_b = nn.Linear(self.q_lora_rank, self.n_heads * self.head_dim, bias=False, dtype=torch.bfloat16)
        self.wk = nn.Linear(self.hidden_size, self.head_dim, bias=False, dtype=torch.bfloat16)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=1e-6, dtype=torch.bfloat16)
        self.weights_proj = nn.Linear(self.hidden_size, self.n_heads, bias=False, dtype=torch.bfloat16)
        self.softmax_scale = self.head_dim**-0.5
        #  self._cached_keys: torch.Tensor | None = None

    def forward(
        self,
        hidden_states: torch.Tensor,  # [B, S, hidden]
        q_resid: torch.Tensor,  # [B, S, q_lora_rank]
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        cached_keys: torch.Tensor,
        cache_loc: torch.Tensor,
        q_lens: torch.Tensor,
        block_tables: torch.Tensor,
        context_lens: torch.Tensor,
        use_cache: bool = True,
    ) -> torch.LongTensor:
        # batch_size == 1
        batch_size, seq_len, _ = hidden_states.shape
        cos, sin = position_embeddings

        # === Queries ===
        q = self.wq_b(q_resid)  # [B, S, H*D]
        q = q.view(batch_size, seq_len, self.n_heads, self.head_dim)  # [B, S, H, D]
        #  q_pe, q_nope = torch.split(q, [self.qk_rope_head_dim, self.head_dim - self.qk_rope_head_dim], dim=-1) # [B, S, H, D/2]
        q_pe = torch.narrow(q, -1, 0, self.qk_rope_head_dim)
        q_nope = torch.narrow(q, -1, self.qk_rope_head_dim, self.head_dim - self.qk_rope_head_dim)
        #  q_pe = apply_rotary_pos_emb(q_pe, cos, sin, unsqueeze_dim=2)  # [B, S, H, rope_D]
        q_pe = apply_rotary_pos_emb_interleave(q_pe, cos, sin, unsqueeze_dim=1, quant_config = self.quant_config)  # [B, S, H, rope_D]
        q = torch.cat([q_pe, q_nope], dim=-1)  # [B, S, H, D]

        # === Keys ===
        k = self.k_norm(self.wk(hidden_states))  # [B, S, D]
        #  k_pe, k_nope = torch.split(k, [self.qk_rope_head_dim, self.head_dim - self.qk_rope_head_dim], dim=-1)
        k_pe = torch.narrow(k, -1, 0, self.qk_rope_head_dim)
        k_nope = torch.narrow(k, -1, self.qk_rope_head_dim, self.head_dim - self.qk_rope_head_dim)
        #  k_pe = apply_rotary_pos_emb(k_pe.unsqueeze(2), cos, sin, unsqueeze_dim=2).squeeze(2)  # [B, S, rope_D]
        k_pe = apply_rotary_pos_emb_interleave(k_pe, cos, sin, unsqueeze_dim=0, quant_config = self.quant_config)  # [B, S, rope_D]
        k = torch.cat([k_pe, k_nope], dim=-1)  # [B, S, D]

        torch.ops.rpu.set_paged_kv_op(cached_keys, k, cache_loc, q_lens)
        weights = self.weights_proj(hidden_states) * (self.n_heads**-0.5)  # [B, S, H]
        topk_indices = torch.ops.rpu.paged_attn_score_topk_op(q_states=q, k_cached_states=cached_keys, scores_weights=weights, block_tables=block_tables, context_lens=context_lens, q_lens=q_lens, index_topk=self.index_topk, softmax_scale=self.softmax_scale) 

        return topk_indices


