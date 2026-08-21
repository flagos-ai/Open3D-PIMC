# Copyright (c) 2026 TsingMicro Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# This project includes works from the vLLM project.
# vLLM
# Copyright 2023 The vLLM team.
# Copyright 2025 The vLLM team.
# Copyright contributors to the vLLM project
# This product is published at
# https://github.com/vllm-project/vllm
from typing import TYPE_CHECKING, Any, cast

import torch
from torch import nn
import torch.nn.functional as F

if TYPE_CHECKING:
    from vllm.v1.attention.backends.mla.sparse_swa import (
        DeepseekSparseSWAMetadata,
    )

from vllm.config import (
    CacheConfig,
    VllmConfig,
    get_current_vllm_config,
)
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape
from vllm.v1.attention.backend import AttentionBackend, AttentionMetadata
from vllm.v1.attention.backends.mla.flashmla_sparse import (
    DeepseekV4FlashMLASparseBackend,
    FlashMLASparseBackend,
    FlashMLASparseMetadata,
)
from vllm.v1.attention.backends.mla.sparse_swa import DeepseekV4SWACache
from vllm.model_executor.layers.deepseek_v4_attention import DeepseekV4MLAModules, DeepseekV4MLAAttention
from vllm.model_executor.layers.deepseek_v4_attention import DeepseekV4MultiHeadLatentAttentionWrapper
from vllm_raisa.layers.deepseek_compressor import RaisaDeepseekCompressor

logger = init_logger(__name__)

@DeepseekV4MultiHeadLatentAttentionWrapper.register_oot(name="DeepseekV4MultiHeadLatentAttentionWrapper")
class RaisaDeepseekV4MultiHeadLatentAttentionWrapper(DeepseekV4MultiHeadLatentAttentionWrapper):

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        scale: float,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        q_lora_rank: int | None,
        kv_lora_rank: int,
        o_lora_rank: int | None,
        mla_modules: DeepseekV4MLAModules,
        window_size: int,
        compress_ratio: int | None,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        #super().__init__()
        nn.Module.__init__(self)
        self.hidden_size = hidden_size
        self.n_local_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale

        # FlashMLA sparse kernel only supports 64 or 128 heads; pad up to the
        # next supported size. Must match DeepseekV4MLAAttention.padded_heads.
        if num_heads <= 64:
            self.padded_heads = 64
        elif num_heads <= 128:
            self.padded_heads = 128
        else:
            raise ValueError(
                f"DeepseekV4 attention does not support {num_heads} heads "
                "(must be <= 128)."
            )

        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.window_size = window_size
        self.compress_ratio = compress_ratio if compress_ratio is not None else 1
        self.prefix = prefix

        # Extract config from vllm_config
        config = mla_modules.vllm_config.model_config.hf_config
        tp_size = get_tensor_model_parallel_world_size()

        # DeepseekV4-specific attributes (num_heads is already TP-adjusted)
        self.eps = config.rms_norm_eps
        self.rope_head_dim = config.qk_rope_head_dim
        self.nope_head_dim = head_dim - self.rope_head_dim
        self.n_local_groups = config.o_groups // tp_size
        self.o_lora_rank = config.o_lora_rank

        # Store projection modules
        self.fused_wqa_wkv = mla_modules.fused_wqa_wkv
        self.q_norm = mla_modules.q_norm
        self.wq_b = mla_modules.wq_b

        self.kv_norm = mla_modules.kv_norm
        self.wo_a = mla_modules.wo_a

        self._wo_a_act_quant = QuantFP8(
            static=False,
            group_shape=GroupShape(1, 128),
            use_ue8m0=True,
        )
        # Bypass packed-for-deepgemm path — we need FP32 scales (not packed
        # INT32) so fp8_einsum can handle layout transform internally.
        self._wo_a_act_quant.use_deep_gemm_supported = False
        self.wo_b = mla_modules.wo_b

        # Pick fp8_einsum recipe based on GPU arch:
        # SM90: FP32 block scales stay [g, r/128, d/128] → sfb_gran_mn=128
        # SM100: INT32 packed scales become [g, r, ...] → sfb_gran_mn=1
        #from vllm.platforms import current_platform

        #cap = current_platform.get_device_capability()
        #assert cap is not None, "DeepseekV4 attention requires a CUDA device"
        #self._einsum_recipe = (1, 128, 128) if cap.major <= 9 else (1, 1, 128)
        #self._tma_aligned_scales = cap.major >= 10

        self.rotary_emb = mla_modules.rotary_emb
        self.indexer_rotary_emb = mla_modules.indexer_rotary_emb
        self.topk_indices_buffer = mla_modules.topk_indices_buffer

        self.indexer = mla_modules.indexer

        # Per-head RMS normalization for Q (no learnable weights)
        self.q_head_norm = RMSNorm(head_dim, eps=self.eps, has_weight=False)

        # TODO(yifan): currently hardcoded for FP8 sparse, make it more generic
        head_bytes = (
            self.nope_head_dim  # 448 fp8 NoPE
            + self.rope_head_dim * 2  # 64 bf16 RoPE
            + self.nope_head_dim // 64  # 7B scale factors
            + 1  # 1B pad
        )
        self.head_bytes = head_bytes

        #self.aux_stream_list = mla_modules.aux_stream_list
        # [0]: GEMM start / post-GEMM event0. [1..3]: GEMM done events;
        # [1] doubles as post-GEMM event1. Reuse is safe: GEMM fully joins
        # before post-GEMM starts.
        #self.ln_events = [torch.cuda.Event() for _ in range(4)]

        assert cache_config is not None, "DeepseekV4 attention requires cache_config"
        self.swa_cache_layer = DeepseekV4SWACache(
            head_dim=self.head_dim,
            window_size=self.window_size,
            dtype=torch.uint8,
            prefix=f"{prefix}.swa_cache",
            cache_config=cache_config,
        )

        self.mla_attn = RaisaDeepseekV4MLAAttention(
            num_heads=self.n_local_heads,
            head_dim=self.head_dim,
            scale=self.scale,
            qk_nope_head_dim=self.nope_head_dim,
            qk_rope_head_dim=self.rope_head_dim,
            q_lora_rank=self.q_lora_rank,
            kv_lora_rank=self.kv_lora_rank,
            compress_ratio=self.compress_ratio,
            window_size=self.window_size,
            head_bytes=head_bytes,
            swa_cache_layer=self.swa_cache_layer,
            attn_sink=mla_modules.attn_sink,  # already padded with -inf
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=prefix,
            indexer=self.indexer,
            topk_indices_buffer=self.topk_indices_buffer,
        )
        # Register this layer in the compilation config's static forward context
        # This allows the custom op to retrieve the layer during execution
        compilation_config = mla_modules.vllm_config.compilation_config
        # HACK
        self.layer_name = prefix + ".deepseek_v4_multi_head_latent_attention"
        if self.layer_name in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {self.layer_name}")
        compilation_config.static_forward_context[self.layer_name] = self

        # Create the compressor for layers with compress_ratio > 1; after
        # creating the DeepseekV4MLAAttention layer to get its cache.
        self.compressor = None
        if self.compress_ratio > 1:
            self.compressor = RaisaDeepseekCompressor(
                vllm_config=mla_modules.vllm_config,
                compress_ratio=self.compress_ratio,
                hidden_size=self.hidden_size,
                head_dim=self.head_dim,
                rotate=True,
                prefix=f"{prefix}.compressor",
                k_cache_prefix=self.mla_attn.prefix,
            )


    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        llama_4_scaling: torch.Tensor | None = None,
    ) -> torch.Tensor:

        assert hidden_states.shard_dim == 0, "attn input shard tokens"
        assert hidden_states.layout == 0, "attn input layout must be interleave"

        # Pre-allocate attention output with FlashMLA-padded head count.
        # The op writes into `o_padded`; we slice to n_local_heads after.
        num_tokens = hidden_states.shape[0]

        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata

        self.scale_dtype = torch.float8_e8m0fn

        assert self.compressor is None # Just SWA now, support HCA/CSA later
        assert self.indexer is None # Just SWA now, support HCA/CSA later

        qr_kv, _ = self.fused_wqa_wkv(hidden_states)
        qr, kv = qr_kv.split([self.q_lora_rank, self.head_dim], dim=-1)

        qr = self.q_norm(qr)
        kv = self.kv_norm(kv)

        if self.indexer is not None:
            assert False
        elif self.compressor is not None:
            assert False  # Just SWA now, support HCA/CSA later
        else:
            # SWA-only layer: no compressor, no overlap.
            q = self.wq_b(qr).view(-1, self.n_local_heads, self.head_dim)
            self._fused_qnorm_rope_kv_insert(q, kv, positions, attn_metadata)

        out = torch.ops.raisa.n3d_empty_like(q)
        self.mla_attn(q, kv, positions, out)

        # Inverse RoPE on attention output (removes RoPE applied before attention)
        out, _ = self.rotary_emb(positions, out, inverse=True)

        # FP8 batched o_proj: out[B,G,D] @ wo_a[G,R,D].T → wo_a_out[B,G,R]
        # wo_a weight: [G*R, D] → reshape to [G, R, D]
        # wo_a scale:  [G*R/128, D/128] → reshape to [G, R/128, D/128]
        G = self.n_local_groups
        D = self.head_dim
        R = self.o_lora_rank
        wo_a_w = self.wo_a.weight.view(G, R, D)
        wo_a_s = self.wo_a.weight_scale_inv.view(G, R // 128, D // 128)

        # FP8 quantize activation
        out_quant, out_scale = torch.ops.raisa.n3d_act_quant(
            out, block_size=128, round_scale=True, inplace=False,
        )  # out_quant: [B, G, D] fp8, out_scale: [B, G, D//128] e8m0

        # Batched gemm: for each group g, compute out[:,g,:] @ wo_a[g,:,:].T
        B = out.shape[0]
        n3d_num_tiles = torch.ops.raisa.n3d_num_tiles()
        wo_a_out = torch.n3d_empty((B, G * R),
                                   dtype=torch.bfloat16,
                                   shard_layout=0,
                                   sdim=-1,
                                   interleave_block_size=G*R//n3d_num_tiles)
        for g in range(G):
            wo_a_out[:, g * R : (g + 1) * R] = torch.ops.raisa.n3d_fp8_gemm(
                out_quant[:, g, :],   # [B, D]
                out_scale[:, g, :],   # [B, D//128]
                wo_a_w[g],            # [R, D]
                wo_a_s[g],            # [R//128, D//128]
            )  # → [B, R]

        return self.wo_b(wo_a_out)


    def _fused_qnorm_rope_kv_insert(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: (
            dict[str, AttentionMetadata] | list[dict[str, AttentionMetadata]] | None
        ),
    ) -> None:
        if not isinstance(attn_metadata, dict):
            return

        swa_metadata = cast(
            "DeepseekSparseSWAMetadata | None",
            attn_metadata.get(self.swa_cache_layer.prefix),
        )
        assert swa_metadata is not None

        swa_kv_cache = self.swa_cache_layer.kv_cache
        swa_kv_cache_2d = swa_kv_cache.view(swa_kv_cache.shape[0], -1)
        # swa_kv_cache is [num_blocks, block_size, block_dim], as[num_blocks, 64, 576]

        swa_block_size = swa_metadata.block_size
        assert swa_block_size == swa_kv_cache.shape[1]

        q = F.rms_norm(q, normalized_shape=(q.shape[-1],), eps=self.eps)
        q, kv = self.rotary_emb(positions, q, kv)

        bsz = swa_metadata.num_decodes + swa_metadata.num_prefills
        seqlen = 1 if swa_metadata.num_prefills == 0 else int(swa_metadata.seq_lens.max().item())
        assert q.shape[0] == bsz * seqlen, (
            f"q shape {q.shape} inconsistent with bsz={bsz}, seqlen={seqlen}"
        )
        topk_idxs = torch.ops.raisa.n3d_get_window_topk_idxs(self.window_size, bsz, seqlen, positions, 2) #may shard seqlen later
        if self.compress_ratio > 1:
            assert False  # Just SWA now, support HCA/CSA later
        topk_idxs = topk_idxs.int()

        self._swa_page_write(kv, swa_kv_cache, swa_metadata.slot_mapping)


    def _swa_page_write(
        self,
        kv: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:

        """
        Quantize K tensor and insert into paged K cache.

        K Cache block layout (block_size=64 tokens as example):
        - [0, 64*576): Token data, each token has 448 fp8 + 128 bf16
        - [64*576, 64*576 + 64*8): Scales, each token has 8 uint8 scales
        - [64*576 + 64*8, block_stride): Padding

        One program per token.
        """
        kv_nope = kv[..., :-self.rope_head_dim] #kv[..., :-64]
        kv_rope = kv[..., -self.rope_head_dim:] #kv[..., -64:]

        kv_quant, kv_scale = torch.ops.raisa.n3d_act_quant(kv_nope,
                                                           block_size=64,
                                                           round_scale=True,#scale_fmt not None
                                                           inplace=False)

        kv_cache_flat = kv_cache.view(-1)
        kv_quant_flat = kv_quant.view(-1, kv_quant.shape[-1]) #[num_tokens, 448]
        kv_scale_flat = kv_scale.view(-1, kv_scale.shape[-1]) #[num_tokens, 8]

        block_size = kv_cache.size(1)
        block_stride = kv_cache.stride(0)
        assert block_stride == self.head_bytes * block_size

        slot_mapping_cpu = slot_mapping.cpu()
        num_tokens = slot_mapping.shape[0]
        for token_idx in range(num_tokens):
            slot = slot_mapping_cpu[token_idx].item()
            block_idx = slot // block_size
            pos_in_block = slot % block_size
            # token cache base
            token_data_base = block_idx * block_stride + pos_in_block * self.head_bytes
            # fp8 NoPE: 448 bytes
            kv_cache_flat[token_data_base : token_data_base + self.nope_head_dim] = kv_quant_flat[token_idx].view(torch.uint8)
            # bf16 RoPE: 128 bytes
            kv_cache_flat[token_data_base + self.nope_head_dim : token_data_base + self.nope_head_dim + self.rope_head_dim * 2] = (kv_rope[token_idx].view(torch.uint8))
            # scales: 8 bytes, after all token data in block
            scale_base = block_idx * block_stride + block_size * self.head_bytes + pos_in_block * (self.nope_head_dim // 64 + 1)
            kv_cache_flat[scale_base : scale_base + self.nope_head_dim // 64] = kv_scale_flat[token_idx].view(torch.uint8)


class RaisaDeepseekV4MLAAttention(DeepseekV4MLAAttention):

    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        scale: float,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        q_lora_rank: int | None,
        kv_lora_rank: int,
        compress_ratio: int,
        window_size: int,
        head_bytes: int,
        swa_cache_layer: DeepseekV4SWACache,
        attn_sink: torch.Tensor,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        # Sparse MLA Args
        indexer: object | None = None,
        topk_indices_buffer: torch.Tensor | None = None,
        aux_stream: torch.cuda.Stream | None = None,
        **extra_impl_args,
    ) -> None:
        nn.Module.__init__(self)
        self.num_heads = num_heads
        self.num_kv_heads = 1
        self.head_dim = head_dim
        self.scale = scale
        self.window_size = window_size
        self.head_bytes = head_bytes
        self.compress_ratio = compress_ratio
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.nope_head_dim = qk_nope_head_dim
        self.rope_head_dim = qk_rope_head_dim
        self.indexer = indexer
        self.topk_indices_buffer = topk_indices_buffer

        self.prefix = prefix  # Alias for compatibility with compressor

        #self.aux_stream = aux_stream
        #self.ln_events = [torch.cuda.Event(), torch.cuda.Event()]

        # Determine padded head count for FlashMLA
        if num_heads not in self.SUPPORTED_HEAD_COUNTS:
            if num_heads < 64:
                self.padded_heads = 64
            elif num_heads < 128:
                self.padded_heads = 128
            else:
                raise ValueError(
                    f"DeepseekV4MLAAttention does not support {num_heads} heads. "
                    f"Supported: <= 128 (will be padded to 64 or 128)"
                )
        else:
            self.padded_heads = num_heads

        # Store attention sink
        assert attn_sink is not None
        self.attn_sink: torch.Tensor = attn_sink
        # Store SWA cache
        assert swa_cache_layer is not None
        self.swa_cache_layer: DeepseekV4SWACache = swa_cache_layer

        # Get vllm config for cache setup
        vllm_config = get_current_vllm_config()
        self.max_num_batched_tokens = (
            vllm_config.scheduler_config.max_num_batched_tokens
        )
        self.max_model_len = vllm_config.model_config.max_model_len
        # DeepseekV4 only supports fp8 kv-cache format for now
        kv_cache_dtype = cache_config.cache_dtype if cache_config is not None else "fp8"

        assert kv_cache_dtype.startswith("fp8"), (
            f"DeepseekV4 only supports fp8 kv-cache format for now, "
            f"got {kv_cache_dtype}"
        )
        assert issubclass(self.get_attn_backend(), FlashMLASparseBackend), (
            "Only FlashMLA Sparse Attention backend is supported for DeepseekV4 for now"
        )
        # FlashMLA Sparse Attention fp8 backend uses "fp8_ds_mla" kv-cache format
        # Automatically convert fp8 kv-cache format to "fp8_ds_mla"
        if (
            issubclass(self.get_attn_backend(), FlashMLASparseBackend)
            and kv_cache_dtype.startswith("fp8")
            and kv_cache_dtype != "fp8_ds_mla"
        ):
            assert cache_config is not None
            cache_config.cache_dtype = "fp8_ds_mla"
            kv_cache_dtype = "fp8_ds_mla"
            logger.info_once("Using DeepSeek's fp8_ds_mla KV cache format.")

        self.kv_cache_dtype = kv_cache_dtype

        # Register with compilation context for metadata lookup
        compilation_config = vllm_config.compilation_config
        if prefix and prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        if prefix:
            compilation_config.static_forward_context[prefix] = self

        self.kv_cache = torch.tensor([])


    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        positions: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        assert output.shape == q.shape, (
            f"output buffer shape {output.shape} must match q shape {q.shape}"
        )
        assert output.dtype == q.dtype, (
            f"output buffer dtype {output.dtype} must match q dtype {q.dtype}"
        )

        # Get SWA and indexer metadata from forward context
        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata
        assert isinstance(attn_metadata, dict)
        flashmla_metadata = cast(
            FlashMLASparseMetadata | None, attn_metadata.get(self.prefix)
        )
        swa_metadata = cast(
            "DeepseekSparseSWAMetadata | None",
            attn_metadata.get(self.swa_cache_layer.prefix),
        )
        assert swa_metadata is not None

        swa_only = self.compress_ratio <= 1
        # SWA-only layers (compress_ratio <= 1) don't have their own KV cache
        # allocation, so self.kv_cache may be empty after profiling cleanup.
        self_kv_cache = self.kv_cache if not swa_only else None
        swa_kv_cache = self.swa_cache_layer.kv_cache

        bsz = swa_metadata.num_decodes + swa_metadata.num_prefills
        seqlen = 1 if swa_metadata.num_prefills == 0 else int(swa_metadata.seq_lens.max().item())
        num_tokens = q.shape[0] if q.ndim == 3 else q.shape[0] * q.shape[1]
        assert num_tokens == bsz * seqlen, (
            f"q shape {q.shape} inconsistent with bsz={bsz}, seqlen={seqlen}"
        )
        topk_idxs = torch.ops.raisa.n3d_get_window_topk_idxs(self.window_size, bsz, seqlen, positions, 2) #may shard seqlen later
        if self.compress_ratio > 1:
            assert False  # Just SWA now, support HCA/CSA later
        topk_idxs = topk_idxs.int()

        if swa_metadata.num_prefills > 0:
            if self.compress_ratio > 1:
                assert False  # Just SWA now, support HCA/CSA later
            output.copy_(torch.ops.raisa.sparse_attn(q, kv, self.attn_sink, topk_idxs, self.scale))
        elif swa_metadata.num_decodes > 0:
            if self.compress_ratio > 1:
                assert False  # Just SWA now, support HCA/CSA later
            seq_lens = swa_metadata.seq_lens
            num_seqs = len(seq_lens)
            block_size = swa_metadata.block_size
            block_tables = swa_metadata.block_table
            block_tables_cpu = block_tables.cpu()
            for i in range (num_seqs):
                seq_len_i = seq_lens[i]
                num_blocks_i = (seq_len_i + block_size - 1) // block_size
                used_blocks_i = (block_tables_cpu[i, :num_blocks_i])
                used_blocks_n3d = used_blocks_i.n3d(shard_layout=2)
                kv_blocks = swa_kv_cache.index_select(0, used_blocks_n3d)
                kv_seq = kv_blocks.view(-1, self.head_bytes)
                kv_seq = kv_seq[:seq_len_i, :]

                # optimize after, can fused dequant in sparse_attn:
                # 1.decrese io data; 2.overlap CT dequant with NE gemm
                # or just use fp8 cache in sparse_attn and do fp8_gemm
                rope_start = self.nope_head_dim
                rope_end = self.nope_head_dim + self.rope_head_dim * 2
                scale_bytes = self.nope_head_dim // 64
                kv_seq_nope_dequant = torch.ops.raisa.act_dequant(
                    kv_seq[:, :self.nope_head_dim],
                    kv_seq[:, -(scale_bytes + 1):-1],
                )
                kv_seq_rope = kv_seq[:, rope_start:rope_end]
                kv_seq_bf16 = torch.cat([kv_seq_nope_dequant, kv_seq_rope], dim=-1)

                output.copy_(torch.ops.raisa.sparse_attn(q, kv_seq_bf16, self.attn_sink, topk_idxs, self.scale))
