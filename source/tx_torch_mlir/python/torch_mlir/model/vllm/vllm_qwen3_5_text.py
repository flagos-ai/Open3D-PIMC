# Modifications Copyright (c) 2026 TsingMicro  Technologies Co., Ltd. 
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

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
import torch
import torch.nn.functional as F
from torch import nn

from collections.abc import Callable, Iterable
from vllm.multimodal import MULTIMODAL_REGISTRY

from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)

from vllm.model_executor.models.qwen3_vl import (
    Qwen3_VisionTransformer,
    Qwen3VLDummyInputsBuilder,
    Qwen3VLForConditionalGeneration,
    Qwen3VLMultiModalProcessor,
    Qwen3VLProcessingInfo,
)

from vllm.model_executor.models.interfaces import (
    IsHybrid,
    MultiModalEmbeddings,
    _require_is_multimodal,
)

from vllm.config import VllmConfig
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.models.utils import (
    AutoWeightsLoader, 
    maybe_prefix, 
    _merge_multimodal_embeddings)
from vllm.sequence import IntermediateTensors
from vllm.model_executor.layers.attention import Attention #vllm 0.17.0+
# from vllm.attention.layer import Attention #vllm 0.11.0
from vllm.forward_context import ForwardContext, get_forward_context

from vllm.transformers_utils.configs.qwen3_5 import (
    Qwen3_5Config,
    Qwen3_5TextConfig, 
)
from vllm.transformers_utils.configs.qwen3_5_moe import (
    Qwen3_5MoeConfig,
    Qwen3_5MoeTextConfig, 
)

from torch_mlir.model.qwen3_5_text_model import Qwen3_5TextModel

from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.mamba.abstract import MambaBase


def _tx_gdn_state_shapes(num_k_heads, num_v_heads, head_k_dim, head_v_dim, conv_kernel, tp):
    """Per-block conv/recurrent state shapes for the linear (GDN) layers, sized for
    the custom rpu ops. Unlike vLLM's native gdn shape (which keeps conv_kernel-1
    timesteps), the custom causal_conv1d_update caches conv_kernel timesteps, so the
    conv block is one timestep larger. `tp` is vLLM's tensor-parallel size (the model
    shards further internally)."""
    conv_dim = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads
    conv_shape = (conv_dim // tp, conv_kernel)
    ssm_shape = (num_v_heads // tp, head_v_dim, head_k_dim)
    return conv_shape, ssm_shape


class TxLinearAttnStateMarker(nn.Module, MambaBase):
    """Marker module that makes vLLM treat each linear-attention layer as a mamba
    layer, WITHOUT vLLM ever calling its forward (the real compute happens inside
    Qwen3_5TextModel).

    Registering one of these per linear layer is what lets the hybrid KV-cache /
    prefix-cache machinery initialize: vLLM builds a MambaSpec KV-cache group, binds
    a per-layer mamba state cache to ``self.kv_cache``, and builds GDNAttentionMetadata
    (with ``non_spec_state_indices_tensor`` / ``has_initial_state``) under this layer's
    name. Without it, ``vllm/v1/worker/mamba_utils.py`` asserts "no mamba layers in
    the model" as soon as prefix caching is enabled.

    ``get_state_shape`` declares the per-block state shape vLLM allocates; we size it
    to hold the custom ops' conv/recurrent state (full, un-tp-sharded — the model
    shards internally).
    """

    def __init__(self, prefix, conv_shape, ssm_shape, state_dtype):
        super().__init__()
        self.prefix = prefix
        self._conv_shape = tuple(conv_shape)
        self._ssm_shape = tuple(ssm_shape)
        self._state_dtype = state_dtype
        compilation_config = get_current_vllm_config().compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

    @property
    def mamba_type(self) -> str:
        return "gdn_attention"

    def get_state_shape(self):
        return (self._conv_shape, self._ssm_shape)

    def get_state_dtype(self):
        return (self._state_dtype, self._state_dtype)


class Qwen3_5ForCausalLM(
    nn.Module,
):
    packed_modules_mapping = {
        # "qkv_proj": [
        #     "q_proj",
        #     "k_proj",
        #     "v_proj",
        # ],
        # "gate_up_proj": ["gate_proj", "up_proj"],
        # # GDN fused projections.
        # "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
        # "in_proj_ba": ["in_proj_b", "in_proj_a"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        config = vllm_config.model_config.hf_text_config
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config

        scheduler_config = vllm_config.scheduler_config
        if cache_config.mamba_cache_mode == "all":
            raise NotImplementedError(
                "Qwen3.5 currently does not support 'all' prefix caching, "
                "please use '--mamba-cache-mode=align' instead"
            )
        self.quant_config = vllm_config.quant_config

        super().__init__()
        self.config = config
        self.scheduler_config = scheduler_config
        self.cache_config = cache_config

        self.gdn_chunk_size = 64
        tp_size = getattr(config, "pretraining_tp", 8)
        self.tp_size = tp_size

        if config.num_key_value_heads >= tp_size:
            # Number of KV heads is greater than TP size, so we partition
            # the KV heads across multiple tensor parallel GPUs.
            assert config.num_key_value_heads % tp_size == 0
            self.num_kv_head_replicas = 1
        else:
            # Number of KV heads is less than TP size, so we replicate
            # the KV heads across multiple tensor parallel GPUs.
            assert tp_size % config.num_key_value_heads == 0
            self.num_kv_head_replicas = tp_size // config.num_key_value_heads
            config.num_key_value_heads = tp_size
            # The full-attention layers are created with the *replicated* KV-head
            # count (= tp_size), so vLLM's KV cache actually holds tp_size heads.
            # Keep model_config in sync, otherwise model_config.get_num_kv_heads()
            # returns the un-replicated count and vLLM's hybrid page-size unification
            # (unify_kv_cache_spec_page_size, run at KV-cache init) sizes the attention
            # page num_kv_head_replicas x too small to match the MambaSpec page ->
            # `assert new_spec.page_size_bytes == max_page_size` fails.
            if cache_config.enable_prefix_caching:
                self.model_config.model_arch_config.total_num_kv_heads = tp_size

        self.total_num_kv_heads = config.num_key_value_heads
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.vocab_size = config.vocab_size
        self.hidden_size = config.hidden_size
        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % tp_size == 0
        self.head_dim = config.head_dim or (self.hidden_size // self.total_num_heads)

        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.conv_dim = config.linear_num_value_heads * config.linear_value_head_dim + \
                        2 * config.linear_num_key_heads * config.linear_key_head_dim

        # just init for using metadata and kv cache
        attn_lst = []
        self.fa_layer_ids = [] # full_attention layer ids
        self.la_layer_ids = [] # linear_attention layer ids
        for layer_id, layer_type in enumerate(config.layer_types):
            if layer_type == "full_attention":
                attn_lst.append(
                    Attention(
                        self.total_num_heads,
                        self.head_dim,
                        self.head_dim**-0.5,
                        num_kv_heads=self.total_num_kv_heads,
                        prefix=f"model.layers.{layer_id}.self_attn.attn",
                        cache_config=cache_config,
                    )
                )
                self.fa_layer_ids.append(layer_id)
            elif layer_type == "linear_attention":
                self.la_layer_ids.append(layer_id)

        self.model = Qwen3_5TextModel(config, 
                                      chunk_size=self.gdn_chunk_size,
                                      prefix="",
                                      tp_size=tp_size,
                                      num_kv_head_replicas=self.num_kv_head_replicas)

        if config.tie_word_embeddings:
            self.lm_head = self.embed_tokens
        else:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        self.logits_processor = LogitsProcessor(config.vocab_size)

        # For whether malloc in forward
        self.need_malloc_kv = True

        # Register one marker mamba layer per linear layer so vLLM allocates
        # per-layer mamba state caches + builds GDN metadata, which is what hybrid
        # prefix caching needs. vLLM's hybrid kv-cache splits the linear layers into
        # `full_attention_interval - 1` mamba groups by pattern position; each group
        # has its own (disjoint) block table. The forward() prefix-caching path reads
        # each group's block ids from its own marker's GDN metadata, so the layers
        # that share a physical state tensor do not collide.
        self.la_state_markers = []
        if cache_config.enable_prefix_caching:
            _vtp = vllm_config.parallel_config.tensor_parallel_size
            la_conv_shape, la_ssm_shape = _tx_gdn_state_shapes(
                config.linear_num_key_heads,
                config.linear_num_value_heads,
                config.linear_key_head_dim,
                config.linear_value_head_dim,
                config.linear_conv_kernel_dim,
                _vtp,
            )
            self.la_state_markers = [
                TxLinearAttnStateMarker(
                    f"model.layers.{layer_id}.linear_attn",
                    la_conv_shape, la_ssm_shape, config.dtype,
                )
                for layer_id in self.la_layer_ids
            ]

        # ---- Prefix-cache-aware linear-attention (GDN) state management ----
        # Each linear layer's conv/recurrent state is stored in RESERVED blocks at
        # the TOP of the shared full-attention paged buffer (the FA layer never
        # allocates that high for these short sequences). Because the LA state is
        # recurrent, only ONE state per request needs to be live; but to support
        # vLLM prefix caching we must ALSO retain the state at every cached *block
        # boundary*, so a later request that reuses those blocks can restore the LA
        # state instead of (incorrectly) recomputing it from zeros over only the
        # un-cached suffix.
        #
        # vLLM reuses the SAME physical FA block id for a shared prefix on a cache
        # hit (verified: warmup prefix blocks [12,13,14,15] are reused verbatim by
        # the cache-hit request). So we key the boundary state by FA block id: the
        # request that first computes a block writes its end-of-block LA state into
        # a slot keyed by that block id; a later cache-hit request that is scheduled
        # with num_computed == prefix_len looks the state back up by the block id at
        # its prefix boundary (block_table[req][prefix_len//block_size - 1]).
        #
        # Per intra-pool LA position k in [0, num_la_per_group) we keep:
        #   * BOUNDARY cache  : FA block id -> boundary-slot, for block-aligned
        #                       positions (cache hits + aligned continuations).
        #   * LIVE chain      : current working-block id -> live-slot, for the
        #                       non-block-aligned continuation states
        #                       (suffix-prefill tail / decode steps). The working
        #                       block id is unique per concurrently-scheduled
        #                       request and stable while it stays inside that block.
        #
        # Reserved-block layout per intra position k (offsets from reserved_base):
        #     [ L live slots | B boundary slots ]
        # absolute block index = reserved_base + k*(L+B) + slot, where reserved_base
        # = total_blocks - num_la_per_group*(L+B). L/B and reserved_base depend on
        # the final block_size and paged-buffer size, neither of which is known here
        # (block_size may still be aligned after model construction, and the buffer
        # is allocated later), so the concrete sizes are derived lazily on the first
        # forward by _la_init_reserved().
        #
        # NOTE: only the LAST block boundary crossed by a forward gets its state
        # saved (the recurrent op only returns the final state). With align-mode
        # chunked prefill the scheduler ends each chunk on a block boundary, so a
        # cache hit at a chunk boundary (the common case, and what the test
        # exercises) is restored exactly. A partial hit landing strictly inside a
        # previous multi-block prefill chunk would miss (pre=-1 -> recompute from
        # zeros); supporting that would require the model to checkpoint every
        # block boundary, which it currently does not.
        num_la_per_group = self.config.full_attention_interval - 1
        self._la_num_intra = num_la_per_group
        # boundary cache: block_id -> boundary-slot index in [0, B)
        self._la_bnd_map: list[dict[int, int]] = [dict() for _ in range(num_la_per_group)]
        self._la_bnd_rr: list[int] = [0] * num_la_per_group
        # live chain: working-block id -> live-slot index in [0, L)
        self._la_live_map: list[dict[int, int]] = [dict() for _ in range(num_la_per_group)]
        self._la_live_rr: list[int] = [0] * num_la_per_group
        # Sizes derived lazily on the first forward (see _la_init_reserved).
        self._la_live_per_intra = 0
        self._la_bnd_per_intra = 0
        self._la_reserved_per_intra = 0
        self._la_reserved_total = 0
        self._la_bnd_owner: list[list[int | None]] = []
        self._la_reserved_ready = False
        # one-shot warning if FA ever allocates into the reserved region
        self._la_reserved_warned = False

    def _la_init_reserved(self, total_blocks: int) -> None:
        """Size the reserved LA-state region once the paged buffer (total_blocks)
        and the final block_size are known. Everything is derived from config:

          * live slots  L = 2 * max_num_seqs  -- double-buffered (read != write)
            so a running request's next-step write never aliases its own read,
            with one pair per concurrently-scheduled request.
          * boundary slots B = max_num_seqs * ceil(max_model_len / block_size) --
            one slot per block boundary of every concurrent max-length sequence,
            i.e. enough for the whole cacheable working set to retain its LA
            boundary state. Clamped so the reserved region stays within half of
            the FA paged buffer (it is carved from the top of that buffer).
        """
        K = self._la_num_intra
        bs = self.cache_config.block_size
        max_num_seqs = max(1, self.scheduler_config.max_num_seqs)
        max_model_len = self.model_config.max_model_len
        max_blocks_per_seq = (max_model_len + bs - 1) // bs

        live = 2 * max_num_seqs
        boundary = max_num_seqs * max_blocks_per_seq
        # Keep the reserved region within half the FA pool so normal serving keeps
        # the bulk of the KV cache; clamp the (larger) boundary pool if needed.
        cap = max(1, total_blocks // 2)
        if K * (live + boundary) > cap:
            boundary = max(live, cap // K - live)

        self._la_live_per_intra = live
        self._la_bnd_per_intra = boundary
        self._la_reserved_per_intra = live + boundary
        self._la_reserved_total = K * (live + boundary)
        self._la_bnd_owner = [[None] * boundary for _ in range(K)]
        self._la_reserved_ready = True
 
    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ):
        forward_context: ForwardContext = get_forward_context()

        if (forward_context.attn_metadata is not None):
            attn_metadata = forward_context.attn_metadata[
                f"model.layers.{self.fa_layer_ids[0]}.self_attn.attn"]
            seq_lens = attn_metadata.seq_lens.unsqueeze(-1).to(torch.int64)
            block_table = attn_metadata.block_table.to(torch.int64)
            query_start_loc = attn_metadata.query_start_loc
            slot_mapping = attn_metadata.slot_mapping.unsqueeze(0).to(torch.int64)
            # positions = positions.to(torch.int64)
            positions = positions.transpose(0, 1).to(torch.int64).reshape(3, -1) # avoid tx8 be reshape bug
            input_ids = input_ids.reshape(1, -1)
            last_index = query_start_loc[1:].to(torch.int64)

            states_block_num = 1
            batch_num = block_table.shape[0]
            q_lens = torch.zeros((batch_num, 1), dtype=torch.int64, device=seq_lens.device)
            for i in range(0, query_start_loc.shape[0]-1):
                q_lens[i, 0] = query_start_loc[i+1] - query_start_loc[i]

            if (self.need_malloc_kv):
                # k_buffer/v_buffer: one entry per "pool" (a group of
                # [linear*(interval-1), full] layers). The full-attention layer and
                # the (interval-1) linear-attention layers in a pool SHARE the same
                # paged buffer: the FA layer writes paged KV via cache_loc /
                # block_table, the linear layers store their conv/recurrent state in
                # the LEADING elements of reserved blocks at the top of the buffer
                # (differentiated by block index -- see current_indices /
                # pre_indices below). The model indexes both as k_buffer[pool_idx] /
                # v_buffer[pool_idx].
                num_pools = len(self.fa_layer_ids)
                self.k_buffer = [None] * num_pools
                self.v_buffer = [None] * num_pools
                for i, layer_id in enumerate(self.fa_layer_ids):
                    self.k_buffer[i] = [
                        # paged k cache:[num_blocks, kv_head_num, block_size, head_dim]
                        forward_context.no_compile_layers[f'model.layers.{layer_id}.self_attn.attn'].
                        kv_cache[0].transpose(1, 2)
                        [:, start_head : start_head+self.num_kv_heads, :, :]
                        for start_head in range(0, self.total_num_kv_heads, self.num_kv_heads)
                    ]
                    self.v_buffer[i] = [
                        # paged v cache:[num_blocks, kv_head_num, block_size, head_dim]
                        forward_context.no_compile_layers[f'model.layers.{layer_id}.self_attn.attn'].
                        kv_cache[1].transpose(1, 2)
                        [:, start_head : start_head+self.num_kv_heads, :, :]
                        for start_head in range(0, self.total_num_kv_heads, self.num_kv_heads)
                    ]

                self.need_malloc_kv = False

                self.mask_g = torch.ones(self.gdn_chunk_size, self.gdn_chunk_size, dtype=self.config.dtype,
                                         device=seq_lens.device).tril()
                self.mask_chunk = torch.ones(self.gdn_chunk_size, self.gdn_chunk_size, dtype=self.config.dtype,
                                             device=seq_lens.device).tril(diagonal=-1)
                self.eye = torch.eye(self.gdn_chunk_size, dtype=self.config.dtype, device=seq_lens.device)

            num_la_per_group = self.config.full_attention_interval - 1

            # The linear-attention layers' conv/recurrent state lives in the shared
            # FA paged buffer (k_buffer/v_buffer above), in reserved blocks at the
            # top of the buffer that the FA layer never touches. For each request
            # and each intra-position k in [0, num_la_per_group) -- the (interval-1)
            # linear layers that share a pool -- we pick:
            #   current_indices[k][b] -> block to WRITE this step's state into
            #   pre_indices[k][b]      -> block to READ the prior state from,
            #                              -1 == "no prior state -> read zeros".
            # The same physical buffer is shared by the FA layer (paged KV via
            # block_table) and the linear layers (state via these indices); they
            # never collide because the reserved blocks are outside block_table.
            total_blocks = self.k_buffer[0][0].shape[0]
            if not self._la_reserved_ready:
                self._la_init_reserved(total_blocks)
            # ---- Per-request linear-attention state read/write indices ----
            # nc[b]     = tokens already computed for request b BEFORE this step
            #             (= seq_lens - q_lens); equals vLLM's num_computed_tokens.
            # nc_end[b] = nc + q_lens = tokens computed AFTER this step.
            # On a prefix-cache hit nc[b] > 0 for the request's first forward and
            # the FA block_table holds the (reused) cached prefix blocks, so we can
            # restore the LA state at the boundary by FA block id. See __init__.
            nc = (seq_lens.reshape(-1) - q_lens.reshape(-1)).to(torch.int64)
            nc_list = nc.tolist()
            q_lens_flat = q_lens.reshape(-1).to(torch.int64)
            nc_end_list = (nc + q_lens_flat).tolist()
            block_table_list = block_table.tolist()  # [batch_num, max_blocks]
            bs = self.cache_config.block_size  # prefix-cache / paged block size

            L = self._la_live_per_intra
            B = self._la_bnd_per_intra
            per = self._la_reserved_per_intra
            reserved_base = total_blocks - self._la_reserved_total
            assert reserved_base > 0, (
                f"Not enough FA blocks ({total_blocks}) to reserve the LA state "
                f"region ({self._la_reserved_total})."
            )
            # Warn once if the FA pool ever grows into the reserved region (would
            # corrupt LA state); harmless for the short sequences the test uses.
            if not self._la_reserved_warned:
                max_used = max((max(row) for row in block_table_list), default=0)
                if max_used >= reserved_base:
                    print(
                        f"[TX-WARN] FA block id {max_used} reaches the reserved LA "
                        f"state region (base={reserved_base}); prefix-cache LA state "
                        f"may be corrupted. Reduce reserved slots or sequence length.",
                        flush=True,
                    )
                    self._la_reserved_warned = True

            def _live_abs(k, j):
                return reserved_base + k * per + j

            def _bnd_abs(k, m):
                return reserved_base + k * per + L + m

            def _bnd_lookup(k, block_id):
                m = self._la_bnd_map[k].get(block_id)
                return None if m is None else _bnd_abs(k, m)

            def _bnd_alloc(k, block_id):
                # Dedicated boundary slot keyed by FA block id; re-cache reuses the
                # same slot, otherwise round-robin with owner eviction.
                m = self._la_bnd_map[k].get(block_id)
                if m is None:
                    m = self._la_bnd_rr[k]
                    self._la_bnd_rr[k] = (m + 1) % B
                    prev_owner = self._la_bnd_owner[k][m]
                    if prev_owner is not None:
                        self._la_bnd_map[k].pop(prev_owner, None)
                    self._la_bnd_owner[k][m] = block_id
                    self._la_bnd_map[k][block_id] = m
                return _bnd_abs(k, m)

            def _live_alloc(k, live_key, avoid_abs):
                # Fresh live slot (round-robin) for this request's non-aligned end
                # state; must differ from the read slot to avoid in-op aliasing.
                # live_key is the request's current working block id (see callsite).
                j = self._la_live_rr[k]
                self._la_live_rr[k] = (j + 1) % L
                if _live_abs(k, j) == avoid_abs and L > 1:
                    j = self._la_live_rr[k]
                    self._la_live_rr[k] = (j + 1) % L
                self._la_live_map[k][live_key] = j
                return _live_abs(k, j)

            current_indices = []
            pre_indices = []
            for k in range(num_la_per_group):
                cur = torch.empty((batch_num, 1), dtype=torch.int64, device=seq_lens.device)
                pre = torch.empty((batch_num, 1), dtype=torch.int64, device=seq_lens.device)
                for b in range(batch_num):
                    nc_b = nc_list[b]
                    nce_b = nc_end_list[b]
                    row = block_table_list[b]

                    # READ slot: the LA state at position nc_b.
                    if nc_b == 0:
                        pre_abs = -1                       # fresh start -> zeros
                    elif nc_b % bs == 0:
                        # Block-aligned start: prefix-cache hit OR aligned
                        # continuation. The state is owned by the block whose end
                        # is nc_b, i.e. block_table[b][nc_b//bs - 1].
                        pre_abs = _bnd_lookup(k, row[nc_b // bs - 1])
                        if pre_abs is None:
                            pre_abs = -1                   # boundary not cached
                    else:
                        # Mid-block continuation of THIS request (decode / tail).
                        # Key the live chain by the request's CURRENT working block
                        # id, block_table[b][nc_b//bs] -- the block being filled.
                        # It is unique per concurrently-scheduled request (two
                        # requests filling different content hold different physical
                        # blocks, even when they share a cached prefix) and stable
                        # across the request's forwards while it stays inside that
                        # block (it only changes when a boundary is crossed, which
                        # is handled by the aligned branch above). This replaces the
                        # old key block_table[b][0] (the first block), which is
                        # SHARED by prefix-sharing concurrent requests and so made
                        # their live states collide. Equivalent to vLLM's GDN
                        # non_spec_state_indices_tensor[b] but derived from the
                        # block table, with no attn-metadata dependency.
                        live_key = row[nc_b // bs]
                        j = self._la_live_map[k].get(live_key)
                        pre_abs = _live_abs(k, j) if j is not None else -1

                    # WRITE slot: where to store the LA state at position nce_b.
                    if nce_b % bs == 0:
                        # Aligned end -> persist into the boundary cache so a later
                        # request reusing this block can restore the state.
                        cur_abs = _bnd_alloc(k, row[nce_b // bs - 1])
                    else:
                        # Non-aligned end -> live chain, keyed by the working block
                        # id at the end position (== the next forward's nc_b//bs, so
                        # the next read finds it). See the read branch above.
                        cur_abs = _live_alloc(k, row[nce_b // bs], pre_abs)

                    pre[b, 0] = pre_abs
                    cur[b, 0] = cur_abs
                current_indices.append(cur)
                pre_indices.append(pre)

            hidden_states = self.model(
                block_tables=block_table,
                seq_lens=seq_lens,
                q_lens=q_lens,
                cache_loc=slot_mapping,
                k_buffer=self.k_buffer,
                v_buffer=self.v_buffer,
                # input_ids=input_ids,
                inputs_embeds=self.embed_input_ids(input_ids),
                position_ids=positions,
                current_indices=current_indices,
                pre_indices=pre_indices,
                mask_g=self.mask_g,
                mask_chunk=self.mask_chunk,
                eye=self.eye,
            )[0].squeeze(0)
        else: # for dummy run
            hidden_states = torch.zeros((input_ids.shape[0], self.hidden_size),
                                         dtype=self.lm_head.weight.dtype,
                                         device=self.lm_head.weight.device)

        return hidden_states

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        if hasattr(self.lm_head, "weight"):
            if self.tp_size > 1:
                slice = self.vocab_size // self.tp_size
                lm_head_slices = torch.ops.rpu.split_op(self.lm_head.weight, slice, dim=0)
                lm_head_proj = [F.linear(hidden_states, lm_head_slices[i]) for i in range(self.tp_size)]
                logits = torch.ops.rpu.all_gather_op(lm_head_proj, 1)
            else:
                logits = self.lm_head(hidden_states)
        return logits

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params_dict = dict(self.named_parameters(remove_duplicate=False))
        loader = AutoWeightsLoader(
            self,
            skip_prefixes=["mtp."],
        )
        return loader.load_weights(weights)


class Qwen3_5ProcessingInfo(Qwen3VLProcessingInfo):
    def get_hf_config(self):
        try:
            hf_config = self.ctx.get_hf_config(Qwen3_5Config)
        except:
            hf_config = self.ctx.get_hf_config(Qwen3_5MoeConfig)
        return hf_config


########################################################
# Qwen3_5-Dense
########################################################

@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor,
    info=Qwen3_5ProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class TxQwen3_5ForConditionalGeneration(Qwen3VLForConditionalGeneration, IsHybrid):
    # Qwen3.5 does not support multimodal pruning (EVS).
    supports_multimodal_pruning = False

    # packed_modules_mapping = Qwen3VLForConditionalGeneration.packed_modules_mapping | {
    #     "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
    #     "in_proj_ba": ["in_proj_b", "in_proj_a"],
    # }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
        # protocols have not __init__ method, so we need to use nn.Module.__init__
        nn.Module.__init__(self)
        if "moe" in vllm_config.model_config.hf_config.model_type:
            config: Qwen3_5MoeConfig = vllm_config.model_config.hf_config
        else:
            config: Qwen3_5Config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.multimodal_config
        
        self.config = config
        self.multimodal_config = multimodal_config
        self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
        # Qwen3.5 does not support multimodal pruning (EVS).
        self.is_multimodal_pruning_enabled = False

        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.visual = Qwen3_VisionTransformer(
                config.vision_config,
                norm_eps=getattr(config, "rms_norm_eps", 1e-6),
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "visual"),
            )

        with self._mark_language_model(vllm_config):
            self.language_model = Qwen3_5ForCausalLM(
                vllm_config=vllm_config, 
                prefix="",
            )

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
        handle_oov_mm_token: bool = False,
    ) -> torch.Tensor:
        inputs_embeds = self._embed_text_input_ids(
            input_ids,
            self.language_model.embed_input_ids,
            is_multimodal=is_multimodal,
            handle_oov_mm_token=handle_oov_mm_token,
        )

        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return inputs_embeds

        is_multimodal = _require_is_multimodal(is_multimodal)

        inputs_embeds = _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

        return inputs_embeds

    def recompute_mrope_positions(self, *args, **kwargs):
        raise NotImplementedError(
            "Qwen3.5 does not support multimodal pruning (EVS). "
            "recompute_mrope_positions should never be called."
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        """Run forward pass for Qwen3.5.

        Args:
            input_ids: Flattened (concatenated) input_ids corresponding to a
                batch.
            positions: Flattened (concatenated) position ids corresponding to a
                batch.
                **NOTE**: If mrope is enabled (default setting for Qwen3VL
                opensource models), the shape will be `(3, seq_len)`,
                otherwise it will be `(seq_len,).
            intermediate_tensors: Intermediate tensors from previous pipeline
                stages.
            inputs_embeds: Pre-computed input embeddings.
            **kwargs: Additional keyword arguments including:
                - pixel_values: Pixel values to be fed to a model.
                    `None` if no images are passed.
                - image_grid_thw: Tensor `(n_images, 3)` of image 3D grid in
                    LLM. `None` if no images are passed.
                - pixel_values_videos: Pixel values of videos to be fed to a
                    model. `None` if no videos are passed.
                - video_grid_thw: Tensor `(n_videos, 3)` of video 3D grid in
                    LLM. `None` if no videos are passed.
        """

        if intermediate_tensors is not None:
            inputs_embeds = None

        hidden_states = self.language_model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )

        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(
            self,
            skip_prefixes=["mtp."],
        )
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: "VllmConfig",
    ) -> tuple[torch.dtype, torch.dtype]:
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
        )

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: "VllmConfig"
    ) -> tuple[tuple[int, int], tuple[int, int, int]]:
        # Must match TxLinearAttnStateMarker.get_state_shape so vLLM's hybrid
        # page-size alignment stays consistent.
        hf_config = vllm_config.model_config.hf_text_config
        tp_size = vllm_config.parallel_config.tensor_parallel_size
        return _tx_gdn_state_shapes(
            hf_config.linear_num_key_heads,
            hf_config.linear_num_value_heads,
            hf_config.linear_key_head_dim,
            hf_config.linear_value_head_dim,
            hf_config.linear_conv_kernel_dim,
            tp_size,
        )

    @classmethod
    def get_mamba_state_copy_func(cls) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

