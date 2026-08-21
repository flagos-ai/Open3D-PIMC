# Copyright (c) 2026 TsingMicro Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# This project includes works from the vLLM project.
# vLLM
# Copyright 2023 The vLLM team.
# Copyright 2025 The vLLM team.
# Copyright contributors to the vLLM project
# This product is published at
# https://github.com/vllm-project/vllm
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.functional import scaled_dot_product_attention

from vllm.v1.attention.backend import (AttentionBackend, AttentionImpl,
                                        AttentionLayer,
                                        AttentionMetadataBuilder,
                                        AttentionType,
                                        CommonAttentionMetadata,
                                        AttentionCGSupport)


from vllm.v1.attention.backends.registry import (AttentionBackendEnum,
                                                 register_backend)

from vllm.config import VllmConfig
# from vllm.dumper import print_fun_params
from vllm.logger import init_logger
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.worker.gpu_input_batch import InputBatch
from vllm_raisa.dumper import dump_output, print_n3d_tensor

from vllm.model_executor.layers.attention.attention import (
    _encode_layer_name,
    unified_attention_with_output,
    unified_kv_cache_update,
)

_use_ipex = False

logger = init_logger(__name__)

@register_backend(AttentionBackendEnum.CUSTOM, "RAISA")
class TorchEagerBackend(AttentionBackend):

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [32, 64, 80, 96, 112, 128, 192, 256]

    @classmethod
    def get_supported_dtypes(cls) -> list[torch.dtype]:
        return [torch.float16, torch.bfloat16, torch.float32]

    @staticmethod
    def get_name() -> str:
        return "CUSTOM"

    @staticmethod
    def get_impl_cls() -> type["TorchEagerBackendImpl"]:
        return TorchEagerBackendImpl

    @staticmethod
    def get_builder_cls() -> type["TorchEagerMetadataBuilderV1"]:
        return TorchEagerMetadataBuilderV1

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        return _get_paged_attn_impl().get_kv_cache_shape(
            num_blocks, block_size, num_kv_heads, head_size)

    @staticmethod
    def use_cascade_attention(*args, **kwargs) -> bool:
        return False


@dataclass
class TorchEagerMetadata:
    """Attention metadata for prefill and decode batched together (N3D only)."""
    # Total number of prefill requests.
    num_prefills: int
    # Number of prefill tokens.
    num_prefill_tokens: int
    # Number of decode tokens. Note that it is equivalent to the number of
    # decode requests.
    num_decode_tokens: int
    # (num_tokens,). The indices of the token slots that input tokens will be
    # stored into. E.g., if `slot_mapping` is [35, 2, 17] and the block size
    # is 16, the three tokens are stored in the 3rd slot in block 2, 2nd slot
    # in block 0, and 1st slot in block 1, respectively.
    slot_mapping: torch.Tensor
    """Metadata for PagedAttention."""
    # (batch_size,). The length of sequences (entire tokens seen so far) per
    # sequence.
    # mixture of prefill and decode
    seq_lens_tensor: torch.Tensor
    # Maximum sequence length in the batch.
    decode_seq_lens_tensor: torch.Tensor
    # Maximum sequence length in the batch. 0 if it is prefill-only batch.
    max_decode_seq_len: int
    # mixture of prefill and decode, block 0 is reserved for vllm,
    # it stores block ids for prefill prompt and decode cache only
    # block-size=16, cache-length=16, input-length=1, and the block table is [1, 0],
    # 0 is an invalid block id, so the imcoming token is not stored in block tables 
    block_tables: torch.Tensor
    # (batch_size, max_blocks_per_seq).
    # Block addresses per sequence. (Seq id -> list of physical block)
    # E.g., [0, 1, 2] means tokens are stored in 0th, 1st, and 2nd blocks
    # in the kv cache. Each block can contain up to block_size tokens.
    # 2nd dimensions are padded up to max_blocks_per_seq if it is cuda-graph
    # captured.
    decode_block_tables: Optional[torch.Tensor]
    """Metadata for TorchEagerBackend.
    """
    # Currently, input sequences can only contain all prompts
    # or all decoding. True if all sequences are prompts.
    chunked_prefill: bool
    seq_lens: Optional[list[int]] = None  # For non-chunked prefill

    # For chunked prefill only
    max_query_len: Optional[int] = None
    max_kv_len: Optional[int] = None
    prefill_query_start_loc: Optional[torch.Tensor] = None
    kv_start_loc: Optional[torch.Tensor] = None
    prefill_block_tables: Optional[torch.Tensor] = None

    # For V1 logits index only
    query_start_loc: Optional[torch.Tensor] = None

    # Begin encoder attn & enc/dec cross-attn fields...
    # Encoder sequence lengths representation
    encoder_seq_lens: Optional[list[int]] = None
    encoder_seq_lens_tensor: Optional[torch.Tensor] = None

    # Maximum sequence length among encoder sequences
    max_encoder_seq_len: Optional[int] = None

    # Number of tokens input to encoder
    num_encoder_tokens: Optional[int] = None

    # Cross-attention memory-mapping data structures: slot mapping
    # and block tables
    cross_slot_mapping: Optional[torch.Tensor] = None
    cross_block_tables: Optional[torch.Tensor] = None

    def __post_init__(self):
        # Set during the execution of the first attention op.
        # It is a list because it is needed to set per prompt
        # when alibi slopes is used. It is because of the limitation
        # from xformer API.
        # will not appear in the __repr__ and __init__
        self.attn_bias: Optional[list[torch.Tensor]] = None
        self.encoder_attn_bias: Optional[list[torch.Tensor]] = None
        self.cross_attn_bias: Optional[list[torch.Tensor]] = None

    @property
    def is_all_encoder_attn_metadata_set(self):
        '''
        All attention metadata required for encoder attention is set.
        '''
        return ((self.encoder_seq_lens is not None)
                and (self.encoder_seq_lens_tensor is not None)
                and (self.max_encoder_seq_len is not None))

    @property
    def is_all_cross_attn_metadata_set(self):
        '''
        All attention metadata required for enc/dec cross-attention is set.

        Superset of encoder attention required metadata.
        '''
        return (self.is_all_encoder_attn_metadata_set
                and (self.cross_slot_mapping is not None)
                and (self.cross_block_tables is not None))

    @property
    def prefill_metadata(self) -> Optional["TorchEagerMetadata"]:
        if self.num_prefill_tokens == 0:
            return None
        return self

    @property
    def decode_metadata(self) -> Optional["TorchEagerMetadata"]:
        if self.num_decode_tokens == 0:
            return None
        return self

    def get_seq_lens(
        self,
        attn_type: str,
    ):
        '''
        Extract appropriate sequence lengths from attention metadata
        according to attention type.

        Arguments:

        * attn_metadata: Attention metadata structure associated with attention
        * attn_type: encoder attention, decoder self-attention,
                    encoder/decoder cross-attention

        Returns:
        * Appropriate sequence lengths tensor for query
        * Appropriate sequence lengths tensor for key & value
        '''

        if (attn_type == AttentionType.DECODER
                or attn_type == AttentionType.ENCODER_ONLY):
            seq_lens_q = self.seq_lens
            seq_lens_kv = self.seq_lens
        elif attn_type == AttentionType.ENCODER:
            seq_lens_q = self.encoder_seq_lens
            seq_lens_kv = self.encoder_seq_lens
        elif attn_type == AttentionType.ENCODER_DECODER:
            seq_lens_q = self.seq_lens
            seq_lens_kv = self.encoder_seq_lens
        else:
            raise AttributeError(f"Invalid attention type {str(attn_type)}")
        return seq_lens_q, seq_lens_kv

    def get_attn_bias(
        self,
        attn_type: str,
    ) -> Optional[list[torch.Tensor]]:
        '''
        Extract appropriate attention bias from attention metadata
        according to attention type.

        Arguments:

        * attn_metadata: Attention metadata structure associated with attention
        * attn_type: encoder attention, decoder self-attention,
                    encoder/decoder cross-attention

        Returns:
        * Appropriate attention bias value given the attention type
        '''

        if (attn_type == AttentionType.DECODER
                or attn_type == AttentionType.ENCODER_ONLY):
            return self.attn_bias
        elif attn_type == AttentionType.ENCODER:
            return self.encoder_attn_bias
        elif attn_type == AttentionType.ENCODER_DECODER:
            return self.cross_attn_bias
        else:
            raise AttributeError(f"Invalid attention type {str(attn_type)}")

    def set_attn_bias(
        self,
        attn_bias: list[torch.Tensor],
        attn_type: str,
    ) -> None:
        '''
        Update appropriate attention bias field of attention metadata,
        according to attention type.

        Arguments:

        * attn_metadata: Attention metadata structure associated with attention
        * attn_bias: The desired attention bias value
        * attn_type: encoder attention, decoder self-attention,
                    encoder/decoder cross-attention
        '''

        if (attn_type == AttentionType.DECODER
                or attn_type == AttentionType.ENCODER_ONLY):
            self.attn_bias = attn_bias
        elif attn_type == AttentionType.ENCODER:
            self.encoder_attn_bias = attn_bias
        elif attn_type == AttentionType.ENCODER_DECODER:
            self.cross_attn_bias = attn_bias
        else:
            raise AttributeError(f"Invalid attention type {str(attn_type)}")

    def get_seq_len_block_table_args(
        self,
        attn_type: str,
    ) -> tuple:
        '''
        The particular choice of sequence-length- and block-table-related
        attributes which should be extracted from attn_metadata is dependent
        on the type of attention operation.

        Decoder attn -> select entirely decoder self-attention-related fields
        Encoder/decoder cross-attn -> select encoder sequence lengths &
                                    cross-attn block-tables fields
        Encoder attn -> select encoder sequence lengths fields & no block tables

        Arguments:

        * attn_metadata: Attention metadata structure associated with attention
        * is_prompt: True if prefill, False otherwise
        * attn_type: encoder attention, decoder self-attention,
                    encoder/decoder cross-attention

        Returns:

        * Appropriate sequence-lengths tensor
        * Appropriate max sequence-length scalar
        * Appropriate block tables (or None)
        '''

        if (attn_type == AttentionType.DECODER
                or attn_type == AttentionType.ENCODER_ONLY):
            # Decoder self-attention
            # Choose max_seq_len based on whether we are in prompt_run
            return (self.decode_seq_lens_tensor, self.max_decode_seq_len,
                    self.decode_block_tables)
        elif attn_type == AttentionType.ENCODER_DECODER:
            # Enc/dec cross-attention KVs match encoder sequence length;
            # cross-attention utilizes special "cross" block tables
            return (self.encoder_seq_lens_tensor, self.max_encoder_seq_len,
                    self.cross_block_tables)
        elif attn_type == AttentionType.ENCODER:
            # No block tables associated with encoder attention
            return (self.encoder_seq_lens_tensor, self.max_encoder_seq_len,
                    None)
        else:
            raise AttributeError(f"Invalid attention type {str(attn_type)}")


class TorchEagerMetadataBuilderV1(AttentionMetadataBuilder[TorchEagerMetadata]):
    @classmethod
    def get_cudagraph_support(
        cls,
        vllm_config: "VllmConfig",
        kv_cache_spec: "AttentionSpec",
    ) -> AttentionCGSupport:
        return AttentionCGSupport.ALWAYS

    def __init__(self, kv_cache_spec: AttentionSpec, layer_names: list[str],
                 vllm_config: VllmConfig, device: torch.device) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

        self.scheduler_config = vllm_config.scheduler_config

        # For reorder
        self.reorder_prompt_req_index_list = np.empty(
            vllm_config.scheduler_config.max_num_seqs, dtype=np.int64)
        self.reorder_decode_req_index_list = np.empty(
            vllm_config.scheduler_config.max_num_seqs, dtype=np.int64)
        self.num_prompt_req: int = 0

        self.seq_start_loc_cpu = torch.zeros(
            vllm_config.scheduler_config.max_num_seqs + 1,
            dtype=torch.int32,
            device="cpu",
        )
        self.seq_start_loc_np = self.seq_start_loc_cpu.numpy()

    def reorder_batch(self, input_batch: InputBatch,
                      scheduler_output: SchedulerOutput) -> bool:
        prompt_list_idx = 0
        decode_list_idx = 0
        for req_index in range(input_batch.num_reqs):
            if input_batch.num_computed_tokens_cpu[
                    req_index] < input_batch.num_prompt_tokens[req_index]:
                # prompt stage
                self.reorder_prompt_req_index_list[prompt_list_idx] = req_index
                prompt_list_idx += 1
            else:
                # decode stage
                self.reorder_decode_req_index_list[decode_list_idx] = req_index
                decode_list_idx += 1
        assert decode_list_idx + prompt_list_idx == input_batch.num_reqs

        # Update prompt requests number
        self.num_prompt_req = prompt_list_idx

        reorder_req_num = 0
        for req_index in range(decode_list_idx):
            if self.reorder_decode_req_index_list[req_index] < prompt_list_idx:
                reorder_req_num += 1
            else:
                break

        if reorder_req_num == 0:
            return False

        reorder_prompt_list = (
            self.reorder_prompt_req_index_list[:prompt_list_idx]
            [-reorder_req_num:])
        reorder_decode_list = (
            self.reorder_decode_req_index_list[:decode_list_idx]
            [:reorder_req_num])
        assert reorder_decode_list.size == reorder_prompt_list.size

        for idx in range(reorder_req_num):
            prompt_req_index = reorder_prompt_list[idx].item()
            decode_req_index = reorder_decode_list[idx].item()
            input_batch.swap_states(prompt_req_index, decode_req_index)

        return True

    def build(self,
              common_prefix_len: int,
              common_attn_metadata: CommonAttentionMetadata,
              fast_build: bool = False) -> TorchEagerMetadata:
        num_reqs = common_attn_metadata.num_reqs
        max_query_len = common_attn_metadata.max_query_len

        seq_lens_cpu = common_attn_metadata.seq_lens_cpu
        seq_lens_np = seq_lens_cpu.numpy()
        num_prompt_req = self.num_prompt_req
        max_prefill_seq_len = seq_lens_np[:num_prompt_req].max().item(
        ) if num_prompt_req > 0 else 0
        max_decode_seq_len = seq_lens_np[num_prompt_req:num_reqs].max().item(
        ) if num_prompt_req < num_reqs else 0
        self.seq_start_loc_np[0] = 0
        np.cumsum(seq_lens_np, out=self.seq_start_loc_np[1:num_reqs + 1])

        query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu
        num_prefill_tokens = int(query_start_loc_cpu[num_prompt_req].item())
        num_decode_tokens = int(query_start_loc_cpu[num_reqs].item() -
                                num_prefill_tokens)

        slot_mapping = common_attn_metadata.slot_mapping.long()
        block_table_tensor = common_attn_metadata.block_table_tensor

        attn_metadata = TorchEagerMetadata(
            num_prefills=num_prompt_req,
            num_prefill_tokens=num_prefill_tokens,
            num_decode_tokens=num_decode_tokens,
            slot_mapping=slot_mapping,
            # to ensure inference when chunked_prefill is disabled
            seq_lens=seq_lens_cpu.tolist(),
            seq_lens_tensor=seq_lens_cpu,
            decode_seq_lens_tensor=seq_lens_cpu[num_prompt_req:num_reqs],  # decode
            max_decode_seq_len=max_decode_seq_len,  # decode
            block_tables=block_table_tensor, # mix with prefill and decode
            decode_block_tables=block_table_tensor[num_prompt_req:num_reqs],  # decode
            chunked_prefill=self.scheduler_config.enable_chunked_prefill,
            max_query_len=max_query_len,
            max_kv_len=max_prefill_seq_len,
            prefill_query_start_loc=query_start_loc_cpu[:num_prompt_req +
                                                        1],  # prefill
            kv_start_loc=self.seq_start_loc_cpu[:num_prompt_req +
                                                1],  # prefill
            prefill_block_tables=block_table_tensor[:
                                                    num_prompt_req],  # prefill
            query_start_loc=query_start_loc_cpu[:num_reqs +
                                                1],  # for logits index
        )

        return attn_metadata


class TorchEagerBackendImpl(AttentionImpl[TorchEagerMetadata]):

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        alibi_slopes: Optional[list[float]] = None,
        sliding_window: Optional[int] = None,
        kv_cache_dtype: str = "auto",
        logits_soft_cap: Optional[float] = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: Optional[str] = None,
    ) -> None:
        if kv_sharing_target_layer_name is not None:
            raise NotImplementedError("KV sharing is not supported in V0.")
        if logits_soft_cap is not None:
            logger.warning_once("Torch SDPA does not support logits soft cap. "
                                "Outputs may be slightly off.")
        self.paged_attn_impl = _get_paged_attn_impl()
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        if alibi_slopes is not None:
            alibi_slopes = torch.tensor(alibi_slopes, dtype=torch.float32)
        self.alibi_slopes = alibi_slopes
        self.sliding_window = sliding_window
        self.kv_cache_dtype = kv_cache_dtype

        self.num_queries_per_kv = self.num_heads // self.num_kv_heads
        self.need_mask = (self.alibi_slopes is not None
                          or self.sliding_window is not None)

        self.attn_type = attn_type

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: TorchEagerMetadata,
        output: torch.Tensor,
        output_scale: Optional[torch.Tensor] = None,
        output_block_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass with N3D eager attention."""
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError(
                "fused output quantization is not yet supported"
                " for TorchEagerBackendImpl")

        if attn_metadata is None:
            return query

        attn_type = self.attn_type
        if (attn_type == AttentionType.ENCODER
                and (not attn_metadata.is_all_encoder_attn_metadata_set)):
            raise AttributeError("Encoder attention requires setting "
                                 "encoder metadata attributes.")
        elif (attn_type == AttentionType.ENCODER_DECODER
              and (not attn_metadata.is_all_cross_attn_metadata_set)):
            raise AttributeError("Encoder/decoder cross-attention "
                                 "requires setting cross-attention "
                                 "metadata attributes.")

        if torch.compiler.is_compiling():
            torch.ops.raisa.paged_attention(
                output,
                query,
                key,
                value,
                kv_cache[0],
                kv_cache[1],
                attn_metadata.block_tables,
                attn_metadata.slot_mapping,
                attn_metadata.query_start_loc,
                attn_metadata.seq_lens_tensor,
            )
            return output.view(-1, self.num_heads * self.head_size)

        # Reshape the query, key, and value tensors.
        # query = query.view(-1, self.num_heads, self.head_size)
        # if key is not None:
        #     assert value is not None
        #     key = key.view(-1, self.num_kv_heads, self.head_size)
        #     value = value.view(-1, self.num_kv_heads, self.head_size)
        # else:
        #     assert value is None

        if (attn_type != AttentionType.ENCODER and kv_cache.numel() > 0):
            # KV-cache during decoder-self- or
            # encoder-decoder-cross-attention, but not
            # during encoder attention.
            #
            # Even if there are no new key/value pairs to cache,
            # we still need to break out key_cache and value_cache
            # i.e. for later use by paged attention
            key_cache, value_cache = self.paged_attn_impl.split_kv_cache(
                kv_cache, self.num_kv_heads, self.head_size)

            if (key is not None) and (value is not None):
                if attn_type == AttentionType.ENCODER_DECODER:
                    # Update cross-attention KV cache (prefill-only)
                    # During cross-attention decode, key & value will be None,
                    # preventing this IF-statement branch from running
                    updated_slot_mapping = attn_metadata.cross_slot_mapping
                else:
                    # Update self-attention KV cache (prefill/decode)
                    updated_slot_mapping = attn_metadata.slot_mapping

                self.paged_attn_impl.write_to_paged_cache(
                    key, value, key_cache, value_cache, updated_slot_mapping,
                    self.kv_cache_dtype, layer._k_scale, layer._v_scale)

        if attn_type != AttentionType.ENCODER:
            # Decoder self-attention supports chunked prefill.
            # Encoder/decoder cross-attention requires no chunked
            # prefill (100% prefill or 100% decode tokens, no mix)
            num_prefill_tokens = attn_metadata.num_prefill_tokens
            num_decode_tokens = attn_metadata.num_decode_tokens
        else:
            # Encoder attention - chunked prefill is not applicable;
            # derive token-count from query shape & and treat them
            # as 100% prefill tokens
            assert attn_metadata.num_encoder_tokens is not None
            num_prefill_tokens = attn_metadata.num_encoder_tokens
            num_decode_tokens = 0

        if attn_type == AttentionType.DECODER:
            # Only enforce this shape-constraint for decoder
            # self-attention
            assert key.shape[0] == num_prefill_tokens + num_decode_tokens
            assert value.shape[0] == num_prefill_tokens + num_decode_tokens

        if prefill_meta := attn_metadata.prefill_metadata:
            if not prefill_meta.prefill_metadata.chunked_prefill:  # type: ignore
                assert attn_metadata.seq_lens is not None
                self._run_eager_forward(output,
                                       query,
                                       key,
                                       value,
                                       prefill_meta,
                                       attn_type=attn_type)
            else:
                # prefix-enabled attention
                assert not self.need_mask
                import intel_extension_for_pytorch.llm.modules as ipex_modules
                output = torch.empty_like(query)
                ipex_modules.PagedAttention.flash_attn_varlen_func(
                    output[:prefill_meta.num_prefill_tokens, :, :],
                    query[:prefill_meta.num_prefill_tokens, :, :],
                    key_cache,
                    value_cache,
                    prefill_meta.prefill_query_start_loc,
                    prefill_meta.kv_start_loc,
                    prefill_meta.max_query_len,
                    prefill_meta.max_kv_len,
                    self.scale,
                    True,
                    prefill_meta.prefill_block_tables,
                    self.alibi_slopes,
                )

        if decode_meta := attn_metadata.decode_metadata:
            assert attn_type != AttentionType.ENCODER_ONLY, (
                "Encoder-only models should not have decode metadata.")
            # Decoding run.
            (
                seq_lens_arg,
                max_seq_len_arg,
                block_tables_arg,
            ) = decode_meta.get_seq_len_block_table_args(attn_type)

            self.paged_attn_impl.forward_decode(
                output[attn_metadata.num_prefill_tokens:, :, :],
                query[attn_metadata.num_prefill_tokens:, :, :],
                key_cache,
                value_cache,
                block_tables_arg,
                seq_lens_arg,
                max_seq_len_arg,
                self.kv_cache_dtype,
                self.num_kv_heads,
                self.scale,
                self.alibi_slopes,
                layer._k_scale,
                layer._v_scale,
            )

        # Reshape the output tensor.
        return output.view(-1, self.num_heads * self.head_size)

    # @print_fun_params
    def _run_eager_forward(
        self,
        output: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: TorchEagerMetadata,
        attn_type: str = AttentionType.DECODER,
    ) -> None:
        if torch.ops.raisa.is_n3d(query):
            query = query.movedim(0, query.dim() - 2)
            key = key.movedim(0, key.dim() - 2)
            value = value.movedim(0, value.dim() - 2)
            key_n3d_interleave = torch.ops.raisa.n3d_empty(key.shape, dtype=key.dtype, device=key.device, shard_layout=0, sdim=1)
            value_n3d_interleave = torch.ops.raisa.n3d_empty(value.shape, dtype=value.dtype, device=value.device, shard_layout=0, sdim=1)
            key_n3d_interleave.copy_(key)
            value_n3d_interleave.copy_(value)
            attn_output = scaled_dot_product_attention(
                query, key_n3d_interleave, value_n3d_interleave,
                is_causal=True, enable_gqa=True).movedim(query.dim() - 2, 0)
            output.copy_(attn_output)
            return

        attn_masks = attn_metadata.get_attn_bias(attn_type)
        if attn_masks is None:
            if self.alibi_slopes is not None:
                attn_masks = _make_alibi_bias(
                    self.alibi_slopes, query.dtype,
                    attn_metadata.seq_lens)  # type: ignore
            elif self.sliding_window is not None:
                assert attn_metadata.seq_lens is not None
                attn_masks = _make_sliding_window_bias(
                    attn_metadata.seq_lens, self.sliding_window,
                    query.dtype)  # type: ignore
            else:
                seq_lens, _ = attn_metadata.get_seq_lens(attn_type)
                attn_masks = [None] * len(seq_lens)
            attn_metadata.set_attn_bias(attn_masks, attn_type)

        query = query.movedim(0, query.dim() - 2)
        key = key.movedim(0, key.dim() - 2)
        value = value.movedim(0, value.dim() - 2)

        if self.num_kv_heads != self.num_heads:
            key = _repeat_kv(key, self.num_queries_per_kv)
            value = _repeat_kv(value, self.num_queries_per_kv)

        causal_attn = (attn_type == AttentionType.DECODER)

        seq_lens_q, seq_lens_kv = attn_metadata.get_seq_lens(attn_type)
        start_q, start_kv = 0, 0
        for seq_len_q, seq_len_kv, mask in zip(seq_lens_q, seq_lens_kv,
                                               attn_masks):
            end_q = start_q + seq_len_q
            end_kv = start_kv + seq_len_kv

            sub_out = _eager_attention_forward(
                query[None, :, start_q:end_q, :],
                key[None, :, start_kv:end_kv, :],
                value[None, :, start_kv:end_kv, :],
                attention_mask=mask,
                scaling=self.scale).squeeze(0).movedim(query.dim() - 2, 0)

            output[start_q:end_q, :, :] = sub_out
            start_q, start_kv = end_q, end_kv

def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=-3, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, None, :, :].expand(num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(num_key_value_heads * n_rep, slen, head_dim)

def _eager_attention_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    attn_weights = torch.matmul(query, key.transpose(2, 3)) * scaling
    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key.shape[-2]]
    else:
        L, S = query.size(-2), key.size(-2)
        causal_mask = torch.zeros(L, S, dtype=query.dtype, device=query.device)
        temp_mask = torch.ones(L, S, dtype=torch.bool).tril(diagonal=0)
        causal_mask.masked_fill_(temp_mask.logical_not().to(query.device), float("-inf"))
    attn_weights = attn_weights + causal_mask

    attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = torch.nn.functional.dropout(attn_weights, p=dropout, training=False)
    attn_output = torch.matmul(attn_weights, value)
    #attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output


def _scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0,
        is_causal=False, scale=None, enable_gqa=False) -> torch.Tensor:
    # Supports both 3D [num_tokens, H, D] (legacy) and 4D [B, H, S, D] (batched).
    # attn_mask is broadcast-friendly: e.g. [B, 1, 1, S_kv] for per-batch
    # padding masks.
    L, S = query.size(-2), key.size(-2)
    scale_factor = 1 / math.sqrt(query.size(-1)) if scale is None else scale
    # attn_weight will be [..., L, S]; attn_bias must broadcast to that shape.
    # For 3D inputs, broadcast over a single leading dim; for 4D, over [B, H].
    attn_bias = torch.zeros((), dtype=query.dtype, device=query.device)
    if is_causal:
        assert attn_mask is None
        temp_mask = torch.ones(L, S, dtype=torch.bool).tril(diagonal=0)
        attn_bias = torch.zeros(L, S, dtype=query.dtype, device=query.device)
        attn_bias.masked_fill_(temp_mask.logical_not(), float("-inf"))

    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            if not attn_bias.shape:
                attn_bias = torch.zeros(L, S, dtype=query.dtype, device=query.device)
            attn_bias.masked_fill_(attn_mask.logical_not(), float("-inf"))
        else:
            attn_bias = attn_mask + attn_bias

    if enable_gqa:
        key = key.repeat_interleave(query.size(-3)//key.size(-3), -3)
        value = value.repeat_interleave(query.size(-3)//value.size(-3), -3)

    attn_weight = query @ key.transpose(-2, -1) * scale_factor
    attn_weight = attn_weight + attn_bias  # broadcast: [B,H,L,S] + mask
    attn_weight = torch.softmax(attn_weight, dim=-1)
    attn_weight = torch.dropout(attn_weight, dropout_p, train=True)
    return attn_weight @ value

def _make_alibi_bias(
    alibi_slopes: torch.Tensor,
    dtype: torch.dtype,
    seq_lens: list[int],
) -> list[torch.Tensor]:
    attn_biases: list[torch.Tensor] = []
    for seq_len in seq_lens:
        bias = torch.arange(seq_len, dtype=dtype)
        # NOTE(zhuohan): HF uses
        #     `bias = bias[None, :].repeat(seq_len, 1)`
        # here. We find that both biases give the same results, but
        # the bias below more accurately follows the original ALiBi
        # paper.
        bias = bias[None, :] - bias[:, None]

        num_heads = alibi_slopes.shape[0]
        bias = bias[None, :].repeat((num_heads, 1, 1))
        bias.mul_(alibi_slopes[:, None, None]).unsqueeze_(0)
        inf_mask = torch.empty(
            (1, seq_len, seq_len),
            dtype=bias.dtype).fill_(-torch.inf).triu_(diagonal=1)
        attn_biases.append((bias + inf_mask).to(dtype))

    return attn_biases


def _make_sliding_window_bias(
    seq_lens: list[int],
    window_size: Optional[int],
    dtype: torch.dtype,
) -> list[torch.Tensor]:
    attn_biases: list[torch.Tensor] = []
    for seq_len in seq_lens:
        tensor = torch.full(
            (1, seq_len, seq_len),
            dtype=dtype,
            fill_value=1,
        )
        shift = 0
        mask = torch.tril(tensor, diagonal=shift).to(dtype)  # type: ignore
        if window_size is not None:
            mask = torch.triu(mask, diagonal=shift - window_size + 1)
        mask = torch.log(mask)
        attn_biases.append(mask.to(dtype))

    return attn_biases

def _reshape_and_cache(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    kv_cache_dtype: str,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
) -> None:
    num_tokens, num_heads, head_size = key.shape
    block_size = key_cache.size(1)
    slot_cpu = slot_mapping.cpu()
    for token_idx in range(num_tokens):
        slot = slot_cpu[token_idx].item()
        block_idx = slot // block_size
        offset = slot % block_size
        key_cache[block_idx, offset:offset+1, :, :] = key[token_idx, :, :].unsqueeze(0)
        value_cache[block_idx, offset:offset+1, :, :] = value[token_idx, :, :].unsqueeze(0)

class _PagedAttention:

    @staticmethod
    def validate_head_size(head_size: int) -> tuple[bool, list[int]]:
        SUPPORT_HS = [32, 64, 80, 96, 112, 128, 192, 256]
        return head_size in SUPPORT_HS, SUPPORT_HS

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        *args,
    ) -> tuple[int, ...]:
        import os
        enable_tx82_n3d = int(os.getenv("ENABLE_N3D", "0"))
        if enable_tx82_n3d:
            return 2, num_blocks, block_size, num_kv_heads, head_size
        else:
            return 2, num_blocks, block_size * num_kv_heads * head_size

    @staticmethod
    def split_kv_cache(
        kv_cache: torch.Tensor,
        num_kv_heads: int,
        head_size: int,
        *args,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_blocks = kv_cache.shape[1]
        # import pdb
        # print(f"split_kv_cache kv_cache {print_n3d_tensor(kv_cache)} type {kv_cache.type()}")
        # pdb.set_trace()
        key_cache = kv_cache[0]
        # key_cache,value_cache = kv_cache.split([1,1], dim=0)
        key_cache = key_cache.view(num_blocks, -1, num_kv_heads, head_size)
        value_cache = kv_cache[1]
        value_cache = value_cache.view(num_blocks, -1, num_kv_heads, head_size)
        return key_cache, value_cache

    @staticmethod
    def write_to_paged_cache(
        key: torch.Tensor,
        value: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        kv_cache_dtype: str,
        k_scale: torch.Tensor,
        v_scale: torch.Tensor,
        *args,
    ) -> None:
        _reshape_and_cache(
           key,
           value,
           key_cache,
           value_cache,
           slot_mapping.flatten(),
           kv_cache_dtype,
           k_scale,
           v_scale,
        )
        
    @dump_output
    @staticmethod
    def forward_decode(
        output: torch.Tensor,
        query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        block_tables: torch.Tensor,
        context_lens: torch.Tensor,
        max_context_len: int,
        kv_cache_dtype: str,
        num_kv_heads: int,
        scale: float,
        alibi_slopes: Optional[torch.Tensor],
        k_scale: torch.Tensor,
        v_scale: torch.Tensor,
        *args,
    ) -> None:
        
        '''
        tp_rank: int = 0
        blocksparse_local_blocks: int = 0
        blocksparse_vert_stride: int = 0
        blocksparse_block_size: int = 64
        blocksparse_head_sliding_step: int = 0
        block_size = value_cache.shape[3]

        ops.paged_attention_v1(
            output,
            query,
            key_cache,
            value_cache,
            num_kv_heads,
            scale,
            block_tables,
            context_lens,
            block_size,
            max_context_len,
            alibi_slopes,
            kv_cache_dtype,
            k_scale,
            v_scale,
            tp_rank,
            blocksparse_local_blocks,
            blocksparse_vert_stride,
            blocksparse_block_size,
            blocksparse_head_sliding_step,
        )
        '''

        num_seqs, num_heads, head_size = query.shape
        block_size = value_cache.shape[1]

        # ---- Multi-batch K/V gathering (per-seq) ----
        # Old code read context_lens[0] / block_tables[0] for every decode
        # token, so seq 1..N silently attended seq 0's K/V.  We now gather
        # K/V per request and call SDPA in a per-seq loop with 3D Q/K/V.
        #
        # N3D SDPA kernel (tx82_n3d.cpp:1952-1980) takes 3D [H, S, D] and
        # internally unsqueezes(0) to 4D [1, H, S, D] where K/V's sdim
        # becomes 2 (satisfies the line-1962 check). For non-causal decode
        # the kernel also asserts query_4d.size(2) == 1, which holds because
        # the decode query for one seq has seq_len=1 in dim 2 of the 4D view.
        # Per-seq loop avoids the F.pad / torch.stack round-trip and the
        # interleave-alignment constraints of a single batched SDPA.

        # .cpu() 不是为了配合 n3d_empty（n3d_empty 接受 shape/dtype/device 三个参数，跟输入数据是不是 CPU 无关），
        # 是为了在用 Python int做切片之前先把分片布局"打平"成标准内存布局，否则取到的索引值是错的
        block_tables_cpu = block_tables.cpu() \
            if block_tables.device.type != "cpu" else block_tables
        seq_lens_list = context_lens.tolist()
        
        if torch.ops.raisa.is_n3d(query):
            # Q: [num_tokens, H, D] NOT_SHARDING -> [H, num_tokens, D]
            # (N3D movedim is a permute view; sdim is irrelevant for NOT_SHARDING)
            q3 = query.movedim(0, 1)  # [H, num_tokens, D]

            for i in range(num_seqs):
                seq_len_i = seq_lens_list[i]
                num_blocks_i = (seq_len_i + block_size - 1) // block_size
                used_blocks_i = block_tables_cpu[i, :num_blocks_i]

                # used_blocks_n3d = torch.ops.raisa.n3d_empty(
                #     used_blocks_i.shape,
                #     dtype=used_blocks_i.dtype,
                #     device=key_cache.device,  # n3d_empty 需要 txda device
                #     shard_layout=2)
                # used_blocks_n3d.copy_(used_blocks_i)
                used_blocks_n3d = used_blocks_i.n3d(shard_layout=2)
                key_blocks = key_cache.index_select(0, used_blocks_n3d)
                value_blocks = value_cache.index_select(0, used_blocks_n3d)
                key_seq = key_blocks.view(-1, num_kv_heads, head_size)
                value_seq = value_blocks.view(-1, num_kv_heads, head_size)

                key_seq = key_seq[:seq_len_i, :, :]
                value_seq = value_seq[:seq_len_i, :, :]

                # [S_i, H, D] (sdim=0 from KV view) -> [H, S_i, D] (sdim=1)
                k3 = key_seq.movedim(0, 1)
                v3 = value_seq.movedim(0, 1)

                # Q for this seq: [H, 1, D] slice of q3
                q_i = q3[:, i:i+1, :]

                # print(f"_PagedAttention forward_decode seq{i} q_i: {print_n3d_tensor(q_i)}")
                # print(f"_PagedAttention forward_decode seq{i} k3: {print_n3d_tensor(k3)}")
                # print(f"_PagedAttention forward_decode seq{i} v3: {print_n3d_tensor(v3)}")
                attn_3d = scaled_dot_product_attention(
                    q_i, k3, v3, is_causal=False, enable_gqa=True)
                # 3D [H, 1, D] -> 3D [1, H, D] for output[i:i+1]
                attn_3d = attn_3d.movedim(1, 0)
                output[i:i + 1].copy_(attn_3d)
            return

        # ---- Multi-batch G3D path: per-seq gather + G3D pad + batched 4D SDPA ----
        # Q:  [num_tokens, H, D]    num_tokens == num_seqs (one decode token each)
        # K/V: per-seq gather → G3D pad to max_S → stack/permute to [B, H, max_S, D]
        # SDPA: 4D batched with [B, 1, 1, max_S] padding mask (-inf on pad).
        # Padding positions get -inf attn_bias → softmax 0 weight → masked out.
        # All ops stay on G3D (regular torch), no N3D sdim/interleave constraints.
        max_seq_len = max(seq_lens_list) if seq_lens_list else 0

        key_padded_list, value_padded_list = [], []
        for i in range(num_seqs):
            seq_len_i = seq_lens_list[i]
            num_blocks_i = (seq_len_i + block_size - 1) // block_size
            used_blocks_i = block_tables[i, :num_blocks_i]

            key_blocks = key_cache[used_blocks_i, :, :, :]
            value_blocks = value_cache[used_blocks_i, :, :, :]
            key_seq = key_blocks.reshape(-1, num_kv_heads, head_size)[:seq_len_i]
            value_seq = value_blocks.reshape(-1, num_kv_heads, head_size)[:seq_len_i]

            pad = max_seq_len - seq_len_i
            if pad > 0:
                key_seq = F.pad(key_seq, (0, 0, 0, 0, 0, pad))
                value_seq = F.pad(value_seq, (0, 0, 0, 0, 0, pad))
            key_padded_list.append(key_seq)
            value_padded_list.append(value_seq)

        # Q: stack per-seq → [B, H, D] → unsqueeze(2) → [B, H, 1, D]
        q_stacked = torch.stack([query[i] for i in range(num_seqs)], dim=0)
        q4 = q_stacked.unsqueeze(2)

        # K/V: stack padded → permute to [B, H, max_S, D]
        key_stacked = torch.stack(key_padded_list, dim=0).permute(
            0, 2, 1, 3).contiguous()
        value_stacked = torch.stack(value_padded_list, dim=0).permute(
            0, 2, 1, 3).contiguous()

        # Padding mask: [B, 1, 1, max_S], -inf at positions >= seq_len_i
        mask = torch.zeros(
            (num_seqs, 1, 1, max_seq_len), dtype=query.dtype, device=query.device)
        for i in range(num_seqs):
            if seq_lens_list[i] < max_seq_len:
                mask[i, 0, 0, seq_lens_list[i]:] = float("-inf")

        attn_4d = _scaled_dot_product_attention(
            q4,
            key_stacked,
            value_stacked,
            attn_mask=mask,
            is_causal=False,
            scale=scale,
            enable_gqa=True,
        )
        # attn_4d: [B, H, 1, D] → squeeze seq dim → [B, H, D]
        output.copy_(attn_4d.squeeze(2))


def _get_paged_attn_impl():
    if _use_ipex:
        raise "ipex is not supported by attention"
    else:
        return _PagedAttention

@dump_output
def raisa_attention_forward(
    layer,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output_shape: torch.Size | None = None,
) -> torch.Tensor:
    """Copy of AttentionLayer.forward but uses torch.empty_like(query)
    for output so N3D format is preserved."""

    if layer.calculate_kv_scales:
        torch.ops.vllm.maybe_calc_kv_scales(
            query, key, value, _encode_layer_name(layer.layer_name)
        )
    output_dtype = query.dtype
    if layer.query_quant is not None:
        assert layer.kv_cache_dtype in {"fp8", "fp8_e4m3", "nvfp4"}
        if layer.impl.supports_quant_query_input:
            query, _ = layer.query_quant(query, layer._q_scale)

    if output_shape is None:
        num_tokens = query.shape[0]
        output_shape = torch.Size((num_tokens, layer.num_heads * layer.head_size_v))
    # Use empty_like(query) to inherit N3D format
    hidden_size = output_shape[-1]

    query = query.view(-1, layer.num_heads, layer.head_size)
    if key is not None:
        key = key.view(-1, layer.num_kv_heads, layer.head_size)
    if value is not None:
        value = value.view(-1, layer.num_kv_heads, layer.head_size_v)
    output = torch.empty_like(query)
    kv_cache_dummy_dep = None
    if layer.use_direct_call:
        if (
            not layer.attn_backend.forward_includes_kv_cache_update
            and layer.kv_sharing_target_layer_name is None
            and key is not None
            and value is not None
        ):
            kv_cache_dummy_dep = unified_kv_cache_update(
                key, value, layer.layer_name
            )
        unified_attention_with_output(
            query,
            key,
            value,
            output,
            layer.layer_name,
            kv_cache_dummy_dep=kv_cache_dummy_dep,
        )
    else:
        encoded = _encode_layer_name(layer.layer_name)
        if (
            not layer.attn_backend.forward_includes_kv_cache_update
            and layer.kv_sharing_target_layer_name is None
            and key is not None
            and value is not None
        ):
            kv_cache_dummy_dep = torch.ops.vllm.unified_kv_cache_update(
                key, value, encoded
            )
        torch.ops.vllm.unified_attention_with_output(
            query,
            key,
            value,
            output,
            encoded,
            kv_cache_dummy_dep=kv_cache_dummy_dep,
        )
    return output.view(-1, hidden_size)


# TODO: just a fake implement, in order to enable graph capture
@torch.library.custom_op("raisa::paged_attention", mutates_args=(["output"]))
def _paged_attention(
    output: torch.Tensor, # [num_tokens_padded, q_head, head_dim]
    query: torch.Tensor, # [num_tokens_padded, q_head, head_dim]
    key: torch.Tensor, # [num_tokens_padded, kv_head, head_dim]
    value: torch.Tensor, # [num_tokens_padded, kv_head, head_dim]
    kcache: torch.Tensor, # [max_num_blocks, block_size, kv_head, head_dim]
    vcache: torch.Tensor, # [max_num_blocks, block_size, kv_head, head_dim]
    block_table: torch.Tensor, # [num_reqs_padded, max_num_blocks_per_req], device tensor
    slot_mapping: torch.Tensor, # [num_tokens_padded], device tensor
    query_start_loc: torch.Tensor, # [num_tokens_padded + 1], cpu tensor
    seq_lens: torch.Tensor, # [num_reqs_padded], cpu tensor
) -> None: # shape same with query
    pass

@_paged_attention.register_fake
def _paged_attention_fake(
    output: torch.Tensor, # [num_tokens_padded, q_head, head_dim]
    query: torch.Tensor, # [num_tokens_padded, q_head, head_dim]
    key: torch.Tensor, # [num_tokens_padded, kv_head, head_dim]
    value: torch.Tensor, # [num_tokens_padded, kv_head, head_dim]
    kcache: torch.Tensor, # [max_num_blocks, block_size, kv_head, head_dim]
    vcache: torch.Tensor, # [max_num_blocks, block_size, kv_head, head_dim]
    block_table: torch.Tensor, # [num_reqs_padded, max_num_blocks_per_req], device tensor
    slot_mapping: torch.Tensor, # [num_tokens_padded], device tensor
    query_start_loc: torch.Tensor, # [num_tokens_padded + 1], cpu tensor
    seq_lens: torch.Tensor, # [num_reqs_padded], cpu tensor
) -> None: # shape same with query
    pass
