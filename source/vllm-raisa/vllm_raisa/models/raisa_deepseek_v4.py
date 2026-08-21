# Copyright (c) 2026 TsingMicro Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# This project includes works from the vLLM project.
# vLLM
# Copyright 2023 The vLLM team.
# Copyright 2025 The vLLM team.
# Copyright contributors to the vLLM project
# This product is published at
# https://github.com/vllm-project/vllm
from cgitb import enable
import typing
from collections.abc import Callable, Iterable
from itertools import islice

import regex as re
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.logger import init_logger
from vllm.distributed import (
    get_ep_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.activation import SiluAndMul, SiluAndMulWithClamp
from vllm.model_executor.layers.deepseek_v4_attention import (
    DeepseekV4Indexer,
    DeepseekV4MLAModules,
    DeepseekV4MultiHeadLatentAttentionWrapper,
)
from vllm.model_executor.layers.fused_moe import FusedMoE, GateLinear
from vllm.model_executor.layers.fused_moe.layer import UnquantizedFusedMoEMethod
from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
    fused_topk_bias,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import (
    QuantizationConfig,
    QuantizationMethods,
)
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    is_layer_skipped,
)
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)

from vllm.model_executor.models.deepseek_v4 import (DeepseekV4Attention,
                                                    DeepseekV4MoE,
                                                    DeepseekV4MLP,
                                                    DeepseekV4DecoderLayer,
                                                    DeepseekV4Model,
                                                    DeepseekV4ForCausalLM,
                                                    hc_head,
                                                    _make_deepseek_v4_weights_mapper)

from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.utils import set_weight_attrs
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    extract_layer_index,
    make_layers,
    maybe_prefix,
)

from vllm_raisa.layers.n3d_load_weight import weight_to_n3d
from vllm_raisa.dumper import print_n3d_tensor,dump_tensor_data


_DEEPSEEK_V4_EXPERT_DTYPES = ("fp4", "fp8")

logger = init_logger(__name__)

import os
enable_n3d = int(os.getenv("ENABLE_N3D", "0"))

class RaisaDeepseekV4Attention(DeepseekV4Attention):
    pass
    #def __init__(
    #    self,
    #    vllm_config: VllmConfig,
    #    prefix: str,
    #    topk_indices_buffer: torch.Tensor | None = None,
    #    aux_stream_list: list[torch.cuda.Stream] | None = None,
    #):
        #nn.Module.__init__(self)
        #self.wqa = ReplicatedLinear(
        #    self.hidden_size,
        #    self.q_lora_rank,
        #    bias=False,
        #    quant_config=quant_config,
        #    prefix=f"{prefix}.wq_a",
        #    disable_tp=True,  # fused ReplicatedLinear
        #)
        #self.wkv = ReplicatedLinear(
        #    self.hidden_size,
        #    self.head_dim,
        #    bias=False,
        #    quant_config=quant_config,
        #    prefix=f"{prefix}.wkv",
        #    disable_tp=True,  # fused ReplicatedLinear
        #)
        #self.wq_b = ColumnParallelLinear(
        #    self.q_lora_rank,
        #    self.n_heads * self.head_dim,
        #    bias=False,
        #    quant_config=quant_config,
        #    return_bias=False,
        #    prefix=f"{prefix}.wq_b",
        #)





class RaisaDeepseekV4MoE(DeepseekV4MoE):
    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
    ):
        #super().__init__()
        nn.Module.__init__(self)

        self.tp_size = get_tensor_model_parallel_world_size()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.prefix = prefix
        self.use_mega_moe = (
            vllm_config.kernel_config.moe_backend == "deep_gemm_mega_moe"
        )
        assert self.use_mega_moe is False #Not support mega_moe now
        if self.use_mega_moe and not vllm_config.parallel_config.enable_expert_parallel:
            raise NotImplementedError(
                "DeepSeek V4 MegaMoE currently requires expert parallel. "
                "Enable it with --enable-expert-parallel, or pick a different "
                "moe backend."
            )

        self.routed_scaling_factor = getattr(config, "routed_scaling_factor", 1.0)
        self.hidden_size = config.hidden_size

        self.n_routed_experts = config.n_routed_experts
        self.n_activated_experts = config.num_experts_per_tok
        self.moe_intermediate_size = config.moe_intermediate_size
        self.swiglu_limit = config.swiglu_limit
        self.renormalize = config.norm_topk_prob
        self.scoring_func = getattr(config, "scoring_func", "sqrtsoftplus")
        if self.use_mega_moe and self.scoring_func != "sqrtsoftplus":
            raise NotImplementedError(
                "DeepSeek V4 MegaMoE currently supports sqrtsoftplus routing only."
            )
        if self.use_mega_moe and getattr(config, "expert_dtype", "fp4") != "fp4":
            raise NotImplementedError(
                "DeepSeek V4 MegaMoE only supports fp4 experts; got expert_dtype="
                f"{config.expert_dtype!r}. Drop --kernel-config moe_backend="
                "deep_gemm_mega_moe for this checkpoint."
            )

        self.gate = GateLinear(
            config.hidden_size,
            config.n_routed_experts,
            out_dtype=torch.float32,
            bias=False,
            prefix=f"{prefix}.gate",
        )
        self.gate.e_score_correction_bias = None
        self.gate.tid2eid = None
        is_hash_moe = extract_layer_index(prefix) < config.num_hash_layers
        #self.hash_indices_dtype = torch.int64 if self.use_mega_moe else torch.int32
        self.hash_indices_dtype = torch.int64

        if is_hash_moe:
            # hash MoE doesn't use e_score_correction_bias
            # Use randint instead of empty to avoid garbage values causing
            # invalid memory access in dummy mode (--load-format="dummy")
            #self.gate.tid2eid = nn.Parameter(
            #    torch.randint(
            #        0,
            #        config.n_routed_experts,
            #        (config.vocab_size, config.num_experts_per_tok),
            #        dtype=self.hash_indices_dtype,
            #    ),
            #    requires_grad=False,
            #)
            self.gate.tid2eid = nn.Parameter(
                torch.ops.raisa.n3d_empty(
                    (config.vocab_size, config.num_experts_per_tok),
                    shard_layout=2, #NOT_SHARDING
                    dtype=self.hash_indices_dtype,
                ),
                requires_grad=False,
            )
        elif getattr(config, "topk_method", None) == "noaux_tc":
            #self.gate.e_score_correction_bias = nn.Parameter(
            #    torch.empty(config.n_routed_experts, dtype=torch.float32),
            #    requires_grad=False,
            #)
            self.gate.e_score_correction_bias = nn.Parameter(
                torch.ops.raisa.n3d_empty(config.n_routed_experts,
                                          shard_layout=2, #NOT_SHARDING
                                          dtype=torch.float32),
                requires_grad=False,
            )

        if config.n_shared_experts is None:
            self.shared_experts = None
        else:
            intermediate_size = config.moe_intermediate_size * config.n_shared_experts

            self.shared_experts = DeepseekV4MLP(
                hidden_size=config.hidden_size,
                intermediate_size=intermediate_size,
                hidden_act=config.hidden_act,
                swiglu_limit=self.swiglu_limit,
                quant_config=quant_config,
                reduce_results=self.use_mega_moe,
                prefix=f"{prefix}.shared_experts",
            )

        if self.use_mega_moe:
            self._init_mega_moe_experts(vllm_config, config, prefix)
        else:
            self._init_fused_moe_experts(config, quant_config, prefix)


class RaisaDeepseekV4DecoderLayer(DeepseekV4DecoderLayer):
    def __init__(
        self,
        vllm_config,
        prefix,
        topk_indices_buffer: torch.Tensor | None = None,
        aux_stream_list: list[torch.cuda.Stream] | None = None,
    ):
        #super().__init__()
        nn.Module.__init__(self)

        # Lazy import to avoid top-level tilelang dependency.
        # Registers both torch.ops.vllm.mhc_pre and mhc_post
        #import vllm.model_executor.layers.mhc  # noqa: F401

        config = vllm_config.model_config.hf_config
        self.hidden_size = config.hidden_size

        self.rms_norm_eps = config.rms_norm_eps
        self.attn = RaisaDeepseekV4Attention(
            vllm_config,
            prefix=f"{prefix}.attn",
            topk_indices_buffer=topk_indices_buffer,
            aux_stream_list=aux_stream_list,
        )
        self.ffn = RaisaDeepseekV4MoE(vllm_config, prefix=f"{prefix}.ffn")

        self.attn_norm = RMSNorm(self.hidden_size, self.rms_norm_eps)
        self.ffn_norm = RMSNorm(self.hidden_size, self.rms_norm_eps)
        self.hc_mult = config.hc_mult
        self.hc_sinkhorn_iters = config.hc_sinkhorn_iters
        self.hc_eps = config.hc_eps
        self.hc_post_alpha = 2.0
        mix_hc = (2 + self.hc_mult) * self.hc_mult
        hc_dim = self.hc_mult * self.hidden_size

        enable_tx82_n3d = int(os.getenv("ENABLE_N3D", "0"))
        n3d_num_tiles = 32
        if enable_tx82_n3d:
            n3d_num_tiles = torch.ops.raisa.n3d_num_tiles()

        self.hc_attn_fn = nn.Parameter(
            torch.ops.raisa.n3d_empty(
                (mix_hc, hc_dim),
                shard_layout=0,
                sdim=1,
                interleave_block_size=self.hidden_size//n3d_num_tiles,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_ffn_fn = nn.Parameter(
            torch.ops.raisa.n3d_empty(
                (mix_hc, hc_dim),
                shard_layout=0,
                sdim=1,
                interleave_block_size=self.hidden_size//n3d_num_tiles,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_attn_base = nn.Parameter(
            torch.ops.raisa.n3d_empty(
                (mix_hc,),
                shard_layout=2,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_ffn_base = nn.Parameter(
            torch.ops.raisa.n3d_empty(
                (mix_hc,),
                shard_layout=2,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_attn_scale = nn.Parameter(
            torch.ops.raisa.n3d_empty(
                (3,),
                shard_layout=2,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_ffn_scale = nn.Parameter(
            torch.ops.raisa.n3d_empty(
                (3,),
                shard_layout=2,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )

    def hc_pre(
        self,
        residual: torch.Tensor,
        fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
    ):
        """
        Forward pass for mHC pre block.

        Args:
            residual: shape (..., hc_mult, hidden_size), dtype torch.bfloat16
            fn: shape (hc_mult3, hc_mult * hidden_size), dtype torch.float32
            hc_scale: shape (3,), dtype torch.float32
            hc_base: shape (hc_mult3,), dtype torch.float32

        Returns:
            y: shape (..., hidden_size), dtype torch.bfloat16
            post: shape (..., hc_mult), dtype torch.float32
            comb: shape (..., hc_mult, hc_mult), dtype torch.float32
        """

        # Validate shapes
        assert residual.dtype == torch.bfloat16
        assert fn.dtype == torch.float32
        assert hc_scale.dtype == torch.float32
        assert hc_base.dtype == torch.float32

        hc_mult = residual.shape[-2]
        hidden_size = residual.shape[-1]
        hc_mult2 = hc_mult * hc_mult
        hc_mult3 = hc_mult * 2 + hc_mult2

        hc_hidden_size = hc_mult * hidden_size
        assert fn.shape[0] == hc_mult3
        assert fn.shape[1] == hc_hidden_size
        assert hc_scale.shape == (3,)
        assert hc_base.shape == (hc_mult3,)
        assert residual.dim() == 3

        shape, dtype = residual.size(), residual.dtype
        residual = residual.flatten(1).float()
        
        residual_norm = F.rms_norm(residual,
                                   normalized_shape=(residual.shape[-1],),
                                   eps=self.rms_norm_eps)
        
        mixes = F.linear(residual_norm, fn)

        pre, post, comb = torch.ops.raisa.n3d_hc_split_sinkhorn(
            mixes.unsqueeze(0), 
            hc_scale, hc_base, hc_mult, self.hc_sinkhorn_iters, self.hc_eps)
        pre = pre.squeeze(0)
        post = post.squeeze(0)
        comb = comb.squeeze(0)

        y = torch.sum(pre.unsqueeze(-1) * residual.view(shape), 
                      dim=1).to(dtype)
        # print(f"hc_pre y {print_n3d_tensor(y)}")
        # dump_tensor_data("hc_pre_x.txt", y)
        # dump_tensor_data("hc_pre_post.txt", post)
        # dump_tensor_data("hc_pre_comb.txt", comb)
        return y, post, comb


    def hc_post(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ):
        out = post.unsqueeze(-1) * x.unsqueeze(-2) + torch.sum(comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2)
        return out.type_as(x)

class RaisaDeepseekV4Model(DeepseekV4Model):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        #super().__init__()
        nn.Module.__init__(self)

        self.vllm_config = vllm_config
        self.compilation_config = vllm_config.compilation_config
        self.do_not_compile = True

        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.use_mega_moe = (
            vllm_config.kernel_config.moe_backend == "deep_gemm_mega_moe"
        )
        assert self.use_mega_moe == False
        if self.use_mega_moe and not vllm_config.parallel_config.enable_expert_parallel:
            raise NotImplementedError(
                "DeepSeek V4 MegaMoE currently requires expert parallel. "
                "Enable it with --enable-expert-parallel, or pick a different "
                "moe backend."
            )
        self.vocab_size = config.vocab_size
        self.hc_eps = config.hc_eps
        self.hc_mult = config.hc_mult
        self.hc_dim = self.hc_mult * config.hidden_size
        self.rms_norm_eps = config.rms_norm_eps

        # Three aux streams: one per non-default input GEMM in
        # DeepseekV4MultiHeadLatentAttentionWrapper.attn_gemm_parallel_execute
        # (compressor kv_score, indexer.weights_proj, indexer.compressor
        # kv_score). fused_wqa_wkv stays on the default stream.
        #aux_stream_list = [torch.cuda.Stream() for _ in range(3)]

        self.device = current_platform.device_type
        # Reserved topk indices buffer for all Indexer layers to reuse.
        self.topk_indices_buffer = torch.ops.raisa.n3d_empty(
            (vllm_config.scheduler_config.max_num_batched_tokens, config.index_topk),
            shard_layout = 2,#NOT_SHJARDING justnow
            dtype=torch.int32,
            device=self.device,
        )

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=f"{prefix}.embed_tokens",
        )

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: RaisaDeepseekV4DecoderLayer(
                vllm_config,
                prefix=prefix,
                topk_indices_buffer=self.topk_indices_buffer,
                #aux_stream_list=aux_stream_list,
            ),
            prefix=f"{prefix}.layers",
        )

        self.norm = RMSNorm(config.hidden_size, self.rms_norm_eps)

        enable_tx82_n3d = int(os.getenv("ENABLE_N3D", "0"))
        n3d_num_tiles = 32
        if enable_tx82_n3d:
            n3d_num_tiles = torch.ops.raisa.n3d_num_tiles()

        self.hc_head_fn = nn.Parameter(
            torch.ops.raisa.n3d_empty(
                (self.hc_mult, self.hc_dim),
                shard_layout=0,
                sdim=1, #hc_dim
                interleave_block_size=self.hc_dim // n3d_num_tiles,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_head_base = nn.Parameter(
            torch.ops.raisa.n3d_empty(
                (self.hc_mult,),
                shard_layout=2,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_head_scale = nn.Parameter(
            torch.ops.raisa.n3d_empty((1,), shard_layout=2, dtype=torch.float32),
            requires_grad=False,
        )

        ## Pre-hc_head residual stream buffer for the MTP draft. Stable
        ## address (outside the cudagraph pool) so the copy_ in forward()
        ## refreshes it correctly across captured shapes.
        #self._mtp_hidden_buffer = torch.empty(
        #    vllm_config.scheduler_config.max_num_batched_tokens,
        #    self.hc_dim,
        #    dtype=vllm_config.model_config.dtype,
        #    device=self.device,
        #)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:

        hidden_states = self.embed_input_ids(input_ids)
        hidden_states = hidden_states.unsqueeze(-2).repeat(
            1, self.hc_mult, 1)

        for layer in islice(self.layers, self.start_layer, self.end_layer):
            hidden_states = layer(
                hidden_states,
                positions,
                input_ids,
            )

        ## Stash pre-hc_head residual for the MTP draft (captured copy_).
        #num_tokens = hidden_states.shape[0]
        #self._mtp_hidden_buffer[:num_tokens].copy_(hidden_states.flatten(1))

        hidden_states = hc_head(
            hidden_states,
            self.hc_head_fn,
            self.hc_head_scale,
            self.hc_head_base,
            self.rms_norm_eps,
            self.hc_eps,
        )
        hidden_states = self.norm(hidden_states)
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("gate_up_proj", "w1", 0),
            ("gate_up_proj", "w3", 1),
            ("attn.fused_wqa_wkv", "attn.wq_a", 0),
            ("attn.fused_wqa_wkv", "attn.wkv", 1),
            ("compressor.fused_wkv_wgate", "compressor.wkv", 0),
            ("compressor.fused_wkv_wgate", "compressor.wgate", 1),
        ]
        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()

        # TP for attention
        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()
        n_head = self.config.num_attention_heads
        n_local_head = n_head // tp_size
        head_rank_start = n_local_head * tp_rank
        head_rank_end = n_local_head * (tp_rank + 1)

        # Pre-compute expert mapping ONCE.
        expert_mapping = self.get_expert_mapping()

        for name, loaded_weight in weights:
            if "layers.0" not in name and "embed" not in name and name != "norm.weight":
                continue #one layer now
            if ".experts." not in name:
                logger.warning("Loading weight: %s", name)
            for param_name, weight_name, shard_id in stacked_params_mapping:
                # Skip non-stacked layers and experts (experts handled below).
                if ".experts." in name:
                    continue
                if weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)

                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                loaded_params.add(name)
                break
            else:
                if ".experts." in name:
                    for mapping in expert_mapping:
                        param_name, weight_name, expert_id, shard_id = mapping
                        if weight_name not in name:
                            continue
                        name_mapped = name.replace(weight_name, param_name)
                        param = params_dict[name_mapped]
                        # We should ask the weight loader to return success or not
                        # here since otherwise we may skip experts with other
                        # available replicas.
                        weight_loader = typing.cast(
                            Callable[..., bool], param.weight_loader
                        )
                        success = weight_loader(
                            param,
                            loaded_weight,
                            name_mapped,
                            shard_id=shard_id,
                            expert_id=expert_id,
                            return_success=True,
                        )
                        if success:
                            name = name_mapped
                            break
                    loaded_params.add(name_mapped)
                    continue
                elif "attn_sink" in name:
                    narrow_weight = loaded_weight[head_rank_start:head_rank_end]
                    n = narrow_weight.shape[0]
                    params_dict[name][:n].copy_(narrow_weight)
                    loaded_params.add(name)
                    continue
                else:
                    param = params_dict[name]
                    if enable_n3d:
                        weight_to_n3d(name, param)
                        
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)
                    loaded_params.add(name)
                    continue

        return loaded_params


def hc_head(
    hidden_states: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_norm_eps: float,
    hc_eps: float,
) -> torch.Tensor:
    hc_mult, hidden_size = hidden_states.shape[-2:]
    outer_shape = hidden_states.shape[:-2]
    hs_flat = hidden_states.view(-1, hc_mult, hidden_size)
    num_tokens = hs_flat.shape[0]
    out = torch.empty(
        num_tokens, hidden_size, dtype=torch.bfloat16, device=hidden_states.device
    )
    shape, dtype = hs_flat.size(), hs_flat.dtype
    hs_flat = hs_flat.flatten(2).float() #[bs, 4, 4096] => [bs, 16384]
    hs_flat = F.rms_norm(hs_flat,
                         normalized_shape=(hs_flat.shape[-1],),
                         eps=rms_norm_eps)
    mixes = F.linear(hs_flat, hc_fn) #[bs, 16384]@[4, 16384]=>[bs, 4]
    pre = torch.sigmoid(mixes * hc_scale + hc_base) + hc_eps
    out = torch.sum(pre.unsqueeze(-1) * hs_flat.view(shape), dim=2).to(dtype)

    return out.view(*outer_shape, hidden_size)


class RaisaDeepseekV4ForCausalLM(DeepseekV4ForCausalLM):
    model_cls = RaisaDeepseekV4Model

    # Default mapper assumes the original FP4-expert checkpoint layout.
    # Overridden per-instance in __init__ when expert_dtype != "fp4".
    hf_to_vllm_mapper = _make_deepseek_v4_weights_mapper("fp4")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        #super().__init__()
        nn.Module.__init__(self)

        config = vllm_config.model_config.hf_config
        self.config = config
        expert_dtype = getattr(config, "expert_dtype", "fp4")
        if expert_dtype != "fp4":
            self.hf_to_vllm_mapper = _make_deepseek_v4_weights_mapper(expert_dtype)

        self.model = self.model_cls(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(config.vocab_size)

