# Copyright (c) 2026 TsingMicro Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# This file is a part of the vllm-raisa project.
#
# This project includes works from the vLLM project.
# vLLM
# Copyright 2023 The vLLM team.
# Copyright 2025 The vLLM team.
# Copyright contributors to the vLLM project
# This product is published at
# https://github.com/vllm-project/vllm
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
#

"""
Raisa MXFP4 MoE backend implementation.

Weights stay in packed MXFP4 (uint8) format. Activations are quantized to FP8
on the fly via ``torch.ops.raisa.act_quant``, and GEMMs are executed via
``torch.ops.raisa.fp4_gemm`` (fp8 activation × fp4 weight).

Architecture::

    Mxfp4Config.get_quant_method()  (patched by raisa_mxfp4_hook.py)
        └─► RaisaMxfp4MoEMethod
              ├─ create_weights()                — uint8 packed FP4 + E8M0 scales
              ├─ process_weights_after_loading() — build kernel, NO dequant
              └─ apply()                         — RaisaMxfp4MoEExperts
                    per expert e (only tokens masked by topk_ids == e):
                      ├─ act_quant(bf16 → fp8)
                      ├─ fp4_gemm(fp8 × fp4) → gate+up
                      ├─ SiLU·gate × up (bf16)
                      ├─ act_quant(bf16 → fp8)
                      ├─ fp4_gemm(fp8 × fp4) → down
                      └─ write to output[gather_positions]
                    TopKWeightAndReduceContiguous handles weight+reduce
"""

from typing import Optional

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.config import get_current_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import FusedMoE, FusedMoEConfig
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.all2all_utils import (
    maybe_make_prepare_finalize,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceContiguous,
)
from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
    QuantKey,
    kFp8Dynamic128Sym,
    kMxfp4Static,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.platforms import current_platform

logger = init_logger(__name__)


# ============================================================================
# RaisaMxfp4MoEMethod
# ============================================================================


class RaisaMxfp4MoEMethod(FusedMoEMethodBase):
    """Custom MXFP4 MoE quantization method for Raisa hardware.

    * Weights are stored in packed MXFP4 (uint8) format with per-32-block
      E8M0 scales — identically to upstream ``Mxfp4MoEMethod`` so checkpoint
      loading works without modification.
    * After loading, a ``FusedMoEKernel`` is built with
      :class:`RaisaMxfp4MoEExperts` which calls ``torch.ops.raisa.act_quant``
      and ``torch.ops.raisa.fp4_gemm`` on every forward.
    """

    def __init__(self, moe: FusedMoEConfig):
        super().__init__(moe)
        self.weight_dtype = "mxfp4"
        self.num_experts: int = 0
        self.intermediate_size: int = 0
        self.hidden_size: int = 0
        self.max_capture_size = (
            get_current_vllm_config().compilation_config.max_cudagraph_capture_size
        )

    # -- Shape rounding ----------------------------------------------------

    def maybe_roundup_sizes(
        self,
        hidden_size: int,
        intermediate_size_per_partition: int,
        act_dtype: torch.dtype,
        moe_parallel_config: FusedMoEParallelConfig,
    ) -> tuple[int, int]:
        hidden_size, intermediate_size_per_partition = super().maybe_roundup_sizes(
            hidden_size, intermediate_size_per_partition,
            act_dtype, moe_parallel_config,
        )
        from vllm.utils.math_utils import round_up

        # Hardware tile constraints: M=64 K=128 N=64
        #   Gemm1: [M, K] @ [N, K]ᵀ  → K = hidden_size,          N = 2 * intermediate
        #   Gemm2: [M, N//2] @ [K, N//2]ᵀ → K = hidden_size,    N//2 = intermediate
        # So: hidden_size % 128 == 0, intermediate_size_per_partition % 64 == 0
        hidden_size = round_up(hidden_size, 128)
        intermediate_size_per_partition = round_up(intermediate_size_per_partition, 64)
        return hidden_size, intermediate_size_per_partition

    # -- Weight creation (standard MXFP4 packed layout) --------------------

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        self.num_experts = num_experts
        self.intermediate_size = intermediate_size_per_partition
        self.hidden_size = hidden_size

        weight_dtype = torch.int8
        scale_dtype = torch.float8_e8m0fnu
        mxfp4_block = 32  # 32 elements per E8M0 scale

        layer.params_dtype = params_dtype
        layer.num_experts = num_experts

        # ── gate_up_proj (w13): (E, 2*N, K//2) packed FP4 ──────────────
        n3d_num_tiles = torch.ops.raisa.n3d_num_tiles()
        w13_interleave_block_size = 2 * intermediate_size_per_partition // n3d_num_tiles
        w13_weight = torch.nn.Parameter(
            torch.ops.raisa.n3d_empty(
                (num_experts, 2 * intermediate_size_per_partition, hidden_size // 2),
                shard_layout=0,
                sdim=1,
                interleave_block_size=w13_interleave_block_size,
                dtype=weight_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)

        w13_weight_scale = torch.nn.Parameter(
            torch.ops.raisa.n3d_empty(
                (num_experts, 2 * intermediate_size_per_partition,
                 hidden_size // mxfp4_block),
                shard_layout=0,
                sdim=1,
                interleave_block_size=w13_interleave_block_size,
                dtype=scale_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_scale", w13_weight_scale)
        set_weight_attrs(w13_weight_scale, extra_weight_attrs)
        w13_weight_scale.quant_method = "block"

        # ── down_proj (w2): (E, K, N//2) packed FP4 ─────────────────────
        w2_interleave_block_size = hidden_size // n3d_num_tiles
        w2_weight = torch.nn.Parameter(
            torch.ops.raisa.n3d_empty(
                (num_experts, hidden_size, intermediate_size_per_partition // 2),
                shard_layout=0,
                sdim=1,
                interleave_block_size=w2_interleave_block_size,
                dtype=weight_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        w2_weight_scale = torch.nn.Parameter(
            torch.ops.raisa.n3d_empty(
                (num_experts, hidden_size, intermediate_size_per_partition // mxfp4_block),
                shard_layout=0,
                sdim=1,
                interleave_block_size=w2_interleave_block_size,
                dtype=scale_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight_scale", w2_weight_scale)
        set_weight_attrs(w2_weight_scale, extra_weight_attrs)
        w2_weight_scale.quant_method = "block"

        # ── optional biases ──────────────────────────────────────────────
        if self.moe.has_bias:
            w13_bias = torch.nn.Parameter(
                torch.ops.raisa.n3d_empty(
                    (num_experts, 2 * intermediate_size_per_partition),
                    shard_layout=0,
                    sdim=1,
                    interleave_block_size=w13_interleave_block_size,
                    dtype=torch.bfloat16,
                ),
                requires_grad=False,
            )
            layer.register_parameter("w13_bias", w13_bias)
            set_weight_attrs(w13_bias, extra_weight_attrs)

            w2_bias = torch.nn.Parameter(
                torch.ops.raisa.n3d_empty(
                    (num_experts, hidden_size),
                    shard_layout=0,
                    sdim=1,
                    interleave_block_size=w2_interleave_block_size,
                    dtype=torch.bfloat16,
                ),
                requires_grad=False,
            )
            layer.register_parameter("w2_bias", w2_bias)
            set_weight_attrs(w2_bias, extra_weight_attrs)

    # -- Post-loading: build kernel (no dequant — weights stay packed) -----

    def process_weights_after_loading(self, layer: FusedMoE):
        """Build the Raisa MoE kernel.  Weights remain in packed FP4 format."""
        logger.info_once(
            "RaisaMxfp4MoEMethod: Building MXFP4 MoE kernel for layer %s "
            "(w13: %s, w2: %s)",
            layer.layer_name,
            tuple(layer.w13_weight.shape),
            tuple(layer.w2_weight.shape),
        )

        self.moe_quant_config = self.get_fused_moe_quant_config(layer)

        routing_tables = layer._maybe_init_expert_routing_tables()

        prepare_finalize = maybe_make_prepare_finalize(
            moe=self.moe,
            quant_config=self.moe_quant_config,
            routing_tables=routing_tables,
            allow_new_interface=True,
        )
        assert prepare_finalize is not None

        experts = self.make_experts()
        self.moe_kernel = mk.FusedMoEKernel(
            prepare_finalize,
            experts,
            shared_experts=layer.shared_experts,
            inplace=False,
        )

    def make_experts(self) -> "RaisaMxfp4MoEExperts":
        """Create the experts kernel instance.

        Override to supply a custom ``FusedMoEExpertsModular`` subclass.
        """
        return RaisaMxfp4MoEExperts(
            moe_config=self.moe,
            quant_config=self.moe_quant_config,
        )

    # -- Quant config (W4A8: mxfp4 weights + fp8 activations) -------------

    def get_fused_moe_quant_config(
        self, layer: torch.nn.Module
    ) -> FusedMoEQuantConfig | None:
        w1_bias = getattr(layer, "w13_bias", None)
        w2_bias = getattr(layer, "w2_bias", None)
        swiglu_limit = getattr(layer, "swiglu_limit", None)

        from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantDesc

        # Use make() so we can pass gemm1_clamp_limit — not available on
        # the convenience constructors.
        return FusedMoEQuantConfig.make(
            quant_dtype="mxfp8",
            weight_dtype="mxfp4",
            w1_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            w1_bias=w1_bias,
            w2_bias=w2_bias,
            gemm1_clamp_limit=swiglu_limit,
        )

    # -- Forward -----------------------------------------------------------

    def apply(
        self,
        layer: FusedMoE,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        assert not self.is_monolithic
        assert self.moe_kernel is not None
        return self.moe_kernel.apply(
            hidden_states=x,
            w1=layer.w13_weight,
            w2=layer.w2_weight,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=layer.activation,
            global_num_experts=layer.global_num_experts,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            expert_map=layer.expert_map,
            shared_experts_input=shared_experts_input,
        )

    def apply_monolithic(
        self,
        layer: FusedMoE,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert self.is_monolithic
        assert self.moe_kernel is not None
        return self.moe_kernel.apply_monolithic(
            hidden_states=x,
            w1=layer.w13_weight,
            w2=layer.w2_weight,
            router_logits=router_logits,
            activation=layer.activation,
            global_num_experts=layer.global_num_experts,
            expert_map=layer.expert_map,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
        )


# ============================================================================
# RaisaMxfp4MoEExperts
# ============================================================================


class RaisaMxfp4MoEExperts(mk.FusedMoEExpertsModular):
    """MXFP4 MoE experts kernel for Raisa hardware.

    Weights stay in packed MXFP4 (uint8). Per expert ``e``, only the tokens
    that actually route to ``e`` are processed:

    1. ``mask = (topk_ids == e)`` → find tokens hitting this expert
    2. ``act_quant`` → fp8 (on sliced tokens)
    3. ``fp4_gemm`` → bf16 gate+up
    4. SiLU(gate) × up → bf16 (gated activation)
    5. ``act_quant`` → fp8
    6. ``fp4_gemm`` → bf16 down_proj
    7. write directly into ``output`` at gather positions

    ``TopKWeightAndReduceContiguous`` (called by ``finalize``) then reshapes
    ``(M*topk, K)`` → ``(M, topk, K)``, applies topk weights, and sum-reduces
    to ``(M, K)`` — all vectorized.
    """

    # -- Supported configs --------------------------------------------------

    @staticmethod
    def _supports_current_device() -> bool:
        return (
            current_platform.is_out_of_tree()
            and current_platform.device_name == "raisa"
        )

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        # MXFP4 static weights with FP8 dynamic-sym per-128 activations.
        return weight_key == kMxfp4Static and activation_key == kFp8Dynamic128Sym

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation in (MoEActivation.SILU, MoEActivation.SWIGLU)

    @staticmethod
    def _supports_parallel_config(
        moe_parallel_config: FusedMoEParallelConfig,
    ) -> bool:
        return not moe_parallel_config.use_ep

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_batch_invariance() -> bool:
        return False

    def supports_expert_map(self) -> bool:
        return True

    @property
    def expects_unquantized_inputs(self) -> bool:
        # We quantize activations ourselves via act_quant.
        return True

    # -- Constructor --------------------------------------------------------

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        max_num_tokens: int | None = None,
        num_dispatchers: int = 1,
    ):
        super().__init__(moe_config=moe_config, quant_config=quant_config)
        # Per-token-per-128-group FP8 dynamic quantization.
        # On Raisa, QuantFP8 dispatches to RaisaQuantFP8 via register_oot.
        self.act_quant = QuantFP8(
            static=False,
            group_shape=GroupShape(1, 128),
        )
        # SwiGLU clamp limit (e.g. 7.0 for DeepSeek V4).
        self.swiglu_limit = quant_config.gemm1_clamp_limit

    # -- Workspace ----------------------------------------------------------

    def workspace_shapes(
        self,
        M: int, N: int, K: int, topk: int,
        global_num_experts: int, local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        act_n = self.adjust_N_for_activation(N, activation)
        # gemm1 workspace: (M, N)  — holds per-expert gemm1 output
        # act workspace:   (M, act_n) — holds gated activation for one expert
        # fused_out:   (M * topk, K) — gathered for TopKWeightAndReduceContiguous
        return (M, N), (M, act_n), (M * topk, K)

    def workspace_dtype(self, act_dtype: torch.dtype) -> torch.dtype:
        return torch.bfloat16

    # -- Weight application -------------------------------------------------

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceContiguous()

    # -- Raisa-native kernel calls (override if signatures differ) ----------

    @staticmethod
    def _fp4_gemm(
        a_fp8: torch.Tensor,
        a_scale: torch.Tensor,
        w_fp4: torch.Tensor,
        w_scale: torch.Tensor,
    ) -> torch.Tensor:
        """GEMM: fp8 activation × fp4 packed weight → bf16.

        Override if ``torch.ops.raisa.fp4_gemm`` expects a different
        argument order or additional parameters.
        """
        return torch.ops.raisa.fp4_gemm(a_fp8, a_scale, w_fp4, w_scale)

    # -- Main apply ---------------------------------------------------------

    def apply(
        self,
        output: torch.Tensor,           # (M * topk, K)  bf16 — write into this
        hidden_states: torch.Tensor,     # (M, K)  bf16, unquantized (deferred)
        w1: torch.Tensor,                # (E, 2*N, K//2)  uint8  packed FP4
        w2: torch.Tensor,                # (E, K, N//2)    uint8  packed FP4
        topk_weights: torch.Tensor,      # (M, topk)
        topk_ids: torch.Tensor,          # (M, topk)
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,  # None — we quantize ourselves
        a2_scale: torch.Tensor | None,   # None
        workspace13: torch.Tensor,       # (M, N) — reuse for per-expert gemm1
        workspace2: torch.Tensor,        # (M, act_n) — reuse for activation
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        """Execute the MXFP4 MoE forward on Raisa.

        Writes per-expert results directly into ``(M * topk, K)`` output
        using vectorized mask-gather — no Python scatter loops.
        ``TopKWeightAndReduceContiguous`` will reshape to ``(M, topk, K)``,
        apply topk weights, and sum-reduce to ``(M, K)``.
        """
        E, M, N, K, topk = self.moe_problem_size(hidden_states, w1, w2, topk_ids)

        if M == 0:
            output.zero_()
            return

        w1_scale = self.quant_config.w1_scale  # (E, 2*N, K//32) E8M0 uint8
        w2_scale = self.quant_config.w2_scale  # (E, K, N//32)   E8M0 uint8

        # ---- Step 1: Quantize activations → fp8 --------------------------
        a1_fp8, a1_scale = self.act_quant(hidden_states)  # (M, K) → fp8

        # ---- Step 2–4: Per-expert gemm1 → activation → gemm2 -------------
        # Reuse workspace13 as scratch for per-expert gemm1 output.
        for e in range(E):
            # Mask: which (token, topk_slot) pairs select this expert
            mask = (topk_ids == e)  # (M, topk)  bool
            if not mask.any():
                continue

            # Compute flat output indices: token * topk + k_slot
            token_idx, k_slot = mask.nonzero(as_tuple=True)   # (num_hits,) each
            flat_idx = token_idx * topk + k_slot               # (num_hits,)

            # Only compute gemm1 on tokens assigned to this expert
            a1_e = a1_fp8[token_idx]                           # (num_hits, K)
            a1_s = a1_scale[token_idx] if a1_scale.dim() > 1 else a1_scale

            # Gemm1: fp8 × fp4 → bf16
            gemm1_e = self._fp4_gemm(a1_e, a1_s, w1[e], w1_scale[e])  # (num_hits, N)

            # Gated activation with optional SwiGLU clamping (bf16)
            d = N // 2
            gate = gemm1_e[..., :d]
            up = gemm1_e[..., d:]
            if self.swiglu_limit is not None:
                gate = gate.clamp(max=self.swiglu_limit)
                up = up.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
            act_e = torch.nn.functional.silu(gate) * up  # (num_hits, N//2)

            # Quantize → fp8
            a2_fp8, a2_scale = self.act_quant(act_e)

            # Gemm2: fp8 × fp4 → bf16
            gemm2_e = self._fp4_gemm(a2_fp8, a2_scale, w2[e], w2_scale[e])  # (num_hits, K)

            # Write directly into gather positions — vectorized
            output[flat_idx] = gemm2_e

