# Copyright (c) 2026 TsingMicro Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# This project includes works from the vLLM project.
# vLLM
# Copyright 2023 The vLLM team.
# Copyright 2025 The vLLM team.
# Copyright contributors to the vLLM project
# This product is published at
# https://github.com/vllm-project/vllm
import torch
from vllm.utils.torch_utils import direct_register_custom_op


def _mhc_pre(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    n_splits: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Forward pass for mHC pre block.

    Args:
        residual: shape (..., hc_mult, hidden_size), dtype torch.bfloat16
        fn: shape (hc_mult3, hc_mult * hidden_size), dtype torch.float32
        hc_scale: shape (3,), dtype torch.float32
        hc_base: shape (hc_mult3,), dtype torch.float32
        rms_eps: RMS normalization epsilon
        hc_pre_eps: pre-mix epsilon
        hc_sinkhorn_eps: sinkhorn epsilon
        hc_post_mult_value: post-mix multiplier value
        sinkhorn_repeat: number of sinkhorn iterations
        n_splits: split-k factor;

    Returns:
        post: shape (..., hc_mult), dtype torch.float32
        comb: shape (..., hc_mult, hc_mult), dtype torch.float32
        y: shape (..., hidden_size), dtype torch.bfloat16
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

    shape, dtype = residual.size(), residual.dtype
    residual = residual.flatten(2).float()
    #rsqrt = torch.rsqrt(residual.square().mean(-1, keepdim=True) + rms_eps)
    #mixes = F.linear(residual, fn) * rsqrt
    residual = F.rms_norm(residual,
                          normalized_shape=(residual.shape[-1],),
                          eps=rms_eps)
    mixes = F.linear(residual, fn)
    pre, post, comb = torch.ops.raisa.hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult, sinkhorn_repeat, hc_sinkhorn_eps)
    y = torch.sum(pre,unsqueeze(-1) * residual.view(shape), dim=2)
    return post, comb, y.to(dtype)


def _mhc_pre_fake(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    n_splits: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    hc_mult = residual.shape[-2]
    hidden_size = residual.shape[-1]
    outer_shape = residual.shape[:-2]

    # Create empty tensors with correct shapes for meta device / shape inference
    post_mix = torch.empty(
        *outer_shape,
        hc_mult,
        1,
        dtype=torch.float32,
        device=residual.device,
    )
    comb_mix = torch.empty(
        *outer_shape,
        hc_mult,
        hc_mult,
        dtype=torch.float32,
        device=residual.device,
    )
    layer_input = torch.empty(
        *outer_shape,
        hidden_size,
        dtype=torch.bfloat16,
        device=residual.device,
    )

    return post_mix, comb_mix, layer_input

direct_register_custom_op(
    op_name="mhc_pre",
    op_func=_mhc_pre,
    mutates_args=[],
    fake_impl=_mhc_pre_fake,
    dispatch_key="PrivateUse1",
)


def _mhc_post(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
) -> torch.Tensor:
    out = post_layer_mix.unsqueeze(-1) * x.unsqueeze(-2) + torch.sum(comb_res_mix.unsqueeze(-1) * residual.unsqueeze(-2), dim=2)
    return out.type_as(x)

def _mhc_post_fake(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
) -> torch.Tensor:
    return torch.empty_like(residual)

direct_register_custom_op(
    op_name="mhc_post",
    op_func=_mhc_post,
    mutates_args=[],
    fake_impl=_mhc_post_fake,
    dispatch_key="PrivateUse1",
)


def _hc_head_fused_kernel(
    hs_flat: torch.Tensor, #[bs, hc_mult, hidden_size]
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    out: torch.Tensor,
    hidden_size: int,
    rms_eps: float,
    hc_eps: float,
    hc_mult: int,
) -> None:

    shape, dtype = hs_flat.size(), hs_flat.dtype
    hs_flat = hs_flat.flatten(2).float() #[bs, 4, 4096] => [bs, 16384]
    hs_flat = F.rms_norm(hs_flat,
                         normalized_shape=(hs_flat.shape[-1],),
                         eps=rms_eps)
    mixes = F.linear(hs_flat, fn) #[bs, 16384]@[4, 16384]=>[bs, 4]
    pre = torch.sigmoid(mixes * hc_scale + hc_base) + hc_eps
    out = torch.sum(pre.unsqueeze(-1) * hs_flat.view(shape), dim=2).to(dtype)


direct_register_custom_op(
    op_name="hc_head_fused_kernel",
    op_func=_hc_head_fused_kernel,
    mutates_args=["out"],
    dispatch_key="PrivateUse1",
)
