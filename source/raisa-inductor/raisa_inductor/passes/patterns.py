# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import torch
import torch_mlir.layer.tx_ops

# ---------------------------------------------------------------------------
# Communication-op patterns  (replace_pattern_with_filters)
# ---------------------------------------------------------------------------
#
# Each pattern captures the FULL chain (including optional view / copy_
# tails) so that ``replace_pattern_with_filters`` replaces the whole
# subgraph at once — no post-processing needed for the matched parts.
#
# N (world_size) is captured as a pattern parameter so any rank count is
# supported.
#
# The only case that still requires post-processing is the all_gather
# "slice" variant (Pattern B), where N slices fan out from a single
# wait_tensor — the pattern matcher cannot replace a variable number of
# outputs in one shot.
# ───────────────────────────────────────────────────────────────────────────
def all_reduce_wait_copy_pattern(
    x: torch.Tensor,
    reduce_op: str,
    group_name: str,
):
    """all_reduce → wait_tensor → copy(x, wait_tensor)."""
    ar = torch.ops._c10d_functional.all_reduce.default(x, reduce_op, group_name)
    wt = torch.ops._c10d_functional.wait_tensor.default(ar)
    return torch.ops.aten.copy.default(x, wt)


def all_reduce_wait_copy_replacement(
    x: torch.Tensor,
    reduce_op: str,       # noqa: ARG001  — kept for pattern signature
    group_name: str,      # noqa: ARG001  — kept for pattern signature
):
    world_size = (
        torch.distributed.get_world_size()
        if torch.distributed.is_initialized()
        else 1
    )
    return torch.ops.rpu.reduce_sum_op.default([x], world_size)


def all_gather_wait_copy_pattern(
    x: torch.Tensor,
    world_size: int,
    group_name: str,
    buf: torch.Tensor,
):
    """Pattern A (concat): all_gather → wait_tensor → copy(buf, wait)."""
    ag = torch.ops._c10d_functional.all_gather_into_tensor.default(
        x, world_size, group_name
    )
    wt = torch.ops._c10d_functional.wait_tensor.default(ag)
    return torch.ops.aten.copy.default(buf, wt)


def all_gather_wait_copy_replacement(
    x: torch.Tensor,
    world_size: int,      # noqa: ARG001  — kept for pattern signature
    group_name: str,       # noqa: ARG001  — kept for pattern signature
    buf: torch.Tensor,    # noqa: ARG001  — kept for pattern signature
):
    """Replace all_gather_into_tensor → wait → copy_ with rpu::all_gather_op."""
    return torch.ops.rpu.all_gather_op.default([x], 0)


def all_gather_wait_pattern(
    x: torch.Tensor,
    world_size: int,
    group_name: str,
):
    """Pattern B (slice): all_gather_into_tensor + wait_tensor (core).

    The slice → copy_ tails are handled in post-processing because the
    number of slices depends on world_size and varies at runtime.
    """
    ag = torch.ops._c10d_functional.all_gather_into_tensor.default(
        x, world_size, group_name
    )
    wt = torch.ops._c10d_functional.wait_tensor.default(ag)
    return wt


def all_gather_wait_replacement(
    x: torch.Tensor,
    world_size: int,      # noqa: ARG001  — kept for pattern signature
    group_name: str,       # noqa: ARG001  — kept for pattern signature
):
    """Replace all_gather_into_tensor + wait_tensor with rpu::all_gather_op."""
    return torch.ops.rpu.all_gather_op.default([x], 0)


def rms_norm_no_res_pattern(
    x: torch.Tensor,
    variance_epsilon: float,
    weight: torch.Tensor,
):
    """RMSNorm without residual path.

    Mirrors the exact ATen ops that appear in the captured graph so that
    ``fx.symbolic_trace`` produces a pattern graph with matching op names.
    """
    x_fp32 = torch.ops.aten._to_copy.default(x, dtype=torch.float32)
    variance = torch.ops.aten.pow.Tensor_Scalar(x_fp32, 2)
    variance = torch.ops.aten.mean.dim(variance, [-1], True)
    rstd = torch.ops.aten.rsqrt.default(
        torch.ops.aten.add.Tensor(variance, variance_epsilon)
    )
    x_normed = torch.ops.aten.mul.Tensor(x_fp32, rstd)
    x_bf16 = torch.ops.aten._to_copy.default(x_normed, dtype=torch.bfloat16)
    return torch.ops.aten.mul.Tensor(x_bf16, weight)


def rms_norm_with_res_pattern(
    x: torch.Tensor,
    variance_epsilon: float,
    weight: torch.Tensor,
    residual: torch.Tensor,
):
    """RMSNorm with residual path."""
    x_fp32 = torch.ops.aten._to_copy.default(x, dtype=torch.float32)
    x_add = torch.ops.aten.add.Tensor(x_fp32, residual)
    residual_bf16 = torch.ops.aten._to_copy.default(x_add, dtype=torch.bfloat16)
    variance = torch.ops.aten.pow.Tensor_Scalar(x_add, 2)
    variance = torch.ops.aten.mean.dim(variance, [-1], True)
    rstd = torch.ops.aten.rsqrt.default(
        torch.ops.aten.add.Tensor(variance, variance_epsilon)
    )
    x_normed = torch.ops.aten.mul.Tensor(x_add, rstd)
    x_bf16 = torch.ops.aten._to_copy.default(x_normed, dtype=torch.bfloat16)
    return torch.ops.aten.mul.Tensor(x_bf16, weight), residual_bf16


# last layer, not return residual
def rms_norm_not_ret_res_pattern(
    x: torch.Tensor,
    variance_epsilon: float,
    weight: torch.Tensor,
    residual: torch.Tensor,
):
    """RMSNorm with residual path."""
    x_fp32 = torch.ops.aten._to_copy.default(x, dtype=torch.float32)
    x_add = torch.ops.aten.add.Tensor(x_fp32, residual)
    variance = torch.ops.aten.pow.Tensor_Scalar(x_add, 2)
    variance = torch.ops.aten.mean.dim(variance, [-1], True)
    rstd = torch.ops.aten.rsqrt.default(
        torch.ops.aten.add.Tensor(variance, variance_epsilon)
    )
    x_normed = torch.ops.aten.mul.Tensor(x_add, rstd)
    x_bf16 = torch.ops.aten._to_copy.default(x_normed, dtype=torch.bfloat16)
    return torch.ops.aten.mul.Tensor(x_bf16, weight)


def rms_norm_no_res_replacement(
    x: torch.Tensor,
    variance_epsilon: float,
    weight: torch.Tensor,
):
    return torch.ops.rpu.rms_norm_op.default(x, weight, variance_epsilon)


def rms_norm_with_res_replacement(
    x: torch.Tensor,
    variance_epsilon: float,
    weight: torch.Tensor,
    residual: torch.Tensor,
):
    add_x = torch.ops.aten.add.Tensor(x, residual)
    return torch.ops.rpu.rms_norm_op.default(add_x, weight, variance_epsilon), add_x


# last layer, not return residual
def rms_norm_not_ret_res_replacement(
    x: torch.Tensor,
    variance_epsilon: float,
    weight: torch.Tensor,
    residual: torch.Tensor,
):
    add_x = torch.ops.aten.add.Tensor(x, residual)
    return torch.ops.rpu.rms_norm_op.default(add_x, weight, variance_epsilon)


def index_select_pattern(
    x: torch.Tensor,
    dim: int,
    index: torch.Tensor
):
    return torch.ops.aten.index_select.default(x, dim, index)


def index_select_replacement(
    x: torch.Tensor,
    dim: int,
    index: torch.Tensor
):
    return torch.ops.rpu.gather_cache_op.default(x, index, dim)