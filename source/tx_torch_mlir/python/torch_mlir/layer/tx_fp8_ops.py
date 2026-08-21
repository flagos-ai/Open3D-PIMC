# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import os
import torch
import torch.nn.functional as F
from torch.library import Library, impl, register_fake
from .tx_quant_ops import *
from typing import Tuple

_REGISTER_FAKE_SHAPE_ONLY = os.getenv("TORCH_MLIR_REGISTER_FAKE_SHAPE_ONLY", "0") == "1"

m.define(
    "fp8_gemm_op(Tensor a, Tensor a_s, Tensor b, Tensor b_s, int group_size=128, ScalarType? out_dtype=None) -> Tensor"
)


def _fp8_gemm_grouped(a, a_s, b, b_s, group_size, out_dtype):
    """分组 FP8 GEMM: a[..., G, K] @ b[G, N, K]^T -> [..., G, N]。

    b 是 batched weight（每个 group g 用各自的 b[g]），group 维是 a 的倒数第二维，
    与 b 的第 0 维对齐。用于 wo_a 这类分组投影，替代外层 python 循环 + stack。
    a_s 支持保留前导维的 [..., G, K/gs_a] 或展平形式，统一 reshape 到 [P, G, K/gs_a]。
    """
    G, N, K = b.shape
    assert (
        a.shape[-2] == G and a.shape[-1] == K
    ), f"grouped fp8_gemm shape mismatch: a={tuple(a.shape)}, b={tuple(b.shape)}"
    lead = a.shape[:-2]  # (B, S)
    P = a.numel() // (G * K)  # prod(lead)
    a_f = a.reshape(P, G, K).float()
    a_s = a_s.reshape(P, G, -1).float()  # [P, G, K/gs_a]
    step = K // a_s.shape[-1]
    a_scale_full = a_s.repeat_interleave(step, dim=2)[..., :K]  # [P, G, K]
    a_deq = a_f * a_scale_full

    b_f = b.float()
    if b_s.shape[1] == N:  # per-row [G, N, K/gs]
        b_scale_full = b_s.float().repeat_interleave(group_size, dim=2).reshape(G, N, K)
    else:  # tile [G, N/gs, K/gs]
        b_scale_full = (
            b_s.float()
            .repeat_interleave(group_size, dim=1)
            .repeat_interleave(group_size, dim=2)
            .reshape(G, N, K)
        )
    b_deq = b_f * b_scale_full  # [G, N, K]

    # batched matmul over G: out[p,g,n] = sum_k a_deq[p,g,k] * b_deq[g,n,k]
    out = torch.einsum("pgk,gnk->pgn", a_deq, b_deq).to(out_dtype)  # [P, G, N]
    return out.reshape(*lead, G, N)


def _fp8_gemm(
    a: torch.Tensor,  # [M, K] 或 [B, M, K]   float8_e4m3
    a_s: torch.Tensor,  # [M, K/group_size] 或 [B, M, K/group_size] per-row、每 group_size 个 K 一组的 scale
    b: torch.Tensor,  # [N, K]            float8_e4m3
    b_s: torch.Tensor,  # [N/group_size, K/group_size] group_size x group_size blockwise scale
    group_size: int = 128,
    out_dtype: torch.dtype = None,
) -> torch.Tensor:
    """Block-wise FP8 GEMM 参考实现: C[M,N] = A[M,K] @ B[N,K]^T

    在 fp32 下反量化后做 matmul（fp32 累加），结果转成 out_dtype（默认 bf16，与硬件 kernel 输出一致）。
    把 scale 乘进操作数 (A、B) 与 kernel「把 scale 乘在每块 gemm 的部分和上」等价，
    因为 scale 只依赖 (m, k组) 和 (n组, k组)。

    a 支持 3D [B, M, K]（b 在 batch 间共享）：展平 batch 维复用 2D 逻辑，输出 [B, M, N]。
    b 为 3D [G, N, K] 时走 grouped 路径：a[..., G, K] 与 b 每个 group 各自 matmul，输出 [..., G, N]。
    """
    if out_dtype is None:
        out_dtype = torch.bfloat16
    if b.dim() == 3:  # 分组/batched weight: a[..., G, K] x b[G, N, K] -> [..., G, N]
        return _fp8_gemm_grouped(a, a_s, b, b_s, group_size, out_dtype)
    batch_shape = a.shape[:-2]  # () for 2D, (B,) for 3D
    K = a.shape[-1]
    a = a.reshape(-1, K)  # [M, K] 或 [B*M, K]
    a_s = a_s.reshape(-1, a_s.shape[-1])
    N = b.shape[0]
    a_f = a.float()
    b_f = b.float()
    # scale 先转 fp32（e8m0 等非 fp32 scale 不能直接参与浮点乘法；e8m0 是精确 2 的幂，转换无损）
    a_s = a_s.float()

    # 每个 scale 覆盖的输入元素数 = K // a_s.shape[-1]；
    # broadcast_num==1 时等于 group_size，broadcast_num>1 时等于 group_size // broadcast_num
    step = K // a_s.shape[-1]
    a_scale_full = a_s.repeat_interleave(step, dim=1)[:, :K]  # [M, K]

    if b_s.shape[0] == N:
        b_s = b_s.float()
        b_scale_full = b_s.repeat_interleave(group_size, dim=1).reshape(N, K)
    else:
        b_s = b_s.float()
        b_scale_full = (
            b_s.repeat_interleave(group_size, dim=0)
            .repeat_interleave(group_size, dim=1)
            .reshape(N, K)
        )
    a_deq = a_f * a_scale_full
    b_deq = b_f * b_scale_full
    out = (a_deq @ b_deq.t()).to(out_dtype)  # [*, N]
    return out.reshape(*batch_shape, -1, N)  # [M, N] 或 [B, M, N]


@impl(m, "fp8_gemm_op", "CompositeExplicitAutograd")
def fp8_gemm_op(a, a_s, b, b_s, group_size=128, out_dtype=None):
    return _fp8_gemm(a, a_s, b, b_s, group_size, out_dtype)


@register_fake("rpu::fp8_gemm_op")
def fp8_gemm_op_meta(a, a_s, b, b_s, group_size=128, out_dtype=None):
    if out_dtype is None:
        out_dtype = torch.bfloat16
    if _REGISTER_FAKE_SHAPE_ONLY:
        if b.dim() == 3:  # grouped: [..., G, K] x [G, N, K] -> [..., G, N]
            G, N, _ = b.shape
            return torch.empty((*a.shape[:-2], G, N), device=a.device, dtype=out_dtype)
        N = b.shape[0]
        return torch.empty((*a.shape[:-1], N), device=a.device, dtype=out_dtype)
    return _fp8_gemm(a, a_s, b, b_s, group_size, out_dtype)


_FP8_MAX = 448.0  # float8_e4m3fn 的最大可表示绝对值


def _round_pow2_up(x: torch.Tensor) -> torch.Tensor:
    """2^ceil(log2(x))，对齐 tilelang act_quant_kernel 的 fast_round_scale。"""
    return torch.pow(2.0, torch.ceil(torch.log2(x)))


def _act_quant(
    x: torch.Tensor,
    block_size: int = 128,
    scale_dtype: torch.dtype = None,
    # inplace: bool = False,
):
    """act_quant 的 torch 参考实现，语义对齐 kernel.py 的 act_quant_kernel。

    沿最后一维按 block_size 分块（每行、每 block_size 列一组）做 block-wise FP8 量化：
      - amax = 该组绝对值最大值, clamp(min=1e-4)
      - scale: scale_fmt 为 None -> amax/448 (任意值)；否则 round 到 2 的幂 (ue8m0/MXFP)
    """
    if scale_dtype is None:
        scale_dtype = torch.float32
    N = x.size(-1)
    assert N % block_size == 0
    M = x.numel() // N
    z = x.contiguous().view(M, N).float()
    xg = z.reshape(M, N // block_size, block_size)
    amax = xg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-4)
    if scale_dtype == torch.float8_e8m0fnu:
        s = _round_pow2_up(amax / _FP8_MAX)  # round 到 2 的幂
    else:
        s = amax / _FP8_MAX
    yq = (xg / s).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)

    # if inplace:
    #     # 量化 -> 反量化回原 dtype
    #     y = (yq.float() * s).reshape(M, N).to(x.dtype)
    #     return y.view_as(x).contiguous()

    y = yq.reshape(M, N).view_as(x)
    # 保留前导维（支持 2D~4D 输入），与 fake/meta 的 [*x.shape[:-1], N/block] 对齐
    s = s.squeeze(-1).reshape(*x.shape[:-1], N // block_size)  # [..., N/block_size]
    if scale_dtype == torch.float8_e8m0fnu:
        s = s.to(torch.float8_e8m0fnu)
    return y.contiguous(), s.contiguous()


m.define(
    "act_quant_op(Tensor x, int block_size=128, ScalarType? scale_dtype=None) -> (Tensor, Tensor)"
)

# def _act_quant_dequant(x, block_size, scale_fmt, scale_dtype):
#     """量化 + 反量化回原 dtype（对齐 act_quant 的 inplace），返回 (dequant 张量, scale)。"""
#     y_fp8, s = _act_quant(x, block_size, scale_fmt, scale_dtype, inplace=False)
#     N = x.size(-1)
#     M = x.numel() // N
#     s_exp = s.float().reshape(M, N // block_size).repeat_interleave(block_size, dim=1)
#     y = (y_fp8.float().reshape(M, N) * s_exp).reshape(x.shape).to(x.dtype)
#     return y.contiguous(), s.contiguous()


@impl(m, "act_quant_op", "CompositeExplicitAutograd")
def act_quant_op(x, block_size=128, scale_dtype=None):
    return _act_quant(x, block_size, scale_dtype)


@register_fake("rpu::act_quant_op")
def act_quant_op_meta(x, block_size=128, scale_dtype=None):
    if scale_dtype is None:
        scale_dtype = torch.float32
    if _REGISTER_FAKE_SHAPE_ONLY:
        N = x.size(-1)
        # inplace=True 返回反量化回原 dtype 的张量；否则返回 fp8 张量
        y_dtype = torch.float8_e4m3fn
        y = torch.empty(x.shape, device=x.device, dtype=y_dtype)
        s_shape = (*x.shape[:-1], N // block_size)
        s = torch.empty(s_shape, device=x.device, dtype=scale_dtype)
        return y, s
    return _act_quant(x, block_size, scale_dtype)


m.define(
    "act_dequant_op(Tensor y, Tensor s, int block_size=128, ScalarType? out_dtype=None) -> Tensor"
)


def _act_dequant(
    y: torch.Tensor,  # [..., N] float8_e4m3fn
    s: torch.Tensor,  # 1D block: [..., N/block_size]；2D tile: [M/block_size, N/block_size]
    block_size: int = 128,
    out_dtype: torch.dtype = None,
):
    """act_quant 的逆运算：block-wise FP8 反量化回浮点，x = y_fp8 * scale。

    scale 先转 fp32 再展开（e8m0 是精确 2 的幂，转换无损），最后转成 out_dtype（默认 bf16）。
    同一个算子要兼容两种量化布局，靠 scale 元素个数区分（无 mode 参数）：
      - act_quant_op/_a：1D，每个 scale 覆盖最后一维 block_size 个元素
      - act_quant_b_op ：2D，每个 scale 覆盖 block_size×block_size 的 tile
    """
    if out_dtype is None:
        out_dtype = torch.bfloat16
    N = y.size(-1)
    assert N % block_size == 0
    M = y.numel() // N
    yf = y.contiguous().view(M, N).float()
    sf = s.float()
    if sf.numel() * block_size == M * N:
        s_exp = sf.reshape(M, N // block_size).repeat_interleave(
            block_size, dim=1
        )  # [M, N]
    elif sf.numel() * block_size * block_size == M * N:
        assert M % block_size == 0
        s_exp = (
            sf.reshape(M // block_size, N // block_size)
            .repeat_interleave(block_size, dim=0)
            .repeat_interleave(block_size, dim=1)
        )  # [M, N]
    else:
        raise ValueError(
            f"scale 元素数 {sf.numel()} 与 y {tuple(y.shape)} / block_size {block_size} 不匹配"
        )
    x = (yf * s_exp).reshape(y.shape).to(out_dtype)
    return x.contiguous()


@impl(m, "act_dequant_op", "CompositeExplicitAutograd")
def act_dequant_op(y, s, block_size=128, out_dtype=None):
    return _act_dequant(y, s, block_size, out_dtype)


@register_fake("rpu::act_dequant_op")
def act_dequant_op_meta(y, s, block_size=128, out_dtype=None):
    if out_dtype is None:
        out_dtype = torch.bfloat16
    if _REGISTER_FAKE_SHAPE_ONLY:
        return torch.empty(y.shape, device=y.device, dtype=out_dtype)
    return _act_dequant(y, s, block_size, out_dtype)


m.define(
    "act_quant_a_op(Tensor x, int block_size=128, int broadcast_num=1, ScalarType? scale_dtype=None) -> (Tensor, Tensor)"
)


@impl(m, "act_quant_a_op", "CompositeExplicitAutograd")
def act_quant_a_op(x, block_size=128, broadcast_num=1, scale_dtype=None):
    y, s = _act_quant(x, block_size, scale_dtype)
    if broadcast_num > 1:
        # 每个 block scale 沿最后一维复制 broadcast_num 份，保留前导维（支持 2D~4D 输入）
        s = s.repeat_interleave(broadcast_num, dim=-1)
    return y, s


@register_fake("rpu::act_quant_a_op")
def act_quant_a_op_meta(x, block_size=128, broadcast_num=1, scale_dtype=None):
    if scale_dtype is None:
        scale_dtype = torch.float32
    if _REGISTER_FAKE_SHAPE_ONLY:
        N = x.size(-1)
        # inplace=True 返回反量化回原 dtype 的张量；否则返回 fp8 张量
        y_dtype = torch.float8_e4m3fn
        y = torch.empty(x.shape, device=x.device, dtype=y_dtype)
        s_shape = (*x.shape[:-1], (N // block_size) * broadcast_num)
        s = torch.empty(s_shape, device=x.device, dtype=scale_dtype)
        return y, s
    return act_quant_a_op(x, block_size, broadcast_num, scale_dtype)


m.define(
    "act_quant_b_op(Tensor x, int block_size=128, int broadcast_num=1, ScalarType? scale_dtype=None) -> (Tensor, Tensor)"
)


@impl(m, "act_quant_b_op", "CompositeExplicitAutograd")
def act_quant_b_op(x, block_size=128, broadcast_num=1, scale_dtype=None):

    N, K = x.shape
    assert N % block_size == 0 and K % block_size == 0

    if broadcast_num > 1 and scale_dtype == torch.float8_e8m0fnu:
        nb, kb = N, K // block_size * broadcast_num
    else:
        nb, kb = N // block_size, K // block_size
    # [N,K] -> [nb,group,kb,group] -> [nb,kb,group,group] -> [nb*kb, group*group]

    if broadcast_num > 1 and scale_dtype == torch.float8_e8m0fnu:

        xb = (
            x.reshape(nb, 1, kb, block_size // broadcast_num)
            .permute(0, 2, 1, 3)
            .reshape(nb * kb, block_size // broadcast_num)
        )

        y, s = _act_quant(xb, block_size // broadcast_num, scale_dtype)

        y = (
            y.reshape(nb, kb, 1, block_size // broadcast_num)
            .permute(0, 2, 1, 3)
            .reshape(N, K)
        )

        s = s.reshape(nb, kb)

    else:

        xb = (
            x.reshape(nb, block_size, kb, block_size)
            .permute(0, 2, 1, 3)
            .reshape(nb * kb, block_size * block_size)
        )

        y, s = _act_quant(xb, block_size * block_size, scale_dtype)
        y = y.reshape(nb, kb, block_size, block_size).permute(0, 2, 1, 3).reshape(N, K)
        s = s.reshape(nb, kb)

    return y, s


@register_fake("rpu::act_quant_b_op")
def act_quant_b_op_meta(x, block_size=128, broadcast_num=1, scale_dtype=None):
    if scale_dtype is None:
        scale_dtype = torch.float32
    if _REGISTER_FAKE_SHAPE_ONLY:
        N, K = x.shape
        # inplace=True 返回反量化回原 dtype 的张量；否则返回 fp8 张量
        y_dtype = torch.float8_e4m3fn
        y = torch.empty(x.shape, device=x.device, dtype=y_dtype)
        s_shape = ((N // block_size) * broadcast_num, (K // block_size) * broadcast_num)
        s = torch.empty(s_shape, device=x.device, dtype=scale_dtype)
        return y, s
    return act_quant_b_op(x, block_size, broadcast_num, scale_dtype)


m.define("expert_mlp_w8a8_fp8_op(Tensor input, Tensor expert_id, \
    Tensor up_gemm_weights, Tensor up_scales, \
    Tensor gate_gemm_weights, Tensor gate_scales, \
    Tensor down_gemm_weights, Tensor down_scales, \
    int expert_total_num, int expert_select_num, \
    float? swiglu_limit=0.0, int? high_precision=0, \
    int block_size=128, ScalarType? scale_dtype=None) -> Tensor")


def _expert_mlp_w8a8_fp8(
    input: torch.Tensor,  # [B, S, H]
    expert_id: torch.Tensor,  # [B, S, K]
    up_gemm_weights: torch.Tensor,  # [E, I, H]
    up_scales: torch.Tensor,  # [E, I // group_size, H // group_size]
    gate_gemm_weights: torch.Tensor,  # [E, I, H]
    gate_scales: torch.Tensor,  # [E, I // group_size, H // group_size]
    down_gemm_weights: torch.Tensor,  # [E, H, I]
    down_scales: torch.Tensor,  # [E, H // group_size, I // group_size]
    expert_total_num: int,
    expert_select_num: int,
    swiglu_limit: float,
    high_precision: int,
    block_size: int = 128,
    scale_dtype: torch.dtype = None,
) -> torch.Tensor:
    batch, seq_len, hidden_size = input.shape

    # Flatten batch and sequence dimensions
    input_flat = input.reshape(-1, hidden_size)  # [batch*seq_len, hidden_size]
    expert_id_flat = expert_id.reshape(
        -1, expert_select_num
    )  # [batch*seq_len, expert_select_num]

    # Output buffer
    output = torch.zeros(
        batch * seq_len,
        expert_select_num,
        hidden_size,
        dtype=input.dtype,
        device=input.device,
    )

    # Group tokens by expert and process in batched parallel mode
    for expert_idx in range(expert_total_num):
        # Find all (token_idx, expert_pos) pairs that route to this expert
        mask = expert_id_flat == expert_idx  # [batch*seq_len, expert_select_num]
        if not mask.any():
            continue

        token_indices, expert_positions = mask.nonzero(as_tuple=True)

        # Gather all token inputs for this expert
        token_inputs = input_flat[token_indices]  # [num_tokens, hidden_size]

        up_weight = up_gemm_weights[expert_idx]  # [I, H]
        up_scale = up_scales[expert_idx]  # [I // group_size, H // group_size]
        gate_weight = gate_gemm_weights[expert_idx]  # [I, H]
        gate_scale = gate_scales[expert_idx]  # [I // group_size, H // group_size]
        down_weight = down_gemm_weights[expert_idx]  # [H, I]
        down_scale = down_scales[expert_idx]  # [H // group_size, I // group_size]

        token_inputs_fp8, token_inputs_scale = _act_quant(
            token_inputs, block_size=block_size, scale_dtype=scale_dtype
        )
        # Batched forward pass: down_proj(silu(gate_proj(x)) * up_proj(x))
        # up_out = F.linear(token_inputs, up_weight)
        up_out = _fp8_gemm(
            token_inputs_fp8,
            token_inputs_scale,
            up_weight,
            up_scale,
            group_size=block_size,
        )
        # gate_out = F.linear(token_inputs, gate_weight)
        gate_out = _fp8_gemm(
            token_inputs_fp8,
            token_inputs_scale,
            gate_weight,
            gate_scale,
            group_size=block_size,
        )
        if swiglu_limit > 0:
            up_out = torch.clamp(up_out, min=-swiglu_limit, max=swiglu_limit)
            gate_out = torch.clamp(gate_out, max=swiglu_limit)
        gate_out = gate_out * torch.sigmoid(gate_out)

        expert_out = gate_out * up_out
        expert_out_fp8, expert_out_scale = _act_quant(
            expert_out, block_size=block_size, scale_dtype=scale_dtype
        )
        # expert_out = F.linear(expert_out, down_weight)  # [num_tokens, H]
        expert_out = _fp8_gemm(
            expert_out_fp8,
            expert_out_scale,
            down_weight,
            down_scale,
            group_size=block_size,
        )

        # Scatter results back to output buffer
        output[token_indices, expert_positions] = expert_out

    # =========================================================
    # 不做 sum，不做规约
    # =========================================================

    # [B*S, K, H] → [B, S, K, H]
    output = output.reshape(batch, seq_len, expert_select_num, hidden_size)

    # [B, S, K, H] → [B, S*K, H]
    output = output.reshape(batch, seq_len * expert_select_num, hidden_size)

    return output


@impl(m, "expert_mlp_w8a8_fp8_op", "CompositeExplicitAutograd")
def expert_mlp_w8a8_fp8_op(
    input,
    expert_id,
    up_gemm_weights,
    up_scales,
    gate_gemm_weights,
    gate_scales,
    down_gemm_weights,
    down_scales,
    expert_total_num,
    expert_select_num,
    swiglu_limit=0.0,
    high_precision=0,
    group_size: int = 128,
    scale_dtype: torch.dtype = None,
):
    return _expert_mlp_w8a8_fp8(
        input,
        expert_id,
        up_gemm_weights,
        up_scales,
        gate_gemm_weights,
        gate_scales,
        down_gemm_weights,
        down_scales,
        expert_total_num,
        expert_select_num,
        swiglu_limit,
        high_precision,
        group_size,
        scale_dtype,
    )


@register_fake("rpu::expert_mlp_w8a8_fp8_op")
def expert_mlp_w8a8_fp8_op_meta(
    input,
    expert_id,
    up_gemm_weights,
    up_scales,
    gate_gemm_weights,
    gate_scales,
    down_gemm_weights,
    down_scales,
    expert_total_num,
    expert_select_num,
    swiglu_limit=0.0,
    high_precision=0,
    group_size=128,
    scale_dtype=None,
):

    assert input.dim() == 3
    assert expert_id.dim() == 3

    B, S, H = input.shape
    K = expert_id.shape[2]

    return input.new_empty((B, S * K, H))


m.define("expert_mlp_w4a8_fp8_fp4_op(Tensor input, Tensor expert_id, \
    Tensor up_gemm_weights, Tensor up_scales, \
    Tensor gate_gemm_weights, Tensor gate_scales, \
    Tensor down_gemm_weights, Tensor down_scales, \
    int expert_total_num, int expert_select_num, \
    float? swiglu_limit=0.0, int? high_precision=0, \
    int block_size=32, ScalarType? scale_dtype=None) -> Tensor")

FP4_TABLE = torch.tensor(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=torch.float32,
)


def _cast_e2m1fn_to_bf16(
    x: torch.Tensor, scale: torch.Tensor, fp4_block_size: int = 32
) -> torch.Tensor:
    """
    Dequantizes FP4 (e2m1fn, packed in int8) weights to bf16.

    Args:
        x: int8 tensor of shape (out_dim, in_dim // 2), each byte packs two fp4 values.
        scale: float tensor of shape (out_dim, in_dim // 32), per-block dequantization scales.

    Returns:
        bf16 tensor of shape (out_dim, in_dim).
    """
    assert x.dtype == torch.int8
    assert x.ndim == 2
    out_dim, in_dim_half = x.size()
    in_dim = in_dim_half * 2

    assert scale.size(0) == out_dim and scale.size(1) == in_dim // fp4_block_size

    x = x.view(torch.uint8)
    low = x & 0x0F
    high = (x >> 4) & 0x0F
    x = torch.stack([FP4_TABLE[low.long()], FP4_TABLE[high.long()]], dim=-1).reshape(
        out_dim, in_dim
    )

    scale = scale.float()
    x = x * scale.repeat_interleave(fp4_block_size, dim=1)
    return x.to(torch.bfloat16)


def _expert_mlp_w4a8_fp8_fp4(
    input: torch.Tensor,  # [B, S, H]
    expert_id: torch.Tensor,  # [B, S, K]
    up_gemm_weights: torch.Tensor,  # [E, I, H // 2] int8
    up_scales: torch.Tensor,  # [E, I, H // group_size]
    gate_gemm_weights: torch.Tensor,  # [E, I, H // 2] int8
    gate_scales: torch.Tensor,  # [E, I, H // group_size]
    down_gemm_weights: torch.Tensor,  # [E, H, I // 2] int8
    down_scales: torch.Tensor,  # [E, H, I // group_size]
    expert_total_num: int,
    expert_select_num: int,
    swiglu_limit: float,
    high_precision: int,
    block_size: int = 32,
    scale_dtype: torch.dtype = None,
) -> torch.Tensor:
    batch, seq_len, hidden_size = input.shape

    # Flatten batch and sequence dimensions
    input_flat = input.reshape(-1, hidden_size)  # [batch*seq_len, hidden_size]
    expert_id_flat = expert_id.reshape(
        -1, expert_select_num
    )  # [batch*seq_len, expert_select_num]

    # Output buffer
    output = torch.zeros(
        batch * seq_len,
        expert_select_num,
        hidden_size,
        dtype=input.dtype,
        device=input.device,
    )

    # Group tokens by expert and process in batched parallel mode
    for expert_idx in range(expert_total_num):
        # Find all (token_idx, expert_pos) pairs that route to this expert
        mask = expert_id_flat == expert_idx  # [batch*seq_len, expert_select_num]
        if not mask.any():
            continue

        token_indices, expert_positions = mask.nonzero(as_tuple=True)

        # Gather all token inputs for this expert
        token_inputs = input_flat[token_indices]  # [num_tokens, hidden_size]

        up_weight = up_gemm_weights[expert_idx]  # [I, H]
        up_scale = up_scales[expert_idx]  # [I // group_size, H // group_size]
        gate_weight = gate_gemm_weights[expert_idx]  # [I, H]
        gate_scale = gate_scales[expert_idx]  # [I // group_size, H // group_size]
        down_weight = down_gemm_weights[expert_idx]  # [H, I]
        down_scale = down_scales[expert_idx]  # [H // group_size, I // group_size]

        # Batched forward pass: down_proj(silu(gate_proj(x)) * up_proj(x))
        up_weight_bf16 = _cast_e2m1fn_to_bf16(up_weight, up_scale, block_size)
        gate_weight_bf16 = _cast_e2m1fn_to_bf16(gate_weight, gate_scale, block_size)
        up_out = F.linear(token_inputs, up_weight_bf16)
        gate_out = F.linear(token_inputs, gate_weight_bf16)
        if swiglu_limit > 0:
            up_out = torch.clamp(up_out, min=-swiglu_limit, max=swiglu_limit)
            gate_out = torch.clamp(gate_out, max=swiglu_limit)
        gate_out = gate_out * torch.sigmoid(gate_out)

        expert_out = gate_out * up_out
        down_weight_bf16 = _cast_e2m1fn_to_bf16(down_weight, down_scale, block_size)

        expert_out = F.linear(expert_out, down_weight_bf16)  # [num_tokens, H]

        # Scatter results back to output buffer
        output[token_indices, expert_positions] = expert_out

    # =========================================================
    # 不做 sum，不做规约
    # =========================================================

    # [B*S, K, H] → [B, S, K, H]
    output = output.reshape(batch, seq_len, expert_select_num, hidden_size)

    # [B, S, K, H] → [B, S*K, H]
    output = output.reshape(batch, seq_len * expert_select_num, hidden_size)

    return output


@impl(m, "expert_mlp_w4a8_fp8_fp4_op", "CompositeExplicitAutograd")
def expert_mlp_w4a8_fp8_fp4_op(
    input,
    expert_id,
    up_gemm_weights,
    up_scales,
    gate_gemm_weights,
    gate_scales,
    down_gemm_weights,
    down_scales,
    expert_total_num,
    expert_select_num,
    swiglu_limit=0.0,
    high_precision=0,
    group_size: int = 32,
    scale_dtype: torch.dtype = None,
):
    return _expert_mlp_w4a8_fp8_fp4(
        input,
        expert_id,
        up_gemm_weights,
        up_scales,
        gate_gemm_weights,
        gate_scales,
        down_gemm_weights,
        down_scales,
        expert_total_num,
        expert_select_num,
        swiglu_limit,
        high_precision,
        group_size,
        scale_dtype,
    )


@register_fake("rpu::expert_mlp_w4a8_fp8_fp4_op")
def expert_mlp_w4a8_fp8_fp4_op_meta(
    input,
    expert_id,
    up_gemm_weights,
    up_scales,
    gate_gemm_weights,
    gate_scales,
    down_gemm_weights,
    down_scales,
    expert_total_num,
    expert_select_num,
    swiglu_limit=0.0,
    high_precision=0,
    group_size=32,
    scale_dtype=None,
):

    assert input.dim() == 3
    assert expert_id.dim() == 3

    B, S, H = input.shape
    K = expert_id.shape[2]

    return input.new_empty((B, S * K, H))


m.define(
    "quant_v4_kv_insert_op(Tensor kv_cache, Tensor kv, Tensor cache_loc, int rope_head_dim=64, int quant_block=64) -> Tensor"
)


def _quant_v4_kv_insert(
    kv_cache: torch.Tensor,  # [num_blocks, block_size, cache_head_dim]
    kv: torch.Tensor,  # [1, batch_sum_seq_len, head_dim]
    cache_loc: torch.Tensor,  # [1, batch_sum_seq_len]
    q_lens: torch.Tensor,  # [batch_num, 1]
    rope_head_dim: int = 64,
    quant_block: int = 64,
):
    """
    bs * 448 fp8 nope + bs * 7 scale (1 pad) + bs * 64 bf16 rope
    """
    nope_fp8, nope_scale = torch.ops.rpu.act_quant_op(
        kv[:, :, :-rope_head_dim], quant_block, scale_dtype=torch.float8_e8m0fnu
    )

    # act_quant_op 返回的 scale 会丢掉 batch 维（[bs,seq,nb] -> [bs*seq,nb]），按 nope_fp8 的 batch/seq 补回
    nope_scale = nope_scale.reshape(nope_fp8.shape[0], nope_fp8.shape[1], -1)
    pad_shape = nope_fp8.shape[:-1] + (1,)
    nope_scale_pad = torch.zeros(pad_shape, dtype=torch.uint8)

    rope_uint8 = kv[:, :, -rope_head_dim:].view(torch.uint8)
    nope_scale_with_pad = torch.cat(
        [nope_scale.view(torch.uint8), nope_scale_pad], dim=-1
    )

    _, slot_num, head_dim = kv.shape
    num_blocks, kv_cache_block_size, cache_head_dim = kv_cache.shape
    kv_block_stride = kv_cache_block_size * cache_head_dim
    nope_head_dim = head_dim - rope_head_dim
    scale_dim = nope_head_dim // quant_block + 1
    # print(nope_scale_with_pad.shape)
    # print(cache_loc)

    kv_block_idx = cache_loc // kv_cache_block_size
    kv_pos_in_block = cache_loc % kv_cache_block_size

    cache_block_offset = kv_block_idx * kv_block_stride
    nope_offset = cache_block_offset + kv_pos_in_block * nope_head_dim

    scale_offset = (
        cache_block_offset
        + kv_cache_block_size * nope_head_dim
        + kv_pos_in_block * scale_dim
    )

    rope_offset = (
        cache_block_offset
        + kv_cache_block_size * nope_head_dim
        + kv_cache_block_size * scale_dim
        + kv_pos_in_block * rope_head_dim * 2
    )

    kv_cache = kv_cache.view(-1)

    for i in range(slot_num):
        nope_off = nope_offset[0, i]
        scale_off = scale_offset[0, i]
        rope_off = rope_offset[0, i]

        kv_cache[nope_off : nope_off + nope_head_dim] = nope_fp8.view(torch.uint8)[
            0, i
        ].view(-1)
        kv_cache[scale_off : scale_off + scale_dim] = nope_scale_with_pad[0, i].view(-1)
        kv_cache[rope_off : rope_off + rope_head_dim * 2] = rope_uint8[0, i].reshape(-1)

    # nope_indices = (nope_offset.unsqueeze(-1) + torch.arange(nope_head_dim)).view(-1)
    # scale_indices = (scale_offset.unsqueeze(-1) + torch.arange(scale_dim)).view(-1)
    # rope_indices = (rope_offset.unsqueeze(-1) + torch.arange(rope_head_dim * 2)).view(-1)

    #

    # kv_cache[nope_indices] = nope_fp8.view(torch.uint8).view(-1)
    # kv_cache[scale_indices] = nope_scale_with_pad.view(-1)
    # kv_cache[rope_indices] = rope_uint8.reshape(-1)

    # kv_combined = torch.cat([nope_fp8.view(torch.uint8),
    #                          nope_scale.view(torch.uint8),
    #                          nope_scale_pad,
    #                          rope_uint8], dim=-1)

    kv_cache = kv_cache.reshape(num_blocks, kv_cache_block_size, cache_head_dim)

    return kv_cache


@impl(m, "quant_v4_kv_insert_op", "CompositeExplicitAutograd")
def quant_v4_kv_insert_op(kv_cache, kv, cache_loc, rope_head_dim=64, quant_block=64):
    return _quant_v4_kv_insert(kv_cache, kv, cache_loc, rope_head_dim, quant_block)


@register_fake("rpu::quant_v4_kv_insert_op")
def quant_v4_kv_insert_op_meta(
    kv_cache, kv, cache_loc, rope_head_dim=64, quant_block=64
):
    if _REGISTER_FAKE_SHAPE_ONLY:
        return kv_cache
    return _quant_v4_kv_insert(kv_cache, kv, cache_loc, rope_head_dim, quant_block)
