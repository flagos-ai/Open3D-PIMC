# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import os
import torch
import torch.nn.functional as F
from torch.library import Library, impl, register_fake
import numpy as np

m = Library("rpu", "DEF")
_REGISTER_FAKE_SHAPE_ONLY = os.getenv("TORCH_MLIR_REGISTER_FAKE_SHAPE_ONLY", "0") == "1"

m.define(
    "linear_w8a8(Tensor input, Tensor weight, Tensor input_scale, Tensor output_scale, Tensor? zero_point=None, Tensor? zp_sum=None, Tensor? bias=None) -> Tensor"
)


@impl(m, "linear_w8a8", "CompositeExplicitAutograd")
def linear_w8a8(
    input, weight, input_scale, output_scale, zero_point=None, zp_sum=None, bias=None
):
    bits = 8  # w8a8
    device = input.device
    fdtype = input.dtype
    psum_dtype = torch.bfloat16
    qdtype = torch.float32

    quant_max = 2 ** (bits - 1) - 1
    quant_min = -quant_max - 1

    if zero_point is not None:
        input_int8 = torch.clamp(
            torch.round(input * input_scale.to(device) + zero_point.to(device)),
            quant_min,
            quant_max,
        )
    else:
        input_int8 = torch.clamp(
            torch.round(input * input_scale.to(device)), quant_min, quant_max
        )

    psum = F.linear(input_int8.to(qdtype), weight.to(qdtype).to(device)).to(psum_dtype)

    if zp_sum is not None:
        psum = psum - zp_sum.to(device)

    o_float = psum * output_scale.to(device)
    o_float = o_float.to(fdtype)

    if bias is not None:
        o_float = o_float + bias.to(fdtype).to(device)

    return o_float


@register_fake("rpu::linear_w8a8")
def linear_w8a8_meta(
    input, weight, input_scale, output_scale, zero_point=None, zp_sum=None, bias=None
):
    if _REGISTER_FAKE_SHAPE_ONLY:
        out_features = weight.shape[0]
        return torch.empty(
            (*input.shape[:-1], out_features), device=input.device, dtype=input.dtype
        )
    result = linear_w8a8(
        input, weight, input_scale, output_scale, zero_point, zp_sum, bias
    )
    return result


# Copied from https://github.com/IST-DASLab/marlin/pull/1
def _unpack_weight(qweight, qzeros, weight_width=4, row=False):
    # Unpack 4-bit values and interpret them as signed integers
    assert weight_width in [4, 8], "weight only support 4 or 8."
    compress_ratio = int(32 / weight_width)
    if row:
        unpacked_shape = (qweight.shape[0] * compress_ratio, qweight.shape[1])
        idx_list = list(range(qweight.shape[0]))
    else:
        unpacked_shape = (qweight.shape[0], qweight.shape[1] * compress_ratio)
        idx_list = list(range(qweight.shape[1]))

    unpacked_weights = torch.zeros(
        unpacked_shape,
        dtype=torch.int8,
        device=qweight.device,
        requires_grad=False,
    )

    unpacked_zeros = torch.zeros(
        (qzeros.shape[0], qzeros.shape[1] * compress_ratio),
        dtype=torch.int8,
        device=qzeros.device,
        requires_grad=False,
    )

    if weight_width == 4:
        mask = 0xF
    elif weight_width == 8:
        mask = 0xFF
    else:
        raise ValueError("weight_width must be 4 or 8")

    for i in range(compress_ratio):
        idx = (np.array(idx_list) * compress_ratio + i).tolist()
        if row:
            unpacked_weights[idx, :] = ((qweight >> (weight_width * i)) & mask).to(
                torch.int8
            )
        else:
            unpacked_weights[:, idx] = ((qweight >> (weight_width * i)) & mask).to(
                torch.int8
            )

    idx_list = list(range(qzeros.shape[1]))
    for i in range(compress_ratio):
        idx = (np.array(idx_list) * compress_ratio + i).tolist()
        unpacked_zeros[:, idx] = ((qzeros >> (weight_width * i)) & mask).to(torch.int8)

    return unpacked_weights, unpacked_zeros, compress_ratio


def dequantize_weight(
    qweight, qzeros, scales, weight_width=4, dtype=torch.float16, row=False
):
    is_dtensor = False
    device_mesh = None
    placements = None
    if hasattr(qweight, "to_local"):
        is_dtensor = True
        device_mesh = qweight.device_mesh
        placements = qweight.placements
        qweight = qweight.to_local()
        qweight = qweight.view(torch.int32)

    if hasattr(qzeros, "to_local"):
        qzeros = qzeros.to_local()
        qzeros = qzeros.view(torch.int32)
    if hasattr(scales, "to_local"):
        scales = scales.to_local()

    unpacked_qweight, unpacked_qzeros, compress_ratio = _unpack_weight(
        qweight, qzeros, weight_width, row
    )
    group_size = unpacked_qweight.shape[0] // scales.shape[0]
    scales = scales.repeat_interleave(group_size, dim=0)
    unpacked_qzeros = unpacked_qzeros.repeat_interleave(group_size, dim=0)
    unpacked_dqweight = (
        unpacked_qweight.to(dtype) - unpacked_qzeros.to(dtype)
    ) * scales
    if is_dtensor:
        from torch.distributed.tensor import DTensor

        unpacked_dqweight = DTensor.from_local(
            unpacked_dqweight, device_mesh=device_mesh, placements=placements
        )

    return unpacked_dqweight, group_size, compress_ratio


def get_weight(qweight, bias, qzeros, scales, bits, fdtype):
    if qweight.dim() == 4:
        # [n, c, cin, cout/cr] -> [cin, cout / cr] -> [cin, cout]
        n, channel, cin, _ = qweight.shape
        weight, _, _ = dequantize_weight(
            qweight.reshape(-1, qweight.size(-1)),
            qzeros.reshape(-1, qzeros.size(-1)),
            scales.reshape(-1, scales.size(-1)),
            bits,
            dtype=fdtype,
            row=False,
        )
        # [cin, cout] -> [n, c, cin, cout]
        weight = weight.reshape(n, channel, cin, -1)
    else:
        weight, _, _ = dequantize_weight(
            qweight, qzeros, scales, bits, dtype=fdtype, row=False
        )
    return weight


m.define(
    "linear_w8a16(Tensor input, Tensor qweight, Tensor qzeros, Tensor scales, Tensor? bias=None, bool transpose=False) -> Tensor"
)


@impl(m, "linear_w8a16", "CompositeExplicitAutograd")
def linear_w8a16(input, qweight, qzeros, scales, bias=None, transpose=False):
    device = input.device
    fdtype = input.dtype
    bits = 8  # w8a16

    weight = get_weight(qweight, bias, qzeros, scales, bits, fdtype).to(device)
    if transpose:
        weight = weight.transpose(-2, -1)

    o_float = torch.matmul(input.to(fdtype), weight.to(fdtype))

    if bias is not None:
        o_float = o_float + bias.to(fdtype).to(device)

    return o_float


@register_fake("rpu::linear_w8a16")
def linear_w8a16_meta(input, qweight, qzeros, scales, bias=None, transpose=False):
    if _REGISTER_FAKE_SHAPE_ONLY:
        compress_ratio = 4
        out_features = (
            qweight.shape[-2] if transpose else qweight.shape[-1] * compress_ratio
        )
        return input.new_empty((*input.shape[:-1], out_features))
    result = linear_w8a16(input, qweight, qzeros, scales, bias, transpose)
    return result


m.define(
    "expert_mlp_quant_op(Tensor input, Tensor expert_id, \
         Tensor? in_zeros, Tensor? in_scales,\
         Tensor up_qweights, Tensor up_scales, \
         Tensor gate_qweights, Tensor gate_scales,\
         Tensor down_qweights, Tensor down_zeros, Tensor down_scales,\
         int expert_total_num, int expert_select_num, Tensor? up_zeros=None, Tensor? gate_zeros=None, float? swiglu_limit=0.0) -> Tensor"
)


def _expert_mlp_quant(
    input: torch.Tensor,  # [batch, seq_len, hidden_size]
    expert_id: torch.Tensor,  # [batch, seq_len, expert_select_num]
    in_zeros: torch.Tensor,
    in_scales: torch.Tensor,
    up_qweights: torch.Tensor,
    up_scales: torch.Tensor,
    gate_qweights: torch.Tensor,
    gate_scales: torch.Tensor,
    down_qweights: torch.Tensor,
    down_zeros: torch.Tensor,
    down_scales: torch.Tensor,
    expert_total_num: int,
    expert_select_num: int,
    up_zeros=None,
    gate_zeros=None,
    swiglu_limit=0.0,
) -> torch.Tensor:
    batch, seq_len, hidden_size = input.shape
    # Flatten batch and sequence dimensions
    input_flat = input.reshape(-1, hidden_size)  # [batch*seq_len, hidden_size]
    expert_id_flat = expert_id.reshape(
        -1, expert_select_num
    )  # [batch*seq_len, expert_select_num]

    if not torch.all(down_zeros == 0):
        down_zeros = torch.zeros_like(down_zeros)

    # Pre-dequantize down projection weights: [E, I, H] -> [E, H, I] for F.linear
    E, I, H = down_qweights.shape
    down_weights_fp = get_weight(
        down_qweights.reshape(-1, H),
        None,
        down_zeros.reshape(-1, down_zeros.size()[-1]),
        down_scales.reshape(-1, down_scales.size()[-1]),
        8,
        input.dtype,
    )
    down_weights_fp = down_weights_fp.view(E, I, -1).transpose(1, 2)

    # Output buffer
    output = torch.zeros(
        batch * seq_len,
        expert_select_num,
        hidden_size,
        dtype=torch.bfloat16,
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

        # Forward pass: down_proj(silu(gate_proj(x)) * up_proj(x))
        up_out = torch.ops.rpu.linear_w8a8(
            token_inputs,
            up_qweights[expert_idx],
            in_scales,
            up_scales[expert_idx],
            in_zeros,
            up_zeros[expert_idx] if up_zeros is not None else None,
        )

        gate_out = torch.ops.rpu.linear_w8a8(
            token_inputs,
            gate_qweights[expert_idx],
            in_scales,
            gate_scales[expert_idx],
            in_zeros,
            gate_zeros[expert_idx] if gate_zeros is not None else None,
        )
        if swiglu_limit > 0:
            up_out = torch.clamp(up_out, min=-swiglu_limit, max=swiglu_limit)
            gate_out = torch.clamp(gate_out, max=swiglu_limit)
        # SiLU activation
        gate_out = gate_out * torch.sigmoid(gate_out)
        # up * gate
        expert_out = gate_out * up_out
        # down gemm
        expert_out = F.linear(expert_out, down_weights_fp[expert_idx])
        output[token_indices, expert_positions] = expert_out

    # [B*S, K, H] → [B, S, K, H]
    output = output.reshape(batch, seq_len, expert_select_num, hidden_size)
    # [B, S, K, H] → [B, S*K, H]
    output = output.reshape(batch, seq_len * expert_select_num, hidden_size)

    return output


@impl(m, "expert_mlp_quant_op", "CompositeExplicitAutograd")
def expert_mlp_quant_op(
    input,
    expert_id,
    in_zeros,
    in_scales,
    up_qweights,
    up_scales,
    gate_qweights,
    gate_scales,
    down_qweights,
    down_zeros,
    down_scales,
    expert_total_num,
    expert_select_num,
    up_zeros=None,
    gate_zeros=None,
    swiglu_limit=0.0,
):
    return _expert_mlp_quant(
        input,
        expert_id,
        in_zeros,
        in_scales,
        up_qweights,
        up_scales,
        gate_qweights,
        gate_scales,
        down_qweights,
        down_zeros,
        down_scales,
        expert_total_num,
        expert_select_num,
        up_zeros,
        gate_zeros,
        swiglu_limit,
    )


@register_fake("rpu::expert_mlp_quant_op")
def expert_mlp_quant_op_meta(
    input,
    expert_id,
    in_zeros,
    in_scales,
    up_qweights,
    up_scales,
    gate_qweights,
    gate_scales,
    down_qweights,
    down_zeros,
    down_scales,
    expert_total_num,
    expert_select_num,
    up_zeros=None,
    gate_zeros=None,
    swiglu_limit=0.0,
):
    assert input.dim() == 3, "input must be [B, S, H]"
    assert expert_id.dim() == 3, "expert_id must be [B, S, K]"

    B, S, H = input.shape
    K = expert_id.shape[2]

    # 输出 shape: [B, S*K, H]
    return input.new_empty((B, S * K, H)).to(torch.bfloat16)
