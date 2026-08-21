# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import math
import os
import torch
from torch import nn
from torch.library import Library, impl, register_fake
from typing import Union, Tuple, Optional
import torch.nn.functional as F
from .tx_quant_ops import *
from .tx_fp8_ops import *
from typing import Tuple

# m = Library("rpu", "DEF")
_REGISTER_FAKE_SHAPE_ONLY = os.getenv("TORCH_MLIR_REGISTER_FAKE_SHAPE_ONLY", "0") == "1"


m.define("softmax_f32_op(Tensor tensor, int dim) -> Tensor")


@impl(m, "softmax_f32_op", "CompositeExplicitAutograd")
def softmax_f32_op(tensor, dim):
    src_dtype = tensor.dtype
    tensor = tensor.to(torch.float)
    return torch.nn.functional.softmax(tensor, dtype=torch.float, dim=dim).to(src_dtype)


@register_fake("rpu::softmax_f32_op")
def softmax_f32_op_meta(tensor, dim):
    return softmax_f32_op(tensor, dim)


m.define("reshape_op(Tensor tensor, int[] target_shape, int dyn_axis = 6) -> Tensor")


@impl(m, "reshape_op", "CompositeExplicitAutograd")
def reshape_op(tensor, target_shape, dyn_axis=6):
    return tensor.reshape(target_shape)


@register_fake("rpu::reshape_op")
def reshape_op_meta(tensor, target_shape, dyn_axis=6):
    return tensor.reshape(target_shape)


m.define("matrix_inv_op(Tensor attn) -> Tensor")


@impl(m, "matrix_inv_op", "CompositeExplicitAutograd")
def matrix_inv_op(attn):
    chunk_size = attn.shape[-1]
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    return attn


@register_fake("rpu::matrix_inv_op")
def matrix_inv_op_meta(attn):
    result = matrix_inv_op(attn)
    return result


m.define(
    "rms_norm_op(Tensor x, Tensor? w=None, float v=1e-6, float bias = 0.) -> Tensor"
)


@impl(m, "rms_norm_op", "CompositeExplicitAutograd")
def rms_norm_op(x, w=None, v=1e-6, bias=0.0):
    input_dtype = x.dtype
    x = x.to(torch.float32)
    variance = x.pow(2).mean(-1, keepdim=True)
    hidden_states = x * torch.rsqrt(variance + v)

    if w is not None:
        if bias != 0.0:
            w = bias + w.float()
        return (w * hidden_states).to(input_dtype)
    return hidden_states.to(input_dtype)


@register_fake("rpu::rms_norm_op")
def rms_norm_op_meta(x, w=None, v=1e-6, bias=0.0):
    if _REGISTER_FAKE_SHAPE_ONLY:
        return torch.empty(x.shape, device=x.device, dtype=x.dtype)
    result = rms_norm_op(x, w, v, bias)
    return result


m.define("split_op(Tensor tensor, int slice_size, int dim) -> Tensor[]")


@impl(m, "split_op", "CompositeExplicitAutograd")
def split_op(tensor, slice_size, dim):
    return torch.split(tensor, slice_size, dim)


@register_fake("rpu::split_op")
def split_op_meta(tensor, slice_size, dim):
    if _REGISTER_FAKE_SHAPE_ONLY:
        if dim < 0:
            dim = dim + tensor.dim()
        dim_size = tensor.shape[dim]
        if slice_size <= 0:
            raise ValueError("slice_size must be > 0")
        if dim < -tensor.dim() or dim >= tensor.dim():
            raise IndexError("dim out of range")
        if not isinstance(dim_size, int):
            return [torch.empty(tensor.shape, device=tensor.device, dtype=tensor.dtype)]
        num_chunks = (dim_size + slice_size - 1) // slice_size
        results = []
        for i in range(num_chunks):
            chunk = min(slice_size, dim_size - i * slice_size)
            out_shape = list(tensor.shape)
            out_shape[dim] = chunk
            results.append(
                torch.empty(tuple(out_shape), device=tensor.device, dtype=tensor.dtype)
            )
        return results
    result = split_op(tensor, slice_size, dim)
    return result


m.define(
    "combine_expert_op(Tensor x, Tensor exp_weight, int expert_select_num) -> Tensor"
)


@impl(m, "combine_expert_op", "CompositeExplicitAutograd")
def combine_expert_op(x, exp_weight, expert_select_num):
    input_dtype = x.dtype
    bs, seq_len, exp_num = exp_weight.shape
    x = x.to(torch.float32).view(bs, seq_len, exp_num, -1)
    exp_weight = exp_weight.to(torch.float32).view(bs, seq_len, exp_num, 1)
    return torch.sum(x * exp_weight, dim=2).to(input_dtype)


@register_fake("rpu::combine_expert_op")
def combine_expert_op_meta(x, exp_weight, expert_select_num):
    if _REGISTER_FAKE_SHAPE_ONLY:
        bs, seq_len, exp_num = exp_weight.shape
        hidden = x.numel() // (bs * seq_len * exp_num)
        return torch.empty((bs, seq_len, hidden), device=x.device, dtype=x.dtype)
    result = combine_expert_op(x, exp_weight, expert_select_num)
    return result


m.define("reduce_sum_op(Tensor[] tensor_list, int tensor_size) -> Tensor")


@impl(m, "reduce_sum_op", "CompositeExplicitAutograd")
def reduce_sum_op(tensor_list, tensor_size):
    if len(tensor_list) is not tensor_size:
        raise ValueError("Inconsistent number of tensors")

    # output = tensor_list[0].clone
    # for tensor in tensor_list[1:]:
    #     output += tensor
    # return output
    # return sum(tensor_list)
    return torch.stack(tensor_list).sum(dim=0)


@register_fake("rpu::reduce_sum_op")
def reduce_sum_op_meta(tesnor_list, tensor_size):
    if _REGISTER_FAKE_SHAPE_ONLY:
        t0 = tesnor_list[0]
        return torch.empty(t0.shape, device=t0.device, dtype=t0.dtype)
    result = reduce_sum_op(tesnor_list, tensor_size)
    return result


m.define("all_gather_op(Tensor[] tensor_list, int dim) -> Tensor")


@impl(m, "all_gather_op", "CompositeExplicitAutograd")
def all_gather_op(tensor_list, dim):
    return torch.cat(tensor_list, axis=dim)


@register_fake("rpu::all_gather_op")
def all_gather_op_meta(tesnor_list, dim):
    if _REGISTER_FAKE_SHAPE_ONLY:
        t0 = tesnor_list[0]
        if dim < 0:
            dim = dim + t0.dim()
        out_shape = list(t0.shape)
        out_dim = 0
        for t in tesnor_list:
            out_dim += t.shape[dim]
        out_shape[dim] = out_dim
        return torch.empty(tuple(out_shape), device=t0.device, dtype=t0.dtype)
    result = all_gather_op(tesnor_list, dim)
    return result


m.define("reduce_scatter_op(Tensor[] tensor_list, int tp_size, int dim) -> Tensor")


@impl(m, "reduce_scatter_op", "CompositeExplicitAutograd")
def reduce_scatter_op(tensor_list, tp_size, dim):
    stacked = torch.stack(tensor_list, dim=0)
    summed = stacked.sum(dim=0)
    return torch.stack(torch.chunk(summed, tp_size, dim=dim), dim=0)


@register_fake("rpu::reduce_scatter_op")
def reduce_scatter_op_meta(tensor_list, tp_size, dim):
    if _REGISTER_FAKE_SHAPE_ONLY:
        t0 = tensor_list[0]
        if dim < 0:
            dim = dim + t0.dim()
        shard_shape = list(t0.shape)
        shard_shape[dim] = shard_shape[dim] // len(tensor_list)
        out_shape = [len(tensor_list)] + shard_shape
        return torch.empty(tuple(out_shape), device=t0.device, dtype=t0.dtype)
    result = reduce_scatter_op(tensor_list, tp_size, dim)
    return result


m.define("bind2sync_op(Tensor[] inputs) -> Tensor")


@impl(m, "bind2sync_op", "CompositeExplicitAutograd")
def bind2sync_op(inputs):
    return inputs[0]


@register_fake("rpu::bind2sync_op")
def bind2sync_op_meta(inputs):
    result = bind2sync_op(inputs)
    return result


m.define("apply_rotary_pos_op(Tensor x, Tensor cos, Tensor sin) -> Tensor")


def _rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


@impl(m, "apply_rotary_pos_op", "CompositeExplicitAutograd")
def apply_rotary_pos_op(x, cos, sin):
    input_dtype = x.dtype
    hidden_states = (x * cos) + (_rotate_half(x) * sin)
    # x = x.unsqueeze(1)  # [bs, 1, seq_len, dim]
    return hidden_states.to(input_dtype)


@register_fake("rpu::apply_rotary_pos_op")
def apply_rotary_pos_op_meta(x, cos, sin):
    if _REGISTER_FAKE_SHAPE_ONLY:
        return torch.empty(x.shape, device=x.device, dtype=x.dtype)
    result = apply_rotary_pos_op(x, cos, sin)
    return result


m.define(
    "narrow_op(Tensor x, int dim, Tensor start, Tensor length, Tensor stride) -> Tensor"
)


@impl(m, "narrow_op", "CompositeExplicitAutograd")
def narrow_op(x, dim, start, length, stride):
    output = torch.narrow(x, dim=dim, start=start[0], length=length)
    return output


@register_fake("rpu::narrow_op")
def narrow_op_meta(x, dim, start, length, stride):
    return x


def _make_causal_mask(
    mask_shape: torch.Size, dtype: torch.dtype, device: torch.device, start_pos: int = 0
):
    """
    Make causal mask used for bi-directional self-attention.
    output shape: [bsz, 1, tgt_seq_len, src_seq_len]
    """
    tgt_seq_len, src_seq_len = mask_shape
    mask = torch.full((tgt_seq_len, src_seq_len), torch.finfo(dtype).min, device=device)

    mask_cond = torch.arange(mask.size(-1), device=device)

    for i in range(tgt_seq_len):
        mask[i].masked_fill_(mask_cond < start_pos + i + 1, 0)
    mask = mask.to(dtype)

    return mask[None, None, :, :]


# def _make_causal_mask(
#         input_ids_shape: torch.Size, dtype: torch.dtype, device: torch.device, past_key_values_length: int = 0
# ):
#     """
#     Make causal mask used for bi-directional self-attention.
#     """
#     bsz, tgt_len = input_ids_shape
#     mask = torch.full((tgt_len, tgt_len), torch.finfo(dtype).min, device=device)
#     mask_cond = torch.arange(mask.size(-1), device=device)
#     mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
#     mask = mask.to(dtype)

#     if past_key_values_length > 0:
#         mask = torch.cat([torch.zeros(tgt_len, past_key_values_length, dtype=dtype, device=device), mask], dim=-1)
#     return mask[None, None, :, :].expand(bsz, 1, tgt_len, tgt_len + past_key_values_length)


def _repeat_kv(hidden_states: torch.Tensor, num_heads: int) -> torch.Tensor:

    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if num_key_value_heads == num_heads:
        return hidden_states
    else:
        n_rep = num_heads // num_key_value_heads

    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


m.define(
    "attention_forward_op(Tensor query, Tensor key, Tensor value, int start, float scale) -> Tensor"
)


def _attention_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    start_pos: int,
    scale_value: float,
) -> torch.Tensor:
    """
    query: [bs, num_attention_heads, q_len, head_dim]
    key: [bs, num_key_value_heads, seq_len, head_dim]
    value: [bs, num_key_value_heads, seq_len, head_dim]
    """

    seq_len = query.shape[2] + start_pos
    num_heads = query.shape[1]

    key = key[:, :, :seq_len, :]
    value = value[:, :, :seq_len, :]

    key = _repeat_kv(key, num_heads)
    value = _repeat_kv(value, num_heads)

    attn_weights = torch.matmul(query, key.transpose(2, 3)) * scale_value

    causal_mask = _make_causal_mask(
        (attn_weights.shape[2], attn_weights.shape[3]),
        dtype=attn_weights.dtype,
        device=attn_weights.device,
        start_pos=start_pos,
    )

    attn_weights = attn_weights + causal_mask

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(
        query.dtype
    )
    attn_output = torch.matmul(attn_weights, value)
    attn_output = attn_output.transpose(
        1, 2
    ).contiguous()  # [bs, q_len, num_attention_heads, head_dim]

    attn_output = attn_output.reshape(
        attn_output.shape[0], attn_output.shape[1], -1
    ).contiguous()  # [bs, q_len, num_attention_heads * head_dim]
    return attn_output


@impl(m, "attention_forward_op", "CompositeExplicitAutograd")
def attention_forward_op(query, key, value, start, scale):

    return _attention_forward(query, key, value, start, scale)


@register_fake("rpu::attention_forward_op")
def attention_forward_op_meta(query, key, value, start, scale):
    result = attention_forward_op(query, key, value, start, scale)
    return result


m.define("transpose_head_op(Tensor data, int head_dim) -> Tensor")


def _transpose_head(
    data: torch.Tensor,
    head_dim: int,
) -> torch.Tensor:
    if data.dim() == 2:
        seq_len, _ = data.size()
        return data.view(1, seq_len, -1, head_dim).transpose(1, 2)
    if data.dim() == 3:
        bsz, seq_len, _ = data.size()
        return data.view(bsz, seq_len, -1, head_dim).transpose(1, 2)


@impl(m, "transpose_head_op", "CompositeExplicitAutograd")
def transpose_head_op(data, head_dim):

    return _transpose_head(data, head_dim)


@register_fake("rpu::transpose_head_op")
def transpose_head_op_meta(data, head_dim):
    if _REGISTER_FAKE_SHAPE_ONLY:
        if data.dim() == 2:
            bsz = 1
            seq_len = data.shape[0]
            last = data.shape[1]
        else:
            bsz = data.shape[0]
            seq_len = data.shape[1]
            last = data.shape[2]
        num_heads = last // head_dim
        return torch.empty(
            (bsz, num_heads, seq_len, head_dim), device=data.device, dtype=data.dtype
        )
    result = transpose_head_op(data, head_dim)
    return result


m.define(
    "scatter_update_op(Tensor data, Tensor indices, Tensor updates, int axis) -> (Tensor)"
)


def _scatter_update(
    data: torch.Tensor, indices: torch.Tensor, updates: torch.Tensor, axis: int
) -> torch.Tensor:
    # assert indices.min() >= 0 and indices.max() < data.size(axis)

    slices = []
    for dim in range(data.dim()):
        if dim == axis:
            slices.append(indices)
        else:
            slices.append(slice(None))

    data[tuple(slices)] = updates
    return data


@impl(m, "scatter_update_op", "CompositeExplicitAutograd")
def scatter_update_op(data, indices, updates, axis):

    return _scatter_update(data, indices, updates.clone(), axis)


@register_fake("rpu::scatter_update_op")
def scatter_update_op_meta(data, indices, updates, axis):
    result = scatter_update_op(data, indices, updates, axis)
    return result


m.define("gather_cache_op(Tensor data, Tensor indices, int axis) -> Tensor")


def _gather_cache(data: torch.Tensor, indices: torch.Tensor, axis: int) -> torch.Tensor:
    # assert indices.min() >= 0 and indices.max() < data.size(axis)
    if indices.dim() == 2:
        indices = indices.flatten()
    slices = []
    for dim in range(data.dim()):
        if dim == axis:
            slices.append(indices)
        else:
            slices.append(slice(None))
    return data[tuple(slices)]


@impl(m, "gather_cache_op", "CompositeExplicitAutograd")
def gather_cache_op(data, indices, axis):
    return _gather_cache(data, indices, axis)


@register_fake("rpu::gather_cache_op")
def gather_cache_op_meta(data, indices, axis):
    result = gather_cache_op(data, indices, axis)
    return result


m.define("paged_attention_op(Tensor query_states, Tensor key_states, \
         Tensor value_states, Tensor block_tables, Tensor context_lens, \
         Tensor q_lens, float scale_value, int mask_mode = 0) -> Tensor")


def _make_paged_mask(
    mask_shape: torch.Size,
    dtype: torch.dtype,
    device: torch.device,
    q_start_pos: int = 0,
    k_start_pos: int = 0,
    mask_mode: int = 0,
    alibi_slopes: Optional[torch.Tensor] = None,
    win: int = None,
):
    """
    Make causal mask used for bi-directional self-attention.
    output shape: [1, tgt_seq_len, src_seq_len]
    """
    # tgt_seq_len, src_seq_len = mask_shape
    mask = torch.full(
        mask_shape, torch.finfo(dtype).min, device=device, dtype=torch.float32
    )

    mask_cond = torch.arange(mask.size(-1), device=device) + k_start_pos

    for i in range(mask_shape[0]):
        mask[i].masked_fill_(mask_cond < q_start_pos + i + 1, 0)
    if win is not None:
        for i in range(mask_shape[0]):
            mask[i].masked_fill_(
                mask_cond < q_start_pos + i + 1 - win, torch.finfo(dtype).min
            )
    mask = mask.to(dtype)

    if mask_mode == 0:
        return mask[None, :, :]

    elif (mask_mode & 0xFF) == 1:
        q_len, kv_len = mask_shape
        if alibi_slopes is None:
            raise ValueError("alibi slopes must be provided for ALIBI mask")

        alibi_slopes = alibi_slopes.to(device)
        #  print(f"{alibi_slopes=}")
        q_positions = torch.arange(q_len, device=device) + q_start_pos
        k_positions = torch.arange(kv_len, device=device) + k_start_pos
        distance = q_positions[:, None] - k_positions[None, :]

        alibi_bias = -alibi_slopes[:, None, None] * distance.unsqueeze(0)
        return alibi_bias + mask[None, :, :]
    else:
        raise ValueError("unsupport mask mode")


def _repeat_paged_kv(hidden_states: torch.Tensor, num_heads: int) -> torch.Tensor:
    num_key_value_heads, block_size, head_dim = hidden_states.shape

    if num_key_value_heads == num_heads:
        return hidden_states

    n_rep = num_heads // num_key_value_heads

    hidden_states = hidden_states[:, None, :, :].expand(
        num_key_value_heads, n_rep, block_size, head_dim
    )
    return hidden_states.reshape(-1, block_size, head_dim)


_alibi_slopes_cache = {}


def _get_alibi_slopes(num_heads: int, tp_rank: int, tp_size: int) -> torch.Tensor:
    total_num_heads = tp_size * num_heads
    if total_num_heads not in _alibi_slopes_cache:
        closest_power_of_2 = 2 ** math.floor(math.log2(total_num_heads))
        base = torch.tensor(
            2 ** (-(2 ** -(math.log2(closest_power_of_2) - 3))),
            dtype=torch.float32,
        )
        powers = torch.arange(1, 1 + closest_power_of_2, dtype=torch.int32)
        slopes = torch.pow(base, powers)

        if closest_power_of_2 != total_num_heads:
            extra_base = torch.tensor(
                2 ** (-(2 ** -(math.log2(2 * closest_power_of_2) - 3))),
                dtype=torch.float32,
            )
            num_remaining_heads = min(
                closest_power_of_2, total_num_heads - closest_power_of_2
            )
            extra_powers = torch.arange(
                start=1, end=1 + 2 * num_remaining_heads, step=2, dtype=torch.int32
            )
            slopes = torch.cat([slopes, torch.pow(extra_base, extra_powers)], dim=0)
        _alibi_slopes_cache[total_num_heads] = slopes
    alibi_slopes = _alibi_slopes_cache[total_num_heads]
    return alibi_slopes[tp_rank * num_heads : (tp_rank + 1) * num_heads]


def _paged_attention(
    query_states: torch.Tensor,  # [1, num_attention_heads, q_len, head_dim]
    key_states: torch.Tensor,  # [num_blocks, num_heads, block_size, head_dim]
    value_states: torch.Tensor,  # [num_blocks, num_heads, block_size, head_dim]
    block_tables: torch.Tensor,  # [batch_num, max_num_blocks_per_seq]
    context_lens: torch.Tensor,  # [batch_num, 1]
    q_lens: torch.Tensor,  # [batch_num, 1]
    scale_value: float,
    mask_mode: int = 0,
) -> torch.Tensor:  # [1, q_len, num_attention_heads * head_dim]
    query_states = query_states[0]
    context_lens = context_lens.flatten()
    q_lens = q_lens.flatten()

    batch_num = block_tables.shape[0]
    sum_q_len = query_states.shape[1]
    q_block_size = 128
    num_heads = query_states.shape[0]
    context_lens = context_lens - q_lens
    alibi_slopes = None
    if (mask_mode & 0xFF) == 1:
        tp_rank = (mask_mode & (0xFF << 8)) >> 8
        tp_size = (mask_mode & (0xFF << 16)) >> 16
        alibi_slopes = _get_alibi_slopes(num_heads, tp_rank, tp_size)

    q_start_loc = 0
    for b in range(batch_num):
        q_len = q_lens[b]
        q_start = context_lens[b]  # absolute offset of query

        for start in range(q_start_loc, q_start_loc + q_len, q_block_size):
            end = min(start + q_block_size, q_len) + q_start_loc
            q_end = end + q_start
            query_slice = (slice(None), slice(start, end), slice(None))
            query_block = query_states[query_slice]

            m = torch.full(
                (query_block.shape[0], query_block.shape[1]),
                float("-inf"),
                dtype=query_block.dtype,
                device=query_block.device,
            )

            l = torch.zeros(
                (query_block.shape[0], query_block.shape[1]),
                dtype=query_block.dtype,
                device=query_block.device,
            )

            o = torch.zeros(
                (query_block.shape[0], query_block.shape[1], query_block.shape[2]),
                dtype=query_block.dtype,
                device=query_block.device,
            )

            for block_index in range(block_tables.shape[1]):
                k_start = block_index * key_states.shape[2]
                block_id = block_tables[b, block_index].item()

                if 0 == block_id:  # block[0] is used to pad block_tables
                    break

                if q_end <= k_start:
                    break

                kv_slices = (block_id, slice(None), slice(None), slice(None))
                key_block = _repeat_paged_kv(key_states[kv_slices], num_heads)
                value_block = _repeat_paged_kv(value_states[kv_slices], num_heads)

                si = torch.einsum(
                    "n h w, n c w -> n h c",
                    query_block,  # .to(key_block.dtype),
                    key_block,
                )
                si = si * scale_value

                q_start_pos = start - q_start_loc + q_start
                causal_mask = _make_paged_mask(
                    (si.shape[1], si.shape[2]),
                    si.dtype,
                    si.device,
                    q_start_pos,
                    k_start,
                    mask_mode,
                    alibi_slopes,
                )

                si = si + causal_mask

                mi = torch.maximum(m, si.max(dim=2).values)

                p = torch.exp(si - mi.unsqueeze(2)).to(value_block.dtype)
                li = p.sum(dim=2)

                alpha = torch.exp(m - mi)

                l = l * alpha + li
                vp = torch.einsum("n h w, n w c -> n h c", p, value_block)

                o = o * alpha.unsqueeze(2) + vp
                m = mi

            query_states[query_slice] = o / l.unsqueeze(2)

        q_start_loc += q_len
    return query_states.transpose(0, 1).reshape(1, sum_q_len, -1)


@impl(m, "paged_attention_op", "CompositeExplicitAutograd")
def paged_attention_op(
    query_states,
    key_states,
    value_states,
    block_tables,
    context_lens,
    q_lens,
    scale_value,
    mask_mode=0,
):
    return _paged_attention(
        query_states,
        key_states,
        value_states,
        block_tables,
        context_lens,
        q_lens,
        scale_value,
        mask_mode,
    )


@register_fake("rpu::paged_attention_op")
def paged_attention_op_meta(
    query_states,
    key_states,
    value_states,
    block_tables,
    context_lens,
    q_lens,
    scale_value,
    mask_mode=0,
):
    query_states = query_states[0]
    return query_states.transpose(0, 1).reshape(1, query_states.shape[1], -1)


m.define(
    "paged_mla_attention_op(Tensor qrope_states, Tensor qnope_states, Tensor krope_states, \
         Tensor kv_states, Tensor block_tables, Tensor context_lens, \
         Tensor q_lens, float scale_value) -> Tensor"
)


def _paged_mla_attention(
    qrope_states: torch.Tensor,  # [1, num_attention_heads, q_len, head_dim_0]
    qnope_states: torch.Tensor,  # [1, num_attention_heads, q_len, head_dim_1]
    krope_states: torch.Tensor,  # [num_blocks, block_size, head_dim_0]
    kv_states: torch.Tensor,  # [num_blocks, block_size, head_dim_1]
    block_tables: torch.Tensor,  # [batch_num, max_num_blocks_per_seq]
    context_lens: torch.Tensor,  # [batch_num, 1]
    q_lens: torch.Tensor,  # [batch_num, 1]
    scale_value: float,
) -> torch.Tensor:  # [1, q_len, num_attention_heads * head_dim]

    qrope_states = qrope_states[0]  # get the qrope, the dimension 0 is always 1
    qnope_states = qnope_states[0]  # get the qnope, the dimension 0 is always 1
    context_lens = (
        context_lens.flatten()
    )  # get the kv cache length(including the current tokens)
    q_lens = q_lens.flatten()  # the query length of the current input batch
    batch_num = block_tables.shape[0]  # get the batch number
    sum_q_len = qrope_states.shape[
        1
    ]  # the sum of query length, equals to qnope_states.shape[1]
    num_q_heads = qrope_states.shape[
        0
    ]  # get the query heads number, equals to qnope_states.shape[0]
    context_lens = (
        context_lens - q_lens
    )  # get the kv cache length(excluding the current tokens)

    q_start_loc = 0  # the query start location for each batch item

    result = None  # the result returned

    # iterate the batch
    for batch_idx in range(batch_num):
        q_len = q_lens[batch_idx]  # the query length of the current batch
        q_start = context_lens[batch_idx]  # the absolute offset of query in the request
        start = q_start_loc  # the start position
        end = q_start_loc + q_len  # the end position

        query_slice = (slice(None), slice(start, end), slice(None))  # the query slice
        qrope = qrope_states[
            query_slice
        ]  # get the qrope of the current batch, shape: [num_heads, seq length, head dim]
        qnope = qnope_states[
            query_slice
        ]  # get the qnope of the current batch, shape: [num_heads, seq length, head dim]

        krope = None  # shape: [seq length, head_dim]
        kv = None  # shape: [seq length, head_dim]
        for block_index in range(block_tables.shape[1]):
            krope_start = (
                block_index * krope_states.shape[1]
            )  # get the krope start position by block_index * block_size
            block_id = block_tables[
                batch_idx, block_index
            ].item()  # the block id of krope_states and kv_states

            if 0 == block_id:  # 0 is used to pad block_tables
                break

            if q_start + q_len <= krope_start:
                break

            kv_slices = (block_id, slice(None), slice(None))
            krope_block = krope_states[
                kv_slices
            ]  # krope shape: [block_size, head_dim_1]
            kv_block = kv_states[kv_slices]  # kv shape: [block_size, head_dim_0]

            # concatenate the krope
            if krope is None:  # the first block of krope
                krope = krope_block
            else:
                krope = torch.cat((krope, krope_block), dim=0)

            # concatenate the kv
            if kv is None:  # the first block of kv
                kv = kv_block
            else:
                kv = torch.cat((kv, kv_block), dim=0)

        # Handle case where no valid blocks were found (e.g., during CUDA graph capture with dummy data)
        if krope is None or kv is None:
            # Create dummy tensors with correct shapes for CUDA graph capture
            if krope is None:
                krope = torch.zeros(
                    (1, krope_states.shape[2]),
                    dtype=krope_states.dtype,
                    device=krope_states.device,
                )
            if kv is None:
                kv = torch.zeros(
                    (1, kv_states.shape[2]),
                    dtype=kv_states.dtype,
                    device=kv_states.device,
                )

        rope_scores = torch.einsum(
            "n h w, c w -> n h c",
            qrope,  # [num_heads, query seq length, head dim]
            krope,  # [k length, head_dim]
        )
        # rope_scores shape: [num_heads, query seq length, k length]

        nope_scores = torch.einsum(
            "n h w, c w -> n h c",
            qnope,  # [num_heads, query seq length, head dim]
            kv,  # [kv length, head_dim]
        )
        # nope_scores shape: [num_heads, query seq length, kv length]
        scores = (rope_scores + nope_scores) * scale_value
        # generate the causal mask
        causal_mask = _make_paged_mask(
            (scores.shape[1], scores.shape[2]), scores.dtype, scores.device, q_start, 0
        )
        scores = scores + causal_mask  # add mask
        scores = scores.softmax(dim=-1, dtype=torch.float32).type_as(kv)
        value = torch.einsum(
            "n h w, w c -> n h c",
            scores,  # shape: [num_heads, query seq length, kv length]
            kv,  # shape: [kv length, head_dim]
        )
        # value shape: [num_heads, query seq length, head_dim]
        value = value.unsqueeze(0)  # shape: [1, num_heads, query seq length, head_dim]
        if result is None:
            result = value
        else:
            result = torch.cat(
                (result, value), dim=2
            )  # [1, num_heads, seq length, head_dim]

        q_start_loc += q_len

    return result


@impl(m, "paged_mla_attention_op", "CompositeExplicitAutograd")
def paged_mla_attention_op(
    qrope_states,
    qnope_states,
    krope_states,
    kv_states,
    block_tables,
    context_lens,
    q_lens,
    scale_value,
):
    return _paged_mla_attention(
        qrope_states,
        qnope_states,
        krope_states,
        kv_states,
        block_tables,
        context_lens,
        q_lens,
        scale_value,
    )


@register_fake("rpu::paged_mla_attention_op")
def paged_mla_attention_op_meta(
    qrope_states,
    qnope_states,
    krope_states,
    kv_states,
    block_tables,
    context_lens,
    q_lens,
    scale_value,
):
    if _REGISTER_FAKE_SHAPE_ONLY:
        return torch.empty(
            (1, qrope_states.size(1), qrope_states.size(2), kv_states.size(-1)),
            dtype=qrope_states.dtype,
        )
    return torch.zeros(
        (1, qrope_states.size(1), qrope_states.size(2), kv_states.size(-1)),
        dtype=qrope_states.dtype,
    )


def _make_sparse_paged_mask(
    causal_mask: torch.Tensor, swa_kv_c: int = 0, q_start_pos: int = 0, win: int = 128
):
    _, causal_mask_h, causal_mask_c = causal_mask.shape
    i = torch.arange(causal_mask_h).view(-1, 1)
    j = torch.arange(causal_mask_c).view(1, -1)

    valid_mask = j >= swa_kv_c
    value = (j - swa_kv_c + 1) * win - 1
    q_pos = q_start_pos + i
    mask = valid_mask & (q_pos >= value)
    causal_mask[:, mask] = 0


def _make_sparse_paged_topk_mask(
    causal_mask: torch.Tensor,
    topk_indices: torch.Tensor,
    swa_kv_c: int = 0,
    sparse_num: int = 0,
):
    _, causal_mask_h, causal_mask_c = causal_mask.shape
    sub_mask = torch.full(
        (causal_mask_h, sparse_num),
        torch.finfo(causal_mask.dtype).min,
        device=causal_mask.device,
        dtype=torch.float32,
    )
    row_idx = torch.arange(causal_mask_h).view(causal_mask_h, 1)
    sub_mask[row_idx, topk_indices] = 0
    cond = (
        causal_mask[:, :, swa_kv_c : swa_kv_c + sparse_num]
        == torch.finfo(causal_mask.dtype).min
    )
    sub_mask.masked_fill_(cond[0], 0)  # 避免下溢出
    causal_mask[:, :, swa_kv_c : swa_kv_c + sparse_num] += sub_mask.unsqueeze(0)


m.define(
    "paged_sparse_attention_op(Tensor qrope_states, Tensor kv_states, Tensor block_tables, Tensor context_lens, \
         Tensor q_lens, Tensor attn_sink, float scale_value, int window_size, \
         Tensor? kv_sparse_cache=None, Tensor? sparse_block_tables=None, \
         Tensor? sparse_context_lens=None, int? compress_ratio=None, \
         int? index_topk=None, Tensor? topk_indices=None) -> Tensor"
)

m.define(
    "paged_sparse_attention_infer_op(Tensor qrope_states, Tensor kv_states, Tensor block_tables, Tensor context_lens, \
         Tensor q_lens, Tensor attn_sink, float scale_value, int window_size, \
         Tensor? kv_sparse_cache=None, Tensor? sparse_block_tables=None, \
         Tensor? sparse_context_lens=None, int? compress_ratio=None, \
         int? index_topk=None, Tensor? topk_indices=None) -> Tensor"
)


def _paged_sparse_attention(
    q_states: torch.Tensor,  # [1, num_attention_heads, q_len, head_dim]
    kv_states: torch.Tensor,  # [num_blocks, block_size, head_dim]
    block_tables: torch.Tensor,  # [batch_num, max_num_blocks_per_seq]
    context_lens: torch.Tensor,  # [batch_num, 1]
    q_lens: torch.Tensor,  # [batch_num, 1]
    attn_sink: torch.Tensor,
    scale_value: float,
    window_size: Optional[int] = 0,
    kv_sparse_cache: Optional[
        torch.Tensor
    ] = None,  # [sparse_num_blocks, sparse_block_size, head_dim]
    sparse_block_tables: Optional[
        torch.Tensor
    ] = None,  # [batch_num, sparse_max_num_blocks_per_seq]
    compress_ratio: Optional[int] = 0,
    index_topk: Optional[int] = 512,  # min_sparse_num for indexer
    topk_indices: Optional[torch.Tensor] = None,  # [q_len, topk_sparse_num]
) -> torch.Tensor:  # [1, q_len, num_attention_heads * head_dim]
    q_type = q_states.dtype
    q_states = q_states[0]  # get the qrope, the dimension 0 is always 1
    context_lens = (
        context_lens.flatten()
    )  # get the kv cache length(including the current tokens)
    q_lens = q_lens.flatten()  # the query length of the current input batch
    batch_num = block_tables.shape[0]  # get the batch number
    context_lens = (
        context_lens - q_lens
    )  # get the kv cache length(excluding the current tokens)
    q_start_loc = 0  # the query start location for each batch item

    result = None  # the result returned

    # iterate the batch
    for batch_idx in range(batch_num):
        q_len = q_lens[batch_idx]  # the query length of the current batch
        q_start = context_lens[batch_idx]  # the absolute offset of query in the request
        start = q_start_loc  # the start position
        end = q_start_loc + q_len  # the end position

        query_slice = (slice(None), slice(start, end), slice(None))  # the query slice
        q_state = q_states[
            query_slice
        ]  # get the qrope of the current batch, shape: [num_heads, seq length, head dim]
        kv = None  # shape: [seq length, head_dim]
        kv_start = 0
        kv_assigned = False

        for block_index in range(block_tables.shape[1]):
            kv_block_start = (
                block_index * kv_states.shape[1]
            )  # get the krope start position by block_index * block_size
            block_id = block_tables[
                batch_idx, block_index
            ].item()  # the block id of krope_states and kv_states

            if 0 == block_id:  # 0 is used to pad block_tables
                break

            if q_start + q_len <= kv_block_start:
                break

            if window_size is not None:
                if kv_block_start + kv_states.shape[1] - 1 < q_start - window_size:
                    continue
            if not kv_assigned:
                kv_start = kv_block_start
                kv_assigned = True
            kv_slices = (block_id, slice(None), slice(None))
            kv_block = kv_states[kv_slices]  # kv shape: [block_size, head_dim_0]
            # concatenate the kv
            if kv is None:  # the first block of kv
                kv = kv_block
            else:
                kv = torch.cat((kv, kv_block), dim=0)

        swa_kv_c = kv.shape[0]
        if compress_ratio:
            sparse_num = (q_start + q_len) // compress_ratio
            for block_index in range(sparse_block_tables.shape[1]):
                sparse_block_start = block_index * kv_sparse_cache.shape[1]
                block_id = sparse_block_tables[batch_idx, block_index].item()

                if 0 == block_id:  # 0 is used to pad block_tables
                    break
                if sparse_num <= sparse_block_start:
                    break

                sparse_kv_slices = (block_id, slice(None), slice(None))
                sparse_kv_block = kv_sparse_cache[sparse_kv_slices]

                # concatenate the kv
                if kv is None:  # the first block of kv
                    kv = sparse_kv_block
                else:
                    kv = torch.cat((kv, sparse_kv_block), dim=0)

        # Handle case where no valid blocks were found (e.g., during CUDA graph capture with dummy data)
        if kv is None:
            kv = torch.zeros(
                (1, kv_states.shape[2]), dtype=kv_states.dtype, device=kv_states.device
            )

        scores = torch.einsum(
            "n h w, c w -> n h c",
            q_state.float(),  # [num_heads, query seq length, head dim]
            kv.float(),  # [k length, head_dim]
        )
        # scores shape: [num_heads, query seq length, kv length]
        scores = scores * scale_value
        # generate the causal mask
        causal_mask = _make_paged_mask(
            (scores.shape[1], scores.shape[2]),
            scores.dtype,
            scores.device,
            q_start,
            kv_start,
            win=window_size,
        )

        if compress_ratio:
            _make_sparse_paged_mask(causal_mask, swa_kv_c, q_start, win=compress_ratio)

            if (
                compress_ratio == 4
                and index_topk
                and sparse_num > index_topk
                and topk_indices is not None
            ):
                topk_indices_slice = (slice(start, end), slice(None))
                batch_topk_indices = topk_indices[topk_indices_slice]
                _make_sparse_paged_topk_mask(
                    causal_mask, batch_topk_indices, swa_kv_c, sparse_num
                )

        scores = scores + causal_mask  # add mask
        score_n, scores_h, scores_c = scores.shape
        scores = torch.cat(
            [scores, attn_sink[:score_n, None, None].repeat(1, scores_h, 1)],
            dim=-1,
        )
        scores = scores.softmax(dim=-1, dtype=torch.float32)
        scores = scores[:, :, :scores_c]
        value = torch.einsum(
            "n h w, w c -> n h c",
            scores,  # shape: [num_heads, query seq length, kv length]
            kv.float(),  # shape: [kv length, head_dim]
        )
        # value shape: [num_heads, query seq length, head_dim]
        value = value.unsqueeze(0)  # shape: [1, num_heads, query seq length, head_dim]
        if result is None:
            result = value
        else:
            result = torch.cat(
                (result, value), dim=2
            )  # [1, num_heads, seq length, head_dim]

        q_start_loc += q_len

    return result.to(q_type)


@impl(m, "paged_sparse_attention_op", "CompositeExplicitAutograd")
def paged_sparse_attention_op(
    q_states,
    kv_states,
    block_tables,
    context_lens,
    q_lens,
    attn_sink,
    scale_value,
    window_size,
    kv_sparse_cache=None,
    sparse_block_tables=None,
    sparse_context_lens=None,
    compress_ratio=None,
    index_topk=None,
    topk_indices=None,
):
    return _paged_sparse_attention(
        q_states,
        kv_states,
        block_tables,
        context_lens,
        q_lens,
        attn_sink,
        scale_value,
        window_size,
        kv_sparse_cache,
        sparse_block_tables,
        compress_ratio,
        index_topk,
        topk_indices,
    )


@impl(m, "paged_sparse_attention_infer_op", "CompositeExplicitAutograd")
def paged_sparse_attention_infer_op(
    q_states,
    kv_states,
    block_tables,
    context_lens,
    q_lens,
    attn_sink,
    scale_value,
    window_size,
    kv_sparse_cache=None,
    sparse_block_tables=None,
    sparse_context_lens=None,
    compress_ratio=None,
    index_topk=None,
    topk_indices=None,
):
    return _paged_sparse_attention(
        q_states,
        kv_states,
        block_tables,
        context_lens,
        q_lens,
        attn_sink,
        scale_value,
        window_size,
        kv_sparse_cache,
        sparse_block_tables,
        compress_ratio,
        index_topk,
        topk_indices,
    )


@register_fake("rpu::paged_sparse_attention_op")
def paged_sparse_attention_op_meta(
    q_states,
    kv_states,
    block_tables,
    context_lens,
    q_lens,
    attn_sink,
    scale_value,
    window_size,
    kv_sparse_cache=None,
    sparse_block_tables=None,
    sparse_context_lens=None,
    compress_ratio=None,
    index_topk=None,
    topk_indices=None,
):
    if _REGISTER_FAKE_SHAPE_ONLY:
        return torch.empty(
            (1, q_states.size(1), q_states.size(2), kv_states.size(-1)),
            dtype=q_states.dtype,
        )
    return torch.zeros(
        (1, q_states.size(1), q_states.size(2), kv_states.size(-1)),
        dtype=q_states.dtype,
    )


@register_fake("rpu::paged_sparse_attention_infer_op")
def paged_sparse_attention_infer_op_meta(
    q_states,
    kv_states,
    block_tables,
    context_lens,
    q_lens,
    attn_sink,
    scale_value,
    window_size,
    kv_sparse_cache=None,
    sparse_block_tables=None,
    sparse_context_lens=None,
    compress_ratio=None,
    index_topk=None,
    topk_indices=None,
):
    if _REGISTER_FAKE_SHAPE_ONLY:
        return torch.empty(
            (1, q_states.size(1), q_states.size(2), kv_states.size(-1)),
            dtype=q_states.dtype,
        )
    return torch.zeros(
        (1, q_states.size(1), q_states.size(2), kv_states.size(-1)),
        dtype=q_states.dtype,
    )


m.define(
    "paged_mla_sparse_attention_op(Tensor qrope_states, Tensor qnope_states, Tensor krope_states, \
         Tensor kv_states, Tensor block_tables, Tensor context_lens, \
         Tensor q_lens, float scale_value, Tensor topk_indices) -> Tensor"
)


def _paged_mla_sparse_attention(
    qrope_states: torch.Tensor,  # [1, num_attention_heads, q_len, head_dim_0]
    qnope_states: torch.Tensor,  # [1, num_attention_heads, q_len, head_dim_1]
    krope_states: torch.Tensor,  # [num_blocks, block_size, head_dim_0]
    kv_states: torch.Tensor,  # [num_blocks, block_size, head_dim_1]
    block_tables: torch.Tensor,  # [batch_num, max_num_blocks_per_seq]
    context_lens: torch.Tensor,  # [batch_num, 1]
    q_lens: torch.Tensor,  # [batch_num, 1]
    scale_value: float,
    topk_indices: torch.Tensor,  # top k indices for DSA only, [q_len, topk_num], q_len equals qrope_states.size(2). topk_num is min(2048, max(q length of batch item))
) -> torch.Tensor:  # [1, num_heads, seq length, head_dim]

    qrope_states = qrope_states[0]  # get the qrope, the dimension 0 is always 1
    qnope_states = qnope_states[0]  # get the qnope, the dimension 0 is always 1
    context_lens = (
        context_lens.flatten()
    )  # get the kv cache length(including the current tokens)
    q_lens = q_lens.flatten()  # the query length of the current input batch
    batch_num = block_tables.shape[0]  # get the batch number
    sum_q_len = qrope_states.shape[
        1
    ]  # the sum of query length, equals to qnope_states.shape[1]
    num_q_heads = qrope_states.shape[
        0
    ]  # get the query heads number, equals to qnope_states.shape[0]
    context_lens = (
        context_lens - q_lens
    )  # get the kv cache length(excluding the current tokens)

    q_start_loc = 0  # the query start location for each batch item

    result = None  # the result returned

    # iterate the batch
    for batch_idx in range(batch_num):
        q_len = q_lens[batch_idx]  # the query length of the current batch
        q_start = context_lens[batch_idx]  # the absolute offset of query in the request
        start = q_start_loc  # the start position
        end = q_start_loc + q_len  # the end position

        query_slice = (slice(None), slice(start, end), slice(None))  # the query slice
        qrope = qrope_states[
            query_slice
        ]  # get the qrope of the current batch, shape: [num_heads, seq length, head dim]
        qnope = qnope_states[
            query_slice
        ]  # get the qnope of the current batch, shape: [num_heads, seq length, head dim]

        krope = None  # shape: [seq length, head_dim]
        kv = None  # shape: [seq length, head_dim]
        for block_index in range(block_tables.shape[1]):
            krope_start = (
                block_index * krope_states.shape[1]
            )  # get the krope start position by block_index * block_size
            block_id = block_tables[
                batch_idx, block_index
            ].item()  # the block id of krope_states and kv_states

            if 0 == block_id:  # 0 is used to pad block_tables
                break

            if q_start + q_len <= krope_start:
                break

            kv_slices = (block_id, slice(None), slice(None))
            krope_block = krope_states[
                kv_slices
            ]  # krope shape: [block_size, head_dim_1]
            kv_block = kv_states[kv_slices]  # kv shape: [block_size, head_dim_0]

            # concatenate the krope
            if krope is None:  # the first block of krope
                krope = krope_block
            else:
                krope = torch.cat((krope, krope_block), dim=0)

            # concatenate the kv
            if kv is None:  # the first block of kv
                kv = kv_block
            else:
                kv = torch.cat((kv, kv_block), dim=0)

        # Handle case where no valid blocks were found (e.g., during CUDA graph capture with dummy data)
        if krope is None or kv is None:
            # Create dummy tensors with correct shapes for CUDA graph capture
            if krope is None:
                krope = torch.zeros(
                    (1, krope_states.shape[2]),
                    dtype=krope_states.dtype,
                    device=krope_states.device,
                )
            if kv is None:
                kv = torch.zeros(
                    (1, kv_states.shape[2]),
                    dtype=kv_states.dtype,
                    device=kv_states.device,
                )

        rope_scores = torch.einsum(
            "n h w, c w -> n h c",
            qrope,  # [num_heads, query seq length, head dim]
            krope,  # [k length, head_dim]
        )
        # rope_scores shape: [num_heads, query seq length, k length]

        nope_scores = torch.einsum(
            "n h w, c w -> n h c",
            qnope,  # [num_heads, query seq length, head dim]
            kv,  # [kv length, head_dim]
        )
        # nope_scores shape: [num_heads, query seq length, kv length]
        scores = (rope_scores + nope_scores) * scale_value
        # generate the causal mask
        causal_mask = _make_paged_mask(
            (scores.shape[1], scores.shape[2]), scores.dtype, scores.device, q_start, 0
        )
        scores = scores + causal_mask  # add mask

        if (
            q_len == 1 and context_lens[batch_idx] > 2048
        ):  # topk_indices is for decode stage only
            topk_slice = (slice(start, end), slice(None))  # the topk_indices slice
            batch_topk_indices = topk_indices[
                topk_slice
            ]  # get the topk indices of the current batch, shape: [1, topk_num]
            batch_topk_indices = batch_topk_indices[batch_topk_indices != -1]
            batch_topk_indices.unsqueeze_(0).unsqueeze_(
                0
            )  # shape: [1, 1, actual topk indices]
            batch_topk_mask = torch.full(
                (1, 1, scores.size(2)), float("-inf"), dtype=torch.float32
            )  # shape: [1, 1, actual topk indices]
            batch_topk_mask.scatter_(-1, batch_topk_indices, 0)

            print(f"")
            print(f"--------------------debug sparse mla attention-------------")

            print(f"scores shape: {scores.shape}")
            print(f"topk_mask shape: {batch_topk_mask.shape}")
            print(f"topk_mask[0:10]: {batch_topk_mask[:, :, :10]}")

            print(f"kv shape:{kv.shape}")  # [kv length, head_dim]
            kv_selected_items = []
            for kv_selected in batch_topk_indices[0][0]:
                kv_selected_items.append(kv[kv_selected])

            debug_kv = torch.stack(kv_selected_items, dim=0)
            print(f"debug_kv shape: {debug_kv.shape}")
            # np.array(debug_kv).tofile(
            #         "/qw-tcdata/lijian/graph/inference/tx_torch_mlir/tests/python/layer/build/test_ops/kv_topk_selected.bin"
            # )

            print(f"--------------------debug sparse mla attention-------------")
            print(f"")

            scores = scores + batch_topk_mask

        scores = scores.softmax(dim=-1, dtype=torch.float32).type_as(kv)
        value = torch.einsum(
            "n h w, w c -> n h c",
            scores,  # shape: [num_heads, query seq length, kv length]
            kv,  # shape: [kv length, head_dim]
        )
        # value shape: [num_heads, query seq length, head_dim]
        value = value.unsqueeze(0)  # shape: [1, num_heads, query seq length, head_dim]
        if result is None:
            result = value
        else:
            result = torch.cat(
                (result, value), dim=2
            )  # [1, num_heads, seq length, head_dim]

        q_start_loc += q_len

    return result


@impl(m, "paged_mla_sparse_attention_op", "CompositeExplicitAutograd")
def paged_mla_sparse_attention_op(
    qrope_states,
    qnope_states,
    krope_states,
    kv_states,
    block_tables,
    context_lens,
    q_lens,
    scale_value,
    topk_indices,
):
    return _paged_mla_sparse_attention(
        qrope_states,
        qnope_states,
        krope_states,
        kv_states,
        block_tables,
        context_lens,
        q_lens,
        scale_value,
        topk_indices,
    )


@register_fake("rpu::paged_mla_sparse_attention_op")
def paged_mla_sparse_attention_op_meta(
    qrope_states,
    qnope_states,
    krope_states,
    kv_states,
    block_tables,
    context_lens,
    q_lens,
    scale_value,
    topk_indices,
):
    return torch.zeros(
        (1, qrope_states.size(1), qrope_states.size(2), kv_states.size(-1)),
        dtype=qrope_states.dtype,
    )


m.define(
    "set_paged_kv_op(Tensor kv_cache, Tensor kv_states, Tensor cache_loc, Tensor q_lens) -> Tensor"
)


def _set_paged_kv(
    kv_cache: torch.Tensor,  # [num_blocks, kv_head_num, block_size, head_dim]
    kv_states: torch.Tensor,  # [1, kv_head_num, batch_sum_seq_len, head_dim]
    cache_loc: torch.Tensor,  # [1, batch_sum_seq_len]
    q_lens: torch.Tensor,  # [batch_num, 1]
) -> torch.Tensor:
    """
    1) 4D KV (kv_head):
       kv_cache : [num_blocks, kv_head_num, block_size, head_dim]
       kv_states: [1, kv_head_num, batch_sum_seq_len, head_dim]

    2) 3D KV (no kv_head):
       kv_cache : [num_blocks, block_size, head_dim]
       kv_states: [1, batch_sum_seq_len, head_dim]
    """
    if kv_cache.dtype != kv_states.dtype:
        # cache 按数据 dtype 重解释，并将最后一维对齐到 kv_states.shape[-1]，
        # 保持总字节数 / 数据排布不变。dim 0 (block 维) 保留，中间 block_size 由
        # 总元素数反推。这样上层不需要预先 view + reshape cache。
        kv_cache = kv_cache.contiguous().view(kv_states.dtype)
        target_last = kv_states.shape[-1]
        if kv_cache.shape[-1] != target_last:
            total = kv_cache.numel()
            if kv_cache.dim() == 3:
                dim0 = kv_cache.shape[0]
                assert total % (dim0 * target_last) == 0, (
                    f"Cannot reshape kv_cache (numel={total}) to "
                    f"[{dim0}, ?, {target_last}] preserving dim0"
                )
                mid = total // (dim0 * target_last)
                # kv_cache = kv_cache.reshape(-1, 4, 2 * self.head_dim * 2 * 2)
                # or
                # kv_cache = kv_cache.reshape(-1, 8, 2 * self.head_dim * 2)
                kv_cache = kv_cache.reshape(dim0, mid, target_last)

            # elif kv_cache.dim() == 4:
            #     # [B, H, S, D] 保留 B, H，只调 S
            #     dim0, dim1 = kv_cache.shape[0], kv_cache.shape[1]
            #     assert total % (dim0 * dim1 * target_last) == 0, (
            #         f"Cannot reshape kv_cache (numel={total}) to "
            #         f"[{dim0}, {dim1}, ?, {target_last}] preserving dim0/dim1"
            #     )
            #     mid = total // (dim0 * dim1 * target_last)
            #     kv_cache = kv_cache.reshape(dim0, dim1, mid, target_last)
            else:
                raise ValueError(
                    f"Unsupported kv_cache dim: {kv_cache.dim()}, expected 3 or 4."
                )
    block_size = kv_cache.shape[-2]

    block_ids = cache_loc[0] // block_size
    block_offset = cache_loc[0] % block_size
    if kv_cache.dim() == 4:
        # =====  4D =====
        # kv_cache: [B, H, S, D]
        # kv_states: [1, H, T, D]

        slices = (block_ids, slice(None), block_offset, slice(None))
        kv_cache[slices] = kv_states[0].transpose(0, 1)

    elif kv_cache.dim() == 3:
        # ===== 3D =====
        # kv_cache: [B, S, D]
        # kv_states: [1, T, D]

        slices = (block_ids, block_offset, slice(None))
        kv_cache[slices] = kv_states[0]

    else:
        raise ValueError(
            f"Unsupported kv_cache dim: {kv_cache.dim()}, " "expected 3 or 4."
        )

    return kv_cache


@impl(m, "set_paged_kv_op", "CompositeExplicitAutograd")
def set_paged_kv_op(kv_cache, kv_states, cache_loc, q_lens):
    return _set_paged_kv(kv_cache, kv_states, cache_loc, q_lens)


@register_fake("rpu::set_paged_kv_op")
def set_paged_kv_op_meta(kv_cache, kv_states, cache_loc, q_lens):
    if _REGISTER_FAKE_SHAPE_ONLY:
        return kv_cache
    result = set_paged_kv_op(kv_cache, kv_states, cache_loc, q_lens)
    return result


m.define(
    "get_window_index_and_mask2D_op(Tensor grid_thw, int vit_merger_window_size, int spatial_merge_size, int spatial_merge_unit, Tensor hidden_states, int seq_length, int window_index_size) -> (Tensor, Tensor, Tensor)"
)


def _get_window_index(
    grid_thw: torch.Tensor,  # [1, 3]
    vit_merger_window_size: int,
    spatial_merge_size: int,
    spatial_merge_unit: int,
):
    window_index: list = []
    cu_window_seqlens: list = [0]
    window_index_id = 0

    for grid_t, grid_h, grid_w in grid_thw:
        llm_grid_h, llm_grid_w = (
            grid_h // spatial_merge_size,
            grid_w // spatial_merge_size,
        )
        index = torch.arange(grid_t * llm_grid_h * llm_grid_w).reshape(
            grid_t, llm_grid_h, llm_grid_w
        )
        pad_h = vit_merger_window_size - llm_grid_h % vit_merger_window_size
        pad_w = vit_merger_window_size - llm_grid_w % vit_merger_window_size
        num_windows_h = (llm_grid_h + pad_h) // vit_merger_window_size
        num_windows_w = (llm_grid_w + pad_w) // vit_merger_window_size

        index_padded = F.pad(index, (0, pad_w, 0, pad_h), "constant", -100)
        index_padded = index_padded.reshape(
            grid_t,
            num_windows_h,
            vit_merger_window_size,
            num_windows_w,
            vit_merger_window_size,
        )
        index_padded = index_padded.permute(0, 1, 3, 2, 4).reshape(
            grid_t,
            num_windows_h * num_windows_w,
            vit_merger_window_size,
            vit_merger_window_size,
        )
        seqlens = (index_padded != -100).sum([2, 3]).reshape(-1)
        index_padded = index_padded.reshape(-1)
        index_new = index_padded[index_padded != -100]
        window_index.append(index_new + window_index_id)
        cu_seqlens_tmp = seqlens.cumsum(0) * spatial_merge_unit + cu_window_seqlens[-1]
        cu_window_seqlens.extend(cu_seqlens_tmp.tolist())
        window_index_id += (grid_t * llm_grid_h * llm_grid_w).item()
    window_index = torch.cat(window_index, dim=0)
    return window_index, cu_window_seqlens


def _get_window_index_and_mask2D(
    grid_thw: torch.Tensor,  # [1, 3]
    vit_merger_window_size: int,
    spatial_merge_size: int,
    spatial_merge_unit: int,
    hidden_states: torch.Tensor,
    seq_length: int,
):

    window_index, cu_window_seqlens = _get_window_index(
        grid_thw, vit_merger_window_size, spatial_merge_size, spatial_merge_unit
    )

    cu_window_seqlens = torch.tensor(
        cu_window_seqlens,
        device=hidden_states.device,
        dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
    )
    cu_window_seqlens = torch.unique_consecutive(cu_window_seqlens)

    cu_seqlens = torch.repeat_interleave(
        grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]
    ).cumsum(
        dim=0,
        # Select dtype based on the following factors:
        #  - FA2 requires that cu_seqlens_q must have dtype int32
        #  - torch.onnx.export requires that cu_seqlens_q must have same dtype as grid_thw
        # See https://github.com/huggingface/transformers/pull/34852 for more information
        dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
    )
    cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)

    attention_mask = torch.full(
        [1, seq_length, seq_length],
        torch.finfo(hidden_states.dtype).min,
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )
    for i in range(1, len(cu_window_seqlens)):
        attention_mask[
            ...,
            cu_window_seqlens[i - 1] : cu_window_seqlens[i],
            cu_window_seqlens[i - 1] : cu_window_seqlens[i],
        ] = 0

    full_window_mask = torch.full(
        [1, seq_length, seq_length],
        torch.finfo(hidden_states.dtype).min,
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )
    for i in range(1, len(cu_seqlens)):
        full_window_mask[
            ..., cu_seqlens[i - 1] : cu_seqlens[i], cu_seqlens[i - 1] : cu_seqlens[i]
        ] = 0

    return window_index.to(torch.int32), attention_mask, full_window_mask


@impl(m, "get_window_index_and_mask2D_op", "CompositeExplicitAutograd")
def get_window_index_and_mask2D_op(
    grid_thw,
    vit_merger_window_size,
    spatial_merge_size,
    spatial_merge_unit,
    hidden_states,
    seq_length,
    window_index_size,
):
    return _get_window_index_and_mask2D(
        grid_thw,
        vit_merger_window_size,
        spatial_merge_size,
        spatial_merge_unit,
        hidden_states,
        seq_length,
    )


@register_fake("rpu::get_window_index_and_mask2D_op")
def get_window_index_and_mask2D_meta(
    grid_thw,
    vit_merger_window_size,
    spatial_merge_size,
    spatial_merge_unit,
    hidden_states,
    seq_length,
    window_index_size,
):
    window_index = torch.zeros([window_index_size], dtype=torch.int32)
    # window_index = torch.zeros([2691], dtype=torch.int32)

    attention_mask = torch.full(
        [1, seq_length, seq_length],
        torch.finfo(hidden_states.dtype).min,
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )
    full_window_mask = torch.full(
        [1, seq_length, seq_length],
        torch.finfo(hidden_states.dtype).min,
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )
    return window_index, attention_mask, full_window_mask


m.define(
    "expert_mlp_op(Tensor input, Tensor expert_id, \
    Tensor up_gemm_weights, Tensor gate_gemm_weights, Tensor down_gemm_weights, \
    int expert_total_num, int expert_select_num, float? swiglu_limit=0.0, int? high_precision=0) -> Tensor"
)


def _expert_mlp(
    input: torch.Tensor,  # [B, S, H]
    expert_id: torch.Tensor,  # [B, S, K]
    up_gemm_weights: torch.Tensor,  # [E, I, H]
    gate_gemm_weights: torch.Tensor,  # [E, I, H]
    down_gemm_weights: torch.Tensor,  # [E, H, I]
    expert_total_num: int,
    expert_select_num: int,
    swiglu_limit: float,
    high_precision: int,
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
        gate_weight = gate_gemm_weights[expert_idx]  # [I, H]
        down_weight = down_gemm_weights[expert_idx]  # [H, I]

        # Batched forward pass: down_proj(silu(gate_proj(x)) * up_proj(x))
        up_out = F.linear(token_inputs, up_weight)
        gate_out = F.linear(token_inputs, gate_weight)
        if high_precision:
            up_out = up_out.float()
            gate_out = gate_out.float()

        if swiglu_limit > 0:
            up_out = torch.clamp(up_out, min=-swiglu_limit, max=swiglu_limit)
            gate_out = torch.clamp(gate_out, max=swiglu_limit)
        gate_out = gate_out * torch.sigmoid(gate_out)

        expert_out = gate_out * up_out
        if high_precision:
            expert_out = expert_out.to(token_inputs.dtype)
        expert_out = F.linear(expert_out, down_weight)  # [num_tokens, H]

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


@impl(m, "expert_mlp_op", "CompositeExplicitAutograd")
def expert_mlp_op(
    input,
    expert_id,
    up_gemm_weights,
    gate_gemm_weights,
    down_gemm_weights,
    expert_total_num,
    expert_select_num,
    swiglu_limit=0.0,
    high_precision=0,
):
    return _expert_mlp(
        input,
        expert_id,
        up_gemm_weights,
        gate_gemm_weights,
        down_gemm_weights,
        expert_total_num,
        expert_select_num,
        swiglu_limit,
        high_precision,
    )


@register_fake("rpu::expert_mlp_op")
def expert_mlp_op_meta(
    input,
    expert_id,
    up_gemm_weights,
    gate_gemm_weights,
    down_gemm_weights,
    expert_total_num,
    expert_select_num,
    swiglu_limit=0.0,
    high_precision=0,
):

    assert input.dim() == 3
    assert expert_id.dim() == 3

    B, S, H = input.shape
    K = expert_id.shape[2]

    return input.new_empty((B, S * K, H))


m.define(
    "gate_topk_op(Tensor scores, Tensor bias, int n_groups, int topk_groups, int topk, float route_scale) -> (Tensor, Tensor)"
)


@impl(m, "gate_topk_op", "CompositeExplicitAutograd")
def gate_topk_op(
    scores: torch.Tensor,
    bias: torch.Tensor,
    n_groups: int,
    topk_groups: int,
    topk: int,
    route_scale: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    input_dtype = scores.dtype
    assert scores.dim() == 3
    assert bias is not None
    assert bias.dim() == 1
    assert bias.shape[0] == 1 or bias.shape[0] == scores.shape[2]

    original_scores = scores
    batch_size, seq_len, _ = scores.shape
    if bias is not None:
        scores = scores + bias
    if n_groups > 1:
        # scores = scores.view(original_scores.size(0), n_groups, -1)
        scores = scores.view(batch_size * seq_len, n_groups, -1)
        if bias is None:
            group_scores = scores.amax(dim=-1)
        else:
            group_scores = scores.topk(2, dim=-1)[0].sum(dim=-1)
        indices = group_scores.topk(topk_groups, dim=-1)[1]
        mask = scores.new_ones(batch_size * seq_len, n_groups, dtype=bool).scatter_(
            1, indices, False
        )
        scores = scores.masked_fill_(mask.unsqueeze(-1), float("-inf")).flatten(1)
    indices = torch.topk(scores, topk, dim=-1)[1].to(torch.int32)
    indices = indices.view(batch_size, seq_len, topk)
    weights = original_scores.gather(-1, indices)
    # if score_func == "sigmoid":
    weights /= weights.sum(dim=-1, keepdim=True)
    weights *= route_scale
    return weights.type_as(original_scores), indices


@register_fake("rpu::gate_topk_op")
def gate_topk_op_meta(scores, bias, n_groups, topk_groups, topk, route_scale):
    if _REGISTER_FAKE_SHAPE_ONLY:
        batch_size, seq_len, _ = scores.shape
        weights = torch.empty(
            (batch_size, seq_len, topk), device=scores.device, dtype=scores.dtype
        )
        indices = torch.empty(
            (batch_size, seq_len, topk), device=scores.device, dtype=torch.int32
        )
        return weights, indices
    weights, indices = gate_topk_op(
        scores, bias, n_groups, topk_groups, topk, route_scale
    )
    return weights, indices


m.define("interleaved_rope_op(Tensor input, int[] mrope_section) -> Tensor")


@impl(m, "interleaved_rope_op", "CompositeExplicitAutograd")
def interleaved_rope_op(input, mrope_section):
    return _interleaved_rope(input, mrope_section)


def _interleaved_rope(x: torch.Tensor, mrope_section: list[int]) -> torch.Tensor:
    """Apply interleaved MRoPE to 3D rotary embeddings.
    Reorganizes frequency layout from chunked [TTT...HHH...WWW] to
    interleaved [THTHWHTHW...TT], preserving frequency continuity.
    """
    x_t = x[0].clone()
    x_t[..., 1 : mrope_section[1] * 3 : 3] = x[1, ..., 1 : mrope_section[1] * 3 : 3]
    x_t[..., 2 : mrope_section[2] * 3 : 3] = x[2, ..., 2 : mrope_section[2] * 3 : 3]
    return x_t


@register_fake("rpu::interleaved_rope_op")
def interleaved_rope_op_meta(
    input: torch.Tensor,
    mrope_section: list[int],
) -> torch.Tensor:
    assert (
        input.dim() == 3
    ), f"input must be 3-dimensional (3, seq_len, dim), got {input.dim()}D"
    _, seq_len, rope_dim = input.shape
    return input.new_empty((seq_len, rope_dim), dtype=input.dtype, device=input.device)


m.define(
    "fused_topk_op(Tensor router_logits, int? topk=8, Tensor? bias=None, Tensor? tid2eid=None, Tensor? input_ids=None, float mul_weights=1.0) -> (Tensor, Tensor)"
)


def stable_topk(
    x: torch.Tensor,
    k: int,
    dim: int = -1,
    largest: bool = True,
    bias: torch.Tensor = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    基于稳定排序实现 Top-K（兼容性更强，适合小张量）
    """
    scores = x
    if bias is not None:
        scores = scores + bias
    # 1. 对张量做稳定排序，获取排序后的索引
    # stable=True：保证相等元素的相对顺序
    sorted_indices = torch.argsort(scores, dim=dim, descending=largest, stable=True)

    # 2. 取前 k 个索引（Top-K 索引）
    topk_indices = torch.index_select(
        sorted_indices, dim=dim, index=torch.arange(k, device=scores.device)
    )

    # 3. 根据索引取对应的值
    topk_values = torch.gather(x, dim=dim, index=topk_indices)

    return topk_values, topk_indices


@impl(m, "fused_topk_op", "CompositeExplicitAutograd")
def fused_topk_op(
    router_logits: torch.Tensor,
    topk: int = 8,
    bias: torch.Tensor = None,
    tid2eid: torch.Tensor = None,
    input_ids: torch.Tensor = None,
    mul_weights: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if tid2eid is not None and input_ids is not None:
        indices = tid2eid[input_ids]
        router_indices = indices.reshape(*input_ids.shape, -1)
        weights = router_logits.gather(-1, indices.to(torch.long))
        router_scores = weights / weights.sum(dim=-1, keepdim=True)
    else:
        router_top_value, router_indices = stable_topk(
            router_logits, topk, dim=-1, bias=bias
        )  # (seq_len, top_k)
        router_top_value /= router_top_value.sum(dim=-1, keepdim=True)
        router_scores = router_top_value.to(router_logits.dtype)
    return router_scores * mul_weights, router_indices.to(torch.int32)


@register_fake("rpu::fused_topk_op")
def fused_topk_op_meta(
    router_logits, topk=8, bias=None, tid2eid=None, input_ids=None, mul_weights=1.0
):
    weights, indices = fused_topk_op(
        router_logits,
        topk,
        bias=bias,
        tid2eid=tid2eid,
        input_ids=input_ids,
        mul_weights=mul_weights,
    )
    return weights, indices


m.define("mrope_section_op(Tensor input, int[] mrope_section) -> Tensor")


@impl(m, "mrope_section_op", "CompositeExplicitAutograd")
def mrope_section_op(input, mrope_section):
    return _mrope_section(input, mrope_section)


def _mrope_section(
    input: torch.Tensor,
    mrope_section: list[int],
) -> torch.Tensor:
    """
    input:
      input: (3, seq_len, rope_dim)   cos/sin   [3, 4096, 128]
      mrope_section: config.mrope_section       [16,24,24,16,24,24]

    output: (seq_len, rope_dim)
    """
    assert (
        sum(mrope_section) == input.shape[-1]
    ), f"input's rope_dim must be sum(mrope_section)"
    output = torch.cat(
        [m[i % 3] for i, m in enumerate(input.split(mrope_section, dim=-1))], dim=-1
    )

    return output


@register_fake("rpu::mrope_section_op")
def mrope_section_op_meta(
    input: torch.Tensor,
    mrope_section: list[int],
) -> torch.Tensor:
    assert (
        input.dim() == 3
    ), f"input must be 3-dimensional (3, seq_len, dim), got {input.dim()}D"
    _, seq_len, rope_dim = input.shape
    return input.new_empty((seq_len, rope_dim), dtype=input.dtype, device=input.device)


m.define(
    "paged_attn_score_topk_op(Tensor q_states, Tensor k_cached_states, Tensor scores_weights, \
        Tensor block_tables, Tensor context_lens, Tensor q_lens,\
        int index_topk, float softmax_scale, int? compress_ratio=0) -> Tensor"
)


@impl(m, "paged_attn_score_topk_op", "CompositeExplicitAutograd")
def paged_attn_score_topk_op(
    q_states: torch.Tensor,  # [B, S, H, D]
    k_cached_states: torch.Tensor,  # [block_num, block_size, D]
    scores_weights: torch.Tensor,  # [B, S, H]
    block_tables: torch.Tensor,  # [batch_num, max_num_blocks_per_seq]
    context_lens: torch.Tensor,  # [batch_num, 1]
    q_lens: torch.Tensor,  # [batch_num, 1]
    index_topk: int,
    softmax_scale: float,
    compress_ratio: int = 0,
) -> torch.Tensor:
    context_lens = (
        context_lens.flatten()
    )  # get the kv cache length(including the current tokens)
    q_lens = q_lens.flatten()  # the query length of the current input batch
    batch_num = block_tables.shape[0]  # get the batch number
    q_states = q_states[0]
    scores_weights = scores_weights[0]
    q_start_loc = 0  # the query start location for each batch item
    topk_indices_list = []
    block_size = k_cached_states.shape[1]

    for batch_idx in range(batch_num):
        q_len = q_lens[batch_idx].item()  # the query length of the current batch
        if compress_ratio != 0:
            effective_len = torch.tensor(max(q_len // compress_ratio, 1))
        else:
            effective_len = context_lens[batch_idx]

        if (
            compress_ratio == 0 and (q_len > 1 or context_lens[batch_idx] <= index_topk)
        ) or (compress_ratio != 0 and effective_len <= index_topk):
            padded = torch.full(
                (q_len, index_topk), -1, dtype=q_lens.dtype, device=q_states.device
            )
            topk_indices_list.append(padded)
            continue

        start = q_start_loc  # the start position
        end = q_start_loc + q_len  # the end position

        query_slice = (slice(start, end), slice(None), slice(None))  # the query slice
        q_states_i = q_states[
            query_slice
        ]  # get the qrope of the current batch, shape: [num_heads, seq length, head dim]

        scores_weights_slice = (slice(start, end), slice(None))  # the query slice
        scores_weights_i = scores_weights[scores_weights_slice]

        k_cached = None  # shape: [seq length, head_dim]

        for block_index in range(block_tables.shape[1]):
            k_cached_start = (
                block_index * k_cached_states.shape[1]
            )  # get the krope start position by block_index * block_size
            block_id = block_tables[
                batch_idx, block_index
            ].item()  # the block id of krope_states and kv_states

            if 0 == block_id:  # 0 is used to pad block_tables
                break

            block_end = min(k_cached_start + block_size, effective_len)

            if k_cached_start >= block_end:
                break

            valid_rows = block_end - k_cached_start

            k_slices = (block_id, slice(None), slice(None))
            k_cached_state = k_cached_states[
                k_slices
            ]  # krope shape: [block_size, head_dim_1]

            if valid_rows < block_size:
                k_cached_state = k_cached_state[:valid_rows, :]

            # concatenate the kv
            if k_cached is None:  # the first block of kv
                k_cached = k_cached_state
            else:
                k_cached = torch.cat((k_cached, k_cached_state), dim=0)

        # q·k^T per head: [S, H, D] @ [T, D]^T → [S, H, T]
        scores = torch.einsum("shd,td->sht", q_states_i, k_cached) * softmax_scale
        scores = F.relu(scores)
        # Weight per head and sum across heads → [S, T]
        index_scores = torch.einsum("sht,sh->st", scores, scores_weights_i)

        if compress_ratio != 0 and context_lens[batch_idx] == 0:
            mask = (
                torch.arange(q_len // compress_ratio).repeat(q_len, 1)
                >= torch.arange(1, q_len + 1).unsqueeze(1) // compress_ratio
            )
            index_scores += torch.where(mask, float("-inf"), 0)

        # total_len = index_scores.shape[-1]
        # topk = min(index_topk, total_len)
        # topk_indices_list.append(index_scores.topk(index_topk, dim=-1,sorted=True).indices)  # [S, topk]
        _, _indices = stable_topk(index_scores, index_topk, dim=-1)
        topk_indices_list.append(_indices)
        q_start_loc += q_len

    topk_indices = torch.cat(topk_indices_list, dim=0)  # [total_q_len, max_T]

    return topk_indices  # [B*S, max_T]


@register_fake("rpu::paged_attn_score_topk_op")
def paged_attn_score_topk_op_meta(
    q_states,
    k_cached_states,
    scores_weights,
    block_tables,
    context_lens,
    q_lens,
    index_topk,
    softmax_scale,
    compress_ratio=0,
):
    # topk_indices = paged_attn_score_topk_op(q_states, k_cached_states, scores_weights, block_tables, context_lens, q_lens, index_topk, softmax_scale)
    return torch.zeros((q_states.shape[1], index_topk), dtype=torch.int64)


def _atten_inference(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    scaleing,
) -> torch.Tensor:
    attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) * scaleing
    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=query_states.dtype)
    attn_output = torch.matmul(attn_weights, value_states)
    return attn_output


m.define(
    "vision_attn_fwd_op(Tensor query, Tensor key, Tensor value, Tensor lengths, Tensor lengthsNum, float scale) -> Tensor"
)


def _vision_attn_fwd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    lengths: torch.Tensor,
    lengthsNum: torch.Tensor,
    scale_value: float,
) -> torch.Tensor:
    """
    query: [bs, num_attention_heads, seq_len, head_dim]
    key: [bs, num_key_value_heads, seq_len, head_dim]
    value: [bs, num_key_value_heads, seq_len, head_dim]
    """
    # lengths_list = lengths.detach().cpu().tolist()
    splits = [
        torch.split(tensor, lengths.tolist(), dim=2) for tensor in (query, key, value)
    ]
    attn_outputs = [_atten_inference(q, k, v, scale_value) for q, k, v in zip(*splits)]

    attn_output = torch.cat(attn_outputs, dim=2)
    return attn_output


@impl(m, "vision_attn_fwd_op", "CompositeExplicitAutograd")
def vision_attn_fwd_op(query, key, value, lengths, lengthsNum, scale):

    return _vision_attn_fwd(query, key, value, lengths, lengthsNum, scale)


@register_fake("rpu::vision_attn_fwd_op")
def vision_attn_fwd_op_meta(query, key, value, lengths, lengthsNum, scale):
    # result = vision_attn_fwd_op(query, key, value, lengths, lengthsNum, scale)
    return torch.empty_like(query)


m.define(
    "kv_compressor_op(Tensor kv_state_cache, Tensor state_block_tables, Tensor ape, Tensor kv_sparse_cache,\
         Tensor sparse_cache_loc, Tensor rms_norm_weight, float rms_norm_eps, Tensor positions, Tensor cos_cache, \
         Tensor sin_cache, Tensor q_lens, int rope_head_dim, int compress_ratio, int overlap, Tensor? score_state_cache=None) -> Tensor"
)


def _fused_kv_compress_norm_rope_insert_sparse_attn(
    # state cache
    kv_state_cache: torch.Tensor,
    state_block_tables: torch.Tensor,
    ape: torch.Tensor,
    # sparse cache
    kv_sparse_cache: torch.Tensor,
    sparse_cache_loc: torch.Tensor,
    # rms
    rms_norm_weight: torch.Tensor,
    rms_norm_eps: float,
    # context
    positions: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    q_lens: torch.Tensor,
    rope_head_dim: int,
    compress_ratio: int,
    overlap: int,
    score_state_cache: torch.Tensor = None,
):
    """Fused compress kv.
    compress + rms + RoPE + bf16 store
    """
    batch_num = q_lens.shape[0]
    q_start_loc = 0
    block_size = kv_state_cache.shape[1]
    if score_state_cache == None:
        head_dim = int(kv_state_cache.shape[-1] / 4)
    else:
        head_dim = kv_state_cache.shape[-1]
    block_num = int((1 + overlap) * compress_ratio / block_size)

    for batch_idx in range(batch_num):
        q_len = q_lens[batch_idx]  # the query length of the current batch

        start = int(q_start_loc)  # the start position
        end = q_start_loc + q_len  # the end position

        cache_slice = (slice(None), slice(start, end))  # the query slice
        sparse_cache_loc_i = sparse_cache_loc[
            cache_slice
        ]  # get the qrope of the current batch
        q_start_loc += q_len

        # filter vaild tokens
        valid_mask = sparse_cache_loc_i >= 0
        vaild_indices = torch.where(valid_mask)[1]
        vaild_indices = vaild_indices + start
        vaild_num = vaild_indices.shape[0]

        if vaild_num > 0:
            # 对应需要压缩的token位置
            position = positions[vaild_indices]
            # 获取对应需要压缩的block indices
            start_indice = (position - (1 + overlap) * compress_ratio + 1) / block_size
            block_indices = start_indice.to(torch.int64) + torch.arange(block_num)
            state_block_tables_i = state_block_tables[batch_idx]

            # 针对c4a场景，为了支持 -1 pos 取不到有效block的场景，使用block 0
            # if overlap:
            #     state_block_tables_i = F.pad(state_block_tables_i, (0, 1))
            block_numbers = state_block_tables_i[block_indices]

            # load kv and score
            if score_state_cache == None:
                kv = kv_state_cache[block_numbers][..., :head_dim].view(
                    vaild_num, -1, head_dim
                )
                score = kv_state_cache[block_numbers][
                    ..., head_dim : (2 * head_dim)
                ].view(vaild_num, -1, head_dim)
            else:
                kv = kv_state_cache[block_numbers].view(vaild_num, -1, head_dim)
                score = score_state_cache[block_numbers].view(vaild_num, -1, head_dim)

            # score += rope
            score = score.unflatten(1, (-1, compress_ratio))
            score = score + ape
            score = score.view(vaild_num, -1, head_dim)
            # 针对c4a场景，需要overlap的场景
            if overlap:
                overlap_head_dim = int(head_dim / 2)
                kv = torch.cat(
                    (
                        kv[:, :compress_ratio, :overlap_head_dim],
                        kv[:, compress_ratio:, overlap_head_dim:],
                    ),
                    dim=1,
                )
                score = torch.cat(
                    (
                        score[:, :compress_ratio, :overlap_head_dim],
                        score[:, compress_ratio:, overlap_head_dim:],
                    ),
                    dim=1,
                )
            # 针对c4a场景，为了支持 -1 pos 取不到有效block的场景，另外一种实现，强制填充
            if overlap:
                full_indices = torch.where(block_indices == -1)[0]
                if full_indices.shape[0] > 0:
                    kv[full_indices, :compress_ratio, :] = 0
                    score[full_indices, :compress_ratio, :] = float("-inf")
            # softmax + weighted sum
            compressed_kv = (kv * score.softmax(dim=1)).sum(dim=1).unsqueeze(0)

            # RMSNorm
            variance = compressed_kv.pow(2).mean(-1, keepdim=True)
            rrms = torch.rsqrt(variance + rms_norm_eps)
            normed = compressed_kv * rrms * rms_norm_weight
            # normed = normed.to(torch.bfloat16)

            # rope
            # cos = cos_cache[position.squeeze(-1) - compress_ratio + 1]
            # sin = sin_cache[position.squeeze(-1) - compress_ratio + 1]
            cos = cos_cache[position.squeeze(-1) // compress_ratio * compress_ratio]
            sin = sin_cache[position.squeeze(-1) // compress_ratio * compress_ratio]
            # cos = cos.to(torch.bfloat16)
            # sin = sin.to(torch.bfloat16)
            # result = apply_rotary_emb_real(normed[..., -rope_head_dim :].unsqueeze(2), cos, sin).squeeze(2)
            real = normed[..., -rope_head_dim:][..., 0::2]
            imag = normed[..., -rope_head_dim:][..., 1::2]
            new_real = real * cos - imag * sin
            new_imag = real * sin + imag * cos
            result = torch.stack((new_real, new_imag), dim=-1)
            result = result.reshape(*result.shape[:-2], -1)
            normed[..., -rope_head_dim:] = result
            # store compress kv using bf16
            loc_vaild = sparse_cache_loc[0][vaild_indices].unsqueeze(0)
            _set_paged_kv(kv_sparse_cache, normed.to(torch.bfloat16), loc_vaild, None)
        else:
            pass
            # print(f"skip compression on batch {batch_idx}")
    return kv_sparse_cache


@impl(m, "kv_compressor_op", "CompositeExplicitAutograd")
def kv_compressor_op(
    kv_state_cache,
    state_block_tables,
    ape,
    kv_sparse_cache,
    sparse_cache_loc,
    rms_norm_weight,
    rms_norm_eps,
    positions,
    cos_cache,
    sin_cache,
    q_lens,
    rope_head_dim,
    compress_ratio,
    overlap,
    score_state_cache=None,
):

    return _fused_kv_compress_norm_rope_insert_sparse_attn(
        kv_state_cache,
        state_block_tables,
        ape,
        kv_sparse_cache,
        sparse_cache_loc,
        rms_norm_weight,
        rms_norm_eps,
        positions,
        cos_cache,
        sin_cache,
        q_lens,
        rope_head_dim,
        compress_ratio,
        overlap,
        score_state_cache=score_state_cache,
    )


@register_fake("rpu::kv_compressor_op")
def kv_compressor_op_meta(
    kv_state_cache,
    state_block_tables,
    ape,
    kv_sparse_cache,
    sparse_cache_loc,
    rms_norm_weight,
    rms_norm_eps,
    positions,
    cos_cache,
    sin_cache,
    q_lens,
    rope_head_dim,
    compress_ratio,
    overlap,
    score_state_cache=None,
):
    return kv_sparse_cache


m.define(
    "dsv4_interleaved_rope_op(Tensor input, Tensor cos, Tensor sin, int rope_head_dim, bool none_interleaved_en) -> (Tensor)"
)


def _dsv4_interleaved_rope_op(
    input: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rope_head_dim: int,
    none_interleaved_en: bool = False,
) -> torch.Tensor:
    if none_interleaved_en:
        # weights already half-half: [nope, rope_half_0, rope_half_1]
        # cos/sin are half rope_head_dim; pair (rope_half_0, rope_half_1) with them
        half = rope_head_dim // 2
        rope_input = input[..., -rope_head_dim:]
        x1 = rope_input[..., :half]
        x2 = rope_input[..., half:]
        new_x1 = x1 * cos - x2 * sin
        new_x2 = x1 * sin + x2 * cos
        input[..., -rope_head_dim:] = torch.cat([new_x1, new_x2], dim=-1).to(
            input.dtype
        )
        return input
    real = input[..., -rope_head_dim:][..., 0::2]
    imag = input[..., -rope_head_dim:][..., 1::2]
    new_real = real * cos - imag * sin
    new_imag = real * sin + imag * cos
    result = torch.stack((new_real, new_imag), dim=-1)
    result = result.reshape(*result.shape[:-2], -1)
    input[..., -rope_head_dim:] = result
    return input


@impl(m, "dsv4_interleaved_rope_op", "CompositeExplicitAutograd")
def dsv4_interleaved_rope_op(input, cos, sin, rope_head_dim, none_interleaved_en=False):
    return _dsv4_interleaved_rope_op(
        input, cos, sin, rope_head_dim, none_interleaved_en
    )


@register_fake("rpu::dsv4_interleaved_rope_op")
def dsv4_interleaved_rope_op_meta(
    input, cos, sin, rope_head_dim, none_interleaved_en=False
):
    return torch.empty_like(input)


m.define("pagew_op(Tensor input, Tensor indices, Tensor updates) -> (Tensor)")


def _pagew_op(
    input: torch.Tensor,
    indices: torch.Tensor,
    updates: torch.Tensor,
) -> torch.Tensor:
    assert indices.min() >= 0 and indices.max() < input.size(0)
    assert indices.shape[0] == updates.shape[0]
    slices = []
    for dim in range(input.dim()):
        if dim == 0:
            slices.append(indices.flatten())
        else:
            slices.append(slice(None))
    input[tuple(slices)] = updates
    return input


@impl(m, "pagew_op", "CompositeExplicitAutograd")
def pagew_op(input, indices, updates):

    return _pagew_op(input, indices, updates.clone())


@register_fake("rpu::pagew_op")
def pagew_op_meta(input, indices, updates):
    # result = scatter_update_op(input, indices, updates)
    return input


m.define("pager_op(Tensor input, Tensor page_info, Tensor? end_indices) -> Tensor")


def _pager_op(
    input: torch.Tensor,  # [block_num, num_heads, block_size, head_dim]
    page_info: torch.Tensor,  # [batch_size, max_blocks], dtype=torch.int64, -1=invalid
    end_indices: Optional[torch.Tensor] = None,  # [batch_size, 1], dtype=torch.int64
) -> torch.Tensor:
    """
    从 KV cache (input) 中根据页表 (page_info) 和上下文长度 (end_indices)
    提取 KV 数据并组织为固定 shape 的 4D 张量：
        [batch_size, num_heads, max_blocks * block_size, head_dim]

    Args:
        input: KV cache, shape [block_num, num_heads, block_size, head_dim]
        page_info: 页表, shape [batch_size, max_blocks], -1 表示无效块
        end_indices: 上下文长度, shape [batch_size, 1].
                    如果为 None,则使用最大可能长度 (max_blocks * block_size)

    Returns:
        Tensor of shape [batch_size, num_heads, max_blocks * block_size, head_dim]
        无效位置填充 0
    """
    assert page_info.ndim == 2
    batch_size, max_blocks = page_info.shape
    block_num, num_heads, block_size, head_dim = input.shape

    # 处理 end_indices
    if end_indices is None:
        # 使用最大长度
        actual_end_indices = torch.full(
            (batch_size, 1),
            max_blocks * block_size,
            dtype=torch.int64,
            device=input.device,
        )
    else:
        assert end_indices.ndim == 2
        assert end_indices.shape[0] == batch_size
        assert end_indices.shape[1] == 1
        actual_end_indices = end_indices
    # 目标输出的总序列长度
    max_seq_len = max_blocks * block_size

    # 初始化全零输出
    output = torch.zeros(
        batch_size,
        num_heads,
        max_seq_len,
        head_dim,
        dtype=input.dtype,
        device=input.device,
    )

    # 创建有效块掩码
    valid_mask = page_info != -1  # [batch_size, max_blocks]

    # 计算每个块在输出中的起始位置
    block_offsets = torch.arange(max_blocks, device=input.device) * block_size
    block_offsets = block_offsets.unsqueeze(0).expand(
        batch_size, -1
    )  # [batch_size, max_blocks]
    # 计算每个块应贡献的有效 token 数量
    # actual_end_indices: [batch_size, 1]
    # 扩展 actual_end_indices 到 [batch_size, max_blocks]
    expanded_end = actual_end_indices.expand_as(
        block_offsets
    )  # [batch_size, max_blocks]

    # 有效 token 数量 = min(block_size, max(0, expanded_end - block_offsets))
    valid_token_lens = torch.clamp(expanded_end - block_offsets, min=0, max=block_size)
    # 只处理有效块且有有效 tokens 的位置
    process_mask = valid_mask & (valid_token_lens > 0)
    if not process_mask.any():
        print("xxxxxx")
        return output

    # 获取需要处理的位置坐标
    batch_idx, block_j = torch.where(process_mask)
    physical_block_ids = page_info[batch_idx, block_j]
    offsets = block_offsets[batch_idx, block_j]
    lens = valid_token_lens[batch_idx, block_j]
    # 提取对应的物理块数据
    block_data = input[physical_block_ids]  # [N_valid, num_heads, block_size, head_dim]
    # 创建目标位置的索引网格
    n_valid = len(batch_idx)
    h_range = torch.arange(num_heads, device=input.device)
    k_range = torch.arange(block_size, device=input.device)
    d_range = torch.arange(head_dim, device=input.device)

    # 广播索引
    b_idx = batch_idx[:, None, None, None]  # [N, 1, 1, 1]
    h_idx = h_range[None, :, None, None]  # [1, H, 1, 1]
    k_idx = k_range[None, None, :, None]  # [1, 1, B, 1]
    d_idx = d_range[None, None, None, :]  # [1, 1, 1, D]

    # 计算目标位置（考虑截断）
    target_k = offsets[:, None, None, None] + k_idx  # [N, 1, B, 1]

    # 创建掩码：只写入有效的 tokens
    valid_k_mask = k_idx < lens[:, None, None, None]  # [N, 1, B, 1]

    # 使用高级索引写入数据
    output[b_idx, h_idx, target_k, d_idx] = torch.where(
        valid_k_mask,
        block_data,
        torch.zeros_like(block_data),
    )

    return output


@impl(m, "pager_op", "CompositeExplicitAutograd")
def pager_op(input, page_info, end_indices=None):
    return _pager_op(input, page_info, end_indices)


@register_fake("rpu::pager_op")
def pager_op_meta(input, page_info, end_indices=None):
    # result = pager_op(input, page_info, end_indices)
    return input[: page_info.shape[0], ...]


m.define("hc_split_sinkhorn(Tensor mixes, Tensor hc_scale, Tensor hc_base, int hc_mult,\
          int sinkhorn_iters, float eps) -> (Tensor, Tensor, Tensor)")


def _hc_split_sinkhorn(
    mixes: torch.Tensor,  # [batch_num, seq_len, (2 + hc_mult) * hc_mult]
    hc_scale: torch.Tensor,  # [3]
    hc_base: torch.Tensor,  # [(2 + hc_mult) * hc_mult]
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
):
    pre = torch.sigmoid(mixes[..., :hc_mult] * hc_scale[0] + hc_base[:hc_mult]) + eps
    post = 2.0 * torch.sigmoid(
        mixes[..., hc_mult : 2 * hc_mult] * hc_scale[1] + hc_base[hc_mult : 2 * hc_mult]
    )
    comb = mixes[..., 2 * hc_mult :] * hc_scale[2] + hc_base[2 * hc_mult :]
    comb = comb.view(*mixes.shape[:-1], hc_mult, hc_mult)
    comb = torch.softmax(comb, dim=-1) + eps
    comb = comb / (comb.sum(dim=2, keepdim=True) + eps)
    for i in range(max(sinkhorn_iters - 1, 0)):
        comb = comb / (comb.sum(dim=3, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=2, keepdim=True) + eps)
    return pre, post, comb


@impl(m, "hc_split_sinkhorn", "CompositeExplicitAutograd")
def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, eps):
    return _hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, eps)


@register_fake("rpu::hc_split_sinkhorn")
def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, eps):
    batch_num, seq_len, _ = mixes.shape
    pre = mixes.new_empty(batch_num, seq_len, hc_mult)
    post = mixes.new_empty(batch_num, seq_len, hc_mult)
    comb = mixes.new_empty(batch_num, seq_len, hc_mult, hc_mult)
    return pre, post, comb


m.define(
    "hc_pre_op(Tensor x, Tensor hc_fn, Tensor hc_scale, Tensor hc_base, Tensor? weight, \
          float norm_eps, int hc_mult, int sinkhorn_iters, float epsilon) -> (Tensor, Tensor, Tensor)"
)


def _hc_pre(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    weight: Optional[torch.Tensor],
    norm_eps: torch.Tensor,
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    epsilon: float = 1e-6,
):
    shape = x.size()
    x_flat = x.flatten(2)
    x_bf16 = x_flat if x_flat.dtype == torch.bfloat16 else x_flat.to(torch.bfloat16)
    x_norm = torch.ops.rpu.rms_norm_op(x_bf16, weight, norm_eps)
    mixes = F.linear(x_norm.float(), hc_fn.float())
    pre, post, comb = torch.ops.rpu.hc_split_sinkhorn(
        mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, epsilon
    )
    y = torch.matmul(pre.unsqueeze(2).to(torch.bfloat16), x_bf16.view(shape)).squeeze(2)
    return y, post, comb


@impl(m, "hc_pre_op", "CompositeExplicitAutograd")
def hc_pre_op(
    x,
    hc_fn,
    hc_scale,
    hc_base,
    weight,
    norm_eps,
    hc_mult,
    sinkhorn_iters,
    epsilon,
):
    return _hc_pre(
        x,
        hc_fn,
        hc_scale,
        hc_base,
        weight,
        norm_eps,
        hc_mult,
        sinkhorn_iters,
        epsilon,
    )


@register_fake("rpu::hc_pre_op")
def hc_pre_op_meta(
    x,
    hc_fn,
    hc_scale,
    hc_base,
    weight,
    norm_eps,
    hc_mult,
    sinkhorn_iters,
    epsilon,
):
    y = torch.empty(*x.shape[:-2], x.shape[-1], dtype=torch.bfloat16, device=x.device)
    batch_num, seq_len = x.shape[0], x.shape[1]
    post = torch.empty(
        batch_num, seq_len, hc_mult, dtype=torch.float32, device=x.device
    )
    comb = torch.empty(
        batch_num, seq_len, hc_mult, hc_mult, dtype=torch.float32, device=x.device
    )
    return y, post, comb


m.define(
    "gated_delta_rule(Tensor query, Tensor key, Tensor value, Tensor g, Tensor beta, Tensor recurrent_states, float scale, \
          Tensor q_lens, Tensor pre_state_indices, Tensor cur_state_indices, \
          Tensor mask_g, Tensor mask_chunk, Tensor eye) -> (Tensor)"
)


def _gated_delta_rule(
    query: torch.Tensor,  # [1, q_len, key_heads, head_k_dim]
    key: torch.Tensor,  # [1, q_len, key_heads, head_k_dim]
    value: torch.Tensor,  # [1, q_len, value_heads, head_v_dim]
    g: torch.Tensor,  # [1, q_len, value_heads]
    beta: torch.Tensor,  # [1, q_len, value_heads]
    recurrent_states: torch.Tensor,  # [page_num, head_num, block_size, head_dim] (prefix holds [value_heads, head_k_dim, head_v_dim] state)
    scale: float,
    q_lens: torch.Tensor,  # [batch_num, 1]
    pre_state_indices: torch.Tensor,  # [batch_num, 1]  read slot; -1 => no prior state (use zeros)
    cur_state_indices: torch.Tensor,  # [batch_num, 1]  write slot
    mask_g: torch.Tensor,  # [chunk_size, chunk_size]
    mask_chunk: torch.Tensor,  # [chunk_size, chunk_size]
    eye: torch.Tensor,  # [chunk_size, chunk_size]
):
    initial_dtype = query.dtype
    batch_num, _ = q_lens.shape
    q_start_loc = 0
    _, _, key_heads, k_head_dim = key.shape
    _, _, value_heads, v_head_dim = value.shape
    chunk_size, _ = mask_g.shape
    pre_state_indices = pre_state_indices.flatten()
    cur_state_indices = cur_state_indices.flatten()
    # recurrent_states pages are [head_num, block_size, head_dim]; the linear-attn state
    # occupies the leading `state_numel` elements of each page (row-major).
    state_numel = value_heads * k_head_dim * v_head_dim

    for batch_idx in range(batch_num):
        q_len = q_lens[batch_idx]  # the query length of the current batch
        start = q_start_loc  # the start position
        end = q_start_loc + q_len  # the end position

        # fused_recurrent_gated_delta_rule
        if q_len == 1:
            hidden_slice = (slice(None), slice(start, end))  # the query slice

            q_t = query[hidden_slice]
            k_t = key[hidden_slice]
            v_t = value[hidden_slice]
            g_t = g[hidden_slice]
            beta_t = beta[hidden_slice]

            # USE_QK_L2NORM
            q_t = q_t * torch.rsqrt((q_t * q_t).sum(dim=3, keepdim=True) + 1e-6)
            k_t = k_t * torch.rsqrt((k_t * k_t).sum(dim=3, keepdim=True) + 1e-6)

            q_t = q_t * scale
            g_t = g_t.exp()

            g_t = g_t.reshape(
                1, value_heads, 1, 1
            )  # (1, 1, value_heads) -> (1, value_heads, 1, 1)
            pre_idx = pre_state_indices[batch_idx]
            if pre_idx == -1:  # -1 => no prior state, start from zeros
                initial_state = torch.zeros(
                    value_heads,
                    k_head_dim,
                    v_head_dim,
                    dtype=recurrent_states.dtype,
                    device=recurrent_states.device,
                )
            else:  # read leading state_numel elems of the page
                initial_state = (
                    recurrent_states[pre_idx]
                    .reshape(-1)[:state_numel]
                    .reshape(value_heads, k_head_dim, v_head_dim)
                )
            initial_state = initial_state * g_t
            k_t = k_t.reshape(
                1, key_heads, k_head_dim, 1
            )  # (1, 1, key_heads, k_head_dim) -> (1, key_heads, k_head_dim, 1)
            if key_heads != value_heads:
                k_t = k_t.repeat_interleave(value_heads // key_heads, dim=1)  # repeat k
            kv_mem = (initial_state * k_t).sum(dim=2)
            v_t = v_t.reshape(
                1, value_heads, v_head_dim
            )  # (1, 1, value_heads, v_head_dim) -> (1, value_heads, v_head_dim)
            beta_t = beta_t.reshape(
                1, value_heads, 1
            )  # (1, 1, value_heads) -> (1, value_heads, 1)
            delta = (v_t - kv_mem) * beta_t

            initial_state = (initial_state + k_t * delta.unsqueeze(-2)).squeeze(0)
            cur_idx = cur_state_indices[
                batch_idx
            ]  # stride-safe write into leading elems of page
            blk = recurrent_states[cur_idx]
            flat = blk.reshape(-1)
            flat[:state_numel] = initial_state.reshape(-1)
            recurrent_states[cur_idx] = flat.reshape(blk.shape)
            q_t = q_t.reshape(
                1, key_heads, k_head_dim, 1
            )  # (1, 1, key_heads, k_head_dim) -> (1, key_heads, k_head_dim, 1)
            if key_heads != value_heads:
                q_t = q_t.repeat_interleave(value_heads // key_heads, dim=1)  # repeat q
            core_attn_out = (initial_state * q_t).sum(dim=2)
            core_attn_out = core_attn_out.reshape(
                1, 1, value_heads, v_head_dim
            )  # (1, value_heads, v_head_dim) -> (1, 1, value_heads, v_head_dim)

            value[hidden_slice].copy_(core_attn_out)
            q_start_loc += q_len
        # chunk_gated_delta_rule
        else:
            pre_idx = pre_state_indices[batch_idx]
            if pre_idx == -1:  # -1 => no prior state, start from zeros
                initial_state = torch.zeros(
                    value_heads,
                    k_head_dim,
                    v_head_dim,
                    dtype=recurrent_states.dtype,
                    device=recurrent_states.device,
                )
            else:  # read leading state_numel elems of the page
                initial_state = (
                    recurrent_states[pre_idx]
                    .reshape(-1)[:state_numel]
                    .reshape(value_heads, k_head_dim, v_head_dim)
                )

            # for each chunk
            for i in range(0, (q_len + chunk_size - 1) // chunk_size):
                need_pad = (i + 1) * chunk_size > q_len

                if need_pad:
                    hidden_slice = (
                        slice(None),
                        slice(start + i * chunk_size, start + q_len),
                    )  # the query slice
                    pad_size = (chunk_size - q_len % chunk_size) % chunk_size
                else:
                    hidden_slice = (
                        slice(None),
                        slice(start + i * chunk_size, start + (i + 1) * chunk_size),
                    )  # the query slice
                    pad_size = 0

                q_t = query[hidden_slice]
                k_t = key[hidden_slice]
                v_t = value[hidden_slice]
                g_t = g[hidden_slice]
                beta_t = beta[hidden_slice]

                # USE_QK_L2NORM
                q_t = q_t * torch.rsqrt((q_t * q_t).sum(dim=3, keepdim=True) + 1e-6)
                k_t = k_t * torch.rsqrt((k_t * k_t).sum(dim=3, keepdim=True) + 1e-6)

                # pad
                q_t = F.pad(
                    q_t.transpose(1, 2), (0, 0, 0, pad_size)
                )  # (1, len, key_heads, k_head_dim) -> (1, key_heads, chunk_size, k_head_dim)
                k_t = F.pad(
                    k_t.transpose(1, 2), (0, 0, 0, pad_size)
                )  # (1, len, key_heads, k_head_dim) -> (1, key_heads, chunk_size, k_head_dim)
                v_t = F.pad(
                    v_t.transpose(1, 2), (0, 0, 0, pad_size)
                )  # (1, len, value_heads, v_head_dim) -> (1, value_heads, chunk_size, v_head_dim)
                g_t = F.pad(
                    g_t.transpose(1, 2), (0, pad_size)
                )  # (1, len, value_heads) -> (1, value_heads, chunk_size)
                beta_t = F.pad(
                    beta_t.transpose(1, 2), (0, pad_size)
                )  # (1, len, value_heads) -> (1, value_heads, chunk_size)

                q_t = q_t * scale

                if key_heads != value_heads:
                    k_t = k_t.repeat_interleave(
                        value_heads // key_heads, dim=1
                    )  # repeat k

                v_beta = v_t * beta_t.unsqueeze(-1)
                k_beta = k_t * beta_t.unsqueeze(-1)

                # chunk decay
                g_t = torch.cumsum(g_t, dim=-1)
                decay_mask = g_t.unsqueeze(-1) - g_t.unsqueeze(-2)
                decay_mask = decay_mask * mask_g
                decay_mask = decay_mask.exp() * mask_g

                attn = -((k_beta @ k_t.transpose(-1, -2)) * decay_mask) * mask_chunk
                attn = matrix_inv_op(attn) + eye

                v_t = attn @ v_beta
                k_cumdecay = attn @ (k_beta * g_t.exp().unsqueeze(-1))
                if key_heads != value_heads:
                    q_t = q_t.repeat_interleave(
                        value_heads // key_heads, dim=1
                    )  # repeat q
                attn = (q_t @ k_t.transpose(-1, -2) * decay_mask) * mask_g
                v_prime = k_cumdecay @ initial_state
                v_new = v_t - v_prime
                attn_inter = (q_t * g_t[:, :, :, None].exp()) @ initial_state
                core_attn_out = attn_inter + attn @ v_new

                initial_state = (
                    initial_state * g_t[:, :, -1, None, None].exp()
                    + (k_t * (g_t[:, :, -1, None] - g_t).exp()[..., None]).transpose(
                        -1, -2
                    )
                    @ v_new
                ).squeeze(0)

                core_attn_out = core_attn_out.reshape(
                    core_attn_out.shape[0],
                    core_attn_out.shape[1],
                    -1,
                    core_attn_out.shape[-1],
                )
                core_attn_out = core_attn_out[:, :, : (chunk_size - pad_size)]

                core_attn_out = core_attn_out.transpose(1, 2).to(initial_dtype)
                value[hidden_slice].copy_(core_attn_out)
            q_start_loc += q_len
            cur_idx = cur_state_indices[
                batch_idx
            ]  # stride-safe write into leading elems of page
            blk = recurrent_states[cur_idx]
            flat = blk.reshape(-1)
            flat[:state_numel] = initial_state.reshape(-1)
            recurrent_states[cur_idx] = flat.reshape(blk.shape)
    return value


@impl(m, "gated_delta_rule", "CompositeExplicitAutograd")
def gated_delta_rule(
    query,
    key,
    value,
    g,
    beta,
    recurrent_states,
    scale,
    q_lens,
    pre_state_indices,
    cur_state_indices,
    mask_g,
    mask_chunk,
    eye,
):

    return _gated_delta_rule(
        query,
        key,
        value,
        g,
        beta,
        recurrent_states,
        scale,
        q_lens,
        pre_state_indices,
        cur_state_indices,
        mask_g,
        mask_chunk,
        eye,
    )


@register_fake("rpu::gated_delta_rule")
def gated_delta_rule(
    query,
    key,
    value,
    g,
    beta,
    recurrent_states,
    scale,
    q_lens,
    pre_state_indices,
    cur_state_indices,
    mask_g,
    mask_chunk,
    eye,
):

    return torch.empty_like(value)


m.define(
    "tp_shared_slice_op(Tensor x, int[] start_indices, int[] limit_indices, int? strides, int? megatron) -> Tensor"
)


@impl(m, "tp_shared_slice_op", "CompositeExplicitAutograd")
def tp_shared_slice_op(input, start_indices, limit_indices, strides=1, megatron=-1):
    ndim = input.ndim
    assert len(start_indices) == len(limit_indices) == ndim
    if isinstance(strides, int):
        strides = [strides] * ndim
    assert isinstance(strides, list)
    slices = tuple(
        slice(b, e, s) for b, e, s in zip(start_indices, limit_indices, strides)
    )
    return input[slices]


@register_fake("rpu::tp_shared_slice_op")
def tp_shared_slice_op(input, start_indices, limit_indices, strides=1, megatron=-1):
    ndim = input.ndim
    if isinstance(strides, int):
        strides = [strides] * ndim
    assert isinstance(strides, list)
    shape = [(limit_indices[i] - start_indices[i]) // strides[i] for i in range(ndim)]
    return torch.zeros(shape, dtype=input.dtype)


m.define(
    "causal_conv1d_update(Tensor hidden_states, Tensor conv_states, Tensor weight, Tensor q_lens, \
                               Tensor current_indices, Tensor pre_indices, Tensor? bias=None) -> Tensor"
)


def _causal_conv1d_update(
    hidden_states: torch.Tensor,  # [1, q_len, conv_dim]
    conv_states: torch.Tensor,  # [page_num, head_num, block_size, head_dim]
    weight: torch.Tensor,  # [conv_dim, 1, conv_kernel_size, 1]
    q_lens: torch.Tensor,  # [batch_num, 1]
    current_indices: torch.Tensor,  # [batch_num, 1]
    pre_indices: torch.Tensor,  # [batch_num, 1]
    bias: torch.Tensor = None,
):
    _, seq_len, hidden_size = hidden_states.shape
    batch_num, _ = q_lens.shape
    conv_kernel_size = weight.shape[2]
    conv_dim = hidden_size
    current_indices = current_indices.flatten()
    weight = weight.squeeze(-1)
    q_start_loc = 0  # the query start location for each batch item
    for batch_idx in range(batch_num):
        q_len = q_lens[batch_idx]  # the query length of the current batch
        start = q_start_loc  # the start position
        end = q_start_loc + q_len  # the end position
        hidden_slice = (slice(None), slice(start, end), slice(None))  # the query slice
        hidden_states_i = hidden_states[
            hidden_slice
        ]  # get the current batch, shape: [1, seq_len, conv_dim]
        if pre_indices[batch_idx] == -1:
            # conv_state = conv_states[current_indices[batch_idx], :, :, :]
            # conv_state.zero_()
            conv_state = torch.zeros(
                1,
                conv_kernel_size,
                conv_dim,
                dtype=conv_states.dtype,
                device=conv_states.device,
            )
        else:
            conv_state = conv_states[pre_indices[batch_idx]]
            conv_state = conv_state.reshape(1, -1)[
                :, : conv_kernel_size * conv_dim
            ].reshape(1, conv_kernel_size, conv_dim)
        hidden_states_new = torch.cat([conv_state, hidden_states_i], dim=1).to(
            weight.dtype
        )

        new_conv = hidden_states_new[:, -conv_kernel_size:, :].contiguous().view(1, -1)
        # Stride-safe, rank-agnostic in-place write of the leading conv_kernel*conv_dim
        # elements of the block. conv_states may be a non-contiguous paged view (e.g. the
        # transposed full-attention KV cache in the export path), and its per-block rank
        # varies (4D export buffer vs 3D vLLM mamba cache), so we index only dim 0,
        # reshape (which copies when non-contiguous), and assign the block back via
        # __setitem__ so the write reaches the underlying cache either way.
        cur_idx = current_indices[batch_idx]
        block = conv_states[cur_idx]
        flat = block.reshape(-1)
        flat[: conv_kernel_size * conv_dim] = new_conv.reshape(-1)
        conv_states[cur_idx] = flat.reshape(block.shape)

        hidden_states_new = hidden_states_new.transpose(1, 2)
        out = F.conv1d(hidden_states_new, weight, bias, padding=0, groups=hidden_size)
        out = F.silu(out[:, :, 1:])
        if q_len == 1:
            out = out.reshape(1, 1, hidden_size)
        else:
            out = out.transpose(1, 2)
        hidden_states[hidden_slice] = out
        q_start_loc += q_len
    return hidden_states


@impl(m, "causal_conv1d_update", "CompositeExplicitAutograd")
def causal_conv1d_update(
    hidden_states, conv_states, weight, q_lens, current_indices, pre_indices, bias=None
):
    return _causal_conv1d_update(
        hidden_states, conv_states, weight, q_lens, current_indices, pre_indices, bias
    )


@register_fake("rpu::causal_conv1d_update")
def causal_conv1d_update(
    hidden_states, conv_states, weight, q_lens, current_indices, pre_indices, bias=None
):
    return torch.empty_like(hidden_states)


m.define("reduce_avg_op(Tensor x, int dim) -> Tensor")


@impl(m, "reduce_avg_op", "CompositeExplicitAutograd")
def reduce_avg_op(input, dim):
    return input.mean(dim=dim, keepdim=True)


@register_fake("rpu::reduce_avg_op")
def reduce_avg_op_meta(input, dim):
    return input.mean(dim=dim, keepdim=True)


m.define("repeat_interleave_op(Tensor x, int repeats, int dim) -> Tensor")


@impl(m, "repeat_interleave_op", "CompositeExplicitAutograd")
def repeat_interleave(x, repeats=2, dim=2):
    batch_size, sequence_length, _, head_dim = x.shape
    x_l = [x for i in range(repeats)]
    x = torch.cat(x_l, dim + 1)
    return x.reshape(batch_size, sequence_length, -1, head_dim)


@register_fake("rpu::repeat_interleave_op")
def repeat_interleave_meta(x, repeats=2, dim=2):
    new_shape = [i for i in x.shape]
    new_shape[dim] = new_shape[dim] * repeats
    return torch.zeros(new_shape, dtype=x.dtype)


m.define("hc_post_op(Tensor x, Tensor residual, Tensor post, Tensor comb) -> Tensor")


def _hc_post(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
) -> torch.Tensor:
    hc = torch.matmul(comb.transpose(-1, -2).float(), residual.float())
    y = torch.matmul(post.unsqueeze(-1).float(), x.unsqueeze(-2).float()) + hc
    return y


@impl(m, "hc_post_op", "CompositeExplicitAutograd")
def hc_post_op(x, residual, post, comb):
    return _hc_post(x, residual, post, comb)


@register_fake("rpu::hc_post_op")
def hc_post_op_meta(x, residual, post, comb):
    # output = post.unsqueeze(-1) @ x.unsqueeze(-2) + comb^T @ residual
    # output shape: [*batch_dims, post.shape[-1], x.shape[-1]]
    # e.g. x=[1,1,4096], post=[1,1,4] → output=[1,1,4,4096]
    # output dtype is float32 (计算在 float32 下进行)
    out_shape = (*x.shape[:-1], post.shape[-1], x.shape[-1])
    return torch.empty(out_shape, dtype=torch.float32, device=x.device)


if __name__ == "__main__":

    hidden_states = torch.randn([1, 78, 8192], dtype=torch.bfloat16)
    conv_states = torch.zeros([16, 4, 8192], dtype=torch.bfloat16)
    recurrent_states = torch.randn([16, 32, 128, 128], dtype=torch.bfloat16)
    weight = torch.randn([8192, 1, 4, 1], dtype=torch.bfloat16)
    q_lens = torch.tensor([1, 1, 76], dtype=torch.int64).unsqueeze(-1)
    state_indices = torch.tensor([1, 2, 3], dtype=torch.int64).unsqueeze(-1)
    state_mask = torch.tensor((1.0, 1.0, 0), dtype=torch.int64)
    k_buffer = torch.zeros([33, 1, 512, 256], dtype=torch.bfloat16)
    current_indices = torch.tensor([1, 2, 3], dtype=torch.int64).unsqueeze(-1)
    pre_indices = torch.tensor([1, 2, -1], dtype=torch.int64).unsqueeze(-1)
    conv_kernel_size = weight.shape[2]
    conv_dim = weight.shape[0]

    k_buffer.view(-1)[: 16 * conv_kernel_size * conv_dim].copy_(conv_states.view(-1))

    hidden_states = hidden_states.clone()
    mixed_qkv = _causal_conv1d_update(
        hidden_states, k_buffer, weight, q_lens, current_indices, pre_indices
    )

    print(mixed_qkv.shape)

    key_dim = 128 * 16
    value_dim = 128 * 32
    head_k_dim = 128
    head_v_dim = 128
    batch_size = 1
    seq_len = 78

    query = mixed_qkv[:, :, :key_dim]
    key = mixed_qkv[:, :, key_dim : key_dim * 2]
    value = mixed_qkv[:, :, key_dim * 2 :]

    query = query.reshape(batch_size, seq_len, -1, head_k_dim)
    key = key.reshape(batch_size, seq_len, -1, head_k_dim)
    value = value.reshape(batch_size, seq_len, -1, head_v_dim)

    g = torch.randn([batch_size, seq_len, 32], dtype=torch.bfloat16)
    beta = torch.randn([batch_size, seq_len, 32], dtype=torch.bfloat16)

    scale = 1 / (head_k_dim**0.5)
    chunk_size = 64
    mask_g = torch.ones(chunk_size, chunk_size, dtype=torch.bfloat16).tril()
    mask_chunk = torch.ones(chunk_size, chunk_size, dtype=torch.bfloat16).tril(
        diagonal=-1
    )
    eye = torch.eye(chunk_size, dtype=torch.bfloat16)

    _gated_delta_rule(
        query,
        key,
        value,
        g,
        beta,
        recurrent_states,
        scale,
        q_lens,
        state_indices,
        state_mask,
        mask_g,
        mask_chunk,
        eye,
    )

    # def l2norm(x: torch.FloatTensor, dim: int = -1, eps: float = 1e-6):
    #     """This function is intended to align with the l2norm implementation in the FLA library."""
    #     inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    #     return x * inv_norm

    # query = l2norm(query, dim=3, eps=1e-6)
    # key = l2norm(key, dim=3, eps=1e-6)
    # g = g.exp()

    # query = query * self.scale
    # query, key, value, beta, g = [
    #     x.transpose(1, 2) for x in (query, key, value, beta, g)
    # ]

    # batch_size, num_heads, sequence_length, k_head_dim = key.shape
    # v_head_dim = value.shape[-1]

    # k_t = k_t.unsqueeze(-1)
    # print(k_t.shape)
    # print(initial_state.shape)

    # query_states = torch.ones([1, 32, 3, 64])   # [bs, num_attention_heads, q_len, head_dim]
    # key_states = torch.ones([1, 8, 40, 64])    # [bs, num_key_value_heads, seq_len, head_dim]
    # value_states = torch.ones([1, 8, 40, 64])  # [bs, num_key_value_heads, seq_len, head_dim]

    # num_heads = 32

    # scale_value = 1 / math.sqrt(64)

    # key_states = _repeat_kv(key_states, num_heads)
    # value_states = _repeat_kv(value_states, num_heads)

    # print(key_states.shape)

    # attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) * scale_value

    # print(attn_weights.shape)

    # causal_mask = _make_causal_mask(
    #     (attn_weights.shape[0], attn_weights.shape[2]),
    #     dtype=attn_weights.dtype,
    #     device=attn_weights.device,
    #     past_key_values_length=attn_weights.shape[3] - attn_weights.shape[2])

    # print(causal_mask.shape)

    # attn_weights = attn_weights + causal_mask

    # attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
    # attn_output = torch.matmul(attn_weights, value_states)
    # attn_output = attn_output.transpose(1, 2).contiguous() # [bs, q_len, num_attention_heads, head_dim]

    # print(attn_output.shape)

    # tmp_value = torch.rand(1, 8, 2, 64)

    # print(tmp_value.shape)

    # value_states = _scatter_update(value_states, torch.tensor([0, 1]), tmp_value, 2)

    # print(value_states[:, :, 1, :])

    # query_states = torch.ones([1, 32, 3, 64], dtype=torch.bfloat16)   # [bs, num_attention_heads, q_len, head_dim]
    # key_states = torch.ones([64, 8, 16, 64], dtype=torch.bfloat16)    # [num_blocks, num_heads, block_size, head_dim]
    # value_states = torch.ones([64, 8, 16, 64], dtype=torch.bfloat16)  # [num_blocks, num_heads, block_size, head_dim]

    # block_tables = torch.tensor([[0, 1, 2, 3, 4, 5]], dtype=torch.int32)  #[batch_num, max_num_blocks_per_seq]

    # context_lens = torch.tensor([40], dtype=torch.int32)  #[batch_num]
    # q_lens = torch.tensor([3], dtype=torch.int32)          #[batch_num]
    # q_start_locs = torch.tensor([0], dtype=torch.int32)     #[batch_num]

    # output = torch.zeros(query_states.shape, dtype=query_states.dtype)

    # _paged_attention(output, query_states, key_states, value_states, block_tables,
    #                  context_lens, q_lens, q_start_locs, scale_value)
