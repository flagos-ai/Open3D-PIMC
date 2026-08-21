from typing import (
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
    TYPE_CHECKING,
    Union,
    Iterable,
)
import operator
import re
import sympy
import math
from types import NoneType
from dataclasses import dataclass
from types import BuiltinMethodType, BuiltinFunctionType

import torch
import torch.nn.functional as F
from torch import nn
from torch.library import Library, impl, register_fake
from torch.nn.parameter import Parameter
# from torch.fx import (
#     Graph,
#     GraphModule,
#     Node,
# )
import torch.fx as torch_fx
from torch.fx import GraphModule, symbolic_trace
from torch.fx.passes.shape_prop import TensorMetadata
from torch.export.graph_signature import InputSpec as TypingInputSpec
from torch import (
    dtype as TorchDtype,
    FunctionSchema,
)

from torch.fx.node import (
    Argument as NodeArgument,
)

import numpy as np
import os
from torch_mlir import fx


from torch_mlir import ir
from torch_mlir.dialects import torch as torch_d
from torch_mlir.extras.fx_importer import FxImporter

from torch_mlir.compiler_utils import (
    OutputType,
    run_pipeline_with_repro_report,
    lower_mlir_module,
)

import torch_mlir.layer.tx_ops

def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b

def apply_rotary_emb_real(
    x: torch.Tensor, 
    # freqs_cis: torch.Tensor, 
    cos: torch.Tensor,
    sin: torch.Tensor,
    inverse: bool = False
) -> torch.Tensor:    
    # 1. 提取旋转参数的实部和虚部（cos 和 sin）
    # cos = freqs_cis.real  # [seq_len, d//2] 或 [batch, seq_len, d//2]
    # sin = freqs_cis.imag
    
    # 2. 处理逆旋转（取共轭 = sin 取反）
    if inverse:
        sin = -sin
    
    b, s, h, d = x.shape
    # 3. 拆分输入 x 为实部和虚部（相邻配对格式）
    #    x = [r0, i0, r1, i1, ...] → real = [r0, r1, ...], imag = [i0, i1, ...]
    # real = x[..., 0::2]  # 取所有偶数索引（0,2,4,...）
    # imag = x[..., 1::2]  # 取所有奇数索引（1,3,5,...）

    x_half = x.reshape(b, s, h, d // 2, 2)
    x_half = x_half.transpose(3, 4)
    # x_half = x_half.reshape(b, s, h, d)

    # real = x_half[..., : d // 2]
    # imag = x_half[..., d // 2 : ]
    real = x_half[..., 0, :]
    imag = x_half[..., 1, :]
    # 4. 适配 freqs_cis 的形状（广播到 x 的维度）
    #    假设 x.shape = [batch, seq_len, d] 或 [batch, n_head, seq_len, d]
    # if x.ndim == 3:
    #     # x: [batch, seq_len, d]
    #     # cos/sin: [seq_len, d//2] → 扩展为 [1, seq_len, d//2]
    #     cos = cos.unsqueeze(0)  # [1, seq_len, d//2]
    #     sin = sin.unsqueeze(0)
    # else:
    #     # x: [batch, n_head, seq_len, d]
    #     # cos/sin: [seq_len, d//2] → 扩展为 [1, seq_len, 1, d//2]
    #     cos = cos.unsqueeze(0).unsqueeze(2)  # [1, seq_len, 1, d//2]
    #     sin = sin.unsqueeze(0).unsqueeze(2)
    cos = cos.unsqueeze(0).unsqueeze(2)  # [1, seq_len, 1, d//2]
    sin = sin.unsqueeze(0).unsqueeze(2)
    # 5. 应用旋转公式（核心数学变换）
    #    new_real = real * cos - imag * sin
    #    new_imag = real * sin + imag * cos
    new_real = real * cos - imag * sin
    new_imag = real * sin + imag * cos
    
    # 6. 重新组合为相邻配对格式 [r0, i0, r1, i1, ...]
    #    通过 interleaving 操作
    out = torch.stack((new_real, new_imag), dim=-1)  # [..., d//2, 2]
    out = out.reshape(*out.shape[:-2], -1)           # [..., d]
    
    return out.to(x.dtype)

def precompute_freqs_cis_custom(dim, seqlen, original_seq_len, base, factor, beta_fast, beta_slow) -> torch.Tensor:
    def find_correction_dim(num_rotations, dim, base, max_seq_len):
        return dim * math.log(max_seq_len / (num_rotations * 2 * math.pi)) / (2 * math.log(base))

    def find_correction_range(low_rot, high_rot, dim, base, max_seq_len):
        low = math.floor(find_correction_dim(low_rot, dim, base, max_seq_len))
        high = math.ceil(find_correction_dim(high_rot, dim, base, max_seq_len))
        return max(low, 0), min(high, dim - 1)

    def linear_ramp_factor(min_val, max_val, dim):
        if min_val == max_val:
            max_val += 0.001
        linear_func = (torch.arange(dim, dtype=torch.float32) - min_val) / (max_val - min_val)
        return torch.clamp(linear_func, 0, 1)

    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original_seq_len > 0:
        low, high = find_correction_range(beta_fast, beta_slow, dim, base, original_seq_len)
        smooth = 1 - linear_ramp_factor(low, high, dim // 2)
        freqs = freqs / factor * (1 - smooth) + freqs * smooth
    t = torch.arange(seqlen, dtype=torch.float32)
    freqs = torch.outer(t, freqs)
    return freqs

def tensor_to_numpy_for_file(orig_tensor: torch.Tensor, save_bin_path="output.bin"):
    saved_tensor = orig_tensor.detach().cpu()
    dtype = saved_tensor.dtype
    # 非 bfloat16，直接转 numpy
    if dtype != torch.bfloat16:
        arr = saved_tensor.numpy()
        arr.tofile(save_bin_path)
        return arr

    raw_uint16_tensor = saved_tensor.view(torch.uint16)
    arr = raw_uint16_tensor.numpy()
    arr.tofile(save_bin_path)
    return arr

class TestKvCompressor(nn.Module):

    def __init__(
        self,
        norm_variance_epsilon,
        rope_head_dim,
        compress_ratio,
        overlap,
        wkv_weight,
        wgate_weight,
        ape_weight,
        norm_weight,
        head_dim
        ):
        super().__init__()
        self.norm_variance_epsilon = norm_variance_epsilon
        self.rope_head_dim = rope_head_dim
        self.compress_ratio = compress_ratio
        self.overlap = overlap
        self.wkv_weight = wkv_weight
        self.wgate_weight = wgate_weight
        self.ape_weight = ape_weight
        self.norm_weight = norm_weight
        self.head_dim = head_dim

    def forward(self,
            x,
            positions,
            compressor_cos_cache,
            compressor_sin_cache,
            largest_cache,
            cmp_cache,
            state_cache_loc,
            state_block_tables,
            compressor_cache_loc,
            q_lens
            ) -> torch.Tensor:
        
        kv = F.linear(x.float(), self.wkv_weight.to(torch.float32))
        score = F.linear(x.float(), self.wgate_weight.to(torch.float32))

        state = torch.cat((kv, score), dim = 2)
        # state_cache1 = largest_cache.view(torch.float32)   # 新添加算子支持
        # assert(largest_cache.data_ptr() == state_cache.data_ptr())

        if self.overlap:
            state = F.pad(state, (0, self.head_dim * 2 * 2))
            # state_cache = state_cache1.reshape(-1, 4, 2 * self.head_dim * 2 * 2)
        else:
            state = F.pad(state, (0, self.head_dim * 2))
            # state_cache = state_cache1.reshape(-1, 8, 2 * self.head_dim * 2)

        # store the kv and score
        state_cache = torch.ops.rpu.set_paged_kv_op(largest_cache, state, state_cache_loc, q_lens)
        output = torch.ops.rpu.kv_compressor_op(
                    state_cache,
                    state_block_tables,
                    self.ape_weight,
                    cmp_cache,
                    compressor_cache_loc,
                    self.norm_weight,
                    self.norm_variance_epsilon,
                    positions,
                    compressor_cos_cache,
                    compressor_sin_cache,
                    q_lens,
                    self.rope_head_dim,
                    self.compress_ratio,
                    self.overlap,
                    )
        return output, state_cache

import sys
if __name__ == "__main__":
    args = sys.argv[1:]
    command = "0"
    if not args:
        print("未提供参数，请输入使用 '4或者128'，分别代表c4a或c128a。eg：python test_kv_compressor.py 4")
        sys.exit()
    else:
        command = args[0].lower()
    compress_ratio=128
    if command == "4":
        compress_ratio=4
    norm_variance_epsilon=1e-06
    rope_head_dim=64
    overlap = int(compress_ratio == 4)
    print(f"overlap {overlap}")
    max_seq_len = 2048
    state_block_size = 8 if compress_ratio == 128 else 4 # 8 for c128a/ 4 for c4a
    state_block_num = max_seq_len // state_block_size + 1
    kv_block_size = 2 if compress_ratio == 128 else 64 # 2 for c128a/ 64 for c4a
    kv_block_num = max_seq_len // compress_ratio // kv_block_size + 1 
    hidden_size = 4096
    head_dim = 512
    coff = 1 + overlap
    print(f"coff {coff}")

    # ---- Multi-batch 构造（prefill + decode 混合）----
    # 每个 batch 的两条 seq 信息：
    #   seq_lens[i]      = 该 batch 当前步要喂的 token 数（prefill = 真实 seqlen，decode = 1）
    #   seq_len_p_d[i]   = 该 batch 累计 seqlen（prefill = seqlen，decode = 已有历史长度）
    #   判定：seq_lens[i] == seq_len_p_d[i] ⇒ prefill；否则（seq_lens[i] == 1）⇒ decode
    # 与 op 内部循环匹配（tx_ops.py 1664-1691）：seq 维度上所有 batch concat，
    # positions / state_cache_loc / sparse_cache_loc 都是 [..., total_seq_len, ...]。
    seqlen1 = 135
    seqlen2 = 375
    # seq_lens     = [1, seqlen2]
    seq_lens     = [seqlen1, 1]         # 当前步喂的 token 数（batch0=prefill 15, batch1=decode 1）
    seq_len_p_d  = [seqlen1, seqlen2]   # 累计 seqlen（batch1 历史 = 7）
    batch_size = len(seq_lens)
    total_seq_len = sum(seq_lens)
    is_prefill = [seq_lens[i] == seq_len_p_d[i] for i in range(batch_size)]
    assert total_seq_len <= max_seq_len, f"{total_seq_len=} exceeds {max_seq_len=}"
    print(f"batch_size={batch_size}, seq_lens={seq_lens}, seq_len_p_d={seq_len_p_d}, "
          f"is_prefill={is_prefill}, total_seq_len={total_seq_len}")

    # input: [1, total_seq_len, hidden_size]
    input_tensor = torch.randn((1, total_seq_len, hidden_size), dtype=torch.bfloat16)
    print(f"input_tensor {input_tensor.shape} {input_tensor.dtype}")

    # positions:
    #   prefill: arange(seqlen)        — batch-local 0..s-1
    #   decode:  [seq_len_p_d[i]]      — 当前 token 的 0-indexed 绝对位置 = 历史长度
    s_list = []
    for i in range(batch_size):
        if is_prefill[i]:
            a = torch.arange(seq_lens[i], dtype=torch.int64)
        else:
            a = torch.tensor([seq_len_p_d[i]], dtype=torch.int64)
        s_list.append(a)
    positions = torch.cat(s_list, dim=0).unsqueeze(-1)

    # q_lens: [batch_size, 1]（TX8BE 后端 set_paged_kv_op verifier 要求 2D）
    q_lens = torch.tensor(seq_lens, dtype=torch.int64).unsqueeze(-1)

    # 共享的 state cache pool（所有 batch 共用同一块 kv_state/score_state 缓存）
    # kv_state_cache = torch.zeros((state_block_num, state_block_size, coff * head_dim), dtype=torch.float32)
    # score_state_cache = torch.zeros((state_block_num, state_block_size, coff * head_dim), dtype=torch.float32)
    block_size = 64
    chunk_size = 2048
    num_blocks = 8
    num_blocks = max(chunk_size // block_size, num_blocks)
    sparse_block_num = chunk_size // 256
    c4a_block_num = chunk_size // 4
    c128a_block_num = chunk_size // 8
    large_cache = torch.zeros((sparse_block_num + num_blocks + num_blocks + c4a_block_num + c128a_block_num, block_size, head_dim), dtype=torch.bfloat16)

    # state_block_tables: [batch_size, max_blocks_per_batch]
    #   per-token 张量（input/positions/state_cache_loc/sparse_cache_loc）decode 只占 1 个位置，
    #   但 state_block_tables 行 *必须* 容纳"历史+当前"全部 block —— op 内部用
    #   `(position - C) / block_size + arange(block_num)` 出来的下标去查这一行（见 tx_ops.py 1683-1691），
    #   位置 N 的 decode 会去取 block_indices = [N//bs - block_num + 1 .. N//bs]，需要这些下标都在范围内。
    #   - prefill batch：要容纳 seqlen 个 slot ⇒ ceil(seq_lens[i] / state_block_size)
    #   - decode  batch：要容纳"历史 + 当前"共 seq_len_p_d[i]+1 个 slot
    #                   ⇒ ceil((seq_len_p_d[i]+1) / state_block_size)
    blocks_per_batch = []
    for i in range(batch_size):
        slots_needed = seq_lens[i] if is_prefill[i] else (seq_len_p_d[i] + 1)
        blocks_per_batch.append(ceil_div(slots_needed, state_block_size))
    max_blocks_per_batch = max(blocks_per_batch)
    total_blocks_used = sum(blocks_per_batch)
    assert total_blocks_used + 1 <= state_block_num, \
        f"need {total_blocks_used + 1} state blocks, only have {state_block_num}"
    # 为所有 batch 互不重叠地分配 block id（1..total_blocks_used）
    all_ids = torch.randperm(total_blocks_used) + 1
    rows = []
    cursor = 0
    for b in range(batch_size):
        nb = blocks_per_batch[b]
        row = all_ids[cursor:cursor + nb]
        if nb < max_blocks_per_batch:
            row = torch.cat([row, torch.zeros(max_blocks_per_batch - nb, dtype=torch.int64)], dim=0)
        rows.append(row)
        cursor += nb
    state_block_tables = torch.stack(rows, dim=0)
    print(f"state_block_tables {state_block_tables.shape} =\n{state_block_tables}")

    # state_cache_loc: 该 batch 这一步要 *写* 的 cache slot 位置
    #   每个 batch 内把 block_tables 展开成"该 batch 拥有的所有 cache slot"（按 block 顺序）：
    #     full_slots[k] = block_tables[b][k // bs] * bs + (k % bs)
    #   - prefill batch：前 seqlen 个 slot 都要写 ⇒ full_slots[:seq_lens[b]]
    #   - decode  batch：只写 1 个 slot，位置 = 当前 token 的 0-indexed 绝对位置
    #                   ⇒ full_slots[seq_len_p_d[b]:seq_len_p_d[b]+1]
    state_cache_loc_parts = []
    for b in range(batch_size):
        nb = blocks_per_batch[b]
        bt = state_block_tables[b, :nb].unsqueeze(0)                                   # [1, nb]
        slot_in_block = torch.arange(state_block_size, dtype=torch.int64).unsqueeze(1) # [bs, 1]
        full_slots = (bt * state_block_size + slot_in_block).transpose(0, 1).flatten() # [nb * bs]
        if is_prefill[b]:
            loc = full_slots[:seq_lens[b]]
        else:
            loc = full_slots[seq_len_p_d[b]:seq_len_p_d[b] + 1]
        state_cache_loc_parts.append(loc)
    state_cache_loc = torch.cat(state_cache_loc_parts, dim=0).unsqueeze(0)             # [1, total_seq_len]
    print(f"state_cache_loc {state_cache_loc.shape}")

    kv_sparse_cache = torch.zeros((kv_block_num, kv_block_size, head_dim), dtype=torch.bfloat16)
    sparse_cache_loc = torch.full((1, total_seq_len), -1, dtype=torch.int64)   # [1, total_seq_len]

    max_position_embeddings = 1048576 # max_seq_len = 1024 * 1024
    original_seq_len = 65536
    compress_rope_theta = 160000.0
    rope_theta = 10000.0
    rope_factor=16.0
    beta_fast=32
    beta_slow=1
    freqs_cis = precompute_freqs_cis_custom(
        dim=rope_head_dim,
        seqlen=max_position_embeddings,
        original_seq_len=original_seq_len if compress_ratio > 0 else 0,
        base=compress_rope_theta if compress_ratio > 0 else rope_theta,
        factor=rope_factor,
        beta_fast=beta_fast,
        beta_slow=beta_slow,
    )
    compressor_cos_cache = freqs_cis.cos()
    compressor_sin_cache = freqs_cis.sin()                     # torch.Size([1048576, 32]) torch.float32
    print(f"sin_cache {compressor_sin_cache.shape} {compressor_sin_cache.dtype}")

    # sparse_cache_loc：
    #   - prefill batch：在 [0, seq_lens[b]) 内 (local_i + 1) % ratio == 0 的位置置 slot_temp++
    #   - decode  batch：当前 token 的 1-indexed 序号 = seq_len_p_d[b] + 1，
    #                    若 (seq_len_p_d[b] + 1) % ratio == 0 则该 1 个槽位置 slot_temp++
    # slot_temp 从 kv_block_size 起，留出第 0 个 block 做哑块。
    slot_temp = kv_block_size
    token_start = 0
    for b in range(batch_size):
        if is_prefill[b]:
            for local_i in range(seq_lens[b]):
                if ((local_i + 1) % compress_ratio) == 0:
                    sparse_cache_loc[0, token_start + local_i] = slot_temp
                    slot_temp = slot_temp + 1
        else:
            if ((seq_len_p_d[b] + 1) % compress_ratio) == 0:
                sparse_cache_loc[0, token_start] = slot_temp
                slot_temp = slot_temp + 1
        token_start += seq_lens[b]

    os.makedirs('kv_compressor', exist_ok=True)
    os.makedirs('kv_compressor/ref_data', exist_ok=True)

    tensor_to_numpy_for_file(input_tensor, "kv_compressor/ref_data/in0.bin")
    np.array(positions).tofile("kv_compressor/ref_data/in1.bin")
    np.array(compressor_cos_cache).tofile("kv_compressor/ref_data/in2.bin")
    np.array(compressor_sin_cache).tofile("kv_compressor/ref_data/in3.bin")
    # np.array(large_cache).tofile("kv_compressor/ref_data/in4.bin")
    tensor_to_numpy_for_file(large_cache, "kv_compressor/ref_data/in4.bin")
    tensor_to_numpy_for_file(kv_sparse_cache, "kv_compressor/ref_data/in5.bin")
    np.array(state_cache_loc).tofile("kv_compressor/ref_data/in6.bin")
    np.array(state_block_tables).tofile("kv_compressor/ref_data/in7.bin")
    np.array(sparse_cache_loc).tofile("kv_compressor/ref_data/in8.bin")
    np.array(q_lens).tofile("kv_compressor/ref_data/in9.bin")

    wkv_weight = torch.randn((coff * head_dim, hidden_size), dtype=torch.bfloat16)
    wgate_weight = torch.randn((coff * head_dim, hidden_size), dtype=torch.bfloat16)
    ape_weight = torch.randn((compress_ratio, coff * head_dim), dtype=torch.float32)
    norm_weight = torch.randn((head_dim), dtype=torch.float32)
    model = TestKvCompressor(norm_variance_epsilon, rope_head_dim, compress_ratio, overlap, wkv_weight, \
                                     wgate_weight, ape_weight, norm_weight, head_dim).eval()
    output_tensor, state_cache = model.forward(
            input_tensor,
            positions,
            compressor_cos_cache,
            compressor_sin_cache,
            large_cache,
            kv_sparse_cache,
            state_cache_loc,
            state_block_tables,
            sparse_cache_loc,
            q_lens)
    tensor_to_numpy_for_file(output_tensor, "kv_compressor/ref_data/out0_ref.bin")
    np.array(state_cache).tofile("kv_compressor/ref_data/out1_ref.bin")

    # traced = symbolic_trace(kv_compressor)
    prog = torch.export.export(
        model,
        (input_tensor,
        positions,
        compressor_cos_cache,
        compressor_sin_cache,
        large_cache,
        kv_sparse_cache,
        state_cache_loc,
        state_block_tables,
        sparse_cache_loc,
        q_lens),
        strict=False
    )

    print("=" * 20 + "exported_program" + "=" * 20)
    # print(prog)
    module = fx.export_and_import(
        prog,
        output_type=OutputType.TX8BE,
        # output_type=OutputType.TORCH,
        enable_ir_printing=False,
        verbose=False,
    )

    # print(module)

    def export_bc_file(module, filename):

        binary_data = module.operation.get_asm(binary=True)

        with open(filename, "wb") as f:
            f.write(binary_data)
            print(f"write {filename} successfully!")
    mlir_file = f"kv_compressor/kv_compressor.mlir"
    export_bc_file(module, mlir_file)
    # 读取生成的 MLIR 文件
    with open(mlir_file, 'rb') as f:
        mlir_content = f.read()

    try:
        decoded = mlir_content[:5800].decode('utf-8', errors='ignore')
        print("生成的 MLIR 文件前5800字节:")
        print(decoded)
    except:
        print("无法解码 MLIR 文件内容")
    