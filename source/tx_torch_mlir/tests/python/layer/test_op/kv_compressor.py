import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
import torch.nn as nn
import torch.nn.functional as F
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig
import math


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def apply_rotary_emb_real(
    x: torch.Tensor,
    # freqs_cis: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    inverse: bool = False,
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
    #     # x: [batch, seq_len, d]
    #     # cos/sin: [seq_len, d//2] → 扩展为 [1, seq_len, d//2]
    #     cos = cos.unsqueeze(0)  # [1, seq_len, d//2]
    #     sin = sin.unsqueeze(0)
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
    out = out.reshape(*out.shape[:-2], -1)  # [..., d]

    return out.to(x.dtype)


def precompute_freqs_cis_custom(
    dim, seqlen, original_seq_len, base, factor, beta_fast, beta_slow
) -> torch.Tensor:
    def find_correction_dim(num_rotations, dim, base, max_seq_len):
        return (
            dim
            * math.log(max_seq_len / (num_rotations * 2 * math.pi))
            / (2 * math.log(base))
        )

    def find_correction_range(low_rot, high_rot, dim, base, max_seq_len):
        low = math.floor(find_correction_dim(low_rot, dim, base, max_seq_len))
        high = math.ceil(find_correction_dim(high_rot, dim, base, max_seq_len))
        return max(low, 0), min(high, dim - 1)

    def linear_ramp_factor(min_val, max_val, dim):
        if min_val == max_val:
            max_val += 0.001
        linear_func = (torch.arange(dim, dtype=torch.float32) - min_val) / (
            max_val - min_val
        )
        return torch.clamp(linear_func, 0, 1)

    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original_seq_len > 0:
        low, high = find_correction_range(
            beta_fast, beta_slow, dim, base, original_seq_len
        )
        smooth = 1 - linear_ramp_factor(low, high, dim // 2)
        freqs = freqs / factor * (1 - smooth) + freqs * smooth
    t = torch.arange(seqlen, dtype=torch.float32)
    freqs = torch.outer(t, freqs)
    return freqs


@dataclass
class KvCompressorOpConfig(BaseOpConfig):
    dtype: str = "bf16"
    rope_head_dim: int = 64
    compress_ratio: int = 128
    norm_variance_epsilon: float = 1.0
    seqlen: int = 130

    @property
    def num_inputs(self) -> int:
        return 1


class TestKvCompressor(BaseTestOp):
    CONFIG_CLS = KvCompressorOpConfig

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        kv_state_cache = inputs[0]
        state_block_tables = inputs[1]
        ape_weight = inputs[2]
        kv_sparse_cache = inputs[3]
        sparse_cache_loc = inputs[4]
        norm_weight = inputs[5]
        positions = inputs[6]
        cos_cache = inputs[7]
        sin_cache = inputs[8]
        q_lens = inputs[9]
        score_state_cache = None
        output = torch.ops.rpu.kv_compressor_op(
            kv_state_cache,
            state_block_tables,
            ape_weight,
            kv_sparse_cache,
            sparse_cache_loc,
            norm_weight,
            self.norm_variance_epsilon,
            positions,
            cos_cache,
            sin_cache,
            q_lens,
            self.rope_head_dim,
            self.compress_ratio,
            self.overlap,
            score_state_cache,
        )
        return output

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        self.norm_variance_epsilon = config.norm_variance_epsilon
        self.rope_head_dim = config.rope_head_dim
        self.compress_ratio = config.compress_ratio

        self.overlap = int(self.compress_ratio == 4)
        print(f"overlap {self.overlap}")
        seq_len = config.seqlen
        max_seq_len = 4096
        state_block_size = (
            8 if self.compress_ratio == 128 else 4
        )  # 8 for c128a/ 4 for c4a
        # state_block_num = 64
        state_block_num = max_seq_len // state_block_size + 1

        kv_block_size = (
            2 if self.compress_ratio == 128 else 64
        )  # 2 for c128a/ 64 for c4a
        # kv_block_num = 8
        kv_block_num = max_seq_len // self.compress_ratio // kv_block_size + 1

        hidden_size = 4096
        head_dim = 512
        coff = 1 + self.overlap

        positions = torch.arange(seq_len, dtype=torch.int64).unsqueeze(
            -1
        )  # [seq_len, 1]

        kv_state_cache = torch.randn(
            (state_block_num, state_block_size, coff * head_dim), dtype=torch.float32
        )  # [block_num, block_size, head_dim]
        score_state_cache = torch.randn(
            (state_block_num, state_block_size, coff * head_dim), dtype=torch.float32
        )  # [block_num, block_size, head_dim]
        state = torch.cat((kv_state_cache, score_state_cache), dim=2)
        state = F.pad(state, (0, coff * head_dim * 2))
        ape_weight = torch.randn(
            (self.compress_ratio, coff * head_dim), dtype=torch.float32
        )
        norm_weight = torch.randn((head_dim), dtype=torch.float32)

        state_block_tables = torch.arange(
            ceil_div(seq_len, state_block_size), dtype=torch.int64
        )  # [bsz, max_num_blocks_per_seq]
        state_block_tables = state_block_tables + 1
        idx = torch.randperm(state_block_tables.shape[0])
        state_block_tables = state_block_tables[idx].unsqueeze(0)
        state_block_slot = torch.arange(state_block_size, dtype=torch.int64).unsqueeze(
            1
        )

        state_cache_loc = state_block_tables * state_block_size + state_block_slot
        state_cache_loc = state_cache_loc.transpose(0, 1).flatten()
        state_cache_loc = state_cache_loc[:seq_len].unsqueeze(0)  # [1, seq_len]

        print(f"state_block_tables {state_block_tables.shape}")

        q_lens = torch.ones([1], dtype=torch.int64) * seq_len  # [bsz, 1]
        q_lens = q_lens.unsqueeze(0)

        kv_sparse_cache = torch.zeros(
            (kv_block_num, kv_block_size, head_dim), dtype=torch.bfloat16
        )  # [block_num, block_size, head_dim]

        sparse_cache_loc = torch.ones(seq_len, dtype=torch.int64).unsqueeze(0) * -1
        # [1, seq_len]

        max_position_embeddings = 1048576  # max_seq_len = 1024 * 1024
        original_seq_len = 65536
        compress_rope_theta = 160000.0
        rope_theta = 10000.0
        rope_factor = 16.0
        beta_fast = 32
        beta_slow = 1
        freqs_cis = precompute_freqs_cis_custom(
            dim=self.rope_head_dim,
            seqlen=max_position_embeddings,
            original_seq_len=original_seq_len if self.compress_ratio > 0 else 0,
            base=compress_rope_theta if self.compress_ratio > 0 else rope_theta,
            factor=rope_factor,
            beta_fast=beta_fast,
            beta_slow=beta_slow,
        )
        cos_cache = freqs_cis.cos()
        sin_cache = freqs_cis.sin()  # torch.Size([1048576, 32]) torch.float32

        slot_temp = kv_block_size
        for i in range(seq_len):
            if ((i + 1) % self.compress_ratio) == 0:
                sparse_cache_loc[0, i] = slot_temp
                slot_temp = slot_temp + 1
        input_data = []
        input_data.append(state)
        input_data.append(state_block_tables)
        input_data.append(ape_weight)
        input_data.append(kv_sparse_cache)
        input_data.append(sparse_cache_loc)
        input_data.append(norm_weight)
        input_data.append(positions)
        input_data.append(cos_cache)
        input_data.append(sin_cache)
        input_data.append(q_lens)
        return input_data

    @classmethod
    def create_test_cases(cls) -> List[KvCompressorOpConfig]:
        test_cases = [
            KvCompressorOpConfig(
                rope_head_dim=64,
                compress_ratio=128,
                norm_variance_epsilon=1e-06,
                seqlen=389,
            ),
            KvCompressorOpConfig(
                rope_head_dim=64,
                compress_ratio=4,
                norm_variance_epsilon=1e-06,
                seqlen=3,
            ),
            KvCompressorOpConfig(
                rope_head_dim=64,
                compress_ratio=4,
                norm_variance_epsilon=1e-06,
                seqlen=27,
            ),
            KvCompressorOpConfig(
                rope_head_dim=64,
                compress_ratio=4,
                norm_variance_epsilon=1e-06,
                seqlen=251,
            ),
            KvCompressorOpConfig(
                rope_head_dim=64,
                compress_ratio=128,
                norm_variance_epsilon=1e-06,
                seqlen=258,
            ),
            KvCompressorOpConfig(
                rope_head_dim=64,
                compress_ratio=128,
                norm_variance_epsilon=1e-06,
                seqlen=503,
            ),
        ]

        return test_cases
