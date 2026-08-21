import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
from typing import List
import numpy as np
import math
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig


def up_div(a, b):
    return (a - 1) // b + 1


@dataclass
class PagedSparseAttentionOpConfig(BaseOpConfig):
    seq_len: int = (1,)
    start_pos: int = (0,)
    num_heads: int = (64,)
    head_dim: int = (512,)
    max_num_blocks: int = (33,)
    block_size: int = (64,)
    window_size: int = (128,)
    compress_ratio: int = (0,)
    # data type
    dtype: str = "float16"
    seed: int = 0
    # input range [-input_range, input_range]
    input_range: float = 1.0

    @property
    def num_inputs(self) -> int:
        return 9

    def get_input_shapes(self) -> List[List[int]]:
        return [self.q_shape, self.kv_shape, self.attn_sink_shape]


class TestPagedSparseAttention(BaseTestOp):
    CONFIG_CLS = PagedSparseAttentionOpConfig

    def _create_weights(self):
        config = self.config

        self.seq_len = self.config.seq_len
        self.start_pos = self.config.start_pos
        self.head_dim = self.config.head_dim
        self.num_heads = self.config.num_heads
        self.max_block_num = self.config.max_num_blocks
        self.block_size = self.config.block_size
        self.window_size = self.config.window_size
        self.compress_ratio = self.config.compress_ratio
        self.scale_value = 1.0 / math.sqrt(self.head_dim)

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        """
        q_states, kv_states, block_tables, context_lens, q_lens,
        attn_sink, scale_value, window_size, kv_sparse_cache=None,
        sparse_block_tables=None, sparse_context_lens=None,
        compress_ratio=None
        """

        if self.compress_ratio == 0:
            out = torch.ops.rpu.paged_sparse_attention_op(
                inputs[0],
                inputs[1],
                inputs[2],
                inputs[3],
                inputs[4],
                inputs[5],
                self.scale_value,
                self.window_size,
            )
        else:
            out = torch.ops.rpu.paged_sparse_attention_op(
                inputs[0],
                inputs[1],
                inputs[2],
                inputs[3],
                inputs[4],
                inputs[5],
                self.scale_value,
                self.window_size,
                inputs[6],
                inputs[7],
                inputs[8],
                self.compress_ratio,
            )
        return out

    def gen_input_data(self) -> List[torch.Tensor]:
        assert len(self.start_pos) == len(self.seq_len)
        batch_size = len(self.seq_len)
        q_states = torch.tensor(
            np.random.uniform(
                -1.0, 1.0, size=(1, self.num_heads, sum(self.seq_len), self.head_dim)
            )
        ).half()
        kv_states = torch.tensor(
            np.random.uniform(
                -1.0, 1.0, size=(self.max_block_num, self.block_size, self.head_dim)
            )
        ).half()
        attn_sink = torch.tensor(
            np.random.uniform(-1.0, 1.0, size=(self.num_heads,)), dtype=torch.float32
        )
        block_tables = torch.zeros([batch_size, self.max_block_num], dtype=torch.int64)
        context_lens = torch.ones([batch_size, 1], dtype=torch.int64)
        q_lens = torch.ones([batch_size, 1], dtype=torch.int64)

        for i in range(batch_size):
            i_context_len = self.start_pos[i] + self.seq_len[i]
            block_num = up_div(i_context_len, self.block_size)
            assert block_num < self.max_block_num
            for j in range(block_num):
                block_tables[i, j] = j + 1
            context_lens[i, 0] = i_context_len
            q_lens[i, 0] = self.seq_len[i]
        if self.compress_ratio == 0:
            return [q_states, kv_states, block_tables, context_lens, q_lens, attn_sink]

        sparse_block_size = 2 if self.compress_ratio == 128 else 64
        sparse_block_tables = torch.zeros(
            [batch_size, self.max_block_num], dtype=torch.int64
        )
        sparse_kv_states = torch.tensor(
            np.random.uniform(
                -1.0, 1.0, size=(self.max_block_num, sparse_block_size, self.head_dim)
            )
        ).half()
        sparse_context_lens = torch.zeros([batch_size, 1], dtype=torch.int64)
        for i in range(batch_size):
            i_sparse_context_len = context_lens[i] // self.compress_ratio
            sparse_context_lens[i, 0] = i_sparse_context_len
            sparse_block_num = up_div(i_sparse_context_len, sparse_block_size)
            assert sparse_block_num < self.max_block_num
            for j in range(sparse_block_num):
                sparse_block_tables[i, j] = j + 1
        return [
            q_states,
            kv_states,
            block_tables,
            context_lens,
            q_lens,
            attn_sink,
            sparse_kv_states,
            sparse_block_tables,
            sparse_context_lens,
        ]

    @classmethod
    def create_test_cases(cls) -> List[PagedSparseAttentionOpConfig]:
        test_cases = [
            PagedSparseAttentionOpConfig(
                start_pos=[0],
                seq_len=[128],
                num_heads=64,
                head_dim=512,
                max_num_blocks=65,
                block_size=64,
                window_size=128,
                compress_ratio=0,
            ),
            PagedSparseAttentionOpConfig(
                start_pos=[0],
                seq_len=[128],
                num_heads=64,
                head_dim=512,
                max_num_blocks=65,
                block_size=64,
                window_size=128,
                compress_ratio=4,
            ),
            PagedSparseAttentionOpConfig(
                start_pos=[0],
                seq_len=[128],
                num_heads=64,
                head_dim=512,
                max_num_blocks=65,
                block_size=64,
                window_size=128,
                compress_ratio=128,
            ),
            PagedSparseAttentionOpConfig(
                start_pos=[200, 0, 400, 600],
                seq_len=[2, 200, 300, 2],
                num_heads=64,
                head_dim=512,
                max_num_blocks=65,
                block_size=64,
                window_size=128,
                compress_ratio=4,
            ),
        ]
        return test_cases
