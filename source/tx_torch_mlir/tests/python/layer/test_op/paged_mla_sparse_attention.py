import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
from typing import List
import numpy as np
import math
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig


@dataclass
class PagedMLASparseAttentionOpConfig(BaseOpConfig):
    # qrope shape
    qrope_shape: List[int]
    # qnope shape
    qnope_shape: List[int]
    # krope shape
    krope_shape: List[int]
    # kv shape
    kv_shape: List[int]
    # output [1, q_len, num_attention_heads * head_dim]
    out_shape: List[int] = field(default_factory=list)
    # data type
    dtype: str = "float16"
    seed: int = 0
    # input range [-input_range, input_range]
    input_range: float = 1.0

    @property
    def num_inputs(self) -> int:
        return 8

    def get_input_shapes(self) -> List[List[int]]:
        return [self.qrope_shape, self.qnope_shape, self.krope_shape, self.kv_shape]


class TestPagedMLASparseAttention(BaseTestOp):
    CONFIG_CLS = PagedMLASparseAttentionOpConfig

    def _create_weights(self):
        config = self.config

        self.scale_value = 1 / math.sqrt(192)

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        qrope_states = inputs[0]
        qnope_states = inputs[1]
        krope_states = inputs[2]
        kv_states = inputs[3]
        block_tables = inputs[4]
        context_lens = inputs[5]
        q_lens = inputs[6]
        topk_indices = inputs[7]

        out = torch.ops.rpu.paged_mla_sparse_attention_op(
            qrope_states,
            qnope_states,
            krope_states,
            kv_states,
            block_tables,
            context_lens,
            q_lens,
            self.scale_value,
            topk_indices,
        )
        return out

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config

        qrope_states = torch.tensor(
            np.random.uniform(-1.0, 1.0, size=config.qrope_shape)
        ).half()
        qnope_states = torch.tensor(
            np.random.uniform(-1.0, 1.0, size=config.qnope_shape)
        ).half()
        krope_states = torch.tensor(
            np.random.uniform(-1.0, 1.0, size=config.krope_shape)
        ).half()
        kv_states = torch.tensor(
            np.random.uniform(-1.0, 1.0, size=config.kv_shape)
        ).half()

        kv_length = 3000  # including q length
        block_size = config.krope_shape[1]
        block_num = config.krope_shape[0]
        batch_blocks_num = (kv_length + 1) // block_size + 1
        batch_block_indices = [i + 1 for i in range(batch_blocks_num)]
        batch_block_tables = torch.tensor([batch_block_indices], dtype=torch.int64)

        block_tables = torch.zeros(
            (1, block_num), dtype=torch.int64
        )  # [batch_num, max_num_blocks_per_seq]
        block_tables[0][0 : batch_block_tables.size(1)] = batch_block_tables[0]

        context_lens = torch.ones([1, 1], dtype=torch.int64)  # [batch_num, 1]
        context_lens[0, 0] = kv_length

        q_lens = torch.ones([1, 1], dtype=torch.int64)  # [batch_num, 1]
        q_lens[0, 0] = 1

        topk_indices = (
            torch.ones((1, 2048), dtype=torch.int64) * -1
        )  # [q_len, topk_num]
        topk_indices[0] = torch.randperm(kv_length - 1)[0:2048].sort().values

        print(f"")
        print(f"---------------------------debug-----------------------------")
        print(f"block_size: {block_size}")
        print(f"kv_length(including q): {kv_length}")
        print(f"block_tables: {block_tables}")
        print(f"context_lens: {context_lens}")
        print(f"q_lens: {q_lens}")
        print(f"tokp_indices shape: {topk_indices.shape}")
        print(f"topk_indices: {topk_indices}")
        print(f"topk_indices[0][0:10]: {topk_indices[0][0:10]}")
        print(f"---------------------------debug------------------------------")
        print(f"")

        return [
            qrope_states,
            qnope_states,
            krope_states,
            kv_states,
            block_tables,
            context_lens,
            q_lens,
            topk_indices,
        ]

    @classmethod
    def create_test_cases(cls) -> List[PagedMLASparseAttentionOpConfig]:
        test_cases = [
            PagedMLASparseAttentionOpConfig(
                qrope_shape=[
                    1,
                    64,
                    1,
                    64,
                ],  # [1, num_attention_heads, q_len, head_dim_0]
                qnope_shape=[
                    1,
                    64,
                    1,
                    512,
                ],  # [1, num_attention_heads, q_len, head_dim_1]
                krope_shape=[17, 256, 64],  # [num_blocks, block_size, head_dim_1]
                kv_shape=[17, 256, 512],  # [num_blocks, block_size, head_dim_0]
                out_shape=[1, 128, 1, 512],  # [1, num_heads, seq length, head_dim]
                input_range=1.0,
            ),
            #     qrope_shape=[1, 64, 1, 64],      # [1, num_attention_heads, q_len, head_dim_0]
            #     qnope_shape=[1, 64, 1, 512],     # [1, num_attention_heads, q_len, head_dim_1]
            #     krope_shape=[129, 512, 64],      # [num_blocks, block_size, head_dim_1]
            #     kv_shape=[129, 512, 512],        # [num_blocks, block_size, head_dim_0]
            #     out_shape=[1, 64, 1, 512],       # [1, num_heads, seq length, head_dim]
            # )
        ]
        return test_cases
