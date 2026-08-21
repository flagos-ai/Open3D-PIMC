import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
from typing import List
import numpy as np
import math
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig


@dataclass
class PagedAttnScoreTopkOpConfig(BaseOpConfig):

    # qrope shape
    qrope_shape: List[int]
    # qnope shape
    qnope_shape: List[int]
    # krope shape
    krope_shape: List[int]
    # kv shape
    kv_shape: List[int]

    q_shape: List[int]

    k_shape: List[int]

    # scores_weights 形状
    scores_weights_shape: List[int]

    oshape: List[int] = field(default_factory=list)

    dtype: str = "bf16"
    seed: int = 0
    input_range: float = 1.0

    batch_num: int = 1
    index_topk: int = 2048
    softmax_scale: float = 1.0

    block_tables: List[List[int]] = field(default_factory=list)
    q_lens: List[List[int]] = field(default_factory=list)
    context_lens: List[List[int]] = field(default_factory=list)

    #         # 自动计算输出形状
    @property
    def num_inputs(self) -> int:
        return 6

    def get_input_shapes(self) -> List[List[int]]:
        return [self.q_shape, self.k_shape, self.v_shape]


class TestPagedAttnScoreTopk(BaseTestOp):
    CONFIG_CLS = PagedAttnScoreTopkOpConfig

    def _create_weights(self):
        config = self.config

        self.index_topk = self.config.index_topk
        self.softmax_scale = self.config.softmax_scale
        self.scale_value = 1 / math.sqrt(192)

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        q_states = inputs[0]
        k_cached = inputs[1]
        scores_weights = inputs[2]
        block_tables = inputs[3]
        context_lens = inputs[4]
        q_lens = inputs[5]
        qrope_states = inputs[6]
        qnope_states = inputs[7]
        krope_states = inputs[8]
        kv_states = inputs[9]

        topk_indices = torch.ops.rpu.paged_attn_score_topk_op(
            q_states,
            k_cached,
            scores_weights,
            block_tables,
            context_lens,
            q_lens,
            self.index_topk,
            self.softmax_scale,
        )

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
        batch_num = config.batch_num
        q_shape = config.q_shape
        k_shape = config.k_shape
        scores_weights_shape = config.scores_weights_shape
        block_tables = config.block_tables
        q_lens = config.q_lens
        context_lens = config.context_lens
        # q_states = torch.empty(q_shape).uniform_(-300.0, 300.0).to(self.get_input_dtypes()[0])
        # k_cached = torch.empty(k_shape).uniform_(-300.0, 300.0).to(self.get_input_dtypes()[0])
        # scores_weights = torch.empty(scores_weights_shape).uniform_(-300.0, 300.0).to(self.get_input_dtypes()[0])
        q_states = torch.randn(q_shape, dtype=self.get_input_dtypes()[0])
        k_cached = torch.randn(k_shape, dtype=self.get_input_dtypes()[0])
        scores_weights = torch.randn(
            scores_weights_shape, dtype=self.get_input_dtypes()[0]
        )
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

        num_blocks = k_shape[0]
        q_len = q_shape[1]
        max_num_blocks_per_seq = int((num_blocks) / batch_num)
        blocks_per_row = max_num_blocks_per_seq
        total_need = batch_num * blocks_per_row
        total_have = num_blocks
        if not block_tables:
            block_tables = torch.zeros((batch_num, blocks_per_row), dtype=torch.int64)
            if total_have >= total_need:
                for i in range(batch_num):
                    start = 1 + i * blocks_per_row
                    block_tables[i, :] = torch.arange(
                        start, start + blocks_per_row, dtype=torch.int64
                    )
            else:
                block_tables[:, :] = (
                    torch.arange(1, 1 + blocks_per_row, dtype=torch.int64)
                    .unsqueeze(0)
                    .repeat(batch_num, 1)
                )
        else:
            assert len(block_tables) == batch_num
            block_tables = torch.tensor(block_tables, dtype=torch.int64)
        if not context_lens:
            context_lens = torch.zeros((batch_num, 1), dtype=torch.int64)
            context_lens[:, 0] = q_shape[2]
        else:
            assert len(context_lens) == batch_num
            context_lens = torch.tensor(context_lens, dtype=torch.int64)
        if not q_lens:
            q_lens = torch.full((batch_num, 1), q_len, dtype=torch.int64)
        else:
            assert len(q_lens) == batch_num
            q_lens = torch.tensor(q_lens, dtype=torch.int64)
        scale_value = 1 / math.sqrt(q_shape[-1])
        # q_states, k_cached, scores_weights, block_tables, context_lens, q_lens
        return [
            q_states,
            k_cached,
            scores_weights,
            block_tables,
            context_lens,
            q_lens,
            qrope_states,
            qnope_states,
            krope_states,
            kv_states,
        ]

    @classmethod
    def create_test_cases(cls) -> List[PagedAttnScoreTopkOpConfig]:
        head_dim = 64
        index_n_heads = 32

        test_cases = [
            PagedAttnScoreTopkOpConfig(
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
                q_shape=[1, 1, index_n_heads, head_dim],
                k_shape=[64, 256, head_dim],
                scores_weights_shape=[1, 1, index_n_heads],
                context_lens=[[2500]],
                oshape=[1, 2048],
                input_range=1.0,
                q_lens=[[1]],
                batch_num=1,
                softmax_scale=float(head_dim**-0.5),
                index_topk=2048,
            ),
            #     q_shape=[1, 13, index_n_heads, head_dim],
            #     k_shape=[257, 256, head_dim],
            #     scores_weights_shape=[1, 13, index_n_heads],
            #     context_lens = [[10],[1000],[2500],[3800]],
            #     q_lens=[[10],[1],[1],[1]],
            #     oshape=[13, 2048],
            #     softmax_scale = float(head_dim **-0.5),
            #     index_topk = 2048,
            # ),
        ]
        return test_cases
