import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
from typing import List
import math
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig


@dataclass
class PagedAttentionOpConfig(BaseOpConfig):
    q_shape: List[int]

    k_shape: List[int]

    v_shape: List[int]

    oshape: List[int] = field(default_factory=list)

    dtype: str = "bf16"
    seed: int = 0
    input_range: float = 1.0

    batch_num: int = 1

    block_tables: List[List[int]] = field(default_factory=list)
    q_lens: List[List[int]] = field(default_factory=list)
    seq_start_pos: List[List[int]] = field(default_factory=list)

    #         # 自动计算输出形状
    @property
    def num_inputs(self) -> int:
        return 6

    def get_input_shapes(self) -> List[List[int]]:
        return [self.q_shape, self.k_shape, self.v_shape]


class TestPagedAttention(BaseTestOp):
    CONFIG_CLS = PagedAttentionOpConfig

    def _create_weights(self):
        config = self.config

        self.scale_value = 1 / math.sqrt(self.config.q_shape[-1])

        #     requires_grad=False
        # )

        #         requires_grad=False
        #     )

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        query_states = inputs[0]
        key_states = inputs[1]
        value_states = inputs[2]
        block_tables = inputs[3]
        seq_start_pos = inputs[4]
        q_lens = inputs[5]

        out = torch.ops.rpu.paged_attention_op(
            query_states,
            key_states,
            value_states,
            block_tables,
            seq_start_pos,
            q_lens,
            self.scale_value,
        )
        return out

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        batch_num = config.batch_num
        q_shape = config.q_shape
        k_shape = config.k_shape
        v_shape = config.v_shape
        block_tables = config.block_tables
        q_lens = config.q_lens
        seq_start_pos = config.seq_start_pos

        query_states = (
            torch.empty(q_shape).uniform_(-1.0, 1.0).to(self.get_input_dtypes()[0])
        )
        key_states = (
            torch.empty(k_shape).uniform_(-1.0, 1.0).to(self.get_input_dtypes()[0])
        )
        value_states = (
            torch.empty(v_shape).uniform_(-1.0, 1.0).to(self.get_input_dtypes()[0])
        )

        num_blocks = k_shape[0]
        q_len = q_shape[2]
        max_num_blocks_per_seq = num_blocks - 1
        blocks_per_row = max_num_blocks_per_seq
        total_need = batch_num * blocks_per_row
        total_have = num_blocks - 1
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
        if not seq_start_pos:
            seq_start_pos = torch.zeros((batch_num, 1), dtype=torch.int64)
            seq_start_pos[:, 0] = q_shape[2]
        else:
            assert len(seq_start_pos) == batch_num
            seq_start_pos = torch.tensor(seq_start_pos, dtype=torch.int64)
        if not q_lens:
            q_lens = torch.full((batch_num, 1), q_len, dtype=torch.int64)
        else:
            assert len(q_lens) == batch_num
            q_lens = torch.tensor(q_lens, dtype=torch.int64)
        scale_value = 1 / math.sqrt(q_shape[-1])
        return [
            query_states,
            key_states,
            value_states,
            block_tables,
            seq_start_pos,
            q_lens,
        ]

    @classmethod
    def create_test_cases(cls) -> List[PagedAttentionOpConfig]:
        test_cases = [
            PagedAttentionOpConfig(
                q_shape=[1, 32, 1, 128],
                k_shape=[129, 8, 256, 128],
                v_shape=[129, 8, 256, 128],
                oshape=[1, 4096],
                input_range=1.0,
                batch_num=1,
            ),
            PagedAttentionOpConfig(
                q_shape=[1, 32, 5, 128],
                k_shape=[129, 8, 256, 128],
                v_shape=[129, 8, 256, 128],
                oshape=[5, 32 * 128],
                batch_num=2,
                q_lens=[[2], [3]],
                seq_start_pos=[[200], [400]],
                block_tables=[
                    [1, 0, 0, 0, 0, 0, 0, 0],
                    [3, 6, 0, 0, 0, 0, 0, 0],
                ],
            ),
            PagedAttentionOpConfig(
                q_shape=[1, 32, 2, 128],
                k_shape=[129, 8, 256, 128],
                v_shape=[129, 8, 256, 128],
                oshape=[2, 32 * 128],
                batch_num=2,
                q_lens=[[1], [1]],
                seq_start_pos=[[200], [400]],
                block_tables=[
                    [1, 0, 0, 0, 0, 0, 0, 0],
                    [3, 6, 0, 0, 0, 0, 0, 0],
                ],
            ),
            PagedAttentionOpConfig(
                q_shape=[1, 2, 1, 256],
                k_shape=[33, 1, 256, 256],
                v_shape=[33, 1, 256, 256],
                oshape=[1, 2 * 256],
                batch_num=1,
                q_lens=[[1]],
                seq_start_pos=[[4097]],
                block_tables=[
                    [
                        1,
                        2,
                        3,
                        4,
                        5,
                        6,
                        7,
                        8,
                        9,
                        10,
                        11,
                        12,
                        13,
                        14,
                        15,
                        16,
                        17,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                    ],
                ],
            ),
            #     q_shape=[1, 32, 3, 128],
            #     k_shape=[129, 8, 256, 128],
            #     v_shape=[129, 8, 256, 128],
            #     oshape=[3, 32 * 128],
            #     q_lens=[[2],[1]],
            #     seq_start_pos = [[200], [400]],
            #         [1, 0, 0, 0, 0, 0, 0, 0],
            #         [3, 6, 0, 0, 0, 0, 0, 0],
            #     ]
            # ),
            #     q_shape=[1, 64, 16, 256],
            #     k_shape=[32, 8, 512, 256],
            #     v_shape=[32, 8, 512, 256],
            #     oshape=[16, 64 * 256],
            #     q_lens=[[2], [3], [5], [6]],
            #     seq_start_pos=[[256], [1024], [1536], [1792]],
            #         [1, 2, 0, 0, 0, 0, 0, 0],
            #         [3, 4, 5, 6, 7, 0, 0, 0],
            #         [8, 9, 10, 11, 12, 13, 14, 0],
            #         [8, 9, 10, 11, 12, 13, 14, 15]
            #     ],
            # ),
            #     q_shape=[1, 32, 6, 128],
            #     k_shape=[33, 8, 256, 128],
            #     v_shape=[33, 8, 256, 128],
            #     oshape=[6, 32 * 128],
            #     q_lens=[[2], [2], [2]],
            #     seq_start_pos=[[256], [1024], [1536]],
            #         [1, 2, 0, 0, 0, 0, 0, 0],
            #         [3, 4, 5, 6, 7, 0, 0, 0],
            #         [8, 9, 10, 11, 12, 13, 14, 15],
            #     ],
            # ),
            #     q_shape=[1, 32, 2, 128],
            #     k_shape=[16, 8, 256, 128],
            #     v_shape=[16, 8, 256, 128],
            #     oshape=[16, 32 * 128],
            #     q_lens=[[1], [1]],
            #     seq_start_pos =[[5], [15]],
            #         [5, 0, 0, 0, 0, 0, 0, 0],
            #         [3, 0, 0, 0, 0, 0, 0, 0]
            #     ],
            # ),
            #     q_shape=[1, 32, 2, 128],
            #     k_shape=[16, 8, 256, 128],
            #     v_shape=[16, 8, 256, 128],
            #     oshape=[2, 32 * 128],
            #     q_lens=[[1], [1]],
            #     seq_start_pos=[[1792], [2048]],
            #         [5, 6, 7, 9, 10, 3, 2, 0],
            #         [4, 11, 13, 12, 8, 1, 14, 15],
            #     ],
            # ),
            #     q_shape=[1, 8, 2, 128],
            #     k_shape=[9, 8, 256, 128],
            #     v_shape=[9, 8, 256, 128],
            #     oshape=[2, 8 * 128],
            #     q_lens=[[1], [1]],
            #     seq_start_pos=[[200], [300]],
            #         [5, 0, 0, 0, 0, 0, 0, 0],
            #         [1, 2, 0, 0, 0, 0, 0, 0],
            #     ],
            # ),
            #     q_shape=[1, 8, 2, 64],
            #     k_shape=[9, 8, 128, 64],
            #     v_shape=[9, 8, 128, 64],
            #     oshape=[12, 512],
            #     q_lens=[[1], [1]],
            #     seq_start_pos=[[200], [300]],
            #         [5, 6, 0, 0, 0, 0, 0, 0],
            #         [1, 2, 3, 0, 0, 0, 0, 0],
            #     ],
            # ),
            #     q_shape=[1, 8, 12, 64],
            #     k_shape=[9, 8, 128, 64],
            #     v_shape=[9, 8, 128, 64],
            #     oshape=[12, 512],
            #     q_lens=[[5], [7]],
            #     seq_start_pos=[[5], [25]],
            #         [5, 0, 0, 0, 0, 0, 0, 0],
            #         [1, 0, 0, 0, 0, 0, 0, 0],
            #     ],
            # ),
            #     q_shape=[1, 8, 12, 64],
            #     k_shape=[9, 8, 128, 64],
            #     v_shape=[9, 8, 128, 64],
            #     oshape=[12, 512],
            #     q_lens=[[12]],
            #     seq_start_pos=[[300]],
            #         [2, 3, 4, 0, 0, 0, 0, 0],
            #     ],
            # ),
            #     q_shape=[1, 8, 12, 64],
            #     k_shape=[65, 8, 128, 64],
            #     v_shape=[65, 8, 128, 64],
            #     oshape=[12, 8 * 64],
            #     q_lens=[[1],[2],[1],[1],[2],[1],[2],[2]],
            #     seq_start_pos=[[2],[25],[35],[150],[300],[350],[400],[456]],
            #         [5, 0, 0, 0, 0, 0, 0, 0],
            #         [1, 0, 0, 0, 0, 0, 0, 0],
            #         [7, 0, 0, 0, 0, 0, 0, 0],
            #         [3, 4, 0, 0, 0, 0, 0, 0],
            #         [2, 7, 8, 0, 0, 0, 0, 0],
            #         [6, 1, 2, 0, 0, 0, 0, 0],
            #         [4, 5, 7, 8, 0, 0, 0, 0],
            #         [1, 2, 3, 5, 0, 0, 0, 0],
            #     ],
            # ),
            #     q_shape=[1, 8, 3, 64],
            #     k_shape=[5, 8, 128, 64],
            #     v_shape=[5, 8, 128, 64],
            #     oshape=[3, 512],
            #     q_lens=[[1],[2]],
            #     seq_start_pos=[[260],[260]],
            #         [1,1,2,0],
            #         [2,3,4,0],
            #     ],
            # ),
            #     q_shape=[1, 8, 2, 64],
            #     k_shape=[4, 8, 128, 64],
            #     v_shape=[4, 8, 128, 64],
            #     oshape=[2, 512],
            #     q_lens=[[1],[1]],
            #     seq_start_pos=[[129],[130]],
            #         [1,2,0],
            #         [2,3,0],
            #     ],
            # ),
            #     q_shape=[1, 8, 2, 64],
            #     k_shape=[4, 1, 128, 64],
            #     v_shape=[4, 1, 128, 64],
            #     oshape=[2, 512],
            #     q_lens=[[1],[1]],
            #     seq_start_pos=[[129],[130]],
            #         [1,2,0],
            #         [2,3,0],
            #     ],
            # ),
            #     q_shape=[1, 8, 6, 64],
            #     k_shape=[11, 8, 128, 64],
            #     v_shape=[11, 8, 128, 64],
            #     oshape=[6, 512],
            #     q_lens=[[1],[2],[1],[2]],
            #     seq_start_pos=[[64],[200],[260],[300]],
            #         [1,0,0,0,0,0,0,0,0,0],
            #         [2,3,0,0,0,0,0,0,0,0],
            #         [4,5,6,0,0,0,0,0,0,0],
            #         [7,8,9,0,0,0,0,0,0,0],
            #     ],
            # ),
            #     q_shape=[1, 8, 3, 64],
            #     k_shape=[5, 8, 128, 64],
            #     v_shape=[5, 8, 128, 64],
            #     oshape=[3, 512],
            #     q_lens=[[1], [2]],
            #     seq_start_pos=[[260], [260]],
            #         [1, 1, 2, 0],
            #         [2, 3, 4, 0],
            #     ],
            # ),
            #     q_shape=[1, 8, 2, 64],
            #     k_shape=[4, 8, 128, 64],
            #     v_shape=[4, 8, 128, 64],
            #     oshape=[2, 512],
            #     q_lens=[[1], [1]],
            #     seq_start_pos=[[129], [130]],
            #         [1, 2, 0],
            #         [2, 3, 0],
            #     ],
            # ),
            #     q_shape = [1, 8, 3, 64],
            #     k_shape = [6, 8, 128, 64],
            #     v_shape = [6, 8, 128, 64],
            #     oshape = [3, 8 * 64],
            #     q_lens = [[1],[2]],
            #     seq_start_pos = [[200],[300]],
            #         [1, 2, 0, 0, 0],
            #         [3, 4, 5, 0, 0],
            #     ]
            # ),
            #     q_shape=[1, 8, 1, 64],
            #     k_shape=[3, 8, 128, 64],
            #     v_shape=[3, 8, 128, 64],
            #     oshape=[1, 512],
            # ),
            #     q_shape=[1, 32, 2, 128],
            #     k_shape=[129, 8, 256, 128],
            #     v_shape=[129, 8, 256, 128],
            #     oshape=[2, 4096],
            # ),
            #     q_shape=[1, 64, 1, 64],
            #     k_shape=[65, 8, 128, 64],
            #     v_shape=[65, 8, 128, 64],
            #     oshape=[1, 64 * 64],
            # ),
            #     q_shape=[1, 8, 1, 64],
            #     k_shape=[513, 8, 128, 64],
            #     v_shape=[513, 8, 128, 64],
            #     oshape=[1, 512],
            # ),
            #     q_shape=[1, 8, 1, 64],
            #     k_shape=[5, 8, 128, 64],
            #     v_shape=[5, 8, 128, 64],
            #     oshape=[1, 8 * 64],
            # ),
            #     q_shape=[1, 8, 256, 64],
            #     k_shape=[5, 8, 128, 64],
            #     v_shape=[5, 8, 128, 64],
            #     oshape=[1, 8 * 64],
            # ),
            #     q_shape=[1, 8, 1, 64],
            #     k_shape=[33, 8, 128, 64],
            #     v_shape=[33, 8, 128, 64],
            #     oshape=[1, 8 * 64],
            # ),
        ]
        return test_cases
