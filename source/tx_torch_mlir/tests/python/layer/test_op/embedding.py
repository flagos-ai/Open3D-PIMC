import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
import torch.nn as nn
import torch.nn.functional as F
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig
from typing import List, Optional


@dataclass
class EmbeddingOpConfig(BaseOpConfig):
    lshape: List[int]
    rshape: List[int]
    dtype: str = "int64"
    seed: int = 0
    padding_idx: Optional[int] = None
    min_id: int = 0
    max_id: Optional[int] = None


class TestEmbedding(BaseTestOp):
    CONFIG_CLS = EmbeddingOpConfig

    def _create_weights(self):
        config = self.config

        weight_shape = [config.rshape[0], config.rshape[1]]

        # 使用正态分布生成embedding权重
        self.weight = nn.Parameter(
            torch.randn(weight_shape, dtype=self.get_weight_dtype()),
            requires_grad=False,
        )

        self.register_parameter("weight", self.weight)

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        shape = config.lshape

        # 确保max_id不超过vocab_size
        max_id = min(config.max_id, config.rshape[0])
        min_id = max(config.min_id, 0)
        if min_id >= max_id:
            min_id = 0
            max_id = config.rshape[0]
        input_data = torch.randint(
            min_id, max_id, shape, dtype=self.get_input_dtypes()[0]
        )

        return [input_data]

    def get_weight_dtype(self) -> torch.dtype:
        return torch.float16

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        #     input_tensor = input_tensor.long()
        input_tensor = inputs[0]
        return F.embedding(input_tensor, self.weight)

    @classmethod
    def create_test_cases(cls) -> List[EmbeddingOpConfig]:
        vocab_size = 10
        embedding_dim = 32
        batch_num = 1
        index_num = 5
        test_cases = [
            EmbeddingOpConfig(
                lshape=[batch_num, index_num],
                rshape=[vocab_size, embedding_dim],  # [vocab_size, embedding_dim]
                padding_idx=None,
                min_id=0,
                max_id=9999,
            ),
            EmbeddingOpConfig(
                lshape=[1, 7],
                rshape=[25, 128],  # [vocab_size, embedding_dim]
                padding_idx=None,
                min_id=0,
                max_id=9999,
            ),
        ]

        return test_cases
