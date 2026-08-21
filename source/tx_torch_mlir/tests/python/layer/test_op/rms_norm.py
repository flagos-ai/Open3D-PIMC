import torch
import torch.nn as nn
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig
import torch_mlir.layer.tx_ops


@dataclass
class RMSNormOpConfig(BaseOpConfig):
    # input shape: [head_num, seq_len, head_dim]
    ishape: List[int]
    # weight shape; None 表示不使用权重
    wshape: List[int] | None = None
    # eps value
    variance_epsilon: float = 1e-6
    # data type
    dtype: str = "fp16"
    seed: int = 0


class TestRMSNorm(BaseTestOp):
    CONFIG_CLS = RMSNormOpConfig

    def _create_weights(self):
        config = self.config

        if config.wshape is not None:
            weight_shape = config.wshape
            self.weight = nn.Parameter(
                torch.randn(weight_shape, dtype=self.get_weight_dtype()),
                requires_grad=False,
            )
            self.register_parameter("weight", self.weight)
        else:
            self.weight = None
        self.variance_epsilon = config.variance_epsilon

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        shape = config.ishape
        input_data = torch.randn(shape, dtype=self.get_input_dtypes()[0])

        return [input_data]

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        input_tensor = inputs[0]
        return torch.ops.rpu.rms_norm_op(
            input_tensor, self.weight, self.variance_epsilon
        )

    def get_weight_dtype(self) -> torch.dtype:
        return torch.float16

    @classmethod
    def create_test_cases(cls) -> List[RMSNormOpConfig]:
        head_num = 8
        head_dim = 128
        seq_len = 40
        eps = 1e-6
        data_type = "fp16"

        test_cases = [
            # 有权重：标准 RMSNorm
            RMSNormOpConfig(
                ishape=[head_num, seq_len, head_dim],
                wshape=[head_dim],
                variance_epsilon=eps,
                dtype=data_type,
            ),
            # 有权重：大 hidden_dim
            RMSNormOpConfig(
                ishape=[1, 18, 4096],
                wshape=[4096],
                variance_epsilon=eps,
                dtype=data_type,
            ),
            # 无权重：wshape=None，验证纯归一化路径
            RMSNormOpConfig(
                ishape=[head_num, seq_len, head_dim],
                wshape=None,
                variance_epsilon=eps,
                dtype=data_type,
            ),
            # 无权重：batch=1
            RMSNormOpConfig(
                ishape=[1, 1, head_dim],
                wshape=None,
                variance_epsilon=eps,
                dtype=data_type,
            ),
        ]

        return test_cases
