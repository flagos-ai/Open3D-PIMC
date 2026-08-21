# test_op/rotary_pos_emb.py
import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig


@dataclass
class RotaryPosEmbOpConfig(BaseOpConfig):

    lshape: List[int]  # 输入形状 [batch_size, head_num, seq_len, head_dim]
    dtype: str = "bfloat16"
    base: int = 10000  # RoPE基础频率
    input_range: float = 1.0  # 输入数据范围
    is_mrope: bool = False
    is_transpose: bool = False
    # head_num : int = 16
    # head_dim: int = 64  # 头维度 (必须是偶数)


class TestRotaryPosEmb(BaseTestOp):
    CONFIG_CLS = RotaryPosEmbOpConfig

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        batch_size = config.lshape[0]
        head_num = config.lshape[1]
        seq_len = config.lshape[2]
        head_dim = config.lshape[3]

        input_tensor = torch.randn(
            (batch_size, head_num, seq_len, head_dim), dtype=torch.bfloat16
        )
        # 创建cos和sin位置编码张量
        if self.config.is_mrope:
            if self.config.is_transpose:
                cos = torch.randn(
                    (batch_size, 1, seq_len, head_dim), dtype=torch.bfloat16
                )
                sin = torch.randn(
                    (batch_size, 1, seq_len, head_dim), dtype=torch.bfloat16
                )
            else:
                cos = torch.randn(
                    (batch_size, head_num, 1, head_dim), dtype=torch.bfloat16
                )
                sin = torch.randn(
                    (batch_size, head_num, 1, head_dim), dtype=torch.bfloat16
                )
        else:
            cos = torch.randn((seq_len, head_dim), dtype=torch.bfloat16)
            sin = torch.randn((seq_len, head_dim), dtype=torch.bfloat16)
        input_data = [input_tensor, cos, sin]
        return input_data

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        input_tensor = inputs[0]
        cos = inputs[1]
        sin = inputs[2]
        output = torch.ops.rpu.apply_rotary_pos_op(input_tensor, cos, sin)
        return output

    @classmethod
    def create_test_cases(cls) -> List[RotaryPosEmbOpConfig]:
        test_cases = [
            RotaryPosEmbOpConfig(
                lshape=[2, 32, 8, 128],  # [batch, head_num, seq_len, head_dim]
                base=10000,
                input_range=0.5,
            ),
            RotaryPosEmbOpConfig(
                lshape=[2, 16, 37, 64],  # [batch, head_num, seq_len, head_dim]
                base=10000,
                input_range=0.5,
            ),
            RotaryPosEmbOpConfig(
                lshape=[4, 32, 8, 128],  # [batch, head_num, seq_len, head_dim]
                base=10000,
                input_range=0.5,
                is_mrope=True,
                is_transpose=True,
            ),
            RotaryPosEmbOpConfig(
                lshape=[4, 8160, 12, 64],  # [batch, head_num, seq_len, head_dim]
                base=10000,
                input_range=0.5,
                is_mrope=True,
                is_transpose=False,
            ),
        ]

        return test_cases
