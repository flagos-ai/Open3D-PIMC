import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
import torch.nn as nn
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig


@dataclass
class Conv1dOpConfig(BaseOpConfig):
    # (conv1d): Conv1d(8192, 8192, kernel_size=(4,), stride=(1,), padding=(3,), groups=8192, bias=False)
    in_channels: int = 8192
    out_channels: int = 8192
    kernel_size: tuple = 4  # [kL]
    stride: tuple = 1  # [sL]
    padding: tuple = 3  #
    dilation: int = 1  # 无膨胀
    groups: int = 8192  # 分组数 (MLIR中group=0表示1)
    bias: bool = False
    input_len: int = 100
    input_batch: int = 1

    dtype: str = "bfloat16"
    seed: int = 0
    input_range: float = 1.0
    bias: bool = False

    @property
    def num_inputs(self) -> int:
        return 2

    def get_input_shape(self) -> List[int]:
        return [self.input_batch, self.in_channels, self.input_len]


class TestConv1d(BaseTestOp):
    CONFIG_CLS = Conv1dOpConfig

    def __init__(self, config, show: bool = False):
        super().__init__(config, bool)
        # 从 MLIR 操作中提取的参数

        if config.dtype == "bfloat16":
            self.dtype = torch.bfloat16
        elif config.dtype == "float32":
            self.dtype = torch.float32
        elif config.dtype == "float16":
            self.dtype = torch.float16
        else:
            self.dtype = torch.bfloat16

        # 创建 Conv1D 层
        self.conv1d = nn.Conv1d(
            in_channels=config.in_channels,
            out_channels=config.out_channels,
            kernel_size=config.kernel_size,
            stride=config.stride,
            padding=config.padding,
            dilation=config.dilation,
            groups=config.groups,
            bias=config.bias,
            dtype=self.dtype,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv1d(x)

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        input_shape = config.get_input_shape()
        input_data = torch.randn(input_shape, dtype=self.dtype, requires_grad=False)

        return [input_data]

    @classmethod
    def create_test_cases(cls) -> List[Conv1dOpConfig]:
        test_cases = [
            Conv1dOpConfig(
                in_channels=8192,
                out_channels=8192,
                kernel_size=(4),  # [kL]
                stride=(1),  # [sL]
                padding=(3),  #
                dilation=1,  # 无膨胀
                groups=8192,  # 分组数 (MLIR中group=0表示1)
                bias=False,
                input_len=100,
                input_batch=1,
                dtype="bfloat16",
            )
        ]

        return test_cases
