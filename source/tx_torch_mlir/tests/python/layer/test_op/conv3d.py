import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
import torch.nn as nn
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig


@dataclass
class Conv3dOpConfig(BaseOpConfig):
    lshape: List[int]
    kernel_size: List[int]
    out_channels: int = 1280
    patch_num: int = 16
    dtype: str = "bfloat16"
    seed: int = 0
    input_range: float = 1.0
    bias: bool = False

    @property
    def num_inputs(self) -> int:
        return 2

    def get_input_shapes(self) -> List[List[int]]:
        return [self.lshape]


class TestConv3d(BaseTestOp):
    CONFIG_CLS = Conv3dOpConfig

    def __init__(self, config, show: bool = False):
        super().__init__(config, bool)
        in_channels = 3
        out_channels = config.out_channels
        kernel_size = config.kernel_size  # [kD, kH, kW]
        stride = config.kernel_size  # [sD, sH, sW]
        padding = 0  # 无填充
        dilation = 1  # 无膨胀
        # groups = 1                # 分组数 (MLIR中group=0表示1)
        bias = config.bias  # 无偏置

        # 创建 Conv3D 层
        self.conv3d = nn.Conv3d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            # groups=groups,
            bias=bias,
            dtype=torch.bfloat16,
        )
        # # print(self.conv3d.bias.data)
        # # my_bias_data = torch.load("/login_home/tianyang/code/tx_torch_mlir/bias.pt")
        # bias_num = self.conv3d.bias.sum().item()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv3d(x)

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        input_shape = config.lshape
        input_data = torch.randn(input_shape, dtype=torch.bfloat16, requires_grad=False)

        return [input_data]

    @classmethod
    def create_test_cases(cls) -> List[Conv3dOpConfig]:
        patch_num = 160
        test_cases = [
            Conv3dOpConfig(
                lshape=[patch_num, 3, 2, 14, 14],
                kernel_size=[2, 14, 14],
                out_channels=1280,
                bias=False,
            ),
            Conv3dOpConfig(
                lshape=[patch_num, 3, 2, 16, 16],
                kernel_size=[2, 16, 16],
                out_channels=1152,
                bias=True,
            ),
        ]

        return test_cases
