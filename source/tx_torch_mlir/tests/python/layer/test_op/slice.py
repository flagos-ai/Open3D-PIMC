import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig
from typing import List, Optional


@dataclass
class SliceOpConfig(BaseOpConfig):
    lshape: List[int]
    oshape: List[int] = field(default_factory=list)
    max_lshape: List[int] = field(default_factory=list)
    dtype: str = "float16"
    seed: int = 0
    input_range: float = 1.0
    # 切片维度
    dim: int = 0
    # 起始索引
    start: int = 0
    # 结束索引
    end: Optional[int] = None
    # 步长
    step: int = 1

    @property
    def num_inputs(self) -> int:
        return 1

    def get_input_shapes(self) -> List[List[int]]:
        return [self.lshape]


class TestSlice(BaseTestOp):
    CONFIG_CLS = SliceOpConfig

    def _init_params(self):
        if not isinstance(self.config, SliceOpConfig):
            config_dict = (
                self.config.to_dict()
                if hasattr(self.config, "to_dict")
                else vars(self.config)
            )
            self.config = SliceOpConfig.from_dict(config_dict)

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        input_ = inputs[0]
        dim = self.config.dim
        start = self.config.start
        end = self.config.end
        step = self.config.step

        if end is None:
            end = input_.shape[dim]

        if dim == 0:
            return input_[start:end:step, ...]
        elif dim == 1:
            return input_[:, start:end:step, ...]
        elif dim == 2:
            return input_[:, :, start:end:step, ...]
        elif dim == 3:
            return input_[:, :, :, start:end:step, ...]
        else:
            # 对于更高维度，使用 torch.narrow
            if end is None:
                end = input_.shape[dim]
            return torch.narrow(input_, dim, start, (end - start + step - 1) // step)

        #     indices = [slice(None)] * x.ndim

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        shape = config.lshape
        input_data = torch.randn(shape, dtype=self.get_input_dtypes()[0])
        # # 转换为指定数据类型
        if config.dtype == "float16" or "bf16":
            input_data = input_data.half()
        elif config.dtype == "float32":
            input_data = input_data.float()
        else:
            input_data = input_data.half()
        return [input_data]

    @classmethod
    def create_test_cases(cls) -> List[SliceOpConfig]:
        test_cases = [
            SliceOpConfig(
                lshape=[32, 512], dim=0, start=0, end=16, step=1, input_range=2.0
            ),
            SliceOpConfig(
                lshape=[64, 128, 256], dim=1, start=10, end=50, step=1, input_range=1.0
            ),
            SliceOpConfig(
                lshape=[128, 256, 512], dim=2, start=0, end=128, step=1, input_range=1.0
            ),
            SliceOpConfig(
                lshape=[16, 32, 64, 128],
                dim=3,
                start=0,
                end=32,
                step=1,
                input_range=1.0,
            ),
            SliceOpConfig(
                lshape=[8, 16, 32, 64, 128],
                dim=4,
                start=0,
                end=64,
                step=1,
                input_range=1.0,
            ),
            SliceOpConfig(
                lshape=[1, 6144, 512], dim=2, start=-4, end=512, step=1, input_range=2.0
            ),
        ]

        return test_cases
