import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig
from typing import List, Optional


@dataclass
class TPSharedSliceOpConfig(BaseOpConfig):
    lshape: List[int]
    oshape: List[int] = field(default_factory=list)
    max_lshape: List[int] = field(default_factory=list)
    dtype: str = "float16"
    seed: int = 0
    input_range: float = 1.0
    start_indices: List[int] = field(default_factory=list)
    limit_indices: List[int] = field(default_factory=list)
    strides: int = 1

    @property
    def num_inputs(self) -> int:
        return 1

    def get_input_shapes(self) -> List[List[int]]:
        return [self.lshape]


class TestTPSharedSlice(BaseTestOp):
    CONFIG_CLS = TPSharedSliceOpConfig

    def _init_params(self):
        if not isinstance(self.config, TPSharedSliceOpConfig):
            config_dict = (
                self.config.to_dict()
                if hasattr(self.config, "to_dict")
                else vars(self.config)
            )
            self.config = TPSharedSliceOpConfig.from_dict(config_dict)

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        return torch.ops.rpu.tp_shared_slice_op(
            inputs[0],
            self.config.start_indices,
            self.config.limit_indices,
            self.config.strides,
            2,
        )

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
    def create_test_cases(cls) -> List[TPSharedSliceOpConfig]:
        test_cases = [
            TPSharedSliceOpConfig(
                lshape=[32, 512],
                start_indices=[0, 0],
                limit_indices=[32, 64],
                strides=1,
            ),
            TPSharedSliceOpConfig(
                lshape=[64, 128, 256],
                start_indices=[0, 64, 0],
                limit_indices=[64, 128, 128],
                strides=1,
            ),
            TPSharedSliceOpConfig(
                lshape=[16, 32, 64, 128],
                start_indices=[0, 16, 0, 64],
                limit_indices=[16, 32, 64, 128],
                strides=1,
            ),
        ]

        return test_cases
