import torch
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig
import torch_mlir.layer.tx_ops


@dataclass
class PermuteOpConfig(BaseOpConfig):
    ishape: List[int]
    # dims
    dims: List[int]
    # data type
    dtype: str = "fp16"
    seed: int = 0


class TestPermute(BaseTestOp):
    CONFIG_CLS = PermuteOpConfig

    def _init_params(self):
        if not isinstance(self.config, PermuteOpConfig):
            config_dict = (
                self.config.to_dict()
                if hasattr(self.config, "to_dict")
                else vars(self.config)
            )
            self.config = PermuteOpConfig.from_dict(config_dict)

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        shape = config.ishape

        input_data = torch.randn(shape, dtype=self.get_input_dtypes()[0])
        return [input_data]

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        input_tensor = inputs[0]
        dims = self.config.dims
        output = torch.permute(input_tensor, dims)
        return output

    @classmethod
    def create_test_cases(cls) -> List[PermuteOpConfig]:
        data_type = "fp16"

        test_cases = [
            PermuteOpConfig(ishape=[409, 123, 3], dims=[0, 2, 1], dtype=data_type),
            PermuteOpConfig(ishape=[409, 123, 3], dims=[-1, 0, 1], dtype=data_type),
            PermuteOpConfig(ishape=[4, 123, 3, 7], dims=[0, -1, 1, 2], dtype=data_type),
            PermuteOpConfig(ishape=[409, 123], dims=[-1, 0], dtype=data_type),
        ]

        return test_cases
