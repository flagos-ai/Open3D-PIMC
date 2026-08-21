import torch
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig
import torch_mlir.layer.tx_ops


@dataclass
class TransposeIntOpConfig(BaseOpConfig):
    ishape: List[int]
    # dim0
    dim0: int = -1
    # dim1
    dim1: int = -1
    # data type
    dtype: str = "fp16"
    seed: int = 0


class TestTransposeInt(BaseTestOp):
    CONFIG_CLS = TransposeIntOpConfig

    def _init_params(self):
        if not isinstance(self.config, TransposeIntOpConfig):
            config_dict = (
                self.config.to_dict()
                if hasattr(self.config, "to_dict")
                else vars(self.config)
            )
            self.config = TransposeIntOpConfig.from_dict(config_dict)

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        shape = config.ishape

        input_data = torch.randn(shape, dtype=self.get_input_dtypes()[0])
        return [input_data]

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        input_tensor = inputs[0]
        dim0 = self.config.dim0
        dim1 = self.config.dim1
        output = torch.transpose(input_tensor, dim0, dim1)
        return output

    @classmethod
    def create_test_cases(cls) -> List[TransposeIntOpConfig]:
        data_type = "fp16"

        test_cases = [
            TransposeIntOpConfig(ishape=[409, 123], dim0=0, dim1=1, dtype=data_type),
            TransposeIntOpConfig(ishape=[409, 123, 2], dim0=2, dim1=0, dtype=data_type),
            TransposeIntOpConfig(
                ishape=[12, 23, 34, 45], dim0=2, dim1=-1, dtype=data_type
            ),
            TransposeIntOpConfig(
                ishape=[12, 23, 34, 45], dim0=-2, dim1=1, dtype=data_type
            ),
        ]

        return test_cases
