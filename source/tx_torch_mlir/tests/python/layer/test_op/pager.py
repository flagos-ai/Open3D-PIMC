import torch
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig
import torch_mlir.layer.tx_ops


@dataclass
class PagerOpConfig(BaseOpConfig):
    input_shape: List[int]
    page: int
    # data type
    dtype: str = "bf16"
    seed: int = 0


class TestPager(BaseTestOp):
    CONFIG_CLS = PagerOpConfig

    def _init_params(self):
        if not isinstance(self.config, PagerOpConfig):
            config_dict = (
                self.config.to_dict()
                if hasattr(self.config, "to_dict")
                else vars(self.config)
            )
            self.config = PagerOpConfig.from_dict(config_dict)

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        input_shape = config.input_shape
        page = config.page

        input_data = torch.randn(input_shape, dtype=self.get_input_dtypes()[0])
        page_info = torch.arange(0, page).reshape((page, 1))
        return [input_data, page_info]

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        input_tensor = inputs[0]
        page_info = inputs[1]
        print(f"input_tensor:{input_tensor.shape}, \n page_info:{page_info.shape}")
        output = torch.ops.rpu.pager_op(input_tensor, page_info, None)
        print("output:", output.shape)
        return output

    @classmethod
    def create_test_cases(cls) -> List[PagerOpConfig]:

        test_cases = [
            PagerOpConfig(
                input_shape=[16, 1, 8192, 4],
                page=16,
            ),
            PagerOpConfig(
                input_shape=[16, 32, 128, 128],
                page=3,
            ),
        ]

        return test_cases
