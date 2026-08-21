import torch
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig
import torch_mlir.layer.tx_ops


@dataclass
class PagewOpConfig(BaseOpConfig):
    input_shape: List[int]
    indices_value: List[List[int]]
    update_shape: List[int]
    # data type
    dtype: str = "bf16"
    seed: int = 0


class TestPagew(BaseTestOp):
    CONFIG_CLS = PagewOpConfig

    def _init_params(self):
        if not isinstance(self.config, PagewOpConfig):
            config_dict = (
                self.config.to_dict()
                if hasattr(self.config, "to_dict")
                else vars(self.config)
            )
            self.config = PagewOpConfig.from_dict(config_dict)

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        input_shape = config.input_shape
        indices_value = config.indices_value
        update_shape = config.update_shape

        input_data = torch.randn(input_shape, dtype=self.get_input_dtypes()[0])
        indices_data = torch.tensor(indices_value)
        update_data = torch.randn(update_shape, dtype=self.get_input_dtypes()[0])
        return [input_data, indices_data, update_data]

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        input_tensor = inputs[0]
        indice_tensor = inputs[1]
        update_tensor = inputs[2]
        print(
            f"input_tensor:{input_tensor.shape}, \n indice_tensor:{indice_tensor.shape}, \n update_tensor:{update_tensor.shape}"
        )
        output = torch.ops.rpu.pagew_op(input_tensor, indice_tensor, update_tensor)
        return output

    @classmethod
    def create_test_cases(cls) -> List[PagewOpConfig]:

        test_cases = [
            PagewOpConfig(
                input_shape=[16, 1, 8192, 4],
                indices_value=[[0], [2]],
                update_shape=[2, 1, 8192, 4],
            ),
            PagewOpConfig(
                input_shape=[4, 32, 128, 128],
                indices_value=[[0], [1], [2], [3]],
                update_shape=[4, 32, 128, 128],
            ),
        ]

        return test_cases
