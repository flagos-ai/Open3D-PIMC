import torch
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig
import torch_mlir.layer.tx_ops


@dataclass
class ScatterUpdateOpConfig(BaseOpConfig):
    input_shape: List[int]
    indices_value: List[int]
    update_shape: List[int]
    axis: int = 0
    # data type
    dtype: str = "bf16"
    seed: int = 0


class TestScatterUpdate(BaseTestOp):
    CONFIG_CLS = ScatterUpdateOpConfig

    def _init_params(self):
        if not isinstance(self.config, ScatterUpdateOpConfig):
            config_dict = (
                self.config.to_dict()
                if hasattr(self.config, "to_dict")
                else vars(self.config)
            )
            self.config = ScatterUpdateOpConfig.from_dict(config_dict)

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        input_shape = config.input_shape
        indices_value = config.indices_value
        update_shape = config.update_shape
        self.axis = config.axis

        input_data = torch.randn(input_shape, dtype=self.get_input_dtypes()[0])
        indices_data = torch.tensor(indices_value)
        update_data = torch.randn(update_shape, dtype=self.get_input_dtypes()[0])
        return [input_data, indices_data, update_data]

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        input_tensor = inputs[0]
        indice_tensor = inputs[1]
        update_tensor = inputs[2]
        print(
            f"input_tensor:{input_tensor}, \n indice_tensor:{indice_tensor.dtype}, \n update_tensor:{update_tensor}"
        )
        output = torch.ops.rpu.scatter_update_op(
            input_tensor, indice_tensor, update_tensor, self.axis
        )
        return output

    @classmethod
    def create_test_cases(cls) -> List[ScatterUpdateOpConfig]:

        test_cases = [
            ScatterUpdateOpConfig(
                input_shape=[1, 16, 128, 128],
                indices_value=[0],
                update_shape=[1, 16, 128, 128],
                axis=0,
            ),
            ScatterUpdateOpConfig(
                input_shape=[4, 16, 128, 128],
                indices_value=[1, 2],
                update_shape=[2, 16, 128, 128],
                axis=0,
            ),
        ]

        return test_cases
