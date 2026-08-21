from dataclasses import dataclass, field
from typing import List, Optional, Tuple
from utils import BaseTestOp, BaseOpConfig
import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子


@dataclass
class IndexOpConfig(BaseOpConfig):
    lshape: List[int]  # 输入形状
    rshape: List[int]  # 索引列表
    dtype: str = "float16"
    index_dtype: str = "int64"
    axis: int = 0
    seed: int = 0


class TestIndex(BaseTestOp):
    CONFIG_CLS = IndexOpConfig

    def _init_params(self):
        if not isinstance(self.config, IndexOpConfig):
            config_dict = (
                self.config.to_dict()
                if hasattr(self.config, "to_dict")
                else vars(self.config)
            )
            self.config = IndexOpConfig.from_dict(config_dict)

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        lshape = config.lshape
        rshape = config.rshape
        self.axis = config.axis
        if len(lshape) == 3:
            input_tensor = torch.randn(lshape[0], lshape[1], lshape[2])
        elif len(lshape) == 2:
            input_tensor = torch.randn(lshape[0], lshape[1])

        indices_shape = rshape
        indices_tensor = torch.randint(0, input_tensor.shape[self.axis], indices_shape)
        input_data = [input_tensor, indices_tensor]
        return input_data

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        input_tensor = inputs[0]
        indices_tensor = inputs[1]
        return input_tensor[indices_tensor]

    @classmethod
    def create_test_cases(cls) -> List[IndexOpConfig]:
        test_cases = [
            IndexOpConfig(
                lshape=[100, 64],
                rshape=[2],
                dtype="float16",
                index_dtype="int64",
                axis=0,
            ),
            IndexOpConfig(
                lshape=[100, 64],
                rshape=[3],
                dtype="float16",
                index_dtype="int64",
                axis=0,
            ),
            IndexOpConfig(
                lshape=[100, 64],
                rshape=[4],
                dtype="float16",
                index_dtype="int32",
                axis=0,
            ),
        ]
        return test_cases
