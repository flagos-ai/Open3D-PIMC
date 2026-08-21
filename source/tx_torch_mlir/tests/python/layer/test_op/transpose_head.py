import torch
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig
import torch_mlir.layer.tx_ops


@dataclass
class TransposeHeadOpConfig(BaseOpConfig):
    # input shape: [seq_len, head_num * head_dim]
    ishape: List[int]
    # head_dim
    head_dim: int = 128
    # data type
    dtype: str = "fp16"
    seed: int = 0


class TestTransposeHead(BaseTestOp):
    CONFIG_CLS = TransposeHeadOpConfig

    def _init_params(self):
        if not isinstance(self.config, TransposeHeadOpConfig):
            config_dict = (
                self.config.to_dict()
                if hasattr(self.config, "to_dict")
                else vars(self.config)
            )
            self.config = TransposeHeadOpConfig.from_dict(config_dict)

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        shape = config.ishape
        self.head_dim = self.config.head_dim

        input_data = torch.randn(shape, dtype=self.get_input_dtypes()[0])
        return [input_data]

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        input_tensor = inputs[0]
        output = torch.ops.rpu.transpose_head_op(input_tensor, self.head_dim)
        return output

    @classmethod
    def create_test_cases(cls) -> List[TransposeHeadOpConfig]:
        head_dim = 128
        head_num = 32
        seq_len = 409
        data_type = "fp16"

        test_cases = [
            TransposeHeadOpConfig(
                ishape=[seq_len, head_dim * head_num],
                head_dim=head_dim,
                dtype=data_type,
            )
        ]

        return test_cases
