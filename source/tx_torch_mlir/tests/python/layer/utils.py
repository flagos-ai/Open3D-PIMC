import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Dict, Any, List, Tuple, Callable, Type, Union
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict, fields

_DTYPE_MAP: Dict[str, torch.dtype] = {
    "float16": torch.float16,
    "half": torch.float16,
    "fp16": torch.float16,
    "f16": torch.float16,
    "float32": torch.float32,
    "float": torch.float32,
    "fp32": torch.float32,
    "f32": torch.float32,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float64": torch.float64,
    "double": torch.float64,
    "int64": torch.int64,
    "long": torch.int64,
    "int32": torch.int32,
    "int": torch.int32,
}


def _resolve_dtype(dtype_str: str) -> Optional[torch.dtype]:
    return _DTYPE_MAP.get(dtype_str)


class BaseOpConfig(ABC):
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BaseOpConfig":
        return cls(**data)

    def __repr__(self) -> str:
        attrs = []
        for f in fields(self):
            value = getattr(self, f.name)
            attrs.append(f"{f.name}={value}")
        return f"{self.__class__.__name__}({', '.join(attrs)})"

    @property
    def num_inputs(self) -> int:
        return 1

    def get_input_shapes(self) -> List[List[int]]:
        if hasattr(self, "lshape"):
            return [self.lshape]
        return []


class BaseTestOp(nn.Module, ABC):

    CONFIG_CLS: Optional[Type[BaseOpConfig]] = None

    def __init__(self, config: BaseOpConfig, show: bool = False):
        super().__init__()
        if self.CONFIG_CLS and not isinstance(config, self.CONFIG_CLS):
            src = config.to_dict() if hasattr(config, "to_dict") else vars(config)
            config = self.CONFIG_CLS.from_dict(src)
        self.config = config
        self._init_params()
        self._create_weights()
        if show:
            print(f"\u521d\u59cb\u5316 {self.__class__.__name__}:")
            print(f"  \u914d\u7f6e: {config}")

    def _init_params(self):
        pass

    def _create_weights(self):
        pass

    @abstractmethod
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        pass

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        input_shapes = config.get_input_shapes()
        if not input_shapes:
            if hasattr(config, "lshape"):
                input_shapes = [config.lshape]
            else:
                raise ValueError(
                    "\u914d\u7f6e\u4e2d\u672a\u5b9a\u4e49\u8f93\u5165\u5f62\u72b6"
                )

        dtypes = self.get_input_dtypes()
        input_tensors = []
        for i, shape in enumerate(input_shapes):
            range_val = getattr(config, "input_range", None)
            if range_val is not None:
                input_data = (torch.rand(shape) * 2 - 1) * range_val
            else:
                input_data = torch.randn(shape)

            dtype = dtypes[i] if i < len(dtypes) else torch.float16
            if dtype in (torch.float16, torch.bfloat16):
                input_data = input_data.to(dtype)
            elif dtype == torch.int64:
                input_data = input_data.long()
            input_tensors.append(input_data)
        return input_tensors

    def get_input_dtypes(self) -> List[torch.dtype]:
        config = self.config
        dtype_str = getattr(config, "dtype", "float16")
        dtype = _resolve_dtype(dtype_str)
        if dtype is None:
            dtype = torch.float16
        return [dtype] * config.num_inputs

    def get_output_dtypes(self) -> torch.dtype:
        dtype_str = getattr(self.config, "out_dtype", "float16")
        dtype = _resolve_dtype(dtype_str)
        return dtype if dtype is not None else torch.float16

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(config={self.config})"

    @classmethod
    @abstractmethod
    def create_test_cases(cls) -> List[BaseOpConfig]:
        pass
