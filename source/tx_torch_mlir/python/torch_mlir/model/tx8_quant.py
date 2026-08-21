# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Callable

import torch
from torch.nn.parameter import Parameter
from torch_mlir.common.base_config import (
    LinearMethodBase,
    QuantizeMethodBase,
    QuantizationConfig,
    UnquantizedLinearMethod,
    set_weight_attrs,
)
import torch.nn.functional as F
from torch_mlir.common.hadamard_utils import set_module_tx_spin_r4
from torch_mlir.common.utils import default_weight_loader
import torch_mlir.layer.tx_ops

logger = logging.getLogger(__name__)

dtype_map = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


class TXQuantConfig(QuantizationConfig):
    def __init__(
        self,
        fdtype: str,
        group_size: int,
        spin_rotate_layers: List[str],
        no_quant_layers: List[str],
        qlinear2_layers: List[str],
        qlinear4_layers: List[str],
        tensor_parallel: int,
        spin_quant: int,
        bits: int,
        w8a8_cin_cout_format: bool = True,
    ) -> None:
        super().__init__()
        self.fdtype = fdtype
        self.group_size = group_size
        self.spin_rotate_layers = spin_rotate_layers
        self.no_quant_layers = no_quant_layers
        self.qlinear2_layers = qlinear2_layers
        self.qlinear4_layers = qlinear4_layers
        self.tensor_parallel = tensor_parallel
        self.spin_quant = spin_quant
        self.lm_head_quantized = False
        self.weight_width = bits
        self.w8a8_cin_cout_format = w8a8_cin_cout_format

    def __repr__(self) -> str:
        return (
            f"TXQuantConfig(fdtype={self.fdtype}, "
            f"group_size={self.group_size}, "
            f"lm_head_quantized=False)"
        )

    @classmethod
    def get_name(cls) -> str:
        return "tx8quant"

    @classmethod
    def get_supported_act_dtypes(cls) -> List[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 60

    @classmethod
    def get_config_filenames(cls) -> List[str]:
        return ["quantize_config.json"]

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "TXQuantConfig":
        fdtype = cls.get_from_keys(config, ["fdtype"])
        group_size = cls.get_from_keys(config, ["group_size"])
        spin_rotate_layers = []
        if "spin_rotate_layers" in config:
            spin_rotate_layers = cls.get_from_keys(config, ["spin_rotate_layers"])
        no_quant_layers = cls.get_from_keys(config, ["no_quant_layers"])
        qlinear2_layers = cls.get_from_keys(config, ["qlinear2_layers"])
        qlinear4_layers = cls.get_from_keys(config, ["qlinear4_layers"])
        tensor_parallel = cls.get_from_keys(config, ["tensor_parallel"])
        spin_quant = cls.get_from_keys(config, ["spin_quant"])
        bits = cls.get_from_keys(config, ["bits"])
        lm_head_quantized = False
        w8a8_cin_cout_format = config.get("w8a8_cin_cout_format", True)
        return cls(
            fdtype,
            group_size,
            spin_rotate_layers,
            no_quant_layers,
            qlinear2_layers,
            qlinear4_layers,
            tensor_parallel,
            spin_quant,
            bits,
            w8a8_cin_cout_format,
        )

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> Optional["TX8LinearMethod"]:
        if isinstance(layer, LinearBase) or (
            isinstance(layer, torch.nn.Linear) and self.lm_head_quantized
        ):

            if prefix in self.qlinear2_layers:
                # TX8 W8A8 mode
                return TXLinearW8A8Method(self)
            elif prefix in self.qlinear4_layers:
                # TX8 W8A16 mode
                return TXLinearW8A16Method(self)
            else:
                # no-quant， fp16/bf16 mode
                return UnquantizedLinearMethod()

        return None

    def get_scaled_act_names(self) -> List[str]:
        return []


class TXFP8QuantConfig(QuantizationConfig):
    def __init__(
        self,
        fdtype,
        spin_rotate_layers,
        activation_scheme,
        group_size: list[int],
        is_scale_e8m0: bool,
        need_post_process: bool,
        modules_to_not_convert: list[str] | None = None,
        # bits: int,
    ) -> None:
        super().__init__()
        self.fdtype = fdtype
        self.spin_rotate_layers = spin_rotate_layers
        self.activation_scheme = activation_scheme
        self.group_size = group_size
        self.modules_to_not_convert = modules_to_not_convert or []
        self.is_scale_e8m0 = is_scale_e8m0
        self.need_post_process = need_post_process
        self.w8a8_cin_cout_format = (
            False  # FP8 weights are stored in (cout, cin) directly, no transpose needed
        )
        # self.weight_width = bits

    def __repr__(self) -> str:
        return (
            f"FP8QuantConfig, "
            f"group_size={self.group_size}, "
            f"lm_head_quantized=False)"
        )

    @classmethod
    def get_name(cls) -> str:
        return "fp8quant"

    @classmethod
    def get_supported_act_dtypes(cls) -> List[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 60

    @classmethod
    def get_config_filenames(cls) -> List[str]:
        return ["quantize_config.json"]

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "TXFP8QuantConfig":
        fdtype = "bfloat16"
        if "fdtype" in config:
            fdtype = cls.get_from_keys(config, ["fdtype"])
        spin_rotate_layers = []
        if "spin_rotate_layers" in config:
            spin_rotate_layers = cls.get_from_keys(config, ["spin_rotate_layers"])

        activation_scheme = cls.get_from_keys(config, ["activation_scheme"])
        group_size = cls.get_from_keys(config, ["weight_block_size"])
        modules_to_not_convert = config.get("modules_to_not_convert", [])
        is_scale_e8m0 = config.get("is_scale_e8m0", False)
        if not is_scale_e8m0:
            is_scale_e8m0 = config.get("scale_fmt", None) == "ue8m0"
        need_post_process = config.get("need_post_process", False)
        return cls(
            fdtype,
            spin_rotate_layers,
            activation_scheme,
            group_size,
            is_scale_e8m0,
            need_post_process,
            modules_to_not_convert,
        )

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> Optional["TX8LinearMethod"]:
        if isinstance(layer, LinearBase) or (isinstance(layer, torch.nn.Linear)):

            if prefix not in self.modules_to_not_convert:
                # fp8 mode
                return TXLinearFP8Method(self)
            else:
                # no-quant， fp16/bf16 mode
                return UnquantizedLinearMethod()

        return None

    def get_scaled_act_names(self) -> List[str]:
        return []


class TXLinearFP8Method(LinearMethodBase):
    def __init__(self, quant_config: TXFP8QuantConfig):
        self.quant_config = quant_config
        self.is_scale_e8m0 = getattr(quant_config, "is_scale_e8m0", False)
        self.need_post_process = getattr(quant_config, "need_post_process", False)
        self.out_dtype = torch.get_default_dtype()
        self.group_size = self.quant_config.group_size
        self.block_quant = self.group_size is not None
        self.act_q_static = self.quant_config.activation_scheme == "static"
        self.broadcast_num = (
            1
            if (not self.is_scale_e8m0 and not self.need_post_process)
            else self.group_size[0] // 32
        )

    def create_weights(
        self,
        layer: TxLinear,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,  # pylint: disable=unused-argument
        output_size: int,  # pylint: disable=unused-argument
        params_dtype: torch.dtype,  # pylint: disable=unused-argument
        **extra_weight_attrs,
    ):
        if hasattr(self.quant_config, "weight_loader"):
            weight_loader = self.quant_config.weight_loader
        else:
            weight_loader = extra_weight_attrs.get("weight_loader")
        output_size_per_partition = sum(output_partition_sizes)

        group_size = self.quant_config.group_size

        self.weight = torch.nn.Parameter(
            data=torch.empty(
                output_size_per_partition,
                input_size_per_partition,
                dtype=torch.float8_e4m3fn,
            ),
            requires_grad=False,
        )
        self.weight_scale_inv = torch.nn.Parameter(
            data=torch.empty(
                output_size_per_partition // group_size[0],
                input_size_per_partition // group_size[1],
                dtype=(torch.float8_e8m0fnu if self.is_scale_e8m0 else torch.float32),
            ),
            requires_grad=False,
        )

        layer.use_triton = False

        layer.register_parameter("weight", self.weight, weight_loader)
        layer.register_parameter(
            "weight_scale_inv", self.weight_scale_inv, weight_loader
        )

    def process_weights_after_loading(self, layer: torch.nn.Module):
        self.broadcast_num = self.group_size[0] // 32
        self.is_scale_e8m0 = True
        if (
            layer.weight_scale_inv.dtype == torch.float32
            or layer.weight_scale_inv.dtype == torch.float16
        ):
            de_w = torch.ops.rpu.act_dequant_op(
                layer.weight,
                layer.weight_scale_inv,
                block_size=self.group_size[0],
                out_dtype=torch.float32,
            )
            n_w, n_s = torch.ops.rpu.act_quant_b_op(
                de_w,
                block_size=self.group_size[0],
                broadcast_num=self.group_size[0] // 32,
                scale_dtype=torch.float8_e8m0fnu,
            )
            layer.weight.weight_loader(layer.weight, n_w)
            self.weight_scale_inv.data = n_s
        elif layer.weight_scale_inv.dtype == torch.float8_e8m0fnu:
            k_before_repeat = layer.weight_scale_inv.shape[1]
            n_s = (
                layer.weight_scale_inv.repeat_interleave(self.group_size[0], dim=0)
                .repeat_interleave(self.broadcast_num, dim=1)
                .reshape(-1, k_before_repeat * self.broadcast_num)
            )
            self.weight_scale_inv.data = n_s

    @staticmethod
    def real_apply(
        x, w, w_s, group_size, broadcast_num, scale_dtype=None, out_dtype=None
    ):
        x_fp8, x_scale = torch.ops.rpu.act_quant_a_op(
            x,
            block_size=group_size,
            broadcast_num=broadcast_num,
            scale_dtype=scale_dtype,
        )

        return torch.ops.rpu.fp8_gemm_op(
            x_fp8, x_scale, w, w_s, group_size=group_size // broadcast_num
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        **override_kwargs,
    ) -> torch.Tensor:
        weight = override_kwargs.get("weight", layer.weight)
        weight_scale_inv = override_kwargs.get(
            "weight_scale_inv", layer.weight_scale_inv
        )

        return self.real_apply(
            x,
            weight,
            weight_scale_inv,
            group_size=self.group_size[0],
            broadcast_num=self.broadcast_num,
            scale_dtype=(torch.float8_e8m0fnu if self.is_scale_e8m0 else None),
            out_dtype=self.out_dtype,
        )


class TXLinearW8A8Method(LinearMethodBase):
    def __init__(self, quant_config: TXQuantConfig):
        self.quant_config = quant_config
        # self.init_tp_flag = False

    def create_weights(
        self,
        layer: TxLinear,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,  # pylint: disable=unused-argument
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        # assert self.quant_config.fdtype == params_dtype
        tp = self.quant_config.tensor_parallel
        dtype = params_dtype
        self.psum_dtype = torch.bfloat16
        if hasattr(self.quant_config, "weight_loader"):
            weight_loader = self.quant_config.weight_loader
        else:
            weight_loader = extra_weight_attrs.get("weight_loader")
        output_size_per_partition = sum(output_partition_sizes)

        if self.quant_config.w8a8_cin_cout_format:
            weight_shape = (input_size_per_partition, output_size_per_partition)
        else:
            weight_shape = (output_size_per_partition, input_size_per_partition)

        self.weight = torch.nn.Parameter(
            data=torch.empty(weight_shape, dtype=torch.int8), requires_grad=False
        )

        out_scale_shape = (
            [tp, output_size] if tp > 1 and layer.tp_dim == 1 else [output_size]
        )

        self.output_scale = torch.nn.Parameter(
            torch.zeros(out_scale_shape, dtype=self.psum_dtype), requires_grad=False
        )

        self.weight_scale = torch.nn.Parameter(
            torch.zeros(out_scale_shape, dtype=dtype), requires_grad=False
        )

        self.zp_sum = torch.nn.Parameter(
            torch.zeros([output_size], dtype=self.psum_dtype), requires_grad=False
        )

        in_scale_shape = tp if layer.tp_dim == 1 else 1

        self.input_scale = torch.nn.Parameter(
            torch.ones([in_scale_shape]).to(dtype), requires_grad=False
        )
        self.zero_point = torch.nn.Parameter(
            torch.zeros([in_scale_shape]).to(dtype), requires_grad=False
        )

        layer.qdtype = "float32"
        layer.psum_dtype = "bfloat16"
        layer.fdtype = self.quant_config.fdtype

        layer.register_parameter("input_scale", self.input_scale, weight_loader)
        layer.register_parameter("output_scale", self.output_scale, weight_loader)
        layer.register_parameter("weight_scale", self.weight_scale, weight_loader)
        layer.register_parameter("weight", self.weight, weight_loader)
        layer.register_parameter("zero_point", self.zero_point, weight_loader)
        layer.register_parameter("zp_sum", self.zp_sum, weight_loader)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if self.quant_config.w8a8_cin_cout_format:
            layer.weight.data = layer.weight.data.T.contiguous()
        if torch.all(layer.zero_point == 0):
            layer.zero_point = None
        if torch.all(layer.zp_sum == 0):
            layer.zp_sum = None

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        kwargs = {
            "weight": layer.weight,
            "input_scale": layer.input_scale,
            "output_scale": layer.output_scale,
            "zero_point": layer.zero_point,
            "zp_sum": layer.zp_sum,
            "bias": bias,
        }
        qx = torch.ops.rpu.linear_w8a8(x, **kwargs)
        return qx


class TXLinearW8A16Method(LinearMethodBase):
    def __init__(self, quant_config: TXQuantConfig):
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: TxLinear,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,  # pylint: disable=unused-argument
        output_size: int,  # pylint: disable=unused-argument
        params_dtype: torch.dtype,  # pylint: disable=unused-argument
        **extra_weight_attrs,
    ):
        if hasattr(self.quant_config, "weight_loader"):
            weight_loader = self.quant_config.weight_loader
        else:
            weight_loader = extra_weight_attrs.get("weight_loader")
        output_size_per_partition = sum(output_partition_sizes)

        compress_ratio = 32 // self.quant_config.weight_width
        group_size = self.quant_config.group_size

        self.qweight = torch.nn.Parameter(
            data=torch.empty(
                input_size_per_partition,
                output_size_per_partition // compress_ratio,
                dtype=torch.int32,
            ),
            requires_grad=False,
        )

        self.qzeros = torch.nn.Parameter(
            data=torch.empty(
                input_size_per_partition // group_size,
                output_size_per_partition // compress_ratio,
                dtype=torch.int32,
            ),
            requires_grad=False,
        )

        self.scales = torch.nn.Parameter(
            data=torch.empty(
                input_size_per_partition // group_size,
                output_size_per_partition,
                dtype=dtype_map[self.quant_config.fdtype],
            ),
            requires_grad=False,
        )

        layer.fdtype = self.quant_config.fdtype
        layer.group_size = self.quant_config.group_size
        layer.weight_width = self.quant_config.weight_width
        layer.use_triton = False

        layer.register_parameter("qweight", self.qweight, weight_loader)
        layer.register_parameter("qzeros", self.qzeros, weight_loader)
        layer.register_parameter("scales", self.scales, weight_loader)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        **override_kwargs,
    ) -> torch.Tensor:
        qweight = override_kwargs.get("qweight", layer.qweight)
        qzeros = override_kwargs.get("qzeros", layer.qzeros)
        scales = override_kwargs.get("scales", layer.scales)
        transpose = getattr(layer, "weight_transposed", False)

        return torch.ops.rpu.linear_w8a16(x, qweight, qzeros, scales, bias, transpose)


class LinearBase(torch.nn.Module):
    """Base linear layer.

    Args:
        input_size: input dimension of the linear layer.
        output_size: output dimension of the linear layer.
        bias: If true, add bias.
        skip_bias_add: If true, skip adding bias but instead return it.
        params_dtype: Data type for the parameters.
        quant_config: Quantization configure.
        prefix: The name of the layer in the state dict, (e.g.
            model.layers.0.q_proj)
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        skip_bias_add: bool = False,
        params_dtype: Optional[torch.dtype] = None,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()

        # Keep input parameters
        self.input_size = input_size
        self.output_size = output_size
        self.skip_bias_add = skip_bias_add
        if params_dtype is None:
            params_dtype = torch.get_default_dtype()
        self.params_dtype = params_dtype
        self.quant_config = quant_config
        if quant_config is None:
            self.quant_method: Optional[QuantizeMethodBase] = UnquantizedLinearMethod()
        else:
            self.quant_method = quant_config.get_quant_method(self, prefix=prefix)

    def register_parameter(
        self,
        name: str,
        param: Optional[Parameter],
        weight_loader: Optional[Callable] = None,
    ) -> None:
        if not hasattr(param, "weight_loader") and weight_loader is not None:
            setattr(param, "weight_loader", weight_loader)
        super().register_parameter(name, param)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class TxLinear(LinearBase):
    """TxLinear linear layer.

    Args:
        input_size: input dimension of the linear layer.
        output_size: output dimension of the linear layer.
        bias: If true, add bias.
        skip_bias_add: If true, skip adding bias but instead return it.
        params_dtype: Data type for the parameters.
        quant_config: Quantization configure.
        pretraining_tp: Tensor parallel size.
        tp_dim: Dimension to split for tensor parallelism.
        prefix: The name of the layer in the state dict, (e.g.
            model.layers.0.q_proj)
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = True,
        skip_bias_add: bool = False,
        params_dtype: Optional[torch.dtype] = None,
        quant_config: Optional[QuantizationConfig] = None,
        pretraining_tp: int = 1,
        tp_dim: int = 0,
        prefix: str = "",
        num_heads: int = 0,
        has_batch: bool = False,
        weight_transposed: bool = False,
    ):
        super().__init__(
            input_size,
            output_size,
            skip_bias_add,
            params_dtype,
            quant_config,
            prefix=prefix,
        )
        self.pretraining_tp = pretraining_tp
        self.tp_dim = tp_dim
        self.prefix = prefix
        self.num_heads = num_heads
        self.weight_transposed = weight_transposed
        self.func_map = {
            UnquantizedLinearMethod: F.linear,
            TXLinearW8A8Method: torch.ops.rpu.linear_w8a8,
            TXLinearW8A16Method: torch.ops.rpu.linear_w8a16,
            TXLinearFP8Method: TXLinearFP8Method.real_apply,
        }
        # All the linear layer supports quant method.
        assert self.quant_method is not None
        if num_heads > 0:
            if isinstance(self.quant_method, UnquantizedLinearMethod):
                # Float weight for per-head linear
                if has_batch:
                    weight = Parameter(
                        torch.empty(
                            1,
                            num_heads,
                            self.input_size,
                            self.output_size,
                            dtype=self.params_dtype,
                        ),
                        requires_grad=False,
                    )
                else:
                    weight = Parameter(
                        torch.empty(
                            num_heads,
                            self.input_size,
                            self.output_size,
                            dtype=self.params_dtype,
                        ),
                        requires_grad=False,
                    )
                self.register_parameter("weight", weight, default_weight_loader)
            elif isinstance(self.quant_method, TXLinearW8A16Method):
                # Quantized W8A16 weights for per-head linear
                compress_ratio = 32 // self.quant_method.quant_config.weight_width
                group_size = self.quant_method.quant_config.group_size
                fdtype = self.quant_method.quant_config.fdtype
                prefix_dims = (1, num_heads) if has_batch else (num_heads,)

                # When weight_transposed=True, the stored quantized weight has
                # swapped row/col dims relative to the normal layout. This is used
                # when loading split weights from kv_b_proj where wkv_b1's packing
                # direction is reversed. Forward will dequantize then transpose.
                if self.weight_transposed:
                    row_dim = self.output_size
                    col_dim = self.input_size
                else:
                    row_dim = self.input_size
                    col_dim = self.output_size

                qweight = Parameter(
                    torch.empty(
                        *prefix_dims,
                        row_dim,
                        col_dim // compress_ratio,
                        dtype=torch.int32,
                    ),
                    requires_grad=False,
                )
                qzeros = Parameter(
                    torch.empty(
                        *prefix_dims,
                        row_dim // group_size,
                        col_dim // compress_ratio,
                        dtype=torch.int32,
                    ),
                    requires_grad=False,
                )
                scales = Parameter(
                    torch.empty(
                        *prefix_dims,
                        row_dim // group_size,
                        col_dim,
                        dtype=dtype_map[fdtype],
                    ),
                    requires_grad=False,
                )
                self.register_parameter("qweight", qweight, default_weight_loader)
                self.register_parameter("qzeros", qzeros, default_weight_loader)
                self.register_parameter("scales", scales, default_weight_loader)
                self.weight_width = self.quant_method.quant_config.weight_width
                self.group_size = group_size
                self.fdtype = fdtype
            else:
                raise NotImplementedError(
                    f"Per-head linear not implemented for quant method "
                    f"{self.quant_method.__class__.__name__}"
                )
        else:
            self.quant_method.create_weights(
                self,
                self.input_size,
                [self.output_size],
                self.input_size,
                self.output_size,
                self.params_dtype,
                weight_loader=default_weight_loader,
            )

        if bias:
            self.bias = torch.nn.Parameter(
                torch.empty(self.output_size, dtype=self.params_dtype),
                requires_grad=False,
            )
            set_weight_attrs(
                self.bias,
                {
                    "output_dim": 0,
                    "weight_loader": default_weight_loader,
                },
            )
        else:
            self.register_parameter("bias", None)

        # Initialize Hadamard transform if needed
        if self.quant_config:
            fdtype = dtype_map[self.quant_config.fdtype]
            spin_rotate_layers = self.quant_config.spin_rotate_layers
            for layer in spin_rotate_layers:
                if layer.startswith(prefix) and layer.endswith("tx_spin_r4"):
                    set_module_tx_spin_r4(
                        self, self.input_size, self.pretraining_tp, fdtype
                    )

    def forward(
        self, x: torch.Tensor, **kwargs
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # Apply Hadamard transform if needed
        if hasattr(self, "tx_spin_r4"):
            x = self.tx_spin_r4(x)

        if self.pretraining_tp == 1:
            if self.num_heads > 0:
                if isinstance(self.quant_method, UnquantizedLinearMethod):
                    output = torch.matmul(x, self.weight)
                else:
                    output = self.quant_method.apply(self, x, bias=None)
            else:
                output = self.quant_method.apply(self, x, self.bias)
        else:
            if self.num_heads > 0:
                if isinstance(self.quant_method, UnquantizedLinearMethod):
                    output = torch.matmul(x, kwargs["weight"])
                else:
                    output = self.quant_method.apply(
                        self,
                        x,
                        bias=kwargs.get("bias"),
                        qweight=kwargs["qweight"],
                        qzeros=kwargs["qzeros"],
                        scales=kwargs["scales"],
                    )
            else:
                output = self.func_map[type(self.quant_method)](x, **kwargs)
        return output

    def extra_repr(self) -> str:
        s = f"{self.quant_method.__class__.__name__} in_features={self.input_size}"
        s += f", output_features={self.output_size}"
        s += f", bias={self.bias is not None}"
        return s

    def get_slice_args(self, slice_size=None):
        slice_kwargs = []
        if self.tp_dim == 0:
            input_size = self.input_size
            output_size = self.output_size // self.pretraining_tp
            slice_size = output_size if slice_size is None else slice_size
        else:
            input_size = self.input_size // self.pretraining_tp
            output_size = self.output_size
            slice_size = input_size if slice_size is None else slice_size

        if self.quant_method.__class__.__name__ == "UnquantizedLinearMethod":
            weight = torch.ops.rpu.split_op(self.weight, slice_size, dim=self.tp_dim)
            if self.bias is not None:
                bias_slice_size = self.output_size // self.pretraining_tp
                bias = torch.ops.rpu.split_op(self.bias, bias_slice_size, dim=0)

            for i in range(self.pretraining_tp):
                kwargs = {"weight": weight[i], "bias": None}
                if self.bias is not None:
                    kwargs["bias"] = bias[i]
                slice_kwargs.append(kwargs)

        elif self.quant_method.__class__.__name__ == "TXLinearW8A8Method":
            weight = torch.ops.rpu.split_op(self.weight, slice_size, dim=self.tp_dim)
            if self.bias is not None:
                bias_slice_size = self.output_size // self.pretraining_tp
                bias = torch.ops.rpu.split_op(self.bias, bias_slice_size, dim=0)

            if self.tp_dim == 0:
                output_scale = torch.ops.rpu.split_op(
                    self.output_scale, slice_size, dim=0
                )
                if self.zp_sum is not None:
                    zp_sum = torch.ops.rpu.split_op(self.zp_sum, slice_size, dim=0)
                else:
                    zp_sum = None
            else:
                output_scale = self.output_scale
                zp_sum = self.zp_sum
            for i in range(self.pretraining_tp):
                kwargs = {
                    "weight": weight[i],
                    "input_scale": self.input_scale,
                    "output_scale": (
                        output_scale[i] if self.tp_dim == 0 else output_scale
                    ),
                    "zero_point": self.zero_point,
                    "zp_sum": (
                        zp_sum[i]
                        if (self.tp_dim == 0 and zp_sum is not None)
                        else zp_sum
                    ),
                    "bias": None,
                }
                if self.bias is not None:
                    kwargs["bias"] = bias[i]
                slice_kwargs.append(kwargs)

        elif self.quant_method.__class__.__name__ == "TXLinearW8A16Method":
            group_size = self.group_size
            compress_ratio = 32 // self.weight_width
            if self.num_heads > 0:
                # Per-head 4D weights: split on heads dimension (dim 1)
                head_step = slice_size
                qweight = torch.ops.rpu.split_op(self.qweight, head_step, dim=1)
                qzeros = torch.ops.rpu.split_op(self.qzeros, head_step, dim=1)
                scales = torch.ops.rpu.split_op(self.scales, head_step, dim=1)
            else:
                if self.tp_dim == 0:
                    assert output_size % compress_ratio == 0
                    assert input_size % group_size == 0
                    qweight_step = output_size // compress_ratio
                    qzeros_step = output_size // compress_ratio
                    scales_step = output_size
                else:
                    assert output_size % compress_ratio == 0
                    assert input_size % group_size == 0
                    qweight_step = input_size
                    qzeros_step = input_size // group_size
                    scales_step = input_size // group_size

                qweight = torch.ops.rpu.split_op(
                    self.qweight, qweight_step, dim=1 - self.tp_dim
                )
                qzeros = torch.ops.rpu.split_op(
                    self.qzeros, qzeros_step, dim=1 - self.tp_dim
                )
                scales = torch.ops.rpu.split_op(
                    self.scales, scales_step, dim=1 - self.tp_dim
                )
            for i in range(self.pretraining_tp):
                kwargs = {
                    "qweight": qweight[i],
                    "bias": None,
                    "qzeros": qzeros[i],
                    "scales": scales[i],
                }
                slice_kwargs.append(kwargs)
        elif self.quant_method.__class__.__name__ == "TXLinearFP8Method":
            weight = torch.ops.rpu.split_op(self.weight, slice_size, dim=self.tp_dim)
            group_size = (
                self.quant_method.group_size[0]
                if self.tp_dim == 1
                else self.quant_method.group_size[1]
            )
            broadcast_num = self.quant_method.broadcast_num
            # weight_scale_inv 经 process_weights_after_loading 后已是 [N, K/32]（非加载时
            # 的 [N/128, K/128]）。故 tp_dim==0 沿 N 直接按 slice_size 切；tp_dim==1 沿 K 的
            # scale 步长是 slice_size // (group_size // broadcast_num)（每 32 个输入元素一块），
            # 不是 slice_size // group_size。
            if self.tp_dim == 0:
                scale_slice = slice_size
            else:
                scale_slice = slice_size // (group_size // broadcast_num)
            weight_scale_inv = torch.ops.rpu.split_op(
                self.weight_scale_inv, scale_slice, dim=self.tp_dim
            )
            for i in range(self.pretraining_tp):
                kwargs = {
                    "w": weight[i],
                    "w_s": weight_scale_inv[i],
                    "group_size": group_size,
                    "broadcast_num": broadcast_num,
                    "scale_dtype": (
                        torch.float8_e8m0fnu
                        if self.quant_method.is_scale_e8m0
                        else None
                    ),
                    "out_dtype": self.quant_method.out_dtype,
                }
                slice_kwargs.append(kwargs)
        else:
            raise NotImplementedError(
                f"`get_slice_args` not implemented for quant method {self.quant_method.__class__.__name__}"
            )
        return slice_kwargs
