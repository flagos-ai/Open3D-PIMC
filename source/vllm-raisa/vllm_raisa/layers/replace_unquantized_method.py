# Copyright (c) 2026 TsingMicro Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# This project includes works from the vLLM project.
# vLLM
# Copyright 2023 The vLLM team.
# Copyright 2025 The vLLM team.
# Copyright contributors to the vLLM project
# This product is published at
# https://github.com/vllm-project/vllm

import torch
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from vllm.logger import init_logger
from vllm.model_executor.utils import set_weight_attrs
from vllm.model_executor.layers.vocab_parallel_embedding import (
    DEFAULT_VOCAB_PADDING_SIZE, UnquantizedEmbeddingMethod,
    VocabParallelEmbedding, ParallelLMHead, get_masked_input_and_mask,
    pad_vocab_size)

from vllm.model_executor.parameter import ModelWeightParameter
from vllm.model_executor.layers.linear import (
    UnquantizedLinearMethod,
    ReplicatedLinear,
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
    WEIGHT_LOADER_V2_SUPPORTED)
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import UnquantizedFusedMoEMethod
from vllm.model_executor.layers.quantization.fp8 import Fp8LinearMethod
from vllm.model_executor.layers.quantization.utils.fp8_utils import(
    validate_fp8_block_shape
)

from vllm_raisa.utils.n3d_fp8_utils import (
    create_n3d_fp8_input_scale,
    create_n3d_fp8_scale_parameter,
    create_n3d_fp8_weight_parameter,
)
from vllm.model_executor.parameter import (
    BlockQuantScaleParameter,
    ModelWeightParameter,
    PerTensorScaleParameter,
)
from vllm.model_executor.kernels.linear import (
    init_fp8_linear_kernel,
)
from vllm.model_executor.kernels.linear.scaled_mm import MarlinFP8ScaledMMLinearKernel


logger = init_logger(__name__)

def get_embedding_n3d_params(self):
    """ return embedding shard_layout is interleave, sdim is 1"""
    return 0, 1

def get_lmhead_n3d_params(self):
    """ return lmhead shard_layout is interleave, sdim is 0"""
    return 0, 0

def n3d_embedding_create_weights(
    self,
    layer: torch.nn.Module,
    input_size_per_partition: int,
    output_partition_sizes: list[int],
    input_size: int,
    output_size: int,
    params_dtype: torch.dtype,
    **extra_weight_attrs,
):
    """Create weights for embedding layer."""
    class_name = ""
    if isinstance(layer, ParallelLMHead):
        shard_layout, sdim = self.get_lmhead_n3d_params()
        class_name = "ParallelLMHead"
    elif isinstance(layer, VocabParallelEmbedding):
        shard_layout, sdim = self.get_embedding_n3d_params()
        class_name = "VocabParallelEmbedding"

    size = (sum(output_partition_sizes), input_size_per_partition)
    sdim_shape = size[sdim]
    n3d_num_tiles = torch.ops.raisa.n3d_num_tiles()
    interleave_block_size = sdim_shape // n3d_num_tiles
    assert sdim_shape % n3d_num_tiles == 0, \
        f"sdim_shape {sdim_shape} can not div by tile_num {n3d_num_tiles}"
    print(f"{class_name} create_weights")
    print(f"    shape {size}, shard_layout {shard_layout}, sdim {sdim}, interleave_block_size {interleave_block_size}, dtype {params_dtype}")
    weight = Parameter(
        torch.ops.raisa.n3d_empty(
            size,
            shard_layout=shard_layout,
            sdim=sdim,
            interleave_block_size=interleave_block_size,
            dtype=params_dtype),
        requires_grad=False)
        
    # Copy code
    set_weight_attrs(weight, {"input_dim": 1, "output_dim": 0})
    layer.register_parameter("weight", weight)
    set_weight_attrs(weight, extra_weight_attrs)

def get_qkv_linear_n3d_params(self):
    """ return qkv linear shard_layout is interleave, sdim is 0"""
    return 0, 0

def get_merged_linear_n3d_params(self):
    """ return merged linear shard_layout is interleave, sdim is 0"""
    return 0, 0

def get_row_linear_n3d_params(self):
    """ return row linear shard_layout is interleave, sdim is 0"""
    return 0, 0

def n3d_linear_create_weights(
    self,
    layer: torch.nn.Module,
    input_size_per_partition: int,
    output_partition_sizes: list[int],
    input_size: int,
    output_size: int,
    params_dtype: torch.dtype,
    **extra_weight_attrs,
):
    # This method creates unquantized linear weights.
    # The weights are not quantized, and they are not sharded.
    # The amount of memory allocated for the weights is
    # sum(output_partition_sizes) * input_size_per_partition.
    size = (sum(output_partition_sizes), input_size_per_partition)

    shard_layout = None
    sdim = None
    sdim_shape = None
    class_name = ""
    if isinstance(layer, QKVParallelLinear):
        shard_layout, sdim = self.get_qkv_linear_n3d_params()
        sdim_shape = size[sdim]
        class_name = "QKVParallelLinear"
    elif isinstance(layer, MergedColumnParallelLinear):
        shard_layout, sdim = self.get_merged_linear_n3d_params()
        sdim_shape = size[sdim] // 2  # gate + up, halve
        class_name = "MergedColumnParallelLinear"
    elif isinstance(layer, RowParallelLinear):
        shard_layout, sdim = self.get_row_linear_n3d_params()
        sdim_shape = size[sdim]
        class_name = "RowParallelLinear"
    elif isinstance(layer, GateLinear):
        shard_layout, sdim = 0, 1
        sdim_shape = size[sdim]
        class_name = "GateLinear"
    else:
        logger.error("Unsupported linear class %s", layer.name)

    n3d_num_tiles = torch.ops.raisa.n3d_num_tiles()
    interleave_block_size = sdim_shape // n3d_num_tiles
    assert sdim_shape % n3d_num_tiles == 0, \
        f"sdim_shape {sdim_shape} can not div by tile_num {n3d_num_tiles}"
    
    print(f"{class_name} create_weights")
    print(f"    shape {size}, shard_layout {shard_layout}, sdim {sdim}, interleave_block_size {interleave_block_size}, dtype {params_dtype}")
    weight_loader = extra_weight_attrs.pop("weight_loader")
    weight = ModelWeightParameter(
        data=torch.ops.raisa.n3d_empty(
            size,
            shard_layout=shard_layout, 
            sdim=sdim,
            interleave_block_size=interleave_block_size,
            dtype=params_dtype),
        input_dim=1, output_dim=0,
        weight_loader=weight_loader)

    # Copy code
    layer.register_parameter("weight", weight)
    set_weight_attrs(weight, extra_weight_attrs)

def fp8_linear_create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        output_size_per_partition = sum(output_partition_sizes)
        weight_loader = extra_weight_attrs.get("weight_loader")
        layer.logical_widths = output_partition_sizes
        layer.input_size_per_partition = input_size_per_partition
        layer.output_size_per_partition = output_size_per_partition
        layer.orig_dtype = params_dtype
        layer.weight_block_size = None

        if self.block_quant:
            assert self.weight_block_size is not None
            layer.weight_block_size = self.weight_block_size
            validate_fp8_block_shape(
                layer,
                input_size,
                output_size,
                input_size_per_partition,
                output_partition_sizes,
                self.weight_block_size,
            )

        weight = create_n3d_fp8_weight_parameter(
            output_size_per_partition, input_size_per_partition, weight_loader
        )
        layer.register_parameter("weight", weight)

        # WEIGHT SCALE
        if not self.block_quant:
            scale = create_n3d_fp8_scale_parameter(
                PerTensorScaleParameter,
                output_partition_sizes,
                input_size_per_partition,
                None,
                weight_loader,
            )
            layer.register_parameter("weight_scale", scale)
        else:
            assert not self.act_q_static
            assert self.weight_block_size is not None
            scale = create_n3d_fp8_scale_parameter(
                BlockQuantScaleParameter,
                output_partition_sizes,
                input_size_per_partition,
                self.weight_block_size,
                weight_loader,
                scale_dtype=(torch.float8_e8m0fnu if self.is_scale_e8m0 else None),
            )
            # The weight_scale_inv name is intentional for deepseekv3
            layer.register_parameter("weight_scale_inv", scale)

        # INPUT ACTIVATION SCALE
        if self.act_q_static:
            scale = create_n3d_fp8_input_scale(output_partition_sizes, weight_loader)
            set_weight_attrs(scale, {"scale_type": "input_scale"})
            layer.register_parameter("input_scale", scale)

        self.fp8_linear = init_fp8_linear_kernel(
            activation_quant_key=self.activation_quant_key,
            weight_quant_key=self.weight_quant_key,
            weight_shape=layer.weight.shape,
            input_dtype=self.input_dtype,
            out_dtype=self.out_dtype,
            module_name=self.__class__.__name__,
        )

        self.use_marlin = isinstance(self.fp8_linear, MarlinFP8ScaledMMLinearKernel)

def replace_create_weight():
    print("--------- replace UnquantizedEmbeddingMethod and UnquantizedLinearMethod ------------")
    UnquantizedEmbeddingMethod.create_weights = n3d_embedding_create_weights
    UnquantizedEmbeddingMethod.get_embedding_n3d_params = get_embedding_n3d_params
    UnquantizedEmbeddingMethod.get_lmhead_n3d_params = get_lmhead_n3d_params

    UnquantizedLinearMethod.create_weights = n3d_linear_create_weights
    UnquantizedLinearMethod.get_row_linear_n3d_params = get_row_linear_n3d_params
    UnquantizedLinearMethod.get_merged_linear_n3d_params = get_merged_linear_n3d_params
    UnquantizedLinearMethod.get_qkv_linear_n3d_params = get_qkv_linear_n3d_params
    
    Fp8LinearMethod.create_weights = fp8_linear_create_weights
