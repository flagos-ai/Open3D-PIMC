# Copyright (c) 2026 TsingMicro Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# This project includes works from the vLLM project.
# vLLM
# Copyright 2023 The vLLM team.
# Copyright 2025 The vLLM team.
# Copyright contributors to the vLLM project
# This product is published at
# https://github.com/vllm-project/vllm

from collections.abc import Iterable
import torch
from torch.nn.parameter import Parameter, UninitializedParameter
from vllm_raisa.layers.replace_unquantized_method import (
    get_lmhead_n3d_params, get_merged_linear_n3d_params, 
    get_qkv_linear_n3d_params, get_row_linear_n3d_params
)



def get_bias_n3d_layout(bias_name):
    if "lm_head" in bias_name:
        return get_lmhead_n3d_params()
    elif "mlp.down_proj" in bias_name or "self_attn.o_proj" in bias_name:
        return get_row_linear_n3d_params()
    elif "mlp.gate_up_proj" in bias_name:
        return get_merged_linear_n3d_params()
    elif "self_attn.qkv_proj" in bias_name:
        return get_qkv_linear_n3d_params()
    else:
        raise ValueError(f"Unexpected value for bias_name: {bias_name}")

def is_rmsnorm(name):
    norm_list = [
        "input_layernorm",
        "post_attention_layernorm",
        "self_attn.k_norm",
        "self_attn.q_norm",
        "norm"
    ]
    return any(norm in name for norm in norm_list)

def weight_to_n3d(weight_name, param):
    if not isinstance(param, Parameter):
        raise TypeError(f"Unexpected type for weight: {type(param)}")
    
    if weight_name.endswith(".bias"):
        n3d_layout, sdim = get_bias_n3d_layout(weight_name)
    elif is_rmsnorm(weight_name):
        n3d_layout = 2  # not_sharding
    else:
        return

    param.data = param.data.n3d(shard_layout=n3d_layout, sdim=0)
