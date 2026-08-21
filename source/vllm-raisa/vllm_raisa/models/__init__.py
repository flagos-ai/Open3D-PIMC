# Copyright (c) 2026 TsingMicro Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# This project includes works from the vLLM project.
# vLLM
# Copyright 2023 The vLLM team.
# Copyright 2025 The vLLM team.
# Copyright contributors to the vLLM project
# This product is published at
# https://github.com/vllm-project/vllm
from vllm import ModelRegistry

def register_model():

    ModelRegistry.register_model(
        "Qwen3ForCausalLM",
        "vllm_raisa.models.raisa_qwen3:RaisaQwen3ForCausalLM")

    ModelRegistry.register_model(
        "DeepseekV4ForCausalLM",
        "vllm_raisa.models.raisa_deepseek_v4:RaisaDeepseekV4ForCausalLM")
