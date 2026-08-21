# Copyright (c) 2026 TsingMicro Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# This project includes works from the vLLM project.
# vLLM
# Copyright 2023 The vLLM team.
# Copyright 2025 The vLLM team.
# Copyright contributors to the vLLM project
# This product is published at
# https://github.com/vllm-project/vllm
import os
import torch
import numpy as np
from functools import wraps
from vllm.platforms import current_platform

import inspect
from torch.nn.parameter import Parameter
import time

enable_n3d = int(os.getenv("ENABLE_N3D", "0"))
is_print = enable_n3d

# inspect.signature is comparatively expensive reflection, and dump_output /
# print_fun_params sit on the per-layer-per-token hot path. Cache the
# parameter-name list per function so the cost is paid once.
_PARAM_NAMES_CACHE: dict = {}


def _get_param_names(func) -> list:
    names = _PARAM_NAMES_CACHE.get(func)
    if names is None:
        names = list(inspect.signature(func).parameters.keys())
        _PARAM_NAMES_CACHE[func] = names
    return names

def _print_inputs(func, args, name_offset: int) -> None:
    """打印入参中的 tensor 信息。name_offset 用于跳过 self（dump_output 传 1）。"""
    param_names = _get_param_names(func)
    for i, arg in enumerate(args):
        idx = i + name_offset
        if idx < len(param_names):
            name = param_names[idx]
        else:
            name = f"arg_{i}"
        if isinstance(arg, (torch.Tensor, Parameter)):
            print(f"    {name} {print_n3d_tensor(arg)}", flush=True)

def _print_outputs(result) -> None:
    """打印返回值中的 tensor 信息。"""
    if isinstance(result, torch.Tensor):
        print(f"    output {print_n3d_tensor(result)}", flush=True)
    elif isinstance(result, (list, tuple)):
        for j, out in enumerate(result):
            if isinstance(out, torch.Tensor):
                print(f"    output_{j}{print_n3d_tensor(out)}", flush=True)

def print_n3d_tensor(n3d_tensor):
    tensor_device = str(n3d_tensor.device)
    sdim = -1
    shard_layout = -1
    interleave_block_size = -1
    if "raisa" in str(n3d_tensor.device) :
        if torch.ops.raisa.is_g3d(n3d_tensor):
            tensor_device = "g3d"
        elif torch.ops.raisa.is_n3d(n3d_tensor):
            tensor_device = "n3d"
            shard_layout = torch.ops.raisa.n3d_shard_layout(n3d_tensor)
            if shard_layout == 0:
                sdim = torch.ops.raisa.n3d_sdim(n3d_tensor)
                interleave_block_size = torch.ops.raisa.n3d_interleave_block_size(n3d_tensor)
    log =  f", shape {n3d_tensor.shape}, device {tensor_device}, dtype {n3d_tensor.dtype}"
    if shard_layout != -1:
        log += f", shard_layout {shard_layout}"
    if sdim != -1:
        log += f", sdim {sdim}"
    if interleave_block_size != -1:
        log += f", interleave_block_size {interleave_block_size}"
    return log

def get_module_name(module):
    if hasattr(module, 'layer_name') and module.layer_name:
        return module.layer_name
    elif hasattr(module, 'prefix') and module.prefix:
        return module.prefix
    else:
        return None

def dump_output(func):
    @wraps(func)
    def wrapper(self, *args, **kwargs):
        start_time = None
        if is_print:
            cls_name = self.__class__.__name__ if len(args) > 0 and hasattr(self, '__class__') else ""
            print(f"{cls_name}.{func.__name__} {time.strftime('%H:%M:%S')}", flush=True)
            _print_inputs(func, args, name_offset=1)  # 跳过 self
            start_time = time.time()

        result = func(self, *args, **kwargs)

        if is_print:
            _print_outputs(result)
            print(f"    use time {time.time() - start_time}", flush=True)
        
        if os.getenv("DUMPDATA", "0") == "1":
            name = get_module_name(self)
            if name != None:
                dumps_dir = "dumps"
                if current_platform.is_out_of_tree():
                    dumps_dir = os.path.join(dumps_dir, "raisa")
                    os.makedirs(dumps_dir, exist_ok=True)
                elif current_platform.is_cpu():
                    dumps_dir = os.path.join(dumps_dir, "cpu")
                    os.makedirs(dumps_dir, exist_ok=True)
                else:
                    raise RuntimeError(f"Unsupported platform: not raisa or cpu")
                if isinstance(result, torch.Tensor):
                    filepath = os.path.join(dumps_dir, f"{name}.forward.output.txt")
                    # RMSNorm execute this
                    if result.dim() == 3: 
                        reshaped_result = result
                        np.savetxt(filepath, reshaped_result.reshape(-1, reshaped_result.shape[-1]).cpu().to(dtype=torch.float32).numpy(), delimiter=',')
                    else:
                        np.savetxt(filepath, result.cpu().to(dtype=torch.float32).numpy(), delimiter=',')
                elif isinstance(result, tuple):
                    for i, item in enumerate(result):
                        if isinstance(item, torch.Tensor):
                            filepath = os.path.join(dumps_dir, f"{name}.forward.output.{i}.txt")
                            if item.dim() == 3: 
                                reshaped_item = item
                                np.savetxt(filepath, reshaped_item.reshape(-1, reshaped_item.shape[-1]).cpu().to(dtype=torch.float32).numpy(), delimiter=',')
                            else:
                                np.savetxt(filepath, item.cpu().to(dtype=torch.float32).numpy(), delimiter=',')
        return result
    return wrapper

def dump_tensor_data(file_name, tensor_data):
    root_dir = "output_file"
    os.makedirs(root_dir, exist_ok=True)
    new_file = os.path.join(root_dir, file_name)

    # 如果文件已存在，自动累加文件名，后缀不变
    if os.path.exists(new_file):
        stem, suffix = os.path.splitext(file_name)
        idx = 1
        while True:
            new_file = os.path.join(root_dir, f"{stem}_{idx}{suffix}")
            if not os.path.exists(new_file):
                break
            idx += 1

    if tensor_data.dim() == 2 or tensor_data.dim() == 1: 
        np.savetxt(
            new_file, 
            tensor_data.cpu().to(dtype=torch.float32).numpy(), 
            delimiter=',')
    else:
        np.savetxt(
            new_file, 
            tensor_data.cpu().reshape(-1, 
                                      tensor_data.shape[-1]
                                     ).to(dtype=torch.float32).numpy(), 
            delimiter=',')

def print_fun_params(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = None
        if is_print:
            cls_name = args[0].__class__.__name__ if len(args) > 0 and hasattr(args[0], '__class__') else ""
            print(f"{cls_name}.{func.__name__} {time.strftime('%H:%M:%S')}", flush=True)
            _print_inputs(func, args, name_offset=0)
            start_time = time.time()

        output = func(*args, **kwargs)

        if is_print:
            _print_outputs(output)
            print(f"    use time {time.time() - start_time}", flush=True)

        return output
    return wrapper
