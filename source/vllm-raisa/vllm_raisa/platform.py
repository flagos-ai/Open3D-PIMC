# Copyright (c) 2026 TsingMicro Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# This file is a part of the vllm-raisa project.
#
# This project includes works from the vLLM project.
# vLLM
# Copyright 2023 The vLLM team.
# Copyright 2025 The vLLM team.
# Copyright contributors to the vLLM project
# This product is published at
# https://github.com/vllm-project/vllm
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

import json
import os
import platform
import subprocess
import sys
from dataclasses import dataclass
from importlib.util import find_spec
from typing import TYPE_CHECKING, Optional

import torch_raisa
import torch

from vllm.logger import init_logger
DEFAULT_MAX_NUM_BATCHED_TOKENS = 2048

from vllm.platforms.interface import CpuArchEnum, Platform, PlatformEnum
from vllm.v1.attention.backends.registry import AttentionBackendEnum

if TYPE_CHECKING:
    from vllm.v1.attention.selector import AttentionSelectorConfig
    from vllm.utils.argparse_utils import FlexibleArgumentParser
else:
    FlexibleArgumentParser = object

if TYPE_CHECKING:
    from vllm.config import VllmConfig
else:
    VllmConfig = None

logger = init_logger(__name__)


def _raisa_pin_memory(self, *args, **kwargs):
    if self.device.type in ("raisa", "cpu"):
        return self
    else:
        raise ValueError(
                f"_raisa_pin_memory does not support {self.device.type} "
              )
    # return _orig_pin_memory(self, *args, **kwargs)

def get_max_threads(pid=0):
    if hasattr(os, 'sched_getaffinity'):
        return len(os.sched_getaffinity(pid))
    elif platform.system() == 'Darwin':
        return os.cpu_count()
    else:
        raise NotImplementedError("Unsupported OS")


@dataclass
class LogicalCPUInfo:
    id: int = -1
    physical_core: int = -1
    numa_node: int = -1

    @classmethod
    def _int(cls, value: str) -> int:
        try:
            int_value = int(value)
        except Exception:
            int_value = -1
        return int_value

    @staticmethod
    def json_decoder(obj_dict: dict):
        id = obj_dict.get("cpu")
        physical_core = obj_dict.get("core")
        numa_node = obj_dict.get("node")

        if not (id is None or physical_core is None or numa_node is None):
            return LogicalCPUInfo(
                id=LogicalCPUInfo._int(id),
                physical_core=LogicalCPUInfo._int(physical_core),
                numa_node=LogicalCPUInfo._int(numa_node))
        else:
            return obj_dict


class RaisaPlatform(Platform):
    _enum = PlatformEnum.OOT
    device_name: str = "raisa"
    device_type: str = "raisa"
    dispatch_key: str = "PrivateUse1"
    dist_backend: str = "tccl_n3d"
    device_control_env_var: str = "TXDA_VISIBLE_DEVICES"
    disable_compile: bool = True

    # if not hasattr(torch, "float4_e2m1fn_x2"):
    #     torch.float4_e2m1fn_x2 = torch.uint8

    torch.Tensor.pin_memory = _raisa_pin_memory

    # Replace torch.inference_mode with torch.no_grad globally. Executed at
    # class definition time, before GPUModelRunner/Worker are imported.
    # TODO: we need resolve this problem
    raisa_has_n3d = int(os.getenv("ENABLE_N3D", "0"))
    if raisa_has_n3d:
        torch.inference_mode = torch.no_grad

    @property
    def supported_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16, torch.float32]

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        return "raisa"

    @classmethod
    def support_static_graph_mode(cls) -> bool:
        return True

    @classmethod
    def get_attn_backend_cls(
        cls,
        selected_backend: "AttentionBackendEnum",
        attn_selector_config: "AttentionSelectorConfig",
        num_heads: int | None = None,
    ) -> str:
        if selected_backend and selected_backend != AttentionBackendEnum.TORCH_SDPA:
            logger.info("Cannot use %s backend on CPU.", selected_backend)
        if attn_selector_config.use_mla:
            raise NotImplementedError("MLA is not supported on CPU.")
        if attn_selector_config.use_sparse:
            raise NotImplementedError(
                "Sparse Attention is not supported on CPU.")
        logger.info("Using Torch eager backend.")
        return "vllm_raisa.attention.raisa_attn.TorchEagerBackend"

    @classmethod
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        """Return the KV cache budget cap for the raisa backend, in bytes.

        Reads ``$VLLM_RAISA_KVCACHE_SPACE`` (units: GiB). Default is 123
        GiB — the measured N3D free at simulator boot
        (``txDeviceLocalReserved`` summed across 4 die × 8 tile, see
        [[txda-n3d-g3d-memory]]). With ``gpu_memory_utilization=0.92``
        the default caps the KV budget at ~113 GiB, which is enough for
        the full Qwen3-32B after subtracting its 61 GiB weight footprint.

        Note: we do NOT use vllm's ``VLLM_CPU_KVCACHE_SPACE`` (that is the
        upstream CPU backend's knob); this is raisa-specific and is meant
        to track the simulator's actual N3D capacity, not the host's
        DRAM. vllm's engine queries us via
        ``current_platform.get_device_total_memory()`` to size the
        engine; we return a sane value either way.
        """
        from vllm.utils.mem_constants import GiB_bytes
        env_value = os.environ.get("VLLM_RAISA_KVCACHE_SPACE")
        if env_value is None:
            kv_cache_space_gib = 123
            logger.warning_once(
                "Environment variable VLLM_RAISA_KVCACHE_SPACE (GiB) "
                "is not set, using 123 (≈ measured N3D free) by default.")
        else:
            kv_cache_space_gib = int(env_value)
        return kv_cache_space_gib * GiB_bytes

    @classmethod
    def set_device(cls, device: torch.device) -> None:
        """
        Set the device for the current platform.
        """
        torch.raisa.set_device(device)

    @classmethod
    def inference_mode(cls):
        return torch.no_grad()

    @classmethod
    def manual_seed_all(cls, seed: int) -> None:
        pass

    @classmethod
    def update_block_size_for_backend(cls, vllm_config: VllmConfig) -> None:
        super().update_block_size_for_backend(vllm_config)

        cache_config = vllm_config.cache_config
        model_config = vllm_config.model_config
        compilation_config = vllm_config.compilation_config
        if not model_config:
            return

        from vllm.config.compilation import CompilationMode
        enable_tx82_n3d = int(os.getenv("ENABLE_N3D", "0"))
        if enable_tx82_n3d or compilation_config.mode != CompilationMode.NONE:
            n3d_num_tiles = torch.ops.raisa.n3d_num_tiles()
            cache_config.block_size = 16 * n3d_num_tiles

    @classmethod
    def check_and_update_config(cls, vllm_config: VllmConfig) -> None:
        model_config = vllm_config.model_config

        if model_config is not None:
            model_config.disable_cascade_attn = True

        cache_config = vllm_config.cache_config

        ipex_available = find_spec("intel_extension_for_pytorch") is not None

        if cache_config and cache_config.block_size is None:
            cache_config.block_size = 128 if ipex_available else 16

        if (cache_config.cache_dtype != "auto" and model_config is not None
                and model_config.dtype == torch.half):
            logger.warning("FP8 KV cache on the CPU backend only does not"
                           " support fp16 for now, cast to bf16.")
            model_config.dtype = torch.bfloat16

        cache_config.cpu_kvcache_space_bytes = \
            RaisaPlatform.get_device_total_memory()

        parallel_config = vllm_config.parallel_config
        if (parallel_config.world_size > 1
                and parallel_config.distributed_executor_backend is not None
                and parallel_config.distributed_executor_backend != "mp"):
            logger.warning(("%s is not supported on CPU, fallback to mp "
                            "distributed executor backend."),
                           parallel_config.distributed_executor_backend)
            parallel_config.distributed_executor_backend = "mp"
        if parallel_config.worker_cls == "auto":
            parallel_config.worker_cls = "vllm_raisa.v1.worker.raisa_worker.RaisaWorker"
        # Disable DBO
        if parallel_config.enable_dbo:
            logger.warning(
                "Dual-Batch Overlap is not supported on CPU, disabled.")
            parallel_config.enable_dbo = False

        # Note: workaround for v1 gpu_model_runner
        compilation_config = vllm_config.compilation_config

        if vllm_config.lora_config is not None:
            from vllm.config.compilation import CompilationMode
            compilation_config.mode = CompilationMode.NONE

        assert vllm_config.device_config.device_type == "raisa"

        #
        # Environment variables for CPU executor
        #

        # Note: to avoid the error 'nthreads cannot be larger than environment
        #  variable "NUMEXPR_MAX_THREADS" (64)'.
        os.environ["NUMEXPR_MAX_THREADS"] = str(get_max_threads())

        # Set default threads num for OpenMP parallel
        os.environ["OMP_NUM_THREADS"] = str(torch.get_num_threads())

        # Disable torch async compiling which won't work with daemonic processes
        os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"

        # Intel OpenMP setting
        ld_prealod_str = os.getenv("LD_PRELOAD", "")
        if "libiomp5.so" in ld_prealod_str:
            # The time(milliseconds) that a thread should wait after
            # completing the execution of a parallel region, before sleeping.
            os.environ['KMP_BLOCKTIME'] = "1"
            # Prevents the CPU to run into low performance state
            os.environ['KMP_TPAUSE'] = "0"
            # Provides fine granularity parallelism
            os.environ['KMP_FORKJOIN_BARRIER_PATTERN'] = "dist,dist"
            os.environ['KMP_PLAIN_BARRIER_PATTERN'] = "dist,dist"
            os.environ['KMP_REDUCTION_BARRIER_PATTERN'] = "dist,dist"

        # To hint IPEX uses shared memory based AllReduce
        os.environ["LOCAL_WORLD_SIZE"] = str(
            vllm_config.parallel_config.tensor_parallel_size)

        if model_config is not None and model_config.use_mla:
            logger.info(
                "MLA is enabled on a non-GPU platform; forcing chunked "
                "prefill and prefix caching to be disabled.")
            vllm_config.scheduler_config.enable_chunked_prefill = False
            vllm_config.scheduler_config.max_num_batched_tokens = max(
                vllm_config.model_config.max_model_len,
                DEFAULT_MAX_NUM_BATCHED_TOKENS)

    @classmethod
    def get_allowed_cpu_core_node_list(
            cls) -> tuple[list[int], list[LogicalCPUInfo]]:
        assert platform.system() == "Linux"

        # Init LogicalCPUInfo from lscpu
        lscpu_output = subprocess.check_output("lscpu -J -e=CPU,CORE,NODE",
                                               shell=True,
                                               text=True)
        logical_cpu_list: list[LogicalCPUInfo] = json.loads(
            lscpu_output, object_hook=LogicalCPUInfo.json_decoder)['cpus']

        # Filter CPUs with invalid attributes
        logical_cpu_list = [
            x for x in logical_cpu_list
            if -1 not in (x.id, x.physical_core, x.numa_node)
        ]

        # Filter allowed CPUs
        allowed_cpu_id_list = os.sched_getaffinity(0)
        logical_cpu_list = [
            x for x in logical_cpu_list if x.id in allowed_cpu_id_list
        ]

        # Get allowed NUMA nodes
        allowed_numa_nodes = set()
        for x in logical_cpu_list:
            allowed_numa_nodes.add(x.numa_node)  # type: ignore
        allowed_numa_nodes_list = sorted(allowed_numa_nodes)

        env_key = RaisaPlatform.device_control_env_var
        if (env_key in os.environ and os.environ[env_key] != ""):
            visible_nodes = [int(s) for s in os.environ[env_key].split(',')]
            allowed_numa_nodes_list = [
                x for x in visible_nodes if x in allowed_cpu_id_list
            ]

        return allowed_numa_nodes_list, logical_cpu_list

    @classmethod
    def is_pin_memory_available(cls) -> bool:
        logger.warning("Pin memory is not supported on CPU.")
        return False

    @classmethod
    def get_punica_wrapper(cls) -> str:
        return "vllm.lora.punica_wrapper.punica_cpu.PunicaWrapperCPU"

    @classmethod
    def get_device_communicator_cls(cls) -> str:
        """
        Get device specific communicator class for distributed communication.
        """
        return "vllm_raisa.raisa_communicator.RaisaCommunicator"  # noqa

    @classmethod
    def supports_structured_output(cls) -> bool:
        return True

    @classmethod
    def opaque_attention_op(cls) -> bool:
        return False

    @classmethod
    def support_hybrid_kv_cache(cls) -> bool:
        return True

    @classmethod
    def pre_register_and_update(
        cls, parser: FlexibleArgumentParser | None = None
    ) -> None:
        from vllm_raisa.quantization.kernels import _POSSIBLE_FP8_BLOCK_KERNELS
        # Apply MXFP4 MoE monkey-patches so that FusedMoE layers in
        # MXFP4-quantized models (e.g., DeepSeek V4) use RaisaMxfp4MoEMethod
        # instead of the default CUDA/ROCm backends.
        from vllm_raisa.quantization.raisa_mxfp4_hook import (
            apply_raisa_mxfp4_moe_hooks,
        )
        apply_raisa_mxfp4_moe_hooks()
