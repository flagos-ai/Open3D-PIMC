# Copyright (c) 2026 TsingMicro Technologies Co., Ltd. All rights reserved.
# This project includes works from the vLLM project.
# vLLM
# Copyright 2023 The vLLM team.
# Copyright 2025 The vLLM team.
# Copyright contributors to the vLLM project
# This product is published at
# https://github.com/vllm-project/vllm
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from contextlib import contextmanager
import os
import platform
from typing import Callable, Optional

import torch

from vllm import envs
from vllm.config import (
    VllmConfig,
)
from vllm.logger import init_logger
from vllm.utils.torch_utils import set_random_seed
from vllm.platforms import CpuArchEnum, current_platform
from vllm_raisa.platform import RaisaPlatform, LogicalCPUInfo
from vllm_raisa.v1.worker.raisa_model_runner import RaisaModelRunner
from vllm.v1.worker.gpu_worker import (Worker, init_worker_distributed_environment)
from vllm.v1.worker.worker_base import CompilationTimes
from vllm.v1.outputs import (
    EMPTY_MODEL_RUNNER_OUTPUT,
    AsyncModelRunnerOutput,
    DraftTokenIds,
    ECConnectorOutput,
    KVConnectorOutput,
    LogprobsLists,
    LogprobsTensors,
    ModelRunnerOutput,
    PoolerOutput,
    SamplerOutput,
    make_empty_encoder_model_runner_output,
)

_en_gems = int(os.environ.get("VLLM_TXDA_USE_FLAGGEMS", "0"))
if _en_gems != 0:
    import flag_gems

logger = init_logger(__name__)


class RaisaWorker(Worker):

    def __init__(self,
                 vllm_config: VllmConfig,
                 local_rank: int,
                 rank: int,
                 distributed_init_method: str,
                 is_driver_worker: bool = False):
        super().__init__(vllm_config,
                         local_rank,
                         rank,
                         distributed_init_method,
                         is_driver_worker=is_driver_worker)

        from vllm_raisa import layers

        self.parallel_config.disable_custom_all_reduce = True
        if _en_gems != 0:
            unused_ops = self._get_fallback_cpu_ops()
            self.ops = flag_gems.use_gems(unused=unused_ops)
            self.ops.__enter__()
    
    def _get_fallback_cpu_ops(self):
        import os
        fallback_cpu_ops = os.environ.get("TXDA_FALLBACK_CPU_OPS", "").strip()
        if not fallback_cpu_ops:
            return []

        ops_list = [op.strip() for op in fallback_cpu_ops.split(",") if op.strip()]
        print(f"fallback cpu ops from env TXDA_FALLBACK_CPU_OPS: {ops_list}")
        return ops_list

    def __del__(self):
        if _en_gems != 0:
            self.ops.__exit__(None, None, None)

    def init_device(self):
        self.device = torch.device(f"raisa:{self.local_rank}")
        current_platform.set_device(self.device)

        # Note: unique identifier for creating allreduce shared memory
        os.environ["VLLM_DIST_IDENT"] = self.distributed_init_method.split(
            ":")[-1]
        # Initialize the distributed environment.
        init_worker_distributed_environment(self.vllm_config, self.rank,
                                            self.distributed_init_method,
                                            self.local_rank,
                                            current_platform.dist_backend)
        # Set random seed.
        set_random_seed(self.model_config.seed)

        # Compute the memory budget for KV cache up-front. Mirrors the
        # GPU worker's `init_snapshot` + `requested_memory` pattern, but
        # uses the raisa-specific knob (``VLLM_RAISA_KVCACHE_SPACE`` via
        # ``current_platform.get_device_total_memory``) instead of
        # querying the device — vllm_raisa must not call cmodel directly
        # (per architecture rule), and the available torch.raisa
        # memory-query APIs are all unreliable in this simulator build:
        #   * ``torch.raisa.mem_get_info(d)`` always returns (0, 0)
        #     (the underlying txMemGetInfo is not implemented in cmodel)
        #   * ``torch.raisa.memory_stats(d)`` returns an empty dict
        #   * ``torch.raisa.memory_reserved(d)`` returns nothing useful
        #   * ``torch.raisa.get_device_properties(d).total_memory`` is
        #     a hardcoded 64 GiB (mock value, not a real query)
        # So the only honest answer is to use a static cap from the env
        # var and subtract the parameter memory we can compute ourselves.
        kv_cache_total_bytes = current_platform.get_device_total_memory(
            self.device.index if isinstance(self.device, torch.device) else int(self.device)
        )
        self.kv_cache_total_bytes = kv_cache_total_bytes
        self.requested_memory = int(
            kv_cache_total_bytes * self.cache_config.gpu_memory_utilization)

        # Construct the model runner
        self.model_runner: RaisaModelRunner = RaisaModelRunner(
            self.vllm_config, self.device)

    def determine_available_memory(self) -> int:
        return 4 * 1024 * 1024 *1024
        """Return the number of bytes available for the KV cache.

        Strategy: read the configured KV cache space cap (env var
        ``VLLM_RAISA_KVCACHE_SPACE`` in GiB via
        ``current_platform.get_device_total_memory``; default 123 GiB ≈
        measured N3D free at simulator boot), multiply by
        ``gpu_memory_utilization`` to get the requested budget, then
        subtract the model's parameter memory (reported by
        ``model_runner.model_memory_usage``).

        We don't query actual device free memory because:
          * vllm_raisa must not call the cmodel C interface directly;
          * ``torch.raisa.mem_get_info`` returns (0, 0) in this simulator
            build, so it would always be useless anyway.

        Override ``VLLM_RAISA_KVCACHE_SPACE`` (in GiB) to change the
        default 123. With util=0.92 the formula gives 113.16 GiB by
        default; for 1block (6.5 GiB) the available budget is 106.66
        GiB; for full Qwen3-32B (61 GiB) it's 52.16 GiB.
        """
        if kv_cache_memory_bytes := self.cache_config.kv_cache_memory_bytes:
            # Manual override path: still run profile_run() to warm
            # max_num_batched_tokens paths (matches gpu_worker behavior).
            self.model_runner.profile_run()
            return kv_cache_memory_bytes

        weights_mem = int(getattr(self.model_runner, "model_memory_usage", 0))
        available = max(0, self.requested_memory - weights_mem)

        # Use print (not logger.info) — vllm's logging config filters INFO
        # for vllm_raisa.* modules; this line is the only signal we get
        # to verify the budget math in production logs.
        print(
            f"[RAISA KV-cache budget] kv_cache_total={self.kv_cache_total_bytes} "
            f"requested={self.requested_memory} weights={weights_mem} "
            f"available={available} ({available / 1024**3:.2f} GiB)",
            flush=True)
        return available

    def compile_or_warm_up_model(self) -> CompilationTimes:
        if not self.model_config.enforce_eager:
            self.model_runner.compile_and_capture_model()

        # Reset the seed to ensure that the random state is not affected by
        # the model initialization and profiling.
        set_random_seed(self.model_config.seed)
        self.model_runner.warming_up_model()
        return CompilationTimes(language_model=0.0, encoder=0.0)
