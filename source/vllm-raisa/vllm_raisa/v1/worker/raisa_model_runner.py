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
from typing import TYPE_CHECKING, Any, Optional

import torch
import torch.nn as nn
import time
from tqdm import tqdm

from vllm.config import (
    VllmConfig,
    CompilationMode,
    CUDAGraphMode,
)
from vllm.logger import init_logger
from vllm.model_executor.model_loader import get_model
from vllm_raisa.attention.raisa_attn import TorchEagerMetadataBuilderV1
from vllm.v1.utils import CpuGpuBuffer
from vllm_raisa.dumper import dump_tensor_data, print_n3d_tensor
from vllm_raisa.utils import txda_utils
from vllm.v1.worker.gpu_model_runner import GPUModelRunner
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec
from vllm.v1.worker.utils import bind_kv_cache
from vllm.sequence import IntermediateTensors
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
from vllm.forward_context import (
    BatchDescriptor,
    set_forward_context,
)
from vllm.distributed.parallel_state import (
    is_global_first_rank,
)
from vllm.v1.worker.ubatch_utils import (
    check_ubatch_thresholds,
)
from vllm_raisa.layers.replace_unquantized_method import replace_create_weight
from vllm.v1.sample.sampler import Sampler

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput

logger = init_logger(__name__)

import os
raisa_has_n3d = int(os.getenv("ENABLE_N3D", "0"))

if raisa_has_n3d:
    def n3d_copy_to_gpu(self, n: Optional[int] = None) -> torch.Tensor:
        # print(f"n3d_copy_to_gpu --------- ")
        if n is None:
            return self.gpu.copy_(self.cpu, non_blocking=False)
        return self.gpu[:n].copy_(self.cpu[:n], non_blocking=False)

    def n3d_copy_to_cpu(self, n: Optional[int] = None) -> torch.Tensor:
        # print(f"n3d_copy_to_cpu --------- ")
        """NOTE: Because this method is non-blocking, explicit synchronization
        is needed to ensure the data is copied to CPU."""
        if n is None:
            return self.cpu.copy_(self.gpu, non_blocking=False)
        return self.cpu[:n].copy_(self.gpu[:n], non_blocking=False)

def print_g3d_or_n3d(var):
    return f" is g3d {torch.ops.raisa.is_g3d(var)}, is n3d {torch.ops.raisa.is_n3d(var)}"

class RaisaModelRunner(GPUModelRunner):

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        with _torch_cuda_wrapper():
            super().__init__(vllm_config, device)

        assert self.speculative_config is None, "spec decode is not supported."

        self.use_cuda_graph = False
        self.cascade_attn_enabled = False
        self.use_async_scheduling = False

        self._postprocess_triton()

        if raisa_has_n3d:
            self.positions = self.positions.n3d(shard_layout=2)
            self.num_computed_tokens = self.num_computed_tokens.n3d(shard_layout=2)
            self._postprocess_tensors_to_n3d()

        #self._postprocess_tensors()

    def _may_reorder_batch(self, scheduler_output: "SchedulerOutput") -> None:
        """
        Update the order of requests in the batch based on the attention
        backend's needs. For example, some attention backends (namely MLA) may
        want to separate requests based on if the attention computation will be
        compute-bound or memory-bound.

        Args:
            scheduler_output: The scheduler output.
        """
        # Attention free models have zero kv_cache_groups, however models
        # like Mamba are also attention free but use the kv_cache for
        # keeping its internal state. This is why we check the number
        # of kv_cache groups instead of solely checking
        # for self.model_config.is_attention_free.
        if len(self.kv_cache_config.kv_cache_groups) == 0:
            return

        if len(self.kv_cache_config.kv_cache_groups) > 1:
            return super()._may_reorder_batch(scheduler_output)

        # Guard against encoder-only / pooling models where `attn_groups`
        # may be empty or lack the expected metadata_builder.
        # Without this check, accessing `attn_groups[0][0]` would trigger
        # an AssertionError on CPU backend.
        if not hasattr(self, "attn_groups") or not self.attn_groups:
            return
        if not self.attn_groups[0]:
            return

        mb = getattr(self.attn_groups[0][0], "metadata_builders", None)
        if isinstance(mb, list):
            if not isinstance(mb[0], TorchEagerMetadataBuilderV1):
                return
            mb[0].reorder_batch(self.input_batch, scheduler_output)
            return
        elif not isinstance(mb, TorchEagerMetadataBuilderV1):
            # Encoder-only / rerank models do not benefit from reordering,
            # so we safely skip here.
            return

        # Safe path for decoder/attention-heavy models
        mb.reorder_batch(self.input_batch, scheduler_output)

    def _postprocess_triton(self) -> None:
        import vllm.v1.worker.block_table
        vllm.v1.worker.block_table._compute_slot_mapping_kernel = (
            txda_utils.compute_slot_mapping_kernel
        )
        # DeepSeek V4 uses the DEEPSEEK_SPARSE_SWA attention backend, whose
        # metadata builder calls two triton kernels (sparse_swa.py). Real
        # triton cannot run here (no active GPU driver) and vLLM swaps in a
        # placeholder, so the kernels are not subscriptable and
        # ``triton.next_power_of_2`` is missing. Replace them with the
        # CPU/numpy ports from txda_utils and inject the missing helper.
        from vllm.triton_utils import triton as _triton
        if not hasattr(_triton, "next_power_of_2"):
            _triton.next_power_of_2 = lambda x: (
                1 if int(x) <= 1 else 1 << (int(x) - 1).bit_length())
        import vllm.v1.attention.backends.mla.sparse_swa as _sswa
        _sswa._compute_prefill_metadata_kernel = (
            txda_utils.compute_prefill_metadata_kernel)
        _sswa._compute_swa_indices_and_lens_kernel = (
            txda_utils.compute_swa_indices_and_lens_kernel)

    def _postprocess_tensors(self) -> None:
        # Note: replace device tensors with cpu tensors
        def replace_tensor(obj: Any, cpu_attr_name: str,
                           device_attr_name) -> None:
            cpu_tensor = getattr(obj, cpu_attr_name, None)
            device_tensor = getattr(obj, device_attr_name, None)
            if cpu_tensor is not None and device_tensor is not None:
                assert isinstance(cpu_tensor, torch.Tensor)
                assert isinstance(device_tensor, torch.Tensor)
                setattr(obj, device_attr_name, cpu_tensor)

        for v in vars(self).values():
            if isinstance(v, CpuGpuBuffer):
                v.gpu = v.cpu

        for k, v in vars(self.input_batch).items():
            if k.endswith("_cpu_tensor") and isinstance(v, torch.Tensor):
                replace_tensor(self.input_batch, k, k[:-11])

        for block_table in self.input_batch.block_table.block_tables:
            for v in vars(block_table).values():
                if isinstance(v, CpuGpuBuffer):
                    v.gpu = v.cpu

    def _postprocess_input_batch_to_n3d(self) -> None:
        # initialize_kv_cache() -> may_reinitialize_input_batch() rebuilds
        # self.input_batch (and its block_table) once the real block sizes
        # are known, discarding the N3D tensors converted in __init__.
        # Re-convert the live input_batch here so block_table.gpu ends up
        # on N3D; otherwise _build_attention_metadata -> get_device_tensor
        # returns a G3D block table at run time.
        # Safe to call repeatedly: is_n3d guard skips tensors already on N3D.
        for block_table in self.input_batch.block_table:
            for k, v in vars(block_table).items():
                if isinstance(v, CpuGpuBuffer) \
                        and not torch.ops.raisa.is_n3d(v.gpu):
                    v.gpu = v.gpu.n3d(shard_layout=2)
                    # print(f"RaisaModelRunner _postprocess_input_batch_to_n3d {k:25} {print_g3d_or_n3d(v.gpu)} {v.gpu.shape}")

        for k, v in vars(self.input_batch).items():
            if k.endswith("_cpu_tensor") and isinstance(v, torch.Tensor):
                device_k = k[:-11]
                cpu_tensor = getattr(self.input_batch, k, None)
                device_tensor = getattr(self.input_batch, device_k, None)
                if cpu_tensor is not None and device_tensor is not None \
                    and isinstance(cpu_tensor, torch.Tensor) \
                    and isinstance(device_tensor, torch.Tensor) \
                        and not torch.ops.raisa.is_n3d(device_tensor):
                    n3d = device_tensor.n3d(shard_layout=2)
                    setattr(self.input_batch, device_k, n3d)
                    # print(f"RaisaModelRunner _postprocess_input_batch_to_n3d {device_k:25} {print_g3d_or_n3d(n3d)} {device_tensor.shape}")

    def _postprocess_tensors_to_n3d(self) -> None:
        for k, v in vars(self).items():
            if isinstance(v, CpuGpuBuffer):
                v.gpu = v.gpu.n3d(shard_layout=2)
                # print(f"RaisaModelRunner _postprocess_tensors_to_n3d {k:25} {print_g3d_or_n3d(v.gpu)} {v.gpu.shape}")

        self._postprocess_input_batch_to_n3d()

    def initialize_kv_cache(
        self, kv_cache_config: KVCacheConfig, is_profiling: bool = False
    ) -> None:
        super().initialize_kv_cache(kv_cache_config, is_profiling)
        if raisa_has_n3d:
            self._postprocess_input_batch_to_n3d()

    def load_model(self, load_dummy_weights: bool = False) -> None:
        if load_dummy_weights:
            raise ValueError(
                "Loading dummy weights is not supported by the Raisa Model Runner."
            )
        logger.info("Starting to load model %s...", self.model_config.model)

        if raisa_has_n3d:
            replace_create_weight()

            CpuGpuBuffer.copy_to_cpu = n3d_copy_to_cpu
            CpuGpuBuffer.copy_to_gpu = n3d_copy_to_gpu

        self.model = get_model(vllm_config=self.vllm_config)

        if self.lora_config:
            self.model = self.load_lora_model(self.model, self.vllm_config,
                                              self.device)
        # logger.info("load model end")

        # Bytes occupied by the loaded model parameters. Used by
        # RaisaWorker.determine_available_memory to subtract the weight
        # footprint from the N3D budget before sizing the KV cache.
        # NOTE: torch.raisa's memory-query APIs are all unreliable in
        # this simulator build (see [[txda-n3d-g3d-memory]]):
        #   * torch.raisa.memory_stats(d)  → empty dict
        #   * torch.raisa.memory_reserved(d) / memory_allocated(d) →
        #     no useful data
        #   * torch.accelerator.memory_stats(d) / memory_reserved(d)
        #     (the vllm-side accessors) → ditto
        # so we sum storage nbytes of every parameter — the same value
        # CUDA would report via its own mem_stats accounting.
        self.model_memory_usage = sum(
            p.untyped_storage().nbytes() for p in self.model.parameters()
        )

        # for raisa device, only support STOCK_TORCH_COMPILE mode
        if (
            self.vllm_config.compilation_config.mode
            != CompilationMode.NONE
        ):
            import raisa_inductor
            self.model.compile(dynamic=False, backend="raisa_backend")
            return
        
    def get_model(self) -> nn.Module:
        return self.model

    def warming_up_model(self) -> None:
        logger.info("Warming up model for the compilation...")
        # Only generate graph for the generic shape
        #with _set_global_compilation_settings(self.vllm_config):
        #    self._dummy_run(max(16, self.max_num_reqs))
        logger.info("Warming up done.")

    def profile_run(self) -> None:
        """Run a dummy forward to measure peak activation memory.

        On CUDA this is required by ``Worker.determine_available_memory`` to
        subtract the activation peak from the requested KV budget. RAISA's
        activation peak is much smaller than the weight footprint and the
        simulator's memory-query APIs are all unreliable here
        (``torch.raisa.memory_stats`` / ``memory_reserved`` /
        ``torch.accelerator.memory_stats`` all return empty / no useful
        data, see [[txda-n3d-g3d-memory]]), so this is intentionally a
        no-op. The KV-cache budget therefore equals
        ``kv_cache_total × gpu_memory_utilization - model_memory_usage``
        with no activation carve-out.

        The KV-cache budget therefore equals
        ``requested_memory - model_memory_usage`` with no activation
        carve-out; for the full Qwen3-32B that is
        ``123.5 GiB * util - 61 GiB``.
        """
        return None

    def _init_device_properties(self) -> None:
        pass

    def _sync_device(self) -> None:
        pass

    #def _to_list(self, sampled_token_ids: torch.Tensor) -> list[list[int]]:
    #    return sampled_token_ids.tolist()

    def get_dp_padding(self,
                       num_tokens: int) -> tuple[int, Optional[torch.Tensor]]:
        # Note: For CPU backend, dp padding is not required for now.
        return 0, None

    def initialize_kv_cache_tensors(
            self, kv_cache_config: KVCacheConfig, kernel_block_sizes: list[int]
        ) -> dict[str, torch.Tensor]:
        """
        Initialize the memory buffer for KV cache.

        Args:
            kv_cache_config: The KV cache config
            kernel_block_sizes: The kernel block sizes for each KV cache group.

        Returns:
            Dict[str, torch.Tensor]: A map between layer names to their
            corresponding memory buffer for KV cache.
        """
        # Initialize the memory buffer for KV cache
        kv_cache_raw_tensors = self._allocate_kv_cache_tensors(kv_cache_config)
        # Change the memory buffer to the desired shape
        kv_caches = self._reshape_kv_cache_tensors(kv_cache_raw_tensors,
                                                   kernel_block_sizes)

        # Set up cross-layer KV cache sharing
        for layer_name, target_layer_name in self.shared_kv_cache_layers.items(
        ):
            logger.debug("%s reuses KV cache of %s", layer_name,
                         target_layer_name)
            kv_caches[layer_name] = kv_caches[target_layer_name]

        # kv cache to n3d 
        if raisa_has_n3d:
            for layer_name, kv_cache in kv_caches.items():
                # n3d kv_caches shape is [2, num_blocks, block_size, num_head, head_dim]
                # interleave kv_caches in block_size dim, interleave_block_size is 16
                # block_size is 16*tile_num, so interleaved as block_size = 16 * tile_num
                kv_caches[layer_name] = kv_cache.n3d(shard_layout=0, sdim=2, interleave_block_size=16)

        num_attn_module = 2 \
            if self.model_config.hf_config.model_type == "longcat_flash" else 1
        bind_kv_cache(kv_caches,
                      self.compilation_config.static_forward_context,
                      self.kv_caches, num_attn_module)
        return kv_caches

    def compile_and_capture_model(self):
        if self.compilation_config.cudagraph_mode == CUDAGraphMode.NONE:
            logger.warning(
                "Skipping CUDA graph capture. To turn on CUDA graph capture, "
                "ensure `cudagraph_mode` was not manually set to `NONE`"
            )
            return

        torch.accelerator.synchronize()
        start_time = time.perf_counter()

        for (
            runtime_mode,
            batch_descs,
        ) in self.cudagraph_dispatcher.get_capture_descs():
            self._capture_graphs(
                batch_descriptors=batch_descs,
                cudagraph_runtime_mode=runtime_mode,
            )
            torch.accelerator.synchronize()

        end_time = time.perf_counter()
        elapsed_time = end_time - start_time
        # This usually takes 5~20 seconds.
        logger.info_once(
            "Graph capturing finished in %.0f secs",
            elapsed_time,
        )

    def _capture_graphs(
        self,
        batch_descriptors: list[BatchDescriptor],
        cudagraph_runtime_mode: CUDAGraphMode,
    ):
        assert (
            cudagraph_runtime_mode != CUDAGraphMode.NONE
            and cudagraph_runtime_mode.is_valid_runtime_mode()
        ), f"Invalid cudagraph runtime mode: {cudagraph_runtime_mode}"

        if not batch_descriptors:
            return

        uniform_decode = batch_descriptors[0].uniform

        # Only rank 0 should print progress bar during capture
        if is_global_first_rank():
            batch_descriptors = tqdm(
                batch_descriptors,
                disable=not self.load_config.use_tqdm_on_load,
                desc="Capturing CUDA graphs ({}, {})".format(
                    "decode" if uniform_decode else "mixed prefill-decode",
                    cudagraph_runtime_mode.name,
                ),
            )

        # We skip EPLB here since we don't want to record dummy metrics
        for batch_desc in batch_descriptors:
            # We currently only capture ubatched graphs when its a FULL
            # cudagraph, a uniform decode batch, and the number of tokens
            # is above the threshold. Otherwise we just capture a non-ubatched
            # version of the graph
            allow_microbatching = (
                self.parallel_config.use_ubatching
                and cudagraph_runtime_mode == CUDAGraphMode.FULL
                and uniform_decode
                and check_ubatch_thresholds(
                    config=self.vllm_config.parallel_config,
                    num_tokens=batch_desc.num_tokens,
                    uniform_decode=uniform_decode,
                )
            )
            self._warmup_and_capture(
                batch_desc,
                cudagraph_runtime_mode=cudagraph_runtime_mode,
                allow_microbatching=allow_microbatching,
                num_warmups=0,
            )
            torch.accelerator.synchronize()
        self.maybe_remove_all_loras(self.lora_config)

@contextmanager
def _torch_cuda_wrapper():
    class _EventPlaceholder:
        def __init__(self, *args, **kwargs) -> None:
            self.record = lambda: None
            self.synchronize = lambda: None

    class _StreamPlaceholder:
        def __init__(self, *args, **kwargs) -> None:
            pass

    cuda_event = torch.Event
    cuda_stream = torch.cuda.Stream
    try:
        torch.Event = _EventPlaceholder
        torch.cuda.Stream = _StreamPlaceholder
        yield
    finally:
        torch.Event = cuda_event
        torch.cuda.Stream = cuda_stream

@contextmanager
def _set_global_compilation_settings(config: VllmConfig):
    import torch._inductor.config as torch_inductor_config

    inductor_config = config.compilation_config.inductor_compile_config
    # Note: The MKLDNN and CPPGEMM backend requires freezing parameters.
    freezing_value = torch_inductor_config.freezing
    try:
        if inductor_config.get("max_autotune", False):
            torch_inductor_config.freezing = True
        yield
    finally:
        torch_inductor_config.freezing = freezing_value
