# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import logging
import re
from abc import ABC
from typing import Optional, Dict, Any, Tuple, List, Callable, Generator, Protocol
from transformers import PretrainedConfig
from collections.abc import Iterable

import os
import torch

logger = logging.getLogger(__name__)


_SubmoduleAccessor = Callable[[torch.nn.Module], torch.nn.Module]
_WhitelistParamNamesCreator = Callable[[torch.nn.Module], List[str]]


class BaseOffloader(ABC):
    def wrap_modules(
        self,
        all_modules_generator: Generator[torch.nn.Module, None, None],
        submodule_accessor: Optional[_SubmoduleAccessor] = None,
        whitelist_param_names_creator: Optional[_WhitelistParamNamesCreator] = None,
    ):
        return list(all_modules_generator)

    def post_init(self):
        pass

    @property
    def forbid_copy_engine_usage(self):
        return False


class NoopOffloader(BaseOffloader):
    pass


# For simplicity use singleton, but can surely support multi instance
_instance: Optional[BaseOffloader] = NoopOffloader()


class LayerFn(Protocol):
    def __call__(self, prefix: str) -> torch.nn.Module:
        ...


def get_offloader():
    assert _instance is not None
    return _instance


def add_prefix(name: str, prefix: str) -> str:
    """Add a weight path prefix to a module name.

    Args:
        name: base module name.
        prefix: weight prefix str to added to the front of `name` concatenated with `.`.

    Returns:
        The string `prefix.name` if prefix is non-empty, otherwise just `name`.
    """
    return name if not prefix else f"{prefix}.{name}"


def make_layers(
    num_hidden_layers: int,
    layer_fn: LayerFn,
    prefix: str = "",
    offloader_kwargs: Optional[Dict[str, Any]] = None,
) -> Tuple[torch.nn.Module, int, int]:
    """Make a list of layers with the given layer function"""
    start_layer = 0
    end_layer = num_hidden_layers
    modules = torch.nn.ModuleList(
        get_offloader().wrap_modules(
            (
                layer_fn(prefix=add_prefix(idx, prefix))
                for idx in range(start_layer, end_layer)
            ),
            **(offloader_kwargs or {}),
        )
    )
    return start_layer, end_layer, modules


def extract_layer_index(layer_name: str, num_attn_module: int = 1) -> int:
    """
    Extract the layer index from the module name.
    Examples:
    - "encoder.layers.0" -> 0
    - "encoder.layers.1.self_attn" -> 1
    - "2.self_attn" -> 2
    - "model.encoder.layers.0.sub.1" -> ValueError if num_attn_module == 1
    """
    subnames = layer_name.split(".")
    int_vals: list[int] = []
    for subname in subnames:
        try:
            int_vals.append(int(subname))
        except ValueError:
            continue
    if num_attn_module == 1 or "attn" not in layer_name:
        assert len(int_vals) == 1, (f"layer name {layer_name} should"
                                    " only contain one integer")

        return int_vals[0]
    else:
        assert len(int_vals) <= 2, (f"layer name {layer_name} should"
                                    " contain most two integers")
        layer_index = int_vals[0] * num_attn_module + int_vals[1] if len(
            int_vals) == 2 else int_vals[0]
        return layer_index


def get_layer_id(weight_name):
    # example weight name: model.layers.10.self_attn.qkv_proj.weight
    match = re.search(r"layers\.(\d+)\.", weight_name)
    if match:
        return int(match.group(1))
    return None

def same_storage(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()

def default_weight_loader(
    param: torch.Tensor,
    loaded_weight: torch.Tensor,
    use_mmap_ref: bool = True,
) -> None:
    try:
        if param.numel() == 1 and loaded_weight.numel() == 1:
            # Sometimes scalar values aren't considered tensors with shapes
            # so if both param and loaded_weight are a scalar,
            # "broadcast" instead of copy
            param.data.fill_(loaded_weight.item())
            return
        assert param.size() == loaded_weight.size(), (
            f"Attempted to load weight ({loaded_weight.size()}) "
            f"into parameter ({param.size()})"
        )

        can_ref = (
            use_mmap_ref
            and param.dtype == loaded_weight.dtype
            and param.device == loaded_weight.device
            and param.layout == loaded_weight.layout
            and loaded_weight.is_contiguous()
        )
        if can_ref:
            if not same_storage(param, loaded_weight):
                # zero-copy: param 直接引用 loaded_weight 的 mmap storage
                param.data = loaded_weight.data
        else:
            param.data.copy_(loaded_weight)
    except Exception:
        # NOTE: This exception is added for the purpose of setting breakpoint to
        # debug weight loading issues.
        raise


def set_weight_attrs(
    weight: torch.Tensor,
    weight_attrs: Optional[Dict[str, Any]],
):
    """Set attributes on a weight tensor.

    This method is used to set attributes on a weight tensor. This method
    will not overwrite existing attributes.

    Args:
        weight: The weight tensor.
        weight_attrs: A dictionary of attributes to set on the weight tensor.
    """
    if weight_attrs is None:
        return
    for key, value in weight_attrs.items():
        assert not hasattr(weight, key), f"Overwriting existing tensor attribute: {key}"
        setattr(weight, key, value)


def get_model_dtype(config, dtype=torch.bfloat16) -> torch.dtype:
    """Get model dtype from config with cross-version compatibility."""
    if hasattr(config, "torch_dtype") and config.torch_dtype:
        dtype = config.torch_dtype
    elif hasattr(config, "dtype") and config.dtype:
        dtype = config.dtype
    else:
        logger.warning(
            f"No `torch_dtype` and `dtype` found in config, using default dtype: {dtype}"
        )

    if isinstance(dtype, str):
        dtype = getattr(torch, dtype)
    return dtype


class WeightLoader():
    def __init__(
        self,
        config: PretrainedConfig,
        model_path: str,
        start_layer: int,
        end_layer: int,
    ) -> None:
        self.config = config
        self.model_path = model_path
        self.start_layer = start_layer
        self.end_layer = end_layer

    def safetensors_weights_iterator(
        self,
        hf_weights_files: List[str],
        disable_mmap: bool = False,
    ) -> Iterable[Tuple[str, torch.Tensor], None, None]:
        from tqdm.auto import tqdm
        import safetensors.torch

        # explicitly use pure text format, with a newline at the end
        # this makes it impossible to see the animation in the progress bar
        # but will avoid messing up with ray or multiprocessing, which wraps
        # each line of output with some prefix.
        _BAR_FORMAT = "{desc}: {percentage:3.0f}% Completed | {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]\n"  # noqa: E501

        """Iterate over the weights in the model safetensor files.

        If is_all_weights_sharded is True, it uses more optimize read by reading an
        entire file instead of reading each tensor one by one.
        """
        enable_tqdm = (
            not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
        )
        for st_file in tqdm(
            hf_weights_files,
            desc="Loading safetensors checkpoint shards",
            disable=not enable_tqdm,
            bar_format=_BAR_FORMAT,
        ):
            if disable_mmap:
                with open(st_file, "rb") as f:
                    result = safetensors.torch.load(f.read())
                    for name, param in result.items():
                        yield name, param
            else:
                with safetensors.safe_open(st_file, framework="pt", device="cpu") as f:
                    for name in f.keys():
                        yield name, f.get_tensor(name)

    # For models like Mistral-7B-v0.3, there are both sharded
    # safetensors files and a consolidated safetensors file.
    # Passing both of these to the weight loader functionality breaks.
    # So, we use the index_file to
    # look up which safetensors files should be used.
    def filter_duplicate_safetensors_files(
        self,
        hf_weights_files: List[str],
        hf_folder: str,
        index_file: str
    ) -> List[str]:
        import json
        # model.safetensors.index.json is a mapping from keys in the
        # torch state_dict to safetensors file holding that weight.
        index_file_name = os.path.join(hf_folder, index_file)
        if not os.path.isfile(index_file_name):
            return hf_weights_files

        # Iterate through the weight_map (weight_name: safetensors files)
        # to identify weights that we should use.
        with open(index_file_name) as f:
            weight_map = json.load(f)["weight_map"]
        weight_files_in_index = set()
        for weight_name in weight_map:
            weight_files_in_index.add(os.path.join(hf_folder, weight_map[weight_name]))
        # Filter out any fields that are not found in the index file.
        hf_weights_files = [f for f in hf_weights_files if f in weight_files_in_index]
        return hf_weights_files

    def prepare_weights(
        self,
        model_name_or_path: str,
    ) -> Tuple[str, List[str], bool]:
        from transformers.utils import SAFE_WEIGHTS_INDEX_NAME
        import glob

        index_file = SAFE_WEIGHTS_INDEX_NAME
        allow_patterns = ["*.safetensors", "*.bin"]

        hf_folder = model_name_or_path
        hf_weights_files: List[str] = []
        for pattern in allow_patterns:
            hf_weights_files += glob.glob(os.path.join(hf_folder, pattern))
            if len(hf_weights_files) > 0:
                break

        # For models like Mistral-7B-Instruct-v0.3
        # there are both sharded safetensors files and a consolidated
        # safetensors file. Using both breaks.
        # Here, we download the `model.safetensors.index.json` and filter
        # any files not found in the index.
        hf_weights_files = self.filter_duplicate_safetensors_files(
            hf_weights_files, hf_folder, index_file
        )

        if len(hf_weights_files) == 0:
            raise RuntimeError(
                f"Cannot find any model weights with `{model_name_or_path}`"
            )

        return hf_weights_files

    def get_weights_iterator(
        self
    ) -> Iterable[Tuple[str, torch.Tensor], None, None]:
        """Get an iterator for the model weights based on the load format."""
        hf_weights_files = self.prepare_weights(self.model_path)

        weights_iterator = self.safetensors_weights_iterator(
            hf_weights_files, disable_mmap=False
        )

        # Apply the prefix.
        return weights_iterator
