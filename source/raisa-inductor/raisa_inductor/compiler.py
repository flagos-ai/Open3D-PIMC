# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import time
import torch
import os
from torch._dynamo import register_backend
from .raisa_logger import get_logger, LoggerManager
from .graph_manager import GraphManager
from .passes import PassManager, apply_fusion_passes, apply_comm_passes
from . import custom_ops  # noqa: F401  — register custom ops for FakeTensorProp
from collections.abc import Callable

logger = get_logger(__name__)

_save_counter = 0


def _save_fx_graph(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]) -> None:
    global _save_counter
    save_dir = os.environ.get("RAISA_INDUCTOR_FX_GRAPH_DIR", "./raisa_fx_debug/")
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"fx_graph_{_save_counter:04d}.pt")
    torch.save({"gm": gm, "example_inputs": example_inputs}, save_path)
    logger.info(f"Saved FX graph to {save_path}")
    _save_counter += 1


# customer backend implementation
@register_backend
def raisa_inductor(
    gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]
) -> Callable:
    logger.info(f"calling raisa inductor...")
    _t = time.perf_counter()

    if os.environ.get("RAISA_INDUCTOR_SAVE_FX_GRAPH", "0") == "1":
        _save_fx_graph(gm.cpu(), [tensor.cpu() for tensor in example_inputs])

    # create graph manager
    graph = GraphManager(gm, example_inputs)

    # 1. graph normalization
    normalized_gm = graph.normalization(gm, example_inputs)
    t_normalization, _t = time.perf_counter() - _t, time.perf_counter()

    with LoggerManager() as lm:
        logger.debug("before graph normalization...")
        lm.print(gm.graph)
        logger.debug("after graph normalization...")
        lm.print(normalized_gm.graph)
        logger.debug(f"show codes...{normalized_gm.code}")

    pm = PassManager(normalized_gm)
    pm.add_pass(apply_fusion_passes)
    pm.add_pass(apply_comm_passes)
    pm.run()
    t_passes, _t = time.perf_counter() - _t, time.perf_counter()

    # 2. graph splitting
    split_gm, subgraphs = graph.split()
    t_split, _t = time.perf_counter() - _t, time.perf_counter()
    logger.debug(f"Split graph into {len(subgraphs)} partitions")
    for subgraph in subgraphs:
        with LoggerManager(f"subgraph {subgraph.graph_id}") as lm:
            lm.print(subgraph.graph.graph)

    # 3. graph lowering
    graph.lowering_and_codegen(subgraphs)
    t_lowering, _t = time.perf_counter() - _t, time.perf_counter()

    if os.environ.get("RAISA_INDUCTOR_SAVE_SUBGRAPH_CODE", "0") == "1":
        from .utils import save_debug_info
        # If RAISA_INDUCTOR_SUBGRAPH_CODE_DIR is not set, save_debug_info
        # defaults to the subgraph's cache directory (artifacts_path).
        debug_dir = os.environ.get("RAISA_INDUCTOR_SUBGRAPH_CODE_DIR")
        save_debug_info(split_gm, normalized_gm, debug_dir, subgraphs, example_inputs)
        logger.debug("subgraph debug info saved to %s", debug_dir or "default cache dir")

    # graph.compile()

    # 4. load kernel module and create runtime engine
    graph.runtime_init(split_gm, subgraphs)
    t_runtime_init, _t = time.perf_counter() - _t, time.perf_counter()

    t_total = sum([t_normalization, t_passes, t_split, t_lowering, t_runtime_init])
    logger.info(
        "raisa inductor timing: total=%.3fs | "
        "normalization=%.3fs passes=%.3fs split=%.3fs lowering=%.3fs runtime_init=%.3fs",
        t_total, t_normalization, t_passes, t_split, t_lowering, t_runtime_init,
    )

    return split_gm.forward
