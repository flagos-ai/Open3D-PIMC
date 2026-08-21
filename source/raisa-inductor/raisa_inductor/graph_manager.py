# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Graph manager — normalization, splitting, caching, lowering, and runtime.

Pattern-based graph transformations (fusion, comm-op replacement) are
delegated to ``raisa_inductor.passes.PassManager``.
"""

import torch
import torch.fx as fx
from torch.fx._lazy_graph_module import _use_lazy_graph_module
import dataclasses
import operator
from enum import Enum
from collections import defaultdict
from collections import defaultdict
from enum import Enum
from .raisa_logger import get_logger
from .utils import _graph_structure_hash
from .graph_executor import GraphExecutor
from torch_mlir import fx as torch_mlir_fx
from torch_mlir.compiler_utils import OutputType
from torch_mlir.extras.fx_importer import FxImporter
import logging
import os
import subprocess
import shutil
from torch._inductor.codecache import sha256_hash
from typing import Any
import json
import fcntl
from pathlib import Path
from raisa_inductor.runtime import txruntime
from torch._functorch.aot_autograd import aot_export_module
from .passes.subgraph_pass import merge_trivial_subgraphs

from .raisa_logger import get_logger

logger = get_logger(__name__)


# If the splitting op is merged with previous nodes or the next nodes or standalone
class SplittingStrategy(Enum):
    MergeWithPrevious = 0
    MergeWithNext = 1
    Standalone = 2


@dataclasses.dataclass
class SubgraphItem:
    submod_name: str
    graph_id: int
    eager_mode: bool
    graph: fx.GraphModule
    tx8be_ir: FxImporter.module
    tx8be_ir_file: str | None = None
    artifacts_path: str | None = None


def force_eager(node: torch.fx.Node) -> bool:
    if _is_empty_allocation_node(node):
        return True

    if node.op != "call_function":
        return False

    custom_ops = [
        "rpu::rms_norm_op",
        "rpu::reduce_sum_op",
        "rpu::all_gather_op",
        "rpu::split_op",
        "rpu::apply_rotary_pos_op",
        "rpu::gather_cache_op",
    ]
    target = node.target

    def eager_op(opname: str):
        return not opname.startswith("aten::") and not opname in custom_ops

    if isinstance(target, torch._ops.OpOverloadPacket):
        # Example: "aten::add"
        return eager_op(target._qualified_op_name)

    if isinstance(target, torch._ops.OpOverload):
        # Check the base op name only (e.g. "rpu::reduce_sum_op"), ignoring
        # overload suffix (".default"), so that custom_ops entries match
        # correctly regardless of which overload the FX node carries.
        return eager_op(target.name())

    if isinstance(target, torch._higher_order_ops.auto_functionalize.AutoFunctionalizedV2):
        return True

    return False


def should_split(node: torch.fx.Node, splitting_ops: list[str]) -> bool:
    """
    Check if a node should be split for dynamo graph partition.
    It operates on dynamo graph, so the node.target can be anything.
    We need to check and split only on OpOverload and OpOverloadPacket.
    """

    if node.op != "call_function":
        return False

    target = node.target

    if isinstance(target, torch._ops.OpOverloadPacket):
        # Example: "aten::add"
        return target._qualified_op_name in splitting_ops

    if isinstance(target, torch._ops.OpOverload):
        # Example: "aten::add"
        packet_name = target.name()

        # Example: "aten::add.default"
        op_overload_name = f"{packet_name}.{target._overloadname}"
        return op_overload_name in splitting_ops or packet_name in splitting_ops

    return False


def _merge_empty_only_subgraphs(
    node_to_subgraph_id: dict[fx.Node, int],
    split_op_graphs: list[int],
) -> None:
    """
    Merge a partition that only contains an empty allocation op into the
    previous partition. This avoids generating standalone empty submodules,
    which can lead to empty cudagraph captures.
    """

    nodes_by_subgraph_id: dict[int, list[fx.Node]] = defaultdict(list)
    for node, subgraph_id in node_to_subgraph_id.items():
        nodes_by_subgraph_id[subgraph_id].append(node)

    splitting_subgraphs = set(split_op_graphs)
    prev_non_splitting_subgraph_id: int | None = None

    max_subgraph_id = max(node_to_subgraph_id.values(), default=-1)
    for subgraph_id in range(max_subgraph_id + 1):
        nodes = nodes_by_subgraph_id.get(subgraph_id, [])
        if not nodes:
            continue

        is_non_splitting_subgraph = subgraph_id not in splitting_subgraphs
        is_empty_only_subgraph = len(nodes) == 1 and _is_empty_allocation_node(nodes[0])
        merged = False

        if is_empty_only_subgraph and prev_non_splitting_subgraph_id is not None:
            # Safety check: don't move allocation before any input producer.
            empty_node = nodes[0]
            if all(
                input_node.op == "placeholder"
                or node_to_subgraph_id[input_node] <= prev_non_splitting_subgraph_id
                for input_node in empty_node.all_input_nodes
            ):
                node_to_subgraph_id[empty_node] = prev_non_splitting_subgraph_id
                merged = True

        if not merged and is_non_splitting_subgraph:
            prev_non_splitting_subgraph_id = subgraph_id


def _is_empty_allocation_node(node: fx.Node) -> bool:
    if node.op == "call_method":
        return node.target == "new_empty"

    if node.op != "call_function":
        return False

    target = node.target
    if target in (torch.empty, torch.empty_like, torch.empty_strided):
        return True

    if isinstance(target, torch._ops.OpOverloadPacket):
        packet_name = target._qualified_op_name
    elif isinstance(target, torch._ops.OpOverload):
        packet_name = target.name()
    else:
        return False

    return packet_name.startswith("aten::empty") or packet_name.startswith(
        "aten::new_empty"
    )


def _find_tx8be_exe():
    """return the path of TestGraphCompute"""
    bin_path = shutil.which("TestGraphCompute")
    if bin_path:
        return bin_path

    install_dir = os.environ.get("TX8BE_MLIR_INSTALL_DIR")
    if install_dir:
        return os.path.join(install_dir, "bin/TestGraphCompute")

    base_path = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(
        base_path,
        "../../../compiler/mlir_hlo/tx8be-mlir/build/bin/TestGraphCompute",
    )


def _get_tx8be_commit_id(bin_file):
    """get tx8be-mlir git commit ID from the binary file using linux strings"""
    result = subprocess.run(
        f"strings {bin_file} | grep -oP 'TX8BE_MLIR_COMMIT:\K.+'",
        shell=True, capture_output=True, text=True
    )
    if result.stdout.strip():
        return result.stdout.strip()
    raise RuntimeError(f"Cannot extract commit ID from {bin_file}")


class GraphManager:
    def __init__(
        self,
        gm: fx.GraphModule,
        inputs: list[torch.Tensor],
    ):
        """
        Initialize GraphManager with an FX graph module.

        Args:
            gm: The FX GraphModule to manage
            inputs: Example inputs for tracing
        """
        self.origin_gm = gm

        # Custom ops to split on - these will become partition boundaries
        self.splitting_ops = [
            "my_ops::paged_attention",
        ]
        self.splitting_strategy = SplittingStrategy.MergeWithPrevious

    def normalization(
        self,
        gm: fx.GraphModule,
        example_inputs: list[torch.Tensor],
    ) -> fx.GraphModule:
        """
        use TorchInductor/AOTAutograd decomposition pass
        to normalize graph, and non execution
        """
        # only symbolic trace + decomposition with aot_export_module
        # and no kernel execution, and return ATen + functionlized
        try:
            exported_gm, _ = aot_export_module(
                gm,
                example_inputs,
                trace_joint=False  # only trace forward
            )
            self.normalized_gm = exported_gm
            self.graph = self.normalized_gm.graph
            return exported_gm
        except Exception as e:
            raise e

    def split(self) -> tuple[torch.fx.GraphModule, list[SubgraphItem]]:
        # split graph by ops
        subgraph_id = 0
        node_to_subgraph_id: dict[fx.Node, int] = {}
        split_op_graphs: list[int] = []
        eager_graphs: list[int] = []
        for node in self.normalized_gm.graph.nodes:
            if node.op in ("output", "placeholder"):
                continue

            # Check if this is a getitem operation on a node from an earlier subgraph.
            # If so, assign it to the same subgraph as its input to avoid passing entire
            # tuple as input to submodules, which is against standalone_compile and
            # AoTAutograd input requirement.
            if node.op == "call_function" and node.target == operator.getitem:
                # Assign this getitem to the same subgraph as its input
                input_node = node.args[0]
                if input_node.op != "placeholder":
                    assert input_node in node_to_subgraph_id
                    node_to_subgraph_id[node] = node_to_subgraph_id[input_node]
                    continue

            eager = force_eager(node)
            if should_split(node, self.splitting_ops) or eager:
                if (
                    self.splitting_strategy != SplittingStrategy.MergeWithPrevious
                    or eager
                ):
                    subgraph_id += 1

                node_to_subgraph_id[node] = subgraph_id
                split_op_graphs.append(subgraph_id)
                if eager:
                    eager_graphs.append(subgraph_id)

                if self.splitting_strategy != SplittingStrategy.MergeWithNext or eager:
                    subgraph_id += 1
            else:
                node_to_subgraph_id[node] = subgraph_id

        merge_trivial_subgraphs(node_to_subgraph_id, split_op_graphs, eager_graphs)

        # `keep_original_order` is important!
        # otherwise pytorch might reorder the nodes and
        # the semantics of the graph will change when we
        # have mutations in the graph
        with _use_lazy_graph_module(True):
            has_tuple_return = True  # is_torch_equal_or_newer("2.12.0.dev")
            tuple_return_kwarg = {"tuple_return": True} if has_tuple_return else {}
            split_gm = torch.fx.passes.split_module.split_module(
                self.normalized_gm,
                None,
                lambda node: node_to_subgraph_id[node],
                keep_original_order=True,
                **tuple_return_kwarg,
            )

        outputs = []

        names = [name for (name, module) in split_gm.named_modules()]

        for name in names:
            if "." in name or name == "":
                # recursive child module or the root module
                continue

            module = getattr(split_gm, name)

            graph_id = int(name.replace("submod_", ""))
            outputs.append(
                SubgraphItem(
                    name,
                    graph_id,
                    (graph_id in eager_graphs),
                    module,
                    None,
                )
            )

        # sort by integer graph_id, rather than string name
        outputs.sort(key=lambda x: x.graph_id)

        self.split_gm = split_gm
        self.piecewise_graphs = outputs

        return self.split_gm, outputs

    def caching(self, subgraph: SubgraphItem) -> bool:
        if subgraph.eager_mode:
            logger.debug(
                f"subgraph {subgraph.graph_id} {subgraph.submod_name} use eager mode"
            )
            return False

        def get_commit(git_dir: str):
            try:
                commit = subprocess.run(["git", "rev-parse", "HEAD"],
                                         cwd=git_dir,
                                         capture_output=True,
                                         text=True, check=True).stdout.strip()
            except (subprocess.CalledProcessError, FileNotFoundError, NotADirectoryError) as e:
                logger.warning(f"Failed to get commit id from {git_dir}: {e}")
                commit = "unknown"
            return commit

        disable_cache = os.getenv("RAISA_INDUCTOR_DISABLE_COMPILE_CACHE", "False")
        if disable_cache.lower() in ("true", "1"):
            return False, None

        self.hash_path_map : dict[str, str] = {}
        key_parts = []

        # Load cache from .cache directory
        cache_root_dir = os.path.expanduser(
            os.getenv("RAISA_INDUCTOR_CACHE_ROOT", "~/.cache/raisa-inductor"))
        hash_path_file = f"{cache_root_dir}/hash_path_map.json"

        if os.path.exists(hash_path_file):
            with open(hash_path_file, "r") as f:
                self.hash_path_map = json.load(f)
        else:
            os.makedirs(cache_root_dir, exist_ok=True)

        try:
            from torch_mlir._version import __commit__ as torch_mlir_commit
            key_parts.append(("torch_mlir", torch_mlir_commit))
        except ImportError:
            # TODO: remove these code while torch-mlir is coupled with tx8be-mlir, and we can not use the latest code now
            base_path = os.path.dirname(os.path.abspath(__file__))
            torch_mlir_lib_dir = os.path.join(base_path, "../../tx_torch_mlir")
            key_parts.append(("torch_mlir", get_commit(torch_mlir_lib_dir)))

        key_parts.append(("compiler", _get_tx8be_commit_id(_find_tx8be_exe())))
        key_parts.append(("torch", torch.__version__))

        in_meta_parts = []
        for node in subgraph.graph.graph.find_nodes(op="placeholder"):
            # FakeTensor
            tensor_meta = node.meta.get("val")
            in_meta_parts.append(f"{tuple(tensor_meta.shape)}_{tensor_meta.dtype}_{tensor_meta.stride()}")
        key_parts.append(("inputs_meta", sha256_hash("+|".join(in_meta_parts).encode("utf-8"))))

        hash_parts = [("graph", _graph_structure_hash(subgraph.graph))] + key_parts
        combined = "|".join(f"{k}={v}" for k, v in hash_parts)
        hash_key = sha256_hash(combined.encode("utf-8"))

        # Fast path: already cached.
        if (hash_key in self.hash_path_map.keys()) and (
            os.path.exists(f"{self.hash_path_map[hash_key]}/compile_flag.txt")):
            logger.debug(f"subgraph {subgraph.graph_id} already cached, skip compilation")
            return True, self.hash_path_map[hash_key]

        artifacts_dir = f"{cache_root_dir}/artifacts/{hash_key}"
        flag_file = f"{artifacts_dir}/compile_flag.txt"
        self.hash_path_map[hash_key] = artifacts_dir

        # Per-hash-key file lock: only one process compiles a given hash_key;
        # others wait here for it to finish, then return True (cache hit).
        # NOTE: winner's lock fd is stored as instance attr so it survives
        #       caching() return and stays held across the caller's compile.
        lock_dir = f"{cache_root_dir}/.locks"
        os.makedirs(lock_dir, exist_ok=True)
        build_lock = f"{lock_dir}/{hash_key}.lock"

        try:
            self._build_lock_fd = open(build_lock, "w")
            fcntl.flock(self._build_lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # Won the lock — caller is responsible for compilation.
            with open(hash_path_file, "w") as f:
                json.dump(self.hash_path_map, f)
            return False, artifacts_dir
        except IOError:
            # Another process holds the lock — wait for it to finish.
            logger.debug(
                f"subgraph {subgraph.graph_id} (hash={hash_key[:8]}) "
                f"is being built by another process, waiting..."
            )
            fd = open(build_lock, "w")
            fcntl.flock(fd, fcntl.LOCK_EX)
            fd.close()

            if os.path.exists(flag_file):
                return True

            # Peer failed — caller compiles without lock (rare).
            # ToDo: use eager mode execute compile failed graph?
            logger.error(
                f"peer build for subgraph {subgraph.graph_id} failed!"
            )
            return False, artifacts_dir

    def __mlir_save(self, ir: FxImporter.module, filename):
        if os.path.exists(filename):
            shutil.rmtree(os.path.dirname(filename))
        os.makedirs(os.path.dirname(filename))
        binary = ir.operation.get_asm(binary=True)
        with open(filename, "wb") as f:
            f.write(binary)

    def __codegen(self, mlir_file):
        # code generation
        bin_file = _find_tx8be_exe()
        if not os.path.exists(bin_file):
            raise FileNotFoundError(
                f"{bin_file} is not exists, you need build tx8be-mlir first"
            )
        dirname = os.path.dirname(mlir_file)
        # TODO: abstract compile cmd and compiler version as a config to compute hash for cache
        install_dir = os.environ.get("TX8BE_MLIR_INSTALL_DIR")
        if install_dir:
            # TODO: this is just a workaround to solve runtime conflict of tx8be-mlir
            script_file = os.path.join(install_dir, "../scripts/env_set.sh")
            cmd = f'source {script_file} && {bin_file} {mlir_file} --fast_codegen=1 --option="--codegen_path={dirname}--target_chip=tx82--debug_mode=1--sharding_mode=infer" '
        else:
            cmd = f'{bin_file} {mlir_file} --fast_codegen=1 --option="--codegen_path={dirname}--target_chip=tx82--debug_mode=1--sharding_mode=infer" '
        try:
            subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, check=True)
            logger.debug(
                "c codes generation success with tx8be opt tool in %s", dirname
            )
        except FileNotFoundError:
            logger.error("The command or executable is not found: ", bin_file)
            raise FileNotFoundError
        except subprocess.CalledProcessError as e:
            logger.error("c code generation failed: %s", str(cmd))
            logger.error(f"Error details (stderr): {e.stderr}")
            raise e

        # elf build
        from raisa_inductor.runtime import get_runtime_dir

        script_file = os.path.join(get_runtime_dir(), "scripts", "compile.sh")
        code_dir = os.path.join(dirname, "node_0_0/")
        cmd = f"bash {script_file} {code_dir}"
        try:
            subprocess.run(cmd, shell=True, capture_output=True, text=True, check=True)
            logger.debug("elf build success in %s", code_dir)
        except FileNotFoundError:
            logger.error(
                "The command or executable is not found while build elf: %s", str(cmd)
            )
            raise FileNotFoundError
        except subprocess.CalledProcessError as e:
            logger.error("elf build failed: %s", str(cmd))
            logger.error(f"Error details (stderr): {e.stderr}")
            raise e

    def lowering_and_codegen(self, graphs: list[SubgraphItem]):
        cache_root_dir = os.path.expanduser(
            os.getenv("RAISA_INDUCTOR_CACHE_ROOT", "~/.cache/raisa-inductor"))
        for idx, graph in enumerate(graphs):
            if graph.eager_mode:
                logger.debug(
                    "subgraph %d %s use eager mode", graph.graph_id, graph.submod_name
                )
                continue

            cache_hit, artifacts_path = self.caching(graph)
            # artifacts_path is none if cache is disabled
            if artifacts_path is None:
                artifacts_path = cache_root_dir + f"/artifacts/subgraph-{idx}"
            graph.artifacts_path = artifacts_path

            if cache_hit:
                logger.info(f"graph {graph.graph_id} {graph.submod_name} already cached in "
                            f"{artifacts_path}, and skip compilation")
                continue

            logger.debug("lowering for subgraph %d", idx)
            graph.tx8be_ir = torch_mlir_fx.stateless_fx_import(
                graph.graph,
                output_type=OutputType.TX8BE,
                verbose=logger.isEnabledFor(logging.DEBUG),
                enable_ir_printing=logger.isEnabledFor(logging.DEBUG),
            )
            graph.tx8be_ir_file = (
                graph.artifacts_path + "/tx8be.mlir"
            )
            self.__mlir_save(graph.tx8be_ir, graph.tx8be_ir_file)
            self.__codegen(graph.tx8be_ir_file)

            # ToDo: use a better way to ensure artifacts can be use
            with open(f"{graph.artifacts_path}/compile_flag.txt", "w") as f:
                f.write("success")

    def runtime_init(self, graph: torch.fx.GraphModule, subgraphs: list[SubgraphItem]):
        assert len(list(graph.named_children())) == len(subgraphs)

        for (name, module), sub_graph in zip(graph.named_children(), subgraphs):
            if (
                isinstance(module, torch.fx.GraphModule)
                and not sub_graph.eager_mode
            ):
                assert sub_graph.submod_name == name
                logger.info(f"init runtime for {name}")
                executor = GraphExecutor(
                    model_path=sub_graph.artifacts_path + "/node_0_0",
                    module=module,
                    graph=module.graph,
                    module_name=name,
                )
                setattr(graph, name, executor)

    def compile():
        pass