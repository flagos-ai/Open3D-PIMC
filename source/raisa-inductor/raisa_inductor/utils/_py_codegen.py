# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.

"""Code generation for split_gm stitching graph execution.

Generates a plain Python function that replaces the FX GraphModule's
interpreter-based execution of the stitching graph, eliminating
``nn.Module.__call__`` overhead and ``__getattr__`` dispatch.

Adapted from ``vllm/compilation/codegen.py``.
"""

import os
import operator
import torch
import torch.fx as fx
from typing import Any
from torch.fx.node import _get_qualified_name

from collections.abc import Callable
from functools import partial

from ..raisa_logger import get_logger
logger = get_logger(__name__)


def _node_ref(arg: Any) -> str:
    """Convert an FX node argument to a source code reference recursively."""
    if isinstance(arg, fx.Node):
        return arg.name
    if isinstance(arg, torch._ops.OpOverload):
        # e.g. torch.ops.raisa.paged_attention.default — used inside
        # AutoFunctionalizedV2 higher-order ops.
        return _get_qualified_name(arg)
    if isinstance(arg, list):
        return f"[{', '.join(_node_ref(x) for x in arg)}]"
    if isinstance(arg, tuple):
        items = ", ".join(_node_ref(x) for x in arg)
        return f"({items},)" if len(arg) == 1 else f"({items})"
    if isinstance(arg, dict):
        return (
            "{"
            + ", ".join(f"{_node_ref(k)}: {_node_ref(v)}" for k, v in arg.items())
            + "}"
        )
    return repr(arg)


def _emit_call_args(node: fx.Node) -> str:
    """Build the combined argument string for a call node."""
    args_str = ", ".join(_node_ref(a) for a in node.args)
    kwargs_str = ", ".join(f"{k}={_node_ref(v)}" for k, v in node.kwargs.items())
    return ", ".join(filter(None, [args_str, kwargs_str]))


def _emit_getitem(node: fx.Node) -> str:
    source = _node_ref(node.args[0])
    idx = node.args[1]
    assert isinstance(idx, int)
    return f"    {node.name} = {source}[{idx}]"


def _emit_output(node: fx.Node) -> str:
    assert len(node.args) == 1
    return f"    return {_node_ref(node.args[0])}"


def _emit_call_function(node: fx.Node) -> str:
    all_args = _emit_call_args(node)
    return f"    {node.name} = {_get_qualified_name(node.target)}({all_args})"


def _emit_node(node: fx.Node, *, mode: str) -> str | None:
    """Emit a single line of code for *node*.

    ``mode`` controls how ``call_module`` is handled:
    - ``"stitching"`` → ``__raisa_submods__[idx](...)``
    - ``"subgraph"`` → ``self.target(...)``
    """
    if node.op == "placeholder":
        if mode == "subgraph":
            shape = node.meta.get("val")
            shape_str = f"  # {list(shape.shape)} {shape.dtype}" if hasattr(shape, "shape") else ""
            return f"    # placeholder: {node.name}{shape_str}"
        return None  # collected separately

    if node.op == "call_function":
        if node.target is operator.getitem:
            return _emit_getitem(node)
        return _emit_call_function(node)

    if node.op == "call_module":
        all_args = _emit_call_args(node)
        if mode == "subgraph":
            return f"    {node.name} = self.{node.target}({all_args})"
        return None  # handled by caller (stitching mode needs submod_index)

    if node.op == "get_attr":
        return f"    {node.name} = self.{node.target}" if mode == "subgraph" else None

    if node.op == "output":
        return _emit_output(node)

    return f"    # {node.op}: {node.name} = {node.target}(...)"


def generate_execution_code(split_gm: fx.GraphModule) -> tuple[str, list[str]]:
    """Generate Python source code from a ``split_gm`` stitching graph."""
    lines: list[str] = []
    param_names: list[str] = []
    submod_names: list[str] = []
    submod_index: dict[str, int] = {}

    for node in split_gm.graph.nodes:
        if node.op == "placeholder":
            param_names.append(node.name)
        elif node.op == "call_module":
            target = node.target
            if target not in submod_index:
                submod_index[target] = len(submod_names)
                submod_names.append(target)
            idx = submod_index[target]
            all_args = _emit_call_args(node)
            lines.append(f"    {node.name} = __raisa_submods__[{idx}]({all_args})")
        elif node.op == "output":
            lines.append(_emit_output(node))
        else:
            line = _emit_node(node, mode="stitching")
            if line:
                lines.append(line)

    assert param_names, "no placeholders in split_gm graph"
    header = f"\ndef execution_fn({', '.join(param_names)}, *, __raisa_submods__):"
    code = "import torch\nimport torch_mlir.layer.tx_ops\n" + "\n".join([header] + lines) + "\n"
    return code, submod_names


def generate_subgraph_code(
    subgraph: fx.GraphModule,
    fn_name: str = "subgraph_fn",
) -> str:
    """Generate executable Python code for a single subgraph."""
    lines: list[str] = []
    param_names: list[str] = []

    for node in subgraph.graph.nodes:
        if node.op == "placeholder":
            param_names.append(node.name)
        line = _emit_node(node, mode="subgraph")
        if line:
            lines.append(line)

    params = ", ".join(param_names)
    header = f"\ndef {fn_name}(self, {params}):"
    code = "import torch\nimport torch_mlir.layer.tx_ops\nimport vllm_raisa.attention.raisa_attn\n" + "\n".join([header] + lines) + "\n"
    return code


def compile_execution_fn(
    code: str,
    submod_callables: dict[str, Callable[..., Any]],
    submod_names: list[str],
) -> Callable[..., Any]:
    """Compile the generated code and bind submodule callables."""
    namespace: dict[str, Any] = {}
    exec(code, namespace)  # noqa: S102
    fn = namespace["execution_fn"]
    submods_list = [submod_callables.get(name) for name in submod_names]
    return partial(fn, __raisa_submods__=submods_list)


def save_code_to_py(code: str, filepath: str) -> None:
    """Save generated execution code to a ``.py`` file."""
    if not filepath.endswith(".py"):
        filepath += ".py"
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    with open(filepath, "w") as f:
        f.write(code)
    logger.debug("execution code saved to %s", filepath)

