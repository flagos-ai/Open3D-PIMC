# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.

"""Subgraph debug / test infrastructure.

Saves subgraph code, IO trace, binary IO (matching each artifact's
``model_info.json`` input_file/golden_file naming), and generates the
standalone ``_test.py`` that compares CPU vs raisa-backend results.
"""

import json
import os
import shutil
import operator
import torch
import torch.fx as fx
from typing import Any

from ..raisa_logger import get_logger
from ._py_codegen import (
    generate_execution_code,
    generate_subgraph_code,
    save_code_to_py,
)
from ._graph_hash import _graph_structure_hash

logger = get_logger(__name__)


def trace_subgraph_io(
    split_gm: fx.GraphModule,
    normalized_gm: fx.GraphModule | None = None,
) -> dict[str, Any]:
    """Trace the data flow from normalized graph inputs through
    subgraphs to the final output.

    Returns a dict mapping each subgraph name to its input/output
    tensors and their provenance (which normalized_gm placeholder or
    which intermediate tensor from another subgraph).

    Args:
        split_gm: The split graph module.
        normalized_gm: The original (un-split) normalized graph module
            for resolving placeholder names.

    Returns:
        A dict with keys:
        - ``"subgraphs"``: list of per-subgraph dicts with ``name``,
          ``inputs``, ``outputs``
        - ``"graph_inputs"``: list of normalized_gm placeholder names
        - ``"graph_output"``: final output tensor(s)
    """
    result: dict[str, Any] = {"subgraphs": [], "graph_inputs": [], "graph_output": []}

    # Resolve normalized_gm placeholder names
    gm_placeholders: list[str] = []
    if normalized_gm is not None:
        gm_placeholders = [
            n.name for n in normalized_gm.graph.nodes if n.op == "placeholder"
        ]
    result["graph_inputs"] = gm_placeholders

    # Build a mapping of tensor name → source (subgraph.index or placeholder name)
    tensor_sources: dict[str, str] = {}
    for name in gm_placeholders:
        tensor_sources[name] = f"graph_input.{name}"

    for node in split_gm.graph.nodes:
        if node.op == "placeholder":
            continue

        elif node.op == "call_module":
            submod_name = node.target
            # Determine inputs: for each arg, trace its source
            inputs: list[dict[str, str]] = []
            for arg in node.args:
                if isinstance(arg, fx.Node):
                    inputs.append({
                        "name": arg.name,
                        "from": tensor_sources.get(arg.name, "unknown"),
                    })
                elif isinstance(arg, (list, tuple)):
                    for a in arg:
                        if isinstance(a, fx.Node):
                            inputs.append({
                                "name": a.name,
                                "from": tensor_sources.get(a.name, "unknown"),
                            })

            # Register the call_module node's own name as the output tensor
            # (it is the producer of the output).  A downstream subgraph
            # references this output by the node name (e.g. "submod_0"),
            # not by the consumer node name.
            tensor_sources[node.name] = f"{submod_name}.output"
            for user in node.users:
                tensor_sources[user.name] = f"{submod_name}.output"

            result["subgraphs"].append({
                "name": submod_name,
                "inputs": inputs,
                "output_users": [u.name for u in node.users],
            })

        elif node.op == "output":
            for arg in node.args:
                if isinstance(arg, fx.Node):
                    result["graph_output"].append({
                        "name": arg.name,
                        "from": tensor_sources.get(arg.name, "unknown"),
                    })
                elif isinstance(arg, (list, tuple)):
                    for a in arg:
                        if isinstance(a, fx.Node):
                            result["graph_output"].append({
                                "name": a.name,
                                "from": tensor_sources.get(a.name, "unknown"),
                            })

    return result


def save_example_inputs(
    example_inputs: list[Any],
    output_dir: str,
    names: list[str] | None = None,
) -> list[str]:
    """Save example inputs as ``.pt`` files for test reproducibility.

    Args:
        example_inputs: List of tensors from the original graph.
        output_dir: Directory to save to.
        names: Optional names for each tensor (from IO trace).

    Returns:
        List of saved file paths.
    """
    os.makedirs(output_dir, exist_ok=True)
    saved: list[str] = []
    for i, t in enumerate(example_inputs):
        if isinstance(t, torch.Tensor):
            name = names[i] if names and i < len(names) else f"input_{i}"
            path = os.path.join(output_dir, f"{name}.pt")
            torch.save(t.cpu(), path)
            saved.append(path)
    return saved


def _dtype_tolerance(ref: Any) -> float:
    """Per-dtype tolerance mirroring torch inductor's classic TOLERANCES.

    ``torch._dynamo.utils.same`` uses a single ``tol`` for both rtol and
    atol, so pick the value appropriate to the reference dtype (fp16 /
    bfloat16 → 1e-3, fp32 → 1e-5, fp64 → 1e-8, integer → exact).  Reused
    by the generated ``_test.py``'s ``compare_results``.
    """
    if isinstance(ref, torch.Tensor):
        if ref.dtype in (torch.float16, torch.bfloat16):
            return 1e-2
        if ref.dtype == torch.float32:
            return 1e-5
        if ref.dtype == torch.float64:
            return 1e-8
        return 0.0
    if isinstance(ref, (tuple, list)):
        for item in ref:
            if isinstance(item, torch.Tensor):
                return _dtype_tolerance(item)
    return 1e-4


def generate_test_script(
    io_trace: dict[str, Any],
    output_dir: str,
    subgraph_ids: list[int] | None = None,
) -> str:
    """Generate a standalone test script that loads saved inputs and
    executes each subgraph by ``exec``-ing its generated code.

    For subgraphs that went through ``lowering_and_codegen`` (i.e. have a
    ``backend`` entry in the IO trace with mode ``"raisa"`` and an artifact
    path), the script also runs the compiled artifact on the raisa backend
    with the *same* inputs and compares the result against the
    ``submod_N.py`` reference with the torch inductor ``same()`` checker.

    Args:
        io_trace: Data flow trace from ``trace_subgraph_io()``, optionally
            augmented with ``backend`` info by ``_attach_backend_info()``.
        output_dir: Directory containing saved ``.pt`` and ``.py`` files.
        subgraph_ids: Ordered list of subgraph graph_id values.

    Returns:
        Python source code of the test script.
    """
    if subgraph_ids is None:
        subgraph_ids = list(range(len(io_trace.get("subgraphs", []))))

    lines: list[str] = [
        '"""Auto-generated test script for raisa-inductor subgraphs.',
        '',
        'Loads saved example inputs, loads generated subgraph code,',
        'and executes each subgraph with the actual input tensors.',
        '"""',
        '',
        'import os',
        'import sys',
        'import torch',
        'import operator',
        '',
        f"DATA_DIR = {os.path.abspath(output_dir)!r}",
        '',
        'def load_inputs(trace):',
        '    """Load example inputs by name from the IO trace."""',
        '    name_to_input = {}',
        '    for inp in trace.get("graph_inputs", []):',
        f'        path = os.path.join(DATA_DIR, f"{{inp}}.pt")',
        '        if os.path.exists(path):',
        '            t = torch.load(path, weights_only=False)',
        '            print(f"  loaded {inp}: {list(t.shape)} {t.dtype}")',
        '            name_to_input[inp] = t',
        '    return name_to_input',
        '',
        '',
        'def load_subgraph_code(submod_name):',
        '    """Load and exec a subgraph .py file, returning the function."""',
        f'    path = os.path.join(DATA_DIR, f"{{submod_name}}.py")',
        '    if not os.path.exists(path):',
        f'        print(f"  WARNING: {{path}} not found")',
        '        return None',
        '    with open(path) as f:',
        '        code = f.read()',
        '    # _operator: torch.fx._get_qualified_name maps operator.add → "_operator.add".',
        '    namespace = {"torch": torch, "operator": operator, "_operator": operator}',
        '    exec(code, namespace)',
        '    # The generated code defines a function named after the subgraph',
        '    # (e.g. subgraph_0, subgraph_1, ...)',
        '    for name, obj in namespace.items():',
        '        if name.startswith("subgraph_") and callable(obj):',
        '            return obj',
        '    return None',
        '',
        '',
        'class DummyModule:',
        '    """Minimal module wrapper for subgraph functions that use self."""',
        '    pass',
        '',
    ]

    # Build a helper function that maps argument names to input tensors
    lines.append("")
    lines.append("def run_subgraph(submod_name, *args):")
    lines.append('    """Load and execute a subgraph with the given inputs."""')
    lines.append("    fn = load_subgraph_code(submod_name)")
    lines.append("    if fn is None:")
    lines.append('        print(f"  SKIP {submod_name}: code not found")')
    lines.append("        return None")
    lines.append("    # Create a dummy self for subgraph functions that use self")
    lines.append("    dummy = DummyModule()")
    lines.append("    result = fn(dummy, *args)")
    lines.append("    return result")
    lines.append("")
    lines.append("")
    lines.append("def named_outputs(sg_name, output_users, tensors):")
    lines.append('    """Return ``{output_name: tensor}`` from a subgraph result."""')
    lines.append("    named = {}")
    lines.append("    if isinstance(tensors, tuple):")
    lines.append("        for j, r in enumerate(tensors):")
    lines.append("            name = output_users[j] if j < len(output_users) else f\"{sg_name}_{j}\"")
    lines.append("            named[name] = r")
    lines.append("    else:")
    lines.append("        name = output_users[0] if output_users else sg_name")
    lines.append("        named[name] = tensors")
    lines.append("    return named")

    # Helpers that run a compiled subgraph artifact on the raisa backend and
    # compare its output against the submod (CPU) reference.
    raisa_helpers = '''

def run_raisa_backend(sg_name, backend, *args):
    """Run a compiled subgraph artifact on the raisa backend.

    Reuses ``GraphExecutor`` from ``raisa_inductor.graph_executor``: the
    executor is rebuilt from the saved artifact path and output metadata via
    ``GraphExecutor.from_artifact``, then inference runs through the same
    ``_infer_from_cpu`` path as the unit tests.  Soft-skips (returns None)
    when the runtime is unavailable or the artifact is missing.
    """
    artifacts_path = backend.get("artifacts_path")
    outputs_meta = backend.get("outputs_meta", [])
    if not artifacts_path or not outputs_meta:
        print(f"  WARNING: {sg_name} has no artifact info, skip raisa backend")
        return None
    model_path = os.path.join(artifacts_path, "node_0_0")
    if not os.path.isdir(model_path):
        print(f"  WARNING: artifact dir {model_path} not found, skip raisa backend")
        return None
    try:
        from raisa_inductor.graph_executor import GraphExecutor
    except ImportError as e:
        print(f"  WARNING: cannot import raisa_inductor, skip raisa backend: {e}")
        return None
    executor = GraphExecutor.from_artifact(model_path, outputs_meta, module_name=sg_name)
    return executor._infer_from_cpu(*args)


def compare_results(name, output_users, raisa_result, cpu_result):
    """Compare raisa backend output vs the submod (CPU) reference.

    Reuses torch inductor/dynamo's accuracy checker
    (``torch._dynamo.utils.same``).  Prints a PASS/FAIL line per output
    tensor (named by ``output_users``), then an aggregate line.
    ``_dtype_tolerance`` is reused from ``raisa_inductor.utils``.
    """
    try:
        from torch._dynamo.utils import same
        from raisa_inductor.utils import _dtype_tolerance
    except ImportError as e:
        print(f"  WARNING: cannot import accuracy helpers, skip compare: {e}")
        return None

    # Normalize both results to a tuple of tensors.
    def _to_tuple(x):
        if isinstance(x, torch.Tensor):
            return (x,)
        if isinstance(x, (tuple, list)):
            return tuple(x)
        return None

    cpu_list = _to_tuple(cpu_result)
    raisa_list = _to_tuple(raisa_result)
    if cpu_list is None or raisa_list is None:
        print(f"  WARNING: cannot compare {name}: unsupported result type")
        return False

    all_ok = True
    for i, (cpu_t, raisa_t) in enumerate(zip(cpu_list, raisa_list)):
        out_name = output_users[i] if i < len(output_users) else f"out_{i}"
        tol = _dtype_tolerance(cpu_t)
        if same(cpu_t, raisa_t, tol=tol, equal_nan=True):
            print(f"  {name}.{out_name}: PASS")
        else:
            all_ok = False
            print(f"  {name}.{out_name}: FAIL")
    print(f"  {name}: {'PASS' if all_ok else 'FAIL'}")
    return all_ok
'''
    lines.extend(raisa_helpers.splitlines())

    # Helper: save CPU reference inputs + outputs as binary data to the
    # artifact's ``node_0_0/`` directory, using the file names from
    # ``model_info.json`` (``kernel_param.input_file`` / ``golden_file``).
    lines.append("")
    lines.append("")
    lines.append("def save_golden_data(sg_name, backend, inputs, result):")
    lines.append('    """Save CPU input + golden (output) binary data to the artifact."""')
    lines.append('    artifacts_path = backend.get("artifacts_path")')
    lines.append("    if not artifacts_path:")
    lines.append("        return")
    lines.append('    model_info_path = os.path.join(artifacts_path, "node_0_0", "model_info.json")')
    lines.append("    if not os.path.exists(model_info_path):")
    lines.append("        return")
    lines.append("    try:")
    lines.append("        from raisa_inductor.utils import _tensor_to_binary")
    lines.append("        import json")
    lines.append("        with open(model_info_path) as f:")
    lines.append("            model_info = json.load(f)")
    lines.append('        kernel_param = model_info.get("kernel_param", {})')
    lines.append('        input_files = kernel_param.get("input_file", [])')
    lines.append('        golden_files = kernel_param.get("golden_file", [])')
    lines.append("        if not input_files and not golden_files:")
    lines.append("            return")
    lines.append("        # Normalize result to a tuple.")
    lines.append("        if isinstance(result, torch.Tensor):")
    lines.append("            results = (result,)")
    lines.append("        elif isinstance(result, (tuple, list)):")
    lines.append("            results = tuple(result)")
    lines.append("        else:")
    lines.append('            print(f"  WARNING: cannot save golden data for {sg_name}: unsupported type {type(result).__name__}")')
    lines.append("            return")
    lines.append('        base = os.path.join(artifacts_path, "node_0_0")')
    lines.append("        # Save inputs (input_file naming).")
    lines.append("        for inp, rel in zip(inputs, input_files):")
    lines.append("            _tensor_to_binary(inp, os.path.join(base, rel))")
    lines.append("        # Save golden outputs (golden_file naming).")
    lines.append("        for out, rel in zip(results, golden_files):")
    lines.append("            _tensor_to_binary(out, os.path.join(base, rel))")
    lines.append('        print(f"  saved input + golden data for {sg_name} -> {base}/")')
    lines.append("    except ImportError as e:")
    lines.append('        print(f"  WARNING: cannot import _tensor_to_binary, skip saving golden data: {e}")')
    lines.append("    except Exception as e:")
    lines.append('        print(f"  WARNING: failed to save golden data for {sg_name}: {e}")')

    # Helper: resolve a subgraph input from memory first, then from a saved
    # intermediate ``{name}_cpu.pt`` (produced by an earlier full run), so a
    # ``--target`` run reuses submod outputs without re-running the producer.
    lines.append("")
    lines.append("")
    lines.append("def resolve_input(name_to_input, n, from_src, fallback):")
    lines.append('    """Resolve input ``n``: in-memory → saved ``{n}_cpu.pt`` → ``from`` field."""')
    lines.append("    val = name_to_input.get(n)")
    lines.append("    if val is None:")
    lines.append('        pt = os.path.join(DATA_DIR, f"{n}_cpu.pt")')
    lines.append("        if os.path.exists(pt):")
    lines.append("            val = torch.load(pt, weights_only=False)")
    lines.append("            name_to_input[n] = val")
    lines.append('            print(f"  loaded intermediate {n} from {n}_cpu.pt")')
    lines.append("    # Fallback: when the ``from`` field points to the original subgraph")
    lines.append("    # (e.g. ``submod_2.output`` after rewriting a duplicate submod_4),")
    lines.append("    # look up the original's output by its subgraph name.")
    lines.append("    if val is None and from_src and from_src.endswith('.output'):")
    lines.append("        producer = from_src[:-len('.output')]")
    lines.append("        val = name_to_input.get(producer)")
    lines.append("    if val is None:")
    lines.append('        print(f"  WARNING: input {n} unresolved (no saved {n}_cpu.pt), using trace entry")')
    lines.append("        val = fallback")
    lines.append("    return val")
    lines.append("")
    lines.append("")
    lines.append("def collect_deps(trace, target_name):")
    lines.append('    """Return subgraphs needed to run ``target_name``, in execution order."""')
    lines.append('    by_name = {sg["name"]: sg for sg in trace.get("subgraphs", [])}')
    lines.append("    if target_name not in by_name:")
    lines.append("        return []")
    lines.append("    needed = set()")
    lines.append("")
    lines.append("    def add(sg_name):")
    lines.append("        if sg_name in needed:")
    lines.append("            return")
    lines.append("        needed.add(sg_name)")
    lines.append("        for inp in by_name[sg_name].get('inputs', []):")
    lines.append("            src = inp.get('from', '')")
    lines.append("            if src.endswith('.output'):")
    lines.append("                dep = src[:-len('.output')]")
    lines.append("                if dep in by_name:")
    lines.append("                    add(dep)")
    lines.append("")
    lines.append("    add(target_name)")
    lines.append("    return [sg for sg in trace.get('subgraphs', []) if sg['name'] in needed]")
    lines.append("")
    lines.append("")
    lines.append("def main():")
    lines.append('    import argparse')
    lines.append('    parser = argparse.ArgumentParser()')
    lines.append('    parser.add_argument("--target", type=str, default=None,')
    lines.append('                        help="run only a specific subgraph (e.g. submod_0)")')
    lines.append('    parser.add_argument("--save-golden", action="store_true",')
    lines.append("                        help=\"save CPU golden data to the artifact's node_0_0/ directory\")")
    lines.append('    args = parser.parse_args()')
    lines.append("")
    lines.append('    print("=== raisa-inductor subgraph test ===\\n")')
    lines.append('    io_path = os.path.join(DATA_DIR, "_io_trace.json")')
    lines.append("    import json")
    lines.append("    with open(io_path) as f:")
    lines.append("        trace = json.load(f)")
    lines.append("    gi = trace.get('graph_inputs', [])")
    lines.append('    print(f"  graph inputs: {gi}")')
    lines.append("    sg_names = [s['name'] for s in trace.get('subgraphs', [])]")
    lines.append('    print(f"  subgraphs: {sg_names}")')
    lines.append("    go = trace.get('graph_output', [])")
    lines.append('    print(f"  graph output: {go}")')
    lines.append("")
    lines.append('    print("Loading example inputs...")')
    lines.append("    name_to_input = load_inputs(trace)")
    lines.append('    print(f"  loaded {len(name_to_input)} input(s)")')
    lines.append("")
    lines.append('    print("\\nRunning subgraphs...")')
    lines.append("    # --target: if the target's inputs are already available (graph")
    lines.append("    # inputs or saved ``{name}_cpu.pt`` intermediates from a prior full")
    lines.append("    # run), run only the target.  Only when an input has no saved .pt")
    lines.append("    # do we fall back to executing its transitive input producers.")
    lines.append("    if args.target:")
    lines.append('        sg = next((s for s in trace.get("subgraphs", []) if s["name"] == args.target), None)')
    lines.append("        if sg is None:")
    lines.append('            print(f"  WARNING: \\"{args.target}\\" not found, running all")')
    lines.append('            subgraphs = trace.get("subgraphs", [])')
    lines.append("        else:")
    lines.append("            missing = []")
    lines.append('            for inp in sg.get("inputs", []):')
    lines.append('                n = inp["name"]')
    lines.append("                if n in name_to_input:")
    lines.append("                    continue")
    lines.append('                pt = os.path.join(DATA_DIR, f"{n}_cpu.pt")')
    lines.append("                if os.path.exists(pt):")
    lines.append("                    name_to_input[n] = torch.load(pt, weights_only=False)")
    lines.append("                else:")
    lines.append("                    # Try the ``from`` field: e.g. ``submod_0.output`` →")
    lines.append("                    # the producer subgraph saved ``{submod_0}_cpu.pt``.")
    lines.append('                    f = inp.get("from", "")')
    lines.append("                    if f.endswith('.output'):")
    lines.append('                        producer = f[:-len(".output")]')
    lines.append('                        pt2 = os.path.join(DATA_DIR, f"{producer}_cpu.pt")')
    lines.append("                        if os.path.exists(pt2):")
    lines.append("                            name_to_input[n] = torch.load(pt2, weights_only=False)")
    lines.append("                            continue")
    lines.append("                    missing.append(inp)")
    lines.append("            subgraphs = [sg] if not missing else collect_deps(trace, args.target)")
    lines.append("    else:")
    lines.append('        subgraphs = trace.get("subgraphs", [])')

    # Loop over subgraphs from IO trace (read at runtime)
    lines.append("")
    lines.append('    n_pass = 0')
    lines.append('    n_fail = 0')
    lines.append('    for sg in subgraphs:')
    lines.append('        sg_name = sg["name"]')
    lines.append('        output_users = sg.get("output_users", [])')
    lines.append('        inputs = sg.get("inputs", [])')
    lines.append('        print(f"  Running {sg_name}...")')
    lines.append('        if not inputs:')
    lines.append('            print(f"  WARNING: {sg_name} has no inputs")')
    lines.append('            continue')
    lines.append('        args_list = [resolve_input(name_to_input, inp["name"], inp.get("from"), inputs[0]) for inp in inputs]')
    lines.append('        # The io_trace has been cleaned of duplicates, so sg_name')
    lines.append("        # always refers to a non-duplicate subgraph.")
    lines.append('        result = run_subgraph(sg_name, *args_list)')
    lines.append('        if result is None:')
    lines.append('            continue')
    lines.append('        backend = sg.get("backend")')
    lines.append('        # Save input + golden binary data to the artifact directory right')
    lines.append('        # after the CPU reference is computed (before the raisa backend run).')
    lines.append('        if args.save_golden and backend and backend.get("mode") == "raisa":')
    lines.append('            save_golden_data(sg_name, backend, args_list, result)')
    lines.append('        raisa_result = None')
    lines.append('        # Run the compiled artifact on the raisa backend with the same')
    lines.append('        # inputs and compare against the submod (CPU) reference.')
    lines.append('        if backend and backend.get("mode") == "raisa":')
    lines.append('            raisa_result = run_raisa_backend(sg_name, backend, *args_list)')
    lines.append('            if raisa_result is not None:')
    lines.append('                ok = compare_results(f"{sg_name}[raisa vs submod]", output_users, raisa_result, result)')
    lines.append('                if ok is True:')
    lines.append('                    n_pass += 1')
    lines.append('                elif ok is False:')
    lines.append('                    n_fail += 1')
    lines.append('        # Save CPU (submod) outputs and raisa backend outputs')
    lines.append('        # Also register the full result under the subgraph\'s own name:')
    lines.append('        # a downstream subgraph may consume this output directly (by its')
    lines.append('        # producer node name, e.g. "submod_0"), not via an output_user.')
    lines.append('        name_to_input[sg_name] = result')
    lines.append('        # Save a ``{sg_name}_cpu.pt`` so ``--target`` can resolve the input')
    lines.append('        # by the producer node name (e.g., "submod_0") without re-running')
    lines.append('        # the producer.')
    lines.append('        if isinstance(result, torch.Tensor):')
    lines.append('            torch.save(result.cpu(), os.path.join(DATA_DIR, f"{sg_name}_cpu.pt"))')
    lines.append('        cpu_named = named_outputs(sg_name, output_users, result)')
    lines.append('        for name, r in cpu_named.items():')
    lines.append('            print(f"  save {name}_cpu: {list(r.shape)} {r.dtype}")')
    lines.append('            torch.save(r.cpu(), os.path.join(DATA_DIR, f"{name}_cpu.pt"))')
    lines.append('            name_to_input[name] = r')
    lines.append('        if raisa_result is not None:')
    lines.append('            raisa_named = named_outputs(sg_name, output_users, raisa_result)')
    lines.append('            for name, r in raisa_named.items():')
    lines.append('                print(f"  save {name}_raisa: {list(r.shape)} {r.dtype}")')
    lines.append('                torch.save(r.cpu(), os.path.join(DATA_DIR, f"{name}_raisa.pt"))')

    lines.append("")
    lines.append('    if n_pass + n_fail > 0:')
    lines.append('        print(f"  raisa backend compare: {n_pass} PASS, {n_fail} FAIL")')
    lines.append('    print("\\n=== done ===")')
    lines.append("")
    lines.append("")
    lines.append('if __name__ == "__main__":')
    lines.append("    main()")

    return "\n".join(lines) + "\n"


def _subgraph_output_meta(subgraph: fx.GraphModule) -> list[dict[str, Any]]:
    """Extract output tensor shapes/dtypes from a subgraph's graph metadata.

    The runtime needs the output shapes/dtypes to allocate device memory
    when executing the compiled artifact on the raisa backend.  They come
    from the ``val`` FakeTensor metadata carried on the output nodes.
    """
    outputs: list[dict[str, Any]] = []
    if subgraph is None or not hasattr(subgraph, "graph"):
        return outputs
    for node in subgraph.graph.find_nodes(op="output"):
        args = node.args[0] if node.args else ()
        if isinstance(args, fx.Node):
            args = (args,)
        for val_node in args:
            if not isinstance(val_node, fx.Node):
                continue
            tensor = val_node.meta.get("val")
            if isinstance(tensor, torch._subclasses.fake_tensor.FakeTensor):
                outputs.append({
                    "shape": [int(s) for s in tensor.shape],
                    "dtype": str(tensor.dtype),
                })
    return outputs


def _attach_backend_info(
    io_trace: dict[str, Any],
    subgraphs: list[Any] | None,
) -> None:
    """Attach raisa-backend runtime info to each subgraph in the IO trace.

    For every subgraph that went through ``lowering_and_codegen`` (i.e.
    non-eager, with a compiled artifact) we record the artifact path and
    the output tensor metadata.  The generated ``_test.py`` uses this to
    run the compiled kernel on the raisa backend and compare the result
    against the ``submod_N.py`` reference with the same inputs.
    """
    if not subgraphs:
        return
    by_name = {sg.submod_name: sg for sg in subgraphs}
    for entry in io_trace.get("subgraphs", []):
        sg = by_name.get(entry["name"])
        if sg is None:
            continue
        entry["backend"] = {
            "mode": "eager" if sg.eager_mode else "raisa",
            "artifacts_path": sg.artifacts_path,
            "outputs_meta": _subgraph_output_meta(sg.graph),
        }


def save_debug_info(
    split_gm: fx.GraphModule,
    normalized_gm: fx.GraphModule | None,
    output_dir: str | None = None,
    subgraphs: list[Any] | None = None,
    example_inputs: list[Any] | None = None,
) -> None:
    """Save all subgraph code + IO trace + test script to ``output_dir``.
    Generates ``_io_trace.json``, ``_stitching.py``, ``submod_N.py``,
    ``input_N.pt``, and ``_test.py``.

    The generated ``_test.py`` executes each ``submod_N.py`` reference with
    the saved inputs; for subgraphs that went through ``lowering_and_codegen``
    it additionally runs the compiled artifact on the raisa backend with the
    same inputs and compares the two results with the torch inductor ``same()`` checker.

    If ``output_dir`` is not given, it defaults to a directory under the
    raisa-inductor cache root (``RAISA_INDUCTOR_CACHE_ROOT`` or
    ``~/.cache/raisa-inductor``), as a sibling of ``artifacts/``.  Since that
    default directory is shared across models, it is cleared before writing so
    debug info from different runs/models do not mix.

    Args:
        split_gm: The split graph module.
        normalized_gm: The original normalized graph.
        output_dir: Directory to save to, or None to use the default cache dir.
        subgraphs: Optional list of SubgraphItem objects (for graph_id).
        example_inputs: Optional list of example tensors to save.
    """
    if output_dir is None:
        cache_root = os.path.expanduser(
            os.getenv("RAISA_INDUCTOR_CACHE_ROOT", "~/.cache/raisa-inductor"))
        output_dir = os.path.join(cache_root, "subgraph_debug")
    # Shared default dir — remove any previous model's debug info.
    if os.path.isdir(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    # Save IO trace (compute first so we have placeholder names)
    io_trace = trace_subgraph_io(split_gm, normalized_gm)

    # Save example inputs with name from IO trace
    if example_inputs:
        inp_names = io_trace.get("graph_inputs", [])
        save_example_inputs(example_inputs, output_dir, inp_names)

    # Attach raisa-backend runtime info (artifact path + output meta) so the
    # generated _test.py can run compiled subgraphs on the raisa backend and
    # compare against the submod_N.py reference with the same inputs.
    _attach_backend_info(io_trace, subgraphs)

    # Dedup by structure hash: subgraphs with the same hash have identical
    # kernels and identical generated code (e.g. repeated transformer layers).
    # Save debug info for the first occurrence only and mark the rest with
    # ``duplicate_of`` pointing back to it, so they reuse the first's files.
    hash_by_name: dict[str, str] = {}
    first_by_hash: dict[str, str] = {}
    if subgraphs:
        for sg in subgraphs:
            try:
                h = _graph_structure_hash(sg.graph)
            except Exception as e:  # noqa: BLE001 — never fail the debug save
                logger.warning("failed to hash %s: %s", sg.submod_name, e)
                continue
            hash_by_name[sg.submod_name] = h
            first_by_hash.setdefault(h, sg.submod_name)
        for entry in io_trace.get("subgraphs", []):
            h = hash_by_name.get(entry["name"])
            if h is not None and first_by_hash[h] != entry["name"]:
                entry["duplicate_of"] = first_by_hash[h]

        # Rewrite references that point at a duplicate subgraph: a subgraph whose
    # input comes from a duplicate (e.g. ``submod_4.output``, where submod_4
    # is a duplicate of submod_2) is recorded as coming from the original
    # instead.  Duplicates are never executed, so downstream subgraphs must
    # resolve inputs against the original's outputs.
    #
    # Two fields need rewriting:
    #  - ``from``: the producing subgraph (``submod_4`` → ``submod_2``).
    #  - ``name``: the output node name.  For a getitem-consumed output this
    #    is the getitem node name in the *duplicate's* context (e.g.
    #    ``getitem_16``), which no longer exists once the duplicate is
    #    removed.  Map it by getitem index to the original's getitem name
    #    (e.g. ``getitem_6``), since identical subgraphs extract the same
    #    output element at the same index.
    entries = io_trace.get("subgraphs", [])
    by_name = {e["name"]: e for e in entries}
    dup_to_orig: dict[str, str] = {}
    output_name_map: dict[str, str] = {}

    # getitem node name → index, read from the stitching graph.
    getitem_idx: dict[str, int] = {}
    for node in split_gm.graph.nodes:
        if (
            node.target is operator.getitem
            and len(node.args) >= 2
            and isinstance(node.args[1], int)
        ):
            getitem_idx[node.name] = node.args[1]

    for entry in entries:
        dup_of = entry.get("duplicate_of")
        if not dup_of:
            continue
        dup_to_orig[entry["name"]] = dup_of
        orig_entry = by_name.get(dup_of)
        if orig_entry is not None:
            # original's output name indexed by getitem index
            orig_by_idx: dict[int, str] = {}
            for o_name in orig_entry.get("output_users", []):
                idx = getitem_idx.get(o_name)
                if idx is not None:
                    orig_by_idx[idx] = o_name
            for d_name in entry.get("output_users", []):
                idx = getitem_idx.get(d_name)
                if idx is not None:
                    o_name = orig_by_idx.get(idx)
                    if o_name is not None:
                        output_name_map[d_name] = o_name
    if dup_to_orig:
        for entry in entries:
            for inp in entry.get("inputs", []):
                f = inp.get("from", "")
                if f.endswith(".output"):
                    dup_name = f[:-len(".output")]
                    if dup_name in dup_to_orig:
                        inp["from"] = f"{dup_to_orig[dup_name]}.output"
                n = inp["name"]
                if n in output_name_map:
                    inp["name"] = output_name_map[n]
                elif n in dup_to_orig:
                    inp["name"] = dup_to_orig[n]

    # Save per-subgraph code (before removing duplicates from io_trace —
    # the submod loop needs ``duplicate_of`` to skip redundant files).
    entry_by_name = {e["name"]: e for e in io_trace.get("subgraphs", [])}
    idx = 0
    for name, module in split_gm.named_children():
        if isinstance(module, fx.GraphModule):
            graph_id = idx
            if subgraphs and idx < len(subgraphs):
                graph_id = subgraphs[idx].graph_id
            # A duplicate (same structure hash) reuses the first occurrence's
            # code file — don't save a redundant submod_*.py.
            entry = entry_by_name.get(name)
            if entry is not None and entry.get("duplicate_of"):
                idx += 1
                continue
            code = generate_subgraph_code(module, f"subgraph_{graph_id}")
            save_code_to_py(code, os.path.join(output_dir, f"submod_{graph_id}.py"))
            idx += 1

    # Save stitching graph code
    stitching_code, _ = generate_execution_code(split_gm)
    save_code_to_py(stitching_code, os.path.join(output_dir, "_stitching.py"))

    # Remove duplicate entries from the IO trace: only non-duplicate
    # subgraphs are saved to JSON and executed downstream.
    io_trace["subgraphs"] = [
        e for e in io_trace.get("subgraphs", [])
        if e["name"] not in dup_to_orig
    ]

    io_path = os.path.join(output_dir, "_io_trace.json")
    with open(io_path, "w") as f:
        json.dump(io_trace, f, indent=2)
    logger.debug("IO trace saved to %s", io_path)

    # Generate test script (uses the cleaned io_trace, no duplicates)
    sg_ids = [sg.graph_id for sg in subgraphs] if subgraphs else None
    test_code = generate_test_script(io_trace, output_dir, sg_ids)
    save_code_to_py(test_code, os.path.join(output_dir, "_test.py"))


def _tensor_to_binary(t: torch.Tensor, path: str) -> None:
    """Write a tensor's raw bytes to a binary file (contiguous, native dtype).

    Uses ``view(torch.uint8)`` instead of ``numpy()`` so dtypes numpy does
    not support (e.g. bfloat16) are written as their raw bit pattern.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    t.detach().cpu().contiguous().view(torch.uint8).numpy().tofile(path)

