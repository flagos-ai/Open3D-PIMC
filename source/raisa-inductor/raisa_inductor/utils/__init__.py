"""Module-level helpers shared across graph_manager and passes."""

from ._op_helpers import _target_name_static, _get_arg
from ._graph_hash import _graph_structure_hash
from ._py_codegen import (
    _node_ref,
    _emit_call_args,
    _emit_getitem,
    _emit_output,
    _emit_call_function,
    _emit_node,
    generate_execution_code,
    generate_subgraph_code,
    compile_execution_fn,
    save_code_to_py,
)
from ._debug import (
    trace_subgraph_io,
    save_example_inputs,
    _dtype_tolerance,
    generate_test_script,
    _subgraph_output_meta,
    _attach_backend_info,
    save_debug_info,
    _tensor_to_binary,
)
