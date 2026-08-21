# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import time
import traceback
import gc
import os
from typing import Union

from torch_mlir import fx
from torch_mlir.compiler_utils import OutputType, _mem_info

_FX_PROGRESS_ENABLED = os.getenv("TORCH_MLIR_FX_PROGRESS", "1") == "1"


def add_all_args(parser):
    """Add all 21 unified argparse arguments.

    Each export script calls this then overrides model-specific defaults
    via parser.set_defaults(...). Unused arguments are simply ignored.
    """
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Path to the model",
    )
    parser.add_argument(
        "--output-file",
        type=str,
        default="model.mlir",
        help="Output file for the exported model",
    )
    parser.add_argument(
        "--tp",
        type=int,
        default=1,
        help="Tensor parallel size",
    )
    parser.add_argument(
        "--max-ctx-len",
        type=int,
        default=4096,
        help="Maximum context length",
    )
    parser.add_argument(
        "--batch-num",
        type=int,
        default=1,
        help="Batch number",
    )
    parser.add_argument(
        "--num-blocks",
        type=int,
        default=32,
        help="Number of blocks for KV cache",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=256,
        help="Block size for KV cache",
    )
    parser.add_argument(
        "--load-weights",
        action="store_true",
        help="Load model weights (default: False, only create graph structure)",
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=0,
        help="Number of transformer layers to export",
    )
    parser.add_argument(
        "--index-topk",
        type=int,
        default=0,
        help="Number of indexer topk value (default: 0, without indexer)",
    )
    parser.add_argument(
        "--compile-in-memory",
        action="store_true",
        help="After lowering, hand the MLIR module straight to the tx8be "
        "backend compiler in this process (no .mlir/.bc roundtrip). "
        "Codegen artifacts go to the path encoded in --compile-options "
        "(default './codegen'). Requires torch_mlir built with the "
        "tx8be install dir.",
    )
    parser.add_argument(
        "--compile-options",
        type=str,
        default="",
        help="TX8_COMPILER_CONFIG-style options forwarded to the in-process "
        "compile, e.g. ' chip_num=8 codegen_path=./codegen '. "
        "Only used when --compile-in-memory is set. NOTE: if the value "
        "starts with '-' or '--', use '=' form: "
        "--compile-options='--codegen_path=test_minimax_m2.7--debug_mode=4--chip_num=4,8' (space form "
        "is auto-fixed up too, but '=' form is the canonical way).",
    )
    parser.add_argument(
        "--compile-fast-codegen",
        type=str,
        default="1",
        help="fast_codegen mode for the in-process compile: 0 = full incl. "
        "golden, 1 = skip golden (default), 2 = only golden. "
        "Supports comma-separated values, one per --compile-options group, "
        "e.g. '1,2,4'. Fewer values than groups pads with the last value; "
        "a single value applies to all groups.",
    )
    parser.add_argument(
        "--export-embed",
        action="store_true",
        help="Export Embedding module",
    )
    parser.add_argument(
        "--export-vit",
        action="store_true",
        help="Export ViT (vision transformer) module",
    )
    parser.add_argument(
        "--export-llm",
        action="store_true",
        help="Export LLM (language model) module",
    )
    parser.add_argument(
        "--max-batch-block-num",
        type=int,
        default=32,
        help="Maximum batch block number",
    )
    parser.add_argument(
        "--max-num-batched-tokens",
        type=int,
        default=512,
        help="Maximum number of batched tokens",
    )
    parser.add_argument(
        "--states-block-num",
        type=int,
        default=16,
        help="Number of state blocks",
    )
    parser.add_argument(
        "--max_position_embeddings",
        type=int,
        required=False,
        help="Maximum position embeddings for RoPE (default: use model config)",
    )
    parser.add_argument(
        "--target-layer",
        type=int,
        default=None,
        help="If set, export only this single layer (0-indexed) instead of the "
        "first --num-layers layers. Weights for this layer are still "
        "loaded correctly from the HF checkpoint when --load-weights is set.",
    )
    parser.add_argument(
        "--mtp",
        action="store_true",
        help="Export model with hidden states",
    )
    return parser


def export_bc_file(module, filename, large_element_limit: int = -1):
    """Serialize an MLIR module to a .bc or .mlir file."""
    t0 = time.time()
    try:
        if str(filename).endswith(".bc"):
            module.operation.write_bytecode(filename, desired_version=1)
        else:
            kwargs = {}
            if large_element_limit >= 0:
                kwargs["large_elements_limit"] = large_element_limit
            binary_data = module.operation.get_asm(binary=True, **kwargs)
            with open(filename, "wb") as f:
                f.write(binary_data)
    except OSError as e:
        print(f"export_bc_file failed: {e}, errno: {getattr(e, 'errno', -1)}")
        raise
    t1 = time.time()
    print(f"[EXPORT] write cost: {t1 - t0:.4f}s")


def export_in_subprocess(
    model_trace,
    tp,
    output_file,
    *,
    compile_in_memory: bool = False,
    compile_options: str = "",
    compile_fast_codegen: Union[int, str] = 1,
    tp_mesh: dict | None = None,
):
    """Export a traced program to MLIR and optionally compile in-process."""
    if tp_mesh is None:
        tp_mesh = {1: (1, 1), 2: (1, 2), 4: (2, 2), 8: (2, 4), 16: (2, 8), 32: (4, 8)}
    try:
        result = fx.export_and_import(
            model_trace,
            output_type=OutputType.TX8BE,
            enable_ir_printing=False,
            verbose=False,
            tensor_parallel=tp,
            chip_mesh=tp_mesh[tp],
            compile_in_memory=compile_in_memory,
            compile_options=compile_options,
            compile_fast_codegen=compile_fast_codegen,
            output_file=output_file,
        )
        if compile_in_memory:
            # export_and_import has already compiled the module in-process
            # (C++ internal bytecode round-trip, no Python copy) and freed
            # the ExportedProgram. result is the return code (int).
            del model_trace
            gc.collect()
            print(
                f"[EXPORT] in-process compile rc={result}"
                f"; skipping bc write{_mem_info()}"
            )
        else:
            export_bc_file(result, output_file)
        print("=" * 20 + "exported_success" + "=" * 20)
    except Exception as e:
        print("=" * 20 + "exported_fail" + "=" * 20)
        print(f"Error: {e}")
        traceback.print_exc()
        raise
