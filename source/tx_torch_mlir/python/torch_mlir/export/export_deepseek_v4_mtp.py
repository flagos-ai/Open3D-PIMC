# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import torch

from torch_mlir import fx
from torch_mlir.common.utils import WeightLoader, get_model_dtype
from export_common import add_all_args
from torch_mlir.compiler_utils import OutputType
from torch_mlir.model.deepseek_v4_model import DeepseekV4MTPGraph, _build_model_config
from torch_mlir.model.tx8_quant import TXQuantConfig

def load_config(model_path: str):
    with open(os.path.join(model_path, "config.json")) as f:
        config_dict = json.load(f)
    return SimpleNamespace(**config_dict)


def export_bc_file(module, filename):
    t0 = time.time()
    if str(filename).endswith(".bc"):
        module.operation.write_bytecode(filename, desired_version=1)
    else:
        binary_data = module.operation.get_asm(binary=True)
        with open(filename, "wb") as f:
            f.write(binary_data)
    t1 = time.time()
    print(f"[EXPORT] write cost  : {t1 - t0:.4f}s")


def export_in_subprocess(
    model_trace,
    tp,
    output_file,
    *,
    compile_in_memory: bool = False,
    compile_options: str = "",
    compile_fast_codegen: int = 1,
):
    tp_mesh = {1: (1, 1), 2: (1, 2), 4: (2, 2), 8: (2, 4), 16: (2, 8), 32: (4, 8)}
    try:
        result = fx.export_and_import(
            model_trace,
            output_type=OutputType.TX8BE,
            # output_type=OutputType.TORCH,
            enable_ir_printing=False,
            verbose=False,
            tensor_parallel=tp,
            chip_mesh=tp_mesh[tp],
            compile_in_memory=compile_in_memory,
            compile_options=compile_options,
            compile_fast_codegen=compile_fast_codegen,
        )
        if compile_in_memory:
            print(f"[EXPORT] in-process compile rc={result}; skipping bc write")
        else:
            export_bc_file(result, output_file)
        print("=" * 20 + "exported_success" + "=" * 20)
    except Exception as e:
        print("=" * 20 + "exported_fail" + "=" * 20)
        print(f"Error: {e}")
        import traceback

        traceback.print_exc()

def export_mtp_model(args):
    start_time = time.time()
    model_path = args.model_path
    config = load_config(model_path)
    if args.max_position_embeddings is not None:
        config.max_position_embeddings = args.max_position_embeddings
    model_dtype = get_model_dtype(config)
    tp_size = max(1, int(args.tp))
    max_ctx_len = args.max_ctx_len
    num_blocks = args.num_blocks
    block_size = args.block_size
    max_batch_block_num = num_blocks
    batch_num = args.batch_num
    quant_config = None
    if getattr(config, "quantization_config", None) is not None:
        hf_quant_config = config.quantization_config
        if isinstance(hf_quant_config, dict) and hf_quant_config.get("quant_method") == "txquant":
            quant_config = TXQuantConfig.from_config(hf_quant_config)
    model_args = _build_model_config(
            config, args.num_layers, max_ctx_len, batch_num, args.load_weights, tp_size,
            quant_config=quant_config)

    print("Loading model...")
    torch.set_default_dtype(model_dtype)
    model = DeepseekV4MTPGraph(model_args)
    if args.load_weights:
        weight_loader = WeightLoader(config, model_path, 0, model_args.n_layers)
        loaded = model.load_weights(weight_loader.get_weights_iterator())
        expected = set(dict(model.named_parameters(remove_duplicate=False)).keys())
        missing = sorted(expected - loaded)
        print(f"[WEIGHT] mtp loaded {len(loaded)} / {len(expected)} params")
        for name in missing[:20]:
            print(f"  - mtp missing: {name}")
        if len(missing) > 20:
            print(f"  ... and {len(missing) - 20} more mtp missing")
    in0 = torch.zeros((1,max_ctx_len, config.hc_mult, config.hidden_size), dtype=torch.bfloat16)
    in1 = torch.ones([1, max_ctx_len], dtype=torch.int64)
    in2 = torch.ones([max_ctx_len, 1], dtype=torch.int64)
    in3 = torch.ones([batch_num, max_batch_block_num], dtype=torch.int32)
    in4 = torch.ones([batch_num, 1], dtype=torch.int32)
    in5 = torch.ones([batch_num, 1], dtype=torch.int32)
    in6 = torch.ones([1, max_ctx_len], dtype=torch.int64)
    in7 = torch.zeros((num_blocks + 1, block_size, config.head_dim), dtype=torch.bfloat16)
    in8 = torch.ones([batch_num], dtype=torch.int64)
    print(f"[{time.ctime()}] Start torch.export.export...")
    export_start_time = time.time()
    prog = torch.export.export(
        model,
        args=(in0, in1, in2, in3, in4, in5, in6, in7, in8),
        strict=False,
    )
    export_end_time = time.time()
    print(f"[{time.ctime()}] Finish torch.export.export.")
    print(
        f"[EXPORT] torch.export.export cost: {export_end_time - export_start_time:.4f} seconds"
    )
    print("Converting to MLIR...")
    compile_options = args.compile_options or ""
    if args.compile_in_memory:
        if compile_options:
            compile_options = " " + compile_options.strip() + " "
        print(
            f"[EXPORT] mode = in-memory compile, "
            f"fast_codegen={args.compile_fast_codegen}, "
            f"options='{compile_options}'"
        )
    else:
        print(f"[EXPORT] mode = write bc or mlir to {args.output_file}")

    export_in_subprocess(
        prog,
        tp_size,
        args.output_file,
        compile_in_memory=args.compile_in_memory,
        compile_options=compile_options,
        compile_fast_codegen=args.compile_fast_codegen,
    )

    end_time = time.time()
    print(f"[EXPORT] finish at: {time.ctime(end_time)}")
    print(f"[EXPORT] total cost: {end_time - start_time:.4f} seconds")

if __name__ == "__main__":
    start_time = time.time()
    print(f"[EXPORT] start at: {time.ctime(start_time)}")
    def _coalesce_flag(argv, flag):
        out, i = [], 0
        while i < len(argv):
            if argv[i] == flag and i + 1 < len(argv):
                out.append(f"{flag}={argv[i + 1]}")
                i += 2
            else:
                out.append(argv[i])
                i += 1
        return out

    for _flag in ("--compile-options",):
        sys.argv = _coalesce_flag(sys.argv, _flag)

    parser = argparse.ArgumentParser(description="Export DeepSeek V4 model")
    add_all_args(parser)
    parser.set_defaults(output_file="deepseek_v4.mlir", num_blocks = 256, block_size=64, num_layers=4)
    args = parser.parse_args()
    export_mtp_model(args)