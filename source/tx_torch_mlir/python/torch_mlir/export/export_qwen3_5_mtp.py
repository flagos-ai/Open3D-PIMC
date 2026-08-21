# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import argparse
import time

import torch
from export_common import add_all_args, export_in_subprocess
from torch_mlir.common.utils import get_model_dtype
from torch_mlir.model.qwen3_5_mtp_model import Qwen3_5MTPGraph
from transformers import AutoConfig


def export_mtp_graph(
    model_path,
    config,
    args,
    *,
    compile_in_memory=False,
    compile_options="",
    compile_fast_codegen=1,
):
    text_config = config.get_text_config()
    model_dtype = get_model_dtype(text_config)
    if args.num_layers > 0:
        text_config.num_hidden_layers = args.num_layers

    hf_quant_config = getattr(config, "quantization_config", {})
    if hf_quant_config and (
        hf_quant_config.get("quant_method") == "txquant"
        or hf_quant_config.get("quant_method") == "fp8"
    ):
        config.text_config.quantization_config = config.quantization_config

    text_config.pretraining_tp = args.tp
    tp_size = args.tp
    num_kv_heads = max(1, text_config.num_key_value_heads // tp_size)
    hidden_size = text_config.hidden_size
    num_attention_heads = text_config.num_attention_heads
    head_dim = getattr(text_config, "head_dim", hidden_size // num_attention_heads)

    num_blocks = args.num_blocks
    block_size = args.block_size
    max_batch_block_num = args.max_batch_block_num
    batch_num = args.batch_num
    max_num_batched_tokens = args.max_num_batched_tokens
    num_pred_tokens = args.num_pred_tokens

    print(f"[MTP EXPORT] tp_size={tp_size}, hidden_size={hidden_size}")

    model = Qwen3_5MTPGraph(
        text_config,
        model_path,
        prefix="",
        tp_size=tp_size,
        num_pred_tokens=num_pred_tokens,
    ).to(model_dtype)

    in0 = torch.ones([1, batch_num], dtype=torch.int64)  # input_ids
    in1 = torch.ones([3, batch_num], dtype=torch.int64)  # position_ids
    in2 = torch.ones(
        [1, batch_num, hidden_size], dtype=model_dtype
    )  # last_hidden_states
    in3 = torch.ones(
        [batch_num, max_batch_block_num], dtype=torch.int64
    )  # block_tables
    in4 = torch.ones([batch_num, 1], dtype=torch.int64)  # seq_lens
    in5 = torch.ones([batch_num, 1], dtype=torch.int64)  # q_lens
    in6 = torch.ones([1, batch_num], dtype=torch.int64)  # cache_loc
    in7 = [
        torch.zeros(
            num_blocks + 1, num_kv_heads, block_size, head_dim, dtype=model_dtype
        )
        for _ in range(tp_size)
    ]  # k_buffer
    in8 = [
        torch.zeros(
            num_blocks + 1, num_kv_heads, block_size, head_dim, dtype=model_dtype
        )
        for _ in range(tp_size)
    ]  # v_buffer
    in9 = torch.zeros([batch_num], dtype=torch.int64)  # last_index

    print(f"[{time.ctime()}] Start torch.export.export for MTP...")
    t0 = time.time()
    prog = torch.export.export(
        model,
        args=(in0, in1, in2, in3, in4, in5, in6, in7, in8, in9),
        strict=False,
    )
    print(f"[{time.ctime()}] Export done in {time.time() - t0:.4f}s")

    del model
    import gc

    gc.collect()

    export_in_subprocess(
        prog,
        tp_size,
        args.output_file,
        compile_in_memory=compile_in_memory,
        compile_options=compile_options,
        compile_fast_codegen=compile_fast_codegen,
    )
    print(f"[MTP EXPORT] finished at {time.ctime()}")


if __name__ == "__main__":
    print(f"[MTP EXPORT] started at {time.ctime()}")
    parser = argparse.ArgumentParser(description="Export Qwen3.5 MTP model")
    parser.add_argument(
        "--num-pred-tokens", type=int, default=1, help="Number of speculative tokens"
    )
    add_all_args(parser)
    parser.set_defaults(
        output_file="qwen3_5_mtp.mlir",
        block_size=256,
        num_layers=0,
        max_num_batched_tokens=1,
        batch_num=1,
    )
    args = parser.parse_args()

    config = AutoConfig.from_pretrained(args.model_path)
    if args.max_position_embeddings is not None:
        config.max_position_embeddings = args.max_position_embeddings

    compile_options = args.compile_options or ""
    if args.compile_in_memory:
        print(
            f"[EXPORT] in-memory compile, fast_codegen={args.compile_fast_codegen}, options='{compile_options}'"
        )
    else:
        print(f"[EXPORT] writing to {args.output_file}")

    export_mtp_graph(
        args.model_path,
        config,
        args,
        compile_in_memory=args.compile_in_memory,
        compile_options=compile_options,
        compile_fast_codegen=args.compile_fast_codegen,
    )
