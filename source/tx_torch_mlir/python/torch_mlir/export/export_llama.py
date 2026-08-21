# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import argparse
import torch
from transformers import AutoConfig

from torch_mlir.model.llama_model import LlamaGraph
from torch_mlir.common.utils import get_model_dtype
from export_common import add_all_args, export_in_subprocess

if __name__ == "__main__":
    import time

    print(f"export start at: {time.ctime()}")

    parser = argparse.ArgumentParser(description="Export Llama3 model")
    add_all_args(parser)
    parser.set_defaults(output_file="llama.mlir", tp=8, num_blocks=64, block_size=512)
    args = parser.parse_args()
    print(args)

    model_path = args.model_path

    config = AutoConfig.from_pretrained(model_path)
    if args.max_position_embeddings is not None:
        config.max_position_embeddings = args.max_position_embeddings
    model_dtype = get_model_dtype(config)

    head_dim = getattr(
        config, "head_dim", config.hidden_size // config.num_attention_heads
    )

    hf_quant_config = getattr(config, "quantization_config", {})
    if not hf_quant_config or hf_quant_config.get("quant_method") != "txquant":
        config.pretraining_tp = args.tp

    tp_size = getattr(config, "pretraining_tp", args.tp)
    num_kv_heads = max(1, config.num_key_value_heads // tp_size)

    max_ctx_len = args.max_ctx_len
    num_blocks = args.num_blocks
    block_size = args.block_size
    max_batch_block_num = args.num_blocks
    batch_num = args.batch_num

    in1 = torch.ones([1, max_ctx_len], dtype=torch.int64)  # input_ids
    in2 = torch.ones([max_ctx_len, 1], dtype=torch.int64)  # positions
    in3 = torch.ones(
        [batch_num, max_batch_block_num], dtype=torch.int64
    )  # block_tables
    in4 = torch.ones([batch_num, 1], dtype=torch.int64)  # seq_lens
    in5 = torch.ones([batch_num, 1], dtype=torch.int64)  # q_lens
    in6 = torch.ones([1, max_ctx_len], dtype=torch.int64)  # cache_loc

    in7 = [  # paged k cache:[num_blocks, kv_head_num, block_size, head_dim]
        [
            torch.zeros(
                num_blocks + 1, num_kv_heads, block_size, head_dim, dtype=torch.bfloat16
            )
            for layer_id in range(config.num_hidden_layers)
        ]
        for start_head in range(tp_size)
    ]

    in8 = [  # paged v cache:[num_blocks, kv_head_num, block_size, head_dim]
        [
            torch.zeros(
                num_blocks + 1, num_kv_heads, block_size, head_dim, dtype=torch.bfloat16
            )
            for layer_id in range(config.num_hidden_layers)
        ]
        for start_head in range(tp_size)
    ]
    in9 = torch.ones([batch_num], dtype=torch.int64)  # last_index

    model = LlamaGraph(config, model_path).to(model_dtype)
    compile_options = args.compile_options or ""
    if args.compile_in_memory:
        if compile_options:
            compile_options = " " + compile_options.strip() + " "
        print(
            f"[EXPORT] mode = in-memory compile, fast_codegen={args.compile_fast_codegen}, options='{compile_options}'"
        )
    else:
        print(f"[EXPORT] mode = write bc to {args.output_file}")

    prog = torch.export.export(
        model, args=(in1, in2, in3, in4, in5, in6, in7, in8, in9), strict=False
    )
    export_in_subprocess(
        prog,
        tp_size,
        args.output_file,
        compile_in_memory=args.compile_in_memory,
        compile_options=compile_options,
        compile_fast_codegen=args.compile_fast_codegen,
    )
    del model
    import gc

    gc.collect()
    print(f"export finish at: {time.ctime()}")
