# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import argparse
import time
import torch
from transformers import AutoConfig

from torch_mlir.model.bailing_moe_v2_model import BailingMoeV2Graph
from torch_mlir.common.utils import get_model_dtype
from export_common import add_all_args, export_in_subprocess
from torch_mlir.compiler_utils import _mem_info

if __name__ == "__main__":
    start_time = time.time()
    print(f"[EXPORT] start at: {time.ctime(start_time)}")
    parser = argparse.ArgumentParser(description="Export Bailing Moe V2 model")
    add_all_args(parser)
    parser.set_defaults(
        output_file="bailing_moe_v2.mlir", block_size=512, num_layers=None
    )
    args = parser.parse_args()

    model_path = args.model_path

    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    if args.max_position_embeddings is not None:
        config.max_position_embeddings = args.max_position_embeddings
    model_dtype = get_model_dtype(config)

    original_num_layers = config.num_hidden_layers
    if args.num_layers is not None:
        config.num_hidden_layers = min(args.num_layers, config.num_hidden_layers)

    head_dim = getattr(
        config, "head_dim", config.hidden_size // config.num_attention_heads
    )

    tp_size = getattr(config, "pretraining_tp", args.tp)
    if config.num_key_value_heads >= tp_size:
        num_kv_heads = config.num_key_value_heads // tp_size
    else:
        num_kv_heads = 1

    max_ctx_len = args.max_ctx_len
    num_blocks = args.num_blocks
    block_size = args.block_size
    max_batch_block_num = args.num_blocks
    batch_num = args.batch_num
    num_layers_to_export = config.num_hidden_layers

    # Input tensors
    in1 = torch.ones([1, max_ctx_len], dtype=torch.int64)  # input_ids
    in2 = torch.ones([max_ctx_len, 1], dtype=torch.int64)  # positions
    in3 = torch.ones(
        [batch_num, max_batch_block_num], dtype=torch.int64
    )  # block_tables
    in4 = torch.ones([batch_num, 1], dtype=torch.int64)  # seq_lens
    in5 = torch.ones([batch_num, 1], dtype=torch.int64)  # q_lens
    in6 = torch.ones([1, max_ctx_len], dtype=torch.int64)  # cache_loc

    # paged k cache:[num_blocks, kv_head_num, block_size, head_dim]
    in7 = [
        [
            torch.zeros(
                num_blocks + 1,
                num_kv_heads,
                block_size,
                head_dim,
                dtype=torch.bfloat16,
            )
            for _ in range(tp_size)
        ]
        for _ in range(num_layers_to_export)
    ]

    # paged v cache:[num_blocks, kv_head_num, block_size, head_dim]
    in8 = [
        [
            torch.zeros(
                num_blocks + 1,
                num_kv_heads,
                block_size,
                head_dim,
                dtype=torch.bfloat16,
            )
            for _ in range(tp_size)
        ]
        for _ in range(num_layers_to_export)
    ]

    in9 = torch.ones([batch_num], dtype=torch.int64)  # last_index

    print("Loading model...")
    torch.set_default_dtype(model_dtype)
    model = BailingMoeV2Graph(
        config=config,
        model_path=model_path,
        load_weights=args.load_weights,
        num_layers=config.num_hidden_layers,
        tp_size=tp_size,
    )
    if args.load_weights:
        print("Model loaded successfully with weights!")
    else:
        print("Model structure created successfully (weights not loaded)!")

    print("=" * 50)
    print("BailingMoE V2 Model Configuration:")
    print(f"  Model path: {model_path}")
    print(f"  Hidden size: {config.hidden_size}")
    print(f"  Num layers: {config.num_hidden_layers}")
    print(f"  Num attention heads: {config.num_attention_heads}")
    print(f"  Num key-value heads: {config.num_key_value_heads}")
    print(f"  Head dim: {head_dim}")
    print(f"  Num experts: {config.num_experts}")
    print(f"  Num experts per token: {config.num_experts_per_tok}")
    print(f"  Num shared experts: {config.num_shared_experts}")
    print(f"  Use qk norm: {getattr(config, 'use_qk_norm', False)}")
    print(f"  Tensor parallel size: {tp_size}")
    print(f"  Max context length: {max_ctx_len}")
    print(f"  Batch size: {batch_num}")
    print(f"  Model dtype: {model_dtype}")
    print(f"  Load weights: {args.load_weights}")
    print(
        f"  Export layers: {config.num_hidden_layers} (out of {original_num_layers} total)"
    )
    print("=" * 50)

    print("Exporting model...")

    # Print all input shapes
    print("=" * 50)
    print("Input shapes:")
    print(f"  in1 (input_ids):   {in1.shape}")
    print(f"  in2 (position_ids):   {in2.shape}")
    print(f"  in3 (block_tables): {in3.shape}")
    print(f"  in4 (seq_lens):    {in4.shape}")
    print(f"  in5 (q_lens):      {in5.shape}")
    print(f"  in6 (cache_loc):   {in6.shape}")
    print(f"  in7 (k_buffer):     List[{len(in7)}][{len(in7[0])}] x {in7[0][0].shape}")
    print(f"  in8 (v_buffer):     List[{len(in8)}][{len(in8[0])}] x {in8[0][0].shape}")
    print(f"  in9 (last_index):  {in9.shape}")
    print("=" * 50)

    print(f"[{time.ctime()}] Start torch.export.export...")
    export_start_time = time.time()

    prog = torch.export.export(
        model, args=(in1, in2, in3, in4, in5, in6, in7, in8, in9), strict=False
    )
    export_end_time = time.time()
    print(f"[{time.ctime()}] Finish torch.export.export.")
    print(
        f"[EXPORT] torch.export.export cost: {export_end_time - export_start_time:.4f} seconds{_mem_info()}"
    )

    print("Converting to MLIR...")

    compile_options = args.compile_options or ""
    if args.compile_in_memory:
        if compile_options:
            compile_options = " " + compile_options.strip() + " "
        print(
            f"[EXPORT] mode = in-memory compile, fast_codegen={args.compile_fast_codegen}, options='{compile_options}'"
        )
    else:
        print(f"[EXPORT] mode = write bc to {args.output_file}")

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
    end_time = time.time()
    print(f"[EXPORT] finish at: {time.ctime(end_time)}")
    print(f"[EXPORT] total cost: {end_time - start_time:.4f} seconds")
