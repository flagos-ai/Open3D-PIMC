# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import argparse
import time
import torch
from transformers import AutoConfig

from torch_mlir.model.qwen3_model import Qwen3Graph
from export_common import add_all_args, export_in_subprocess

if __name__ == "__main__":
    start_time = time.time()
    print(f"[EXPORT] start at: {time.ctime(start_time)}")

    parser = argparse.ArgumentParser(description="Export Qwen3 model")
    add_all_args(parser)
    parser.add_argument(
        "--is-embedding",
        action="store_true",
        help="Export embedding model (no lm_head, output hidden states)",
    )
    parser.add_argument(
        "--is-reranker",
        action="store_true",
        help="Export reranker model (lm_head on last-token hidden state, returns full vocab logits)",
    )
    args = parser.parse_args()

    model_path = args.model_path

    config = AutoConfig.from_pretrained(model_path)
    if args.max_position_embeddings is not None:
        config.max_position_embeddings = args.max_position_embeddings

    layer_num = config.num_hidden_layers if args.num_layers == 0 else args.num_layers
    config.num_hidden_layers = layer_num

    head_dim = getattr(
        config, "head_dim", config.hidden_size // config.num_attention_heads
    )

    tp_size = args.tp
    num_kv_heads = max(1, config.num_key_value_heads // tp_size)
    max_ctx_len = args.max_ctx_len
    num_blocks = args.num_blocks
    block_size = args.block_size
    max_batch_block_num = args.max_batch_block_num
    batch_num = args.batch_num

    # ---- Print detailed config ----
    print("=" * 50)
    print("Qwen3 Model Configuration:")
    print(f"  Model path: {model_path}")
    print(f"  Hidden size: {config.hidden_size}")
    print(
        f"  Num layers (export): {config.num_hidden_layers} (out of {config.num_hidden_layers})"
    )
    print(f"  Num attention heads: {config.num_attention_heads}")
    print(f"  Num key-value heads: {config.num_key_value_heads}")
    print(f"  Head dim: {head_dim}")
    print(f"  Vocab size: {config.vocab_size}")
    print(f"  Max position embeddings: {config.max_position_embeddings}")
    print()
    print("  Export Configuration:")
    print(f"  Tensor parallel size: {tp_size}")
    print(f"  Max context length: {max_ctx_len}")
    print(f"  Batch size: {batch_num}")
    print(f"  Num blocks: {num_blocks}")
    print(f"  Block size: {block_size}")
    print(f"  Max batch block num: {max_batch_block_num}")
    print(
        f"  Mode: {'embedding' if args.is_embedding else 'reranker' if args.is_reranker else 'causal LM'}"
    )
    print(f"  Load weights: {args.load_weights}")
    print("=" * 50)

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

    print("Input shapes:")
    print(f"  in1 (input_ids):    {in1.shape}")
    print(f"  in2 (positions):    {in2.shape}")
    print(f"  in3 (block_tables): {in3.shape}")
    print(f"  in4 (seq_lens):     {in4.shape}")
    print(f"  in5 (q_lens):       {in5.shape}")
    print(f"  in6 (cache_loc):    {in6.shape}")
    print(
        f"  in7 (k_buffer):     List[{len(in7)}][{len(in7[0])}]  [{num_blocks + 1}, {num_kv_heads}, {block_size}, {head_dim}] each"
    )
    print(
        f"  in8 (v_buffer):     List[{len(in8)}][{len(in8[0])}]  [{num_blocks + 1}, {num_kv_heads}, {block_size}, {head_dim}] each"
    )
    print(f"  in9 (last_index):   {in9.shape}")
    print("=" * 50)

    model = Qwen3Graph(
        config,
        model_path,
        tp_size=tp_size,
        is_embedding=args.is_embedding,
        is_reranker=args.is_reranker,
    )
    if args.load_weights:
        print("Model loaded successfully with weights!")
    else:
        print("Model structure created successfully (weights not loaded)!")

    compile_options = args.compile_options or ""
    if args.compile_in_memory:
        if compile_options:
            compile_options = " " + compile_options.strip() + " "
        print(
            f"[EXPORT] mode = in-memory compile, fast_codegen={args.compile_fast_codegen}, options='{compile_options}'"
        )
    else:
        print(f"[EXPORT] mode = write bc or mlir to {args.output_file}")

    print(f"[{time.ctime()}] Start torch.export.export...")
    prog = torch.export.export(
        model, args=(in1, in2, in3, in4, in5, in6, in7, in8, in9), strict=False
    )
    print(f"[{time.ctime()}] Finish torch.export.export.")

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
