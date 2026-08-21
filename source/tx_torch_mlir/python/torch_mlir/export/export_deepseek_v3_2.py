# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import argparse
import time
import torch
from transformers import AutoConfig

from torch_mlir.model.glm5_model import GLM5Graph
from export_common import add_all_args, export_in_subprocess
from torch_mlir.compiler_utils import _mem_info

if __name__ == "__main__":
    start_time = time.time()
    print(f"[EXPORT] start at: {time.ctime(start_time)}")
    parser = argparse.ArgumentParser(
        description="Export DeepSeek-V3.2 model (reuse GLM5Model)"
    )
    add_all_args(parser)
    parser.set_defaults(output_file="deepseek_v3_2.mlir", block_size=512, num_layers=61)
    args = parser.parse_args()

    model_path = args.model_path

    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    if args.max_position_embeddings is not None:
        config.max_position_embeddings = args.max_position_embeddings
    model_dtype = getattr(config, "dtype", torch.bfloat16)
    config.index_topk = args.index_topk if args.index_topk > 0 else 0

    # DeepSeek-V3.2 uses different head dimensions for different parts
    qk_rope_head_dim = getattr(config, "qk_rope_head_dim", 64)
    v_head_dim = getattr(config, "v_head_dim", 128)
    kv_lora_rank = getattr(config, "kv_lora_rank", 512)

    tp_size = getattr(config, "pretraining_tp", 1)

    max_ctx_len = args.max_ctx_len
    num_blocks = args.num_blocks
    block_size = args.block_size
    max_batch_block_num = args.num_blocks
    batch_num = args.batch_num
    index_topk = config.index_topk

    # Input tensors
    in1 = torch.ones([1, max_ctx_len], dtype=torch.int64)  # input_ids
    in2 = torch.ones([max_ctx_len, 1], dtype=torch.int64)  # positions
    in3 = torch.ones(
        [batch_num, max_batch_block_num], dtype=torch.int64
    )  # block_tables
    in4 = torch.ones([batch_num, 1], dtype=torch.int64)  # seq_lens
    in5 = torch.ones([batch_num, 1], dtype=torch.int64)  # q_lens
    in6 = torch.ones([1, max_ctx_len], dtype=torch.int64)  # cache_loc

    # For DeepSeek-V3.2 Non-Naive MLA:
    # K cache stores: position encoding (qk_rope_head_dim dimension)
    # V cache stores: compressed kv (kv_lora_rank dimension)
    # This is different from naive implementation which stores full K and V

    # Use num_layers argument for cache allocation
    num_layers_to_export = args.num_layers

    # paged k cache: [num_blocks, block_size, qk_rope_head_dim]
    # Stores position encoding (RoPE) (no head dimension needed for MLA)
    in7 = [
        [
            torch.zeros(
                num_blocks + 1,
                block_size,
                qk_rope_head_dim,  # Position encoding dimension
                dtype=torch.bfloat16,
            )
            for layer_id in range(num_layers_to_export)
        ]
    ]

    # paged v cache: [num_blocks, block_size, kv_lora_rank]
    # Stores compressed KV representations (no head dimension needed for MLA)
    in8 = [
        [
            torch.zeros(
                num_blocks + 1,
                block_size,
                kv_lora_rank,  # Compressed KV dimension
                dtype=torch.bfloat16,
            )
            for layer_id in range(num_layers_to_export)
        ]
    ]

    in9 = torch.ones([batch_num], dtype=torch.int64)  # last_index
    if index_topk:
        index_head_dim = getattr(config, "index_head_dim", 128)
        in10 = [
            [
                torch.zeros(
                    num_blocks + 1,
                    block_size,
                    index_head_dim,  # Compressed KV dimension
                    dtype=torch.bfloat16,
                )
                for layer_id in range(num_layers_to_export)
            ]
        ]

    print("=" * 50)
    print("DeepSeek-V3.2 Model Configuration:")
    print(f"  Model path: {model_path}")
    print(f"  Hidden size: {config.hidden_size}")
    print(f"  Num layers: {config.num_hidden_layers}")
    print(f"  Num attention heads: {config.num_attention_heads}")
    print(f"  Num key-value heads: {config.num_key_value_heads}")

    qk_nope_head_dim = getattr(config, "qk_nope_head_dim", 128)
    print(f"  QK nope head dim: {qk_nope_head_dim}")
    print(f"  QK rope head dim: {qk_rope_head_dim}")
    print(f"  QK head dim (total): {qk_nope_head_dim + qk_rope_head_dim}")
    print(f"  V head dim: {v_head_dim}")
    print(f"  KV LoRA rank: {kv_lora_rank}")

    print(f"\n  Non-Naive MLA Cache Configuration:")
    print(
        f"  K cache shape: [{num_blocks+1}, {block_size}, {qk_rope_head_dim}] (position encoding, 3D)"
    )
    print(
        f"  V cache shape: [{num_blocks+1}, {block_size}, {kv_lora_rank}] (compressed KV, 3D)"
    )
    print(
        f"  Memory savings: ~{((qk_nope_head_dim + qk_rope_head_dim + v_head_dim) * config.num_attention_heads) / (kv_lora_rank + qk_rope_head_dim):.1f}x vs naive"
    )

    print(f"\n  Tensor parallel size: {tp_size}")
    print(f"  Max context length: {max_ctx_len}")
    print(f"  Batch size: {batch_num}")
    print(f"  Model dtype: {model_dtype}")
    print(f"  First k dense replace: {config.first_k_dense_replace}")
    print(f"  Num routed experts: {config.n_routed_experts}")
    print(f"  Num shared experts: {config.n_shared_experts}")
    print(f"  Num experts per token: {config.num_experts_per_tok}")
    print(f"\n  Load weights: {args.load_weights}")
    print(
        f"  Export layers: {args.num_layers} (out of {config.num_hidden_layers} total)"
    )
    if index_topk:
        print(f"  Index head dim: {index_head_dim}")
        print(f"  Index topk number: {index_topk}")
    print("=" * 50)

    print("Loading model...")
    torch.set_default_dtype(model_dtype)
    model = GLM5Graph(
        config, model_path, load_weights=args.load_weights, num_layers=args.num_layers
    ).to(model_dtype)
    if args.load_weights:
        print("Model loaded successfully with weights!")
    else:
        print("Model structure created successfully (weights not loaded)!")

    print("Exporting model...")

    # Print all input shapes
    print("=" * 50)
    print("Input shapes:")
    print(f"  in1 (input_ids):   {in1.shape}")
    print(f"  in2 (positions):   {in2.shape}")
    print(f"  in3 (block_tables): {in3.shape}")
    print(f"  in4 (seq_lens):    {in4.shape}")
    print(f"  in5 (q_lens):      {in5.shape}")
    print(f"  in6 (cache_loc):   {in6.shape}")
    print(f"  in7 (k_cache):     List[{len(in7)}][{len(in7[0])}] x {in7[0][0].shape}")
    print(f"  in8 (v_cache):     List[{len(in8)}][{len(in8[0])}] x {in8[0][0].shape}")
    print(f"  in9 (last_index):  {in9.shape}")
    if index_topk:
        print(
            f"  in10 (k2_cache):     List[{len(in10)}][{len(in10[0])}] x {in10[0][0].shape}"
        )
    print("=" * 50)

    print(f"[{time.ctime()}] Start torch.export.export...")
    export_start_time = time.time()

    prog = torch.export.export(
        model,
        args=(
            in1,
            in2,
            in3,
            in4,
            in5,
            in6,
            in7,
            in8,
            in9,
            in10 if index_topk else None,
        ),
        strict=False,
    )
    export_end_time = time.time()
    print(
        f"[EXPORT] torch.export.export cost: {export_end_time - export_start_time:.4f} seconds{_mem_info()}"
    )

    node_count = len(prog.graph_module.graph.nodes)
    print(f"[EXPORT] FX Graph Node Count: {node_count}")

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

    node_count = len(prog.graph_module.graph.nodes)
    print(f"[EXPORT] FX Graph Node Count: {node_count}")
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
