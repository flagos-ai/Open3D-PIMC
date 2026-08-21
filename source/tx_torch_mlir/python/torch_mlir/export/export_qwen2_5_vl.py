# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import argparse
import torch
from transformers import AutoConfig

from torch_mlir.model.qwen2_5_vl_model import (
    Qwen2_5_TextModel_Graph,
    Qwen2_5_Embedding_Graph,
    Qwen2_5_ViT_Graph,
)
from torch_mlir.common.utils import get_model_dtype
from export_common import add_all_args, export_in_subprocess


def export_embed_mlir(
    config,
    model_path,
    file_name,
    *,
    compile_in_memory=False,
    compile_options="",
    compile_fast_codegen=1,
):
    model_dtype = get_model_dtype(config)
    in1 = torch.ones([1, 8192], dtype=torch.int64)  # input_ids
    embed = Qwen2_5_Embedding_Graph(config, model_path).to(model_dtype)
    prog = torch.export.export(embed, args=(in1,), strict=False)
    del embed
    import gc

    gc.collect()

    export_in_subprocess(
        prog,
        1,
        file_name,
        compile_in_memory=compile_in_memory,
        compile_options=compile_options,
        compile_fast_codegen=compile_fast_codegen,
    )
    print(f"export finish at: {time.ctime()}")


def export_vit_mlir(
    config,
    model_path,
    file_name,
    *,
    compile_in_memory=False,
    compile_options="",
    compile_fast_codegen=1,
):
    model_dtype = get_model_dtype(config)
    config.vision_config.depth = 1
    config.pretraining_tp = 2
    config.vision_config.pretraining_tp = config.pretraining_tp
    num_heads = config.vision_config.num_heads
    hidden_size = config.vision_config.hidden_size
    visual_graph = Qwen2_5_ViT_Graph(config, model_path).to(model_dtype)

    for i, block in enumerate(visual_graph.visual.blocks):
        block.attn.qkv.weight.data = (
            block.attn.qkv.weight.data.reshape(3, num_heads, -1, hidden_size)
            .permute(1, 0, 2, 3)
            .reshape(-1, hidden_size)
        )
        block.attn.qkv.bias.data = (
            block.attn.qkv.bias.data.reshape(3, num_heads, -1)
            .permute(1, 0, 2)
            .reshape(
                -1,
            )
        )

    input_tensor = torch.randn((10764, 1176), dtype=torch.bfloat16)
    image_grid_thw = torch.tensor([[1, 78, 138]], dtype=torch.int32)
    rotary_pos_emb = torch.randn((10764, 40), dtype=torch.bfloat16)
    # output_tensor = visual_graph.forward(input_tensor, image_grid_thw, rotary_pos_emb)

    prog = torch.export.export(
        visual_graph, (input_tensor, image_grid_thw, rotary_pos_emb), strict=False
    )
    del visual_graph
    import gc

    gc.collect()

    export_in_subprocess(
        prog,
        config.vision_config.pretraining_tp,
        file_name,
        compile_in_memory=compile_in_memory,
        compile_options=compile_options,
        compile_fast_codegen=compile_fast_codegen,
    )
    print(f"export finish at: {time.ctime()}")


def export_llm_mlir(
    config,
    model_path,
    file_name,
    *,
    compile_in_memory=False,
    compile_options="",
    compile_fast_codegen=1,
):
    model_dtype = get_model_dtype(config)
    config.num_hidden_layers = 1  # 1block
    head_dim = getattr(
        config, "head_dim", config.hidden_size // config.num_attention_heads
    )
    # config.pretraining_tp = 2
    config.pretraining_tp = getattr(config, "pretraining_tp", 1)
    tp_size = config.pretraining_tp
    num_kv_heads = max(1, config.num_key_value_heads // tp_size)
    max_ctx_len = 8192
    num_blocks = 32
    block_size = 256
    max_batch_block_num = 32
    batch_num = 1

    in1 = torch.ones([1, 8192, config.hidden_size], dtype=torch.bfloat16)  # input_embed
    in2 = torch.ones([3, 8192], dtype=torch.int64)  # positions
    in3 = torch.ones(
        [batch_num, max_batch_block_num], dtype=torch.int64
    )  # block_tables
    in4 = torch.ones([batch_num, 1], dtype=torch.int64)  # seq_lens
    in5 = torch.ones([batch_num, 1], dtype=torch.int64)  # q_lens
    in6 = torch.ones([1, 8192], dtype=torch.int64)  # cache_loc

    in7 = [  # paged k cache:[num_blocks, kv_head_num, block_size, head_dim]
        [
            torch.zeros(
                num_blocks, num_kv_heads, block_size, head_dim, dtype=torch.bfloat16
            )
            for layer_id in range(config.num_hidden_layers)
        ]
        for start_head in range(tp_size)
    ]
    in8 = [  # paged v cache:[num_blocks, kv_head_num, block_size, head_dim]
        [
            torch.zeros(
                num_blocks, num_kv_heads, block_size, head_dim, dtype=torch.bfloat16
            )
            for layer_id in range(config.num_hidden_layers)
        ]
        for start_head in range(tp_size)
    ]
    in9 = torch.ones([batch_num], dtype=torch.int64)  # last_index

    model = Qwen2_5_TextModel_Graph(config, model_path).to(model_dtype)
    prog = torch.export.export(
        model, args=(in1, in2, in3, in4, in5, in6, in7, in8, in9), strict=False
    )
    del model
    import gc

    gc.collect()

    export_in_subprocess(
        prog,
        tp_size,
        file_name,
        compile_in_memory=compile_in_memory,
        compile_options=compile_options,
        compile_fast_codegen=compile_fast_codegen,
    )
    print(f"export finish at: {time.ctime()}")


if __name__ == "__main__":
    import time

    print(f"export start at: {time.ctime()}")

    parser = argparse.ArgumentParser(description="Export Qwen2_5_VL model")
    add_all_args(parser)
    parser.set_defaults(output_file="qwen2_5_vl.mlir")
    args = parser.parse_args()

    model_path = args.model_path
    config = AutoConfig.from_pretrained(model_path)
    if args.max_position_embeddings is not None:
        config.max_position_embeddings = args.max_position_embeddings

    compile_options = args.compile_options or ""
    if args.compile_in_memory:
        if compile_options:
            compile_options = " " + compile_options.strip() + " "
        print(
            f"[EXPORT] mode = in-memory compile, fast_codegen={args.compile_fast_codegen}, options='{compile_options}'"
        )
    else:
        print(f"[EXPORT] mode = write bc to {args.output_file}")

    if args.export_embed:
        export_embed_mlir(
            config,
            model_path,
            args.output_file + f"/embed.mlir",
            compile_in_memory=args.compile_in_memory,
            compile_options=compile_options,
            compile_fast_codegen=args.compile_fast_codegen,
        )
    if args.export_vit:
        export_vit_mlir(
            config,
            model_path,
            args.output_file + f"/vit.mlir",
            compile_in_memory=args.compile_in_memory,
            compile_options=compile_options,
            compile_fast_codegen=args.compile_fast_codegen,
        )
    if args.export_llm:
        export_llm_mlir(
            config,
            model_path,
            args.output_file + f"/llm.mlir",
            compile_in_memory=args.compile_in_memory,
            compile_options=compile_options,
            compile_fast_codegen=args.compile_fast_codegen,
        )
