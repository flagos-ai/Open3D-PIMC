# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import argparse
import torch
from transformers import AutoConfig

from torch_mlir.model.qwen3_5_text_model import (
    Qwen3_5_TextGraph,
    Qwen3_5_Embedding_Graph,
)
from torch_mlir.common.utils import get_model_dtype
from export_common import add_all_args, export_in_subprocess


def export_llm_graph(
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
    layer_num = (
        text_config.num_hidden_layers if args.num_layers == 0 else args.num_layers
    )
    text_config.num_hidden_layers = layer_num

    conv_kernel_dim = text_config.linear_conv_kernel_dim
    conv_dim = (
        text_config.linear_num_value_heads * text_config.linear_value_head_dim
        + 2 * text_config.linear_num_key_heads * text_config.linear_key_head_dim
    )

    num_heads = text_config.linear_num_value_heads
    k_head_dim = text_config.linear_key_head_dim
    v_head_dim = text_config.linear_value_head_dim

    hf_quant_config = getattr(config, "quantization_config", {})
    if hf_quant_config and (
        hf_quant_config.get("quant_method") == "txquant"
        or hf_quant_config.get("quant_method") == "fp8"
    ):
        config.text_config.quantization_config = config.quantization_config
        if hf_quant_config.get("quant_method") == "fp8":
            config.text_config.quantization_config["need_post_process"] = True

    text_config.pretraining_tp = args.tp
    tp_size = getattr(text_config, "pretraining_tp", args.tp)
    num_kv_heads = max(1, text_config.num_key_value_heads // tp_size)
    hidden_size = text_config.hidden_size
    num_attention_heads = text_config.num_attention_heads
    head_dim = getattr(text_config, "head_dim", hidden_size // num_attention_heads)

    fa_layer_ids = []  # full_attention layer ids
    la_layer_ids = []  # linear_attention layer ids
    for layer_id, layer_type in enumerate(text_config.layer_types[:layer_num]):
        if layer_type == "full_attention":
            fa_layer_ids.append(layer_id)
        elif layer_type == "linear_attention":
            la_layer_ids.append(layer_id)

    num_blocks = args.num_blocks
    block_size = args.block_size
    max_batch_block_num = args.max_batch_block_num
    batch_num = args.batch_num
    max_num_batched_tokens = args.max_num_batched_tokens
    states_block_num = args.states_block_num
    chunk_size = 64

    recurrent_state_size = num_heads // tp_size * k_head_dim * v_head_dim
    conv_state_size = conv_kernel_dim * (conv_dim // tp_size)
    page_size = num_kv_heads * block_size * head_dim
    if recurrent_state_size > page_size or conv_state_size > page_size:
        print(
            f"[error] recurrent_state_size need size[{recurrent_state_size}] or conv_state_size[{conv_state_size}] "
            f"should little than page_size[{page_size}]"
        )
        return False

    model = Qwen3_5_TextGraph(
        text_config,
        model_path,
        prefix="model",
        chunk_size=chunk_size,
        enable_mtp=args.mtp,
    )

    in1 = torch.ones(
        [batch_num, max_batch_block_num], dtype=torch.int64, device=torch.device("cpu")
    )  # block_tables
    in2 = torch.ones([batch_num, 1], dtype=torch.int64)  # seq_lens
    in3 = torch.ones([batch_num, 1], dtype=torch.int64)  # q_lens
    in4 = torch.ones([1, max_num_batched_tokens], dtype=torch.int64)  # cache_loc
    in5 = [  # paged k cache:[num_blocks, kv_head_num, block_size, head_dim]
        [
            torch.zeros(
                num_blocks + 1, num_kv_heads, block_size, head_dim, dtype=model_dtype
            )
            for start_head in range(tp_size)
        ]
        for layer_id in range(max(1, len(fa_layer_ids)))
    ]
    in6 = [  # paged v cache:[num_blocks, kv_head_num, block_size, head_dim]
        [
            torch.zeros(
                num_blocks + 1, num_kv_heads, block_size, head_dim, dtype=model_dtype
            )
            for start_head in range(tp_size)
        ]
        for layer_id in range(max(1, len(fa_layer_ids)))
    ]

    in7 = [  # current_indices: [batch_num, 1]
        torch.zeros(batch_num, 1, dtype=torch.int64)
        for intra_idx in range(text_config.full_attention_interval - 1)
    ]

    in8 = [  # pre_indices: [batch_num, 1]
        torch.zeros(batch_num, 1, dtype=torch.int64)
        for intra_idx in range(text_config.full_attention_interval - 1)
    ]

    in9 = torch.ones(
        [1, max_num_batched_tokens, hidden_size], dtype=model_dtype
    )  # inputs_embeds
    in10 = torch.ones([3, max_num_batched_tokens], dtype=torch.int64)  # positions

    in11 = torch.ones([batch_num], dtype=torch.int64)  # last_index
    in12 = torch.ones(
        chunk_size, chunk_size, dtype=model_dtype, device=in1.device
    ).tril()  # mask_g
    in13 = torch.ones(
        chunk_size, chunk_size, dtype=model_dtype, device=in1.device
    ).tril(
        diagonal=-1
    )  # mask_chunk
    in14 = torch.eye(chunk_size, dtype=model_dtype, device=in1.device)  # eye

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
            in10,
            in11,
            in12,
            in13,
            in14,
        ),
        strict=False,
    )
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
    print(f"export finish at: {time.ctime()}")


def export_embed_graph(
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
    max_num_batched_tokens = args.max_num_batched_tokens

    in1 = torch.ones([1, max_num_batched_tokens], dtype=torch.int64)  # input_ids
    embed = Qwen3_5_Embedding_Graph(text_config, model_path).to(model_dtype)
    prog = torch.export.export(embed, args=(in1,), strict=False)
    del embed
    import gc

    gc.collect()

    export_in_subprocess(
        prog,
        1,
        args.output_file,
        compile_in_memory=compile_in_memory,
        compile_options=compile_options,
        compile_fast_codegen=compile_fast_codegen,
    )
    print(f"export finish at: {time.ctime()}")


if __name__ == "__main__":
    import time

    print(f"export start at: {time.ctime()}")

    parser = argparse.ArgumentParser(description="Export Qwen3.5 text model")
    add_all_args(parser)
    parser.set_defaults(output_file="qwen3_5_llm.mlir", block_size=256, num_layers=0)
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
        export_embed_graph(
            model_path,
            config,
            args,
            compile_in_memory=args.compile_in_memory,
            compile_options=compile_options,
            compile_fast_codegen=args.compile_fast_codegen,
        )
    if args.export_llm:
        export_llm_graph(
            model_path,
            config,
            args,
            compile_in_memory=args.compile_in_memory,
            compile_options=compile_options,
            compile_fast_codegen=args.compile_fast_codegen,
        )
