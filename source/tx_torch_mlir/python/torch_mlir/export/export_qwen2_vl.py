# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import argparse
import gc
import os
import time
import torch
from transformers import AutoConfig

from torch_mlir.model.qwen2_vl_model import (
    Qwen2_TextModel_Graph,
    Qwen2_Embedding_Graph,
    Qwen2_ViT_Graph,
)
from torch_mlir import fx
from torch_mlir.common.utils import get_model_dtype
from torch_mlir.compiler_utils import OutputType, _mem_info
from export_common import add_all_args, export_bc_file

_FX_PROGRESS_ENABLED = os.getenv("TORCH_MLIR_FX_PROGRESS", "1") == "1"


def export_in_subprocess(
    model_trace,
    tp,
    output_file,
    *,
    compile_in_memory: bool = False,
    compile_options: str = "",
    compile_fast_codegen: int = 1,
):
    # qwen2-vl writes a second .tmp file with large_elements_limit=10,
    # unlike the common export_in_subprocess.
    tp_mesh = {1: (1, 1), 2: (1, 2), 4: (2, 2), 8: (2, 4), 16: (2, 8)}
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
            export_bc_file(result, output_file + ".tmp", large_element_limit=10)
        print("=" * 20 + "exported_success" + "=" * 20)
    except Exception as e:
        print(e)
        print("=" * 20 + "exported_fail" + "=" * 20)


def export_embed_mlir(
    config,
    model_path,
    file_name,
    *,
    compile_in_memory=False,
    compile_options="",
    compile_fast_codegen=1,
):
    config = config.text_config
    model_dtype = get_model_dtype(config)
    in1 = torch.ones([1, 8192], dtype=torch.int64)  # input_ids
    embed = Qwen2_Embedding_Graph(config, model_path).to(model_dtype)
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
    # config.vision_config.depth = 1
    # config.pretraining_tp = 1
    config.vision_config.pretraining_tp = getattr(config, "pretraining_tp", 1)
    num_heads = config.vision_config.num_heads
    embed_dim = config.vision_config.embed_dim
    visual_graph = Qwen2_ViT_Graph(config, model_path).to(model_dtype)

    max_patch_size = 16384
    length_num = 32
    input_tensor = torch.randn((max_patch_size, 1176), dtype=torch.bfloat16)
    rotary_pos_emb = torch.randn((max_patch_size, 40), dtype=torch.float32)  #
    patch_lenths = torch.randint(0, max_patch_size, (length_num,), dtype=torch.int32)
    lenth_num = torch.tensor(length_num, dtype=torch.int32)

    prog = torch.export.export(
        visual_graph,
        (input_tensor, rotary_pos_emb, patch_lenths, lenth_num),
        strict=False,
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
    text_config = config.text_config

    if hasattr(config, "tie_word_embeddings"):
        text_config.tie_word_embeddings = config.tie_word_embeddings

    model_dtype = get_model_dtype(text_config)
    head_dim = getattr(
        text_config,
        "head_dim",
        text_config.hidden_size // text_config.num_attention_heads,
    )
    # config.pretraining_tp = 2
    text_config.pretraining_tp = getattr(text_config, "pretraining_tp", 1)
    tp_size = text_config.pretraining_tp
    num_kv_heads = text_config.num_key_value_heads // tp_size
    max_ctx_len = 8192
    num_blocks = 32
    block_size = 256
    max_batch_block_num = 32
    batch_num = 32  #### mineru use multi batch

    in1 = torch.ones(
        [1, max_ctx_len, text_config.hidden_size], dtype=torch.bfloat16
    )  # input_embed
    in2 = torch.ones([3, max_ctx_len], dtype=torch.int64)  # positions
    in3 = torch.ones(
        [batch_num, max_batch_block_num], dtype=torch.int64
    )  # block_tables
    in4 = torch.ones([batch_num, 1], dtype=torch.int64)  # seq_lens
    in5 = torch.ones([batch_num, 1], dtype=torch.int64)  # q_lens
    in6 = torch.ones([1, max_ctx_len], dtype=torch.int64)  # cache_loc

    in7 = [  # paged k cache:[num_blocks, kv_head_num, block_size, head_dim]
        [
            torch.zeros(
                num_blocks, num_kv_heads, block_size, head_dim, dtype=torch.bfloat16
            )
            for layer_id in range(text_config.num_hidden_layers)
        ]
        for start_head in range(tp_size)
    ]
    in8 = [  # paged v cache:[num_blocks, kv_head_num, block_size, head_dim]
        [
            torch.zeros(
                num_blocks, num_kv_heads, block_size, head_dim, dtype=torch.bfloat16
            )
            for layer_id in range(text_config.num_hidden_layers)
        ]
        for start_head in range(tp_size)
    ]
    in9 = torch.ones([batch_num], dtype=torch.int64)  # last_index

    model = Qwen2_TextModel_Graph(text_config, model_path).to(model_dtype)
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

    parser = argparse.ArgumentParser(description="Export Qwen2_VL model")
    add_all_args(parser)
    parser.set_defaults(output_file="qwen2_vl.mlir")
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
            args.output_file,
            compile_in_memory=args.compile_in_memory,
            compile_options=compile_options,
            compile_fast_codegen=args.compile_fast_codegen,
        )
    if args.export_vit:
        export_vit_mlir(
            config,
            model_path,
            args.output_file,
            compile_in_memory=args.compile_in_memory,
            compile_options=compile_options,
            compile_fast_codegen=args.compile_fast_codegen,
        )
    if args.export_llm:
        export_llm_mlir(
            config,
            model_path,
            args.output_file,
            compile_in_memory=args.compile_in_memory,
            compile_options=compile_options,
            compile_fast_codegen=args.compile_fast_codegen,
        )
