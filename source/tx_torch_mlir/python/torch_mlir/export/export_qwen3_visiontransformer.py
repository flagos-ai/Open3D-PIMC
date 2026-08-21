# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import argparse
import torch
from transformers import AutoConfig

from torch_mlir.model.qwen3_visiontransformer import Qwen3_ViT_Graph
from export_common import add_all_args, export_in_subprocess


def export_vit_mlir(
    config,
    model_path,
    file_name,
    tp_size,
    *,
    compile_in_memory=False,
    compile_options="",
    compile_fast_codegen=1,
):
    model_dtype = getattr(config.text_config, "dtype", torch.bfloat16)
    # config.vision_config.depth = 27
    config.pretraining_tp = tp_size
    config.vision_config.pretraining_tp = config.pretraining_tp
    num_heads = config.vision_config.num_heads
    hidden_size = config.vision_config.hidden_size
    visual_graph = Qwen3_ViT_Graph(config, model_path).to(model_dtype)

    input_tensor = torch.randn(
        (8160, 1536), dtype=torch.bfloat16
    )  # 1080 * 1920   ## 1536 = 3 * 2 * 16 * 16(in_chans * temporal_patch_size * patch_size * patch_size)   ### x = torch.Size([8160, 3, 2, 16, 16])
    image_grid_thw = torch.tensor([[1, 68, 120]], dtype=torch.int64)
    max_grid_size_tensor = torch.arange(120, dtype=torch.int64)
    pos_ids = torch.randint(low=0, high=120, size=(8160, 2), dtype=torch.int64)
    indicesL = torch.randint(low=0, high=120, size=(4, 8160), dtype=torch.int64)
    weightsL = torch.randn((4, 8160, 1), dtype=torch.bfloat16)

    # output_tensor = visual_graph.forward(input_tensor, image_grid_thw, max_grid_size_tensor, pos_ids, indicesL, weightsL)

    prog = torch.export.export(
        visual_graph,
        (
            input_tensor,
            image_grid_thw,
            max_grid_size_tensor,
            pos_ids,
            indicesL,
            weightsL,
        ),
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


# python tests/python/export/export_qwen3_visiontransformer.py --model-path=/qw-tcdata/share/hf/Qwen3.5-0.8B
if __name__ == "__main__":
    import time

    print(f"export start at: {time.ctime()}")

    parser = argparse.ArgumentParser(description="Export Qwen3_VIT model")
    add_all_args(parser)
    parser.set_defaults(output_file="qwen3_visiontransformer.mlir")
    args = parser.parse_args()
    tp_size = args.tp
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

    export_vit_mlir(
        config,
        model_path,
        args.output_file,
        tp_size,
        compile_in_memory=args.compile_in_memory,
        compile_options=compile_options,
        compile_fast_codegen=args.compile_fast_codegen,
    )
