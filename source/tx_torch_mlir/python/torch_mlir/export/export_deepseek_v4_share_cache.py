# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import torch

from torch_mlir.common.utils import get_model_dtype
from export_common import add_all_args, export_in_subprocess
from torch_mlir.model.deepseek_v4_model_share_cache import DeepseekV4Graph
from torch_mlir.compiler_utils import _mem_info


def load_config(model_path: str):
    with open(os.path.join(model_path, "config.json")) as f:
        config_dict = json.load(f)
    return SimpleNamespace(**config_dict)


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

    for _flag in ("--compile-options", "--codegen-path"):
        sys.argv = _coalesce_flag(sys.argv, _flag)

    parser = argparse.ArgumentParser(description="Export DeepSeek V4 model")
    add_all_args(parser)
    parser.add_argument(
        "--shared-expert-use-packed-experts",
        action="store_true",
        help="Use PackedExperts for shared_expert in quant mode (default: Expert)",
    )
    parser.set_defaults(
        output_file="deepseek_v4.mlir", num_blocks=32, block_size=64, num_layers=4
    )
    args = parser.parse_args()

    model_path = args.model_path
    config = load_config(model_path)
    if args.max_position_embeddings is not None:
        config.max_position_embeddings = args.max_position_embeddings
    config.index_topk = args.index_topk if args.index_topk > 0 else 0
    model_dtype = get_model_dtype(config)
    tp_size = max(1, int(args.tp))

    max_ctx_len = args.max_ctx_len
    num_blocks = args.num_blocks
    block_size = args.block_size
    max_batch_block_num = num_blocks
    batch_num = args.batch_num
    target_layer = args.target_layer
    if target_layer is not None:
        num_layers_to_export = 1
    else:
        num_layers_to_export = args.num_layers

    print("Loading model...")
    torch.set_default_dtype(model_dtype)
    model = DeepseekV4Graph(
        config,
        model_path,
        load_weights=args.load_weights,
        num_layers=num_layers_to_export,
        max_seq_len=max_ctx_len,
        max_batch_size=batch_num,
        tp_size=tp_size,
        target_layer=target_layer,
        shared_expert_use_packed_experts=args.shared_expert_use_packed_experts,
    )
    graph_config = model.args
    cache_head_dim = graph_config.head_dim
    index_topk = config.index_topk
    index_head_dim = graph_config.index_head_dim

    raw_ratios = list(
        getattr(graph_config, "compress_ratios", (0,) * num_layers_to_export)
    )
    if target_layer is not None:
        compress_ratios = [
            raw_ratios[target_layer] if target_layer < len(raw_ratios) else 0
        ]
    else:
        if len(raw_ratios) < num_layers_to_export:
            raw_ratios = raw_ratios + [0] * (num_layers_to_export - len(raw_ratios))
        compress_ratios = raw_ratios[:num_layers_to_export]

    # share_cache 物理布局：每对相邻 layer 共享一份 largest_cache 大缓冲，
    # 其内部依次摆放 (sparse | swa_even | swa_odd | c4a_state | c128a_state) 五个区域。
    # small_cache 仅给 c128a 层使用；middle_cache 与 indexer_cmp_cache 仅给 cr==4
    # 且启用 indexer 的层使用，其它层放占位。
    block_size = 64
    max_batch_size = num_blocks * 64
    sparse_block_num = max_batch_size // 256
    c4a_block_num = max_batch_size // 4
    c128a_block_num = max_batch_size // 8

    in1 = torch.ones([1, max_ctx_len], dtype=torch.int64)  # input_ids
    in2 = torch.ones([max_ctx_len, 1], dtype=torch.int64)  # positions
    layer0_block_tables = torch.ones(
        [batch_num, max_batch_block_num], dtype=torch.int32
    )
    layer1_block_tables = torch.ones(
        [batch_num, max_batch_block_num], dtype=torch.int32
    )
    in3 = [layer0_block_tables, layer1_block_tables]  # block_tables
    in4 = torch.ones([batch_num, 1], dtype=torch.int32)  # seq_lens
    in5 = torch.ones([batch_num, 1], dtype=torch.int32)  # q_lens
    layer0_cache_loc = torch.ones([1, max_ctx_len], dtype=torch.int64)
    layer1_cache_loc = torch.ones([1, max_ctx_len], dtype=torch.int64)
    in6 = [layer0_cache_loc, layer1_cache_loc]  # cache_loc

    # in7: largest_cache（每对 layer 一块大缓冲）
    in7 = []
    # in8: middle_cache（启用 indexer 时每层一份，占位层填 (1,)；未启用时为空 list，
    # 与 model._allocate_kv_cache 保持一致，避免图输入里凭空多出被 DCE 掉的占位）
    in8 = []
    # in9: small_cache（每个 c128a 层一份）
    in9 = []
    # 后面再生成 indexer_cmp_cache
    for layer_idx in range(num_layers_to_export):
        if layer_idx % 2 == 0:
            in7.append(
                torch.zeros(
                    (
                        sparse_block_num
                        + num_blocks
                        + num_blocks
                        + c4a_block_num
                        + c128a_block_num,
                        block_size,
                        cache_head_dim,
                    ),
                    dtype=torch.bfloat16,
                )
            )

        cr = int(compress_ratios[layer_idx]) if layer_idx < len(compress_ratios) else 0
        if cr == 128:
            in9.append(
                torch.zeros(
                    (sparse_block_num, int(256 / cr), cache_head_dim),
                    dtype=torch.bfloat16,
                )
            )

        if index_topk > 0:
            if cr == 4:
                in8.append(
                    torch.zeros(
                        (c4a_block_num + 1, 4, 2 * index_head_dim),
                        dtype=torch.float32,
                    )
                )
            else:
                in8.append(torch.zeros(1, dtype=torch.float32))

    # state_cache_loc: [c4a_loc, c128a_loc]
    in10 = [
        torch.ones([1, max_ctx_len], dtype=torch.int64),
        torch.ones([1, max_ctx_len], dtype=torch.int64),
    ]
    in11 = torch.ones(
        [batch_num, c4a_block_num], dtype=torch.int32
    )  # c4a_state_block_tables
    in12 = torch.ones(
        [batch_num, c128a_block_num], dtype=torch.int32
    )  # c128a_state_block_tables
    in13 = torch.ones(
        [batch_num, sparse_block_num], dtype=torch.int32
    )  # sparse_block_tables
    in14 = [
        torch.ones([batch_num, 1], dtype=torch.int32),
        torch.ones([batch_num, 1], dtype=torch.int32),
    ]  # sparse_context_lens
    in15 = torch.ones([1, max_ctx_len], dtype=torch.int64)  # c4a_cache_loc
    in16 = torch.ones([1, max_ctx_len], dtype=torch.int64)  # c128a_cache_loc
    in17 = torch.ones([batch_num], dtype=torch.int64)  # last_index

    # indexer_cmp_cache: 启用 indexer 时按层构造（占位层填 (1,)），未启用时置 None，
    # 与 model 一侧的 self.indexer_cmp_cache 保持一致，避免图输入错位
    if index_topk > 0:
        indexer_cmp_tensors = []
        for layer_idx in range(num_layers_to_export):
            cr = compress_ratios[layer_idx]
            if cr == 4:
                indexer_cmp_tensors.append(
                    torch.zeros(
                        (sparse_block_num + 1, 64, index_head_dim),
                        dtype=torch.bfloat16,
                    )
                )
            else:
                indexer_cmp_tensors.append(torch.zeros(1, dtype=torch.bfloat16))
        in18 = indexer_cmp_tensors
    else:
        in18 = None

    print("=" * 50)
    print("DeepSeek V4 Model Configuration:")
    print(f"  Model path: {model_path}")
    print(f"  Hidden size: {config.hidden_size}")
    print(f"  Num layers: {config.num_hidden_layers}")
    print(f"  Num attention heads: {config.num_attention_heads}")
    if hasattr(config, "num_key_value_heads"):
        print(f"  Num key-value heads: {config.num_key_value_heads}")
    print(f"  Head dim: {config.head_dim}")
    print(f"  RoPE head dim: {config.qk_rope_head_dim}")
    print(f"  NoPE head dim: {config.head_dim - config.qk_rope_head_dim}")
    print(f"  Q LoRA rank: {config.q_lora_rank}")
    print(f"  O groups: {config.o_groups}")
    print(f"  O LoRA rank: {config.o_lora_rank}")
    print()
    print("  Runtime Cache Configuration:")
    print(f"  compress_ratios (first {num_layers_to_export} layers): {compress_ratios}")
    print()
    print(f"  Tensor parallel size: {tp_size}")
    print(f"  Max context length: {max_ctx_len}")
    print(f"  Batch size: {batch_num}")
    print(f"  Model dtype: {model_dtype}")
    print(f"  Export graph layers: {graph_config.n_layers}")
    if hasattr(config, "first_k_dense_replace"):
        print(f"  First k dense replace: {config.first_k_dense_replace}")
    if hasattr(config, "n_routed_experts"):
        print(f"  Num routed experts: {config.n_routed_experts}")
    if hasattr(config, "n_shared_experts"):
        print(f"  Num shared experts: {config.n_shared_experts}")
    if hasattr(config, "num_experts_per_tok"):
        print(f"  Num experts per token: {config.num_experts_per_tok}")
    print()
    print(f"  Load weights: {args.load_weights}")
    if target_layer is not None:
        print(
            f"  Export single layer: layer_id={target_layer} (out of {config.num_hidden_layers} total)"
        )
    else:
        print(
            f"  Export layers: {args.num_layers} (out of {config.num_hidden_layers} total)"
        )
    if index_topk:
        print(f"  Index head dim: {index_head_dim}")
        print(f"  Index topk: {index_topk}")
    print("=" * 50)
    if args.load_weights:
        print("Model loaded successfully with weights!")
    else:
        print("Model structure created successfully (weights not loaded)!")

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
            in10,
            in11,
            in12,
            in13,
            in14,
            in15,
            in16,
            in17,
            in18,
        ),
        strict=False,
    )
    export_end_time = time.time()
    print(f"[{time.ctime()}] Finish torch.export.export.")
    print(
        f"[EXPORT] torch.export.export cost: {export_end_time - export_start_time:.4f} seconds{_mem_info()}"
    )

    print("Converting to MLIR...")

    # 拼接最终的 compile_options 字符串。只在 --compile-in-memory 设置时有意义,
    # 否则被忽略。
    compile_options = args.compile_options or ""
    if args.compile_in_memory:
        if args.codegen_path and "codegen_path=" not in compile_options:
            compile_options = (
                compile_options + f" --codegen_path={args.codegen_path} "
            ).strip()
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
    del model
    import gc

    gc.collect()
    end_time = time.time()
    print(f"[EXPORT] finish at: {time.ctime(end_time)}")
    print(f"[EXPORT] total cost: {end_time - start_time:.4f} seconds")
