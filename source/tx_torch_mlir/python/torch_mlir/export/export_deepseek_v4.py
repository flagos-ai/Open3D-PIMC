# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import torch

torch.set_num_threads(1)

from torch_mlir.common.utils import get_model_dtype
from export_common import add_all_args, export_in_subprocess
from torch_mlir.model.deepseek_v4_model import DeepseekV4Graph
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

    for _flag in ("--compile-options",):
        sys.argv = _coalesce_flag(sys.argv, _flag)

    parser = argparse.ArgumentParser(description="Export DeepSeek V4 model")
    add_all_args(parser)
    parser.add_argument(
        "--attn-infer",
        action="store_true",
        help="Use paged_sparse_attention_infer_op (default: paged_sparse_attention_op)",
    )
    parser.add_argument(
        "--use-non-interleaved-rope",
        action="store_true",
        help="Use non-interleaved (half-half) rope format; reorders weights at load time and passes none_interleaved_en to the rope op",
    )
    parser.set_defaults(
        output_file="deepseek_v4.mlir", num_blocks=256, block_size=64, num_layers=4
    )
    args = parser.parse_args()

    model_path = args.model_path
    config = load_config(model_path)
    if args.max_position_embeddings is not None:
        config.max_position_embeddings = args.max_position_embeddings
    config.index_topk = args.index_topk if args.index_topk > 0 else 0
    config.mtp = args.mtp
    config.use_non_interleaved_rope = args.use_non_interleaved_rope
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
        attn_infer=args.attn_infer,
    )
    graph_config = model.args
    cache_head_dim = graph_config.head_dim
    index_topk = config.index_topk
    index_head_dim = graph_config.index_head_dim

    in1 = torch.ones([1, max_ctx_len], dtype=torch.int64)
    in2 = torch.ones([max_ctx_len, 1], dtype=torch.int64)
    in3 = torch.ones([batch_num, max_batch_block_num], dtype=torch.int32)
    in4 = torch.ones([batch_num, 1], dtype=torch.int32)
    in5 = torch.ones([batch_num, 1], dtype=torch.int32)
    in6 = torch.ones([1, max_ctx_len], dtype=torch.int64)

    CMP_BLOCK_DIVISOR = 256
    cmp_block_num = max(num_blocks * block_size // CMP_BLOCK_DIVISOR, 1)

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

    def layer_shapes(compress_ratio: int):
        placeholder = (1,)
        win_shape = (num_blocks + 1, block_size)
        if compress_ratio == 0:
            return win_shape, placeholder, placeholder, 1
        if compress_ratio == 4:
            cmp_block_size, state_block_size, overlap = 64, 4, 1
        elif compress_ratio == 128:
            cmp_block_size, state_block_size, overlap = 2, 8, 0
        else:
            raise ValueError(
                f"unexpected compress_ratio={compress_ratio}; expected 0/4/128"
            )
        state_block_num = max(num_blocks * block_size // state_block_size, 1)
        return (
            win_shape,
            (cmp_block_num + 1, cmp_block_size),
            (state_block_num + 1, state_block_size),
            1 + overlap,
        )

    def _zeros(shape, dtype_=torch.bfloat16, feat_mult=1):
        full = shape if shape == (1,) else (*shape, feat_mult * graph_config.head_dim)
        return torch.zeros(*full, dtype=dtype_)

    _is_swa_only = all(cr == 0 for cr in compress_ratios)

    win_tensors, cmp_tensors, kv_state_tensors, score_state_tensors = [], [], [], []
    for layer_idx in range(num_layers_to_export):
        win_shape, cmp_shape, state_shape, state_mult = layer_shapes(
            compress_ratios[layer_idx]
        )
        win_tensors.append(_zeros(win_shape))
        if not _is_swa_only:
            cmp_tensors.append(_zeros(cmp_shape))
            kv_state_tensors.append(_zeros(state_shape, torch.float32, state_mult))
            score_state_tensors.append(_zeros(state_shape, torch.float32, state_mult))

    # win_cache:SWA 滑动窗口 cache(只在 compress_ratio == 0 的层是真实大小)。
    in7 = [win_tensors]
    # cmp_cache / kv_state / score_state:在 compress_ratio == 4/128 的层是真实大小。
    # SWA 层不需要这些，传 None
    in8 = [cmp_tensors] if not _is_swa_only else None
    in9 = [kv_state_tensors] if not _is_swa_only else None
    in10 = [score_state_tensors] if not _is_swa_only else None

    # Shared placeholder for SWA layers (compress_ratio == 0)
    _swa_placeholder = torch.zeros((1,), dtype=torch.int64)

    # compressor_cache_loc: per-layer list but with shared tensors per variant
    _csa_compressor_cache_loc = torch.ones([1, max_ctx_len], dtype=torch.int64)
    _hca_compressor_cache_loc = torch.ones([1, max_ctx_len], dtype=torch.int64)
    compressor_cache_loc_tensors = []
    for layer_idx in range(num_layers_to_export):
        cr = compress_ratios[layer_idx]
        if cr == 0:
            compressor_cache_loc_tensors.append(_swa_placeholder)
        elif cr == 4:
            compressor_cache_loc_tensors.append(_csa_compressor_cache_loc)
        else:
            compressor_cache_loc_tensors.append(_hca_compressor_cache_loc)
    in10b = [compressor_cache_loc_tensors] if not _is_swa_only else None

    # Build variant-specific tensors (one per variant, not one per layer)
    _csa_state_shape = None
    _hca_state_shape = None
    _csa_cmp_shape = None
    _hca_cmp_shape = None
    for layer_idx in range(num_layers_to_export):
        cr = compress_ratios[layer_idx]
        _, cmp_shape, state_shape, _ = layer_shapes(cr)
        if cr == 4 and _csa_state_shape is None:
            _csa_state_shape = state_shape
            _csa_cmp_shape = cmp_shape
        elif cr == 128 and _hca_state_shape is None:
            _hca_state_shape = state_shape
            _hca_cmp_shape = cmp_shape

    _csa_state_cache_loc = torch.ones([1, max_ctx_len], dtype=torch.int64)
    _csa_state_block_num = _csa_state_shape[0] - 1 if _csa_state_shape else 0
    _csa_state_block_tables = (
        torch.ones([batch_num, _csa_state_block_num], dtype=torch.int32)
        if _csa_state_shape
        else _swa_placeholder
    )
    _csa_sparse_block_num = _csa_cmp_shape[0] - 1 if _csa_cmp_shape else 0
    _csa_sparse_block_tables = (
        torch.ones([batch_num, _csa_sparse_block_num], dtype=torch.int32)
        if _csa_cmp_shape
        else _swa_placeholder
    )
    _csa_sparse_context_lens = torch.ones([batch_num, 1], dtype=torch.int32)

    _hca_state_cache_loc = torch.ones([1, max_ctx_len], dtype=torch.int64)
    _hca_state_block_num = _hca_state_shape[0] - 1 if _hca_state_shape else 0
    _hca_state_block_tables = (
        torch.ones([batch_num, _hca_state_block_num], dtype=torch.int32)
        if _hca_state_shape
        else _swa_placeholder
    )
    _hca_sparse_block_num = _hca_cmp_shape[0] - 1 if _hca_cmp_shape else 0
    _hca_sparse_block_tables = (
        torch.ones([batch_num, _hca_sparse_block_num], dtype=torch.int32)
        if _hca_cmp_shape
        else _swa_placeholder
    )
    _hca_sparse_context_lens = torch.ones([batch_num, 1], dtype=torch.int32)

    # Per-layer lists with shared tensor references
    state_cache_loc_tensors = []
    state_block_tables_tensors = []
    sparse_block_tables_tensors = []
    sparse_context_lens_tensors = []
    for layer_idx in range(num_layers_to_export):
        cr = compress_ratios[layer_idx]
        if cr == 0:
            state_cache_loc_tensors.append(_swa_placeholder)
            state_block_tables_tensors.append(_swa_placeholder)
            sparse_block_tables_tensors.append(_swa_placeholder)
            sparse_context_lens_tensors.append(_swa_placeholder)
        elif cr == 4:
            state_cache_loc_tensors.append(_csa_state_cache_loc)
            state_block_tables_tensors.append(_csa_state_block_tables)
            sparse_block_tables_tensors.append(_csa_sparse_block_tables)
            sparse_context_lens_tensors.append(_csa_sparse_context_lens)
        else:
            state_cache_loc_tensors.append(_hca_state_cache_loc)
            state_block_tables_tensors.append(_hca_state_block_tables)
            sparse_block_tables_tensors.append(_hca_sparse_block_tables)
            sparse_context_lens_tensors.append(_hca_sparse_context_lens)
    in10c = [state_cache_loc_tensors] if not _is_swa_only else None
    in10d = [state_block_tables_tensors] if not _is_swa_only else None
    in10e = [sparse_block_tables_tensors] if not _is_swa_only else None
    in10f = [sparse_context_lens_tensors] if not _is_swa_only else None

    # Indexer caches (only when index_topk > 0, for compress_ratio=4 layers)
    indexer_cmp_tensors, indexer_kv_state_tensors, indexer_score_state_tensors = (
        [],
        [],
        [],
    )
    for layer_idx in range(num_layers_to_export):
        cr = compress_ratios[layer_idx]
        if cr == 4 and index_topk > 0:
            _, cmp_shape, state_shape, state_mult = layer_shapes(cr)
            indexer_cmp_tensors.append(
                torch.zeros(
                    cmp_shape[0], cmp_shape[1], index_head_dim, dtype=torch.bfloat16
                )
            )
            indexer_kv_state_tensors.append(
                torch.zeros(
                    state_shape[0],
                    state_shape[1],
                    state_mult * index_head_dim,
                    dtype=torch.float32,
                )
            )
            indexer_score_state_tensors.append(
                torch.zeros(
                    state_shape[0],
                    state_shape[1],
                    state_mult * index_head_dim,
                    dtype=torch.float32,
                )
            )
        else:
            indexer_cmp_tensors.append(torch.zeros(1, dtype=torch.bfloat16))
            indexer_kv_state_tensors.append(torch.zeros(1, dtype=torch.float32))
            indexer_score_state_tensors.append(torch.zeros(1, dtype=torch.float32))
    in12 = [indexer_cmp_tensors]
    in13 = [indexer_kv_state_tensors]
    in14 = [indexer_score_state_tensors]
    if config.mtp:
        in11 = torch.ones([batch_num * 2], dtype=torch.int64)
    else:
        in11 = torch.ones([batch_num], dtype=torch.int64)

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
    # 每层 shape 由 compress_ratio 决定(0 → SWA, 4 → CSA c4e, 128 → HCA c128a)。
    # 打印导出层中出现的不同 shape 组合。
    seen = {}
    for layer_idx in range(num_layers_to_export):
        cr = compress_ratios[layer_idx]
        if cr in seen:
            continue
        seen[cr] = (
            tuple(win_tensors[layer_idx].shape),
            tuple(cmp_tensors[layer_idx].shape) if cmp_tensors else (),
            tuple(kv_state_tensors[layer_idx].shape) if kv_state_tensors else (),
            tuple(score_state_tensors[layer_idx].shape) if score_state_tensors else (),
        )
    variant_label = {0: "SWA", 4: "CSA c4e", 128: "HCA c128a"}
    for cr in sorted(seen):
        win_s, cmp_s, kv_s, score_s = seen[cr]
        label = variant_label.get(cr, f"compress_ratio={cr}")
        print(
            f"  [{label}] win={list(win_s)}  cmp={list(cmp_s)}  kv_state={list(kv_s)}  score_state={list(score_s)}"
        )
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

    print("Exporting model...")
    print("=" * 50)
    print("Input shapes:")
    print(f"  in1 (input_ids):    {in1.shape}")
    print(f"  in2 (positions):    {in2.shape}")
    print(f"  in3 (block_tables): {in3.shape}")
    print(f"  in4 (seq_lens):     {in4.shape}")
    print(f"  in5 (q_lens):       {in5.shape}")
    print(f"  in6 (cache_loc):    {in6.shape}")
    print(
        f"  in7 (win_cache):    List[{len(in7)}][{len(in7[0])}] (per-layer shapes; see cache config above)"
    )
    print(
        f"  in8 (cmp_cache):    {'None (SWA only)' if in8 is None else f'List[{len(in8)}][{len(in8[0])}]'} (per-layer shapes; see cache config above)"
    )
    print(
        f"  in9 (kv_state):     {'None (SWA only)' if in9 is None else f'List[{len(in9)}][{len(in9[0])}]'} (per-layer shapes; see cache config above)"
    )
    print(
        f"  in10 (score_state): {'None (SWA only)' if in10 is None else f'List[{len(in10)}][{len(in10[0])}]'} (per-layer shapes; see cache config above)"
    )
    print(
        f"  in10c (state_cache_loc):    {'None (SWA only)' if in10c is None else f'List[{len(in10c)}][{len(in10c[0])}]'} (per-layer; SWA placeholder (1,), CSA/HCA [1, max_ctx_len])"
    )
    print(
        f"  in10d (state_block_tables): {'None (SWA only)' if in10d is None else f'List[{len(in10d)}][{len(in10d[0])}]'} (per-layer; SWA placeholder (1,), CSA/HCA [batch_num, state_block_num])"
    )
    print(
        f"  in10e (sparse_block_tables): {'None (SWA only)' if in10e is None else f'List[{len(in10e)}][{len(in10e[0])}]'} (per-layer; SWA placeholder (1,), CSA/HCA [batch_num, cmp_block_num])"
    )
    print(
        f"  in10f (sparse_context_lens): {'None (SWA only)' if in10f is None else f'List[{len(in10f)}][{len(in10f[0])}]'} (per-layer; SWA placeholder (1,), CSA/HCA [batch_num, 1])"
    )
    print(
        f"  in10b (compressor_cache_loc): {'None (SWA only)' if in10b is None else f'List[{len(in10b)}][{len(in10b[0])}]'} (per-layer; SWA placeholder (1,), CSA/HCA [1, max_ctx_len])"
    )
    print(f"  in11 (last_index):  {in11.shape}")
    if index_topk:
        print(
            f"  in12 (indexer_cmp_cache):    List[{len(in12)}][{len(in12[0])}] (per-layer; non-cr4 placeholder (1,), cr4 [{cmp_block_num + 1}, 64, {index_head_dim}])"
        )
        print(
            f"  in13 (indexer_kv_state):     List[{len(in13)}][{len(in13[0])}] (per-layer; non-cr4 placeholder (1,), cr4 [{_csa_state_shape[0] if _csa_state_shape else '?'}, {_csa_state_shape[1] if _csa_state_shape else '?'}, {2 * index_head_dim}])"
        )
        print(
            f"  in14 (indexer_score_state):  List[{len(in14)}][{len(in14[0])}] (per-layer; non-cr4 placeholder (1,), cr4 [{_csa_state_shape[0] if _csa_state_shape else '?'}, {_csa_state_shape[1] if _csa_state_shape else '?'}, {2 * index_head_dim}])"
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
            in10,
            in10c,
            in10d,
            in10e,
            in10f,
            in10b,
            in12 if index_topk else None,
            in13 if index_topk else None,
            in14 if index_topk else None,
            in11,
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
