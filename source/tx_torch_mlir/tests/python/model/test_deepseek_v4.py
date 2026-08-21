import argparse
import json
import os
import sys
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer
from torch_mlir.common.utils import get_model_dtype


def encode_prompt_like_upstream(
    model_path: str, prompt: str, use_chat_template: bool
) -> list[int]:
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    if use_chat_template:
        encoding_dir = os.path.join(model_path, "encoding")
        if os.path.isdir(encoding_dir):
            encoding_dir = os.path.abspath(encoding_dir)
            if encoding_dir not in sys.path:
                sys.path.insert(0, encoding_dir)
            from encoding_dsv4 import encode_messages

            prompt_text = encode_messages(
                [{"role": "user", "content": prompt}], thinking_mode="chat"
            )
        else:
            prompt_text = prompt
        return tokenizer.encode(prompt_text)
    return tokenizer.encode(prompt)


def has_gpu():
    return torch.cuda.is_available()


def _activation_mse(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().flatten()
    bf = b.float().flatten()
    return float(((af - bf) ** 2).mean().item())


@torch.inference_mode()
def compare_tx_open_modules(
    config,
    model_path: str,
    device: str,
    model_dtype: torch.dtype,
    input_ids: torch.Tensor,
    num_layers: int,
    tp_size: int,
    max_seq_len: int = 4096,
    shared_expert_use_packed_experts: bool = False,
) -> None:
    torch.manual_seed(33377335)
    prev_dt = torch.get_default_dtype()
    torch.set_default_dtype(model_dtype)

    from torch_mlir.model.deepseek_v4_model_open import DeepseekV4ForCausalLM as OpenLM
    from torch_mlir.model.deepseek_v4_model import DeepseekV4ForCausalLM as TxLM

    batch_size = input_ids.size(0)
    print(
        f"compare_tx_open_modules: batch_size={batch_size}, input shape={input_ids.shape}"
    )

    open_lm = OpenLM(
        config,
        model_path,
        device=device,
        load_weights=True,
        torch_dtype=model_dtype,
        num_layers=num_layers,
        max_seq_len=max_seq_len,
        max_batch_size=max(1, batch_size),
        tp_size=tp_size,
    ).to(device)
    open_lm.eval()

    tx_lm = TxLM(
        config,
        model_path,
        device=device,
        load_weights=True,
        torch_dtype=model_dtype,
        num_layers=num_layers,
        max_seq_len=max_seq_len,
        max_batch_size=max(1, batch_size),
        tp_size=tp_size,
        shared_expert_use_packed_experts=shared_expert_use_packed_experts,
    ).to(device)
    tx_lm.eval()

    open_tr = open_lm.model.model
    tx_tr = tx_lm.model.model

    snap_o: dict[str, torch.Tensor] = {}
    snap_t: dict[str, torch.Tensor] = {}

    def capture_hooks(transformer, storage: dict[str, torch.Tensor]):
        hooks = []

        def _emb_hook(_m, _inp, out):
            storage["embed"] = out.detach()

        hooks.append(transformer.embed.register_forward_hook(_emb_hook))

        for idx, layer in enumerate(transformer.layers):

            def _blk_hook(_m, _inp, out, i=idx):
                storage[f"block{i}"] = out.detach()

            hooks.append(layer.register_forward_hook(_blk_hook))

        def _norm_pre(_m, inp):
            storage["pre_final_norm"] = inp[0].detach()

        hooks.append(transformer.norm.register_forward_pre_hook(_norm_pre))
        return hooks

    ho = capture_hooks(open_tr, snap_o)
    ht = capture_hooks(tx_tr, snap_t)

    ids = input_ids.to(device)
    open_tr.forward_hidden(
        ids,
        start_pos=0,
        win_cache=None,
        cmp_cache=None,
        kv_state=None,
        score_state=None,
    )

    tx_lm.need_malloc_kv = True
    actual_lens = torch.tensor([ids.size(1)], dtype=torch.long, device=device)
    gi = tx_lm._prepare_graph_inputs(ids, start_pos=0, actual_lens=actual_lens)
    tx_tr(
        gi["input_ids"],
        gi["positions"],
        gi["block_tables"],
        gi["seq_lens"],
        gi["q_lens"],
        gi["cache_loc"],
        win_cache=gi["win_cache"],
        cmp_cache=gi["cmp_cache"],
        kv_state=gi["kv_state"],
        score_state=gi["score_state"],
        state_cache_loc=gi["state_cache_loc"],
        state_block_tables=gi["state_block_tables"],
        sparse_block_tables=gi["sparse_block_tables"],
        sparse_context_lens=gi["sparse_context_lens"],
        compressor_cache_loc=gi["compressor_cache_loc"],
        indexer_cmp_cache=gi["indexer_cmp_cache"],
        indexer_kv_state=gi["indexer_kv_state"],
        indexer_score_state=gi["indexer_score_state"],
    )

    for h in ho + ht:
        h.remove()

    print("=== tx-ops vs open activation MSE (same checkpoint & prompt) ===")
    keys = ["embed"] + [f"block{i}" for i in range(num_layers)] + ["pre_final_norm"]
    keys = [k for k in keys if k in snap_o or k in snap_t]
    for key in keys:
        if key not in snap_o or key not in snap_t:
            print(f"  {key}: missing on one side")
            continue
        mse = _activation_mse(snap_o[key].cpu(), snap_t[key].cpu())
        print(f"  {key}: mse={mse:.6e}")

    torch.set_default_dtype(prev_dt)


@torch.inference_mode()
def _stream_generate(model, input_ids, tokenizer, max_new_tokens, actual_lens=None):
    tokens, actual_lens = model._normalize_chat_prompt(
        input_ids, actual_lens=actual_lens
    )
    tokens = tokens.clone().to(model.device)
    actual_lens = actual_lens.to(model.device)
    concat_mode = actual_lens.shape[0] > 1 and tokens.shape[0] == 1
    num_seqs = actual_lens.shape[0] if concat_mode else tokens.shape[0]

    if model.need_malloc_kv:
        model._allocate_kv_cache(num_blocks=256, block_size=64)
    model._reset_runtime_state()

    prev_pos = 0
    finished = torch.zeros(num_seqs, dtype=torch.bool, device=model.device)

    completion_ids = [[] for _ in range(num_seqs)]
    printed_text = ["" for _ in range(num_seqs)]

    for _step in range(max_new_tokens):
        if concat_mode:
            if prev_pos == 0:
                step_input = tokens
                step_start_pos = 0
            else:
                step_input = tokens[:, -num_seqs:]
                step_start_pos = 1
        else:
            step_input = tokens[:, prev_pos:]
            step_start_pos = prev_pos

        logits, next_token, *_ = model.forward(
            step_input,
            step_start_pos,
            actual_lens=actual_lens,
        )
        nt = next_token.to(torch.long)

        if concat_mode:
            tokens = torch.cat([tokens, nt.reshape(1, -1)], dim=1)
        else:
            tokens = torch.cat([tokens, nt], dim=1)
        prev_pos = 1 if concat_mode else (tokens.size(1) - 1)
        actual_lens = actual_lens + 1

        nt_flat = nt.reshape(-1)
        for b in range(num_seqs):
            if not finished[b]:
                token_id = int(nt_flat[b].item())
                if token_id == model.eos_token_id:
                    finished[b] = True
                else:
                    completion_ids[b].append(token_id)
                    current_text = tokenizer.decode(
                        completion_ids[b], skip_special_tokens=False
                    )
                    delta = current_text[len(printed_text[b]) :]
                    if delta:
                        if num_seqs > 1:
                            sys.stdout.write(f"[{b}] {delta}")
                        else:
                            sys.stdout.write(delta)
                        sys.stdout.flush()
                        printed_text[b] = current_text

        if finished.all():
            break

    sys.stdout.write("\n")
    sys.stdout.flush()
    return completion_ids


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test DeepSeek V4 model")
    parser.add_argument(
        "--use-tx-ops", action="store_true", help="Use local torch_mlir implementation"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="/login_home/infer/safe_tensors/Deepseek-v4-Flash",
        help="Path to model",
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=1,
        help="Number of transformer layers to run (default: 1)",
    )
    parser.add_argument(
        "--index-topk",
        type=int,
        default=0,
        help="Number of index top_k (default: 0)",
    )
    parser.add_argument(
        "--target-layer",
        type=int,
        default=None,
        help="If set, run only this single layer (0-indexed) and load its "
        "weights from the checkpoint. Mirrors the export script's "
        "--target-layer; only supported by the tx-ops variant.",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Stream decoded text to stdout as tokens are generated",
    )
    parser.add_argument(
        "--tp-size",
        type=int,
        default=1,
        help="Tensor parallel size passed to the model (default: 1)",
    )
    parser.add_argument("--max-new-tokens", type=int, default=10)
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Single prompt (user message). If set, --prompts is ignored.",
    )
    parser.add_argument(
        "--prompts",
        type=str,
        nargs="+",
        default=["明天天气怎么样呀？"],
        help="Multiple prompts for batch inference",
    )
    parser.add_argument(
        "--prompt-length",
        type=int,
        default=None,
        help="Target prompt length in tokens. If set, each prompt's token IDs "
        "will be repeated or truncated to match this length exactly.",
    )
    parser.add_argument(
        "--no-chat-template",
        action="store_true",
        help="Encode prompt with tokenizer only (reference --no-chat-template)",
    )
    parser.add_argument(
        "--compare-tx-open",
        action="store_true",
        help="Load both open reference and tx-ops models; print per-module activation MSE",
    )
    parser.add_argument(
        "--input-tokens",
        type=str,
        default=None,
        help="Path to a .pt file containing input token ids. If set, --prompt and --prompts are ignored.",
    )
    parser.add_argument(
        "--shared-expert-use-packed-experts",
        action="store_true",
        help="Use PackedExperts for shared_expert in quant mode (default: Expert)",
    )
    parser.add_argument(
        "--mtp",
        action="store_true",
        help="use mtp",
    )
    parser.add_argument(
        "--use-non-interleaved-rope",
        action="store_true",
        help="Use non-interleaved (half-half) rope format; reorders weights at load time and passes none_interleaved_en to the rope op",
    )
    parser.add_argument(
        "--dump",
        action="store_true",
        help="Enable dumper with auto-step. Each forward() call creates a numbered "
        "directory: dumps/cpu/<model_name>/step00000/, step00001/, ... "
        "(step numbers reset on each generate() call)",
    )
    args = parser.parse_args()

    # Determine prompts (skip if --input-tokens is set)
    if args.input_tokens is not None:
        prompts = None
    elif args.prompt is not None:
        prompts = [args.prompt]
    elif args.prompts is not None:
        prompts = args.prompts
    else:
        prompts = ["你是谁？"]

    print("Has GPU:", has_gpu())
    device = "cuda" if has_gpu() else "cpu"
    print(f"Using device: {device}")

    try:
        if not os.path.exists(args.model_path):
            raise ValueError(
                f"Model path '{args.model_path}' not found. Please provide a valid model path using --model-path."
            )

        if args.use_tx_ops:
            from torch_mlir.model.deepseek_v4_model import DeepseekV4ForCausalLM

            model_variant = "tx_ops"
        else:
            from torch_mlir.model.deepseek_v4_model_open import DeepseekV4ForCausalLM

            model_variant = "open"

        with open(os.path.join(args.model_path, "config.json")) as f:
            config_dict = json.load(f)
        config = SimpleNamespace(**config_dict)
        if not hasattr(config, "eos_token_id"):
            config.eos_token_id = 1
        model_dtype = get_model_dtype(config)
        config.index_topk = args.index_topk if args.index_topk > 0 else 0
        config.mtp = args.mtp
        config.use_non_interleaved_rope = args.use_non_interleaved_rope
        torch.manual_seed(33377335)
        torch.set_num_threads(8)

        if args.input_tokens is not None:
            # Load input tokens from a .pt file
            input_tensor = torch.load(
                args.input_tokens, map_location="cpu", weights_only=True
            )
            if input_tensor.dim() == 1:
                input_tensor = input_tensor.unsqueeze(0)  # [seq_len] -> [1, seq_len]
            batch_size = input_tensor.size(0)
            all_prompt_ids = [input_tensor[i].tolist() for i in range(batch_size)]
            tokenizer = None  # no text decoding when loading raw tokens
            print(
                f"Loaded input tokens from {args.input_tokens}: shape={input_tensor.shape}"
            )
            for i, ids in enumerate(all_prompt_ids):
                print(f"  Prompt[{i}] token count: {len(ids)}")
        else:
            use_chat = not args.no_chat_template
            print(f"Number of prompts: {len(prompts)}")
            for i, p in enumerate(prompts):
                print(f"  Prompt[{i}]: {p!r}")

            # Encode each prompt individually
            try:
                all_prompt_ids = [
                    encode_prompt_like_upstream(args.model_path, p, use_chat)
                    for p in prompts
                ]
                tokenizer = AutoTokenizer.from_pretrained(args.model_path)
                if (
                    tokenizer.pad_token_id is None
                    and tokenizer.eos_token_id is not None
                ):
                    tokenizer.pad_token = tokenizer.eos_token
                for i, ids in enumerate(all_prompt_ids):
                    print(f"  Prompt[{i}] token count: {len(ids)}")

                if args.prompt_length is not None:
                    for i in range(len(all_prompt_ids)):
                        ids = all_prompt_ids[i]
                        if len(ids) < args.prompt_length:
                            repeats = (args.prompt_length + len(ids) - 1) // len(ids)
                            ids = (ids * repeats)[: args.prompt_length]
                        else:
                            ids = ids[: args.prompt_length]
                        all_prompt_ids[i] = ids
                    print(f"Adjusted prompts to length {args.prompt_length} tokens")
                    for i, ids in enumerate(all_prompt_ids):
                        print(f"  Prompt[{i}] adjusted token count: {len(ids)}")
            except Exception:
                tokenizer = None
                all_prompt_ids = [[1, 2, 3, 4]]
                print("Tokenizer load fallback: use dummy token ids [[1, 2, 3, 4]]")

        if args.compare_tx_open:
            first_input = torch.tensor(
                [all_prompt_ids[0]], dtype=torch.long, device=device
            )
            compare_tx_open_modules(
                config,
                args.model_path,
                device,
                model_dtype,
                first_input,
                args.num_layers,
                args.tp_size,
                shared_expert_use_packed_experts=args.shared_expert_use_packed_experts,
            )
            print("Compare done.")
            sys.exit(0)

        batch_size = len(all_prompt_ids)
        print(
            f"Using {model_variant} torch_mlir implementation (DeepseekV4ForCausalLM)..."
        )
        print(f"TP size: {args.tp_size}, batch_size: {batch_size}")
        if args.target_layer is not None:
            print(f"Target layer: {args.target_layer} (single-layer mode)")
        torch.set_default_dtype(model_dtype)
        causal_kwargs = dict(
            device=device,
            load_weights=True,
            torch_dtype=model_dtype,
            num_layers=args.num_layers,
            tp_size=args.tp_size,
            max_batch_size=batch_size,
            shared_expert_use_packed_experts=args.shared_expert_use_packed_experts,
            dump_auto_step=args.dump or None,
        )
        if args.target_layer is not None:
            if not args.use_tx_ops:
                raise ValueError("--target-layer is only supported with --use-tx-ops")
            causal_kwargs["target_layer"] = args.target_layer
        model = DeepseekV4ForCausalLM(
            config,
            args.model_path,
            **causal_kwargs,
        ).to(device)
        model.eval()

        # Concatenate all prompts into single [1, total_len] tensor (right-padding-free)
        actual_lens = torch.tensor(
            [len(ids) for ids in all_prompt_ids], dtype=torch.long, device=device
        )
        concat_ids = []
        for ids in all_prompt_ids:
            concat_ids.extend(ids)
        batched_input = torch.tensor([concat_ids], dtype=torch.long, device=device)
        print(
            f"Concatenated input shape: {batched_input.shape} (total_tokens={len(concat_ids)})"
        )

        # Single parallel forward/generate call
        # generate() 内部已调用 _reset_runtime_state()，此处不再需要
        model.need_malloc_kv = True

        if tokenizer is not None:
            if args.stream:
                print("Completion(stream parallel): ")
                completion_ids = _stream_generate(
                    model,
                    batched_input,
                    tokenizer,
                    args.max_new_tokens,
                    actual_lens=actual_lens,
                )
                if tokenizer.eos_token_id is not None:
                    completion_ids = [
                        c + [tokenizer.eos_token_id] for c in completion_ids
                    ]
                for b, cids in enumerate(completion_ids):
                    tag = f"[{b}] " if batch_size > 1 else ""
                    print(f"{tag}Token IDs: {cids}")
                    output_text = tokenizer.decode(cids, skip_special_tokens=False)
                    print(f"{tag}Completion: {output_text}")
            else:
                output_ids = model.generate(
                    batched_input,
                    max_new_tokens=args.max_new_tokens,
                    use_cache=True,
                    do_sample=False,
                    actual_lens=actual_lens,
                )
                total_prompt_len = sum(len(ids) for ids in all_prompt_ids)
                for b in range(batch_size):
                    tag = f"[{b}] " if batch_size > 1 else ""
                    prompt_len = len(all_prompt_ids[b])
                    if batch_size > 1:
                        cids = output_ids[
                            0, total_prompt_len + b :: batch_size
                        ].tolist()
                    else:
                        cids = output_ids[0, total_prompt_len:].tolist()
                    print(f"{tag}Token IDs: {cids}")
                    output_text = tokenizer.decode(cids, skip_special_tokens=False)
                    print(f"{tag}Completion: {output_text}")
        else:
            output_ids = model.generate(
                batched_input,
                max_new_tokens=args.max_new_tokens,
                use_cache=True,
                do_sample=False,
                actual_lens=actual_lens,
            )
            for b in range(batch_size):
                print(f"[{b}] Output IDs: {output_ids[b].tolist()}")
        print("Test passed!")

    except Exception as e:
        print(f"Test failed with error: {e}")
        import traceback

        traceback.print_exc()
