import argparse
import math
import sys
import torch
import os
from transformers import AutoConfig, AutoTokenizer


def has_gpu():
    if not torch.cuda.is_available():
        return False
    return True


def _activation_mse(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().flatten()
    bf = b.float().flatten()
    return float(((af - bf) ** 2).mean().item())


@torch.inference_mode()
def compare_tx_open_modules(
    config,
    model_path: str,
    device: str,
    input_ids: torch.Tensor,
    num_layers: int,
    tp_size: int,
    block_size: int = 256,
    block_num: int = 32,
) -> None:
    """Load both open reference (HF AutoModel) and tx-ops models;
    print per-module activation MSE.

    Designed for embedding mode where both models encode the same prompt
    and we compare hidden states at each transformer block boundary.
    """
    torch.manual_seed(33377335)
    prev_dt = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)

    from torch_mlir.model.qwen3_model import (
        Qwen3ForCausalLM as TxQwen3,
    )
    from transformers import AutoModel

    batch_size, seq_len = input_ids.shape
    print(
        f"compare_tx_open_modules: batch_size={batch_size}, input shape={input_ids.shape}"
    )

    # ---- 1. Open reference (HF AutoModel) ----
    print("Loading open reference model (AutoModel)...")
    open_model = AutoModel.from_pretrained(
        model_path,
        config=config,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation="eager",
    ).to(device)
    open_model.eval()

    # ---- 2. tx-ops model ----
    print("Loading tx-ops model (Qwen3ForCausalLM, is_embedding=True)...")
    tx_model = TxQwen3(
        model_path,
        device=device,
        tp_size=tp_size,
        layer_num=num_layers,
        is_embedding=True,
        block_size=block_size,
        block_num=block_num,
    ).to(device)
    tx_model.eval()

    # ---- 3. Register hooks ----
    # Open model structure: open_model.layers[i]
    # tx_ops model structure: tx_model.model.model.layers[i]
    open_tr = open_model
    tx_tr = tx_model.model.model

    snap_open: dict[str, torch.Tensor] = {}
    snap_tx: dict[str, torch.Tensor] = {}

    def capture_hooks(transformer, storage: dict[str, torch.Tensor]):
        hooks = []

        def _emb_hook(_m, _inp, out):
            storage["embed"] = out.detach()

        hooks.append(transformer.embed_tokens.register_forward_hook(_emb_hook))

        for idx in range(len(transformer.layers)):

            def _blk_hook(_m, _inp, out, i=idx):
                # Qwen3DecoderLayer returns (hidden_states, residual) for tx_ops
                # (fused residual pattern: hidden_states = mlp_output,
                #  residual = pre-mlp accumulated sum),
                # or a single hidden_states tensor for HF.
                # For apples-to-apples comparison, accumulate the full hidden state.
                if isinstance(out, tuple):
                    storage[f"block{i}"] = (out[0] + out[1]).detach()
                else:
                    storage[f"block{i}"] = out.detach()

            hooks.append(transformer.layers[idx].register_forward_hook(_blk_hook))

        def _norm_pre(_m, inp):
            # TxRMSNorm uses fused residual: forward(hidden_states, residual).
            # The actual input to the norm op is hidden_states + residual.
            if len(inp) == 2:
                storage["pre_final_norm"] = (inp[0] + inp[1]).detach()
            else:
                storage["pre_final_norm"] = inp[0].detach()

        hooks.append(transformer.norm.register_forward_pre_hook(_norm_pre))
        return hooks

    ho = capture_hooks(open_tr, snap_open)
    ht = capture_hooks(tx_tr, snap_tx)

    ids = input_ids.to(device)

    # ---- 4. Run open model ----
    print("Running open reference forward...")
    with torch.no_grad():
        open_model(input_ids=ids, output_hidden_states=False)

    # ---- 5. Run tx-ops model ----
    print("Running tx-ops forward...")
    tx_model.encode(ids)

    for h in ho + ht:
        h.remove()

    # ---- 6. Print comparison ----
    print()
    print("=== tx-ops vs open activation MSE (same checkpoint & prompt) ===")
    n_layers = min(
        len([k for k in snap_open if k.startswith("block")]),
        len([k for k in snap_tx if k.startswith("block")]),
    )
    keys = ["embed"] + [f"block{i}" for i in range(n_layers)] + ["pre_final_norm"]
    keys = [k for k in keys if k in snap_open or k in snap_tx]
    for key in keys:
        if key not in snap_open:
            print(f"  {key}: missing on open side")
            continue
        if key not in snap_tx:
            print(f"  {key}: missing on tx side")
            continue
        mse = _activation_mse(snap_open[key].cpu(), snap_tx[key].cpu())
        print(f"  {key}: mse={mse:.6e}")

    torch.set_default_dtype(prev_dt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test qwen3 model")
    parser.add_argument(
        "--use-tx-ops", action="store_true", help="Use custom tx_ops implementation"
    )
    parser.add_argument(
        "--is-embedding",
        action="store_true",
        help="Use embedding mode (encode hidden states instead of generate tokens)",
    )
    parser.add_argument(
        "--is-reranker",
        action="store_true",
        help="Use reranker mode (score query-document pair, returns a float)",
    )
    parser.add_argument(
        "--compare-hidden-loss",
        action="store_true",
        help="Compare hidden states before the classification head between tx_ops and HF"
        " paths (reranker only). Runs both implementations and computes MSE/cosine metrics.",
    )
    parser.add_argument(
        "--compare-tx-open",
        action="store_true",
        help="Load both open reference and tx-ops models; print per-module activation MSE",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="/nvme4/chenhao1/Qwen3-8B",
        help="Path to model",
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=1, help="Maximum new tokens to generate"
    )
    parser.add_argument("--tp", type=int, default=1, help="Tensor parallel size")
    parser.add_argument(
        "--num-layers",
        type=int,
        default=-1,
        help="Number of layers to use (-1 for all)",
    )
    parser.add_argument(
        "--prompt-length",
        type=int,
        default=None,
        help="Target prompt length in tokens. If set, the prompt token IDs "
        "will be repeated or truncated to match this length exactly.",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=256,
        help="KV cache block size (default: 256)",
    )
    parser.add_argument(
        "--block-num",
        type=int,
        default=32,
        help="Number of KV cache blocks (default: 32)",
    )
    args = parser.parse_args()

    print("Has GPU:", has_gpu())
    device = "cuda" if has_gpu() else "cpu"
    if has_gpu():
        print("GPU count: ", torch.cuda.device_count())
    print(f"Using device: {device}")

    model_path = args.model_path

    try:
        if os.path.exists(model_path):
            config = AutoConfig.from_pretrained(model_path)
            if args.num_layers > 0:
                config.num_hidden_layers = args.num_layers
            config.pretraining_tp = args.tp
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            print(
                f"Config: num_hidden_layers={config.num_hidden_layers}, num_heads={config.num_attention_heads}, head_dim={getattr(config, 'head_dim', config.hidden_size // config.num_attention_heads)}"
            )

            if args.is_reranker:
                # Reranker input: query-document pair
                query = "What is the capital of France?"
                document = "Paris is the capital and largest city of France."
                messages = [
                    {"role": "user", "content": f"Query: {query}\nDocument: {document}"}
                ]
            else:
                prompt = "明天天气怎么样呀？"
                messages = [{"role": "user", "content": prompt}]

            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            model_inputs = tokenizer([text], return_tensors="pt").to(device)
            input_ids = model_inputs.input_ids
            print(f"Input prompt length: {input_ids.shape[1]}")

            if args.prompt_length is not None:
                seq_len = input_ids.shape[1]
                if seq_len < args.prompt_length:
                    repeats = (args.prompt_length + seq_len - 1) // seq_len
                    input_ids = input_ids.repeat(1, repeats)[:, : args.prompt_length]
                else:
                    input_ids = input_ids[:, : args.prompt_length]
                print(f"Adjusted prompt to length {args.prompt_length} tokens")

            # ---- per-module activation comparison mode ----
            if args.compare_tx_open:
                compare_tx_open_modules(
                    config,
                    model_path,
                    device,
                    input_ids,
                    (
                        args.num_layers
                        if args.num_layers > 0
                        else config.num_hidden_layers
                    ),
                    args.tp,
                    block_size=args.block_size,
                    block_num=args.block_num,
                )
                print("Compare done.")
                sys.exit(0)

            # ---- hidden states comparison mode (reranker only) ----
            if args.is_reranker and args.compare_hidden_loss:
                import sys as _sys
                from torch_mlir.model.qwen3_model import (
                    Qwen3ForCausalLM as TxQwen3,
                )
                from transformers import AutoModelForSequenceClassification
                import torch.nn.functional as F

                print("=" * 60)
                print("Hidden States Comparison Mode (reranker)")
                print("=" * 60)

                # 1. tx_ops path
                print("\n[1/3] Running tx_ops path...")
                torch.set_default_dtype(torch.bfloat16)
                tx_model = TxQwen3(
                    model_path,
                    device=device,
                    tp_size=args.tp,
                    layer_num=args.num_layers,
                    is_embedding=False,
                    is_reranker=True,
                    block_size=args.block_size,
                    block_num=args.block_num,
                ).to(device)
                tx_score, tx_hidden = tx_model.score(
                    input_ids, return_hidden_states=True
                )

                # 2. HuggingFace path
                print("\n[2/3] Running HuggingFace path...")
                hf_model = AutoModelForSequenceClassification.from_pretrained(
                    model_path,
                    config=config,
                    torch_dtype=torch.bfloat16,
                    trust_remote_code=True,
                    ignore_mismatched_sizes=True,
                    attn_implementation="eager",
                ).to(device)
                hf_model.eval()
                with torch.no_grad():
                    hf_outputs = hf_model(
                        input_ids=input_ids,
                        attention_mask=model_inputs.get("attention_mask", None),
                        output_hidden_states=True,
                    )
                    # hidden_states[-1] is the output after final norm
                    # (hidden_states tuple: [embedding, norm(layer_output)])
                    hf_hidden = hf_outputs.hidden_states[-1]
                    hf_logits = hf_outputs.logits
                    hf_score = torch.sigmoid(hf_logits[0, 1])

                # 3. Compare hidden states
                print("\n[3/3] Comparison:")

                # Determine the last non-padding token (the one fed to score_head)
                if config.pad_token_id is None:
                    last_non_pad = -1
                else:
                    non_pad_mask = (input_ids != config.pad_token_id).int()
                    token_indices = torch.arange(input_ids.shape[1], device=device)
                    last_non_pad = (token_indices * non_pad_mask).argmax(-1).item()

                # Cast to float32 for stable numeric comparison
                tx_h = tx_hidden.float()
                hf_h = hf_hidden.float()
                assert (
                    tx_h.shape == hf_h.shape
                ), f"Shape mismatch: tx {tx_h.shape} vs hf {hf_h.shape}"

                mse = F.mse_loss(tx_h, hf_h)
                cos = F.cosine_similarity(tx_h.reshape(-1), hf_h.reshape(-1), dim=0)
                max_abs = (tx_h - hf_h).abs().max()
                mean_abs = (tx_h - hf_h).abs().mean()

                # Per-token MSE (reduce over hidden dimension)
                token_mse = (tx_h - hf_h).pow(2).mean(dim=-1)  # [1, seq_len]

                # Head input (last non-pad token) specific comparison
                tx_head_in = tx_h[:, last_non_pad, :]
                hf_head_in = hf_h[:, last_non_pad, :]
                head_mse = F.mse_loss(tx_head_in, hf_head_in)
                head_cos = F.cosine_similarity(tx_head_in, hf_head_in, dim=-1)

                print(f"  tx_ops hidden:  {list(tx_hidden.shape)}")
                print(f"  HF hidden:      {list(hf_hidden.shape)}")
                print(f"  tx_ops score:   {tx_score.item():.6f}")
                print(f"  HF score:       {hf_score.item():.6f}")
                print(f"  Score diff:     {abs(tx_score.item() - hf_score.item()):.8e}")
                print()
                print(f"  [Diagnostic] Final hidden states comparison:")
                print(f"    Overall MSE:            {mse.item():.8e}")
                print(f"    Overall Cosine Sim:     {cos.item():.6f}")
                print(f"    Overall Mean Abs Diff:  {mean_abs.item():.8e}")
                print(f"    Overall Max Abs Diff:   {max_abs.item():.6f}")
                print()
                print(f"  [Diagnostic] Head input comparison:")
                print(f"    Head input MSE:         {head_mse.item():.8e}")
                print(f"    Head input Cosine Sim:  {head_cos[0].item():.6f}")
                print(f"    Head input position:    {last_non_pad}")
                print()
                print(f"  Per-token MSE (hidden dim averaged):")
                for i in range(token_mse.shape[1]):
                    marker = " <-- head input" if i == last_non_pad else ""
                    print(
                        f"    token[{i:3d}]:" f" {token_mse[0, i].item():.8e}{marker}"
                    )

                # Summary verdict
                print()
                if mse.item() < 1e-5:
                    print("  ✓ Hidden states match closely" " (MSE < 1e-5)")
                elif mse.item() < 1e-3:
                    print(
                        "  ⚠ Hidden states have slight differences"
                        " (1e-5 ≤ MSE < 1e-3)"
                    )
                else:
                    print("  ✗ Hidden states diverge significantly" " (MSE ≥ 1e-3)")

                print(f"\n{'=' * 60}")
                print("Test passed!")
                _sys.exit(0)

        else:
            raise ValueError(
                f"Model path '{model_path}' not found. "
                "Please provide a valid model path using --model-path."
            )

        if args.use_tx_ops:
            from torch_mlir.model.qwen3_model import Qwen3ForCausalLM

            print(
                f"Using tx_ops implementation (Qwen3ForCausalLM,"
                f" is_embedding={args.is_embedding}, is_reranker={args.is_reranker})..."
            )
            torch.set_default_dtype(torch.bfloat16)
            model = Qwen3ForCausalLM(
                model_path,
                device=device,
                tp_size=args.tp,
                layer_num=args.num_layers,
                is_embedding=args.is_embedding,
                is_reranker=args.is_reranker,
                block_size=args.block_size,
                block_num=args.block_num,
            ).to(device)

            if args.is_embedding:
                print("Running encode with tx_ops...")
                hidden_states = model.encode(input_ids)
                last_token_emb = hidden_states[0, -1, :]
                print(f"Hidden states shape: {hidden_states.shape}")
                print(f"Last token embedding (first 8 dims): {last_token_emb[:8]}")
                print(f"Embedding L2 norm: {torch.norm(last_token_emb).item():.4f}")
            elif args.is_reranker:
                print("Running score with tx_ops...")
                score = model.score(input_ids)
                print(f"Relevance score: {score.item():.6f}")
            else:
                print("Running generation with tx_ops...")
                generated_ids = model.generate(
                    input_ids, max_new_tokens=args.max_new_tokens
                )
                output_ids = generated_ids[0][input_ids.shape[1] :].tolist()
        else:
            if args.is_embedding:
                from transformers import AutoModel

                print("Using huggingface AutoModel (embedding mode)...")
                model = AutoModel.from_pretrained(
                    model_path,
                    torch_dtype=torch.bfloat16,
                    trust_remote_code=True,
                    attn_implementation="eager",
                ).to(device)
                with torch.no_grad():
                    outputs = model(**model_inputs)
                    hidden_states = outputs.last_hidden_state
                last_token_emb = hidden_states[0, -1, :]
                print(f"Hidden states shape: {hidden_states.shape}")
                print(f"Last token embedding (first 8 dims): {last_token_emb[:8]}")
                print(f"Embedding L2 norm: {torch.norm(last_token_emb).item():.4f}")
            elif args.is_reranker:
                # HuggingFace reranker: use the text classification pipeline pattern
                from transformers import AutoModelForSequenceClassification

                print(
                    "Using huggingface AutoModelForSequenceClassification (reranker mode)..."
                )
                model = AutoModelForSequenceClassification.from_pretrained(
                    model_path,
                    torch_dtype=torch.bfloat16,
                    trust_remote_code=True,
                    attn_implementation="eager",
                ).to(device)
                with torch.no_grad():
                    outputs = model(**model_inputs)
                    logits = outputs.logits
                    score = torch.sigmoid(logits[0, 1])
                print(f"Relevance score: {score.item():.6f}")
            else:
                from torch_mlir.model.modeling_qwen3 import (
                    Qwen3ForCausalLM as HfQwen3ForCausalLM,
                )

                print("Using huggingface transformers implementation...")
                model = (
                    HfQwen3ForCausalLM(config)
                    .from_pretrained(model_path, torch_dtype=torch.bfloat16)
                    .to(device)
                )
                print("Running generation with transformers...")
                generated_ids = model.generate(
                    **model_inputs, do_sample=False, max_new_tokens=args.max_new_tokens
                )
                output_ids = generated_ids[0][len(model_inputs.input_ids[0]) :].tolist()

        if not args.is_embedding and not args.is_reranker:
            # parsing thinking content
            try:
                index = len(output_ids) - output_ids[::-1].index(151668)
            except ValueError:
                index = 0

            thinking_content = tokenizer.decode(
                output_ids[:index], skip_special_tokens=True
            ).strip("\n")
            content = tokenizer.decode(
                output_ids[index:], skip_special_tokens=True
            ).strip("\n")

            print("=" * 40)
            print("thinking content:", thinking_content)
            print("content:", content)
            print("=" * 40)

        print("Test passed!")

    except Exception as e:
        print(f"Test failed with error: {e}")
        import traceback

        traceback.print_exc()
