import torch
import os
import sys
import argparse
from transformers import (
    AutoConfig,
    AutoTokenizer,
)


def has_gpu():
    if not torch.cuda.is_available():
        return False
    return True

def apply_rotary_pos_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
):
    # Interleaved (GPT-J style): (x[0], x[1]), (x[2], x[3]), ...
    # RotaryEmbedding outputs cos/sin with repeated halves for NeoX compatibility,
    # while interleaved rotation expects [.., D/2] frequencies.
    cos = cos[..., : x.shape[-1] // 2].unsqueeze(unsqueeze_dim)
    sin = sin[..., : x.shape[-1] // 2].unsqueeze(unsqueeze_dim)
    x1 = x[..., ::2]
    x2 = x[..., 1::2]

    return torch.stack((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).flatten(-2)

def patch_hf_rope(model):
    """Monkey-patch"""
    import sys
    attn_module = None
    for name, module in model.named_modules():
        if module.__class__.__name__ == 'GlmMoeDsaAttention':
            attn_module = sys.modules[module.__class__.__module__]
            break
    if attn_module is not None and hasattr(attn_module, 'apply_rotary_pos_emb'):
        attn_module.apply_rotary_pos_emb = apply_rotary_pos_emb


def encode_prompt_like_upstream(model_path: str, prompt: str, use_chat_template: bool) -> list[int]:
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    if use_chat_template:
        # Try custom encoding module first (same pattern as deepseek_v4)
        encoding_dir = os.path.join(model_path, "encoding")
        if os.path.isdir(encoding_dir):
            encoding_dir = os.path.abspath(encoding_dir)
            if encoding_dir not in sys.path:
                sys.path.insert(0, encoding_dir)
            from encoding_glm5 import encode_messages

            prompt_text = encode_messages([{"role": "user", "content": prompt}])
        elif hasattr(tokenizer, "apply_chat_template"):
            messages = [{"role": "user", "content": prompt}]
            prompt_text = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False
            )
        else:
            prompt_text = prompt
        return tokenizer.encode(prompt_text)
    return tokenizer.encode(prompt)


@torch.inference_mode()
def _stream_generate(model, input_ids, tokenizer, max_new_tokens):
    """Stream decoded text to stdout as tokens are generated.

    Replicates the autoregressive loop from GLM5ForCausalLM.generate() but
    decodes and prints each token as it arrives.
    """
    batch_size, seq_len = input_ids.shape
    assert batch_size == 1, "GLM5 streaming only supports batch_size=1"

    device = model.device
    block_size = 512
    num_blocks = 32

    # Allocate KV cache buffers (same as generate())
    if model.need_malloc_kv:
        model.k_buffer = [
            [torch.zeros(num_blocks + 1, block_size, model.config.qk_rope_head_dim, dtype=torch.bfloat16, device=device)
            for _ in range(model.config.num_hidden_layers)]
        ]
        model.v_buffer = [
            [torch.zeros(num_blocks + 1, block_size, model.config.kv_lora_rank, dtype=torch.bfloat16, device=device)
            for _ in range(model.config.num_hidden_layers)]
        ]
        model.k2_buffer = [
            [torch.zeros(num_blocks + 1, block_size, model.config.index_head_dim, dtype=torch.bfloat16, device=device)
            for _ in range(model.config.num_hidden_layers)]
        ]
        model.need_malloc_kv = False

    seq_lens_tensor = torch.tensor([seq_len], dtype=torch.int64, device=device)
    block_tables = model._build_block_tables(
        batch_size=1, seq_lens=seq_lens_tensor,
        block_size=block_size, num_blocks=num_blocks, device=device,
    )

    current_ids = input_ids.clone().to(device)
    completion_ids = []
    printed_text = ""

    eos_token_id = getattr(model.config, 'eos_token_id', None)
    # eos_token_id may be a single int or a list (e.g. [154820, 154827, 154829])
    def _is_eos(tid: int) -> bool:
        if eos_token_id is None:
            return False
        if isinstance(eos_token_id, list):
            return tid in eos_token_id
        return tid == eos_token_id

    for i in range(max_new_tokens):
        is_prefill = (i == 0)
        if is_prefill:
            curr_input_ids = current_ids
            q_len = curr_input_ids.shape[1]
            total_seq_len = q_len
            positions = torch.arange(q_len, dtype=torch.long, device=device).unsqueeze(1)
            cache_loc = torch.arange(q_len, dtype=torch.long, device=device).unsqueeze(0) + block_size
            model_input_ids = curr_input_ids.view(1, -1)
        else:
            curr_input_ids = current_ids[:, -1:]
            q_len = 1
            total_seq_len = current_ids.shape[1]
            positions = torch.tensor([[total_seq_len - 1]], dtype=torch.long, device=device)
            cache_loc = torch.tensor([[total_seq_len - 1]], dtype=torch.long, device=device) + block_size
            model_input_ids = curr_input_ids.view(1, -1)

        seq_lens_t = torch.tensor([[total_seq_len]], dtype=torch.int64, device=device)
        q_lens = torch.tensor([[q_len]], dtype=torch.int64, device=device)
        last_index = torch.tensor([q_len - 1], dtype=torch.long, device=device)

        logits, token_id, _, _, _ = model.model(
            input_ids=model_input_ids,
            positions=positions,
            block_tables=block_tables,
            seq_lens=seq_lens_t,
            q_lens=q_lens,
            cache_loc=cache_loc,
            k_buffer=model.k_buffer,
            v_buffer=model.v_buffer,
            k2_buffer=model.k2_buffer,
            last_index=last_index,
        )

        current_ids = torch.cat([current_ids, token_id], dim=1)

        # GLM5 may return multiple tokens per step (e.g. 3 tokens); handle each
        step_tokens = token_id.reshape(-1).tolist()
        stopped = False
        for tid in step_tokens:
            tid_int = int(tid)
            if _is_eos(tid_int):
                completion_ids.append(tid_int)
                stopped = True
                break
            completion_ids.append(tid_int)

        if tokenizer is not None:
            current_text = tokenizer.decode(completion_ids, skip_special_tokens=False)
            delta = current_text[len(printed_text):]
            if delta:
                sys.stdout.write(delta)
                sys.stdout.flush()
                printed_text = current_text

        if stopped:
            break

    sys.stdout.write("\n")
    sys.stdout.flush()
    return completion_ids


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test GLM5 model")
    parser.add_argument(
        "--use-tx-ops", action="store_true", help="Use custom tx_ops implementation"
    )
    parser.add_argument("--model-path", type=str, default=None, help="Path to model")
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Stream decoded text to stdout as tokens are generated",
    )
    parser.add_argument(
        "--input-tokens",
        type=str,
        default=None,
        help="Path to a .pt file containing input token ids. If set, --prompt is ignored.",
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=None,
        help="Number of transformer layers to run (default: all layers)",
    )
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument(
        "--no-chat-template",
        action="store_true",
        help="Encode prompt with tokenizer only, without chat template",
    )
    args = parser.parse_args()

    print("Has GPU:", has_gpu())

    model_path = args.model_path

    device = "cuda" if has_gpu() else "cpu"
    print(f"Using device: {device}")

    try:
        if os.path.exists(model_path):
            # Load Config
            config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
            load_weights = True

            if args.input_tokens is not None:
                # Load input tokens from a .pt file
                input_tensor = torch.load(args.input_tokens, map_location="cpu", weights_only=True)
                if input_tensor.dim() == 1:
                    input_tensor = input_tensor.unsqueeze(0)  # [seq_len] -> [1, seq_len]
                input_ids = input_tensor.to(device)
                tokenizer = None  # no text decoding when loading raw tokens
                print(f"Loaded input tokens from {args.input_tokens}: shape={input_tensor.shape}")
                print(f"  Token count: {input_ids.shape[1]}")
            else:
                tokenizer = AutoTokenizer.from_pretrained(
                    model_path, trust_remote_code=True
                )
                if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
                    tokenizer.pad_token = tokenizer.eos_token
                use_chat = not args.no_chat_template
                text = "明天天气怎么样呀？"
                all_prompt_ids = encode_prompt_like_upstream(model_path, text, use_chat)
                input_ids = torch.tensor([all_prompt_ids], dtype=torch.long).to(device)
                print(f"Input: {text}")
                print(f"  Chat template: {use_chat}")
                print(f"  Token count: {input_ids.shape[1]}")
        else:
            raise ValueError(
                f"Model path '{model_path}' not found or not provided. Please provide a valid model path using --model-path."
            )

        # Load Model based on arguments
        if args.use_tx_ops:
            from torch_mlir.model.glm5_model import GLM5ForCausalLM

            print("Using tx_ops implementation (GLM5ForCausalLM)...")
            torch.set_default_dtype(torch.bfloat16)
            model = GLM5ForCausalLM(
                config, model_path, device=device, load_weights=load_weights,
                num_layers=args.num_layers,
            ).to(device)

            if tokenizer is not None and args.stream:
                # Stream decoded text token-by-token
                print("Completion (stream): ", end="")
                completion_ids = _stream_generate(
                    model, input_ids, tokenizer, args.max_new_tokens,
                )
                eos_token_id = getattr(model.config, 'eos_token_id', None)
                if eos_token_id is not None:
                    if isinstance(eos_token_id, list):
                        completion_ids.extend(eos_token_id)
                    else:
                        completion_ids.append(eos_token_id)
                print(f"Token IDs: {completion_ids}")
                output_text = tokenizer.decode(completion_ids, skip_special_tokens=False)
                print(f"Completion: {output_text}")
            else:
                print("Running generation with tx_ops...")
                output_ids = model.generate(input_ids, max_new_tokens=args.max_new_tokens)
        else:
            from transformers import GlmMoeDsaForCausalLM
            config._attn_implementation ="eager"
            config._experts_implementation = "eager"
            print("Using transformers implementation (GlmMoeDsaForCausalLM)...")
            if os.path.exists(model_path):
                model = GlmMoeDsaForCausalLM.from_pretrained(
                    model_path, trust_remote_code=True, torch_dtype=torch.bfloat16, config=config
                ).to(device)
                patch_hf_rope(model)
            else:
                try:
                    print("Initializing transformers model from config (no weights)...")
                    model = GlmMoeDsaForCausalLM.from_config(
                        config, trust_remote_code=True
                    ).to(device)
                except Exception as e:
                    print(f"Failed to initialize transformers model from config: {e}")
                    raise e

            if tokenizer is not None and args.stream:
                # Stream decoded text token-by-token (transformers path)
                print("Completion (stream): ", end="")
                from transformers import TextStreamer
                streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=False)
                print("Running generation with transformers (stream)...")
                output_ids = model.generate(
                    input_ids, max_new_tokens=args.max_new_tokens,
                    use_cache=True, do_sample=False,
                    streamer=streamer,
                )
            else:
                print("Running generation with transformers...")
                output_ids = model.generate(
                    input_ids, max_new_tokens=args.max_new_tokens, use_cache=True, do_sample=False
                )

        if tokenizer is not None and not args.stream:
            if os.path.exists(model_path):
                output_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
                print(f"Output: {output_text}")
            else:
                print("Generated IDs:", output_ids)
                print("Output shape:", output_ids.shape)
        elif tokenizer is None:
            print("Generated IDs:", output_ids)
            print("Output shape:", output_ids.shape)

        print("Test passed!")


    except Exception as e:
        print(f"Test failed with error: {e}")
        import traceback

        traceback.print_exc()
