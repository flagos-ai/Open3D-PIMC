import argparse
import os

import torch
from transformers import AutoConfig, AutoTokenizer


def has_gpu():
    if not torch.cuda.is_available():
        return False
    return True

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test MiniMax M2.5 model")
    parser.add_argument(
        "--use-tx-ops", action="store_true", help="Use local torch_mlir implementation"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="/login_home/infer/safe_tensors/MiniMax-M2.5",
        help="Path to model",
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=62,
        help="Number of transformer layers to export (default: 1)"
    )
    parser.add_argument("--max-new-tokens", type=int, default=10)
    parser.add_argument("--tp", type=int, default=1)
    args = parser.parse_args()

    print("Has GPU:", has_gpu())

    model_path = args.model_path
    device = "cuda" if has_gpu() else "cpu"
    print(f"Using device: {device}")

    try:
        if not os.path.exists(model_path):
            raise ValueError(
                f"Model path '{model_path}' not found. Please provide a valid model path using --model-path."
            )

        config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        if hasattr(config, "_attn_implementation"):
            config._attn_implementation = "eager"

        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token

        text = "Who are you?"
        print(f"Input: {text}")
        inputs = tokenizer(text, return_tensors="pt").to(device)
        # messages = [{"role": "system", "content": "你是一个专业的AI助手，必须始终使用中文回答用户问题，且不要重复回答。"}]
        # messages.append({"role": "user", "content": "明天天气怎么样？"})
        # inputs = tokenizer.apply_chat_template(messages, return_tensors="pt", add_generation_prompt=True).to(device)

        input_ids = inputs.input_ids

        if args.use_tx_ops:
            from torch_mlir.model.minimax_m2_5_model import MiniMaxM2ForCausalLM

            print("Using local torch_mlir implementation (MiniMaxM2ForCausalLM)...")
            torch.set_default_dtype(torch.bfloat16)
            config.num_hidden_layers = args.num_layers
            model = MiniMaxM2ForCausalLM(
                config,
                model_path,
                device=device,
                load_weights=True,
                torch_dtype=torch.bfloat16,
                tp_size=args.tp,
            ).to(device)
        else:
            from transformers import AutoModelForCausalLM

            print("Using transformers implementation (AutoModelForCausalLM)...")
            config.num_hidden_layers = args.num_layers
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                trust_remote_code=True,
                torch_dtype=torch.bfloat16,
                config=config,
            ).to(device)
            model.eval()

        output_ids = model.generate(
            input_ids,
            max_new_tokens=args.max_new_tokens,
            use_cache=True,
            do_sample=False,
        )

        output_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        print(f"Output: {output_text}")
        print("Test passed!")

    except Exception as e:
        print(f"Test failed with error: {e}")
        import traceback

        traceback.print_exc()
