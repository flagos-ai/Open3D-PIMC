import torch
import os
import argparse
from transformers import (
    AutoConfig,
    AutoTokenizer,
)


# python tests/python/model/test_bailing_moe_v2.py --model-path /qw-tcdata/share/hf/Ling-mini-2.0 --use-tx-ops --tp 1 --num-layers 20 --max-new-tokens 10

def has_gpu():
    if not torch.cuda.is_available():
        return False
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test Bailing Moe V2 model")
    parser.add_argument(
        "--use-tx-ops", action="store_true", help="Use custom tx_ops implementation"
    )
    parser.add_argument("--model-path", type=str, default=None, help="Path to model")
    parser.add_argument("--tp", type=int, default=1, help="set tp size")
    parser.add_argument(
        "--num-layers",
        type=int,
        default=None,
        help="Number of decoder layers to build/run. If None, use config.num_hidden_layers.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=2,
        help="Maximum number of tokens to generate (default: 2).",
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
            tokenizer = AutoTokenizer.from_pretrained(
                model_path, trust_remote_code=True
            )
            text = "Who are you?"
            inputs = tokenizer(text, return_tensors="pt", padding=True).to(device)
            input_ids = inputs.input_ids
            attention_mask = inputs.attention_mask
            print(f"Input: {text}")
        else:
            raise ValueError(
                f"Model path '{model_path}' not found or not provided. Please provide a valid model path using --model-path."
            )

        # Load Model based on arguments
        if args.use_tx_ops:
            from torch_mlir.model.bailing_moe_v2_model import BailingMoeV2ForCausalLM

            print("Using tx_ops implementation (BailingMoeV2ForCausalLM)...")
            torch.set_default_dtype(torch.bfloat16)
            # Note: load_weights=True by default, requires actual weight files
            model = BailingMoeV2ForCausalLM(
                config,
                model_path=model_path,
                device=device,
                tp_size=args.tp,
                num_layers=args.num_layers
            ).to(device)
            model.eval()
            # Generate
            print("Running generation with tx_ops...")
            output_ids = model.generate(input_ids, max_new_tokens=args.max_new_tokens)

        else:
            from transformers import AutoModelForCausalLM

            print("Using transformers implementation (AutoModelForCausalLM)...")
            if os.path.exists(model_path):
                model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    trust_remote_code=True,
                    attn_implementation="eager",
                    torch_dtype=torch.bfloat16,
                ).to(device)
                model.eval()
            else:
                try:
                    print("Initializing transformers model from config (no weights)...")
                    model = AutoModelForCausalLM.from_config(
                        config, trust_remote_code=True
                    ).to(device)
                except Exception as e:
                    print(f"Failed to initialize transformers model from config: {e}")
                    raise e

            print("Running generation with transformers...")
            # Disable cache to avoid 'DynamicCache' object has no attribute 'seen_tokens' error
            # in some transformers versions with this model code.
            output_ids = model.generate(
                input_ids,
                max_new_tokens=args.max_new_tokens,
            )

        if os.path.exists(model_path):
            # Decode
            print("output_ids:\n", output_ids[0].tolist())
            print("new_tokens:\n", output_ids[0][input_ids.shape[-1]:].tolist())
            print("decoded_new:\n", tokenizer.decode(output_ids[0][input_ids.shape[-1]:], skip_special_tokens=True))
            output_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
            print(f"Output:\n {output_text}")
        else:
            print("Generated IDs:\n", output_ids)
            print("Output shape:\n", output_ids.shape)

        print("Test passed!")

    except Exception as e:
        print(f"Test failed with error: {e}")
        import traceback

        traceback.print_exc()
