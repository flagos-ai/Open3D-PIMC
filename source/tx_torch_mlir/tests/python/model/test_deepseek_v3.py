import torch
import os
import argparse
from transformers import (
    AutoConfig,
    AutoTokenizer,
    DeepseekV3Config,
)


def has_gpu():
    if not torch.cuda.is_available():
        return False
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test DeepSeek V3 model")
    parser.add_argument(
        "--use-tx-ops", action="store_true", help="Use custom tx_ops implementation"
    )
    parser.add_argument("--model-path", type=str, default=None, help="Path to model")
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
            inputs = tokenizer(text, return_tensors="pt").to(device)
            input_ids = inputs.input_ids
            print(f"Input: {text}")
        else:
            raise ValueError(
                f"Model path '{model_path}' not found or not provided. Please provide a valid model path using --model-path."
            )

        # Load Model based on arguments
        if args.use_tx_ops:
            from torch_mlir.model.deepseek_v3_model import DeepseekV3ForCausalLM

            print("Using tx_ops implementation (DeepseekV3ForCausalLM)...")
            torch.set_default_dtype(torch.bfloat16)
            # Note: load_weights=True by default, requires actual weight files
            model = DeepseekV3ForCausalLM(
                config, model_path, device=device, load_weights=load_weights
            ).to(device)

            # Generate
            # We use our wrapper's generate method
            print("Running generation with tx_ops...")
            output_ids = model.generate(input_ids, max_new_tokens=10)

        else:
            from transformers import DeepseekV3ForCausalLM

            print("Using transformers implementation (AutoModelForCausalLM)...")
            if os.path.exists(model_path):
                model = DeepseekV3ForCausalLM.from_pretrained(
                    model_path, trust_remote_code=True, torch_dtype=torch.bfloat16
                ).to(device)
            else:
                # Try initializing from config if path doesn't exist (for testing)
                # Note: This might fail if the model code is not in transformers library but requires remote code
                try:
                    print("Initializing transformers model from config (no weights)...")
                    model = DeepseekV3ForCausalLM.from_config(
                        config, trust_remote_code=True
                    ).to(device)
                except Exception as e:
                    print(f"Failed to initialize transformers model from config: {e}")
                    raise e

            print("Running generation with transformers...")
            # Disable cache to avoid 'DynamicCache' object has no attribute 'seen_tokens' error
            # in some transformers versions with this model code.
            output_ids = model.generate(
                input_ids, max_new_tokens=10, use_cache=False, do_sample=False
            )

        if os.path.exists(model_path):
            # Decode
            output_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
            print(f"Output: {output_text}")
        else:
            print("Generated IDs:", output_ids)
            print("Output shape:", output_ids.shape)

        print("Test passed!")

    except Exception as e:
        print(f"Test failed with error: {e}")
        import traceback

        traceback.print_exc()
