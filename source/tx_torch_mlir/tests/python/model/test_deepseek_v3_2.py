import torch
import os
import argparse
from transformers import (
    AutoConfig,
    AutoTokenizer,
)


def has_gpu():
    if not torch.cuda.is_available():
        return False
    return True

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test DeepSeek V3.2 model")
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
            # config.num_hidden_layers = 1
            load_weights = True
            tokenizer = AutoTokenizer.from_pretrained(
                model_path, trust_remote_code=True
            )
            # messages =[
            #     {"role": "user", "content": "Who are you?"},
            # ]
            # inputs =tokenizer.apply_chat_template(
            #     messages,
            #     add_generation_prompt=True,
            #     tokenize=True,
            #     return_dict=True,
            #     return_tensors="pt"
            # ).to(device)
            text = "Who are you?"
            inputs = tokenizer(text, return_tensors="pt").to(device)
            input_ids = inputs.input_ids
            # print(f"Input: {messages}")
            print(f"Input: {text}")
        else:
            raise ValueError(
                f"Model path '{model_path}' not found or not provided. Please provide a valid model path using --model-path."
            )

        # Load Model based on arguments
        if args.use_tx_ops:
            from torch_mlir.model.glm5_model import GLM5ForCausalLM

            print("Using DeepSeek-V3.2 tx_ops implementation (reuse GLM5ForCausalLM)...")
            torch.set_default_dtype(torch.bfloat16)
            # Note: load_weights=True by default, requires actual weight files
            model = GLM5ForCausalLM(
                config, model_path, device=device, load_weights=load_weights
            ).to(device)

            # Generate
            # We use our wrapper's generate method
            print("Running generation with tx_ops...")
            output_ids = model.generate(input_ids, max_new_tokens=10)
        else:
            print("Running generation with transformers...")
            # Disable cache to avoid 'DynamicCache' object has no attribute 'seen_tokens' error
            # in some transformers versions with this model code.
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(model_path,trust_remote_code=True, torch_dtype=torch.bfloat16).to(device)
            output_ids = model.generate(
                input_ids, max_new_tokens=10, use_cache=True, do_sample=False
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
