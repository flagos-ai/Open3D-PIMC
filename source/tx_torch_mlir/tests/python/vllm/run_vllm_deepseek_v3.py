# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os

from vllm import LLM, EngineArgs, ModelRegistry
from vllm.utils import FlexibleArgumentParser
from vllm.model_executor.layers.quantization import _CUSTOMIZED_METHOD_TO_QUANT_CONFIG, QUANTIZATION_METHODS

from vllm.model_executor.models.deepseek_v2 import DeepseekV3ForCausalLM

from torch_mlir.model.tx8_quant import TXQuantConfig

# Register `TXQuantConfig` for VLLM to run a quantized model
QUANTIZATION_METHODS.append("tx8quant")
_CUSTOMIZED_METHOD_TO_QUANT_CONFIG["tx8quant"] = TXQuantConfig


def create_parser():
    parser = FlexibleArgumentParser()
    # Add GPU selection argument
    parser.add_argument(
        "--gpu-id",
        type=str,
        default=None,
        help="GPU device ID(s) to use. Can be a single ID (e.g., '0') or comma-separated IDs (e.g., '0,1'). "
             "If not specified, uses all available GPUs or CUDA_VISIBLE_DEVICES."
    )

    parser.add_argument(
        "--use-tx-ops",
        action="store_true",
        help="Use torch_mlir TX ops backend: register and use DeepseekV3ForCausalLM from torch_mlir."
    )

    # Add engine args
    EngineArgs.add_cli_args(parser)
    parser.set_defaults(
        model="/path/to/DeepSeek-V3",
        # Reduce memory usage for partial block verification
        gpu_memory_utilization=0.7,  # Reduce from default 0.9 to 0.7
        max_model_len=4096,  # Limit context length to reduce KV cache memory
        max_num_seqs=2,  # Reduce concurrent sequences
        enforce_eager=True,  # Disable CUDA graphs to save memory
    )
    # Add sampling params
    sampling_group = parser.add_argument_group("Sampling parameters")
    sampling_group.add_argument("--max-tokens", type=int)
    sampling_group.add_argument("--temperature", type=float)
    sampling_group.add_argument("--top-p", type=float)
    sampling_group.add_argument("--top-k", type=int)

    return parser


def _register_models(use_tx_ops: bool) -> None:
    if use_tx_ops:
        from torch_mlir.model.vllm.vllm_deepseek_v3 import DeepseekV3ForCausalLM
        ModelRegistry.register_model("DeepseekV3ForCausalLM", DeepseekV3ForCausalLM)


def main(args: dict):
    # Handle GPU selection
    gpu_id = args.pop("gpu_id", None)
    if gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
        print(f"Setting CUDA_VISIBLE_DEVICES={gpu_id}")

    # 控制是否使用 tx ops
    use_tx_ops: bool = bool(args.pop("use_tx_ops", False))

    # 注册模型（根据 use_tx_ops 决定是否注册 tx 版本）
    _register_models(use_tx_ops)

    # Handle num_layers override for partial block verification
    num_layers = args.pop("num_layers", None)

    # Pop arguments not used by LLM
    max_tokens = args.pop("max_tokens")
    temperature = args.pop("temperature")
    temperature = 0.0  # Force greedy decoding for reproducibility
    top_p = args.pop("top_p")
    top_k = args.pop("top_k")

    # Create an LLM
    llm = LLM(**args)

    # Create a sampling params object
    sampling_params = llm.get_default_sampling_params()
    if max_tokens is not None:
        sampling_params.max_tokens = max_tokens
    if temperature is not None:
        sampling_params.temperature = temperature
    if top_p is not None:
        sampling_params.top_p = top_p

    prompts = [
        "Who are you?",
        "What is the capital of France?",
        "Explain quantum computing in simple terms.",
    ]
    outputs = llm.generate(prompts, sampling_params)
    # Print the outputs.
    print("-" * 50)
    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        print(f"Prompt: {prompt!r}")
        print(f"Generated text: {generated_text!r}")
        print("-" * 50)


if __name__ == "__main__":
    parser = create_parser()
    args: dict = vars(parser.parse_args())
    main(args)
