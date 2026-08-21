#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run DeepSeek V3/R1 model with SGLang

This script supports two modes:
1. Standard mode: Uses SGLang's built-in DeepSeek support (default)
2. TX ops mode: Uses custom TX ops implementation (--use-tx-ops)

Usage:
  # Standard mode (default)
  python run_sgl_deepseek_v3.py --gpu-id 7 --model-path /path/to/model

  # TX ops mode
  python run_sgl_deepseek_v3.py --gpu-id 7 --model-path /path/to/model --use-tx-ops
"""

import argparse
import dataclasses
import asyncio
import os
import sys
from functools import lru_cache

# IMPORTANT: Set CUDA_VISIBLE_DEVICES BEFORE importing torch/sglang
# Parse command line early to set environment variables before any CUDA initialization
# Handle --gpu-id and --use-tx-ops arguments first
use_tx_ops = '--use-tx-ops' in sys.argv

for i, arg in enumerate(sys.argv):
    if arg == '--gpu-id' and i + 1 < len(sys.argv):
        gpu_id = sys.argv[i + 1]
        os.environ['CUDA_VISIBLE_DEVICES'] = gpu_id
        print(f"Set CUDA_VISIBLE_DEVICES={gpu_id} (before imports)")
        break

# Now import torch-dependent modules
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA device count: {torch.cuda.device_count()}")

import sglang as sgl
from sglang.srt.server_args import ServerArgs

# Conditionally import TX ops components
if use_tx_ops:
    print("Loading TX ops components...")
    from torch_mlir.model.sglang.sgl_deepseek_v3 import DeepseekV3ForCausalLM
    from torch_mlir.model.tx8_quant import TXQuantConfig
    from sglang.srt.models.registry import ModelRegistry
    from sglang.srt.layers.quantization import QUANTIZATION_METHODS

    # Register `TXQuantConfig` for SGLang to run a quantized model
    QUANTIZATION_METHODS['tx8quant'] = TXQuantConfig

    @lru_cache()
    def import_new_model_classes():
        model_arch_name_to_cls = {"DeepseekV3ForCausalLM": DeepseekV3ForCausalLM}
        return model_arch_name_to_cls

    ModelRegistry.models.update(import_new_model_classes())
    print("TX ops components loaded and registered.")
else:
    print("Using standard SGLang support (built-in DeepSeek implementation).")

async def run_llm_async(llm, sampling_params, prompts):
    """Async generate function"""
    outputs = await llm.async_generate(prompts, sampling_params)
    return outputs


def main(server_args: ServerArgs, use_tx_ops: bool):
    """Main function to run inference"""
    # Print configuration
    print("=" * 80)
    print(f"Mode: {'TX ops' if use_tx_ops else 'Standard (built-in SGLang)'}")
    print(f"Model Path: {server_args.model_path}")
    print(f"Tensor Parallelism (TP): {server_args.tp_size}")
    print(f"Data Parallelism (DP): {server_args.dp_size}")
    print(f"CUDA Visible Devices: {os.environ.get('CUDA_VISIBLE_DEVICES', 'Not Set')}")
    print(f"Disable CUDA Graph: {server_args.disable_cuda_graph}")
    print("=" * 80)

    # Create engine - SGLang will auto-detect the model architecture
    llm = sgl.Engine(**dataclasses.asdict(server_args))

    # Sampling parameters
    sampling_params = {
        "temperature": 0.0,  # Greedy decoding
        "top_k": 1,
        "max_new_tokens": 10,
    }

    # Test prompts
    prompts = [
        "Who are you?",
        "What is the capital of France?",
        "Explain quantum computing in simple terms.",
    ]

    print("\nGenerating responses...\n")

    # Generate
    try:
        # Try synchronous generate first
        outputs = llm.generate(prompts, sampling_params)
    except RuntimeError as e:
        if "event loop" in str(e):
            # Fallback to async with new event loop
            import asyncio
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            outputs = loop.run_until_complete(run_llm_async(llm, sampling_params, prompts))
            loop.close()
        else:
            raise

    # Print outputs
    if outputs is not None:
        for prompt, output in zip(prompts, outputs):
            print("=" * 80)
            print(f"Prompt: {prompt}")
            print(f"Generated text:\n{output['text']}")
            print("=" * 80)
            print()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run DeepSeek V3/R1 model with SGLang (supports both standard and TX ops modes)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Standard mode (default, uses built-in SGLang support)
  python run_sgl_deepseek_v3.py --gpu-id 7 --model-path /path/to/model

  # TX ops mode (uses custom TX ops implementation)
  python run_sgl_deepseek_v3.py --gpu-id 7 --model-path /path/to/model --use-tx-ops
        """
    )

    # Add SGLang server arguments
    ServerArgs.add_cli_args(parser)

    # Add custom arguments
    parser.add_argument(
        "--gpu-id",
        type=str,
        default=None,
        help="GPU device ID(s) to use. Can be single ID (e.g., '0') or comma-separated (e.g., '0,1')."
    )

    parser.add_argument(
        "--use-tx-ops",
        action="store_true",
        help="Use custom TX ops implementation instead of standard SGLang support. "
             "Default is to use standard SGLang built-in DeepSeek implementation."
    )

    args = parser.parse_args()

    # Set default model path if not specified
    if not hasattr(args, 'model_path') or args.model_path is None:
        # Use official DeepSeek R1 model as default
        default_model = "/path/DeepSeek-R1-bf16/"
        args.model_path = default_model
        print(f"No model specified, using: {default_model}")
        print("You can specify a custom path with --model-path")

    # Create server args
    server_args = ServerArgs.from_cli_args(args)

    # Validate TP configuration
    if server_args.tp_size > 1:
        print(f"\n{'='*80}")
        print(f"Tensor Parallelism: TP={server_args.tp_size}")
        print(f"{'='*80}\n")

    # Run inference
    main(server_args, args.use_tx_ops)
