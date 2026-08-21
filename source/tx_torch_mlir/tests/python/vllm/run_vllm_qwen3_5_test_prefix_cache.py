# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import copy

from vllm import LLM, EngineArgs, ModelRegistry
try:
    from vllm.utils import FlexibleArgumentParser # vllm < 0.11.1rc4
except:
    from vllm.utils.argparse_utils import FlexibleArgumentParser # vllm >= 0.11.1rc4
from vllm.model_executor.layers.quantization import _CUSTOMIZED_METHOD_TO_QUANT_CONFIG, QUANTIZATION_METHODS
from torch_mlir.model.vllm.vllm_qwen3_5_text import TxQwen3_5ForConditionalGeneration
# from torch_mlir.model.tx8_quant import TXQuantConfig
# usage:
#dense
# python run_vllm_qwen3_5.py --enforce-eager --block-size=256 --enable-chunked-prefill --max-num-seqs=2 --max-num-batched-tokens=2048 --max-model-len=2048 --gpu-memory-utilization=0.5 --language-model-only --attention-backend=FLEX_ATTENTION
#moe
# CUDA_VISIBLE_DEVICES=1 python run_vllm_qwen3_5.py --enforce-eager --block-size=32 --enable-chunked-prefill --max-num-seqs=2 --max-num-batched-tokens=32 --max-model-len=32 --gpu-memory-utilization=0.95 --language-model-only --attention-backend=FLEX_ATTENTION
# Register `TXQuantConfig` for VLLM to run a quantized model
# QUANTIZATION_METHODS.append("tx8quant")
# # _CUSTOMIZED_METHOD_TO_QUANT_CONFIG["tx8quant"] = TXQuantConfig
ModelRegistry.register_model("Qwen3_5ForConditionalGeneration", TxQwen3_5ForConditionalGeneration)
ModelRegistry.register_model("Qwen3_5MoeForConditionalGeneration", TxQwen3_5ForConditionalGeneration)
def create_parser():
    parser = FlexibleArgumentParser()
    # Add engine args
    EngineArgs.add_cli_args(parser)
    # Add sampling params
    sampling_group = parser.add_argument_group("Sampling parameters")
    sampling_group.add_argument("--max-tokens", type=int)
    sampling_group.add_argument("--temperature", type=float)
    sampling_group.add_argument("--top-p", type=float)
    sampling_group.add_argument("--top-k", type=int)
    sampling_group.add_argument(
        "--prefix-cache-test-blocks",
        type=int,
        default=4,
        help="Number of aligned blocks to use as the shared prefix.",
    )
    parser.set_defaults(
        model="/qw-tcdata/share/hf/Qwen3.5-9B",
        enforce_eager=True,
        block_size=512,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        mamba_cache_mode="align",
        max_num_seqs=2,
        max_num_batched_tokens=4096,
        max_model_len=8192,
        gpu_memory_utilization=0.5,
        language_model_only=True,
        attention_backend="FLEX_ATTENTION",
        max_tokens=32,
        temperature=0.0,
    )
    return parser


def encode_no_special(tokenizer, text: str) -> list[int]:
    return tokenizer.encode(text=text, add_special_tokens=False)


def get_effective_block_size(llm: LLM, requested_block_size: int | None) -> int:
    try:
        return llm.llm_engine.vllm_config.cache_config.block_size
    except AttributeError:
        if requested_block_size is None:
            raise
        return requested_block_size


def get_effective_max_model_len(llm: LLM, requested_max_model_len: int | None) -> int:
    try:
        return llm.llm_engine.vllm_config.model_config.max_model_len
    except AttributeError:
        if requested_max_model_len is None:
            raise
        return requested_max_model_len


def build_prefix_cache_test_prompts(
    llm: LLM,
    requested_block_size: int,
    requested_max_model_len: int,
    requested_prefix_blocks: int,
    max_tokens: int,
) -> tuple[list[dict[str, list[int]]], int, int]:
    tokenizer = llm.get_tokenizer()
    block_size = get_effective_block_size(llm, requested_block_size)
    max_model_len = get_effective_max_model_len(llm, requested_max_model_len)

    suffix_a_ids = encode_no_special(
        tokenizer,
        "\n\n问题：请用三句话总结火星基地通信阵列的巡检重点。"
        "<|im_end|>\n<|im_start|>assistant\n",
    )
    suffix_b_ids = encode_no_special(
        tokenizer,
        "\n\n问题：如果量子通信阵列出现同步漂移，第一步应该检查什么？"
        "<|im_end|>\n<|im_start|>assistant\n",
    )
    max_suffix_len = max(len(suffix_a_ids), len(suffix_b_ids))
    # Reserve room for the longest suffix and the full output token budget.
    # The trailing -1 acts as a safety margin so the prefix never crowds out
    # the last output token (vLLM's scheduler rejects prompts whose
    # prefix+suffix+max_tokens exceeds max_model_len).
    room_for_prefix = max_model_len - max_suffix_len - max_tokens - 1
    if room_for_prefix < block_size:
        raise ValueError(
            "max_model_len is too small for a block-aligned prefix cache test: "
            f"max_model_len={max_model_len}, block_size={block_size}, "
            f"max_suffix_len={max_suffix_len}, max_tokens={max_tokens}"
        )

    prefix_blocks = min(requested_prefix_blocks, room_for_prefix // block_size)
    prefix_blocks = max(1, prefix_blocks)
    prefix_len = prefix_blocks * block_size

    prefix_text = (
        "<|im_start|>user\n"
        "以下是火星基地量子通信阵列的运行日志。请严格基于日志回答后续问题。\n"
    )
    facts = [
        "阵列A负责地火主链路，最近三次校准均显示相位噪声轻微上升。",
        "阵列B负责基地内部备份链路，温控系统在夜间负载升高。",
        "同步模块S1记录到两次短时漂移，但自动恢复时间均小于三秒。",
        "维护员张三上次更换了低温放大器，并保留了旧模块用于对照测试。",
        "备用电源P2在沙尘暴期间触发过一次保护切换，需要复核接地状态。",
        "控制台建议先检查时钟源、温控曲线、接地回路，再做链路重训练。",
    ]
    while len(encode_no_special(tokenizer, prefix_text)) < prefix_len:
        for fact in facts:
            prefix_text += f"{fact}\n"

    prefix_ids = encode_no_special(tokenizer, prefix_text)[:prefix_len]
    prompts = [
        {"prompt_token_ids": prefix_ids + suffix_a_ids},
        {"prompt_token_ids": prefix_ids + suffix_b_ids},
    ]
    return prompts, prefix_len, block_size


def main(args: dict):
    # Pop arguments not used by LLM
    max_tokens = args.pop("max_tokens")
    temperature = args.pop("temperature")
    top_p = args.pop("top_p")
    top_k = args.pop("top_k")
    prefix_cache_test_blocks = args.pop("prefix_cache_test_blocks")
    requested_block_size = args.get("block_size")
    requested_max_model_len = args.get("max_model_len")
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
    if top_k is not None:
        sampling_params.top_k = top_k

    prompts, shared_prefix_len, effective_block_size = build_prefix_cache_test_prompts(
        llm,
        requested_block_size=requested_block_size,
        requested_max_model_len=requested_max_model_len,
        requested_prefix_blocks=prefix_cache_test_blocks,
        max_tokens=sampling_params.max_tokens,
    )
    print(
        "Prefix cache test: "
        f"effective_block_size={effective_block_size}, "
        f"shared_prefix_tokens={shared_prefix_len}, "
        f"prompt0_tokens={len(prompts[0]['prompt_token_ids'])}, "
        f"prompt1_tokens={len(prompts[1]['prompt_token_ids'])}"
    )

    warmup_params = copy.deepcopy(sampling_params)
    warmup_params.max_tokens = min(sampling_params.max_tokens, 4)

    print("Warmup request: builds prefix cache for the shared prefix.")
    warmup_outputs = llm.generate([prompts[0]], warmup_params, use_tqdm=False)

    print("Cache-hit request: reuses the same block-aligned prefix with a new suffix.")
    outputs = llm.generate([prompts[1]], sampling_params, use_tqdm=False)

    print("-" * 50)
    for output in warmup_outputs:
        generated_text = output.outputs[0].text
        print(f"Warmup generated text: {generated_text!r}")
        print("-" * 50)
    print("-" * 50)
    for output in outputs:
        generated_text = output.outputs[0].text
        print(f"Cache-hit generated text: {generated_text!r}")
        print("-" * 50)
if __name__ == "__main__":
    parser = create_parser()
    args: dict = vars(parser.parse_args())
    main(args)
