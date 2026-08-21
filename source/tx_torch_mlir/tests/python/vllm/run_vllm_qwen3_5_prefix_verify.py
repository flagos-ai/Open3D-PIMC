# SPDX-License-Identifier: Apache-2.0
# Verify prefix-cache correctness: prompt1 via cache-hit (after a warmup that
# caches the shared prefix) must produce the SAME tokens as prompt1 computed
# fresh (first request, no reuse). If they differ, the mamba-state restore on a
# prefix-cache hit is wrong.
import copy

from vllm import LLM, EngineArgs, ModelRegistry
try:
    from vllm.utils import FlexibleArgumentParser
except Exception:
    from vllm.utils.argparse_utils import FlexibleArgumentParser
from torch_mlir.model.vllm.vllm_qwen3_5_text import TxQwen3_5ForConditionalGeneration

ModelRegistry.register_model("Qwen3_5ForConditionalGeneration", TxQwen3_5ForConditionalGeneration)
ModelRegistry.register_model("Qwen3_5MoeForConditionalGeneration", TxQwen3_5ForConditionalGeneration)

from run_vllm_qwen3_5_test_prefix_cache import build_prefix_cache_test_prompts


def create_parser():
    parser = FlexibleArgumentParser()
    EngineArgs.add_cli_args(parser)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--prefix-cache-test-blocks", type=int, default=4)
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
    )
    return parser


def main(args):
    max_tokens = args.pop("max_tokens")
    prefix_blocks = args.pop("prefix_cache_test_blocks")
    block_size = args.get("block_size")
    max_model_len = args.get("max_model_len")

    llm = LLM(**args)
    sp = llm.get_default_sampling_params()
    sp.max_tokens = max_tokens
    sp.temperature = 0.0

    prompts, prefix_len, eff_bs = build_prefix_cache_test_prompts(
        llm, block_size, max_model_len, prefix_blocks, sp.max_tokens)
    print(f"effective_block_size={eff_bs} shared_prefix_tokens={prefix_len}")

    # (B) FRESH: prompt1 as the very first request -> no prefix to reuse.
    fresh = llm.generate([prompts[1]], sp, use_tqdm=False)
    fresh_ids = list(fresh[0].outputs[0].token_ids)
    fresh_txt = fresh[0].outputs[0].text

    # Reset so the warmup truly populates the cache from empty.
    llm.llm_engine.reset_prefix_cache()

    # (A) CACHE-HIT: warmup with prompt0 (caches shared prefix), then prompt1.
    warm = copy.deepcopy(sp)
    warm.max_tokens = 4
    llm.generate([prompts[0]], warm, use_tqdm=False)
    hit = llm.generate([prompts[1]], sp, use_tqdm=False)
    hit_ids = list(hit[0].outputs[0].token_ids)
    hit_txt = hit[0].outputs[0].text

    print("-" * 60)
    print(f"FRESH    : {fresh_txt!r}")
    print(f"CACHE-HIT: {hit_txt!r}")
    print("-" * 60)
    if fresh_ids == hit_ids:
        print("RESULT: PASS - cache-hit output is identical to fresh output.")
    else:
        n = min(len(fresh_ids), len(hit_ids))
        div = next((i for i in range(n) if fresh_ids[i] != hit_ids[i]), n)
        print(f"RESULT: MISMATCH - first divergence at token {div}/{n}")
        print(f"  fresh_ids[{div}:]={fresh_ids[div:div+8]}")
        print(f"  hit_ids[{div}:]  ={hit_ids[div:div+8]}")


if __name__ == "__main__":
    main(vars(create_parser().parse_args()))
