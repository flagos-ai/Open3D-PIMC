# Copyright (c) 2026 TsingMicro Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# This project includes works from the vLLM project.
# vLLM
# Copyright 2023 The vLLM team.
# Copyright 2025 The vLLM team.
# Copyright contributors to the vLLM project
# This product is published at
# https://github.com/vllm-project/vllm
"""
Send test prompts to a running vLLM OpenAI-compatible server and report
per-request FTL/TPS plus a batched FTL (dispatch → first token of any
request). Requests are fired concurrently to match the offline script's
"all in one step" semantics. Run after launch_server.py is up.

Usage:
    # Terminal 1: start server (blocks)
    python raisa_test/launch_server.py \\
        --model-id /login_home/guoxiaogang/models/qwen3-32b-1block/ \\
        --dtype bfloat16 --batch 2 --input-length 7 \\
        --max_new_tokens 3 --tp_size 1

    # Terminal 2: send requests
    python raisa_test/send_requests.py \\
        --model-id /login_home/guoxiaogang/models/qwen3-32b-1block/ \\
        --batch 2 --max_new_tokens 3
"""

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI

# Mirrors the hardcoded prompts in test_model_offline.py:229
PROMPTS = ["# THE THISTLE'S EXPER", 'what is deep learing?\\n']


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", type=str, required=True)
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--max_new_tokens", type=int, default=3)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--request-timeout", type=int, default=600)
    return p.parse_args()


def send_one(client, model, prompt, max_tokens, temperature, timeout,
             request_id):
    """Stream a single completion; return per-request + wall-clock metrics."""
    start_ns = time.time_ns()
    ftl_ns = None           # per-request FTL (this thread's start → first token)
    first_token_wall_ns = None  # wall-clock time of first token (for batched FTL)
    text_parts = []
    token_count = 0
    stream = client.completions.create(
        model=model,
        prompt=prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        stream=True,
        # vLLM extension: keep generating past EOS, matches offline script
        extra_body={"ignore_eos": True},
        timeout=timeout,
    )
    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].text or ""
        if delta:
            text_parts.append(delta)
            token_count += 1
            if ftl_ns is None:
                now = time.time_ns()
                ftl_ns = now - start_ns
                first_token_wall_ns = now
            print(f"  [req {request_id} stream tok {token_count}] {delta!r}",
                  flush=True)
    end_ns = time.time_ns()
    return {
        "ftl_ms": (ftl_ns / 1e6) if ftl_ns else None,
        "first_token_wall_ns": first_token_wall_ns,
        "total_ms": (end_ns - start_ns) / 1e6,
        "text": "".join(text_parts),
        "tokens": token_count,
    }


def main():
    args = parse_args()
    client = OpenAI(
        base_url=f"http://{args.host}:{args.port}/v1",
        api_key="EMPTY",  # vllm server is local; no key needed
    )

    prompts = [PROMPTS[i % len(PROMPTS)] for i in range(args.batch)]
    for i, prompt in enumerate(prompts):
        print(f"[client] dispatching req {i}: prompt={prompt!r}")

    # Fire all requests concurrently; per-thread time.time_ns() records
    # the wall-clock time of each thread's first token so we can compute
    # a true batched FTL (dispatch → first token of any request).
    t_dispatch_ns = time.time_ns()
    with ThreadPoolExecutor(max_workers=args.batch) as ex:
        futures = [
            ex.submit(send_one, client, args.model_id, prompt,
                      args.max_new_tokens, args.temperature,
                      args.request_timeout, i)
            for i, prompt in enumerate(prompts)
        ]
        # Block on the slowest; order preserved by index.
        results = [(i, prompts[i], f.result())
                   for i, f in enumerate(futures)]
    t_total_ms = (time.time_ns() - t_dispatch_ns) / 1e6

    # Aggregate
    first_token_walls = [r[2]["first_token_wall_ns"]
                         for r in results if r[2]["first_token_wall_ns"]]
    batched_ftl_ms = None
    if first_token_walls:
        first_token_t = min(first_token_walls)
        batched_ftl_ms = (first_token_t - t_dispatch_ns) / 1e6

    print("\n=== Per-request ===")
    ftls = []
    for i, prompt, r in results:
        ftl = f"{r['ftl_ms']:.1f}ms" if r['ftl_ms'] else "n/a"
        if r['ftl_ms']:
            ftls.append(r['ftl_ms'])
        print(f"  [{i}] FTL={ftl:>10}  total={r['total_ms']:.1f}ms  "
              f"tokens={r['tokens']:>2}  text={r['text']!r}")

    total_tokens = sum(r[2]["tokens"] for r in results)
    print("\n=== Aggregate ===")
    if batched_ftl_ms is not None:
        print(f"  Batched FTL:     {batched_ftl_ms:.1f} ms  "
              f"(dispatch → first token of any req)")
    if ftls:
        print(f"  Mean per-req FTL: {sum(ftls)/len(ftls):.1f} ms")
    print(f"  Total tokens: {total_tokens}")
    print(f"  Wallclock:    {t_total_ms/1000:.2f} s")
    if t_total_ms:
        print(f"  Throughput:   {total_tokens / (t_total_ms/1000):.2f} tok/s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
