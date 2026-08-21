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
Start a vLLM OpenAI-compatible server. Blocks until the server exits.

Run this in one terminal; in another, run send_requests.py to drive
load against it. The server's stdout/stderr is tee'd to --log-file
(default: vllm_server.log next to this script).

Usage:
    source raisa_test/set_env.sh
    python raisa_test/launch_server.py \\
        --model-id /login_home/guoxiaogang/models/qwen3-32b-1block/ \\
        --dtype bfloat16 --batch 2 --input-length 7 \\
        --max_new_tokens 3 --tp_size 1

    # In another terminal:
    python raisa_test/send_requests.py \\
        --model-id /login_home/guoxiaogang/models/qwen3-32b-1block/ \\
        --batch 2 --max_new_tokens 3
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

VLLM_PYTHON = "/login_home/guoxiaogang/miniconda3/envs/vllm_raisa/bin/python"
VLLM_MODULE = "vllm.entrypoints.openai.api_server"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", type=str, required=True)
    p.add_argument("--dtype", type=str, default="auto",
                   choices=["float16", "bfloat16"])
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--input-length", type=int, default=128)
    p.add_argument("--max_new_tokens", type=int, default=1024)
    p.add_argument("--tp_size", type=int, required=True)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--log-file", type=str,
                   default=str(Path(__file__).parent / "vllm_server.log"))
    p.add_argument("--pid-file", type=str, default=None,
                   help="If set, write the server PID to this file for "
                        "later kill (e.g. `kill $(cat vllm.pid)`).")
    return p.parse_args()


def build_cmd(args):
    max_model_len = args.input_length + args.max_new_tokens
    max_batched = max(args.batch * args.input_length, max_model_len, 8192)
    return [
        VLLM_PYTHON, "-m", VLLM_MODULE,
        "--model", args.model_id,
        "--dtype", args.dtype,
        "--tensor-parallel-size", str(args.tp_size),
        "--max-model-len", str(max_model_len),
        "--max-num-seqs", str(args.batch),
        "--max-num-batched-tokens", str(max_batched),
        "--enforce-eager",
        "--trust-remote-code",
        "--no-enable-chunked-prefill",
        "--seed", str(args.seed),
        "--host", args.host,
        "--port", str(args.port),
    ]


def build_env():
    # Inherit parent env (LD_PRELOAD, LD_LIBRARY_PATH, ENABLE_N3D,
    # SPIKE_LOG_LEVEL set by set_env.sh / VSCode launch.json).
    env = os.environ.copy()
    env.setdefault("VLLM_USE_V1", "1")
    env.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    return env


def main():
    args = parse_args()
    cmd = build_cmd(args)
    env = build_env()
    log_path = Path(args.log_file)
    print(f"[server] log: {log_path}")
    print(f"[server] starting: {' '.join(cmd)}")

    with open(log_path, "wb") as log_fp:
        proc = subprocess.Popen(cmd, env=env, stdout=log_fp,
                                stderr=subprocess.STDOUT)
        if args.pid_file:
            Path(args.pid_file).write_text(str(proc.pid))
            print(f"[server] pid {proc.pid} -> {args.pid_file}")
        try:
            proc.wait()  # blocks until server exits
        except KeyboardInterrupt:
            print("\n[server] interrupted, terminating ...")
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
