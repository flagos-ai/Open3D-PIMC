# Copyright (c) 2026 TsingMicro Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# This project includes works from the vLLM project.
# vLLM
# Copyright 2023 The vLLM team.
# Copyright 2025 The vLLM team.
# Copyright contributors to the vLLM project
# This product is published at
# https://github.com/vllm-project/vllm
import torch
import torch.nn as nn
import torch.nn.functional as F
import os, time, json
import numpy as np
import math
import sys
import argparse
import random
from enum import Enum
from pathlib import Path
from dataclasses import dataclass, asdict
from abc import abstractmethod

from transformers import AutoTokenizer
from transformers.configuration_utils import PretrainedConfig

# from vllm.engine import llm_engine
from vllm.logger import init_logger
from vllm.engine.llm_engine import LLMEngine
from vllm.usage.usage_lib import UsageContext
from typing import Sequence, Union, cast
from vllm.engine.arg_utils import EngineArgs
from vllm.sampling_params import SamplingParams
from vllm.inputs import PromptType
from vllm.pooling_params import PoolingParams
from vllm.utils.counter import Counter
from vllm.config import (
    CompilationConfig,
    CompilationMode,
    CUDAGraphMode,
)
import faulthandler
faulthandler.enable()

import os
os.system('stty echo')

logger = init_logger(__name__)

#RANK = int(os.environ.get("LOCAL_RANK", "0"))
#WORLD_SIZE = int(os.getenv("WORLD_SIZE", "1"))
#os.environ["MASTER_ADDR"] = "127.0.0.1"
#os.environ["MASTER_PORT"] = "6000"

#log_file = f"{os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))}/run_local_{RANK}.log"
log_file = f"{os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))}/run_local.log"
if os.path.exists(log_file):
    os.remove(log_file)

GENERATE_DATASET_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "dataset",
    "AndersenFairyTales",
    "Andersen_Fairy_Tales.txt",
)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-id",
        type=str,
        required=True,
        help="The path of the model to load.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        choices=["float16", "bfloat16"],
        help="The dtype to be forced upon the model.",
    )
    parser.add_argument(
        "--kv_cache_dtype",
        type=str,
        default="auto",
        choices=["fp8"],
        help="The kv_cache_dtype to be forced upon the model.",
    )
    parser.add_argument("--batch", type=int, default=16, help="Batch size for testing")
    parser.add_argument(
        "--input-length",
        type=_parse_int_list,
        default=[128],
        help=(
            "Input token length(s). Comma-separated ints, e.g. '128' "
            "(applied to every batch entry) or '128,256,512' (one per "
            "batch entry). If the list length is smaller than --batch, the "
            "values are repeated cyclically. If it is greater, only the "
            "first --batch values are used."
        ),
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=1024,
        help="Maximum number of tokens to generate",
    )

    parser.add_argument(
        "--tp_size",
        type=int,
        required=True,
        help="Tensor Parallel size. Set to 1 to disable tensor parallel.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=1000,
        help="random seed for dataset selection.",
    )

    parser.add_argument(
        "--disable_eager",
        action="store_true",
        help="diable eager mode, and use torch compile.",
    )

    args = parser.parse_args()
    return args


def _parse_int_list(value):
    """Parse a comma-separated list of ints, e.g. ``"128,256,512"`` -> ``[128, 256, 512]``."""
    parts = [p.strip() for p in value.split(",") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError(
            f"expected comma-separated integers, got {value!r}"
        )
    try:
        return [int(p) for p in parts]
    except ValueError as e:
        raise argparse.ArgumentTypeError(
            f"expected comma-separated integers, got {value!r}: {e}"
        )


def _expand_input_length(input_length, batch_size):
    """Expand a per-batch input-length list to exactly ``batch_size`` entries.

    - ``len(input_length) >= batch_size``: take the first ``batch_size`` values.
    - ``len(input_length) <  batch_size``: repeat the list cyclically.
    """
    if not input_length:
        return []
    if len(input_length) >= batch_size:
        return list(input_length[:batch_size])
    return [input_length[i % len(input_length)] for i in range(batch_size)]


class RequestGenerator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    @abstractmethod
    def __gen_test_questions(self, batch_size, chat=False):
        pass

    @abstractmethod
    def _truncate_prompts(self):
        pass


class RequestLM(RequestGenerator):
    def __init__(self, tokenizer):
        super().__init__(tokenizer)

    def _truncate_prompts(self, prompts, truncated_length):
        """Truncate each prompt to its target token length.

        Args:
            prompts: list of prompt strings.
            truncated_length: list of ints, one target token length per
                prompt (must match ``len(prompts)``).
        """
        truncated_prompts = []
        truncated_lengths = []
        for prompt, max_len in zip(prompts, truncated_length):
            tokens = self.tokenizer.encode(
                prompt, max_length=max_len, truncation=True
            )
            truncated_lengths.append(len(tokens))
            truncated_text = self.tokenizer.decode(tokens, skip_special_tokens=True)
            truncated_prompts.append(truncated_text)
        return truncated_prompts, truncated_lengths


class RequestLMGenerate(RequestLM):
    def __init__(self, tokenizer):
        super().__init__(tokenizer)
        self.tokenizer.truncation_side = "right"

    def __gen_test_questions(self, batch_size, input_length):
        """Build raw question text for each batch entry.

        Args:
            batch_size: number of entries to generate.
            input_length: list of target token lengths, one per batch
                entry (must have length ``batch_size``).
        """
        questions = ["" for _ in range(batch_size)]
        from dataset.AndersenFairyTales.AndersenFairyTales import DatasetAndersen

        dataset = DatasetAndersen(GENERATE_DATASET_PATH)
        contents = dataset.get_contents()
        for b_idx in range(batch_size):
            target = input_length[b_idx]
            chas_select = random.choices(contents, k=len(contents))
            for cha in chas_select:
                questions[b_idx] += dataset.get_chapter(cha)
                if (
                    self.tokenizer(
                        questions[b_idx],
                        padding=False,
                        truncation=False,
                        return_tensors="pt",
                    ).input_ids.shape[1]
                    >= target
                ):
                    break
        return questions

    def gen_test_prompts(self, batch_size, input_length):
        """Generate ``batch_size`` test prompts with per-batch input length.

        Args:
            batch_size: number of prompts to generate.
            input_length: list of target token lengths, one per prompt
                (must have length ``batch_size``).
        """
        test_text = self.__gen_test_questions(batch_size, input_length)
        truncated_text, truncated_lengths = self._truncate_prompts(
            test_text, input_length
        )
        return truncated_text, truncated_lengths


class TestModelRunner:
    def __init__(
        self,
        args,
        max_model_len,
        max_num_batched_tokens,
    ):
        self.args = args
        self.max_model_len = max_model_len
        self.max_num_batched_tokens = max_num_batched_tokens
        config_dict, _ = PretrainedConfig.get_config_dict(args.model_id)
        model_type = config_dict.get("model_type", None)

        self.engine = self.__init_engine()

    def __init_engine(self):
        engine_args = EngineArgs(
            model=self.args.model_id,
            dtype=self.args.dtype,
            max_model_len=self.max_model_len,
            enforce_eager=not self.args.disable_eager,
            trust_remote_code=True,
            tensor_parallel_size=self.args.tp_size,
            distributed_executor_backend=None if self.args.tp_size == 1 else "mp",
            max_num_seqs=self.args.batch,
            # vLLM V1 requires max_num_batched_tokens >= max_model_len;
            # take the max of the three to satisfy both this and the original
            # 8192 floor used for larger workloads.
            max_num_batched_tokens=max(
                self.max_num_batched_tokens, self.max_model_len, 8192
            ),
            enable_chunked_prefill=False,
            kv_cache_dtype=self.args.kv_cache_dtype,
            compilation_config=CompilationConfig
                (mode=CompilationMode.STOCK_TORCH_COMPILE,
                 cudagraph_mode=CUDAGraphMode.FULL,),
            cudagraph_capture_sizes=[8],
        )
        os.environ["VLLM_USE_V1"] = "1"
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        from vllm.v1.engine.llm_engine import LLMEngine as V1LLMEngine

        engine_class = V1LLMEngine

        return engine_class.from_engine_args(
            engine_args, usage_context=UsageContext.LLM_CLASS
        )

    def run_test_case(
        self,
        batch_size,
        input_length,
        max_new_tokens,
    ) -> None:
        logger.error(
            f"Running test case: batch_size={batch_size}, input_length={input_length}, max_new_tokens={max_new_tokens}"
        )
        prompts, input_tokens_len = RequestLMGenerate(
            self.engine.tokenizer
        ).gen_test_prompts(batch_size, input_length)

        # prompts = ['what is deep learing?\\n']
        # input_tokens_len = 6
        # prompts = ["# THE THISTLE'S EXPER", 'what is deep learing?\\n']
        # input_tokens_len = [7, 7]
        print(f"prompts: {prompts}")
        print(f"input_tokens_len: {input_tokens_len}")

        # sampling_params & prompts
        sampling_params = SamplingParams(
            max_tokens=max_new_tokens, temperature=0, ignore_eos=True
        )
        lora_request = None
        #prompt_adapter_request = None
        priority = None

        request_counter = Counter()
        input_text = {}
        for i, prompt in enumerate(prompts):
            request_id = str(next(request_counter))
            self.engine.add_request(
                request_id,
                prompt,
                (
                    sampling_params[i]
                    if isinstance(sampling_params, Sequence)
                    else sampling_params
                ),
                lora_request=(
                    lora_request[i]
                    if isinstance(lora_request, Sequence)
                    else lora_request
                ),
                #prompt_adapter_request=prompt_adapter_request,
                priority=priority[i] if priority else 0,
            )
            input_text[request_id] = prompt

        previous_texts = {}
        generated_text = {}
        generated_ids = {}
        time_list = []
        generated_tokens_len = [0 for _ in range(batch_size)]
        step_counter = 0
        while self.engine.has_unfinished_requests():
            os.environ["TOKEN_IDX"] = str(step_counter)

            generate_start = time.time_ns()
            generations = self.engine.step()
            generate_end = time.time_ns()
            time_list.append(generate_end - generate_start)

            new_texts_log = []
            for generation in generations:
                request_id = int(generation.request_id)
                current_text = generation.outputs[0].text
                current_ids = generation.outputs[0].token_ids
                prev_text = previous_texts.get(request_id, "")
                new_text = current_text[len(prev_text) :]
                new_id = current_ids[len(prev_text) :]

                if request_id not in generated_text:
                    generated_text[request_id] = new_text
                    generated_ids[request_id] = new_id
                else:
                    generated_text[request_id] += new_text
                    generated_ids[request_id] += new_id
                generated_tokens_len[request_id] += 1

                previous_texts[request_id] = current_text
                new_texts_log.append(new_text)

            if new_texts_log:
                logger.warning(
                    f"Token {step_counter} {[text for text in new_texts_log]}"
                )
            step_counter += 1

        if self.engine.has_unfinished_requests():
            reqs_to_abort = [g.request_id for g in generations]
            self.engine.abort_request(reqs_to_abort)
        self.engine.reset_prefix_cache()

        logger.warning(f"Real input text: {input_text}")
        for key in generated_text.keys():
            cleaned_text = generated_text[key].rstrip("\n")
            #logger.info(f"rank: {RANK}, Batch {key}: {cleaned_text}\n")
            logger.warning(f"Batch {key}: {cleaned_text}\n")

        FTL_ms = time_list[0] / 1000**2
        TPS = batch_size / np.mean(time_list[1:]) * 1000**3

        logger.warning(
            #f"rank: {RANK}, Real input length: {input_tokens_len}, real output length: {generated_tokens_len}"
            f"Real input length: {input_tokens_len}, real output length: {generated_tokens_len}"
        )
        #logger.warning(f"rank: {RANK}, FTL: {FTL_ms:.1f}ms, TPS: {TPS:.1f}")
        logger.warning(f"FTL: {FTL_ms:.1f}ms, TPS: {TPS:.1f}")


if __name__ == "__main__":
    args = parse_args()
    random.seed(args.seed)

    expanded_input_length = _expand_input_length(args.input_length, args.batch)

    runner = TestModelRunner(
        args,
        max(expanded_input_length) + args.max_new_tokens,
        args.batch * max(expanded_input_length),
    )

    runner.run_test_case(
        args.batch, expanded_input_length, args.max_new_tokens
    )
