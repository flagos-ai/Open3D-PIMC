# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from vllm import LLM, EngineArgs, ModelRegistry
try:
    from vllm.utils import FlexibleArgumentParser # vllm < 0.11.1rc4
except:
    from vllm.utils.argparse_utils import FlexibleArgumentParser # vllm >= 0.11.1rc4
from vllm.model_executor.layers.quantization import _CUSTOMIZED_METHOD_TO_QUANT_CONFIG, QUANTIZATION_METHODS
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor
from torch_mlir.model.vllm.vllm_qwen3_5_multimodal import TxQwen3_5ForConditionalGeneration
from vllm.v1.worker.gpu_model_runner import GPUModelRunner  # 根据你的 vLLM 版本导入
# from torch_mlir.model.tx8_quant import TXQuantConfig
# usage:
# CUDA_VISIBLE_DEVICES=7 python run_vllm_qwen3_5_vit.py --model=/qw-tcdata/share/hf/Qwen3.5-0.8B --tensor-parallel-size=1 --max-num_batched_tokens=4096 --max_model_len=8192 --block_size=256 --num_gpu_blocks_override=32 --max-num-seqs=2  --allowed-local-media-path=/qw-tcdata/chenjunhui/ --gpu-memory-utilization=0.2 --enforce-eager --max-tokens=512
# Register `TXQuantConfig` for VLLM to run a quantized model
# QUANTIZATION_METHODS.append("tx8quant")
# _CUSTOMIZED_METHOD_TO_QUANT_CONFIG["tx8quant"] = TXQuantConfig
ModelRegistry.register_model("Qwen3_5ForConditionalGeneration", TxQwen3_5ForConditionalGeneration)

def noop_profile_run(self):
    print("profile_run has been skipped.")

GPUModelRunner.profile_run = noop_profile_run

def create_parser():
    parser = FlexibleArgumentParser()
    # Add engine args
    EngineArgs.add_cli_args(parser)
    parser.set_defaults(model="/qw-tcdata/share/hf/Qwen3.5-0.8B")
    # Add sampling params
    sampling_group = parser.add_argument_group("Sampling parameters")
    sampling_group.add_argument("--max-tokens", type=int)
    sampling_group.add_argument("--temperature", type=float)
    sampling_group.add_argument("--top-p", type=float)
    sampling_group.add_argument("--top-k", type=int)
    return parser
def main(args: dict):
    # Pop arguments not used by LLM
    print(args)
    model_path = args["model"]
    max_tokens = args.pop("max_tokens")
    temperature = args.pop("temperature")
    temperature = 0.0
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
    if top_k is not None:
        sampling_params.top_k = top_k
    # Generate texts from the prompts. The output is a list of RequestOutput
    # objects that contain the prompt, generated text, and other information.
    processor = AutoProcessor.from_pretrained(model_path)
    batch1_messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "请描述一下这张图片"},
                {
                    "type": "image",
                    "image": "/qw-tcdata/tianyang/image/1920-1080-2.jpg",
                },
            ],
        },
    ]
    image_inputs1, video_inputs1 = process_vision_info(batch1_messages)
    prompt1 = processor.apply_chat_template(
        batch1_messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    mm_data1 = {}
    if image_inputs1 is not None:
        mm_data1["image"] = image_inputs1
    if video_inputs1 is not None:
        mm_data1["video"] = video_inputs1
    prompts = []
    prompts.append({
        "prompt": prompt1,
        "multi_modal_data": mm_data1,
        # "mm_processor_kwargs": video_kwargs1,
    })
    outputs = llm.generate(prompts, sampling_params)
    # Print the outputs.
    print("-" * 50)
    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        print(f"Prompt: {prompt!r}\nGenerated text: {generated_text!r}")
        print("-" * 50)
if __name__ == "__main__":
    parser = create_parser()
    args: dict = vars(parser.parse_args())
    main(args)
