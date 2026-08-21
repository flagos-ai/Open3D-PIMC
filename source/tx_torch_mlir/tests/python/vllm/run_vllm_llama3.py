# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm import LLM, EngineArgs, ModelRegistry
try:
    from vllm.utils import FlexibleArgumentParser # vllm < 0.11.1rc4
except:
    from vllm.utils.argparse_utils import FlexibleArgumentParser # vllm >= 0.11.1rc4
from vllm.model_executor.layers.quantization import _CUSTOMIZED_METHOD_TO_QUANT_CONFIG, QUANTIZATION_METHODS

# from vllm.model_executor.models.llama import LlamaForCausalLM
from torch_mlir.model.vllm.vllm_llama import LlamaForCausalLM
from torch_mlir.model.tx8_quant import TXQuantConfig

# Register `TXQuantConfig` for VLLM to run a quantized model
QUANTIZATION_METHODS.append("tx8quant")
_CUSTOMIZED_METHOD_TO_QUANT_CONFIG["tx8quant"] = TXQuantConfig

ModelRegistry.register_model("LlamaForCausalLM", LlamaForCausalLM)

# usage:
# python run_vllm_llama3.py --model=/qw-tcdata/share/hf/Meta-Llama-3.1-8B-Instruct --enforce-eager --block-size=128 --enable-chunked-prefill --max-num-seqs=2 --max-num-batched-tokens=2048 --max-model-len=2048 --gpu-memory-utilization=0.25

def create_parser():
    parser = FlexibleArgumentParser()
    # Add engine args
    EngineArgs.add_cli_args(parser)
    parser.set_defaults(model="/qw-tcdata/share/hf/Meta-Llama-3.1-8B-Instruct")
    # Add sampling params
    sampling_group = parser.add_argument_group("Sampling parameters")
    sampling_group.add_argument("--max-tokens", type=int)
    sampling_group.add_argument("--temperature", type=float)
    sampling_group.add_argument("--top-p", type=float)
    sampling_group.add_argument("--top-k", type=int)

    return parser


def main(args: dict):
    # Pop arguments not used by LLM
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
    prompts = [
        # "<|begin_of_text|><|start_header_id|>system<|end_header_id|>You are a helpful assistant.<|eot_id|><|start_header_id|>user<|end_header_id|> 公元3056年,人类文明进入了一个新的纪元星际拓荒时代。经过努力,人类成功移民了数十颗适宜生存的星球,还开发了利用虫洞技术实现星际旅行。然而,随着人类扩展到银河系边缘,一种>神秘的现象开始引发科学界和军事界的广泛关注“空间断裂”。空间断裂的特征:1.在特定区域内,所有已知的物理定律都会失效,例如时间流速变得不稳定、引力场随机波动。2.进入这些区>域的探测器几乎都会神秘消失,只有极少数设备返回,并携带无法解读的模糊数据。3.空间断裂区域的中心散发着未知的高频能量波,它无法被现有设备屏蔽或分析,科学家将其命名为“零点>能量场”。为了解开这一谜团,政府组建了一支由科学家、军事人员、工程师、探险家和语言学家组成的精英团队。他们的任务是是:进入银河系最大的空间断裂区域代号为“深渊之眼”的神>秘地带,寻找现象的根源,评估其对人类未来的潜在威胁,并尝试收集能量场的样本。任务细节初始准备:1.团队乘坐的是最先进的探索舰“曙光号”,装备有最新型的量子扫描仪、能量屏障发生器以及一支由人工智能“墨子”控制的无人机编队。2.主要人物简介:队长李健康:冷静睿智,拥有丰富的指挥经验,曾成功完成数次高危任务科学刘珍珍:量子物理学领域的天才,负责分析“零点能量场”的数据。工程师赵亮:对星际设备的维修与改造有>着极高造诣,是团队的技术支柱。探险家雷益峰:以勇敢和敏锐著称,擅长在危险环境中寻找出路。语言学家陈俊杰:精通外星文明的语言和文化,负责解读遗迹中可能存在的信息。模型任务>指引:1.描述团队在探索中遇到的具体情景,例如“零点能量场”的表现特征、队员的互动以及他们所面临的技术困难。2.为每个关键事件提供细节:团队如何应对飞船仪器的故障?如何在极端环境中保持合作?3.设计一个扣人心弦的高潮,例如队员意外发现某种外星文明遗迹或者与未知生物的交互。请基于以上提示,生成丰富且详尽的故事,长度超过1千字。 <|eot_id|><|start_header_id|>assistant<|end_header_id|>"
        # "<|begin_of_text|><|start_header_id|>system<|end_header_id|>You are a helpful assistant.<|eot_id|><|start_header_id|>user<|end_header_id|> Who are you? <|eot_id|><|start_header_id|>assistant<|end_header_id|>"
        # "<|begin_of_text|><|start_header_id|>system<|end_header_id|>You are a helpful assistant.<|eot_id|><|start_header_id|>user<|end_header_id|> Hello, my name is <|eot_id|><|start_header_id|>assistant<|end_header_id|>"
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>You are a helpful assistant.<|eot_id|><|start_header_id|>user<|end_header_id|> 1+1等于几? <|eot_id|><|start_header_id|>assistant<|end_header_id|>"
        # "<|begin_of_text|><|start_header_id|>system<|end_header_id|>You are a helpful assistant.<|eot_id|><|start_header_id|>user<|end_header_id|> 今天天气怎么样? <|eot_id|><|start_header_id|>assistant<|end_header_id|>"
        # "<|begin_of_text|><|start_header_id|>system<|end_header_id|>You are a helpful assistant.<|eot_id|><|start_header_id|>user<|end_header_id|> Who is the president of the United States? <|eot_id|><|start_header_id|>assistant<|end_header_id|>"
        # "<|begin_of_text|><|start_header_id|>system<|end_header_id|>You are a helpful assistant.<|eot_id|><|start_header_id|>user<|end_header_id|>  Where is the capital of France? <|eot_id|><|start_header_id|>assistant<|end_header_id|>"
        # "<|begin_of_text|><|start_header_id|>system<|end_header_id|>You are a helpful assistant.<|eot_id|><|start_header_id|>user<|end_header_id|>  The future of AI <|eot_id|><|start_header_id|>assistant<|end_header_id|>"
    ]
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
