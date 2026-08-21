import argparse
import dataclasses
import asyncio
from functools import lru_cache
from torch_mlir.model.sglang.sgl_qwen2 import Qwen2ForCausalLM
from torch_mlir.model.tx8_quant import TXQuantConfig
import sglang as sgl
from sglang.srt.models.registry import ModelRegistry
from sglang.srt.server_args import ServerArgs
from sglang.srt.layers.quantization import QUANTIZATION_METHODS

# Register `TXQuantConfig` for SGLang to run a quantized model
QUANTIZATION_METHODS['tx8quant'] = TXQuantConfig

@lru_cache()
def import_new_model_classes():
    model_arch_name_to_cls = {"Qwen2ForCausalLM": Qwen2ForCausalLM}
    return model_arch_name_to_cls

ModelRegistry.models.update(import_new_model_classes())

async def run_llm(llm, sampling_params, prompts) -> None:
    outputs = await llm.async_generate(prompts, sampling_params)
    for prompt, output in zip(prompts, outputs):
        print(f"\nPrompt:{prompt}")
        print(f"Generated text: {output['text']}")

def main(server_args: ServerArgs,):
    llm = sgl.Engine(**dataclasses.asdict(server_args))
    sampling_params = {"temperature": 0.0, "top_k": 1, "max_new_tokens": 32}

    prompts = [
        # "<|im_start|>user Give me a short introduction to large language model.<|im_end|> <|im_start|>assistant",
        # "<|im_start|>user Who are you?<|im_end|> <|im_start|>assistant",
        #"<|im_start|>user 公元3056年,人类文明进入了一个新的纪元星际拓荒时代。经过努力,人类成功移民了数十颗适宜生存的星球,还开发了利用虫洞技术实现星际旅行。然而,随着人类扩展到银河系边缘,一种>神秘的现象开始引发科学界和军事界的广泛关注“空间断裂”。空间断裂的特征:1.在特定区域内,所有已知的物理定律都会失效,例如时间流速变得不稳定、引力场随机波动。2.进入这些区>域的探测器几乎都会神秘消失,只有极少数设备返回,并携带无法解读的模糊数据。3.空间断裂区域的中心散发着未知的高频能量波,它无法被现有设备屏蔽或分析,科学家将其命名为“零点>能量场”。为了解开这一谜团,政府组建了一支由科学家、军事人员、工程师、探险家和语言学家组成的精英团队。他们的任务是是:进入银河系最大的空间断裂区域代号为“深渊之眼”的神>秘地带,寻找现象的根源,评估其对人类未来的潜在威胁,并尝试收集能量场的样本。任务细节初始准备:1.团队乘坐的是最先进的探索舰“曙光号”,装备有最新型的量子扫描仪、能量屏障发生器以及一支由人工智能“墨子”控制的无人机编队。2.主要人物简介:队长李健康:冷静睿智,拥有丰富的指挥经验,曾成功完成数次高危任务科学刘珍珍:量子物理学领域的天才,负责分析“零点能量场”的数据。工程师赵亮:对星际设备的维修与改造有>着极高造诣,是团队的技术支柱。探险家雷益峰:以勇敢和敏锐著称,擅长在危险环境中寻找出路。语言学家陈俊杰:精通外星文明的语言和文化,负责解读遗迹中可能存在的信息。模型任务>指引:1.描述团队在探索中遇到的具体情景,例如“零点能量场”的表现特征、队员的互动以及他们所面临的技术困难。2.为每个关键事件提供细节:团队如何应对飞船仪器的故障?如何在极端环境中保持合作?3.设计一个扣人心弦的高潮,例如队员意外发现某种外星文明遗迹或者与未知生物的交互。请基于以上提示,生成丰富且详尽的故事,长度超过1千字。<|im_end|> <|im_start|>assistant",
        # "<|im_start|>user Hello, my name is<|im_end|> <|im_start|>assistant",
        # "<|im_start|>user The president of the United States is<|im_end|> <|im_start|>assistant",
        "<|im_start|>user 1+1等于几?直接回答,不需要思考<|im_end|> <|im_start|>assistant",
        # "<|im_start|>user Who is the president of the United States?<|im_end|> <|im_start|>assistant",
        # "<|im_start|>user Where is the capital of France?<|im_end|> <|im_start|>assistant",
        # "<|im_start|>user The future of AI<|im_end|> <|im_start|>assistant",
    ]

    # asyncio.run(run_llm(llm, sampling_params, prompts))
    # llm.shutdown()
    outputs = llm.generate(prompts, sampling_params)
    # Print the outputs.
    for prompt, output in zip(prompts, outputs):
        print("===============================")
        print(f"Prompt: {prompt}\nGenerated text: {output['text']}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    args = parser.parse_args()
    server_args = ServerArgs.from_cli_args(args)
    main(server_args)