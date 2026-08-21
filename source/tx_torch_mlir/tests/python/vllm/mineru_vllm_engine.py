import os

os.environ["CUDA_VISIBLE_DEVICES"] = "6"
# 模型路径
MODEL_PATH = "/qw-tcdata/sunwei/mineru/mineru"

from vllm import LLM, SamplingParams, EngineArgs, ModelRegistry
from PIL import Image
from mineru_vl_utils import MinerUClient
# from vllm.worker.model_runner import ModelRunner  # 根据你的 vLLM 版本导入
from vllm.v1.worker.gpu_model_runner import GPUModelRunner   # vllm 0.11.0

from torch_mlir.model.vllm.vllm_qwen2_vl import Qwen2VLForConditionalGeneration
ModelRegistry.register_model("Qwen2VLForConditionalGeneration", Qwen2VLForConditionalGeneration)

#定义一个空函数，用于替换 profile_run
def noop_profile_run(self):
    print("======profile_run has been skipped.")
    # 可以在这里简单地返回，或者模仿原函数的内存分析上下文但不执行实际预热
    # 注意：原函数可能还有副作用（如更新内存快照），这里省略

# 动态替换方法（monkey patch）
GPUModelRunner.profile_run = noop_profile_run



def main():
    llm = LLM(
        model=MODEL_PATH,
        limit_mm_per_prompt={"image": 1, "video": 0},  # 限制每个prompt的多媒体数量
        # tensor_parallel_size=1,  # 根据GPU数量调整
        # num_gpu_blocks_override=1024,
        max_model_len=8192,
        gpu_memory_utilization=0.50,
        enable_prefix_caching=False,  # 启用前缀缓存
        block_size=256,
        enforce_eager=True, 
        quantization=None
    )

    client = MinerUClient(
        backend='vllm-engine',
        vllm_llm=llm
    )

    image = Image.open("/qw-tcdata/sunwei/mineru/1.png")
    extracted_blocks = client.two_step_extract(image)
    print(extracted_blocks)


if __name__ == "__main__":

    main()



