

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
# os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
# os.environ["VLLM_WORKER_MULTIPROCESS_METHOD"] = "spawn"

from transformers import AutoProcessor
from vllm import LLM, SamplingParams, EngineArgs, ModelRegistry
from qwen_vl_utils import process_vision_info
from vllm.v1.worker.gpu_model_runner import GPUModelRunner   # vllm 0.11.0
from vllm.v1.worker.gpu_worker import  Worker 

from torch_mlir.model.vllm.vllm_qwen2_vl import Qwen2VLForConditionalGeneration
ModelRegistry.register_model("Qwen2VLForConditionalGeneration", Qwen2VLForConditionalGeneration)

#定义一个空函数，用于替换 profile_run
def noop_profile_run(self):
    print("====profile_run has been skipped.")
    # 可以在这里简单地返回，或者模仿原函数的内存分析上下文但不执行实际预热
    # 注意：原函数可能还有副作用（如更新内存快照），这里省略

# 动态替换方法（monkey patch）
GPUModelRunner.profile_run = noop_profile_run

# Worker.compile_or_warm_up_model = lambda self:None

# 模型路径
# MODEL_PATH = "/qw-tcdata/sunwei/mineru/mineru"
MODEL_PATH = "/qw-tcdata/sunwei/qwen2_vl/Qwen2-VL-2B-Instruct"

# os.environ["VLLM_USE_V1"] = "0"
# 初始化LLM，设置每个prompt最多处理的多媒体数量



# print("====VLLM_SKIP_WARMUP:", os.environ.get("VLLM_SKIP_WARMUP"))

# 第一个batch：图像输入
batch1_messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {
        "role": "user",
        "content": [
            {
                "type": "image",
                "image": "/qw-tcdata/sunwei/qwen2_vl/demo.jpeg",
                # "min_pixels": 224 * 224,
                # "max_pixels": 1280 * 28 * 28,
            },
            {"type": "text", "text": "Describe this image."},
        ],
    },
]

# 第二个batch：视频输入
batch2_messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {
        "role": "user",
        "content": [
            {
                "type": "image", 
                "image": "/qw-tcdata/chenjunhui/demo448_448.jpg",
                # "min_pixels": 224 * 224,
                # "max_pixels": 1280 * 28 * 28,
            },
            {"type": "text", "text": "请描述图片上的内容"},
        ]
    },
]


def main():
    llm = LLM(
        model=MODEL_PATH,
        limit_mm_per_prompt={"image": 1, "video": 0},  # 限制每个prompt的多媒体数量
        # tensor_parallel_size=1,  # 根据GPU数量调整
        num_gpu_blocks_override=32,
        max_model_len=8192,
        gpu_memory_utilization=0.50,
        enable_prefix_caching=False,  # 启用前缀缓存
        block_size=256,
        enforce_eager=True, 
        quantization=None
    )

    # 采样参数配置
    sampling_params = SamplingParams(
        temperature=0.1,          # 温度参数，控制输出随机性
        top_p=0.001,              # 核采样参数
        repetition_penalty=1.05,  # 重复惩罚
        max_tokens=200,           # 最大生成token数
        stop_token_ids=[],        # 停止token
    )

    # 加载处理器
    processor = AutoProcessor.from_pretrained(MODEL_PATH)

    # 准备批量输入
    batch_inputs = []
    # 处理第一个batch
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
    batch_inputs.append({
        "prompt": prompt1,
        "multi_modal_data": mm_data1,
        # "mm_processor_kwargs": video_kwargs1,
    })


    # 批量生成
    outputs = llm.generate(batch_inputs, sampling_params=sampling_params)

    # 输出结果
    for i, output in enumerate(outputs):
        print(f"Batch {i+1} Output:")
        print(output.outputs[0].text)
        print("-" * 50)

if __name__ == "__main__":
    # parser = create_parser()
    # args: dict = vars(parser.parse_args())
    # main(args)
    main()