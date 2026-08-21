from transformers import AutoProcessor
from vllm import LLM, SamplingParams, EngineArgs, ModelRegistry
from qwen_vl_utils import process_vision_info
from vllm.worker.model_runner import ModelRunner  # 根据你的 vLLM 版本导入

from torch_mlir.model.vllm.vllm_qwen2_5_vl import Qwen2_5_VLForConditionalGeneration
ModelRegistry.register_model("Qwen2_5_VLForConditionalGeneration", Qwen2_5_VLForConditionalGeneration)

#定义一个空函数，用于替换 profile_run
def noop_profile_run(self):
    print("profile_run has been skipped.")
    # 可以在这里简单地返回，或者模仿原函数的内存分析上下文但不执行实际预热
    # 注意：原函数可能还有副作用（如更新内存快照），这里省略

# 动态替换方法（monkey patch）
ModelRunner.profile_run = noop_profile_run
# 模型路径
MODEL_PATH = "/login_home/tianyang/Qwen2.5-VL-7B-Instruct"#"/qw-tcdata/tianyang/Qwen2.5-VL-3B-Instruct"
import os
os.environ['VLLM_SKIP_WARMUP'] = 'true'
os.environ["CUDA_VISIBLE_DEVICES"] = "7"
os.environ["VLLM_USE_V1"] = "0"
# 初始化LLM，设置每个prompt最多处理的多媒体数量
llm = LLM(
    model=MODEL_PATH,
    limit_mm_per_prompt={"image": 1, "video": 0},  # 限制每个prompt的多媒体数量
    tensor_parallel_size=1,  # 根据GPU数量调整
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

# 第一个batch：图像输入
batch1_messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {
        "role": "user",
        "content": [
            {
                "type": "image",
                "image": "/login_home/tianyang/image/1920-1080-2.jpg",
                "min_pixels": 224 * 224,
                "max_pixels": 1280 * 28 * 28,
            },
            {"type": "text", "text": "请描述图片上的内容"},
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
                "min_pixels": 224 * 224,
                "max_pixels": 1280 * 28 * 28,
            },
            {"type": "text", "text": "请描述图片上的内容"},
        ]
    },
]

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

# 处理第二个batch
# image_inputs2, video_inputs2, video_kwargs2 = process_vision_info(batch2_messages, return_video_kwargs=True)
# prompt2 = processor.apply_chat_template(
#     batch2_messages,
#     tokenize=False,
#     add_generation_prompt=True,
# )
# mm_data2 = {}
# if image_inputs2 is not None:
#     mm_data2["image"] = image_inputs2
# if video_inputs2 is not None:
#     mm_data2["video"] = video_inputs2
# batch_inputs.append({
#     "prompt": prompt2,
#     "multi_modal_data": mm_data2,
#     "mm_processor_kwargs": video_kwargs2,
# })

# 批量生成
outputs = llm.generate(batch_inputs, sampling_params=sampling_params)

# 输出结果
for i, output in enumerate(outputs):
    print(f"Batch {i+1} Output:")
    print(output.outputs[0].text)
    print("-" * 50)
