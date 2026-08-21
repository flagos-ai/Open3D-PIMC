from torch_mlir.model.modeling_qwen2_5_vl import Qwen2_5_VLForConditionalGeneration
from transformers import AutoConfig, AutoProcessor, AutoModelForVision2Seq
from PIL import Image
import torch
import os

def has_gpu():

    if not torch.cuda.is_available():
        return False
    return True

if __name__ == "__main__":
    # device = "cpu"
    print("Has GPU:", has_gpu())
    if has_gpu():
        print("GPU count: ", torch.cuda.device_count())
        device = "cuda"
        os.environ["CUDA_VISIBLE_DEVICES"] = "4"

    model_path = "/nvme4/chenhao1/Qwen2.5-VL-7B-Instruct"
    image = Image.open(model_path + "/demo.jpeg").convert("RGB").resize((1932, 1092))

    config = AutoConfig.from_pretrained(model_path)

    # config.pretraining_tp = 2
    num_heads = config.vision_config.num_heads
    hidden_size = config.vision_config.hidden_size
    
    model = Qwen2_5_VLForConditionalGeneration(config).from_pretrained(model_path, dtype=torch.bfloat16).to(device)

    for i, block in enumerate(model.visual.blocks):
        block.attn.qkv.weight.data = block.attn.qkv.weight.data.reshape(3, num_heads, -1, hidden_size).permute(1, 0, 2, 3).reshape(-1, hidden_size)
        block.attn.qkv.bias.data = block.attn.qkv.bias.data.reshape(3, num_heads, -1).permute(1, 0, 2).reshape(-1,)
        # print(block.attn.qkv.weight.data.shape)
        # print(block.attn.qkv.bias.data.shape)
    processor = AutoProcessor.from_pretrained(model_path)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": "这张图里有什么？"}
            ]
        }
    ]

    text_prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(
        text=[text_prompt],
        images=[image],
        return_tensors="pt"
    ).to(model.device)

    output_ids = model.generate(**inputs, max_new_tokens=256)
    output_text = processor.batch_decode(output_ids, skip_special_tokens=True)[0]

    print(output_text)

