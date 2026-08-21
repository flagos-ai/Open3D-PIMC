import argparse

import torch
from torch_mlir.model.qwen3_5_text_model import Qwen3_5MoeForCausalLM
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def has_gpu():

    if not torch.cuda.is_available():
        return False
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test qwen3.5 model")
    parser.add_argument(
        "--model-path",
        type=str,
        default="/nvme4/chenhao1/Qwen3.5-35B-A3B-Base",
        help="Path to model",
    )
    parser.add_argument("--layer-num", type=int, default=4)
    parser.add_argument("--tp", type=int, default=8)
    parser.add_argument("--mt", type=int, default=3)
    args = parser.parse_args()

    print("Has GPU:", has_gpu())
    if has_gpu():
        print("GPU count: ", torch.cuda.device_count())
        device = "cuda:7"
    device = "cpu"
    model_path = args.model_path

    config = AutoConfig.from_pretrained(model_path)
    if args.layer_num > 0:
        config.text_config.num_hidden_layers = args.layer_num
    config.pretraining_tp = args.tp
    # max_memory = {
    #     0: "60G",
    #     1: "60G"
    # }
    print(f"{args.model_path=}")
    print(f"{config.text_config.num_hidden_layers=}")
    print(f"{config.pretraining_tp=}")
    if getattr(config, "quantization_config", {}):
        config.text_config.quantization_config = config.quantization_config
        if config.quantization_config.get("quant_method") == "fp8":
            config.text_config.quantization_config["need_post_process"] = True

    load_weights = True
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, use_fast=True, trust_remote_code=True
    )

    model = Qwen3_5MoeForCausalLM(
        config.text_config, model_path, device=device, tp_size=config.pretraining_tp
    ).to(device)

    # print(model)
    # Generate
    # We use our wrapper's generate method
    print("Running generation with tx_ops...")
    # =====================================================================
    # Dual-batch + PD-mix test
    # --------------------------------------------------------------------
    #   step 0 : batch 0 prefill
    #   step 1 : batch 0 decode  +  batch 1 prefill   (PD-mix forward)
    #   step 2+: both batches decode
    # =====================================================================
    batch_num = 1
    if batch_num == 1:
        messages = [[{"role": "user", "content": "明天天气怎么样?"}]]
    elif batch_num == 2:
        messages = [
            [{"role": "user", "content": "明天天气怎么样?"}],
            [{"role": "user", "content": "明天天气怎么样?"}],
        ]
    elif batch_num == 16:
        messages = [
            [{"role": "user", "content": "明天天气怎么样?"}],
            [{"role": "user", "content": "列举苹果的吃法"}],
            [{"role": "user", "content": "北京旅游详细推荐"}],
            [{"role": "user", "content": "桌子上有4个苹果"}],
            [{"role": "user", "content": "我朝东面走，展开联想"}],
            [{"role": "user", "content": "python和c++详细比较"}],
            [{"role": "user", "content": "什么样的椅子好?"}],
            [{"role": "user", "content": "牙线棒怎么用?"}],
            [{"role": "user", "content": "中国的民间艺术有哪些"}],
            [{"role": "user", "content": "列举鲁迅的代表作"}],
            [{"role": "user", "content": "一只猫和一只鸡共几条腿"}],
            [{"role": "user", "content": "《肖申克的救赎》的影评。"}],
            [{"role": "user", "content": "盐酸莫西沙星怎么治疗感冒"}],
            [{"role": "user", "content": "是谁发明了微积分？"}],
            [{"role": "user", "content": "我的无线耳机坏掉了，怎么找"}],
            [{"role": "user", "content": "充满焦虑的世界里，怎么办"}],
        ]
    texts = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )

    # texts = ["明天天气怎么样？",
    #          "明天天气怎么样？", ]
    # texts = ["明天天气怎么样？"]
    pad_id = tokenizer.pad_token_id or 0
    input_ids_list = []
    for t in texts:
        ids = tokenizer(t, return_tensors="pt").input_ids  # [1, T]
        input_ids_list.append(ids)
    max_len = max(x.shape[1] for x in input_ids_list)
    for i in range(len(input_ids_list)):
        pad = max_len - input_ids_list[i].shape[1]
        if pad > 0:
            input_ids_list[i] = torch.cat(
                [
                    input_ids_list[i],
                    torch.full((1, pad), pad_id, dtype=input_ids_list[i].dtype),
                ],
                dim=1,
            )
    dual_input_ids = torch.cat(input_ids_list, dim=0).to(device)
    print(f"[Dual batch] input shape={tuple(dual_input_ids.shape)}")
    dual_output_ids = model.generate(
        dual_input_ids,
        max_new_tokens=args.mt,
        pad_token_id=pad_id,
        pd_mix=False,
    )
    print(f"[Dual batch] output shape={tuple(dual_output_ids.shape)}")
    print(f"dual_output_ids={dual_output_ids}")
    for line in tokenizer.batch_decode(
        dual_output_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    ):
        print("[Dual batch]", repr(line))
