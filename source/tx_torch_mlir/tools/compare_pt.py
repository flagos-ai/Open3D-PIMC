import argparse
import torch

def parse_args():
    parser = argparse.ArgumentParser(description="比较两个包含张量的 .pt 文件")
    parser.add_argument('--file1', type=str, required=True, help='第一个 .pt 文件路径')
    parser.add_argument('--file2', type=str, required=True, help='第二个 .pt 文件路径')
    parser.add_argument('--atol', type=float, default=1e-5, help='绝对误差容限，用于 allclose')
    return parser.parse_args()

def compare_tensors_safe(t1, t2, atol=1e-5):
    # 1. 确保类型一致，并提升到 float32 进行计算以避免 bfloat16 精度丢失
    # 这是最关键的一步！不要在 bfloat16 下做复杂运算
    t1_f32 = t1.float()
    t2_f32 = t2.float()
    
    print(f"已转换到 float32 进行高精度比较")

    # 2. 检查形状
    if t1_f32.shape != t2_f32.shape:
        print(f"❌ 形状不匹配: {t1_f32.shape} vs {t2_f32.shape}")
        return

    # 3. 计算最大绝对误差 (Max Absolute Error) - 最直观的指标
    max_err = torch.max(torch.abs(t1_f32 - t2_f32)).item()
    print(f"📊 最大绝对误差 (Max Abs Err): {max_err:.8f}")

    # 4. 计算平均绝对误差 (Mean Absolute Error)
    mean_err = torch.mean(torch.abs(t1_f32 - t2_f32)).item()
    print(f"📊 平均绝对误差 (Mean Abs Err): {mean_err:.8f}")

    # 5. 计算相对误差 (Relative Error) - 避免除以零
    denominator = torch.abs(t1_f32) + torch.abs(t2_f32) + 1e-8
    relative_err = torch.mean(torch.abs(t1_f32 - t2_f32) / denominator).item()
    print(f"📊 平均相对误差 (Mean Rel Err): {relative_err:.8f}")

    # 6. 使用 PyTorch 官方推荐的 allclose (黄金标准)
    # rtol=1e-05, atol=1e-08 是默认值，对于权重比较通常足够
    is_close = torch.allclose(t1_f32, t2_f32, rtol=1e-05, atol=1e-05)
    print(f"✅ torch.allclose (rtol=1e-5, atol=1e-5): {is_close}")

    # 7. 【可选】如果你非要余弦相似度，请在 float32 下计算，且不要 flatten 整个大矩阵
    # 对于 [152064, 3584] 这种矩阵，按行计算余弦相似度更有意义
    # 这里我们计算整体的余弦相似度，但在 float32 下
    v1 = t1_f32.flatten()
    v2 = t2_f32.flatten()
    
    # 再次强调：在 float32 下计算 norm 和 dot
    norm1 = torch.norm(v1)
    norm2 = torch.norm(v2)
    
    if norm1 > 0 and norm2 > 0:
        cos_sim = torch.dot(v1, v2) / (norm1 * norm2)
        # 裁剪到 [-1, 1] 以防万一
        cos_sim = torch.clamp(cos_sim, -1.0, 1.0).item()
        print(f"📐 余弦相似度 (Float32 安全版): {cos_sim:.8f}")
    else:
        print("⚠️ 无法计算余弦相似度：存在零向量")

def main():
    args = parse_args()

    # 加载张量（统一放到 CPU 以避免设备问题）
    tensor1 = torch.load(args.file1, map_location='cpu', weights_only=False)
    tensor2 = torch.load(args.file2, map_location='cpu', weights_only=False)

    # 检查类型
    if not isinstance(tensor1, torch.Tensor) or not isinstance(tensor2, torch.Tensor):
        print("错误：文件中保存的不是 PyTorch 张量")
        return

    print(f"张量1形状: {tensor1.shape}")
    print(f"张量2形状: {tensor2.shape}")
    print(f"原始类型: t1 {tensor1.dtype}, t2 {tensor2.dtype}")
    if tensor1.shape != tensor2.shape:
        print("形状不同，无法直接逐元素比较。")
        return
    print(f"tensor1 is nan: {torch.isnan(tensor1).any()}, is inf: {torch.isinf(tensor1).any()}")
    print(f"tensor2 is nan: {torch.isnan(tensor2).any()}, is inf: {torch.isinf(tensor2).any()}")
    compare_tensors_safe(tensor1, tensor2)

if __name__ == '__main__':
    main()
"python tools/compare_pt.py --file1 inputs_embeds.pt --file2 inputs_embeds_ori.pt"
