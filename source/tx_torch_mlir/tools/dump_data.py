import torch
# tensor 保存成 pt文件，和bin文件。pt文件用于再次torch.load加载验证，bin文件用于跑后端
def tensor_to_bin(tensor, save_pt_path="temp.pt", save_bin_path="output.bin"):
    import ctypes
    """
    GPU tensor 先存 pt，再转成 bin 文件
    支持：bfloat16 / float16 / float32 / GPU / CPU 通用
    """
    # 1. 强制连续 + 拷到CPU（torch.save必须CPU）
    tensor = tensor.contiguous().cpu()
    
    # 2. 保存pt文件（bfloat16完整保留）
    torch.save(tensor, save_pt_path)
    print(f"✅ 已保存pt文件: {save_pt_path}, shape={tensor.shape}, dtype={tensor.dtype}")

    # 3. 加载张量（无需转NumPy，直接读内存）
    loaded_tensor = torch.load(save_pt_path)
    loaded_tensor = loaded_tensor.contiguous().cpu()

    # 4. 纯PyTorch+ctypes读原始字节（bfloat16无需特殊处理）
    storage = loaded_tensor.untyped_storage()  # 替代废弃的storage()
    ptr = storage.data_ptr()
    total_bytes = storage.size() * storage.element_size()  # 自动计算字节数，bfloat16=2字节/元素

    # 5. 构造ctypes数组，直接读内存转bytes
    byte_data = (ctypes.c_ubyte * total_bytes).from_address(ptr)
    binary_data = bytes(byte_data)

    # 6. 写入bin文件
    with open(save_bin_path, "wb") as f:
        f.write(binary_data)
    
    print(f"✅ 已生成bin文件: {save_bin_path}, 大小: {len(binary_data)} 字节")
    return save_bin_path

# 功能同上，只保存bin文件，返回numpy数据格式
def tensor_to_numpy_for_file(orig_tensor: torch.Tensor, save_bin_path="output.bin"):
    saved_tensor = orig_tensor.detach().cpu()
    dtype = saved_tensor.dtype
    # 非 bfloat16，直接转 numpy
    if dtype != torch.bfloat16:
        arr = saved_tensor.numpy()
        arr.tofile(save_bin_path)
        return arr

    raw_uint16_tensor = saved_tensor.view(torch.uint16)
    arr = raw_uint16_tensor.numpy()
    arr.tofile(save_bin_path)
    return arr

# 保存成16进制文件，方便查看
def save_tensor_as_hex_text(tensor, filename):
    import binascii
    # 1. 检查并转换类型
    if tensor.dtype != torch.bfloat16:
        print(f"警告: 原始类型为 {tensor.dtype}, 正在转换为 bfloat16...")
        tensor = tensor.to(torch.bfloat16)
    
    # 2. 预处理：CPU, 连续, 去梯度
    data = tensor.detach().cpu().contiguous()
    # 3. 关键步骤：将 bfloat16 重新解释为 uint16
    # 这样可以直接获取底层的 16 位整数值，避免浮点转换误差
    # shape 保持不变，但每个元素现在被视为 0-65535 的整数
    uint16_view = data.view(torch.uint16)
    
    # 4. 转为 numpy (uint16 在 numpy 中支持很好)
    np_array = uint16_view.numpy()
    
    # 5. 转为字节流 (tobytes 会按照小端序将每个 uint16 拆成 2 个字节)
    byte_data = np_array.tobytes()
    
    # 6. 转为十六进制字符串
    hex_str = binascii.hexlify(byte_data).decode('utf-8')
    
    # 7. 格式化 (每 4 个字符即 2 字节/1 个 BF16 数 加一个空格，方便阅读)
    # 一个 BF16 数是 2 字节 -> 4 个 hex 字符
    formatted_hex = ' '.join(hex_str[i:i+4] for i in range(0, len(hex_str), 4))
    
    with open(filename, 'w') as f:
        f.write(formatted_hex)

    print(f"已保存 BF16 十六进制: {filename}, 大小: {len(byte_data)} 字节")
    print(f"示例前 5 个数据 (Hex): {formatted_hex.split()[:5]}")

# 从bin文件读回tensor数据
# input_data = bin_to_tensor("/login_home/tianyang/code/tx_torch_mlir/out0_ref.bin", torch.bfloat16, torch.Size([8160, 1, 1152]))
def bin_to_tensor(bin_path, dtype, shape):
    """从 bin 文件恢复张量，dtype 和 shape 需和原张量一致"""
    with open(bin_path, "rb") as f:
        binary_data = f.read()
    tensor = torch.frombuffer(binary_data, dtype=dtype)
    return tensor.reshape(shape)