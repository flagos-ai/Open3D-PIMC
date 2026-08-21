import torch
import torch_mlir.layer.tx_ops


def _dequantize_v4_kv_cache(
    quant_kv_cache: torch.Tensor,
    head_size: int = 512,
    rope_head_dim: int = 64,
    quant_block: int = 64,
    out_dtype: torch.dtype = None
) -> torch.Tensor:
    """
    将 FP8 E4M3 数据和 UE8M0 Scale 反量化为 FP32 或 BF16。
    """

    if out_dtype is None:
        out_dtype = torch.bfloat16

    page_num, block_size, cache_head_dim = quant_kv_cache.shape

    quant_kv_cache = quant_kv_cache.reshape(page_num, -1)

    # scale 区在 insert 时按 scale_dim=(num_blocks+1) 字节/位置交错存储(7 scale + 1 pad)，
    # 必须整块读成 (block_size, scale_dim) 再丢掉最后一列 pad，不能拆成 scale 连续段 + pad 连续段
    num_blocks = (head_size - rope_head_dim) // quant_block
    scale_dim = num_blocks + 1
    nope_fp8, nope_scale, rope_uint8 = torch.split(quant_kv_cache,
                                                   [(head_size - rope_head_dim) * block_size,
                                                    scale_dim * block_size,
                                                    rope_head_dim * 2 * block_size],
                                                   dim = -1)

    nope_fp8 = nope_fp8.reshape(page_num, block_size, -1)
    nope_scale = nope_scale.reshape(page_num, block_size, scale_dim)[..., :num_blocks]
    rope_uint8 = rope_uint8.reshape(page_num, block_size, -1)

    # print(nope_fp8.shape, nope_fp8.dtype)
    # print(nope_scale.shape, nope_scale.dtype)
    # print(rope_uint8.shape, rope_uint8.dtype)

    bs, seq_len, head_dim = nope_fp8.shape
    num_blocks = nope_scale.shape[-1]

    nope_scale_fp = torch.exp2(nope_scale.view(torch.uint8).to(torch.float32) - 127.0)
    nope_scale_fp_reshaped = nope_scale_fp.unsqueeze(-1).to(out_dtype)
    # nope_fp8 是 uint8 buffer，需按位重解释回 fp8_e4m3 再转 out_dtype（不能直接 .to，那样是整数值转换）
    nope_fp = nope_fp8.view(torch.float8_e4m3fn).to(out_dtype)
    nope_fp_reshaped = nope_fp.view(bs, seq_len, num_blocks, quant_block)

    nope_dequant_reshaped = nope_fp_reshaped * nope_scale_fp_reshaped

    nope_dequant = nope_dequant_reshaped.view(bs, seq_len, head_dim)

    #print(nope_dequant.shape, nope_dequant.dtype)

    rope_fp = rope_uint8.view(out_dtype)

    #print(rope_fp.shape, rope_fp.dtype)

    kv_combined = torch.cat([nope_dequant, rope_fp], dim=-1)

    return kv_combined.reshape(1, page_num * block_size, -1)


if __name__ == "__main__":

    bs, seq_len, head_size = 1, 256, 512
    rope_head_dim = 64
    quant_block = 64
    kv = torch.randn((bs, seq_len, head_size), dtype=torch.bfloat16)
    cache = torch.zeros((128, 64, 584), dtype=torch.uint8)
    cache_loc = torch.arange(0,  seq_len, 1, dtype=torch.int64).unsqueeze(0)
    q_lens = torch.tensor([bs], dtype=torch.int64).unsqueeze(0)

    cache = torch.ops.rpu.quant_v4_kv_insert_op(cache, kv, cache_loc, q_lens)

    cache_used = cache[:4, :, :]#.reshape(4, -1)

    kv_dequant = _dequantize_v4_kv_cache(cache_used)

    print(kv_dequant.shape, kv_dequant.dtype)

    # kv_dequant = _dequantize_v4_kv_cache(kv_combined)

    out_f = kv_dequant.float()
    ref_f = kv.float()
    cos = torch.nn.functional.cosine_similarity(
        out_f.flatten(), ref_f.flatten(), dim=0
    ).item()
    rel = ((out_f - ref_f).abs().sum() / ref_f.abs().sum().clamp(min=1e-6)).item()

    #print(kv_combined.shape, kv_combined.dtype)
    print(f"out={tuple(kv_dequant.shape)} {kv_dequant.dtype} "
            f"cos_sim={cos:.6f} rel_err={rel:.6f}")

    # output = torch.ops.rpu.set_paged_kv_op(cache, kv_combined, cache_loc, q_lens)
    
    # print(output.shape, output.dtype)
