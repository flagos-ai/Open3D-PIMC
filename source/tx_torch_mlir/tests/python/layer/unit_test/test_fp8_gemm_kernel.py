"""验证 kernel.py 中 tilelang 实现的 fp8_gemm 正确性。

fp8_gemm 计算 C[M,N] = A[M,K] @ B[N,K]^T，采用 block-wise FP8 缩放：
  - A 的 scale: per-row、每 128 个 K 一组   -> a_s 形状 (M, K/128)
  - B 的 scale: 128x128 blockwise          -> b_s 形状 (N/128, K/128)

测试方法：
  1. 随机生成 fp32 的 A_real / B_real
  2. 按 block 量化成 fp8，同时得到对应 scale
  3. 调用 tilelang fp8_gemm 得到 out (bf16)
  4. 用自定义算子 rpu::fp8_gemm_op 在 fp32 下反量化做参考 matmul (ref)
  5. 用余弦相似度 + 相对误差比较 (fp8 + bf16 累加本身有精度损失)

"""

import torch
import torch_mlir.layer.tx_ops

try:
    import pytest
except ImportError:  # 允许在没装 pytest 的环境下直接 python 运行
    pytest = None

from kernel import fp8_gemm, act_quant
# 注册自定义算子 rpu::fp8_gemm_op（参考实现，作为正确性 oracle）
from torch_mlir.layer import tx_quant_ops  # noqa: F401

# kernel 默认 out_dtype=bf16，而 fp8_gemm 用 torch.get_default_dtype() 创建输出张量，
# 所以默认 dtype 必须是 bf16 才能匹配 kernel。
torch.set_default_dtype(torch.bfloat16)

GROUP = 128
FP8_MAX = 448.0  # float8_e4m3fn 的最大可表示绝对值


def _quant_args(e8m0):
    """把 e8m0 标志映射到 act_quant_op 的 (scale_fmt, scale_dtype)。"""
    scale_fmt = "ue8m0" if e8m0 else None                       # 触发 scale round 到 2 的幂
    scale_dtype = torch.float8_e8m0fnu if e8m0 else None        # scale 存储 dtype（None=fp32）
    broadcast_num = 1#4 if e8m0 else 1                            # (128 // 32)
    return scale_fmt, scale_dtype, broadcast_num


def _run_case(M, K, N, seed=0, e8m0=False):
    assert torch.cuda.is_available(), "需要 GPU"
    torch.manual_seed(seed)
    device = "cuda"

    a_real = torch.randn(M, K, device=device, dtype=torch.bfloat16)
    b_real = torch.randn(N, K, device=device, dtype=torch.bfloat16)

    scale_fmt, scale_dtype, broadcast_num = _quant_args(e8m0)
    a_fp8, a_s = torch.ops.rpu.act_quant_a_op(a_real, GROUP, broadcast_num, scale_dtype)
    b_fp8, b_s = torch.ops.rpu.act_quant_b_op(b_real, GROUP, broadcast_num, scale_dtype)

    # print("------------------------")
    # print(f"scale_mode={'e8m0' if e8m0 else 'fp32'}")
    # print(a_fp8.shape, a_fp8.dtype)
    # print(a_s.shape, a_s.dtype)
    # print(b_fp8.shape, b_fp8.dtype)
    # print(b_s.shape, b_s.dtype)

    if e8m0:
        # kernel 原生支持 e8m0 scale（内部按 uint8 字节解码 2^(e-127)）。
        # 参考算子用 fp32 scale（e8m0 是精确 2 的幂，.float() 无损）。
        
        #a_fp8, a_s = act_quant(a_real, GROUP, "ue8m0")
        out = fp8_gemm(a_fp8, a_s, b_fp8, b_s, scale_dtype=torch.float8_e8m0fnu)

        a_fp8, a_s = torch.ops.rpu.act_quant_a_op(a_real, GROUP, 128 // 32, scale_dtype)
        b_fp8, b_s = torch.ops.rpu.act_quant_b_op(b_real, GROUP, 128 // 32, scale_dtype)

        print("a_s:", tuple(a_s.shape), a_s.dtype)
        print("b_s:", tuple(b_s.shape), b_s.dtype)

        ref = torch.ops.rpu.fp8_gemm_op(a_fp8, a_s.float(), b_fp8, b_s.float(), 32)
    else:
        out = fp8_gemm(a_fp8, a_s, b_fp8, b_s)                          # (M, N), bf16
        ref = torch.ops.rpu.fp8_gemm_op(a_fp8, a_s, b_fp8, b_s, GROUP)  # (M, N), bf16 参考

    out_f = out.float()
    ref_f = ref.float()
    cos = torch.nn.functional.cosine_similarity(
        out_f.flatten(), ref_f.flatten(), dim=0
    ).item()
    rel = ((out_f - ref_f).abs().sum() / ref_f.abs().sum().clamp(min=1e-6)).item()

    print(f"[M={M} K={K} N={N}] out={tuple(out.shape)} {out.dtype} "
          f"cos_sim={cos:.6f} rel_err={rel:.6f}")
    return cos, rel


_CASES = [
    (256, 512, 512),
    (128, 1024, 256),
    (512, 256, 1024),
]


def _run_batched_case(B, M, K, N, seed=0):
    """验证 fp8_gemm_op 支持 a 为 3D [B, M, K]：3D 结果应与逐 batch 调 2D op 逐元素相等。"""
    assert torch.cuda.is_available(), "需要 GPU"
    torch.manual_seed(seed)
    device = "cuda"

    a_real = torch.randn(B, M, K, device=device, dtype=torch.bfloat16)
    b_real = torch.randn(N, K, device=device, dtype=torch.bfloat16)

    a_fp8, a_s = torch.ops.rpu.act_quant_a_op(a_real, GROUP, 1, None)   # a_fp8:[B,M,K]  a_s:[B*M,K/GROUP]
    b_fp8, b_s = torch.ops.rpu.act_quant_b_op(b_real, GROUP, 1, None)

    out3d = torch.ops.rpu.fp8_gemm_op(a_fp8, a_s, b_fp8, b_s, GROUP)    # [B, M, N]
    assert tuple(out3d.shape) == (B, M, N), f"3D 输出 shape 错误: {tuple(out3d.shape)}"

    # a_s 是展平的 [B*M, K/GROUP]，逐 batch 参考需按 batch 切回 [M, K/GROUP]
    a_s_bmk = a_s.reshape(B, M, -1)
    ref = torch.stack([
        torch.ops.rpu.fp8_gemm_op(a_fp8[i], a_s_bmk[i], b_fp8, b_s, GROUP)
        for i in range(B)
    ], dim=0)                                                          # [B, M, N]

    out_f = out3d.float()
    ref_f = ref.float()
    cos = torch.nn.functional.cosine_similarity(
        out_f.flatten(), ref_f.flatten(), dim=0
    ).item()
    rel = ((out_f - ref_f).abs().sum() / ref_f.abs().sum().clamp(min=1e-6)).item()
    print(f"[B={B} M={M} K={K} N={N}] out={tuple(out3d.shape)} {out3d.dtype} "
          f"cos_sim={cos:.6f} rel_err={rel:.6f}")
    # 两条路径数学等价，仅 GPU fp32 matmul 累加顺序不同导致 bf16 ULP 级差异，阈值收紧。
    assert cos > 0.9999, f"3D 与逐 batch 2D 余弦相似度过低: {cos}"
    assert rel < 0.01, f"3D 与逐 batch 2D 相对误差过大: {rel}"
    return cos, rel


_BATCHED_CASES = [
    (2, 256, 512, 512),
    (4, 128, 1024, 256),
]


def _check(M, K, N, e8m0=False):
    cos, rel = _run_case(M, K, N, e8m0=e8m0)
    assert cos > 0.99, f"余弦相似度过低: {cos}"
    assert rel < 0.05, f"相对误差过大: {rel}"


if pytest is not None:
    @pytest.mark.parametrize("e8m0", [False, True], ids=["fp32_scale", "e8m0_scale"])
    @pytest.mark.parametrize("M,K,N", _CASES)
    def test_fp8_gemm_correctness(M, K, N, e8m0):
        _check(M, K, N, e8m0=e8m0)

    @pytest.mark.parametrize("B,M,K,N", _BATCHED_CASES)
    def test_fp8_gemm_op_batched(B, M, K, N):
        _run_batched_case(B, M, K, N)


if __name__ == "__main__":
    for e8m0 in (False, True):
        print(f"\n========== scale_dtype = {'e8m0' if e8m0 else 'fp32'} ==========")
        for M, K, N in _CASES:
            cos, rel = _run_case(M, K, N, e8m0=e8m0)
            if cos is None:
                print("  -> SKIP")
                break
            status = "PASS" if (cos > 0.99 and rel < 0.05) else "FAIL"
            print(f"  -> {status}")
    print("\n========== batched a [B, M, K] ==========")
    for B, M, K, N in _BATCHED_CASES:
        _run_batched_case(B, M, K, N)
        print("  -> PASS")
    print("done.")
