"""验证 kernel.py 中 tilelang 实现的 act_quant（block-wise FP8 激活量化）正确性。

act_quant: 输入 x[M,N] (bf16)，沿最后一维按 block_size 分块（每行、每 block_size 列一组），
  - amax = 该组绝对值最大值, clamp(min=1e-4)
  - scale: scale_fmt 为 None -> amax/448 (任意值)；否则 round 到 2 的幂 (ue8m0/MXFP)
  - 非 inplace: 返回 (y_fp8 = clamp(x/scale,±448) 量化, scale[M, N/block_size])
  - inplace   : 量化后再反量化回 bf16，原地写回 x

验证方法（仿 test_fp8_gemm_kernel.py）：
  1. 随机 bf16 输入 x
  2. tilelang act_quant 得 (y_tl, s_tl)
  3. torch 参考实现 act_quant_torch 得 (y_ref, s_ref)
  4. 比较 scale（应完全一致）、fp8 输出（逐元素精确匹配率 + 反量化 cos/rel）

"""

import torch

try:
    import pytest
except ImportError:
    pytest = None

from kernel import act_quant
# act_quant 的 torch 参考实现 + 自定义算子 rpu::act_quant_op（已移至 tx_quant_ops）
#from torch_mlir.layer.tx_fp8_ops import _act_quant
from torch_mlir.layer import tx_fp8_ops  # noqa: F401  (注册 rpu::act_quant_op)

torch.set_default_dtype(torch.bfloat16)

BLOCK = 128
FP8_MAX = 448.0


def _metrics(out, ref):
    out, ref = out.flatten().float(), ref.flatten().float()
    cos = torch.nn.functional.cosine_similarity(out, ref, dim=0).item()
    rel = ((out - ref).abs().sum() / ref.abs().sum().clamp(min=1e-6)).item()
    return cos, rel


def _run_case(M, N, scale_fmt=None, seed=0):
    assert torch.cuda.is_available(), "需要 GPU"
    torch.manual_seed(seed)
    x = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)

    mode = f"scale_fmt={scale_fmt}"
    print("------------------------")
    print(f"[M={M} N={N}] {mode}")

    if scale_fmt == "ue8m0":
        scale_dtype = torch.float8_e8m0fnu
    else:
        scale_dtype = torch.float32

    y_tl, s_tl = act_quant(x, BLOCK, scale_fmt)
    # 参考走注册的自定义算子 rpu::act_quant_op
    y_ref, s_ref = torch.ops.rpu.act_quant_op(x, BLOCK, scale_dtype)

    # scale 比较（应完全一致）
    s_cos, s_rel = _metrics(s_tl, s_ref)
    s_max = (s_tl.float() - s_ref.float()).abs().max().item()

    # fp8 输出比较：逐元素精确匹配率 + 反量化 cos/rel
    exact = (y_tl.float() == y_ref.float()).float().mean().item()
    y_cos, y_rel = _metrics(y_tl, y_ref)

    print(f"  scale: cos={s_cos:.6f} rel={s_rel:.6f} max_abs_diff={s_max:.3e}")
    print(f"  fp8  : exact_match={exact*100:.2f}%  cos={y_cos:.6f} rel={y_rel:.6f}")

    status = "PASS" if (s_cos > 0.99 and s_rel < 0.05) else "FAIL"
    print(f"  -> {status}")
    
    return (mode, s_cos, s_rel, exact, y_cos, y_rel)


_CASES = [
    (256, 512),
    (128, 1024),
    (512, 256),
]


if pytest is not None:
    @pytest.mark.parametrize("M,N", _CASES)
    @pytest.mark.parametrize("scale_fmt", [None, "ue8m0"], ids=["fp32scale", "pow2scale"])
    def test_act_quant_quant(M, N, scale_fmt):
        _, s_cos, s_rel, exact, y_cos, y_rel = _run_case(M, N, scale_fmt=scale_fmt)
        assert s_cos > 0.9999 and s_rel < 1e-3, f"scale 不一致: cos={s_cos} rel={s_rel}"
        assert exact > 0.98, f"fp8 精确匹配率过低: {exact}"
        assert y_cos > 0.999, f"fp8 反量化相似度过低: {y_cos}"


if __name__ == "__main__":
    print("\n========== fp32 scale ==========")
    for M, N in _CASES:
        _run_case(M, N, scale_fmt=None)
    print("\n========== pow2 scale (ue8m0) ==========")
    for M, N in _CASES:
        _run_case(M, N, scale_fmt="ue8m0")
    print("\ndone.")
