"""验证 act_dequant_op：直接比较 act_quant_op 的输入 x 与
act_dequant_op(act_quant_op(x)) 的往返(round-trip)输出。

x --act_quant_op--> (y_fp8, s) --act_dequant_op--> x_hat
比较 x 与 x_hat（block-wise FP8 有损量化，期望高 cos、低相对误差）。
"""

import torch
from torch_mlir.layer import tx_fp8_ops  # noqa: F401 (注册 rpu::act_quant_op / act_dequant_op)

BLOCK = 128


def _metrics(out, ref):
    out, ref = out.flatten().float(), ref.flatten().float()
    cos = torch.nn.functional.cosine_similarity(out, ref, dim=0).item()
    rel = ((out - ref).abs().sum() / ref.abs().sum().clamp(min=1e-6)).item()
    mx = (out - ref).abs().max().item()
    return cos, rel, mx


def _run(M, N, scale_fmt=None, seed=0):
    torch.manual_seed(seed)
    x = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
    scale_dtype = torch.float8_e8m0fnu #if scale_fmt == "ue8m0" else torch.float32

    y, s = torch.ops.rpu.act_quant_b_op(x, BLOCK, scale_dtype=scale_dtype)
    x_hat = torch.ops.rpu.act_dequant_op(y, s, BLOCK, torch.bfloat16)

    assert x_hat.shape == x.shape and x_hat.dtype == x.dtype
    cos, rel, mx = _metrics(x_hat, x)
    print(f"[M={M} N={N} scale_fmt={scale_fmt}] round-trip: "
          f"cos={cos:.6f} rel={rel:.6f} max_abs_diff={mx:.4f}  "
          f"{'PASS' if cos > 0.99 and rel < 0.1 else 'FAIL'}")
    return cos, rel


if __name__ == "__main__":
    assert torch.cuda.is_available(), "需要 GPU"
    for M, N in [(256, 512), (128, 1024), (512, 256)]:
        _run(M, N, scale_fmt=None)
    print("done.")
