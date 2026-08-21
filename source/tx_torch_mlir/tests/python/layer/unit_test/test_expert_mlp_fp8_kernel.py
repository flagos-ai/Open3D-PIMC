"""验证 rpu::expert_mlp_w8a8_fp8_op（w8a8 blockwise FP8 MoE expert MLP）的精度。

参考 test_act_quant_kernel.py / test_fp8_gemm_kernel.py 的写法：
  - golden : rpu::expert_mlp_op —— 全 bf16 稠密参考（无量化）
  - 被测   : rpu::expert_mlp_w8a8_fp8_op —— 权重按 blockwise 量化成 fp8、激活运行时量化

两者用同一份 bf16 真实权重（fp8 路径额外把权重量化成 fp8+scale），因此差异 = w8a8
FP8 端到端量化误差（权重量化 + 激活量化 + fp8 累加）。用余弦相似度 + 相对误差衡量。

MLP 结构（两 op 完全一致）: down_proj(silu(gate_proj(x)) * up_proj(x))，逐 expert 处理，
输出 [B, S*K, H]（不做 expert 规约）。
"""

import torch
import torch_mlir.layer.tx_ops                     # noqa: F401  注册 rpu::expert_mlp_op
from torch_mlir.layer import tx_quant_ops          # noqa: F401  注册 fp8 op + act_quant_b_op

try:
    import pytest
except ImportError:                                # 允许无 pytest 直接 python 运行
    pytest = None

torch.set_default_dtype(torch.bfloat16)

GROUP = 128


def _metrics(out, ref):
    out, ref = out.flatten().float(), ref.flatten().float()
    cos = torch.nn.functional.cosine_similarity(out, ref, dim=0).item()
    rel = ((out - ref).abs().sum() / ref.abs().sum().clamp(min=1e-6)).item()
    return cos, rel


def _quant_experts(w, scale_dtype):
    """逐 expert 把 [E, N, K] 权重按 128x128 blockwise 量化成 fp8。

    返回 (w_fp8 [E,N,K], w_scale [E, N/128, K/128])。
    """
    E = w.shape[0]
    fp8, scales = [], []
    for e in range(E):
        y, s = torch.ops.rpu.act_quant_b_op(w[e], GROUP, 1, scale_dtype)
        fp8.append(y)
        scales.append(s.float())                   # scale 统一 fp32 参与 fp8 op
    return torch.stack(fp8, 0), torch.stack(scales, 0)


def _run_case(B, S, H, I, E, K, swiglu_limit=0.0, seed=0):
    assert torch.cuda.is_available(), "需要 GPU"
    assert H % GROUP == 0 and I % GROUP == 0, "H/I 必须是 128 的倍数（blockwise 量化）"
    torch.manual_seed(seed)
    device = "cuda"

    x = torch.randn(B, S, H, device=device, dtype=torch.bfloat16)

    # 每个 token 选 K 个不同 expert（topk 随机分数），mirror 真实 MoE 路由
    scores = torch.randn(B, S, E, device=device)
    expert_id = scores.topk(K, dim=-1).indices.to(torch.int32)          # [B, S, K]

    up_real = torch.randn(E, I, H, device=device, dtype=torch.bfloat16)
    gate_real = torch.randn(E, I, H, device=device, dtype=torch.bfloat16)
    down_real = torch.randn(E, H, I, device=device, dtype=torch.bfloat16)

    # golden：全 bf16 稠密参考
    ref = torch.ops.rpu.expert_mlp_op(
        x, expert_id, up_real, gate_real, down_real, E, K, swiglu_limit
    )

    # 被测：权重量化成 fp8 后走 w8a8 fp8 op（激活由 op 内部运行时量化）
    up_fp8, up_s = _quant_experts(up_real, None)
    gate_fp8, gate_s = _quant_experts(gate_real, None)
    down_fp8, down_s = _quant_experts(down_real, None)

    out = torch.ops.rpu.expert_mlp_w8a8_fp8_op(
        x, expert_id,
        up_fp8, up_s, gate_fp8, gate_s, down_fp8, down_s,
        E, K, swiglu_limit, 0, GROUP,
    )

    assert tuple(out.shape) == tuple(ref.shape) == (B, S * K, H)
    cos, rel = _metrics(out, ref)
    print(f"[B={B} S={S} H={H} I={I} E={E} K={K} swiglu={swiglu_limit}] "
          f"out={tuple(out.shape)} {out.dtype} cos_sim={cos:.6f} rel_err={rel:.6f}")
    return cos, rel


_CASES = [
    # (B, S, H, I, E, K)
    (1, 64, 256, 512, 8, 2),
    (1, 32, 512, 256, 4, 2),
    (2, 16, 128, 256, 8, 1),
]


def _check(B, S, H, I, E, K, swiglu_limit=0.0):
    cos, rel = _run_case(B, S, H, I, E, K, swiglu_limit=swiglu_limit)
    # 与 test_fp8_gemm_kernel 不同：那里 out/ref 共用同一份 fp8 数据，只比算法差异；
    # 这里是「w8a8 fp8」对「全 bf16」的端到端量化误差（权重量化 + 两次激活量化 + swiglu 叠加），
    # e4m3 仅 3 位尾数，L1 相对误差本就在 ~5-10%，故以 cos 为主判据、rel 放宽到 0.10。
    assert cos > 0.99, f"余弦相似度过低: {cos}"
    assert rel < 0.10, f"相对误差过大: {rel}"


if pytest is not None:
    @pytest.mark.parametrize("swiglu_limit", [0.0, 7.0], ids=["no_limit", "swiglu7"])
    @pytest.mark.parametrize("B,S,H,I,E,K", _CASES)
    def test_expert_mlp_fp8_precision(B, S, H, I, E, K, swiglu_limit):
        _check(B, S, H, I, E, K, swiglu_limit=swiglu_limit)


if __name__ == "__main__":
    for swiglu_limit in (0.0, 7.0):
        print(f"\n========== swiglu_limit = {swiglu_limit} ==========")
        for B, S, H, I, E, K in _CASES:
            cos, rel = _run_case(B, S, H, I, E, K, swiglu_limit=swiglu_limit)
            status = "PASS" if (cos > 0.99 and rel < 0.10) else "FAIL"
            print(f"  -> {status}")
    print("done.")
