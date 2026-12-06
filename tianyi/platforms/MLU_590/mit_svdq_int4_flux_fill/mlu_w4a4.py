"""Grouped W4A4 operations on MLU.

Batched matmul accumulates 64 integer-valued operands in FP32. The dot
product, group scaling and running sum keep the checkpoint's rounding.
"""

import torch


def quantize_activation(x, smooth, unsigned=False):
    assert x.device.type == smooth.device.type == "mlu"
    assert x.dtype in (torch.bfloat16, torch.float16) and x.shape[-1] % 64 == 0
    dtype = x.dtype
    # CUDA h2div rounds smoothing before group max; fused GELU shift is supplied
    # by the caller and must not be passed to the low-rank down projection.
    values = (x / smooth).to(dtype).reshape(-1, x.shape[-1] // 64, 64)
    limit = 15 if unsigned else 7
    scale_f32 = values.abs().amax(dim=-1).float() * (1.0 / limit)
    # Quantization uses unrounded float scale, while GEMM consumes BF16/FP16.
    inv = torch.where(
        scale_f32 == 0, torch.zeros_like(scale_f32), scale_f32.reciprocal()
    )
    q = torch.round(values.float() * inv.unsqueeze(-1))
    q = q.clamp(0 if unsigned else -8, limit)
    # CUDA cvt.rni on 0 * inf yields INT_MIN; signed saturating pack yields -8.
    if not unsigned:
        q = torch.where((scale_f32 == 0).unsqueeze(-1), -8, q)
    return q.to(torch.int8), scale_f32.to(dtype)


def grouped_int4_gemm(qact, ascales, qweight, wscales, group_batch=8):
    """qact[M,G,64], qweight[N,G,64]; scales[M,G] and [N,G]."""
    assert all(t.device.type == "mlu" for t in [qact, ascales, qweight, wscales])
    assert qact.dtype == qweight.dtype == torch.int8
    assert qact.shape[1:] == qweight.shape[1:] and qact.shape[-1] == 64
    dtype = ascales.dtype
    assert dtype == wscales.dtype
    m, groups, _ = qact.shape
    n = qweight.shape[0]
    acc = torch.zeros((m, n), dtype=dtype, device=qact.device)
    for start in range(0, groups, group_batch):
        end = min(start + group_batch, groups)
        a = qact[:, start:end].permute(1, 0, 2).to(dtype).contiguous()
        b = qweight[:, start:end].permute(1, 2, 0).to(dtype).contiguous()
        # Integer operands are exact in either dtype; FP32 internal accumulation
        # is exact, and BMM output performs the original int2half rounding.
        dots = torch.bmm(a, b)
        for j, group in enumerate(range(start, end)):
            scaled = (ascales[:, group, None] * wscales[None, :, group]).to(dtype)
            # CUDA __hfma2: round integer->half, then one rounded fused update.
            acc = torch.addcmul(
                acc.float(), dots[j].to(dtype).float(), scaled.float()
            ).to(dtype)
    return acc


def lowrank_and_bias(x, down, up, main, bias):
    """CUDA order: main -> model-dtype bias -> FP32 lowrank up accumulation."""
    assert all(t.device.type == "mlu" for t in [x, down, up, main, bias])
    dtype = x.dtype
    low = (x.float() @ down.float().T).to(dtype)
    biased = (main + bias).to(dtype)
    return (biased.float() + low.float() @ up.float().T).to(dtype)


def shifted_gelu(x):
    """Return separate unshifted low-rank and +0.171875 unsigned INT4 inputs."""
    assert x.device.type == "mlu"
    f = x.float()
    y = (f * (0.5 + 0.5 * torch.tanh(0.79788456 * (f + 0.044715 * (f * f * f))))).to(
        x.dtype
    )
    return y, (y + 0.171875).to(x.dtype)
