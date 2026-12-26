"""Decode the native Nunchaku INT4 checkpoint layouts on MLU."""

import torch


def require_mlu(t):
    assert t.device.type == "mlu", str(t.device)


def unpack_int4_weight(packed):
    require_mlu(packed)
    assert packed.dtype == torch.int8 and packed.ndim == 2
    n, halfk = packed.shape
    k = halfk * 2
    assert n % 128 == 0 and k % 128 == 0
    # Inverse official pack_weight permute(0,5,6,1,3,8,2,7,4,9).
    words = packed.contiguous().view(torch.int32).reshape(-1, 1)
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=packed.device)
    # CNNL rejects rank10 broadcast bit shifts; evaluate the same operation as rank2.
    q = ((words >> shifts.reshape(1, 8)) & 15).reshape(
        n // 128, k // 64, 8, 8, 4, 2, 2, 8
    )
    # Eliminate only constant unit axes before rank8 permutation; same original layout.
    q = q.permute(0, 2, 5, 3, 1, 6, 4, 7).contiguous().reshape(n, k)
    return torch.where(q >= 8, q - 16, q).to(torch.int8)


def unpack_scale(packed, n, groups=1):
    require_mlu(packed)
    assert n % 128 == 0 and packed.numel() == n * groups
    # Inverse official pack_scale for warp_n128, INT4 group64 or vector group-1.
    return (
        packed.reshape(n // 128, groups, 1, 8, 4, 2, 2)
        .permute(0, 2, 3, 5, 4, 6, 1)
        .contiguous()
        .reshape(n, groups)
    )


def unpack_lowrank(packed, down):
    require_mlu(packed)
    c, r = packed.shape
    assert c % 16 == r % 16 == 0
    # Same explicit inverse as the official unpack_lowrank_weight.
    if down:
        rp, cp = r // 16, c // 16
    else:
        cp, rp = c // 16, r // 16
    w = (
        packed.reshape(cp, rp, 8, 4, 2, 2, 1, 2)
        .permute(0, 1, 4, 2, 6, 5, 3, 7)
        .contiguous()
        .reshape(cp, rp, 16, 16)
    )
    return (
        w.permute(1, 2, 0, 3).contiguous().reshape(r, c)
        if down
        else w.permute(0, 2, 1, 3).contiguous().reshape(c, r)
    )


def quantize_activation(x, smooth, *, unsigned=False, shift=0.0):
    """Original BF16/F16 division; CUDA's unrounded F32 scale for quantization.
    Scale storage rounds to input dtype; round-to-nearest-even + saturation.
    Returns logical INT4 values and original stored scales, all on MLU.
    """
    require_mlu(x)
    require_mlu(smooth)
    assert (
        x.dtype in (torch.bfloat16, torch.float16)
        and x.shape[-1] % 64 == 0
        and smooth.numel() == x.shape[-1]
    )
    original_shape = x.shape
    x = x.reshape(-1, x.shape[-1])
    a = (
        ((x + shift).to(x.dtype) / smooth).to(x.dtype)
        if shift
        else (x / smooth).to(x.dtype)
    )
    grouped = a.reshape(a.shape[0], -1, 64)
    bound = 15.0 if unsigned else 7.0
    scale = grouped.abs().amax(-1).float() * torch.tensor(
        1.0 / bound, dtype=torch.float32, device=x.device
    )
    normalized = grouped.float() * scale.reciprocal().unsqueeze(-1)
    q = (
        torch.where(scale.unsqueeze(-1) == 0, torch.zeros_like(normalized), normalized)
        .round()
        .clamp(0 if unsigned else -8, int(bound))
        .to(torch.int8)
    )
    return q.reshape(original_shape), scale.to(x.dtype)


def grouped_int4_mm_original_accum(qact, ascales, qweight, wscales):
    """Exact original group rounding sequence from CUDA apply_scales(fpsum_warp).
    gemm_w4a4_kernel selects USE_FP32_ACCUM=false, including BF16.
    INT32 dot -> BF16; activation*weight scale -> BF16; FMA -> BF16 per group.
    """
    for t in (qact, ascales, qweight, wscales):
        require_mlu(t)
    m, k = qact.shape
    n = qweight.shape[0]
    dtype = ascales.dtype
    assert dtype in (torch.bfloat16, torch.float16) and wscales.dtype == dtype
    out = torch.zeros((m, n), dtype=dtype, device=qact.device)
    for g in range(k // 64):
        dot = (
            qact[:, g * 64 : (g + 1) * 64].float()
            @ qweight[:, g * 64 : (g + 1) * 64].float().T
        ).to(dtype)
        scale = (ascales[:, g].unsqueeze(-1) * wscales[:, g].unsqueeze(0)).to(dtype)
        out = torch.addcmul(out.float(), dot.float(), scale.float()).to(dtype)
    return out


def unpack_awq_weight(packed):
    """Inverse physical AWQ interleave4/kShuffle layout in original gemv_awq.cu.
    Output logical unsigned q values [OC,IC], all on MLU.
    """
    require_mlu(packed)
    assert packed.dtype == torch.int32 and packed.ndim == 2
    ob, halfk = packed.shape
    n = ob * 4
    k = halfk * 2
    assert k % 64 == 0
    shift = torch.arange(0, 32, 4, dtype=torch.int32, device=packed.device)
    raw = (packed.reshape(-1, 1) >> shift.reshape(1, 8)) & 15
    # dequantize_s4_to_fp16x2 emits nibble order 0,4,1,5,2,6,3,7.
    raw = raw[:, torch.tensor([0, 4, 1, 5, 2, 6, 3, 7], device=packed.device)]
    raw = raw.reshape(ob, k // 64, 4, 2, 4, 4, 2)
    return raw.permute(0, 2, 1, 3, 5, 4, 6).contiguous().reshape(n, k).to(torch.int8)


def dequantize_awq(q, wscale, wzero):
    """CUDA __hfma2(unsigned_q, scale, additive_zero), single BF16/F16 rounding."""
    for t in (q, wscale, wzero):
        require_mlu(t)
    n, k = q.shape
    assert wscale.shape == wzero.shape == (k // 64, n)
    return (
        torch.addcmul(
            wzero.T.float().unsqueeze(-1),
            q.reshape(n, k // 64, 64).float(),
            wscale.T.float().unsqueeze(-1),
        )
        .to(wscale.dtype)
        .reshape(n, k)
    )
