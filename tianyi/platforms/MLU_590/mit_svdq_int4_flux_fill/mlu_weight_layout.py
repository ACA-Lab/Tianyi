"""Restore Nunchaku INT4 weight, scale and low-rank layouts."""

import torch


def unpack_int4_weight(packed):
    """Inverse of official NunchakuWeightPacker(bits=4).pack_weight."""
    assert packed.dtype == torch.int8 and packed.ndim == 2
    n, half_k = packed.shape
    k = half_k * 2
    assert n % 128 == 0 and k % 128 == 0
    words = packed.contiguous().view(torch.int32)
    shifts = torch.arange(0, 32, 4, device=packed.device, dtype=torch.int32)
    # The official packer permutes ten dimensions before packing eight nibbles.
    # CNNL bitwise kernels reject the literal ten-dimensional CUDA layout.
    # Shift in two dimensions, remove only size-one axes, then permute eight.
    q = words.reshape(-1, 1).bitwise_right_shift(shifts).bitwise_and(15)
    q = q.reshape(n // 128, k // 64, 8, 8, 4, 2, 2, 8)
    q = q.permute(0, 2, 5, 3, 1, 6, 4, 7).contiguous().reshape(n, k)
    return torch.where(q >= 8, q - 16, q).to(torch.int8)


def unpack_scale(packed, channels, groups):
    """Inverse of pack_scale(group_size=64 or -1), including smooth vectors."""
    assert channels % 128 == 0 and packed.numel() == channels * groups
    return (
        packed.reshape(channels // 128, groups, 1, 8, 4, 2, 2)
        .permute(0, 2, 3, 5, 4, 6, 1)
        .contiguous()
        .reshape(channels, groups)
    )


def unpack_lowrank(packed, down):
    """Exact official unpack_lowrank_weight layout, independent of CUDA extension."""
    c, r = packed.shape
    if down:
        rp, cp = r // 16, c // 16
    else:
        cp, rp = c // 16, r // 16
    v = (
        packed.reshape(cp, rp, 8, 4, 2, 2, 1, 2)
        .permute(0, 1, 4, 2, 6, 5, 3, 7)
        .contiguous()
        .reshape(cp, rp, 16, 16)
    )
    if down:
        return v.permute(1, 2, 0, 3).contiguous().reshape(r, c)
    return v.permute(0, 2, 1, 3).contiguous().reshape(c, r)


def unpack_awq_int4(packed, channels, in_features):
    """Inverse official TinyChat pack_w4, as reinterpreted INT32 by Nunchaku."""
    assert packed.dtype == torch.int32 and channels % 4 == 0 and in_features % 64 == 0
    v = (
        packed.contiguous()
        .view(torch.int16)
        .reshape(channels // 4, in_features // 64, 4, 16)
        .permute(0, 2, 1, 3)
        .contiguous()
        .reshape(-1, 1, 8)
        .to(torch.int32)
    )
    shifts = torch.arange(0, 16, 4, device=packed.device, dtype=torch.int32).reshape(
        1, 4, 1
    )
    return (
        v.bitwise_right_shift(shifts)
        .bitwise_and(15)
        .reshape(channels, in_features)
        .to(torch.int8)
    )
