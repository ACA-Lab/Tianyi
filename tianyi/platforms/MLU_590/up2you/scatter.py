import sys

import torch


def scatter_mean_out(*, src, index, dim, out):
    if dim != 0 or src.ndim != 2 or index.shape != (src.shape[0], 1):
        raise ValueError("Expected UP2You dim=0 and one broadcast index per source row")
    rows = index[:, 0]
    degree = out.new_zeros((out.shape[0], 1))
    degree.index_add_(0, rows, out.new_ones(index.shape))
    return out.index_add_(0, rows, src).div_(degree.clamp_min_(1))


def scatter_bool_add_(out, *, dim, index, value, reduce):
    if dim != 0 or value is not True or reduce != "add" or out.dtype != torch.bool:
        raise ValueError("Expected UP2You pack bool scatter add with scalar True")
    hits = out.new_zeros(out.shape, dtype=torch.int32)
    hits.scatter_add_(dim, index, torch.ones_like(index, dtype=hits.dtype))
    return out.logical_or_(hits > 0)


MIN_I32 = -(1 << 31)


def _words(tensor):
    # A new trailing singleton has stride 1 even when the input ends in
    # a strided singleton or a broadcast dimension. This keeps storage offset.
    return tensor.unsqueeze(-1).view(torch.int32)


def scatter_max_out(*, src, index, dim, out):
    if (
        sys.byteorder != "little"
        or dim != 0
        or src.ndim not in (1, 2)
        or src.dtype != torch.int64
        or out.dtype != torch.int64
        or index.dtype != torch.int64
        or src.ndim != out.ndim
        or src.shape != index.shape
        or src.shape[1:] != out.shape[1:]
        or not out.is_contiguous()
    ):
        raise ValueError(
            "Expected UP2You dim=0 int64 values, indices and contiguous out"
        )
    if src.numel() == 0:
        return out

    src_lo, src_hi = _words(src).unbind(dim=-1)
    out_lo, out_hi = _words(out).unbind(dim=-1)

    high = out_hi.clone(memory_format=torch.contiguous_format)
    high.scatter_reduce_(
        dim, index, src_hi.contiguous(), reduce="amax", include_self=True
    )
    eligible = src_hi == high.gather(dim, index)

    # Flipping the sign bit orders an unsigned low word as a signed int32.
    # A word participates only if its high word won that output row and column.
    low = torch.where(out_hi == high, out_lo ^ MIN_I32, MIN_I32)
    competing_low = torch.where(eligible, src_lo ^ MIN_I32, MIN_I32)
    low.scatter_reduce_(dim, index, competing_low, reduce="amax", include_self=True)

    # The int32 views already alias the int64 out buffer. No int64 copy or
    # arithmetic is needed here, and the output pointer remains unchanged.
    out_lo.copy_(low ^ MIN_I32)
    out_hi.copy_(high)
    return out


MAX_I32 = (1 << 31) - 1
COUNT_CHUNK = 1 << 30
HALF = 1 << 16
MASK = HALF - 1


def _add_count(low, high, count):
    # Each count is at most COUNT_CHUNK. Both half-word sums fit signed int32.
    bottom = (low & MASK) + (count & MASK)
    upper = ((low >> 16) & MASK) + (count >> 16) + (bottom >> 16)
    carry = upper >> 16
    signed_upper = ((upper + HALF // 2) & MASK) - HALF // 2
    next_low = signed_upper * HALF + (bottom & MASK)

    # Advance the upper 32 bits without evaluating INT32_MAX + 1.
    wrap = (high == MAX_I32) & (carry != 0)
    high_base = torch.where(wrap, MIN_I32, high)
    next_high = high_base + torch.where(wrap, 0, carry)
    return next_low, next_high


def scatter_int64_add_(out, *, dim, index, value, reduce):
    if (
        sys.byteorder != "little"
        or dim != 0
        or value != 1
        or reduce != "add"
        or out.dtype != torch.int64
        or index.dtype != torch.int64
        or out.ndim != 1
        or index.ndim != 1
        or index.device != out.device
    ):
        raise ValueError(
            "Expected UP2You dim=0 int64 degree and indices with scalar add=1"
        )
    if index.numel() == 0:
        return out

    out_low, out_high = _words(out).unbind(dim=-1)
    low, high = out_low, out_high
    for part in index.split(COUNT_CHUNK, dim=0):
        count = out.new_zeros(out.shape, dtype=torch.int32)
        count.scatter_add_(dim, part, torch.ones_like(part, dtype=torch.int32))
        low, high = _add_count(low, high, count)

    # These strided int32 writes alias the original int64 destination.
    out_low.copy_(low)
    out_high.copy_(high)
    return out
