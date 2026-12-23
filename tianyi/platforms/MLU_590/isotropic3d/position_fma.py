"""One-round binary32 scale*x+0.5 using device integer tensors."""

import torch

HIDDEN = 1 << 23
FRAC_MASK = HIDDEN - 1
MAX_INPUT = 1 << 18


def _significand_exponent(bits):
    exponent = (bits >> 23) & 255
    significand = (bits & FRAC_MASK) | torch.where(exponent == 0, 0, HIDDEN)
    return significand, exponent.clamp_min(1) - 150


def _leading_bit(magnitude):
    """Index of the highest set bit, with zero handled at final packing."""
    index = torch.zeros_like(magnitude)
    for shift in (32, 16, 8, 4, 2, 1):
        upper = magnitude >> shift
        high = upper != 0
        magnitude = torch.where(high, upper, magnitude)
        index = index + torch.where(high, shift, 0)
    return index


def _rounded_bits(total, exponent):
    magnitude = torch.where(total < 0, torch.zeros_like(total) - total, total)
    leading = _leading_bit(magnitude)
    discard = (leading - 23).clamp_min(0)
    kept = magnitude >> discard
    residue = magnitude - (kept << discard)
    halfway = torch.ones_like(discard) << (discard - 1).clamp_min(0)
    up = (discard > 0) & (
        (residue > halfway) | ((residue == halfway) & ((kept & 1) != 0))
    )
    significand = (kept << (23 - leading).clamp_min(0)) + up.to(torch.int64)
    biased = (exponent + leading + 127) << 23
    # An increment to 2**24 naturally carries into the encoded exponent.
    bits = (biased + significand - HIDDEN) | torch.where(total < 0, 1 << 31, 0)
    return torch.where(total == 0, 0, bits).to(torch.int32)


def fused_position(x, scale):
    """Compute fmaf(scale, x, .5f) for bounded FP32 x and pinned level scales.

    Scale values come from the frozen positive FP32 HashGrid level table.
    The bounded normalized-geometry diagnostic also allows extrapolated inputs
    up to +/-2**18, keeping the original signed floor conversion in range.
    """
    if (
        x.dtype != torch.float32
        or scale.dtype != torch.float32
        or x.device != scale.device
    ):
        raise ValueError("position operands must be FP32 and colocated")
    if not bool(((x >= -MAX_INPUT) & (x <= MAX_INPUT)).all()):
        raise ValueError("nonfinite or out-of-domain diagnostic positions")

    x_bits = x.contiguous().view(torch.int32).to(torch.int64)
    s_bits = scale.contiguous().view(torch.int32).to(torch.int64)
    xm, xe = _significand_exponent(x_bits)
    sm, se = _significand_exponent(s_bits)
    product = xm * sm
    exponent = xe + se

    # Keep the product's integer grid whenever 0.5 fits. For small products,
    # align to 2**-62 and jam discarded bits into bit 0. For that branch the
    # binary32 rounding midpoint is an even multiple of this unit, so the
    # sticky bit preserves its side of the midpoint for either product sign.
    common = exponent.clamp_min(-62)
    drop = (common - exponent).clamp_max(62)
    aligned = product >> drop
    sticky = product != (aligned << drop)
    aligned = aligned | sticky.to(torch.int64)
    half = torch.ones_like(common) << (-1 - common)
    total = half + torch.where(x_bits < 0, -aligned, aligned)
    return _rounded_bits(total, common).contiguous().view(torch.float32)


class _PositionFma(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale):
        if scale.requires_grad:
            raise ValueError("the frozen level scales are constants")
        ctx.save_for_backward(scale)
        ctx.input_shape = x.shape
        return fused_position(x, scale)

    @staticmethod
    def backward(ctx, grad):
        (scale,) = ctx.saved_tensors
        # The source differentiates fmaf's underlying affine map prior to
        # floor. Keeping this expression differentiable preserves double backward.
        return (grad * scale).sum_to_size(ctx.input_shape), None


def position_fma(x, scale):
    return _PositionFma.apply(x, scale)
