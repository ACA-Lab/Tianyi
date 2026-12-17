"""BF16 patch projection and joint attention for LingBot's MoE transformer."""

import math

import torch


def exponent_scale(values):
    bits = values.contiguous().view(torch.int32)
    return (bits & 0x7F800000).view(torch.float32)


def project_patches(tokens, weight, bias):
    # The 64-channel projection accumulates eight products per shared exponent.
    inputs = tokens.reshape(-1, 64).bfloat16().float()
    weights = weight.float().t().contiguous()
    acc = inputs.new_zeros((inputs.size(0), weight.size(0)))
    for start in range(0, 64, 8):
        block = inputs[:, start : start + 8].contiguous()
        rows = weights[start : start + 8]
        bounds = exponent_scale(block).unsqueeze(-1) * exponent_scale(rows)
        peak = torch.maximum(acc.abs(), bounds.amax(dim=1))
        step = exponent_scale(peak.clamp_min(2**-80)) * 2**-24
        scale = 1.0 / step
        partial = (acc * scale).int()
        for index, row in enumerate(rows):
            product = block[:, index : index + 1] * row
            partial = partial + (product * scale).int()

        # Undo rounding away from zero when converting the integer sum to FP32.
        rounded = partial.float()
        overshoot = rounded.int().abs() > partial.abs()
        acc = (rounded.view(torch.int32) - overshoot.int()).view(torch.float32) * step
    output = (acc + bias.bfloat16().float()).bfloat16()
    return output.reshape(*tokens.shape[:-1], weight.size(0))


def joint_attention(query, key, value):
    # Reverse 64-key tiles match the unmasked A100 reduction order.
    query, key, value = (
        x.transpose(1, 2).contiguous().float() for x in (query, key, value)
    )
    scale = math.log2(math.e) / math.sqrt(query.size(-1))
    maximum = total = denominator = None
    for keys, values in reversed(list(zip(key.split(64, -2), value.split(64, -2)))):
        scores = query @ keys.transpose(-1, -2)
        peak = scores.amax(-1, keepdim=True)
        if maximum is not None:
            peak = torch.maximum(maximum, peak)
            factor = torch.exp2((maximum - peak) * scale)
            total.mul_(factor)
            denominator.mul_(factor)
        weights = torch.exp2(scores.mul_(scale).sub_(peak * scale))
        weighted = weights.bfloat16().float() @ values
        mass = weights.sum(-1, keepdim=True)
        if maximum is None:
            total, denominator = weighted, mass
        else:
            total.add_(weighted)
            denominator.add_(mass)
        maximum = peak
    return total.div_(denominator).bfloat16().transpose(1, 2).contiguous()


def solve_corrector(matrix, rhs):
    """Solve the two-row UniPC corrector with FP32 partial pivoting."""
    swap = matrix[1, 0].abs() > matrix[0, 0].abs()
    top = torch.where(swap, matrix[1], matrix[0])
    bottom = torch.where(swap, matrix[0], matrix[1])
    first = torch.where(swap, rhs[1], rhs[0])
    second = torch.where(swap, rhs[0], rhs[1])
    ratio = bottom[0] / top[0]
    y = (second - ratio * first) / (bottom[1] - ratio * top[1])
    return torch.stack(((first - top[1] * y) / top[0], y))
