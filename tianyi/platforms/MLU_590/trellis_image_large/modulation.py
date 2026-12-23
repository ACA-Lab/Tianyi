"""Single-token FP16 modulation, grouped accumulation with one guard bit."""

from functools import partial

import torch


def mma8(x, groups, bias):
    acc = torch.zeros_like(bias, dtype=torch.float32)
    # Individual FP16 products are exactly representable as FP32. Align each to
    # the largest exponent including the incoming FP32 accumulator.
    xs = x.float().reshape(128, 8)
    for u, w in zip(xs.unbind(0), groups.unbind(0)):
        p = w.float() * u
        peak = torch.maximum(p.abs().amax(1), acc.abs())
        # The smallest nonzero half product is 2**-48. Use 2**-48
        # for empty groups too so both power-of-two scales stay finite.
        base = peak.clamp_min(2.0**-48).contiguous().view(torch.int32)
        exponent = base // 8388608
        scale = ((278 - exponent) * 8388608).view(torch.float32)
        inv = ((exponent - 24) * 8388608).view(torch.float32)
        # The signed sum is bounded by 9 * 2**25. No int32 overflow.
        terms = (p * scale.unsqueeze(1)).to(torch.int32)
        total = (acc * scale).to(torch.int32) + terms.sum(1, dtype=torch.int32)
        # Round toward zero at the FP32 accumulator boundary.
        f = total.float()
        over = (f.abs().to(torch.int32) > total.abs()).to(torch.int32)
        acc = (f.view(torch.int32) - over).view(torch.float32) * inv
    return (acc + bias.float()).half().view(1, -1)


def install_modulation(flow):
    layers = [block.adaLN_modulation[1] for block in flow.blocks]
    # All blocks receive the same timestep. Compute their projections together.
    weights = torch.cat([layer.weight.detach() for layer in layers])
    groups = weights.view(-1, 128, 8).transpose(0, 1).contiguous()
    bias = torch.cat([layer.bias.detach() for layer in layers])
    width = layers[0].out_features
    projections = []

    def modulate(index, x):
        if index == 0:
            projections[:] = mma8(x, groups, bias).split(width, dim=-1)
        return projections[index]

    for index, layer in enumerate(layers):
        layer.forward = partial(modulate, index)
