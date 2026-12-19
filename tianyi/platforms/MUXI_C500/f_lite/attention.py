"""Reproduce the reduction order in F-Lite's first transformer block."""

from functools import partial

import torch
from einops import rearrange

from tianyi.platforms.MUXI_C500._matmul import matmul
from tianyi.platforms.MUXI_C500.ctm_lsun_bedroom.rounding import rsqrt


def rms_norm(x):
    width = x.size(-1)
    values = x.cpu().float().reshape(-1, width)
    squares = values.square().view(-1, width // 128, 32, 4)
    sums = sum(sum(squares.unbind(1)).unbind(-1))
    while sums.size(1) > 1:
        sums = sums[:, ::2] + sums[:, 1::2]
    scale = rsqrt((sums * (1 / width) + 1e-6).numpy())
    return (values * torch.from_numpy(scale)).half().view_as(x).to(x.device)


def project(layer, x):
    # The two halves of the projection meet at an FP16 rounding boundary.
    a, b = x.cpu().reshape(-1, 3072).chunk(2, dim=-1)
    left, right = layer.weight.detach().cpu().chunk(2, dim=-1)
    first = matmul(a, left.T).half().float()
    return (first + matmul(b, right.T)).half().view_as(x).to(x.device)


def attend(query, key, value):
    # Merge softmax tiles from the last text token group to the first.
    maximum = None
    denominator = numerator = 0
    for start in reversed(range(0, key.size(-2), 128)):
        tile = slice(start, start + 128)
        scores = matmul(query, key[..., tile, :].transpose(-1, -2)) / 16
        peak = scores.amax(-1, keepdim=True)
        if maximum is not None:
            peak = torch.maximum(peak, maximum)
            scale = (maximum - peak).exp()
            denominator = denominator * scale
            numerator = numerator * scale
        weights = (scores - peak).exp()
        denominator = denominator + weights.sum(-1, keepdim=True)
        numerator = numerator + matmul(weights.half(), value[..., tile, :])
        maximum = peak
    return (numerator / denominator).half()


def adapt_block(block):
    layer = block.cross_attn
    previous = kv = None

    def cross_attention(x, context):
        nonlocal previous, kv
        tokens = context.cpu().contiguous()
        if previous is None or not torch.equal(previous, tokens):
            projection = matmul(tokens.flatten(0, 1), layer.context_kv.weight.T)
            kv = rearrange(
                projection.half(),
                "(b l) (k h d) -> k b h l d",
                b=tokens.size(0),
                k=2,
                h=layer.num_heads,
            )
            previous = tokens.clone()
        query = rearrange(
            project(layer.q, x), "b l (h d) -> b h l d", h=layer.num_heads
        )
        key, value = kv.unbind(0)
        output = attend(rms_norm(query.cpu()), rms_norm(key), value)
        return project(layer.proj, rearrange(output, "b h l d -> b l (h d)")).to(
            x.device
        ), None

    block.self_attn.proj.forward = partial(project, block.self_attn.proj)
    block.norm2.forward = rms_norm
    layer.forward = cross_attention
