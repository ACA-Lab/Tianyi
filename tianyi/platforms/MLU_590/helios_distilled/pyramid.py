"""BF16 attention and feed-forward reductions for the three Helios stages."""

import math

import torch
import torch.nn.functional as F


def project(layer, original, x):
    # Keep the BF16 rounding boundary between partial sums at the two lower resolutions.
    count = {1372: 3, 2128: 2}.get(x.size(1))
    if count is None:
        return original(x)

    width = x.size(-1) // count

    def partial(index):
        cols = slice(index * width, (index + 1) * width)
        return F.linear(
            x[..., cols].contiguous().float(),
            layer.weight[:, cols].contiguous().float(),
        )

    subtotal = partial(0).bfloat16().float()
    if count == 3:
        subtotal = (subtotal + partial(1)).bfloat16().float()
    return (subtotal + (partial(count - 1) + layer.bias.float())).bfloat16()


def text_attention(query, key, value):
    # The first stage combines four independently normalized text blocks.
    query = query.float()
    scale = math.log2(math.e) / math.sqrt(128)
    blocks = []
    masses = []
    for start in range(0, 512, 128):
        keys = key[..., start : start + 128, :].float()
        scores = query @ keys.transpose(-2, -1)
        peak = scores.amax(-1, keepdim=True)
        weights = torch.exp2(scores * scale - peak * scale)

        # Keep the four reduction lanes and their original summation order.
        lanes = weights.unflatten(-1, (16, 4, 2)).transpose(-1, -2).flatten(-3, -2)
        total = lanes[..., 0, :]
        for index in range(1, 32):
            total = total + lanes[..., index, :]
        a, b, c, d = total.unbind(-1)
        norm = ((a + c) + (b + d)).unsqueeze(-1)
        values = value[..., start : start + 128, :].float()
        blocks.append((weights.bfloat16().float() @ values) * norm.reciprocal())
        masses.append(
            torch.addcmul(
                norm.log2() * math.log(2), peak, torch.full_like(peak, 128**-0.5)
            )
        )

    logits = torch.stack(masses)
    peak = logits.amax(0)
    a, b, c, d = (logits - peak).exp().unbind()
    log_sum = ((a + c) + (b + d)).log() + peak
    result = torch.zeros_like(blocks[0])
    for block, weight in zip(blocks, (logits - log_sum).exp()):
        result = torch.addcmul(result, block, weight)
    return result.bfloat16()


def online_attention(query, key, value):
    query = query.float()
    scale = math.log2(math.e) / math.sqrt(query.size(-1))
    factor = query.new_full((), scale)
    peak = None
    # The last key block is processed first, including a possible partial block.
    for start in reversed(range(0, key.size(-2), 64)):
        keys = key[..., start : start + 64, :]
        values = value[..., start : start + 64, :].float()
        scores = query @ keys.transpose(-1, -2).float()
        top = scores.amax(-1, keepdim=True)
        if peak is not None:
            top = torch.maximum(top, peak)
        weights = torch.exp2(torch.addcmul(-top * scale, scores, factor))
        probs = weights.to(value.dtype).float()
        if peak is None:
            result = probs @ values
            norm = weights.sum(-1, keepdim=True)
        else:
            rescale = torch.exp2((peak - top) * scale)
            result = torch.baddbmm(
                (result * rescale).flatten(0, 1),
                probs.flatten(0, 1),
                values.flatten(0, 1),
            ).view_as(result)
            norm = norm * rescale + weights.sum(-1, keepdim=True)
        peak = top
    return (result * norm.reciprocal()).to(value.dtype)


def attention(query, key, value, **kwargs):
    # Only first-stage cross-attention has 252 video queries and 512 text tokens.
    kernel = (
        text_attention
        if (query.size(1), key.size(1)) == (252, 512)
        else online_attention
    )
    output = kernel(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2))
    return output.transpose(1, 2)
