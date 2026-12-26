"""Reproduce the A100 LayerNorm reduction on the 3072-channel hidden states."""

import torch

from tianyi.platforms.MUXI_C500.ctm_lsun_bedroom.rounding import rsqrt


def moments(x):
    # Each of 128 lanes processes six groups of four values in order.
    values = x.float().view(-1, 6, 128, 4).transpose(2, 3).flatten(1, 2)
    mean = values[:, 0]
    moment = torch.zeros_like(mean)
    for count in range(2, 25):
        value = values[:, count - 1]
        delta = value - mean
        mean = torch.addcmul(mean, delta, delta.new_tensor(1 / count))
        moment = torch.addcmul(moment, delta, value - mean)

    # Merge within each warp first, then across the four warps.
    mean = mean.reshape(-1, 4, 32)
    moment = moment.reshape(-1, 4, 32)
    count = 24
    for width in (32, 16, 8, 4, 2, 4, 2):
        left, right = mean.reshape(len(x), -1, width).chunk(2, -1)
        a, b = moment.reshape(len(x), -1, width).chunk(2, -1)
        mean = (left + right) * 0.5
        moment = a + b + (right - left).square() * count * 0.5
        count *= 2
    variance = moment.reshape(-1, 1) / x.size(-1)
    inv_std = torch.from_numpy(rsqrt((variance + 1e-6).numpy()))
    return mean.reshape(-1, 1), inv_std


def normalize(layer, x):
    mean, inv_std = moments(x)
    y = (x.float() - mean) * inv_std
    if layer.elementwise_affine:
        y = torch.addcmul(layer.bias.cpu().float(), y, layer.weight.cpu().float())
    return y.bfloat16()


def text_norm(layer, inputs, output):
    x = inputs[0].cpu().contiguous().flatten(0, 1)
    return normalize(layer, x).reshape_as(output).to(output)


def image_norm(layer, inputs, output):
    # The first image stream is identical for both guidance branches.
    x = inputs[0][0].cpu().contiguous()
    y = torch.cat([normalize(layer, chunk) for chunk in x.split(512)])
    return y.to(output).unsqueeze(0).expand_as(output)


def install_normalization(transformer):
    transformer.transformer_blocks[0].norm1.norm.register_forward_hook(image_norm)
    for block in transformer.transformer_blocks:
        block.norm1_context.norm.register_forward_hook(text_norm)
        block.norm2_context.register_forward_hook(text_norm)
    for block in transformer.context_embedder.token_refiner.refiner_blocks:
        block.norm1.register_forward_hook(text_norm)
