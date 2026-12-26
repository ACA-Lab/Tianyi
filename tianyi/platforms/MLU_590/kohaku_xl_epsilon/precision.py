"""Match the reduction order and FP16 storage used by Kohaku XL Epsilon."""

from functools import partial
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from tianyi.platforms.MLU_590.kohaku_xl_epsilon import tables
from tianyi.platforms.MLU_590.sdxl_precision import project

# (rows, input channels, output channels) -> channels per split-K partial product
SPLITS = {
    (77, 768, 768): 256,
    (77, 3072, 768): 448,
    (77, 5120, 1280): 1728,
    (154, 2048, 640): 320,
    (2, 320, 1280): 128,
}


def split_linear(layer, forward, x):
    shape = (x.numel() // x.shape[-1], x.shape[-1], layer.out_features)
    if x.dtype == torch.float16 and shape in SPLITS:
        return project(layer, SPLITS[shape], x)
    return forward(x)


def gelu(table, x):
    index = x.contiguous().view(torch.int16).int() & 65535
    return table.index_select(0, index.flatten()).view_as(x)


def rsqrt(table, x):
    # Reduce the input to [1, 4) by removing an even power of two.
    bits = x.contiguous().view(torch.int32)
    exponent = ((bits >> 23) - 127) >> 1
    index = bits - ((127 + 2 * exponent) << 23)
    result = table.index_select(0, index.flatten()).view_as(bits)
    return (result - (exponent << 23)).view(torch.float32)


def pair(x, stride):
    left, right = x.reshape(len(x), -1, 2, stride).unbind(2)
    return left.flatten(1), right.flatten(1)


def layer_norm(table, layer, x):
    width = x.shape[-1]
    rows = x.float().reshape(-1, width)
    # Each of the 128 lanes accumulates four consecutive values per pass.
    lanes = F.pad(rows, (0, -width % 512)).reshape(len(rows), -1, 128, 4)
    lanes = lanes.transpose(1, 2).flatten(2)
    mean = torch.zeros_like(lanes[:, :, 0])
    moment = torch.zeros_like(mean)
    count = torch.zeros_like(mean[:1])
    start = torch.arange(128, device=x.device)[None] * 4
    for step in range(lanes.shape[-1]):
        active = start + step // 4 * 512 + step % 4 < width
        count = count + active.float()
        value = lanes[..., step]
        delta = value - mean
        mean = torch.where(active, torch.addcmul(mean, delta, count.reciprocal()), mean)
        moment = torch.where(active, torch.addcmul(moment, delta, value - mean), moment)

    # Merge Welford statistics within each warp, then across the four warps.
    for stride in (16, 8, 4, 2, 1, 2, 1):
        left, right = pair(mean, stride)
        a, b = pair(moment, stride)
        n, m = pair(count, stride)
        count = n + m
        ratio = m / count
        moment = torch.addcmul(a + b, (right - left).square() * n, ratio)
        mean = torch.addcmul(left * (n / count), right, ratio)
    norm = (rows - mean) * rsqrt(table, moment / count + layer.eps)
    return (
        torch.addcmul(layer.bias.float(), norm, layer.weight.float())
        .half()
        .reshape_as(x)
    )


def attention(
    native, q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs
):
    if q.ndim != 4 or q.shape[0] != 2 or q.shape[-1] != 64:
        return native(q, k, v, attn_mask, dropout_p, is_causal, **kwargs)
    if attn_mask is not None or dropout_p or is_causal or kwargs:
        raise ValueError("Expected unmasked SDXL attention")
    scores = (q.float() @ k.float().transpose(-1, -2)) * 0.125
    values = v.float()
    peak = None
    for start in reversed(range(0, scores.shape[-1], 128)):
        block = scores[..., start : start + 128]
        maximum = block.amax(-1, keepdim=True)
        if peak is not None:
            maximum = torch.maximum(peak, maximum)
            factor = (peak - maximum).exp()
        weights = (block - maximum).exp()
        total = weights.sum(-1, keepdim=True)
        output = weights.half().float() @ values[..., start : start + 128, :]
        if peak is None:
            numerator, denominator = output, total
        else:
            numerator = numerator * factor + output
            denominator = denominator * factor + total
        peak = maximum
    return (numerator / denominator).half()


def denoise(forward, *args, **kwargs):
    tiled = partial(attention, F.scaled_dot_product_attention)
    with patch.object(F, "scaled_dot_product_attention", tiled):
        return forward(*args, **kwargs)


def apply_precision(pipe):
    roots = tables.load(tables.RSQRT, torch.int32, pipe.device)
    activations = tables.load(tables.GELU, torch.float16, pipe.device)
    encoder = pipe.text_encoder_2.text_model.encoder
    for block in encoder.layers:
        block.mlp.activation_fn.forward = partial(gelu, activations)
    for model, width in ((encoder, 1280), (pipe.unet, 640)):
        for layer in model.modules():
            if isinstance(layer, nn.LayerNorm) and layer.normalized_shape == (width,):
                layer.forward = partial(layer_norm, roots, layer)
    for model in (pipe.text_encoder, pipe.text_encoder_2, pipe.unet):
        for layer in model.modules():
            if isinstance(layer, nn.Linear):
                layer.forward = partial(split_linear, layer, layer.forward)
    pipe.unet.forward = partial(denoise, pipe.unet.forward)
