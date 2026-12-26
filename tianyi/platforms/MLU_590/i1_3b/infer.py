"""Generate 1024-pixel images with the i1-3B sampler on MLU590."""

import math
from pathlib import Path
from types import MethodType

import torch
import torch.nn.functional as F

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

sdpa = F.scaled_dot_product_attention


def attention(
    query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs
):
    shape = tuple(query.shape)
    if shape not in ((2, 28, 4352, 72), (1, 8, 256, 256), (2, 28, 256, 72)):
        return sdpa(query, key, value, attn_mask, dropout_p, is_causal, **kwargs)

    # The connector visits keys in reverse order with 64 tokens per block.
    width = 128
    if shape == (2, 28, 256, 72):
        key, value = key.flip(-2), value.flip(-2)
        width = 64
    scores = query.float() @ key.float().transpose(-2, -1)
    scores.mul_(1 / math.sqrt(query.size(-1)))
    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            scores.masked_fill_(~attn_mask, -torch.inf)
        else:
            scores.add_(attn_mask)

    # Round each block's unnormalized weights before rescaling to the final maximum.
    blocks = scores.unflatten(-1, (-1, width))
    maxima = blocks.amax(-1)
    stride = 1
    while stride < maxima.size(-1):
        tail = torch.maximum(maxima[..., stride:], maxima[..., :-stride])
        maxima = torch.cat((maxima[..., :stride], tail), dim=-1)
        stride *= 2
    maxima.masked_fill_(maxima == -torch.inf, torch.finfo(torch.float32).min)
    scale = (maxima - maxima[..., -1:]).exp_()
    weights = blocks.sub_(maxima.unsqueeze(-1)).exp_()
    denominator = (weights.sum(-1) * scale).sum(-1, keepdim=True)
    rounded = weights.bfloat16().float().mul_(scale.unsqueeze(-1))
    return ((rounded.flatten(-2) @ value.float()) / denominator).bfloat16()


def project(layer, x):
    # cuDNN rounds the BF16 convolution before adding the channel bias.
    return layer._conv_forward(x, layer.weight, None) + layer.bias[None, :, None, None]


def linear(layer, x):
    bias = layer.bias.float() if layer.bias is not None else None
    return F.linear(x.float(), layer.weight.float(), bias).bfloat16()


def load_pipeline(config):
    from tianyi.models.i1_3b import infer

    model, tokenizer, encoder, vae = infer.load_pipeline(config)
    for module in (encoder, model.text_encoder_adapter):
        for layer in module.modules():
            if isinstance(layer, torch.nn.Linear):
                layer.forward = MethodType(linear, layer)
    for layer in (model.x_embedder.proj, *vae.modules()):
        if isinstance(layer, torch.nn.Conv2d) and layer.bias is not None:
            layer.forward = MethodType(project, layer)
    return model, tokenizer, encoder, vae


if __name__ == "__main__":
    prepare_runtime()
    from tianyi.models.i1_3b import infer

    infer.DEVICE = torch.device("mlu:0")
    F.scaled_dot_product_attention = attention
    try:
        run_cli(
            load_pipeline,
            Path(infer.__file__).with_name("config.json"),
            __doc__,
            generate=infer.generate_image,
        )
    finally:
        F.scaled_dot_product_attention = sdpa
