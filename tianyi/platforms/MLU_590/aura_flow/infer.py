"""Generate images with AuraFlow on MLU590."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

CONFIG = Path(__file__).resolve().parents[3] / "models/aura_flow/config.json"


def gate_projection(layer, states):
    # A100 rounds the first half of each UMT5 gate projection before adding the rest.
    left, right = states.split(1024, dim=-1)
    first, second = layer.weight.split(1024, dim=-1)
    partial_sum = (left.float() @ first.float().T).half()
    return (partial_sum.float() + right.float() @ second.float().T).half()


def attention(
    query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, *, scale
):
    if attn_mask is not None or dropout_p or is_causal or key.size(-2) != 1288:
        raise ValueError("Expected unmasked AuraFlow attention at 512 × 512.")

    # A100 processes the last eight keys first, then twenty blocks of 64.
    scores = query.float() @ key.float().transpose(-2, -1)
    scores.mul_(scale)
    blocks = scores[..., :1280].unflatten(-1, (20, 64))
    tail = scores[..., 1280:]
    maxima = torch.cat((blocks.amax(-1), tail.amax(-1, keepdim=True)), dim=-1)
    for offset in (1, 2, 4, 8, 16):
        earlier = torch.maximum(maxima[..., :-offset], maxima[..., offset:])
        maxima = torch.cat((earlier, maxima[..., -offset:]), dim=-1)

    blocks.sub_(maxima[..., :20, None]).exp_()
    tail.sub_(maxima[..., 20:]).exp_()
    factors = (maxima - maxima[..., :1]).exp_()
    total = (blocks.sum(-1) * factors[..., :20]).sum(-1, keepdim=True)
    total = total + tail.sum(-1, keepdim=True) * factors[..., 20:]

    # Round each block before rescaling it to the final maximum.
    weights = scores.half().float()
    weights[..., :1280].unflatten(-1, (20, 64)).mul_(factors[..., :20, None])
    weights[..., 1280:].mul_(factors[..., 20:])
    return ((weights @ value.float()) / total).half()


def silu(input, inplace=False, *, original=F.silu):
    if inplace or input.dtype != torch.float16:
        return original(input, inplace=inplace)
    x = input.float()
    return (x / (1 + torch.exp(-x))).half()


def layer_norm(
    input, normalized_shape, weight=None, bias=None, eps=1e-5, *, original=F.layer_norm
):
    if input.dtype != torch.float32 or tuple(normalized_shape) != input.shape[-1:]:
        return original(input, normalized_shape, weight, bias, eps)
    centered = input - input.mean(-1, keepdim=True)
    result = centered * torch.rsqrt((centered * centered).mean(-1, keepdim=True) + eps)
    if weight is not None:
        result = result * weight.float()
    if bias is not None:
        result = result + bias.float()
    return result


def transformer_forward(forward, *args, **kwargs):
    with patch.multiple(
        F, silu=silu, layer_norm=layer_norm, scaled_dot_product_attention=attention
    ):
        return forward(*args, **kwargs)


def load_pipeline(config):
    prepare_runtime()
    from diffusers import FlowMatchEulerDiscreteScheduler

    from tianyi.models.aura_flow_pipeline import load_components

    torch.set_num_threads(4)
    pipe = load_components(config).to("mlu:0")
    pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(config["scheduler"])
    for name, layer in pipe.text_encoder.named_modules():
        if name.endswith((".wi_0", ".wi_1")):
            layer.forward = partial(gate_projection, layer)
    pipe.transformer.forward = partial(transformer_forward, pipe.transformer.forward)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
