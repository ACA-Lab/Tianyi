"""Preserve PixArt Sigma's FP16 rounding in the patch embedding and first self-attention."""

from functools import partial

import torch
from diffusers import DPMSolverMultistepScheduler, PixArtSigmaPipeline
from torch.nn import functional as F

from tianyi.models.pixart import load_pipeline
from tianyi.platforms.Ascend_910B.pixart import main


def embed(weight, bias, x):
    with torch.backends.mkldnn.flags(enabled=False):
        patches = F.conv2d(x.cpu().contiguous().float(), weight, stride=2)
    return (patches.half() + bias[None, :, None, None]).to(x.device)


def project(layer, hidden):
    x, y = hidden.flatten(0, 1).chunk(2, dim=-1)
    a, b = layer.weight.chunk(2, dim=1)
    left = F.linear(x.float(), a.float()).half().float()
    right = F.linear(y.float(), b.float())
    return (left + right + layer.bias.float()).half().reshape_as(hidden)


def attention(query, key, value):
    # Process keys in reverse tiles, rounding each softmax numerator before the value product.
    query = query.float()
    maximum = total = weighted = None
    for start in reversed(range(0, key.size(-2), 64)):
        tile = slice(start, start + 64)
        logits = (
            query @ key[..., tile, :].float().transpose(-2, -1) * query.size(-1) ** -0.5
        )
        peak = logits.amax(-1, keepdim=True)
        if maximum is not None:
            peak = torch.maximum(maximum, peak)
            decay = (maximum - peak).exp()
            total = total * decay
            weighted = weighted * decay
        weights = (logits - peak).exp()
        mass = weights.sum(-1, keepdim=True)
        block = weights.half().float() @ value[..., tile, :].float()
        total = mass if maximum is None else total + mass
        weighted = block if maximum is None else weighted + block
        maximum = peak
    return (weighted / total).half()


def self_attention(
    attn, hidden_states, encoder_hidden_states=None, attention_mask=None, **kwargs
):
    batch, length, _ = hidden_states.shape
    q, k, v = (
        project(layer, hidden_states)
        .reshape(batch, length, attn.heads, -1)
        .transpose(1, 2)
        .contiguous()
        for layer in (attn.to_q, attn.to_k, attn.to_v)
    )
    out = attention(q, k, v).transpose(1, 2).reshape_as(hidden_states)
    return attn.to_out[1](attn.to_out[0](out))


def load(config, *, device):
    pipe = load_pipeline(
        config,
        device=device,
        pipeline_class=PixArtSigmaPipeline,
        scheduler_class=DPMSolverMultistepScheduler,
    )
    layer = pipe.transformer.pos_embed.proj
    layer.forward = partial(
        embed,
        layer.weight.detach().cpu().contiguous().float(),
        layer.bias.detach().cpu(),
    )
    pipe.transformer.transformer_blocks[0].attn1.set_processor(self_attention)
    return pipe


if __name__ == "__main__":
    main("pixart_sigma_xl_2_1024_ms", load)
