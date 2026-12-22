"""Run PixArt-Sigma XL/2 1024 MS on MLU590."""

from pathlib import Path
from types import MethodType

import torch
import torch.nn.functional as F

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/pixart_sigma_xl_2_1024_ms/config.json"
)


def patch_projection(layer, latents):
    # The A100 convolution rounds to FP16 before adding the channel bias.
    patches = layer._conv_forward(latents, layer.weight, None)
    return patches + layer.bias.view(1, -1, 1, 1)


def project(layer, hidden_states):
    # The first half of the dot product is stored in FP16.
    left, right = hidden_states.chunk(2, dim=-1)
    first, second = layer.weight.float().chunk(2, dim=1)
    partial = F.linear(left, first).half().float()
    return (partial + F.linear(right, second) + layer.bias.float()).half()


def first_attention(
    attn, hidden_states, encoder_hidden_states=None, attention_mask=None
):
    states = hidden_states.float()
    q, k, v = (
        project(layer, states).unflatten(-1, (attn.heads, -1)).transpose(1, 2).float()
        for layer in (attn.to_q, attn.to_k, attn.to_v)
    )

    # The A100 softmax visits 64 keys at a time, starting at the last tile.
    maximum = -torch.inf
    total = weighted = 0.0
    for start in reversed(range(0, k.size(-2), 64)):
        block = slice(start, start + 64)
        scores = (q @ k[:, :, block].transpose(-1, -2)) * attn.scale
        peak = scores.amax(-1, keepdim=True).clamp_min(maximum)
        scale = (maximum - peak).exp()
        weights = (scores - peak).exp()
        weighted = weighted * scale + weights.half().float() @ v[:, :, block]
        total = total * scale + weights.sum(-1, keepdim=True)
        maximum = peak
    out = (weighted / total).half().transpose(1, 2).reshape_as(hidden_states)
    return attn.to_out[1](attn.to_out[0](out))


def load_pipeline(config):
    prepare_runtime()
    from diffusers import PixArtSigmaPipeline

    from tianyi.platforms.MLU_590.pixart import load_model

    pipe = load_model(config, pipeline_class=PixArtSigmaPipeline)
    transformer = pipe.transformer
    projection = transformer.pos_embed.proj
    projection.forward = MethodType(patch_projection, projection)
    transformer.transformer_blocks[0].attn1.set_processor(first_attention)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
