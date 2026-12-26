"""Generate an image with e621 Rising v3 on MLU590."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sdxl_precision import load_pipeline as load_sdxl
from tianyi.platforms.MLU_590.sdxl_precision import project

CONFIG = Path(__file__).resolve().parents[3] / "models/e621_rising_v3/config.json"


def attention(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    *,
    scale=None,
    enable_gqa=False,
):
    if (
        attn_mask is not None
        or dropout_p
        or is_causal
        or enable_gqa
        or scale not in (None, 0.125)
    ):
        raise ValueError("Expected unmasked SDXL attention with 64 channels per head.")

    # A100 visits the 128-key blocks in reverse and rounds only the value weights.
    query = query.float()
    maximum = None
    for start in reversed(range(0, key.size(2), 128)):
        block = slice(start, start + 128)
        scores = query @ key[:, :, block].float().transpose(-1, -2) * 0.125
        updated = scores.amax(-1, keepdim=True)
        if maximum is not None:
            updated = torch.maximum(maximum, updated)
        weights = (scores - updated).exp()
        part = weights.half().float() @ value[:, :, block].float()
        total = weights.sum(-1, keepdim=True)
        if maximum is None:
            numerator, denominator = part, total
        else:
            factor = (maximum - updated).exp()
            numerator = numerator * factor + part
            denominator = denominator * factor + total
        maximum = updated
    return (numerator / denominator).half()


def denoise(forward, *args, **kwargs):
    with patch.object(F, "scaled_dot_product_attention", attention):
        return forward(*args, **kwargs)


def load_pipeline(config):
    pipe = load_sdxl(config, compensate=True)
    for block in pipe.text_encoder.text_model.encoder.layers:
        for layer in (
            block.self_attn.q_proj,
            block.self_attn.k_proj,
            block.self_attn.v_proj,
            block.self_attn.out_proj,
        ):
            layer.forward = partial(project, layer, 256)
        block.mlp.fc2.forward = partial(project, block.mlp.fc2, 448)
    for block in pipe.text_encoder_2.text_model.encoder.layers:
        block.mlp.fc2.forward = partial(project, block.mlp.fc2, 1728)

    time = pipe.unet.time_embedding.linear_1
    time.forward = partial(project, time, 128)
    for name, layer in pipe.unet.named_modules():
        if name.endswith((".attn2.to_k", ".attn2.to_v")) and layer.out_features == 640:
            layer.forward = partial(project, layer, 320)
    pipe.unet.forward = partial(denoise, pipe.unet.forward)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
