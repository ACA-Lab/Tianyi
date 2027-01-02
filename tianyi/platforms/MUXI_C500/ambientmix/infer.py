"""Generate images with the AmbientMix high-resolution preset on MetaX C500."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from tianyi.models.ambientmix import infer
from tianyi.platforms.MUXI_C500.kontext_attention import chunked_attention


def aligned_attention(
    query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs
):
    # Split the 120 × 80 refinement grid along the query axis only.
    if (
        query.ndim == 4
        and attn_mask is None
        and not dropout_p
        and not is_causal
        and query.size(-2) == key.size(-2) == 9600
    ):
        return torch.cat(
            [
                chunked_attention(rows.contiguous(), key, value, **kwargs)
                for rows in query.split(3200, dim=-2)
            ],
            dim=-2,
        )
    return chunked_attention(
        query,
        key,
        value,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=is_causal,
        **kwargs,
    )


def context_projection(layer, x):
    # Contiguous weights keep the two guidance batches independent on C500.
    weight = layer.weight.t().expand(len(x), -1, -1).contiguous()
    return torch.bmm(x, weight)


def time_basis(frequencies, timesteps):
    angles = timesteps[:, None].float() * frequencies
    return torch.cat((angles.cos(), angles.sin()), dim=-1)


def load_model(config):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    pipe, upscaler, refine = infer.load_model(config, device="cuda:0")
    frequencies = torch.load(
        "/assets/ambientmix-frequencies.pt", weights_only=True, map_location=pipe.device
    )
    pipe.unet.time_proj.forward = partial(time_basis, frequencies)
    for name, layer in pipe.unet.named_modules():
        if name.endswith((".attn2.to_k", ".attn2.to_v")) and (
            layer.in_features,
            layer.out_features,
        ) == (768, 320):
            layer.forward = partial(context_projection, layer)
    return pipe, upscaler, refine


if __name__ == "__main__":
    with patch.object(F, "scaled_dot_product_attention", aligned_attention):
        infer.run_cli(
            load_model,
            Path(infer.__file__).with_name("config.json"),
            __doc__,
            generate=infer.generate,
        )
