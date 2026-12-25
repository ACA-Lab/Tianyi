"""Generate images with FLUX Pepe on MetaX C500."""

from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.models.attention_dispatch import dispatch_attention_fn
from diffusers.models.transformers import transformer_flux

from tianyi.models.diffusion_lora import load_pipeline
from tianyi.models.text_to_image import generate_image, run_cli


def joint_attention(query, key, value, attn_mask=None, **kwargs):
    if attn_mask is not None:
        return dispatch_attention_fn(query, key, value, attn_mask=attn_mask, **kwargs)

    # Scale the already rounded BF16 dot product in BF16.
    scale = query.size(-1) ** -0.5
    queries = query.transpose(1, 2)
    keys = key.transpose(1, 2).flatten(0, 1).transpose(1, 2)
    values = value.transpose(1, 2).flatten(0, 1)
    blocks = []
    for part in queries.flatten(0, 1).split(512, dim=1):
        scores = torch.bmm(part, keys)
        scores.mul_(scale)
        blocks.append(torch.bmm(scores.softmax(-1), values))
    return torch.cat(blocks, dim=1).view_as(queries).transpose(1, 2)


def generate(pipe, prompt, **kwargs):
    return generate_image(pipe, prompt + " pepe", **kwargs)


if __name__ == "__main__":
    with patch.object(transformer_flux, "dispatch_attention_fn", joint_attention):
        run_cli(
            load_pipeline,
            Path(__file__).with_name("config.json"),
            __doc__,
            generate=generate,
        )
