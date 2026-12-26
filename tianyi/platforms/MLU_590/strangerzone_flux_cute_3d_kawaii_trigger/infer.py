"""Generate images with the FLUX Cute 3D Kawaii LoRA on MLU590."""

from pathlib import Path

import torch

from tianyi.platforms.MLU_590.flux_dev_lora import load_pipeline
from tianyi.platforms.MLU_590.flux_joint_attention import run


def prescaled_attention(query, key, value, scale):
    # Match the two BF16 rounding steps before the QK product.
    factor = scale**0.5
    keys = (key * factor).transpose(-1, -2)
    blocks = []
    for part in query.split(512, dim=-2):
        scores = (part * factor) @ keys
        blocks.append(scores.softmax(-1) @ value)
    return torch.cat(blocks, dim=-2)


if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3]
        / "models/strangerzone_flux_cute_3d_kawaii_trigger/config.json"
    )
    run(config, __doc__, loader=load_pipeline, kernel=prescaled_attention)
