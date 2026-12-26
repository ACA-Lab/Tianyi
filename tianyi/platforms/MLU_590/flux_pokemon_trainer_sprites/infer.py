"""Generate pixel-art trainer sprites with FLUX.1-dev on MLU590."""

from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers.models.transformers import transformer_flux

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.flux_joint_attention import load_pipeline as load_flux
from tianyi.platforms.MLU_590.flux_rope import rotary_tables


def project(layer, inputs):
    # Round the BF16 product before adding the bias.
    return F.linear(inputs, layer.weight) + layer.bias


def load_pipeline(config):
    transformer_flux.get_1d_rotary_pos_embed = rotary_tables
    pipe = load_flux(config)
    for layer in pipe.transformer.modules():
        if (
            isinstance(layer, torch.nn.Linear)
            and layer.bias is not None
            and type(layer).forward is torch.nn.Linear.forward
        ):
            layer.forward = partial(project, layer)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
