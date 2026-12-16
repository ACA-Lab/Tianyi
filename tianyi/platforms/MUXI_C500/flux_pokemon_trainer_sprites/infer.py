"""Run the Pokémon Trainer Sprites LoRA on FLUX.1-dev with MetaX C500."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models import flux_lora_fp16
from tianyi.models.flux_pokemon_trainer_sprites import infer
from tianyi.models.text_to_image import run_cli


def group_norm(layer, x):
    # At full resolution the group variance can exceed the FP16 range.
    groups = x.float().reshape(x.size(0), layer.num_groups, -1)
    variance, mean = torch.var_mean(groups, dim=2, correction=0, keepdim=True)
    normalized = (groups - mean) * torch.rsqrt(variance + layer.eps)
    weight = layer.weight.float()[:, None, None]
    bias = layer.bias.float()[:, None, None]
    return (normalized.reshape_as(x) * weight + bias).to(x.dtype)


def load_pipeline(config):
    pipe = flux_lora_fp16.load_pipeline(config)
    decoder = pipe.vae.decoder
    blocks = decoder.up_blocks[3].resnets
    for layer in (blocks[1].norm1, blocks[2].norm1, decoder.conv_norm_out):
        layer.forward = partial(group_norm, layer)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
