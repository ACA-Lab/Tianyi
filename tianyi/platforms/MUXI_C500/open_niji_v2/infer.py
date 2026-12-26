"""Generate images with OpenNiji-V2 on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F

from tianyi.models.stable_diffusion import load_sd15_single_file
from tianyi.models.text_to_image import run_cli


def group_norm(layer, x):
    # Normalize each group separately to keep the final VAE block in FP16.
    groups = x.reshape(x.shape[0], layer.num_groups, -1)
    unit = F.layer_norm(groups, (groups.shape[-1],), eps=layer.eps).reshape_as(x)
    return torch.addcmul(layer.bias[:, None, None], unit, layer.weight[:, None, None])


def load_pipeline(config):
    pipe = load_sd15_single_file(config, upcast_vae=False)
    decoder = pipe.vae.decoder
    for layer in decoder.up_blocks[-1].modules():
        if isinstance(layer, torch.nn.GroupNorm):
            layer.forward = partial(group_norm, layer)
    decoder.conv_norm_out.forward = partial(group_norm, decoder.conv_norm_out)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
