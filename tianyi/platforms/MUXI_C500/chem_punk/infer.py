"""Generate images with the ChemPunk embedding on MetaX C500."""

from pathlib import Path

import torch.nn.functional as F

from tianyi.models.chem_punk import infer
from tianyi.platforms.MUXI_C500._fp16_diffusion import clip_attention, configure_sd21


def conv3x3(layer, x, *, memory_format):
    patches = F.unfold(x.float(), 3, padding=layer.padding, stride=layer.stride)
    output = layer.weight.float().flatten(1) @ patches
    output = output + layer.bias.float().view(1, -1, 1)
    height, width = x.shape[-2:]
    output = output.view(
        len(x), layer.out_channels, height // layer.stride[0], width // layer.stride[1]
    )
    return output.half().contiguous(memory_format=memory_format)


def load_pipeline(config):
    pipe = infer.load_pipeline({**config, "base_weight_format": "safetensors"})
    return configure_sd21(pipe, clip_attention)


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
