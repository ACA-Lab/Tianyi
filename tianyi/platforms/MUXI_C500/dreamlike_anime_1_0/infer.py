"""Generate Dreamlike Anime 1.0 illustrations on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
from torch.nn import functional as F

from tianyi.models.dreamlike_anime_1_0 import infer
from tianyi.platforms.MUXI_C500._sd15_projections import project, use_fixed_projections


def input_projection(layer, x):
    values = x.reshape(-1, layer.in_features)
    if len(values) > 8192:
        return F.linear(x, layer.weight, layer.bias)
    return (F.linear(values, layer.weight) + layer.bias).view_as(x)


def output_conv(layer, x):
    # Pack each 3×3 patch and its kernel in the same groups of 32 channels.
    def pack(tensor):
        return tensor.reshape(-1, 10, 32, 9).transpose(2, 3).reshape(-1, 2880)

    rows = 4320
    patches = pack(F.unfold(x, 3, padding=1).transpose(1, 2))
    padded = F.pad(patches, (0, 0, 0, -len(patches) % rows))
    weight = pack(layer.weight)
    result = torch.cat([block @ weight.T for block in padded.split(rows)])
    result = result[: len(patches)] + layer.bias
    height, width = x.shape[-2:]
    return (
        result.view(len(x), height, width, layer.out_channels)
        .permute(0, 3, 1, 2)
        .contiguous()
    )


def load_pipeline(config):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    pipe = infer.load_pipeline(config)
    unet = pipe.unet
    use_fixed_projections(unet)
    for name, layer in unet.named_modules():
        if not isinstance(layer, torch.nn.Linear) or layer.bias is None:
            continue
        if name.endswith(".proj_in") and layer.in_features == layer.out_features == 320:
            layer.forward = partial(input_projection, layer)
        elif (
            name.endswith(".proj_out")
            and layer.in_features == layer.out_features == 640
        ):
            layer.forward = partial(project, layer, rows=2048, columns=656)
    unet.conv_out.forward = partial(output_conv, unet.conv_out)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
