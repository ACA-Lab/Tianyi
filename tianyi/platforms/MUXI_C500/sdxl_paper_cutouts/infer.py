"""Generate images with SDXL PaperCutouts DreamBooth on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
from torch.nn import functional as F

from tianyi.models.sdxl_paper_cutouts import infer
from tianyi.platforms.MUXI_C500._sdxl_projections import use_short_projections


def project_lora(layer, x):
    if (
        x.dtype != torch.float16
        or not x.is_contiguous()
        or x.numel() != 512 * layer.in_features
    ):
        return F.linear(x, layer.weight)
    values = x.view(512, layer.in_features)
    blocks = [F.linear(block, layer.weight) for block in values.split(64)]
    return torch.cat(blocks).view(*x.shape[:-1], layer.out_features)


def load_pipeline(config):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    pipe = infer.load_pipeline(config)
    use_short_projections(pipe, clip_layer=".mlp.fc2.base_layer")
    for layer in pipe.unet.modules():
        if (
            type(layer) is torch.nn.Linear
            and layer.bias is None
            and (layer.in_features, layer.out_features) == (5120, 8)
        ):
            layer.forward = partial(project_lora, layer)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
