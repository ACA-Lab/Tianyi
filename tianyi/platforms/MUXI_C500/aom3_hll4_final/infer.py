"""Generate illustrations with AOM3 HLL4 Final on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
from torch.nn import functional as F

from tianyi.models.aom3_hll4_final import infer
from tianyi.platforms.MUXI_C500._sd15_projections import load_tiled_pipeline


def group_norm(layer, x):
    if x.dtype != torch.float16:
        return F.group_norm(x, layer.num_groups, layer.weight, layer.bias, layer.eps)

    # hypot avoids squaring a large standard deviation in FP16.
    groups = x.reshape(x.shape[0], layer.num_groups, -1)
    std, mean = torch.std_mean(groups, dim=-1, unbiased=False, keepdim=True)
    denom = torch.hypot(std, torch.full_like(std, layer.eps**0.5))
    values = ((groups - mean) / denom).reshape_as(x)
    return torch.addcmul(
        layer.bias[None, :, None, None], values, layer.weight[None, :, None, None]
    )


def load_pipeline(config):
    pipe = load_tiled_pipeline(config, loader=infer.load_pipeline)
    decoder = pipe.vae.decoder
    for layer in (
        decoder.up_blocks[3].resnets[1].norm1,
        decoder.up_blocks[3].resnets[2].norm1,
        decoder.conv_norm_out,
    ):
        layer.forward = partial(group_norm, layer)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
