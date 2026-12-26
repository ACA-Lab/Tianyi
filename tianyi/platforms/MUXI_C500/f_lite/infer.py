"""Generate an F-Lite image on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F

from tianyi.models.f_lite import infer
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500.f_lite.attention import adapt_block


def group_norm(layer, x):
    return F.group_norm(
        x.float(), layer.num_groups, layer.weight.float(), layer.bias.float(), layer.eps
    ).to(x.dtype)


def conv(layer, x):
    # Round the convolution to FP16 before adding the decoder bias.
    y = F.conv2d(
        x.float(),
        layer.weight.float(),
        None,
        layer.stride,
        layer.padding,
        layer.dilation,
        layer.groups,
    )
    return y.to(x.dtype) + layer.bias[None, :, None, None]


def load_pipeline(config):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    pipe = infer.load_pipeline(config)
    adapt_block(pipe.dit_model.blocks[0])
    for layer in pipe.vae.decoder.modules():
        if isinstance(layer, torch.nn.GroupNorm):
            layer.forward = partial(group_norm, layer)
        elif isinstance(layer, torch.nn.Conv2d) and layer.bias is not None:
            layer.forward = partial(conv, layer)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
