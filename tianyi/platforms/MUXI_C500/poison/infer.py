"""Run Poison on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
from torch.nn import GroupNorm
from torch.nn.functional import group_norm

from tianyi.models.poison import infer
from tianyi.models.text_to_image import run_cli


def normalize(layer, value):
    return group_norm(
        value.float(),
        layer.num_groups,
        layer.weight.float(),
        layer.bias.float(),
        layer.eps,
    ).to(value.dtype)


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    torch.backends.cuda.matmul.allow_tf32 = False
    # Match the C500 acceptance run's decoder normalization.
    for layer in pipe.vae.decoder.modules():
        if isinstance(layer, GroupNorm):
            layer.forward = partial(normalize, layer)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
