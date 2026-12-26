"""Guide FLUX.1-dev with a MiDaS depth map and the Jasper ControlNet on MLU590."""

import sys
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.controlnet import configure
from tianyi.platforms.MLU_590.shakker_flux_controlnet_depth.infer import (
    generate as generate_depth,
)

from .precision import attention, install

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/jasper_flux_controlnet_depth/config.json"
)


def load_components(config):
    from evaluation.geneval.prepare_midas import cached_depth
    from tianyi.models.flux_controlnet import load_flux
    from tianyi.models.jasper_flux_controlnet_depth.infer import load_controlnet

    torch.set_num_threads(4)
    pipe = load_flux(load_controlnet(config)).to("mlu:0")
    install(pipe)
    return pipe, cached_depth(config["depth_estimator"])


def generate(components, request, sampling):
    with patch.object(
        F,
        "scaled_dot_product_attention",
        partial(attention, F.scaled_dot_product_attention),
    ):
        generate_depth(components, request, sampling)


if __name__ == "__main__":
    # Keep Transformers' T5LayerNorm in place of the optional Apex kernel.
    sys.modules["apex"] = sys.modules["bitsandbytes"] = None
    configure()
    run_cli(load_components, generate, CONFIG, __doc__)
