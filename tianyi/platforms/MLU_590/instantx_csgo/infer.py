"""Generate a stylized image with InstantX CSGO on MLU590."""

import sys
from functools import partial
from pathlib import Path
from unittest.mock import patch

from torch.nn import functional as F

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

CONFIG = Path(__file__).resolve().parents[3] / "models/instantx_csgo/config.json"


def load_pipeline(config):
    from tianyi.models.instantx_csgo.infer import load_pipeline as load_csgo
    from tianyi.platforms.MLU_590.instantx_csgo.precision import configure

    model, reference = load_csgo(config, device="mlu:0", threads=4)
    configure(model)
    return model, reference


def generate(pipeline, request, sampling):
    from tianyi.models.instantx_csgo.infer import generate as stylize
    from tianyi.platforms.MLU_590.instantx_csgo.precision import tiled_attention

    attention = partial(tiled_attention, F.scaled_dot_product_attention)
    with patch.object(F, "scaled_dot_product_attention", attention):
        stylize(pipeline, request, sampling)


if __name__ == "__main__":
    prepare_runtime()
    for package in ("flash_attn", "peft"):
        sys.modules[package] = None
    run_cli(load_pipeline, generate, CONFIG, __doc__)
