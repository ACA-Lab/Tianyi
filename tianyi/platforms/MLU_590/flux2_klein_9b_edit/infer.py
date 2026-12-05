"""Run FLUX.2 Klein 9B on MLU590."""

from functools import partial
from pathlib import Path

import torch_mlu  # noqa: F401
from diffusers.models.transformers.transformer_flux2 import Flux2PosEmbed

from tianyi.models.flux2_klein.model import edit, load_pipeline
from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

native_positions = Flux2PosEmbed.forward


def cpu_positions(position_embed, ids):
    values = native_positions(position_embed, ids.cpu())
    return tuple(value.to(ids.device) for value in values)


def load_model(config):
    set_precision()
    Flux2PosEmbed.forward = cpu_positions
    return load_pipeline(config, offload_device="mlu:0")


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(
        load_model,
        partial(edit, generator_device="mlu:0"),
        models / "flux2_klein_9b_edit" / "config.json",
        __doc__,
    )
