"""Run FLUX.1 Fill on MLU590."""

from functools import partial
from pathlib import Path

import torch_mlu  # noqa: F401
from diffusers.models.transformers import transformer_flux

from tianyi.models.flux1_fill_dev.infer import load_pipeline
from tianyi.models.full_frame_inpainting import edit_full_frame
from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.flux_rope import rotary_tables
from tianyi.platforms.MLU_590.precision import set_precision


def load_model(config):
    set_precision()
    transformer_flux.get_1d_rotary_pos_embed = rotary_tables
    return load_pipeline(config, offload_device="mlu:0")


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(
        load_model,
        partial(edit_full_frame, generator_device="cpu"),
        models / "flux1_fill_dev" / "config.json",
        __doc__,
    )
