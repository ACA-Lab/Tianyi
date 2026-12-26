"""Generate images with Shuttle Jaguar on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/shuttle_jaguar_author/config.json"
)


def load_pipeline(config):
    sys.modules.update(deepspeed=None, xformers=None, transformer_engine=None)
    from diffusers.models.transformers import transformer_flux

    from tianyi.models.flux_checkpoint import load_pipeline as load_flux
    from tianyi.platforms.MLU_590.flux_rope import rotary_tables

    set_precision()
    transformer_flux.get_1d_rotary_pos_embed = rotary_tables
    return load_flux(config, device="mlu:0")


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
