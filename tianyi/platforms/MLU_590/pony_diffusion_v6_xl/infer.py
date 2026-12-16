"""Generate images with Pony Diffusion V6 XL on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sdxl_precision import load_pipeline

CONFIG = Path(__file__).resolve().parents[3] / "models/pony_diffusion_v6_xl/config.json"


if __name__ == "__main__":
    run_cli(partial(load_pipeline, upcast_vae=True), CONFIG, __doc__)
