"""Generate images with Picasso Diffusion 1.1 on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import load_pretrained
from tianyi.platforms.MLU_590.sdxl_philox import generate_from_first_draw

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/picasso_diffusion_1_1/config.json"
)


if __name__ == "__main__":
    run_cli(
        load_pretrained,
        CONFIG,
        __doc__,
        generate=generate_from_first_draw,
        sampling_overrides={"generator_device": "mlu:0"},
    )
