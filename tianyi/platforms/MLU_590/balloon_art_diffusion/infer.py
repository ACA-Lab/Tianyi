"""Generate images with Balloon Art Diffusion on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import (
    generate_with_a100_latents,
    load_with_fp16_bias,
)

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/balloon_art_diffusion/config.json"
)


if __name__ == "__main__":
    run_cli(
        load_with_fp16_bias,
        CONFIG,
        __doc__,
        generate=generate_with_a100_latents,
        sampling_overrides={"generator_device": "mlu:0"},
    )
