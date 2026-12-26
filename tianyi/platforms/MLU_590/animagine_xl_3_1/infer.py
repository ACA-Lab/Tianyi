"""Generate images with Animagine XL 3.1 on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.sd_ancestral import generate
from tianyi.platforms.MLU_590.sd_philox import fp32_noise


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.stable_diffusion_xl import load_pipeline as load_sdxl

    return load_sdxl(config, device="mlu:0")


if __name__ == "__main__":
    model = Path(__file__).resolve().parents[3] / "models/animagine_xl_3_1"
    run_cli(
        load_pipeline,
        model / "config.json",
        __doc__,
        generate=partial(generate, noise_fn=fp32_noise),
        sampling_overrides={"generator_device": "mlu:0"},
    )
