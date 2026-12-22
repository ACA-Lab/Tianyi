"""Generate images with Hitokomoru Diffusion v2 on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import (
    generate_with_a100_latents,
    load_with_fp16_bias,
)

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/hitokomoru_diffusion_v2/config.json"
)


def load_pipeline(config):
    pipe = load_with_fp16_bias(config)
    from diffusers import DPMSolverMultistepScheduler

    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        generate=generate_with_a100_latents,
        sampling_overrides={"generator_device": "mlu:0"},
    )
