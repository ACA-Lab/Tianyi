"""Generate images with HARDblend on MetaX C500."""

from pathlib import Path

import torch
from diffusers import DPMSolverMultistepScheduler

from tianyi.models.stable_diffusion import load_pipeline as load_sd
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500._philox import fp16_normal


def load_pipeline(config):
    pipe = load_sd(config)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    return pipe


@torch.inference_mode()
def generate(pipe, prompt, *, seed, generator_device, **sampling):
    generator = torch.Generator(generator_device).manual_seed(seed)
    scale = pipe.vae_scale_factor
    shape = (
        1,
        pipe.unet.config.in_channels,
        sampling["height"] // scale,
        sampling["width"] // scale,
    )
    # DPM-Solver uses one initial noise tensor and no per-step draws.
    latents = torch.from_numpy(fp16_normal(generator.initial_seed(), 0, shape)).to(
        generator_device
    )
    generator.set_offset(4)
    return pipe(prompt=prompt, generator=generator, latents=latents, **sampling).images[
        0
    ]


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
