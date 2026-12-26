"""Generate images with the MagicalMix v2 Softer preset."""

from functools import partial
from pathlib import Path

import torch
from diffusers import (
    EulerAncestralDiscreteScheduler,
    StableDiffusionImg2ImgPipeline,
)
from torch.nn.functional import interpolate

from tianyi.models.sd15_author import conditioning, load_pipeline
from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).with_name("config.json")


@torch.inference_mode()
def generate(
    pipe,
    prompt,
    *,
    seed,
    negative_prompt,
    clip_skip,
    hires_scale,
    hires_steps,
    hires_strength,
    **sampling,
):
    inputs = conditioning(pipe, prompt, negative_prompt, clip_skip, seed)
    latents = pipe(**inputs, **sampling, output_type="latent").images
    return StableDiffusionImg2ImgPipeline.from_pipe(pipe)(
        **inputs,
        image=interpolate(latents, scale_factor=hires_scale, mode="bilinear"),
        guidance_scale=sampling["guidance_scale"],
        strength=hires_strength,
        num_inference_steps=round(hires_steps / hires_strength),
    ).images[0]


def main(*, device="cuda:0"):
    load = partial(
        load_pipeline, device=device, scheduler_class=EulerAncestralDiscreteScheduler
    )
    run_cli(load, CONFIG, __doc__, generate=generate)


if __name__ == "__main__":
    main()
