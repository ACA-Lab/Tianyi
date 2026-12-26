"""Generate images with the two-pass MergeStove 2.5D sampler on MetaX C500."""

from math import ceil
from pathlib import Path

import torch
from diffusers import StableDiffusionImg2ImgPipeline
from torch.nn.functional import interpolate

from tianyi.models.stable_diffusion import load_pipeline
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500.realvis_xl_v3_0.infer import RealVisScheduler


def load_mergestove(config):
    pipe = load_pipeline(config)
    pipe.scheduler = RealVisScheduler.from_config(
        pipe.scheduler.config, **config["scheduler"]
    )
    return pipe


@torch.inference_mode()
def generate(
    pipe,
    prompt,
    *,
    seed,
    generator_device,
    hires_scale,
    hires_strength,
    num_inference_steps,
    **sampling,
):
    generator = torch.Generator(generator_device).manual_seed(seed)
    pipe.scheduler.noise_sampler_seed = seed
    latents = pipe(
        prompt=prompt,
        generator=generator,
        num_inference_steps=num_inference_steps,
        output_type="latent",
        **sampling,
    ).images
    # Img2img keeps only the last floor(steps * strength) steps.
    return StableDiffusionImg2ImgPipeline.from_pipe(pipe, torch_dtype=pipe.dtype)(
        prompt=prompt,
        generator=generator,
        image=interpolate(latents, scale_factor=hires_scale, mode="bilinear"),
        negative_prompt=sampling["negative_prompt"],
        guidance_scale=sampling["guidance_scale"],
        strength=hires_strength,
        num_inference_steps=ceil(num_inference_steps / hires_strength),
    ).images[0]


if __name__ == "__main__":
    run_cli(
        load_mergestove,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
