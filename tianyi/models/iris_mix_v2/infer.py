"""Generate anime illustrations with IrisMix v2 and latent upscaling."""

from functools import partial
from pathlib import Path

import torch
from diffusers import StableDiffusionImg2ImgPipeline
from torch.nn.functional import interpolate

from tianyi.models.realvis_xl_v3_0.infer import RealVisScheduler
from tianyi.models.stable_diffusion import load_embedded_single_file
from tianyi.models.text_to_image import run_cli


@torch.inference_mode()
def generate(
    pipe,
    prompt,
    *,
    seed,
    generator_device,
    hires_scale,
    hires_strength,
    height,
    width,
    num_inference_steps,
    **sampling,
):
    pipe.scheduler.noise_sampler_seed = seed
    generator = torch.Generator(generator_device).manual_seed(seed)
    latents = pipe(
        prompt,
        generator=generator,
        height=height,
        width=width,
        num_inference_steps=num_inference_steps,
        output_type="latent",
        **sampling,
    ).images
    enlarged = interpolate(latents, scale_factor=hires_scale, mode="bilinear")
    refine = StableDiffusionImg2ImgPipeline.from_pipe(pipe, torch_dtype=latents.dtype)
    # Img2img runs only the last fraction of its schedule.
    return refine(
        prompt,
        generator=generator,
        image=enlarged,
        strength=hires_strength,
        num_inference_steps=round(num_inference_steps / hires_strength),
        **sampling,
    ).images[0]


def main(device="cuda:0"):
    run_cli(
        partial(
            load_embedded_single_file,
            scheduler_class=RealVisScheduler,
            upcast_vae=False,
            device=device,
        ),
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )


if __name__ == "__main__":
    main()
