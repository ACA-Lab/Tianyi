"""Generate a Silicon29 image with the author's two-pass sampler."""

from functools import partial
from pathlib import Path

import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionImg2ImgPipeline
from torch.nn.functional import interpolate

from tianyi.models.stable_diffusion import load_sd15_single_file
from tianyi.models.text_to_image import run_cli


@torch.inference_mode()
def generate(
    pipe,
    prompt,
    *,
    seed,
    generator_device,
    negative_prompt,
    guidance_scale,
    hires_scale,
    hires_steps,
    hires_strength,
    **sampling,
):
    inputs = {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "guidance_scale": guidance_scale,
        "generator": torch.Generator(generator_device).manual_seed(seed),
    }
    latents = pipe(**inputs, **sampling, output_type="latent").images
    # Antialiased bicubic interpolation needs FP32 on the CPU.
    enlarged = interpolate(
        latents.float().cpu(), scale_factor=hires_scale, mode="bicubic", antialias=True
    )
    refine = StableDiffusionImg2ImgPipeline.from_pipe(pipe, torch_dtype=latents.dtype)
    return refine(
        **inputs,
        image=enlarged.to(latents),
        num_inference_steps=round(hires_steps / hires_strength),
        strength=hires_strength,
    ).images[0]


if __name__ == "__main__":
    run_cli(
        partial(
            load_sd15_single_file,
            scheduler_class=DPMSolverMultistepScheduler,
            upcast_vae=False,
        ),
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
