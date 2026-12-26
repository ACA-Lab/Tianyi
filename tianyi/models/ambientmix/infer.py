"""Generate images with the AmbientMix high-resolution preset."""

from functools import partial
from pathlib import Path

import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionImg2ImgPipeline
from huggingface_hub import hf_hub_download
from PIL import Image
from spandrel import ModelLoader

from tianyi.models import spandrel_sr
from tianyi.models.sd15_author import conditioning, load_pipeline
from tianyi.models.text_to_image import run_cli


def load_model(config, *, device):
    pipe = load_pipeline(
        config, scheduler_class=DPMSolverMultistepScheduler, device=device
    )
    checkpoint = hf_hub_download(**config["upscaler"])
    upscaler = ModelLoader().load_from_file(checkpoint).eval().to(device)
    return pipe, upscaler, StableDiffusionImg2ImgPipeline.from_pipe(pipe)


@torch.inference_mode()
def generate(
    model,
    prompt,
    *,
    seed,
    negative_prompt,
    clip_skip,
    upscale,
    hires_steps,
    hires_denoise,
    **sampling,
):
    pipe, upscaler, refine = model
    inputs = conditioning(pipe, prompt, negative_prompt, clip_skip, seed)
    initial = pipe(**inputs, **sampling).images[0]
    size = (round(initial.width * upscale), round(initial.height * upscale))
    enlarged = spandrel_sr.upscale(upscaler, initial, device=pipe.device)
    return refine(
        **inputs,
        image=enlarged.resize(size, Image.Resampling.LANCZOS),
        guidance_scale=sampling["guidance_scale"],
        strength=hires_denoise,
        num_inference_steps=round(hires_steps / hires_denoise),
    ).images[0]


def main(device="cuda:0"):
    run_cli(
        partial(load_model, device=device),
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )


if __name__ == "__main__":
    main()
