"""Generate images with the AmbientMix high-resolution preset."""

from pathlib import Path

import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionImg2ImgPipeline
from huggingface_hub import hf_hub_download
from PIL import Image
from spandrel import ModelLoader

from tianyi.models import spandrel_sr
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500.kontext_attention import chunked_attention
from tianyi.platforms.MUXI_C500.x_mix_v2.pipeline import (
    conditioning,
    load_legacy_weights,
    load_pipeline,
)


def load_model(config):
    pipe = load_pipeline(config, scheduler_class=DPMSolverMultistepScheduler)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config, **config["scheduler"]
    )
    embeddings = config["embeddings"]
    easy = hf_hub_download(**embeddings["EasyNegative"])
    pipe.load_textual_inversion(easy, token="EasyNegative")
    hand = embeddings["badhandv4"].copy()
    weights = load_legacy_weights(hand, hand.pop("sha256"))
    (tensor,) = weights["string_to_param"].values()
    pipe.load_textual_inversion(tensor.contiguous(), token="badhandv4")
    checkpoint = hf_hub_download(**config["upscaler"])
    upscaler = ModelLoader().load_from_file(checkpoint).eval().to(pipe.device)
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
    enlarged = spandrel_sr.upscale(upscaler, initial)
    return refine(
        **inputs,
        image=enlarged.resize(size, Image.Resampling.LANCZOS),
        guidance_scale=sampling["guidance_scale"],
        strength=hires_denoise,
        num_inference_steps=round(hires_steps / hires_denoise),
    ).images[0]


def main():
    torch.nn.functional.scaled_dot_product_attention = chunked_attention
    run_cli(
        load_model,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )


if __name__ == "__main__":
    main()
