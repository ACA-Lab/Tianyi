"""Edit a source image with the FP16 Kolors image-to-image pipeline."""

from pathlib import Path

import torch
from diffusers import KolorsImg2ImgPipeline
from diffusers.pipelines.kolors.text_encoder import ChatGLMModel
from diffusers.pipelines.kolors.tokenizer import ChatGLMTokenizer
from PIL import Image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli


def load_pipeline(config, *, device="cuda:0"):
    repo_id, revision = config["repo_id"], config["revision"]
    options = dict(revision=revision, variant="fp16", torch_dtype=torch.float16)
    encoder = ChatGLMModel.from_pretrained(repo_id, subfolder="text_encoder", **options)
    tokenizer = ChatGLMTokenizer.from_pretrained(
        repo_id, subfolder="tokenizer", revision=revision
    )
    pipe = KolorsImg2ImgPipeline.from_pretrained(
        repo_id, text_encoder=encoder, tokenizer=tokenizer, **options
    ).to(device)
    pipe.vae.enable_tiling()
    return pipe


def edit(pipe, request, sampling, *, generator_device="cuda:0"):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    sample_image(pipe, request, sampling, image, generator_device=generator_device)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
