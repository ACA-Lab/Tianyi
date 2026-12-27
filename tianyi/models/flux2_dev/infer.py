"""Edit a single RGB reference image with FLUX.2 [dev]."""

from pathlib import Path

import torch
from diffusers import Flux2Pipeline
from PIL import Image
from transformers import AutoTokenizer, PixtralImageProcessorFast, PixtralProcessor

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli


def load_pipeline(config, *, pipeline=Flux2Pipeline, offload=True):
    repo, revision = config["repo_id"], config["revision"]
    tokenizer = AutoTokenizer.from_pretrained(
        repo, subfolder="tokenizer", revision=revision
    )
    # The scored template differs from the upstream file by one trailing newline.
    tokenizer.chat_template += "\n"
    processor = PixtralProcessor(
        image_processor=PixtralImageProcessorFast(**config["image_processor"]),
        tokenizer=tokenizer,
        chat_template=tokenizer.chat_template,
        **config["pixtral"],
    )
    pipe = pipeline.from_pretrained(
        repo, revision=revision, tokenizer=processor, torch_dtype=torch.bfloat16
    )
    if offload:
        pipe.enable_sequential_cpu_offload()
    return pipe


def edit(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    sample_image(pipe, request, sampling, image)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
