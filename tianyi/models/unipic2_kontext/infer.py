"""Edit with the author UniPic-2 SD3.5 Medium Kontext pipeline."""

from pathlib import Path

import torch
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import (
    CLIPTextModelWithProjection,
    CLIPTokenizer,
    T5EncoderModel,
    T5TokenizerFast,
)
from unipicv2.pipeline_stable_diffusion_3_kontext import StableDiffusion3KontextPipeline
from unipicv2.transformer_sd3_kontext import SD3Transformer2DKontextModel

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli


def load_pipeline(config):
    torch.set_num_threads(4)
    snapshot = snapshot_download(**config["checkpoint"])
    options = dict(
        torch_dtype=torch.bfloat16, device_map="auto", low_cpu_mem_usage=True
    )
    transformer = SD3Transformer2DKontextModel.from_pretrained(
        snapshot, subfolder="transformer", torch_dtype=torch.bfloat16
    ).cuda()
    vae = AutoencoderKL.from_pretrained(snapshot, subfolder="vae", **options).cuda()
    components = {}
    for suffix, encoder, tokenizer in (
        ("", CLIPTextModelWithProjection, CLIPTokenizer),
        ("_2", CLIPTextModelWithProjection, CLIPTokenizer),
        ("_3", T5EncoderModel, T5TokenizerFast),
    ):
        key = f"text_encoder{suffix}"
        components[key] = encoder.from_pretrained(
            snapshot, subfolder=key, **options
        ).cuda()
        key = f"tokenizer{suffix}"
        components[key] = tokenizer.from_pretrained(snapshot, subfolder=key)
    return StableDiffusion3KontextPipeline(
        transformer=transformer,
        vae=vae,
        scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(
            snapshot, subfolder="scheduler"
        ),
        **components,
    )


def edit(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        width, height = source.size
        if width >= height:
            size = (512, 32 * round(height * 512 / width / 32))
        else:
            size = (32 * round(width * 512 / height / 32), 512)
        image = source.convert("RGB").resize(size)
    sample_image(
        pipe, request, {**sampling, "width": image.width, "height": image.height}, image
    )


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
