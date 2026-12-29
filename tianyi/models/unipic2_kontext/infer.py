"""Edit with the author UniPic-2 SD3.5 Medium Kontext pipeline."""

from functools import partial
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


def load_pipeline(config, *, device="cuda:0", device_map="auto"):
    torch.set_num_threads(4)
    snapshot = snapshot_download(**config["checkpoint"])
    options = dict(
        torch_dtype=torch.bfloat16, device_map=device_map, low_cpu_mem_usage=True
    )
    transformer = SD3Transformer2DKontextModel.from_pretrained(
        snapshot, subfolder="transformer", torch_dtype=torch.bfloat16
    ).to(device)
    vae = AutoencoderKL.from_pretrained(snapshot, subfolder="vae", **options).to(device)
    components = {}
    for suffix, encoder, tokenizer in (
        ("", CLIPTextModelWithProjection, CLIPTokenizer),
        ("_2", CLIPTextModelWithProjection, CLIPTokenizer),
        ("_3", T5EncoderModel, T5TokenizerFast),
    ):
        key = f"text_encoder{suffix}"
        components[key] = encoder.from_pretrained(
            snapshot, subfolder=key, **options
        ).to(device)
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


def edit(pipe, request, sampling, *, device="cuda:0"):
    with Image.open(request["image"]) as source:
        width, height = source.size
        if width >= height:
            size = (512, 32 * round(height * 512 / width / 32))
        else:
            size = (32 * round(width * 512 / height / 32), 512)
        image = source.convert("RGB").resize(size)
    sample_image(
        pipe,
        request,
        {**sampling, "width": image.width, "height": image.height},
        image,
        generator_device=device,
    )


def main(device="cuda:0", *, device_map="auto", generator_device=None):
    run_cli(
        partial(load_pipeline, device=device, device_map=device_map),
        partial(edit, device=generator_device or device),
        Path(__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
