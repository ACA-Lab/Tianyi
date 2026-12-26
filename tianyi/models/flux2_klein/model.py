"""Load the BF16 FLUX.2 Klein pipeline and edit a single native reference image."""

import torch
from diffusers import Flux2KleinPipeline
from PIL import Image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.kontext_dev.model import apply_lora
from tianyi.models.modelscope_files import download_files


def load_pipeline(
    config,
    *,
    cpu_threads=None,
    sequential=False,
    offload_device=None,
    device=None,
    model_dir=None,
):
    if cpu_threads is not None:
        torch.set_num_threads(cpu_threads)
    if model_dir is None and "base_checkpoint" in config:
        model_dir = download_files(**config["base_checkpoint"])
    source = model_dir or config["repo_id"]
    options = (
        {"local_files_only": True} if model_dir else {"revision": config["revision"]}
    )
    pipe = Flux2KleinPipeline.from_pretrained(
        source, torch_dtype=torch.bfloat16, **options
    )
    if "lora" in config:
        apply_lora(pipe, config["lora"])
    if device is not None:
        return pipe.to(device)
    if sequential:
        pipe.enable_sequential_cpu_offload(device=offload_device)
    else:
        pipe.enable_model_cpu_offload(device=offload_device)
    return pipe


def edit(pipe, request, sampling, *, image_list=True, generator_device="cuda:0"):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    sample_image(
        pipe,
        request,
        sampling,
        [image] if image_list else image,
        generator_device=generator_device,
    )


def edit_pair(pipe, request, sampling, *, size=None, generator_device="cpu"):
    images = []
    for path in request["image"]:
        with Image.open(path) as source:
            image = source.convert("RGB")
            if size is not None:
                image = image.resize(size)
            images.append(image)
    sample_image(pipe, request, sampling, images, generator_device=generator_device)
