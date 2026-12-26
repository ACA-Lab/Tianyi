"""Load the LongCat-Image family with optional model CPU offload."""

import torch
from diffusers import LongCatImageEditPipeline, LongCatImagePipeline
from huggingface_hub import snapshot_download
from PIL import Image

from tianyi.models.diffusers_img2img import sample_image


def load_pipeline(
    config, pipeline_class=LongCatImagePipeline, *, device=None, offload_device=None
):
    snapshot = snapshot_download(
        **config["checkpoint"], allow_patterns=config["component_files"]
    )
    pipe = pipeline_class.from_pretrained(
        snapshot, torch_dtype=torch.bfloat16, local_files_only=True
    )
    if device is not None:
        return pipe.to(device)
    pipe.enable_model_cpu_offload(gpu_id=0, device=offload_device)
    return pipe


def load_edit_pipeline(config, *, offload_device=None):
    return load_pipeline(
        config, LongCatImageEditPipeline, offload_device=offload_device
    )


def edit(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    sample_image(pipe, request, sampling, image, generator_device="cpu")
