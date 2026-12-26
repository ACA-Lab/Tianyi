"""Run Step1X-Edit v1.2 with the author fork selected by the launcher."""

import torch
from diffusers import Step1XEditPipelineV1P2
from PIL import Image

from tianyi.models.diffusers_img2img import sample_image


def load_pipeline(config, device=None):
    pipe = Step1XEditPipelineV1P2.from_pretrained(
        config["repo_id"], revision=config["revision"], torch_dtype=torch.bfloat16
    )
    if device is None:
        pipe.enable_model_cpu_offload(gpu_id=0)
    else:
        pipe.enable_model_cpu_offload(gpu_id=0, device=device)
    return pipe


def edit(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        sample_image(
            pipe, request, sampling, source.convert("RGB"), generator_device="cpu"
        )
