"""Load the FP16 Stable Video Diffusion components for image animation."""

import torch
from diffusers import StableVideoDiffusionPipeline
from huggingface_hub import snapshot_download
from PIL import Image


def load_pipeline(config):
    checkpoint = snapshot_download(**config["checkpoint"])
    pipe = StableVideoDiffusionPipeline.from_pretrained(
        checkpoint, torch_dtype=torch.float16, variant="fp16", local_files_only=True
    )
    if config.get("unet_forward_chunking"):
        pipe.unet.enable_forward_chunking()
    return pipe


def resize_condition(image, sampling):
    size = (sampling["width"], sampling["height"])
    return {"image": image.resize(size, Image.Resampling.BICUBIC)}
