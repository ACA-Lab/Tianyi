"""Run the Sulphur 2 Base GGUF image-to-video workflow on Ascend."""

import numpy as np
import torch
from PIL import Image

from tianyi.platforms.Ascend_910B.comfy_ltx import main
from tianyi.platforms.Ascend_910B.ltx_gguf import load_unet, sampler


def resize(image, size, resample):
    pixels = image.squeeze(0).cpu().numpy()
    source = Image.fromarray(np.clip(pixels * 255, 0, 255).astype(np.uint8))
    resized = source.resize(size, resample)
    return torch.from_numpy(np.array(resized, dtype=np.float32) / 255).unsqueeze(0)


def resize_resolution(image, resolution, method):
    height, width = image.shape[1:3]
    ratio = (resolution**2 / (height * width)) ** 0.5
    size = int(width * ratio), int(height * ratio)
    return (resize(image, size, Image.Resampling[method]),)


def scale_down(images, scale_by):
    height, width = images.shape[1:3]
    size = int(width * scale_by), int(height * scale_by)
    # Art Venture crops to the rounded output aspect ratio before scaling.
    aspect = size[0] / size[1]
    original = width / height
    x = max(0, round((width - width * (aspect / original)) / 2))
    y = max(0, round((height - height * (original / aspect)) / 2))
    crop = images[:, y : height - y, x : width - x]
    return (resize(crop, size, Image.Resampling.LANCZOS),)


def use_sdpa(model, sage_attention, allow_compile):
    if sage_attention != "auto" or allow_compile:
        raise ValueError("The Ascend workflow uses PyTorch SDPA without compilation")
    return (model,)


if __name__ == "__main__":
    main(
        "sulphur_2_base_gguf_i2v",
        image_node="67",
        prompt_node="29",
        prompt_key="value",
        seed_nodes=("2",),
        save_node="45",
        handlers={
            "UnetLoaderGGUF": load_unet,
            "SamplerCustomAdvanced": sampler(reuse_weights=False),
            "ResizeImageResolution": resize_resolution,
            "ImageScaleDownBy": scale_down,
            "PathchSageAttentionKJ": use_sdpa,
        },
    )
