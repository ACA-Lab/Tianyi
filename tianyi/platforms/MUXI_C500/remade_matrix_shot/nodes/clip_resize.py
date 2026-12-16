"""Preserve FP32 bicubic rounding for wide CLIP Vision antialiasing filters."""

import ctypes

import comfy.clip_model
import numpy as np
import torch

NODE_CLASS_MAPPINGS = {}
preprocess = comfy.clip_model.clip_preprocess
resize = ctypes.CDLL("/opt/tianyi/clip-resize.so").resize_square
array = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
resize.argtypes = [array, array, ctypes.c_int, ctypes.c_int]
resize.restype = None


def clip_preprocess(
    image,
    size=224,
    mean=(0.48145466, 0.4578275, 0.40821073),
    std=(0.26862954, 0.26130258, 0.27577711),
    crop=True,
):
    batch, height, width, channels = image.shape
    # Bicubic downsampling spans four source pixels per unit of scale.
    if (
        width <= 20 * size
        or height != width
        or batch != 1
        or channels != 3
        or not crop
        or image.dtype != torch.float32
    ):
        return preprocess(image, size, mean, std, crop)

    source = image.movedim(-1, 1).contiguous().cpu().numpy()
    pixels = np.empty((1, 3, size, size), dtype=np.float32)
    resize(source, pixels, width, size)
    rgb = np.rint(np.clip(pixels * 255, 0, 255)) * np.float32(1 / 255)
    mean = np.asarray(mean, dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.asarray(std, dtype=np.float32).reshape(1, 3, 1, 1)
    return torch.from_numpy((rgb - mean) / std).to(
        device=image.device, memory_format=torch.channels_last
    )


comfy.clip_model.clip_preprocess = clip_preprocess
