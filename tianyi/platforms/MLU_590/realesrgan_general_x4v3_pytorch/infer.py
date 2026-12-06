"""Upscale RGB images with the FP32 Real-ESRGAN General x4v3 on MLU590."""

from functools import partial

import torch
from PIL import Image

from tianyi.models.realesrgan_general_x4v3_pytorch import infer
from tianyi.models.sr_cli import main

load_model = partial(infer.load_model, "mlu:0")


def upscale(model, image):
    pixels = infer.predict(model, image).mul(255).round().to(torch.uint8)
    return Image.fromarray(pixels.cpu().numpy())


if __name__ == "__main__":
    main(load_model, upscale, __doc__)
