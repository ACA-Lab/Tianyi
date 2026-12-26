"""Restore an image with InstructIR on MLU590."""

from functools import wraps
from pathlib import Path

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def fp32_convolution(layer, *, full_size_only):
    forward = layer.forward

    @wraps(forward)
    def convolve(x):
        if full_size_only and x.shape[-2:] != (1024, 1024):
            return forward(x)
        previous = torch.backends.cnnl.allow_tf32
        try:
            torch.backends.cnnl.allow_tf32 = False
            return forward(x)
        finally:
            torch.backends.cnnl.allow_tf32 = previous

    layer.forward = convolve


def configure_convolutions(model):
    # Only the outer encoder and decoder have 32-channel pointwise layers.
    for name, layer in model.named_modules():
        if name == "intro" or name.endswith(".sca.1"):
            fp32_convolution(layer, full_size_only=False)
        elif name.endswith((".conv3", ".conv5")) and layer.in_channels == 32:
            fp32_convolution(layer, full_size_only=True)


def load_pipeline(config):
    from tianyi.models.instructir.infer import load_pipeline as load_instructir

    model = load_instructir(config, device="mlu:0")
    configure_convolutions(model[0])
    return model


if __name__ == "__main__":
    prepare_runtime()
    from tianyi.models.instructir.infer import edit

    config = Path(__file__).resolve().parents[3] / "models/instructir/config.json"
    run_cli(load_pipeline, edit, config, __doc__)
