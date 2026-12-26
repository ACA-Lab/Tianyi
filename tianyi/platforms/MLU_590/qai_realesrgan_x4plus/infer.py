"""Upscale a 128 × 128 RGB patch with the Qualcomm x4plus graph on MLU590."""

import torch
from torch.nn import functional as F

from tianyi.models.sr_cli import main
from tianyi.platforms.MLU_590.qai_realesrgan import convolve, load_graph
from tianyi.platforms.MLU_590.qai_realesrgan import upscale as upscale


def _padded_conv(x, weight, bias=None, *, pads=(0, 0, 0, 0), **attrs):
    if any(pads):
        top, left, bottom, right = pads
        x = F.pad(x, (left, right, top, bottom))
    return convolve(x, weight, bias, **attrs)


def _resize(x, scales, **attrs):
    if (
        attrs.get("mode", b"nearest") != b"nearest"
        or attrs.get("coordinate_transformation_mode", b"asymmetric") != b"asymmetric"
        or attrs.get("nearest_mode", b"floor") != b"floor"
        or scales.detach().cpu().tolist()[2:] != [2.0, 2.0]
    ):
        raise ValueError("Expected asymmetric nearest-neighbor upsampling by 2")
    return F.interpolate(x, scale_factor=2, mode="nearest")


def load_model():
    operators = {
        "Conv": _padded_conv,
        "LeakyRelu": lambda x, alpha=0.01: F.leaky_relu(x, negative_slope=alpha),
        "Concat": lambda *items, axis: torch.cat(items, dim=axis),
        "Add": torch.add,
        "Mul": torch.mul,
        "Resize": _resize,
        "Clip": torch.clamp,
    }
    return load_graph("qai_realesrgan_x4plus", operators)


if __name__ == "__main__":
    main(load_model, upscale, __doc__)
