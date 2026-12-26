"""Reproduce the FP16 rounding of Anime Painter's control embedding."""

import ctypes
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import torch


@lru_cache(maxsize=1)
def projection_kernel():
    source = Path(__file__).with_name("conv.cpp")
    with TemporaryDirectory() as directory:
        library = Path(directory) / "conv.so"
        subprocess.run(
            ["g++", "-O3", "-std=c++17", "-fPIC", "-shared", source, "-o", library],
            check=True,
        )
        kernel = ctypes.CDLL(str(library)).project_control
        kernel.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3
        kernel.restype = None
        return kernel


def project(x, weight, bias):
    batch, channels, height, width = x.shape
    if channels != 256 or weight.shape != (320, 256, 3, 3) or bias.shape != (320,):
        raise ValueError("Expected the Anime Painter 256-to-320 control projection")
    inputs = (x, weight, bias)
    if any(t.dtype != torch.float16 for t in inputs):
        raise TypeError("The control projection requires FP16 inputs and weights")
    # Products use 48 fractional bits in a signed 64-bit accumulator.
    a, b, c = (float(t.abs().max()) for t in inputs)
    if not a * b * 2304 + c < 32768:
        raise OverflowError("Control projection exceeds the fixed-point range")
    result = torch.empty((batch, 320, height, width), dtype=torch.int64)
    projection_kernel()(
        x.data_ptr(),
        weight.data_ptr(),
        bias.data_ptr(),
        result.data_ptr(),
        batch,
        height,
        width,
    )
    return (result.double() * 2**-24).half()


def control_projection(layer):
    weight = layer.weight.detach().cpu().contiguous()
    bias = layer.bias.detach().cpu().contiguous()
    previous = output = None

    def forward(x):
        nonlocal previous, output
        # The control image stays fixed through all 50 Euler steps.
        if previous is None or not torch.equal(previous, x):
            value = project(x.detach().cpu().contiguous(), weight, bias)
            previous = x.detach().clone()
            output = value.to(x.device)
        return output

    return forward


def separate_bias(layer):
    def forward(x):
        return layer._conv_forward(x, layer.weight, None) + layer.bias.view(1, -1, 1, 1)

    layer.forward = forward
