"""Run the Drbaph ComfyUI graph with Cambricon streams and FP8 kernels."""

import runpy
import sys

import torch
from torch.nn import functional as F

from tianyi.models.comfy_video import COMFY
from tianyi.platforms.MLU_590.drbaph_ltx23_fp8 import fp8
from tianyi.platforms.MLU_590.precision import set_precision


def install_padding():
    original = F.pad

    def spatial_pad(input, pad, mode="constant", value=None):
        if (
            input.device.type != "mlu"
            or input.ndim != 5
            or mode != "reflect"
            or tuple(pad[4:]) != (0, 0)
        ):
            return original(input, pad, mode, value)
        for axis, (left, right) in ((4, pad[:2]), (3, pad[2:4])):
            size = input.size(axis)
            index = torch.arange(-left, size + right, device=input.device).abs()
            input = input.index_select(
                axis, torch.where(index < size, index, 2 * size - 2 - index)
            )
        return input

    F.pad = spatial_pad


if __name__ == "__main__":
    set_precision()
    import comfy.options

    comfy.options.enable_args_parsing()
    # Load the eager backend before comfy-kitchen probes CUDA Triton.
    triton = sys.modules.get("triton")
    sys.modules["triton"] = None
    try:
        import comfy_kitchen  # noqa: F401
    finally:
        if triton is None:
            del sys.modules["triton"]
        else:
            sys.modules["triton"] = triton
    fp8.install()
    install_padding()
    runpy.run_path(str(COMFY / "main.py"), run_name="__main__")
