"""Configure ComfyUI for Qwen-Image workflows on Ascend 910B."""

import sys

import torch

from tianyi.platforms.Ascend_910B.device import use_fp32


def configure():
    use_fp32()
    torch.set_num_threads(4)
    sys.argv[1:] = [
        "--disable-dynamic-vram",
        "--use-pytorch-cross-attention",
        "--disable-pinned-memory",
    ]
    import comfy.options

    comfy.options.enable_args_parsing()
    import comfy.model_management as mm

    supports_fp64 = mm.supports_fp64

    def supports_double(device=None):
        return getattr(device, "type", None) != "npu" and supports_fp64(device)

    mm.supports_fp64 = supports_double
    import comfy.ldm.flux.math as flux

    flux.apply_rope1 = flux._apply_rope1
    flux.apply_rope = flux._apply_rope
