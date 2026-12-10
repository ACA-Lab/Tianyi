"""Run HiDream O1 text-to-image checkpoints with MLU590 attention."""

import sys

import torch

from tianyi.platforms.MLU_590.precision import set_precision


def run(config, description, *, fp8_cast=None):
    for backend in (
        "apex",
        "deepspeed",
        "flash_attn",
        "flash_attn_interface",
        "transformer_engine",
        "xformers",
    ):
        sys.modules[backend] = None

    from tianyi.models.hidream_o1 import run as run_inference

    set_precision()
    run_inference(config, description, device="mlu:0", fp8_cast=fp8_cast)


def cast_fp8_weights(model):
    fp8_dtypes = (torch.float8_e4m3fn, torch.float8_e5m2)
    # The MLU backend cannot cast FP8 weights to BF16 on the device.
    for parameter in model.parameters():
        if parameter.dtype in fp8_dtypes:
            parameter.data = (
                parameter.detach().cpu().to(torch.bfloat16).to(parameter.device)
            )
    for module in model.modules():
        for name, buffer in module.named_buffers(recurse=False):
            if buffer.dtype in fp8_dtypes:
                setattr(module, name, buffer.cpu().to(torch.bfloat16).to(buffer.device))
