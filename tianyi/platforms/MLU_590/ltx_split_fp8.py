"""Keep LTX split weights in E4M3 and cast their consumers on MLU."""

import os

import torch

from .fp8 import widen

ENABLED = os.environ.get("TIANYI_MLU_LTX_SPLIT_FP8") == "1"
LIGHT_MIGRATION = os.environ.get("TIANYI_MLU_LIGHT_MIGRATION") == "1"


def cast_weight(weight, dtype):
    if (
        ENABLED
        and weight.device.type == "mlu"
        and weight.dtype == torch.float8_e4m3fn
        and dtype in (torch.bfloat16, torch.float16)
    ):
        return widen(weight, dtype)
    if (
        LIGHT_MIGRATION
        and type(weight) in (torch.Tensor, torch.nn.Parameter)
        and weight.device.type == "mlu"
        and weight.dtype == torch.float8_e4m3fn
        and dtype == torch.bfloat16
    ):
        output = widen(weight.contiguous(), dtype)
        if not weight.is_contiguous():
            output = torch.empty_like(weight, dtype=dtype).copy_(output)
        return output
    return weight.to(dtype=dtype)


def cast_modulation(weight, reference):
    if (
        ENABLED
        and reference.device.type == "mlu"
        and weight.dtype == torch.float8_e4m3fn
        and reference.dtype == torch.bfloat16
    ):
        return weight.cpu().bfloat16().to(reference.device)
    return weight.to(reference)
