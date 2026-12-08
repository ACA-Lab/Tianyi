"""Keep LTX split weights in E4M3 and cast their consumers on MLU."""

import os

import torch

from .fp8 import widen

ENABLED = os.environ.get("TIANYI_MLU_LTX_SPLIT_FP8") == "1"


def cast_weight(weight, dtype):
    if (
        ENABLED
        and weight.device.type == "mlu"
        and weight.dtype == torch.float8_e4m3fn
        and dtype in (torch.bfloat16, torch.float16)
    ):
        return widen(weight, dtype)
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
