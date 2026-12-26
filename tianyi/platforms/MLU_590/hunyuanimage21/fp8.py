"""Decode the original E4M3 weights before applying their scales."""

import torch

from tianyi.platforms.MLU_590.fp8 import widening_table


def decode_fp8(weight, dtype):
    if weight.device.type != "mlu" or weight.dtype != torch.float8_e4m3fn:
        return weight.to(dtype)
    indices = weight.contiguous().view(torch.uint8).reshape(-1).to(torch.int32)
    table = widening_table(weight.device, dtype)
    return table.index_select(0, indices).reshape(weight.shape)
