"""Convert E4M3 weights on MLU through byte-indexed lookup tables."""

import os
from functools import lru_cache

import torch

WAN_CAMERA_LOW_VRAM = os.environ.get("TIANYI_MLU_WAN_CAMERA_LOW_VRAM") == "1"


@lru_cache(maxsize=None)
def widening_table(device, dtype):
    codes = torch.arange(256, dtype=torch.int32).to(torch.uint8)
    return codes.view(torch.float8_e4m3fn).to(dtype).to(device)


@lru_cache(maxsize=None)
def narrowing_table(device, dtype):
    codes = torch.arange(65536, dtype=torch.int32).to(torch.int16)
    return codes.view(dtype).to(torch.float8_e4m3fn).view(torch.uint8).to(device)


def lookup(values, table, *, unsigned_mask=None):
    codes = values.reshape(-1)
    result = torch.empty(codes.shape, dtype=table.dtype, device=codes.device)
    # Chunk the int32 indices so offloading a weight does not stage them all at once.
    for start in range(0, codes.numel(), 2**20):
        end = min(start + 2**20, codes.numel())
        indices = codes[start:end].to(torch.int32)
        if unsigned_mask is not None:
            indices = indices.bitwise_and(unsigned_mask)
        result[start:end].copy_(table.index_select(0, indices))
    return result.view(values.shape)


def widen(value, dtype):
    if WAN_CAMERA_LOW_VRAM:
        return value.to(dtype=dtype)
    return lookup(value.view(torch.uint8), widening_table(value.device, dtype))


def narrow(value):
    packed = lookup(
        value.view(torch.int16),
        narrowing_table(value.device, value.dtype),
        unsigned_mask=0xFFFF,
    )
    return packed.view(torch.float8_e4m3fn)


def expand_scaled_weights(state):
    """Expand the archived Wan frame-export weights in FP16 before model loading."""
    marker = state.get("scaled_fp8")
    if marker is None:
        return
    scales = sorted(key for key in state if key.endswith(".scale_weight"))
    if marker.numel() not in (0, 2) or not scales:
        raise ValueError("Invalid ComfyUI scaled FP8 checkpoint")
    for key in scales:
        name = key.removesuffix(".scale_weight") + ".weight"
        weight = state.pop(name)
        scale = state.pop(key)
        if weight.dtype != torch.float8_e4m3fn or scale.numel() != 1:
            raise ValueError(f"Invalid scaled E4M3 weight: {name}")
        state[name] = weight.to(torch.float16) * scale.to(torch.float16)
    del state["scaled_fp8"]
