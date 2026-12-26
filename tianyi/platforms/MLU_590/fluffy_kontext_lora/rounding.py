"""Apply ComfyUI's seeded FP8 rounding to the merged LoRA weights."""

import ctypes

import torch

from tianyi.models.comfy_video import COMFY

philox_bytes = ctypes.CDLL(str(COMFY / "philox.so")).philox_bytes
philox_bytes.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64]
philox_bytes.restype = None


def round_weight(value, seed, dtype, round_fp8):
    host = value.detach().cpu().contiguous().view(-1)
    data = torch.empty_like(host, dtype=torch.uint8)
    philox_bytes(data.data_ptr(), data.numel(), seed)
    # Reuse the random byte buffer for the rounded weights, one 2 MiB block at a time.
    for chunk, rng in zip(host.split(1 << 21), data.split(1 << 21)):
        rng.copy_(round_fp8(chunk, rng, dtype).view(torch.uint8))
    return data.to(value.device).view(dtype).reshape(value.shape)
