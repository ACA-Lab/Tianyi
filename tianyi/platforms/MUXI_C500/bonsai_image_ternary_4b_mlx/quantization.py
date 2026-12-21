"""Bonsai's packed affine weights and 512-element MLX reductions."""

import ctypes
from pathlib import Path

import torch

LIB = Path("/opt/tianyi/bonsai-mlx")
cpu_project = ctypes.CDLL(str(LIB / "qmv.so")).run
cpu_project.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 4
cpu_project.restype = None
gpu_project = ctypes.CDLL(str(LIB / "maca.so")).launch
gpu_project.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
gpu_project.restype = ctypes.c_int


def unpack_text(weights, name, rows):
    packed = weights[name + ".weight"][rows]
    scales = weights[name + ".scales"][rows]
    biases = weights[name + ".biases"][rows]
    shifts = torch.arange(0, 32, 4, dtype=torch.int32)
    values = ((packed[..., None] >> shifts) & 15).view(*scales.shape, 64)
    scaled = (values.float() * scales.float().unsqueeze(-1)).bfloat16()
    return (scaled.float() + biases.float().unsqueeze(-1)).bfloat16().flatten(1)


def text_linear(x, weights, name):
    x = x.contiguous()
    width = x.size(-1)
    outputs = []
    for start in range(0, weights[name + ".weight"].size(0), 512):
        block = unpack_text(weights, name, slice(start, start + 512)).contiguous()
        out = x.new_empty((*x.shape[:-1], len(block)))
        cpu_project(
            x.data_ptr(),
            block.data_ptr(),
            out.data_ptr(),
            x.numel() // width,
            len(block),
            width,
            4,
        )
        outputs.append(out)
    return torch.cat(outputs, dim=-1)


class ImageProjection:
    def __init__(self, weights, name, device):
        self.packed = weights[name + ".weight"].to(device)
        self.scales = weights[name + ".scales"].to(device)
        self.biases = weights[name + ".biases"].to(device)

    def __call__(self, x):
        x = x.to(self.packed.device).contiguous()
        width = x.size(-1)
        out = x.new_empty((*x.shape[:-1], len(self.packed)))
        status = gpu_project(
            x.data_ptr(),
            self.packed.data_ptr(),
            self.scales.data_ptr(),
            self.biases.data_ptr(),
            out.data_ptr(),
            x.numel() // width,
            len(self.packed),
            width,
            2,
            torch.cuda.current_stream().cuda_stream,
        )
        if status:
            raise RuntimeError(f"C500 projection failed with status {status}")
        return out.cpu()
