"""Match the BF16 accumulation order of the three SteadyDancer patch embeddings."""

import ctypes

import torch
import torch.nn.functional as F

project = ctypes.CDLL("/opt/tianyi/hunyuan-video.so").project_dancer
project.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_int]
project.restype = None


def pack(rows):
    # Wider patches interleave the four pixels in groups of 32 channels.
    if rows.shape[1] == 64:
        return rows.float().contiguous()
    pixels = rows.reshape(len(rows), 4, -1)
    padded = F.pad(pixels, (0, -pixels.size(-1) % 32))
    groups = padded.view(len(rows), 4, -1, 32).transpose(1, 2)
    return groups.reshape(len(rows), -1).float().contiguous()


def project_patches(layer, x):
    _, channels, frames, height, width = x.shape
    rows = x.cpu().reshape(channels, frames, height // 2, 2, width // 2, 2)
    rows = rows.permute(1, 2, 4, 3, 5, 0).reshape(-1, 4 * channels)
    weight = layer.weight.cpu().permute(0, 2, 3, 4, 1).flatten(1)
    kernels = pack(weight).T.contiguous()
    bias = layer.bias.cpu()
    result = torch.empty((len(rows), len(bias)), dtype=torch.bfloat16, device="cpu")
    for block, out in zip(rows.split(4096), result.split(4096)):
        values = pack(block)
        sums = torch.empty_like(out, dtype=torch.float32)
        project(
            values.data_ptr(),
            kernels.data_ptr(),
            sums.data_ptr(),
            len(block),
            values.size(1),
        )
        out.copy_(sums.bfloat16() + bias)
    return (
        result.T.reshape(1, -1, frames, height // 2, width // 2)
        .contiguous()
        .to(x.device)
    )
