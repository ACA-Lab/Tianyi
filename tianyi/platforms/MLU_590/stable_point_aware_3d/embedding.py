"""Match DINOv2's BF16 patch projection and FP32 bicubic interpolation."""

import ctypes

import torch
import torch.nn.functional as F

_ops = ctypes.CDLL("/opt/tianyi/stable-point-aware-3d/dinov2.so")
_ops.resize.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int] * 3 + [ctypes.c_float]
_ops.resize.restype = None


def project(image, conv):
    # DINOv2 uses the 36 complete 14-pixel patches on each axis.
    pixels = image[:, :, :504, :504].bfloat16().reshape(1, 3, 36, 14, 36, 14)
    patches = pixels.permute(0, 2, 4, 3, 5, 1).contiguous()
    kernel = conv.weight.bfloat16().permute(0, 2, 3, 1).contiguous()
    # Match the eight-lane RGB layout and round the dot product before bias.
    patches = F.pad(patches, (0, 5)).reshape(36 * 36, -1)
    weight = F.pad(kernel, (0, 5)).flatten(1)
    output = torch.mm(patches, weight.t())
    return (output + conv.bias.bfloat16()).unsqueeze(0)


def resize(position):
    if position.shape != (1, 1370, 1024) or position.dtype != torch.float32:
        raise ValueError("Expected FP32 DINOv2-L/14 position embeddings")
    # Keep the class token and resize the 37x37 grid for 512px inputs.
    x = position[:, 1:].detach().cpu().contiguous()
    size = 512 // 14
    y = torch.empty((1, size * size, 1024), dtype=torch.float32, device="cpu")
    _ops.resize(x.data_ptr(), y.data_ptr(), 37, size, 1024, 37 / (size + 0.1))
    return torch.cat((position[:, :1], y.to(position.device)), dim=1)
