"""Match DINOv2's BF16 patch projection and FP32 bicubic interpolation."""

import ctypes

import torch
import torch.nn.functional as F

_ops = ctypes.CDLL("/opt/tianyi/stable-point-aware-3d/dinov2.so")
_ops.project.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 3
_ops.project.restype = None
_ops.resize.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int] * 3 + [ctypes.c_float]
_ops.resize.restype = None


def _pack(tensor):
    return F.pad(tensor.permute(0, 2, 3, 1), (0, 5)).flatten(1)


def project(image, conv):
    if image.shape != (1, 3, 512, 512) or conv.weight.shape != (1024, 3, 14, 14):
        raise ValueError("Expected a single 512px image and the DINOv2-L/14 projection")
    pixels = image.detach().cpu().bfloat16().float()
    patches = F.unfold(pixels, 14, stride=14)[0].T.reshape(-1, 3, 14, 14)
    x = _pack(patches).contiguous()
    weight = _pack(conv.weight.detach().cpu().bfloat16().float()).T.contiguous()
    output = torch.empty((len(x), conv.out_channels), dtype=torch.float32, device="cpu")
    _ops.project(
        x.shape[1],
        output.shape[1],
        len(x),
        x.data_ptr(),
        weight.data_ptr(),
        output.data_ptr(),
    )
    bias = conv.bias.detach().cpu().bfloat16()
    return (output.bfloat16() + bias).unsqueeze(0).to(image.device)


def resize(position):
    if position.shape != (1, 1370, 1024) or position.dtype != torch.float32:
        raise ValueError("Expected FP32 DINOv2-L/14 position embeddings")
    # Keep the class token and resize the 37x37 grid for 512px inputs.
    x = position[:, 1:].detach().cpu().contiguous()
    size = 512 // 14
    y = torch.empty((1, size * size, 1024), dtype=torch.float32, device="cpu")
    _ops.resize(x.data_ptr(), y.data_ptr(), 37, size, 1024, 37 / (size + 0.1))
    return torch.cat((position[:, :1], y.to(position.device)), dim=1)
