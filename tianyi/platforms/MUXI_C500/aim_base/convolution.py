"""Match the grouping and rounding of AiM's TF32 decoder convolutions."""

import ctypes

import torch
from torch.nn import functional as F

convolve = ctypes.CDLL("/opt/tianyi/aim.so").convolve
convolve.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3
convolve.restype = None


def pack(tensor, channels, area, group):
    bits = tensor.contiguous().view(torch.int32)
    rounded = ((bits + 4096) & -8192).view(torch.float32)
    blocks = rounded.reshape(-1, channels // group, group, area)
    return blocks.transpose(2, 3).reshape(-1, channels * area)


def product(x, weight, padding, group):
    outputs, channels, h, w = weight.shape
    patches = F.unfold(x, (h, w), padding=padding).transpose(1, 2)
    rows = pack(patches, channels, h * w, group).cpu().contiguous()
    columns = pack(weight, channels, h * w, group).T.cpu().contiguous()
    result = torch.empty(len(rows), outputs, dtype=torch.float32)
    convolve(
        rows.data_ptr(),
        columns.data_ptr(),
        result.data_ptr(),
        len(rows),
        outputs,
        len(columns),
    )
    return result.T.reshape(1, outputs, *x.shape[-2:]).contiguous().to(x.device)


def convolution(layer, x):
    weight, padding = layer.weight, layer.padding
    width = x.shape[-1]
    if layer.out_channels == 3:
        # The RGB projection occupies the first three lanes of a 32-channel tile.
        order = torch.arange(128).reshape(8, 4, 4).transpose(1, 2).flatten()
        padded = F.pad(weight, (0, 0, 0, 0, 0, 0, 0, 29))
        result = product(x[:, order], padded[:, order], padding, 128)[:, :3]
    elif layer.kernel_size == (1, 1):
        result = product(x, weight, padding, 4)
    elif layer.in_channels == layer.out_channels == 512:
        # cuDNN uses split reductions for the two widest decoder stages.
        if width == 32:
            blocks = torch.arange(512).reshape(32, 16)
            splits = [blocks[i::3].flatten() for i in range(3)]
            group = 16
        else:
            blocks = torch.arange(512).reshape(4, 4, 32)
            splits = [blocks[:, i].flatten() for i in range(4)]
            group = 32
        result = sum(
            product(x[:, idx], weight[:, idx], padding, group) for idx in splits
        )
    else:
        result = product(x, weight, padding, {16: 64, 32: 32}.get(width, 16))
    return result + layer.bias.view(1, -1, 1, 1)
