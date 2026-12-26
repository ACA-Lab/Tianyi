"""Match Wan-Alpha's A100 projection order on CPU."""

import ctypes
from functools import partial

import torch

from tianyi.platforms.MUXI_C500._matmul import library, matmul

_packed_mm = library.packed_mm
_packed_mm.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 3
_packed_mm.restype = None


def packed_mm(x, weight):
    rows, width = x.shape[-2:]
    cols = weight.shape[-2]
    x = x.cpu().float().contiguous()
    tiles = (
        weight.cpu()
        .reshape(-1, cols // 16, 16, width)
        .transpose(-1, -2)
        .float()
        .contiguous()
    )
    result = x.new_empty((*x.shape[:-1], cols))
    _packed_mm(
        x.numel() // (rows * width),
        rows,
        width,
        cols,
        x.data_ptr(),
        tiles.data_ptr(),
        result.data_ptr(),
    )
    return result


def attention(x, weight):
    return packed_mm(x, weight.transpose(-1, -2)).to(x)


def split_linear(layer, width, x):
    # Round the partial sum to BF16 at the same split boundaries as on A100.
    total = 0
    for part, weight in zip(x.split(width, dim=-1), layer.weight.split(width, dim=1)):
        total = (total + packed_mm(part, weight)).bfloat16().float()
    return total.to(x)


def prepare_encoder(model):
    for block in model.blocks:
        for layer in (block.attn.q, block.attn.k, block.attn.v, block.attn.o):
            layer.forward = partial(split_linear, layer, 1408)
        ffn = block.ffn
        for layer in (ffn.gate[0], ffn.fc1, ffn.fc2):
            width = 3456 if layer is ffn.fc2 else 4096
            layer.forward = partial(split_linear, layer, width)


def project_text(layer, args, output):
    # Padding tokens share a projection. Restore their original positions.
    x = args[0].cpu().reshape(-1, layer.in_features).float()
    unique, indices = torch.unique(x, dim=0, return_inverse=True)
    projected = packed_mm(unique, layer.weight) + layer.bias.cpu().float()
    return (
        projected.bfloat16()
        .index_select(0, indices)
        .reshape_as(output)
        .to(output.device)
    )


def project_patches(layer, args, output):
    x = args[0].cpu().bfloat16()
    patches = (
        x.unfold(3, 2, 2).unfold(4, 2, 2).permute(0, 2, 3, 4, 5, 6, 1).reshape(-1, 64)
    )
    weights = layer.weight.cpu().permute(0, 2, 3, 4, 1).reshape(-1, 64)
    bias = layer.bias.cpu()
    for start in range(0, len(patches), 2048):
        pixels = matmul(patches[start : start + 2048], weights.T).bfloat16() + bias
        output.flatten(2)[0, :, start : start + 2048].copy_(pixels.T)
    return output
