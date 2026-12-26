"""Match Lumina's BF16 time projections with the shared eight-product kernel."""

import ctypes

import numpy as np
import torch


def bf16(values):
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    rounded = bits + 0x7FFF + ((bits >> 16) & 1)
    return (rounded & np.uint32(0xFFFF0000)).view(np.float32)


def projection(kernel, weights, indices):
    matrix = np.ascontiguousarray(weights[:, indices].T)
    inner, width = matrix.shape

    def apply(inputs):
        x = np.ascontiguousarray(inputs[:, indices])
        out = np.zeros((len(x), width), dtype=np.float32)
        kernel(inner, width, len(x), x, matrix, out)
        return out

    return apply


def install(embedder):
    kernel = ctypes.CDLL("/opt/tianyi/imgedit/vision.so").project
    array = np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS")
    kernel.argtypes = [ctypes.c_int] * 3 + [array] * 3
    kernel.restype = None
    first, _, second = embedder.mlp
    w, b, u, c = [
        tensor.detach().cpu().float().numpy()
        for tensor in (first.weight, first.bias, second.weight, second.bias)
    ]

    # Round each 64-channel partial before the first bias. The second layer
    # sums alternating groups of 32 channels before its first BF16 cast.
    parts = [projection(kernel, w, slice(i, i + 64)) for i in range(0, 256, 64)]
    lanes = np.arange(1024).reshape(-1, 2, 32).transpose(1, 0, 2).reshape(2, -1)
    halves = [projection(kernel, u, indices) for indices in lanes]
    frequencies = np.exp(
        np.arange(128, dtype=np.float32) * -np.float32(np.log(10000.0)) / 128
    )

    def time_features(module, inputs, output):
        (time,) = inputs
        angles = time.detach().cpu().float().numpy()[:, None] * frequencies
        x = bf16(np.concatenate([np.cos(angles), np.sin(angles)], axis=1))
        hidden = bf16(bf16(sum(bf16(part(x)) for part in parts)) + b)
        activated = bf16(hidden / (1 + np.exp(-hidden.astype(np.float64))))
        result = bf16(bf16(sum(half(activated) for half in halves)) + c)
        return torch.from_numpy(result).to(output.dtype).to(output.device)

    embedder.register_forward_hook(time_features)
