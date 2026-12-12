"""Pack Bonsai's 4-bit HQQ text encoder for the same linear operator."""

import torch

from .core import GemLiteLinearTriton


class A16Wn:
    def __init__(self, device):
        self.device = device

    def from_hqqlinear(self, layer):
        meta = layer.meta
        n, k = meta["shape"]
        linear = GemLiteLinearTriton(
            4, meta["group_size"], k, n, torch.float16, torch.float16
        )
        linear.device = self.device
        # HQQ stores the first half of the matrix in the high nibbles.
        # GemLite packs adjacent columns, low nibble first.
        packed = layer.W_q
        codes = torch.cat((packed >> 4, packed & 15)).reshape(n, k)
        linear.W_q = (codes[:, ::2] | (codes[:, 1::2] << 4)).t().contiguous()
        scale = meta["scale"]
        offset = (-meta["zero"].float() * scale.float()).half()
        linear.scales = scale.reshape(n, -1).t().contiguous()
        linear.zeros = offset.reshape(n, -1).t().contiguous()
        linear.group_mode = 4
        linear.bias = layer.bias
        return linear
