"""Match the A100 UNet timestep projection for one frame and four frames."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from tianyi.platforms.MUXI_C500._matmul import matmul

# A100 FP32 values of exp(-log(10000) * i / 160) for the SD time basis.
FREQUENCIES = torch.tensor(
    json.loads(Path(__file__).with_name("frequencies.json").read_text())
)


def fma(x, y, bias):
    return (
        x.double() * torch.as_tensor(y).double() + torch.as_tensor(bias).double()
    ).float()


def sincos(angle):
    # Reduce to [-pi/4, pi/4] before rounding sine and cosine to FP16.
    quadrant = (angle * (2 / torch.pi)).round()
    r = fma(quadrant, -1.570796251296997, angle)
    r = fma(quadrant, -7.549789415861596e-8, r)
    r = fma(quadrant, -5.390302953474238e-15, r)
    square = r * r
    p = fma(square, -0.00019574658654164523, 0.00833270326256752)
    sine = fma(fma(p, square, -0.16666662693023682), square * r, r)
    p = fma(square, 2.4279579520225525e-5, -0.0013887860113754869)
    p = fma(square, p, 0.041666727513074875)
    cosine = fma(fma(p, square, -0.4999999701976776), square, 1.0)

    def phase(index):
        value = torch.where(index % 2 == 0, sine, cosine)
        return torch.where(index % 4 < 2, value, -value)

    return torch.cat([phase(quadrant + 1), phase(quadrant)], dim=1).half()


def split_product(x, weight):
    groups = torch.arange(weight.size(0)) // 32 % 2
    return [matmul(x[:, groups == i], weight[groups == i]) for i in (0, 1)]


class TimeEmbedding(torch.nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.first = layer.linear_1.cpu()
        self.second = layer.linear_2.cpu()

    def forward(self, steps, condition):
        batch = steps.numel()
        x = sincos(steps[:1].cpu().float()[:, None] * FREQUENCIES)
        if batch == 2:
            # Single-frame guidance rounds each 128-column partial before summing.
            chunks = zip(x.split(128, 1), self.first.weight.T.split(128), strict=True)
            hidden = sum(sum(split_product(a, b)).half().float() for a, b in chunks)
            hidden = hidden.half() + self.first.bias
            x = F.silu(hidden.float()).half()
            even, odd = split_product(x, self.second.weight.T)
            output = (even + self.second.bias + odd).half()
        else:
            hidden = (matmul(x, self.first.weight.T) + self.first.bias).half()
            x = F.silu(hidden.float()).half()
            output = (matmul(x, self.second.weight.T) + self.second.bias).half()
        return output.expand(batch, -1).contiguous().to(steps.device)
