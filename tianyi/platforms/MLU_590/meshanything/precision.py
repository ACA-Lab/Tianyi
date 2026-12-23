"""Numerical conventions for MeshAnything's point encoder and greedy decoder."""

import torch
from torch import nn
from torch.nn import functional as F


class FirstMaximum:
    """Keep the first token on ties, as in CUDA argmax."""

    def __init__(self, size, device):
        self.indices = torch.arange(size, dtype=torch.int32, device=device)

    def __call__(self, input_ids, scores):
        tied = scores == scores.amax(-1, keepdim=True)
        first = torch.where(tied, self.indices, self.indices.numel()).amin(
            -1, keepdim=True
        )
        return scores.masked_fill(self.indices != first, -torch.inf)


def sin_cos(x):
    # Split pi/2 so range reduction retains the low bits of FP32 coordinates.
    quadrant = (x * 0.6366197723675814).round()
    t = x - quadrant * 1.5703125
    t = t - quadrant * 0.0004837512969970703125
    t = t - quadrant * 7.549789954891882e-8
    z = t * t
    sine = t + t * z * (
        -1 / 6 + z * (1 / 120 + z * (-1 / 5040 + z * (1 / 362880 - z / 39916800)))
    )
    cosine = 1 + z * (
        -1 / 2
        + z
        * (
            1 / 24
            + z * (-1 / 720 + z * (1 / 40320 + z * (-1 / 3628800 + z / 479001600)))
        )
    )
    q = quadrant.int() & 3
    return (
        torch.where(
            q == 0,
            sine,
            torch.where(q == 1, cosine, torch.where(q == 2, -sine, -cosine)),
        ),
        torch.where(
            q == 0,
            cosine,
            torch.where(q == 1, -sine, torch.where(q == 2, -cosine, sine)),
        ),
    )


class FourierFeatures(nn.Module):
    def __init__(self, frequencies):
        super().__init__()
        self.register_buffer("frequencies", frequencies, persistent=False)

    def forward(self, points):
        angles = (points[..., None].contiguous() * self.frequencies).flatten(-2)
        return torch.cat((points, *sin_cos(angles)), dim=-1)


class InputProjection(nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.linear = linear

    def forward(self, points):
        # Round the operands to FP16 before the FP32 reduction.
        with torch.autocast("mlu", enabled=False):
            return F.linear(
                points.half().float(),
                self.linear.weight.half().float(),
                self.linear.bias.half().float(),
            ).half()


class FloatLayerNorm(nn.LayerNorm):
    def forward(self, x):
        with torch.autocast("mlu", enabled=False):
            return super().forward(x.float())


def replace_norms(model):
    for name, layer in model.named_children():
        if isinstance(layer, nn.LayerNorm):
            norm = FloatLayerNorm(
                layer.normalized_shape,
                eps=layer.eps,
                elementwise_affine=layer.elementwise_affine,
            )
            norm.weight = layer.weight
            norm.bias = layer.bias
            setattr(model, name, norm)
        else:
            replace_norms(layer)
