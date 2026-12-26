import torch
from torch import nn


class RMSNorm(nn.Module):
    """Transformer Engine RMSNorm inference equation with identical state key."""

    def __init__(self, size, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def reset_parameters(self):
        nn.init.ones_(self.weight)

    def forward(self, x):
        value = x.float()
        inverse_rms = torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + self.eps)
        return (value * inverse_rms * self.weight.float()).to(x.dtype)


def rotary_bshd(x, frequencies):
    # TE fused BSHD loads input and frequencies at FP32 for one rounded output.
    angles = frequencies[: x.shape[1]].transpose(0, 1).float()
    width = angles.shape[-1]
    active, remainder = x[..., :width].float(), x[..., width:]
    first, second = active.chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    return torch.cat(
        ((active * angles.cos() + rotated * angles.sin()).to(x.dtype), remainder),
        dim=-1,
    )
