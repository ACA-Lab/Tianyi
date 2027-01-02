"""Isotropic3D C500 geometry color projection and 4x bilinear input gradient."""

import functools
from types import MethodType

import torch
from torch.nn import functional as F

from .ordered_projection import _Projection, bind


def _reduce_four(grad, dim):
    # Output-center positions in the input grid are (j + 0.5) / 4 - 0.5.
    # A group of four samples contributes 5,7,7,5 eighths to its own pixel,
    # 3,1 eighths to its left neighbor and 1,3 eighths to its right neighbor.
    # Contributions outside the image go to the closest border pixel.
    g = grad.movedim(dim, -1)
    a, b, c, d = g.unflatten(-1, (-1, 4)).unbind(-1)
    left = (a * 0.375) + (b * 0.125)
    right = (c * 0.125) + (d * 0.375)
    center = (a * 0.625 + b * 0.875) + (c * 0.875 + d * 0.625)
    prev = torch.cat((left[..., :1], right[..., :-1]), dim=-1)
    following = torch.cat((left[..., 1:], right[..., -1:]), dim=-1)
    return ((prev + center) + following).movedim(-1, dim)


class _Bilinear4x(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.channels_last = x.is_contiguous(memory_format=torch.channels_last)
        return F.interpolate(
            x, (4 * x.shape[2], 4 * x.shape[3]), mode="bilinear", align_corners=False
        )

    @staticmethod
    def backward(ctx, grad_output):
        grad = _reduce_four(_reduce_four(grad_output, 3), 2)
        fmt = torch.channels_last if ctx.channels_last else torch.contiguous_format
        return grad.contiguous(memory_format=fmt)


def _project_color(self, x):
    # Pad RGB to four channels for the geometry projection.
    weight = F.pad(self.weight, (0, 0, 0, 1))
    if (
        x.is_cuda
        and x.ndim == 2
        and x.dtype == weight.dtype == torch.float32
        and x.shape[0]
    ):
        return _Projection.apply(x, weight, True)[:, :3].contiguous()
    return F.linear(x, weight)[:, :3].contiguous()


class _GuidanceFunctions:
    """Delegate all other calls in the guidance module to the original functions."""

    def __getattr__(self, name):
        return getattr(F, name)

    def interpolate(self, x, size=None, **kwargs):
        if (
            x.ndim == 4
            and x.dtype == torch.float32
            and x.requires_grad
            and size == (4 * x.shape[2], 4 * x.shape[3])
            and kwargs == dict(mode="bilinear", align_corners=False)
        ):
            return _Bilinear4x.apply(x)
        return F.interpolate(x, size=size, **kwargs)


def install():
    from threestudio.models.geometry.implicit_volume import ImplicitVolume
    from threestudio.models.guidance import multiview_diffusion_guidance as guidance

    if getattr(ImplicitVolume.forward, "_stable_isotropic3d", False):
        return

    original_density = ImplicitVolume.forward_density

    @functools.wraps(original_density)
    def forward_density(self, *args, **kwargs):
        bind(self)
        return original_density(self, *args, **kwargs)

    ImplicitVolume.forward_density = forward_density
    original = ImplicitVolume.forward

    @functools.wraps(original)
    def forward(self, *args, **kwargs):
        bind(self)
        layers = getattr(getattr(self, "feature_network", None), "layers", ())
        if len(layers):
            last = layers[-1]
            if (
                type(last) is torch.nn.Linear
                and last.weight.shape == (3, 64)
                and last.bias is None
                and last.weight.dtype == torch.float32
                and not getattr(last, "_stable_color", False)
            ):
                last.forward = MethodType(_project_color, last)
                last._stable_color = True
        return original(self, *args, **kwargs)

    forward._stable_isotropic3d = True
    ImplicitVolume.forward = forward
    guidance.F = _GuidanceFunctions()
