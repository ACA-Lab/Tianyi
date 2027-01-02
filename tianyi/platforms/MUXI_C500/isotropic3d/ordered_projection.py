"""Fixed row blocks for the two geometry input projections in Isotropic3D."""

from types import MethodType

import torch
from torch.nn import functional as F


def _weight_gradient(a, b):
    # Small batches use a different reduction in the weight gradient.
    if a.shape[0] < 131072:
        pad = (0, 0, 0, 131072 - a.shape[0])
        a, b = F.pad(a, pad), F.pad(b, pad)
    return a.t().mm(b)


class _Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, transpose):
        ctx.save_for_backward(x, weight)
        ctx.transpose = transpose
        rhs = weight.t() if transpose else weight
        n = x.shape[0]
        full = F.pad(x, (0, 0, 0, -n % 8192)) if n % 8192 else x
        return torch.cat([part.mm(rhs) for part in full.split(8192)], dim=0)[:n]

    @staticmethod
    def backward(ctx, dy):
        x, weight = ctx.saved_tensors
        # The parent VanillaMLP runs in FP32 even during mixed precision.
        # Coordinate gradients themselves participate in a second derivative.
        with torch.autocast(device_type="cuda", enabled=False):
            dx = (
                _Projection.apply(dy, weight, not ctx.transpose)
                if ctx.needs_input_grad[0]
                else None
            )
            dw = None
            if ctx.needs_input_grad[1]:
                dw = (
                    _weight_gradient(dy, x)
                    if ctx.transpose
                    else _weight_gradient(x, dy)
                )
        return dx, dw, None


def _project(self, x):
    if (
        x.is_cuda
        and x.ndim == 2
        and x.dtype == self.weight.dtype == torch.float32
        and x.shape[0]
    ):
        # The following in-place ReLU requires independent output storage.
        return _Projection.apply(x, self.weight, True).clone()
    return F.linear(x, self.weight, self.bias)


def bind(volume):
    for name in ("density_network", "feature_network"):
        layers = getattr(getattr(volume, name, None), "layers", ())
        if len(layers):
            first = layers[0]
            if (
                type(first) is torch.nn.Linear
                and first.weight.shape == (64, 32)
                and first.bias is None
                and not getattr(first, "_fixed_geometry_rows", False)
            ):
                first.forward = MethodType(_project, first)
                first._fixed_geometry_rows = True
