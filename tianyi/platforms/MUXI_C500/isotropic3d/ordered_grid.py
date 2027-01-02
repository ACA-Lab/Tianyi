"""Accumulate HashGrid parameter gradients in a stable cell order."""

import ctypes
import functools
import math

import numpy as np
import torch

from .position_fma import fused_position


# TCNN rounds each grid level to a multiple of eight entries.
@functools.lru_cache(maxsize=1)
def layout():
    lib = ctypes.CDLL("libm.so.6")
    for fn in (lib.log2f, lib.exp2f):
        fn.argtypes = [ctypes.c_float]
        fn.restype = ctypes.c_float
    levels = []
    for i in range(16):
        scale = float(np.float32(16 * lib.exp2f(i * lib.log2f(1.447269237440378)) - 1))
        resolution = math.ceil(scale) + 1
        size = min((resolution**3 + 7) // 8 * 8, 1 << 19)
        levels.append((scale, resolution, size))
    return tuple(levels)


class GridReductions:
    def __init__(self, native):
        self.native = native
        self.segments = {}

    def __getattr__(self, name):
        return getattr(self.native, name)

    def level(self, i, x, corners, scale, resolution, size):
        if i not in self.segments:
            pos = fused_position(x, x.new_tensor(scale))
            floor = pos.floor()
            frac = pos - floor
            a, b, c = (floor.to(torch.int32)[:, None, :] + corners).unbind(-1)
            if resolution**3 <= size:
                linear = (c * resolution + b) * resolution + a
                ids = (
                    linear.remainder(size)
                    + torch.where(linear < 0, (1 << 32) % size, 0)
                ).remainder(size)
            else:
                ids = (a ^ (b * -1640531535) ^ (c * 805459861)) & (size - 1)
            keys, order = torch.sort(ids.flatten(), stable=True)
            bounds = torch.arange(size + 1, dtype=keys.dtype, device=x.device)
            offsets = torch.searchsorted(keys, bounds)
            self.segments[i] = frac, order, offsets
        return self.segments[i]

    @torch.no_grad()
    def parameter_gradient(self, x, dy, native_result, direction=None):
        if native_result is None:
            return None
        corners = torch.tensor(
            [[(k >> j) & 1 for j in range(3)] for k in range(8)],
            device=x.device,
            dtype=torch.int32,
        )
        output = []
        for level, (scale, resolution, size) in enumerate(layout()):
            frac, order, offsets = self.level(
                level, x, corners, scale, resolution, size
            )
            factors = torch.where(
                corners.bool(), frac[:, None, :], 1 - frac[:, None, :]
            )
            if direction is None:
                weights = (factors[:, :, 0] * factors[:, :, 1]) * factors[:, :, 2]
            else:
                # d/dx of each trilinear corner weight, contracted with the
                # incoming normal derivative. The weights are linear per axis.
                weights = torch.zeros_like(factors[:, :, 0])
                for dim in range(3):
                    term = scale * direction[:, dim : dim + 1]
                    for j in range(3):
                        if j != dim:
                            term = term * factors[:, :, j]
                    weights += torch.where(corners[:, dim].bool(), term, -term)
            contribution = dy[:, None, 2 * level : 2 * level + 2] * weights[:, :, None]
            sorted_terms = contribution.reshape(-1, 2).index_select(0, order)
            output.append(torch.segment_reduce(sorted_terms, "sum", offsets=offsets))
        return torch.cat(output).reshape_as(native_result)

    def bwd(self, ctx, x, p, y, dy):
        dx, dp = self.native.bwd(ctx, x, p, y, dy)
        return dx, self.parameter_gradient(x, dy, dp)

    def bwd_bwd_input(self, ctx, x, p, direction, dy):
        ddy, dp, dx = self.native.bwd_bwd_input(ctx, x, p, direction, dy)
        return ddy, self.parameter_gradient(x, dy, dp, direction), dx


def install():
    from tinycudann.modules import _module_function

    original = _module_function.forward
    if getattr(original, "_ordered_isotropic3d", False):
        return

    def forward(ctx, native, x, params, loss_scale):
        output = original(ctx, native, x, params, loss_scale)
        config = native.hyperparams()
        target = dict(
            otype="Grid",
            type="Hash",
            hash="CoherentPrime",
            interpolation="Linear",
            base_resolution=16,
            log2_hashmap_size=19,
            n_features_per_level=2,
            n_levels=16,
        )
        if (
            x.shape[-1] == 3
            and params.dtype == torch.float32
            and all(config.get(k) == v for k, v in target.items())
            and config.get("per_level_scale") == float(np.float32(1.447269237440378))
        ):
            ctx.native_tcnn_module = GridReductions(native)
        return output

    forward._ordered_isotropic3d = True
    _module_function.forward = staticmethod(forward)
