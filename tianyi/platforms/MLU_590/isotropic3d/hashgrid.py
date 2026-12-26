"""FP32 HashGrid with the same level layout and initialization as tiny-cuda-nn."""

import ctypes
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .position_fma import position_fma

CONFIG = {
    "otype": "HashGrid",
    "n_levels": 16,
    "n_features_per_level": 2,
    "log2_hashmap_size": 19,
    "base_resolution": 16,
    "per_level_scale": 1.447269237440378,
}
BATCH_GRANULARITY = 256
SEED = 1337
THREADS = 128
CORNERS = tuple(((i & 1), (i >> 1) & 1, (i >> 2) & 1) for i in range(8))


def level_layout():
    lib = ctypes.CDLL("libm.so.6")
    for name in ("log2f", "exp2f"):
        function = getattr(lib, name)
        function.argtypes = [ctypes.c_float]
        function.restype = ctypes.c_float
    scale_log = lib.log2f(CONFIG["per_level_scale"])
    offset = 0
    layout = []
    for level in range(CONFIG["n_levels"]):
        scale = np.float32(16 * lib.exp2f(level * scale_log) - 1)
        resolution = math.ceil(scale) + 1
        size = min((resolution**3 + 7) // 8 * 8, 1 << CONFIG["log2_hashmap_size"])
        layout.append((float(scale), resolution, size, offset))
        offset += size
    return tuple(layout)


LAYOUT = level_layout()
PARAMETERS = 2 * (LAYOUT[-1][2] + LAYOUT[-1][3])


def initial_params(seed=SEED):
    """PCG32(seed,1) with the source's four-draw strided CUDA write order."""
    multiplier = np.uint64(0x5851F42D4C957F2D)
    increment = np.uint64(3)
    seed_state = np.uint64(((seed + 3) * int(multiplier) + 3) & ((1 << 64) - 1))
    threads = (PARAMETERS + 4 * THREADS - 1) // (4 * THREADS) * THREADS
    values = np.empty(PARAMETERS, dtype=np.float32)
    bound = float(np.float32(1e-4))
    for start in range(0, threads, 65536):
        tid = np.arange(start, min(start + 65536, threads), dtype=np.uint64)
        delta = tid * 4
        state = np.full_like(tid, seed_state)
        power, plus = multiplier, increment
        with np.errstate(over="ignore"):
            while np.any(delta):
                state = np.where(delta & 1, state * power + plus, state)
                plus = (power + np.uint64(1)) * plus
                power *= power
                delta >>= np.uint64(1)
            for plane in range(4):
                rotate = (state >> 59).astype(np.uint32)
                word = (((state >> 18) ^ state) >> 27).astype(np.uint32)
                word = (word >> rotate) | (word << ((-rotate) & 31))
                mantissa = (word >> 9).astype(np.float64) * (2.0**-23)
                lo = start + plane * threads
                hi = min(lo + tid.size, PARAMETERS)
                if hi > lo:
                    # The widened host expression implements one FP32 rounding for this range.
                    values[lo:hi] = mantissa[: hi - lo] * (2 * bound) - bound
                state = state * multiplier + increment
    return torch.from_numpy(values)


class HashGrid(nn.Module):
    n_input_dims = 3
    n_output_dims = 32
    dtype = torch.float32

    def __init__(
        self, n_input_dims=3, encoding_config=None, seed=SEED, dtype=torch.float32
    ):
        super().__init__()
        if (
            n_input_dims != 3
            or dtype != torch.float32
            or seed != SEED
            or (encoding_config is not None and dict(encoding_config) != CONFIG)
        ):
            raise ValueError("Expected the Isotropic3D FP32 HashGrid configuration")
        self.params = nn.Parameter(initial_params(seed))
        self.seed = seed
        scales, resolutions, sizes, offsets = zip(*LAYOUT, strict=True)
        self.register_buffer(
            "scales", torch.tensor(scales, dtype=torch.float32), persistent=False
        )
        for name, values in (
            ("res", resolutions),
            ("sizes", sizes),
            ("offsets", offsets),
        ):
            self.register_buffer(
                name, torch.tensor(values, dtype=torch.int32), persistent=False
            )
        self.register_buffer(
            "dense",
            torch.tensor(
                [res**3 <= size for res, size in zip(resolutions, sizes)],
                dtype=torch.bool,
            ),
            persistent=False,
        )
        self.register_buffer(
            "unsigned_bias",
            torch.tensor([(1 << 32) % s for s in sizes], dtype=torch.int32),
            persistent=False,
        )
        self.register_buffer(
            "corners", torch.tensor(CORNERS, dtype=torch.int32), persistent=False
        )

    def coordinates(self, x):
        """Return base/frac [B,16,3] and global vertex addresses [B,16,8]."""
        p = position_fma(x[:, None, :], self.scales[None, :, None])
        floored = p.floor()
        frac = p - floored
        base = floored.to(torch.int32)
        xyz = base[:, :, None, :] + self.corners
        x0, y0, z0 = xyz.unbind(-1)
        res, sizes = self.res[:, None], self.sizes[:, None]
        linear = (z0 * res + y0) * res + x0
        # Signed int32 arithmetic preserves the uint32 low bits. Correct signed
        # remainder for dense table sizes which are not necessarily powers of two.
        bias = torch.where(linear < 0, self.unsigned_bias[:, None], 0)
        dense_index = (linear.remainder(sizes) + bias).remainder(sizes)
        hashed = (x0 ^ (y0 * -1640531535) ^ (z0 * 805459861)) & (sizes - 1)
        addresses = (
            torch.where(self.dense[:, None], dense_index, hashed)
            + self.offsets[:, None]
        )
        return base, frac, addresses

    def forward(self, x):
        if x.ndim != 2 or x.shape[-1] != 3 or not x.is_floating_point():
            raise ValueError("expected floating input [B,3]")
        if self.params.dtype != torch.float32:
            raise ValueError("the encoded weights must stay FP32")
        if x.device != self.params.device or x.device.type not in ("cpu", "mlu"):
            raise ValueError("points and parameters must share the CPU or MLU device")
        count = x.shape[0]
        padding = -count % BATCH_GRANULARITY
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = F.pad(x, (0, 0, 0, padding)) if padding else x
            _, frac, ids = self.coordinates(x.float().contiguous())
            rows = self.params.view(-1, 2).index_select(0, ids.reshape(-1).long())
            rows = rows.view(x.shape[0], 16, 8, 2)
            factors = torch.where(
                self.corners.bool(), frac[:, :, None, :], 1.0 - frac[:, :, None, :]
            )
            weights = (factors[..., 0] * factors[..., 1]) * factors[..., 2]
            out = torch.zeros_like(rows[:, :, 0])
            for corner in range(8):
                out = torch.addcmul(
                    out, weights[:, :, corner, None], rows[:, :, corner]
                )
            return out.reshape(x.shape[0], 32)[:count]
