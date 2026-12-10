"""Local device bridge for the original CPU texture_baker implementation.

Only tensor placement changes. The rasterize/interpolate formulas, 512 bake
resolution, mask rule and attribute dtype stay in the original source.
"""

from __future__ import annotations

import torch
from texture_baker import TextureBaker


class TextureBakerCPUBridge(TextureBaker):
    def _cpu_float32(self, value: torch.Tensor, name: str) -> torch.Tensor:
        if value.dtype != torch.float32:
            raise TypeError(f"{name} must stay float32, got {value.dtype}")
        return value.detach().to(device="cpu", dtype=torch.float32).contiguous()

    def rasterize(self, uv, face_indices, bake_resolution):
        original_device = uv.device
        uv_cpu = self._cpu_float32(uv, "uv")
        indices_cpu = (
            face_indices.detach().to(device="cpu", dtype=torch.int32).contiguous()
        )
        rast = super().rasterize(uv_cpu, indices_cpu, bake_resolution)
        return rast.to(device=original_device)

    def interpolate(self, attr, rast, face_indices, *args, **kwargs):
        original_device = attr.device
        attr_cpu = self._cpu_float32(attr, "attr")
        rast_cpu = self._cpu_float32(rast, "rast")
        indices_cpu = (
            face_indices.detach().to(device="cpu", dtype=torch.int32).contiguous()
        )
        out = super().interpolate(attr_cpu, rast_cpu, indices_cpu)
        return out.to(device=original_device)
