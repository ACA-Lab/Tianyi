"""The scoped gsplat v1.5.3 forward exports used by the original SHARP renderer."""

from .contract import CameraModelType
from .projection import projection_ewa_3dgs_fused_fwd
from .raster import rasterize_to_pixels_3dgs_fwd
from .tiles import intersect_offset, intersect_tile

PINHOLE = CameraModelType.PINHOLE  # pybind11 export_values() ABI in the released wheel.

__all__ = [
    "CameraModelType",
    "PINHOLE",
    "projection_ewa_3dgs_fused_fwd",
    "intersect_tile",
    "intersect_offset",
    "rasterize_to_pixels_3dgs_fwd",
]
