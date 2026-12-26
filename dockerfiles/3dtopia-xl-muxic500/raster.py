"""Interpolate mesh positions on the CPU for 3DTopia's texture queries."""

import ctypes
from pathlib import Path

import numpy as np
import torch


def interpolate(height, width, uv, uv_faces, vertices, faces, device):
    xyz = np.zeros((height, width, 3), dtype=np.float32)
    mask = np.zeros((height, width), dtype=np.uint8)
    buffers = (
        np.ascontiguousarray(uv, np.float32),
        np.ascontiguousarray(uv_faces, np.int32),
        np.ascontiguousarray(vertices, np.float32),
        np.ascontiguousarray(faces, np.int64),
        xyz,
        mask,
    )
    raster = ctypes.CDLL(str(Path(__file__).with_name("uv_raster.so"))).raster
    raster.restype = None
    raster(
        height, width, len(faces), *(b.ctypes.data_as(ctypes.c_void_p) for b in buffers)
    )
    return torch.from_numpy(xyz).to(device), torch.from_numpy(mask).to(device)
