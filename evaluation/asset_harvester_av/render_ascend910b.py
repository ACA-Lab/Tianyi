"""Project and composite the held-out AV views on CPU."""

import ctypes

import numpy as np
import torch


def normalize(vector):
    return vector / np.sqrt(np.maximum(np.sum(vector * vector), 1e-20))


def orbit_camera(elevation, azimuth, radius):
    el, az = np.deg2rad([elevation, azimuth])
    position = np.array(
        [
            radius * np.cos(el) * np.sin(az),
            -radius * np.sin(el),
            radius * np.cos(el) * np.cos(az),
        ],
        dtype=np.float32,
    )
    z = normalize(position)
    x = normalize(np.cross(np.array([0, 1, 0], dtype=np.float32), z))
    y = normalize(np.cross(z, x))
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :] = np.stack([x, y, z, position], axis=1)
    return pose


def rasterization(
    *,
    means,
    quats,
    scales,
    opacities,
    colors,
    viewmats,
    Ks,
    width,
    height,
    near_plane,
    far_plane,
    packed,
    backgrounds,
    render_mode,
):
    if packed or render_mode != "RGB+ED" or len(viewmats) != 1:
        raise ValueError("Expected one unpacked RGB+ED view")
    count = len(means)
    inputs = [means, quats, scales, opacities, colors, viewmats, Ks, backgrounds]
    sizes = [count * 3, count * 4, count * 3, count, count * 3, 16, 9, 3]
    for tensor, size in zip(inputs, sizes, strict=True):
        if (
            tensor.device.type != "cpu"
            or tensor.dtype != torch.float32
            or tensor.numel() != size
        ):
            raise ValueError("Expected FP32 Gaussian and camera data on CPU")
    render = ctypes.CDLL("/opt/tianyi/asset-harvester/raster.so").render
    render.argtypes = [ctypes.c_int] * 3 + [ctypes.c_float] * 2 + [ctypes.c_void_p] * 10
    render.restype = ctypes.c_int
    images = torch.empty((1, height, width, 4), dtype=torch.float32)
    alphas = torch.empty((1, height, width, 1), dtype=torch.float32)
    buffers = [x.contiguous() for x in inputs] + [images, alphas]
    visible = render(
        count, width, height, near_plane, far_plane, *(x.data_ptr() for x in buffers)
    )
    if visible <= 0 or not images.isfinite().all() or not alphas.isfinite().all():
        raise ValueError("Invalid render at the reserved camera pose")
    return images, alphas, {}
