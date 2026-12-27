"""CPU forward projection for LGM, following diff-gaussian-rasterization 8829d14f.

See dockerfiles/ascend910b/LGM_RASTER_LICENSE.md for the research-use license.
"""

import ctypes

import numpy as np
import torch


def rotation_matrix(quaternions):
    w, x, y, z = quaternions.T
    return np.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ],
        axis=1,
    ).reshape(-1, 3, 3)


def project(splats, view, view_projection, size, tangent):
    # LGM passes transposed camera matrices for row-vector multiplication.
    points = np.column_stack((splats[:, :3], np.ones(len(splats), dtype=np.float32)))
    xyz = (points @ view)[:, :3]
    clip = points @ view_projection
    order = np.argsort(xyz[:, 2], kind="stable")
    visible = order[xyz[order, 2] > 0.2]
    xyz, clip, splats = xyz[visible], clip[visible], splats[visible]
    center = ((clip[:, :2] / (clip[:, 3:] + 1e-7) + 1) * size - 1) * 0.5

    focal = np.float32(size / (2 * tangent))
    limit = np.float32(1.3 * tangent)
    slope = (xyz[:, :2] / xyz[:, 2:]).clip(-limit, limit)
    jacobian = (view[:3, :2].T[None] - slope[:, :, None] * view[:3, 2]) * (
        focal / xyz[:, 2]
    )[:, None, None]
    axes = rotation_matrix(splats[:, 7:11]) * splats[:, None, 4:7]
    covariance = (
        jacobian @ (axes @ axes.transpose(0, 2, 1)) @ jacobian.transpose(0, 2, 1)
    )
    a = covariance[:, 0, 0] + 0.3
    b = covariance[:, 0, 1]
    c = covariance[:, 1, 1] + 0.3
    det = a * c - b * b
    mid = (a + c) * 0.5
    radius = np.ceil(3 * np.sqrt(mid + np.sqrt(np.maximum(0.1, mid * mid - det))))
    params = np.column_stack(
        (center, c / det, -b / det, a / det, splats[:, 3], radius, splats[:, 11:])
    )
    if not np.isfinite(params).all():
        raise ValueError("Non-finite projected Gaussian")
    return np.ascontiguousarray(params, dtype=np.float32)


class GaussianRenderer:
    def __init__(self, options):
        self.size = options.output_size
        if self.size <= 0 or self.size % 16:
            raise ValueError("The rasterizer requires whole 16-pixel tiles")
        self.tangent = np.tan(0.5 * np.deg2rad(options.fovy))
        self.blend = ctypes.CDLL("/opt/tianyi/lgm/blend.so").blend
        self.blend.argtypes = [
            np.ctypeslib.ndpointer(np.float32, ndim=2, flags="C_CONTIGUOUS"),
            ctypes.c_int,
            ctypes.c_int,
            np.ctypeslib.ndpointer(np.float32, ndim=3, flags="C_CONTIGUOUS"),
        ]
        self.blend.restype = None

    def render(self, gaussians, cam_view, cam_view_proj, cam_pos):
        if (
            gaussians.ndim != 3
            or gaussians.shape[0] != 1
            or gaussians.shape[-1] != 14
            or cam_view.shape != (1, 1, 4, 4)
        ):
            raise ValueError("Expected one LGM scene and one held-out camera")
        params = project(
            gaussians[0].numpy(),
            cam_view[0, 0].numpy(),
            cam_view_proj[0, 0].numpy(),
            self.size,
            self.tangent,
        )
        rgb = np.zeros((self.size, self.size, 3), dtype=np.float32)
        self.blend(params, len(params), self.size, rgb)
        return {"image": torch.from_numpy(rgb).permute(2, 0, 1)[None, None].clamp(0, 1)}
