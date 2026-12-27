"""Project pixelSplat Gaussians for dcharatan's modified rasterizer (1250c420).

See dockerfiles/ascend910b/LGM_RASTER_LICENSE.md for the research-use license.
"""

import ctypes
from types import SimpleNamespace

import numpy as np
import torch

GaussianRasterizationSettings = SimpleNamespace


def color(xyz, sh):
    # The CUDA kernel uses orders 0 to 3 even when the encoder emits 25 coefficients.
    x, y, z = (xyz / np.linalg.norm(xyz, axis=1, keepdims=True)).T
    xx, yy, zz = x * x, y * y, z * z
    basis = np.column_stack(
        (
            np.full_like(x, 0.28209479177387814),
            -0.4886025119029199 * x,
            0.4886025119029199 * y,
            -0.4886025119029199 * z,
            1.0925484305920792 * z * x,
            -1.0925484305920792 * x * y,
            0.31539156525252005 * (2 * yy - zz - xx),
            -1.0925484305920792 * z * y,
            0.5462742152960396 * (zz - xx),
            -0.5900435899266435 * x * (3 * zz - xx),
            2.890611442640554 * z * x * y,
            -0.4570457994644658 * x * (4 * yy - zz - xx),
            0.3731763325901154 * y * (2 * yy - 3 * zz - 3 * xx),
            -0.4570457994644658 * z * (4 * yy - zz - xx),
            1.445305721320277 * z * (zz - xx),
            -0.5900435899266435 * z * (zz - 3 * xx),
        )
    )
    return np.maximum(0.5 + np.einsum("ni,nic->nc", basis, sh[:, :16]), 0)


class GaussianRasterizer:
    def __init__(self, settings):
        self.settings = settings
        self.blend = ctypes.CDLL("/opt/tianyi/lgm/blend.so").blend_black
        self.blend.argtypes = [
            np.ctypeslib.ndpointer(np.float32, ndim=2, flags="C_CONTIGUOUS"),
            ctypes.c_int,
            ctypes.c_int,
            np.ctypeslib.ndpointer(np.float32, ndim=3, flags="C_CONTIGUOUS"),
        ]
        self.blend.restype = None

    def __call__(
        self, *, means3D, means2D, shs, colors_precomp, opacities, cov3D_precomp
    ):
        settings = self.settings
        if (
            settings.sh_degree != 4
            or (settings.image_width, settings.image_height) != (256, 256)
            or torch.count_nonzero(settings.bg)
        ):
            raise ValueError(
                "Expected a 256px view with degree-4 harmonics and a black background"
            )
        width = settings.image_width
        points = np.column_stack((means3D.numpy(), np.ones(len(means3D), np.float32)))
        view = settings.viewmatrix.numpy()
        xyz = (points @ view)[:, :3]
        order = np.argsort(xyz[:, 2], kind="stable")
        alpha = opacities.numpy().reshape(-1)
        order = order[(xyz[order, 2] > 0.2) & (alpha[order] >= 1 / 255)]
        xyz, points = xyz[order], points[order]
        clip = points @ settings.projmatrix.numpy()
        center = ((clip[:, :2] / (clip[:, 3:] + 1e-7) + 1) * width - 1) * 0.5
        tangent = np.array([settings.tanfovx, settings.tanfovy], np.float32)
        slope = (xyz[:, :2] / xyz[:, 2:]).clip(-1.3 * tangent, 1.3 * tangent)
        jacobian = (view[:3, :2].T[None] - slope[:, :, None] * view[:3, 2]) * (
            width / (2 * tangent) / xyz[:, 2:]
        )[:, :, None]
        cov3 = cov3D_precomp.numpy()[order][:, [0, 1, 2, 1, 3, 4, 2, 4, 5]].reshape(
            -1, 3, 3
        )
        cov = jacobian @ cov3 @ jacobian.transpose(0, 2, 1)
        a, b, c = cov[:, 0, 0] + 0.3, cov[:, 0, 1], cov[:, 1, 1] + 0.3
        det = a * c - b * b
        mid = (a + c) * 0.5
        radius = np.ceil(3 * np.sqrt(mid + np.sqrt(np.maximum(0.1, mid * mid - det))))
        visible = (
            (det != 0)
            & (center + radius[:, None] >= -15).all(1)
            & (center - radius[:, None] < width).all(1)
        )
        rgb = color(
            points[visible, :3] - settings.campos.numpy(), shs.numpy()[order[visible]]
        )
        params = np.column_stack((center, c, -b, a, alpha[order], radius))[visible]
        params[:, 2:5] /= det[visible, None]
        params = np.ascontiguousarray(np.column_stack((params, rgb)), dtype=np.float32)
        if not np.isfinite(params).all():
            raise ValueError("Non-finite projected Gaussian")
        result = np.zeros((width, width, 3), dtype=np.float32)
        self.blend(params, len(params), width, result)
        return torch.from_numpy(result).permute(2, 0, 1), None
