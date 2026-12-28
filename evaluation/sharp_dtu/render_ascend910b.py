"""Render SHARP Gaussians on CPU using gsplat's classic RGB+D equations."""

import ctypes
from pathlib import Path
from typing import NamedTuple

import torch
from sharp.utils.color_space import linearRGB2sRGB

from evaluation.sharp_dtu.score import score


class Render(NamedTuple):
    color: torch.Tensor
    depth: torch.Tensor
    alpha: torch.Tensor


def covariance(scales, quaternions, rotation):
    w, x, y, z = torch.nn.functional.normalize(quaternions, dim=1).unbind(1)
    rows = [
        1 - 2 * (y * y + z * z),
        2 * (x * y - w * z),
        2 * (x * z + w * y),
        2 * (x * y + w * z),
        1 - 2 * (x * x + z * z),
        2 * (y * z - w * x),
        2 * (x * z - w * y),
        2 * (y * z + w * x),
        1 - 2 * (x * x + y * y),
    ]
    axes = torch.stack(rows, dim=1).view(-1, 3, 3) * scales[:, None]
    return rotation @ (axes @ axes.transpose(1, 2)) @ rotation.T


def project(scene, pose, intrinsics, width, height):
    means, scales, quaternions, colors, opacity = (tensor[0] for tensor in scene)
    rotation = pose[:3, :3]
    x, y, z = (means @ rotation.T + pose[:3, 3]).unbind(-1)
    keep = (z >= 0.01) & (z <= 1e10) & (opacity >= 1 / 255)
    x, y, z, opacity = (tensor[keep] for tensor in (x, y, z, opacity))
    cov = covariance(scales[keep], quaternions[keep], rotation)
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]
    inv = z.reciprocal()

    # Clamp the projection Jacobian outside the frustum, keeping the center unchanged.
    pad_x, pad_y = 0.3 * (0.5 * width / fx), 0.3 * (0.5 * height / fy)
    tx = z * (x * inv).clamp(-(cx / fx + pad_x), (width - cx) / fx + pad_x)
    ty = z * (y * inv).clamp(-(cy / fy + pad_y), (height - cy) / fy + pad_y)
    zeros = torch.zeros_like(x)
    jac = torch.stack(
        [
            fx * inv,
            zeros,
            -fx * tx * inv.square(),
            zeros,
            fy * inv,
            -fy * ty * inv.square(),
        ],
        1,
    ).view(-1, 2, 3)
    cov = jac @ cov @ jac.transpose(1, 2)
    det = cov[:, 0, 0] * cov[:, 1, 1] - cov[:, 0, 1] * cov[:, 1, 0]
    u, v = fx * x * inv + cx, fy * y * inv + cy
    extent = (2 * torch.log(opacity / (1 / 255))).sqrt().clamp_max(3.33)
    rx = (extent * cov[:, 0, 0].sqrt()).ceil()
    ry = (extent * cov[:, 1, 1].sqrt()).ceil()
    visible = (
        (det > 0)
        & (rx > 0)
        & (ry > 0)
        & (u + rx > 0)
        & (v + ry > 0)
        & (u - rx < width)
        & (v - ry < height)
    )
    return torch.stack(
        [
            u,
            v,
            z,
            cov[:, 1, 1] / det,
            -cov[:, 1, 0] / det,
            cov[:, 0, 0] / det,
            opacity,
            *colors[keep].unbind(1),
            rx,
            ry,
        ],
        dim=1,
    )[visible].contiguous()


def render(scene, pose, intrinsics, size, color_space):
    width, height = size
    splats = project(
        scene, torch.from_numpy(pose), torch.from_numpy(intrinsics), width, height
    )
    if (
        splats.dtype != torch.float32
        or splats.shape[1] != 12
        or not splats.isfinite().all()
    ):
        raise ValueError("Invalid SHARP splats")
    composite = ctypes.CDLL("/opt/tianyi/sharp/composite.so").composite
    composite.restype = None
    composite.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    output = torch.empty((1, 5, height, width), dtype=torch.float32)
    composite(splats.data_ptr(), len(splats), width, height, output.data_ptr())
    color, depth, alpha = output.split([3, 1, 1], dim=1)
    if color_space == "linearRGB":
        color = linearRGB2sRGB(color)
    return Render(color, depth / alpha.clamp_min(1e-8), alpha)


if __name__ == "__main__":
    torch.set_num_threads(4)
    score(Path("/outputs"), device="cpu", render_view=render)
