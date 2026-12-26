"""Render the four archived 640-pixel views of the canonical LHM splats."""

import math

import numpy as np
import torch
from PIL import Image

VIEWS = {
    "front": (0.0, 0.0, 3.15),
    "left": (3.15, 0.0, 0.0),
    "back": (0.0, 0.0, -3.15),
    "three_quarter": (2.2, 0.25, 2.25),
}


def render(ply, output):
    from diff_gaussian_rasterization import (
        GaussianRasterizationSettings,
        GaussianRasterizer,
    )

    data = ply.read_bytes().split(b"end_header\n", 1)[1]
    points = np.frombuffer(data, dtype="<f4").reshape(-1, 17).copy()
    if points.shape != (40000, 17) or not np.isfinite(points).all():
        raise ValueError("Expected 40,000 finite canonical Gaussian records")
    xyz = torch.tensor(points[:, :3], device="cuda:0")
    opacity = torch.tensor(
        1 / (1 + np.exp(-np.clip(points[:, 9], -80, 80))), device="cuda:0"
    ).reshape(-1, 1)
    scales = torch.tensor(np.exp(points[:, 10:13]), device="cuda:0")
    rotations = torch.tensor(points[:, 13:17], device="cuda:0")
    harmonics = torch.tensor(points[:, 6:9], device="cuda:0").reshape(-1, 1, 3)
    tan = math.tan(math.radians(45) / 2)
    projection = torch.zeros((4, 4), device="cuda:0")
    near, far = 0.01, 100.0
    projection[0, 0], projection[1, 1] = 1 / tan, -1 / tan
    projection[2, 2], projection[3, 2], projection[2, 3] = (
        far / (far - near),
        1,
        -far * near / (far - near),
    )
    target = np.array([0.0, -0.43, 0.0], dtype=np.float32)
    output.mkdir(parents=True, exist_ok=True)
    for name, eye in VIEWS.items():
        position = np.asarray(eye, dtype=np.float32)
        forward = target - position
        forward /= np.linalg.norm(forward)
        right = np.cross(np.array([0, 1, 0], dtype=np.float32), forward)
        right /= np.linalg.norm(right)
        up = np.cross(forward, right)
        up /= np.linalg.norm(up)
        camera = np.eye(4, dtype=np.float32)
        camera[:3] = np.stack([right, up, forward, position], axis=1)
        view = torch.tensor(np.linalg.inv(camera), device="cuda:0").T.contiguous()
        full = view.unsqueeze(0).bmm(projection.T.contiguous().unsqueeze(0)).squeeze(0)
        settings = GaussianRasterizationSettings(
            image_height=640,
            image_width=640,
            tanfovx=tan,
            tanfovy=tan,
            bg=torch.ones(3, device="cuda:0"),
            scale_modifier=1.0,
            viewmatrix=view,
            projmatrix=full,
            sh_degree=0,
            campos=torch.linalg.inv(view)[3, :3],
            prefiltered=False,
            debug=False,
        )
        image, _, _, _ = GaussianRasterizer(raster_settings=settings)(
            means3D=xyz,
            means2D=torch.zeros_like(xyz, requires_grad=True),
            shs=harmonics,
            colors_precomp=None,
            opacities=opacity,
            scales=scales,
            rotations=rotations,
            cov3D_precomp=None,
        )
        pixels = (
            (image.clamp(0, 1).permute(1, 2, 0).detach().cpu().numpy() * 255)
            .round()
            .astype(np.uint8)
        )
        Image.fromarray(pixels).save(output / f"{name}.png")
