"""Project a pinhole source onto the author's green equirectangular canvas."""

from types import SimpleNamespace

import numpy as np
import torch
from comfyui_pano_suite.core.math import (
    camera_basis,
    ray_directions,
    unit_float_tensor,
    vfov_from_hfov,
)
from comfyui_pano_suite.core.render import Projection, _shoot_sticker
from PIL import Image


def project_image(image, camera, size):
    hfov = camera["horizontal_fov_deg"]
    yaw, pitch, roll = camera["yaw_deg"], camera["pitch_deg"], camera["roll_deg"]
    basis = camera_basis(yaw, pitch, roll, dtype=np.float64)
    device = torch.device("cpu")
    rays = ray_directions(*basis, Projection.erp(*size, coverage=360), device)
    source = unit_float_tensor(np.asarray(image, dtype=np.uint8), device)
    alpha = torch.ones((*source.shape[:2], 1), dtype=torch.float32)
    texture = torch.cat([source * alpha, alpha], dim=-1)
    item = {
        "sticker": {
            "yaw_deg": yaw,
            "pitch_deg": pitch,
            "roll_deg": roll,
            "hFOV_deg": hfov,
            "curve": 1.0,
            "opacity": 1.0,
        },
        "source": SimpleNamespace(crop={"x0": 0.0, "y0": 0.0, "x1": 1.0, "y1": 1.0}),
        "vfov": vfov_from_hfov(hfov, image.width, image.height, curve=1.0),
    }
    layer = _shoot_sticker(texture, {}, item, rays)
    background = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32)
    rgb = layer[..., :3] + background * (1.0 - layer[..., 3:4])
    pixels = np.rint(rgb.clamp(0.0, 1.0).numpy() * 255.0).astype(np.uint8)
    return Image.fromarray(pixels)
