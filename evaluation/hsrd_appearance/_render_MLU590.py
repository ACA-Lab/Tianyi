"""CPU forward port of diff-gaussian-rasterization at 8829d14f for LHM evaluation."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image

from ._render import VIEWS


def load_ply(path: Path) -> np.ndarray:
    payload = path.read_bytes()
    marker = b"end_header\n"
    header_end = payload.index(marker) + len(marker)
    header = payload[:header_end].decode("ascii").splitlines()
    vertex_count = int(
        next(line.split()[2] for line in header if line.startswith("element vertex "))
    )
    floats = np.frombuffer(payload[header_end:], dtype="<f4").copy()
    if floats.size != vertex_count * 17:
        raise ValueError(
            f"unexpected PLY payload floats: {floats.size} != {vertex_count * 17}"
        )
    vertices = floats.reshape(vertex_count, 17)
    if not np.isfinite(vertices).all():
        raise ValueError("PLY contains non-finite values")
    return vertices


def quaternion_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q.T
    return np.stack(
        [
            np.stack(
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                axis=-1,
            ),
            np.stack(
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                axis=-1,
            ),
            np.stack(
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
                axis=-1,
            ),
        ],
        axis=-2,
    )


def look_at(position: np.ndarray, target: np.ndarray) -> np.ndarray:
    forward = target - position
    forward = forward / np.linalg.norm(forward)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(world_up, forward)
    right = right / np.linalg.norm(right)
    up = np.cross(forward, right)
    up = up / np.linalg.norm(up)
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, 0] = right
    c2w[:3, 1] = up
    c2w[:3, 2] = forward
    c2w[:3, 3] = position
    return np.linalg.inv(c2w)


def render_view(
    vertices: np.ndarray,
    position: np.ndarray,
    target: np.ndarray,
    size: int,
    fov_degrees: float,
    *,
    native_checkpoint: bool = False,
) -> np.ndarray:
    xyz = vertices[:, :3].astype(np.float32)
    opacity = (
        1.0 / (1.0 + np.exp(-np.clip(vertices[:, 9].astype(np.float32), -80, 80)))
    ).astype(np.float32)
    scales = np.exp(vertices[:, 10:13].astype(np.float32)).astype(np.float32)
    rotations = quaternion_to_matrix(vertices[:, 13:17].astype(np.float32)).astype(
        np.float32
    )
    # computeColorFromSH: SH_C0 * sh[0] + 0.5, followed by max(result, 0).
    colors = np.maximum(
        vertices[:, 6:9].astype(np.float32) * np.float32(0.28209479177387814)
        + np.float32(0.5),
        0,
    )

    w2c = look_at(position.astype(np.float64), target.astype(np.float64)).astype(
        np.float32
    )
    camera = (xyz @ w2c[:3, :3].T + w2c[:3, 3]).astype(np.float32)
    z = camera[:, 2]
    keep = z > np.float32(0.2)
    order = np.argsort(z, kind="stable")  # front to back, matching float depth keys
    transmittance = np.ones((size, size), dtype=np.float32)
    canvas = np.zeros((size, size, 3), dtype=np.float32)
    tan = math.tan(math.radians(fov_degrees) * 0.5)
    focal = 0.5 * size / tan
    view_rotation = w2c[:3, :3]
    if native_checkpoint:
        view_rotation = view_rotation.T
        rotations = rotations.transpose(0, 2, 1)
    block = 16
    grid = (size + block - 1) // block

    for idx in order:
        if not keep[idx]:
            continue
        zc = z[idx]
        text_x = camera[idx, 0] / zc
        text_y = camera[idx, 1] / zc
        lim = np.float32(1.3) * np.float32(tan)
        t_x = np.minimum(lim, np.maximum(-lim, text_x)) * zc
        t_y = np.minimum(lim, np.maximum(-lim, text_y)) * zc
        rot = rotations[idx]
        scale_matrix = np.diag(scales[idx])
        m = scale_matrix @ rot
        cov3d = m.T @ m
        jac_full = np.array(
            [
                [focal / zc, 0.0, -(focal * t_x) / (zc * zc)],
                [0.0, focal / zc, -(focal * t_y) / (zc * zc)],
                [0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        tmat = view_rotation @ jac_full
        cov_full = tmat.T @ cov3d.T @ tmat
        cov = cov_full[:2, :2].astype(np.float32)
        cov[0, 0] += np.float32(0.3)
        cov[1, 1] += np.float32(0.3)
        det = np.float32(cov[0, 0] * cov[1, 1] - cov[0, 1] * cov[1, 0])
        if not np.isfinite(det) or det == 0:
            continue
        inv_det = np.float32(1.0) / det
        conic = np.array(
            [cov[1, 1] * inv_det, -cov[0, 1] * inv_det, cov[0, 0] * inv_det],
            dtype=np.float32,
        )
        mid = np.float32(0.5) * (cov[0, 0] + cov[1, 1])
        lambda1 = mid + np.sqrt(np.maximum(np.float32(0.1), mid * mid - det))
        lambda2 = mid - np.sqrt(np.maximum(np.float32(0.1), mid * mid - det))
        radius_f = np.float32(
            np.ceil(np.float32(3.0) * np.sqrt(np.maximum(lambda1, lambda2)))
        )
        ndc_x = camera[idx, 0] / (np.float32(tan) * zc)
        ndc_y = -camera[idx, 1] / (np.float32(tan) * zc)
        cx = np.float32((float(ndc_x) + 1.0) * size - 1.0) * np.float32(0.5)
        cy = np.float32((float(ndc_y) + 1.0) * size - 1.0) * np.float32(0.5)
        tile_x0 = min(grid, max(0, int((float(cx) - float(radius_f)) / block)))
        tile_y0 = min(grid, max(0, int((float(cy) - float(radius_f)) / block)))
        tile_x1 = min(
            grid, max(0, int((float(cx) + float(radius_f) + block - 1) / block))
        )
        tile_y1 = min(
            grid, max(0, int((float(cy) + float(radius_f) + block - 1) / block))
        )
        x0, x1 = tile_x0 * block, min(size, tile_x1 * block)
        y0, y1 = tile_y0 * block, min(size, tile_y1 * block)
        if x0 >= x1 or y0 >= y1:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        dx = cx - xx.astype(np.float32)
        dy = cy - yy.astype(np.float32)
        power = (
            -np.float32(0.5) * (conic[0] * dx * dx + conic[2] * dy * dy)
            - conic[1] * dx * dy
        )
        valid = power <= 0
        alpha = np.minimum(np.float32(0.99), opacity[idx] * np.exp(power)).astype(
            np.float32
        )
        pixel_t = transmittance[y0:y1, x0:x1]
        test_t = pixel_t * (np.float32(1.0) - alpha)
        active = (
            valid & (alpha >= np.float32(1.0 / 255.0)) & (test_t >= np.float32(0.0001))
        )
        if not active.any():
            continue
        weight = alpha[active] * pixel_t[active]
        region = canvas[y0:y1, x0:x1]
        region[active] += colors[idx][None, :] * weight[:, None]
        canvas[y0:y1, x0:x1] = region
        current_t = transmittance[y0:y1, x0:x1]
        current_t[active] = test_t[active]
        transmittance[y0:y1, x0:x1] = current_t

    canvas = canvas + transmittance[..., None]
    return np.round(np.clip(canvas, 0, 1) * 255).astype(np.uint8)


def render(ply, output, *, native_checkpoint=False):
    vertices = load_ply(ply)
    target = np.array([0.0, -0.43, 0.0], dtype=np.float64)
    output.mkdir(parents=True, exist_ok=True)
    for name, position in VIEWS.items():
        image = render_view(
            vertices,
            np.asarray(position),
            target,
            640,
            45.0,
            native_checkpoint=native_checkpoint,
        )
        Image.fromarray(image).save(output / f"{name}.png")
