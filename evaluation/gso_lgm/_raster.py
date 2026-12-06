"""Float32 forward port of ashawkey/diff-gaussian-rasterization@8829d14f.

The camera inputs have the same row-major PyTorch layout used by LGM. The CUDA
kernel reads those buffers as column-major glm matrices; the transforms below
preserve that behavior. Only the inference forward pass is implemented.
"""

from __future__ import annotations

import numpy as np

SH_C0 = np.float32(0.28209479177387814)
BLOCK = 16


def quaternion_to_matrix(q: np.ndarray) -> np.ndarray:
    # The pinned kernel deliberately leaves the quaternion unnormalized.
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
    ).astype(np.float32)


def _transform(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    # CUDA indexes the contiguous torch matrix as a column-major glm matrix.
    return (points @ matrix[:3, :] + matrix[3, :]).astype(np.float32)


def _ndc_to_pixel(value: np.ndarray, size: int) -> np.ndarray:
    return (
        ((value + np.float32(1.0)) * np.float32(size) - np.float32(1.0))
        * np.float32(0.5)
    ).astype(np.float32)


def render_view(
    vertices: np.ndarray,
    viewmatrix: np.ndarray,
    projmatrix: np.ndarray,
    size: int,
    tanfov: float,
    background: tuple[float, float, float] = (1.0, 1.0, 1.0),
    colors_precomputed: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Render one view and return float RGB, float alpha, and diagnostics."""
    viewmatrix = np.asarray(viewmatrix, dtype=np.float32).reshape(4, 4)
    projmatrix = np.asarray(projmatrix, dtype=np.float32).reshape(4, 4)
    xyz = vertices[:, :3].astype(np.float32)
    opacity = (
        np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(vertices[:, 9], -80, 80)))
    ).astype(np.float32)
    scales = np.exp(vertices[:, 10:13].astype(np.float32)).astype(np.float32)
    rotations = quaternion_to_matrix(vertices[:, 13:17].astype(np.float32))
    if colors_precomputed is None:
        colors = np.maximum(
            vertices[:, 6:9].astype(np.float32) * SH_C0 + np.float32(0.5),
            np.float32(0.0),
        )
    else:
        colors = np.asarray(colors_precomputed, dtype=np.float32)
        if colors.shape != (len(vertices), 3):
            raise ValueError("precomputed colors must have shape [N,3]")

    p_view = _transform(xyz, viewmatrix)
    p_hom = _transform(xyz, projmatrix)
    p_proj = (p_hom[:, :3] / (p_hom[:, 3:4] + np.float32(1e-7))).astype(np.float32)
    keep = p_view[:, 2] > np.float32(0.2)
    order = np.argsort(p_view[:, 2], kind="stable")

    tanfov = np.float32(tanfov)
    focal_x = np.float32(size / (2.0 * float(tanfov)))
    focal_y = focal_x
    grid = (size + BLOCK - 1) // BLOCK
    transmittance = np.ones((size, size), dtype=np.float32)
    done = np.zeros((size, size), dtype=bool)
    canvas = np.zeros((size, size, 3), dtype=np.float32)
    visible = 0
    active_pixels = 0

    for idx in order:
        if not keep[idx]:
            continue
        zc = p_view[idx, 2]
        tx = (
            min(
                np.float32(1.3) * tanfov,
                max(-np.float32(1.3) * tanfov, p_view[idx, 0] / zc),
            )
            * zc
        )
        ty = (
            min(
                np.float32(1.3) * tanfov,
                max(-np.float32(1.3) * tanfov, p_view[idx, 1] / zc),
            )
            * zc
        )

        # This is the glm::mat3 J from computeCov2D, including its
        # column-major scalar constructor order.
        jac = np.array(
            [
                [focal_x / zc, 0.0, 0.0],
                [0.0, focal_y / zc, 0.0],
                [-(focal_x * tx) / (zc * zc), -(focal_y * ty) / (zc * zc), 0.0],
            ],
            dtype=np.float32,
        )
        covariance_3d = scales[idx][:, None] * rotations[idx]
        covariance_3d = covariance_3d.T @ covariance_3d
        transform = viewmatrix[:3, :3].astype(np.float32) @ jac
        covariance = (transform.T @ covariance_3d @ transform)[:2, :2].astype(
            np.float32
        )
        covariance[0, 0] += np.float32(0.3)
        covariance[1, 1] += np.float32(0.3)
        det = np.float32(
            covariance[0, 0] * covariance[1, 1] - covariance[0, 1] * covariance[1, 0]
        )
        if not np.isfinite(det) or det == 0:
            continue
        inv_det = np.float32(1.0) / det
        conic = np.array(
            [
                covariance[1, 1] * inv_det,
                -covariance[0, 1] * inv_det,
                covariance[0, 0] * inv_det,
            ],
            dtype=np.float32,
        )
        mid = np.float32(0.5) * (covariance[0, 0] + covariance[1, 1])
        eig_sqrt = np.sqrt(np.maximum(np.float32(0.1), mid * mid - det))
        radius = np.float32(
            np.ceil(
                np.float32(3.0) * np.sqrt(np.maximum(mid + eig_sqrt, mid - eig_sqrt))
            )
        )
        center_x = _ndc_to_pixel(p_proj[idx, 0], size)
        center_y = _ndc_to_pixel(p_proj[idx, 1], size)
        tile_x0 = min(grid, max(0, int((float(center_x) - float(radius)) / BLOCK)))
        tile_y0 = min(grid, max(0, int((float(center_y) - float(radius)) / BLOCK)))
        tile_x1 = min(
            grid, max(0, int((float(center_x) + float(radius) + BLOCK - 1) / BLOCK))
        )
        tile_y1 = min(
            grid, max(0, int((float(center_y) + float(radius) + BLOCK - 1) / BLOCK))
        )
        x0, x1 = tile_x0 * BLOCK, min(size, tile_x1 * BLOCK)
        y0, y1 = tile_y0 * BLOCK, min(size, tile_y1 * BLOCK)
        if x0 >= x1 or y0 >= y1:
            continue

        yy, xx = np.mgrid[y0:y1, x0:x1]
        dx = center_x - xx.astype(np.float32)
        dy = center_y - yy.astype(np.float32)
        power = (
            -np.float32(0.5) * (conic[0] * dx * dx + conic[2] * dy * dy)
            - conic[1] * dx * dy
        )
        alpha = np.minimum(np.float32(0.99), opacity[idx] * np.exp(power)).astype(
            np.float32
        )
        pixel_t = transmittance[y0:y1, x0:x1]
        test_t = pixel_t * (np.float32(1.0) - alpha)
        eligible = (
            (power <= 0) & (alpha >= np.float32(1.0 / 255.0)) & ~done[y0:y1, x0:x1]
        )
        terminal = eligible & (test_t < np.float32(0.0001))
        done[y0:y1, x0:x1] |= terminal
        active = eligible & ~terminal
        if not active.any():
            continue
        weight = alpha[active] * pixel_t[active]
        region = canvas[y0:y1, x0:x1]
        region[active] += colors[idx][None, :] * weight[:, None]
        canvas[y0:y1, x0:x1] = region
        pixel_t[active] = test_t[active]
        transmittance[y0:y1, x0:x1] = pixel_t
        visible += 1
        active_pixels += int(active.sum())

    bg = np.asarray(background, dtype=np.float32)
    image = np.clip(canvas + transmittance[..., None] * bg[None, None, :], 0, 1)
    alpha_out = np.clip(np.float32(1.0) - transmittance, 0, 1)
    stats = {
        "vertex_count": int(len(vertices)),
        "visible_gaussians": int(visible),
        "active_pixel_writes": int(active_pixels),
        "alpha_mean": float(alpha_out.mean()),
        "alpha_max": float(alpha_out.max()),
    }
    return image.astype(np.float32), alpha_out.astype(np.float32), stats


def vertices_from_activated(gaussians: np.ndarray) -> np.ndarray:
    """Convert in-memory LGM [N,14] values to the raw fields used by render_view."""
    gaussians = np.asarray(gaussians, dtype=np.float32)
    if gaussians.ndim != 2 or gaussians.shape[1] != 14:
        raise ValueError("activated Gaussian tensor must have shape [N,14]")
    vertices = np.zeros((len(gaussians), 17), dtype=np.float32)
    vertices[:, :3] = gaussians[:, :3]
    vertices[:, 6:9] = (gaussians[:, 11:14] - np.float32(0.5)) / SH_C0
    opacity = np.clip(gaussians[:, 3], np.float32(1e-6), np.float32(1 - 1e-6))
    vertices[:, 9] = np.log(opacity / (np.float32(1.0) - opacity))
    vertices[:, 10:13] = np.log(gaussians[:, 4:7] + np.float32(1e-8))
    vertices[:, 13:17] = gaussians[:, 7:11]
    return vertices
