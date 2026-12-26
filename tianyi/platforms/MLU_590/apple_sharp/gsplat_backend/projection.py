"""Dense PINHOLE projection from gsplat 1.5.3 ProjectionEWA3DGSFused.cu and Utils.cuh."""

import torch

from .contract import ALPHA_THRESHOLD, CameraModelType, check_tensors


def _rotation(quats):
    q = quats * torch.rsqrt(quats.square().sum(dim=-1, keepdim=True))
    w, x, y, z = q.unbind(dim=-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ),
        dim=-1,
    ).reshape(q.shape[:-1] + (3, 3))


def _project_pinhole(means_camera, covariances_camera, intrinsics, z, width, height):
    x, y, _ = means_camera.unbind(dim=-1)
    fx, fy = intrinsics[..., 0, 0, None], intrinsics[..., 1, 1, None]
    cx, cy = intrinsics[..., 0, 2, None], intrinsics[..., 1, 2, None]
    invz = z.reciprocal()
    invz2 = invz * invz
    fov_x, fov_y = (0.5 * width) / fx, (0.5 * height) / fy
    dx = (x * invz).clamp(
        min=-(cx / fx + 0.3 * fov_x), max=(width - cx) / fx + 0.3 * fov_x
    )
    dy = (y * invz).clamp(
        min=-(cy / fy + 0.3 * fov_y), max=(height - cy) / fy + 0.3 * fov_y
    )
    zero = torch.zeros_like(z)
    jacobian = torch.stack(
        (
            fx * invz,
            zero,
            -fx * (z * dx) * invz2,
            zero,
            fy * invz,
            -fy * (z * dy) * invz2,
        ),
        dim=-1,
    )
    jacobian = jacobian.reshape(z.shape + (2, 3))
    cov2d = (jacobian @ covariances_camera) @ jacobian.transpose(-1, -2)
    means2d = torch.stack((fx * x * invz + cx, fy * y * invz + cy), dim=-1)
    return means2d, cov2d


@torch.no_grad()
def projection_ewa_3dgs_fused_fwd(
    means,
    covars,
    quats,
    scales,
    opacities,
    viewmats,
    Ks,
    width,
    height,
    eps2d,
    near_plane,
    far_plane,
    radius_clip,
    calc_compensations,
    camera_model,
):
    if (
        camera_model != CameraModelType.PINHOLE
        or covars is not None
        or calc_compensations
    ):
        raise ValueError(
            "This port covers dense PINHOLE quaternion/scale projection in classic mode"
        )
    if means.ndim < 2 or viewmats.ndim != means.ndim + 1 or width <= 0 or height <= 0:
        raise ValueError("Invalid projection shape or image dimensions")
    prefix = means.shape[:-2]
    n, cameras = means.shape[-2], viewmats.shape[-3]
    f32 = torch.float32
    check_tensors(
        means,
        (
            ("means", means, f32, prefix + (n, 3)),
            ("quaternions", quats, f32, prefix + (n, 4)),
            ("scales", scales, f32, prefix + (n, 3)),
            ("viewmats", viewmats, f32, prefix + (cameras, 4, 4)),
            ("intrinsics", Ks, f32, prefix + (cameras, 3, 3)),
        ),
    )
    if opacities is not None:
        check_tensors(means, (("opacities", opacities, f32, prefix + (n,)),))
    if means.device.type == "mlu" and torch.backends.mlu.matmul.allow_tf32:
        raise RuntimeError(
            "The frozen FP32 projection requires MLU matmul TF32 disabled"
        )

    rotation = viewmats[..., :3, :3]
    translation = viewmats[..., :3, 3]
    means_camera = (means.unsqueeze(-3) @ rotation.transpose(-1, -2)) + translation[
        ..., None, :
    ]
    depth = means_camera[..., 2]
    valid_depth = (depth >= near_plane) & (depth <= far_plane)
    safe_depth = torch.where(valid_depth, depth, 1.0)

    m = _rotation(quats) * scales[..., None, :]
    covariance = m @ m.transpose(-1, -2)
    r = rotation.unsqueeze(-3)
    covariance_camera = (r @ covariance.unsqueeze(-4)) @ r.transpose(-1, -2)
    means2d, cov2d = _project_pinhole(
        means_camera, covariance_camera, Ks, safe_depth, width, height
    )

    xx, yy = cov2d[..., 0, 0] + eps2d, cov2d[..., 1, 1] + eps2d
    xy, yx = cov2d[..., 0, 1], cov2d[..., 1, 0]
    det = xx * yy - xy * yx
    valid_det = det > 0
    invdet = torch.where(valid_det, det, 1.0).reciprocal()
    # GLM indexes columns first. CUDA stores covar2d_inv[0][1].
    conics = torch.stack((yy * invdet, -yx * invdet, xx * invdet), dim=-1)

    if opacities is None:
        extend = torch.full_like(depth, 3.33)
        valid_opacity = True
    else:
        opacity = opacities.unsqueeze(-2)
        valid_opacity = opacity >= ALPHA_THRESHOLD
        ratio = torch.where(valid_opacity, opacity / ALPHA_THRESHOLD, 1.0)
        extend = (2.0 * ratio.log()).sqrt().clamp(max=3.33)
    rx = (extend * xx.sqrt()).ceil()
    ry = (extend * yy.sqrt()).ceil()
    mx, my = means2d.unbind(dim=-1)
    valid = (
        valid_depth
        & valid_det
        & valid_opacity
        & ((rx > radius_clip) | (ry > radius_clip))
        & (mx + rx > 0)
        & (mx - rx < width)
        & (my + ry > 0)
        & (my - ry < height)
    )

    # The native CUDA kernel writes only radii for rejected Gaussians.
    # Give those unconsumed values a deterministic zero instead of exposing uninitialized storage.
    radii = torch.where(valid[..., None], torch.stack((rx, ry), dim=-1), 0).to(
        torch.int32
    )
    return (
        radii,
        torch.where(valid[..., None], means2d, 0),
        torch.where(valid, depth, 0),
        torch.where(valid[..., None], conics, 0),
        None,
    )
