"""The pinhole, unpacked, FP32 RGB+ED forward used by Asset Harvester."""

import math

import torch

from .projection import _persp_proj, _world_to_cam


def _project(
    means, quats, scales, opacities, viewmats, Ks, width, height, near_plane, far_plane
):
    # Utils.cuh normalizes WXYZ without an epsilon floor.
    w, x, y, z = (quats * torch.rsqrt(quats.square().sum(-1, keepdim=True))).unbind(-1)
    rotation = torch.stack(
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
    ).reshape(-1, 3, 3)
    scaled = rotation * scales[:, None, :]
    covars = scaled @ scaled.transpose(-1, -2)
    camera, cov_camera = _world_to_cam(means, covars, viewmats)
    uv, cov = _persp_proj(camera, cov_camera, Ks, width, height)
    depth = camera[..., 2]
    xx = cov[..., 0, 0] + 0.3
    yy = cov[..., 1, 1] + 0.3
    xy = cov[..., 0, 1]
    yx = cov[..., 1, 0]
    det = xx * yy - xy * yx
    # CUDA returns before inversion for nonpositive determinants.
    denom = torch.where(det > 0, det, torch.ones_like(det))
    # GLM mat2 inverse [0][1] is the lower off-diagonal element.
    conic = torch.stack((yy, -yx, xx), dim=-1) / denom[..., None]
    threshold = 1.0 / 255.0
    extend = torch.sqrt(
        (2.0 * torch.log(opacities / threshold)).clamp_min(0)
    ).clamp_max(3.33)
    rx = torch.ceil(extend * torch.sqrt(xx))
    ry = torch.ceil(extend * torch.sqrt(yy))
    valid = (
        (depth >= near_plane)
        & (depth <= far_plane)
        & (det > 0)
        & (opacities >= threshold)
        & ((rx > 0) | (ry > 0))
    )
    valid = (
        valid
        & (uv[..., 0] + rx > 0)
        & (uv[..., 0] - rx < width)
        & (uv[..., 1] + ry > 0)
        & (uv[..., 1] - ry < height)
    )
    radius = torch.stack((rx, ry), dim=-1)
    return uv, torch.where(valid[..., None], radius, 0).to(torch.int32), depth, conic


def _raster_camera(uv, radii, depth, conic, opacities, colors, bg, width, height):
    tile_size = 16
    cols, rows = math.ceil(width / tile_size), math.ceil(height / tile_size)
    lower = ((uv - radii) / tile_size).floor()
    upper = ((uv + radii) / tile_size).ceil()
    valid = (radii > 0).all(-1)
    # Positive float depths. Stable order resolves equal tile/depth keys by input index.
    order = torch.argsort(depth, stable=True)
    lower = lower[order]
    upper = upper[order]
    valid = valid[order]
    rgbd = colors.new_empty((height, width, 4))
    alpha_map = colors.new_empty((height, width, 1))
    channels = torch.cat((colors, depth[:, None]), dim=-1)
    background = torch.cat((bg, bg.new_zeros((1,))))
    for ty in range(rows):
        for tx in range(cols):
            x0 = tx * tile_size
            y0 = ty * tile_size
            w = min(tile_size, width - x0)
            h = min(tile_size, height - y0)
            active = (
                valid
                & (lower[:, 0] <= tx)
                & (upper[:, 0] > tx)
                & (lower[:, 1] <= ty)
                & (upper[:, 1] > ty)
            )
            ids = order[torch.nonzero(active, as_tuple=True)[0]]
            target = rgbd[y0 : y0 + h, x0 : x0 + w]
            alpha_target = alpha_map[y0 : y0 + h, x0 : x0 + w]
            if ids.numel() == 0:
                target[:] = background
                alpha_target.zero_()
                continue
            ys = torch.arange(y0, y0 + h, dtype=uv.dtype, device=uv.device) + 0.5
            xs = torch.arange(x0, x0 + w, dtype=uv.dtype, device=uv.device) + 0.5
            py, px = torch.meshgrid(ys, xs, indexing="ij")
            dx = uv[ids, 0, None] - px.flatten()[None, :]
            dy = uv[ids, 1, None] - py.flatten()[None, :]
            a, b, c = conic[ids].unbind(-1)
            sigma = (
                0.5 * (a[:, None] * dx.square() + c[:, None] * dy.square())
                + b[:, None] * dx * dy
            )
            alpha = (opacities[ids, None] * torch.exp(-sigma)).clamp_max(0.999)
            alpha = torch.where((sigma >= 0) & (alpha >= 1.0 / 255.0), alpha, 0.0)
            after = torch.cumprod(1.0 - alpha, dim=0)
            before = torch.cat((torch.ones_like(after[:1]), after[:-1]), dim=0)
            keep = after > 1.0e-4
            weight = alpha * before * keep
            remaining = torch.where(keep, after, 1.0).amin(dim=0)
            pixel = weight.T @ channels[ids] + remaining[:, None] * background
            opacity = 1.0 - remaining
            pixel[:, 3] = pixel[:, 3] / opacity.clamp_min(1.0e-10)
            target[:] = pixel.reshape(h, w, 4)
            alpha_target[:] = opacity.reshape(h, w, 1)
    return rgbd, alpha_map


def _forward(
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
    backgrounds,
):
    uv, radii, depth, conic = _project(
        means,
        quats,
        scales,
        opacities,
        viewmats,
        Ks,
        width,
        height,
        near_plane,
        far_plane,
    )
    frames = []
    alphas = []
    for i in range(len(viewmats)):
        frame, alpha = _raster_camera(
            uv[i],
            radii[i],
            depth[i],
            conic[i],
            opacities,
            colors,
            backgrounds[i],
            width,
            height,
        )
        frames.append(frame)
        alphas.append(alpha)
    return (
        torch.stack(frames),
        torch.stack(alphas),
        dict(means2d=uv, radii=radii, depths=depth, conics=conic),
    )


@torch.no_grad()
def rasterization(
    means,
    quats,
    scales,
    opacities,
    colors,
    viewmats,
    Ks,
    width,
    height,
    *,
    near_plane,
    far_plane,
    backgrounds,
    render_mode,
    packed,
):
    tensors = (means, quats, scales, opacities, colors, viewmats, Ks, backgrounds)
    n, v = len(means), len(viewmats)
    shapes = ((n, 3), (n, 4), (n, 3), (n,), (n, 3), (v, 4, 4), (v, 3, 3), (v, 3))
    if any(tuple(t.shape) != shape for t, shape in zip(tensors, shapes)):
        raise ValueError("Unexpected Gaussian rasterizer input shape")
    if (
        render_mode != "RGB+ED"
        or packed is not False
        or width <= 0
        or height <= 0
        or v < 1
    ):
        raise ValueError("Unsupported Gaussian raster settings")
    if means.device.type != "mlu" or any(
        t.device != means.device or t.dtype != torch.float32 for t in tensors
    ):
        raise ValueError("Gaussian rasterization requires FP32 tensors on the same MLU")
    return _forward(*tensors[:-1], width, height, near_plane, far_plane, backgrounds)
