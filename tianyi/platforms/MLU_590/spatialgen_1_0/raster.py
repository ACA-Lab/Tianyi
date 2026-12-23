"""Project SpatialGen's colored point cloud onto each target camera."""

import math

import torch


def project(pose, points, intrinsic, height, width, radius):
    device = points.device
    scale = 2.0 / min(height, width)
    margin = radius / scale
    camera = intrinsic.to(device=device, dtype=torch.float32)
    # Keep subpixel positions in FP32 even when the denoiser uses TF32.
    matmul = torch.backends.mlu.matmul.allow_tf32
    convolution = torch.backends.cnnl.allow_tf32
    try:
        torch.backends.mlu.matmul.allow_tf32 = False
        torch.backends.cnnl.allow_tf32 = False
        view = torch.linalg.inv(pose)
        xyz = points[:, :3] @ view[:3, :3].T + view[:3, 3]
    finally:
        torch.backends.mlu.matmul.allow_tf32 = matmul
        torch.backends.cnnl.allow_tf32 = convolution

    order = torch.argsort(xyz[:, 2], stable=True)
    x, y, z = xyz[order].unbind(1)
    u = camera[0, 0] * x / z + camera[0, 2]
    v = camera[1, 1] * y / z + camera[1, 2]
    visible = (
        (z > 0)
        & (u > -margin)
        & (u < width + margin)
        & (v > -margin)
        & (v < height + margin)
    )
    return order[visible], u[visible], v[visible], z[visible]


def rasterize(pose, points, intrinsic, height, width, radius):
    device = points.device
    scale = 2.0 / min(height, width)
    ids, u, v, z = project(pose, points, intrinsic, height, width, radius)
    layers = 10
    indices = torch.full((height * width, layers), -1, device=device, dtype=torch.int64)
    depth = torch.full(indices.shape, -1.0, device=device, dtype=torch.float32)
    distances = torch.full_like(depth, -1.0)

    if len(ids):
        span = math.ceil(radius / scale)
        offsets = torch.arange(-span, span + 1, device=device, dtype=torch.int32)
        oy, ox = torch.meshgrid(offsets, offsets, indexing="ij")
        px = torch.floor(u - 0.5).int()[:, None] + ox.flatten()
        py = torch.floor(v - 0.5).int()[:, None] + oy.flatten()
        dx = (u[:, None] - (px.float() + 0.5)) * scale
        dy = (v[:, None] - (py.float() + 0.5)) * scale
        distance = dx * dx + dy * dy
        inside = (
            (px >= 0)
            & (px < width)
            & (py >= 0)
            & (py < height)
            & (distance < radius * radius)
        )
        pixels = (py * width + px)[inside]
        if len(pixels):
            # A stable sort keeps the nearest ten samples per pixel in depth order.
            order = torch.argsort(pixels, stable=True)
            pixels = pixels[order]
            seq = torch.arange(len(pixels), device=device, dtype=torch.int32)
            first = torch.cat(
                [
                    torch.ones(1, device=device, dtype=torch.bool),
                    pixels[1:] != pixels[:-1],
                ]
            )
            rank = (
                seq
                - torch.cummax(
                    torch.where(first, seq, torch.zeros_like(seq)), dim=0
                ).values
            )
            keep = rank < layers
            pixel, layer = pixels[keep].long(), rank[keep].long()
            indices[pixel, layer] = ids[:, None].expand_as(px)[inside][order][keep]
            depth[pixel, layer] = z[:, None].expand_as(px)[inside][order][keep]
            distances[pixel, layer] = distance[inside][order][keep]

    alpha = torch.where(
        indices >= 0, 1.0 - distances / (radius * radius), torch.zeros_like(distances)
    )
    transmission = torch.cumprod(
        torch.cat(
            [torch.ones((height * width, 1), device=device), 1.0 - alpha[:, :-1]], dim=1
        ),
        dim=1,
    )
    if len(points):
        colors = points[indices.clamp_min(0), 3:]
        rgb = (colors * (alpha * transmission)[:, :, None]).sum(dim=1)
    else:
        rgb = torch.zeros((height * width, 3), device=device)
    return rgb.reshape(height, width, 3).permute(2, 0, 1), depth[:, 0].reshape(
        1, height, width
    )


def torch3d_rasterize_points(
    cv_cam_poses_c2w,
    in_pointcloud,
    intrinsic,
    image_width=256,
    image_height=256,
    point_radius=0.01,
    device="mlu:0",
):
    views = [
        rasterize(
            pose, in_pointcloud, intrinsic, image_height, image_width, point_radius
        )
        for pose in cv_cam_poses_c2w
    ]
    colors, depths = zip(*views)
    return torch.stack(colors), torch.stack(depths)
