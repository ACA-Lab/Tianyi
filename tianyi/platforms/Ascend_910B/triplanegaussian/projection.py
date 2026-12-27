"""Project TriplaneGaussian's point features without the PyTorch3D CUDA kernels."""

import torch


def grouping_operation(features, indices):
    batch, channels, _ = features.shape
    index = indices.long().view(batch, 1, -1).expand(-1, channels, -1)
    return features.gather(2, index).reshape(batch, channels, *indices.shape[1:])


def project(points, pose, intrinsic, size):
    # Convert the OpenCV camera to PyTorch3D's image axes (+x left, +y up).
    world_to_view = torch.inverse(pose)
    rotation = torch.eye(4, dtype=points.dtype)[None]
    rotation[:, :3, :3] = world_to_view[:, :3, :3].transpose(1, 2)
    rotation[:, :3, :2] *= -1
    translation = torch.eye(4, dtype=points.dtype)[None]
    translation[:, 3, :3] = world_to_view[:, :3, 3]
    translation[:, 3, :2] *= -1
    ones = torch.ones_like(points[..., :1])
    view = torch.cat((points, ones), dim=-1).bmm(rotation.bmm(translation))
    view = view[..., :3] / view[..., 3:]

    half = size / 2
    projection = points.new_zeros((1, 4, 4))
    focal = intrinsic[:, :2, :2].diagonal(dim1=1, dim2=2) / half
    projection[:, 0, 0], projection[:, 1, 1] = focal.unbind(-1)
    projection[:, 2, :2] = -(intrinsic[:, :2, 2] - half) / half
    projection[:, 2, 3] = projection[:, 3, 2] = 1
    screen = torch.cat((view, ones), dim=-1).bmm(projection)
    return torch.cat((screen[..., :2] / screen[..., 3:], view[..., 2:]), dim=-1)


def nearest_points(projected, size, radius):
    x, y, z = projected[0].unbind(-1)
    # Each disk has a radius below one pixel, so only four centers can be inside.
    x0 = ((1 - x) * (size / 2) - 0.5).floor().long()
    y0 = ((1 - y) * (size / 2) - 0.5).floor().long()
    px = torch.stack((x0, x0 + 1, x0, x0 + 1), dim=-1)
    py = torch.stack((y0, y0, y0 + 1, y0 + 1), dim=-1)
    dx = (2 * (size - 1 - px) + 1 - size) / size - x[:, None]
    dy = (2 * (size - 1 - py) + 1 - size) / size - y[:, None]
    inside = (
        (px >= 0)
        & (px < size)
        & (py >= 0)
        & (py < size)
        & (z[:, None] >= 0)
        & (dx.square() + dy.square() < radius**2)
    )
    sentinel = size * size
    pixels = torch.where(inside, py * size + px, sentinel).flatten()
    depths = z[:, None].expand_as(px).flatten()
    pixel_depth = z.new_full((sentinel + 1,), float("inf"))
    pixel_depth.scatter_reduce_(0, pixels, depths, reduce="amin")

    # PyTorch3D breaks equal-depth ties with the lowest point index.
    ids = torch.arange(x.numel())[:, None].expand_as(px).flatten()
    visible = inside.flatten() & (depths == pixel_depth.gather(0, pixels))
    candidates = torch.where(visible, ids, x.numel())
    nearest = ids.new_full((sentinel + 1,), x.numel())
    nearest.scatter_reduce_(0, pixels, candidates, reduce="amin")
    nearest = nearest[:-1]
    return torch.where(nearest == x.numel(), -1, nearest).view(1, size, size, 1)


def points_projection(
    points,
    c2ws,
    intrinsics,
    local_features,
    raster_point_radius=0.0075,
    raster_points_per_pixel=1,
    bin_size=0,
):
    batch, channels, height, width = local_features.shape
    if (
        batch != 1
        or height != width
        or raster_point_radius * width / 2 >= 1
        or raster_points_per_pixel != 1
        or bin_size != 0
    ):
        raise ValueError("Expected a single square feature map with subpixel disks")

    projected = project(
        points.cpu(),
        c2ws.transpose(0, 1).flatten(0, 1).cpu(),
        intrinsics.transpose(0, 1).flatten(0, 1).cpu(),
        width,
    )
    indices = nearest_points(projected, width, raster_point_radius).to(
        local_features.device
    )
    visible = indices > -1
    features = local_features.permute(0, 2, 3, 1).unsqueeze(-2)
    result = torch.zeros(points.shape[1], channels, device=local_features.device)
    result[indices[visible]] = features[visible]
    return result.unsqueeze(0)
