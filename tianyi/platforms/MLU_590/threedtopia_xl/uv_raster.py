"""MLU forward rasterization and interpolation for 3DTopia-XL's UV export.

The official call has clip-space XY, zero Z, unit W, one batch, and no gradient.
Pixel coverage and barycentric attributes remain on MLU. Only Python loop
counts and allocation sizes cross to the host.
"""

import torch


def _cross(ax, ay, bx, by):
    return ax * by - ay * bx


def rasterize(pos, tri, resolution):
    assert pos.device.type == tri.device.type == "mlu"
    assert pos.shape[0] == 1 and pos.shape[-1] == 4
    assert bool(torch.all(pos[..., 2] == 0)) and bool(torch.all(pos[..., 3] == 1))
    height, width = map(int, resolution)
    faces = tri.int()
    face_count = faces.shape[0]
    vertices = pos[0, :, :2].float()
    corners = vertices[faces]

    # Candidate triangles are tested only inside their pixel-space bounds.
    px = (corners[..., 0] + 1) * (width / 2) - 0.5
    py = (1 - corners[..., 1]) * (height / 2) - 0.5
    min_x = px.min(dim=1).values.floor().clamp(0, width - 1).int()
    max_x = px.max(dim=1).values.ceil().clamp(0, width - 1).int()
    min_y = py.min(dim=1).values.floor().clamp(0, height - 1).int()
    max_y = py.max(dim=1).values.ceil().clamp(0, height - 1).int()
    span_x = (max_x - min_x + 1).clamp_min(0)
    span_y = (max_y - min_y + 1).clamp_min(0)
    counts = span_x * span_y
    chosen = torch.full(
        (height * width,), face_count, dtype=torch.int32, device=pos.device
    )

    for start in range(0, face_count, 64):
        stop = min(start + 64, face_count)
        local_counts = counts[start:stop]
        total = int(local_counts.sum().item())
        if total == 0:
            continue
        face_local = torch.repeat_interleave(
            torch.arange(stop - start, device=pos.device, dtype=torch.int32),
            local_counts,
            output_size=total,
        ).int()
        prefix = torch.cat(
            (local_counts.new_zeros(1), local_counts.cumsum(0, dtype=torch.int32)[:-1])
        )
        offset = (
            torch.arange(total, device=pos.device, dtype=torch.int32)
            - prefix[face_local]
        ).int()
        face = face_local + start
        x = min_x[face] + offset % span_x[face]
        y = min_y[face] + offset // span_x[face]
        point_x = (2 * x.float() + 1) / width - 1
        point_y = 1 - (2 * y.float() + 1) / height
        a, b, c = (corners[face, i] for i in range(3))
        area = _cross(
            b[:, 0] - a[:, 0], b[:, 1] - a[:, 1], c[:, 0] - a[:, 0], c[:, 1] - a[:, 1]
        )
        safe_area = torch.where(area.abs() > 1e-12, area, torch.ones_like(area))
        w0 = (
            _cross(
                b[:, 0] - point_x,
                b[:, 1] - point_y,
                c[:, 0] - point_x,
                c[:, 1] - point_y,
            )
            / safe_area
        )
        w1 = (
            _cross(
                c[:, 0] - point_x,
                c[:, 1] - point_y,
                a[:, 0] - point_x,
                a[:, 1] - point_y,
            )
            / safe_area
        )
        w2 = 1 - w0 - w1
        covered = (area.abs() > 1e-12) & (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        pixel = y[covered] * width + x[covered]
        face_values = face[covered].int()
        chosen.scatter_reduce_(0, pixel, face_values, reduce="amin", include_self=True)

    valid = chosen < face_count
    safe_face = chosen.clamp(max=max(face_count - 1, 0))
    a, b, c = (corners[safe_face, i] for i in range(3))
    ys = torch.arange(height, device=pos.device, dtype=torch.int32).repeat_interleave(
        width
    )
    xs = torch.arange(width, device=pos.device, dtype=torch.int32).repeat(height)
    point_x = (2 * xs.float() + 1) / width - 1
    point_y = 1 - (2 * ys.float() + 1) / height
    area = _cross(
        b[:, 0] - a[:, 0], b[:, 1] - a[:, 1], c[:, 0] - a[:, 0], c[:, 1] - a[:, 1]
    )
    safe_area = torch.where(area.abs() > 1e-12, area, torch.ones_like(area))
    w0 = (
        _cross(
            b[:, 0] - point_x, b[:, 1] - point_y, c[:, 0] - point_x, c[:, 1] - point_y
        )
        / safe_area
    )
    w1 = (
        _cross(
            c[:, 0] - point_x, c[:, 1] - point_y, a[:, 0] - point_x, a[:, 1] - point_y
        )
        / safe_area
    )
    zeros = torch.zeros_like(w0)
    triangle_id = torch.where(valid, chosen + 1, torch.zeros_like(chosen)).float()
    rast = torch.stack(
        (
            torch.where(valid, w0, zeros),
            torch.where(valid, w1, zeros),
            zeros,
            triangle_id,
        ),
        dim=-1,
    ).reshape(1, height, width, 4)
    return rast, None


def interpolate(attr, rast, tri):
    assert attr.device.type == rast.device.type == tri.device.type == "mlu"
    assert attr.shape[0] == rast.shape[0] == 1
    height, width = rast.shape[1:3]
    face_count = tri.shape[0]
    face_id = rast[0, :, :, 3].reshape(-1).int() - 1
    valid = face_id >= 0
    safe_id = face_id.clamp(min=0, max=max(face_count - 1, 0))
    vertex_id = tri.int()[safe_id]
    values = attr[0][vertex_id]
    w0 = rast[0, :, :, 0].reshape(-1)
    w1 = rast[0, :, :, 1].reshape(-1)
    w2 = 1 - w0 - w1
    out = (
        values[:, 0] * w0[:, None]
        + values[:, 1] * w1[:, None]
        + values[:, 2] * w2[:, None]
    )
    out = torch.where(valid[:, None], out, torch.zeros_like(out))
    return out.reshape(1, height, width, attr.shape[-1]), None
