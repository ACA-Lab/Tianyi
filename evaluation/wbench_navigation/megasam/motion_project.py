import torch

HEIGHT, WIDTH, LANES = 42, 72, 256


def rotate(q, x):
    a, b, c, d = q
    x0, x1, x2 = x
    u = 2.0 * (b * x2 - c * x1)
    v = 2.0 * (c * x0 - a * x2)
    w = 2.0 * (a * x1 - b * x0)
    return (
        x0 + d * u + (b * w - c * v),
        x1 + d * v + (c * u - a * w),
        x2 + d * w + (a * v - b * u),
    )


def relative_pose(pi, pj, stereo):
    a, b, c, d = pi[3:]
    e, f, g, h = pj[3:]
    q = (
        -h * a + e * d - f * c + g * b,
        -h * b + f * d - g * a + e * c,
        -h * c + g * d - e * b + f * a,
        h * d + e * a + f * b + g * c,
    )
    t = tuple(p - r for p, r in zip(pj[:3], rotate(q, pi[:3]), strict=True))
    q = tuple(
        torch.where(stereo, torch.full_like(x, fallback), x)
        for x, fallback in zip(q, (0.0, 0.0, 0.0, 1.0), strict=True)
    )
    t = tuple(
        torch.where(stereo, torch.full_like(x, fallback), x)
        for x, fallback in zip(t, (-0.1, 0.0, 0.0), strict=True)
    )
    return t, q


def edge_jacobian(t, q, jj):
    a, b, c, d = q
    inverse = (-a, -b, -c, d)
    tx, ty, tz = t
    x, y, z = jj[:3]
    cross = (tz * y - ty * z, tx * z - tz * x, ty * x - tx * y)
    linear = rotate(inverse, jj[:3])
    angular = rotate(inverse, jj[3:])
    update = rotate(inverse, cross)
    ji = (
        *(-v for v in linear),
        *(-(a + b) for a, b in zip(angular, update, strict=True)),
    )
    return torch.stack((*ji, *jj), dim=-1)


def validate(poses, disps, intrinsics, target, weight, ii, jj):
    frames, edges = poses.size(0), ii.numel()
    shapes = (
        (frames, 7),
        (frames, HEIGHT, WIDTH),
        (4,),
        (edges, 2, HEIGHT, WIDTH),
        (edges, 2, HEIGHT, WIDTH),
        (edges,),
        (edges,),
    )
    args = (poses, disps, intrinsics, target, weight, ii, jj)
    dtypes = (torch.float32,) * 5 + (torch.int64,) * 2
    if (
        poses.device.type not in ("mlu", "cpu")
        or torch.is_grad_enabled()
        or torch.is_autocast_enabled(poses.device.type)
    ):
        raise ValueError(
            "Projection requires CPU or MLU inference with autocast disabled"
        )
    if (
        not frames
        or not edges
        or any(
            x.shape != shape
            or x.dtype != dtype
            or x.device != poses.device
            or not x.is_contiguous()
            or x.requires_grad
            for x, shape, dtype in zip(args, shapes, dtypes, strict=True)
        )
    ):
        raise ValueError("Projection tensor contract differs")


def projection(poses, disps, intrinsics, target, weight, ii, jj):
    """Return FP32 Hs[4,E,6,6] and vs[2,E,6] without solving or updating poses."""
    validate(poses, disps, intrinsics, target, weight, ii, jj)
    edges = ii.numel()
    stereo = (ii == jj).unsqueeze(-1)
    pi = poses.index_select(0, ii).transpose(0, 1).unsqueeze(-1)
    pj = poses.index_select(0, jj).transpose(0, 1).unsqueeze(-1)
    t, q = relative_pose(pi, pj, stereo)
    fx, fy, cx, cy = intrinsics.unbind()
    pixel = torch.arange(HEIGHT * WIDTH, dtype=torch.int64, device=poses.device)
    u = torch.remainder(pixel, WIDTH).to(torch.float32)
    v = torch.div(pixel, WIDTH, rounding_mode="floor").to(torch.float32)
    h = disps.index_select(0, ii).reshape(edges, -1)
    xi = ((u - cx) / fx, (v - cy) / fy, torch.ones_like(h))
    x, y, z = (
        component + h * shift for component, shift in zip(rotate(q, xi), t, strict=True)
    )
    depth_valid = ~(z < 0.25)
    inv_depth = torch.where(depth_valid, torch.ones_like(z) / z, torch.zeros_like(z))
    depth_sq = inv_depth * inv_depth
    target = target.reshape(edges, 2, -1)
    weight = weight.reshape(edges, 2, -1)
    # CUDA uses a double literal 0.001, then rounds to float. A correctly-rounded
    # FP32 division by the exactly representable 1000 gives the same result.
    scaled = weight / torch.full_like(weight, 1000.0)
    use_pose = depth_valid & ~stereo
    wu = torch.where(use_pose, scaled[:, 0], torch.zeros_like(z))
    wv = torch.where(use_pose, scaled[:, 1], torch.zeros_like(z))
    ru = target[:, 0] - (fx * inv_depth * x + cx)
    rv = target[:, 1] - (fy * inv_depth * y + cy)
    zero = torch.zeros_like(z)
    ju = edge_jacobian(
        t,
        q,
        (
            fx * (h * inv_depth),
            fx * zero,
            fx * (-x * h * depth_sq),
            fx * (-x * y * depth_sq),
            fx * (1 + x * x * depth_sq),
            fx * (-y * inv_depth),
        ),
    )
    jv = edge_jacobian(
        t,
        q,
        (
            fy * zero,
            fy * (h * inv_depth),
            fy * (-y * h * depth_sq),
            fy * (-1 - y * y * depth_sq),
            fy * (x * y * depth_sq),
            fy * (x * inv_depth),
        ),
    )

    # One row per original CUDA lane. Advance one strided pixel at a time and
    # keep the source's u += then v += accumulation for the same pixel.
    n, m = torch.tril_indices(12, 12, device=poses.device)
    lanes = torch.zeros((edges, LANES, 90), dtype=torch.float32, device=poses.device)
    for start in range(0, HEIGHT * WIDTH, LANES):
        stop = min(start + LANES, HEIGHT * WIDTH)
        size = stop - start
        acc = lanes[:, :size, :]
        for w, r, j in ((wu, ru, ju), (wv, rv, jv)):
            ww = w[:, start:stop].unsqueeze(-1)
            this_j = j[:, start:stop]
            hessian = ww * this_j.index_select(-1, n) * this_j.index_select(-1, m)
            rhs = (ww * r[:, start:stop].unsqueeze(-1)) * this_j
            acc = acc + torch.cat((hessian, rhs), dim=-1)
        lanes = torch.cat((acc, lanes[:, size:]), dim=1) if size < LANES else acc
    for offset in (128, 64, 32, 16, 8, 4, 2, 1):
        lanes = lanes[:, :offset] + lanes[:, offset:]

    result = lanes.squeeze(1)
    # Lookup the original packed lower triangle. This mirrors the two diagonal
    # blocks and places the cross block in ij / ji order.
    linear = torch.arange(12, dtype=torch.int64, device=poses.device)
    rows = torch.maximum(linear[:, None], linear[None, :])
    cols = torch.minimum(linear[:, None], linear[None, :])
    packed = torch.div(rows * (rows + 1), 2, rounding_mode="floor") + cols
    full = result.index_select(1, packed.flatten()).reshape(edges, 12, 12)
    hs = torch.stack(
        (full[:, :6, :6], full[:, :6, 6:], full[:, 6:, :6], full[:, 6:, 6:])
    )
    vs = result[:, 78:].reshape(edges, 2, 6).transpose(0, 1).contiguous()
    return hs, vs
