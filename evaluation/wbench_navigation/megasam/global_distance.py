import torch

HEIGHT, WIDTH, LANES = 42, 72, 256
PIXELS = HEIGHT * WIDTH
OFFSETS = (128, 64, 32, 16, 8, 4, 2, 1)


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


def relative_pose(source, target):
    a, b, c, d = source[3:]
    e, f, g, h = target[3:]
    q = (
        -h * a + e * d - f * c + g * b,
        -h * b + f * d - g * a + e * c,
        -h * c + g * d - e * b + f * a,
        h * d + e * a + f * b + g * c,
    )
    t = tuple(p - r for p, r in zip(target[:3], rotate(q, source[:3]), strict=True))
    return t, q


def validate(poses, disps, intrinsics, ii, jj, beta, model):
    shapes = (
        (poses.size(0), 7),
        (disps.size(0), HEIGHT, WIDTH),
        (4,),
        (ii.numel(),),
        (ii.numel(),),
    )
    dtypes = (torch.float32,) * 3 + (torch.int64,) * 2
    device = poses.device
    if (
        not 1 <= ii.numel() <= 49
        or beta not in (0.25, 0.3)
        or model != 2
        or device.type not in ("cpu", "mlu")
        or torch.is_grad_enabled()
        or torch.is_autocast_enabled(device.type)
        or any(
            t.shape != shape
            or t.dtype != dtype
            or t.device != device
            or not t.is_contiguous()
            or t.requires_grad
            for t, shape, dtype in zip(
                (poses, disps, intrinsics, ii, jj), shapes, dtypes, strict=True
            )
        )
    ):
        raise ValueError("Unexpected frame_distance contract")


def terms(x, y, z, u, v, intrinsics, weight):
    fx, fy, cx, cy = intrinsics
    quot_x, quot_y = x / z, y / z
    du = fx * quot_x + cx - u
    dv = fy * quot_y + cy - v
    norm_sq = du * du + dv * dv
    norm = torch.sqrt(norm_sq)
    valid = z > 0.25
    w = torch.full_like(z, weight)
    # Healthy displacements and their weights are nonnegative FP32. Adding
    # positive zero to those accumulators preserves the source's skipped lane.
    values = torch.stack(
        (torch.where(valid, w * norm, 0.0), torch.where(valid, w, 0.0), w), dim=2
    )

    return values


def lanes_reduce(full, translation):
    lanes = torch.zeros(
        (full.shape[0], LANES, 3), dtype=torch.float32, device=full.device
    )
    for start in range(0, PIXELS, LANES):
        stop = min(start + LANES, PIXELS)
        n = stop - start
        u, v = full[:, start:stop], translation[:, start:stop]
        acc = lanes[:, :n] + u
        updated = acc + v
        if n == LANES:
            lanes = updated
        else:
            lanes = torch.cat((updated, lanes[:, n:]), dim=1)

    for offset in OFFSETS:
        lanes = lanes[:, :offset] + lanes[:, offset:]

    return lanes.squeeze(1)


def distance_slab(poses, disps, intrinsics, ii, jj, beta, model):
    validate(poses, disps, intrinsics, ii, jj, beta, model)
    source = poses.index_select(0, ii).transpose(0, 1).unsqueeze(-1)
    target = poses.index_select(0, jj).transpose(0, 1).unsqueeze(-1)
    t, q = relative_pose(source, target)
    fx, fy, cx, cy = intrinsics.unbind()
    pix = torch.arange(PIXELS, dtype=torch.int64, device=poses.device)
    u = pix.remainder(WIDTH).to(torch.float32)
    v = torch.div(pix, WIDTH, rounding_mode="floor").to(torch.float32)
    disparity = disps.index_select(0, ii).reshape(ii.numel(), PIXELS)
    ray = ((u - cx) / fx, (v - cy) / fy, torch.ones_like(disparity))
    shift = tuple(disparity * r for r in t)
    full = tuple(a + b for a, b in zip(rotate(q, ray), shift, strict=True))
    translation = tuple(a + b for a, b in zip(ray, shift, strict=True))
    beta = 0.25 if beta == 0.25 else 0.30000001192092896  # source C++ float parameter
    full_terms = terms(*full, u, v, (fx, fy, cx, cy), beta)
    trans_terms = terms(*translation, u, v, (fx, fy, cx, cy), 1.0 - beta)
    reduced = lanes_reduce(full_terms, trans_terms)
    accum, valid, total = (x.contiguous() for x in reduced.unbind(1))
    # Reject an out-of-domain total before applying the proven FP32 cutoff.
    # This preserves the strict FP64 comparison at total=3024.
    if not bool((total == 3024.0).all()):
        raise ValueError("Source beta=0.3 lane total differs")
    sentinel = valid <= 2268.0
    # The original selected branch divides by valid. A safe unused divisor
    # keeps the unselected result finite without affecting the sentinel.
    quotient = accum / torch.where(sentinel, 1.0, valid)
    result = torch.where(sentinel, 1000.0, quotient)

    return result
