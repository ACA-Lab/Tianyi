"""CuMesh BVH4 unsigned-distance traversal over the original host hierarchy."""

import torch
import triton
import triton.language as tl


@triton.jit
def _sub(a, b):
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


@triton.jit
def _dot(a, b):
    return a[0] * b[0] + (a[1] * b[1] + a[2] * b[2])


@triton.jit
def _cxx_min(a, b):
    return tl.where(b < a, b, a)


@triton.jit
def _cross(a, b):
    return (
        tl.fma(a[1], b[2], -a[2] * b[1]),
        tl.fma(a[2], b[0], -a[0] * b[2]),
        tl.fma(a[0], b[1], -a[1] * b[0]),
    )


@triton.jit
def _load_xyz(ptr, mask):
    return (
        tl.load(ptr, mask, 0.0),
        tl.load(ptr + 1, mask, 0.0),
        tl.load(ptr + 2, mask, 0.0),
    )


@triton.jit
def _distance_to_bound(bounds, node, p, live):
    start = bounds + node * 6
    lo = _load_xyz(start, live)
    hi = _load_xyz(start + 3, live)
    x = tl.maximum(tl.maximum(lo[0] - p[0], p[0] - hi[0]), 0.0)
    y = tl.maximum(tl.maximum(lo[1] - p[1], p[1] - hi[1]), 0.0)
    z = tl.maximum(tl.maximum(lo[2] - p[2], p[2] - hi[2]), 0.0)
    return x * x + (y * y + z * z)


@triton.jit
def _sign(x):
    return tl.where(x.to(tl.int32, bitcast=True) < 0, -1.0, 1.0)


@triton.jit
def _clamp01(x):
    return tl.where(x < 0.0, 0.0, tl.where(x > 1.0, 1.0, x))


@triton.jit
def _segment_delta(vector, delta):
    t = _clamp01(_dot(vector, delta) / _dot(vector, vector))
    return _sub((vector[0] * t, vector[1] * t, vector[2] * t), delta)


@triton.jit
def _distance_to_triangle(triangles, index, p, live):
    base = triangles + index * 9
    a, b, c = (
        _load_xyz(base, live),
        _load_xyz(base + 3, live),
        _load_xyz(base + 6, live),
    )
    e0, e1, e2 = _sub(b, a), _sub(c, b), _sub(a, c)
    p0, p1, p2 = _sub(p, a), _sub(p, b), _sub(p, c)
    normal = _cross(e0, e2)
    side0, side1, side2 = (
        _dot(_cross(e0, normal), p0),
        _dot(_cross(e1, normal), p1),
        _dot(_cross(e2, normal), p2),
    )
    outside = _sign(side0) + _sign(side1) + _sign(side2) < 2.0
    d0, d1, d2 = _segment_delta(e0, p0), _segment_delta(e1, p1), _segment_delta(e2, p2)
    edge_sq = _cxx_min(_cxx_min(_dot(d0, d0), _dot(d1, d1)), _dot(d2, d2))
    plane = _dot(normal, p0)
    return tl.where(outside, edge_sq, plane * plane / _dot(normal, normal))


@triton.jit
def _compare_desc(d0, i0, d1, i1):
    swap = d0 < d1
    return (
        tl.where(swap, d1, d0),
        tl.where(swap, i1, i0),
        tl.where(swap, d0, d1),
        tl.where(swap, i0, i1),
    )


@triton.jit
def _sort_children(bounds, base, p, live):
    i0, i1, i2, i3 = base, base + 1, base + 2, base + 3
    d0 = _distance_to_bound(bounds, i0, p, live)
    d1 = _distance_to_bound(bounds, i1, p, live)
    d2 = _distance_to_bound(bounds, i2, p, live)
    d3 = _distance_to_bound(bounds, i3, p, live)
    d0, i0, d2, i2 = _compare_desc(d0, i0, d2, i2)
    d1, i1, d3, i3 = _compare_desc(d1, i1, d3, i3)
    d0, i0, d1, i1 = _compare_desc(d0, i0, d1, i1)
    d2, i2, d3, i3 = _compare_desc(d2, i2, d3, i3)
    d1, i1, d2, i2 = _compare_desc(d1, i1, d2, i2)
    return ((d0, i0), (d1, i1), (d2, i2), (d3, i3))


@triton.jit
def _closest_leaf(triangles, left, right, p, enabled, best, best_index):
    max_count = tl.max(tl.where(enabled, left - right, 0), axis=0)
    for off in range(max_count):
        index = -left - 1 + off
        live = enabled & (index < -right - 1)
        value = _distance_to_triangle(triangles, index, p, live)
        update = live & (value <= best)
        best = tl.where(update, value, best)
        best_index = tl.where(update, index, best_index)
    return best, best_index


@triton.jit
def _project_to_line(a, b, p):
    edge = _sub(b, a)
    weight = _clamp01(_dot(_sub(p, a), edge) / _dot(edge, edge))
    return (
        tl.fma(weight, edge[0], a[0]),
        tl.fma(weight, edge[1], a[1]),
        tl.fma(weight, edge[2], a[2]),
    )


@triton.jit
def _barycentric_at_closest(triangles, index, p, live):
    base = triangles + index * 9
    a, b, c = (
        _load_xyz(base, live),
        _load_xyz(base + 3, live),
        _load_xyz(base + 6, live),
    )
    e0, e1 = _sub(b, a), _sub(c, a)
    raw = _cross(e0, e1)
    length = tl.sqrt(_dot(raw, raw))
    norm = tl.where(length > 0.0, length, 1.0)
    n = (raw[0] / norm, raw[1] / norm, raw[2] / norm)
    height = _dot(n, _sub(p, a))
    proj = (
        tl.fma(-height, n[0], p[0]),
        tl.fma(-height, n[1], p[1]),
        tl.fma(-height, n[2], p[2]),
    )
    v0, v1, v2 = _sub(a, proj), _sub(b, proj), _sub(c, proj)
    u, v, w = _cross(v1, v2), _cross(v2, v0), _cross(v0, v1)
    inside = ~((_dot(u, v) < 0.0) | (_dot(u, w) < 0.0))
    p0, p1, p2 = (
        _project_to_line(a, b, proj),
        _project_to_line(b, c, proj),
        _project_to_line(c, a, proj),
    )
    d0, d1, d2 = _sub(proj, p0), _sub(proj, p1), _sub(proj, p2)
    dd0, dd1, dd2 = _dot(d0, d0), _dot(d1, d1), _dot(d2, d2)
    best = _cxx_min(_cxx_min(dd0, dd1), dd2)
    cx = tl.where(
        inside,
        proj[0],
        tl.where(best == dd0, p0[0], tl.where(best == dd1, p1[0], p2[0])),
    )
    cy = tl.where(
        inside,
        proj[1],
        tl.where(best == dd0, p0[1], tl.where(best == dd1, p1[1], p2[1])),
    )
    cz = tl.where(
        inside,
        proj[2],
        tl.where(best == dd0, p0[2], tl.where(best == dd1, p1[2], p2[2])),
    )
    c0 = _sub((cx, cy, cz), a)
    aa, ab, bb = _dot(e0, e0), _dot(e0, e1), _dot(e1, e1)
    pa, pb = _dot(c0, e0), _dot(c0, e1)
    denom = aa * bb - ab * ab
    weight_b = (bb * pa - ab * pb) / denom
    weight_c = (aa * pb - ab * pa) / denom
    return 1.0 - weight_b - weight_c, weight_b, weight_c


@triton.jit
def _unsigned_distance(
    bounds,
    links,
    triangles,
    original_ids,
    points,
    distances,
    ids,
    bary,
    stack,
    count,
    WITH_UVW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = lane < count
    stack_start = stack + lane.to(tl.int64) * 64
    p = _load_xyz(points + lane.to(tl.int64) * 3, valid)
    tl.store(stack_start, 0, valid)
    depth = tl.where(valid, 1, 0)
    overflow = tl.full((BLOCK,), False, tl.int1)
    best = tl.full((BLOCK,), 1000000.0, tl.float32)
    best_index = tl.full((BLOCK,), -1, tl.int32)
    while tl.max(((depth > 0) & ~overflow).to(tl.int32), axis=0) != 0:
        running = (depth > 0) & ~overflow
        depth -= running.to(tl.int32)
        node = tl.load(stack_start + depth, running, 0)
        left = tl.load(links + node * 3, running, 0)
        right = tl.load(links + node * 3 + 1, running, 0)
        leaf = left < 0
        best, best_index = _closest_leaf(
            triangles, left, right, p, running & leaf, best, best_index
        )
        children = _sort_children(bounds, left, p, running & ~leaf)
        for i in tl.static_range(4):
            bound = children[i][0]
            node_index = children[i][1]
            visit = running & ~leaf & (bound <= best)
            room = depth < 64
            tl.store(stack_start + depth, node_index, visit & room)
            depth += (visit & room).to(tl.int32)
            overflow |= visit & ~room

    # Original stackless overflow route starts from the root with the current
    # distance bound and resolves ties in the original escape-link order.
    node = tl.where(overflow, 0, -1)
    best_index = tl.where(overflow, -1, best_index)
    while tl.max((node >= 0).to(tl.int32), axis=0) != 0:
        running = node >= 0
        left = tl.load(links + node * 3, running, 0)
        right = tl.load(links + node * 3 + 1, running, 0)
        escape = tl.load(links + node * 3 + 2, running, -1)
        bound = _distance_to_bound(bounds, node, p, running)
        tr = running & (bound <= best)
        leaf = left < 0
        best, best_index = _closest_leaf(
            triangles, left, right, p, tr & leaf, best, best_index
        )
        node = tl.where(running, tl.where(tr & ~leaf, left, escape), -1)

    missing = best_index < 0
    best = tl.where(missing, 0.0, best)
    best_index = tl.where(missing, 0, best_index)
    oid = tl.load(original_ids + best_index, valid, 0)
    tl.store(distances + lane, tl.sqrt(best), valid)
    tl.store(ids + lane, oid, valid)
    if WITH_UVW:
        u, v, w = _barycentric_at_closest(triangles, best_index, p, valid)
        tl.store(bary + lane * 3, u, valid)
        tl.store(bary + lane * 3 + 1, v, valid)
        tl.store(bary + lane * 3 + 2, w, valid)


def unsigned_distance(bounds, links, triangles, original_ids, points, return_uvw=False):
    all_tensors = (bounds, links, triangles, original_ids, points)
    if points.device.type != "mlu" or any(
        t.device != points.device for t in all_tensors
    ):
        raise ValueError("CuMesh BVH requires a common MLU device")
    if tuple(t.dtype for t in all_tensors) != (
        torch.float32,
        torch.int32,
        torch.float32,
        torch.int64,
        torch.float32,
    ):
        raise ValueError("unexpected CuMesh BVH tensor dtype")
    if (
        bounds.ndim != 2
        or bounds.shape[1] != 6
        or links.shape != (bounds.shape[0], 3)
        or triangles.ndim != 3
        or triangles.shape[1:] != (3, 3)
        or original_ids.shape != (triangles.shape[0],)
        or points.ndim < 2
        or points.shape[-1] != 3
        or not all(t.is_contiguous() for t in all_tensors)
    ):
        raise ValueError("unexpected CuMesh BVH bounding, triangle or query layout")
    prefix = points.shape[:-1]
    count = points.numel() // 3
    distances = points.new_empty(prefix)
    ids = original_ids.new_empty(prefix)
    uvw = torch.empty_like(points) if return_uvw else points.new_empty((1,))
    # Keep the original 64-entry per-query stack, reusing its allocation per batch.
    stack = links.new_empty((min(count, 65536), 64))
    for start in range(0, count, 65536):
        end = min(start + 65536, count)
        nd = end - start
        _unsigned_distance[(triton.cdiv(nd, 32),)](
            bounds,
            links,
            triangles,
            original_ids,
            points.view(-1, 3)[start:end],
            distances.view(-1)[start:end],
            ids.view(-1)[start:end],
            uvw.view(-1, 3)[start:end] if return_uvw else uvw,
            stack,
            nd,
            return_uvw,
            32,
        )
    return distances, ids, uvw if return_uvw else None
