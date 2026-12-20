import math
import struct

import torch

AREA_TOLERANCE = 64 * 2**-24


def _scaled_hypot(x, y):
    high = torch.maximum(x.abs(), y.abs())
    low = torch.minimum(x.abs(), y.abs())
    ratio = low / torch.where(high > 0, high, 1)
    ratio_squared = ratio * ratio
    return high * (ratio_squared + 1).sqrt()


def _square_expansion(value):
    square = value * value
    split = value * 4097
    upper = split - (split - value)
    lower = value - upper
    tail = ((upper * upper - square) + (upper * lower) * 2) + lower * lower
    return square, tail


def _compensated_hypot(x, y):
    sx, rx = _square_expansion(x)
    sy, ry = _square_expansion(y)
    total = sx + sy
    rhs = total - sx
    residual = ((sx - (total - rhs)) + (sy - rhs)) + rx + ry
    root = total.sqrt()
    square, low = _square_expansion(root)
    correction = ((total - square) + (residual - low)) / (
        torch.where(root > 0, root, 1) * 2
    )
    return root + correction


def area_threshold(x, y, z, area_cutoff):
    """Use compensated FP32 arithmetic near the triangle area cutoff."""
    if area_cutoff == 0:
        return torch.ones_like(x, dtype=torch.bool)
    if not 2**-30 <= area_cutoff <= 2**30:
        raise ValueError("Triangle area cutoff must be zero or in [2**-30, 2**30]")
    diameter = 2 * area_cutoff
    threshold, exponent = math.frexp(diameter)
    scale = math.ldexp(1.0, -exponent)
    # Clipping above twice the cutoff can only affect already accepted values.
    cap = diameter * 2
    x, y, z = (t.abs().clamp_max(cap) * scale for t in (x, y, z))
    scaled = _scaled_hypot(x, _scaled_hypot(y, z))
    margin = threshold * AREA_TOLERANCE
    near = (scaled >= threshold - margin) & (scaled <= threshold + margin)
    compensated = _compensated_hypot(x, _compensated_hypot(y, z))
    return torch.where(near, compensated >= threshold, scaled >= threshold)


LANES = 128
FACE_PAGE = 4 * LANES
POINT_PAGE = 64
EPS = 1e-8
FLOAT_MAX = torch.finfo(torch.float32).max


def _ceil_positive_fp32(value):
    """Smallest binary32 value satisfying the original C++ double cutoff."""
    if value > FLOAT_MAX:
        return math.inf
    bits = struct.pack(">f", value)
    (rounded,) = struct.unpack(">f", bits)
    if rounded < value:
        bits = (int.from_bytes(bits, "big") + 1).to_bytes(4, "big")
        (rounded,) = struct.unpack(">f", bits)
    return rounded


SEGMENT_MIN_SQUARED = _ceil_positive_fp32(EPS)


def _dot(a, b):
    x, y, z = (a * b).unbind(-1)
    return x + y + z


def _segment(p, a, b):
    edge = b - a
    from_a = p - a
    squared = _dot(edge, edge)
    valid = squared >= SEGMENT_MIN_SQUARED
    fraction = _dot(from_a, edge) / torch.where(valid, squared, 1)
    fraction = torch.where(valid, fraction, 0).clamp(0, 1)
    residual = p - (a + fraction[..., None] * edge)
    return _dot(residual, residual)


def _pairs(points, triangles, area_cutoff):
    a, b, c = triangles.unbind(1)
    p = points[:, None, :]
    ab, ac = b - a, c - a
    cross = torch.linalg.cross(ac, ab)
    x, y, z = cross.unbind(-1)
    area_pass = area_threshold(x, y, z, area_cutoff)
    length = _dot(cross, cross).sqrt()
    normal = cross / (length + EPS)[:, None]
    signed = _dot(a - p, normal)
    projected = p + signed[..., None] * normal - a
    d00, d01, d11 = _dot(ab, ab), _dot(ab, ac), _dot(ac, ac)
    d20, d21 = _dot(projected, ab), _dot(projected, ac)
    denom = d00 * d11 - d01 * d01 + EPS
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    u = (torch.ones_like(v) - v) - w
    inside = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1) & (w >= 0) & (w <= 1)
    inside &= area_pass & (length > EPS)
    segment_dist = torch.minimum(_segment(p, a, b), _segment(p, a, c))
    segment_dist = torch.minimum(segment_dist, _segment(p, b, c))
    return torch.where(inside, signed * signed, segment_dist)


def _strict_tree(distances, ids):
    # Halving offsets are part of the CUDA source's cross-lane tie rule.
    for width in (64, 32, 16, 8, 4, 2, 1):
        first, second = distances[:, :width], distances[:, width : 2 * width]
        take = first > second
        distances = torch.where(take, second, first)
        ids = torch.where(take, ids[:, width : 2 * width], ids[:, :width])
    return distances[:, 0], ids[:, 0]


def _nearest(points, tris, first, stop, face_page, area_cutoff):
    distance = points.new_full((len(points), LANES), FLOAT_MAX)
    ids = torch.zeros_like(distance, dtype=torch.int32)
    for start in range(0, len(tris), FACE_PAGE):
        proposed = face_page + first + start
        valid = (proposed >= 0) & (proposed < stop)
        triangles = tris.index_select(0, proposed.clamp(0, len(tris) - 1))
        measures = _pairs(points, triangles, area_cutoff)
        measures = torch.where(valid, measures, FLOAT_MAX).view(len(points), -1, LANES)
        closest = measures.amin(dim=1)
        # Within each lane a later equally close face replaces an earlier one.
        winners = (measures == closest[:, None]) & valid.view(-1, LANES)
        last = torch.where(winners, proposed.view(-1, LANES), -1).amax(dim=1)
        take = (last >= 0) & (closest <= distance)
        distance = torch.where(take, closest, distance)
        ids = torch.where(take, last, ids)
    return _strict_tree(distance, ids)


@torch.no_grad()
def point_face_dist_forward(
    points, points_first_idx, tris, tris_first_idx, max_points, min_triangle_area
):
    """FP32 squared distances and int64 packed face IDs for valid finite inputs.

    Packed starts are source metadata on the input device. Their values must be
    non-decreasing, begin at zero, and use the corresponding packed array bounds.
    """
    arrays = (points, points_first_idx, tris, tris_first_idx)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or tris.ndim != 3
        or tris.shape[1:] != (3, 3)
        or points_first_idx.ndim != 1
        or points_first_idx.shape != tris_first_idx.shape
    ):
        raise ValueError("Invalid packed point/face shapes")
    if (
        points.dtype != torch.float32
        or tris.dtype != torch.float32
        or points_first_idx.dtype != torch.int64
        or tris_first_idx.dtype != torch.int64
    ):
        raise TypeError("Expected FP32 coordinates and int64 packed starts")
    if points.device.type not in ("cpu", "mlu") or any(
        t.device != points.device for t in arrays
    ):
        raise ValueError("Point/face tensors must be on one CPU or MLU device")
    if (
        type(max_points) is not int
        or max_points < 0
        or not math.isfinite(min_triangle_area)
        or min_triangle_area < 0
        or (len(points) and (not len(points_first_idx) or max_points == 0))
        or max(len(points), len(tris)) + FACE_PAGE >= 2**30
    ):
        raise ValueError("Invalid point/face bounds")
    out_dist = points.new_zeros((len(points),))
    out_ids = torch.zeros_like(out_dist, dtype=torch.int32)
    area_cutoff = _ceil_positive_fp32(min_triangle_area)
    if len(points):
        device = points.device
        pts = points_first_idx.to(torch.int32)
        faces = tris_first_idx.to(torch.int32)
        batch_size = len(pts)
        local_faces = torch.arange(FACE_PAGE, dtype=torch.int32, device=device)
        for p0 in range(0, len(points), POINT_PAGE):
            point = points[p0 : p0 + POINT_PAGE]
            pids = torch.arange(p0, p0 + len(point), dtype=torch.int32, device=device)
            db = out_dist[p0 : p0 + len(point)]
            ib = out_ids[p0 : p0 + len(point)]
            for batch in range(batch_size):
                # Length-one slices avoid extracting a device scalar.
                pfirst = pts[batch : batch + 1]
                pstop = (
                    pts[batch + 1 : batch + 2]
                    if batch + 1 < batch_size
                    else len(points)
                )
                ffirst = faces[batch : batch + 1]
                fstop = (
                    faces[batch + 1 : batch + 2]
                    if batch + 1 < batch_size
                    else len(tris)
                )
                live = (
                    (pids >= pfirst) & (pids < pstop) & ((pids - pfirst) < max_points)
                )
                distances, ids = _nearest(
                    point, tris, ffirst, fstop, local_faces, area_cutoff
                )
                db.copy_(torch.where(live, distances, db))
                ib.copy_(torch.where(live, ids, ib))
    return out_dist, out_ids.to(torch.int64)
