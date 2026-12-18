"""CuMesh's pass-wise midpoint QEM simplification for the original GSO export."""

import math

import torch

from .fill_holes import _sorted_edges


def _incident_table(faces, count):
    indices, order = faces.flatten().long().sort(stable=True)
    sizes = faces.new_zeros(count, dtype=torch.int64)
    sizes.index_add_(0, indices, torch.ones_like(indices))
    offsets = torch.cat((sizes.new_zeros(1), sizes.cumsum(0)))
    return order // 3, offsets


def _pairs(edges, incident, offsets):
    endpoints = edges.flatten()
    begin = offsets[endpoints]
    sizes = offsets[endpoints + 1] - begin
    slots = torch.arange(len(endpoints), device=edges.device).repeat_interleave(sizes)
    prefix = sizes.cumsum(0) - sizes
    offsets_in_list = torch.arange(slots.numel(), device=edges.device) - prefix[slots]
    fids = incident[begin[slots] + offsets_in_list]
    return slots // 2, slots % 2, fids


def _sum3(value):
    x, y, z = value.unbind(dim=-1)
    return x + y + z


def _norm2(value):
    return _sum3(value.square())


def _qems(vertices, faces, triangle, normal):
    norm = normal * torch.rsqrt(_norm2(normal))[:, None]
    x, y, z = norm.unbind(-1)
    distance = -_sum3(norm * triangle[:, 0])
    plane = (x, y, z, distance)
    upper = (
        (0, 0),
        (0, 1),
        (0, 2),
        (0, 3),
        (1, 1),
        (1, 2),
        (1, 3),
        (2, 2),
        (2, 3),
        (3, 3),
    )
    face_values = torch.stack([plane[i] * plane[j] for i, j in upper], 1)
    qem = vertices.new_zeros((vertices.shape[0], 10))
    qem.index_add_(0, faces.long().flatten(), face_values.repeat_interleave(3, dim=0))
    return qem


def _evaluate(q, p):
    x, y, z = p.unbind(-1)
    result = q[:, 0] * x * x
    result += 2.0 * q[:, 1] * x * y
    result += 2.0 * q[:, 2] * x * z
    result += 2.0 * q[:, 3] * x
    result += q[:, 4] * y * y
    result += 2.0 * q[:, 5] * y * z
    result += 2.0 * q[:, 6] * y
    result += q[:, 7] * z * z
    result += 2.0 * q[:, 8] * z
    result += q[:, 9]
    return result


def _edge_cost(
    edge_indices,
    middle,
    lengths,
    qems,
    faces,
    triangle,
    old_normal,
    incident,
    offsets,
    lambda_edge_length,
    lambda_skinny,
):
    which, side, fids = _pairs(edge_indices, incident, offsets)
    current = faces[fids]
    a = edge_indices[which, side]
    b = edge_indices[which, 1 - side]
    count = edge_indices.shape[0]
    retained = ~(current == b[:, None]).any(dim=-1)
    moved = torch.where(
        (current == a[:, None])[:, :, None], middle[which, None, :], triangle[fids]
    )
    e1 = moved[:, 1] - moved[:, 0]
    e2 = moved[:, 2] - moved[:, 0]
    e0 = moved[:, 2] - moved[:, 1]
    new_normal = torch.cross(e1, e2, dim=-1)
    flip = retained & (_sum3(old_normal[fids] * new_normal) < 0.0)
    area = 0.5 * _norm2(new_normal).sqrt()
    denom = torch.clamp_min(_norm2(e0) + _norm2(e1) + _norm2(e2), 1e-12)
    shape = (4.0 * math.sqrt(3.0)) * area / denom
    skinny = middle.new_zeros(count)
    skinny.index_add_(0, which, torch.where(retained, 1.0 - shape.clamp(0.0, 1.0), 0.0))
    ntri = fids.new_zeros(count)
    ntri.index_add_(0, which, retained.long())
    flipped = fids.new_zeros(count)
    flipped.index_add_(0, which, flip.long())
    qa, qb = edge_indices.unbind(-1)
    cost = _evaluate(qems[qa] + qems[qb], middle)
    cost += lambda_edge_length * lengths
    cost += lambda_skinny * (skinny / torch.clamp_min(ntri, 1)) * lengths
    return torch.where(flipped > 0, float("inf"), cost)


def _simplify_step(vertices, faces, lambda_edge_length, lambda_skinny, threshold):
    edge_a, edge_b, multiplicity = _sorted_edges(faces)
    edges = torch.stack((edge_a, edge_b), 1)
    boundary = torch.zeros(vertices.shape[0], dtype=torch.bool, device=vertices.device)
    boundary[edge_a[multiplicity == 1]] = True
    boundary[edge_b[multiplicity == 1]] = True
    a, b = vertices[edge_a], vertices[edge_b]
    weight = torch.where(
        boundary[edge_a] == boundary[edge_b], 0.5, boundary[edge_a].float()
    )
    middle = a * weight[:, None] + b * (1.0 - weight[:, None])
    lengths = _norm2(b - a)
    f64 = faces.long()
    triangle = vertices[f64]
    normal = torch.cross(
        triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0], dim=-1
    )
    qems = _qems(vertices, faces, triangle, normal)
    incident, offsets = _incident_table(faces, len(vertices))
    cost = middle.new_empty(len(edges))
    edge_chunks = range(0, len(edges), 32768)
    for start in edge_chunks:
        end = min(start + 32768, len(edges))
        cost[start:end] = _edge_cost(
            edges[start:end],
            middle[start:end],
            lengths[start:end],
            qems,
            f64,
            triangle,
            normal,
            incident,
            offsets,
            lambda_edge_length,
            lambda_skinny,
        )

    # Preserve the original packed (unsigned cost bits, edge ID) order with two
    # int32 reductions: cost bits first, then the edge ID among equal costs.
    signed_cost = cost.view(torch.int32) ^ torch.tensor(
        -2147483648, dtype=torch.int32, device=cost.device
    )
    edge_id = torch.arange(len(edges), dtype=torch.int32, device=cost.device)
    face_cost = torch.full(
        (len(faces),), 2147483647, dtype=torch.int32, device=cost.device
    )
    face_edge = torch.full(
        (len(faces),), 2147483647, dtype=torch.int32, device=cost.device
    )
    for start in edge_chunks:
        which, _, fids = _pairs(edges[start : start + 32768], incident, offsets)
        face_cost.scatter_reduce_(
            0, fids, signed_cost[which + start], reduce="amin", include_self=True
        )
    for start in edge_chunks:
        end = min(start + 32768, len(edges))
        which, _, fids = _pairs(edges[start:end], incident, offsets)
        candidates = signed_cost[which + start] == face_cost[fids]
        candidate_faces = fids[candidates]
        candidate_edges = edge_id[which + start][candidates]
        if candidate_faces.numel():
            face_edge.scatter_reduce_(
                0, candidate_faces, candidate_edges, reduce="amin", include_self=True
            )

    # The original pybind parameter is C++ float; make that cast explicit.
    threshold_value = torch.tensor(threshold, dtype=torch.float32, device=cost.device)
    selected = ~(cost > threshold_value)
    conflict_count = torch.zeros(len(edges), dtype=torch.int32, device=cost.device)
    for start in edge_chunks:
        end = min(start + 32768, len(edges))
        which, _, fids = _pairs(edges[start:end], incident, offsets)
        conflicts = (face_cost[fids] != signed_cost[which + start]) | (
            face_edge[fids] != edge_id[which + start]
        )
        conflict_count.index_add_(0, which + start, conflicts.to(torch.int32))
    selected &= conflict_count == 0

    chosen = edges[selected]
    keep_ids, remove_ids = chosen.unbind(-1)
    remove_map = f64.new_full((len(vertices),), -1)
    remove_map[remove_ids] = keep_ids
    remap = remove_map[f64]
    touched = remap >= 0
    shared = ((remap[:, :, None] == f64[:, None, :]) & touched[:, :, None]).any(
        dim=(1, 2)
    )
    first = touched & (touched.int().cumsum(1) == 1)
    updated_faces = torch.where(first, remap, f64)
    vertex_keep = remove_map == -1
    vertices = vertices.clone()
    vertices[keep_ids] = middle[selected]
    compact = vertex_keep.long().cumsum(0) - 1
    return vertices[vertex_keep], compact[updated_faces[~shared]].int()


def simplify(
    vertices,
    faces,
    target_num_faces,
    thresh=1e-8,
    lambda_edge_length=1e-2,
    lambda_skinny=1e-3,
):
    if vertices.device.type != "cuda" or vertices.device != faces.device:
        raise ValueError("CuMesh QEM simplification requires a common C500 device")
    if vertices.dtype != torch.float32 or faces.dtype != torch.int32:
        raise ValueError("CuMesh QEM requires FP32 vertices and int32 faces")
    if target_num_faces <= 0:
        raise ValueError("CuMesh requires a positive face target")
    while len(faces) > target_num_faces:
        before = len(faces)
        vertices, faces = _simplify_step(
            vertices, faces, lambda_edge_length, lambda_skinny, thresh
        )
        if len(faces) <= target_num_faces:
            break
        if (before - len(faces)) / before < 1e-2:
            thresh *= 10.0
    return vertices, faces
