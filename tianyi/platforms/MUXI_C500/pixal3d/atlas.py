"""CuMesh chart collapse and original atlas mesh ordering for Pixal3D."""

import torch

from .fill_holes import _boundary_components
from .simplify import _norm2, _sum3


def _fmax(a, b):
    return torch.fmax(a, b)


def _remove_degenerate(vertices, faces, abs_thresh=1e-24, rel_thresh=1e-12):
    a, b, c = faces.unbind(-1)
    corner = vertices[faces.long()]
    e0, e1, e2 = (
        corner[:, 1] - corner[:, 0],
        corner[:, 2] - corner[:, 1],
        corner[:, 0] - corner[:, 2],
    )
    length = _fmax(_fmax(_norm2(e0).sqrt(), _norm2(e1).sqrt()), _norm2(e2).sqrt())
    area = 0.5 * _norm2(torch.cross(e0, e1, dim=1)).sqrt()
    threshold = torch.fmin(
        rel_thresh * length * length, length.new_full(length.shape, abs_thresh)
    )
    return faces[(a != b) & (b != c) & (c != a) & ~(area < threshold)]


def _manifold_faces(vertices, faces):
    other = faces[:, [1, 2, 0]]
    low, high = torch.minimum(faces, other).long(), torch.maximum(faces, other).long()
    packed = ((low << 32) | high).flatten()
    ordered, edge_order = packed.sort(stable=True)
    unique, sizes = torch.unique_consecutive(ordered, return_counts=True)
    starts = sizes.cumsum(0) - sizes
    border = sizes == 2
    pair_start = starts[border]
    adjacent = torch.stack(
        (edge_order[pair_start] // 3, edge_order[pair_start + 1] // 3), 1
    )
    # The CUDA initializer measures the first two common vertices in face 0.
    fs = faces[adjacent[:, 0]]
    other_fs = faces[adjacent[:, 1]]
    present = (fs[:, :, None] == other_fs[:, None, :]).any(dim=2)
    rank = torch.arange(3, device=faces.device).expand_as(fs)
    chosen = torch.where(present, rank, 3).sort(dim=1).values[:, :2]
    common = fs.gather(1, chosen.clamp_max(2)).long()
    length = _norm2(vertices[common[:, 0]] - vertices[common[:, 1]]).sqrt()
    return adjacent, torch.where(chosen[:, 1] < 3, length, 0.0)


def _chart_edges(chart_ids, adjacent, length):
    a, b = chart_ids[adjacent[:, 0]], chart_ids[adjacent[:, 1]]
    active = a != b
    lo, hi = torch.minimum(a, b)[active], torch.maximum(a, b)[active]
    word = (lo << 32) | hi
    keys, inverse = torch.unique(word, sorted=True, return_inverse=True)
    combined = length.new_zeros(len(keys))
    combined.index_add_(0, inverse, length[active])
    return keys >> 32, keys & 0xFFFFFFFF, combined


def _cone_half_angle(axes, ids, normals):
    span = _sum3(axes[ids] * normals).clamp(-1.0, 1.0).acos()
    maxima = span.new_zeros(len(axes))
    maxima.scatter_reduce_(0, ids, span, reduce="amax", include_self=True)
    return maxima


def _packed_priority(cost):
    word = (cost.view(torch.int32).long() & 0xFFFFFFFF) << 32
    return (word | torch.arange(cost.numel(), device=cost.device)) ^ -(1 << 63)


def _cluster(vertices, faces, cone_limit, area_penalty, perim_penalty):
    manifold, lengths = _manifold_faces(vertices, faces)
    tri = vertices[faces.long()]
    f_norm = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1)
    norm2 = _norm2(f_norm)
    area = 0.5 * norm2.sqrt()
    face_normals = f_norm * torch.rsqrt(norm2)[:, None]
    num_charts = len(faces)
    charts = torch.arange(num_charts, device=faces.device)
    while manifold.shape[0]:
        c0, c1, edge_len = _chart_edges(charts, manifold, lengths)
        if not c0.numel():
            break
        axes = vertices.new_zeros((num_charts, 3))
        axes.index_add_(0, charts, face_normals)
        norms = _norm2(axes).sqrt()
        axes = axes / torch.where(norms > 0.0, norms, 1.0)[:, None]
        half = _cone_half_angle(axes, charts, face_normals)
        chart_area = area.new_zeros(num_charts)
        chart_area.index_add_(0, charts, area)
        perim = area.new_zeros(num_charts)
        perim.index_add_(0, c0, edge_len)
        perim.index_add_(0, c1, edge_len)

        angle = _sum3(axes[c0] * axes[c1]).clamp(-1.0, 1.0).acos()
        low, high = (
            torch.fmin(-half[c0], angle - half[c1]),
            _fmax(half[c0], angle + half[c1]),
        )
        area_joined = chart_area[c0] + chart_area[c1]
        perim_joined = perim[c0] + perim[c1] - 2.0 * edge_len
        cost = 0.5 * (high - low) + area_penalty * area_joined
        cost += perim_penalty * (perim_joined.square() / area_joined)
        priority = _packed_priority(cost)
        minimum = priority.new_full((num_charts,), (1 << 63) - 1)
        finite = cost < torch.finfo(torch.float32).max
        minimum.scatter_reduce_(
            0, c0[finite], priority[finite], reduce="amin", include_self=True
        )
        minimum.scatter_reduce_(
            0, c1[finite], priority[finite], reduce="amin", include_self=True
        )
        collapse = (
            ~(cost > cone_limit) & (minimum[c0] >= priority) & (minimum[c1] >= priority)
        )
        if not collapse.any().item():
            break
        merged = torch.arange(num_charts, device=faces.device)
        merged[c1[collapse]] = c0[collapse]
        unique, mapped = torch.unique(merged, sorted=True, return_inverse=True)
        num_charts = len(unique)
        charts = mapped[charts]

    remaining = charts[manifold[:, 0]] == charts[manifold[:, 1]]
    same_chart_faces = manifold[remaining].int().contiguous()
    connected = _boundary_components(same_chart_faces, len(faces), faces)
    _, ids = torch.unique(connected, sorted=True, return_inverse=True)
    return ids


def _chart_mesh(faces, charts):
    order = torch.argsort(charts, stable=True)
    sorted_charts = charts[order]
    _, fcounts = torch.unique_consecutive(sorted_charts, return_counts=True)
    face_offsets = torch.cat((fcounts.new_zeros(1), fcounts.cumsum(0))).int()
    packed = ((sorted_charts[:, None] << 32) | faces[order].long()).flatten()
    keys, index = torch.unique(packed, sorted=True, return_inverse=True)
    _, vcounts = torch.unique_consecutive(keys >> 32, return_counts=True)
    vertex_offsets = torch.cat((vcounts.new_zeros(1), vcounts.cumsum(0))).int()
    return (
        len(fcounts),
        charts.int(),
        (keys & 0xFFFFFFFF).int(),
        index.reshape(-1, 3).int(),
        vertex_offsets,
        face_offsets,
    )


def atlas_charts(
    vertices,
    faces,
    threshold_cone_half_angle_rad,
    refine_iterations,
    global_iterations,
    smooth_strength,
    area_penalty_weight=0.1,
    perimeter_area_ratio_weight=0.0001,
):
    if vertices.device.type != "cuda" or faces.device != vertices.device:
        raise ValueError("CuMesh atlas charts require a common C500 device")
    if vertices.dtype != torch.float32 or faces.dtype != torch.int32:
        raise ValueError("CuMesh atlas charts require FP32 vertices and int32 faces")
    if refine_iterations != 0 or global_iterations != 1 or smooth_strength != 1:
        raise ValueError("expected the original GSO chart configuration")
    ids = _cluster(
        vertices,
        faces,
        threshold_cone_half_angle_rad,
        area_penalty_weight,
        perimeter_area_ratio_weight,
    )
    return _chart_mesh(faces, ids)
