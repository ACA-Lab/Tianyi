"""CuMesh boundary-component filtering and original midpoint-fan hole fill."""

import torch
import triton
import triton.language as tl


@triton.jit
def _find_root(parent, ids, live):
    root = tl.load(parent + ids, live, 0)
    link = tl.load(parent + root, live, 0)
    while tl.max((live & (root != link)).to(tl.int32), axis=0) != 0:
        root = link
        link = tl.load(parent + root, live, 0)
    return root


@triton.jit
def _hook(pairs, parent, changed, count, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = row < count
    a = _find_root(parent, tl.load(pairs + 2 * row, live, 0), live)
    b = _find_root(parent, tl.load(pairs + 2 * row + 1, live, 0), live)
    hook = live & (a != b)
    tl.atomic_min(parent + tl.maximum(a, b), tl.minimum(a, b), hook, sem="relaxed")
    tl.atomic_max(changed + tl.full((BLOCK,), 0, tl.int32), 1, hook, sem="relaxed")


@triton.jit
def _compress(parent, count, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = row < count
    tl.store(parent + row, _find_root(parent, row, live), live)


def _boundary_components(pairs, count, tensor):
    parent = torch.arange(count, dtype=torch.int32, device=tensor.device)
    if pairs.shape[0]:
        signal = parent.new_zeros(1)
        while True:
            signal.zero_()
            _hook[(triton.cdiv(pairs.shape[0], 128),)](
                pairs, parent, signal, pairs.shape[0], 128
            )
            _compress[(triton.cdiv(count, 128),)](parent, count, 128)
            if not signal.item():
                break
    return parent.long()


def _sorted_edges(faces):
    other = faces[:, [1, 2, 0]]
    a = torch.minimum(faces, other).long()
    b = torch.maximum(faces, other).long()
    words = ((a << 32) | b).flatten().sort().values
    different = torch.cat(
        (words.new_ones(1, dtype=torch.bool), words[1:] != words[:-1])
    )
    offsets = torch.nonzero(different).flatten()
    sizes = torch.cat((offsets[1:], offsets.new_full((1,), words.numel()))) - offsets
    unique = words[offsets]
    return unique >> 32, unique & 0xFFFFFFFF, sizes


def _loop_adjacency(edges, oversized_a, oversized_b, vertex_count):
    va, vb = edges[:, 0], edges[:, 1]
    vertices = torch.stack((va, vb), dim=1).flatten()
    count = len(edges)
    b_ids = torch.arange(count, device=edges.device).repeat_interleave(2)
    border_degree = edges.new_zeros(vertex_count)
    border_degree.index_add_(0, vertices, torch.ones_like(vertices))
    nonmanifold = edges.new_zeros(vertex_count)
    overfull = torch.cat((oversized_a, oversized_b))
    nonmanifold.index_add_(0, overfull, torch.ones_like(overfull))

    sorted_vertices, order = vertices.sort(stable=True)
    # Source joins the two incident boundaries only at manifold vertices.
    candidate = torch.nonzero(
        (border_degree[sorted_vertices] == 2) & (nonmanifold[sorted_vertices] == 0)
    ).flatten()
    by_vertex = sorted_vertices[candidate]
    assert len(candidate) % 2 == 0
    if not torch.equal(by_vertex[0::2], by_vertex[1::2]):
        raise ValueError("invalid two-edge CuMesh boundary adjacency")
    return b_ids[order[candidate]].reshape(-1, 2).int().contiguous(), vertices


def _fill_holes(vertices, faces, max_hole_perimeter):
    a, b, sizes = _sorted_edges(faces)
    boundary = sizes == 1
    edges = torch.stack((a[boundary], b[boundary]), 1)
    if not edges.shape[0]:
        return vertices, faces
    count = len(edges)
    oversized = sizes > 2
    adjacency, endpoints = _loop_adjacency(
        edges, a[oversized], b[oversized], len(vertices)
    )
    components = _boundary_components(adjacency, count, edges)

    # Test the original is_bound_conn_comp_loop predicate per endpoint. An
    # endpoint must share its vertex and component with another boundary.
    tokens = (components.repeat_interleave(2) << 32) | endpoints
    sorted_tokens, order = tokens.sort(stable=True)
    changed = torch.cat(
        (
            sorted_tokens.new_ones(1, dtype=torch.bool),
            sorted_tokens[1:] != sorted_tokens[:-1],
        )
    )
    starts = torch.nonzero(changed).flatten()
    ends = torch.cat((starts[1:] - 1, starts.new_full((1,), sorted_tokens.numel() - 1)))
    sorted_boundary_ids = order // 2
    has_distinct_boundary = sorted_boundary_ids[starts] != sorted_boundary_ids[ends]
    seen_other = torch.empty_like(tokens, dtype=torch.bool)
    seen_other[order] = has_distinct_boundary[changed.long().cumsum(0) - 1]
    invalid = ~seen_other.reshape(count, 2).all(dim=1)
    bad_components = edges.new_zeros(count)
    bad_components.index_add_(0, components, invalid.long())

    v0 = vertices[edges[:, 1]]
    v1 = vertices[edges[:, 0]]
    dx, dy, dz = (v1 - v0).unbind(dim=1)
    length = (dx * dx + dy * dy + dz * dz).sqrt()
    mid = (v0 + v1) * 0.5
    perimeter = vertices.new_zeros(count)
    perimeter.index_add_(0, components, length)
    loop_size = edges.new_zeros(count)
    loop_size.index_add_(0, components, torch.ones_like(components))
    accept = (bad_components == 0) & (loop_size > 0) & (perimeter < max_hole_perimeter)
    selected = accept[components]
    centers = vertices.new_zeros((count, 3))
    centers.index_add_(0, components, mid)
    new_centers = centers[accept] / loop_size[accept, None]

    # CuMesh emits by compressed component then by the original sorted edge
    # order. The fan orientation uses low bits, high bits, new vertex ID.
    order = torch.argsort(components, stable=True)
    order = order[selected[order]]
    compact = accept.long().cumsum(0) - 1
    new_faces = torch.stack(
        (edges[order, 1], edges[order, 0], compact[components[order]] + len(vertices)),
        1,
    ).int()
    return torch.cat((vertices, new_centers), 0), torch.cat((faces, new_faces), 0)


def fill_holes(vertices, faces, max_hole_perimeter=3e-2):
    if vertices.device.type != "mlu" or faces.device != vertices.device:
        raise ValueError("CuMesh hole fill requires a common MLU device")
    if (
        vertices.dtype != torch.float32
        or faces.dtype != torch.int32
        or vertices.ndim != 2
        or faces.ndim != 2
        or vertices.shape[1] != 3
        or faces.shape[1] != 3
    ):
        raise ValueError("expected fp32 vertices and int32 triangular faces")
    if faces.shape[0] == 0:
        return vertices, faces
    return _fill_holes(vertices, faces, max_hole_perimeter)
