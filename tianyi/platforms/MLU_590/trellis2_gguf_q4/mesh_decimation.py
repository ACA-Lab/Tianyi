"""Quadratic error mesh decimation on MLU."""

import struct

import numpy as np
import torch


def checked_adjacency_total(lengths, max_per_item):
    # Each chunk's worst-case sum fits int32; transfer only scalar scheduling metadata.
    n = lengths.numel()
    if not n:
        return 0
    width = min(n, max(1, 2147483647 // max(1, max_per_item)))
    pad = (-n) % width
    padded = (
        torch.cat((lengths, torch.zeros(pad, dtype=torch.int32, device=lengths.device)))
        if pad
        else lengths
    )
    chunks = padded.reshape(-1, width).sum(dim=1, dtype=torch.int32).cpu().tolist()
    total = sum(int(x) for x in chunks)
    if total > 2147483647:
        raise OverflowError("MLU adjacency index range exceeded")
    return total


def vertex_quadrics(
    verts: torch.Tensor, faces: torch.Tensor, chunk_faces=131072
) -> torch.Tensor:
    if verts.device.type != "mlu" or faces.device.type != "mlu":
        raise ValueError("vertex_quadrics requires MLU inputs")
    if verts.dtype != torch.float32 or faces.dtype != torch.int32:
        raise ValueError("expected float32 vertices and int32 faces")
    out = torch.zeros((verts.shape[0], 10), dtype=verts.dtype, device=verts.device)
    for start in range(0, faces.shape[0], chunk_faces):
        fc = faces[start : start + chunk_faces]
        v = verts[fc.to(torch.int64)]
        a, b, c = v[:, 0], v[:, 1], v[:, 2]
        n = torch.cross(b - a, c - a, dim=-1)
        length = torch.sqrt((n * n).sum(dim=-1, keepdim=True))
        n = n / torch.where(length > 1e-20, length, torch.ones_like(length))
        d = -(n * a).sum(dim=-1)
        x, y, z = n[:, 0], n[:, 1], n[:, 2]
        q = torch.stack(
            (x * x, x * y, x * z, x * d, y * y, y * z, y * d, z * z, z * d, d * d),
            dim=1,
        )
        indices = fc.reshape(-1, 1).expand(-1, 10).to(torch.int64)
        out.scatter_add_(0, indices, q.repeat_interleave(3, dim=0))
    return out


def edges_and_boundary(faces: torch.Tensor, vertex_count: int):
    """Enumerate mesh edges and mark boundary vertices."""
    if faces.device.type != "mlu" or faces.dtype != torch.int32:
        raise ValueError("expected MLU int32 faces")
    if vertex_count < 0:
        raise ValueError("invalid vertex count")
    a = faces[:, (0, 1, 2)]
    b = faces[:, (1, 2, 0)]
    pairs = torch.stack((torch.minimum(a, b), torch.maximum(a, b)), dim=-1).reshape(
        -1, 2
    )
    if pairs.shape[0] > 2147483647:
        raise OverflowError("MLU edge index range exceeded")
    # Stable lexicographic sorting of two int32 columns matches unsigned packed CUDA keys.
    by_second = torch.argsort(pairs[:, 1], stable=True).to(torch.int32)
    by_first = torch.argsort(pairs[by_second.to(torch.int64), 0], stable=True).to(
        torch.int32
    )
    ordered = pairs[by_second[by_first.to(torch.int64)].to(torch.int64)]
    starts = torch.cat(
        (
            torch.ones(1, dtype=torch.bool, device=faces.device),
            (ordered[1:] != ordered[:-1]).any(dim=1),
        )
    )
    indexes = torch.nonzero(starts).reshape(-1).to(torch.int32)
    edges = ordered[indexes.to(torch.int64)]
    ends = torch.cat(
        (
            indexes[1:],
            torch.full((1,), pairs.shape[0], dtype=torch.int32, device=faces.device),
        )
    )
    counts = ends - indexes
    boundary = torch.zeros(vertex_count, dtype=torch.int32, device=faces.device)
    endpoints = edges[counts == 1].reshape(-1).to(torch.int64)
    boundary.scatter_(0, endpoints, 1)
    return edges, counts, boundary


def edge_costs(
    verts,
    faces,
    edges,
    boundary,
    qems,
    lam_len,
    lam_skinny,
    _csr=None,
    chunk_edges=131072,
):
    """Compute edge collapse costs from vertex quadrics."""
    if any(t.device.type != "mlu" for t in (verts, faces, edges, boundary, qems)):
        raise ValueError("MLU inputs required")
    nv = verts.shape[0]
    ne = edges.shape[0]
    if max(nv, ne, faces.numel()) > 2147483647:
        raise OverflowError("MLU index range exceeded")
    if _csr is None:
        flat = faces.reshape(-1)
        order = torch.argsort(flat).to(torch.int32)
        face_id = torch.div(order, 3, rounding_mode="floor")
        counts = torch.zeros(nv, dtype=torch.int32, device=verts.device)
        counts.scatter_add_(
            0, flat.to(torch.int64), torch.ones_like(flat, dtype=torch.int32)
        )
        offsets = torch.cumsum(counts, 0, dtype=torch.int32) - counts
        _csr = (face_id, counts, offsets)
    if ne > chunk_edges:
        return torch.cat(
            [
                edge_costs(
                    verts,
                    faces,
                    edges[i : i + chunk_edges],
                    boundary,
                    qems,
                    lam_len,
                    lam_skinny,
                    _csr,
                    chunk_edges,
                )
                for i in range(0, ne, chunk_edges)
            ]
        )
    face_id, counts, offsets = _csr
    e0 = edges[:, 0].to(torch.int64)
    e1 = edges[:, 1].to(torch.int64)
    v0, v1 = verts[e0], verts[e1]
    b0, b1 = boundary[e0].bool(), boundary[e1].bool()
    w = torch.where(
        b0 & ~b1,
        torch.ones_like(b0, dtype=verts.dtype),
        torch.where(
            ~b0 & b1,
            torch.zeros_like(b0, dtype=verts.dtype),
            torch.full_like(b0, 0.5, dtype=verts.dtype),
        ),
    )
    v = v0 * w[:, None] + v1 * (1 - w[:, None])
    q = qems[e0] + qems[e1]
    x, y, z = v[:, 0], v[:, 1], v[:, 2]
    cost = (
        q[:, 0] * x * x
        + 2 * q[:, 1] * x * y
        + 2 * q[:, 2] * x * z
        + 2 * q[:, 3] * x
        + q[:, 4] * y * y
        + 2 * q[:, 5] * y * z
        + 2 * q[:, 6] * y
        + q[:, 7] * z * z
        + 2 * q[:, 8] * z
        + q[:, 9]
    )
    el2 = ((v1 - v0) ** 2).sum(dim=1)
    cost = cost + lam_len * el2
    skinny_sum = torch.zeros(ne, dtype=verts.dtype, device=verts.device)
    ntri = torch.zeros(ne, dtype=torch.int32, device=verts.device)
    flips = torch.zeros(ne, dtype=torch.int32, device=verts.device)
    for keep, other in ((e0, e1), (e1, e0)):
        lengths = counts[keep]
        total = checked_adjacency_total(lengths, faces.numel())
        if total > 2147483647:
            raise OverflowError("MLU adjacency index range exceeded")
        edgeid = torch.repeat_interleave(
            torch.arange(ne, dtype=torch.int32, device=verts.device), lengths
        ).to(torch.int64)
        starts = torch.repeat_interleave(
            torch.cumsum(lengths, 0, dtype=torch.int32) - lengths, lengths
        )
        local = torch.arange(total, dtype=torch.int32, device=verts.device) - starts
        adj = offsets[keep[edgeid]] + local
        fi = face_id[adj.to(torch.int64)].to(torch.int64)
        tri = faces[fi].to(torch.int64)
        valid = ~(tri == other[edgeid, None]).any(dim=1)
        old = verts[tri]
        new = torch.where(
            (tri == keep[edgeid, None])[:, :, None], v[edgeid, None, :], old
        )
        on = torch.cross(old[:, 1] - old[:, 0], old[:, 2] - old[:, 0], dim=-1)
        e_1 = new[:, 1] - new[:, 0]
        e_2 = new[:, 2] - new[:, 0]
        nn = torch.cross(e_1, e_2, dim=-1)
        e_0 = new[:, 2] - new[:, 1]
        flip = ((on * nn).sum(dim=1) < 0) & valid
        area = 0.5 * torch.sqrt((nn * nn).sum(dim=1))
        denom = (
            (e_0 * e_0).sum(dim=1) + (e_1 * e_1).sum(dim=1) + (e_2 * e_2).sum(dim=1)
        ).clamp_min(1e-12)
        skinny = (1 - (4 * 1.7320508 * area / denom).clamp(0, 1)) * valid
        skinny_sum.scatter_add_(0, edgeid, skinny)
        ntri.scatter_add_(0, edgeid, valid.to(torch.int32))
        flips.scatter_add_(0, edgeid, flip.to(torch.int32))
    cost = cost + lam_skinny * (skinny_sum / ntri.clamp_min(1)) * el2
    return torch.where(flips > 0, torch.full_like(cost, float("inf")), cost)


def collapse_round(verts, faces, edges, boundary, cost, threshold, chunk_edges=131072):
    """Propagate edge priorities, collapse winners and compact the mesh."""
    if any(t.device.type != "mlu" for t in (verts, faces, edges, boundary, cost)):
        raise ValueError("MLU inputs required")
    nv, nf, ne = verts.shape[0], faces.shape[0], edges.shape[0]
    if max(nv, nf, ne, faces.numel()) > 2147483647:
        raise OverflowError("MLU index range exceeded")
    flat = faces.reshape(-1)
    order = torch.argsort(flat).to(torch.int32)
    face_ids = torch.div(order, 3, rounding_mode="floor")
    counts = torch.zeros(nv, dtype=torch.int32, device=verts.device)
    counts.scatter_add_(
        0, flat.to(torch.int64), torch.ones_like(flat, dtype=torch.int32)
    )
    offsets = torch.cumsum(counts, 0, dtype=torch.int32) - counts

    def incident_chunks():
        for start in range(0, ne, chunk_edges):
            part = edges[start : start + chunk_edges]
            count = part.shape[0]
            for col in (0, 1):
                endpoints = part[:, col].to(torch.int64)
                lengths = counts[endpoints]
                total = checked_adjacency_total(lengths, faces.numel())
                local_eid = torch.repeat_interleave(
                    torch.arange(count, dtype=torch.int32, device=verts.device), lengths
                ).to(torch.int64)
                starts = torch.repeat_interleave(
                    torch.cumsum(lengths, 0, dtype=torch.int32) - lengths, lengths
                )
                local = (
                    torch.arange(total, dtype=torch.int32, device=verts.device) - starts
                )
                fid = face_ids[
                    (offsets[endpoints[local_eid]] + local).to(torch.int64)
                ].to(torch.int64)
                yield local_eid + start, fid

    # Preserve CUDA's unsigned float-bit then edge-id atomicMin order, using three bounded passes.
    signed = cost.contiguous().view(torch.int32)
    rank = torch.bitwise_xor(signed, -2147483648)
    minrank = torch.full((nf,), 2147483647, dtype=torch.int32, device=verts.device)
    for ei, fi in incident_chunks():
        minrank.scatter_reduce_(0, fi, rank[ei], reduce="amin", include_self=True)
    winner = torch.full((nf,), 2147483647, dtype=torch.int32, device=verts.device)
    for ei, fi in incident_chunks():
        candidates = torch.where(
            rank[ei] == minrank[fi],
            ei.to(torch.int32),
            torch.full_like(ei, 2147483647, dtype=torch.int32),
        )
        winner.scatter_reduce_(0, fi, candidates, reduce="amin", include_self=True)
    rejected = torch.zeros(ne, dtype=torch.int32, device=verts.device)
    for ei, fi in incident_chunks():
        rejected.scatter_reduce_(
            0, ei, (winner[fi] != ei).to(torch.int32), reduce="amax", include_self=True
        )
    accepted = (rejected == 0) & (cost <= threshold)
    chosen = edges[accepted].to(torch.int64)
    e0, e1 = chosen[:, 0], chosen[:, 1]
    w = torch.where(
        boundary[e0].bool() & ~boundary[e1].bool(),
        torch.ones_like(e0, dtype=verts.dtype),
        torch.where(
            ~boundary[e0].bool() & boundary[e1].bool(),
            torch.zeros_like(e0, dtype=verts.dtype),
            torch.full_like(e0, 0.5, dtype=verts.dtype),
        ),
    )
    outv = verts.clone()
    outv[e0] = verts[e0] * w[:, None] + verts[e1] * (1 - w[:, None])
    dead = torch.zeros(nv, dtype=torch.bool, device=verts.device)
    dead[e1] = True
    remap = torch.arange(nv, dtype=torch.int32, device=verts.device)
    remap[e1] = e0.to(torch.int32)
    updated = remap[faces.to(torch.int64)]
    keep = ~dead
    scan = torch.cumsum(keep.to(torch.int32), 0, dtype=torch.int32) - keep.to(
        torch.int32
    )
    comp = scan[updated.to(torch.int64)]
    valid = (
        (comp[:, 0] != comp[:, 1])
        & (comp[:, 1] != comp[:, 2])
        & (comp[:, 0] != comp[:, 2])
    )
    return outv[keep], comp[valid], accepted


def decimate_qem_mlu(verts, faces, target_faces):
    """Use the CUDA scalar stopping schedule for MLU collapse rounds."""
    if verts.device.type != "mlu" or faces.device.type != "mlu":
        raise ValueError("MLU inputs required")
    if verts.shape[0] <= 0 or faces.shape[0] <= 0:
        raise ValueError("empty mesh")

    def f32(x):
        return struct.unpack("f", struct.pack("f", x))[0]

    prev = faces.shape[0]
    stalls = 0
    threshold = f32(1e-8)
    rounds = 0
    while rounds < 400 and faces.shape[0] > target_faces:
        edges, _, boundary = edges_and_boundary(faces, verts.shape[0])
        q = vertex_quadrics(verts, faces)
        cost = edge_costs(verts, faces, edges, boundary, q, 1e-2, 1e-3)
        verts, faces, _ = collapse_round(verts, faces, edges, boundary, cost, threshold)
        rounds += 1
        current = faces.shape[0]
        if current <= target_faces:
            break
        removed = prev - current
        if removed <= 0:
            stalls += 1
            if stalls >= 2:
                threshold = f32(threshold * 10.0)
                stalls = 0
        else:
            stalls = 0
            if f32(removed / prev) < f32(1e-2):
                threshold = f32(threshold * 10.0)
        prev = current
        if threshold > 1e12:
            break
    if not verts.shape[0] or not faces.shape[0]:
        raise RuntimeError("empty output mesh")
    return verts, faces, rounds


def run(vertex_bytes, face_bytes, target):
    v = (
        torch.frombuffer(bytearray(vertex_bytes), dtype=torch.float32)
        .reshape(-1, 3)
        .to("mlu")
    )
    f = (
        torch.frombuffer(bytearray(face_bytes), dtype=torch.int32)
        .reshape(-1, 3)
        .to("mlu")
    )
    v, f, rounds = decimate_qem_mlu(v, f, int(target))
    # Author's CUDA implementation also does its final referenced-vertex compaction on host.
    hv = v.cpu().numpy()
    hf = f.cpu().numpy()
    ids = {}
    ordered = []
    flat = []
    for x in hf.flat:
        i = int(x)
        if i not in ids:
            ids[i] = len(ordered)
            ordered.append(i)
        flat.append(ids[i])
    outv = np.ascontiguousarray(hv[ordered], dtype=np.float32)
    outf = np.asarray(flat, dtype=np.int32)
    print(
        "QEM_MLU_DONE rounds=%d vertices=%d faces=%d"
        % (rounds, len(outv), len(outf) // 3),
        flush=True,
    )
    return outv.tobytes(), outf.tobytes()
