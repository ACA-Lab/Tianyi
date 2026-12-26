"""Host BVH queries, mesh connectivity, normals and edge intersections."""

import ctypes

import numpy as np
import torch


def unsigned_distance(bounds, links, triangles, original_ids, points, return_uvw=False):
    arrays = [
        t.detach().cpu().contiguous().numpy()
        for t in (bounds, links, triangles, original_ids, points)
    ]
    b, connections, t, i, p = arrays
    assert (b.dtype, connections.dtype, t.dtype, i.dtype, p.dtype) == (
        np.float32,
        np.int32,
        np.float32,
        np.int64,
        np.float32,
    )
    assert len(connections) == len(b) and len(i) == len(t) and p.shape[-1] == 3
    d = np.empty(p.shape[:-1], np.float32)
    face = np.empty_like(d, dtype=np.int64)
    uv = np.empty_like(p)
    lib = ctypes.CDLL("/opt/tianyi/pixal3d/cubvh_host_builder.so")
    q = lib.cubvh_query_host
    q.restype = None
    v, w = ctypes.c_void_p, ctypes.c_int
    q.argtypes = [v, v, w, v, v, w, v, w, v, v, v]
    q(
        b.ctypes.data,
        connections.ctypes.data,
        len(b),
        t.ctypes.data,
        i.ctypes.data,
        len(t),
        p.ctypes.data,
        p.size // 3,
        d.ctypes.data,
        face.ctypes.data,
        uv.ctypes.data,
    )
    return (
        torch.from_numpy(d).to(points.device),
        torch.from_numpy(face).to(points.device),
        torch.from_numpy(uv).to(points.device) if return_uvw else None,
    )


def _boundary_components(pairs, count, tensor):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    x = pairs.detach().cpu().long().numpy().reshape(-1, 2)
    graph = coo_matrix((np.ones(len(x), np.uint8), x.T), shape=(count, count))
    _, label = connected_components(graph, directed=False)
    root = np.full(count, count, np.int64)
    np.minimum.at(root, label, np.arange(count))
    return torch.from_numpy(root[label]).to(tensor.device)


def vertex_normals(vertices, faces):
    x = vertices.detach().cpu().numpy()
    t = faces.detach().cpu().numpy()
    left = x[t[:, 1]] - x[t[:, 0]]
    right = x[t[:, 2]] - x[t[:, 0]]
    face = np.empty_like(left)
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        face[:, i] = left[:, j].astype(float) * right[:, k] - left[:, k] * right[:, j]
    y = np.zeros_like(x)
    np.add.at(y, t.ravel(), face.repeat(3, axis=0))
    lengths = np.sqrt(np.sum(y * y, axis=1))
    good = lengths > 0
    y[good] /= lengths[good, None]
    if not good.all():
        first = np.full(len(x), len(face), np.int64)
        np.minimum.at(first, t.ravel(), np.repeat(np.arange(len(t)), 3))
        mask = (~good) & (first < len(t))
        y[mask] = face[first[mask]]
    return torch.from_numpy(y).to(vertices.device)


def intersections(coords, distances):
    x = coords.detach().cpu().numpy()
    d = distances.detach().cpu().numpy()
    acc = np.zeros_like(x, dtype=np.float32)
    cnt = np.zeros(len(x), np.int32)
    direction = np.zeros_like(x)
    for ax in range(3):
        for u in range(2):
            for v in range(2):
                delta = ([0, u, v], [u, 0, v], [u, v, 0])[ax]
                pos = delta[0] + delta[1] * 2 + delta[2] * 4
                connections, r = d[:, pos], d[:, pos + (1 << ax)]
                a = connections < 0
                b = r < 0
                hit = a != b
                z = (x[hit] + delta).astype(np.float32)
                z[:, ax] += -connections[hit] / (r[hit] - connections[hit])
                acc[hit] += z
                cnt += hit
                if u == v == 1:
                    direction[:, ax] = a.astype(np.int32) - b.astype(np.int32)
    acc /= np.maximum(cnt, 1)[:, None].astype(np.float32)
    acc[cnt == 0] = x[cnt == 0] + 0.5
    return torch.from_numpy(acc).to(coords.device), torch.from_numpy(direction).to(
        coords.device
    )
