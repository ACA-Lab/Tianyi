"""Cap closed manifold boundaries shorter than the CuMesh threshold."""

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components


def cap_boundaries(vertices, faces, limit):
    a = faces.reshape(-1).astype(np.int64)
    b = faces[:, (1, 2, 0)].reshape(-1).astype(np.int64)
    codes = (np.minimum(a, b) << 32) | np.maximum(a, b)
    edge_key, adjacent_faces = np.unique(codes, return_counts=True)
    nonmanifold_edges = edge_key[adjacent_faces > 2]
    bad_vertices = np.unique(
        np.r_[nonmanifold_edges >> 32, nonmanifold_edges.astype(np.int32)]
    )
    border = edge_key[adjacent_faces == 1]
    low, high = (border >> 32).astype(np.int32), border.astype(np.int32)
    if not len(border):
        return vertices[:0], faces[:0]

    endpoints = np.r_[low, high]
    edge_ids = np.tile(np.arange(len(border), dtype=np.int64), 2)
    order = np.argsort(endpoints, kind="stable")
    endpoints, edge_ids = endpoints[order], edge_ids[order]
    begin = np.r_[0, np.flatnonzero(np.diff(endpoints)) + 1]
    counts = np.diff(np.r_[begin, len(endpoints)])
    manifold_vertices = begin[(counts == 2) & ~np.isin(endpoints[begin], bad_vertices)]
    neighbors = sparse.coo_matrix(
        (
            np.ones(len(manifold_vertices), dtype=bool),
            (edge_ids[manifold_vertices], edge_ids[manifold_vertices + 1]),
        ),
        shape=(len(border), len(border)),
    ).tocsr()
    _, components = connected_components(neighbors, directed=False)
    grouped_endpoint = (components[edge_ids].astype(np.int64) << 32) | endpoints
    codes, occurrences = np.unique(grouped_endpoint, return_counts=True)
    open_components = np.unique((codes[occurrences < 2] >> 32).astype(np.int32))
    closed = ~np.isin(components, open_components)
    low, high, labels = low[closed], high[closed], components[closed]
    if not len(low):
        return vertices[:0], faces[:0]

    order = np.argsort(labels, kind="stable")
    low, high, labels = low[order], high[order], labels[order]
    cuts = np.r_[0, np.flatnonzero(np.diff(labels)) + 1]
    sizes = np.diff(np.r_[cuts, len(labels)])
    edge_lengths = np.sqrt(
        np.sum(np.square(vertices[low] - vertices[high]), axis=1, dtype=np.float32)
    )
    perimeters = np.add.reduceat(edge_lengths, cuts)
    centers = np.add.reduceat(
        (vertices[low] + vertices[high]) * np.float32(0.5), cuts, axis=0
    )
    centers /= sizes[:, None].astype(np.float32)
    selected = perimeters < np.float32(limit)
    cap_edges = np.repeat(selected, sizes)
    ids = np.repeat(
        np.arange(np.count_nonzero(selected)) + len(vertices), sizes[selected]
    )
    cap_faces = np.column_stack((high[cap_edges], low[cap_edges], ids)).astype(
        faces.dtype
    )
    return centers[selected], cap_faces
