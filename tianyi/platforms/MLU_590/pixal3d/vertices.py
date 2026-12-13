"""CuMesh's original incident-face counts, fill, and FP32 vertex normal rule."""

import torch
import triton
import triton.language as tl


@triton.jit
def _count_faces(faces, counts, face_count, BLOCK: tl.constexpr):
    face = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = face < face_count
    for corner in tl.static_range(3):
        vertex = tl.load(faces + face * 3 + corner, live, 0)
        tl.atomic_add(counts + vertex, 1, live, sem="relaxed")


@triton.jit
def _fill_faces(faces, counts, offsets, incident, face_count, BLOCK: tl.constexpr):
    face = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = face < face_count
    for corner in tl.static_range(3):
        vertex = tl.load(faces + face * 3 + corner, live, 0)
        start = tl.load(offsets + vertex, live, 0)
        slot = tl.atomic_add(counts + vertex, 1, live, sem="relaxed")
        tl.store(incident + start + slot, face, live)


@triton.jit
def _component(vertices, a, b, c, axis: tl.constexpr, live):
    aix = tl.load(vertices + 3 * a + (axis + 1) % 3, live, 0.0)
    aiy = tl.load(vertices + 3 * a + (axis + 2) % 3, live, 0.0)
    bx = tl.load(vertices + 3 * b + (axis + 1) % 3, live, 0.0) - aix
    by = tl.load(vertices + 3 * b + (axis + 2) % 3, live, 0.0) - aiy
    cx = tl.load(vertices + 3 * c + (axis + 1) % 3, live, 0.0) - aix
    cy = tl.load(vertices + 3 * c + (axis + 2) % 3, live, 0.0) - aiy
    return tl.fma(bx, cy, -by * cx)


@triton.jit
def _vertex_normals(
    vertices, faces, offsets, incident, output, count, BLOCK: tl.constexpr
):
    vertex = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = vertex < count
    start = tl.load(offsets + vertex, live, 0)
    stop = tl.load(offsets + vertex + 1, live, 0)
    nx = tl.zeros((BLOCK,), tl.float32)
    ny = tl.zeros((BLOCK,), tl.float32)
    nz = tl.zeros((BLOCK,), tl.float32)
    first_x = tl.zeros((BLOCK,), tl.float32)
    first_y = tl.zeros((BLOCK,), tl.float32)
    first_z = tl.zeros((BLOCK,), tl.float32)
    for step in range(tl.max(stop - start, axis=0)):
        active = live & (start + step < stop)
        face = tl.load(incident + start + step, active, 0)
        a = tl.load(faces + face * 3, active, 0)
        b = tl.load(faces + face * 3 + 1, active, 0)
        c = tl.load(faces + face * 3 + 2, active, 0)
        vx = _component(vertices, a, b, c, 0, active)
        vy = _component(vertices, a, b, c, 1, active)
        vz = _component(vertices, a, b, c, 2, active)
        nx += vx
        ny += vy
        nz += vz
        first_x = tl.where(step == 0, vx, first_x)
        first_y = tl.where(step == 0, vy, first_y)
        first_z = tl.where(step == 0, vz, first_z)
    inverse = tl.rsqrt(nx * nx + ny * ny + nz * nz)
    nx *= inverse
    ny *= inverse
    nz *= inverse
    fallback = nx != nx
    tl.store(output + vertex * 3, tl.where(fallback, first_x, nx), live)
    tl.store(output + vertex * 3 + 1, tl.where(fallback, first_y, ny), live)
    tl.store(output + vertex * 3 + 2, tl.where(fallback, first_z, nz), live)


def vertex_normals(vertices, faces):
    if vertices.device.type != "mlu" or faces.device != vertices.device:
        raise ValueError("CuMesh vertex normals require a common MLU device")
    if (
        vertices.dtype != torch.float32
        or faces.dtype != torch.int32
        or vertices.ndim != 2
        or faces.ndim != 2
        or vertices.shape[1] != 3
        or faces.shape[1] != 3
    ):
        raise ValueError("expected fp32 [V,3] vertices and int32 [F,3] faces")
    if vertices.shape[0] == 0 or faces.shape[0] == 0:
        raise ValueError("CuMesh normal calculation requires an active mesh")
    vertices, faces = vertices.contiguous(), faces.contiguous()
    block = 128
    counts = faces.new_zeros(vertices.shape[0])
    face_grid = (triton.cdiv(faces.shape[0], block),)
    _count_faces[face_grid](faces, counts, faces.shape[0], block)
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0, dtype=torch.int32)))
    counts.zero_()
    incident = faces.new_empty(faces.numel())
    _fill_faces[face_grid](faces, counts, offsets, incident, faces.shape[0], block)
    normals = torch.empty_like(vertices)
    _vertex_normals[(triton.cdiv(vertices.shape[0], block),)](
        vertices, faces, offsets, incident, normals, vertices.shape[0], block
    )
    return normals
