"""Clip each face into the current viewport and build fixed-point triangles."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import (
    CR_SUBPIXEL_LOG2,
    clip_triangle_with_frustum,
    interpolate_vertex,
    setup_triangle,
    snap_triangle,
    transform_vertex,
)

M32 = 0xFFFFFFFF


def u32(value):
    return int(value) & M32


def s32(value):
    value = int(value) & M32
    return value - (1 << 32) if value & (1 << 31) else value


def add_add(a, b, c):
    return u32(u32(a) + u32(b) + u32(c))


def add_sub(a, b, c):
    # vsub.u32.u32.u32.add with operands a, c, b.
    return u32(u32(a) + u32(b) - u32(c))


@dataclass(frozen=True)
class Candidate:
    triangle_index: int
    polygon_triangle_index: int
    vertices: tuple
    snapped: tuple
    reciprocal_w: tuple
    lower: tuple
    upper: tuple
    d1: tuple
    d2: tuple
    area: int


def prepare_triangle(p0, p1, p2, lo, hi, viewport):
    """Port TriangleSetup.inl prepareTriangle(), including its sample-AABB cull."""
    d1 = (s32(p1[0] - p0[0]), s32(p1[1] - p0[1]))
    d2 = (s32(p2[0] - p0[0]), s32(p2[1] - p0[1]))
    # C++ S32 multiplication/subtraction in the fixed kernel wraps modulo
    # 2^32; Python integers must be narrowed explicitly.
    area = s32(d1[0] * d2[1] - d1[1] * d2[0])
    if area == 0:
        return False, "degenerate_area", d1, d2, area
    sample_size = 1 << CR_SUBPIXEL_LOG2
    bias_x = (viewport.size_x << (CR_SUBPIXEL_LOG2 - 1)) - (sample_size >> 1)
    bias_y = (viewport.size_y << (CR_SUBPIXEL_LOG2 - 1)) - (sample_size >> 1)
    lox = s32(add_add(lo[0], sample_size - 1, bias_x)) & -sample_size
    loy = s32(add_add(lo[1], sample_size - 1, bias_y)) & -sample_size
    hix = s32(u32(hi[0] + bias_x)) & -sample_size
    hiy = s32(u32(hi[1] + bias_y)) & -sample_size
    if lox > hix or loy > hiy:
        return False, "between_pixels_empty", d1, d2, area
    diff = s32(u32((hix + hiy) - lox - loy))
    if diff <= sample_size:
        t0 = (s32(add_sub(p0[0], bias_x, lox)), s32(add_sub(p0[1], bias_y, loy)))
        t1 = (s32(add_sub(p1[0], bias_x, lox)), s32(add_sub(p1[1], bias_y, loy)))
        t2 = (s32(add_sub(p2[0], bias_x, lox)), s32(add_sub(p2[1], bias_y, loy)))
        e0 = s32(t0[0] * t1[1] - t0[1] * t1[0])
        e1 = s32(t1[0] * t2[1] - t1[1] * t2[0])
        e2 = s32(t2[0] * t0[1] - t2[1] * t0[0])
        if area < 0:
            e0, e1, e2 = -e0, -e1, -e2
        if e0 < 0 or e1 < 0 or e2 < 0:
            if diff == 0:
                return False, "between_pixels_lower_sample", d1, d2, area
            t0 = (s32(add_sub(p0[0], bias_x, hix)), s32(add_sub(p0[1], bias_y, hiy)))
            t1 = (s32(add_sub(p1[0], bias_x, hix)), s32(add_sub(p1[1], bias_y, hiy)))
            t2 = (s32(add_sub(p2[0], bias_x, hix)), s32(add_sub(p2[1], bias_y, hiy)))
            e0 = s32(t0[0] * t1[1] - t0[1] * t1[0])
            e1 = s32(t1[0] * t2[1] - t1[1] * t2[0])
            e2 = s32(t2[0] * t0[1] - t2[1] * t0[0])
            if area < 0:
                e0, e1, e2 = -e0, -e1, -e2
            if e0 < 0 or e1 < 0 or e2 < 0:
                return False, "between_pixels_upper_sample", d1, d2, area
    return True, None, d1, d2, area


def cull_plane(vertices):
    v0, v1, v2 = vertices
    tests = (
        ("+x", lambda v: v.w < +v.x),
        ("-x", lambda v: v.w < -v.x),
        ("+y", lambda v: v.w < +v.y),
        ("-y", lambda v: v.w < -v.y),
        ("+z", lambda v: v.w < +v.z),
        ("-z", lambda v: v.w < -v.z),
    )
    for name, predicate in tests:
        if predicate(v0) and predicate(v1) and predicate(v2):
            return name
    return None


def process_viewport(positions, triangles, viewport):
    setups = []
    for face_index, face in enumerate(triangles):
        transformed = [
            transform_vertex(positions[vertex_index], viewport) for vertex_index in face
        ]
        if any(
            not np.isfinite([vertex.x, vertex.y, vertex.z, vertex.w]).all()
            for vertex in transformed
        ):
            raise ValueError("nonfinite viewport coordinates")
        outside = any(
            vertex.w < abs(vertex.x)
            or vertex.w < abs(vertex.y)
            or vertex.w < abs(vertex.z)
            for vertex in transformed
        )
        if outside:
            plane = cull_plane(transformed)
            if plane is not None:
                continue
        inside = all(
            vertex.w >= max(abs(vertex.x), abs(vertex.y), abs(vertex.z))
            for vertex in transformed
        )
        if inside and any(vertex.w == 0 for vertex in transformed):
            raise ValueError("zero homogeneous coordinate")
        if inside:
            candidates = [((transformed[0], transformed[1], transformed[2]), 0)]
        else:
            poly, delta1, delta2 = clip_triangle_with_frustum(transformed)
            if len(poly) < 3:
                continue
            base = interpolate_vertex(transformed[0], delta1, delta2, *poly[0])
            second = interpolate_vertex(transformed[0], delta1, delta2, *poly[1])
            candidates = []
            for index in range(2, len(poly)):
                third = interpolate_vertex(transformed[0], delta1, delta2, *poly[index])
                candidates.append(((base, second, third), index - 1))
                second = third
        candidate_w_zero = any(
            vertex.w == 0 for triangle, _ in candidates for vertex in triangle
        )
        candidate_nonfinite = any(
            not np.isfinite([vertex.x, vertex.y, vertex.z, vertex.w]).all()
            for triangle, _ in candidates
            for vertex in triangle
        )
        if candidate_w_zero or candidate_nonfinite:
            raise ValueError("invalid clipped triangle")
        visible = []
        for triangle, polygon_index in candidates:
            snapped, reciprocal_w, lo, hi = snap_triangle(triangle, viewport)
            ok, _, d1, d2, area = prepare_triangle(
                snapped[0], snapped[1], snapped[2], lo, hi, viewport
            )
            if not ok:
                continue
            visible.append(
                Candidate(
                    face_index,
                    polygon_index,
                    triangle,
                    snapped,
                    reciprocal_w,
                    lo,
                    hi,
                    d1,
                    d2,
                    area,
                )
            )
        single = len(visible) == 1
        for visible_index, candidate in enumerate(visible):
            queue_subindex = 7 if single else visible_index
            setup = setup_triangle(
                candidate.triangle_index + 1,
                visible_index,
                queue_subindex,
                candidate.vertices,
                candidate.reciprocal_w,
                candidate.snapped,
                candidate.area,
                candidate.d1,
                candidate.d2,
                viewport,
            )
            setups.append(setup)

    return setups
