"""Clip-space vertices, edge equations and per-pixel barycentric weights."""

from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np

from .fp32 import (
    U32_MAX,
    f32,
    f32_bits,
    fadd,
    fdiv,
    ffma,
    fmax,
    fmul,
    fsub,
)

CR_MAXVIEWPORT_LOG2 = 11
CR_SUBPIXEL_LOG2 = 4
CR_MAXBINS_LOG2 = 4
CR_BIN_LOG2 = 4
CR_TILE_LOG2 = 3
CR_MAXVIEWPORT_SIZE = 1 << CR_MAXVIEWPORT_LOG2
CR_SUBPIXEL_SIZE = 1 << CR_SUBPIXEL_LOG2
CR_TILE_SIZE = 1 << CR_TILE_LOG2
CR_LERP_ERROR = 2200 << 3
CR_DEPTH_MIN = CR_LERP_ERROR
CR_DEPTH_MAX = (1 << 32) - 1 - CR_LERP_ERROR
U64_MASK = (1 << 64) - 1


def f32_to_s32_sat(value):
    rounded = np.rint(f32(value))
    return int(np.clip(rounded, -2147483648, 2147483647))


def f32_to_u32_sat(value):
    rounded = np.rint(f32(value))
    return int(np.clip(rounded, 0, U32_MAX))


def u32(value):
    return value & U32_MAX


def s32(value):
    value &= U32_MAX
    return value - (1 << 32) if value & (1 << 31) else value


@dataclass(frozen=True)
class ClipVertex:
    x: np.float32
    y: np.float32
    z: np.float32
    w: np.float32


@dataclass(frozen=True)
class Viewport:
    offset_x: int
    offset_y: int
    size_x: int
    size_y: int
    xs: np.float32
    xo: np.float32
    ys: np.float32
    yo: np.float32


@dataclass(frozen=True)
class TriangleSetup:
    face_id: int
    subtriangle_index: int
    p0: Tuple[int, int]
    p1: Tuple[int, int]
    p2: Tuple[int, int]
    d1: Tuple[int, int]
    d2: Tuple[int, int]
    area: int
    zx: int
    zy: int
    zb: int
    queue_key: int
    queue_subtriangle_index: int


def render_dimensions(width, height):
    return (height + CR_TILE_SIZE - 1) & -CR_TILE_SIZE, (
        width + CR_TILE_SIZE - 1
    ) & -CR_TILE_SIZE


def viewport_layout(width=4096, height=4096):
    """Reproduce torch_rasterize.cpp's viewport partition and transform."""
    width = (width + CR_TILE_SIZE - 1) & -CR_TILE_SIZE
    height = (height + CR_TILE_SIZE - 1) & -CR_TILE_SIZE
    tile_count_x = (width + CR_MAXVIEWPORT_SIZE - 1) // CR_MAXVIEWPORT_SIZE
    tile_count_y = (height + CR_MAXVIEWPORT_SIZE - 1) // CR_MAXVIEWPORT_SIZE
    tile_size_x = (
        (width + tile_count_x - 1) // tile_count_x + CR_TILE_SIZE - 1
    ) & -CR_TILE_SIZE
    tile_size_y = (
        (height + tile_count_y - 1) // tile_count_y + CR_TILE_SIZE - 1
    ) & -CR_TILE_SIZE
    views = []
    for tile_y in range(tile_count_y):
        for tile_x in range(tile_count_x):
            offset_x = tile_x * tile_size_x
            offset_y = tile_y * tile_size_y
            size_x = min(width - offset_x, tile_size_x)
            size_y = min(height - offset_y, tile_size_y)
            xs = fdiv(width, size_x)
            xo = fdiv(width - size_x - 2 * offset_x, size_x)
            ys = fdiv(height, size_y)
            yo = fdiv(height - size_y - 2 * offset_y, size_y)
            views.append(Viewport(offset_x, offset_y, size_x, size_y, xs, xo, ys, yo))
    return views


def triidx_to_float(value):
    if value <= 0x01000000:
        return np.float32(value)
    bits = 0x4A800000 + value
    return np.asarray(bits & U32_MAX, dtype=np.uint32).view(np.float32)


def transform_vertex(vertex: Sequence[float], viewport: Viewport):
    x, y, z, w = (f32(value) for value in vertex)
    # "v.xy * scale + product" expression.  The calls must remain in this
    # operand order to preserve the fixed binary's rounding.
    return ClipVertex(
        x=ffma(x, viewport.xs, fmul(w, viewport.xo)),
        y=ffma(y, viewport.ys, fmul(w, viewport.yo)),
        z=z,
        w=w,
    )


def clip_polygon_with_plane(poly, v0, v1, v2):
    if len(poly) < 3:
        return []
    result = []
    ai = len(poly) - 1
    a1, a2 = poly[ai]
    # the source's v0 + v1*b1 + v2*b2 order.
    av = ffma(v2, a2, ffma(v1, a1, v0))
    for b1, b2 in poly:
        bv = ffma(v2, b2, ffma(v1, b1, v0))
        if fmul(av, bv) < f32(0):
            bc = fdiv(av, fsub(av, bv))
            ac = fsub(f32(1), bc)
            result.append(
                (
                    ffma(b1, bc, fmul(a1, ac)),
                    ffma(b2, bc, fmul(a2, ac)),
                )
            )
        if bv >= f32(0):
            result.append((b1, b2))
        ai = b1, b2
        a1, a2 = ai
        av = bv
    return result


def clip_triangle_with_frustum(vertices):
    v0, v1, v2 = vertices
    d1 = ClipVertex(
        fsub(v1.x, v0.x),
        fsub(v1.y, v0.y),
        fsub(v1.z, v0.z),
        fsub(v1.w, v0.w),
    )
    d2 = ClipVertex(
        fsub(v2.x, v0.x),
        fsub(v2.y, v0.y),
        fsub(v2.z, v0.z),
        fsub(v2.w, v0.w),
    )
    poly = [
        (f32(0), f32(0)),
        (f32(1), f32(0)),
        (f32(0), f32(1)),
    ]
    for coord in ("x", "y", "z"):
        values = [getattr(vertex, coord) for vertex in vertices]
        if any(
            getattr(vertex, "w") < abs(value) for vertex, value in zip(vertices, values)
        ):
            poly = clip_polygon_with_plane(
                poly,
                fadd(v0.w, getattr(v0, coord)),
                fadd(d1.w, getattr(d1, coord)),
                fadd(d2.w, getattr(d2, coord)),
            )
            poly = clip_polygon_with_plane(
                poly,
                fsub(v0.w, getattr(v0, coord)),
                fsub(d1.w, getattr(d1, coord)),
                fsub(d2.w, getattr(d2, coord)),
            )
    return poly, d1, d2


def interpolate_vertex(v0, d1, d2, b1, b2):
    return ClipVertex(
        ffma(d2.x, b2, ffma(d1.x, b1, v0.x)),
        ffma(d2.y, b2, ffma(d1.y, b1, v0.y)),
        ffma(d2.z, b2, ffma(d1.z, b1, v0.z)),
        ffma(d2.w, b2, ffma(d1.w, b1, v0.w)),
    )


def snap_triangle(vertices, viewport):
    rcp = [fdiv(f32(1), vertex.w) for vertex in vertices]
    view_scale_x = f32(viewport.size_x << (CR_SUBPIXEL_LOG2 - 1))
    view_scale_y = f32(viewport.size_y << (CR_SUBPIXEL_LOG2 - 1))
    snapped = []
    for vertex, reciprocal in zip(vertices, rcp):
        snapped.append(
            (
                f32_to_s32_sat(fmul(fmul(vertex.x, reciprocal), view_scale_x)),
                f32_to_s32_sat(fmul(fmul(vertex.y, reciprocal), view_scale_y)),
            )
        )
    lo = (
        min(point[0] for point in snapped),
        min(point[1] for point in snapped),
    )
    hi = (
        max(point[0] for point in snapped),
        max(point[1] for point in snapped),
    )
    return snapped, rcp, lo, hi


def setup_pleq(values, v0, d1, d2, area_rcp):
    mx = f32(max(values))
    sh = min(max((f32_bits(mx) >> 23) - (127 + 22), 0), 8)
    t0 = u32(f32_bits(values[0]) >> sh)
    t1 = s32((f32_bits(values[1]) >> sh) - t0)
    t2 = s32((f32_bits(values[2]) >> sh) - t0)

    rcp_mant = (f32_bits(area_rcp) & 0x007FFFFF) | 0x00800000
    rcp_shift = (23 + 127) - (f32_bits(area_rcp) >> 23)

    xc = (t1 * d2[1] - t2 * d1[1]) * rcp_mant
    yc = (t2 * d1[0] - t1 * d2[0]) * rcp_mant
    px = u32(xc >> (rcp_shift - (sh + CR_SUBPIXEL_LOG2)))
    py = u32(yc >> (rcp_shift - (sh + CR_SUBPIXEL_LOG2)))

    center_x = (v0[0] * 2 + min(d1[0], d2[0], 0) + max(d1[0], d2[0], 0)) >> (
        CR_SUBPIXEL_LOG2 + 1
    )
    center_y = (v0[1] * 2 + min(d1[1], d2[1], 0) + max(d1[1], d2[1], 0)) >> (
        CR_SUBPIXEL_LOG2 + 1
    )
    vcx = v0[0] - (center_x << CR_SUBPIXEL_LOG2)
    vcy = v0[1] - (center_y << CR_SUBPIXEL_LOG2)

    pz = u32(t0 << sh)
    correction = ((xc >> 13) * vcx + (yc >> 13) * vcy) >> (rcp_shift - (sh + 13))
    pz = u32(pz - u32(correction))
    pz = u32(pz - u32(px * center_x + py * center_y))
    return px, py, pz


def setup_triangle(
    face_id,
    subtriangle_index,
    queue_subtriangle_index,
    vertices,
    rcp,
    snapped,
    area,
    d1,
    d2,
    viewport,
):
    p0, p1, p2 = list(snapped)
    d1 = list(d1)
    d2 = list(d2)
    v1z = vertices[1].z
    v2z = vertices[2].z
    rcp = list(rcp)
    if area < 0:
        d1, d2 = d2, d1
        p1, p2 = p2, p1
        v1z, v2z = v2z, v1z
        rcp[1], rcp[2] = rcp[2], rcp[1]
        area = s32(-area)

    wv0 = (
        s32(p0[0] + (viewport.size_x << (CR_SUBPIXEL_LOG2 - 1))),
        s32(p0[1] + (viewport.size_y << (CR_SUBPIXEL_LOG2 - 1))),
    )
    zcoef = fmul(f32(CR_DEPTH_MAX - CR_DEPTH_MIN), f32(0.5))
    zbias = fmul(f32(CR_DEPTH_MAX + CR_DEPTH_MIN), f32(0.5))
    zvert = [
        ffma(fmul(value, zcoef), reciprocal, zbias)
        for value, reciprocal in zip((vertices[0].z, v1z, v2z), rcp)
    ]
    zv0 = (
        s32(wv0[0] - (1 << (CR_SUBPIXEL_LOG2 - 1))),
        s32(wv0[1] - (1 << (CR_SUBPIXEL_LOG2 - 1))),
    )
    zx, zy, zb = setup_pleq(
        zvert + [],
        zv0,
        tuple(d1),
        tuple(d2),
        fdiv(f32(1), f32(area)),
    )
    return TriangleSetup(
        face_id=face_id,
        subtriangle_index=subtriangle_index,
        p0=tuple(p0),
        p1=tuple(p1),
        p2=tuple(p2),
        d1=tuple(d1),
        d2=tuple(d2),
        area=area,
        zx=zx,
        zy=zy,
        zb=zb,
        queue_key=(face_id - 1) * 8 + queue_subtriangle_index,
        queue_subtriangle_index=queue_subtriangle_index,
    )


def shader_pixel_transform(
    pixel_x,
    pixel_y,
    width=4096,
    height=4096,
):
    xs = fdiv(f32(2), f32(width))
    xo = fsub(fdiv(f32(1), f32(width)), f32(1))
    ys = fdiv(f32(2), f32(height))
    yo = fsub(fdiv(f32(1), f32(height)), f32(1))
    return (
        ffma(xs, f32(pixel_x), xo),
        ffma(ys, f32(pixel_y), yo),
        xs,
        ys,
    )


def shader_sample_pixel(
    pixel_x,
    pixel_y,
    face_id,
    clip_positions,
    triangles,
    width=4096,
    height=4096,
):
    """Port RasterizeCudaFwdShaderKernel for one selected face."""
    face_index = face_id - 1
    p0, p1, p2 = (
        [f32(value) for value in clip_positions[index]]
        for index in triangles[face_index]
    )
    fx, fy, _, _ = shader_pixel_transform(pixel_x, pixel_y, width, height)
    p0x = ffma(-fx, p0[3], p0[0])
    p0y = ffma(-fy, p0[3], p0[1])
    p1x = ffma(-fx, p1[3], p1[0])
    p1y = ffma(-fy, p1[3], p1[1])
    p2x = ffma(-fx, p2[3], p2[0])
    p2y = ffma(-fy, p2[3], p2[1])
    a0 = ffma(p1x, p2y, -fmul(p1y, p2x))
    a1 = ffma(p2x, p0y, -fmul(p0x, p2y))
    a2 = ffma(p0x, p1y, -fmul(p0y, p1x))
    iw = fdiv(f32(1), fadd(fadd(a0, a1), a2))
    b0 = fmul(a0, iw)
    b1 = fmul(a1, iw)
    # accumulations in source order.
    z = ffma(
        p2[2],
        a2,
        ffma(p1[2], a1, fmul(p0[2], a0)),
    )
    w = ffma(
        p2[3],
        a2,
        ffma(p1[3], a1, fmul(p0[3], a0)),
    )
    zw = fdiv(z, w)

    b0 = np.clip(b0, f32(0), f32(1))
    b1 = np.clip(b1, f32(0), f32(1))
    bs = fdiv(f32(1), fmax(fadd(b0, b1), f32(1)))
    b0 = fmul(b0, bs)
    b1 = fmul(b1, bs)
    zw = np.clip(zw, f32(-1), f32(1))

    return f32(b0), f32(b1), f32(zw), f32(triidx_to_float(face_id))
