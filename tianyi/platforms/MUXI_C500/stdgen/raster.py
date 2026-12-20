"""Rasterize StdGEN mesh faces and propagate image gradients to their vertices."""

import ctypes

import torch
from torch.autograd.function import once_differentiable

TILE_SIDE = 32
SUBPIXELS = 16
BACKWARD_AREA_EPS = 1e-6
BACKWARD_DUMMY_VERTICES = 3 * TILE_SIDE * TILE_SIDE
_coverage = ctypes.CDLL("/opt/tianyi/stdgen/libcover.so").raster
_coverage.restype = None
_coverage.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 8


class RasterizeCudaContext:
    """The upstream renderer passes its device through this context."""

    def __init__(self, device="cpu"):
        self.device = torch.device(device)


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _left(tensor, dim=-1):
    return tensor.roll(1, dims=dim)


def _right(tensor, dim=-1):
    return tensor.roll(-1, dims=dim)


def _areas(q):
    return _cross(_right(q, -2), _left(q, -2))


def _screen_samples(pos, height, width):
    x = torch.arange(width, dtype=torch.float32, device=pos.device) + 0.5
    y = torch.arange(height, dtype=torch.float32, device=pos.device) + 0.5
    return x, y


def _pixels_at(x, y, bounds, height, width):
    x0, y0, x1, y1 = bounds
    sx = x[x0:x1].expand(y1 - y0, -1).reshape(-1)
    sy = y[y0:y1, None].expand(-1, x1 - x0).reshape(-1)
    screen = torch.stack((sx, sy), dim=-1)
    ndc = torch.stack((sx * (2 / width) - 1, sy * (2 / height) - 1), dim=-1)
    return screen, ndc


def _edge_slopes(corners, scale):
    x, y, _, w = corners.unbind(-1)
    dx = _right(y) * _left(w) - _left(y) * _right(w)
    dy = _left(x) * _right(w) - _right(x) * _left(w)
    return torch.stack((dx, dy), dim=-1) * scale


def _shader(corners, ndc, valid, scale):
    q = corners[..., :2] - ndc[:, None] * corners[..., 3:]
    a = _areas(q)
    total = a.sum(dim=-1)
    inverse = torch.where(valid & (total != 0), total, 1).reciprocal()
    bary = (a[:, :2] * inverse[:, None]).clamp(0, 1)
    bary = bary / bary.sum(dim=-1, keepdim=True).clamp_min(1)
    z = (a * corners[..., 2]).sum(dim=-1)
    w = (a * corners[..., 3]).sum(dim=-1)
    depth = (z / torch.where(valid & (w != 0), w, 1)).clamp(-1, 1)
    slopes = _edge_slopes(corners, scale)
    db = (slopes[:, :2] - bary[..., None] * slopes.sum(dim=-2, keepdim=True)) * inverse[
        :, None, None
    ]
    return torch.column_stack((bary, depth)), db.flatten(1)


def _position_vjp(corners, ndc, scale, d_bary, d_db):
    q = corners[..., :2] - ndc[:, None] * corners[..., 3:]
    area = _areas(q)
    total = area.sum(dim=-1, keepdim=True)
    inverse = (
        total + torch.where(total < 0, -BACKWARD_AREA_EPS, BACKWARD_AREA_EPS)
    ).reciprocal()
    b = area[:, :2] * inverse
    d_slopes = None
    d_inverse = torch.zeros_like(total)
    if d_db is not None:
        slopes = _edge_slopes(corners, scale)
        summed = slopes.sum(dim=-2, keepdim=True)
        g = d_db.reshape(-1, 2, 2)
        partial = g * inverse[:, :, None]
        d_bary = d_bary - (partial * summed).sum(dim=-1)
        d_slopes = -(partial * b[..., None]).sum(dim=-2, keepdim=True)
        d_slopes = (d_slopes + torch.nn.functional.pad(partial, (0, 0, 0, 1))) * scale
        d_inverse = (g * (slopes[:, :2] - b[..., None] * summed)).sum(dim=(-2, -1))[
            :, None
        ]
    d_inverse = d_inverse + (d_bary * area[:, :2]).sum(dim=-1, keepdim=True)
    d_area = (
        torch.nn.functional.pad(d_bary * inverse, (0, 1)) - d_inverse * inverse.square()
    )
    previous, following = _left(d_area), _right(d_area)
    qx, qy = q.unbind(-1)
    gx = previous * _right(qy) - following * _left(qy)
    gy = following * _left(qx) - previous * _right(qx)
    gw = -gx * ndc[:, None, 0] - gy * ndc[:, None, 1]
    if d_slopes is not None:
        hx, hy = d_slopes.unbind(-1)
        x, y, _, w = corners.unbind(-1)
        gx = gx + _right(hy) * _left(w) - _left(hy) * _right(w)
        gy = gy + _left(hx) * _right(w) - _right(hx) * _left(w)
        gw = gw + _right(hx) * _left(y) - _left(hx) * _right(y)
        gw = gw + _left(hy) * _right(x) - _right(hy) * _left(x)
    return torch.stack((gx, gy, torch.zeros_like(gx), gw), dim=-1)


def _device_pair(like, first, second):
    pair = like.new_empty((2,))
    pair[:1].fill_(first)
    pair[1:].fill_(second)
    return pair


def _screen_triangles(corners, height, width):
    w = corners[..., 3:]
    projected = corners[..., :2] * torch.where(w > 0, w, 1).reciprocal()
    half_frame = _device_pair(corners, width / 2, height / 2)
    screen = (projected + 1) * half_frame
    positive_w = (w[..., 0] > 0).all(dim=-1)
    quantized = positive_w & (projected.abs() <= 1).all(dim=(-1, -2))
    bounded = torch.where(torch.isfinite(projected), projected, 0).clamp(-1, 1)
    scale = half_frame * SUBPIXELS
    fixed = (torch.round(bounded * scale) + scale).to(torch.int32)
    bounds = torch.where(
        quantized[:, None, None], fixed.float() * (1.0 / SUBPIXELS), screen
    )
    return bounds.amin(dim=-2), bounds.amax(dim=-2), quantized, fixed


def _draw_view(pos, faces, first_face, height, width, out, out_db):
    count = len(faces)
    if count == 0 or len(pos) == 0:
        return
    indices_valid = ((faces >= 0) & (faces < len(pos))).all(dim=-1)
    corners = pos.index_select(0, faces.clamp(0, len(pos) - 1).flatten()).reshape(
        count, 3, 4
    )
    finite = torch.isfinite(corners).all(dim=(-1, -2))
    usable = finite & indices_valid & (corners[..., 3] > 0).any(dim=-1)
    corners = torch.where(usable[:, None, None], corners, 0)
    lo, hi, quantized, fixed = _screen_triangles(corners, height, width)
    scale = _device_pair(pos, 2 / width, 2 / height)
    x, y = _screen_samples(pos, height, width)
    winner = torch.empty((width * height,), dtype=torch.int32, device="cpu")
    _, ndc = _pixels_at(x, y, (0, 0, width, height), height, width)
    arrays = [
        z.detach().contiguous().cpu()
        for z in (corners, fixed, quantized, usable, lo, hi, ndc, winner)
    ]
    _coverage(height, width, count, *[z.data_ptr() for z in arrays])
    hit = winner >= 0
    selected = corners.index_select(0, winner.clamp_min(0))
    values, db = _shader(selected, ndc, hit, scale)
    ids = torch.where(hit, winner + first_face + 1, 0)
    values = torch.column_stack((values, ids.float()))
    out.copy_(torch.where(hit[:, None], values, 0).view(height, width, 4))
    out_db.copy_(torch.where(hit[:, None], db, 0).view(height, width, 4))


def _view_backward(pos, tri, rast, d_rast, d_db, target, height, width):
    if len(tri) == 0 or len(pos) == 0:
        return
    scale = _device_pair(pos, 2 / width, 2 / height)
    x, y = _screen_samples(pos, height, width)
    scratch = torch.arange(
        BACKWARD_DUMMY_VERTICES, dtype=torch.int32, device=pos.device
    ).view(-1, 3) + len(pos)
    bounds = (0, 0, width, height)
    x0, y0, x1, y1 = bounds
    ids = rast[y0:y1, x0:x1, 3].reshape(-1).to(torch.int32)
    gb = (
        d_rast[y0:y1, x0:x1, :2].reshape(-1, 2)
        if d_rast is not None
        else pos.new_zeros((len(ids), 2))
    )
    gd = d_db[y0:y1, x0:x1].reshape(-1, 4) if d_db is not None else None
    has_grad = gb.ne(0).any(dim=-1)
    if gd is not None:
        has_grad = has_grad | gd.ne(0).any(dim=-1)
    active = (ids > 0) & has_grad
    face = (ids - 1).clamp_min(0)
    vid = tri.index_select(0, face).clamp(0, len(pos) - 1)
    corners = pos.index_select(0, vid.flatten()).reshape(-1, 3, 4)
    corners = torch.where(active[:, None, None], corners, 0)
    gb = torch.where(active[:, None], gb, 0)
    if gd is not None:
        gd = torch.where(active[:, None], gd, 0)
    _, ndc = _pixels_at(x, y, bounds, height, width)
    updates = _position_vjp(corners, ndc, scale, gb, gd)
    destination = torch.where(active[:, None], vid, scratch[0:1])
    # Accumulate vertex gradients in the original 32-by-32 tile order.
    if height % 32 == 0 and width % 32 == 0:

        def tiled(t):
            return (
                t.reshape(height // 32, 32, width // 32, 32, *t.shape[1:])
                .transpose(1, 2)
                .contiguous()
            )

        destination = tiled(destination)
        updates = tiled(updates)
        destination = torch.where(
            tiled(active[:, None]), destination, scratch.view(1, 1, 32, 32, 3)
        )
    target.index_add_(0, destination.flatten(), updates.reshape(-1, 4))


class _FixedRasterize(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pos, tri, height, width, ranges, grad_db):
        rast = pos.new_zeros((len(ranges), height, width, 4))
        db = torch.zeros_like(rast)
        for view, (start, count) in enumerate(ranges):
            p = pos[view] if pos.ndim == 3 else pos
            _draw_view(
                p,
                tri[start : start + count],
                start,
                height,
                width,
                rast[view],
                db[view],
            )
        ctx.save_for_backward(pos, tri, rast)
        ctx.grad_db = grad_db
        ctx.set_materialize_grads(False)
        return rast, db

    @staticmethod
    @once_differentiable
    def backward(ctx, d_rast, d_db):
        pos, tri, rast = ctx.saved_tensors
        d_db = d_db if ctx.grad_db else None
        if d_rast is None and d_db is None:
            return torch.zeros_like(pos), None, None, None, None, None
        height, width = rast.shape[1:3]
        instanced = pos.ndim == 3
        count = pos.shape[-2]
        target = pos.new_zeros((count + BACKWARD_DUMMY_VERTICES, 4))
        grad = torch.zeros_like(pos) if instanced else target[:count]
        for view in range(len(rast)):
            if instanced:
                target.zero_()
            _view_backward(
                pos[view] if instanced else pos,
                tri,
                rast[view],
                d_rast[view] if d_rast is not None else None,
                d_db[view] if d_db is not None else None,
                target,
                height,
                width,
            )
            if instanced:
                grad[view].copy_(target[:count])
        return grad, None, None, None, None, None


def rasterize(glctx, pos, tri, resolution, grad_db=True):
    height, width = resolution
    if pos.device.type != "cpu" or tri.device.type != "cpu":
        raise ValueError("StdGEN mesh rasterization runs on CPU")
    if pos.ndim != 3 or pos.shape[-1] != 4 or tri.ndim != 2 or tri.shape[-1] != 3:
        raise ValueError(
            "Expected clip coordinates [B, V, 4] and triangular faces [F, 3]"
        )
    if pos.dtype != torch.float32 or tri.dtype != torch.int32:
        raise TypeError("Expected FP32 positions and int32 faces")
    views = ((0, len(tri)),) * len(pos)
    return _FixedRasterize.apply(pos, tri, height, width, views, grad_db)


ROWS = 256


def _pages(attr, rast, tri):
    views, height, width, _ = rast.shape
    vertices, channels = attr.shape[-2:]
    tables = attr.view(-1, channels)
    for view in range(views):
        offset = vertices * view if attr.ndim == 3 and attr.shape[0] != 1 else 0
        for start in range(0, height, ROWS):
            target = (view, slice(start, start + ROWS))
            raw = rast[target].reshape(-1, 4)
            face = raw[:, 3].to(torch.int32) - 1
            covered = (face >= 0) & (face < len(tri))
            corners = tri.index_select(0, face.clamp(0, len(tri) - 1)) + offset
            a0, a1, a2 = (
                tables.index_select(0, corners.flatten())
                .reshape(-1, 3, channels)
                .unbind(1)
            )
            u, v = torch.where(covered[:, None], raw[:, :2], 0).unbind(-1)
            yield (
                target,
                covered,
                corners,
                (a0, a1, a2),
                (u, v, (torch.ones_like(u) - u) - v),
            )


class _Interpolate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attr, rast, tri):
        output = attr.new_zeros((*rast.shape[:3], attr.shape[-1]))
        if len(tri) and rast.numel():
            for target, covered, _, (a0, a1, a2), (u, v, w) in _pages(attr, rast, tri):
                values = u[:, None] * a0 + v[:, None] * a1 + w[:, None] * a2
                output[target].copy_(
                    torch.where(covered[:, None], values, 0).view_as(output[target])
                )
        ctx.save_for_backward(attr, rast, tri)
        return output, attr.new_empty((*rast.shape[:3], 0))

    @staticmethod
    @once_differentiable
    def backward(ctx, grad, _grad_da):
        attr, rast, tri = ctx.saved_tensors
        channels = attr.shape[-1]
        attr_grad = torch.zeros_like(attr)
        rast_grad = torch.zeros_like(rast)
        if len(tri) and rast.numel() and grad is not None:
            for target, covered, corners, (a0, a1, a2), bary in _pages(attr, rast, tri):
                incoming = grad[target].reshape(-1, channels)
                incoming = torch.where(covered[:, None], incoming, 0)
                bary = torch.stack(bary, dim=1)
                updates = incoming[:, None, :] * bary[..., None]
                attr_grad.view(-1, channels).index_add_(
                    0, corners.flatten(), updates.view(-1, channels)
                )
                du = ((a0 - a2) * incoming).sum(dim=-1)
                dv = ((a1 - a2) * incoming).sum(dim=-1)
                uv = torch.where(covered[:, None], torch.stack((du, dv), dim=-1), 0)
                destination = rast_grad[target][..., :2]
                destination.copy_(uv.view_as(destination))
        return attr_grad, rast_grad, None


def interpolate(attr, rast, tri, rast_db=None, diff_attrs=None):
    return _Interpolate.apply(attr, rast, tri)
