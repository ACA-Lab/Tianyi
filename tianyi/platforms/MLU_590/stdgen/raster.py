import ctypes
import operator

import torch
from torch.autograd.function import once_differentiable

TILE_SIDE = 32
MAX_VIEWPORT = 2048
SUBPIXELS = 16
BACKWARD_AREA_EPS = 1e-6


class RasterizeCudaContext:
    """Bind the rasterizer to a single device."""

    def __init__(self, device=None):
        if device is None or isinstance(device, int):
            index = torch.mlu.current_device() if device is None else device
            device = torch.device("mlu", index)
        self.device = torch.device(device)
        if self.device.type == "mlu" and self.device.index is None:
            self.device = torch.device("mlu", torch.mlu.current_device())
        if self.device.type not in ("mlu", "cpu"):
            raise ValueError("Rasterization requires an MLU or CPU tensor")
        self.active_depth_peeler = None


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


def _tiles(height, width):
    for y in range(0, height, TILE_SIDE):
        for x in range(0, width, TILE_SIDE):
            yield x, y, min(x + TILE_SIDE, width), min(y + TILE_SIDE, height)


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


kernel = ctypes.CDLL("/opt/tianyi/stdgen/raster.so").raster
kernel.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 8
kernel.restype = None


def _draw_view(pos, faces, first_face, height, width, out, out_db):
    count = len(faces)
    if not count or not len(pos):
        return
    valid = ((faces >= 0) & (faces < len(pos))).all(dim=-1)
    corners = pos.index_select(0, faces.clamp(0, len(pos) - 1).flatten()).reshape(
        count, 3, 4
    )
    usable = (
        torch.isfinite(corners).all(dim=(-1, -2))
        & valid
        & (corners[..., 3] > 0).any(dim=-1)
    )
    corners = torch.where(usable[:, None, None], corners, 0)
    lo, hi, positive, quantized, fixed = _screen_triangles(corners, height, width)
    ids = torch.empty(height, width, dtype=torch.int32, device="cpu")
    args = [
        v.detach().contiguous().cpu()
        for v in (corners, fixed, usable, quantized, positive, lo, hi)
    ]
    if [v.dtype for v in args] != [
        torch.float32,
        torch.int32,
        torch.bool,
        torch.bool,
        torch.bool,
        torch.float32,
        torch.float32,
    ]:
        raise TypeError("Unexpected raster kernel input dtypes")
    kernel(height, width, count, *(v.data_ptr() for v in args), ids.data_ptr())
    winners = ids.to(pos.device)
    scale = _device_pair(pos, 2 / width, 2 / height)
    x, y = _screen_samples(pos, height, width)
    for y0 in range(0, height, 64):
        y1 = min(y0 + 64, height)
        winner = winners[y0:y1].flatten()
        hit = winner >= 0
        _, ndc = _pixels_at(x, y, (0, y0, width, y1), height, width)
        if pos.device.type == "cpu":
            idx = hit.nonzero().flatten()
            out[y0:y1].zero_()
            out_db[y0:y1].zero_()
            if not len(idx):
                continue
            win = winner.index_select(0, idx)
            values, db = _shader(
                corners.index_select(0, win),
                ndc.index_select(0, idx),
                hit.index_select(0, idx),
                scale,
            )
            values = torch.column_stack((values, (win + first_face + 1).float()))
            out[y0:y1].view(-1, 4).index_copy_(0, idx, values)
            out_db[y0:y1].view(-1, 4).index_copy_(0, idx, db)
            continue
        values, db = _shader(
            corners.index_select(0, winner.clamp_min(0)), ndc, hit, scale
        )
        values = torch.column_stack(
            (values, torch.where(hit, winner + first_face + 1, 0).float())
        )
        out[y0:y1] = torch.where(hit[:, None], values, 0).reshape(y1 - y0, width, 4)
        out_db[y0:y1] = torch.where(hit[:, None], db, 0).reshape(y1 - y0, width, 4)


def _sparse_backward(pos, tri, rast, d_rast, d_db, target, height, width):
    if not len(tri) or not len(pos):
        return
    scale = _device_pair(pos, 2 / width, 2 / height)
    ids = rast[..., 3].int()
    mask = torch.zeros_like(ids, dtype=torch.bool)
    if d_rast is not None:
        mask |= d_rast[..., :2].ne(0).any(-1)
    if d_db is not None:
        mask |= d_db.ne(0).any(-1)
    mask &= ids > 0
    # Keep original 32x32 tile, then y then x ordering.
    cols = (width + 31) // 32
    m = torch.nn.functional.pad(mask, (0, (-width) % 32, 0, (-height) % 32))
    idx = m.reshape(-1, 32, cols, 32).transpose(1, 2).flatten().nonzero().flatten()
    tiles, offset = idx // 1024, idx % 1024
    yy, xx = tiles // cols * 32 + offset // 32, tiles % cols * 32 + offset % 32
    for part in (yy * width + xx).split(65536):
        if not len(part):
            continue
        face = ids.flatten().index_select(0, part) - 1
        vid = tri.index_select(0, face)
        corners = pos.index_select(0, vid.flatten()).reshape(-1, 3, 4)
        gb = (
            d_rast[..., :2].reshape(-1, 2).index_select(0, part)
            if d_rast is not None
            else pos.new_zeros((len(part), 2))
        )
        gd = d_db.reshape(-1, 4).index_select(0, part) if d_db is not None else None
        ndc = (
            torch.stack((part % width, part // width), dim=-1).float() + 0.5
        ) * scale - 1
        updates = _position_vjp(corners, ndc, scale, gb, gd)
        target.index_add_(0, vid.flatten(), updates.reshape(-1, 4))


BACKWARD_DUMMY_VERTICES = 3 * TILE_SIDE * TILE_SIDE


def _device_pair(like, first, second):
    """Materialize two metadata-derived FP32 scalars with device scalar fills."""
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
    return bounds.amin(dim=-2), bounds.amax(dim=-2), positive_w, quantized, fixed


def _view_backward(pos, tri, rast, d_rast, d_db, target, height, width):
    if pos.device.type == "cpu":
        return _sparse_backward(pos, tri, rast, d_rast, d_db, target, height, width)
    if len(tri) == 0 or len(pos) == 0:
        return
    scale = _device_pair(pos, 2 / width, 2 / height)
    x, y = _screen_samples(pos, height, width)
    scratch = torch.arange(
        BACKWARD_DUMMY_VERTICES, dtype=torch.int32, device=pos.device
    ).view(-1, 3) + len(pos)
    for bounds in _tiles(height, width):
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
        destination = torch.where(active[:, None], vid, scratch[: len(ids)])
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


def rasterize(glctx, pos, tri, resolution, ranges=None, grad_db=True):
    """Return barycentric coordinates, depth, face indices and screen derivatives."""
    if (
        not isinstance(glctx, RasterizeCudaContext)
        or glctx.active_depth_peeler is not None
    ):
        raise ValueError("Expected an available RasterizeCudaContext")
    if not isinstance(grad_db, bool):
        raise TypeError("grad_db must be bool")
    if not isinstance(pos, torch.Tensor) or not isinstance(tri, torch.Tensor):
        raise TypeError("pos and tri must be tensors")
    if (
        pos.dtype != torch.float32
        or pos.ndim not in (2, 3)
        or pos.shape[-1] != 4
        or tri.dtype != torch.int32
        or tri.ndim != 2
        or tri.shape[-1] != 3
        or not pos.is_contiguous()
        or not tri.is_contiguous()
        or pos.device != glctx.device
        or tri.device != pos.device
    ):
        raise ValueError(
            "Expected contiguous same-device FP32 pos [...,V,4] and int32 tri [F,3]"
        )
    height, width = map(operator.index, resolution)
    if not (0 < min(height, width) <= max(height, width) <= MAX_VIEWPORT):
        raise ValueError("Resolution outside the supported raster viewport")
    if len(tri) >= 2**24 or pos.shape[-2] + BACKWARD_DUMMY_VERTICES >= 2**31:
        raise ValueError(
            "Mesh exceeds the direct face-ID or padded int32 backward index range"
        )
    if pos.ndim == 3:
        views = ((0, len(tri)),) * len(pos)
    else:
        if (
            not isinstance(ranges, torch.Tensor)
            or ranges.device.type != "cpu"
            or ranges.dtype != torch.int32
            or ranges.ndim != 2
            or ranges.shape[-1] != 2
            or not ranges.is_contiguous()
        ):
            raise ValueError("Range mode requires contiguous CPU int32 ranges [B,2]")
        views = tuple(map(tuple, ranges.tolist()))
        if any(
            start < 0 or count < 0 or start + count > len(tri) for start, count in views
        ):
            raise ValueError("Invalid triangle range")
    return _FixedRasterize.apply(pos, tri, height, width, views, grad_db)
