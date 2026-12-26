"""Blend adjacent pixels along projected mesh edges during StdGEN refinement."""

from dataclasses import dataclass

import torch
from torch.autograd.function import once_differentiable

from tianyi.platforms.MUXI_C500.stdgen.raster import _device_pair

ROWS = 256
POSITION_EPS_PX = 1e-3
CROSSING_PAD_PX = 1 / 16


@dataclass
class WorkItems:
    pairs: torch.Tensor
    endpoint_indices: torch.Tensor
    first_center: torch.Tensor
    vertical: torch.Tensor
    front_is_second: torch.Tensor


def _project_vertices(clip, width, height):
    w = clip[..., 3]
    valid = torch.isfinite(clip).all(dim=-1) & (w != 0)
    safe = torch.where(valid[..., None], clip, 0)
    inv = torch.where(valid, w, 1).reciprocal()
    xy = torch.stack(
        (
            (safe[..., 0] * inv + 1) * (width / 2),
            (safe[..., 1] * inv + 1) * (height / 2),
        ),
        dim=-1,
    )
    return xy, valid


@dataclass
class Topology:
    wings: torch.Tensor
    ambiguous: torch.Tensor


def _topology(tri):
    """Find the opposite vertex across each edge and flag non-manifold edges."""
    if not len(tri):
        return Topology(tri.clone(), torch.zeros_like(tri, dtype=torch.bool))
    a = tri.roll(-1, dims=1).flatten()
    b = tri.roll(1, dims=1).flatten()
    lo, hi = torch.minimum(a, b), torch.maximum(a, b)
    order = hi.argsort(stable=True).to(torch.int32)
    row = lo.index_select(0, order).argsort(stable=True).to(torch.int32)
    order = order.index_select(0, row)
    lo, hi, corner = (t.index_select(0, order) for t in (lo, hi, tri.flatten()))
    index = torch.arange(len(order), dtype=torch.int32, device=tri.device)
    valid = (lo >= 0) & (corner >= 0) & (lo != hi) & (corner != lo) & (corner != hi)
    before = (
        (index > 0) & valid & valid.roll(1) & (lo == lo.roll(1)) & (hi == hi.roll(1))
    )
    after = before.roll(-1)
    center = before & after
    crowded = center | (before & center.roll(1)) | (after & center.roll(-1))
    neighbor = torch.where(
        before, corner.roll(1), torch.where(after, corner.roll(-1), -1)
    )
    neighbor = torch.where(crowded | (neighbor == corner), -1, neighbor)
    restoration = order.to(torch.int64)
    wings = torch.empty_like(corner).index_copy_(0, restoration, neighbor)
    ambiguous = torch.empty_like(crowded).index_copy_(0, restoration, crowded)
    return Topology(wings.reshape_as(tri), ambiguous.reshape_as(tri))


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _select_work(rast, pos, tri, topology):
    views, h, w, _ = rast.shape
    vertices = pos.shape[1]
    dummy = views * vertices
    x = torch.arange(w, dtype=torch.int32, device=rast.device)
    y = torch.arange(h, dtype=torch.int32, device=rast.device)[:, None]
    for view in range(views):
        xy, finite = _project_vertices(pos[view], w, h)
        image = rast[view].reshape(-1, 4)
        for y0 in range(0, h, ROWS // 2):
            y1 = min(y0 + ROWS // 2, h)
            groups = []
            for yb in range(y0, y1, 8):
                for direction in (False, True):
                    ys = y[yb : min(yb + 8, y1, h - direction)]
                    xs = x if direction else x[:-1]
                    if not ys.numel() or not xs.numel():
                        continue
                    idx = (ys * w + xs).flatten()
                    groups.append(
                        (idx, torch.full_like(idx, direction, dtype=torch.bool))
                    )
            if not groups:
                continue
            first, vertical = [torch.cat(u) for u in zip(*groups)]
            other = first + torch.where(vertical, w, 1).to(torch.int32)
            center = torch.stack((first % w, first // w), dim=-1).float() + 0.5
            a, b = image.index_select(0, first), image.index_select(0, other)
            second = (b[:, 3] > 0) & ((a[:, 3] == 0) | (b[:, 2] <= a[:, 2]))
            face_id = torch.where(second, b[:, 3], a[:, 3]).int() - 1
            active = (a[:, 3] != b[:, 3]) & (face_id >= 0) & (face_id < len(tri))
            face = face_id.clamp(0, len(tri) - 1)
            vid = tri.index_select(0, face)
            active &= ((vid >= 0) & (vid < vertices)).all(dim=-1)
            vid = vid.clamp(0, vertices - 1)
            wing = topology.wings.index_select(0, face)
            wing = torch.where((wing >= 0) & (wing < vertices), wing, vid)
            own = xy.index_select(0, vid.flatten()).view(-1, 3, 2)
            adjacent = xy.index_select(0, wing.flatten()).view(-1, 3, 2)
            left, right = own.roll(-1, dims=1), own.roll(1, dims=1)
            area = _cross(own[:, 1] - own[:, 0], own[:, 2] - own[:, 0])
            silhouette = torch.signbit(
                _cross(left - adjacent, right - adjacent)
            ) == torch.signbit(area[:, None])
            offset = torch.stack((second & ~vertical, second & vertical), dim=-1)
            origin = center + offset
            left, right = left - origin[:, None], right - origin[:, None]
            left, right = [
                torch.where(vertical[:, None, None], u.flip(-1), u)
                for u in (left, right)
            ]
            dy = right[..., 1] - left[..., 1]
            crosses = (torch.signbit(left[..., 1]) != torch.signbit(right[..., 1])) & (
                dy != 0
            )
            direction = torch.where(second, -1, 1)
            value = (
                direction[:, None] * _cross(left, right) / torch.where(crosses, dy, 1)
            )
            best = torch.where(crosses, value, -torch.inf).argmax(dim=1).to(torch.int32)
            slot = (
                torch.arange(len(first), dtype=torch.int32, device=rast.device) * 3
                + best
            )
            wing_finite = finite.index_select(0, wing.flatten()).view_as(wing)
            accepted = (
                silhouette
                & crosses
                & wing_finite
                & ~topology.ambiguous.index_select(0, face)
            )
            active &= accepted.flatten().index_select(0, slot) & (area != 0)
            active &= finite.index_select(0, vid.flatten()).view_as(vid).all(dim=-1)
            first_end = vid.roll(-1, dims=1).flatten().index_select(0, slot)
            next_end = vid.roll(1, dims=1).flatten().index_select(0, slot)
            endpoints = torch.where(
                active[:, None],
                torch.stack((first_end, next_end), dim=1) + view * vertices,
                dummy,
            )
            yield WorkItems(
                torch.stack((first, other), dim=1) + view * h * w,
                endpoints,
                center,
                vertical,
                second,
            )


def _edge_frame(clip_edge, items, scale):
    valid = (clip_edge[..., 3] != 0).all(dim=-1) & torch.isfinite(clip_edge).all(
        dim=(-1, -2)
    )
    safe = torch.where(valid[:, None, None], clip_edge, 0)
    divisor = torch.where(valid[:, None, None], safe[..., 3:], 1)
    screen = (safe[..., :2] / divisor + 1) * scale
    vertical, second = items.vertical, items.front_is_second
    offset = (
        torch.stack((~vertical, vertical), dim=-1).to(items.first_center.dtype)
        * second[:, None]
    )
    screen -= (items.first_center + offset)[:, None, :]
    along = torch.where(vertical[:, None], screen[..., 1], screen[..., 0])
    perp = torch.where(vertical[:, None], screen[..., 0], screen[..., 1])
    x1, x2 = along.unbind(-1)
    y1, y2 = perp.unbind(-1)
    dy = y2 - y1
    determinant = x1 * y2 - x2 * y1
    return valid, (x1, x2, y1, y2, dy, determinant)


def _blend(frame, valid, second):
    x1, x2, y1, y2, dy, det = frame
    sign = torch.where(second, -1.0, 1.0)
    candidate = (
        valid & (dy != 0) & (dy.abs() >= (x2 - x1).abs()) & ((y1 >= 0) != (y2 >= 0))
    )
    crossing = sign * det / torch.where(candidate, dy, 1)
    active = (
        candidate & (crossing > -CROSSING_PAD_PX) & (crossing < 1 + CROSSING_PAD_PX)
    )
    return torch.where(
        active, sign * (torch.full_like(crossing, 0.5) - crossing.clamp(0, 1)), 0
    )


def pair_vjp(clip_edge, colors, incoming, blend, frame, resolution, vertical):
    """Return RGB and endpoint VJPs that can be accumulated across work items."""
    x1, x2, y1, y2, dy, det = frame
    contribution = torch.where(blend[:, None] > 0, incoming[:, 0], incoming[:, 1])
    weight = contribution * blend[:, None]
    grad_colors = incoming + torch.stack((-weight, weight), dim=1)
    active = (blend != 0) & (blend.abs() < 0.5)
    guard = torch.copysign(torch.full_like(dy, POSITION_EPS_PX), dy)
    inverse = (dy + guard).reciprocal()
    crossing = det * inverse
    difference = colors[:, 1] - colors[:, 0]
    factor = torch.where(active, -(difference * contribution).sum(dim=-1) * inverse, 0)
    gx = factor[:, None] * torch.stack((y2, -y1), dim=-1)
    gy = factor[:, None] * torch.stack((crossing - x2, x1 - crossing), dim=-1)
    px = torch.where(vertical[:, None], gy, gx) * (resolution[1] / 2)
    py = torch.where(vertical[:, None], gx, gy) * (resolution[0] / 2)
    valid_clip = torch.where(active[:, None, None], clip_edge, 0)
    w = torch.where(active[:, None], valid_clip[..., 3], 1)
    px = px / w
    py = py / w
    pw = -(valid_clip[..., 0] * px + valid_clip[..., 1] * py) / w
    return grad_colors, torch.stack((px, py, torch.zeros_like(px), pw), dim=-1)


class _Antialias(torch.autograd.Function):
    @staticmethod
    def forward(ctx, color, rast, pos, tri, topology, boost):
        h, w = color.shape[1:3]
        pos_flat = pos.reshape(-1, 4)
        pos_flat = torch.cat((pos_flat, pos.new_zeros((1, 4))), dim=0)
        image = color.flatten(0, 2)
        out = image.clone()
        packed = []
        if len(tri) and pos.shape[1]:
            scale = _device_pair(color, w / 2, h / 2)
            for items in _select_work(rast, pos, tri, topology):
                edge = pos_flat.index_select(
                    0, items.endpoint_indices.flatten()
                ).reshape(-1, 2, 4)
                valid, frame = _edge_frame(edge, items, scale)
                blend = _blend(frame, valid, items.front_is_second)
                first = blend > 0
                target = torch.where(
                    first, items.pairs[:, 0], items.pairs[:, 1]
                ).contiguous()
                samples = image.index_select(0, items.pairs.flatten()).reshape(
                    -1, 2, image.shape[-1]
                )
                delta = torch.where(
                    (blend != 0)[:, None],
                    (samples[:, 1] - samples[:, 0]) * blend[:, None],
                    0,
                )
                out.index_add_(0, target, delta)
                if ctx.needs_input_grad[0] or ctx.needs_input_grad[2]:
                    packed.extend(
                        (
                            items.pairs,
                            items.endpoint_indices,
                            items.first_center,
                            items.vertical,
                            items.front_is_second,
                            blend,
                        )
                    )
        ctx.save_for_backward(color, rast, pos, tri, *packed)
        ctx.boost = boost
        return out.view_as(color)

    @staticmethod
    @once_differentiable
    def backward(ctx, incoming):
        color, rast, pos, tri, *packed = ctx.saved_tensors
        h, w = color.shape[1:3]
        image = color.flatten(0, 2)
        gradient = incoming.flatten(0, 2)
        color_grad = gradient.clone()
        vertices = pos.numel() // 4
        pos_grad = pos.new_zeros((vertices + 1 + 2 * ROWS * w, 4))
        if packed:
            padded = torch.cat((pos.reshape(-1, 4), pos.new_zeros((1, 4))), dim=0)
            scale = _device_pair(color, w / 2, h / 2)
            scratch = (
                torch.arange(2 * ROWS * w, dtype=torch.int32, device=pos.device).view(
                    -1, 2
                )
                + vertices
                + 1
            )
            for i in range(0, len(packed), 6):
                pairs, endpoints, center, vertical, second, blend = packed[i : i + 6]
                items = WorkItems(pairs, endpoints, center, vertical, second)
                image_samples = image.index_select(0, pairs.flatten()).reshape(
                    -1, 2, image.shape[-1]
                )
                inc = gradient.index_select(0, pairs.flatten()).reshape_as(
                    image_samples
                )
                active = blend != 0
                cotangent = torch.where((blend > 0)[:, None], inc[:, 0], inc[:, 1])
                weight = torch.where(active[:, None], cotangent * blend[:, None], 0)
                color_grad.index_add_(
                    0,
                    pairs.flatten(),
                    torch.stack((-weight, weight), dim=1).reshape(-1, image.shape[-1]),
                )
                edge = padded.index_select(0, endpoints.flatten()).reshape(-1, 2, 4)
                _, frame = _edge_frame(edge, items, scale)
                _, local = pair_vjp(
                    edge, image_samples, inc, blend, frame, (h, w), vertical
                )
                target = torch.where(active[:, None], endpoints, scratch[: len(pairs)])
                pos_grad.index_add_(0, target.flatten(), local.reshape(-1, 4))
        return (
            color_grad.view_as(color),
            None,
            (pos_grad[:vertices] * ctx.boost).view_as(pos),
            None,
            None,
            None,
        )


def antialias(color, rast, pos, tri):
    topology = _topology(tri)
    return _Antialias.apply(color, rast, pos, tri, topology, 1.0)
