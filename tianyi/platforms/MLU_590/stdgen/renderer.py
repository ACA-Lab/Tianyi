from dataclasses import dataclass

import torch
from torch.autograd.function import once_differentiable

from .raster import (
    RasterizeCudaContext,
)
from .raster import (
    rasterize as draw,
)

POSITION_EPS_PX = 1e-3
CROSSING_PAD_PX = 1 / 16


def rasterize(ctx, pos, tri, resolution, grad_db=True):
    if ctx.device.type == "cpu":
        return draw(ctx, pos, tri, resolution, grad_db=grad_db)
    result = draw(
        RasterizeCudaContext(device="cpu"),
        pos.cpu(),
        tri.cpu(),
        resolution,
        grad_db=grad_db,
    )
    return tuple(x.to(pos.device) for x in result)


def interpolate(attr, rast, tri, rast_db=None, diff_attrs=None):
    if rast_db is not None or diff_attrs is not None:
        raise ValueError("StdGEN does not request attribute image-space derivatives")
    if (
        attr.dtype != torch.float32
        or rast.dtype != torch.float32
        or tri.dtype != torch.int32
    ):
        raise ValueError(
            "Expected FP32 attributes and raster, and int32 triangle indices"
        )
    if attr.device != rast.device or tri.device != rast.device:
        raise ValueError("Interpolation requires same-device inputs")
    views, height, width, _ = rast.shape
    attributes = attr if attr.ndim == 3 else attr.unsqueeze(0)
    if attributes.shape[0] not in (1, views):
        raise ValueError("Expected broadcast vertex attributes or one table per view")
    if tri.shape[0] == 0 or views == 0:
        return attr.new_zeros((views, height, width, attr.shape[-1])), attr.new_empty(
            (views, height, width, 0)
        )

    result = []
    for view, raster in enumerate(rast):
        table = attributes[0 if len(attributes) == 1 else view]
        covered = raster[..., 3] > 0
        face = (raster[..., 3].int() - 1).clamp_min(0)
        corners = tri.index_select(0, face.flatten()).reshape(height, width, 3)
        uv = raster[..., :2]
        uv_sum = uv.sum(dim=-1, keepdim=True)
        third = torch.ones_like(uv_sum) - uv_sum
        barycentric = torch.cat((uv, third), dim=-1)
        value = table.index_select(0, corners.flatten()).reshape(height, width, 3, -1)
        samples = (value * barycentric[..., None]).sum(dim=2)
        result.append(torch.where(covered[..., None], samples, 0))
    return torch.stack(result), attr.new_empty((views, height, width, 0))


def edge_work_item(clip_edge, center, resolution, vertical, front_is_second):
    """Construct an AA item in pixel coordinates after topology/depth selection.

    clip_edge [N,2,4] is the chosen edge, center [N,2] is the first pixel
    center, and vertical/front_is_second [N] are booleans.
    """
    h, w = resolution
    scale = center.new_empty((2,))
    scale[:1].fill_(w / 2)
    scale[1:].fill_(h / 2)
    valid = torch.isfinite(clip_edge).all(dim=(-1, -2)) & (clip_edge[..., 3] != 0).all(
        dim=-1
    )
    safe_clip = torch.where(valid[:, None, None], clip_edge, 0)
    divisor = torch.where(valid[:, None, None], safe_clip[..., 3:], 1)
    screen = (safe_clip[..., :2] / divisor + 1) * scale
    offset = (
        center
        + torch.stack((~vertical, vertical), dim=-1).to(center.dtype)
        * front_is_second[:, None]
    )
    screen = screen - offset[:, None, :]
    along = torch.where(vertical[:, None], screen[..., 1], screen[..., 0])
    above = torch.where(vertical[:, None], screen[..., 0], screen[..., 1])
    x1, x2 = along.unbind(-1)
    y1, y2 = above.unbind(-1)
    dy = y2 - y1
    dx = x2 - x1
    det = x1 * y2 - x2 * y1
    sign = torch.where(front_is_second, -1.0, 1.0)
    # The source chooses the axis whose orthogonal edge component dominates.
    can_cross = valid & (dy != 0) & (dy.abs() >= dx.abs()) & ((y1 >= 0) != (y2 >= 0))
    cross_in_front_direction = sign * det / torch.where(can_cross, dy, 1)
    eligible = can_cross & (cross_in_front_direction > -CROSSING_PAD_PX)
    eligible &= cross_in_front_direction < 1 + CROSSING_PAD_PX
    clipped_crossing = cross_in_front_direction.clamp(0, 1)
    half = torch.full_like(clipped_crossing, 0.5)
    blend = torch.where(eligible, sign * (half - clipped_crossing), 0)
    return blend, (x1, x2, y1, y2, dy, det)


def signed_position_epsilon(dy):
    if dy.dtype != torch.float32:
        raise TypeError("The candidate AA guard expects FP32")
    epsilon = torch.full_like(dy, POSITION_EPS_PX)
    return torch.where(dy.view(torch.int32).lt(0), -epsilon, epsilon)


def pair_vjp(clip_edge, colors, incoming, blend, frame, resolution, vertical):
    """Return RGB and endpoint VJPs that can be accumulated across work items."""
    x1, x2, y1, y2, dy, det = frame
    contribution = torch.where(blend[:, None] > 0, incoming[:, 0], incoming[:, 1])
    weight = contribution * blend[:, None]
    grad_colors = incoming + torch.stack((-weight, weight), dim=1)
    active = (blend != 0) & (blend.abs() < 0.5)
    guard = signed_position_epsilon(dy)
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


def topology_wings(tri):
    """Resolve the opposite vertex across each indexed edge.

    Face columns are edges opposite that face's three vertices. This stage
    reports ambiguous groups including nonmanifold edges, leaving their
    resolution to a separately qualified topology policy.
    """
    if len(tri) == 0:
        return tri.clone(), torch.empty_like(tri, dtype=torch.bool)
    a = tri.roll(-1, dims=1).flatten()
    b = tri.roll(1, dims=1).flatten()
    opposite = tri.flatten()
    lo, hi = torch.minimum(a, b), torch.maximum(a, b)
    second_order = hi.argsort(stable=True)
    order = second_order.index_select(
        0, lo.index_select(0, second_order).argsort(stable=True)
    )
    key_lo, key_hi, corner = (
        tensor.index_select(0, order) for tensor in (lo, hi, opposite)
    )
    shape = torch.arange(len(order), device=tri.device)
    valid = (key_lo >= 0) & (key_lo != key_hi) & (corner != key_hi) & (corner != key_lo)
    both_previous = (shape > 0) & valid & valid.roll(1)
    prev = both_previous & (key_lo == key_lo.roll(1)) & (key_hi == key_hi.roll(1))
    next_ = prev.roll(-1)
    interior = prev & next_
    crowded = interior | (prev & interior.roll(1)) | (next_ & interior.roll(-1))
    neighbors = torch.where(
        prev, corner.roll(1), torch.where(next_, corner.roll(-1), -1)
    )
    neighbors = torch.where(crowded | (neighbors == corner), -1, neighbors)
    wings = torch.empty_like(opposite).index_copy_(0, order, neighbors)
    ambiguous = torch.empty_like(opposite, dtype=torch.bool).index_copy_(
        0, order, crowded
    )
    return wings.view_as(tri), ambiguous.view_as(tri)


@dataclass
class WorkItems:
    pairs: torch.Tensor
    endpoint_indices: torch.Tensor
    first_center: torch.Tensor
    vertical: torch.Tensor
    front_is_second: torch.Tensor


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def negative_sign_bit(value):
    """Read the binary32 sign bit without numerically converting the value."""
    if value.dtype != torch.float32:
        raise TypeError("AA sign comparison expects FP32")
    return value.view(torch.int32).lt(0)


def _select_edges(xy, neighbor, center, second, vertical):
    own_area = _cross(xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0])
    a, b = xy.roll(-1, dims=1), xy.roll(1, dims=1)
    wing_area = _cross(a - neighbor, b - neighbor)
    silhouette = negative_sign_bit(wing_area) == negative_sign_bit(own_area[:, None])
    shift_x = (
        second.int() if not vertical else torch.zeros_like(second, dtype=torch.int32)
    )
    shift_y = second.int() if vertical else torch.zeros_like(second, dtype=torch.int32)
    origin = center + torch.stack((shift_x, shift_y), dim=-1)
    a, b = a - origin[:, None], b - origin[:, None]
    if vertical:
        a, b = a.flip(-1), b.flip(-1)
    dy = b[..., 1] - a[..., 1]
    crosses = (negative_sign_bit(a[..., 1]) != negative_sign_bit(b[..., 1])) & (dy != 0)
    sign = torch.where(second, -1, 1)
    t = sign[:, None] * _cross(a, b) / torch.where(crosses, dy, 1)
    distances = torch.where(crosses, t, -torch.inf)
    edge = distances.argmax(dim=1)
    valid = torch.gather(crosses & silhouette, 1, edge[:, None]).squeeze(1) & (
        own_area != 0
    )
    return edge, valid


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


def _pixel_coordinates(first, width):
    # The scalar overloads narrowed width to the signed int32 index dtype.
    width = (width + (1 << 31)) % (1 << 32) - (1 << 31)
    divisor = torch.full_like(first, width)
    return torch.stack(
        (
            torch.remainder(first, divisor),
            torch.div(first, divisor, rounding_mode="floor"),
        ),
        dim=-1,
    )


def _item_batches(rast, tri, clip, wings, ambiguous, rows):
    views, height, width, _ = rast.shape
    vertices = clip.shape[1]
    dummy = views * vertices
    x = torch.arange(width, dtype=torch.int32, device=rast.device)
    y = torch.arange(height, dtype=torch.int32, device=rast.device)[:, None]
    for view in range(views):
        xy, valid_vertex = _project_vertices(clip[view], width, height)
        image = rast[view].reshape(-1, 4)
        for y0 in range(0, height, rows):
            y1 = min(y0 + rows, height)
            grid = y[y0:y1] * width + x
            for vertical in (False, True):
                first = (
                    grid[: min(y1, height - 1) - y0] if vertical else grid[:, :-1]
                ).flatten()
                if first.numel() == 0:
                    continue
                other = first + (width if vertical else 1)
                a, b = image.index_select(0, first), image.index_select(0, other)
                second = (b[:, 3] > 0) & ((a[:, 3] == 0) | (b[:, 2] <= a[:, 2]))
                face_id = torch.where(second, b[:, 3], a[:, 3]).int() - 1
                nontrivial = (
                    (a[:, 3] != b[:, 3]) & (face_id >= 0) & (face_id < len(tri))
                )
                subset = nontrivial.nonzero().flatten()
                if not len(subset):
                    continue
                first, other, second, face_id, nontrivial = (
                    v.index_select(0, subset)
                    for v in (first, other, second, face_id, nontrivial)
                )
                face = face_id.clamp(0, len(tri) - 1)
                vid = tri.index_select(0, face)
                vertex_valid = ((vid >= 0) & (vid < vertices)).all(dim=-1)
                vid = vid.clamp(0, vertices - 1)
                corner_xy = xy.index_select(0, vid.flatten()).view(-1, 3, 2)
                wing = wings.index_select(0, face)
                wing_vid = torch.where((wing >= 0) & (wing < vertices), wing, vid)
                neighbor_xy = xy.index_select(0, wing_vid.flatten()).view(-1, 3, 2)
                center = _pixel_coordinates(first, width).float() + 0.5
                edge, hit = _select_edges(
                    corner_xy, neighbor_xy, center, second, vertical
                )
                valid = (
                    valid_vertex.index_select(0, vid.flatten()).view_as(vid).all(dim=-1)
                )
                wing_valid = valid_vertex.index_select(0, wing_vid.flatten()).view_as(
                    wing_vid
                )
                bad = ambiguous.index_select(0, face)
                edge_valid = torch.gather(wing_valid & ~bad, 1, edge[:, None]).squeeze(
                    1
                )
                active = nontrivial & vertex_valid & valid & hit & edge_valid
                first_end = torch.gather(vid.roll(-1, dims=1), 1, edge[:, None])
                second_end = torch.gather(vid.roll(1, dims=1), 1, edge[:, None])
                ends = torch.cat((first_end, second_end), dim=1) + view * vertices
                endpoints = torch.where(active[:, None], ends, dummy)
                subset = active.nonzero().flatten()
                if not len(subset):
                    continue
                first, other, endpoints, center, second = (
                    v.index_select(0, subset)
                    for v in (first, other, endpoints, center, second)
                )
                yield WorkItems(
                    torch.stack((first, other), dim=1) + view * height * width,
                    endpoints,
                    center,
                    torch.full_like(second, vertical),
                    second,
                )


def regroup(batches, h, w, rows=8):
    # A 128-row batch produces one horizontal and one vertical list.
    # Merge and restore the original sequence across all 8-row blocks.
    # Bound work and keep the scratch span <= 8*width.
    prev = None
    acc = []

    def flush():
        cls = type(acc[0])
        fields = [
            torch.cat([getattr(it, k) for it in acc])
            for k in (
                "pairs",
                "endpoint_indices",
                "first_center",
                "vertical",
                "front_is_second",
            )
        ]
        key = fields[0][:, 0].long() // (rows * w) * 2 + fields[3].long()
        order = torch.argsort(key, stable=True)
        for take in order.split(rows * w):
            yield cls(*(v.index_select(0, take) for v in fields))

    for items in batches:
        if not len(items.pairs):
            continue
        first = int(items.pairs[0, 0])
        key = (first // (h * w), first % (h * w) // (128 * w))
        if prev is not None and key != prev:
            yield from flush()
            acc.clear()
        acc.append(items)
        prev = key
    if acc:
        yield from flush()


class CachedAA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, color, rast, clip, tri, boost):
        assert (
            color.device.type == "cpu"
            and clip.device.type == "cpu"
            and color.dtype == torch.float32
        )
        h, w = rast.shape[1:3]
        image = color.reshape(-1, color.shape[-1])
        out = image.clone()
        pos = clip.reshape(-1, 4)
        saved = []
        if len(tri) and clip.shape[1]:
            wings, ambig = topology_wings(tri)
            for it in regroup(_item_batches(rast, tri, clip, wings, ambig, 128), h, w):
                pairs = it.pairs
                edge = pos.index_select(0, it.endpoint_indices.flatten()).reshape(
                    -1, 2, 4
                )
                blend, frame = edge_work_item(
                    edge, it.first_center, (h, w), it.vertical, it.front_is_second
                )
                dst = torch.where(blend > 0, pairs[:, 0], pairs[:, 1]).contiguous()
                pc = image.index_select(0, pairs.flatten()).reshape(
                    -1, 2, image.shape[-1]
                )
                out.index_add_(0, dst, (pc[:, 1] - pc[:, 0]) * blend[:, None])
                if ctx.needs_input_grad[0] or ctx.needs_input_grad[2]:
                    saved.extend(
                        [pairs, it.endpoint_indices, it.vertical, blend, *frame]
                    )
        ctx.boost = boost
        ctx.save_for_backward(color, clip, rast, tri, *saved)
        return out.view_as(color)

    @staticmethod
    @once_differentiable
    def backward(ctx, incoming):
        color, clip, rast, tri, *packed = ctx.saved_tensors
        image = color.reshape(-1, color.shape[-1])
        gradient = incoming.reshape_as(image)
        colors = gradient.clone()
        pos = clip.reshape(-1, 4)
        dp = torch.zeros_like(pos)
        for i in range(0, len(packed), 10):
            pairs, ends, vertical, blend, *frame = packed[i : i + 10]
            pc = image.index_select(0, pairs.flatten()).reshape(-1, 2, image.shape[-1])
            pi = gradient.index_select(0, pairs.flatten()).reshape_as(pc)
            edge = pos.index_select(0, ends.flatten()).reshape(-1, 2, 4)
            weighted = (
                torch.where(blend[:, None] > 0, pi[:, 0], pi[:, 1]) * blend[:, None]
            )
            colors.index_add_(
                0,
                pairs.flatten(),
                torch.stack((-weighted, weighted), dim=1).reshape(-1, image.shape[-1]),
            )
            _, local = pair_vjp(edge, pc, pi, blend, frame, rast.shape[1:3], vertical)
            dp.index_add_(0, ends.flatten(), local.reshape(-1, 4))
        return colors.view_as(color), None, dp.view_as(clip) * ctx.boost, None, None


def antialias(color, rast, pos, tri, topology_hash=None, pos_gradient_boost=1.0):
    if topology_hash is not None:
        raise ValueError("StdGEN does not pass a precomputed topology hash")
    if pos.ndim != 3:
        raise ValueError("StdGEN supplies instanced clip vertices")
    if {v.device for v in (color, rast, pos, tri)} != {color.device}:
        raise ValueError("Antialiasing requires same-device inputs")
    return CachedAA.apply(
        color.cpu(), rast.cpu(), pos.cpu(), tri.cpu(), pos_gradient_boost
    ).to(color.device)
