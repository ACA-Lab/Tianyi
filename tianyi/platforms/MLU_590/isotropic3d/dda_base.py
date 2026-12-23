"""Ray traversal and prefix sums for a single occupancy grid."""

from types import FunctionType

import torch

from .cuda_minmax import fmaxf, fminf

RES = 32
STEP = 1.732 * 2 / 512


@torch.no_grad()
def pack_info(indices, n_rays):
    counts = indices.new_zeros(n_rays)
    counts.index_add_(0, indices, torch.ones_like(indices))
    return torch.stack((counts.cumsum(0, dtype=indices.dtype) - counts, counts), dim=-1)


def exclusive_sum(values, packed):
    """Restart the FP32 scan for each packed ray, including empty rays."""
    if packed is None:
        return torch.cumsum(
            torch.cat((torch.zeros_like(values[..., :1]), values[..., :-1]), dim=-1),
            dim=-1,
        )
    if not values.numel():
        return values
    starts, counts = packed.unbind(-1)
    width = int(counts.max())
    rows = torch.repeat_interleave(
        torch.arange(starts.numel(), device=values.device),
        counts,
        output_size=values.numel(),
    )
    columns = torch.arange(values.numel(), device=values.device) - starts[rows]
    cells = rows * width + columns
    dense = (
        values.new_zeros(starts.numel() * width)
        .scatter(0, cells, values)
        .view(-1, width)
    )
    exclusive = torch.cat(
        (torch.zeros_like(dense[:, :1]), dense[:, :-1]), dim=1
    ).cumsum(1)
    return exclusive.flatten().index_select(0, cells)


def _clipped_slabs(origin, inv, lo, hi, near, far):
    enters = torch.where(inv >= 0, (lo - origin) * inv, (hi - origin) * inv)
    leaves = torch.where(inv >= 0, (hi - origin) * inv, (lo - origin) * inv)
    begin, end = enters[:, 0], leaves[:, 0]
    hit = torch.ones_like(begin, dtype=torch.bool)
    for axis in (1, 2):
        a, b = enters[:, axis], leaves[:, axis]
        hit &= ~((begin > b) | (a > end))
        begin = torch.where(a > begin, a, begin)
        end = torch.where(b < end, b, end)
    hit &= ~(end <= 0)
    begin, end = fmaxf(begin, near), fminf(end, far)
    return begin, end, hit & (begin < end)


@torch.no_grad()
def traverse(
    rays_o, rays_d, binaries, aabbs, *, near_planes, far_planes, step_size, cone_angle
):
    """SM80 source DDA, specialized to the renderer's positive constant-step route."""
    from nerfacc.data_specs import RayIntervals, RaySamples

    rays = rays_o.shape[0]
    if (
        binaries.shape != (1, RES, RES, RES)
        or aabbs.shape != (1, 6)
        or rays_o.shape != (rays, 3)
        or rays_d.shape != rays_o.shape
        or rays_o.dtype != rays_d.dtype
        or rays_o.dtype != torch.float32
        or cone_angle != 0.0
        or step_size != STEP
        or rays > 512
    ):
        raise ValueError("Expected one occupancy grid and at most 512 rays")
    lo, hi = aabbs[0, :3], aabbs[0, 3:]
    zero = rays_d == 0
    if bool(
        (zero.all(dim=1) | (zero & ((rays_o == lo) | (rays_o == hi))).any(dim=1)).any()
    ):
        raise ValueError(
            "degenerate or on-face parallel rays are outside the diagnostic fixture"
        )
    inv = rays_d.reciprocal()
    begin, end, active = _clipped_slabs(rays_o, inv, lo, hi, near_planes, far_planes)
    # The C++ traverser initializes each entry/final voxel from an epsilon
    # displacement, and retains the phase of repeated FP32 step additions.
    safe_begin = torch.where(active, begin, 0)[:, None]
    safe_end = torch.where(active, end, 0)[:, None]
    start = torch.addcmul(rays_o, rays_d, safe_begin + 1e-6)
    finish = torch.addcmul(rays_o, rays_d, safe_end - 1e-6)
    voxel = (hi - lo) / RES
    current = (((start - lo) / (hi - lo)) * RES).to(torch.int32).clamp(0, RES - 1)
    final = (((finish - lo) / (hi - lo)) * RES).to(torch.int32).clamp(0, RES - 1)
    step_axis = rays_d.sign().to(torch.int32)
    next_edge = current + (rays_d > 0).to(torch.int32)
    dist = torch.where(
        rays_d == 0,
        safe_end,
        torch.addcmul(safe_begin, lo + (next_edge.float() * voxel - start), inv),
    )
    delta = torch.where(rays_d == 0, safe_end, voxel * inv * step_axis.float())
    overflow = final + step_axis

    last = near_planes.clone()
    for _ in range(8192):
        advance = active & (last + step_size * 0.5 < begin)
        if not bool(advance.any()):
            break
        last = torch.where(advance, last + step_size, last)
    else:
        raise ValueError("diagnostic near-plane advance exceeded its bound")

    active_axes = torch.arange(3, device=last.device)
    continuous = torch.zeros_like(active)
    emitted, left_edges, right_edges, new_edges = [], [], [], []
    for _ in range(3 * RES + 4):
        if not bool(active.any()):
            break
        traverse_end = fminf(dist.min(dim=1).values, end)
        ix, iy, iz = current.clamp(0, RES - 1).unbind(-1)
        occupied = binaries.flatten().index_select(
            0, ((ix * RES + iy) * RES + iz).long()
        )
        continuous = continuous & occupied
        for _ in range(8192):
            advance = active & (last + step_size * 0.5 < traverse_end)
            if not bool(advance.any()):
                break
            next_t = last + step_size
            include = advance & occupied
            emitted.append(include)
            new_edges.append(~continuous)
            left_edges.append(last)
            right_edges.append(next_t)
            continuous = continuous | include
            last = torch.where(advance, next_t, last)
        else:
            raise ValueError("diagnostic cell-step count exceeded its bound")
        dx, dy, dz = dist.unbind(-1)
        axis = torch.where((dx < dy) & (dx < dz), 0, torch.where(dy < dz, 1, 2))
        move = (axis[:, None] == active_axes) & active[:, None]
        current = current + torch.where(move, step_axis, 0)
        dist = dist + torch.where(move, delta, 0)
        active = active & ~(move & (current == overflow)).any(dim=1)
    else:
        raise ValueError("diagnostic DDA exceeded its voxel-crossing bound")

    indices = torch.empty(0, device=last.device, dtype=torch.int64)
    starts = ends = last[:0]
    new = active[:0]
    if emitted:
        mask = torch.stack(emitted, dim=1)
        indices = mask.nonzero()[:, 0]
        starts = torch.stack(left_edges, dim=1)[mask]
        ends = torch.stack(right_edges, dim=1)[mask]
        new = torch.stack(new_edges, dim=1)[mask]
    packed = pack_info(indices, rays)
    samples = RaySamples(
        vals=(starts + ends) * 0.5, ray_indices=indices, packed_info=packed
    )
    # Keep the original interval format: shared edges carry both role flags.
    keep = torch.stack((new, torch.ones_like(new)), dim=-1).reshape(-1)
    vals = torch.stack((starts, ends), dim=-1).reshape(-1)[keep]
    same_as_next = torch.cat((~new[1:], new[:1] & False), dim=0)
    left = torch.stack((new, same_as_next), dim=-1).reshape(-1)[keep]
    right = torch.stack((torch.zeros_like(new), torch.ones_like(new)), dim=-1).reshape(
        -1
    )[keep]
    edge_indices = indices[:, None].expand(-1, 2).reshape(-1)[keep]
    return RayIntervals(
        vals=vals,
        ray_indices=edge_indices,
        packed_info=pack_info(edge_indices, rays),
        is_left=left,
        is_right=right,
    ), samples


def local_backend(*, traversal=traverse, scan=exclusive_sum):
    """Bind MLU kernels to nerfacc without changing other renderers."""
    import nerfacc
    from nerfacc import volrend

    if nerfacc.__version__ != "0.5.2":
        raise ValueError("Expected nerfacc 0.5.2")

    def bind(fn, **replacements):
        copy = FunctionType(
            fn.__code__,
            {**fn.__globals__, **replacements},
            fn.__name__,
            fn.__defaults__,
            fn.__closure__,
        )
        copy.__kwdefaults__ = fn.__kwdefaults__
        return copy

    trans = bind(
        volrend.render_transmittance_from_density,
        pack_info=pack_info,
        exclusive_sum=scan,
    )
    visibility = torch.no_grad()(
        bind(
            volrend.render_visibility_from_density.__wrapped__,
            render_transmittance_from_density=trans,
        )
    )
    weights = bind(
        volrend.render_weight_from_density, render_transmittance_from_density=trans
    )

    class OccGridEstimator(nerfacc.OccGridEstimator):
        sampling = torch.no_grad()(
            bind(
                nerfacc.OccGridEstimator.sampling.__wrapped__,
                traverse_grids=traversal,
                render_visibility_from_density=visibility,
            )
        )

    return OccGridEstimator, weights, volrend.accumulate_along_rays
