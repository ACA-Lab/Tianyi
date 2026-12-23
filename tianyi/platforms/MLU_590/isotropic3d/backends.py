"""Tile the hash grid and ray traversal to fit a single MLU."""

import torch
from torch.utils.checkpoint import checkpoint

from .dda_base import exclusive_sum, local_backend, pack_info, traverse
from .hashgrid import HashGrid

RAY_TILE = 512
SCAN_TILE = 2048
POINT_TILE = 16384


class Encoding(HashGrid):
    def forward(self, x):
        kernel = super().forward
        if len(x) <= POINT_TILE:
            return kernel(x)
        if not torch.is_grad_enabled():
            return torch.cat([kernel(tile) for tile in x.split(POINT_TILE)])
        # Nonreentrant checkpoint also supports the analytic-normal
        # autograd.grad(create_graph=True) call in the original geometry.
        return torch.cat(
            [
                checkpoint(kernel, tile, use_reentrant=False, preserve_rng_state=False)
                for tile in x.split(POINT_TILE)
            ]
        )


def traverse_all(
    rays_o, rays_d, binaries, aabbs, *, near_planes, far_planes, step_size, cone_angle
):
    # Match the lazy Rich import in the first nerfacc traversal.
    from nerfacc.data_specs import RayIntervals, RaySamples
    from rich.console import Console  # noqa: F401

    bounds = len(rays_o)
    kwargs = {"step_size": step_size, "cone_angle": cone_angle}
    if bounds <= RAY_TILE:
        return traverse(
            rays_o,
            rays_d,
            binaries,
            aabbs,
            near_planes=near_planes,
            far_planes=far_planes,
            **kwargs,
        )

    edges, samples = [], []
    ray_ids, edge_ids = [], []
    for start in range(0, bounds, RAY_TILE):
        tile = slice(start, start + RAY_TILE)
        edge, sample = traverse(
            rays_o[tile],
            rays_d[tile],
            binaries,
            aabbs,
            near_planes=near_planes[tile],
            far_planes=far_planes[tile],
            **kwargs,
        )
        edges.append(edge)
        samples.append(sample)
        ray_ids.append(sample.ray_indices + start)
        edge_ids.append(edge.ray_indices + start)
    ids = torch.cat(ray_ids)
    eids = torch.cat(edge_ids)
    return RayIntervals(
        vals=torch.cat([edge.vals for edge in edges]),
        ray_indices=eids,
        packed_info=pack_info(eids, bounds),
        is_left=torch.cat([edge.is_left for edge in edges]),
        is_right=torch.cat([edge.is_right for edge in edges]),
    ), RaySamples(
        vals=torch.cat([sample.vals for sample in samples]),
        ray_indices=ids,
        packed_info=pack_info(ids, bounds),
    )


def scan_all(values, packed):
    if packed is None or packed.size(0) <= SCAN_TILE or values.numel() == 0:
        return exclusive_sum(values, packed)
    # Read only packed offsets to schedule whole-ray tiles. All scan arithmetic
    # and gradients stay on the original tensor device.
    offsets = packed[::SCAN_TILE, 0].tolist() + [values.numel()]
    pieces = []
    for row, (lo, hi) in enumerate(zip(offsets, offsets[1:])):
        if hi == lo:
            continue
        rows = packed[row * SCAN_TILE : (row + 1) * SCAN_TILE]
        local = torch.stack((rows[:, 0] - lo, rows[:, 1]), dim=-1)
        pieces.append(exclusive_sum(values[lo:hi], local))
    return torch.cat(pieces)


def install_nerfacc():
    import nerfacc

    estimator, weights, _ = local_backend(traversal=traverse_all, scan=scan_all)
    nerfacc.OccGridEstimator = estimator
    nerfacc.render_weight_from_density = weights
