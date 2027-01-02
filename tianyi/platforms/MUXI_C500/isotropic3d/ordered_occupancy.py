"""Ordered writes for Isotropic3D's NerfAcc occupancy grid on C500."""

from functools import wraps

import torch


def _write_last(occs, cell_ids, values):
    # Each cell keeps the last proposal in sampling order.
    if not cell_ids.numel():
        return
    ids, order = torch.sort(cell_ids, stable=True)
    last = torch.ones_like(ids, dtype=torch.bool)
    last[:-1] = ids[:-1] != ids[1:]
    select = order[last]
    occs[cell_ids[select]] = values[select]


def install():
    from nerfacc.estimators.occ_grid import OccGridEstimator, grid_jitter

    original = OccGridEstimator._update
    if getattr(original, "_ordered_c500", False):
        return

    @wraps(original)
    @torch.no_grad()
    def update(
        self, step, occ_eval_fn, occ_thre=0.01, ema_decay=0.95, warmup_steps=256
    ):
        if step < warmup_steps or not self.occs.is_cuda:
            return original(self, step, occ_eval_fn, occ_thre, ema_decay, warmup_steps)
        # Sample the same cells as NerfAcc before resolving duplicate writes.
        groups = self._sample_uniform_and_occupied_cells(self.cells_per_lvl // 4)
        for level, indices in enumerate(groups):
            grid_coords = self.grid_coords[indices]
            x = (
                grid_coords + grid_jitter(grid_coords, dtype=torch.float32)
            ) / self.resolution
            x = self.aabbs[level, :3] + x * (
                self.aabbs[level, 3:] - self.aabbs[level, :3]
            )
            occ = occ_eval_fn(x).squeeze(-1)
            cell_ids = level * self.cells_per_lvl + indices
            proposals = torch.maximum(self.occs[cell_ids] * ema_decay, occ)
            _write_last(self.occs, cell_ids, proposals)
        self.binaries = (self.occs > torch.clamp(self.occs.mean(), max=occ_thre)).view(
            self.binaries.shape
        )

    update._ordered_c500 = True
    OccGridEstimator._update = update
