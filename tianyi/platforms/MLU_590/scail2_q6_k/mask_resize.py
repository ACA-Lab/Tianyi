"""Match the CUDA 2.6 half-precision SAM 3.1 mask resize."""

from functools import lru_cache

import torch
import torch.nn.functional as F

RESIZES = {(1, 1008, 288), (1, 252, 288), (32, 1008, 1152)}


@lru_cache(maxsize=len(RESIZES))
def _axis_table(source, destination):
    scale = source / destination
    support = max(scale, 1.0)
    center = (
        torch.arange(destination, device="cpu", dtype=torch.float32) + 0.5
    ) * scale
    start = (center - support + 0.5).to(torch.int64).clamp_min(0)
    stop = (center + support + 0.5).to(torch.int64).clamp_max(source)
    tap = torch.arange(int((stop - start).max()), device="cpu")
    index = start[:, None] + tap
    active = index < stop[:, None]
    inverse = torch.tensor(1.0 / support, dtype=torch.float32, device="cpu")
    offset = (start - center)[:, None] + tap + 0.5
    raw = (1 - (offset * inverse).abs()).clamp_min(0).masked_fill(~active, 0)
    total = raw[:, 0].clone()
    for coefficient in raw[:, 1:].unbind(1):
        total += coefficient
    # CUDA stores the raw weights as Half. Its Half /= overload also rounds
    # the FP32 sum to Half before the division and rounds the quotient to Half.
    weights = (raw.half().float() / total.half().float()[:, None]).half()
    return (
        index.clamp_max(source - 1).T.contiguous(),
        active.T.contiguous(),
        weights.T.contiguous(),
    )


def _last_axis(values, index, active, weights):
    indices = index.unbind(0)
    taps = weights.float().unbind(0)
    total = (values.index_select(-1, indices[0]).float() * taps[0]).half().float()
    for j in range(1, len(indices)):
        # Product rounding is Half; running addition in source order is FP32.
        product = (values.index_select(-1, indices[j]).float() * taps[j]).half().float()
        total = torch.where(active[j], total + product, total)
    return total.half()


def interpolate_half_mask(mask, source, destination):
    index, active, weights = (
        tensor.to(mask.device) for tensor in _axis_table(source, destination)
    )
    horizontal = _last_axis(mask, index, active, weights)
    vertical = _last_axis(horizontal.transpose(-1, -2), index, active, weights)
    return vertical.transpose(-1, -2).contiguous()


class TrackerFunctional:
    """Use the archived half arithmetic for the tracker's three AA mask sizes."""

    def __getattr__(self, name):
        return getattr(F, name)

    def interpolate(self, mask, *args, **kwargs):
        size = kwargs.get("size")
        if (
            mask.device.type == "mlu"
            and mask.dtype == torch.float16
            and kwargs.get("mode") == "bilinear"
            and kwargs.get("align_corners") is False
            and kwargs.get("antialias")
            and mask.ndim == 4
            and size is not None
        ):
            batch, channels, height, width = mask.shape
            if batch == 1 and height == width and size[0] == size[1]:
                if (channels, height, size[0]) in RESIZES:
                    return interpolate_half_mask(mask, height, size[0])
        return F.interpolate(mask, *args, **kwargs)
