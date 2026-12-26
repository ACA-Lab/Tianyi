"""MLU dimension-0 replacements used by StdGEN refinement remeshing."""

import torch


def scatter_mean(src, index, dim=0, out=None):
    if (
        src.device.type != "mlu"
        or dim != 0
        or out is None
        or src.ndim != 2
        or index.shape not in ((src.shape[0], 1), src.shape)
    ):
        raise ValueError("unsupported scatter_mean shape/device")
    index = index.expand_as(src).to(torch.int64)
    count = torch.zeros_like(out)
    out.scatter_add_(0, index, src)
    count.scatter_add_(0, index, torch.ones_like(src))
    out.div_(count.clamp_min(1))
    return out


def scatter_max(src, index, dim=0, out=None):
    if (
        src.device.type != "mlu"
        or dim != 0
        or out is None
        or src.ndim not in (1, 2)
        or index.shape != src.shape
    ):
        raise ValueError("unsupported scatter_max shape/device")
    if (
        src.shape[0] >= 2**31
        or out.shape[0] >= 2**31
        or (
            index.numel() and (int(index.min()) < 0 or int(index.max()) >= out.shape[0])
        )
    ):
        raise OverflowError("scatter index out of supported bounds")
    if src.dtype == torch.int64:
        if src.numel() and (int(src.min()) < -(2**31) or int(src.max()) >= 2**31):
            raise OverflowError("scatter values exceed int32")
        if out.numel() and (int(out.min()) < -(2**31) or int(out.max()) >= 2**31):
            raise OverflowError("scatter initial output exceeds int32")
        work = out.to(torch.int32)
        values = src.to(torch.int32)
    else:
        work = out
        values = src
    index = index.to(torch.int32)
    work.scatter_reduce_(0, index, values, reduce="amax", include_self=True)
    out.copy_(work)
    winner = values == work.gather(0, index)
    positions = (
        torch.arange(src.shape[0], device=src.device, dtype=torch.int32)
        .reshape((src.shape[0],) + (1,) * (src.ndim - 1))
        .expand_as(src)
    )
    sentinel = src.shape[0]
    candidates = torch.where(winner, positions, torch.full_like(positions, sentinel))
    arg = torch.full(out.shape, sentinel, device=src.device, dtype=torch.int32)
    arg.scatter_reduce_(0, index, candidates, reduce="amin", include_self=True)
    return out, arg.to(torch.int64)
