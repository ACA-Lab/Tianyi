"""Accumulate vertex values during CPU mesh refinement."""


def scatter_mean(*, src, index, dim, out):
    rows = index[:, 0]
    degree = out.new_zeros((len(out), 1))
    degree.index_add_(dim, rows, out.new_ones(index.shape))
    return out.index_add_(dim, rows, src).div_(degree.clamp_min_(1))


def scatter_max(*, src, index, dim, out):
    return out.scatter_reduce_(dim, index, src, reduce="amax", include_self=True)
