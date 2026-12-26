"""DROID uses scatter reductions along a single edge dimension."""


def scatter_sum(src, index, dim=-1, out=None, dim_size=None):
    dim %= src.ndim
    if index.ndim == 1:
        index = index.view(*([1] * dim), -1)
    while index.ndim < src.ndim:
        index = index.unsqueeze(-1)
    if out is None:
        shape = list(src.shape)
        if dim_size is None:
            dim_size = int(index.max()) + 1 if index.numel() else 0
        shape[dim] = dim_size
        out = src.new_zeros(shape)
    return out.scatter_add_(dim, index.expand_as(src), src)


def scatter_mean(src, index, dim=-1, out=None, dim_size=None):
    result = scatter_sum(src, index, dim, out, dim_size)
    dim %= src.ndim
    if index.ndim != 1:
        raise ValueError("Expected one index per edge")
    counts = scatter_sum(
        src.new_ones(index.shape), index, 0, dim_size=result.shape[dim]
    )
    shape = [1] * src.ndim
    shape[dim] = -1
    return result.div_(counts.clamp_min_(1).view(shape))
