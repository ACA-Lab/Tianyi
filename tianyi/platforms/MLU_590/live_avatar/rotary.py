"""Keep Live-Avatar's complex128 rotary tables on the host."""

from functools import wraps

import torch


class HostFrequencies:
    """Hide the complex table from FSDP's input transfer."""

    def __init__(self, tensor):
        self.tensor = tensor


def _host(value):
    if isinstance(value, HostFrequencies):
        return value.tensor
    if isinstance(value, torch.Tensor):
        return value.cpu()
    if isinstance(value, (list, tuple)):
        return type(value)(_host(item) for item in value)
    return value


def precompute_on_cpu(fn):
    @wraps(fn)
    def wrapped(x, grid_sizes, freqs, start=None):
        with torch.device("cpu"):
            return fn(x.detach().cpu(), _host(grid_sizes), _host(freqs), _host(start))

    return wrapped


def rotate_on_cpu(fn):
    @wraps(fn)
    def wrapped(x, grid_sizes, freqs, *args, **kwargs):
        with torch.device("cpu"):
            result = fn(x.cpu(), grid_sizes, _host(freqs), *args, **kwargs)
        return result.to(x.device)

    return wrapped
