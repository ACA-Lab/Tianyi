"""Reuse the active MOVA tower's BF16 weights across denoising steps."""

from contextlib import contextmanager

import torch
from torch import nn


def signature(tensor):
    return (
        tensor.data_ptr(),
        tensor._version,
        tensor.shape,
        tensor.dtype,
        tensor.stride(),
    )


def cache_linear(group, layer, weights):
    params = tuple(layer.parameters())
    if (
        group.modules != [layer]
        or group.stream is None
        or group.record_stream
        or set(group.cpu_param_dict) != set(params)
        or any(p.dtype != torch.bfloat16 for p in params)
    ):
        raise ValueError(
            "Expected a single BF16 linear layer with streamed CPU offload"
        )

    pin = group._pinned_memory_tensors
    restore = group._offload_to_memory

    def versions(copies):
        return tuple(
            (p._version, signature(group.cpu_param_dict[p]), signature(copies[p]))
            for p in params
        )

    @contextmanager
    def sources():
        if group not in weights:
            with pin() as pinned:
                yield pinned
            return
        copies, saved = weights[group]
        if saved != versions(copies):
            raise RuntimeError("MOVA weights changed during denoising")
        yield copies

    def offload():
        if group in weights:
            restore()
            return
        copies = {p: p.detach() for p in params}
        # Diffusers synchronizes the compute stream before restoring CPU storage.
        restore()
        for p, copy in copies.items():
            if not torch.equal(
                copy.cpu().view(torch.int16), p.detach().view(torch.int16)
            ):
                raise RuntimeError("MOVA transfer changed the BF16 weights")
        weights[group] = copies, versions(copies)

    group._pinned_memory_tensors = sources
    group._offload_to_memory = offload


def cache_video_weights(pipe):
    from diffusers.hooks.group_offloading import _GROUP_OFFLOADING

    weights = {}
    for tower in (pipe.video_dit, pipe.video_dit_2):
        size = 0
        for layer in tower.blocks.modules():
            if not isinstance(layer, nn.Linear):
                continue
            size += sum(p.numel() * p.element_size() for p in layer.parameters())
            hook = layer._diffusers_hook.get_hook(_GROUP_OFFLOADING)
            cache_linear(hook.group, layer, weights)
        if size > 27 * 2**30:
            raise ValueError("MOVA video weights exceed the 27 GiB cache")
    pipe.video_weights = weights
