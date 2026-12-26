"""Wan-Move uses FP32 attention inputs after complex128 rotation."""

import math

import torch

from tianyi.platforms.MLU_590.wan_rotary import phases
from tianyi.platforms.MLU_590.wan_rotary_stream import streamed_rotation

rotate = streamed_rotation(fp32_output=True)


def rope_apply(x, grid_sizes, freqs):
    grids = grid_sizes.tolist()
    if len(grids) == 1 and x.shape[1] == math.prod(grids[0]):
        return rotate(x, phases(freqs, *grids[0]), 4096)

    result = x.float().clone()
    for index, grid in enumerate(grids):
        phase = phases(freqs, *grid)
        values = x[index : index + 1, : len(phase)]
        result[index, : len(phase)] = rotate(values, phase, 4096)[0]
    return result


def negative_context(model, prompt):
    # Verify the cached T5 output against a second encoding before reuse.
    key = (prompt, model.param_dtype, model.device)
    cached = getattr(model, "negative_cache", None)
    if cached is None or cached[0] != key:
        context = model.text_encoder([prompt], model.device)
        model.negative_cache = key, [t.detach().cpu().clone() for t in context], False
        return context

    _, saved, verified = cached
    if not verified:
        fresh = model.text_encoder([prompt], model.device)
        if len(fresh) != len(saved) or any(
            not torch.equal(t.cpu(), previous) for t, previous in zip(fresh, saved)
        ):
            model.negative_cache = None
            return fresh
        model.negative_cache = key, saved, True
    return [t.to(model.device) for t in saved]
