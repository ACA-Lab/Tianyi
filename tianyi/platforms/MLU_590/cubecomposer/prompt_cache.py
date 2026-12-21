"""Reuse deterministic text embeddings across the 18 windows of a panorama."""

import random
from functools import wraps

import numpy as np
import torch


def rng_state():
    _, keys, *position = np.random.get_state()
    return (
        random.getstate(),
        keys.tobytes(),
        position,
        torch.get_rng_state().numpy().tobytes(),
        torch.mlu.get_rng_state().cpu().numpy().tobytes(),
    )


def cache_prompt(encode):
    @wraps(encode)
    def process(unit, pipe, prompt, positive):
        cache = getattr(pipe, "prompt_cache", None)
        if (
            cache is None
            or not isinstance(prompt, str)
            or torch.is_grad_enabled()
            or pipe.prompter.refiners
            or pipe.text_encoder.training
            or pipe.prompter.text_encoder is not pipe.text_encoder
        ):
            return encode(unit, pipe, prompt, positive)
        key = (id(pipe.text_encoder), pipe.device, pipe.torch_dtype, prompt, positive)
        if key in cache and cache[key] is None:
            return encode(unit, pipe, prompt, positive)
        previous, verified = cache.get(key, (None, False))
        if verified:
            return {"context": previous.clone()}

        state = rng_state()
        result = encode(unit, pipe, prompt, positive)
        if (
            state != rng_state()
            or set(result) != {"context"}
            or not torch.isfinite(result["context"]).all()
        ):
            cache[key] = None
        elif previous is None:
            cache[key] = (result["context"].clone(), False)
        else:
            # Only reuse a prompt after two identical encodings in this clip.
            current = result["context"]
            if (
                previous.device == current.device
                and previous.dtype == current.dtype
                and torch.equal(previous, current)
            ):
                cache[key] = (previous, True)
            else:
                cache[key] = None
        return result

    return process
