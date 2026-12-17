"""Reproduce the enhancer's seed-zero draws over its 64 most likely tokens."""

from functools import lru_cache

import numpy as np
import torch
from torch.overrides import TorchFunctionMode

from tianyi.platforms.MLU_590.lamp_qwen25_vl.sampling import uniform


@lru_cache(maxsize=1)
def noise():
    draws = (uniform(0, step, rank) for step in range(2048) for rank in range(64))
    values = np.fromiter(draws, dtype=np.float32).reshape(2048, 64)
    eps = np.float32(2**-24)
    return torch.from_numpy(
        np.where(values >= 1 - eps, eps, -np.log(values))
    ).bfloat16()


class StableOrder(TorchFunctionMode):
    """Break BF16 ties by token ID in both top-k and nucleus filtering."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func in (torch.topk, torch.sort):
            logits = args[0]
            count = args[1] if func is torch.topk else logits.size(-1)
            ids = torch.argsort(
                logits.detach().cpu(), dim=-1, descending=True, stable=True
            )
            ids = ids[:, :count].contiguous().to(logits.device)
            return logits.gather(1, ids), ids
        return func(*args, **(kwargs or {}))


def sampler(model):
    rows = iter(noise().unbind())

    def sample_token(
        logits,
        temperature,
        top_k,
        top_p,
        min_p,
        repetition_penalty,
        token_history,
        generator,
        do_sample=True,
        presence_penalty=0.0,
        penalty_mask=None,
    ):
        if not do_sample or generator.initial_seed() != 0 or top_k != 64:
            raise ValueError(
                "The ERNIE prompt enhancer requires sampling with seed 0 and top_k 64"
            )
        with StableOrder():
            probs, ids = model.processed_probs(
                logits,
                temperature,
                top_k,
                top_p,
                min_p,
                repetition_penalty,
                token_history,
                presence_penalty=presence_penalty,
                penalty_mask=penalty_mask,
            )
        rank = torch.argmax(probs / next(rows).to(logits.device), dim=-1, keepdim=True)
        return ids.gather(1, rank)

    return sample_token
