"""Match the A100 Euler noise stream and audio attention precision."""

import math

import torch

from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


def noise_sampler(x, generator):
    def draw(sigma, sigma_next):
        offset = generator.get_offset()
        native = torch.randn(
            x.size(), dtype=x.dtype, device=x.device, generator=generator
        )
        values = normal(generator.initial_seed(), native.numel(), start_offset=offset)
        return torch.from_numpy(values).reshape_as(native).to(native)

    return draw


def audio_attention(q, k, v, heads, mask):
    def split(tensor):
        return tensor.reshape(*tensor.shape[:2], heads, -1).transpose(1, 2).float()

    force_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.autocast("cuda", enabled=False):
            query, key, value = map(split, (q, k, v))
            scores = (query @ key.transpose(-1, -2)) * (1 / math.sqrt(query.size(-1)))
            if mask is not None:
                if mask.ndim == 2:
                    mask = mask[None, None]
                elif mask.ndim == 3:
                    mask = mask[:, None]
                if mask.dtype == torch.bool:
                    scores = scores.masked_fill(~mask, -torch.inf)
                else:
                    scores = scores + mask.to(scores.dtype)
            out = scores.softmax(dim=-1) @ value
            return out.transpose(1, 2).reshape_as(q).to(q.dtype)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = force_tf32
