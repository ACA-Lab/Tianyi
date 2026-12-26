"""Generate images with Meissonic on MetaX C500."""

from functools import partial, wraps
from pathlib import Path
from unittest.mock import patch

import torch
from tianyi_meissonic import checkpoint_scheduler
from torch.nn import functional as F
from transformers import CLIPTextModelWithProjection

from tianyi.models.meissonic import infer
from tianyi.platforms.MUXI_C500.monetico.sampling import cpu_sampler


def single_attention(query, key, value, **kwargs):
    scores = query.float() @ key.float().transpose(-2, -1)
    weights = (scores * query.size(-1) ** -0.5).softmax(-1)
    return (weights.half().float() @ value.float()).half()


def joint_attention(query, key, value, **kwargs):
    scores = query.float() @ key.float().transpose(-2, -1)
    scale = 1.4426950408889634 * query.size(-1) ** -0.5
    # Accumulate the softmax from the last key tile, rescaling at each new maximum.
    maximum = total = mass = None
    for start in reversed(range(0, key.size(-2), 128)):
        tile = scores[..., start : start + 128]
        peak = tile.amax(-1, keepdim=True)
        if maximum is not None:
            peak = torch.maximum(peak, maximum)
        weights = torch.exp2(tile * scale - peak * scale)
        numerator = weights.half().float() @ value[..., start : start + 128, :].float()
        denominator = weights.sum(-1, keepdim=True)
        if maximum is not None:
            factor = torch.exp2((maximum - peak) * scale)
            numerator = numerator + total * factor
            denominator = denominator + mass * factor
        maximum, total, mass = peak, numerator, denominator
    return (total / mass).half()


def use_attention(block, attention):
    forward = block.attn.forward

    @wraps(forward)
    def attend(*args, **kwargs):
        with patch.object(F, "scaled_dot_product_attention", attention):
            return forward(*args, **kwargs)

    block.attn.forward = attend


def load_pipeline(config):
    load_text = partial(
        CLIPTextModelWithProjection.from_pretrained, attn_implementation="eager"
    )
    with patch.object(CLIPTextModelWithProjection, "from_pretrained", load_text):
        pipe = infer.load_pipeline(config)

    for block in pipe.transformer.transformer_blocks:
        use_attention(block, joint_attention)
    for block in pipe.transformer.single_transformer_blocks:
        use_attention(block, single_attention)
    return pipe


if __name__ == "__main__":
    with cpu_sampler(threads=1) as sampler:
        checkpoint_scheduler.torch = sampler
        infer.run_cli(
            load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__
        )
