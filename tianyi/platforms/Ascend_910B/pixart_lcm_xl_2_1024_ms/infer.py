"""Match the split accumulation in the first PixArt-LCM query projection."""

from functools import partial

import torch
from diffusers import LCMScheduler, PixArtAlphaPipeline

from tianyi.models.pixart import load_pipeline
from tianyi.platforms.Ascend_910B.pixart import main


def split_query(layer, hidden):
    x = hidden.flatten(0, 1)
    left, right = x.chunk(2, dim=-1)
    w_left, w_right = layer.weight.chunk(2, dim=-1)
    a = torch.mm(left.float(), w_left.float().T)
    b = torch.mm(right.float(), w_right.float().T)
    return ((b + layer.bias.float()) + a.half().float()).half().reshape_as(hidden)


def load(config, *, device):
    pipe = load_pipeline(
        config,
        device=device,
        pipeline_class=PixArtAlphaPipeline,
        scheduler_class=LCMScheduler,
    )
    query = pipe.transformer.transformer_blocks[0].attn1.to_q
    native = query.forward

    def select_projection(module, args, kwargs):
        first = kwargs["timestep"].item() == 999
        query.forward = partial(split_query, query) if first else native

    pipe.transformer.register_forward_pre_hook(select_projection, with_kwargs=True)
    return pipe


if __name__ == "__main__":
    main("pixart_lcm_xl_2_1024_ms", load)
