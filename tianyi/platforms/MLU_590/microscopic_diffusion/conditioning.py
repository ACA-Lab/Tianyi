"""Compute CLIP and PNDM time embeddings with the A100 FP16 reduction order."""

from functools import partial

import torch
from torch.nn import functional as F

from tianyi.platforms.MLU_590.text2video_zero_anime.conditioning import (
    quick_gelu,
    time_projection,
)
from tianyi.platforms.MLU_590.text2video_zero_anime.tables import activate
from tianyi.platforms.MLU_590.timestep_embedding import (
    time_embedding,
    timestep_frequencies,
)
from tianyi.platforms.MLU_590.trinart_cuda_successor import clip


def silu(x):
    if x.shape == (2, 1280):
        return activate("silu", x)
    return F.silu(x)


def install(pipe):
    clip.install(pipe.text_encoder)
    for block in pipe.text_encoder.text_model.encoder.layers:
        block.mlp.activation_fn.forward = quick_gelu

    unet = pipe.unet
    frequencies = timestep_frequencies(unet.time_proj.num_channels)
    table = time_embedding(frequencies, torch.arange(1000))
    # Both guidance branches use the same timestep. Reuse its projections across prompts.
    cache = {}
    current = {}

    def embedding(timesteps):
        nonlocal current
        step = int(timesteps[0])
        current = cache.setdefault(step, {})
        return table[step].repeat(len(timesteps), 1).to(timesteps.device)

    def project(layer, hidden):
        if layer not in current:
            current[layer] = time_projection(layer, hidden)
        return current[layer]

    unet.time_proj.forward = embedding
    unet.time_embedding.act.forward = silu
    for name, layer in unet.named_modules():
        if name in (
            "time_embedding.linear_1",
            "time_embedding.linear_2",
        ) or name.endswith(".time_emb_proj"):
            layer.forward = partial(project, layer)
        elif name.endswith(".nonlinearity") and isinstance(layer, torch.nn.SiLU):
            layer.forward = silu
