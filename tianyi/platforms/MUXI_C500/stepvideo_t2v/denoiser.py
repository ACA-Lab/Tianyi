"""Run StepVideo on a single C500 with the A100 tensor-parallel reduction order."""

from contextlib import ExitStack
from functools import partial
from unittest.mock import patch

import torch

from .attention import attention
from .reductions import (
    head_norm,
    layer_norm,
    linear,
    patch_embedding,
    projection,
    ring_sum,
    text_projection,
    timestep,
)


def gelu(x):
    result = torch.empty_like(x)
    for rows, dest in zip(x.split(128, 1), result.split(128, 1), strict=True):
        t = rows.cpu().float()
        dest.copy_(
            0.5 * t * (1 + torch.tanh(0.7978845608028654 * (t + 0.044715 * t**3)))
        )
    return result


def first_step(model):
    # The largest hidden states are shared by both guidance branches at step 0.
    stack = ExitStack()

    def bind(layer, operation):
        stack.enter_context(layer.register_forward_hook(operation))

    first = model.transformer_blocks[0]
    bind(first.attn1.wqkv, projection)
    bind(first.attn1.q_norm, head_norm)
    bind(first.attn1.k_norm, head_norm)
    bind(first.attn2.wq, projection)
    bind(first.attn2.wkv, text_projection)
    bind(first.norm2, layer_norm)
    bind(first.ff.net[0].proj, projection)
    bind(model.clip_projection, text_projection)
    bind(model.caption_projection.linear_1, text_projection)
    bind(model.caption_projection.linear_2, text_projection)
    for block in model.transformer_blocks:
        reduce = partial(ring_sum, host=block is first)
        for layer in (block.attn1.wo, block.attn2.wo, block.ff.net[2]):
            bind(layer, reduce)
    for module in (first.attn1, first.attn2):
        stack.enter_context(patch.object(module, "core_attention", attention))
    stack.enter_context(patch.object(first.ff.net[0], "gelu", gelu))
    bind(model, lambda *_: stack.close())
    return stack


def place(model):
    # Keep room for the text encoder and transfer the last 16 blocks on demand.
    blocks = model.transformer_blocks
    model.transformer_blocks = blocks[:32]
    model.to("cuda")
    model.transformer_blocks = blocks


def setup(model):
    def load(block, args):
        block.to("cuda")

    def offload(block, args, output):
        block.cpu()

    blocks = model.transformer_blocks
    for block in blocks[32:]:
        block.register_forward_pre_hook(load)
        block.register_forward_hook(offload)
    norm = model.adaln_single
    norm.emb.time_proj.register_forward_hook(timestep)
    norm.emb.timestep_embedder.linear_1.register_forward_hook(linear)
    norm.emb.timestep_embedder.linear_2.register_forward_hook(linear)
    norm.linear.register_forward_hook(linear)
    model.pos_embed.proj.register_forward_hook(patch_embedding)
    blocks[0].norm1.register_forward_hook(layer_norm)
