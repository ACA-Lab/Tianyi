"""Keep i1's BF16 reduction order across the image and text branches."""

from functools import partial

import torch
from torch.nn import functional as F

from . import ops
from .attention import joint, masked
from .norm import qnorm, rms
from .text import adapter, install_encoder, silu


def image_projection(model, layer, x):
    if not model.initial_step:
        return F.linear(x, layer.weight) + layer.bias
    return ops.project(x.flatten(0, 1), layer, split=True).view(*x.shape[:2], -1)


def feed_forward(layer, x, split=False):
    u, gate = ops.project(x, layer.w12, split).chunk(2, -1)
    return ops.project(silu(u) * gate, layer.w3)


def first_block(model, block):
    attn = block.attn

    def attend(q, k, v, mask):
        if model.initial_step:
            return torch.stack([masked(*branch) for branch in zip(q, k, v, mask)])
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    def project_text(x):
        return ops.project(x.flatten(0, 1), attn.qkv_text).view(*x.shape[:2], -1)

    def forward(image, text, image_freqs, text_freqs, mask):
        image = image.transpose(1, 2).contiguous().transpose(1, 2)
        image_out, text_out = attn(
            rms(image, block.norm1.scale, True),
            rms(text, block.norm1.scale),
            image_freqs,
            text_freqs,
            mask,
        )
        image = image + rms(image_out, block.norm3.scale)
        if model.initial_step:
            x = rms(image, block.norm2.scale, True)
            y = feed_forward(block.mlp_image, x.flatten(0, 1), split=True)
            image = image + rms(y.view_as(x), block.norm4.scale)
        else:
            image = image + block.norm4(block.mlp_image(block.norm2(image)))

        # Project only the active text rows before applying the residual.
        y = ops.project(text_out[mask], attn.proj_text, split=True)
        h = text[mask] + rms(y, block.norm3.scale)
        y = feed_forward(block.mlp_text, rms(h, block.norm2.scale))
        text = torch.zeros_like(text)
        text[mask] = h + rms(y, block.norm4.scale)
        return image, text

    attn.attend = attend
    attn.proj_text.forward = lambda x: x
    attn.qkv_text.forward = project_text
    for layer in (attn.qkv_image, attn.proj_image):
        layer.forward = partial(image_projection, model, layer)
    block.forward = forward


def bind_norm(layer, transposed):
    def forward(x):
        return rms(x, layer.scale, transposed and x.size(1) == 4096)

    layer.forward = forward


def preserve_layout(layer, args):
    image = args[0].transpose(1, 2).contiguous().transpose(1, 2)
    return (image, *args[1:])


def install(model, encoder):
    install_encoder(encoder)
    ops.patch_projection(model.x_embedder.proj)
    connector = model.text_encoder_adapter
    connector.forward = partial(adapter, connector)

    def attend(q, k, v, mask):
        if model.initial_step:
            return ops.attention(q, k, v, mask)
        return joint(q, k, v, mask)

    first_block(model, model.in_blocks[0])
    for index, block in enumerate(
        [*model.in_blocks, model.mid_block, *model.out_blocks]
    ):
        for layer in (block.attn.q_norm, block.attn.k_norm):
            layer.forward = partial(qnorm, w=layer.scale)
        if not index:
            continue
        block.attn.attend = attend
        down = index <= len(model.in_blocks)
        if down:
            block.register_forward_pre_hook(preserve_layout)
        bind_norm(block.norm1, down)
        bind_norm(block.norm2, down)
        bind_norm(block.norm3, False)
        bind_norm(block.norm4, False)
    bind_norm(model.final_layer.norm_final, False)
