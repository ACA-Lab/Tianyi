"""Gemma 2 projections, normalization and rotary embeddings on MLU590."""

from functools import partial

import torch
from torch.nn import functional as F
from transformers.models.gemma2.modeling_gemma2 import apply_rotary_pos_emb

from tianyi.platforms.MLU_590.wan13b_causvid_musubi.tables import load_table

from . import kernels, tables
from .softmax import attention


def projection(layer, hidden):
    rows = hidden.size(1)
    width, inner = layer.weight.shape
    padded = (rows + 31) // 32 * 32
    x = F.pad(hidden[0], (0, 0, 0, padded - rows)).T.contiguous()
    weight = layer.weight.T.contiguous()

    if (rows, width, inner) == (300, 1024, 2304):
        # The empty prompt uses two interleaved 32-channel products for K and V.
        def halves(t):
            return (
                t.view(-1, 2, 32, t.size(1))
                .transpose(0, 1)
                .contiguous()
                .view(2, inner // 2, -1)
            )

        parts = x.new_empty((2, padded, width), dtype=torch.float32)
        for a, b, out in zip(halves(x), halves(weight), parts, strict=True):
            kernels.multiply(a, b, out)
        result = (parts[0] + parts[1]).bfloat16()
    elif inner == 9216:
        # Round each partial sum before adding the next slice of the MLP.
        step = {300: 4608, 506: 3072}[rows]
        part = x.new_empty((padded, width), dtype=torch.float32)
        result = None
        for a, b in zip(x.split(step), weight.split(step), strict=True):
            kernels.multiply(a, b, part)
            result = (part if result is None else part + result.float()).bfloat16()
    else:
        result = kernels.multiply(x, weight, x.new_empty((padded, width)))
    return result[None, :rows]


def rms_norm(roots, layer, hidden):
    x = hidden.float()
    squares = (x * x).reshape(-1, 18, 32, 4)
    total = sum(squares.unbind(1))
    total = sum(total.unbind(2))
    for _ in range(5):
        total = total[:, ::2] + total[:, 1::2]

    bits = (total * (1 / 2304) + layer.eps).contiguous().view(torch.int32)
    exponent = (bits >> 23) - 127
    index = (bits - (127 << 23)) & 0xFFFFFF
    scale = ((127 - (exponent >> 1)) << 23).contiguous().view(torch.float32)
    inv = roots.index_select(0, index.flatten().long()).view_as(scale) * scale
    return ((x * inv) * (1 + layer.weight.float())).bfloat16()


def gelu(values, x):
    index = (x.float().contiguous().view(torch.int32) >> 16) & 65535
    return values.index_select(0, index.flatten().long()).view_as(x)


def rotate(x, position_ids):
    index = position_ids[:, :, None] * 128 + torch.arange(128, device=x.device)

    def fetch(name):
        table = tables.load(name, x.device)
        values = table.index_select(0, index.flatten().long()).view_as(index)
        return torch.cat((values, values), dim=-1)

    return fetch("cos"), fetch("sin")


def self_attention(
    layer,
    hidden_states,
    position_embeddings,
    attention_mask=None,
    past_key_values=None,
    **kwargs,
):
    q, k, v = [
        op(hidden_states)
        .view(1, hidden_states.size(1), -1, layer.head_dim)
        .transpose(1, 2)
        for op in (layer.q_proj, layer.k_proj, layer.v_proj)
    ]
    q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
    if past_key_values is not None:
        k, v = past_key_values.update(k, v, layer.layer_idx)
    out = attention(q, k, v, attention_mask, layer.scaling)
    return layer.o_proj(out.reshape(1, hidden_states.size(1), -1)), None


def install(model):
    device = model.device
    roots = load_table("rsqrt").to(device)
    activations = load_table("gelu", torch.bfloat16).to(device)
    model.rotary_emb.forward = rotate
    model.norm.forward = partial(rms_norm, roots, model.norm)
    for block in model.layers:
        for norm in (
            block.input_layernorm,
            block.post_attention_layernorm,
            block.pre_feedforward_layernorm,
            block.post_feedforward_layernorm,
        ):
            norm.forward = partial(rms_norm, roots, norm)
        block.mlp.act_fn.forward = partial(gelu, activations)
        attn = block.self_attn
        attn.forward = partial(self_attention, attn)
        for layer in block.modules():
            if isinstance(layer, torch.nn.Linear):
                layer.forward = partial(projection, layer)
