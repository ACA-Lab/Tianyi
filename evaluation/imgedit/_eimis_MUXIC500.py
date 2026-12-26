"""Match A100 rounding in the ImgEdit Judge vision encoder and token decoder."""

import math
import runpy
from functools import partial
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.functional import pad

from tianyi.platforms.MUXI_C500._matmul import matmul
from tianyi.platforms.MUXI_C500.ctm_lsun_bedroom.rounding import adjust, rsqrt


def patch_embed(layer, hidden_states):
    def pixels(x):
        rgb = x.detach().cpu().bfloat16().reshape(-1, 3, 392).transpose(1, 2)
        return pad(rgb.float(), (0, 5)).flatten(1)

    projected = matmul(pixels(hidden_states), pixels(layer.proj.weight).T)
    return projected.bfloat16().to(hidden_states.device)


def projection(layer, x):
    y = matmul(x, layer.weight.T) + layer.bias.detach().cpu().float()
    return y.bfloat16().to(x.device)


def rms_norm(layer, x):
    values = x.detach().cpu().float()
    # Four accumulators per lane, then a pairwise reduction across the warp.
    sums = sum(values.square().reshape(len(x), 10, 32, 4).unbind(1))
    sums = sum(sums.unbind(-1))
    while sums.size(1) > 1:
        sums = sums[:, ::2] + sums[:, 1::2]
    inv = rsqrt((sums * (1 / 1280) + layer.variance_epsilon).numpy())
    normalized = (values * torch.from_numpy(inv)).bfloat16()
    return (normalized * layer.weight.detach().cpu()).to(x.device)


def window_sum(weights):
    groups = weights.reshape(*weights.shape[:-1], -1, 4, 2)
    lanes = sum(part for group in groups.unbind(-3) for part in group.unbind(-1))
    a, b, c, d = lanes.unbind(-1)
    return ((a + b) + (c + d)).unsqueeze(-1)


def window_attention(layer, hidden_states, cu_seqlens, position_embeddings, **kwargs):
    qkv = layer.qkv(hidden_states).cpu().view(-1, 3, 16, 80)
    q, k, v = qkv.unbind(1)
    cos, sin = (t.cpu().float()[:, None, :40] for t in position_embeddings)

    def rotate(t):
        left, right = t.float().chunk(2, -1)
        return torch.cat(
            (left * cos - right * sin, right * cos + left * sin), -1
        ).bfloat16()

    q, k = rotate(q), rotate(k)
    output = torch.empty_like(v)
    offsets = cu_seqlens.cpu().long()
    lengths = offsets.diff()
    scale = math.log2(math.e) / math.sqrt(80)
    for size in lengths.unique().tolist():
        rows = (offsets[:-1][lengths == size, None] + torch.arange(size)).flatten()
        query, key, value = (
            t[rows].reshape(-1, size, 16, 80).transpose(1, 2).float() for t in (q, k, v)
        )
        padding = -size % 16
        dot = matmul(query, pad(key, (0, 0, 0, padding)).transpose(-1, -2))[..., :size]
        logits = torch.addcmul(-dot.amax(-1, True) * scale, dot, dot.new_tensor(scale))
        x = logits.numpy()
        powers = np.exp2(x.astype(np.float64)).astype(np.float32)
        adjust(powers, x, "ex2", -26, (x <= -(2**-26)) & (x >= -125))
        weights = pad(torch.from_numpy(powers), (0, padding))
        values = matmul(weights.bfloat16(), pad(value, (0, 0, 0, padding)))
        result = values * window_sum(weights).reciprocal()
        output[rows] = result.transpose(1, 2).reshape(-1, 16, 80).bfloat16()
    return layer.proj(output.reshape(-1, 1280).to(hidden_states.device))


class DecodeProjection:
    """Keep the original prefill and reproduce the two partial sums per decode tile."""

    def __init__(self, layer):
        self.prefill = layer.forward
        self.tiles = []
        weights = layer.weight.detach().cpu().T
        for columns in torch.arange(len(weights)).split(2112):
            order = columns.reshape(-1, 2, 32).transpose(0, 1).flatten()
            tile = weights[order].float().reshape(2, -1, weights.size(1))
            self.tiles.append((order, tile))

    def __call__(self, x):
        if x.size(-2) != 1:
            return self.prefill(x)
        token = x.detach().cpu().flatten()
        total = torch.zeros(self.tiles[0][1].size(-1), dtype=torch.float32)
        for order, weights in self.tiles:
            left, right = matmul(token[order].reshape(2, 1, -1), weights).unbind()
            total += (left + right).squeeze(0).bfloat16().float()
        return total.bfloat16().view(1, 1, -1).to(x.device)


def adapt(model):
    visual = model.visual
    visual.patch_embed.forward = partial(patch_embed, visual.patch_embed)
    for block in visual.blocks:
        for norm in (block.norm1, block.norm2):
            norm.forward = partial(rms_norm, norm)
        for layer in (block.attn.qkv, block.attn.proj):
            layer.forward = partial(projection, layer)
    first = visual.blocks[0].attn
    first.forward = partial(window_attention, first)
    for layer in model.model.layers:
        down = layer.mlp.down_proj
        down.forward = DecodeProjection(down)
    return model


if __name__ == "__main__":
    from transformers import Qwen2_5_VLForConditionalGeneration

    load = Qwen2_5_VLForConditionalGeneration.from_pretrained

    def load_judge(*args, **kwargs):
        return adapt(load(*args, **kwargs))

    with patch.object(
        Qwen2_5_VLForConditionalGeneration, "from_pretrained", load_judge
    ):
        runpy.run_module("evaluation.imgedit._judge", run_name="__main__")
