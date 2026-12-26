"""Match SANA's normalization, linear attention and gated depthwise convolutions."""

import math
from functools import partial

import torch
import torch.nn.functional as F

from tianyi.platforms.MUXI_C500._matmul import matmul

from .ops import exp2, linear, normalize, project, row_sum, table


def lite_attention(eps, q, k, v):
    # The extra row accumulates the denominator with the same operations.
    queries = q.cpu().relu().float()
    keys = k.cpu().relu().float()
    values = F.pad(v.cpu().float(), (0, 0, 0, 1), value=1)
    sums = values.new_zeros((*values.shape[:-1], keys.size(-1)))
    for value, key in zip(values.unbind(-1), keys.unbind(-2)):
        sums += value.unsqueeze(-1) * key.unsqueeze(-2)
    y = sums @ queries
    return (y[..., :-1, :] / (y[..., -1:, :] + eps)).bfloat16().to(q.device)


def cross_attention(q, kv):
    def split_heads(x):
        return x.reshape(2, -1, 20, 112).transpose(1, 2).reshape(40, -1, 112)

    queries = split_heads(q)
    keys, values = map(split_heads, kv.chunk(2, -1))
    length = keys.size(1)
    scores = matmul(queries, F.pad(keys.transpose(1, 2), (0, (-length) % 16)))[
        ..., :length
    ]
    scores = scores * 112**-0.5 * math.log2(math.e)
    probs = exp2(scores - scores.amax(-1, True))
    output = matmul(
        F.pad(probs.bfloat16(), (0, (-length) % 8)),
        F.pad(values, (0, 0, 0, (-length) % 8)),
    )
    sums = row_sum(F.pad(probs, (0, (-length) % 128)))
    output = output * sum(sums.split(1, -1)).reciprocal()
    return output.view(2, 20, -1, 112).transpose(1, 2).reshape_as(q).bfloat16()


def timestep(layer, t):
    angles = t.cpu().float().view(-1, 1) * table("frequencies")
    x = torch.cat((angles.cos(), angles.sin()), -1).bfloat16()
    first, _, last = layer.mlp
    pieces = [matmul(a, w.T) for a, w in zip(x.split(32, 1), first.weight.split(32, 1))]
    pairs = [(a + b).bfloat16().float() for a, b in zip(pieces[::2], pieces[1::2])]
    hidden = F.silu(sum(pairs).bfloat16() + first.bias.cpu())
    # The second projection reduces alternate groups of 32 columns separately.
    result = last.bias.cpu().float()
    for offset in (0, 1):
        ix = torch.arange(hidden.size(1)).reshape(-1, 32)[offset::2].flatten()
        result = result + matmul(hidden[:, ix], last.weight.cpu()[:, ix].T)
    return result.bfloat16().to(t.device)


def final_projection(layer, x):
    # Each 448-channel partial is rounded before the FP32 sum.
    parts = [
        matmul(a, w.T).bfloat16().float()
        for a, w in zip(x.flatten(0, 1).split(448, 1), layer.weight.split(448, 1))
    ]
    return (
        (sum(parts).bfloat16() + layer.bias.cpu()).view(*x.shape[:2], -1).to(x.device)
    )


def feed_forward(layer, x, HW=None):
    up = layer.inverted_conv.conv
    depth = layer.depth_conv.conv
    point = layer.point_conv.conv
    z = project(x, up.weight).bfloat16().view(*x.shape[:2], -1).cpu() + up.bias.cpu()
    z = F.silu(z.float()).bfloat16()
    y = z.transpose(1, 2).reshape(2, -1, 32, 32)
    padded = F.pad(y.float(), (1, 1, 1, 1))
    out = torch.zeros_like(y, dtype=torch.float32)
    weight = depth.weight.cpu().float()
    for i in range(3):
        for j in range(3):
            out.addcmul_(
                padded[:, :, i : i + 32, j : j + 32],
                weight[None, :, 0, i, j, None, None],
            )
    value, gate = (out.bfloat16() + depth.bias.cpu()[None, :, None, None]).chunk(2, 1)
    gated = value * F.silu(gate.float()).bfloat16()
    z = project(gated.permute(0, 2, 3, 1).to(x.device), point.weight)
    return z.bfloat16().view_as(x)


def patch_projection(layer, x):
    y = matmul(x.permute(0, 2, 3, 1).reshape(-1, x.size(1)), layer.weight.flatten(1).T)
    y = y.bfloat16() + layer.bias.cpu()
    return y.view(2, 32, 32, -1).permute(0, 3, 1, 2).contiguous().to(x.device)


def text_projection(layer, x):
    hidden = F.gelu(linear(layer.fc1, x), approximate="tanh")
    return linear(layer.fc2, hidden).to(x.device)


def qkv(layer, x):
    return project(x, layer.weight).bfloat16().view(*x.shape[:-1], -1)


def attention_output(layer, x):
    return project(x, layer.weight).view_as(x).bfloat16() + layer.bias


def attend(layer, x, cond, mask):
    # Both CFG branches share the prompt mask. Discard padding before softmax.
    q = attention_output(layer.q_linear, x)
    kv = linear(layer.kv_linear, cond).reshape(2, -1, 2 * x.size(-1))
    valid = mask[0].flatten().bool().cpu()
    context = cross_attention(q.cpu(), kv[:, valid])
    return (
        (project(context.to(x.device), layer.proj.weight) + layer.proj.bias.float())
        .bfloat16()
        .view_as(x)
    )


def install(model):
    model.x_embedder.proj.forward = partial(patch_projection, model.x_embedder.proj)
    model.t_embedder.forward = partial(timestep, model.t_embedder)
    model.t_block.forward = lambda x: linear(model.t_block[1], F.silu(x.cpu())).to(
        x.device
    )
    caption = model.y_embedder.y_proj
    caption.forward = partial(text_projection, caption)
    model.final_layer.norm_final.forward = normalize
    head = model.final_layer.linear
    head.forward = partial(final_projection, head)
    for block in model.blocks:
        block.norm1.forward = normalize
        block.norm2.forward = normalize
        attn = block.attn
        attn.qkv.forward = partial(qkv, attn.qkv)
        attn.attn_matmul = partial(lite_attention, attn.eps)
        attn.proj.forward = partial(attention_output, attn.proj)
        block.cross_attn.forward = partial(attend, block.cross_attn)
        block.mlp.forward = partial(feed_forward, block.mlp)
