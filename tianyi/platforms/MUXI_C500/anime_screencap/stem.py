"""Preserve the first SD 2.1 residual block's FP16 reduction order."""

from functools import lru_cache

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from tianyi.platforms.MUXI_C500.photomaker_v2.normalization import (
    affine,
    device_table,
    inverse,
)
from tianyi.platforms.MUXI_C500.photomaker_v2.operators import project, tables


@lru_cache
def silu_table():
    codes = torch.arange(65536, dtype=torch.int32, device="cpu")
    values = codes.short().view(torch.float16)
    return F.silu(values.float()).half().cuda()


def silu(x):
    return silu_table()[x.view(torch.int16).int() & 65535]


@triton.jit
def halves(x, groups: tl.constexpr, width: tl.constexpr):
    a, b = tl.split(tl.permute(tl.reshape(x, (groups, 2, width)), (0, 2, 1)))
    return a, b


@triton.jit
def combine(m, s, n, groups: tl.constexpr, width: tl.constexpr):
    ma, mb = halves(m, groups, width)
    sa, sb = halves(s, groups, width)
    a, b = halves(n, groups, width)
    inv = tl.div_rn(1.0, tl.maximum(a + b, 1.0))
    d = mb - ma
    mean = tl.fma(mb, b * inv, ma * (a * inv))
    ss = tl.fma(d * d, a * b * inv, sa + sb)
    return mean, ss, a + b


@triton.jit
def norm320(X, W, B, Y, eps, LUT):
    row = tl.program_id(0) * 320
    lane = tl.arange(0, 128)
    m = tl.full((128,), 0.0, tl.float32)
    s = tl.full((128,), 0.0, tl.float32)
    for j in tl.static_range(4):
        v = tl.load(X + row + lane * 4 + j, lane < 80, other=0.0).to(tl.float32)
        d = v - m
        m = tl.fma(d, 1.0 / (j + 1), m)
        s = tl.fma(d, v - m, s)
    n = tl.where(lane < 80, 4.0, 0.0)
    m, s, n = combine(m, s, n, 4, 16)
    m, s, n = combine(m, s, n, 4, 8)
    m, s, n = combine(m, s, n, 4, 4)
    m, s, n = combine(m, s, n, 4, 2)
    m, s, n = combine(m, s, n, 4, 1)
    m, s, n = combine(m, s, n, 1, 2)
    m, s, n = combine(m, s, n, 1, 1)
    mean = tl.sum(tl.reshape(m, (1,)), 0)
    gain = inverse(tl.div_rn(tl.sum(tl.reshape(s, (1,)), 0), 320.0) + eps, LUT)
    for k in tl.static_range(3):
        i = lane + 128 * k
        x = tl.load(X + row + i, i < 320, other=0.0).to(tl.float32)
        w = tl.load(W + i, i < 320, other=0.0).to(tl.float32)
        b = tl.load(B + i, i < 320, other=0.0).to(tl.float32)
        tl.store(Y + row + i, tl.fma((x - mean) * gain, w, b), i < 320)


def layer_norm(layer, x):
    x = x.contiguous()
    out = torch.empty_like(x)
    norm320[(x.numel() // 320,)](
        x, layer.weight, layer.bias, out, layer.eps, device_table(), num_warps=2
    )
    return out


def group_norm(layer, x):
    y = x.float().reshape(x.size(0), 32, 10, -1)
    var, mean = torch.var_mean(y, dim=(2, 3), correction=0, keepdim=True)
    scale = (var + layer.eps).rsqrt().half().float() * layer.weight.float().view(
        1, 32, 10, 1
    )
    offset = layer.bias.float().view(1, 32, 10, 1) - mean.half().float() * scale
    x = x.contiguous()
    out = torch.empty_like(x)
    affine[(x.numel() // 512,)](
        x, scale.contiguous(), offset.contiguous(), out, 4096, x.numel(), num_warps=4
    )
    return out


def conv(layer, x):
    def pack(t):
        return t.reshape(-1, 10, 32, 9).transpose(2, 3).reshape(-1, 2880)

    a = pack(F.unfold(x.float(), 3, padding=1).transpose(1, 2).half())
    y = project(a, pack(layer.weight)).half() + layer.bias
    return y.T.contiguous().reshape_as(x)


def time_embedding(net, timestep, freq, layer):
    from tianyi.platforms.MUXI_C500.photomaker_v2.projections import lanes

    def linear(op, x):
        a, b = lanes(x, op.weight)
        return (a + op.bias.float() + b).half()

    phase = timestep * freq
    x = torch.cat((phase.cos(), phase.sin())).half().view(1, -1)
    first = net.time_embedding.linear_1
    pieces = zip(x.split(128, 1), first.weight.split(128, 1))
    y = sum(sum(lanes(v, w)).half().float() for v, w in pieces).half() + first.bias
    z = linear(net.time_embedding.linear_2, silu(y))
    return linear(layer, silu(z))


def install(net):
    freq = tables()["time"].cuda()
    timestep = 0

    def track(module, args):
        nonlocal timestep
        timestep = int(args[1])

    net.register_forward_pre_hook(track)

    def early(layer, operation):
        original = layer.forward

        def forward(x, *args, **kwargs):
            if timestep < 741:
                return original(x, *args, **kwargs)
            y = operation(layer, x[:1])
            return y.expand(x.size(0), *y.shape[1:]).contiguous()

        layer.forward = forward

    def input_conv(layer, x):
        w = layer.weight.float().view(320, 36)
        a = F.unfold(x.float(), 3, padding=1)
        y = x.new_zeros((1, 320, 4096), dtype=torch.float32)
        for i in range(36):
            y = torch.addcmul(y, w[:, i, None], a[:, None, i])
        return (y.half() + layer.bias[None, :, None]).view(1, 320, 64, 64)

    def residual(layer, x):
        time = time_embedding(net, timestep, freq, layer.time_emb_proj)
        y = conv(layer.conv1, silu(group_norm(layer.norm1, x)))
        z = group_norm(layer.norm2, y + time[:, :, None, None])
        return conv(layer.conv2, silu(z)) + x

    def projection(layer, x):
        y = project(x, layer.weight).half()
        return y if layer.bias is None else y + layer.bias

    # For the first 13 DDIM steps both guidance branches have the same input
    # until cross-attention introduces the text features.
    early(net.conv_in, input_conv)
    block = net.down_blocks[0]
    early(block.resnets[0], residual)
    attention = block.attentions[0]
    early(attention.norm, group_norm)
    early(attention.proj_in, projection)
    transformer = attention.transformer_blocks[0]
    early(transformer.norm1, layer_norm)
    for layer in (
        transformer.attn1.to_q,
        transformer.attn1.to_k,
        transformer.attn1.to_v,
    ):
        early(layer, projection)
