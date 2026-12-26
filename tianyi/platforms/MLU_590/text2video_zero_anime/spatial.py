"""Keep the reduction order of the 32 × 32 latent U-Net."""

from functools import partial

import torch
from torch.nn import functional as F

from tianyi.platforms.MLU_590.ernie_image_q4_k_m.arithmetic import rsqrt
from tianyi.platforms.MLU_590.wan13b_causvid_musubi.ops import fuse, project

from .conditioning import split_projection, time_projection
from .tables import activate


def group_stats(x):
    values = x.float().reshape(len(x) * 32, -1)
    mean, variance, count = torch.zeros(3, len(values), 512).unbind()
    for part in values.split(512, 1):
        lanes = slice(None, part.size(1))
        count[:, lanes] += 1
        delta = part - mean[:, lanes]
        mean[:, lanes] += delta / count[:, lanes]
        variance[:, lanes] = fuse(delta, part - mean[:, lanes], variance[:, lanes])

    for width in (32, 16):
        mean, variance, count = (v.reshape(-1, width) for v in (mean, variance, count))
        while mean.size(1) > 1:
            left, right = mean.chunk(2, 1)
            a, b = variance.chunk(2, 1)
            n, m = count.chunk(2, 1)
            count = n + m
            ratio = m / count.clamp_min(1)
            delta = right - left
            mean = fuse(delta, ratio, left)
            variance = fuse(delta.square() * n, ratio, a + b)
    return (variance / count).view(-1, 32), mean.view(-1, 32)


def group_norm(layer, hidden, *, first=False, residual=False):
    x = hidden.cpu()
    if first or (residual and len(x) == 2):
        var, mean = torch.var_mean(
            x.float().view(len(x), 32, -1), dim=-1, unbiased=False
        )
        inv = (var + layer.eps).rsqrt()
    else:
        var, mean = group_stats(x)
        inv = rsqrt(var + torch.tensor(layer.eps, dtype=torch.float16).item())

    def expand(values):
        return (
            values.half()
            .float()
            .repeat_interleave(x.size(1) // 32, dim=1)[:, :, None, None]
        )

    gain = expand(inv) * layer.weight.cpu().float()[None, :, None, None]
    shift = layer.bias.cpu().float()[None, :, None, None] - expand(mean) * gain
    return fuse(x, gain, shift).half().to(hidden.device)


def input_conv(layer, x):
    if len(x) == 2:
        padded = F.pad(x.float(), (1, 1, 1, 1))
        weight = layer.weight.float()
        y = x.new_zeros((2, 320, 32, 32), dtype=torch.float32)
        for c in range(4):
            for i in range(3):
                for j in range(3):
                    patch = padded[:, c : c + 1, i : i + 32, j : j + 32]
                    y.add_(patch * weight[None, :, c, i, j, None, None])
        return y.half() + layer.bias[None, :, None, None]

    def pack(t):
        pixels = t.permute(0, 2, 3, 1).reshape(len(t), 9, 4)
        return (
            F.pad(pixels, (0, 0, 0, 3))
            .view(-1, 3, 4, 4)
            .transpose(2, 3)
            .reshape(-1, 48)
        )

    pixels = (
        F.unfold(x.cpu().float(), 3, padding=1).transpose(1, 2).reshape(-1, 4, 3, 3)
    )
    y = project(pack(pixels), pack(layer.weight.cpu()).T)
    return (
        (y.half() + layer.bias.cpu())
        .view(8, 32, 32, 320)
        .permute(0, 3, 1, 2)
        .contiguous()
        .to(x.device)
    )


def tiles(layer, x, up):
    batch, channels, side, _ = x.shape
    if layer.kernel_size == (1, 1):
        split = (side == 8 and (channels != 640 or batch == 2)) or (
            up and side == 16 and batch == 2
        )
        return 32, (0, 1) if split else (0,)
    if side == 4:
        if batch == 2:
            return 64, (0, 1)
        return 32, (0, 3, 1, 2) if channels == 1280 else (0, 1, 2, 3, 4)
    if side == 8:
        if channels == 640:
            return (64, (0,)) if batch == 8 else (32, (0, 1, 2, 3))
        if channels == 1920 and batch == 8:
            return 32, (0, 1, 2)
        if channels == 1280 and batch == 2:
            return 32, (0, 4, 1, 2, 3)
        return 32, (0, 1, 2, 3, 4)
    if not up:
        if side == 16 and channels == 640 and batch == 8:
            return 32, (0, 1)
        if side == 32 and batch == 8 and layer.stride == (1, 1):
            return 32, (0,)
        return 64, (0,)
    if batch == 8:
        return 32, (0, 1) if side == 16 else (0,)
    if layer.out_channels == 4 or channels == layer.out_channels in (320, 640):
        return 64, (0,)
    if channels == 960 and side == 16:
        return 32, (0, 1, 2)
    return 32, (0, 1, 2, 3, 4)


def convolution(layer, hidden, *, up=False):
    x, weight = hidden.cpu(), layer.weight.cpu()
    channels, outputs = x.size(1), layer.out_channels
    kernel = layer.kernel_size[0]
    width, order = tiles(layer, x, up)
    if outputs == 4:
        weight = F.pad(weight, (0, 0, 0, 0, 0, 0, 0, 4))

    def pack(t):
        return (
            t.reshape(len(t), -1, width, kernel**2).transpose(2, 3).reshape(len(t), -1)
        )

    indices = (
        torch.arange(channels)
        .view(-1, len(order), width)
        .transpose(0, 1)
        .reshape(len(order), -1)
    )
    parts = [(indices[i], pack(weight[:, indices[i]]).T) for i in order]
    side = x.size(2) // layer.stride[0]
    out = []
    for batch in x.split(1024 // side**2):
        patches = F.unfold(
            batch.float(), kernel, padding=layer.padding, stride=layer.stride
        )
        pixels = patches.transpose(1, 2).reshape(-1, channels, kernel, kernel)
        for chunk in pixels.split(512):
            y = sum(project(pack(chunk[:, i]), w) for i, w in parts)
            out.append(y[:, :outputs])
    result = (torch.cat(out).half() + layer.bias.cpu()).view(
        len(x), side, side, outputs
    )
    return result.permute(0, 3, 1, 2).contiguous().to(hidden.device)


def attention_projection(layer, hidden):
    x = hidden.cpu().permute(0, 2, 3, 1).reshape(-1, layer.in_channels)
    weight = layer.weight.cpu().flatten(1)
    y = (
        sum(split_projection(x, weight))
        if hidden.size(2) == 8
        else project(x, weight.T)
    )
    result = (y.half() + layer.bias.cpu()).view(len(hidden), *hidden.shape[2:], -1)
    return result.permute(0, 3, 1, 2).contiguous().to(hidden.device)


def install(unet):
    unet.conv_in.forward = partial(input_conv, unet.conv_in)
    unet.conv_norm_out.forward = partial(group_norm, unet.conv_norm_out)
    unet.conv_act.forward = partial(activate, "silu")
    unet.conv_out.forward = partial(convolution, unet.conv_out, up=True)
    first = unet.down_blocks[0]
    for stage in (*unet.down_blocks, unet.mid_block, *unet.up_blocks):
        up = stage in unet.up_blocks
        for i, attention in enumerate(getattr(stage, "attentions", ())):
            attention.norm.forward = partial(
                group_norm, attention.norm, first=stage is first and i == 0
            )
            for conv in (attention.proj_in, attention.proj_out):
                conv.forward = partial(attention_projection, conv)
        for block in stage.resnets:
            for norm in (block.norm1, block.norm2):
                norm.forward = partial(group_norm, norm, residual=stage is first)
            for conv in (block.conv1, block.conv2, block.conv_shortcut):
                if conv is not None:
                    conv.forward = partial(convolution, conv, up=up)
            block.nonlinearity.forward = partial(activate, "silu")
            block.time_emb_proj.forward = partial(time_projection, block.time_emb_proj)
        for sampler in (
            getattr(stage, "upsamplers" if up else "downsamplers", None) or ()
        ):
            sampler.conv.forward = partial(convolution, sampler.conv, up=up)
